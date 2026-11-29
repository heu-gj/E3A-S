import torch
from torch import Tensor
from torch.nn import functional as F

from ..config import GeometryConfig
from ..data.entity_targets import build_entity_targets
from ..geometry.camera import first_camera_frame, resize_intrinsics, unproject


def _patch_depth(depth: Tensor, size: tuple[int, int]) -> tuple[Tensor, Tensor]:
    valid = depth.isfinite() & (depth > 0)
    shape = depth.shape[:2]
    valid_mass = F.adaptive_avg_pool2d(valid.float().flatten(0, 1), size).unflatten(0, shape)
    log_depth = depth.masked_fill(~valid, 1).log().flatten(0, 1)
    pooled = F.adaptive_avg_pool2d(log_depth, size).unflatten(0, shape)
    return pooled / valid_mass.clamp_min(1e-6), valid_mass >= 0.75


def _normalize(log_depth: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    mean = log_depth.masked_fill(~valid, 0).sum(dim=(1, 2, 3), keepdim=True)
    mean = mean / valid.sum(dim=(1, 2, 3), keepdim=True).clamp_min(1)
    return log_depth - mean, mean


def geometry_losses(
    prediction: dict,
    annotations: dict,
    config: GeometryConfig,
    supervision,
    *,
    registered_depth: bool | None = None,
) -> dict[str, tuple[Tensor, int]]:
    """Distill the dense head and optionally supervise against registered sensor depth."""
    coarse = prediction["coarse_depth"].float().log()
    device = coarse.device
    size = coarse.shape[-2:]
    novel = prediction.get(
        "new_observation_frames", torch.ones_like(coarse[:, :, 0, 0], dtype=torch.bool)
    )
    losses = {}
    with torch.no_grad():
        dense = prediction["depth"].detach().float().squeeze(-1)
        teacher, valid = _patch_depth(dense, size)
        teacher, scale = _normalize(teacher, valid)
        teacher_camera = first_camera_frame(prediction["camera_from_world"].detach().float())
        teacher_camera[..., 3] *= (-scale.reshape(-1, 1, 1)).exp()
        teacher_intrinsics = resize_intrinsics(
            prediction["intrinsics"].detach().float(), dense.shape[-2:], size
        )
        camera_valid = teacher_camera.isfinite().all(
            dim=(-1, -2)
        ) & teacher_intrinsics.isfinite().all(dim=(-1, -2))
        known = valid & novel[..., None, None]

    predicted, _ = _normalize(coarse, valid)
    if known.any():
        losses["coarse_depth"] = (
            F.smooth_l1_loss(predicted[known], teacher[known]),
            int(known.sum()),
        )
        quality = ((predicted.detach() - teacher).abs() <= 0.2) & valid
        scores = prediction["coarse_confidence_logits"][novel]
        losses["coarse_confidence"] = (
            F.binary_cross_entropy_with_logits(scores, quality[novel].float()),
            scores.numel(),
        )
    camera_valid &= novel
    if camera_valid.any():
        camera = prediction["coarse_camera_from_world"][camera_valid]
        intrinsics = prediction["coarse_intrinsics"][camera_valid]
        target_camera = teacher_camera[camera_valid]
        focal = intrinsics.diagonal(dim1=-1, dim2=-2)[:, :2].clamp_min(1e-6).log()
        target_focal = (
            teacher_intrinsics[camera_valid].diagonal(dim1=-1, dim2=-2)[:, :2].clamp_min(1e-6).log()
        )
        camera_error = F.smooth_l1_loss(camera, target_camera) + F.smooth_l1_loss(
            focal, target_focal
        )
        losses["coarse_camera"] = (camera_error, int(camera_valid.sum()))

    use_depth = config.use_registered_depth if registered_depth is None else registered_depth
    if use_depth:
        if "depth_raw" not in annotations:
            raise ValueError("Registered geometry supervision requires data.include_depth=true.")
        sensor = annotations["depth_raw"].to(device).squeeze(2)
        sensor_valid = (
            annotations["depth_valid"].to(device).squeeze(2) & (sensor > 0) & sensor.isfinite()
        )
        raw, valid = _patch_depth(sensor.masked_fill(~sensor_valid, 0), size)
        normalized, _ = _normalize(raw, valid)
        known = valid & novel[..., None, None]
        predicted, _ = _normalize(coarse, valid)
        if known.any():
            losses["registered_depth"] = (
                F.smooth_l1_loss(predicted[known], normalized[known]),
                int(known.sum()),
            )
        center_loss = _registered_centers(
            prediction, annotations, sensor, sensor_valid, novel, supervision
        )
        if center_loss is not None:
            losses["registered_centers"] = center_loss
    return losses


def _registered_centers(prediction, annotations, sensor, sensor_valid, novel, supervision):
    dense = prediction["depth"].squeeze(-1).float()
    observed_intrinsics = (
        annotations["intrinsics"].to(dense.device)[:, None].expand_as(prediction["intrinsics"])
    )
    observed = unproject(sensor.masked_fill(~sensor_valid, 0), observed_intrinsics)
    estimated = unproject(dense, prediction["intrinsics"])
    valid = (
        sensor_valid
        & dense.isfinite()
        & (dense > 0)
        & observed.isfinite().all(dim=-1)
        & estimated.isfinite().all(dim=-1)
        & novel[..., None, None]
    )
    ratio = sensor.masked_fill(~valid, 1).log() - dense.detach().masked_fill(~valid, 1).log()
    scale = (
        ratio.masked_fill(~valid, 0).sum(dim=(1, 2, 3)) / valid.sum(dim=(1, 2, 3)).clamp_min(1)
    ).exp()
    errors = []
    for index, (known_ids, slots) in enumerate(supervision.reservations):
        if not annotations["intrinsics_valid"][index]:
            continue
        targets = build_entity_targets(annotations, index, dense.device, frame_valid=novel[index])
        old, tracks = torch.where(known_ids[:, None] == targets.instance_ids[None])
        for frame, match in zip(*torch.where(targets.visible[:, tracks]), strict=True):
            support = targets.masks[frame, tracks[match]] & valid[index, frame]
            if not support.any():
                continue
            mask = prediction["mask_logits"][index, frame, slots[old[match]]].sigmoid()
            common = valid[index, frame] & targets.pixel_valid[frame]
            weights = mask[common].float()
            points = estimated[index, frame, common]
            center = (weights @ points) / weights.sum().clamp_min(1e-6)
            truth = observed[index, frame, support].mean(dim=0)
            errors.append(F.smooth_l1_loss(center * scale[index] / truth[2], truth / truth[2]))
    return (torch.stack(errors).mean(), len(errors)) if errors else None
