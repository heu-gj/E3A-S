import os

import torch
from torch import Tensor
from torch.nn import functional as F

from ..config import GeometryConfig
from .alignment import GeometryMemory, Similarity
from .camera import first_camera_frame, resize_intrinsics, to_world, unproject, valid_camera


def pool_centers(points: Tensor, valid: Tensor, weights: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    weights = weights.float().flatten(-2) * valid.flatten(-2).unsqueeze(2)
    return _moments(points, valid, weights)


def _direct_sums(weights: Tensor, points: Tensor) -> tuple[Tensor, Tensor]:
    return weights @ points, weights @ points.square()


def _blocked_sums(weights: Tensor, points: Tensor) -> tuple[Tensor, Tensor]:
    """Split the long pixel axis into independent 256-pixel dot products.

    Within each frame the strided weight blocks are views of the existing masks.
    Stack only the reduced six-channel results, never expand points over slots.
    """
    block = 256
    coords = torch.cat((points, points.square()), dim=-1)
    tiles = coords.flatten(0, 1).unflatten(1, (-1, block))
    masks = weights.flatten(0, 1).unflatten(-1, (-1, block)).transpose(1, 2)
    sums = torch.stack(
        [
            torch.bmm(mask, xyz).sum(dim=0)
            for mask, xyz in zip(masks.unbind(), tiles.unbind(), strict=True)
        ]
    ).unflatten(0, weights.shape[:2])
    return sums.chunk(2, dim=-1)


def _weighted_sums(weights: Tensor, points: Tensor) -> tuple[Tensor, Tensor]:
    pixels = weights.shape[-1]
    if (
        weights.is_cuda
        and pixels >= 16384
        and pixels % 256 == 0
        and os.environ.get("E3A_BLOCK_MOMENTS", "0") == "1"
    ):
        return _blocked_sums(weights, points)
    return _direct_sums(weights, points)


def _moments(points: Tensor, valid: Tensor, weights: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Reduce flattened weights with invalid pixel weights already zeroed."""
    points = points.float().masked_fill(~valid[..., None], 0).flatten(2, 3)
    mass = weights.sum(dim=-1)
    first, second = _weighted_sums(weights, points)
    denom = mass.clamp_min(1e-6).unsqueeze(-1)
    centers = first / denom
    variance = (second / denom - centers.square()).clamp_min(0)
    return centers, (mass > 0) & centers.isfinite().all(dim=-1), variance


def _point_map(predictions: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    depth = predictions["depth"].squeeze(-1)
    intrinsics = predictions["intrinsics"]
    extrinsics = first_camera_frame(predictions["camera_from_world"])
    valid = depth.isfinite() & (depth > 0) & valid_camera(intrinsics, extrinsics)[..., None, None]
    points = to_world(unproject(depth.masked_fill(~valid, 0), intrinsics), extrinsics)
    valid = valid & points.isfinite().all(dim=-1)
    return points, valid


def _mask_weights(
    logits: Tensor, valid: Tensor, threshold: float, *, soft=False
) -> tuple[Tensor, Tensor]:
    probs = logits.float().sigmoid()
    support = probs >= threshold
    support.logical_and_(valid.unsqueeze(2))
    # Avoid materializing an int64 image for each mask. Preserve the public count dtype.
    dtype = torch.int32 if support.shape[-1] * support.shape[-2] <= 2**31 - 1 else torch.int64
    area = support.sum(dim=(-2, -1), dtype=dtype).long()
    # Sigmoid backward needs its output, so only reuse this scratch buffer without gradients.
    if soft:
        # Suppress diffuse background while preserving gradients below threshold.
        weights = probs.pow(4).masked_fill(~valid.unsqueeze(2), 0)
    elif probs.requires_grad:
        weights = probs.masked_fill(~support, 0)
    else:
        weights = probs.masked_fill_(support.logical_not_(), 0)
    return weights.flatten(-2), area


def measure_entities(predictions: dict[str, Tensor], config: GeometryConfig, *, soft=False) -> None:
    points, valid = _point_map(predictions)
    weights, area = (
        _mask_weights(predictions["mask_logits"], valid, config.mask_threshold, soft=True)
        if soft
        else _mask_weights(predictions["mask_logits"], valid, config.mask_threshold)
    )
    centers, visible, variance = _moments(points, valid, weights)
    if soft:
        visible &= area > 0
    visible &= predictions["visibility_logits"].sigmoid() >= config.visibility_threshold
    predictions.update(
        entity_centers_3d=centers.masked_fill(~visible[..., None], 0),
        entity_center_valid=visible,
        entity_center_variance=variance.masked_fill(~visible[..., None], 0),
        entity_center_mask_area=area,
    )


def fine_patch_points(
    predictions: dict[str, Tensor], grid: tuple[int, int]
) -> tuple[Tensor, Tensor]:
    depth = predictions["depth"].squeeze(-1)
    # Sampling the depth at patch centers keeps the same image rays as the coarse grid.
    patch_depth = (
        F.interpolate(depth.flatten(0, 1).unsqueeze(1), grid, mode="bilinear", align_corners=False)
        .squeeze(1)
        .unflatten(0, depth.shape[:2])
    )
    camera = first_camera_frame(predictions["camera_from_world"])
    intrinsics = resize_intrinsics(predictions["intrinsics"], depth.shape[-2:], grid)
    points = to_world(unproject(patch_depth, intrinsics), camera)
    valid = (
        (patch_depth > 0)
        & points.isfinite().all(dim=-1)
        & valid_camera(intrinsics, camera)[..., None, None]
    )
    return points, valid


def background_patches(
    predictions: dict[str, Tensor], grid: tuple[int, int], threshold: float
) -> Tensor:
    masks = predictions["mask_logits"].float().sigmoid()
    weighted = masks * predictions["visibility_logits"].float().sigmoid()[..., None, None]
    occupied = weighted.amax(dim=2)
    occupied = F.adaptive_max_pool2d(occupied.flatten(0, 1).unsqueeze(1), grid)
    return occupied.squeeze(1).unflatten(0, masks.shape[:2]) < threshold


def _sorted_median(rows: Tensor) -> Tensor:
    # Same lower order statistic as median(dim=1), including NaN propagation.
    # Clone the selected column so we do not retain the full sorted depth map.
    values = rows.sort(dim=1).values
    return (
        values[:, (rows.shape[1] - 1) // 2]
        .clone()
        .masked_fill_(rows.isnan().any(dim=1), float("nan"))
    )


def _depth_median(depth: Tensor) -> Tensor:
    rows = depth.detach().float().flatten(1)
    # EPIC has very few rows, each with millions of pixels. Parallelize within
    # each row on GPU instead of using an indexed median reduction on a long row.
    if rows.is_cuda and rows.shape[1] >= 65536:
        return _sorted_median(rows)
    return rows.median(dim=1).values


def entity_geometry_features(
    predictions: dict[str, Tensor], reference_depth: Tensor | None
) -> Tensor:
    centers = predictions["entity_centers_3d"]
    center_valid = predictions["entity_center_valid"].unsqueeze(-1)
    depth_scale = _depth_median(predictions["depth"])
    depth_scale = depth_scale.nan_to_num(nan=1.0, posinf=1.0, neginf=1.0).clamp_min(1e-6)
    local = (centers / depth_scale[:, None, None, None]).tanh()
    velocity = predictions.get("entity_velocity_3d", torch.zeros_like(centers[:, 0]))
    motion_valid = predictions.get(
        "entity_displacement_valid", torch.zeros_like(center_valid[:, 0, :, 0])
    )
    if reference_depth is not None:
        depth_scale = torch.where(
            reference_depth.isfinite(), reference_depth, depth_scale
        ).clamp_min(1e-6)
    velocity = (velocity / depth_scale[:, None, None]).tanh()
    motion = torch.cat((velocity, motion_valid.unsqueeze(-1)), dim=-1)
    return torch.cat(
        (local, center_valid, motion[:, None].expand(-1, centers.shape[1], -1, -1)), dim=-1
    )


def _last(value: Tensor, valid: Tensor) -> Tensor:
    frames = torch.arange(valid.shape[1], device=valid.device)[None, :, None]
    last = frames.masked_fill(~valid, 0).amax(dim=1)
    return value.gather(1, last[:, None, :, None].expand(-1, 1, -1, value.shape[-1])).squeeze(1)


def commit_geometry(
    predictions: dict[str, Tensor],
    timestamps: Tensor,
    fine: Tensor,
    fine_valid: Tensor,
    config: GeometryConfig,
    previous: GeometryMemory | None,
    alignment: Similarity | None,
) -> GeometryMemory:
    coarse = predictions["coarse_points"]
    coarse_valid = predictions["coarse_valid"] & (
        predictions["coarse_confidence_logits"].sigmoid() >= config.min_patch_confidence
    )
    masks = predictions["mask_logits"].float().sigmoid()
    patch_masks = F.adaptive_avg_pool2d(masks.flatten(0, 1), coarse.shape[-3:-1]).unflatten(
        0, masks.shape[:2]
    )
    coarse_centers, coarse_visible, _ = pool_centers(
        coarse, coarse_valid, patch_masks * (patch_masks >= config.mask_threshold)
    )
    good = predictions["entity_center_valid"] & predictions["new_observation_frames"][..., None]
    if "entity_observed" in predictions:
        good = good & predictions["entity_observed"]
    if "entity_frame_ids" in predictions:
        good &= predictions["entity_frame_ids"] == predictions["entity_ids"][:, None]
    coarse_visible = coarse_visible & good
    fine_center = _last(predictions["entity_centers_3d"], good)
    mask_area = _last(predictions["entity_center_mask_area"].unsqueeze(-1), good).squeeze(-1)
    mask_area = mask_area.masked_fill(~good.any(dim=1), 0)
    observed_time = timestamps[..., None].masked_fill(~good, -torch.inf).amax(dim=1)
    displacement = torch.zeros_like(fine_center)
    valid = torch.zeros_like(good[:, 0])
    velocity = torch.zeros_like(fine_center)
    reference = Similarity.identity(fine_center, valid=True)
    reference_start = timestamps[:, 0]
    if previous is not None and alignment is not None:
        current_center = alignment.apply(fine_center)
        elapsed = observed_time - previous.center_times
        previous_area = previous.center_mask_areas
        comparable_area = torch.minimum(mask_area, previous_area) >= (
            config.min_motion_mask_area_ratio * torch.maximum(mask_area, previous_area)
        )
        valid = (
            alignment.valid[:, None]
            & good.any(dim=1)
            & previous.fine_center_valid
            & comparable_area
            & (elapsed > 0)
        )
        displacement = (current_center - previous.fine_centers).masked_fill(~valid[..., None], 0)
        velocity = displacement / elapsed.masked_fill(~valid, 1).to(displacement)[..., None]
        linked = previous.reference_from_window.compose(alignment)
        reference = Similarity(
            torch.where(linked.valid, linked.scale, reference.scale),
            torch.where(linked.valid[:, None, None], linked.rotation, reference.rotation),
            torch.where(linked.valid[:, None], linked.translation, reference.translation),
            reference.valid,
        )
        reference_start = torch.where(linked.valid, previous.reference_start_sec, reference_start)
        stale = ~good.any(dim=1) & previous.fine_center_valid & alignment.valid[:, None]
        previous_center = (
            (previous.fine_centers - alignment.translation[:, None]) @ alignment.rotation
        ) / alignment.scale[:, None, None]
        fine_center = torch.where(stale[..., None], previous_center, fine_center)
        observed_time = torch.where(stale, previous.center_times, observed_time)
        mask_area = torch.where(stale, previous_area, mask_area)
    fine_center_valid = observed_time.isfinite()
    predictions.update(
        entity_displacement_3d=displacement,
        entity_displacement_valid=valid,
        entity_velocity_3d=velocity,
        entity_centers_3d_reference=reference.apply(predictions["entity_centers_3d"]).masked_fill(
            ~predictions["entity_center_valid"][..., None], 0
        ),
        geometry_reference_start_sec=reference_start,
    )

    with torch.no_grad():
        frame_slice = slice(-config.anchor_frames, None)
        static = (
            background_patches(predictions, coarse.shape[-3:-1], config.foreground_threshold)
            & coarse_valid
            & fine_valid
        ).flatten(2)[:, frame_slice]
        count = min(config.anchor_points_per_frame, static.shape[-1])
        # Select uniformly across the grid, retaining rejected cells in the coverage denominator.
        indices = torch.arange(count, device=static.device) * static.shape[-1] // count
        indices = indices.expand_as(static[..., :count])
        coordinates = indices[..., None].expand(-1, -1, -1, 3)
        return GeometryMemory(
            coarse.shape[-3:-1],
            timestamps[:, frame_slice],
            indices,
            coarse.flatten(2, 3)[:, frame_slice].gather(2, coordinates),
            fine.flatten(2, 3)[:, frame_slice].gather(2, coordinates),
            static.gather(2, indices),
            _last(coarse_centers, coarse_visible),
            coarse_visible.any(dim=1),
            fine_center.detach(),
            fine_center_valid,
            observed_time,
            mask_area,
            reference,
            reference_start,
        )
