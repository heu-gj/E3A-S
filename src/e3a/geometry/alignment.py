from dataclasses import dataclass

import torch
from torch import Tensor

from ..config import GeometryConfig


@dataclass(frozen=True)
class Similarity:
    scale: Tensor
    rotation: Tensor
    translation: Tensor
    valid: Tensor

    @classmethod
    def identity(cls, reference: Tensor, *, valid: bool) -> "Similarity":
        batch = reference.shape[0]
        return cls(
            reference.new_ones(batch, dtype=torch.float32),
            torch.eye(3, device=reference.device).expand(batch, -1, -1).clone(),
            reference.new_zeros(batch, 3, dtype=torch.float32),
            reference.new_full((batch,), valid, dtype=torch.bool),
        )

    def apply(self, points: Tensor) -> Tensor:
        shape = points.shape
        return (
            self.scale[:, None, None] * (points.flatten(1, -2) @ self.rotation.transpose(-1, -2))
            + self.translation[:, None]
        ).reshape(shape)

    def compose(self, inner: "Similarity") -> "Similarity":
        return Similarity(
            self.scale * inner.scale,
            self.rotation @ inner.rotation,
            self.apply(inner.translation[:, None]).squeeze(1),
            self.valid & inner.valid,
        )


@dataclass(frozen=True)
class GeometryMemory:
    grid: tuple[int, int]
    timestamps: Tensor
    indices: Tensor
    coarse_anchors: Tensor
    fine_anchors: Tensor
    valid: Tensor
    coarse_centers: Tensor
    coarse_center_valid: Tensor
    fine_centers: Tensor
    fine_center_valid: Tensor
    center_times: Tensor
    center_mask_areas: Tensor
    reference_from_window: Similarity
    reference_start_sec: Tensor


def _fit(source: Tensor, target: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    source_mean = source.mean(dim=-2, keepdim=True)
    target_mean = target.mean(dim=-2, keepdim=True)
    x, y = source - source_mean, target - target_mean
    u, singular, vh = torch.linalg.svd(y.transpose(-1, -2) @ x, full_matrices=False)
    signs = torch.ones_like(singular)
    signs[..., -1] = torch.linalg.det(u @ vh).sign()
    rotation = (u * signs.unsqueeze(-2)) @ vh
    scale = (singular * signs).sum(-1) / x.square().sum(dim=(-1, -2)).clamp_min(1e-10)
    shift = target_mean.squeeze(-2) - scale[..., None] * (
        rotation @ source_mean.transpose(-1, -2)
    ).squeeze(-1)
    x_spread = torch.linalg.svdvals(x)
    y_spread = torch.linalg.svdvals(y)
    spread = (x_spread[..., 1] > x_spread[..., 0].clamp_min(1e-10) * 0.05) & (
        y_spread[..., 1] > y_spread[..., 0].clamp_min(1e-10) * 0.05
    )
    return scale, rotation, shift, spread


def _robust_fit(
    source: Tensor, target: Tensor, config: GeometryConfig
) -> tuple[Tensor, Tensor, Tensor] | None:
    if len(source) < 2 * config.min_inliers:
        return None
    fit_x, fit_y = source[::2], target[::2]
    check_x, check_y = source[1::2], target[1::2]
    spread = (fit_y - fit_y.median(dim=0).values).norm(dim=-1).median()
    if spread <= 1e-5:
        return None
    tolerance = config.alignment_tolerance * spread
    rng = torch.Generator(device=source.device).manual_seed(0)
    samples = torch.rand((64, len(fit_x)), generator=rng, device=source.device).topk(3).indices
    scale, rotation, shift, nondegenerate = _fit(fit_x[samples], fit_y[samples])
    residual = (
        scale[:, None, None] * (fit_x @ rotation.transpose(-1, -2)) + shift[:, None] - fit_y
    ).norm(dim=-1)
    inliers = (residual <= tolerance) & nondegenerate[:, None] & (scale[:, None] > 0)
    selected = inliers[inliers.sum(dim=-1).argmax()]
    if selected.sum() < max(config.min_inliers, config.min_inlier_ratio * len(fit_x)):
        return None
    scale, rotation, shift, nondegenerate = _fit(fit_x[selected], fit_y[selected])
    residual = (scale * (check_x @ rotation.T) + shift - check_y).norm(dim=-1)
    if (
        not nondegenerate
        or scale <= 0
        or (residual <= tolerance).sum()
        < max(config.min_inliers, config.min_inlier_ratio * len(check_x))
    ):
        return None
    return scale, rotation, shift


@torch.no_grad()
def align_windows(
    points: Tensor,
    valid: Tensor,
    timestamps: Tensor,
    previous: GeometryMemory,
    config: GeometryConfig,
    *,
    coarse: bool,
) -> Similarity:
    """Fit current-to-previous Sim(3) from the same RGB times and patch centers."""
    grid = points.shape[-3:-1]
    points = points.detach().float().flatten(2, 3)
    valid = valid.flatten(2, 3)
    targets = previous.coarse_anchors if coarse else previous.fine_anchors
    result = Similarity.identity(points, valid=False)
    if grid != previous.grid:
        return result
    for index in range(points.shape[0]):
        old_frames, new_frames = torch.where(
            previous.timestamps[index, :, None] == timestamps[index, None]
        )
        if not old_frames.numel():
            continue
        pixels = previous.indices[index, old_frames]
        source = points[index, new_frames[:, None], pixels]
        target = targets[index, old_frames]
        keep = previous.valid[index, old_frames] & valid[index, new_frames[:, None], pixels]
        keep &= source.isfinite().all(dim=-1) & target.isfinite().all(dim=-1)
        if keep.float().mean() < config.min_static_coverage:
            continue
        fit = _robust_fit(source[keep], target[keep].float(), config)
        if fit is not None:
            result.scale[index], result.rotation[index], result.translation[index] = fit
            result.valid[index] = True
    return result
