"""Geometry and pixel ownership shared by the window and interaction decoders."""

import torch

from ..geometry.entity_state import fine_patch_points, pool_centers


def geometry_grid(geometry, size):
    """Use the first camera as origin and one common scale per window."""
    xyz, valid = fine_patch_points(geometry, size)
    xyz = xyz.float().masked_fill(~valid[..., None], 0)
    radius = xyz.detach().norm(dim=-1).masked_fill(~valid, torch.nan)
    scale = radius.flatten(1).nanmedian(dim=1).values.nan_to_num(nan=1.0).clamp_min(1e-6)
    return xyz, valid, (xyz / scale[:, None, None, None, None]).tanh()


def ownership_scores(logits, bias):
    """Class dimension 1, with a fixed background logit and no background slot."""
    scores = logits.float() + bias.reshape(*bias.shape, *([1] * (logits.ndim - 2)))
    return torch.cat((scores, torch.zeros_like(scores[:, :1])), dim=1)


def measure_owned(predictions, config):
    """Compute moments from the same soft assignment as appearance, at decoder resolution."""
    xyz, valid, mass = predictions.pop("ownership_grid")
    centers, good, variance = pool_centers(xyz, valid, mass.square())
    if "instance_score_logits" in predictions:
        # Use soft effective area on valid rays. Require at least one foreground
        # winner against background to exclude diffuse, unsupported slots.
        owned = predictions.pop("owned_foreground")
        area = (mass * valid.unsqueeze(2)).sum((-2, -1))
        visible = good & (owned & valid.unsqueeze(2)).any(dim=(-2, -1))
    else:
        area = ((mass >= config.mask_threshold) & valid.unsqueeze(2)).sum((-2, -1))
        visible = (
            good
            & (area > 0)
            & (predictions["visibility_logits"].sigmoid() >= config.visibility_threshold)
        )
    h, w = predictions["mask_logits"].shape[-2:]
    predictions.update(
        entity_centers_3d=centers.masked_fill(~visible[..., None], 0),
        entity_center_valid=visible,
        entity_center_variance=variance.masked_fill(~visible[..., None], 0),
        entity_center_mask_area=(area * (h * w / (mass.shape[-2] * mass.shape[-1]))).round().long(),
    )
