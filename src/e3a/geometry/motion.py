import torch
from torch import Tensor
from torch.nn import functional as F


def window_scale(centers: Tensor, valid: Tensor) -> Tensor:
    """Median valid radius from the first camera per window."""
    centers = centers.float().masked_fill(~valid.unsqueeze(-1), 0)
    radii = centers.detach().norm(dim=-1).masked_fill(~valid, torch.nan)
    scale = radii.flatten(1).nanmedian(dim=1).values.nan_to_num(nan=1.0).clamp_min(1e-6)
    return scale


def pair_features(centers: Tensor, valid: Tensor, timestamps: Tensor) -> Tensor:
    """Directed 3D offsets, distance and closing speed in units of window scale."""
    scale = window_scale(centers, valid)
    points = centers.float().masked_fill(~valid.unsqueeze(-1), 0) / scale[:, None, None, None]
    delta = points.unsqueeze(-3) - points.unsqueeze(-2)
    distance = delta.norm(dim=-1)
    neighbors = ~torch.eye(valid.shape[-1], device=valid.device, dtype=torch.bool)
    pairs = valid.unsqueeze(-1) & valid.unsqueeze(-2) & neighbors
    elapsed = timestamps.diff(dim=1).float()[..., None, None]
    moving = pairs[:, 1:] & pairs[:, :-1] & (elapsed > 0)
    speed = -distance.diff(dim=1) / elapsed.clamp_min(1e-6)
    speed = F.pad(speed.masked_fill(~moving, 0), (0, 0, 0, 0, 1, 0))
    moving = F.pad(moving, (0, 0, 0, 0, 1, 0))
    scalar = torch.stack((distance.tanh(), speed.tanh(), moving.float()), dim=-1)
    features = torch.cat((delta.tanh(), scalar), dim=-1)
    return features.masked_fill(~pairs[..., None], 0)
