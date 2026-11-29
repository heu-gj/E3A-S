import torch
from torch import Tensor


def unproject(depth: Tensor, intrinsics: Tensor) -> Tensor:
    """Unproject camera-z depth at pixel centers in the VGGT-Ω convention."""
    height, width = depth.shape[-2:]
    x = torch.arange(width, device=depth.device, dtype=depth.dtype) + 0.5
    y = torch.arange(height, device=depth.device, dtype=depth.dtype) + 0.5
    fx = intrinsics[..., 0, 0, None, None].clamp_min(1e-6)
    fy = intrinsics[..., 1, 1, None, None].clamp_min(1e-6)
    x = (x - intrinsics[..., 0, 2, None, None]) * depth / fx
    y = (y[:, None] - intrinsics[..., 1, 2, None, None]) * depth / fy
    return torch.stack((x, y, depth), dim=-1)


def to_world(points: Tensor, camera_from_world: Tensor) -> Tensor:
    rotation, translation = camera_from_world[..., :3], camera_from_world[..., 3]
    offset = translation.reshape(*translation.shape[:2], *([1] * (points.ndim - 3)), 3)
    return torch.einsum("bt...i,btij->bt...j", points - offset, rotation)


def first_camera_frame(camera_from_world: Tensor) -> Tensor:
    rotation = camera_from_world[..., :3]
    relative = rotation @ rotation[:, :1].transpose(-1, -2)
    translation = camera_from_world[..., 3:] - relative @ camera_from_world[:, :1, :, 3:]
    return torch.cat((relative, translation), dim=-1)


def valid_camera(intrinsics: Tensor, camera_from_world: Tensor) -> Tensor:
    return (
        intrinsics.isfinite().all(dim=(-1, -2))
        & camera_from_world.isfinite().all(dim=(-1, -2))
        & (intrinsics[..., 0, 0] > 0)
        & (intrinsics[..., 1, 1] > 0)
    )


def resize_intrinsics(
    intrinsics: Tensor, source: tuple[int, int], target: tuple[int, int]
) -> Tensor:
    scale = intrinsics.new_tensor([target[1] / source[1], target[0] / source[0], 1.0])
    return intrinsics * scale[:, None]
