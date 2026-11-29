import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...geometry.camera import first_camera_frame, to_world, unproject, valid_camera


class CoarseGeometryHead(nn.Module):
    """Decode relative patch depths and first-camera poses before entity interaction."""

    def __init__(self, token_dim: int) -> None:
        super().__init__()
        self.patch = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, 2))
        self.camera = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, 9))
        nn.init.normal_(self.camera[-1].weight, std=0.001)
        nn.init.zeros_(self.camera[-1].bias)

    def forward(self, tokens: Tensor, patch_start: int, grid: tuple[int, int]) -> dict[str, Tensor]:
        from vggt_omega.utils.pose_enc import encoding_to_camera

        tokens = tokens.to(self.patch[-1].weight.dtype)
        patch = self.patch(tokens[:, :, patch_start:]).float().unflatten(2, grid)
        log_depth, confidence = patch.unbind(dim=-1)
        log_depth = log_depth.clamp(-8, 8)
        log_scale = log_depth.mean(dim=(1, 2, 3), keepdim=True)
        depth = (log_depth - log_scale).exp()

        translation, rotation, fov = self.camera(tokens[:, :, 0]).float().split((3, 4, 2), dim=-1)
        quaternion = F.normalize(rotation + rotation.new_tensor([0.0, 0.0, 0.0, 1.0]), dim=-1)
        pose = torch.cat(
            (translation * (-log_scale.squeeze(-1)).exp(), quaternion, 0.2 + 2.5 * fov.sigmoid()),
            dim=-1,
        )
        extrinsics, intrinsics = encoding_to_camera(pose, grid)
        extrinsics = first_camera_frame(extrinsics)
        points = to_world(unproject(depth, intrinsics), extrinsics)
        valid = valid_camera(intrinsics, extrinsics)[..., None, None] & points.isfinite().all(
            dim=-1
        )
        return {
            "coarse_depth": depth,
            "coarse_confidence_logits": confidence,
            "coarse_camera_from_world": extrinsics,
            "coarse_intrinsics": intrinsics,
            "coarse_points": points,
            "coarse_valid": valid,
        }
