from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from inspect import getfile
from pathlib import Path

import torch
from torch import Tensor, nn

_UPSTREAM_SOURCE = Path(__file__).resolve().parents[4] / "third_party/vggt-omega"
_INSTALL_HINT = (
    "Install the local VGGT-Ω source with `python -m pip install -e third_party/vggt-omega`."
)


@dataclass(frozen=True)
class VGGTOmegaFeatures:
    tokens_by_layer: dict[int, Tensor]
    patch_token_start: int


class VGGTOmegaBackbone(nn.Module):
    """Run the original VGGT-Ω model and expose its geometry and cached tokens."""

    def __init__(
        self, checkpoint: str | Path | None = None, *, autocast: bool = False, embed_dim: int = 1024
    ) -> None:
        super().__init__()
        try:
            from vggt_omega.models import VGGTOmega
        except ModuleNotFoundError as error:
            if error.name != "vggt_omega":
                raise
            raise ImportError(_INSTALL_HINT) from error

        source = Path(getfile(VGGTOmega)).resolve()
        if _UPSTREAM_SOURCE.is_dir() and not source.is_relative_to(_UPSTREAM_SOURCE.resolve()):
            raise ImportError(f"VGGT-Ω was imported from {source}. {_INSTALL_HINT}")

        weight_path = Path(checkpoint).expanduser() if checkpoint is not None else None
        if weight_path is not None and not weight_path.is_file():
            raise FileNotFoundError(f"VGGT-Ω checkpoint not found: {weight_path}")
        if embed_dim < 64 or embed_dim % 64:
            raise ValueError("backbone_embed_dim must be a positive multiple of 64.")
        self.model = VGGTOmega(autocast=autocast, embed_dim=embed_dim)
        if weight_path is not None:
            state_dict = torch.load(weight_path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state_dict, strict=True)

    @property
    def token_dim(self) -> int:
        return self.model.aggregator.camera_token.shape[-1]

    @property
    def pixel_dim(self) -> int:
        return self.model.dense_head.feature_dim

    @property
    def patch_size(self) -> int:
        return self.model.aggregator.patch_size

    def forward(
        self,
        rgb: Tensor,
        *,
        token_interaction: Callable[[int, Tensor, int], Tensor] | None = None,
        return_features: bool = False,
        return_dense_features: bool = False,
    ) -> tuple[dict[str, Tensor], VGGTOmegaFeatures | None]:
        from vggt_omega.utils.pose_enc import encoding_to_camera

        if rgb.ndim != 5 or rgb.shape[2] != 3 or min(rgb.shape) == 0:
            raise ValueError(f"VGGT-Ω expects non-empty [B,T,3,H,W] RGB, got {tuple(rgb.shape)}.")
        if not rgb.is_floating_point():
            raise TypeError("VGGT-Ω expects floating-point RGB in [0, 1].")
        patch_size = self.model.aggregator.patch_size
        if any(size % patch_size for size in rgb.shape[-2:]):
            raise ValueError(f"RGB height and width must be multiples of {patch_size}.")

        rgb = rgb.contiguous()
        features = None
        hook = nullcontext()
        if return_features:
            # Give this call its own input identity for the temporary hook.
            rgb = rgb.view_as(rgb)

            def capture_tokens(_module, inputs, output) -> None:
                nonlocal features
                if inputs[0] is rgb:
                    tokens, patch_token_start = output
                    features = VGGTOmegaFeatures(
                        {layer: value for layer, value in enumerate(tokens) if value is not None},
                        patch_token_start,
                    )

            hook = self.model.aggregator.register_forward_hook(capture_tokens)

        with hook:
            predictions = self.model(
                rgb,
                token_interaction=token_interaction,
                return_dense_features=return_dense_features,
            )

        camera_from_world, intrinsics = encoding_to_camera(predictions["pose_enc"], rgb.shape[-2:])
        predictions.pop("images", None)
        predictions.update(camera_from_world=camera_from_world, intrinsics=intrinsics)
        return predictions, features
