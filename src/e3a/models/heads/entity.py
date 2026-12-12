import torch
from torch import Tensor, nn
from torch.nn import functional as F


class EntityHead(nn.Module):
    """Decode visibility, boxes and RGB-guided masks for each entity slot.

    The coarse query-to-pixel affinity is computed on VGGT-Omega's fused dense
    features. A shared half-resolution refiner then uses local RGB evidence to
    recover boundaries. The final refinement layer is zero-initialized so a
    newly constructed head starts with the original bilinear mask decoder.
    """

    def __init__(self, entity_dim: int, pixel_dim: int, refinement_dim: int = 32) -> None:
        super().__init__()
        if entity_dim < 1 or pixel_dim < 1 or refinement_dim < 8 or refinement_dim % 8:
            raise ValueError("Entity, pixel and refinement dimensions must be positive; refinement_dim must be divisible by 8.")
        self.entity_norm = nn.LayerNorm(entity_dim)
        self.mask_embedding = nn.Linear(entity_dim, entity_dim)
        self.pixel_projection = nn.Conv2d(pixel_dim, entity_dim, kernel_size=1)
        self.visibility = nn.Linear(entity_dim, 1)
        self.box = nn.Sequential(
            nn.Linear(entity_dim, entity_dim), nn.GELU(), nn.Linear(entity_dim, 4)
        )
        self.mask_scale = entity_dim**-0.5

        # One shared refiner is applied to every slot. RGB features are computed
        # once per frame; only the coarse mask channel is slot-specific.
        self.rgb_stem = nn.Sequential(
            nn.Conv2d(3, refinement_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, refinement_dim),
            nn.GELU(),
            nn.Conv2d(refinement_dim, refinement_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, refinement_dim),
            nn.GELU(),
        )
        self.mask_refinement = nn.Sequential(
            nn.Conv2d(refinement_dim + 1, refinement_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, refinement_dim),
            nn.GELU(),
            nn.Conv2d(refinement_dim, 1, kernel_size=1),
        )
        # Preserve the pretrained/current decoder's output at initialization.
        nn.init.zeros_(self.mask_refinement[-1].weight)
        nn.init.zeros_(self.mask_refinement[-1].bias)

    def _refine_masks(
        self, coarse_masks: Tensor, rgb: Tensor, image_size: tuple[int, int]
    ) -> Tensor:
        batch_frames, slots = coarse_masks.shape[:2]
        half_size = (max(1, image_size[0] // 2), max(1, image_size[1] // 2))
        rgb = F.interpolate(rgb.float(), size=image_size, mode="bilinear", align_corners=False)
        rgb_features = self.rgb_stem(rgb)
        rgb_features = F.interpolate(
            rgb_features, size=half_size, mode="bilinear", align_corners=False
        )
        coarse_half = F.interpolate(
            coarse_masks, size=half_size, mode="bilinear", align_corners=False
        )
        shared = rgb_features[:, None].expand(-1, slots, -1, -1, -1)
        refinement_input = torch.cat((shared, coarse_half.unsqueeze(2)), dim=2)
        refinement_input = refinement_input.flatten(0, 1)
        residual = self.mask_refinement(refinement_input).reshape(
            batch_frames, slots, *half_size
        )
        refined = coarse_half + residual
        return F.interpolate(
            refined, size=image_size, mode="bilinear", align_corners=False
        )

    def forward(
        self,
        entities: Tensor,
        dense_features: Tensor,
        image_size: tuple[int, int],
        rgb: Tensor | None = None,
    ) -> dict[str, Tensor]:
        batch, frames, slots, _ = entities.shape
        entities = self.entity_norm(entities.to(self.entity_norm.weight.dtype))
        queries = self.mask_embedding(entities).flatten(0, 1)
        pixels = self.pixel_projection(dense_features.flatten(0, 1))
        masks = torch.einsum("bkd,bdhw->bkhw", queries, pixels) * self.mask_scale

        if rgb is not None:
            if rgb.ndim != 5 or rgb.shape[:3] != (batch, frames, 3):
                raise ValueError("rgb must have shape [batch, frames, 3, height, width].")
            rgb_flat = rgb.flatten(0, 1)
            masks = self._refine_masks(masks, rgb_flat, image_size)
        else:
            # Kept for direct callers and older checkpoints/tests.
            masks = F.interpolate(
                masks, size=image_size, mode="bilinear", align_corners=False
            )

        return {
            "visibility_logits": self.visibility(entities).squeeze(-1),
            "boxes_cxcywh": self.box(entities).sigmoid(),
            "mask_logits": masks.reshape(batch, frames, slots, *image_size),
        }
