import torch
from torch import Tensor, nn
from torch.nn import functional as F


class MaskDetail(nn.Module):
    """Predict four subpixel residuals per half-resolution location and query."""

    def __init__(self, entity_dim: int):
        super().__init__()
        # Pack all four RGB samples so even a one-pixel edge reaches the decoder.
        self.rgb = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(12, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.context = nn.Conv2d(entity_dim, 32, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, 1),
        )
        self.query = nn.Linear(entity_dim, 16)
        nn.init.normal_(self.query.weight, std=0.001)
        nn.init.zeros_(self.query.bias)

    def forward(self, entities: Tensor, pixels: Tensor, rgb: Tensor) -> Tensor:
        detail = self.rgb(rgb.to(self.rgb[1].weight))
        context = F.interpolate(
            self.context(pixels), size=detail.shape[-2:], mode="bilinear", align_corners=False
        )
        features = self.fuse(torch.cat((detail, context), dim=1)).unflatten(1, (16, 4))
        residual = torch.einsum("bkd,bdshw->bkshw", self.query(entities), features)
        return F.pixel_shuffle(residual.flatten(1, 2), 2) * 0.25


class EntityHead(nn.Module):
    """Decode one visibility logit, box and mask per entity and frame."""

    def __init__(self, entity_dim: int, pixel_dim: int, *, refine: bool = False) -> None:
        super().__init__()
        self.entity_norm = nn.LayerNorm(entity_dim)
        self.mask_embedding = nn.Linear(entity_dim, entity_dim)
        self.pixel_projection = nn.Conv2d(pixel_dim, entity_dim, kernel_size=1)
        self.visibility = nn.Linear(entity_dim, 1)
        self.box = nn.Sequential(
            nn.Linear(entity_dim, entity_dim), nn.GELU(), nn.Linear(entity_dim, 4)
        )
        self.mask_scale = entity_dim**-0.5
        self.detail = MaskDetail(entity_dim) if refine else None

    def forward(
        self,
        entities: Tensor,
        dense_features: Tensor,
        image_size: tuple[int, int],
        *,
        rgb: Tensor | None = None,
    ) -> dict[str, Tensor]:
        batch, frames, slots, _ = entities.shape
        entities = self.entity_norm(entities.to(self.entity_norm.weight.dtype))
        queries = self.mask_embedding(entities).flatten(0, 1)
        pixels = self.pixel_projection(dense_features.flatten(0, 1))
        masks = torch.einsum("bkd,bdhw->bkhw", queries, pixels) * self.mask_scale
        masks = F.interpolate(masks, size=image_size, mode="bilinear", align_corners=False)

        if self.detail is not None:
            if rgb is None or rgb.shape != (batch, frames, 3, *image_size):
                raise ValueError("Mask refinement requires aligned RGB frames")
            masks = masks + self.detail(entities.flatten(0, 1), pixels, rgb.flatten(0, 1))

        return {
            "visibility_logits": self.visibility(entities).squeeze(-1),
            "boxes_cxcywh": self.box(entities).sigmoid(),
            "mask_logits": masks.reshape(batch, frames, slots, *image_size),
        }
