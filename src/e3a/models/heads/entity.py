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

    def __init__(
        self,
        entity_dim: int,
        pixel_dim: int,
        *,
        refine: bool = False,
        token_dim: int | None = None,
        quality: bool = False,
    ) -> None:
        super().__init__()
        self.entity_norm = nn.LayerNorm(entity_dim)
        self.mask_embedding = nn.Linear(entity_dim, entity_dim)
        self.pixel_projection = nn.Conv2d(pixel_dim, entity_dim, kernel_size=1)
        self.visibility = nn.Linear(entity_dim, 1)
        self.box = nn.Sequential(
            nn.Linear(entity_dim, entity_dim), nn.GELU(), nn.Linear(entity_dim, 4)
        )
        self.mask_scale = entity_dim**-0.5
        self.quality = (
            nn.Sequential(nn.Linear(entity_dim, 128), nn.GELU(), nn.Linear(128, 1))
            if quality
            else None
        )
        self.patch_decoder = None
        if token_dim:
            # Lift 1/16 patch features onto the 1/4 dense grid. Keep the trained
            # projection and start the new residuals at zero for warm starts.
            self.patch_decoder = nn.Sequential(
                nn.LayerNorm(token_dim), nn.Linear(token_dim, 32 * 16)
            )
            self.fusion = nn.Sequential(
                nn.PixelShuffle(4), nn.GroupNorm(8, 32), nn.GELU(), nn.Conv2d(32, entity_dim, 1)
            )
            self.query_residual = nn.Sequential(
                nn.Linear(entity_dim, entity_dim), nn.GELU(), nn.Linear(entity_dim, entity_dim)
            )
            for projection in (self.fusion[-1], self.query_residual[-1]):
                nn.init.zeros_(projection.weight)
                nn.init.zeros_(projection.bias)
        self.detail = MaskDetail(entity_dim) if refine else None

    def forward(
        self,
        entities: Tensor,
        dense_features: Tensor,
        image_size: tuple[int, int],
        *,
        rgb: Tensor | None = None,
        patch_grid: Tensor | None = None,
    ) -> dict[str, Tensor]:
        batch, frames, slots, _ = entities.shape
        entities = self.entity_norm(entities.to(self.entity_norm.weight.dtype))
        queries = self.mask_embedding(entities).flatten(0, 1)
        pixels = self.pixel_projection(dense_features.flatten(0, 1))
        if self.patch_decoder is not None:
            if patch_grid is None:
                raise ValueError("Multiscale masks require layer 11 patch tokens")
            extra = self.patch_decoder(patch_grid.to(pixels.dtype)).permute(0, 3, 1, 2)
            pixels = pixels + self.fusion(extra)
            queries = queries + self.query_residual(entities).flatten(0, 1)
        masks = torch.einsum("bkd,bdhw->bkhw", queries, pixels) * self.mask_scale
        masks = F.interpolate(masks, size=image_size, mode="bilinear", align_corners=False)

        if self.detail is not None:
            if rgb is None or rgb.shape != (batch, frames, 3, *image_size):
                raise ValueError("Mask refinement requires aligned RGB frames")
            masks = masks + self.detail(entities.flatten(0, 1), pixels, rgb.flatten(0, 1))

        return {
            **(
                {"mask_quality_logits": self.quality(entities).squeeze(-1)}
                if self.quality is not None
                else {}
            ),
            "visibility_logits": self.visibility(entities).squeeze(-1),
            "boxes_cxcywh": self.box(entities).sigmoid(),
            "mask_logits": masks.reshape(batch, frames, slots, *image_size),
        }
