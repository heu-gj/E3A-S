import torch
from torch import Tensor, nn
from torch.nn import functional as F


class EntityHead(nn.Module):
    """Decode one visibility logit, box and mask per entity and frame."""

    def __init__(self, entity_dim: int, pixel_dim: int) -> None:
        super().__init__()
        self.entity_norm = nn.LayerNorm(entity_dim)
        self.mask_embedding = nn.Linear(entity_dim, entity_dim)
        self.pixel_projection = nn.Conv2d(pixel_dim, entity_dim, kernel_size=1)
        self.visibility = nn.Linear(entity_dim, 1)
        self.box = nn.Sequential(
            nn.Linear(entity_dim, entity_dim), nn.GELU(), nn.Linear(entity_dim, 4)
        )
        self.mask_scale = entity_dim**-0.5

    def forward(
        self, entities: Tensor, dense_features: Tensor, image_size: tuple[int, int]
    ) -> dict[str, Tensor]:
        batch, frames, slots, _ = entities.shape
        entities = self.entity_norm(entities.to(self.entity_norm.weight.dtype))
        queries = self.mask_embedding(entities).flatten(0, 1)
        pixels = self.pixel_projection(dense_features.flatten(0, 1))
        masks = torch.einsum("bkd,bdhw->bkhw", queries, pixels) * self.mask_scale
        masks = F.interpolate(masks, size=image_size, mode="bilinear", align_corners=False)

        return {
            "visibility_logits": self.visibility(entities).squeeze(-1),
            "boxes_cxcywh": self.box(entities).sigmoid(),
            "mask_logits": masks.reshape(batch, frames, slots, *image_size),
        }
