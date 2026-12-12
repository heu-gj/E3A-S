import torch
from torch import Tensor, nn
from torch.nn import functional as F


class MaskRefinementBlock(nn.Module):
    """Refine competitive entity/background logits with RGB boundary cues."""

    def __init__(self, num_classes: int, hidden_dim: int = 16) -> None:
        super().__init__()
        self.input = nn.Conv2d(num_classes + 3, hidden_dim, kernel_size=1)
        self.norm = nn.GroupNorm(4, hidden_dim)
        self.depthwise = nn.Conv2d(
            hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim
        )
        self.output = nn.Conv2d(hidden_dim, num_classes, kernel_size=1)
        nn.init.normal_(self.output.weight, std=1e-3)
        nn.init.zeros_(self.output.bias)

    def forward(self, assignment_logits: Tensor, rgb: Tensor) -> Tensor:
        image = F.interpolate(
            rgb, size=assignment_logits.shape[-2:], mode="bilinear", align_corners=False
        )
        features = torch.cat((assignment_logits, image), dim=1)
        features = F.gelu(self.norm(self.input(features)))
        features = F.gelu(self.depthwise(features))
        return assignment_logits + self.output(features)


class EntityHead(nn.Module):
    """Discover spatial entity proposals and decode competitive, refined instance masks."""

    def __init__(self, entity_dim: int, pixel_dim: int, num_queries: int = 16) -> None:
        super().__init__()
        if num_queries < 1:
            raise ValueError("num_queries must be positive.")
        self.num_queries = num_queries
        self.entity_norm = nn.LayerNorm(entity_dim)
        self.mask_embedding = nn.Linear(entity_dim, entity_dim)
        self.pixel_projection = nn.Conv2d(pixel_dim, entity_dim, kernel_size=1)
        self.background_projection = nn.Conv2d(entity_dim, 1, kernel_size=1)
        nn.init.zeros_(self.background_projection.weight)
        nn.init.zeros_(self.background_projection.bias)
        self.proposal_score = nn.Conv2d(pixel_dim, 1, kernel_size=1)
        self.proposal_projection = nn.Conv2d(pixel_dim, entity_dim, kernel_size=1)
        self.proposal_norm = nn.LayerNorm(entity_dim)
        self.proposal_gate = nn.Parameter(torch.tensor(0.05))
        self.refine_half = MaskRefinementBlock(num_queries + 1)
        self.refine_full = MaskRefinementBlock(num_queries + 1)
        self.visibility = nn.Linear(entity_dim, 1)
        self.box = nn.Sequential(
            nn.Linear(entity_dim, entity_dim), nn.GELU(), nn.Linear(entity_dim, 4)
        )
        self.mask_scale = entity_dim**-0.5

    def seed_entities(
        self,
        entities: Tensor,
        dense_features: Tensor,
        *,
        slot_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Seed vacant query slots from distinct high-scoring spatial locations."""
        batch, frames, _, height, width = dense_features.shape
        if entities.shape[:3] != (batch, frames, self.num_queries):
            raise ValueError("Entity query shape does not match dense feature frames or slots.")
        if slot_mask is None:
            slot_mask = torch.ones(
                batch, self.num_queries, dtype=torch.bool, device=entities.device
            )
        elif slot_mask.shape != (batch, self.num_queries):
            raise ValueError("slot_mask must have shape [B,K].")
        else:
            slot_mask = slot_mask.to(device=entities.device, dtype=torch.bool)

        features = dense_features.flatten(0, 1)
        proposal_logits = self.proposal_score(features)
        local_maxima = proposal_logits >= (
            F.max_pool2d(proposal_logits, kernel_size=3, stride=1, padding=1) - 1e-6
        )
        peak_counts = local_maxima.flatten(1).sum(dim=-1)
        candidate_scores = proposal_logits.flatten(1).masked_fill(
            ~local_maxima.flatten(1), -torch.inf
        )
        count = min(self.num_queries, height * width)
        indices = candidate_scores.topk(count, dim=-1).indices

        proposal_features = self.proposal_projection(features).flatten(2).transpose(1, 2)
        proposals = proposal_features.gather(
            1, indices[..., None].expand(-1, -1, proposal_features.shape[-1])
        )
        proposals = self.proposal_norm(proposals)

        seed_slots = slot_mask[:, None, :].expand(batch, frames, self.num_queries).flatten(0, 1)
        slot_rank = seed_slots.long().cumsum(dim=-1) - 1
        seed_valid = seed_slots & (slot_rank < count) & (slot_rank < peak_counts[:, None])
        selected = proposals.gather(
            1, slot_rank.clamp(min=0, max=count - 1)[..., None].expand(
                -1, -1, proposals.shape[-1]
            )
        )
        updates = selected * seed_valid[..., None].to(selected)
        seeded = entities.flatten(0, 1) + self.proposal_gate.tanh() * updates.to(entities)
        return seeded.reshape_as(entities), proposal_logits.reshape(batch, frames, height, width)

    def forward(
        self,
        entities: Tensor,
        dense_features: Tensor,
        image_size: tuple[int, int],
        *,
        rgb: Tensor | None = None,
        proposal_logits: Tensor | None = None,
    ) -> dict[str, Tensor]:
        batch, frames, slots, _ = entities.shape
        if slots != self.num_queries:
            raise ValueError(f"Expected {self.num_queries} entity queries, got {slots}.")
        if dense_features.shape[:2] != (batch, frames):
            raise ValueError("Dense features must match the entity batch and frame dimensions.")

        entities = self.entity_norm(entities.to(self.entity_norm.weight.dtype))
        queries = self.mask_embedding(entities).flatten(0, 1)
        pixels = self.pixel_projection(dense_features.flatten(0, 1))
        foreground_logits = torch.einsum("bkd,bdhw->bkhw", queries, pixels) * self.mask_scale
        background_logits = self.background_projection(pixels)
        assignment_logits = torch.cat((foreground_logits, background_logits), dim=1)

        if proposal_logits is None:
            proposal_logits = self.proposal_score(dense_features.flatten(0, 1)).reshape(
                batch, frames, *dense_features.shape[-2:]
            )

        if rgb is None:
            refined = F.interpolate(
                assignment_logits, size=image_size, mode="bilinear", align_corners=False
            )
        else:
            if rgb.shape[:3] != (batch, frames, 3) or tuple(rgb.shape[-2:]) != tuple(image_size):
                raise ValueError(
                    "RGB must match the entity batch, frames, channels, and image size."
                )
            image = rgb.flatten(0, 1).to(dtype=assignment_logits.dtype)
            half_size = (max(1, image_size[0] // 2), max(1, image_size[1] // 2))
            half = F.interpolate(
                assignment_logits, size=half_size, mode="bilinear", align_corners=False
            )
            half = self.refine_half(half, image)
            refined = F.interpolate(
                half, size=image_size, mode="bilinear", align_corners=False
            )
            refined = self.refine_full(refined, image)

        probabilities = refined.softmax(dim=1)[:, :-1]
        masks = torch.logit(probabilities.clamp(min=1e-6, max=1 - 1e-6))
        return {
            "visibility_logits": self.visibility(entities).squeeze(-1),
            "boxes_cxcywh": self.box(entities).sigmoid(),
            "mask_logits": masks.reshape(batch, frames, slots, *image_size),
            "entity_assignment_logits": assignment_logits.reshape(
                batch, frames, slots + 1, *assignment_logits.shape[-2:]
            ),
            "proposal_logits": proposal_logits,
        }
