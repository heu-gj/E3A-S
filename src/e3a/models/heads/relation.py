import torch
from torch import Tensor, nn
from torch.nn import functional as F


class EntityRelationHead(nn.Module):
    """Aggregate directed, visibility-weighted entity relations at each observed frame."""

    def __init__(self, dim: int, *, predict_contact: bool = False, pair_bias: bool = False) -> None:
        super().__init__()
        self.receiver = nn.Linear(dim, dim)
        self.sender = nn.Linear(dim, dim)
        self.geometry = nn.Linear(4, dim)
        self.pair_bias = (
            nn.Sequential(nn.Linear(6, dim, bias=False), nn.Tanh(), nn.Linear(dim, 1, bias=False))
            if pair_bias
            else None
        )
        self.score = nn.Linear(dim, 1)
        self.output = nn.LayerNorm(dim)
        self.contact = nn.Linear(dim, 1) if predict_contact else None
        self.contact_outside_slots = nn.Linear(dim, 2) if predict_contact else None

    def forward(
        self,
        entities: Tensor,
        boxes: Tensor,
        visibility_logits: Tensor,
        *,
        motion: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        offsets = boxes.unsqueeze(-3) - boxes.unsqueeze(-2)
        pairs = torch.tanh(
            self.receiver(entities).unsqueeze(-2)
            + self.sender(entities).unsqueeze(-3)
            + self.geometry(offsets)
        )
        slots = boxes.shape[-2]
        neighbors = ~torch.eye(slots, dtype=torch.bool, device=boxes.device)
        scores = self.score(pairs).squeeze(-1)
        if motion is not None and self.pair_bias is not None:
            # Invalid 3D pairs are zero and must contribute exactly zero bias.
            scores = scores + self.pair_bias(motion.to(entities)).squeeze(-1)
        weights = scores.sigmoid() * visibility_logits.sigmoid().unsqueeze(-2) * neighbors
        context = (pairs * weights.unsqueeze(-1)).sum(dim=-2)
        features = self.output(entities + context / weights.sum(dim=-1, keepdim=True).clamp_min(1))
        if self.contact is None:
            return features, None
        contact = self.contact(pairs).squeeze(-1).masked_fill(~neighbors, -torch.inf)
        contact = contact + F.logsigmoid(visibility_logits).unsqueeze(-2)
        return features, torch.cat((contact, self.contact_outside_slots(features)), dim=-1)


class CompactRelationHead(nn.Module):
    """Shared directed affinity for contact and context, without K x K x D messages."""

    def __init__(self, dim: int, *, predict_contact: bool = False, pair_bias: bool = False):
        super().__init__()
        width = max(1, dim // 4)
        self.project = nn.Linear(dim + 4, 3 * width)
        self.mix = nn.Linear(width, dim, bias=False)
        self.scale = width**-0.5
        self.motion = nn.Linear(6, 1, bias=False) if pair_bias else None
        self.output = nn.LayerNorm(dim)
        self.outside = nn.Linear(dim, 2) if predict_contact else None

    def forward(
        self,
        entities: Tensor,
        boxes: Tensor,
        visibility_logits: Tensor,
        *,
        motion: Tensor | None = None,
    ):
        query, key, value = self.project(torch.cat((entities, boxes.to(entities)), dim=-1)).chunk(
            3, dim=-1
        )
        scores = (query @ key.transpose(-1, -2)) * self.scale
        if motion is not None and self.motion is not None:
            scores = scores + self.motion(motion.to(entities)).squeeze(-1)
        diagonal = torch.eye(scores.shape[-1], device=scores.device, dtype=torch.bool)
        scores = scores.masked_fill(diagonal, -torch.inf)
        weights = scores.sigmoid() * visibility_logits.sigmoid().unsqueeze(-2)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1)
        features = self.output(entities + self.mix(weights.to(value) @ value))
        if self.outside is None:
            return features, None
        contact = scores + F.logsigmoid(visibility_logits).unsqueeze(-2)
        return features, torch.cat((contact, self.outside(features)), dim=-1)
