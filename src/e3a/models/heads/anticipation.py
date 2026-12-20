import torch
from torch import Tensor, nn


class LastFrameReadout(nn.Module):
    """The last observation conditions the query, never the set of candidates."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.query = nn.Parameter(torch.empty(1, 1, dim))
        nn.init.normal_(self.query, std=0.02)
        self.norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, relations: Tensor, reliability: Tensor) -> Tensor:
        batch, _, slots, dim = relations.shape
        history = self.norm(relations).transpose(1, 2).flatten(0, 1)
        confidence = reliability.transpose(1, 2).flatten(0, 1)
        # When occluded, fall back to a learned query over the earlier observations.
        query = self.query + history[:, -1:] * confidence[:, -1:, None]
        available = confidence > 0
        bias = confidence.float().clamp_min(1e-6).log().masked_fill(~available, -torch.inf)
        empty = ~available.any(-1, keepdim=True)
        bias = bias.masked_fill(empty, 0)
        read, _ = self.attention(
            query, history, history, key_padding_mask=bias.to(history), need_weights=False
        )
        return read.squeeze(1).masked_fill(empty, 0).reshape(batch, slots, dim)


class AnticipationHead(nn.Module):
    """Predict the next interaction from observed entity relations and an unlocalized option."""

    def __init__(
        self,
        dim: int,
        num_actions: int,
        horizon_sec: float,
        num_nouns: int = 0,
        *,
        readout_heads: int = 0,
        hand_slots: int = 0,
        visibility_threshold: float = 0.5,
        interaction_pointer: bool = False,
    ) -> None:
        super().__init__()
        self.horizon_sec = horizon_sec
        self.hand_slots = hand_slots
        self.visibility_threshold = visibility_threshold
        self.readout = LastFrameReadout(dim, readout_heads) if readout_heads else None
        self.temporal_score = nn.Linear(dim, 1) if not readout_heads else None
        self.scene_context = nn.Linear(dim, dim)
        self.event = nn.Linear(dim, 1)
        self.target = nn.Linear(dim, 1)
        # One dynamic interaction query per window. No additional mask or target ID.
        self.pointer = (
            nn.Linear((1 + hand_slots) * dim, dim, bias=False) if interaction_pointer else None
        )
        if self.pointer is not None:
            nn.init.zeros_(self.pointer.weight)
        self.verb = nn.Linear(dim, num_actions)
        self.onset = nn.Linear(dim, num_actions)
        self.noun = nn.Linear(dim, num_nouns) if num_nouns else None

    def forward(
        self,
        relations: Tensor,
        visibility_logits: Tensor,
        target_presence: Tensor | None = None,
        *,
        frame_valid: Tensor | None = None,
        temporal_context: Tensor | None = None,
    ) -> dict[str, Tensor]:
        reliability = visibility_logits.sigmoid()
        if frame_valid is not None:
            reliability = reliability.masked_fill(~frame_valid, 0)
        if self.readout is not None:
            entities = self.readout(relations, reliability)
        else:
            scores = self.temporal_score(relations).squeeze(-1) + reliability.clamp_min(1e-6).log()
            if frame_valid is not None:
                scores = scores.masked_fill(~frame_valid, -torch.inf)
                scores = scores.masked_fill(~frame_valid.any(dim=1, keepdim=True), 0)
            time_weights = scores.softmax(dim=1)
            if frame_valid is not None:
                time_weights = time_weights.masked_fill(~frame_valid, 0)
            entities = (relations * time_weights.unsqueeze(-1)).sum(dim=1)
        if temporal_context is not None:
            if frame_valid is not None:
                temporal_context = temporal_context.masked_fill(
                    ~frame_valid.any(dim=1)[..., None], 0
                )
            entities = entities + temporal_context
        presence = reliability.amax(dim=1)
        pooled = (entities * presence.unsqueeze(-1)).sum(dim=1)
        pooled = pooled / presence.sum(dim=1, keepdim=True).clamp_min(1e-6)
        scene = self.scene_context(pooled)
        candidates = torch.cat((entities, scene.unsqueeze(1)), dim=1)
        targets = self.target(candidates).squeeze(-1)
        if self.pointer is not None:
            # Keep left and right distinguishable through the dedicated slot embeddings.
            hands = entities[:, : self.hand_slots] * presence[:, : self.hand_slots, None]
            context = torch.cat((scene, hands.flatten(1)), dim=-1)
            query = self.pointer(torch.nn.functional.layer_norm(context, (context.shape[-1],)))
            keys = torch.nn.functional.layer_norm(candidates, (candidates.shape[-1],))
            targets = targets + (keys * query[:, None]).sum(-1) / query.shape[-1] ** 0.5
        if self.readout is not None and target_presence is None:
            # Window-wide support allows objects that disappeared before the last frame.
            target_presence = presence
            if not self.training:
                target_presence = presence.masked_fill(presence < self.visibility_threshold, 0)
        if target_presence is not None:
            foreground = targets[:, :-1] + target_presence.float().clamp_min(1e-6).log()
            if not self.training:
                foreground = foreground.masked_fill(target_presence == 0, -torch.inf)
            targets = torch.cat((foreground, targets[:, -1:]), dim=1)
        if self.hand_slots:
            # Preserve slot indices and the final unlocalized option in train and eval.
            targets = targets.masked_fill(
                torch.arange(targets.shape[-1], device=targets.device) < self.hand_slots, -torch.inf
            )
        predictions = {
            "future_event_logits": self.event(scene).squeeze(-1),
            "future_target_logits": targets,
            "future_verb_logits": self.verb(candidates),
            "future_onset_sec": self.onset(candidates).sigmoid() * self.horizon_sec,
        }
        if self.noun is not None:
            predictions["future_noun_logits"] = self.noun(candidates)
        return predictions


def future_log_joint(
    predictions: dict[str, Tensor], verb_indices: tuple[int, ...] | None = None
) -> Tensor:
    """Log P(target, verb | future event). The last target is unlocalized."""
    targets = predictions["future_target_logits"].float().log_softmax(dim=-1)
    logits = predictions["future_verb_logits"].float()
    if verb_indices is not None and len(verb_indices) != logits.shape[-1]:
        valid = torch.zeros(logits.shape[-1], device=logits.device, dtype=torch.bool)
        valid[list(verb_indices)] = True
        logits = logits.masked_fill(~valid, -torch.inf)
    verbs = logits.log_softmax(dim=-1)
    return targets.unsqueeze(-1) + verbs
