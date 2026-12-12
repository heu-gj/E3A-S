import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..config import MemoryConfig
from ..geometry.alignment import GeometryMemory


@dataclass(frozen=True)
class EntityMemory:
    """Episode-local slot state at the last observation cutoff."""

    identity: Tensor
    state: Tensor
    ids: Tensor
    presence: Tensor
    first_seen_sec: Tensor
    last_seen_sec: Tensor
    cutoff_sec: Tensor
    next_id: Tensor
    geometry: GeometryMemory | None = None

    def detach(self) -> "EntityMemory":
        return EntityMemory(
            self.identity.detach(),
            self.state.detach(),
            self.ids,
            self.presence.detach(),
            self.first_seen_sec,
            self.last_seen_sec,
            self.cutoff_sec,
            self.next_id,
            self.geometry,
        )


class EntityMemoryUpdate(nn.Module):
    def __init__(self, backbone_dim: int, dim: int, config: MemoryConfig) -> None:
        super().__init__()
        self.retire_after_sec = (
            config.lost_after_sec if config.retire_after_sec is None else config.retire_after_sec
        )
        if not (
            0 < config.birth_threshold < 1
            and 0 < config.observation_threshold < 1
            and 0 < config.identity_write_rate <= 1
            and 0 < config.lost_after_sec < math.inf
            and config.lost_after_sec <= self.retire_after_sec < math.inf
            and 0 <= config.reid_similarity <= 1
        ):
            raise ValueError("Invalid entity memory thresholds or update rates.")
        self.config = config
        self.appearance = nn.Linear(backbone_dim, dim)
        self.query = nn.Linear(dim, dim)
        self.background = nn.Linear(dim, 1)
        self.read = nn.Linear(2 * dim, dim, bias=False)
        self.state_update = nn.GRUCell(dim, dim)
        self.missing_state = nn.Linear(1, dim, bias=False)
        self.identity_gate = nn.Linear(2 * dim, 1)

    def initial(self, queries: Tensor, timestamps: Tensor) -> EntityMemory:
        batch, slots, _ = queries.shape
        identity = F.normalize(queries, dim=-1)
        times = timestamps.new_full((batch, slots), -torch.inf)
        return EntityMemory(
            identity,
            torch.zeros_like(queries),
            torch.zeros_like(times, dtype=torch.long),
            queries.new_zeros(batch, slots),
            times,
            times,
            times[:, 0],
            torch.ones(batch, device=queries.device, dtype=torch.long),
        )

    def prepare(self, memory: EntityMemory, queries: Tensor, timestamps: Tensor) -> EntityMemory:
        novel = timestamps > memory.cutoff_sec[:, None]
        first = timestamps.masked_fill(~novel, torch.inf).amin(dim=1)
        return self._retire(memory, queries, first, novel.any(dim=1))

    def _retire(
        self, memory: EntityMemory, queries: Tensor, time: Tensor, novel: Tensor
    ) -> EntityMemory:
        expired = (
            novel[:, None]
            & (memory.ids > 0)
            & (time[:, None] - memory.last_seen_sec > self.retire_after_sec)
        )
        geometry = memory.geometry
        if geometry is not None:
            geometry = replace(
                geometry,
                coarse_center_valid=geometry.coarse_center_valid & ~expired,
                fine_center_valid=geometry.fine_center_valid & ~expired,
            )
        return replace(
            memory,
            identity=torch.where(expired[..., None], F.normalize(queries, dim=-1), memory.identity),
            state=memory.state.masked_fill(expired[..., None], 0),
            ids=memory.ids.masked_fill(expired, 0),
            presence=memory.presence.masked_fill(expired, 0),
            first_seen_sec=memory.first_seen_sec.masked_fill(expired, -torch.inf),
            last_seen_sec=memory.last_seen_sec.masked_fill(expired, -torch.inf),
            geometry=geometry,
        )

    def read_tokens(self, memory: EntityMemory, at_sec: Tensor | None = None) -> Tensor:
        cutoff = memory.cutoff_sec if at_sec is None else at_sec
        alive = (memory.ids == 0) | (
            cutoff[:, None] - memory.last_seen_sec <= self.config.lost_after_sec
        )
        evidence = memory.presence if self.training else (memory.ids > 0).to(memory.presence)
        evidence = evidence * alive
        tokens = torch.cat((memory.identity, memory.state), dim=-1).to(self.read.weight.dtype)
        return self.read(tokens) * evidence.unsqueeze(-1)

    def patch_features(self, patches: Tensor) -> Tensor:
        return F.normalize(
            self.appearance(patches.to(self.appearance.weight.dtype)).float(), dim=-1
        )

    def _advance(
        self,
        memory: EntityMemory,
        entities: Tensor,
        appearance: Tensor,
        patches: Tensor,
        background: Tensor,
        visibility: Tensor,
        time: Tensor,
        novel: Tensor,
        queries: Tensor,
        base_assignment: Tensor | None = None,
    ) -> tuple[EntityMemory, Tensor, Tensor, Tensor]:
        memory = self._retire(memory, queries, time, novel)
        vacant = memory.ids == 0
        history = memory.identity.float() @ patches.transpose(1, 2)
        support = memory.presence.unsqueeze(-1)
        if base_assignment is None:
            logits = torch.cat((6 * (appearance + support * history), background), dim=1)
        else:
            expected = (entities.shape[0], entities.shape[1] + 1, patches.shape[1])
            if tuple(base_assignment.shape) != expected:
                raise ValueError(
                    "Shared assignment must have shape "
                    f"{expected}, got {tuple(base_assignment.shape)}."
                )
            foreground = base_assignment[:, :-1] + 2 * appearance + 2 * support * history
            logits = torch.cat((foreground, base_assignment[:, -1:]), dim=1)
        assignments = logits.softmax(dim=1)
        foreground = assignments[:, :-1]
        confidence = visibility.sigmoid() * foreground.amax(dim=-1) * novel[:, None]
        won = F.one_hot(assignments.argmax(dim=1), logits.shape[1]).any(dim=1)[:, :-1]
        affinity = history.gather(-1, foreground.argmax(dim=-1, keepdim=True)).squeeze(-1)
        gap = time[:, None] - memory.last_seen_sec
        continuous = (gap <= self.config.lost_after_sec) | (affinity >= self.config.reid_similarity)
        born = vacant & won & (confidence >= self.config.birth_threshold)
        observed = ~vacant & continuous & won & (confidence >= self.config.observation_threshold)
        confirmed = born | observed
        new_ids = memory.next_id[:, None] + born.long().cumsum(dim=1) - 1
        ids = torch.where(born, new_ids, memory.ids)

        writes = confirmed | vacant if self.training else confirmed
        weight = confidence * writes
        descriptor = F.normalize(foreground @ patches, dim=-1).to(memory.identity)
        gate = self.identity_gate(torch.cat((memory.identity, descriptor), dim=-1))
        gate = gate.squeeze(-1).sigmoid() * weight * self.config.identity_write_rate
        gate = gate.masked_fill(born, 0)
        updated_identity = F.normalize(
            torch.lerp(memory.identity.float(), descriptor.float(), gate.float().unsqueeze(-1)),
            dim=-1,
        ).to(memory.identity)
        identity = torch.where((gate > 0)[..., None], updated_identity, memory.identity)
        identity = torch.where(born[..., None], descriptor, identity)

        horizon = self.config.lost_after_sec
        since_seen = gap.clamp(0, horizon)
        previous_gap = (memory.cutoff_sec[:, None] - memory.last_seen_sec).nan_to_num(nan=0.0)
        elapsed = (since_seen - previous_gap.clamp(0, horizon)).clamp_min(0)
        elapsed = elapsed.masked_fill(vacant | ~novel[:, None], 0).to(memory.state)
        prior = memory.state + self.missing_state(elapsed[..., None]) * support.to(memory.state)
        proposed = self.state_update(
            entities.to(prior).flatten(0, 1), prior.flatten(0, 1)
        ).reshape_as(prior)
        state = torch.lerp(prior, proposed, weight.to(prior).unsqueeze(-1))

        return (
            replace(
                memory,
                identity=identity,
                state=state,
                ids=ids,
                presence=torch.maximum(memory.presence, weight),
                first_seen_sec=torch.where(born, time[:, None], memory.first_seen_sec),
                last_seen_sec=torch.where(confirmed, time[:, None], memory.last_seen_sec),
                cutoff_sec=torch.where(novel, time, memory.cutoff_sec),
                next_id=memory.next_id + born.sum(dim=1),
            ),
            confirmed,
            logits,
            gate,
        )

    def commit(
        self,
        memory: EntityMemory,
        entities: Tensor,
        patches: Tensor,
        visibility: Tensor,
        timestamps: Tensor,
        *,
        initial_queries: Tensor | None = None,
        assignment_logits: Tensor | None = None,
        patch_grid: tuple[int, int] | None = None,
    ) -> tuple[EntityMemory, dict[str, Tensor]]:
        initial_queries = entities[:, 0] if initial_queries is None else initial_queries
        memory = self.prepare(memory, initial_queries, timestamps)
        prior_ids = memory.ids
        base_assignments = None
        if assignment_logits is not None:
            if assignment_logits.ndim != 5 or assignment_logits.shape[:3] != (
                entities.shape[0], entities.shape[1], entities.shape[2] + 1
            ):
                raise ValueError("Shared assignment logits must be [B,T,K+1,H,W].")
            if patch_grid is None or len(patch_grid) != 2 or min(patch_grid) < 1:
                raise ValueError("A positive patch_grid is required with shared assignment logits.")
            if patch_grid[0] * patch_grid[1] != patches.shape[2]:
                raise ValueError("patch_grid must match the VGGT patch-token count.")
            resized = F.interpolate(
                assignment_logits.flatten(0, 1).float(),
                size=patch_grid,
                mode="bilinear",
                align_corners=False,
            )
            base_assignments = resized.flatten(2).unflatten(0, entities.shape[:2])
        elif patch_grid is not None:
            raise ValueError("patch_grid is only valid with shared assignment logits.")
        queries = F.normalize(self.query(entities).float(), dim=-1)
        appearance = torch.einsum("btkd,btpd->btkp", queries, patches)
        background = self.background(patches.to(self.background.weight.dtype)).transpose(-1, -2)
        novel = timestamps > memory.cutoff_sec[:, None]
        observations, frame_ids, patch_logits = [], [], []
        for frame in range(timestamps.shape[1]):
            memory, observed, logits, gate = self._advance(
                memory,
                entities[:, frame],
                appearance[:, frame],
                patches[:, frame],
                background[:, frame],
                visibility[:, frame].float(),
                timestamps[:, frame],
                novel[:, frame],
                initial_queries,
                base_assignments[:, frame] if base_assignments is not None else None,
            )
            observations.append(observed)
            frame_ids.append(memory.ids.masked_fill(~novel[:, frame, None], 0))
            patch_logits.append(logits)
        confirmed = torch.stack(observations, dim=1)
        unseen_sec = memory.cutoff_sec[:, None] - memory.last_seen_sec
        lost = (memory.ids > 0) & (unseen_sec > self.config.lost_after_sec)
        return memory, {
            "entity_ids": memory.ids,
            "entity_frame_ids": torch.stack(frame_ids, dim=1),
            "entity_prior_ids": prior_ids,
            "entity_observed": confirmed,
            "entity_lost": lost,
            "entity_occluded": (memory.ids > 0) & ~lost & ~confirmed[:, -1],
            "entity_state_confidence": memory.presence
            * (-unseen_sec / self.config.lost_after_sec).exp(),
            "entity_first_seen_sec": memory.first_seen_sec,
            "entity_identity_gate": gate,
            "entity_patch_logits": torch.stack(patch_logits, dim=1),
            "identity_patch_features": patches,
            "new_observation_frames": novel,
        }
