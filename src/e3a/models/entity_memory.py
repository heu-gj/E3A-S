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
        expired = (memory.ids > 0) & (first[:, None] - memory.last_seen_sec > self.retire_after_sec)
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

    def _continuous_observations(self, candidates, similarity, memory, timestamps):
        """Require appearance confirmation after an occlusion, up to the retirement horizon."""
        latest = memory.last_seen_sec
        accepted = []
        for time, visible, affinity in zip(
            timestamps.T, candidates.unbind(1), similarity.unbind(1)
        ):
            gap = time[:, None] - latest
            valid = visible & (
                (memory.ids == 0)
                | (gap <= self.config.lost_after_sec)
                | ((gap <= self.retire_after_sec) & (affinity >= self.config.reid_similarity))
            )
            latest = torch.where(valid, time[:, None], latest)
            accepted.append(valid)
        return torch.stack(accepted, dim=1)

    def commit(
        self,
        memory: EntityMemory,
        entities: Tensor,
        patches: Tensor,
        visibility: Tensor,
        timestamps: Tensor,
        *,
        initial_queries: Tensor | None = None,
    ) -> tuple[EntityMemory, dict[str, Tensor]]:
        memory = self.prepare(
            memory, entities[:, 0] if initial_queries is None else initial_queries, timestamps
        )
        queries = F.normalize(self.query(entities).float(), dim=-1)
        appearance = torch.einsum("btkd,btpd->btkp", queries, patches)
        history = torch.einsum("bkd,btpd->btkp", memory.identity.float(), patches)
        support = memory.presence[:, None, :, None]
        background = self.background(patches.to(self.background.weight.dtype)).transpose(-1, -2)
        logits = torch.cat((6 * (appearance + support * history), background), dim=2)
        assignments = logits.softmax(dim=2)
        foreground = assignments[:, :, :-1]
        evidence = foreground.amax(dim=-1)
        confidence = visibility.float().sigmoid() * evidence
        novel = timestamps > memory.cutoff_sec[:, None]
        confidence = confidence * novel.unsqueeze(-1)
        observations = F.normalize(torch.einsum("btkp,btpd->btkd", foreground, patches), dim=-1)
        winners = F.one_hot(assignments.argmax(dim=2), num_classes=assignments.shape[2])
        wins_patch = winners[..., :-1].any(dim=2)
        observed = (confidence >= self.config.observation_threshold) & wins_patch
        birth_evidence = (confidence >= self.config.birth_threshold) & wins_patch
        best_patch = foreground.argmax(dim=-1, keepdim=True)
        identity_similarity = history.gather(dim=-1, index=best_patch).squeeze(-1)
        continuous = self._continuous_observations(
            observed | birth_evidence, identity_similarity, memory, timestamps
        )
        observed = observed & continuous
        birth_evidence = birth_evidence & continuous
        births = (memory.ids == 0) & birth_evidence.any(dim=1)
        new_ids = memory.next_id[:, None] + births.long().cumsum(dim=1) - 1
        ids = torch.where(births, new_ids, memory.ids)

        writes = observed | birth_evidence
        # Unallocated slots use soft evidence during training to learn discovery.
        if self.training:
            writes = writes | (memory.ids[:, None] == 0)
        weights = confidence * writes
        descriptor = F.normalize((observations * weights.unsqueeze(-1)).sum(dim=1), dim=-1)
        gate = self.identity_gate(
            torch.cat((memory.identity, descriptor.to(memory.identity)), dim=-1)
        )
        gate = gate.squeeze(-1).sigmoid() * weights.amax(dim=1) * self.config.identity_write_rate
        if not self.training:
            gate = gate * (ids > 0)
        gate = gate.masked_fill(births, 0)
        identity = F.normalize(
            torch.lerp(memory.identity.float(), descriptor.float(), gate.float().unsqueeze(-1)),
            dim=-1,
        )
        identity = torch.where((gate > 0).unsqueeze(-1), identity, memory.identity)
        identity = torch.where(births.unsqueeze(-1), descriptor, identity).to(memory.identity.dtype)

        state_weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        state_observation = (entities * state_weights.unsqueeze(-1)).sum(dim=1).to(memory.state)
        elapsed = (timestamps[:, -1] - memory.cutoff_sec).nan_to_num(posinf=0)
        elapsed = elapsed.clamp(max=self.config.lost_after_sec).to(memory.state)
        prior = memory.state + self.missing_state(elapsed[:, None, None]) * support.squeeze(1).to(
            memory.state
        )
        proposed = self.state_update(
            state_observation.flatten(0, 1), prior.flatten(0, 1)
        ).reshape_as(prior)
        state_gate = weights.amax(dim=1)
        if not self.training:
            state_gate = state_gate * (ids > 0)
        state = torch.lerp(prior, proposed, state_gate.to(prior).unsqueeze(-1))

        time_grid = timestamps.unsqueeze(-1)
        confirmed = (observed | (births[:, None] & birth_evidence)) & (ids[:, None] > 0)
        first_seen = time_grid.masked_fill(~birth_evidence, torch.inf).amin(dim=1)
        first_seen = torch.where(births, first_seen, memory.first_seen_sec)
        confirmed &= time_grid >= first_seen[:, None]
        last_seen = torch.maximum(
            memory.last_seen_sec, time_grid.masked_fill(~confirmed, -torch.inf).amax(dim=1)
        )
        presence = torch.maximum(memory.presence, weights.amax(dim=1))
        cutoff = timestamps[:, -1]
        unseen_sec = cutoff[:, None] - last_seen
        lost = (ids > 0) & (unseen_sec > self.config.lost_after_sec)
        updated = EntityMemory(
            identity,
            state,
            ids,
            presence,
            first_seen,
            last_seen,
            cutoff,
            memory.next_id + births.sum(dim=1),
        )
        return updated, {
            "entity_ids": ids,
            "entity_prior_ids": memory.ids,
            "entity_observed": confirmed,
            "entity_lost": lost,
            "entity_occluded": (ids > 0) & ~lost & ~confirmed[:, -1],
            "entity_state_confidence": presence * (-unseen_sec / self.config.lost_after_sec).exp(),
            "entity_first_seen_sec": first_seen,
            "entity_identity_gate": gate,
            "entity_patch_logits": logits,
            "identity_patch_features": patches,
            "new_observation_frames": novel,
        }
