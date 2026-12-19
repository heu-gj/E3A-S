import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..config import GeometryConfig
from ..geometry.alignment import GeometryMemory, Similarity


@torch.no_grad()
def spatial_prior(logits: Tensor, hands: int, focus: float, competition: float) -> Tensor:
    """Patch log-bias [BT,Q,P]. Flat or empty evidence leaves global reads intact.

    Use a detached prior so downstream losses cannot shrink the supervised
    support to shortcut the coarse mask task. Never forbid a patch outright.
    """
    scores = logits.flatten(0, 1).float()

    def local_bias(prob):
        # Allow one neighboring patch for boundary recovery. Normalize relative
        # to the peak so uniform maps do not push attention onto registers.
        nearby = F.max_pool2d(prob, 3, stride=1, padding=1)
        logp = (0.1 + 0.9 * nearby).log()
        return logp - logp.amax((-2, -1), keepdim=True)

    bias = focus * local_bias(scores.sigmoid()) if focus else torch.zeros_like(scores)
    if competition:
        objects = scores[:, hands:]
        # The fixed zero logit is a background option. Hands do not compete.
        owners = torch.cat((objects, torch.zeros_like(objects[:, :1])), dim=1).softmax(1)
        bias[:, hands:] += competition * local_bias(owners[:, :-1])
    return bias.flatten(2)


class EntityInteraction(nn.Module):
    """Read patch and scene tokens, then write entity context to the scene registers."""

    def __init__(
        self, backbone_dim: int, entity_dim: int, num_heads: int, *, temporal: bool = False
    ) -> None:
        super().__init__()
        self.project_context = nn.Sequential(
            nn.LayerNorm(backbone_dim), nn.Linear(backbone_dim, entity_dim)
        )
        self.read_norm = nn.LayerNorm(entity_dim)
        self.read_attention = nn.MultiheadAttention(entity_dim, num_heads, batch_first=True)
        self.entity_norm = nn.LayerNorm(entity_dim)
        self.entity_attention = nn.MultiheadAttention(entity_dim, num_heads, batch_first=True)
        self.write_norm = nn.LayerNorm(entity_dim)
        self.write_attention = nn.MultiheadAttention(entity_dim, num_heads, batch_first=True)
        self.project_update = nn.Linear(entity_dim, backbone_dim)
        self.write_gate = nn.Parameter(torch.tensor(0.01))
        self.temporal = (
            nn.TransformerEncoderLayer(
                entity_dim,
                num_heads,
                4 * entity_dim,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            if temporal
            else None
        )

    def forward(
        self,
        tokens: Tensor,
        entities: Tensor,
        patch_token_start: int,
        *,
        write_scene_registers: bool,
        geometry: dict[str, Tensor] | None = None,
        geometry_config: GeometryConfig | None = None,
        previous: GeometryMemory | None = None,
        alignment: Similarity | None = None,
        coarse_grid: tuple[int, int] | None = None,
        patch_bias: Tensor | None = None,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
        context = self.project_context(tokens[:, :, 1:]).flatten(0, 1)
        flat_entities = entities.flatten(0, 1)
        queries = self.read_norm(flat_entities)
        attention_bias = None
        if geometry is not None:
            patch_context = context[:, patch_token_start - 1 :]
            affinity = F.normalize(queries.float(), dim=-1) @ F.normalize(
                patch_context.float(), dim=-1
            ).transpose(-1, -2)
            points = geometry["coarse_points"].flatten(2, 3)
            confidence = geometry["coarse_confidence_logits"].sigmoid().flatten(2).nan_to_num()
            valid = geometry["coarse_valid"].flatten(2) & (
                confidence >= geometry_config.min_patch_confidence
            )
            clean_points = points.masked_fill(~valid[..., None], 0)
            weights = (6 * affinity).softmax(dim=-1).unflatten(0, points.shape[:2])
            weights = weights * (confidence * valid).unsqueeze(2)
            centers = (weights @ clean_points) / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            distance = (clean_points.unsqueeze(2) - centers.unsqueeze(3)).norm(dim=-1).tanh()
            if alignment is not None:
                mapped = alignment.apply(clean_points)
                history = (
                    (mapped.unsqueeze(2) - previous.coarse_centers[:, None, :, None])
                    .norm(dim=-1)
                    .tanh()
                )
                history_valid = alignment.valid[:, None] & previous.coarse_center_valid
                distance = distance + history * history_valid[:, None, :, None]
            bias = (
                -geometry_config.attention_strength * distance * (confidence * valid).unsqueeze(2)
            )
            bias = bias.flatten(0, 1)
            patch_bias = bias if patch_bias is None else bias + patch_bias
        if patch_bias is not None:
            bias = F.pad(patch_bias, (patch_token_start - 1, 0)).to(queries.dtype)
            attention_bias = bias.repeat_interleave(self.read_attention.num_heads, dim=0)
        observed, _ = self.read_attention(
            queries, context, context, attn_mask=attention_bias, need_weights=False
        )
        flat_entities = flat_entities + observed
        normalized = self.entity_norm(flat_entities)
        interaction, _ = self.entity_attention(
            normalized, normalized, normalized, need_weights=False
        )
        entities = (flat_entities + interaction).reshape_as(entities)

        if self.temporal is not None and entities.shape[1] > 1:
            # [B,T,K,D] -> [B*K,T,D]. Every slot can use its own full observed
            # history, including evidence for a target hidden at the cutoff.
            tracks = entities.transpose(1, 2)
            updated = self.temporal(tracks.flatten(0, 1))
            entities = updated.reshape_as(tracks).transpose(1, 2)

        if coarse_grid is not None:
            # Reuse projected image patches and updated queries. No second
            # decoder, register pixels, or additional attention pass.
            patches = context[:, patch_token_start - 1 :]
            q = self.entity_norm(entities.flatten(0, 1))
            logits = (q @ patches.transpose(1, 2)) * q.shape[-1] ** -0.5
            coarse = logits.unflatten(0, entities.shape[:2]).unflatten(-1, coarse_grid)
        if not write_scene_registers:
            return (tokens, entities, coarse) if coarse_grid is not None else (tokens, entities)

        normalized = self.write_norm(entities.flatten(0, 1))
        register_context = context[:, : patch_token_start - 1]
        update, _ = self.write_attention(
            register_context, normalized, normalized, need_weights=False
        )
        registers = tokens[:, :, 1:patch_token_start]
        update = self.project_update(update).reshape_as(registers)
        registers = registers + (self.write_gate * update).to(registers.dtype)
        tokens = torch.cat((tokens[:, :, :1], registers, tokens[:, :, patch_token_start:]), dim=2)
        return (tokens, entities, coarse) if coarse_grid is not None else (tokens, entities)
