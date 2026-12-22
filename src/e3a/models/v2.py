"""Window-level slots with shared pixel features and iterative mask readout."""

import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def resolve_instances(
    logits,
    visibility,
    threshold=0.5,
    *,
    ownership=False,
    pixel_only=False,
    trace=None,
    duplicate_iou=0.7,
):
    """Resolve confident visible surfaces only. Inputs are B,T,Q,H,W and B,T,Q."""
    outputs, scores = [], []
    for masks, vis in zip(logits.flatten(0, 1), visibility.flatten(0, 1), strict=True):
        flat_logits = masks.flatten(1)
        if ownership:
            flat_logits = flat_logits + F.logsigmoid(vis.float())[:, None]
        binary = flat_logits >= 0
        area = binary.sum(1)
        active = (area > 0) & (vis.sigmoid() >= threshold)
        flat = binary.float()
        intersection = flat @ flat.T
        iou = intersection / (area[:, None] + area[None, :] - intersection).clamp_min(1)
        ids = torch.arange(len(vis), device=vis.device)
        hand = ids < 2
        stronger = (vis[:, None] > vis[None, :]) | (
            (vis[:, None] == vis[None, :]) & (ids[:, None] < ids[None, :])
        )
        same_kind = hand[:, None] == hand[None, :]
        duplicate = (iou >= duplicate_iou) | (
            hand[:, None]
            & hand[None, :]
            & (intersection >= 0.85 * torch.minimum(area[None, :], area[:, None]))
        )
        keep = active & ~(active[:, None] & stronger & duplicate & same_kind).any(0)
        # Reserve visible hand pixels, including against higher scoring generic queries.
        support = binary & keep[:, None]
        hand_pixels = support[:2].any(0)
        support[2:] &= ~hand_pixels
        support[2:] &= (support[2:].sum(1) * 5 > area[2:])[:, None]
        confidence = (
            flat_logits
            if ownership or pixel_only
            else flat_logits.sigmoid() * vis.sigmoid()[:, None]
        )
        owner = confidence.masked_fill(~support, -1).argmax(0)
        if trace is not None:
            trace.append(
                {
                    "active": active,
                    "keep": keep,
                    "blocked_by": active[:, None] & stronger & duplicate & same_kind,
                    "before_owner": support.view_as(masks).clone(),
                }
            )
        support &= ids[:, None] == owner
        outputs.append(masks.masked_fill(~support.view_as(masks), -20))
        scores.append(vis.masked_fill(~support.any(1), -20))
    return torch.stack(outputs).view_as(logits), torch.stack(scores).view_as(visibility)


def pool_instances(logits, pixels, *, resolved=False, with_support=False):
    """Use only owned foreground for evaluation, soft per-pixel competition for training."""
    flat = logits.flatten(2).float()
    mass = flat.sigmoid()
    if resolved:
        mass = mass.masked_fill(flat < 0, 0)
        mass = F.adaptive_avg_pool2d(mass.view_as(logits), pixels.shape[-2:]).flatten(2)
    else:
        mass = mass * flat.softmax(1)
    # Never amplify a near-empty soft prediction to a full-feature average.
    weights = mass / mass.sum(-1, keepdim=True).clamp_min(1e-8 if resolved else 1.0)
    pooled = weights.to(pixels) @ pixels.flatten(2).transpose(1, 2)
    if with_support:
        return pooled, mass.detach().amax(2)
    return pooled


@torch.no_grad()
def spatial_cost(previous, points, valid, depth):
    """Per-frame soft preference for the strongest local 3D mode. Never move hand masks."""
    b, q, h, w = previous.shape
    xyz = points.reshape(b, h * w, 3).float()
    ok = valid.reshape(b, -1) & xyz.isfinite().all(-1)
    z = depth.reshape(b, -1).float()
    ok &= z.isfinite() & (z > 0)
    xyz = xyz.masked_fill(~ok[..., None], 0)
    strength = F.avg_pool2d(previous.float().sigmoid(), 3, 1, 1, count_include_pad=False).flatten(2)
    peak, index = strength.masked_fill(~ok[:, None], 0).max(2)
    center = xyz.gather(1, index[..., None].expand(-1, -1, 3))
    scale = z.gather(1, index).clamp_min(1e-6)
    # Distance to a peak, not the midpoint of disconnected regions. Bound the
    # penalty to allow elongated objects and uncertain reconstructions.
    dist = torch.cdist(center, xyz, compute_mode="donot_use_mm_for_euclid_dist") / scale[..., None]
    cost = ((dist - 0.12) / 0.35).clamp(0, 1) * ((peak - 0.5) * 4).clamp(0, 1)[..., None]
    cost[:, :2] = 0
    return cost.masked_fill(~ok[:, None], 0).nan_to_num().view(b, q, h, w)


class WindowDecoder(nn.Module):
    detail = None

    def __init__(self, cfg, pixel_dim, token_dim):
        super().__init__()
        d = cfg.entity_dim
        self.competition = cfg.instance_competition
        self.spatial_penalty = cfg.spatial_penalty
        self.heads = cfg.entity_attention_heads
        self.threshold = cfg.geometry.visibility_threshold
        self.pixel_projection = nn.Sequential(nn.Conv2d(pixel_dim, 64, 1), nn.GroupNorm(8, 64))
        self.patch_projection = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, 64))
        self.fuse = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU())
        self.lift = nn.Linear(64, d)
        self.position = nn.Linear(2, d)
        self.layers = nn.ModuleList(
            nn.TransformerDecoderLayer(
                d, self.heads, 4 * d, dropout=0, batch_first=True, norm_first=True
            )
            for _ in range(4)
        )
        self.norm = nn.LayerNorm(d)
        self.mask = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 64))
        self.state = nn.LayerNorm(d)
        self.present = None if cfg.detail_ownership else nn.Linear(d, 1)
        self.rgb_detail = None
        if cfg.detail_ownership:
            self.rgb_detail = nn.Sequential(
                nn.PixelUnshuffle(4),
                nn.Conv2d(48, 32, 3, padding=1, bias=False),
                nn.GroupNorm(4, 32),
                nn.GELU(),
                nn.Conv2d(32, 64, 1, bias=False),
            )
            nn.init.zeros_(self.rgb_detail[-1].weight)
            self.quality = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 1))
            nn.init.zeros_(self.quality[-1].weight)
            nn.init.zeros_(self.quality[-1].bias)
        self.visible = nn.Linear(d, 1)
        self.box = nn.Linear(d, 4)
        self.xyz_projection = nn.Linear(3, 64, bias=False) if cfg.geometry_ownership else None
        if self.xyz_projection is not None:
            nn.init.zeros_(self.xyz_projection.weight)

    def forward(
        self,
        queries,
        time,
        dense,
        patches,
        size,
        *,
        geometry=None,
        rgb=None,
        object_slots_only=None,
    ):
        b, t = dense.shape[:2]
        pixels = self.pixel_projection(dense.flatten(0, 1).float())
        patch = self.patch_projection(patches.float()).permute(0, 3, 1, 2)
        pixels = self.fuse(
            pixels + F.interpolate(patch, pixels.shape[-2:], mode="bilinear", align_corners=False)
        )
        if self.xyz_projection is not None:
            from .v3 import geometry_grid

            xyz, valid, position = geometry_grid(geometry, pixels.shape[-2:])
            pixels = pixels + self.xyz_projection(position).flatten(0, 1).permute(0, 3, 1, 2)
        disabled = None
        if self.rgb_detail is not None:
            pixels = pixels + self.rgb_detail(rgb.flatten(0, 1).float())
            if object_slots_only is not None:
                disabled = object_slots_only.to(pixels.device).bool().reshape(b, 1) & (
                    torch.arange(queries.shape[-2], device=pixels.device)[None] < 2
                )
        q = queries.expand(b, -1, -1)
        masks = []
        memories = {}
        for layer, stride in zip(self.layers, (8, 4, 2, 4), strict=True):
            if stride not in memories:
                level = F.avg_pool2d(pixels, stride, ceil_mode=True)
                h, w = level.shape[-2:]
                y, x = torch.meshgrid(
                    torch.linspace(-1, 1, h, device=q.device),
                    torch.linspace(-1, 1, w, device=q.device),
                    indexing="ij",
                )
                pos = self.position(torch.stack((x, y), -1).flatten(0, 1))
                memory = self.lift(level.flatten(2).transpose(1, 2)).unflatten(0, (b, t))
                memory = memory + pos + time[:, :, None]
                memories[stride] = (memory, h, w)
            memory, h, w = memories[stride]
            bias = None
            if masks:
                prev = F.adaptive_avg_pool2d(masks[-1].detach(), (h, w))
                bias = prev.unflatten(0, (b, t)).transpose(1, 2).flatten(2)
                bias = bias.sigmoid().clamp_min(0.05).log().repeat_interleave(self.heads, 0)
            q = layer(q, memory.flatten(1, 2), memory_mask=bias, tgt_key_padding_mask=disabled)
            tokens = self.norm(q)
            masks.append(
                torch.einsum(
                    "bqc,btchw->btqhw", self.mask(tokens), pixels.unflatten(0, (b, t))
                ).flatten(0, 1)
            )
        low = masks[-1]
        if self.spatial_penalty:
            from ..geometry.entity_state import fine_patch_points

            with torch.no_grad():
                grid = low.shape[-2:]
                xyz, valid = fine_patch_points(geometry, grid)
                depth = F.interpolate(
                    geometry["depth"].flatten(0, 1).permute(0, 3, 1, 2).float(),
                    grid,
                    mode="bilinear",
                    align_corners=False,
                )
                cost = spatial_cost(masks[-2], xyz, valid, depth)
            low = low - self.spatial_penalty * cost
        if self.rgb_detail is not None:
            return self._detail_readout(masks, tokens, pixels, time, xyz, valid, disabled, size)
        if self.competition:
            pooled, support = pool_instances(low, pixels, with_support=True)
        else:
            weights = F.normalize(low.flatten(2).sigmoid(), p=1, dim=-1)
            pooled = weights @ pixels.flatten(2).transpose(1, 2)
        states = self.state(
            tokens[:, None] + self.lift(pooled).unflatten(0, (b, t)) + time[:, :, None]
        )
        exists = self.present(tokens).squeeze(-1)
        visible = self.visible(states).squeeze(-1)
        # Logit of P(present in window) * P(visible now | present).
        a = exists[:, None].expand_as(visible)
        vis = a + visible - torch.logsumexp(torch.stack((a, visible, torch.zeros_like(a))), 0)
        logits = F.interpolate(low, size, mode="bilinear", align_corners=False).unflatten(0, (b, t))
        out = {
            "aux_mask_logits": torch.stack(masks[:-1], 1).unflatten(0, (b, t)),
            "entityness_logits": exists,
        }
        if self.xyz_projection is not None:
            from .v3 import ownership_scores

            out["ownership_bias"] = F.logsigmoid(vis.float())
            scores = ownership_scores(low, out["ownership_bias"].flatten(0, 1))
            mass = scores.softmax(1)[:, :-1]
            weights = F.normalize(mass.flatten(2), p=1, dim=-1, eps=1.0)
            pooled = weights.to(pixels) @ pixels.flatten(2).transpose(1, 2)
            states = self.state(
                tokens[:, None] + self.lift(pooled).unflatten(0, (b, t)) + time[:, :, None]
            )
            out.update(
                entity_tokens=states,
                boxes_cxcywh=self.box(states).sigmoid(),
                ownership_grid=(xyz, valid, mass.unflatten(0, (b, t))),
                forecast_support=mass.flatten(2).amax(2).unflatten(0, (b, t)).clamp(0.1, 0.9999),
                mask_logits=logits,
                visibility_logits=vis,
            )
            return out
        out.update(entity_tokens=states, boxes_cxcywh=self.box(states).sigmoid())
        if self.training and self.competition:
            # Attenuate unsupported slots for anticipation only. Keep visibility
            # supervision and matching independent of this detached estimate.
            with torch.no_grad():
                support = support.unflatten(0, (b, t))
                support[:, :, :2] = 1
                out["forecast_support"] = support.clamp_min(0.1)
        if not self.training:
            out.update(raw_mask_logits=logits, raw_visibility_logits=vis)
            logits, vis = resolve_instances(logits, vis, self.threshold)
            if self.competition:
                pooled = pool_instances(logits.flatten(0, 1), pixels, resolved=True)
                states = self.state(
                    tokens[:, None] + self.lift(pooled).unflatten(0, (b, t)) + time[:, :, None]
                )
                out.update(entity_tokens=states, boxes_cxcywh=self.box(states).sigmoid())
        out.update(mask_logits=logits, visibility_logits=vis)
        return out

    def _detail_readout(self, masks, tokens, pixels, time, xyz, valid, disabled, size):
        from .v3 import ownership_scores

        b, t = time.shape[:2]
        low = masks[-1].unflatten(0, (b, t))
        if disabled is not None:
            low = low.masked_fill(disabled[:, None, :, None, None], -20.0)
        # Neither visibility nor quality participates in the pixel softmax.
        bias = low.new_zeros(low.shape[:3])
        if disabled is not None:
            bias = bias.masked_fill(disabled[:, None], -torch.inf)
        scores = ownership_scores(low.flatten(0, 1), bias.flatten(0, 1))
        mass = scores.softmax(1)[:, :-1]
        owner = scores.argmax(1, keepdim=True)
        foreground = (
            owner == torch.arange(mass.shape[1], device=mass.device)[None, :, None, None]
        ) & (low.flatten(0, 1) > 0)
        weights = F.normalize(mass.flatten(2), p=1, dim=-1, eps=1.0)
        pooled = weights.to(pixels) @ pixels.flatten(2).transpose(1, 2)
        states = self.state(
            tokens[:, None] + self.lift(pooled).unflatten(0, (b, t)) + time[:, :, None]
        )
        vis = self.visible(states).squeeze(-1)
        quality = self.quality(states).squeeze(-1)
        if disabled is not None:
            vis = vis.masked_fill(disabled[:, None], -20.0)
            quality = quality.masked_fill(disabled[:, None], -20.0)
        # Dedicated hand slots retain their own gate. Rank objects by an equal
        # blend of visibility and estimated IoU, not a product of probabilities.
        rank = (vis.float().sigmoid() + quality.float().sigmoid()) * 0.5
        score = torch.cat((vis[:, :, :2], torch.logit(rank[:, :, 2:], eps=1e-6)), dim=2)
        return {
            "entity_tokens": states,
            "boxes_cxcywh": self.box(states).sigmoid(),
            "aux_mask_logits": torch.stack(masks[:-1], 1).unflatten(0, (b, t)),
            "ownership_bias": bias,
            "ownership_grid": (xyz, valid, mass.unflatten(0, (b, t))),
            "owned_foreground": foreground.unflatten(0, (b, t)),
            "mask_logits": F.interpolate(
                low.flatten(0, 1), size, mode="bilinear", align_corners=False
            ).unflatten(0, (b, t)),
            "visibility_logits": vis,
            "mask_quality_logits": quality,
            "instance_score_logits": score,
        }
