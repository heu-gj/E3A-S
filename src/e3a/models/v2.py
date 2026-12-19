"""Window-level slots with shared pixel features and iterative mask readout."""

import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def resolve_instances(logits, visibility, threshold=0.5):
    """Resolve confident visible surfaces only. Inputs are B,T,Q,H,W and B,T,Q."""
    outputs, scores = [], []
    for masks, vis in zip(logits.flatten(0, 1), visibility.flatten(0, 1), strict=True):
        binary = masks.flatten(1) >= 0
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
        duplicate = (iou >= 0.7) | (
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
        confidence = masks.flatten(1).sigmoid() * vis.sigmoid()[:, None]
        owner = confidence.masked_fill(~support, -1).argmax(0)
        support &= ids[:, None] == owner
        outputs.append(masks.masked_fill(~support.view_as(masks), -20))
        scores.append(vis.masked_fill(~support.any(1), -20))
    return torch.stack(outputs).view_as(logits), torch.stack(scores).view_as(visibility)


class WindowDecoder(nn.Module):
    detail = None

    def __init__(self, cfg, pixel_dim, token_dim):
        super().__init__()
        d = cfg.entity_dim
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
        self.present = nn.Linear(d, 1)
        self.visible = nn.Linear(d, 1)
        self.box = nn.Linear(d, 4)

    def forward(self, queries, time, dense, patches, size):
        b, t = dense.shape[:2]
        pixels = self.pixel_projection(dense.flatten(0, 1).float())
        patch = self.patch_projection(patches.float()).permute(0, 3, 1, 2)
        pixels = self.fuse(
            pixels + F.interpolate(patch, pixels.shape[-2:], mode="bilinear", align_corners=False)
        )
        q = queries.expand(b, -1, -1)
        masks = []
        for layer, stride in zip(self.layers, (8, 4, 2, 4), strict=True):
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
            bias = None
            if masks:
                prev = F.adaptive_avg_pool2d(masks[-1].detach(), (h, w))
                bias = prev.unflatten(0, (b, t)).transpose(1, 2).flatten(2)
                bias = bias.sigmoid().clamp_min(0.05).log().repeat_interleave(self.heads, 0)
            q = layer(q, memory.flatten(1, 2), memory_mask=bias)
            tokens = self.norm(q)
            masks.append(
                torch.einsum(
                    "bqc,btchw->btqhw", self.mask(tokens), pixels.unflatten(0, (b, t))
                ).flatten(0, 1)
            )
        low = masks[-1]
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
            "entity_tokens": states,
            "boxes_cxcywh": self.box(states).sigmoid(),
            "aux_mask_logits": torch.stack(masks[:-1], 1).unflatten(0, (b, t)),
            "entityness_logits": exists,
        }
        if not self.training:
            out.update(raw_mask_logits=logits, raw_visibility_logits=vis)
            logits, vis = resolve_instances(logits, vis, self.threshold)
        out.update(mask_logits=logits, visibility_logits=vis)
        return out
