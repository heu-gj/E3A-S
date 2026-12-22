"""Replay V3.1 inference decisions on a labeled frame without retraining."""

import json

import cv2
import numpy as np
import torch

from .evaluation.mask_scores import composite, mask_scores
from .models.v2 import resolve_instances
from .query_preview import _tile


def _ious(binary, truth, valid):
    pred = binary & valid
    return (pred & truth).sum((-1, -2)) / (pred | truth).sum((-1, -2)).clamp_min(1)


def _save(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Failed to save {path}")


@torch.inference_mode()
def trace_frame(batch, out, t, cfg, gate, directory, gt_id):
    directory.mkdir(parents=True, exist_ok=True)
    raw = out["raw_mask_logits"][0, t]
    score = out["raw_instance_score_logits"][0, t]
    rgb = batch["rgb"][0, t].permute(1, 2, 0).mul(255).round().clamp(0, 255).byte().cpu().numpy()
    a = batch["annotations"]
    labels = a["instance_map"][0, t].to(raw.device)
    valid = labels >= 0
    if "pixel_valid" in a:
        valid &= a["pixel_valid"][0, t].to(raw.device).bool()
    truth = (labels == gt_id) & valid
    if gt_id <= 0 or not truth.any():
        raise ValueError(
            f"GT {gt_id} missing, visible IDs: {labels[valid & (labels > 0)].unique().tolist()}"
        )
    if cfg.mask_threshold != 0.5:
        raise ValueError("V3.1 trace requires mask_threshold=0.5")
    binary = raw >= 0
    raw_iou = _ious(binary, truth, valid)
    q = int(raw_iou.argmax())
    if not raw_iou[q]:
        raise ValueError(f"No raw mask overlaps GT {gt_id}")
    flags = []
    resolved, selected = resolve_instances(
        raw[None, None], score[None, None], gate, pixel_only=True, trace=flags
    )
    if not torch.equal(resolved[0, 0], out["mask_logits"][0, t]) or not torch.equal(
        selected[0, 0], out["instance_score_logits"][0, t]
    ):
        raise ValueError("Replay differs from model output. Check the model and thresholds.")
    trace = flags[0]
    _, gates, ranks = mask_scores(out, cfg)
    winner = composite(
        resolved[0, 0].float().sigmoid(), gates[0, t], ranks[0, t], cfg.mask_threshold
    )
    final = (torch.arange(len(raw), device=raw.device)[:, None, None] + 1) == winner
    final_iou = _ious(final, truth, valid)
    best = int(final_iou.argmax())
    pre = trace["before_owner"]
    blockers = trace["blocked_by"][:, q].nonzero().flatten().tolist()
    lost = truth & pre[q] & ~final[q]
    steals = torch.bincount(winner[lost], minlength=len(raw) + 1).tolist()
    stages = [
        ("GT", truth),
        ("Raw", binary[q]),
        ("Score gate", binary[q] & trace["active"][q]),
        ("Duplicate filter", binary[q] & trace["keep"][q]),
        ("Before ownership", pre[q]),
        ("After ownership", resolved[0, 0, q] >= 0),
        ("Final", final[q]),
        ("Best final", final[best]),
    ]
    tiles = []
    values = {}
    for i, (name, mask) in enumerate(stages):
        slot = best if i == 7 else q
        value = float(_ious(mask, truth, valid))
        values[name] = value
        title = f"GT {gt_id}" if i == 0 else f"{name} Q{slot:02}  IoU {value:.3f}"
        pixels = mask.cpu().numpy().astype(np.uint8)
        tiles.append(_tile(rgb, title, pixels.astype(np.float32)))
        _save(directory / f"{i}_{name.replace(' ', '_')}.png", pixels * 255)
    board = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    _save(directory / "trace.png", cv2.cvtColor(board, cv2.COLOR_RGB2BGR))
    # Diagnostic probes use the same logits. No GT enters the actual model.
    probes = {}
    for threshold, nms in [(gate, 1.01), (0.35, 0.7), (0.35, 1.01)]:
        alt, rank = resolve_instances(
            raw[None, None], score[None, None], threshold, pixel_only=True, duplicate_iou=nms
        )
        masks = (alt[0, 0] >= 0) & (rank[0, 0].sigmoid() >= max(threshold, cfg.min_mask_score))[
            :, None, None
        ]
        overlap = _ious(masks, truth, valid)
        probes[f"gate={threshold},obj_nms={nms <= 1}"] = {
            "same_q": float(overlap[q]),
            "best": float(overlap.max()),
            "count": int(masks.flatten(1).any(1).sum()),
        }
    # Compare pure pixel competition to score-weighted assignment on
    # exactly the same eligible pixels. Preserve the dedicated hand regions.
    weighted = composite(
        raw.float().sigmoid().masked_fill(~pre, 0),
        trace["keep"],
        score.float().sigmoid(),
        cfg.mask_threshold,
    )
    weighted_masks = (torch.arange(len(raw), device=raw.device)[:, None, None] + 1) == weighted
    weighted_overlap = _ious(weighted_masks, truth, valid)
    probes["score_weighted_ownership"] = {
        "same_q": float(weighted_overlap[q]),
        "best": float(weighted_overlap.max()),
        "count": int(weighted_masks.flatten(1).any(1).sum()),
    }
    _save(directory / "weighted_same_q.png", weighted_masks[q].byte().cpu().numpy() * 255)
    result = {
        "gt": gt_id,
        "frame": t + 1,
        "raw_q": q,
        "best_final_q": best if final_iou[best] > 0 else None,
        "visibility": float(out["raw_visibility_logits"][0, t, q].sigmoid()),
        "quality": float(out["mask_quality_logits"][0, t, q].sigmoid()),
        "score": float(score[q].sigmoid()),
        "gate": gate,
        "iou": values,
        "duplicate_blockers": blockers,
        "lost_gt_pixels_by_query": {i - 1: n for i, n in enumerate(steals) if n and i},
        "lost_to_background": steals[0],
        "probes": probes,
    }
    (directory / "trace.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result
