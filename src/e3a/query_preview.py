"""Independent, pre-compositing query masks and one-frame diagnostic statistics."""

import json

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .artifacts import atomic_output
from .data.video import Letterbox
from .evaluation.mask_scores import composite, mask_scores


def _text(image, text, x, y, size=0.49, color=(225, 232, 244)):
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def _tile(rgb, title, prob=None, threshold=0.5, active=True):
    tile = np.full((234, 384, 3), (19, 26, 39), np.uint8)
    fit = Letterbox(rgb.shape[:2], (198, 376))
    image = fit.transform(rgb)
    if prob is not None:
        heat = fit.transform(prob)
        image = (
            (image * 0.55 + heat[:, :, None] * np.array([75, 145, 110]))
            .clip(0, 255)
            .astype(np.uint8)
        )
        contours, _ = cv2.findContours(
            fit.transform((prob >= threshold).astype(np.uint8), discrete=True),
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(image, contours, -1, (255, 203, 85), 1)
    tile[32:230, 4:380] = image
    _text(tile, title, 7, 21, 0.47, (119, 240, 203) if active else (169, 175, 188))
    return tile


def _matrix(ids, iou):
    n = len(ids)
    size = 48
    canvas = np.full((size * (n + 1) + 50, size * (n + 1), 3), (19, 26, 39), np.uint8)
    _text(canvas, "Mask IoU | raw slots", 12, 26, 0.54)
    for i, q in enumerate(ids):
        x = size * (i + 1)
        _text(canvas, f"{q:02}", x + 12, 75)
        _text(canvas, f"{q:02}", 12, x + 76)
        for j, r in enumerate(ids):
            y = size * (j + 1) + 49
            v = iou[r, q]
            canvas[y : y + 47, x : x + 47] = (30 + 190 * v, 47 + 70 * v, 66 - 18 * v)
            _text(canvas, f"{v:.2f}", x + 6, y + 28, 0.42)
    return canvas


def _write(directory, name, stamp, ext, data):
    for suffix in (stamp, "latest"):
        with atomic_output(directory / f"{name}_{suffix}.{ext}") as tmp:
            tmp.write_bytes(data)


@torch.inference_mode()
def query_preview(batch, out, t, config, directory, name, stamp):
    rgb = batch["rgb"][0, t].permute(1, 2, 0).mul(255).round().clamp(0, 255).byte().cpu().numpy()
    visible, gates, ranking = mask_scores(out, config)
    vis, active, rank = visible[0, t], gates[0, t], ranking[0, t]
    hands = out["hand_visible"].shape[-1] if "hand_visible" in out else 0
    annotations = batch["annotations"]
    if "object_slots_only" in annotations and bool(annotations["object_slots_only"][0]):
        active[:hands] = False
    threshold = config.mask_threshold
    prob = out.get("raw_mask_logits", out["mask_logits"])[0, t].float().sigmoid()
    masks = (prob >= threshold).flatten(1).float()
    areas = masks.sum(1)
    cross = masks @ masks.T
    iou = (cross / (areas[:, None] + areas - cross).clamp_min(1)).cpu().numpy()
    ids = list(range(hands, len(vis)))
    scores = vis.cpu().tolist()
    ranks = rank.tolist() if "mask_quality_logits" in out else scores
    top = sorted(ids, key=lambda q: -ranks[q])[:16]
    selected = list(range(hands)) + top
    flags = active.cpu().tolist()
    fractions = (areas / masks.shape[1]).cpu().tolist()
    record = {
        "frame": t + 1,
        "stamp": stamp,
        "visibility_threshold": config.visibility_threshold,
        "mask_threshold": threshold,
        "visibility": scores,
        "active": flags,
        "area_fraction": fractions,
        "top_objects": top,
        "hand_count": hands,
        "pair_iou": iou.tolist(),
    }
    if "raw_visibility_logits" in out:
        record["raw_visibility"] = out["raw_visibility_logits"][0, t].sigmoid().tolist()
    if "mask_quality_logits" in out:
        record["mask_quality"] = out["mask_quality_logits"][0, t].float().sigmoid().tolist()
        record["mask_scores"] = ranks
    if "sample_id" in batch:
        record["sample"] = str(batch["sample_id"][0])
    if "entity_tokens" in out:
        z = F.normalize(out["entity_tokens"][0, t].float(), dim=-1)
        record["token_cosine"] = (z @ z.T).cpu().tolist()
    if "mask_available" in annotations and bool(annotations["mask_available"][0, t]):
        gt = annotations["instance_map"][0, t].to(prob.device).flatten()
        valid = gt >= 0
        if "pixel_valid" in annotations:
            valid &= annotations["pixel_valid"][0, t].to(prob.device).flatten()
        objects = gt[valid & (gt > 0)].unique()
        # Per-target best overlap before and after gating. Not a one-to-one evaluation.
        if len(objects):
            hits = []
            merged = []
            final = out["mask_logits"][0, t].float().sigmoid()
            winner = composite(final, active, rank, threshold).flatten() - 1
            # Reconstruct the exact winner-takes-pixel image from preview.render.
            winner = winner.masked_fill((winner < 0) | ~valid, len(vis))
            counts = torch.bincount(winner, minlength=len(vis) + 1)[:-1]
            support = (masks @ valid.float())[:, None]
            for chunk in objects.split(16):
                truth = (gt[None, :] == chunk[:, None]) & valid
                inter = masks @ truth.float().T
                union = support + truth.sum(1) - inter
                joined = torch.zeros((len(chunk), len(vis) + 1), device=prob.device)
                joined.scatter_add_(1, winner.expand(len(chunk), -1), truth.float())
                joined = joined[:, :-1]
                merged.append(
                    (joined / (counts + truth.sum(1, keepdim=True) - joined).clamp_min(1)).amax(1)
                )
                hits.append(inter / union.clamp_min(1))
            overlaps = torch.cat(hits, 1)
            if "object_slots_only" in annotations and bool(annotations["object_slots_only"][0]):
                overlaps[:hands] = 0
            record.update(
                gt_ids=objects.tolist(),
                best_composite_iou=torch.cat(merged).tolist(),
                best_raw_iou=overlaps.amax(0).tolist(),
                best_active_iou=(overlaps * active[:, None]).amax(0).tolist(),
            )
    target = None
    if name == "anticipation" and "future_target_logits" in out:
        probs = out["future_target_logits"][0].float().softmax(0)
        q = int(probs.argmax())
        target = q if q < len(vis) else None
        record.update(target_slot=target, target_scores=probs.tolist())

    if "raw_visibility" in record:
        resolved = out["mask_logits"][0, t].float().sigmoid()
        record["resolved_area_fraction"] = (
            (resolved >= threshold).flatten(1).float().mean(1).tolist()
        )
        pairs = np.triu(iou >= 0.7, 1)
        valid = np.asarray(record["raw_visibility"]) >= config.visibility_threshold
        valid[:hands] = False
        record["raw_duplicate_pairs"] = int((pairs & valid[:, None] & valid[None, :]).sum())

    def tile(q, role, filtered):
        label = f"{role} Q{q:02}  vis {scores[q]:.2f}  area {fractions[q]:.1%}"
        if "mask_quality" in record:
            label = f"{role} Q{q:02}  v {scores[q]:.2f}  quality {record['mask_quality'][q]:.2f}"
        if "raw_visibility" in record:
            if filtered:
                label = f"{role} Q{q:02} kept {scores[q]:.2f} area {record['resolved_area_fraction'][q]:.1%}"
            else:
                label = (
                    f"{role} Q{q:02} raw {record['raw_visibility'][q]:.2f} area {fractions[q]:.1%}"
                )
        if not flags[q]:
            label += "  off"
        heat = resolved[q] if filtered else prob[q]
        return _tile(rgb, label, heat.cpu().numpy(), threshold, flags[q])

    def board(filtered):
        tiles = [_tile(rgb, f"{name}  {stamp}  frame {t + 1}")]
        if hands == 2:
            tiles.extend([tile(0, "Left", filtered), tile(1, "Right", filtered)])
        if target is not None:
            tiles.append(tile(target, "Future", filtered))
        elif "target_slot" in record:
            tiles.append(_tile(rgb, "Future target: scene / unlocalized"))
        while len(tiles) < 4:
            tiles.append(_tile(rgb, "No dedicated slot", active=False))
        tiles.extend(tile(q, "Obj", filtered) for q in top)
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        return np.vstack([np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)])

    images = [("queries", board(False)), ("iou", _matrix(selected, iou))]
    if "raw_visibility" in record:
        images.append(("resolved", board(True)))
    for key, image in images:
        ok, encoded = cv2.imencode(
            ".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94]
        )
        if not ok:
            raise OSError("Query JPEG encoding failed")
        _write(directory, f"{name}_{key}", stamp, "jpg", encoded.tobytes())
    _write(
        directory, f"{name}_queries", stamp, "json", json.dumps(record, allow_nan=False).encode()
    )
    return record
