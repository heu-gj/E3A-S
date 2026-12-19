"""Explain the top EPIC action with the same factorization used by decode_forecasts."""

import cv2
import numpy as np

from .data.video import Letterbox
from .evaluation.mask_scores import mask_scores
from .semantics import noun_links


def action_shares(out, verb, noun):
    """P(slot | selected verb, selected noun, history); includes scene."""
    target = out["future_target_logits"][0].float()
    v = out["future_verb_logits"][0].float().log_softmax(-1)[:, verb]
    n = out["future_noun_logits"][0].float().log_softmax(-1)[:, noun]
    return (target + v + n).softmax(0)


def grounding(out, model, action, evaluation, names, nouns):
    verb, noun = action
    shares = action_shares(out, model.action_labels.index(verb), model.noun_labels.index(noun))
    target = out["future_target_logits"][0].float().softmax(0)
    scene = len(target) - 1
    hands = out["hand_visible"].shape[-1] if "hand_visible" in out else 0
    shares = shares.cpu()
    target = target.cpu()
    main = int(shares.argmax())
    marginal = int(target.argmax())
    vis, active, _ = mask_scores(out, evaluation)
    # Choose each slot's most recent gated, nonempty frame. Do not fabricate
    # a last-frame mask when the object was occluded at the cutoff.
    nonempty = out["mask_logits"][0].amax((-2, -1)).float().sigmoid() >= evaluation.mask_threshold
    eligible = (active[0] & nonempty).cpu()
    vis = vis.cpu()
    quality = out.get("mask_quality_logits")
    quality = quality[0].float().sigmoid().cpu() if quality is not None else None
    cls = out.get("entity_class_logits")
    if cls is not None:
        cp, ci = cls[0].float().softmax(-1).max(-1)
        cp, ci = cp.cpu(), ci.cpu()
    mapping = noun_links(names, nouns)
    future = out["future_noun_logits"][0].float().softmax(-1).cpu()
    ordered = shares.argsort(descending=True, stable=True).tolist()
    rows = []
    for q in ordered:
        if q < hands:
            continue
        i = int(future[q].argmax())
        label = model.noun_labels[i]
        row = {
            "slot": None if q == scene else q,
            "target_probability": float(target[q]),
            "action_share": float(shares[q]),
            "future_noun_id": label,
            "future_noun": nouns.get(label, label),
            "future_noun_probability": float(future[q, i]),
            "frame": None,
            "category_id": None,
            "category": None,
            "category_probability": None,
            "visibility": None,
            "quality": None,
            "mapped_noun_id": None,
            "agrees_with_action": None,
        }
        if q != scene and eligible[:, q].any():
            t = int(eligible[:, q].nonzero()[-1].item())
            row.update(frame=t + 1, visibility=float(vis[0, t, q]))
            if quality is not None:
                row["quality"] = float(quality[t, q])
            if cls is not None:
                p, cid = cp[t, q], int(ci[t, q])
                mapped = mapping.get(cid)
                row.update(
                    category_id=cid,
                    category=names.get(cid),
                    category_probability=float(p),
                    mapped_noun_id=mapped,
                    agrees_with_action=mapped == noun if mapped is not None else None,
                )
        rows.append(row)
    return {
        "action": action,
        "instance_verified": False,
        "target_slot": None if marginal == scene else marginal,
        "action_slot": None if main == scene else main,
        "scene_share": float(shares[scene]),
        "candidates": rows,
    }


def grounding_panel(frames, out, report, threshold):
    panel = np.full((438, 1024, 3), (19, 27, 40), dtype=np.uint8)

    def text(x, y, label, color=(220, 231, 242), size=0.49):
        cv2.putText(panel, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    def fmt(v):
        return "-" if v is None else f"{v:.2f}"

    def slot(q):
        return "scene" if q is None else f"Q{q:02}"

    accent = (103, 228, 191)
    main = report["candidates"][0]
    q = main["slot"]
    text(
        12,
        24,
        f"TOP ACTION   {slot(q)}   share {main['action_share']:.1%}     |     Target prior   {slot(report['target_slot'])}     |     Scene share {report['scene_share']:.1%}",
        accent,
        0.58,
    )
    t = main["frame"]
    if t is None:
        reason = "Scene / unlocalized" if q is None else "No active nonempty mask"
        text(20, 135, reason)
        text(20, 159, "No instance highlighted")
    else:
        frame = frames[t - 1].copy()
        mask = (out["mask_logits"][0, t - 1, q].float().sigmoid() >= threshold).cpu().numpy()
        frame[mask] = (frame[mask] * 0.5 + np.array(accent) * 0.5).astype(np.uint8)
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(frame, contours, -1, accent, 2)
        panel[40:254, 12:396] = Letterbox(frame.shape[:2], (214, 384)).transform(frame)

    def category(row):
        if row["category_id"] is None:
            return "-"
        return row["category"] or f"ID {row['category_id']}"

    text(412, 62, "Predicted instance  /  unverified", accent, 0.59)
    text(
        412,
        96,
        f"Observed frame   {t or '-'} of {len(frames)}    Visibility {fmt(main['visibility'])}    Quality {fmt(main['quality'])}",
    )
    text(412, 132, f"VISOR   {category(main)[:34]}   {fmt(main['category_probability'])}")
    text(
        412, 168, f"Slot noun   {main['future_noun'][:32]}   {fmt(main['future_noun_probability'])}"
    )
    match = {None: "unmapped", True: "agree", False: "differ"}[main["agrees_with_action"]]
    text(412, 204, f"VISOR vs top action noun   {match}")
    text(412, 238, "Share = contribution to the predicted verb + noun")
    headers = ("Slot", "Frame", "VISOR class", "Vis", "Quality", "Target", "Share", "Slot noun")
    xs = (12, 90, 170, 424, 495, 590, 680, 769)
    for x, h in zip(xs, headers, strict=True):
        text(x, 279, h, accent)
    for j, row in enumerate(report["candidates"][:5]):
        values = (
            slot(row["slot"]),
            str(row["frame"] or "-"),
            category(row)[:22],
            fmt(row["visibility"]),
            fmt(row["quality"]),
            fmt(row["target_probability"]),
            fmt(row["action_share"]),
            row["future_noun"][:22],
        )
        for x, v in zip(xs, values, strict=True):
            text(x, 307 + j * 28, v)
    return panel
