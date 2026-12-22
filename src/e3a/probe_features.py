"""Bounded V3.1 feature and attention snapshots for one labeled frame."""

from contextlib import ExitStack, contextmanager
from functools import partial
from math import ceil

import cv2
import numpy as np
import torch
from torch.nn import functional as F


@contextmanager
def capture(model, batch, t):
    head = model.entity_head
    h, w = batch["rgb"].shape[-2:]
    grid = (h // model.backbone.patch_size, w // model.backbone.patch_size)
    spatial = {}
    queries = {"initial": model.entity_queries.detach().float().cpu()}
    attention = {}
    pixels = {}

    def tap(module, args, kwargs):
        old = kwargs["token_interaction"]

        def wrapped(layer, tokens, offset):
            result = old(layer, tokens, offset)
            if layer in (5, 11, 14, 20, 23):
                spatial[f"VGGT {layer}"] = result[0, t, offset:].reshape(*grid, -1).float().cpu()
            return result

        return args, dict(kwargs, token_interaction=wrapped)

    def save(name, value):
        x = value[t : t + 1].float()
        if name in ("Fusion", "Geometry", "RGB"):
            pixels[name] = x
        if max(x.shape[-2:]) > 144:
            x = F.interpolate(
                x, tuple(round(144 * d / max(x.shape[-2:])) for d in x.shape[-2:]), mode="area"
            )
        spatial[name] = x[0].permute(1, 2, 0).cpu()

    def dense(m, args, out):
        save("Dense", args[0])
        save("Projection", out)

    def read(i, stride, m, args, kwargs):
        # Same keys and additive mask as the live forward. Never replace its output.
        _, weights = m.forward(*args, **dict(kwargs, need_weights=True, average_attn_weights=True))
        gh, gw = [ceil(d / stride) for d in pixels["Fusion"].shape[-2:]]
        attention[i] = weights[0].reshape(len(weights[0]), -1, gh, gw).float().cpu()

    def token(i, m, args, out):
        queries[f"layer{i}"] = out[0].float().cpu()

    with ExitStack() as hooks:
        hook = hooks.enter_context
        hook(model.backbone.model.aggregator.register_forward_pre_hook(tap, with_kwargs=True))
        hook(head.pixel_projection.register_forward_hook(dense))
        hook(head.fuse.register_forward_hook(lambda m, a, o: save("Fusion", o)))
        hook(head.rgb_detail.register_forward_hook(lambda m, a, o: save("RGB", o)))
        hook(
            head.xyz_projection.register_forward_hook(
                lambda m, a, o: save("Geometry", o.flatten(0, 1).permute(0, 3, 1, 2))
            )
        )
        for i, (layer, stride) in enumerate(zip(head.layers, (8, 4, 2, 4), strict=True), 1):
            hook(
                layer.multihead_attn.register_forward_pre_hook(
                    partial(read, i, stride), with_kwargs=True
                )
            )
            hook(layer.register_forward_hook(partial(token, i)))
        yield spatial, queries, attention
        fused = sum(pixels.values())
        spatial["Mask features"] = (
            F.interpolate(fused, spatial["Fusion"].shape[:2], mode="area")[0].permute(1, 2, 0).cpu()
        )


def separation(features, labels):
    # Compare distinct pixels without constructing an H*W by H*W Gram matrix.
    ids = F.interpolate(labels[None, None].float(), features.shape[:2], mode="nearest-exact")[
        0, 0
    ].long()
    x = F.normalize(features, dim=-1)
    means = []
    within = []
    small = []
    for k in ids.unique():
        if k <= 0:
            continue
        part = x[ids == k]
        avg = part.mean(0)
        means.append(avg)
        small.append(float((labels == k).sum()) <= 0.01 * int((labels >= 0).sum()))
        if len(part) > 1:
            within.append(
                float(
                    (len(part) * avg.square().sum() - part.square().sum() / len(part))
                    / (len(part) - 1)
                )
            )
    stats = dict(
        instances=len(means), small=sum(small), within=float(np.mean(within)) if within else None
    )
    if len(means) > 1:
        matrix = torch.stack(means)
        sim = matrix @ matrix.T
        off = ~torch.eye(len(means), dtype=torch.bool)
        stats["between"] = float(sim[off].mean())
        if within:
            stats["margin"] = stats["within"] - stats["between"]
        if any(small):
            stats["small_between"] = float(sim[off & torch.tensor(small)[:, None]].mean())
    if means and (ids == 0).any():
        stats["background"] = float(torch.stack(means).mean(0) @ x[ids == 0].mean(0))
    return stats


def cosine(x):
    x = F.normalize(x.flatten(1), dim=-1)
    return x @ x.T


def snapshots(folder, batch, t, out, data, labels=None):
    from .diagnostics import _cell, _features, _heat, _save

    folder.mkdir(parents=True, exist_ok=True)
    spatial, queries, attention = data
    rgb = batch["rgb"][0, t].permute(1, 2, 0).mul(255).round().clamp(0, 255).byte().numpy()
    report = dict(frame=t + 1, pca=_features(folder / "features.jpg", rgb, spatial))
    if labels is not None:
        report["separation"] = {k: separation(x, labels) for k, x in spatial.items()}
        ids, counts = labels[labels > 0].unique(return_counts=True)
        order = ids[counts.argsort()]
        rows = []
        for k in order[torch.linspace(0, len(order) - 1, min(4, len(order))).round().long()]:
            mask = (labels == k).numpy().astype(np.uint8)
            y, x = np.unravel_index(
                cv2.distanceTransform(mask, cv2.DIST_L2, 5).argmax(), mask.shape
            )
            marked = rgb.copy()
            cv2.drawMarker(marked, (int(x), int(y)), (255, 0, 0), cv2.MARKER_CROSS, 22, 2)
            row = [_cell(marked, f"GT {int(k)}")]
            for name in ("VGGT 5", "VGGT 11", "VGGT 23", "Dense", "Mask features"):
                if name in spatial:
                    f = spatial[name]
                    ref = f[y * f.shape[0] // mask.shape[0], x * f.shape[1] // mask.shape[1]]
                    row.append(_cell(_heat(F.cosine_similarity(f, ref, dim=-1).numpy()), name))
            rows.append(np.hstack(row))
        _save(folder / "gt_points.jpg", np.vstack(rows))
    raw = out["raw_mask_logits"][0, t]
    binary = (raw >= 0).flatten(1).float()
    inter = binary @ binary.T
    area = binary.sum(1)
    matrices = {k: cosine(v) for k, v in queries.items()}
    matrices.update({f"attention{i}": cosine(v) for i, v in attention.items()})
    matrices["raw_iou"] = (inter / (area[:, None] + area[None, :] - inter).clamp_min(1)).cpu()
    np.savez_compressed(folder / "similarities.npz", **{k: v.numpy() for k, v in matrices.items()})
    tiles = []
    report["off_diagonal"] = {}
    for k, m in matrices.items():
        mean = float(m[~torch.eye(len(m), dtype=torch.bool)].mean())
        report["off_diagonal"][k] = mean
        heat = cv2.applyColorMap(
            np.uint8((m.numpy().clip(-1, 1) + 1) * 127.5), cv2.COLORMAP_VIRIDIS
        )
        tiles.append(_cell(heat[:, :, ::-1], f"{k} mean {mean:.3f}", 256, 256))
    _save(
        folder / "matrices.jpg",
        np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)]),
    )
    score = out["raw_instance_score_logits"][0, t].sigmoid()
    selected = score.argsort(descending=True)[:8].tolist()
    if labels is not None:
        from .probe_masks import overlap

        gt = labels[None] == order[:, None, None]
        iou = overlap(raw >= 0, gt.to(raw.device), (labels >= 0).to(raw.device))[0]
        rejected = [int(j) for j in iou.argmax(0) if iou[j].max() >= 0.5 and score[j] < 0.5]
        selected = list(dict.fromkeys(rejected + selected))[:8]
    rows = []
    for q in selected:
        row = [_cell(rgb, f"Q{q} score {float(score[q]):.3f}")]
        for i, a in attention.items():
            row.append(_cell(_heat(a[q, t].numpy()), f"L{i} frame mass {float(a[q, t].sum()):.3f}"))
        for name, key in [("raw", "raw_mask_logits"), ("final", "mask_logits")]:
            row.append(
                _cell(
                    np.uint8(255 * out[key][0, t, q].float().sigmoid().cpu().numpy())[
                        :, :, None
                    ].repeat(3, 2),
                    name,
                )
            )
        rows.append(np.hstack(row))
    _save(folder / "attention.jpg", np.vstack(rows))
    return report
