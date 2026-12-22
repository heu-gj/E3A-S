"""Frame-local V3.1 diagnostics. No ground truth enters the model."""

from collections import defaultdict

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata
from torch.nn import functional as F

from .models.v2 import resolve_instances


def assign(iou, threshold):
    rows, cols = linear_sum_assignment(-((iou >= threshold) * (min(iou.shape) + 1) + iou))
    scores = np.zeros(iou.shape[1])
    scores[cols] = iou[rows, cols]
    return scores, rows, cols


def overlap(masks, truth, valid):
    pred = (masks & valid).flatten(1).float()
    gt = (truth & valid).flatten(1).float()
    inter = pred @ gt.T
    area = pred.sum(1)[:, None]
    size = gt.sum(1)
    return (
        torch.stack(
            [
                inter / (area + size - inter).clamp_min(1),
                inter / area.clamp_min(1),
                inter / size.clamp_min(1),
            ]
        )
        .cpu()
        .numpy()
    )


def calibration(score, iou):
    positive = iou >= 0.5
    n = int(positive.sum())

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1]) if np.ptp(a) and np.ptp(b) else None

    bins = []
    for i in range(10):
        keep = np.minimum((score * 10).astype(int), 9) == i
        if keep.any():
            bins.append(
                dict(
                    bin=i,
                    n=int(keep.sum()),
                    score=float(score[keep].mean()),
                    iou=float(iou[keep].mean()),
                    hit50=float(positive[keep].mean()),
                )
            )
    return dict(
        pearson=corr(score, iou),
        spearman=corr(rankdata(score), rankdata(iou)),
        auc50=float((rankdata(score)[positive].sum() - n * (n + 1) / 2) / (n * (len(score) - n)))
        if 0 < n < len(score)
        else None,
        ece50=sum(x["n"] * abs(x["score"] - x["hit50"]) for x in bins) / len(score),
        bins=bins,
    )


def components(binary):
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8))
    areas = stats[1:, cv2.CC_STAT_AREA]
    return [len(areas), float(areas.max(initial=0) / max(1, areas.sum()))]


class Probe:
    def __init__(self):
        self.stages = defaultdict(list)
        self.sizes = []
        self.queries = []
        self.parts = defaultdict(list)
        self.duplicate = []
        self.native = set()
        self.counts = defaultdict(int)

    def frame(self, out, t, gt, valid, objects_only, gate, detail=False):
        x = out["raw_mask_logits"][0, t]
        s = out["raw_instance_score_logits"][0, t]
        trace = []
        resolved, selected = resolve_instances(
            x[None, None], s[None, None], gate, pixel_only=True, trace=trace
        )
        if not torch.equal(resolved[0, 0], out["mask_logits"][0, t]) or not torch.equal(
            selected[0, 0], out["instance_score_logits"][0, t]
        ):
            raise ValueError("V3.1 replay mismatch")
        flags = trace[0]
        sl = slice(2 if objects_only else 0, None)
        raw = x[sl] >= 0
        final = resolved[0, 0, sl].float().sigmoid() >= 0.5
        iou, purity, coverage = overlap(raw, gt, valid)
        sizes = (gt.sum((-1, -2)) / valid.sum()).cpu().numpy()
        self.sizes.append(sizes)

        def record(name, matrix, present):
            self.counts[name] += int(present.sum())
            matrix = matrix[present]
            a, r, c = assign(matrix, 0.75)
            b, _, _ = assign(matrix, 0.5)
            self.stages[name].append(np.stack([a, b >= 0.5]))
            return np.flatnonzero(present)[r], c

        best = iou.max(0)
        self.stages["oracle"].append(np.stack([best, best >= 0.5]))
        present = raw.flatten(1).any(1).cpu().numpy()
        rows, cols = record("one_to_one", iou, present)
        active = flags["active"][sl].cpu().numpy()
        record("gate", iou, active)
        record("nms", iou, flags["keep"][sl].cpu().numpy())
        pre = flags["before_owner"][sl]
        record("before_owner", overlap(pre, gt, valid)[0], pre.flatten(1).any(1).cpu().numpy())
        record("final", overlap(final, gt, valid)[0], final.flatten(1).any(1).cpu().numpy())
        native = tuple(out["aux_mask_logits"].shape[-2:])
        self.native.add(native)
        for stride in (16, 8, 4):
            shape = tuple(max(1, d // stride) for d in valid.shape)
            self.resolution(gt, valid, shape, f"gt_stride_{stride}")
        if native != tuple(d // 4 for d in valid.shape):
            self.resolution(gt, valid, native, "gt_aux_grid")
        hits = iou >= 0.5
        self.duplicate.append([int((hits.sum(0) > 1).sum()), len(gt)])
        chosen = np.zeros(len(iou))
        chosen[rows] = iou[rows, cols]
        vis = out["raw_visibility_logits"][0, t, sl].float().sigmoid().cpu().numpy()
        quality = out["mask_quality_logits"][0, t, sl].float().sigmoid().cpu().numpy()
        score = s[sl].float().sigmoid().cpu().numpy()
        # Change only object gates, preserving hand slots. No NMS or competition here.
        for name, values in [
            ("visibility", vis),
            ("quality", quality),
            ("mean", score),
            ("product", vis * quality),
            ("oracle_score", iou.max(1)),
        ]:
            use = values >= gate
            if not objects_only:
                use[:2] = active[:2]
            record("gate_only_" + name, iou, use & present)
        area = raw.flatten(1).float().mean(1).cpu().numpy()
        self.queries.append(
            np.stack(
                [
                    iou.max(1),
                    vis,
                    quality,
                    score,
                    active,
                    chosen,
                    area,
                    purity.max(1),
                    coverage.max(1),
                    ((coverage >= 0.5).sum(1) >= 2),
                ],
                1,
            )
        )
        if detail:
            for key, m in [("raw", raw), ("final", final), ("gt", gt)]:
                for a in (m & valid).cpu().numpy():
                    if a.any():
                        self.parts[key].append(components(a))

    def resolution(self, gt, valid, size, name):
        low = F.interpolate(gt[:, None].float(), size, mode="area")
        pred = (
            F.interpolate(low, valid.shape, mode="bilinear", align_corners=False)[:, 0] >= 0.5
        ) & valid
        v = ((pred & gt).sum((-2, -1)) / (pred | gt).sum((-2, -1)).clamp_min(1)).cpu().numpy()
        self.stages[name].append(np.stack([v, v >= 0.5]))

    def report(self, objects_only):
        if not self.sizes:
            raise ValueError("No visible GT in selected windows")
        size = np.concatenate(self.sizes)
        groups = dict(
            all=size > 0, small=size <= 0.01, medium=(size > 0.01) & (size <= 0.1), large=size > 0.1
        )
        stages = {}
        for name, rows in self.stages.items():
            a, b = np.concatenate(rows, axis=1)
            stages[name] = {
                k: dict(
                    n=int(m.sum()),
                    miou=float(a[m].mean()),
                    r50=float(b[m].mean()),
                    r75=float((a[m] >= 0.75).mean()),
                )
                for k, m in groups.items()
                if m.any()
            }
            if name in self.counts:
                n = self.counts[name]
                stages[name]["all"].update(
                    predictions=n, precision50=float(b.sum() / n) if n else None
                )
        transitions = {}
        chain = ["oracle", "one_to_one", "gate", "nms", "before_owner", "final"]
        for prev, cur in zip(chain[:-1], chain[1:], strict=True):
            left = np.concatenate(self.stages[prev], axis=1)[0] >= 0.75
            right = np.concatenate(self.stages[cur], axis=1)[0] >= 0.75
            transitions[f"{prev}->{cur}"] = {
                k: dict(lost=int((left & ~right & m).sum()), gained=int((~left & right & m).sum()))
                for k, m in groups.items()
            }
        q = np.stack(self.queries)
        objects = q[:, 0 if objects_only else 2 :].reshape(-1, q.shape[-1])
        good = objects[:, 0] >= 0.75
        fields = "best_iou visibility quality score active assigned_iou area purity coverage multi_gt".split()
        slots = {
            i + 2 * objects_only: dict(
                zip(fields, row.tolist(), strict=True),
                assigned_hits50=int((q[:, i, 5] >= 0.5).sum()),
            )
            for i, row in enumerate(q.mean(0))
        }
        scores = {
            name: calibration(objects[:, i], objects[:, 0]) for i, name in enumerate(fields[1:4], 1)
        }
        return dict(
            frames=len(q),
            aux_grids=sorted(self.native),
            stages=stages,
            transitions75=transitions,
            slots=slots,
            raw_gt_multiple_hits50=int(np.sum(self.duplicate, 0)[0]),
            gt_total=len(size),
            object_high_iou=int(good.sum()),
            rejected_high_iou=int((good & (objects[:, 4] == 0)).sum()),
            calibration=scores,
            fragmentation={
                k: dict(
                    n=len(v),
                    components=float(np.mean(v, 0)[0]),
                    largest_share=float(np.mean(v, 0)[1]),
                )
                for k, v in self.parts.items()
            },
        )


def score_plot(path, probe, objects_only):
    """Log-density scatter. A bin with many zero-IoU slots must remain visible."""
    q = np.stack(probe.queries)
    objects = q[:, 0 if objects_only else 2 :].reshape(-1, q.shape[-1])
    panels = []
    for i, title in enumerate(("Visibility", "Quality", "Combined score"), 1):
        counts, _, _ = np.histogram2d(
            objects[:, 0], objects[:, i], bins=100, range=((0, 1), (0, 1))
        )
        log = np.log1p(counts[::-1])
        image = cv2.applyColorMap(np.uint8(255 * log / log.max()), cv2.COLORMAP_VIRIDIS)
        panel = np.full((384, 368, 3), 25, np.uint8)
        panel[32:352, 32:352] = cv2.resize(image, (320, 320), interpolation=cv2.INTER_NEAREST)
        cv2.line(panel, (192, 32), (192, 351), (140, 140, 140))
        cv2.line(panel, (32, 112), (351, 112), (140, 140, 140))
        for label, pt in [
            (title, (32, 21)),
            ("1", (9, 42)),
            ("0", (9, 351)),
            ("0", (32, 373)),
            ("0.5", (177, 373)),
            ("1", (341, 373)),
            ("IoU .75", (36, 105)),
        ]:
            cv2.putText(
                panel, label, pt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA
            )
        panels.append(panel)
    if not cv2.imwrite(str(path), np.hstack(panels)):
        raise OSError(path)
