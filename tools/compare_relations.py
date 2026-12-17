"""Check for observed quality regressions on the same validation sets at a common epoch."""

import argparse
import json
from pathlib import Path

METRICS = {
    "epic": (
        "future_action_top5_macro_recall",
        "mask_recall75",
        "small_mask_recall75",
        "inner_edge_iou_2px",
        "contact_recall",
        "hand_mask_recall",
    ),
    "entity": ("mask_recall75", "small_mask_recall75", "inner_edge_iou_2px"),
}


def compare(baseline, compact, epoch=None):
    rows = [{r["epoch"]: r for r in history} for history in (baseline, compact)]
    if epoch is None:
        epoch = max(rows[0].keys() & rows[1].keys(), default=None)
    if epoch is None or any(epoch not in run for run in rows):
        raise ValueError("No matching epoch")
    a, b = [run[epoch] for run in rows]
    if a["optimizer_steps"] != b["optimizer_steps"]:
        raise ValueError("Different optimizer step counts")
    print(f"Epoch {epoch}   baseline / compact / delta (percentage points)")
    ok = True
    for source, metrics in METRICS.items():
        left, right = [row["validations"][source] for row in (a, b)]
        for name in (
            "windows",
            "visible_targets",
            "small_mask_targets",
            "contact_labels",
            "hand_visible_count",
            "future_noun_count",
        ):
            if left.get(name) != right.get(name):
                raise ValueError(f"Different validation counts for {source}.{name}")
        for name in metrics:
            x, y = left.get(name), right.get(name)
            if x is None or y is None:
                print(source, name, "missing")
                ok = False
            else:
                print(f"{source}.{name:<34} {100 * x:7.3f} {100 * y:7.3f} {100 * (y - x):+7.3f}")
                ok &= y >= x
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", type=Path, default=Path("outputs/epic_entityseg_detail/metrics.json")
    )
    parser.add_argument(
        "--compact", type=Path, default=Path("outputs/epic_entityseg_compact/metrics.json")
    )
    parser.add_argument("--epoch", type=int)
    args = parser.parse_args()
    if not compare(
        json.loads(args.baseline.read_text()), json.loads(args.compact.read_text()), args.epoch
    ):
        raise SystemExit("Missing or lower metric. Keep the baseline pending review.")
    print("No observed drop on the listed metrics. Repeat across seeds before promotion.")
