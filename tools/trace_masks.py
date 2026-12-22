"""Trace a V3.1 GT instance in the same validation sample as the training preview."""

import argparse
import json
import os
from pathlib import Path

import torch

from e3a.checkpoint import checkpoint_model_config, load_checkpoint
from e3a.config import load_config
from e3a.data.loader import build_dataset
from e3a.experiments import data_sources
from e3a.mask_trace import mask_variants, trace_frame
from e3a.models import E3A
from e3a.models.episode import forward_window
from e3a.preview import _example


def sweep(model, ds, device, cfg, args):
    from collections import defaultdict

    from e3a.artifacts import atomic_output
    from e3a.data.collate import collate_windows
    from e3a.data.entity_targets import build_entity_targets
    from e3a.evaluation.metrics import EntityMetrics, HandMetrics

    stats, hands = defaultdict(EntityMetrics), defaultdict(HandMetrics)
    total = min(len(ds), args.limit or len(ds))
    if total <= 0:
        raise ValueError("No windows to evaluate")
    for i in range(total):
        batch = collate_windows([ds[i]])
        out, _ = forward_window(model, batch, device, use_memory=False, segment_actions=False)
        annotations = batch["annotations"]
        targets = build_entity_targets(annotations, 0, device)
        boxes = out["boxes_cxcywh"][0].float()
        for name, masks in mask_variants(out, cfg, model.geometry_config.visibility_threshold):
            detected = masks.flatten(2).any(2)
            if "object_slots_only" in annotations:
                detected[:, :2] = False
            stats[name].update(masks, boxes, detected, targets, cfg.iou_threshold)
            if "hand_instance_ids" in annotations:
                hands[name].update(
                    masks, detected, targets, annotations["hand_instance_ids"][0], cfg.iou_threshold
                )
        del out, masks
        if (i + 1) % 50 == 0 or i + 1 == total:
            print(f"{args.source} {i + 1}/{total}", flush=True)
    directory = args.output or args.checkpoint.parent / "mask_trace" / args.checkpoint.stem
    suffix = f"_first{total}" if total < len(ds) else ""
    path = directory / f"{args.source}_sweep{suffix}.json"
    report = {
        "checkpoint": str(args.checkpoint),
        "source": args.source,
        "windows": total,
        "metrics": {},
    }
    print("variant                mIoU     R50     R75 small75 precision  Q/frame")
    for name, metric in stats.items():
        row = metric.compute()
        if name in hands:
            row.update(hands[name].compute())
        report["metrics"][name] = row
        keys = (
            "mean_mask_iou",
            "mask_recall",
            "mask_recall75",
            "small_mask_recall75",
            "annotated_mask_precision",
        )
        line = " ".join(f"{100 * row[k]:7.2f}" if row[k] is not None else "      -" for k in keys)
        print(f"{name:20s} {line} {row['active_queries_per_labeled_frame'] or 0:7.2f}")
    with atomic_output(path) as tmp:
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source", choices=["entity", "visor"], required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gt", type=int)
    mode.add_argument(
        "--sweep", action="store_true", help="Compare six policies on validation windows"
    )
    parser.add_argument("--limit", type=int, help="Only the first N windows for a smoke test")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("EPIC_RGB_ROOT", "/data2/gaojia/datasets/EPIC-KITCHENS")
    os.environ.setdefault(
        "EPIC_ANNOTATIONS", "/data2/gaojia/code/epic-kitchen/epic-kitchens-100-annotations"
    )
    os.environ.setdefault("VISOR_ROOT", "/data2/gaojia/datasets/EPIC-VISOR/VISOR")
    os.environ.setdefault("ENTITYSEG_ROOT", "/data2/gaojia/datasets/EntitySeg")
    cfg = load_config(
        Path(__file__).resolve().parents[1] / "configs", overrides=["experiment=epic_v31"]
    )
    saved = load_checkpoint(args.checkpoint)
    arch = checkpoint_model_config(cfg.model, saved)
    if not arch.detail_ownership:
        parser.error("Expected a V3.1 detail ownership checkpoint")
    model = E3A(arch)
    model.load_state_dict(saved["model"], strict=True)
    del saved
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    ds = build_dataset(data_sources(cfg)[args.source], "val")
    if args.sweep:
        return sweep(model, ds, device, cfg.evaluation, args)
    batch, t, index = _example(ds, False)
    out, _ = forward_window(model, batch, device, use_memory=False, segment_actions=False)
    directory = (
        args.output
        or args.checkpoint.parent
        / "mask_trace"
        / args.checkpoint.stem
        / f"{args.source}_gt{args.gt}"
    )
    result = trace_frame(
        batch,
        out,
        t,
        cfg.evaluation,
        model.geometry_config.visibility_threshold,
        directory,
        args.gt,
    )
    print(f"{args.source} val #{index}, frame {t + 1} -> {directory}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
