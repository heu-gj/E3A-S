"""Replay an epic_three checkpoint or fit a single training example in memory."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from e3a.checkpoint import checkpoint_model_config, load_checkpoint
from e3a.config import load_config
from e3a.data.collate import collate_windows
from e3a.data.loader import build_dataset
from e3a.experiments import anticipation_targets, data_sources
from e3a.models import E3A
from e3a.models.episode import forward_window
from e3a.query_preview import query_preview
from e3a.training.backbone import configure_backbone
from e3a.training.loop import train_epoch


def gradient_norms(model):
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        parts = name.split(".")
        key = (
            ".".join(parts[:2]) if parts[0] in ("entity_head", "entity_interactions") else parts[0]
        )
        values = groups.setdefault(key, [])
        if param.grad is not None:
            values.append(param.grad.detach().float().norm())
    return {k: float(torch.stack(v).norm()) if v else None for k, v in groups.items()}


@torch.inference_mode()
def inspect(model, batch, device, config, output, name, stamp):
    features = []

    def capture(module, inputs, result):
        features.append(result[-1].float().square().mean(0).sqrt().cpu().numpy())

    hook = model.entity_head.pixel_projection.register_forward_hook(capture)
    try:
        pred, _ = forward_window(
            model.eval(), batch, device, use_memory=False, segment_actions=False
        )
    finally:
        hook.remove()
    t = batch["rgb"].shape[1] - 1
    row = query_preview(batch, pred, t, config.evaluation, output, name, stamp)
    feature = features[0]
    heat = cv2.normalize(feature, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    heat = cv2.resize(heat, tuple(batch["rgb"].shape[-2:][::-1]))
    if not cv2.imwrite(
        str(output / f"{name}_pixel_rms_{stamp}.png"), cv2.applyColorMap(heat, cv2.COLORMAP_VIRIDIS)
    ):
        raise OSError("Could not save features")
    summary = {
        k: float(np.mean(row[k]))
        for k in ("best_raw_iou", "best_active_iou", "best_composite_iou")
        if k in row
    }
    summary.update(active=sum(row["active"]), feature_std=float(feature.std()))
    print(name, stamp, summary, flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("outputs/epic_three_bs4/last.pt"))
    p.add_argument("--source", choices=["all", "entity", "visor", "epic"], default="all")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path, default=Path("outputs/query_checks"))
    p.add_argument(
        "--fit-steps", type=int, default=0, help="Use train split only; never modifies checkpoint"
    )
    p.add_argument(
        "--component-grads",
        action="store_true",
        help="First fit step only: weighted loss gradients on shared queries",
    )
    p.add_argument(
        "--diagnose",
        action="store_true",
        help="Export offline features, attention, timeline and gradient comparisons",
    )
    p.add_argument(
        "--grad-samples",
        type=int,
        default=3,
        help="Training examples per source in diagnosis mode, 0 for images only",
    )
    p.add_argument(
        "--epic-samples",
        type=int,
        default=0,
        help="Extra seeded EPIC validation windows for semantic agreement statistics",
    )
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.epic_samples < 0 or (args.epic_samples and not args.diagnose):
        p.error("--epic-samples requires --diagnose and a nonnegative count")
    if args.diagnose and (args.fit_steps or args.source != "all" or args.grad_samples < 0):
        p.error("--diagnose requires all sources, no fitting and nonnegative --grad-samples")
    if args.component_grads and not args.fit_steps:
        p.error("--component-grads requires --fit-steps")
    if args.index < 0 or args.fit_steps < 0 or (args.fit_steps and args.source == "all"):
        p.error("Use nonnegative index and steps; select one source for fitting.")
    device = torch.device(args.device)
    cfg = load_config(
        Path(__file__).resolve().parents[1] / "configs", overrides=["experiment=epic_three"]
    )
    saved = load_checkpoint(args.checkpoint)
    contract = saved.get("training_contract", {})
    protocol = contract.get("optimization_protocol", {})
    cfg.training.loss = replace(cfg.training.loss, **protocol.get("loss", {}))
    cfg.training.matching = replace(cfg.training.matching, **protocol.get("matching", {}))
    cfg.evaluation = replace(cfg.evaluation, **protocol.get("evaluation", {}))
    cfg.anticipation = replace(cfg.anticipation, **protocol.get("anticipation", {}))
    arch = checkpoint_model_config(cfg.model, saved)
    cfg.model = arch
    arch.backbone_autocast = device.type == "cuda" and arch.backbone_autocast
    model = E3A(arch)
    model.load_state_dict(saved["model"], strict=True)
    pending = saved.get("pending_epoch") or {}
    epoch = saved.get("epoch", 0) + int(bool(pending))
    partial = pending.get("partial") or {}
    result = pending.get("result") or (saved.get("history") or [{}])[-1]
    batch_no = partial.get("steps", result.get("optimizer_steps", 0)) + partial.get(
        "skipped", result.get("skipped_batches", 0) if not partial else 0
    )
    counters = partial or result
    if counters.get("source_steps"):
        batch_no = sum(counters["source_steps"].values()) + counters.get(
            "skipped", counters.get("skipped_batches", 0)
        )
    split = "train" if args.fit_steps else "val"
    output = args.output / f"e{epoch:03}_b{batch_no:06}_{split}_{args.index}"

    category_names = saved.get("visor_category_names")
    del saved
    model.to(device)
    configure_backbone(model, cfg.training, epoch=None)
    sources = data_sources(cfg)
    for key, source in sources.items():
        data = source.data
        for field, value in contract.get("source_data", {}).get(key, {}).items():
            if field in ("root", "epic_rgb_root", "epic_annotations"):
                if value:
                    setattr(data, field, Path(value))
            elif field in (
                "image_size",
                "frames_per_window",
                "epic_verified_frames",
                "target_annotations",
                "window_stride",
                "frame_stride",
                "epic_sample_period_sec",
                "epic_gap_sec",
                "epic_lookback_sec",
                "entityseg_buckets",
            ):
                setattr(data, field, value)
    if args.diagnose:
        from e3a.diagnostics import diagnose

        diagnose(model, sources, arch, cfg, device, args, epoch, batch_no, category_names)
        return
    output.mkdir(parents=True, exist_ok=True)
    for key in sources if args.source == "all" else [args.source]:
        source = sources[key]
        ds = build_dataset(source, split)
        item = ds[args.index]
        if "_decode_error" in item:
            raise ValueError(item["_decode_error"])
        if key != "epic" and not (item["annotations"]["instance_map"] > 0).any():
            raise ValueError("No labeled mask; choose another --index")
        batch = collate_windows([item])
        name = "anticipation" if key == "epic" else key
        before = inspect(model, batch, device, cfg, output, name, "initial")
        if not args.fit_steps:
            continue
        params = [v for v in model.parameters() if v.requires_grad]
        optim = torch.optim.AdamW(
            params,
            lr=contract.get("learning_rate", 1e-4),
            weight_decay=contract.get("weight_decay", 0.01),
        )
        targets = anticipation_targets(source, arch, None)
        cfg.training.log_every = 0
        cfg.training.max_grad_norm = contract.get("max_grad_norm", 1.0)
        with (output / f"{key}_fit.jsonl").open("w") as stream:
            for i in range(1, args.fit_steps + 1):
                grads = {}
                log = i == 1 or i % 10 == 0 or i == args.fit_steps
                component_norms = {}

                def measure(components, norms=component_norms):
                    for name, loss in components.items():
                        grad = (
                            torch.autograd.grad(
                                loss, model.entity_queries, retain_graph=True, allow_unused=True
                            )[0]
                            if loss.requires_grad
                            else None
                        )
                        norms[name] = None if grad is None else float(grad.detach().float().norm())

                result = train_epoch(
                    model,
                    [batch],
                    optim,
                    cfg.training,
                    device,
                    anticipation_targets=targets,
                    anticipation_config=cfg.anticipation,
                    inspect_components=measure if args.component_grads and i == 1 else None,
                    use_memory=False,
                    registered_depth=False,
                    inspect_gradients=(lambda m, grads=grads: grads.update(gradient_norms(m)))
                    if log
                    else None,
                )
                record = {"step": i, "losses": result.losses}
                if component_norms:
                    record["weighted_query_grad_l2"] = component_norms
                    print("Weighted query gradients", component_norms, flush=True)
                if log:
                    record["preclip_grad_l2"] = grads
                    print(i, result.losses["total"], grads, flush=True)
                if i == 1:
                    record["initial"] = before
                if i == args.fit_steps:
                    record["final"] = inspect(model, batch, device, cfg, output, name, "fitted")
                print(json.dumps(record, allow_nan=False), file=stream, flush=True)
    print(output.resolve())


if __name__ == "__main__":
    main()
