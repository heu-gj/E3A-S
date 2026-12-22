"""Offline, single-device V3.1 diagnostics. No optimizer, no training writes."""

import argparse
import json
import os
import random
import zipfile
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from e3a.artifacts import atomic_output
from e3a.probe_features import capture, snapshots
from e3a.probe_masks import Probe, score_plot
from e3a.probe_tasks import aggregate, conflicts, forecast, gradients


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Destination zip")
    parser.add_argument(
        "--sources",
        choices=["entity", "visor", "epic"],
        nargs="+",
        default=["entity", "visor", "epic"],
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="Segmentation windows per source (0 = all)"
    )
    parser.add_argument("--visuals", type=int, default=3)
    parser.add_argument("--epic-samples", type=int, default=128)
    parser.add_argument("--grad-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--reference-backbone", type=Path, help="Optional original VGGT-Omega weights"
    )
    parser.add_argument(
        "--subset-report", type=Path, help="Completed EPIC retry JSON inside the JPEG root"
    )
    parser.add_argument(
        "--compare-checkpoint",
        type=Path,
        help="Optional earlier E3A checkpoint for parameter drift",
    )
    args = parser.parse_args()
    if min(args.limit, args.visuals, args.grad_samples, args.epic_samples) < 0 or (
        "epic" in args.sources and not args.epic_samples
    ):
        parser.error("Use nonnegative counts and at least one EPIC sample if selected")
    if args.output and args.output.suffix != ".zip":
        parser.error("Output must be a .zip file")
    return args


@torch.inference_mode()
def validation(name, ds, model, cfg, device, args, root, names, reference=False):
    from e3a.data.entity_targets import build_entity_targets
    from e3a.diagnostics import _batches, _save
    from e3a.models.episode import forward_window
    from e3a.preview import action_preview
    from e3a.semantics import epic_names

    epic = name == "epic"
    limit = args.epic_samples if epic else args.limit or len(ds)
    total = min(limit, len(ds))
    if reference:
        total = min(total, args.visuals)
    order = list(range(len(ds)))
    if epic:
        random.Random(args.seed).shuffle(order)
        labels = tuple(epic_names(cfg.data.epic_annotations, k) for k in ["verb", "noun"])
    record = dict(dataset_windows=len(ds), indices=[], visuals={})
    probe = Probe()
    rows = []
    donor = None
    for i, batch in _batches(ds, order, name):
        if epic:
            t = batch["rgb"].shape[1] - 1
            ids = None
        else:
            a = batch["annotations"]
            targets = build_entity_targets(a, 0, device)
            frames = targets.visible.any(1).nonzero().flatten().tolist()
            if not frames:
                continue
            t = frames[-1]
            ids = a["instance_map"][0, t].long().masked_fill(~targets.pixel_valid[t].cpu(), -1)
            objects_only = "object_slots_only" in a
        visual = len(record["indices"]) < args.visuals
        inputs = []
        with ExitStack() as stack:
            if visual:
                data = stack.enter_context(capture(model, batch, t))
            if epic:
                stack.enter_context(
                    model.anticipation_head.register_forward_pre_hook(
                        lambda m, a, k, inputs=inputs: inputs.append((a, k)), with_kwargs=True
                    )
                )
            out, _ = forward_window(model, batch, device, use_memory=False, segment_actions=False)
        if visual:
            folder = root / name / str(i)
            report = snapshots(folder, batch, t, out, data, ids)
            if epic:
                image, report["prediction"] = action_preview(
                    model,
                    batch,
                    device,
                    labels,
                    evaluation=cfg.evaluation,
                    category_names=names,
                    out=out,
                )
                _save(folder / "grounding.jpg", image)
            record["visuals"][i] = report
            del data
        if not reference:
            if epic:
                row, donor = forecast(model, inputs[0], out, batch, donor)
                rows.append(row)
            else:
                for f in frames:
                    probe.frame(
                        out,
                        f,
                        targets.masks[f, targets.visible[f]],
                        targets.pixel_valid[f],
                        objects_only,
                        model.geometry_config.visibility_threshold,
                        visual,
                    )
        del out
        record["indices"].append(i)
        done = len(record["indices"])
        if done % 25 == 0 or done == total or done == 1:
            print(f"{name} {done}/{total}", flush=True)
        if done >= total:
            break
    if not record["indices"]:
        raise ValueError(f"No usable {name} windows")
    if not reference:
        if epic:
            record.update(ablation=aggregate(rows), examples=rows)
        else:
            record.update(probe.report(objects_only))
            score_plot(root / f"{name}_scores.png", probe, objects_only)
            for stage, result in record["stages"].items():
                print(stage, result["all"], flush=True)
    return record


def run(args, root):
    from e3a.checkpoint import checkpoint_model_config, load_checkpoint
    from e3a.config import load_config
    from e3a.data.loader import build_dataset
    from e3a.diagnostics import _batches
    from e3a.experiments import anticipation_targets, data_sources
    from e3a.models import E3A
    from e3a.training.backbone import configure_backbone, configure_backbone_mode

    cfg = load_config(
        Path(__file__).resolve().parents[1] / "configs", overrides=["experiment=epic_v31"]
    )
    saved = load_checkpoint(args.checkpoint)
    arch = checkpoint_model_config(cfg.model, saved)
    if not (arch.detail_ownership and arch.geometry_ownership and arch.entity_v2):
        raise ValueError("Expected a V3.1 window decoder")
    protocol = saved.get("training_contract", {}).get("optimization_protocol", {})
    if args.grad_samples:
        if not all(k in protocol for k in ("matching", "loss", "anticipation")):
            raise ValueError(
                "Gradient probes need the training contract. Use --grad-samples 0 for inference."
            )
        cfg = replace(
            cfg,
            training=replace(
                cfg.training,
                matching=replace(cfg.training.matching, **protocol["matching"]),
                loss=replace(cfg.training.loss, **protocol["loss"]),
            ),
            anticipation=replace(cfg.anticipation, **protocol["anticipation"]),
        )
        contract = saved["training_contract"]
        keys = [
            "freeze_backbone",
            "backbone_train_from_layer",
            "freeze_geometry_heads",
            "backbone_warmup_epochs",
        ]
        cfg = replace(
            cfg, training=replace(cfg.training, **{k: contract[k] for k in keys if k in contract})
        )
    sources = data_sources(cfg)
    names = saved.get("visor_category_names") or {}
    model = E3A(arch)
    model.load_state_dict(saved["model"], strict=True)
    epoch = saved.get("epoch", 1)
    del saved
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    result = dict(
        checkpoint=str(args.checkpoint),
        epoch=epoch,
        seed=args.seed,
        subset=os.getenv("E3A_EPIC_RETRY_REPORT"),
        device=str(device),
    )

    def publish(destination):
        (root / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        with (
            atomic_output(destination) as pending,
            zipfile.ZipFile(pending, "w", zipfile.ZIP_DEFLATED) as z,
        ):
            for f in sorted(root.rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(root))

    if args.compare_checkpoint:
        from e3a.probe_tasks import drift

        result["drift"] = drift(model, load_checkpoint(args.compare_checkpoint)["model"])
        result["compared_to"] = str(args.compare_checkpoint)
    for name in args.sources:
        result[name] = validation(
            name, build_dataset(sources[name], "val"), model, cfg, device, args, root, names
        )
    if args.grad_samples or args.reference_backbone:
        partial = args.output.with_suffix(".inference.zip")
        publish(partial)
        print(f"Saved inference before optional probes: {partial}", flush=True)
    if args.grad_samples:
        configure_backbone(model, cfg.training, epoch=max(epoch, 1))
        model.train()
        configure_backbone_mode(model)
        samples = {}
        for name in args.sources:
            source = sources[name]
            targets = anticipation_targets(source, arch, None)
            ds = build_dataset(source, "train")
            order = list(range(len(ds)))
            random.Random(args.seed).shuffle(order)
            samples[name] = []
            reports = result[name]["gradients"] = []
            for i, batch in _batches(ds, order, name):
                print(f"{name} gradients {len(reports) + 1}/{args.grad_samples}", flush=True)
                stats, vectors = gradients(model, batch, targets, cfg, device)
                reports.append(dict(index=i, **stats))
                samples[name].append(vectors)
                if len(reports) == args.grad_samples:
                    break
            if len(reports) != args.grad_samples:
                raise ValueError(f"Insufficient {name} gradient samples")
            del ds
        result["sampled_gradient_conflicts"] = conflicts(samples)
    if args.reference_backbone and args.visuals:
        from e3a.models.backbones import VGGTOmegaBackbone

        model.eval()
        model.backbone.to("cpu")
        model.backbone = (
            VGGTOmegaBackbone(
                args.reference_backbone,
                autocast=arch.backbone_autocast,
                embed_dim=arch.backbone_embed_dim,
            )
            .to(device)
            .eval()
        )
        result["reference"] = {}
        for name in args.sources:
            result["reference"][name] = validation(
                name,
                build_dataset(sources[name], "val"),
                model,
                cfg,
                device,
                args,
                root / "reference",
                names,
                True,
            )
    publish(args.output)


def main():
    args = options()
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.subset_report:
        os.environ.update(
            E3A_EPIC_FRAMES=str(args.subset_report.resolve().parent),
            E3A_EPIC_STRICT="1",
            E3A_EPIC_RETRY_REPORT=str(args.subset_report.resolve(strict=True)),
        )
    os.environ.setdefault("EPIC_RGB_ROOT", "/data2/gaojia/datasets/EPIC-KITCHENS")
    os.environ.setdefault(
        "EPIC_ANNOTATIONS", "/data2/gaojia/code/epic-kitchen/epic-kitchens-100-annotations"
    )
    os.environ.setdefault("VISOR_ROOT", "/data2/gaojia/datasets/EPIC-VISOR/VISOR")
    os.environ.setdefault("ENTITYSEG_ROOT", "/data2/gaojia/datasets/EntitySeg")
    path = args.output or args.checkpoint.parent / f"diagnostics_v31_{args.checkpoint.stem}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        root = Path(tmp)
        args.output = path
        run(args, root)
    print(f"Saved {path} (may contain RGB frames)")


if __name__ == "__main__":
    main()
