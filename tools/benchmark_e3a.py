"""Single-device E3A model benchmark on an annotated EPIC/VISOR training window."""

import argparse
import gc
import itertools
import json
import math
import os
import statistics
import time
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from unittest.mock import patch

import torch

from e3a.config import load_config
from e3a.data.collate import collate_windows
from e3a.data.loader import build_dataset
from e3a.experiments import anticipation_targets, data_sources, resolve_model_config
from e3a.geometry import entity_state as geometry
from e3a.models import E3A
from e3a.models import e3a as network
from e3a.models.episode import forward_window
from e3a.training.backbone import configure_backbone
from e3a.training.loop import train_epoch

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Case:
    frames: int = 8
    height: int = 432
    width: int = 768
    objects: int = 64
    detail: bool = True
    compact: bool = False


def cases(sweep):
    base = Case()
    if not sweep:
        return [base]
    return [
        base,
        replace(base, compact=True),
        replace(base, detail=False),
        replace(base, objects=32),
        replace(base, objects=32, detail=False),
        replace(base, height=288, width=512),
        replace(base, height=544, width=960),
        replace(base, frames=16),
    ]


def parameters(model):
    result = defaultdict(lambda: {"total": 0, "trainable": 0})
    for name, p in model.named_parameters():
        key = name.split(".")[0]
        if name.startswith("entity_head.detail."):
            key = "mask_detail"
        if name.startswith("backbone.model."):
            key = "backbone." + name.split(".")[2]
        for group in (key, "all"):
            result[group]["total"] += p.numel()
            if p.requires_grad:
                result[group]["trainable"] += p.numel()
    return dict(result)


def sync(cuda):
    if cuda:
        torch.cuda.synchronize()


def measure(fn, cuda, warmup, repeats):
    for _ in range(warmup):
        fn()
    sync(cuda)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        sync(cuda)
        samples.append((time.perf_counter() - start) * 1000)
    result = {
        "median_ms": statistics.median(samples),
        "p95_ms": sorted(samples)[math.ceil(0.95 * repeats) - 1],
        "mean_ms": statistics.mean(samples),
        "samples_ms": samples,
    }
    if cuda:
        result.update(
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        )
    return result


def _old_depth_median(depth):
    return depth.detach().float().flatten(1).median(dim=1).values


def _old_measure(predictions, config):
    # Reference from acb251e. Keep the old intermediate lifetimes for peak memory.
    points, valid = geometry._point_map(predictions)
    probs = predictions["mask_logits"].float().sigmoid()
    support = probs >= config.mask_threshold
    weights = probs.masked_fill(~support, 0)
    centers, visible, variance = geometry.pool_centers(points, valid, weights)
    visible &= predictions["visibility_logits"].sigmoid() >= config.visibility_threshold
    predictions.update(
        entity_centers_3d=centers.masked_fill(~visible[..., None], 0),
        entity_center_valid=visible,
        entity_center_variance=variance.masked_fill(~visible[..., None], 0),
        entity_center_mask_area=(support & valid.unsqueeze(2)).sum(dim=(-1, -2)),
    )


@contextmanager
def reference_geometry():
    # Single-process benchmark only. No model parameters or checkpoint changes.
    with (
        patch.object(geometry, "_weighted_sums", geometry._direct_sums),
        patch.object(network, "measure_entities", _old_measure),
        patch.object(geometry, "_depth_median", _old_depth_median),
    ):
        yield


def snapshot(forward):
    out, _ = forward()
    keys = (
        "entity_centers_3d",
        "entity_center_variance",
        "entity_center_valid",
        "entity_center_mask_area",
        "contact_logits",
        "future_target_logits",
        "future_verb_logits",
        "future_noun_logits",
    )
    values = {key: out[key].cpu() for key in keys}
    values["depth_median"] = geometry._depth_median(out["depth"]).cpu()
    return values


def _timed(fn, key, mark):
    def timed(*args, **kwargs):
        mark(key)
        try:
            return fn(*args, **kwargs)
        finally:
            mark(None)

    return timed


def stages(model, forward, cuda, repeats):
    # Exclusive intervals: interactions and coarse geometry are nested inside VGGT.
    modules = {
        "backbone": model.backbone,
        "dense_head": model.backbone.model.dense_head,
        "coarse_geometry": model.coarse_geometry,
        "mask_head": model.entity_head,
        "mask_detail": model.entity_head.detail,
        "relations": model.relation_head,
        "anticipation": model.anticipation_head,
        **{f"interaction_{k}": v for k, v in model.entity_interactions.items()},
    }
    marks = []
    functions = [
        (network, "measure_entities", "measurement_other"),
        (geometry, "_point_map", "point_map"),
        (geometry, "_mask_weights", "mask_weights_area"),
        (geometry, "_moments", "center_moments"),
        (network, "entity_geometry_features", "geometry_features"),
        (geometry, "_depth_median", "depth_median"),
        (network, "pair_features", "pair_motion"),
    ]
    handles = []

    def mark(key):
        if cuda:
            stamp = torch.cuda.Event(enable_timing=True)
            stamp.record()
        else:
            stamp = time.perf_counter()
        marks.append((key, stamp))

    samples = defaultdict(list)
    patches = ExitStack()
    try:
        for owner, name, key in functions:
            patches.enter_context(
                patch.object(owner, name, _timed(getattr(owner, name), key, mark))
            )
        for key, module in modules.items():
            if module is None:
                continue
            module_key = key
            handles.append(module.register_forward_pre_hook(lambda m, a, k=module_key: mark(k)))
            handles.append(module.register_forward_hook(lambda m, a, out: mark(None)))
        for _ in range(repeats):
            marks.clear()
            mark("other")
            forward()
            mark(None)
            sync(cuda)
            stack = []
            totals = defaultdict(float)
            for (key, start), (_, end) in itertools.pairwise(marks):
                if key is None:
                    stack.pop()
                else:
                    stack.append(key)
                totals[stack[-1]] += start.elapsed_time(end) if cuda else (end - start) * 1000
            for key, elapsed in totals.items():
                samples[key].append(elapsed)
    finally:
        patches.close()
        for handle in handles:
            handle.remove()
    return {key: statistics.mean(values) for key, values in samples.items()}


def original_other_ms(timings):
    # Sum exclusive slices to compare with the original, unsplit "other" timer.
    return sum(
        timings.get(key, 0.0)
        for key in (
            "other",
            "measurement_other",
            "point_map",
            "mask_weights_area",
            "center_moments",
            "geometry_features",
            "depth_median",
            "pair_motion",
        )
    )


def prepare(cfg, frames):
    source = data_sources(cfg)["epic"]
    source.data = replace(source.data, frames_per_window=frames, epic_sample_period_sec=4 / frames)
    ds = build_dataset(source, "train")
    # Resolve exactly the same label sets as the training entry point.
    from types import SimpleNamespace

    arch, _ = resolve_model_config(cfg, {"epic": source}, {"epic": SimpleNamespace(dataset=ds)})
    indices = {
        w.narration_id: i
        for i, w in enumerate(ds.windows)
        if any(f.visor_image and w.objects.get(f.visor_image.name) for f in w.frames)
    }
    if not indices:
        raise ValueError("No labeled EPIC window. Check VISOR_ROOT and EPIC_RGB_ROOT.")
    return source, ds, indices, arch


def benchmark(case, cfg, prepared, uid, args, row):
    source, ds, indices, arch = prepared
    ds.image_size = (case.height, case.width)
    sample = ds[indices[uid]]
    batch = collate_windows([sample])
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    batch["rgb"] = batch["rgb"].to(device)
    arch = replace(
        arch,
        num_entity_queries=case.objects + 2,
        refine_masks=case.detail,
        compact_relations=case.compact,
    )
    torch.manual_seed(cfg.training.seed)
    model = E3A(arch).to(device)
    configure_backbone(model, cfg.training, epoch=1)
    model.eval()
    row.update(
        parameters=parameters(model),
        sample_id=uid,
        annotated_frames=int(batch["annotations"]["mask_available"].sum()),
        period_sec=source.data.epic_sample_period_sec,
        backbone_width=arch.backbone_embed_dim,
    )

    def forward():
        return forward_window(model, batch, device)

    def standalone():
        model.backbone(batch["rgb"])

    with torch.inference_mode():
        row["standalone_vggt"] = measure(standalone, cuda, args.warmup, args.runs)
        if cuda:
            torch.cuda.empty_cache()
        result = measure(forward, cuda, args.warmup, args.runs)
        row["inference"] = result
        row["overhead_percent"] = 100 * (result["mean_ms"] / row["standalone_vggt"]["mean_ms"] - 1)
        result["windows_per_s"] = 1000 / result["mean_ms"]
        result["frames_per_s"] = case.frames * result["windows_per_s"]
        row["exclusive_stage_ms"] = stages(model, forward, cuda, min(5, args.runs))
        row["original_other_ms"] = original_other_ms(row["exclusive_stage_ms"])
        if args.compare_geometry or args.compare_moments:
            current = snapshot(forward)
            if cuda:
                torch.cuda.empty_cache()
            reference_path = (
                patch.object(geometry, "_weighted_sums", geometry._direct_sums)
                if args.compare_moments
                else reference_geometry()
            )
            with reference_path:
                old = measure(forward, cuda, args.warmup, args.runs)
                old_stages = stages(model, forward, cuda, min(5, args.runs))
                reference = snapshot(forward)
            errors = {}
            row["max_absolute_error"] = {}
            for name, value in current.items():
                if value.is_floating_point():
                    different = value != reference[name]
                    diff = (value - reference[name]).abs().masked_fill(~different, 0)
                    peak = float(diff.max())
                    row["max_absolute_error"][name] = peak if math.isfinite(peak) else None
                try:
                    torch.testing.assert_close(
                        value,
                        reference[name],
                        rtol=0 if name == "depth_median" else 1e-5,
                        atol=0 if name == "depth_median" else 1e-6,
                        equal_nan=name == "depth_median",
                        msg=lambda msg, n=name: f"{n}: {msg}",
                    )
                except AssertionError as exc:
                    errors[name] = str(exc)
            row["geometry_errors"] = errors
            row["reference_inference"] = old
            row["reference_stage_ms"] = old_stages
            row["reference_original_other_ms"] = original_other_ms(old_stages)
            print(
                f"Original other group (ms) {row['reference_original_other_ms']:.2f} -> {row['original_other_ms']:.2f}"
            )
            row["checked_outputs"] = list(current)
            row["geometry_saved_ms"] = old["median_ms"] - result["median_ms"]
            print(
                "Reference stages (ms)",
                {k: round(v, 2) for k, v in old_stages.items()},
            )
            print(
                f"Median E3A (ms) {old['median_ms']:.2f} -> {result['median_ms']:.2f}, saved {row['geometry_saved_ms']:.2f}"
            )
            if cuda:
                print(
                    f"Peak allocated (MiB) {old['peak_allocated_mib']:.1f} -> {result['peak_allocated_mib']:.1f}"
                )
            print(
                "Center moments (ms)",
                round(old_stages["center_moments"], 2),
                "->",
                round(row["exclusive_stage_ms"]["center_moments"], 2),
            )
            print("Max absolute errors", row["max_absolute_error"])
            if errors:
                print("Geometry check FAILED:", ", ".join(errors), flush=True)
                return
            print("Geometry check passed", flush=True)
        if not args.no_flops:
            try:
                from torch.utils.flop_counter import FlopCounterMode

                with FlopCounterMode(display=False) as counter:
                    forward()
                row["estimated_forward_gflops"] = counter.get_total_flops() / 1e9
            except torch.cuda.OutOfMemoryError:
                raise
            except (
                ImportError,
                NotImplementedError,
                RuntimeError,
                ValueError,
                TypeError,
                AssertionError,
            ) as exc:
                row["flop_error"] = str(exc)
    if args.inference_only:
        return
    if cuda:
        torch.cuda.empty_cache()
    settings = replace(
        cfg.training, loss=replace(cfg.training.loss, mask_boundary=float(case.detail))
    )
    targets = anticipation_targets(source, arch, None)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )

    def step():
        epoch = train_epoch(
            model,
            [batch],
            optimizer,
            settings,
            device,
            anticipation_targets=targets,
            anticipation_config=cfg.anticipation,
            use_memory=False,
            registered_depth=False,
        )
        if not epoch.loss_counts.get("mask_dice") or not epoch.loss_counts.get("future_action"):
            raise ValueError("Benchmark requires both mask and action supervision.")
        row["training_counts"] = epoch.loss_counts

    row["training"] = measure(step, cuda, args.warmup, args.train_runs)


def summary(rows):
    print(
        "T  HxW      Obj Detail Slim  VGGTms  E3Ams  P95ms  Win/s  InferMiB  StepMs  TrainMiB  GFLOPs"
    )

    def number(value):
        return "-" if value is None else f"{value:.1f}"

    for row in rows:
        inf = row.get("inference", {})
        train = row.get("training", {})
        shape = f"{row['height']}x{row['width']}"
        values = [
            row.get("standalone_vggt", {}).get("median_ms"),
            inf.get("median_ms"),
            inf.get("p95_ms"),
            inf.get("windows_per_s"),
            inf.get("peak_allocated_mib"),
            train.get("median_ms"),
            train.get("peak_allocated_mib"),
            row.get("estimated_forward_gflops"),
        ]
        print(
            f"{row['frames']:2} {shape:9} {row['objects']:3} {row['detail']!s:6} {row['compact']!s:5}",
            " ".join(f"{number(value):7}" for value in values),
            "OOM" if "oom" in row else "",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--sweep", action="store_true", help="Compare eight one-window settings")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--train-runs", type=int, default=3)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument(
        "--compare-moments",
        action="store_true",
        help="Enable CUDA block pooling and isolate its effect against the previous optimized geometry",
    )
    comparison.add_argument(
        "--compare-geometry",
        action="store_true",
        help="Replay pre-optimization geometry and check outputs before training",
    )
    parser.add_argument("--no-flops", action="store_true")
    parser.add_argument("--inference-only", action="store_true")
    parser.add_argument(
        "--random-init", action="store_true", help="Benchmark even without pretrained weights"
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmark_e3a.json"))
    args = parser.parse_args()
    if min(args.runs, args.warmup, args.train_runs) < 1:
        parser.error("Warmup and repeat counts must be positive")
    cuda = args.device == "cuda"
    if cuda and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Run inside the e3a CUDA environment.")
    if args.compare_moments:
        if not cuda:
            parser.error("--compare-moments requires CUDA")
        os.environ["E3A_BLOCK_MOMENTS"] = "1"
    cfg = load_config(ROOT / "configs", overrides=["experiment=epic_entityseg_detail"])
    if args.random_init:
        cfg.model.backbone_checkpoint = None
    elif not cfg.model.backbone_checkpoint or not Path(cfg.model.backbone_checkpoint).is_file():
        parser.error("Set VGGT_OMEGA_CHECKPOINT or explicitly choose --random-init.")
    cfg.model.backbone_autocast = cuda
    cfg.loader.num_workers = 0
    plan = cases(args.sweep)
    print("Selecting one shared EPIC training sample with VISOR masks...", flush=True)
    prepared = {n: prepare(cfg, n) for n in sorted({case.frames for case in plan})}
    shared = set.intersection(*(set(item[2]) for item in prepared.values()))
    if not shared:
        parser.error("No common annotated sample across frame rates")
    uid = min(shared)
    report = {
        "device": torch.cuda.get_device_name() if cuda else "cpu",
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "pretrained_backbone": not args.random_init,
        "reference": "direct moments only"
        if args.compare_moments
        else ("original geometry" if args.compare_geometry else None),
        "blocked_moments_requested": os.environ.get("E3A_BLOCK_MOMENTS") == "1",
        "batch_size": 1,
        "warmup": args.warmup,
        "results": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(report["device"], uid, flush=True)
    for case in plan:
        print(case, flush=True)
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
        row = asdict(case)
        try:
            benchmark(case, cfg, prepared[case.frames], uid, args, row)
        except torch.cuda.OutOfMemoryError as exc:
            row["oom"] = str(exc)
            print("CUDA OOM, continuing with next case.", flush=True)
        report["results"].append(row)
        tmp = args.output.with_suffix(args.output.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        tmp.replace(args.output)
        if "exclusive_stage_ms" in row:
            print("Stage ms", {k: round(v, 2) for k, v in row["exclusive_stage_ms"].items()})
        if "flop_error" in row:
            print("FLOP estimation unavailable:", row["flop_error"])
        if "parameters" in row:
            print("Parameters:", row["parameters"]["all"], flush=True)
        print("Saved", args.output, flush=True)
    summary(report["results"])
    if any(row.get("geometry_errors") for row in report["results"]):
        raise SystemExit(
            "Geometry mismatch. Inspect geometry_errors in JSON before using the optimized path."
        )


if __name__ == "__main__":
    main()
