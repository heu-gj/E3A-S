"""Plan, benchmark and optionally materialize the exact EPIC windows used by E3A."""

import argparse
import json
import os
import random
import shutil
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from e3a.artifacts import atomic_output
from e3a.config import load_config
from e3a.data.epic_frames import digest, extract, extract_pyav, folder, lookup, read_window
from e3a.data.loader import build_dataset
from e3a.data.video import epic_file_origin, read_frames_with_layout
from e3a.experiments import data_sources

GIB = 1024**3


def plan(experiment):
    cfg = load_config(
        Path(__file__).resolve().parents[1] / "configs", overrides=[f"experiment={experiment}"]
    )
    cfg = data_sources(cfg)["epic"]
    windows = defaultdict(list)
    cutoffs = defaultdict(list)
    for split in ("train", "val"):
        ds = build_dataset(cfg, split)
        print(split, len(ds.windows), "windows", flush=True)
        for window in ds.windows:
            video = window.frames[0].path
            if video.suffix.lower() != ".mp4" or any(f.path != video for f in window.frames):
                raise ValueError(f"Expected single-video MP4 windows, got {video}")
            windows[video].append(tuple(f.index for f in window.frames))
            cutoffs[video].append(
                (window.frames[-1].index, window.protocol_cutoff, window.narration_id)
            )
    return tuple(cfg.data.image_size), windows, cutoffs


def numbers(windows):
    return sorted({n for window in windows for n in window})


def needs_retry(directory, wanted):
    """Check current-plan coverage without reopening a previously verified MP4."""
    if (directory / "unverified").exists():
        return True
    try:
        _, records = lookup(directory)
        for n in wanted:
            expected = records[str(n)][2]
            if expected <= 0 or (directory / f"frame_{n:010d}.jpg").stat().st_size != expected:
                return True
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return True
    return False


def compare(job, windows, bench=False):
    root, video, size, quality, _, _ = job
    directory = folder(root, video, size, quality)
    source, records = lookup(directory)
    timings = []
    for window in windows:
        indices = [n - 1 for n in window]
        start = time.perf_counter()
        ref, layout = read_frames_with_layout(video, indices, size, check_epic=True)
        mp4 = time.perf_counter() - start
        if layout.source != source or any(
            digest(frame) != records[str(n)][1] for frame, n in zip(ref, window, strict=True)
        ):
            raise ValueError(f"Sequential/seek mismatch {video} {window}")
        start = time.perf_counter()
        jpg, _ = read_window(root, video, size, quality, indices, validating=True)
        elapsed = time.perf_counter() - start
        if bench:
            # Same uncompressed NPZ layout as cached_arrays, local to this filesystem.
            with tempfile.TemporaryFile(dir=root) as f:
                np.savez(f, rgb=ref, extra=np.asarray(source))
                f.seek(0)
                start = time.perf_counter()
                with np.load(f, allow_pickle=False) as archive:
                    _ = archive["rgb"], archive["extra"]
                hot = time.perf_counter() - start
            timings.append(
                (
                    mp4,
                    elapsed,
                    hot,
                    float(cv2.absdiff(ref.reshape(-1, 3), jpg.reshape(-1, 3)).mean()),
                )
            )
    return timings


def _check_video(job, checks, bench):
    result = extract(job)
    result["repeated_start"] = epic_file_origin(job[1]).repeated_start
    if not result["missing"]:
        result["timings"] = compare(job, checks, bench)
    else:
        # A bad GOP can prevent sequential decoding of the rest of the video.
        # Keep the usable prefix. Never shift the numbering to fill the gap.
        root, video, size, quality, wanted, _ = job
        _, records = lookup(folder(root, video, size, quality))
        result["missing_numbers"] = [i for i in wanted if str(i) not in records]
        compare(job, [w for w in checks if all(str(i) in records for i in w)])
    return result


def full_video(job, checks, bench=False, decoder="opencv", cutoffs=()):
    root, video, size, quality, wanted, _ = job
    marker = folder(root, video, size, quality) / "unverified"
    # Keep suspect files off the training path until a successful new check.
    try:
        if decoder == "ordinal":
            return extract_pyav(job, checks, ordinal=True, cutoffs=cutoffs)
        if decoder == "pyav":
            return extract_pyav(job, checks)
        if decoder == "repair":
            if not marker.exists():
                previous = full_video(job, checks)
                if not previous["missing"]:
                    return previous
            return extract_pyav(job, checks)
        result = _check_video(job, checks, bench)
        if result["missing"]:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(result["problem"] or "incomplete")
        elif not bench:
            marker.unlink(missing_ok=True)
        return result
    except (OSError, ValueError, cv2.error) as error:
        if isinstance(error, OSError) and (error.errno is not None or "disk space" in str(error)):
            raise
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(str(error))
        return {
            "video": str(video),
            "requested": len(wanted),
            "missing": len(wanted),
            "written": 0,
            "reused": 0,
            "bytes": 0,
            "problem": str(error),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["plan", "pilot", "auto", "build"], default="plan")
    parser.add_argument("--experiment", default="epic_v31")
    parser.add_argument(
        "--root",
        type=Path,
        default=os.getenv("E3A_EPIC_FRAMES", "/data2/gaojia/datasets/E3A_CACHE/epic_frames"),
    )
    parser.add_argument(
        "--quality",
        type=int,
        choices=range(90, 101),
        default=int(os.getenv("E3A_JPEG_QUALITY", "95")),
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reserve-gib", type=int, default=180)
    parser.add_argument(
        "--decoder", choices=["opencv", "repair", "pyav", "ordinal"], default="opencv"
    )
    parser.add_argument(
        "--retry-incomplete",
        action="store_true",
        help="Only rebuild marked videos and incomplete frame stores. Write a separate retry report.",
    )
    args = parser.parse_args()
    if os.getenv("E3A_EPIC_RETRY_REPORT") and args.mode != "plan":
        parser.error("Unset E3A_EPIC_RETRY_REPORT before building the full frame plan")
    if args.retry_incomplete and (args.mode != "build" or args.decoder != "ordinal"):
        parser.error("--retry-incomplete requires --mode build --decoder ordinal")
    if args.decoder != "opencv":
        if args.mode != "build":
            parser.error("Use --mode build with --decoder repair, pyav or ordinal")
        import importlib.util

        if importlib.util.find_spec("av") is None:
            parser.error("Install PyAV with python -m pip install av")
    if not 90 <= args.quality <= 100:
        parser.error("JPEG quality must be between 90 and 100")
    if args.workers < 1 or args.reserve_gib < 1:
        parser.error("workers and reserve-gib must be positive")
    os.environ.setdefault("EPIC_RGB_ROOT", "/data2/gaojia/datasets/EPIC-KITCHENS")
    os.environ.setdefault(
        "EPIC_ANNOTATIONS", "/data2/gaojia/code/epic-kitchen/epic-kitchens-100-annotations"
    )
    os.environ.setdefault("VISOR_ROOT", "/data2/gaojia/datasets/EPIC-VISOR/VISOR")
    os.environ.setdefault("OPENCV_FFMPEG_READ_ATTEMPTS", "65536")
    cv2.setNumThreads(1)
    size, windows, cutoffs = plan(args.experiment)
    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    reserve = args.reserve_gib * GIB
    videos = sorted(windows)
    total = sum(len(numbers(w)) for w in windows.values())
    if not total:
        parser.error("No EPIC frames selected")
    print(
        f"{size} videos={len(videos)} unique_frames={total} free={shutil.disk_usage(root).free / GIB:.1f} GiB",
        flush=True,
    )
    if args.mode == "plan":
        return

    report_kind = args.mode
    if args.retry_incomplete:
        report_kind = "retry"
        videos = [
            video
            for video in videos
            if needs_retry(folder(root, video, size, args.quality), numbers(windows[video]))
        ]
        total = sum(len(numbers(windows[v])) for v in videos)
        print(f"Retry {len(videos)}/{len(windows)} videos, {total} requested frames", flush=True)

    def job(video, subset):
        return root, video, size, args.quality, numbers(subset), reserve

    report = {
        "experiment": args.experiment,
        "decoder": args.decoder,
        "size": size,
        "quality": args.quality,
        "unique_frames": total,
        "videos": [],
    }

    def save():
        with atomic_output(root / f"{args.experiment}_{args.quality}_{report_kind}.json") as tmp:
            tmp.write_text(json.dumps(report, indent=2))

    if not videos:
        save()
        print("No marked or incomplete stores. Existing videos were not revalidated.")
        return

    rng = random.Random(31)
    if args.mode in ("pilot", "auto"):
        samples = []
        count = used = 0
        report["pilot_excluded"] = []
        chosen = rng.sample(videos, min(6, len(videos)))
        alternatives = [v for v in videos if v not in chosen]
        rng.shuffle(alternatives)
        ok = 0
        for video in chosen + alternatives[:12]:
            if ok == 6:
                break
            subset = sorted(windows[video])[:4]
            pilot = job(video, subset)
            result = full_video(pilot, subset, True)
            if result["missing"]:
                report["pilot_excluded"].append(result)
                save()
                print(f"Pilot excluded {video.stem}: {result['problem']}", flush=True)
                continue
            if result["repeated_start"]:
                print(
                    f"{video.stem}: repeated startup timestamp verified against frame grid and RGB seek hashes",
                    flush=True,
                )
            samples.extend(result["timings"])
            ok += 1
            count += result["requested"]
            used += result["bytes"]
        if not samples:
            raise SystemExit(
                "No verified pilot windows. Inspect pilot_excluded in the JSON report."
            )
        mp4, jpeg, npz, mae = map(median, zip(*samples, strict=True))
        estimated = used / count * total
        report["pilot"] = {
            "windows": len(samples),
            "mp4_ms": mp4 * 1000,
            "jpeg_ms": jpeg * 1000,
            "hot_npz_ms": npz * 1000,
            "median_rgb_mae": mae,
            "estimated_gib": estimated / GIB,
            "speedup_vs_mp4": mp4 / jpeg,
        }
        save()
        print("Pilot", json.dumps(report["pilot"]), flush=True)
        if args.mode == "pilot":
            return
        if jpeg >= mp4 or estimated * 1.25 + reserve > shutil.disk_usage(root).free:
            raise SystemExit(
                "Auto stopped: no median JPEG speedup over direct MP4 or insufficient estimated free space. See pilot report."
            )
    start = time.monotonic()
    done = used = missing = late = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {}
        for video in videos:
            ordered = sorted(windows[video])
            checks = sorted({ordered[0], rng.choice(ordered), ordered[-1]})
            pending[
                pool.submit(
                    full_video, job(video, ordered), checks, False, args.decoder, cutoffs[video]
                )
            ] = video
        for future in as_completed(pending):
            try:
                result = future.result()
            except Exception:
                for task in pending:
                    task.cancel()
                report["failed_video"] = str(pending[future])
                save()
                raise
            report["videos"].append(result)
            done += result["requested"]
            used += result["bytes"]
            missing += result["missing"]
            late += len(result.get("late_windows", []))
            rate = done / max(time.monotonic() - start, 0.001)
            print(
                f"{len(report['videos'])}/{len(videos)} {done}/{total} {rate:.1f} frames/s ETA {(total - done) / rate / 60:.1f} min {used / GIB:.2f} GiB missing={missing} late={late} pts_changes={result.get('pts_changes', 0)} {pending[future].stem} {result['problem'] or ''}",
                flush=True,
            )
            save()
    if missing:
        raise SystemExit(
            f"{missing} frames unavailable. Inspect the report before training. No neighboring frames substituted."
        )
    if late:
        raise SystemExit(
            f"{late} windows exceed the cutoff. See late_windows in the report before training."
        )
    if args.retry_incomplete:
        print("Retry complete. Skipped videos retained previous verification.")
        return
    print(f"Ready. Set E3A_EPIC_FRAMES={root} E3A_JPEG_QUALITY={args.quality} E3A_EPIC_STRICT=1")


if __name__ == "__main__":
    main()
