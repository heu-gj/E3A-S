"""Checked one-based EPIC frame store. VISOR JPEGs have a separate time base."""

import hashlib
import json
import shutil
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from ..artifacts import atomic_output
from .video import Letterbox, check_epic_position, epic_file_origin


def folder(root, video, size, quality):
    stat = video.stat()
    stamp = (
        str(video.resolve()),
        stat.st_size,
        stat.st_mtime_ns,
        tuple(size),
        quality,
        cv2.__version__,
        1,
    )
    key = hashlib.sha256(repr(stamp).encode()).hexdigest()[:24]
    return Path(root).expanduser() / video.stem.split("_")[0] / video.stem / key


def digest(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=512)
def manifest(directory, mtime):
    data = json.loads((directory / "index.json").read_text())
    if data["key"] != directory.name or not isinstance(data["frames"], dict):
        raise ValueError("Invalid EPIC frame index")
    return tuple(data["source"]), data["frames"]


def lookup(directory):
    return manifest(directory, (directory / "index.json").stat().st_mtime_ns)


def load_one(directory, number, records, layout):
    data = (directory / f"frame_{number:010d}.jpg").read_bytes()
    if digest(data) != records[str(number)][0]:
        raise ValueError(f"Changed JPEG at {directory} frame {number}")
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape[:2] != layout.content:
        raise ValueError(f"Bad JPEG at {directory} frame {number}")
    return layout.pad(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def filter_retry_windows(windows, root, size, quality, report_path):
    """Opt-in for the same V3.1 plan used in the completed ordinal retry."""
    report_path = Path(report_path)
    report = json.loads(report_path.read_text())
    if (
        report["decoder"] != "ordinal"
        or report["experiment"] != "epic_v31"
        or tuple(report["size"]) != tuple(size)
        or report["quality"] != quality
        or report.get("failed_video")
        or sum(v["requested"] for v in report["videos"]) != report["unique_frames"]
    ):
        raise ValueError("Incomplete or incompatible ordinal retry report")
    rows = {Path(v["video"]): v for v in report["videos"]}
    if len(rows) != len(report["videos"]):
        raise ValueError("Duplicate videos in retry report")
    kept, permits, states = [], {}, {}
    counts = {"excluded_decode": 0, "excluded_late": 0}
    for window in windows:
        video = window.frames[0].path
        if video not in states:
            directory = folder(root, video, size, quality)
            marker = directory / "unverified"
            row = rows.get(video)
            if marker.exists():
                if not row or marker.stat().st_mtime_ns > report_path.stat().st_mtime_ns:
                    raise ValueError(f"Missing or outdated retry result for {video}")
                message = marker.read_text()
                if row["missing"] and row["problem"] == message:
                    states[video] = None
                else:
                    late = set(row.get("late_windows", []))
                    if (
                        row["missing"]
                        or row["problem"]
                        or row.get("decoder") != "ordinal"
                        or not late
                        or message != f"{len(late)} windows exceed observation cutoff"
                        or len(lookup(directory)[1]) != row["requested"]
                    ):
                        raise ValueError(f"Unverified retry result for {video}")
                    permits[video] = (marker.stat().st_mtime_ns, message)
                    states[video] = late
            else:
                if row and (row["missing"] or row.get("late_windows") or row["problem"]):
                    raise ValueError(f"Retry report no longer matches cache for {video}")
                states[video] = set()
        late = states[video]
        if late is None:
            counts["excluded_decode"] += 1
        elif window.narration_id in late:
            counts["excluded_late"] += 1
        else:
            kept.append(window)
    return kept, permits, counts


def read_window(root, video, size, quality, indices, *, validating=False, permit=None):
    directory = folder(root, video, size, quality)
    marker = directory / "unverified"
    if permit is not None:
        if not marker.exists() or permit != (marker.stat().st_mtime_ns, marker.read_text()):
            raise ValueError(f"Changed retry marker for {video}")
    elif not validating and marker.exists():
        raise ValueError(f"Unverified offline video: {video}")
    source, records = lookup(directory)
    layout = Letterbox(source, tuple(size))
    return np.stack([load_one(directory, i + 1, records, layout) for i in indices]), np.asarray(
        source
    )


def extract(job):
    root, video, size, quality, numbers, reserve = job
    cv2.setNumThreads(1)
    directory = folder(root, video, size, quality)
    directory.mkdir(parents=True, exist_ok=True)
    numbers = sorted(set(numbers))
    if not numbers or numbers[0] < 1:
        raise ValueError("Expected one-based EPIC frame numbers")
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open {video}")
        source = (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        layout = Letterbox(source, tuple(size))
        records = {}
        try:
            prior, old = lookup(directory)
            if prior == source:
                records = old.copy()
        except (OSError, ValueError, KeyError, TypeError):
            pass
        missing = set()
        for number in numbers:
            try:
                load_one(directory, number, records, layout)
            except (OSError, ValueError, KeyError, IndexError, TypeError, cv2.error):
                missing.add(number)
                records.pop(str(number), None)
        written = 0
        problem = None
        if missing:
            origin = epic_file_origin(video)
            for number in range(1, max(missing) + 1):
                if not cap.grab():
                    problem = f"decode stopped at frame {number}"
                    break
                if number > 8 and number not in missing:
                    continue
                try:
                    check_epic_position(cap, number - 1, origin)
                except OSError as err:
                    problem = str(err)
                    break
                if number not in missing:
                    continue
                ok, bgr = cap.retrieve()
                if not ok or bgr is None or bgr.shape[:2] != source:
                    problem = f"invalid frame {number}"
                    break
                rgb = layout.transform(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                save_frame(
                    directory, video, number, layout, rgb, quality, records, written, reserve
                )
                written += 1
                if written % 256 == 0:
                    publish(directory, source, records)
            if folder(root, video, size, quality) != directory:
                raise OSError(f"Source changed during extraction: {video}")
            publish(directory, source, records)
        return {
            "video": str(video),
            "requested": len(numbers),
            "written": written,
            "reused": len(numbers) - len(missing),
            "missing": len(missing) - written,
            "problem": problem,
            "bytes": sum(records[str(n)][2] for n in numbers if str(n) in records),
        }
    finally:
        cap.release()


def publish(directory, source, records):
    with atomic_output(directory / "index.json") as tmp:
        tmp.write_text(json.dumps({"key": directory.name, "source": source, "frames": records}))


def save_frame(directory, video, number, layout, rgb, quality, records, written, reserve):
    if written % 16 == 0 and shutil.disk_usage(directory).free < reserve:
        raise OSError("Free disk space below reserve. Extraction paused.")
    content = cv2.cvtColor(rgb[layout.region], cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", content, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError(f"JPEG encode failed for {video} frame {number}")
    with atomic_output(directory / f"frame_{number:010d}.jpg") as tmp:
        tmp.write_bytes(buf.tobytes())
    records[str(number)] = [digest(buf), digest(rgb), int(buf.size)]
    load_one(directory, number, records, layout)


def _frame_step(stream):
    # The average includes the duration of the last sample, which can be
    # truncated. It need not be the reciprocal of the presentation interval.
    # Propose a whole-tick CFR grid, then require EVERY decoded PTS to match.
    step = round(1 / (stream.time_base * stream.average_rate))
    if step < 1:
        raise ValueError("Invalid EPIC timestamp interval")
    return step


def _check_pts(frame, stream, number, step):
    if frame.is_corrupt or frame.pts is None or frame.time_base != stream.time_base:
        raise ValueError(f"Invalid decoded picture at frame {number}")
    expected = stream.start_time + (number - 1) * step
    if frame.pts != expected:
        raise ValueError(f"Frame {number}: pts={frame.pts}, expected_pts={expected}, step={step}")


def _picture(frame, layout):
    if (frame.height, frame.width) != layout.source:
        raise ValueError(f"Resolution changed at PTS {frame.pts}")
    return layout.transform(frame.to_ndarray(format="rgb24"))


def _seek_check(video, checks, layout, records, pts):
    import av

    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        for window in checks:
            pending = sorted(set(window), reverse=True)
            container.seek(pts[pending[-1]], stream=stream, backward=True)
            for frame in container.decode(stream):
                number = pending[-1]
                if frame.pts is None or frame.time_base != stream.time_base:
                    raise ValueError("Invalid PTS during seek")
                if frame.pts < pts[number]:
                    continue
                if frame.pts != pts[number] or frame.is_corrupt:
                    raise ValueError(f"Seek missed frame {number} at PTS {pts[number]}")
                if digest(_picture(frame, layout)) != records[str(number)][1]:
                    raise ValueError(f"Seek RGB mismatch at frame {number}")
                pending.pop()
                if not pending:
                    break
            if pending:
                raise ValueError(f"Seek stopped before frame {min(pending)}")


def extract_pyav(job, checks, *, ordinal=False, cutoffs=()):
    """Verify every picture through the last request, including cached prefixes."""
    import av

    from .video import video_info

    root, video, size, quality, numbers, reserve = job
    cv2.setNumThreads(1)
    directory = folder(root, video, size, quality)
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "unverified"
    marker.write_text("PyAV verification pending")
    wanted = set(numbers)
    last = max(wanted)
    _, fps, source = video_info(video)
    layout = Letterbox(source, tuple(size))
    try:
        prior, old = lookup(directory)
        if prior != source:
            old = {}
    except (OSError, ValueError, KeyError, TypeError):
        old = {}
    records = {}
    written = 0
    pts = {}
    jumps = []
    changes = 0
    previous = None
    decoded = 0
    try:
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 2
            if (
                stream.start_time is None
                or not stream.average_rate
                or abs(float(stream.average_rate) - fps) > 1e-6
            ):
                raise ValueError(f"Ambiguous time grid: fps={fps}, stream={stream.average_rate}")
            step = _frame_step(stream)
            for number, frame in enumerate(container.decode(stream), 1):
                decoded = number
                if ordinal:
                    if frame.is_corrupt or frame.pts is None or frame.time_base != stream.time_base:
                        raise ValueError(f"Invalid decoded picture at frame {number}")
                    if previous is not None:
                        delta = frame.pts - previous
                        if delta <= 0:
                            raise ValueError(f"Non-increasing PTS at frame {number}")
                        if number == 2:
                            step = delta
                        if delta != step:
                            changes += 1
                            if len(jumps) < 8:
                                jumps.append((number, delta))
                    previous = frame.pts
                else:
                    _check_pts(frame, stream, number, step)
                if number not in wanted:
                    continue
                pts[number] = frame.pts
                rgb = _picture(frame, layout)
                key = str(number)
                try:
                    if old[key][1] == digest(rgb) and len(old[key]) == 3:
                        load_one(directory, number, old, layout)
                        records[key] = old[key]
                except (OSError, KeyError, TypeError, IndexError, ValueError, cv2.error):
                    pass
                if key not in records:
                    save_frame(
                        directory, video, number, layout, rgb, quality, records, written, reserve
                    )
                    written += 1
                    if written % 256 == 0:
                        publish(directory, source, {**old, **records})
                if number == last and not ordinal:
                    break
            if ordinal and (not stream.frames or decoded != stream.frames):
                raise ValueError(f"Decoded {decoded} frames, stream declares {stream.frames}")
            origin, base = stream.start_time, stream.time_base
        if len(records) != len(wanted):
            raise ValueError(f"Decode stopped before frame {min(wanted - set(map(int, records)))}")
        _seek_check(video, checks, layout, records, pts)
    except av.error.FFmpegError as exc:
        raise ValueError(f"PyAV decode failed: {exc}") from exc
    if folder(root, video, size, quality) != directory:
        raise ValueError(f"Source changed during extraction: {video}")
    publish(directory, source, records)
    late = [uid for n, end, uid in cutoffs if float((pts[n] - origin) * base) > end + 1e-9]
    if late:
        marker.write_text(f"{len(late)} windows exceed observation cutoff")
    else:
        marker.unlink()
    return {
        "video": str(video),
        "requested": len(wanted),
        "written": written,
        "reused": len(records) - written,
        "missing": 0,
        "problem": None,
        "bytes": sum(r[2] for r in records.values()),
        "decoder": "ordinal" if ordinal else "pyav",
        "decoded": decoded,
        "pts_changes": changes,
        "first_changes": jumps,
        "late_windows": late,
    }
