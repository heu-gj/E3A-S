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


def read_window(root, video, size, quality, indices, *, validating=False):
    directory = folder(root, video, size, quality)
    if not validating and (directory / "unverified").exists():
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
                if written % 16 == 0 and shutil.disk_usage(directory).free < reserve:
                    raise OSError("Free disk space below reserve. Extraction paused.")
                rgb = layout.transform(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                content = cv2.cvtColor(rgb[layout.region], cv2.COLOR_RGB2BGR)
                ok, buf = cv2.imencode(".jpg", content, [cv2.IMWRITE_JPEG_QUALITY, quality])
                if not ok:
                    raise OSError(f"JPEG encode failed for {video} frame {number}")
                with atomic_output(directory / f"frame_{number:010d}.jpg") as tmp:
                    tmp.write_bytes(buf.tobytes())
                records[str(number)] = [digest(buf), digest(rgb), int(buf.size)]
                load_one(directory, number, records, layout)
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
