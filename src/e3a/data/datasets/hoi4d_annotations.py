import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..video import Letterbox

# Official 2D motion-mask part colors and the existing E3A part grouping.
# Instance IDs are local annotation groups, with no guarantee of persistent identity.
_PART_LABELS = {
    "C1": ((24, 1), (47, 2)),
    "C2": ((17, 1), (47, 2), (17, 3)),
    "C3": ((25, 1), (47, 2), (25, 1)),
    "C4": ((19, 1), (47, 2), (19, 1), (19, 1), (16, 3)),
    "C5": ((16, 1), (47, 2), (17, 3)),
    "C6": ((27, 1), (47, 2), (27, 1), (16, 3)),
    "C7": ((15, 1), (47, 2), (46, 3)),
    "C8": ((9, 1), (47, 2), (9, 1), (9, 3), (9, 3), (47, 4)),
    "C9": ((48, 1), (47, 2), (48, 1)),
    "C11": ((23, 1), (47, 2), (23, 1)),
    "C12": ((21, 1), (47, 2), (17, 3)),
    "C13": ((31, 1), (47, 2), (46, 3)),
    "C14": ((10, 1), (47, 2), (10, 1), (16, 3)),
    "C17": ((29, 1), (47, 2), (29, 1), (29, 1), (29, 1), (47, 3)),
    "C18": ((28, 1), (47, 2), (28, 1), (28, 1), (46, 3)),
    "C20": ((2, 1), (47, 2), (47, 3)),
}
_PALETTE = tuple(
    ((index & 1) * 128, ((index >> 1) & 1) * 128, ((index >> 2) & 1) * 128) for index in range(7)
)


@dataclass(frozen=True)
class ActionSegment:
    label: str
    start_sec: float
    end_sec: float
    noun: str | None = None


def read_action_segments(path: Path) -> tuple[ActionSegment, ...] | None:
    return read_action_annotation(path)[0]


def read_action_annotation(path: Path) -> tuple[tuple[ActionSegment, ...] | None, float | None]:
    """Treat an absent annotation differently from an annotated empty event list."""
    if not path.is_file():
        return None, None
    annotation = json.loads(path.read_text(encoding="utf-8"))
    if annotation == {}:
        return None, None

    start_key, end_key = "startTime", "endTime"
    if "events" in annotation:
        events = annotation["events"]
    elif "markResult" in annotation:
        events = annotation["markResult"]["marks"]
        start_key, end_key = "hdTimeStart", "hdTimeEnd"
    elif "event" in annotation:
        events = [annotation]
    else:
        raise ValueError(f"Unsupported HOI4D action annotation: {path}")

    segments = []
    for event in events:
        label = event.get("event", event.get("label"))
        start, end = float(event[start_key]), float(event[end_key])
        if (
            not isinstance(label, str)
            or not label.strip()
            or not (0 <= start < end and math.isfinite(end))
        ):
            raise ValueError(f"Invalid HOI4D action interval in {path}: {event}")
        segments.append(ActionSegment(label.strip(), start, end))
    info = annotation.get("info") or {}
    duration = info.get(
        "duration", info.get("Duration", annotation.get("duration", annotation.get("Duration")))
    )
    if duration is not None:
        duration = float(duration)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Invalid HOI4D action duration in {path}")
    return tuple(
        sorted(segments, key=lambda segment: (segment.start_sec, segment.end_sec))
    ), duration


def read_motion_mask(
    path: Path, category: str, source_size: tuple[int, int], image_size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return local semantic and instance maps, with -1 for unknown colors."""
    if category not in _PART_LABELS or not path.is_file():
        return None

    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    if rgb.shape[:2] != source_size:
        raise ValueError(f"HOI4D motion mask and video dimensions differ: {path}")

    labels = ((0, 0), *_PART_LABELS[category])
    parts = np.full(source_size, -1, dtype=np.int16)
    for index, color in enumerate(_PALETTE[: len(labels)]):
        parts[cv2.inRange(rgb, color, color) != 0] = index

    if path.parent.name == "shift_mask" and (parts < 0).any() and not (parts > 0).any():
        raise ValueError(f"No recognized HOI4D foreground colors in {path}. Check mask encoding.")

    layout = Letterbox(source_size, image_size)
    if source_size != layout.content:
        height, width = layout.content
        resized = cv2.resize(parts, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
        source_height, source_width = source_size
        shrink_size = (min(width, source_width), min(height, source_height))
        if shrink_size != (source_width, source_height):
            unknown = cv2.resize(
                (parts < 0).astype(np.float32), shrink_size, interpolation=cv2.INTER_AREA
            )
            if shrink_size != (width, height):
                unknown = cv2.resize(
                    unknown, (width, height), interpolation=cv2.INTER_NEAREST_EXACT
                )
            resized[unknown > 0] = -1
        parts = resized

    table = np.asarray((*labels, (-1, -1)), dtype=np.int16)
    semantic, instance = table[layout.pad(parts, -1)].transpose(2, 0, 1)
    return semantic, instance
