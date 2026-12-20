import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Letterbox:
    """Shared RGB, depth and annotation geometry. Sizes are (height, width)."""

    source: tuple[int, int]
    canvas: tuple[int, int]

    @property
    def content(self):
        h, w = self.source
        height, width = self.canvas
        scale = min(height / h, width / w)
        return max(1, round(h * scale)), max(1, round(w * scale))

    @property
    def region(self):
        h, w = self.content
        top, left = (self.canvas[0] - h) // 2, (self.canvas[1] - w) // 2
        return slice(top, top + h), slice(left, left + w)

    def pad(self, image, value=0):
        if image.shape[:2] != self.content:
            raise ValueError("Image dimensions differ from fitted content")
        if self.content == self.canvas:
            return image
        out = np.full((*self.canvas, *image.shape[2:]), value, dtype=image.dtype)
        out[self.region] = image
        return out

    def transform(self, image, *, discrete=False):
        if image.shape[:2] != self.content:
            method = (
                cv2.INTER_NEAREST_EXACT
                if discrete
                else (cv2.INTER_AREA if self.content[0] < image.shape[0] else cv2.INTER_LINEAR)
            )
            image = cv2.resize(image, self.content[::-1], interpolation=method)
        return self.pad(image)

    def intrinsics(self, matrix):
        rows, cols = self.region
        h, w = self.content
        affine = np.array(
            [
                [w / self.source[1], 0, cols.start],
                [0, h / self.source[0], rows.start],
                [0, 0, 1],
            ],
            dtype=matrix.dtype,
        )
        return affine @ matrix


def video_info(path: Path) -> tuple[int, float, tuple[int, int]]:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open video: {path}")
        num_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    finally:
        capture.release()
    if min(num_frames, height, width) < 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid video metadata: {path}")
    return num_frames, fps, (height, width)


def read_frames(
    path: Path,
    indices: Sequence[int],
    image_size: tuple[int, int],
    *,
    depth: bool = False,
) -> np.ndarray:
    return read_frames_with_layout(path, indices, image_size, depth=depth)[0]


@dataclass(frozen=True)
class EpicOrigin:
    pts: float
    milliseconds: float
    fps: float
    repeated_start: bool = False


def epic_origin(capture):
    """Anchor both clocks at the first decoded picture before any seek."""
    origin = EpicOrigin(
        capture.get(cv2.CAP_PROP_PTS),
        capture.get(cv2.CAP_PROP_POS_MSEC),
        capture.get(cv2.CAP_PROP_FPS),
    )
    if not math.isfinite(origin.fps) or origin.fps <= 0:
        raise OSError(f"Invalid EPIC FPS: {origin.fps}")
    check_epic_position(capture, 0, origin)
    return origin


@lru_cache(maxsize=512)
def _epic_origin_for_file(path, size, mtime_ns):
    # Never infer the offset from the result of a random seek: doing so would
    # silently normalize away a wrong seek. The file stamp invalidates old probes.
    probe = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not probe.grab():
            raise OSError(f"Cannot probe EPIC first frame: {path}")
        base = epic_origin(probe)
        if not probe.grab():
            return base
        second_pts = probe.get(cv2.CAP_PROP_PTS)
        second_ms = probe.get(cv2.CAP_PROP_POS_MSEC)
        if second_pts != base.pts or abs(second_ms - base.milliseconds) > 1e-5:
            return base
        # An initial pair can be reported at t=1,1,2,3,... . Never drop a
        # picture or shift labels. Accept this only when the following seven
        # pictures agree with the nominal frame grid independently of frame 1.
        if abs(second_ms * base.fps / 1000 - 1) >= 0.5:
            raise OSError(f"Ambiguous duplicate startup timestamps: {path}, {base}")
        corrected = EpicOrigin(second_pts - 1, second_ms - 1000 / base.fps, base.fps, True)
        for index in range(1, 8):
            if index > 1 and not probe.grab():
                raise OSError(f"Short duplicate timestamp probe: {path}")
            check_epic_position(probe, index, corrected)
        return corrected
    finally:
        probe.release()


def epic_file_origin(path):
    path = Path(path).resolve()
    stamp = path.stat()
    return _epic_origin_for_file(path, stamp.st_size, stamp.st_mtime_ns)


def check_epic_position(capture, index, origin: EpicOrigin):
    # PTS and POS_MSEC can have different, nonzero origins. Both must advance
    # by the requested number of frames relative to a fresh sequential read.
    pts = capture.get(cv2.CAP_PROP_PTS)
    milliseconds = capture.get(cv2.CAP_PROP_POS_MSEC)
    elapsed = (milliseconds - origin.milliseconds) * origin.fps / 1000
    position = capture.get(cv2.CAP_PROP_POS_FRAMES)
    tick = 1 if origin.repeated_start and index == 0 else index
    if capture.getBackendName() != "FFMPEG" or not (
        abs(pts - origin.pts - tick) < 0.5
        and abs(elapsed - tick) < 0.5
        and abs(position - 1 - index) < 0.5
    ):
        raise OSError(
            f"EPIC alignment mismatch at frame {index + 1}: pts={pts}, "
            f"origin={origin}, expected_pts={origin.pts + tick}, "
            f"elapsed_frames={elapsed}, position={position}"
        )


def read_frames_with_layout(
    path: Path,
    indices: Sequence[int],
    image_size: tuple[int, int] | None,
    *,
    depth: bool = False,
    preroll: int = 0,
    check_epic: bool = False,
) -> tuple[np.ndarray, Letterbox]:
    if check_epic:
        origin = epic_file_origin(path)
    capture = cv2.VideoCapture(str(path))
    frames = []
    layout = None
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open video: {path}")
        if depth:
            capture.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        start = max(0, indices[0] - preroll)
        requested = indices if isinstance(indices, range) else set(indices)
        if start:
            seek_ok = capture.set(cv2.CAP_PROP_POS_FRAMES, start)
            if not seek_ok or abs(capture.get(cv2.CAP_PROP_POS_FRAMES) - start) > 0.5:
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
                    raise OSError(f"Could not seek video: {path}")
                start = 0

        for index in range(start, indices[-1] + 1):
            if index not in requested:
                if not capture.grab():
                    raise OSError(f"Could not advance to frame {index} of {path}")
                continue
            ok, frame = capture.read()
            if not ok:
                raise OSError(f"Could not decode frame {index} of {path}")
            if check_epic:
                check_epic_position(capture, index, origin)
            if depth:
                if frame.ndim == 3 and frame.shape[-1] == 1:
                    frame = frame[..., 0]
                if frame.ndim != 2 or not np.issubdtype(frame.dtype, np.integer):
                    raise ValueError(f"Expected an integer depth image at frame {index} of {path}")
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if layout is None:
                layout = Letterbox(frame.shape[:2], image_size or frame.shape[:2])
            if frame.shape[:2] != layout.source:
                raise ValueError(f"Video dimensions changed in {path}")
            frames.append(layout.transform(frame, discrete=depth))
    finally:
        capture.release()

    if layout is None:
        raise ValueError("No frames decoded")
    return np.stack(frames), layout
