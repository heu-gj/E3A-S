import math
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np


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
    path: Path, indices: Sequence[int], image_size: tuple[int, int], *, depth: bool = False
) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    frames = []
    height, width = image_size
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open video: {path}")
        if depth:
            capture.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        start = indices[0]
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
            if depth:
                if frame.ndim == 3 and frame.shape[-1] == 1:
                    frame = frame[..., 0]
                if frame.ndim != 2 or not np.issubdtype(frame.dtype, np.integer):
                    raise ValueError(f"Expected an integer depth image at frame {index} of {path}")
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if frame.shape[:2] != image_size:
                interpolation = cv2.INTER_NEAREST if depth else cv2.INTER_AREA
                frame = cv2.resize(frame, (width, height), interpolation=interpolation)
            frames.append(frame)
    finally:
        capture.release()

    return np.stack(frames)
