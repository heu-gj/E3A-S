import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from ..action_segmentation import IGNORE_ACTION, SegmentationRecording
from ..video import read_frames, video_info
from ..windows import sample_observation_windows
from .hoi4d_annotations import ActionSegment, read_action_annotation, read_motion_mask


@dataclass(frozen=True)
class _Sequence:
    sequence_id: str
    category: str
    rgb_path: Path
    mask_dir: Path
    depth_path: Path | None
    fps: float
    source_size: tuple[int, int]
    image_size: tuple[int, int]
    intrinsics: torch.Tensor | None
    action_segments: tuple[ActionSegment, ...] | None
    action_coverage_end_sec: float
    num_frames: int
    segmentation: SegmentationRecording | None


def motion_mask_dir(annotation_dir: Path) -> Path:
    base = annotation_dir / "2Dseg"
    primary = base / "mask"
    if not any(primary.glob("*.png")) and (base / "shift_mask").is_dir():
        return base / "shift_mask"
    return primary


class HOI4DDataset(Dataset[dict[str, Any]]):
    """Read observation windows from the extracted HOI4D release."""

    def __init__(
        self,
        root: str | Path,
        sequence_ids: Sequence[str],
        *,
        frames_per_window: int = 8,
        frame_stride: int = 1,
        window_stride: int = 8,
        image_size: Sequence[int] | None = None,
        include_depth: bool = False,
        exhaustive_motion_masks: bool = False,
        segment_actions: bool = False,
        segmentation_recordings: Mapping[str, SegmentationRecording] | None = None,
        segmentation_official: bool = False,
    ) -> None:
        if not sequence_ids or len(set(sequence_ids)) != len(sequence_ids):
            raise ValueError("Provide a non-empty list of distinct HOI4D sequence IDs.")
        if image_size is not None and (len(image_size) != 2 or min(image_size) < 1):
            raise ValueError("image_size must contain a positive (height, width).")

        root = Path(root).expanduser()
        extracted = root / "extracted" if (root / "extracted").is_dir() else root
        self.include_depth = include_depth
        self.exhaustive_motion_masks = exhaustive_motion_masks
        self.segment_actions = segment_actions
        self.segmentation_sequences = tuple(sequence_ids)
        self.segmentation_official = segmentation_official
        self._windows: list[tuple[_Sequence, range, int]] = []
        if segment_actions and (frame_stride != 1 or window_stride > frames_per_window):
            raise ValueError("Action segmentation needs windows that cover every sampled frame.")

        for sequence_id in sequence_ids:
            sequence_path = PurePosixPath(sequence_id)
            if (
                sequence_path.is_absolute()
                or len(sequence_path.parts) != 7
                or ".." in sequence_path.parts
                or sequence_path.as_posix() != sequence_id
            ):
                raise ValueError(f"Expected a relative HOI4D sequence ID, got {sequence_id!r}")
            rgb_path = extracted / "release/HOI4D_release" / sequence_path / "align_rgb/image.mp4"
            num_frames, fps, source_size = video_info(rgb_path)
            recording = (
                segmentation_recordings[sequence_id]
                if segmentation_recordings is not None
                else None
            )
            if recording is not None and recording.frame_indices[-1] >= num_frames:
                raise ValueError(
                    f"Action segmentation mapping exceeds RGB video length: {sequence_id}."
                )
            length = num_frames if recording is None else len(recording.frame_indices)
            if segment_actions and length < frames_per_window:
                raise ValueError(f"{sequence_id} is shorter than the action segmentation window.")
            target_size = source_size if image_size is None else (image_size[0], image_size[1])
            annotation_dir = extracted / "annotations/HOI4D_annotations" / sequence_path
            depth_path = (
                extracted
                / "depth/HOI4D_depth_video"
                / sequence_path
                / "align_depth/depth_video.avi"
            )
            read_depth = include_depth and depth_path.is_file()
            if read_depth:
                depth_count, depth_fps, depth_size = video_info(depth_path)
                if (depth_count, depth_size) != (num_frames, source_size) or not math.isclose(
                    depth_fps, fps, rel_tol=1e-4
                ):
                    raise ValueError(f"HOI4D RGB and depth stream layouts differ: {sequence_id}")

            intrinsics_path = (
                extracted / "camera_params/camera_params" / sequence_path.parts[0] / "intrin.npy"
            )
            intrinsics = None
            if intrinsics_path.is_file():
                matrix = np.load(intrinsics_path, allow_pickle=False).astype(np.float32)
                if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
                    raise ValueError(f"Invalid HOI4D camera intrinsics: {intrinsics_path}")
                matrix[0] *= target_size[1] / source_size[1]
                matrix[1] *= target_size[0] / source_size[0]
                intrinsics = torch.from_numpy(matrix)

            segments, duration = read_action_annotation(annotation_dir / "action/color.json")
            coverage = min(num_frames / fps, duration) if duration is not None else 0.0
            sequence = _Sequence(
                sequence_id=sequence_id,
                category=sequence_path.parts[2],
                rgb_path=rgb_path,
                mask_dir=motion_mask_dir(annotation_dir),
                depth_path=depth_path if read_depth else None,
                fps=fps,
                source_size=source_size,
                image_size=target_size,
                intrinsics=intrinsics,
                action_segments=segments,
                action_coverage_end_sec=coverage,
                num_frames=length,
                segmentation=recording,
            )
            self._windows.extend(
                (sequence, indices, ordinal)
                for ordinal, indices in enumerate(
                    sample_observation_windows(
                        length,
                        frames_per_window=frames_per_window,
                        frame_stride=frame_stride,
                        window_stride=window_stride,
                    )
                )
            )

        if not self._windows:
            raise ValueError("No HOI4D sequence contains a complete observation window.")

    def __len__(self) -> int:
        return len(self._windows)

    def adjacent_window_pairs(self) -> list[tuple[int, int]]:
        return [
            (index - 1, index)
            for index in range(1, len(self))
            if self._windows[index - 1][0] is self._windows[index][0]
        ]

    def __getitem__(self, index: int) -> dict[str, Any]:
        sequence, positions, ordinal = self._windows[index]
        recording = sequence.segmentation
        indices = (
            positions if recording is None else tuple(recording.frame_indices[i] for i in positions)
        )
        rgb = read_frames(sequence.rgb_path, indices, sequence.image_size)
        frame_indices = torch.tensor(list(indices), dtype=torch.long)
        timestamps = frame_indices.to(torch.float64) / sequence.fps
        semantic = np.full((len(indices), *sequence.image_size), -1, dtype=np.int16)
        instances = np.full_like(semantic, -1)
        mask_available = torch.zeros(len(indices), dtype=torch.bool)

        for offset, frame_index in enumerate(indices):
            masks = read_motion_mask(
                sequence.mask_dir / f"{frame_index:05d}.png",
                sequence.category,
                sequence.source_size,
                sequence.image_size,
            )
            if masks is not None:
                semantic[offset], instances[offset] = masks
                mask_available[offset] = True

        annotations = {
            "semantic_map": torch.from_numpy(semantic),
            "instance_map": torch.from_numpy(instances),
            "pixel_valid": torch.from_numpy(instances >= 0),
            "mask_available": mask_available,
            "exhaustive": mask_available
            & torch.from_numpy((instances >= 0).all(axis=(1, 2)))
            & self.exhaustive_motion_masks,
            "track_ids_verified": torch.tensor(False),
            "action_segments": sequence.action_segments,
            "action_coverage_end_sec": torch.tensor(
                sequence.action_coverage_end_sec, dtype=torch.float64
            ),
            "intrinsics": (
                sequence.intrinsics.clone()
                if sequence.intrinsics is not None
                else torch.zeros(3, 3)
            ),
            "intrinsics_valid": torch.tensor(sequence.intrinsics is not None),
        }
        if self.include_depth:
            depth = (
                read_frames(sequence.depth_path, indices, sequence.image_size, depth=True)
                if sequence.depth_path is not None
                else np.zeros((len(indices), *sequence.image_size), dtype=np.uint16)
            )
            depth_raw = torch.from_numpy(depth.astype(np.float32)).unsqueeze(1)
            annotations.update(depth_raw=depth_raw, depth_valid=depth_raw > 0)

        sample = {
            "sequence_id": sequence.sequence_id,
            "rgb": torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous().float().div_(255),
            "frame_indices": frame_indices,
            "frame_timestamps_sec": timestamps,
            "cutoff_sec": timestamps[-1],
            "annotations": annotations,
        }
        if self.segment_actions:
            sample.update(
                segmentation_positions=torch.arange(
                    positions.start, positions.stop, positions.step
                ),
                segmentation_length=sequence.num_frames,
                segmentation_window_index=ordinal,
            )
            if recording is not None:
                labels = recording.targets
                annotations["segmentation_labels"] = torch.tensor(
                    [labels[i] if labels is not None else IGNORE_ACTION for i in positions],
                    dtype=torch.long,
                )
        return sample
