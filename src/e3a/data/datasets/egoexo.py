import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ...config import DataConfig
from ..video import read_frames_with_layout, video_info
from ..windows import sample_observation_windows


def _rgb_streams(root: Path, take: dict, *, ego: bool):
    for camera, streams in sorted((take.get("frame_aligned_videos") or {}).items()):
        if ego:
            rgb = streams.get("rgb") if camera.startswith("aria") else None
        else:
            rgb = streams.get("0") if camera.startswith("cam") else None
        if rgb is None or not rgb.get("relative_path"):
            continue
        relative = Path(rgb["relative_path"])
        take_dir = root / take["root_dir"]
        paths = (take_dir / relative, take_dir / relative.parent / "downscaled/448" / relative.name)
        for path in paths:
            if path.is_file():
                yield relative.stem, camera, path
                break


def _camera_annotations(record: dict, camera: str):
    masks = defaultdict(list)
    coverage = defaultdict(set)
    tracked = set()
    for track_id, (_, track) in enumerate(sorted(record.get("object_masks", {}).items()), start=1):
        if camera not in track:
            continue
        tracked.add(track_id)
        view = track[camera]
        for frame in view.get("annotated_frames", []):
            coverage[int(frame)].add(track_id)
        for frame, mask in view.get("annotation", {}).items():
            if mask and mask.get("encodedMask"):
                masks[int(frame)].append((track_id, mask))
                coverage[int(frame)].add(track_id)
    absences = {
        frame: known - {track for track, _ in masks.get(frame, [])}
        for frame, known in coverage.items()
    }
    complete = {frame for frame, known in coverage.items() if known == tracked}
    return masks, absences, complete


@dataclass
class _Recording:
    take_uid: str
    path: Path
    fps: float
    size: tuple[int, int]
    masks: dict[int, list[tuple[int, dict]]]
    absences: dict[int, set[int]]
    track_count: int
    complete: set[int]


class EgoExoRelationsDataset(Dataset):
    """Use Relations track IDs within each take and RGB stream."""

    def __init__(self, config: DataConfig, split: str, take_ids: list[str]) -> None:
        self.root = Path(config.root).expanduser()
        with (self.root / "raw/takes.json").open() as handle:
            takes = {take["take_uid"]: take for take in json.load(handle)}
        with (self.root / "raw/annotations" / f"relations_{split}.json").open() as handle:
            annotations = json.load(handle)["annotations"]
        missing = set(take_ids) - annotations.keys()
        if missing:
            raise ValueError(
                f"Take UIDs missing from the Ego-Exo4D {split} split: {sorted(missing)}"
            )
        self.windows: list[tuple[tuple[_Recording, ...], list[int]]] = []
        self.available_takes: set[str] = set()
        self.unavailable_takes: set[str] = set()
        for uid in take_ids or sorted(annotations):
            take = takes.get(uid)
            if take is not None:
                for stream, camera, path in _rgb_streams(self.root, take, ego=True):
                    masks, absences, complete = _camera_annotations(annotations[uid], stream)
                    if not masks:
                        masks, absences, complete = _camera_annotations(annotations[uid], camera)
                    if not masks:
                        continue
                    count, fps, size = video_info(path)
                    frames = sorted(frame for frame in absences if 0 <= frame < count)
                    windows = list(
                        sample_observation_windows(
                            len(frames),
                            frames_per_window=config.frames_per_window,
                            frame_stride=config.frame_stride,
                            window_stride=config.window_stride,
                        )
                    )
                    if windows:
                        recording = _Recording(
                            uid,
                            path,
                            fps,
                            tuple(config.image_size or size),
                            masks,
                            absences,
                            len(annotations[uid]["object_masks"]),
                            complete,
                        )
                        if config.source == "egoexo_correspondence":
                            if not self._add_correspondence(
                                recording, take, annotations[uid], config, count
                            ):
                                continue
                        else:
                            views = (recording,)
                            self.windows.extend(
                                (views, [frames[j] for j in ids]) for ids in windows
                            )
                        self.available_takes.add(uid)
                        break
            if uid not in self.available_takes:
                self.unavailable_takes.add(uid)
        if not self.windows or (take_ids and self.unavailable_takes):
            raise ValueError(
                f"No usable Ego-Exo4D {split} RGB/mask windows for "
                f"{len(self.unavailable_takes)} takes: {sorted(self.unavailable_takes)[:8]}"
            )
        self.coverage = {
            "annotated_takes": len(annotations),
            "usable_takes": len(self.available_takes),
            "unavailable_selected_takes": len(self.unavailable_takes),
            "windows": len(self.windows),
            "pairs": len(self.adjacent_window_pairs())
            if config.source == "egoexo_relations"
            else 0,
        }

    def _add_correspondence(self, ego, take, annotations, config, ego_frames) -> bool:
        before = len(self.windows)
        for stream, camera, path in _rgb_streams(self.root, take, ego=False):
            masks, absences, complete = _camera_annotations(annotations, stream)
            if not masks and camera != stream:
                masks, absences, complete = _camera_annotations(annotations, camera)
            if not masks:
                continue
            count, fps, size = video_info(path)
            if abs(fps - ego.fps) > 1e-3:
                continue
            frames = [
                frame
                for frame in sorted(ego.masks.keys() & masks.keys())
                if 0 <= frame < min(count, ego_frames)
                and any(
                    first == second for first, _ in ego.masks[frame] for second, _ in masks[frame]
                )
            ]
            exo = _Recording(
                ego.take_uid,
                path,
                fps,
                tuple(config.image_size or size),
                masks,
                absences,
                ego.track_count,
                complete,
            )
            if exo.size != ego.size:
                raise ValueError("Set one image_size for synchronized ego and exo views.")
            views = (ego, exo)
            # The paired frame indices address the frame-aligned streams.
            self.windows.extend(
                (views, [frames[j] for j in indices])
                for indices in sample_observation_windows(
                    len(frames),
                    frames_per_window=config.frames_per_window,
                    frame_stride=config.frame_stride,
                    window_stride=config.window_stride,
                )
            )
        return len(self.windows) > before

    def __len__(self) -> int:
        return len(self.windows)

    def adjacent_window_pairs(self) -> list[tuple[int, int]]:
        return [
            (i - 1, i)
            for i in range(1, len(self.windows))
            if self.windows[i - 1][0] is self.windows[i][0]
        ]

    def __getitem__(self, index: int) -> dict:
        try:
            from ego4d.research.util.masks import decode_mask
        except ImportError as exc:
            raise ImportError(
                "Install the Ego-Exo4D decoder with pip install -e '.[egoexo]'."
            ) from exc

        views, indices = self.windows[index]
        size = views[0].size
        clips, layouts = zip(
            *(read_frames_with_layout(view.path, indices, size) for view in views), strict=True
        )
        rgb = np.stack(clips, axis=1)
        rgb = rgb.reshape(-1, *rgb.shape[2:])
        frames = [(view, frame) for frame in indices for view in views]
        instances = np.zeros((len(frames), *size), dtype=np.int32)
        valid = np.zeros_like(instances, dtype=bool)
        for labels, usable, (view, frame), layout in zip(
            instances, valid, frames, layouts * len(indices), strict=True
        ):
            usable[layout.region] = True
            labels[~usable] = -1
            for track_id, annotation in view.masks.get(frame, []):
                mask = np.asarray(decode_mask(annotation), dtype=np.uint8)
                mask = layout.transform(mask, discrete=True) != 0
                usable[mask & (labels != 0)] = False
                labels[mask] = track_id
        frame_indices = torch.tensor([frame for _, frame in frames])
        timestamps = frame_indices.to(torch.float64) / views[0].fps
        absent = torch.zeros((len(frames), views[0].track_count + 1), dtype=torch.bool)
        for i, (view, frame) in enumerate(frames):
            absent[i, list(view.absences.get(frame, ()))] = True
        sample = {
            "sequence_id": views[0].take_uid,
            "rgb": torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div_(255),
            "frame_indices": frame_indices,
            "frame_timestamps_sec": timestamps,
            "cutoff_sec": timestamps[-1],
            "annotations": {
                "instance_map": torch.from_numpy(instances),
                "pixel_valid": torch.from_numpy(valid),
                "mask_available": torch.ones(len(frames), dtype=torch.bool),
                "track_absent": absent,
                "track_ids_verified": torch.tensor(True),
                "background_annotated": torch.tensor(
                    [frame in view.complete for view, frame in frames]
                ),
                "action_segments": None,
                "action_coverage_end_sec": torch.tensor(0.0),
            },
        }
        if len(views) > 1:
            sample["view_indices"] = torch.arange(len(views)).repeat(len(indices))
        return sample
