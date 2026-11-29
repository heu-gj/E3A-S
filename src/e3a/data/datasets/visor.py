import bisect
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ...config import DataConfig
from .hoi4d_annotations import ActionSegment


def _video_folders(root: Path, split: str) -> dict[str, Path]:
    folder = root / "GroundTruth-SparseAnnotations/rgb_frames" / split
    videos = {}
    for path in sorted(folder.glob("*/*")):
        if not path.is_dir() or path.name.startswith("."):
            continue
        if path.name in videos:
            raise ValueError(f"Duplicate VISOR video folder in {split}: {path.name}")
        videos[path.name] = path
    return videos


def _frame_index(name: str) -> int:
    return int(Path(name).stem.rsplit("_", 1)[-1])


def _seconds(timestamp: str) -> float:
    hours, minutes, seconds = map(float, timestamp.split(":"))
    return hours * 3600 + minutes * 60 + seconds


def _csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _epic_windows(rows, frames, count, stride, gap, lookback):
    times = [frame.timestamp for frame in frames]
    for row in rows:
        start = _seconds(row["start_timestamp"])
        stop = bisect.bisect_right(times, start - gap)
        begin = stop - 1 - (count - 1) * stride
        if begin < 0 or times[begin] < start - gap - lookback:
            continue
        event = (
            ActionSegment(
                row["verb_class"], start, _seconds(row["stop_timestamp"]), row.get("noun_class")
            )
            if "verb_class" in row
            else None
        )
        yield frames[begin:stop:stride], event, row["narration_id"], start - gap


def _labels(objects: list[dict], size: tuple[int, int], source: tuple[int, int]):
    ids = np.zeros(size, dtype=np.int32)
    semantic = np.zeros_like(ids)
    scale = (size[1] / source[1], size[0] / source[0])
    for index, obj in enumerate(objects, start=1):
        mask = np.zeros(size, dtype=np.uint8)
        for polygon in obj["segments"]:
            if len(polygon) >= 3:
                cv2.fillPoly(mask, [np.rint(np.asarray(polygon) * scale).astype(np.int32)], 1)
        inside = mask != 0
        occupied = inside & (ids != 0)
        ids[inside] = index
        semantic[inside] = int(obj["class_id"])
        ids[occupied] = semantic[occupied] = -1
    return ids, semantic


def _contacts(objects: list[dict], offset: int):
    ids = {obj["id"]: index for index, obj in enumerate(objects, offset + 1) if "id" in obj}
    for actor, obj in enumerate(objects, offset + 1):
        target = obj.get("in_contact_object")
        if target == "hand-not-in-contact":
            yield actor, 0
        elif target == "none-of-the-above":
            yield actor, -1
        elif isinstance(target, str) and target in ids and ids[target] != actor:
            yield actor, ids[target]


@dataclass(frozen=True)
class _Frame:
    index: int
    timestamp: float
    path: Path


@dataclass(frozen=True)
class _Observation:
    video: str
    objects: dict[str, list[dict]]
    frames: list[_Frame]
    event: ActionSegment | None
    narration_id: str
    protocol_cutoff: float | None


class VISORDataset(Dataset):
    """Read extracted sparse RGB and manual masks, optionally using EPIC action windows."""

    def __init__(self, config: DataConfig, split: str, sequence_ids: list[str]) -> None:
        if config.epic_annotations is None:
            raise ValueError(
                "Set data.epic_annotations to the EPIC-100 CSV directory for frame timing."
            )
        root = Path(config.root).expanduser()
        epic_protocol = config.source == "epic_visor"
        media_splits = (split,)
        if (
            epic_protocol
            and split != "test"
            and (split != "train" or not config.epic_use_visor_train_only)
        ):
            media_splits = ("train", "val")
        video_folders = {}
        for media_split in media_splits:
            for video, path in _video_folders(root, media_split).items():
                if video in video_folders:
                    raise ValueError(f"VISOR video {video} appears in multiple media splits.")
                video_folders[video] = media_split, path
        if not video_folders:
            raise FileNotFoundError(
                f"No extracted VISOR RGB folders below {root}. Expected "
                "GroundTruth-SparseAnnotations/rgb_frames/<split>/<participant>/<video>/*.jpg."
            )
        self.image_size = tuple(config.image_size) if config.image_size is not None else None
        self.windows: list[_Observation] = []
        self.action_labels: set[str] = set()
        self.noun_labels: set[str] = set()
        self.coverage = {"rgb_videos": len(video_folders)}
        epic = Path(config.epic_annotations).expanduser()
        fps = {row["video_id"]: float(row["fps"]) for row in _csv(epic / "EPIC_100_video_info.csv")}
        mapping = (
            json.loads((root / "frame_mapping.json").read_text(encoding="utf-8"))
            if epic_protocol
            else {}
        )
        actions = defaultdict(list)
        if epic_protocol:
            if not all(
                math.isfinite(value) and value > 0
                for value in (config.epic_gap_sec, config.epic_lookback_sec)
            ):
                raise ValueError("The EPIC gap and sparse lookback must be positive and finite.")
            csv_split = {"val": "validation", "test": "test_timestamps"}.get(split, split)
            for row in _csv(epic / f"EPIC_100_{csv_split}.csv"):
                actions[row["video_id"]].append(row)
            self.coverage["official_actions"] = sum(map(len, actions.values()))
            selected = sequence_ids or sorted(video_folders.keys() & actions.keys())
            if missing := set(selected) - actions.keys():
                raise ValueError(
                    f"Videos outside the official EPIC {split} split: {sorted(missing)}"
                )
            self.coverage["actions_on_selected_rgb_videos"] = sum(
                len(actions[video]) for video in selected
            )
        else:
            selected = sequence_ids or list(video_folders)
            if config.hold_out_epic_eval and split != "test":
                held_out = {
                    row["video_id"]
                    for csv_split in ("validation", "test_timestamps")
                    for row in _csv(epic / f"EPIC_100_{csv_split}.csv")
                }
                if sequence_ids and (overlap := held_out.intersection(sequence_ids)):
                    raise ValueError(f"Requested VISOR IDs held out for EPIC: {sorted(overlap)}")
                selected = [video for video in selected if video not in held_out]

        for video in selected:
            if video not in video_folders:
                raise ValueError(f"Extracted VISOR RGB missing for {split} video {video!r}.")
            media_split, folder = video_folders[video]
            path = (
                root / "GroundTruth-SparseAnnotations/annotations" / media_split / f"{video}.json"
            )
            if not path.exists() and media_split != "test":
                if sequence_ids:
                    raise FileNotFoundError(f"VISOR annotation missing for {video}: {path}")
                continue
            rate = fps.get(video)
            if rate is None or not math.isfinite(rate) or rate <= 0:
                raise ValueError(f"No valid FPS in EPIC-100 video metadata for {video!r}.")
            indexed_frames = {}
            video_mapping = mapping.get(video, {})
            for image in sorted(folder.glob(f"{video}_frame_*.jpg")):
                mapped = video_mapping.get(image.name)
                if mapped is None and epic_protocol:
                    continue
                index = _frame_index(mapped or image.name)
                if index >= 1:
                    indexed_frames.setdefault(index, _Frame(index, (index - 1) / rate, image))
            frames = sorted(indexed_frames.values(), key=lambda frame: frame.index)
            if epic_protocol:
                windows = _epic_windows(
                    actions[video],
                    frames,
                    config.frames_per_window,
                    config.frame_stride,
                    config.epic_gap_sec,
                    config.epic_lookback_sec,
                )
            else:
                span = (config.frames_per_window - 1) * config.frame_stride + 1
                windows = (
                    (frames[start : start + span : config.frame_stride], None, "", None)
                    for start in range(0, len(frames) - span + 1, config.window_stride)
                )
            windows = list(windows)
            if not windows:
                continue
            objects = (
                {
                    row["image"]["name"]: row["annotations"]
                    for row in json.loads(path.read_text(encoding="utf-8"))["video_annotations"]
                }
                if path.exists()
                else {}
            )
            for frames, event, uid, protocol_cutoff in windows:
                self.windows.append(
                    _Observation(video, objects, frames, event, uid, protocol_cutoff)
                )
                if event is not None:
                    self.action_labels.add(event.label.casefold())
                    if event.noun:
                        self.noun_labels.add(event.noun)
        if not self.windows:
            raise ValueError(
                f"No usable {config.source} {split} windows. Check RGB and annotation coverage."
            )
        self.coverage.update(
            windows=len(self.windows), usable_videos=len({w.video for w in self.windows})
        )

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict:
        window = self.windows[index]
        rgbs, instances, semantics, available, contacts = [], [], [], [], []
        offset = 0
        for frame in window.frames:
            image = cv2.imread(str(frame.path), cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(f"Could not decode VISOR RGB: {frame.path}")
            source = image.shape[:2]
            size = self.image_size or source
            if size != source:
                image = cv2.resize(image, size[::-1], interpolation=cv2.INTER_AREA)
            rgbs.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            objects = window.objects.get(frame.path.name)
            available.append(objects is not None)
            if objects is None:
                ids = semantic = np.full(size, -1, dtype=np.int32)
                contacts.append(())
            else:
                ids, semantic = _labels(objects, size, source)
                ids[ids > 0] += offset
                contacts.append(tuple(_contacts(objects, offset)))
                offset += len(objects)
            instances.append(ids)
            semantics.append(semantic)
        masks = torch.from_numpy(np.stack(instances))
        timestamps = torch.tensor([frame.timestamp for frame in window.frames], dtype=torch.float64)
        sample = {
            "sequence_id": window.video,
            "rgb": torch.from_numpy(np.stack(rgbs)).permute(0, 3, 1, 2).float().div_(255),
            "frame_indices": torch.tensor([frame.index for frame in window.frames]),
            "frame_timestamps_sec": timestamps,
            "cutoff_sec": timestamps[-1],
            "annotations": {
                "instance_map": masks,
                "semantic_map": torch.from_numpy(np.stack(semantics)),
                "pixel_valid": masks >= 0,
                "mask_available": torch.tensor(available),
                "frame_local_instances": torch.tensor(True),
                "track_ids_verified": torch.tensor(False),
                "contacts": contacts,
                "action_segments": (window.event,) if window.event is not None else None,
                "action_coverage_end_sec": torch.tensor(0.0),
            },
        }
        if window.protocol_cutoff is not None:
            sample.update(sample_id=window.narration_id, protocol_cutoff_sec=window.protocol_cutoff)
        return sample
