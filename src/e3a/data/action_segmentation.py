import json
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path, PurePosixPath

import torch
from torch import Tensor

from ..config import DataConfig, RunConfig

IGNORE_ACTION = -100
SPLITS = ("train", "val", "test")


def segmentation_supervised(config: RunConfig) -> bool:
    data = config.data
    enabled = config.segmentation.enabled and data.source == "hoi4d"
    if data.supervise_segmentation is True and not enabled:
        raise ValueError("Action segmentation supervision requires an enabled HOI4D source.")
    return enabled and data.supervise_segmentation is not False


def validate_segmentation_labels(labels: tuple[str, ...]) -> None:
    if (
        not labels
        or any(
            not isinstance(label, str) or not label or label != label.strip().casefold()
            for label in labels
        )
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("Action segmentation requires distinct normalized class names.")


@dataclass(frozen=True)
class SegmentationRecording:
    frame_indices: tuple[int, ...]
    targets: tuple[int, ...] | None


@dataclass(frozen=True)
class SegmentationManifest:
    labels: tuple[str, ...]
    splits: dict[str, dict[str, SegmentationRecording]]
    official: bool

    @classmethod
    def load(cls, path: Path) -> "SegmentationManifest":
        """Read ordered RGB frame and label mappings for a frozen benchmark."""
        manifest = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        labels = tuple(manifest["labels"])
        validate_segmentation_labels(labels)
        official = manifest.get("official", False)
        if type(official) is not bool or set(manifest["splits"]) != set(SPLITS):
            raise ValueError(
                f"Expected a boolean official flag and train/val/test splits in {path}."
            )
        splits: dict[str, dict[str, SegmentationRecording]] = {}
        seen = set()
        for split in SPLITS:
            recordings: dict[str, SegmentationRecording] = {}
            for row in manifest["splits"][split]:
                sequence = row["sequence_id"]
                relative = PurePosixPath(sequence)
                indices = tuple(row["frame_indices"])
                raw_targets = row.get("labels")
                targets = None if raw_targets is None else tuple(raw_targets)
                if (
                    relative.is_absolute()
                    or len(relative.parts) != 7
                    or ".." in relative.parts
                    or relative.as_posix() != sequence
                    or sequence in seen
                    or not indices
                    or any(type(index) is not int or index < 0 for index in indices)
                    or any(a >= b for a, b in pairwise(indices))
                    or (official and len(indices) != 150)
                    or (split != "test" and targets is None)
                    or (
                        targets is not None
                        and (
                            len(targets) != len(indices)
                            or any(
                                type(target) is not int or not 0 <= target < len(labels)
                                for target in targets
                            )
                        )
                    )
                ):
                    raise ValueError(
                        f"Invalid or duplicate action segmentation mapping for {sequence!r}."
                    )
                recordings[sequence] = SegmentationRecording(indices, targets)
                seen.add(sequence)
            splits[split] = recordings
        if official and (
            len(labels) != 19
            or len(splits["train"]) + len(splits["val"]) != 2971
            or len(splits["test"]) != 892
        ):
            raise ValueError(
                "Official HOI4D requires 19 classes, 2971 development and 892 test sequences."
            )
        return cls(labels, splits, official)


def hoi4d_segmentation_manifest(data: DataConfig) -> SegmentationManifest | None:
    if data.segmentation_manifest is None:
        return None
    if data.source != "hoi4d":
        raise ValueError("Action segmentation frame mappings use the HOI4D format.")
    manifest = SegmentationManifest.load(data.segmentation_manifest)
    if any(
        ids and (split not in manifest.splits or ids != list(manifest.splits[split]))
        for split, ids in data.sequences.items()
    ):
        raise ValueError("Explicit HOI4D splits must match the action segmentation manifest.")
    return manifest


def segmentation_targets(window: dict, labels: tuple[str, ...]) -> Tensor:
    annotations = window["annotations"]
    if "segmentation_labels" in annotations:
        return annotations["segmentation_labels"]
    vocabulary = {name: index for index, name in enumerate(labels)}
    times = window["frame_timestamps_sec"]
    result = torch.full_like(times, IGNORE_ACTION, dtype=torch.long)
    for index, segments in enumerate(annotations["action_segments"]):
        if not segments:
            continue
        # Distinct unseen classes retain their boundaries and count as errors in evaluation.
        unknown = sorted({event.label.casefold() for event in segments} - vocabulary.keys())
        unknown_ids = {name: len(labels) + offset for offset, name in enumerate(unknown)}
        ambiguous = torch.zeros_like(times[index], dtype=torch.bool)
        for event in segments:
            name = event.label.casefold()
            class_id = vocabulary.get(name, unknown_ids.get(name))
            active = (times[index] >= event.start_sec) & (times[index] < event.end_sec)
            ambiguous |= active & (result[index] != IGNORE_ACTION) & (result[index] != class_id)
            result[index, active] = class_id
        result[index, ambiguous] = IGNORE_ACTION
    return result
