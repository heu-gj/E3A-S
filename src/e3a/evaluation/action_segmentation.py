import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from ..artifacts import atomic_output
from ..data.action_segmentation import IGNORE_ACTION, segmentation_targets

_OVERLAPS = (0.1, 0.25, 0.5)


def _segments(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    return values[starts], starts, np.r_[starts[1:], len(values)]


def _edit(prediction: np.ndarray, targets: np.ndarray) -> float:
    previous = list(range(len(targets) + 1))
    for i, label in enumerate(prediction, start=1):
        current = [i]
        for j, target in enumerate(targets, start=1):
            current.append(
                min(current[-1] + 1, previous[j] + 1, previous[j - 1] + int(label != target))
            )
        previous = current
    return 1 - previous[-1] / max(len(prediction), len(targets))


@dataclass
class ActionSegmentationMetrics:
    frames: int = 0
    correct: int = 0
    known_frames: int = 0
    edits: list[float] = field(default_factory=list)
    true_positive: np.ndarray = field(default_factory=lambda: np.zeros(len(_OVERLAPS), dtype=int))
    predicted: int = 0
    expected: int = 0

    def update(self, prediction: np.ndarray, targets: np.ndarray, num_classes: int) -> None:
        positions = np.flatnonzero(targets != IGNORE_ACTION)
        if not len(positions):
            return
        self.frames += len(positions)
        self.correct += int((prediction[positions] == targets[positions]).sum())
        self.known_frames += int((targets[positions] < num_classes).sum())
        # Do not join predicted or target segments across unannotated gaps.
        edits = []
        for span in np.split(positions, np.flatnonzero(np.diff(positions) != 1) + 1):
            labels, starts, ends = _segments(prediction[span])
            gt, gt_starts, gt_ends = _segments(targets[span])
            edits.append(_edit(labels, gt))
            self.predicted += len(labels)
            self.expected += len(gt)
            matched = np.zeros((len(_OVERLAPS), len(gt)), dtype=bool)
            for label, start, end in zip(labels, starts, ends, strict=True):
                intersection = np.maximum(
                    0, np.minimum(end, gt_ends) - np.maximum(start, gt_starts)
                )
                union = np.maximum(end, gt_ends) - np.minimum(start, gt_starts)
                iou = intersection / union * (label == gt)
                best = int(iou.argmax())
                hits = (iou[best] >= _OVERLAPS) & ~matched[:, best]
                matched[:, best] |= hits
                self.true_positive += hits
        self.edits.append(float(np.mean(edits)))

    def compute(self) -> dict[str, int | float | None]:
        result = {
            "action_segmentation_labeled_frames": self.frames,
            "action_segmentation_vocabulary_coverage": self.known_frames / self.frames
            if self.frames
            else None,
            "action_segmentation_accuracy": 100 * self.correct / self.frames
            if self.frames
            else None,
            "action_segmentation_edit": 100 * float(np.mean(self.edits)) if self.edits else None,
        }
        segments = self.predicted + self.expected
        result.update(
            {
                f"action_segmentation_f1_at_{round(100 * overlap)}": 200 * int(correct) / segments
                if segments
                else None
                for overlap, correct in zip(_OVERLAPS, self.true_positive, strict=True)
            }
        )
        return result


@dataclass
class _Timeline:
    scores: Tensor
    votes: Tensor
    targets: Tensor
    frames: Tensor

    @classmethod
    def create(cls, length: int, classes: int) -> "_Timeline":
        return cls(
            torch.zeros(length, classes),
            torch.zeros(length, dtype=torch.long),
            torch.full((length,), IGNORE_ACTION, dtype=torch.long),
            torch.full((length,), -1, dtype=torch.long),
        )


class ActionSegmentationEvaluator:
    """Fuse overlapping window logits at their source positions and score entire recordings."""

    def __init__(self, labels: tuple[str, ...], sequences: tuple[str, ...]) -> None:
        self.labels = labels
        self.sequences = sequences
        self.timelines: dict[str, _Timeline] = {}

    def update(
        self, window: dict, outputs: dict[str, Tensor], selected: Tensor | None = None
    ) -> None:
        scores = outputs["action_segmentation_logits"].float().cpu()
        targets = segmentation_targets(window, self.labels).cpu()
        for index, sequence in enumerate(window["sequence_id"]):
            if selected is not None and not selected[index]:
                continue
            length = int(window["segmentation_length"][index])
            if sequence not in self.timelines:
                self.timelines[sequence] = _Timeline.create(length, len(self.labels))
            timeline = self.timelines[sequence]
            if len(timeline.votes) != length:
                raise ValueError(
                    f"Inconsistent action segmentation timeline length for {sequence}."
                )
            positions = window["segmentation_positions"][index]
            frames = window["frame_indices"][index]
            repeated = timeline.votes[positions] > 0
            if (repeated & (timeline.frames[positions] != frames)).any() or (
                repeated & (timeline.targets[positions] != targets[index])
            ).any():
                raise ValueError(
                    f"Inconsistent overlapping action segmentation windows for {sequence}."
                )
            if not torch.isfinite(scores[index]).all():
                raise FloatingPointError(f"Non-finite action segmentation logits for {sequence}.")
            timeline.scores[positions] += scores[index]
            timeline.votes[positions] += 1
            timeline.targets[positions] = targets[index]
            timeline.frames[positions] = frames

    def finish(
        self, predictions_path: Path | None = None, submission_path: Path | None = None
    ) -> dict[str, int | float | None]:
        missing = [
            seq
            for seq in self.sequences
            if seq not in self.timelines or not self.timelines[seq].votes.all()
        ]
        if missing:
            raise ValueError(
                f"Action segmentation needs complete recordings. First incomplete sequence: {missing[0]}."
            )
        metrics = ActionSegmentationMetrics()
        outputs = {}
        for sequence in self.sequences:
            timeline = self.timelines[sequence]
            # Summed logits preserve the same argmax as their mean at each frame.
            prediction = timeline.scores.argmax(dim=-1).numpy()
            metrics.update(prediction, timeline.targets.numpy(), len(self.labels))
            outputs[sequence] = prediction
        submission = None
        if submission_path is not None:
            submission = np.stack(list(outputs.values()))
            if submission.shape != (892, 150):
                raise ValueError(
                    "Official HOI4D action segmentation submissions must have shape (892, 150)."
                )
        if predictions_path is not None:
            with (
                atomic_output(predictions_path) as pending,
                pending.open("w", encoding="utf-8") as handle,
            ):
                for seq, values in outputs.items():
                    frames = self.timelines[seq].frames.tolist()
                    labels, starts, ends = _segments(values)
                    segments = [
                        {
                            "label": self.labels[label],
                            "first_frame": frames[start],
                            "last_frame": frames[end - 1],
                        }
                        for label, start, end in zip(labels, starts, ends, strict=True)
                    ]
                    handle.write(
                        json.dumps(
                            {
                                "sequence_id": seq,
                                "frame_indices": frames,
                                "action_ids": values.tolist(),
                                "segments": segments,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
        if submission_path is not None:
            with atomic_output(submission_path) as pending, pending.open("wb") as handle:
                np.save(handle, submission, allow_pickle=False)
        return {"action_segmentation_sequences": len(outputs), **metrics.compute()}
