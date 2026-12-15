from dataclasses import dataclass, replace

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor
from torchvision.ops import box_convert, box_iou

from ..data.contact import contact_rows
from ..data.entity_targets import EntityTargets


def mask_iou(prediction: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    prediction = prediction[:, valid].float()
    target = target[:, valid].float()
    intersection = prediction @ target.T
    union = prediction.sum(dim=1, keepdim=True) + target.sum(dim=1) - intersection
    return intersection / union.clamp_min(1)


def match_track_slots(
    masks: Tensor, targets: EntityTargets, threshold: float, *, slot_valid: Tensor | None = None
) -> dict[int, int]:
    if not targets.instance_ids.numel():
        return {}
    ious = masks.new_zeros((masks.shape[1], targets.visible.shape[1]), dtype=torch.float32)
    observations = None if slot_valid is None else torch.zeros_like(ious)
    for frame in targets.visible.any(dim=1).nonzero(as_tuple=True)[0].tolist():
        visible = targets.visible[frame]
        overlap = mask_iou(masks[frame], targets.masks[frame, visible], targets.pixel_valid[frame])
        if observations is not None:
            usable = slot_valid[frame, :, None]
            observations[:, visible] += usable
            overlap = overlap.masked_fill(~usable, 0)
        ious[:, visible] += overlap
    counts = targets.visible.sum(dim=0) if observations is None else observations
    ious /= counts.clamp_min(1)
    eligible = (ious >= threshold) & (counts > 0)
    cost = -eligible.float() * (1 + min(ious.shape)) - ious
    rows, cols = linear_sum_assignment(cost.cpu().numpy())
    accepted = eligible.cpu().numpy()[rows, cols]
    ids = targets.instance_ids.cpu().numpy()[cols[accepted]].tolist()
    return dict(zip(ids, rows[accepted].tolist(), strict=True))


def _count_matches(iou: Tensor, threshold: float) -> int:
    eligible = (iou >= threshold).cpu().numpy()
    rows, cols = linear_sum_assignment(~eligible)
    return int(eligible[rows, cols].sum())


@dataclass
class EntityMetrics:
    visible_targets: int = 0
    mask_matches: int = 0
    box_matches: int = 0

    def update(
        self,
        masks: Tensor,
        boxes: Tensor,
        detected: Tensor,
        targets: EntityTargets,
        threshold: float,
    ) -> None:
        self.visible_targets += int(targets.visible.sum())
        scored = targets.visible.any(dim=1) & detected.any(dim=1)
        for frame in scored.nonzero(as_tuple=True)[0].tolist():
            visible = targets.visible[frame]
            overlap = mask_iou(
                masks[frame, detected[frame]],
                targets.masks[frame, visible],
                targets.pixel_valid[frame],
            )
            self.mask_matches += _count_matches(overlap, threshold)

            pred_boxes = box_convert(boxes[frame, detected[frame]], "cxcywh", "xyxy").clamp(0, 1)
            gt_boxes = box_convert(targets.boxes_cxcywh[frame, visible], "cxcywh", "xyxy")
            self.box_matches += _count_matches(box_iou(pred_boxes, gt_boxes), threshold)

    def compute(self) -> dict[str, int | float | None]:
        count = self.visible_targets
        return {
            "visible_targets": count,
            "mask_matches": self.mask_matches,
            "box_matches": self.box_matches,
            "mask_recall": self.mask_matches / count if count else None,
            "box_recall": self.box_matches / count if count else None,
        }


@dataclass
class CrossViewMetrics:
    windows: int = 0
    targets: int = 0
    detected: int = 0
    hits: int = 0

    def update(
        self, masks: Tensor, targets: EntityTargets, views: Tensor, threshold: float
    ) -> None:
        self.windows += 1
        visible = [targets.visible & (views == view)[:, None] for view in range(2)]
        mappings = [
            match_track_slots(masks, replace(targets, visible=per_view), threshold)
            for per_view in visible
        ]
        shared = set(targets.instance_ids[visible[0].any(0) & visible[1].any(0)].tolist())
        detected = shared.intersection(*mappings)
        self.targets += len(shared)
        self.detected += len(detected)
        self.hits += sum(mappings[0][track] == mappings[1][track] for track in detected)

    def compute(self) -> dict[str, int | float | None]:
        if not self.windows:
            return {}
        return {
            "cross_view_windows": self.windows,
            "cross_view_targets": self.targets,
            "cross_view_detected": self.detected,
            "cross_view_identity_recall": self.hits / self.targets if self.targets else None,
            "cross_view_association_accuracy": self.hits / self.detected if self.detected else None,
        }


@dataclass
class ContactMetrics:
    labels: int = 0
    matched: int = 0
    hits: int = 0

    def update(
        self,
        logits: Tensor,
        contacts,
        masks: Tensor,
        detected: Tensor,
        targets: EntityTargets,
        threshold: float,
    ) -> None:
        frame_slots = [{} for _ in contacts]
        available = targets.available.tolist()
        for frame, pairs in enumerate(contacts):
            if not pairs or not available[frame]:
                continue
            self.labels += len(pairs)
            frame_slice = slice(frame, frame + 1)
            frame_targets = replace(
                targets,
                masks=targets.masks[frame_slice],
                visible=targets.visible[frame_slice],
                pixel_valid=targets.pixel_valid[frame_slice],
            )
            frame_masks = masks[frame_slice] & detected[frame_slice, :, None, None]
            frame_slots[frame] = match_track_slots(frame_masks, frame_targets, threshold)
        rows = list(contact_rows(contacts, frame_slots, masks.shape[1]))
        if rows:
            frame, actor, destination = torch.tensor(rows, device=logits.device).T
            self.matched += len(rows)
            self.hits += int((logits[frame, actor].argmax(dim=-1) == destination).sum())

    def compute(self) -> dict[str, int | float | None]:
        return {
            "contact_labels": self.labels,
            "contact_matched": self.matched,
            "contact_recall": self.hits / self.labels if self.labels else None,
        }


@dataclass
class HandMetrics:
    """Score the designated side, without giving credit for an object or the other hand."""

    visible: int = 0
    absent: int = 0
    mask_hits: int = 0
    false_positives: int = 0

    def update(self, masks, detected, targets, hand_ids, threshold):
        hand_ids = hand_ids.to(masks.device)
        absent = targets.available[:, None] & (hand_ids == 0)
        self.absent += int(absent.sum())
        self.false_positives += int((absent & detected[:, :2]).sum())
        matches = (hand_ids[:, :, None] == targets.instance_ids) & targets.visible[:, None, :]
        frames, sides, tracks = torch.where(matches)
        if frames.numel():
            self.visible += frames.numel()
            prediction = masks[frames, sides] & targets.pixel_valid[frames]
            truth = targets.masks[frames, tracks]
            iou = (prediction & truth).sum((-1, -2)) / (prediction | truth).sum((-1, -2))
            self.mask_hits += int((detected[frames, sides] & (iou >= threshold)).sum())

    def compute(self):
        return {
            "hand_visible_count": self.visible,
            "hand_absent_count": self.absent,
            "hand_mask_recall": self.mask_hits / self.visible if self.visible else None,
            "hand_absent_fpr": self.false_positives / self.absent if self.absent else None,
        }
