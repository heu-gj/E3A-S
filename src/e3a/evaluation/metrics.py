from dataclasses import dataclass, replace

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor
from torch.nn import functional as F
from torchvision.ops import box_convert, box_iou

from ..data.contact import contact_rows
from ..data.entity_targets import EntityTargets


def mask_iou(prediction: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    prediction = prediction[:, valid].float()
    target = target[:, valid].float()
    intersection = prediction @ target.T
    union = prediction.sum(dim=1, keepdim=True) + target.sum(dim=1) - intersection
    return intersection / union.clamp_min(1)


def _matched_pairs(overlap: Tensor, threshold: float) -> list[tuple[int, int]]:
    if not overlap.numel():
        return []
    eligible = overlap >= threshold
    penalty = float(min(overlap.shape) + 1)
    cost = (~eligible).float() * penalty - overlap
    rows, cols = linear_sum_assignment(cost.cpu().numpy())
    return [
        (int(row), int(col))
        for row, col in zip(rows, cols, strict=True)
        if bool(eligible[row, col])
    ]


def _mask_boundary(mask: Tensor) -> Tensor:
    padded = F.pad(mask.float()[None, None], (1, 1, 1, 1), value=0)
    eroded = 1 - F.max_pool2d(1 - padded, kernel_size=3, stride=1)
    eroded = eroded.squeeze(0).squeeze(0) > 0.5
    return mask & ~eroded


def _dilate(mask: Tensor) -> Tensor:
    padded = F.pad(mask.float()[None, None], (1, 1, 1, 1), value=0)
    dilated = F.max_pool2d(padded, kernel_size=3, stride=1)
    return dilated.squeeze(0).squeeze(0) > 0


def _boundary_f_score(prediction: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    prediction = prediction & valid
    target = target & valid
    predicted_boundary = _mask_boundary(prediction) & valid
    target_boundary = _mask_boundary(target) & valid
    predicted_count = predicted_boundary.sum()
    target_count = target_boundary.sum()
    if not predicted_count and not target_count:
        return prediction.new_tensor(1.0, dtype=torch.float32)
    precision = (predicted_boundary & _dilate(target_boundary) & valid).sum().float()
    precision = precision / predicted_count.clamp_min(1)
    recall = (target_boundary & _dilate(predicted_boundary) & valid).sum().float()
    recall = recall / target_count.clamp_min(1)
    return 2 * precision * recall / (precision + recall).clamp_min(1e-8)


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
    detected_predictions: int = 0
    mask_matches: int = 0
    duplicate_predictions: int = 0
    box_matches: int = 0
    matched_mask_iou_sum: float = 0.0
    matched_mask_dice_sum: float = 0.0
    boundary_f_sum: float = 0.0
    quality_matches: int = 0

    def update(
        self,
        masks: Tensor,
        boxes: Tensor,
        detected: Tensor,
        targets: EntityTargets,
        threshold: float,
    ) -> None:
        self.visible_targets += int(targets.visible.sum())
        self.detected_predictions += int(detected.sum())
        scored = targets.visible.any(dim=1) & detected.any(dim=1)
        for frame in scored.nonzero(as_tuple=True)[0].tolist():
            visible = targets.visible[frame]
            predicted = masks[frame, detected[frame]]
            expected = targets.masks[frame, visible]
            valid = targets.pixel_valid[frame]
            overlap = mask_iou(predicted, expected, valid)
            pairs = _matched_pairs(overlap, threshold)
            self.mask_matches += len(pairs)
            matched_rows = {row for row, _ in pairs}
            eligible = overlap >= threshold
            self.duplicate_predictions += sum(
                bool(eligible[row].any()) and row not in matched_rows
                for row in range(eligible.shape[0])
            )
            for row, col in pairs:
                predicted_mask = predicted[row] & valid
                target_mask = expected[col] & valid
                intersection = (predicted_mask & target_mask).sum().float()
                mass = predicted_mask.sum().float() + target_mask.sum().float()
                dice = (2 * intersection + 1) / (mass + 1)
                self.matched_mask_iou_sum += float(overlap[row, col])
                self.matched_mask_dice_sum += float(dice)
                self.boundary_f_sum += float(
                    _boundary_f_score(predicted_mask, target_mask, valid)
                )
                self.quality_matches += 1

            pred_boxes = box_convert(boxes[frame, detected[frame]], "cxcywh", "xyxy").clamp(0, 1)
            gt_boxes = box_convert(targets.boxes_cxcywh[frame, visible], "cxcywh", "xyxy")
            self.box_matches += _count_matches(box_iou(pred_boxes, gt_boxes), threshold)

    def compute(self) -> dict[str, int | float | None]:
        count = self.visible_targets
        quality_count = self.quality_matches
        precision = (
            self.mask_matches / self.detected_predictions
            if self.detected_predictions
            else None
        )
        recall = self.mask_matches / count if count else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall
            else 0.0
            if precision is not None and recall is not None
            else None
        )
        return {
            "visible_targets": count,
            "detected_predictions": self.detected_predictions,
            "mask_matches": self.mask_matches,
            "duplicate_predictions": self.duplicate_predictions,
            "box_matches": self.box_matches,
            "mask_precision": precision,
            "mask_recall": recall,
            "mask_f1": f1,
            "mask_duplicate_rate": (
                self.duplicate_predictions / self.detected_predictions
                if self.detected_predictions
                else None
            ),
            "box_recall": self.box_matches / count if count else None,
            "mask_miou": self.matched_mask_iou_sum / quality_count if quality_count else None,
            "mask_dice": self.matched_mask_dice_sum / quality_count if quality_count else None,
            "boundary_f": self.boundary_f_sum / quality_count if quality_count else None,
            "mask_quality_matches": quality_count,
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
