from dataclasses import dataclass

from scipy.optimize import linear_sum_assignment
from torch import Tensor
from torchvision.ops import box_convert, box_iou

from ..data.entity_targets import EntityTargets


def _count_matches(iou: Tensor, threshold: float) -> int:
    eligible = iou >= threshold
    rows, cols = linear_sum_assignment(-eligible.cpu().numpy().astype(int))
    return int(eligible[rows, cols].sum().item())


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
        for frame, visible in enumerate(targets.visible):
            self.visible_targets += int(visible.sum().item())
            if not visible.any() or not detected[frame].any():
                continue

            valid = targets.pixel_valid[frame]
            pred_masks = masks[frame, detected[frame]][:, valid].float()
            gt_masks = targets.masks[frame, visible][:, valid].float()
            intersection = pred_masks @ gt_masks.T
            union = pred_masks.sum(dim=1, keepdim=True) + gt_masks.sum(dim=1) - intersection
            self.mask_matches += _count_matches(intersection / union.clamp_min(1), threshold)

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
