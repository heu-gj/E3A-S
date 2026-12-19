import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor
from torch.nn import functional as F
from torchvision.ops import box_convert, generalized_box_iou

from ..config import EntityLossConfig, MatchingConfig
from ..data.entity_targets import EntityTargets


@torch.no_grad()
def match_entities(
    prediction: dict[str, Tensor],
    targets: EntityTargets,
    weights: EntityLossConfig | MatchingConfig,
    reserved: tuple[Tensor, Tensor] | None = None,
    *,
    frame_local: bool = False,
    num_hands: int = 0,
    hand_ids: Tensor | None = None,
    slot_valid: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Assign each labeled track to one slot for the entire observation window."""
    if not targets.visible.shape[1]:
        empty = targets.instance_ids.new_empty(0, dtype=torch.long)
        return empty, empty
    logits = prediction["mask_logits"].float()
    num_slots = logits.shape[1]
    num_tracks = targets.visible.shape[1]
    cost = logits.new_zeros((num_slots, num_tracks))
    observations = torch.zeros_like(cost) if slot_valid is not None else None
    eligible = torch.zeros_like(cost, dtype=torch.bool) if slot_valid is not None else None
    frame_slots, frame_tracks = [], []

    if num_hands and hand_ids is not None and not frame_local:
        raise ValueError("Hand IDs must use frame-local VISOR annotations.")
    for frame, visible in enumerate(targets.visible):
        if not visible.any():
            continue
        valid = targets.pixel_valid[frame]
        frame_logits = logits[frame, :, valid]
        masks = targets.masks[frame, visible][:, valid].float()
        probabilities = frame_logits.sigmoid()
        bce = F.softplus(frame_logits).mean(dim=-1, keepdim=True)
        bce = bce - (frame_logits @ masks.T) / frame_logits.shape[-1]
        intersection = probabilities @ masks.T
        mass = probabilities.sum(dim=-1, keepdim=True) + masks.sum(dim=-1)
        dice = 1 - (2 * intersection + 1) / (mass + 1)

        boxes = prediction["boxes_cxcywh"][frame].float()
        gt_boxes = targets.boxes_cxcywh[frame, visible]
        l1 = torch.cdist(boxes, gt_boxes, p=1)
        giou = generalized_box_iou(
            box_convert(boxes, in_fmt="cxcywh", out_fmt="xyxy"),
            box_convert(gt_boxes, in_fmt="cxcywh", out_fmt="xyxy"),
        )
        visibility = F.softplus(-prediction["visibility_logits"][frame].float())[:, None]
        frame_cost = (
            weights.mask_bce * bce
            + weights.mask_dice * dice
            + weights.box_l1 * l1
            + weights.box_giou * (1 - giou)
            + weights.visibility * visibility
        )
        if frame_local:
            tracks = torch.where(visible)[0]
            # Reserve fixed left/right rows before solving the rectangular object problem.
            if num_hands and hand_ids is not None:
                ids = targets.instance_ids[tracks]
                fixed = hand_ids[frame, :, None] == ids[None]
                hand_slots, hand_tracks = torch.where(fixed)
                frame_slots.append(hand_slots)
                frame_tracks.append(tracks[hand_tracks])
                objects = ~fixed.any(dim=0)
                frame_cost = frame_cost[:, objects]
                tracks = tracks[objects]
            rows, columns = linear_sum_assignment(frame_cost[num_hands:].cpu().numpy())
            frame_slots.append(torch.as_tensor(rows, device=logits.device) + num_hands)
            frame_tracks.append(tracks[columns])
        else:
            if slot_valid is not None:
                usable = slot_valid[frame, :, None]
                frame_cost = frame_cost.masked_fill(~usable, 0)
                observations[:, visible] += usable
                overlaps = (frame_logits > 0).float() @ masks.T > 0
                eligible[:, visible] |= usable & overlaps
            cost[:, visible] += frame_cost

    if frame_local and frame_slots:
        return torch.cat(frame_slots), torch.cat(frame_tracks)

    counts = targets.visible.sum(dim=0) if observations is None else observations
    cost = cost / counts.clamp_min(1)
    free = torch.ones(num_slots, dtype=torch.bool, device=logits.device)
    free[:num_hands] = False
    new = torch.ones(num_tracks, dtype=torch.bool, device=logits.device)
    fixed_slots = fixed_tracks = torch.empty(0, dtype=torch.long, device=logits.device)
    if reserved is not None:
        previous_ids, previous_slots = reserved
        same_track = previous_ids[:, None] == targets.instance_ids[None]
        fixed = same_track if eligible is None else same_track & eligible[previous_slots]
        free[previous_slots[fixed.any(dim=1) | ~same_track.any(dim=1)]] = False
        old, fixed_tracks = torch.where(fixed)
        fixed_slots = previous_slots[old]
        new[fixed_tracks] = False
    free_slots, new_tracks = torch.where(free)[0], torch.where(new)[0]
    cost = cost[free_slots[:, None], new_tracks]
    if not cost.numel():
        return fixed_slots, fixed_tracks
    if eligible is not None:
        eligible = eligible[free_slots[:, None], new_tracks]
        # Maximize the number of eligible matches before comparing their costs.
        penalty = (cost.abs().amax() + 1) * (2 * min(cost.shape) + 1)
        cost = cost.masked_fill(~eligible, penalty)
    slots, tracks = linear_sum_assignment(cost.cpu().numpy())
    slots = torch.as_tensor(slots, device=logits.device)
    tracks = torch.as_tensor(tracks, device=logits.device)
    if eligible is not None:
        accepted = eligible[slots, tracks]
        slots, tracks = slots[accepted], tracks[accepted]
    return torch.cat((fixed_slots, free_slots[slots])), torch.cat(
        (fixed_tracks, new_tracks[tracks])
    )
