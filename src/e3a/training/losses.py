from collections.abc import Sequence
from dataclasses import dataclass, field, fields

import torch
from torch import Tensor
from torch.nn import functional as F
from torchvision.ops import box_convert, generalized_box_iou_loss

from ..config import AnticipationConfig, EntityLossConfig
from ..data.anticipation import FutureEvent
from ..data.contact import contact_rows
from ..data.entity_targets import build_entity_targets
from ..models.heads.anticipation import future_log_joint
from .identity import identity_consistency, identity_observations
from .matching import match_entities


@dataclass(frozen=True)
class EntityLoss:
    total: Tensor
    components: dict[str, Tensor]
    matched_observations: int
    visibility_observations: int
    future_counts: dict[str, int]
    reservations: list[tuple[Tensor, Tensor]]
    identity_views: list[tuple[Tensor, Tensor]]
    reservation_ids: list[Tensor | None] = field(default_factory=list)
    verified_tracks: list[bool] = field(default_factory=list)


def _forecast_losses(
    event: FutureEvent,
    event_logit: Tensor,
    joint: Tensor,
    onset: Tensor,
    matched_ids: Tensor,
    slots: Tensor,
) -> dict[str, Tensor]:
    losses = {}
    if event.event_valid:
        losses["future_event"] = F.softplus(-event_logit if event.occurs else event_logit)
    if not event.occurs:
        return losses

    if event.target_instance_id is not None:
        matched_slots = slots[matched_ids == event.target_instance_id]
        if matched_slots.numel():
            joint = joint[matched_slots]
            target_log_prob = joint.logsumexp(dim=1, keepdim=True)
            losses["future_target"] = -target_log_prob.squeeze()
            joint = joint - target_log_prob
            onset = onset[matched_slots]

    if event.verb_index is not None:
        joint = joint[:, event.verb_index]
        onset = onset[:, event.verb_index]
        losses["future_verb"] = -joint.logsumexp(dim=0)

    if event.onset_sec is not None:
        expected_onset = (joint.flatten().softmax(dim=0) * onset.flatten()).sum()
        losses["future_onset"] = F.smooth_l1_loss(
            expected_onset, expected_onset.new_tensor(event.onset_sec)
        )
    return losses


def compute_entity_loss(
    predictions: dict[str, Tensor],
    annotations: dict,
    weights: EntityLossConfig,
    *,
    future_events: Sequence[FutureEvent | None] | None = None,
    future_config: AnticipationConfig | None = None,
    earlier: EntityLoss | None = None,
    verb_indices: tuple[int, ...] | None = None,
    forecast_slots_valid: Tensor | None = None,
) -> EntityLoss:
    visibility_logits = predictions["visibility_logits"].float()
    zero = visibility_logits.sum() * 0
    sums = {field.name: zero for field in fields(weights) if field.name != "contact"}
    matched_count = visibility_count = proposal_count = 0
    future_sums: dict[str, Tensor] = {}
    future_counts: dict[str, int] = {}
    reservations = []
    reservation_ids = []
    identity_views = []
    verified_tracks = []
    if future_events is not None:
        if future_config is None or len(future_events) != len(visibility_logits):
            raise ValueError(
                "Future supervision requires a configuration and one label per window."
            )
        joint = future_log_joint(predictions, verb_indices)
        onset = predictions["future_onset_sec"].float()
        event_logits = predictions["future_event_logits"].float()
    for index, visibility in enumerate(visibility_logits):
        new_frames = predictions.get("new_observation_frames")
        targets = build_entity_targets(
            annotations,
            index,
            visibility.device,
            frame_valid=new_frames[index] if new_frames is not None else None,
        )
        if "proposal_logits" in predictions:
            proposal = predictions["proposal_logits"][index].float()
            foreground = targets.masks.any(dim=1) & targets.pixel_valid
            proposal_size = proposal.shape[-2:]
            foreground_cells = F.adaptive_max_pool2d(
                foreground.float().unsqueeze(1), proposal_size
            ).squeeze(1) > 0
            background_fraction = F.adaptive_avg_pool2d(
                (targets.pixel_valid & ~foreground).float().unsqueeze(1), proposal_size
            ).squeeze(1)
            known_background = targets.background_annotated[:, None, None] & (
                background_fraction >= 1 - 1e-6
            )

            proposal_targets = torch.zeros_like(proposal)
            if targets.masks.shape[1]:
                small_masks = F.adaptive_avg_pool2d(
                    targets.masks.float().flatten(0, 1).unsqueeze(1), proposal_size
                ).squeeze(1).reshape(
                    targets.masks.shape[0], targets.masks.shape[1], *proposal_size
                )
                mass = small_masks.sum(dim=(-2, -1))
                ys = torch.arange(proposal_size[0], device=proposal.device, dtype=proposal.dtype)
                xs = torch.arange(proposal_size[1], device=proposal.device, dtype=proposal.dtype)
                center_y = (
                    (small_masks.sum(dim=-1) * ys).sum(dim=-1) / mass.clamp_min(1e-6)
                ).round().long().clamp(0, proposal_size[0] - 1)
                center_x = (
                    (small_masks.sum(dim=-2) * xs).sum(dim=-1) / mass.clamp_min(1e-6)
                ).round().long().clamp(0, proposal_size[1] - 1)
                center_valid = targets.visible & (mass > 0)
                frame_ids, track_ids = center_valid.nonzero(as_tuple=True)
                proposal_targets[
                    frame_ids, center_y[frame_ids, track_ids], center_x[frame_ids, track_ids]
                ] = 1

            known_proposals = foreground_cells | known_background | proposal_targets.bool()
            if known_proposals.any():
                proposal_loss = F.binary_cross_entropy_with_logits(
                    proposal, proposal_targets, reduction="none"
                )
                positive_cells = known_proposals & proposal_targets.bool()
                negative_cells = known_proposals & ~proposal_targets.bool()
                positive_loss = (
                    proposal_loss.masked_select(positive_cells).mean()
                    if positive_cells.any()
                    else proposal.sum() * 0
                )
                negative_loss = (
                    proposal_loss.masked_select(negative_cells).mean()
                    if negative_cells.any()
                    else proposal.sum() * 0
                )
                sums["proposal_bce"] = sums["proposal_bce"] + positive_loss + negative_loss
                proposal_count += 1
        clip = {
            name: predictions[name][index]
            for name in ("mask_logits", "boxes_cxcywh", "visibility_logits")
        }
        verified = annotations.get("track_ids_verified")
        verified_now = verified is not None and bool(verified[index])
        verified_tracks.append(verified_now)
        track_history = (
            verified_now
            and earlier is not None
            and earlier.verified_tracks
            and earlier.verified_tracks[index]
        )
        reserved = earlier.reservations[index] if track_history else None
        if reserved is not None and "entity_prior_ids" in predictions:
            previous_ids, previous_slots = reserved
            episode_ids = earlier.reservation_ids[index] if earlier.reservation_ids else None
            if episode_ids is not None:
                prior_ids = predictions["entity_prior_ids"][index, previous_slots]
                current_ids = predictions["entity_ids"][index, previous_slots]
                same = (episode_ids == prior_ids) & (episode_ids == current_ids)
                if "entity_lost" in predictions:
                    same &= ~predictions["entity_lost"][index, previous_slots]
                reserved = previous_ids[same], previous_slots[same]
        frame_local = annotations.get("frame_local_instances")
        slots, tracks = match_entities(
            clip,
            targets,
            weights,
            reserved=reserved,
            frame_local=frame_local is not None and bool(frame_local[index]),
        )
        matched_ids = targets.instance_ids[tracks]
        known_ids, known_slots = matched_ids, slots
        if reserved is not None:
            old_ids, old_slots = reserved
            additional = ~torch.isin(matched_ids, old_ids)
            known_ids = torch.cat((old_ids, matched_ids[additional]))
            known_slots = torch.cat((old_slots, slots[additional]))
        reservations.append((known_ids, known_slots))
        episode_ids = (
            predictions["entity_ids"][index, known_slots] if "entity_ids" in predictions else None
        )
        if verified_now and episode_ids is not None and "entity_frame_ids" in predictions:
            identities = predictions["entity_frame_ids"][index]
            belongs_to_end = identities[:, slots] == predictions["entity_ids"][index, slots]
            has_current_match = (belongs_to_end & targets.visible[:, tracks]).any(dim=0)
            expired_matches = torch.isin(known_ids, matched_ids[~has_current_match])
            episode_ids = episode_ids.masked_fill(expired_matches, -1)
        reservation_ids.append(episode_ids)
        if "identity_patch_features" in predictions:
            assignment, views = identity_observations(
                {
                    name: value[index]
                    for name, value in predictions.items()
                    if name in {"identity_patch_features", "entity_patch_logits"}
                },
                targets,
                slots,
                tracks,
            )
            identity_views.append(views)
            auxiliary = {"entity_assignment": assignment}
            if track_history:
                auxiliary["entity_identity"] = identity_consistency(
                    earlier.identity_views[index], views
                )
            for name, values in auxiliary.items():
                if values.numel():
                    future_sums[name] = future_sums.get(name, zero) + values.sum()
                    future_counts[name] = future_counts.get(name, 0) + values.numel()

        event = future_events[index] if future_events is not None else None
        if event is not None:
            forecast_ids, forecast_slots = known_ids, known_slots
            if event.target_instance_id is not None:
                # Only overlapping windows need an unfiltered copy for forecasting.
                forecast_targets = (
                    build_entity_targets(annotations, index, visibility.device)
                    if new_frames is not None
                    else targets
                )
                forecast_slots, forecast_tracks = match_entities(
                    clip,
                    forecast_targets,
                    weights,
                    reserved=reserved,
                    slot_valid=forecast_slots_valid[index]
                    if forecast_slots_valid is not None
                    else torch.ones_like(visibility, dtype=torch.bool),
                )
                forecast_ids = forecast_targets.instance_ids[forecast_tracks]
                if reserved is not None:
                    old_ids, old_slots = reserved
                    absent = ~torch.isin(old_ids, forecast_targets.instance_ids)
                    forecast_ids = torch.cat((forecast_ids, old_ids[absent]))
                    forecast_slots = torch.cat((forecast_slots, old_slots[absent]))
            future = _forecast_losses(
                event,
                event_logits[index],
                joint[index],
                onset[index],
                forecast_ids,
                forecast_slots,
            )
            if event.noun_index is not None:
                noun_log_probs = (
                    predictions["future_noun_logits"][index]
                    .float()
                    .log_softmax(dim=-1)[:, event.noun_index]
                )
                target_log_probs = (
                    predictions["future_target_logits"][index].float().log_softmax(dim=-1)
                )
                future["future_noun"] = -(noun_log_probs + target_log_probs).logsumexp(0)
                if event.verb_index is not None:
                    future["future_action"] = -(
                        joint[index, :, event.verb_index] + noun_log_probs
                    ).logsumexp(0)
            for name, value in future.items():
                future_sums[name] = future_sums.get(name, zero) + value
                future_counts[name] = future_counts.get(name, 0) + 1

        visible = targets.visible[:, tracks]
        positive = torch.zeros_like(visibility, dtype=torch.bool)
        frames, matches = torch.where(visible)
        positive[frames, slots[matches]] = True
        if "contact_logits" in predictions and "contacts" in annotations:
            frame_slots = [{} for _ in visibility]
            for frame, slot, instance in zip(
                frames.tolist(), slots[matches].tolist(), matched_ids[matches].tolist(), strict=True
            ):
                frame_slots[frame][instance] = slot
            contacts = list(
                contact_rows(annotations["contacts"][index], frame_slots, visibility.shape[1])
            )
            if contacts:
                time, actors, destinations = torch.tensor(contacts, device=visibility.device).T
                logits = predictions["contact_logits"][index, time, actors].float()
                future_sums["contact"] = future_sums.get("contact", zero) + F.cross_entropy(
                    logits, destinations, reduction="sum"
                )
                future_counts["contact"] = future_counts.get("contact", 0) + len(contacts)
        known = positive | targets.exhaustive[:, None]
        if targets.track_absent is not None:
            known[:, known_slots] |= targets.track_absent[:, known_ids]
        sums["visibility"] = sums["visibility"] + F.binary_cross_entropy_with_logits(
            visibility[known], positive[known].float(), reduction="sum"
        )
        visibility_count += visibility[known].numel()

        matched_count += frames.numel()
        if not frames.numel():
            continue
        valid = targets.pixel_valid[frames]
        mask_logits = clip["mask_logits"][frames, slots[matches]].float()
        masks = targets.masks[frames, tracks[matches]].float()
        bce = F.binary_cross_entropy_with_logits(mask_logits, masks, reduction="none")
        sums["mask_bce"] = (
            sums["mask_bce"]
            + (bce.masked_fill(~valid, 0).sum(dim=(-2, -1)) / valid.sum(dim=(-2, -1))).sum()
        )
        probabilities = mask_logits.sigmoid().masked_fill(~valid, 0)
        intersection = (probabilities * masks).sum(dim=(-2, -1))
        mass = (probabilities + masks).sum(dim=(-2, -1))
        sums["mask_dice"] = sums["mask_dice"] + (1 - (2 * intersection + 1) / (mass + 1)).sum()

        boxes = clip["boxes_cxcywh"][frames, slots[matches]].float()
        gt_boxes = targets.boxes_cxcywh[frames, tracks[matches]]
        sums["box_l1"] = sums["box_l1"] + F.l1_loss(boxes, gt_boxes, reduction="sum")
        sums["box_giou"] = sums["box_giou"] + generalized_box_iou_loss(
            box_convert(boxes, in_fmt="cxcywh", out_fmt="xyxy"),
            box_convert(gt_boxes, in_fmt="cxcywh", out_fmt="xyxy"),
            reduction="sum",
        )

    components = {
        name: value
        / max(
            1,
            visibility_count
            if name == "visibility"
            else proposal_count
            if name == "proposal_bce"
            else matched_count,
        )
        for name, value in sums.items()
    }
    future_counts["proposal_bce"] = proposal_count
    total = sum(getattr(weights, name) * value for name, value in components.items())
    for name, value in future_sums.items():
        components[name] = value / future_counts[name]
        if name.startswith("future_"):
            total = total + components[name] * getattr(
                future_config, name.removeprefix("future_") + "_weight"
            )
        elif name == "contact":
            total = total + weights.contact * components[name]
    return EntityLoss(
        total,
        components,
        matched_count,
        visibility_count,
        future_counts,
        reservations,
        identity_views,
        reservation_ids,
        verified_tracks,
    )
