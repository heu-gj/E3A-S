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
from ..semantics import semantic_consistency
from .identity import identity_consistency, identity_observations
from .matching import match_entities


def coarse_mask_loss(logits: Tensor, masks: Tensor, valid: Tensor) -> Tensor:
    """Per-match BCE + Dice on fractional foreground occupancy, excluding void pixels."""
    size = logits.shape[-2:]

    def pool(x):
        return F.adaptive_avg_pool2d(x.float().unsqueeze(1), size).squeeze(1)

    support = pool(valid)
    foreground = pool(masks * valid)
    target = foreground / support.clamp_min(1e-8)
    bce = F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none")
    axes = (-2, -1)
    bce = (bce * support).sum(axes) / support.sum(axes).clamp_min(1e-8)
    prob = logits.float().sigmoid()
    overlap = (prob * foreground).sum(axes)
    mass = (prob * support + foreground).sum(axes)
    return bce + 1 - (2 * overlap + 1) / (mass + 1)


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


def boundary_loss(bce: Tensor, masks: Tensor, valid: Tensor) -> Tensor:
    """Per-instance BCE on a two-pixel band, excluding void and padding transitions."""
    positive = (masks > 0) & valid
    negative = ~positive & valid
    near_fg = F.max_pool2d(positive.float(), 5, 1, 2) > 0
    near_bg = F.max_pool2d(negative.float(), 5, 1, 2) > 0

    # Balance the two sides even when the foreground is a very thin structure.
    def mean_on(region):
        return bce.masked_fill(~region, 0).sum((-2, -1)) / region.sum((-2, -1)).clamp_min(1)

    return 0.5 * (mean_on(positive & near_bg) + mean_on(negative & near_fg))


def compute_entity_loss(
    predictions: dict[str, Tensor],
    annotations: dict,
    weights: EntityLossConfig,
    *,
    matching=None,
    future_events: Sequence[FutureEvent | None] | None = None,
    future_config: AnticipationConfig | None = None,
    earlier: EntityLoss | None = None,
    verb_indices: tuple[int, ...] | None = None,
    forecast_slots_valid: Tensor | None = None,
) -> EntityLoss:
    costs = matching if matching is not None else weights
    visibility_logits = predictions["visibility_logits"].float()
    zero = visibility_logits.sum() * 0
    sums = {
        field.name: zero
        for field in fields(weights)
        if field.name
        not in {
            "contact",
            "entity_category",
            "duplicate",
            "entity_no_object",
            "redundant_mask",
            "mask_quality",
            "object_noun",
        }
    }
    matched_count = visibility_count = 0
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
        num_hands = predictions["hand_visible"].shape[-1] if "hand_visible" in predictions else 0
        hand_ids = None
        if num_hands and "hand_instance_ids" in annotations:
            hand_ids = annotations["hand_instance_ids"][index].to(visibility.device)
        slots, tracks = match_entities(
            clip,
            targets,
            costs,
            reserved=reserved,
            num_hands=num_hands,
            hand_ids=hand_ids,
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
            local = frame_local is not None and bool(frame_local[index])
            if event.target_instance_id is not None and not local:
                # Only overlapping windows need an unfiltered copy for forecasting.
                forecast_targets = (
                    build_entity_targets(annotations, index, visibility.device)
                    if new_frames is not None
                    else targets
                )
                forecast_slots, forecast_tracks = match_entities(
                    clip,
                    forecast_targets,
                    costs,
                    reserved=reserved,
                    num_hands=num_hands,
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
            if local and event.target_instance_id is not None:
                if "future_target" not in future and not event.weak_target:
                    raise ValueError(
                        "Verified target unmatched. Check object query capacity and target mask."
                    )
                if event.weak_target and "future_target" in future:
                    future["future_weak_target"] = future.pop("future_target")
            if (
                future_config.semantic_weight
                and local
                and "future_target" in future
                and not event.weak_target
                and event.noun_index is not None
                and "semantic_map" in annotations
            ):
                # Use only the verified historical instance, never a predicted or scene slot.
                pick = matched_ids == event.target_instance_id
                if int(pick.sum()) == 1:
                    slot = int(slots[pick].item())
                    track = int(tracks[pick].item())
                    ts = targets.visible[:, track].nonzero().flatten()
                    if slot >= num_hands and len(ts) == 1:
                        t = int(ts.item())
                        semantic = annotations["semantic_map"][index, t].to(visibility.device)
                        cid = int(semantic[targets.masks[t, track]][0].item())
                        mapping = future_config.semantic_noun_indices
                        if 0 <= cid < len(mapping) and mapping[cid] == event.noun_index:
                            value = semantic_consistency(
                                predictions["entity_class_logits"][index, t, slot],
                                predictions["future_noun_logits"][index, slot],
                                mapping,
                                event.noun_index,
                            )
                            if value is not None:
                                future["future_semantic"] = value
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
                if (
                    local
                    and "future_target" in future
                    and not event.weak_target
                    and future_config.target_weight
                ):
                    # A verified instance must explain the noun and action itself.
                    # The target likelihood is already counted in future_target.
                    pick = forecast_slots[forecast_ids == event.target_instance_id]
                    if pick.numel() != 1 or int(pick.item()) < num_hands:
                        raise ValueError("Expected a single verified historical object slot")
                    future["future_noun"] = -noun_log_probs[pick].squeeze()
                    if event.verb_index is not None:
                        future["future_action"] = future["future_verb"] + future["future_noun"]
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
        if "exhaustive_objects" in annotations:
            complete = annotations["exhaustive_objects"][index].to(visibility.device)
            known[:, num_hands:] |= (targets.available & complete)[:, None]
        # Unlabeled content can be real. Only EntitySeg treats empty slots as negatives.
        object_only = annotations.get("object_slots_only")
        dense_objects = object_only is not None and bool(object_only[index])
        sparse_objects = (
            hand_ids is not None and frame_local is not None and bool(frame_local[index])
        )
        # With conservative suppression enabled, extend supervision to VISOR
        # only for fragments contained in known, matched object regions.
        if (weights.entity_no_object and dense_objects) or (
            weights.redundant_mask and (dense_objects or sparse_objects)
        ):
            for t in targets.visible.any(dim=1).nonzero(as_tuple=True)[0].tolist():
                free = (~known[t, num_hands:]).nonzero(as_tuple=True)[0] + num_hands
                if not free.numel():
                    continue
                with torch.no_grad():
                    pred = clip["mask_logits"][t, free] > 0
                    support = targets.masks[t].any(0)
                    if weights.redundant_mask:
                        selected = matches[frames == t]
                        selected = selected[slots[selected] >= num_hands]
                        support = targets.masks[t, tracks[selected]].any(0)
                    area = pred.sum((-2, -1))
                    safe = (pred & support).sum((-2, -1)) * 5 >= area * 4
                    if not dense_objects:
                        safe &= area > 0
                if weights.redundant_mask and safe.any():
                    # Direct gradient only on confidently redundant foreground,
                    # never on unknown pixels, padding, or the matched query.
                    conflict = pred[safe] & support
                    selected_logits = clip["mask_logits"][t, free[safe]].float()
                    key = "redundant_mask"
                    valid_count = int(conflict.any(dim=(-2, -1)).sum())
                    if valid_count:
                        per_slot = F.softplus(selected_logits).masked_fill(~conflict, 0).sum(
                            (-2, -1)
                        ) / conflict.sum((-2, -1)).clamp_min(1)
                        future_sums[key] = future_sums.get(key, zero) + per_slot.sum()
                        future_counts[key] = future_counts.get(key, 0) + valid_count
                if weights.entity_no_object and safe.any():
                    key = "entity_no_object"
                    future_sums[key] = (
                        future_sums.get(key, zero) + F.softplus(visibility[t, free[safe]]).sum()
                    )
                    future_counts[key] = future_counts.get(key, 0) + int(safe.sum())
        if weights.duplicate and frame_local is not None and bool(frame_local[index]):
            for t in targets.available.nonzero(as_tuple=True)[0].tolist():
                # Only penalize unmatched queries explaining an already matched object.
                unmatched = (~known[t, num_hands:]).nonzero(as_tuple=True)[0] + num_hands
                matched = matches[frames == t]
                matched = matched[slots[matched] >= num_hands]
                if not unmatched.numel() or not matched.numel():
                    continue
                with torch.no_grad():
                    pred = (clip["mask_logits"][t, unmatched] > 0) & targets.pixel_valid[t]
                    pred = pred.flatten(1).float()
                    gt = targets.masks[t, tracks[matched]].flatten(1).float()
                    intersection = pred @ gt.T
                    union = pred.sum(1, keepdim=True) + gt.sum(1) - intersection
                    duplicate = (intersection / union.clamp_min(1)).amax(1) >= 0.8
                if duplicate.any():
                    penalty = F.softplus(visibility[t, unmatched[duplicate]].float()).sum()
                    future_sums["duplicate"] = future_sums.get("duplicate", zero) + penalty
                    future_counts["duplicate"] = future_counts.get("duplicate", 0) + int(
                        duplicate.sum()
                    )
        if hand_ids is not None:
            # Unknown sides and missing annotations are never negative supervision.
            known[:, :num_hands] |= targets.available[:, None] & (hand_ids == 0)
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
        if "entity_class_logits" in predictions and "semantic_map" in annotations:
            logits = predictions["entity_class_logits"][index, frames, slots[matches]].float()
            # VISOR assigns one category per frame-local polygon instance.
            pixels = masks.flatten(1).argmax(dim=-1, keepdim=True)
            semantic = annotations["semantic_map"][index].to(visibility.device)
            classes = semantic[frames].flatten(1).gather(1, pixels).squeeze(1).long()
            labeled = (slots[matches] >= num_hands) & (classes >= 0)
            if labeled.any():
                if (classes[labeled] >= logits.shape[-1]).any():
                    raise ValueError("Set entity_num_classes above the highest object class_id.")
                loss = F.cross_entropy(logits[labeled], classes[labeled], reduction="sum")
                key = "entity_category"
                future_sums[key] = future_sums.get(key, zero) + loss
                future_counts[key] = future_counts.get(key, 0) + int(labeled.sum())
                if weights.object_noun and future_config and future_config.semantic_noun_indices:
                    mapping = classes.new_tensor(future_config.semantic_noun_indices)
                    labels = mapping[classes[labeled]]
                    if future_config.instance_nouns and "instance_names" in annotations:
                        names = annotations["instance_names"][index]
                        ids = matched_ids[matches[labeled]].tolist()
                        labels = labels.new_tensor(
                            [future_config.instance_nouns.get(names.get(i, ""), -1) for i in ids]
                        )
                    keep = labels >= 0
                    if keep.any():
                        scores = predictions["object_noun_logits"][index, frames, slots[matches]][
                            labeled
                        ]
                        key = "object_noun"
                        future_sums[key] = future_sums.get(key, zero) + F.cross_entropy(
                            scores[keep].float(), labels[keep], reduction="sum"
                        )
                        future_counts[key] = future_counts.get(key, 0) + int(keep.sum())
        if weights.aux_mask:
            layers = predictions["aux_mask_logits"][index, frames, :, slots[matches]]
            sums["aux_mask"] = (
                sums["aux_mask"]
                + torch.stack(
                    [coarse_mask_loss(layer, masks, valid).sum() for layer in layers.unbind(1)]
                ).mean()
            )
        if weights.ownership:
            # Each labeled pixel votes for exactly one matched query. Ignore void,
            # padding and background. No scene-wide negatives on sparse VISOR.
            for frame in frames.unique():
                here = frames == frame
                owners = slots[matches[here]]
                truth = masks[here].bool() & valid[here]
                owned = truth.sum(0) == 1
                ids = truth.long().argmax(0)[owned]
                logits = clip["mask_logits"][frame, :, owned].float()
                # EntitySeg person regions can include hands with no side label.
                start = num_hands if dense_objects else 0
                scores = logits[start:].T
                if "ownership_bias" in predictions:
                    from ..models.v3 import ownership_scores

                    bias = predictions["ownership_bias"][index, frame, start:]
                    scores = ownership_scores(scores, bias[None])
                loss = F.cross_entropy(scores, owners[ids] - start, reduction="none")
                counts = (truth & owned).sum((-2, -1)).clamp_min(1)
                sums["ownership"] = sums["ownership"] + (loss / counts[ids]).sum()
        if weights.coarse_mask:
            # Share final Hungarian assignments and the original valid-pixel mask.
            logits = predictions["coarse_mask_logits"][index, frames, slots[matches]]
            sums["coarse_mask"] = sums["coarse_mask"] + coarse_mask_loss(logits, masks, valid).sum()
        if weights.mask_quality:
            score = (
                predictions["mask_quality_logits"][index, frames, slots[matches]].float().sigmoid()
            )
            with torch.no_grad():
                binary = (mask_logits >= 0) & valid
                truth = masks.bool() & valid
                iou = (binary & truth).sum((-2, -1)) / (binary | truth).sum((-2, -1)).clamp_min(1)
            key = "mask_quality"
            future_sums[key] = future_sums.get(key, zero) + F.smooth_l1_loss(
                score, iou, beta=0.2, reduction="sum"
            )
            future_counts[key] = future_counts.get(key, 0) + len(score)
        bce = F.binary_cross_entropy_with_logits(mask_logits, masks, reduction="none")
        if weights.mask_boundary:
            sums["mask_boundary"] = sums["mask_boundary"] + boundary_loss(bce, masks, valid).sum()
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
        name: value / max(1, visibility_count if name == "visibility" else matched_count)
        for name, value in sums.items()
    }
    total = sum(getattr(weights, name) * value for name, value in components.items())
    for name, value in future_sums.items():
        components[name] = value / future_counts[name]
        if name.startswith("future_"):
            total = total + components[name] * getattr(
                future_config, name.removeprefix("future_") + "_weight"
            )
        elif name in {
            "contact",
            "entity_category",
            "duplicate",
            "entity_no_object",
            "redundant_mask",
            "mask_quality",
            "object_noun",
        }:
            total = total + getattr(weights, name) * components[name]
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
