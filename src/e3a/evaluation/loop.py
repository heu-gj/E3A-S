import json
from contextlib import nullcontext
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from ..config import EvaluationConfig
from ..data.anticipation import AnticipationTargets
from ..data.contact import contact_rows
from ..data.entity_targets import build_entity_targets
from ..models.episode import forward_window
from .anticipation import AnticipationMetrics, decode_forecasts, match_track_slots
from .metrics import EntityMetrics
from .predictions import prediction_records, prediction_writer


@dataclass(frozen=True)
class EvaluationResult:
    metrics: dict[str, int | float | None]
    predictions_path: Path | None


def _detected_masks(outputs, config):
    scores = outputs["visibility_logits"].float().sigmoid()
    detected = scores >= config.visibility_threshold
    if "entity_observed" in outputs:
        detected &= outputs["entity_observed"]
    masks = outputs["mask_logits"].float().sigmoid() >= config.mask_threshold
    return scores, detected, masks


def _carry_bindings(anchored, current, first, outputs, index):
    """Retain an unobserved binding only when a live predicted ID still owns it."""
    if "entity_ids" not in first or "entity_ids" not in outputs:
        return dict(current)
    old_ids = first["entity_ids"][index].tolist()
    ids = outputs["entity_ids"][index].tolist()
    slots_by_id = {entity_id: slot for slot, entity_id in enumerate(ids) if entity_id > 0}
    occupied = set(current.values())
    result = dict(current)
    lost = outputs.get("entity_lost")
    observed = outputs.get("entity_observed")
    for track, old_slot in anchored.items():
        slot = slots_by_id.get(old_ids[old_slot])
        if (
            track not in result
            and slot is not None
            and slot not in occupied
            and (lost is None or not lost[index, slot])
            and (observed is None or not observed[index, :, slot].any())
        ):
            result[track] = slot
    return result


def _window_bindings(window, outputs, config, device, previous, old_outputs):
    _, detected, masks = _detected_masks(outputs, config)
    masks &= detected[..., None, None]
    novel = outputs.get("new_observation_frames")
    verified = window["annotations"].get("track_ids_verified")
    bindings = []
    for index, prediction in enumerate(masks):
        if verified is None or not verified[index]:
            bindings.append((set(), {}))
            continue
        tracks = build_entity_targets(
            window["annotations"],
            index,
            device,
            frame_valid=novel[index] if novel is not None else None,
        )
        visible = set(tracks.instance_ids.tolist())
        mapping = match_track_slots(prediction, tracks, config.iou_threshold)
        seen = visible
        if previous is not None:
            earlier_seen, earlier_mapping = previous[index]
            seen = visible | earlier_seen
            mapping = _carry_bindings(
                {track: slot for track, slot in earlier_mapping.items() if track not in visible},
                mapping,
                old_outputs,
                outputs,
                index,
            )
        bindings.append((seen, mapping))
    return bindings


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    config: EvaluationConfig,
    device: torch.device,
    predictions_path: Path | None = None,
    *,
    anticipation_targets: AnticipationTargets | None = None,
    use_memory: bool | None = None,
) -> EvaluationResult:
    model.eval()
    stats = EntityMetrics()
    future_stats = AnticipationMetrics()
    windows = 0
    continuations = continuation_hits = 0
    paired_episodes = anchored_continuations = 0
    saturated = 0
    coarse_aligned = fine_aligned = measured_centers = 0
    alignment_attempts = 0
    contact_labels = contact_matched = contact_hits = 0
    cross_view_targets = cross_view_detected = cross_view_hits = cross_view_windows = 0
    writer = prediction_writer(predictions_path) if predictions_path else nullcontext()
    shared_context = getattr(getattr(loader, "dataset", None), "shared_context", False)
    mean_cutoff_lag = 0.0
    with writer as handle:
        for batch in islice(loader, config.max_batches):
            bindings = None
            episode_starts = None
            if isinstance(batch, (tuple, list)):
                *prefix, batch = batch
                earlier = prefix[-1]
                episode_starts = prefix[0]["frame_timestamps_sec"][:, 0].tolist()
                paired_episodes += len(episode_starts)
                memory = previous_cutoff = context = None
                first = None
                verified = batch["annotations"].get("track_ids_verified")
                for window in prefix:
                    old_outputs = first
                    first, memory = forward_window(
                        model,
                        window,
                        device,
                        memory=memory,
                        previous_cutoff=previous_cutoff,
                        forecast_context=context,
                        use_memory=use_memory,
                    )
                    previous_cutoff = window["cutoff_sec"]
                    context = first.get("forecast_context") if shared_context else None
                    if verified is not None and verified.any():
                        bindings = _window_bindings(
                            window, first, config, device, bindings, old_outputs
                        )
                outputs, _ = forward_window(
                    model,
                    batch,
                    device,
                    memory=memory,
                    previous_cutoff=earlier["cutoff_sec"],
                    forecast_context=context,
                    use_memory=use_memory,
                )
            else:
                outputs, _ = forward_window(model, batch, device, use_memory=use_memory)
            scores, detected, masks = _detected_masks(outputs, config)
            new_frames = outputs.get("new_observation_frames")
            if "entity_observed" in outputs:
                saturated += int((outputs["entity_ids"] > 0).all(dim=-1).sum().item())
            boxes = outputs["boxes_cxcywh"].float()
            if "entity_center_valid" in outputs:
                measured_centers += int((outputs["entity_center_valid"] & detected).sum())
            if "fine_alignment_valid" in outputs:
                alignment_attempts += int(
                    outputs.get(
                        "alignment_attempted", torch.zeros_like(outputs["fine_alignment_valid"])
                    ).sum()
                )
                coarse_aligned += int(outputs["coarse_alignment_valid"].sum())
                fine_aligned += int(outputs["fine_alignment_valid"].sum())
            forecasts = (
                decode_forecasts(
                    outputs,
                    model.action_labels,
                    getattr(anticipation_targets, "valid_indices", None),
                    tuple(getattr(anticipation_targets, "nouns", ())),
                )
                if anticipation_targets is not None
                else None
            )
            events = anticipation_targets(batch) if anticipation_targets is not None else None
            if "protocol_cutoff_sec" in batch:
                mean_cutoff_lag += (batch["protocol_cutoff_sec"] - batch["cutoff_sec"]).sum().item()
            for index in range(scores.shape[0]):
                windows += 1
                targets = build_entity_targets(
                    batch["annotations"],
                    index,
                    device,
                    frame_valid=new_frames[index] if new_frames is not None else None,
                )
                stats.update(
                    masks[index], boxes[index], detected[index], targets, config.iou_threshold
                )
                if "view_indices" in batch:
                    cross_view_windows += 1
                    view_indices = batch["view_indices"][index].to(device)
                    detections = masks[index] & detected[index, :, :, None, None]
                    views = [
                        replace(targets, visible=targets.visible & (view_indices == view)[:, None])
                        for view in range(2)
                    ]
                    mappings = [
                        match_track_slots(detections, view, config.iou_threshold) for view in views
                    ]
                    shared = set(
                        targets.instance_ids[
                            views[0].visible.any(0) & views[1].visible.any(0)
                        ].tolist()
                    )
                    cross_view_targets += len(shared)
                    both_detected = shared.intersection(*mappings)
                    cross_view_detected += len(both_detected)
                    cross_view_hits += sum(
                        mappings[0][track] == mappings[1][track] for track in both_detected
                    )
                if "contact_logits" in outputs and "contacts" in batch["annotations"]:
                    contacts = batch["annotations"]["contacts"][index]
                    frame_slots = [{} for _ in contacts]
                    for frame, pairs in enumerate(contacts):
                        if not pairs or not targets.available[frame]:
                            continue
                        contact_labels += len(pairs)
                        frame_targets = replace(
                            targets,
                            masks=targets.masks[frame : frame + 1],
                            visible=targets.visible[frame : frame + 1],
                            pixel_valid=targets.pixel_valid[frame : frame + 1],
                        )
                        detected_masks = masks[index, frame] & detected[index, frame, :, None, None]
                        frame_slots[frame] = match_track_slots(
                            detected_masks[None], frame_targets, config.iou_threshold
                        )
                    contact_predictions = outputs["contact_logits"][index].argmax(dim=-1)
                    for frame, actor, destination in contact_rows(
                        contacts, frame_slots, masks.shape[2]
                    ):
                        contact_matched += 1
                        contact_hits += int(contact_predictions[frame, actor] == destination)
                forecast = forecasts[index] if forecasts is not None else None
                track_slots = None
                known_tracks = None
                verified = batch["annotations"].get("track_ids_verified")
                if bindings is not None and verified is not None and verified[index]:
                    earlier_ids, anchored = bindings[index]
                    current = match_track_slots(
                        masks[index] & detected[index, :, :, None, None],
                        targets,
                        config.iou_threshold,
                    )
                    target_ids = set(targets.instance_ids.tolist())
                    known_tracks = target_ids.union(earlier_ids)
                    recurring = target_ids.intersection(earlier_ids)
                    continuations += len(recurring)
                    anchored_continuations += len(recurring.intersection(anchored))
                    common = recurring.intersection(anchored, current)
                    if "entity_ids" in outputs:
                        first_ids = first["entity_ids"][index].tolist()
                        current_ids = outputs["entity_ids"][index].tolist()
                        continued = {
                            track
                            for track in common
                            if first_ids[anchored[track]] > 0
                            and first_ids[anchored[track]] == current_ids[current[track]]
                        }
                    else:
                        continued = {track for track in common if anchored[track] == current[track]}
                    continuation_hits += len(continued)
                    track_slots = _carry_bindings(
                        {
                            track: slot
                            for track, slot in anchored.items()
                            if track not in target_ids
                        },
                        current,
                        first,
                        outputs,
                        index,
                    )
                if events is not None and events[index] is not None:
                    future_stats.update(
                        forecast,
                        events[index],
                        model.action_labels,
                        masks[index] & detected[index, :, :, None, None],
                        targets,
                        config.iou_threshold,
                        track_slots,
                        known_tracks,
                    )
                if handle is not None:
                    for record in prediction_records(
                        batch,
                        index,
                        masks[index],
                        boxes[index],
                        scores[index],
                        detected[index],
                        forecast,
                        outputs,
                        episode_starts[index] if episode_starts is not None else None,
                        anticipation_targets.sparse_epic
                        if anticipation_targets is not None
                        else False,
                    ):
                        handle.write(json.dumps(record, allow_nan=False) + "\n")

    metrics = {"windows": windows, **stats.compute()}
    if cross_view_windows:
        metrics.update(
            cross_view_windows=cross_view_windows,
            cross_view_targets=cross_view_targets,
            cross_view_detected=cross_view_detected,
            cross_view_identity_recall=cross_view_hits / cross_view_targets
            if cross_view_targets
            else None,
            cross_view_association_accuracy=cross_view_hits / cross_view_detected
            if cross_view_detected
            else None,
        )
    if getattr(getattr(model, "config", None), "predict_contact", False):
        metrics.update(
            contact_labels=contact_labels,
            contact_matched=contact_matched,
            contact_recall=contact_hits / contact_labels if contact_labels else None,
        )
    if anticipation_targets is not None:
        metrics.update(future_stats.compute())
        if anticipation_targets.sparse_epic:
            metrics["mean_sparse_cutoff_lag_sec"] = mean_cutoff_lag / windows if windows else None
    if paired_episodes:
        metrics.update(
            paired_episodes=paired_episodes,
            identity_continuation_count=continuations,
            identity_anchored_count=anchored_continuations,
            identity_anchor_coverage=anchored_continuations / continuations
            if continuations
            else None,
            identity_continuation_accuracy=continuation_hits / continuations
            if continuations
            else None,
        )
    if getattr(model, "memory_update", None) is not None and use_memory is not False:
        metrics["saturated_episodes"] = saturated
    geometry = getattr(model, "geometry_config", None)
    if geometry is not None and geometry.enabled:
        metrics["measured_entity_centers"] = measured_centers
        if geometry.align_windows and use_memory is not False:
            metrics.update(
                alignment_attempts=alignment_attempts,
                coarse_aligned_windows=coarse_aligned,
                fine_aligned_windows=fine_aligned,
                fine_alignment_rate=fine_aligned / alignment_attempts
                if alignment_attempts
                else None,
            )
    return EvaluationResult(metrics, predictions_path)
