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
from ..data.entity_targets import build_entity_targets
from ..data.windows import RankBatches
from ..distributed import merge_metrics
from ..models.episode import forecast_slot_valid, forward_window, remember_frame_ids
from .action_segmentation import ActionSegmentationEvaluator
from .anticipation import AnticipationMetrics, decode_forecasts
from .mask_scores import mask_scores
from .metrics import (
    ContactMetrics,
    CrossViewMetrics,
    EntityMetrics,
    HandMetrics,
    match_track_slots,
)
from .predictions import prediction_records, prediction_writer


@dataclass(frozen=True)
class EvaluationResult:
    metrics: dict[str, int | float | None]
    predictions_path: Path | None
    segmentation_predictions_path: Path | None = None
    segmentation_submission_path: Path | None = None


def _action_probes(model, out, targets):
    """Remove the scene candidate, or exchange post-relation objects across clips."""
    logits = out["future_target_logits"].float()
    probs = logits.softmax(-1)
    stats = torch.stack(
        (
            (logits.argmax(-1) == logits.size(-1) - 1).float(),
            probs[:, -1],
            -torch.special.xlogy(probs, probs).sum(-1),
        ),
        1,
    ).tolist()

    def decode(pred):
        return decode_forecasts(
            pred, model.action_labels, targets.valid_indices, tuple(targets.nouns)
        )

    keep = logits[:, :-1].isfinite().any(-1)
    object_logits = logits.clone()
    object_logits[keep, -1] = -torch.inf
    objects = decode({**out, "future_target_logits": object_logits})
    # An empty object set is a miss, never score the fallback scene.
    objects = [f if ok else None for ok, f in zip(keep.tolist(), objects, strict=True)]
    swapped = [None] * len(stats)
    if len(stats) > 1:
        hands = model.config.num_hand_queries

        def exchange(x):
            return torch.cat((x[:, :, :hands], x[:, :, hands:].roll(1, 0)), 2)

        swapped = decode(
            model.anticipation_head(
                exchange(out["entity_relation_features"]), exchange(out["visibility_logits"])
            )
        )
    return list(zip(objects, swapped, stats, strict=True))


def _detected_masks(outputs, config):
    scores, detected, _ = mask_scores(outputs, config)
    masks = outputs["mask_logits"].float().sigmoid() >= config.mask_threshold
    return scores, detected, masks


def _carry_bindings(anchored, current, first, outputs, index):
    """Retain an unobserved binding only when a live predicted ID still owns it."""
    if not anchored or "entity_ids" not in first or "entity_ids" not in outputs:
        return dict(current)
    old_ids = first["entity_ids"][index].tolist()
    ids = outputs["entity_ids"][index].tolist()
    slots_by_id = {entity_id: slot for slot, entity_id in enumerate(ids) if entity_id > 0}
    occupied = set(current.values())
    result = dict(current)
    lost = outputs.get("entity_lost")
    observed = outputs.get("entity_observed")
    lost_slots = lost[index].tolist() if lost is not None else None
    observed_slots = observed[index].any(dim=0).tolist() if observed is not None else None
    for track, old_slot in anchored.items():
        slot = slots_by_id.get(old_ids[old_slot])
        if (
            track not in result
            and slot is not None
            and slot not in occupied
            and (lost_slots is None or not lost_slots[slot])
            and (observed_slots is None or not observed_slots[slot])
        ):
            result[track] = slot
    return result


def _window_bindings(window, outputs, config, device, previous, old_outputs):
    _, detected, masks = _detected_masks(outputs, config)
    masks &= detected[..., None, None]
    novel = outputs.get("new_observation_frames")
    current_generation = forecast_slot_valid(window, outputs, [])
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
        mapping = match_track_slots(
            prediction,
            tracks,
            config.iou_threshold,
            slot_valid=current_generation[index] if current_generation is not None else None,
        )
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
    segment_actions: bool = False,
    progress=None,
) -> EvaluationResult:
    model.eval()
    stats = EntityMetrics()
    unfiltered = EntityMetrics()
    future_stats = AnticipationMetrics()
    contacts = ContactMetrics()
    hands = HandMetrics()
    cross_view = CrossViewMetrics()
    segmentation = None
    segmentation_path = submission_path = None
    if segment_actions:
        dataset = getattr(loader.dataset, "dataset", loader.dataset)
        segmentation = ActionSegmentationEvaluator(
            model.segmentation_labels, dataset.segmentation_sequences
        )
        if config.max_batches is not None and config.max_batches < len(loader):
            raise ValueError("Action segmentation evaluation requires complete recordings.")
        if predictions_path is not None:
            segmentation_path = predictions_path.with_name("action_segmentation_predictions.jsonl")
            if dataset.segmentation_official:
                submission_path = predictions_path.with_name("pred.npy")
    windows = 0
    continuations = continuation_hits = 0
    paired_episodes = anchored_continuations = 0
    saturated = 0
    coarse_aligned = fine_aligned = measured_centers = 0
    alignment_attempts = 0
    writer = prediction_writer(predictions_path) if predictions_path else nullcontext()
    shared_context = getattr(getattr(loader, "dataset", None), "shared_context", False)
    mean_cutoff_lag = 0.0
    with writer as handle:
        stream = islice(loader, config.max_batches)
        for batch in progress.track(stream) if progress else stream:
            if isinstance(batch, dict) and "_decode_errors" in batch:
                raise OSError(str(batch["_decode_errors"]))
            bindings = None
            episode_starts = None
            frame_history = []
            if isinstance(batch, (tuple, list)) and len(batch) == 1:
                batch = batch[0]
            if isinstance(batch, (tuple, list)):
                *prefix, batch = batch
                earlier = prefix[-1]
                episode_starts = prefix[0]["frame_timestamps_sec"][:, 0].tolist()
                paired_episodes += len(episode_starts)
                memory = previous_cutoff = context = None
                first = None
                verified = batch["annotations"].get("track_ids_verified")
                first_episode = (
                    batch["segmentation_window_index"] == len(prefix)
                    if segmentation is not None
                    else None
                )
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
                        segment_actions=segment_actions,
                    )
                    previous_cutoff = window["cutoff_sec"]
                    context = first.get("forecast_context") if shared_context else None
                    if segmentation is not None and first_episode.any():
                        segmentation.update(window, first, first_episode)
                    if anticipation_targets is not None:
                        remember_frame_ids(window, first, frame_history)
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
                    segment_actions=segment_actions,
                )
            else:
                outputs, _ = forward_window(
                    model,
                    batch,
                    device,
                    use_memory=use_memory,
                    segment_actions=segment_actions,
                )
            if segmentation is not None:
                segmentation.update(batch, outputs)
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
                        "alignment_attempted",
                        torch.zeros_like(outputs["fine_alignment_valid"]),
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
            verified = batch["annotations"].get("track_ids_verified")
            probes = None
            if (
                config.action_probes
                and anticipation_targets is not None
                and anticipation_targets.sparse_epic
                and getattr(anticipation_targets, "nouns", ())
                and not use_memory
                and not model.config.forecast_layers
            ):
                probes = _action_probes(model, outputs, anticipation_targets)
            events = anticipation_targets(batch) if anticipation_targets is not None else None
            current_generation = (
                forecast_slot_valid(batch, outputs, []) if bindings is not None else None
            )
            grounded = events is not None and any(
                event is not None and event.target_instance_id is not None for event in events
            )
            forecast_support = (
                forecast_slot_valid(batch, outputs, frame_history) if grounded else None
            )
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
                if "object_slots_only" in batch["annotations"] and "hand_visible" in outputs:
                    detected[index, :, : outputs["hand_visible"].shape[-1]] = False
                stats.update(
                    masks[index],
                    boxes[index],
                    detected[index],
                    targets,
                    config.iou_threshold,
                )
                if (
                    config.min_mask_score > 0
                    and "mask_quality_logits" in outputs
                    and targets.visible.numel()
                ):
                    raw = scores[index] >= config.visibility_threshold
                    if "entity_observed" in outputs:
                        raw &= outputs["entity_observed"][index]
                    if "object_slots_only" in batch["annotations"] and "hand_visible" in outputs:
                        raw[:, : outputs["hand_visible"].shape[-1]] = False
                    unfiltered.update(
                        masks[index], boxes[index], raw, targets, config.iou_threshold
                    )
                if "view_indices" in batch:
                    cross_view.update(
                        masks[index] & detected[index, :, :, None, None],
                        targets,
                        batch["view_indices"][index].to(device),
                        config.iou_threshold,
                    )
                if "hand_visible" in outputs and "hand_instance_ids" in batch["annotations"]:
                    hands.update(
                        masks[index],
                        detected[index],
                        targets,
                        batch["annotations"]["hand_instance_ids"][index],
                        config.iou_threshold,
                    )
                if "contact_logits" in outputs and "contacts" in batch["annotations"]:
                    contacts.update(
                        outputs["contact_logits"][index],
                        batch["annotations"]["contacts"][index],
                        masks[index],
                        detected[index],
                        targets,
                        config.iou_threshold,
                    )
                forecast = forecasts[index] if forecasts is not None else None
                track_slots = None
                known_tracks = None
                if bindings is not None and verified is not None and verified[index]:
                    earlier_ids, anchored = bindings[index]
                    current = match_track_slots(
                        masks[index] & detected[index, :, :, None, None],
                        targets,
                        config.iou_threshold,
                        slot_valid=(
                            current_generation[index] if current_generation is not None else None
                        ),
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
                    event = events[index]
                    if probes is not None:
                        future_stats.probe(event, forecast, *probes[index])
                    forecast_targets = targets
                    forecast_masks = masks[index]
                    local = batch["annotations"].get("frame_local_instances")
                    if (
                        event.target_instance_id is not None
                        and local is not None
                        and bool(local[index])
                    ):
                        # Resolve the target in its own annotated frame. Reusing the same
                        # slot on a different frame is legal for frame-local IDs.
                        columns = targets.instance_ids == event.target_instance_id
                        selected = targets.visible[:, columns].any(dim=1)
                        visible = targets.visible & selected[:, None]
                        forecast_masks = forecast_masks & detected[index, :, :, None, None]
                        hand_count = (
                            outputs["hand_visible"].shape[-1] if "hand_visible" in outputs else 0
                        )
                        if hand_count:
                            hand_ids = batch["annotations"]["hand_instance_ids"][index].to(device)
                            visible = visible & ~torch.isin(targets.instance_ids, hand_ids)
                        matched = match_track_slots(
                            forecast_masks[:, hand_count:],
                            replace(targets, visible=visible),
                            config.iou_threshold,
                        )
                        track_slots = {k: v + hand_count for k, v in matched.items()}
                    elif event.target_instance_id is not None and (
                        new_frames is not None or forecast_support is not None
                    ):
                        if new_frames is not None:
                            forecast_targets = build_entity_targets(
                                batch["annotations"], index, device
                            )
                        visible = scores[index] >= config.visibility_threshold
                        forecast_masks = forecast_masks & visible[..., None, None]
                        matched = match_track_slots(
                            forecast_masks,
                            forecast_targets,
                            config.iou_threshold,
                            slot_valid=(
                                forecast_support[index] if forecast_support is not None else None
                            ),
                        )
                        if known_tracks is not None:
                            final_tracks = set(forecast_targets.instance_ids.tolist())
                            known_tracks |= final_tracks
                            occupied = set(matched.values())
                            matched = {
                                track: slot
                                for track, slot in (track_slots or {}).items()
                                if track not in final_tracks and slot not in occupied
                            } | matched
                        track_slots = matched
                    elif event.target_instance_id is not None and track_slots is None:
                        forecast_masks = forecast_masks & detected[index, :, :, None, None]
                    future_stats.update(
                        forecast,
                        event,
                        model.action_labels,
                        forecast_masks,
                        forecast_targets,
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
        segmentation_metrics = (
            segmentation.finish(segmentation_path, submission_path)
            if segmentation is not None
            else {}
        )

    failures = progress.failed if progress else 0
    if isinstance(getattr(loader, "batch_sampler", None), RankBatches):
        reduced = merge_metrics(
            stats,
            unfiltered,
            future_stats,
            contacts,
            hands,
            cross_view,
            windows=windows,
            decode_failures=failures,
            mean_cutoff_lag=mean_cutoff_lag,
            continuations=continuations,
            continuation_hits=continuation_hits,
            paired_episodes=paired_episodes,
            anchored_continuations=anchored_continuations,
            saturated=saturated,
            coarse_aligned=coarse_aligned,
            fine_aligned=fine_aligned,
            measured_centers=measured_centers,
            alignment_attempts=alignment_attempts,
        )
        windows = reduced["windows"]
        failures = reduced["decode_failures"]
        mean_cutoff_lag = reduced["mean_cutoff_lag"]
        continuations = reduced["continuations"]
        continuation_hits = reduced["continuation_hits"]
        paired_episodes = reduced["paired_episodes"]
        anchored_continuations = reduced["anchored_continuations"]
        saturated = reduced["saturated"]
        coarse_aligned = reduced["coarse_aligned"]
        fine_aligned = reduced["fine_aligned"]
        measured_centers = reduced["measured_centers"]
        alignment_attempts = reduced["alignment_attempts"]

    metrics = {"windows": windows, **stats.compute(), **segmentation_metrics}
    if unfiltered.visible_targets:
        metrics.update({f"before_quality_{k}": v for k, v in unfiltered.compute().items()})
    if failures:
        if not windows:
            raise OSError("No decodable validation windows")
        metrics["excluded_decode_windows"] = failures
        print(
            f"WARNING: partial evaluation, {failures} unreadable windows excluded",
            flush=True,
        )
    metrics.update(cross_view.compute())
    if getattr(getattr(model, "config", None), "num_hand_queries", 0):
        metrics.update(hands.compute())
    if getattr(getattr(model, "config", None), "predict_contact", False):
        metrics.update(contacts.compute())
    if anticipation_targets is not None:
        metrics.update(future_stats.compute())
        if anticipation_targets.sparse_epic:
            dataset = getattr(loader, "dataset", None)
            lag = mean_cutoff_lag / windows if windows else None
            metrics["mean_epic_cutoff_lag_sec"] = lag
            if not getattr(dataset, "dense_rgb", False):
                metrics["mean_sparse_cutoff_lag_sec"] = lag
            # Coverage describes the whole split, including when max_batches limits scoring.
            for name, count in getattr(dataset, "coverage", {}).items():
                metrics[f"epic_dataset_{name}"] = count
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
    return EvaluationResult(metrics, predictions_path, segmentation_path, submission_path)
