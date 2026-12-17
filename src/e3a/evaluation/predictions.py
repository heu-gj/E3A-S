from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from ..artifacts import atomic_output
from .anticipation import Forecast

_ENTITY_METADATA = (
    "entity_ids",
    "entity_frame_ids",
    "new_observation_frames",
    "entity_center_valid",
    "entity_centers_3d",
    "entity_centers_3d_reference",
    "geometry_reference_start_sec",
    "coarse_alignment_valid",
    "fine_alignment_valid",
    "entity_displacement_valid",
    "entity_displacement_3d",
    "entity_velocity_3d",
)


def _encode_mask(mask: Tensor) -> dict:
    pixels = mask.numpy().ravel(order="F")
    changes = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    counts = np.diff(np.r_[0, changes, pixels.size]).tolist()
    if pixels[0]:
        counts.insert(0, 0)
    return {"size": list(mask.shape), "counts": counts}


def prediction_records(
    batch: dict,
    index: int,
    masks: Tensor,
    boxes: Tensor,
    scores: Tensor,
    detected: Tensor,
    forecast: Forecast | None,
    outputs: dict[str, Tensor],
    episode_start_sec: float | None,
    sparse_epic: bool = False,
):
    metadata = {name: outputs[name][index].cpu() for name in _ENTITY_METADATA if name in outputs}
    ids = metadata.get("entity_ids")
    frame_ids = metadata.get("entity_frame_ids")
    new_frames = metadata.get("new_observation_frames")
    contacts = outputs.get("contact_logits")
    destinations = contacts[index].argmax(dim=-1).cpu() if contacts is not None else None
    detected, boxes, scores = detected.cpu(), boxes.cpu(), scores.cpu()
    hand_count = outputs["hand_visible"].shape[-1] if "hand_visible" in outputs else 0
    classes = outputs.get("entity_class_logits")
    if classes is not None:
        classes = classes[index].argmax(dim=-1).cpu()
    window_cutoff = batch["cutoff_sec"][index].item()
    for frame, slots in enumerate(detected):
        if new_frames is not None and not new_frames[frame]:
            continue
        keep = torch.where(slots)[0]
        frame_masks = masks[frame, keep].cpu()
        entities = [
            {"slot": slot, "visibility": score, "box_cxcywh": box, "mask": _encode_mask(mask)}
            for slot, score, box, mask in zip(
                keep.tolist(),
                scores[frame, keep].tolist(),
                boxes[frame, keep].tolist(),
                frame_masks,
                strict=True,
            )
        ]
        for entity in entities:
            slot = entity["slot"]
            if hand_count:
                entity["role"] = (
                    ("left_hand", "right_hand")[slot] if slot < hand_count else "object"
                )
            if classes is not None and slot >= hand_count:
                entity["class_id"] = classes[frame, slot].item()
        record = {
            "sequence_id": batch["sequence_id"][index],
            "frame_index": batch["frame_indices"][index, frame].item(),
            "timestamp_sec": batch["frame_timestamps_sec"][index, frame].item(),
            "window_cutoff_sec": window_cutoff,
            "entities": entities,
        }
        if "sample_id" in batch:
            record["sample_id"] = batch["sample_id"][index]
            record["protocol_cutoff_sec"] = batch["protocol_cutoff_sec"][index].item()
        if "view_indices" in batch:
            record["view_index"] = batch["view_indices"][index, frame].item()
        if forecast is not None and frame == len(detected) - 1:
            if sparse_epic:
                prefix = "epic_visor/"
                record["forecast"] = {
                    "verb": forecast.verb.removeprefix(prefix),
                    "top_verbs": tuple(label.removeprefix(prefix) for label in forecast.top_verbs),
                }
                if hand_count:
                    record["forecast"]["target_slot"] = forecast.target_slot
                    record["forecast"]["ranked_targets"] = forecast.ranked_targets
                    record["forecast"]["grounded_verb"] = forecast.grounded_verb.removeprefix(
                        prefix
                    )
                if forecast.top_nouns:
                    record["forecast"].update(
                        top_nouns=forecast.top_nouns,
                        top_actions=tuple(
                            (verb.removeprefix(prefix), noun) for verb, noun in forecast.top_actions
                        ),
                    )
            else:
                record["forecast"] = asdict(forecast)
            if ids is not None and not sparse_epic:
                slot = forecast.target_slot
                record["forecast"]["target_entity_id"] = (
                    ids[slot].item() if slot is not None else None
                )
        if ids is not None:
            record["episode_start_sec"] = episode_start_sec
            observed_ids = frame_ids[frame] if frame_ids is not None else ids
            for entity in entities:
                entity["entity_id"] = observed_ids[entity["slot"]].item()
        if destinations is not None:
            for entity, destination in zip(
                entities, destinations[frame, keep].tolist(), strict=True
            ):
                if hand_count and entity["slot"] >= hand_count:
                    continue
                entity["contact"] = (
                    {"target_slot": destination}
                    if destination < len(slots)
                    else {"state": ("no_contact", "unlocalized")[destination - len(slots)]}
                )
        if "entity_center_valid" in metadata:
            for entity in entities:
                slot = entity["slot"]
                if metadata["entity_center_valid"][frame, slot]:
                    entity["center_3d_window"] = metadata["entity_centers_3d"][frame, slot].tolist()
                    if "entity_centers_3d_reference" in metadata:
                        entity["center_3d_reference"] = metadata["entity_centers_3d_reference"][
                            frame, slot
                        ].tolist()
            if "geometry_reference_start_sec" in metadata:
                record["geometry_reference_start_sec"] = metadata[
                    "geometry_reference_start_sec"
                ].item()
            if frame == len(detected) - 1 and "fine_alignment_valid" in metadata:
                record["geometry_alignment"] = {
                    "coarse_valid": metadata["coarse_alignment_valid"].item(),
                    "fine_valid": metadata["fine_alignment_valid"].item(),
                    "displacements": [
                        {
                            "slot": slot,
                            "entity_id": ids[slot].item(),
                            "displacement_3d_previous_window": metadata["entity_displacement_3d"][
                                slot
                            ].tolist(),
                            "velocity_3d_previous_window": metadata["entity_velocity_3d"][
                                slot
                            ].tolist(),
                        }
                        for slot in metadata["entity_displacement_valid"]
                        .nonzero(as_tuple=True)[0]
                        .tolist()
                    ],
                }
        yield record


@contextmanager
def prediction_writer(path: Path):
    with atomic_output(path) as pending, pending.open("w", encoding="utf-8") as handle:
        yield handle
