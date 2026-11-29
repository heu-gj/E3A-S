from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from ..artifacts import atomic_output
from .anticipation import Forecast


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
    ids = outputs.get("entity_ids")
    new_frames = outputs.get("new_observation_frames")
    for frame, slots in enumerate(detected.cpu()):
        if new_frames is not None and not new_frames[index, frame]:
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
        record = {
            "sequence_id": batch["sequence_id"][index],
            "frame_index": batch["frame_indices"][index, frame].item(),
            "timestamp_sec": batch["frame_timestamps_sec"][index, frame].item(),
            "window_cutoff_sec": batch["cutoff_sec"][index].item(),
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
                    ids[index, slot].item() if slot is not None else None
                )
        if ids is not None:
            record["episode_start_sec"] = episode_start_sec
            for entity in entities:
                entity["entity_id"] = ids[index, entity["slot"]].item()
        if "contact_logits" in outputs:
            destinations = outputs["contact_logits"][index, frame, keep].argmax(dim=-1).tolist()
            for entity, destination in zip(entities, destinations, strict=True):
                entity["contact"] = (
                    {"target_slot": destination}
                    if destination < len(slots)
                    else {"state": ("no_contact", "unlocalized")[destination - len(slots)]}
                )
        if "entity_center_valid" in outputs:
            for entity in entities:
                slot = entity["slot"]
                if outputs["entity_center_valid"][index, frame, slot]:
                    entity["center_3d_window"] = outputs["entity_centers_3d"][
                        index, frame, slot
                    ].tolist()
                    if "entity_centers_3d_reference" in outputs:
                        entity["center_3d_reference"] = outputs["entity_centers_3d_reference"][
                            index, frame, slot
                        ].tolist()
            if "geometry_reference_start_sec" in outputs:
                record["geometry_reference_start_sec"] = outputs["geometry_reference_start_sec"][
                    index
                ].item()
            if frame == len(detected) - 1 and "fine_alignment_valid" in outputs:
                record["geometry_alignment"] = {
                    "coarse_valid": outputs["coarse_alignment_valid"][index].item(),
                    "fine_valid": outputs["fine_alignment_valid"][index].item(),
                    "displacements": [
                        {
                            "slot": slot,
                            "entity_id": ids[index, slot].item(),
                            "displacement_3d_previous_window": outputs["entity_displacement_3d"][
                                index, slot
                            ].tolist(),
                            "velocity_3d_previous_window": outputs["entity_velocity_3d"][
                                index, slot
                            ].tolist(),
                        }
                        for slot in torch.where(outputs["entity_displacement_valid"][index])[
                            0
                        ].tolist()
                    ],
                }
        yield record


@contextmanager
def prediction_writer(path: Path):
    with atomic_output(path) as pending, pending.open("w", encoding="utf-8") as handle:
        yield handle
