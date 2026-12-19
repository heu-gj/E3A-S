from collections.abc import Sequence
from typing import Any

from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import default_collate


def collate_windows(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Stack tensors and retain variable-length action annotations per sample."""
    errors = [item["_decode_error"] for item in samples if "_decode_error" in item]
    if errors:
        valid = collate_windows([item for item in samples if "_decode_error" not in item])
        return {**valid, "_decode_errors": errors}
    if not samples:
        return {}  # Empty distributed tail, no repeated observations.
    batch = default_collate(
        [
            {key: value for key, value in sample.items() if key != "annotations"}
            for sample in samples
        ]
    )
    annotations = [sample["annotations"] for sample in samples]
    ragged = {"action_segments", "track_absent", "contacts", "instance_names"}
    batch["annotations"] = default_collate(
        [{key: value for key, value in item.items() if key not in ragged} for item in annotations]
    )
    batch["annotations"]["action_segments"] = [item["action_segments"] for item in annotations]
    if "instance_names" in annotations[0]:
        batch["annotations"]["instance_names"] = [item["instance_names"] for item in annotations]
    if "contacts" in annotations[0]:
        batch["annotations"]["contacts"] = [item["contacts"] for item in annotations]
    if "track_absent" in annotations[0]:
        batch["annotations"]["track_absent"] = pad_sequence(
            [item["track_absent"].T for item in annotations], batch_first=True
        ).transpose(1, 2)
    return batch


def collate_window_pairs(samples: Sequence[tuple[dict, ...]]) -> tuple[dict, ...]:
    return tuple(collate_windows(windows) for windows in zip(*samples, strict=True))


collate_hoi4d = collate_windows
