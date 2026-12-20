import torch
from torch import Tensor


def forward_window(
    model,
    window,
    device,
    *,
    memory=None,
    previous_cutoff=None,
    forecast_context=None,
    use_memory=None,
    segment_actions: bool | None = None,
):
    """Apply a window and exclude previously scored frames in a paired episode."""
    options = {}
    if getattr(getattr(model, "config", None), "detail_ownership", False):
        options["object_slots_only"] = window.get("annotations", {}).get("object_slots_only")
    if memory is not None:
        options["memory"] = memory
    if forecast_context is not None:
        options["forecast_context"] = forecast_context
    if use_memory is not None and getattr(model, "memory_update", None) is not None:
        options["use_memory"] = use_memory
    if segment_actions is not None and getattr(model, "segmentation_head", None) is not None:
        options["segment_actions"] = segment_actions
    if "view_indices" in window:
        options["view_indices"] = window["view_indices"]
    if "protocol_cutoff_sec" in window and (
        getattr(model, "forecast_history", None) is not None
        or getattr(getattr(model, "config", None), "forecast_last_query", False)
    ):
        options["protocol_cutoff_sec"] = window["protocol_cutoff_sec"]
    outputs, memory = model(
        window["rgb"].to(device, non_blocking=True), window["frame_timestamps_sec"], **options
    )
    if previous_cutoff is not None and "new_observation_frames" not in outputs:
        outputs["new_observation_frames"] = (
            window["frame_timestamps_sec"] > previous_cutoff[:, None]
        ).to(device)
    return outputs, memory


def forecast_slot_valid(
    window: dict,
    outputs: dict[str, Tensor],
    history: list[tuple[Tensor, Tensor]],
    *,
    training: bool = False,
) -> Tensor | None:
    """Resolve overlap by source frame and keep the slot's current ID generation."""
    if "entity_frame_ids" not in outputs:
        return None
    ids = outputs["entity_frame_ids"]
    frames = window["frame_indices"].to(ids.device)
    known = outputs["new_observation_frames"]
    for earlier_frames, earlier_ids in reversed(history):
        same_frame = frames[:, :, None] == earlier_frames[:, None, :]
        found = same_frame.any(dim=-1)
        positions = same_frame.long().argmax(dim=-1)
        previous = earlier_ids.gather(1, positions[..., None].expand_as(ids))
        ids = torch.where((found & ~known)[..., None], previous, ids)
        known = known | found
    final = outputs["entity_ids"][:, None]
    same_id = known[..., None] & (ids == final)
    return same_id if training else same_id & (final > 0)


def remember_frame_ids(
    window: dict, outputs: dict[str, Tensor], history: list[tuple[Tensor, Tensor]]
) -> None:
    if "entity_frame_ids" in outputs:
        ids = outputs["entity_frame_ids"]
        frames = window["frame_indices"].to(ids.device)
        frames = frames.masked_fill(~outputs["new_observation_frames"], -1)
        history.append((frames, ids))
