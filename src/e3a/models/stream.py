from collections import deque
from dataclasses import dataclass

import torch
from torch import Tensor

from .e3a import E3A


@dataclass(frozen=True)
class StreamPrediction:
    timestamp_sec: Tensor
    frame: dict[str, Tensor]
    forecast: dict[str, Tensor]
    entity_ids: Tensor | None


class E3AStream:
    """Advance the observation cutoff once per RGB frame and retain episode memory."""

    _frame_keys = (
        "camera_from_world",
        "intrinsics",
        "depth",
        "depth_conf",
        "mask_logits",
        "boxes_cxcywh",
        "visibility_logits",
        "hand_visible",
        "entity_class_logits",
        "entity_observed",
        "entity_centers_3d",
        "entity_center_valid",
        "entity_centers_3d_reference",
        "contact_logits",
        "action_segmentation_logits",
    )

    def __init__(self, model: E3A, window_size: int) -> None:
        if window_size < 1:
            raise ValueError("window_size must be positive.")
        self.model = model
        self.window_size = window_size
        self.reset()

    def reset(self) -> None:
        self.rgb = deque(maxlen=self.window_size)
        self.timestamps = deque(maxlen=self.window_size)
        self.memory = None

    @torch.inference_mode()
    def step(self, rgb: Tensor, timestamp_sec: Tensor | float) -> StreamPrediction:
        if self.model.training:
            raise ValueError("Set E3A to evaluation mode before streaming.")
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError("A stream frame must have shape [B,3,H,W].")
        if self.rgb and (rgb.shape != self.rgb[-1].shape or rgb.device != self.rgb[-1].device):
            raise ValueError("Reset the stream before changing batch shape or device.")
        timestamp = torch.as_tensor(timestamp_sec, device=rgb.device, dtype=torch.float64)
        if timestamp.ndim == 0:
            timestamp = timestamp.expand(rgb.shape[0])
        if timestamp.shape != (rgb.shape[0],) or not timestamp.isfinite().all():
            raise ValueError("Provide one finite timestamp per stream item.")
        if self.timestamps and not (timestamp > self.timestamps[-1]).all():
            raise ValueError("Stream timestamps must increase.")

        rgb = rgb.detach().clone()
        timestamp = timestamp.clone()
        frames = (*self.rgb, rgb)[-self.window_size :]
        times = (*self.timestamps, timestamp)[-self.window_size :]
        outputs, memory = self.model(
            torch.stack(frames, dim=1), torch.stack(times, dim=1), self.memory
        )
        self.rgb.append(rgb)
        self.timestamps.append(timestamp)
        self.memory = memory
        return StreamPrediction(
            timestamp,
            {key: outputs[key][:, -1].clone() for key in self._frame_keys if key in outputs},
            {key: value for key, value in outputs.items() if key.startswith("future_")},
            outputs.get("entity_ids"),
        )
