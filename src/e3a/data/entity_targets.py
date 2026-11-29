from dataclasses import dataclass

import torch
from torch import Tensor
from torchvision.ops import box_convert


@dataclass(frozen=True)
class EntityTargets:
    masks: Tensor
    boxes_cxcywh: Tensor
    visible: Tensor
    pixel_valid: Tensor
    exhaustive: Tensor
    instance_ids: Tensor
    available: Tensor
    track_absent: Tensor | None
    background_annotated: Tensor


def build_entity_targets(
    annotations: dict, index: int, device: torch.device, *, frame_valid: Tensor | None = None
) -> EntityTargets:
    """Build clip-local tracks from labeled pixels, preserving partial supervision."""
    instances = annotations["instance_map"][index].to(device)
    available = annotations["mask_available"][index].to(device)
    if frame_valid is not None:
        available = available & frame_valid
    valid = annotations["pixel_valid"][index].to(device) & available[:, None, None]
    exhaustive = torch.zeros_like(available)
    if "exhaustive" in annotations:
        exhaustive = annotations["exhaustive"][index].to(device) & available
    background_annotated = exhaustive
    if "background_annotated" in annotations:
        background_annotated = exhaustive | (
            annotations["background_annotated"][index].to(device) & available
        )
    absent = annotations.get("track_absent")
    if absent is not None:
        absent = absent[index].to(device) & available[:, None]

    ids = torch.unique(instances[valid & (instances > 0)])
    masks = (instances[:, None] == ids[None, :, None, None]) & valid[:, None]
    rows, cols = masks.any(dim=-1), masks.any(dim=-2)
    visible = rows.any(dim=-1)
    height, width = instances.shape[-2:]
    # Use pixel edges so a one-pixel mask has a nonzero box area.
    y0 = rows.to(torch.int32).argmax(dim=-1)
    x0 = cols.to(torch.int32).argmax(dim=-1)
    y1 = height - rows.flip(-1).to(torch.int32).argmax(dim=-1)
    x1 = width - cols.flip(-1).to(torch.int32).argmax(dim=-1)
    boxes = torch.stack((x0 / width, y0 / height, x1 / width, y1 / height), dim=-1)
    boxes = box_convert(boxes, in_fmt="xyxy", out_fmt="cxcywh")
    return EntityTargets(
        masks,
        boxes.masked_fill(~visible[..., None], 0),
        visible,
        valid,
        exhaustive,
        ids,
        available,
        absent,
        background_annotated,
    )
