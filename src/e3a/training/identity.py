from math import isqrt

import torch
from torch import Tensor
from torch.nn import functional as F

from ..data.entity_targets import EntityTargets


def identity_observations(
    prediction: dict[str, Tensor], targets: EntityTargets, slots: Tensor, tracks: Tensor
) -> tuple[Tensor, tuple[Tensor, Tensor]]:
    """Supervise patch ownership and extract appearance-only descriptors for labeled views."""
    patches = prediction["identity_patch_features"]
    patch_count = patches.shape[1]
    height, width = targets.pixel_valid.shape[-2:]
    patch_size = isqrt(height * width // patch_count)
    grid = (height // patch_size, width // patch_size)
    masks = targets.masks[:, tracks].float()
    support = (
        F.adaptive_avg_pool2d(masks, grid).flatten(2)
        if tracks.numel()
        else patches.new_empty(patches.shape[0], 0, patch_count)
    )
    descriptors = F.normalize(torch.einsum("tmp,tpd->tmd", support, patches), dim=-1)
    observed_frames, observed_tracks = torch.where(support.sum(dim=-1) > 0)
    identifiers = targets.instance_ids[tracks[observed_tracks]]

    logits = prediction["entity_patch_logits"].float()
    background = (
        targets.pixel_valid
        & targets.background_annotated[:, None, None]
        & ~targets.masks.any(dim=1)
    ).float()
    background = F.adaptive_avg_pool2d(background.unsqueeze(1), grid).flatten(2)
    weights = torch.cat((support, background), dim=1)
    log_probs = logits.log_softmax(dim=1)[
        :, torch.cat((slots, slots.new_tensor([logits.shape[1] - 1])))
    ]
    losses = -(weights * log_probs).sum(dim=1)
    patch_weight = weights.sum(dim=1)
    valid = patch_weight > 0
    return losses[valid] / patch_weight[valid], (
        identifiers,
        descriptors[observed_frames, observed_tracks],
    )


def identity_consistency(first: tuple[Tensor, Tensor], second: tuple[Tensor, Tensor]) -> Tensor:
    """Compare only independent, labeled observations across the two windows."""
    first_ids, first_features = first
    second_ids, second_features = second
    similarity = first_features @ second_features.T
    positive = first_ids[:, None] == second_ids[None]
    # A positive pair remains informative when there is only one labeled instance.
    return torch.where(positive, 1 - similarity.clamp(max=1), F.relu(similarity - 0.2)).flatten()
