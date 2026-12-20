"""Share quality-aware ranking between validation, overlays and diagnostics."""

import torch


def mask_scores(outputs, config):
    visibility = outputs["visibility_logits"].float().sigmoid()
    if "instance_score_logits" in outputs:
        rank = outputs["instance_score_logits"].float().sigmoid()
        return visibility, rank >= max(config.visibility_threshold, config.min_mask_score), rank
    active = visibility >= config.visibility_threshold
    if "entity_observed" in outputs:
        active &= outputs["entity_observed"]
    rank = torch.ones_like(visibility)
    if "mask_quality_logits" in outputs:
        rank = visibility * outputs["mask_quality_logits"].float().sigmoid()
        hands = outputs["hand_visible"].shape[-1] if "hand_visible" in outputs else 0
        active[..., hands:] &= rank[..., hands:] >= config.min_mask_score
    return visibility, active, rank


def composite(prob, active, rank, threshold):
    # Apply the pixel threshold before ranking. Zero is reserved for background.
    weighted = (prob * rank[:, None, None]).masked_fill(
        (prob < threshold) | ~active[:, None, None], -1
    )
    score, winner = weighted.max(0)
    return torch.where(score >= 0, winner + 1, 0)
