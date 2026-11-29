import math
from dataclasses import dataclass, field
from itertools import islice

import torch
from torch import nn
from torch.utils.data import DataLoader

from ..config import AnticipationConfig, MemoryConfig, TrainingConfig
from ..data.anticipation import AnticipationTargets
from ..models.episode import forward_window
from .backbone import configure_backbone_mode
from .geometry import geometry_losses
from .losses import compute_entity_loss
from .sources import SourceBatches, TrainingSource


@dataclass(frozen=True)
class EpochResult:
    losses: dict[str, float]
    optimizer_steps: int
    skipped_batches: int
    source_steps: dict[str, int] = field(default_factory=dict)
    loss_counts: dict[str, int] = field(default_factory=dict)
    source_loss_counts: dict[str, dict[str, int]] = field(default_factory=dict)


def train_epoch(
    model: nn.Module,
    loader: DataLoader | SourceBatches,
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
    device: torch.device,
    *,
    anticipation_targets: AnticipationTargets | None = None,
    anticipation_config: AnticipationConfig | None = None,
    memory_config: MemoryConfig | None = None,
    use_memory: bool | None = None,
    registered_depth: bool | None = None,
) -> EpochResult:
    model.train()
    geometry_config = getattr(model, "geometry_config", None)
    configure_backbone_mode(model)

    weights = vars(config.loss).copy()
    if anticipation_config is not None:
        weights.update(
            {
                f"future_{key.removesuffix('_weight')}": weight
                for key, weight in vars(anticipation_config).items()
                if key.endswith("_weight")
            }
        )
    if memory_config is not None:
        weights.update(
            entity_assignment=memory_config.assignment_weight,
            entity_identity=memory_config.identity_weight,
        )
    if geometry_config is not None and geometry_config.enabled:
        weights.update(
            {
                name: geometry_config.coarse_weight
                for name in (
                    "coarse_depth",
                    "coarse_camera",
                    "coarse_confidence",
                    "registered_depth",
                )
            }
        )
        weights["registered_centers"] = geometry_config.entity_center_weight
    if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ValueError("Loss weights must be finite and nonnegative.")
    if config.max_grad_norm is not None and (
        not math.isfinite(config.max_grad_norm) or config.max_grad_norm <= 0
    ):
        raise ValueError("max_grad_norm must be positive and finite.")
    max_norm = math.inf if config.max_grad_norm is None else config.max_grad_norm
    optimized_parameters = [
        parameter for group in optimizer.param_groups for parameter in group["params"]
    ]
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    steps = skipped = 0
    source_steps: dict[str, int] = {}
    source_loss_counts: dict[str, dict[str, int]] = {}
    if isinstance(loader, SourceBatches):
        batches = iter(loader)
    else:
        source = TrainingSource(loader, anticipation_targets, use_memory, registered_depth)
        batches = (("default", source, batch) for batch in loader)
    for source_name, source, batch in islice(batches, config.max_batches_per_epoch):
        optimizer.zero_grad(set_to_none=True)
        shared_context = getattr(getattr(source.loader, "dataset", None), "shared_context", False)
        pair = isinstance(batch, (tuple, list))
        windows = batch if pair else (batch,)
        memory = None
        earlier = None
        previous_cutoff = forecast_context = None
        batch_sums = {}
        batch_counts: dict[str, int] = {}
        for index, window in enumerate(windows):
            predictions, memory = forward_window(
                model,
                window,
                device,
                memory=memory,
                previous_cutoff=previous_cutoff,
                forecast_context=forecast_context,
                use_memory=source.use_memory,
            )
            previous_cutoff = window["cutoff_sec"] if pair else None
            forecast_context = predictions.get("forecast_context") if shared_context else None
            events = (
                source.targets(window)
                if (source.targets is not None and index == len(windows) - 1)
                else None
            )
            loss = compute_entity_loss(
                predictions,
                window["annotations"],
                config.loss,
                future_events=events,
                future_config=anticipation_config,
                earlier=earlier if memory_config is not None else None,
                verb_indices=source.targets.valid_indices if source.targets is not None else None,
            )
            earlier = loss
            if "coarse_depth" in predictions:
                for name, (value, count) in geometry_losses(
                    predictions,
                    window["annotations"],
                    geometry_config,
                    loss,
                    registered_depth=source.registered_depth,
                ).items():
                    if weights[name] > 0:
                        batch_counts[name] = batch_counts.get(name, 0) + count
                        batch_sums[name] = batch_sums.get(name, 0.0) + value * count
            for name, value in loss.components.items():
                count = loss.future_counts.get(
                    name,
                    loss.visibility_observations
                    if name == "visibility"
                    else loss.matched_observations,
                )
                if count and weights[name] > 0:
                    batch_counts[name] = batch_counts.get(name, 0) + count
                    batch_sums[name] = batch_sums.get(name, 0.0) + value * count

        if not batch_counts:
            skipped += 1
            continue
        objective = sum(
            weights[name] * value / batch_counts[name] for name, value in batch_sums.items()
        )
        if not torch.isfinite(objective):
            raise FloatingPointError("Non-finite entity loss. Optimizer step skipped.")

        objective.backward()
        nn.utils.clip_grad_norm_(optimized_parameters, max_norm, error_if_nonfinite=True)
        optimizer.step()
        steps += 1
        source_steps[source_name] = source_steps.get(source_name, 0) + 1
        source_counts = source_loss_counts.setdefault(source_name, {})
        for name, value in batch_sums.items():
            counts[name] = counts.get(name, 0) + batch_counts[name]
            source_counts[name] = source_counts.get(name, 0) + batch_counts[name]
            sums[name] = sums.get(name, 0.0) + value.detach().item()

    if not steps:
        raise ValueError("The training epoch has no batch with valid supervision.")
    losses = {name: value / max(1, counts[name]) for name, value in sums.items()}
    losses["total"] = sum(weights[name] * value for name, value in losses.items())
    return EpochResult(losses, steps, skipped, source_steps, counts, source_loss_counts)
