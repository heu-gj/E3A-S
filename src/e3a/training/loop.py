import math
import time
from dataclasses import dataclass, field
from itertools import islice

import torch
from torch import distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from ..config import (
    ActionSegmentationConfig,
    AnticipationConfig,
    MemoryConfig,
    TrainingConfig,
)
from ..data.action_segmentation import segmentation_targets
from ..data.anticipation import AnticipationTargets
from ..distributed import rank, world_size
from ..models.episode import forecast_slot_valid, forward_window, remember_frame_ids
from .backbone import configure_backbone_mode
from .geometry import geometry_losses
from .losses import compute_entity_loss
from .sources import SourceBatches, TrainingSource
from .timing import BatchTimer


@dataclass(frozen=True)
class EpochResult:
    losses: dict[str, float]
    optimizer_steps: int
    skipped_batches: int
    source_steps: dict[str, int] = field(default_factory=dict)
    loss_counts: dict[str, int] = field(default_factory=dict)
    source_loss_counts: dict[str, dict[str, int]] = field(default_factory=dict)


def loss_weights(
    config, geometry_config, anticipation_config, memory_config=None, segmentation_config=None
):
    weights = vars(config.loss).copy()
    if segmentation_config is not None and segmentation_config.enabled:
        weights["action_segmentation"] = segmentation_config.weight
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
    if config.matching.independent and any(
        not math.isfinite(v) or v < 0 for v in vars(config.matching).values()
    ):
        raise ValueError("Matching costs must be finite and nonnegative")
    if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ValueError("Loss weights must be finite and nonnegative.")
    return weights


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
    segmentation_config: ActionSegmentationConfig | None = None,
    parallel: DistributedDataParallel | None = None,
    progress=None,
    snapshot=None,
    previews=None,
    quick=None,
    inspect_gradients=None,
    inspect_components=None,
    partial=None,
) -> EpochResult:
    model.train()
    if parallel is None and world_size() > 1:
        parallel = parallel_loss(model, device)
    geometry_config = getattr(model, "geometry_config", None)
    configure_backbone_mode(model)

    weights = loss_weights(
        config, geometry_config, anticipation_config, memory_config, segmentation_config
    )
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
        if partial:
            sums, counts, steps, skipped, source_steps, source_loss_counts = (
                partial[key]
                for key in (
                    "sums",
                    "counts",
                    "steps",
                    "skipped",
                    "source_steps",
                    "source_loss_counts",
                )
            )
        batches = loader.from_batch(sum(source_steps.values()) + skipped)
    else:
        source = TrainingSource(
            loader,
            anticipation_targets,
            use_memory,
            registered_depth,
            "action_segmentation" in weights,
        )
        batches = (("default", source, batch) for batch in loader)

    timer = BatchTimer(device, progress) if progress and progress.every else None
    details = {}

    accumulation = config.accumulation_steps
    if accumulation < 1:
        raise ValueError("accumulation_steps must be positive")
    pending = 0
    save_due = False

    def update():
        nonlocal pending, steps
        if not pending:
            return
        if pending > 1:
            for p in optimized_parameters:
                if p.grad is not None:
                    p.grad.div_(pending)
        if inspect_gradients:
            inspect_gradients(model)
        nn.utils.clip_grad_norm_(optimized_parameters, max_norm, error_if_nonfinite=True)
        optimizer.step()
        steps += 1
        pending = 0

    def report():
        nonlocal save_due
        done = sum(source_steps.values()) + skipped
        if progress:
            timing = timer.finish(done) if timer else {}
            progress.update(
                done,
                step=steps,
                skipped=skipped,
                lr=optimizer.param_groups[0]["lr"],
                source=source_name,
                losses=details,
                source_steps=source_steps,
                timing_ms=timing,
            )
        if snapshot and config.save_every and done % config.save_every == 0:
            save_due = True
        if save_due and not pending and done < len(loader):
            save_due = False
            snapshot(
                {
                    "sums": sums,
                    "counts": counts,
                    "steps": steps,
                    "skipped": skipped,
                    "source_steps": source_steps,
                    "source_loss_counts": source_loss_counts,
                }
            )

        if (
            previews
            and progress
            and (done == 20 or done % config.preview_every == 0 or done == progress.total)
        ):
            previews.save(model, progress.epoch, done)
        if quick and progress:
            quick(model, progress, done)

    limit = config.max_batches_per_epoch
    if limit is not None:
        limit = max(0, limit - sum(source_steps.values()) - skipped)
    wait_start = time.perf_counter()
    for source_name, source, batch in islice(batches, limit):
        if timer:
            timer.begin(source_name, wait_start)
        if progress:
            batch = progress.filter(batch)
        if not pending:
            optimizer.zero_grad(set_to_none=True)
        if parallel is not None:
            parallel.module.anchor.grad = None
            objective, batch_sums, batch_counts = parallel(
                batch,
                source,
                config,
                device,
                weights,
                anticipation_config,
                memory_config,
                timer,
            )
        else:
            batch_sums, batch_counts = _batch_losses(
                model,
                batch,
                source,
                config,
                device,
                weights,
                anticipation_config,
                memory_config,
                timer,
            )
            objective = sum(
                weights[name] * value / batch_counts[name] for name, value in batch_sums.items()
            )
            if inspect_components:
                inspect_components(
                    {
                        name: weights[name] * value / batch_counts[name]
                        for name, value in batch_sums.items()
                    }
                )
        if timer:
            timer.mark("loss")
        if not batch_counts:
            if parallel is not None:
                objective.backward()  # Finish the reducer even on a wholly unlabeled step.
            skipped += 1
            report()
            wait_start = time.perf_counter()
            continue
        if parallel is None and not torch.isfinite(objective):
            raise FloatingPointError("Non-finite entity loss. Optimizer step skipped.")

        objective.backward()
        if timer:
            timer.mark("backward")
        # DDP synchronizes each objective because different sources use different heads.
        pending += 1
        if pending == accumulation or (
            progress and sum(source_steps.values()) + skipped + 1 == progress.total
        ):
            update()
        if timer:
            timer.mark("update")
        # Transfer detached scalar losses in one operation, then reuse for all logs.
        values = dict(
            zip(
                batch_sums,
                torch.stack([v.detach() for v in batch_sums.values()]).tolist(),
                strict=True,
            )
        )
        if progress:
            details[source_name] = {k: v / batch_counts[k] for k, v in values.items()}
            progress.latest[source_name] = sum(
                weights[k] * v for k, v in details[source_name].items()
            )
        elif config.log_every and steps % config.log_every == 0 and rank() == 0:
            total = sum(
                weights[k] * float(v.detach()) / batch_counts[k] for k, v in batch_sums.items()
            )
            print(
                f"step={steps} source={source_name} loss={total:.5f} skipped={skipped}",
                flush=True,
            )
        source_steps[source_name] = source_steps.get(source_name, 0) + 1
        source_counts = source_loss_counts.setdefault(source_name, {})
        for name, value in values.items():
            counts[name] = counts.get(name, 0) + batch_counts[name]
            source_counts[name] = source_counts.get(name, 0) + batch_counts[name]
            sums[name] = sums.get(name, 0.0) + value

        report()
        wait_start = time.perf_counter()

    update()  # Flush a short final group, including an unlabeled tail.
    if not steps:
        raise ValueError("The training epoch has no batch with valid supervision.")
    if weights.get("action_segmentation", 0) > 0 and "action_segmentation" not in counts:
        raise ValueError("The training epoch has no labeled frames for action segmentation.")
    losses = {name: value / max(1, counts[name]) for name, value in sums.items()}
    losses["total"] = sum(weights[name] * value for name, value in losses.items())
    return EpochResult(losses, steps, skipped, source_steps, counts, source_loss_counts)


def _batch_losses(
    model, batch, source, config, device, weights, anticipation_config, memory_config, timer=None
):
    """One forward graph covers an entire episode, including all reused parameters."""
    if not batch:
        return {}, {}
    geometry_config = getattr(model, "geometry_config", None)
    shared_context = getattr(getattr(source.loader, "dataset", None), "shared_context", False)
    pair = isinstance(batch, (tuple, list))
    windows = batch if pair else (batch,)
    memory = None
    earlier = None
    frame_history = []
    previous_cutoff = forecast_context = None
    batch_sums = {}
    batch_counts: dict[str, int] = {}
    segment_actions = source.segment_actions and weights.get("action_segmentation", 0) > 0
    for index, window in enumerate(windows):
        if timer and index:
            timer.mark("loss")
        predictions, memory = forward_window(
            model,
            window,
            device,
            memory=memory,
            previous_cutoff=previous_cutoff,
            forecast_context=forecast_context,
            use_memory=source.use_memory,
            segment_actions=segment_actions,
        )
        if timer:
            timer.mark("forward")
        previous_cutoff = window["cutoff_sec"] if pair else None
        forecast_context = predictions.get("forecast_context") if shared_context else None
        if segment_actions:
            logits = predictions["action_segmentation_logits"]
            labels = segmentation_targets(window, model.segmentation_labels).to(logits.device)
            valid = (labels >= 0) & (labels < logits.shape[-1])
            if "new_observation_frames" in predictions:
                valid &= predictions["new_observation_frames"]
            count = int(valid.sum())
            if count:
                name = "action_segmentation"
                value = F.cross_entropy(logits[valid].float(), labels[valid], reduction="sum")
                batch_sums[name] = batch_sums.get(name, 0.0) + value
                batch_counts[name] = batch_counts.get(name, 0) + count
        events = (
            source.targets(window)
            if (source.targets is not None and index == len(windows) - 1)
            else None
        )
        loss = compute_entity_loss(
            predictions,
            window["annotations"],
            config.loss,
            matching=config.matching if config.matching.independent else None,
            future_events=events,
            future_config=anticipation_config,
            earlier=earlier if memory_config is not None else None,
            verb_indices=source.targets.valid_indices if source.targets is not None else None,
            forecast_slots_valid=(
                forecast_slot_valid(window, predictions, frame_history, training=True)
                if events is not None
                and any(event and event.target_instance_id is not None for event in events)
                else None
            ),
        )
        if source.targets is not None and index < len(windows) - 1:
            remember_frame_ids(window, predictions, frame_history)
        earlier = loss
        if "coarse_depth" in predictions:
            for name, (value, count) in geometry_losses(
                predictions,
                window["annotations"],
                geometry_config,
                loss,
                registered_depth=source.registered_depth,
            ).items():
                if count and weights[name] > 0:
                    batch_counts[name] = batch_counts.get(name, 0) + count
                    batch_sums[name] = batch_sums.get(name, 0.0) + value * count
        for name, value in loss.components.items():
            count = loss.future_counts.get(
                name,
                loss.visibility_observations if name == "visibility" else loss.matched_observations,
            )
            if count and weights[name] > 0:
                batch_counts[name] = batch_counts.get(name, 0) + count
                batch_sums[name] = batch_sums.get(name, 0.0) + value * count

    return batch_sums, batch_counts


def parallel_loss(model, device):
    # The model controls transfers (including CPU-only timestamps and annotations).
    return DistributedDataParallel(
        _DistributedLoss(model, device),
        device_ids=None,
        find_unused_parameters=True,
        gradient_as_bucket_view=True,
    )


class _DistributedLoss(nn.Module):
    """Only expose the optimized scalar to DDP, never auxiliary model predictions."""

    def __init__(self, model, device):
        super().__init__()
        self.model = model
        # Empty ranks must trigger a reducer hook. Never pass this scalar to the optimizer.
        self.anchor = nn.Parameter(torch.zeros((), device=device))

    def forward(
        self, batch, source, config, device, weights, anticipation_config, memory_config, timer=None
    ):
        sums, counts = _batch_losses(
            self.model,
            batch,
            source,
            config,
            device,
            weights,
            anticipation_config,
            memory_config,
            timer,
        )
        names = sorted(weights)
        # All ranks use identical collective sizes, even if only one has hand or mask labels.
        zero = self.anchor.detach()
        values = torch.stack([sums.get(key, zero).detach().double() for key in names])
        numbers = values.new_tensor([counts.get(key, 0) for key in names])
        stats = torch.stack([values, numbers])
        if timer:
            timer.mark("local_loss")
        dist.all_reduce(stats)
        totals, sizes = stats.tolist()
        if timer:
            timer.mark("stats_sync")
        global_counts = {key: int(n) for key, n in zip(names, sizes, strict=True) if n}
        if not all(math.isfinite(x) for x in totals):
            raise FloatingPointError("Non-finite distributed loss. Optimizer step skipped.")
        # DDP averages gradients across ranks. Normalize each component by global evidence.
        objective = self.anchor * 0
        for name, value in sums.items():
            objective = objective + value * (world_size() * weights[name] / global_counts[name])
        # Agree on failure before backward, so peers never wait in a gradient collective.
        invalid = (~objective.detach().isfinite()).int()
        if timer:
            timer.mark("local_loss")
        dist.all_reduce(invalid)
        if invalid.item():
            raise FloatingPointError("Non-finite distributed objective. Optimizer step skipped.")
        if timer:
            timer.mark("check_sync")
        global_sums = {key: stats[0, i] for i, key in enumerate(names) if key in global_counts}
        return objective, global_sums, global_counts
