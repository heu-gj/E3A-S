import math

import torch
from torch import nn

from ..config import TrainingConfig


def configure_backbone(model: nn.Module, config: TrainingConfig, *, epoch: int | None) -> None:
    """Set eligible backbone parameters before optimizer setup and at epoch boundaries."""
    warmup = config.backbone_warmup_epochs
    frozen = config.freeze_backbone if warmup is None else epoch is not None and epoch <= warmup
    backbone = model.backbone
    start = config.backbone_train_from_layer
    backbone.requires_grad_(not frozen and start is None)
    if config.backbone_checkpointing and start is None:
        raise ValueError("Selective checkpointing requires backbone_train_from_layer")
    if start is None:
        if config.freeze_geometry_heads and not frozen:
            backbone.model.camera_head.requires_grad_(False)
            backbone.model.dense_head.requires_grad_(False)
        return
    upstream = backbone.model
    aggregator = upstream.aggregator
    if not 0 <= start < len(aggregator.frame_blocks):
        raise ValueError("backbone_train_from_layer must index a VGGT-Ω aggregator block.")
    aggregator.use_checkpoint = config.backbone_checkpointing
    if not frozen:
        for blocks in (aggregator.frame_blocks, aggregator.inter_frame_blocks):
            blocks[start:].requires_grad_(True)
        if not config.freeze_geometry_heads:
            upstream.camera_head.requires_grad_(True)
            upstream.dense_head.requires_grad_(True)


def configure_backbone_mode(model: nn.Module) -> None:
    backbone = model.backbone
    flags = {parameter.requires_grad for parameter in backbone.parameters()}
    if flags == {True}:
        backbone.train()
        return
    backbone.eval()
    if flags != {False, True}:
        return
    upstream = backbone.model
    aggregator = upstream.aggregator
    # The aggregator checks its own training flag. Keep frozen children in eval mode.
    aggregator.training = aggregator.use_checkpoint
    for module in (
        *aggregator.frame_blocks,
        *aggregator.inter_frame_blocks,
        upstream.camera_head,
        upstream.dense_head,
    ):
        if any(parameter.requires_grad for parameter in module.parameters()):
            module.train()


def build_optimizer(model, config):
    rates = {
        "entity": config.learning_rate,
        "backbone": config.backbone_lr,
        "anticipation": config.anticipation_lr,
    }
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        section = name.partition(".")[0]
        key = {"backbone": "backbone", "anticipation_head": "anticipation"}.get(section, "entity")
        if rates[key] is None:
            key = "entity"
        groups.setdefault(key, []).append(param)
    if any(not math.isfinite(rate) or rate <= 0 for rate in rates.values() if rate is not None):
        raise ValueError("Learning rates must be positive and finite")
    params = [{"params": groups[k], "lr": rates[k], "name": k} for k in rates if k in groups]
    return torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)
