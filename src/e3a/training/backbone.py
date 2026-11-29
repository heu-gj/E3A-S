from torch import nn

from ..config import TrainingConfig


def configure_backbone(model: nn.Module, config: TrainingConfig, *, epoch: int | None) -> None:
    """Set eligible backbone parameters before optimizer setup and at epoch boundaries."""
    warmup = config.backbone_warmup_epochs
    frozen = config.freeze_backbone if warmup is None else epoch is not None and epoch <= warmup
    backbone = model.backbone
    start = config.backbone_train_from_layer
    backbone.requires_grad_(not frozen and start is None)
    if start is None:
        return
    upstream = backbone.model
    aggregator = upstream.aggregator
    if not 0 <= start < len(aggregator.frame_blocks):
        raise ValueError("backbone_train_from_layer must index a VGGT-Ω aggregator block.")
    if not frozen:
        for blocks in (aggregator.frame_blocks, aggregator.inter_frame_blocks):
            blocks[start:].requires_grad_(True)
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
    for module in (
        *aggregator.frame_blocks,
        *aggregator.inter_frame_blocks,
        upstream.camera_head,
        upstream.dense_head,
    ):
        if any(parameter.requires_grad for parameter in module.parameters()):
            module.train()
