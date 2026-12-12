import warnings
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .config import GeometryConfig, MemoryConfig, ModelConfig


def load_checkpoint(path: str | Path) -> dict:
    return torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True, mmap=True)


def model_metadata(config: ModelConfig) -> dict:
    metadata = asdict(config)
    metadata.pop("backbone_checkpoint")
    return metadata


def checkpoint_model_config(config: ModelConfig, saved: dict) -> ModelConfig:
    if "model_config" in saved:
        values = dict(saved["model_config"])
        values["memory"] = MemoryConfig(**values["memory"])
        values["geometry"] = GeometryConfig(**values["geometry"])
        return ModelConfig(**values)
    architecture = replace(
        config,
        backbone_checkpoint=None,
        segmentation_labels=[],
        memory=MemoryConfig(**saved.get("memory", {})),
        geometry=GeometryConfig(**saved.get("geometry", {})),
    )
    if (action := saved.get("anticipation")) is not None:
        architecture = replace(
            architecture,
            action_labels=action["labels"],
            anticipation_horizon_sec=action["horizon_sec"],
        )
    return architecture



_LEGACY_ENTITY_HEAD_PREFIXES = (
    "entity_head.background_projection.",
    "entity_head.proposal_score.",
    "entity_head.proposal_projection.",
    "entity_head.proposal_norm.",
    "entity_head.refine_half.",
    "entity_head.refine_full.",
    "entity_head.proposal_gate",
)


def load_model_state(model, checkpoint: dict, *, allow_legacy: bool = False) -> None:
    """Load current checkpoints strictly; permit only known new-head keys for legacy inference."""
    revision = checkpoint.get("model_revision", 1)
    state = checkpoint["model"]
    if revision >= 2:
        model.load_state_dict(state, strict=True)
        return
    if not allow_legacy:
        raise ValueError(
            "Legacy E3A checkpoints can be evaluated, but cannot resume training after the "
            "entity proposal and mask decoder architecture change. Start a new fine-tuning run."
        )

    incompatible = model.load_state_dict(state, strict=False)
    unexpected = list(incompatible.unexpected_keys)
    unsupported = [
        key
        for key in incompatible.missing_keys
        if not any(key.startswith(prefix) for prefix in _LEGACY_ENTITY_HEAD_PREFIXES)
    ]
    if unexpected or unsupported:
        raise RuntimeError(
            "Legacy checkpoint is incompatible with this model: "
            f"unexpected={unexpected}, missing={unsupported}."
        )
    warnings.warn(
        "Loaded a legacy E3A checkpoint. Spatial proposal and mask-refinement weights are "
        "newly initialized; fine-tune this model before reporting segmentation results.",
        UserWarning,
        stacklevel=2,
    )
