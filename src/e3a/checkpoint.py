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
        # Older diagnostic checkpoints omitted the width of the VGGT-Omega backbone.
        camera = saved.get("model", {}).get("backbone.model.aggregator.camera_token")
        if (
            camera is not None
            and values.setdefault("backbone_embed_dim", camera.shape[-1]) != camera.shape[-1]
        ):
            raise ValueError("VGGT-Omega width in the checkpoint does not match its tensors.")
        values["memory"] = MemoryConfig(**values["memory"])
        values["geometry"] = GeometryConfig(**values["geometry"])
        return ModelConfig(**values)
    architecture = replace(
        config,
        backbone_checkpoint=None,
        segmentation_labels=[],
        num_hand_queries=0,
        entity_temporal_attention=False,
        entity_pair_bias=False,
        forecast_last_query=False,
        entity_num_classes=0,
        forecast_layers=0,
        forecast_align_slots=False,
        forecast_pair_motion=False,
        refine_masks=False,
        multiscale_masks=False,
        mask_quality=False,
        entity_v2=False,
        detail_ownership=False,
        geometry_ownership=False,
        interaction_pointer=False,
        instance_competition=False,
        spatial_penalty=0.0,
        coarse_masks=False,
        mask_focus=0.0,
        query_competition=0.0,
        compact_relations=False,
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
