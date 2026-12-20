from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf


@dataclass
class DataConfig:
    source: str = "hoi4d"
    root: Path | None = None
    sequences: dict[str, list[str]] = field(
        default_factory=lambda: {"train": [], "val": [], "test": []}
    )
    frames_per_window: int = 8
    frame_stride: int = 1
    window_stride: int = 8
    image_size: list[int] | None = field(default_factory=lambda: [288, 512])
    include_depth: bool = False
    target_annotations: Path | None = None
    epic_annotations: Path | None = None
    epic_separate_visor: bool = False
    epic_verified_frames: str | None = None
    epic_skip_bad_rgb: bool = False
    epic_gap_sec: float = 1.0
    epic_lookback_sec: float = 5.0
    hold_out_epic_eval: bool = False
    epic_use_visor_train_only: bool = False
    paired_windows: bool = False
    use_memory: bool | None = None
    episode_windows: int = 2
    exhaustive_motion_masks: bool = False
    supervise_actions: bool | None = None
    supervise_segmentation: bool | None = None
    segmentation_manifest: Path | None = None
    epic_weak_grounding: bool = False
    visor_auto_categories: bool = False
    visor_exhaustive_hands: bool = False
    epic_rgb_root: Path | None = None
    epic_sample_period_sec: float = 0.5
    entityseg_buckets: list[list[int]] = field(default_factory=list)


HOI4DConfig = DataConfig


@dataclass
class LoaderConfig:
    batch_size: int = 1
    num_workers: int = 0
    pin_memory: bool = False


@dataclass
class MemoryConfig:
    enabled: bool = False
    birth_threshold: float = 0.35
    observation_threshold: float = 0.25
    identity_write_rate: float = 0.2
    lost_after_sec: float = 2.0
    retire_after_sec: float | None = None
    reid_similarity: float = 0.7
    identity_weight: float = 1.0
    assignment_weight: float = 1.0


@dataclass
class GeometryConfig:
    enabled: bool = False
    use_hints: bool = True
    align_windows: bool = False
    min_patch_confidence: float = 0.4
    mask_threshold: float = 0.5
    visibility_threshold: float = 0.5
    foreground_threshold: float = 0.55
    attention_strength: float = 2.0
    anchor_frames: int = 4
    anchor_points_per_frame: int = 128
    min_inliers: int = 8
    min_inlier_ratio: float = 0.6
    min_static_coverage: float = 0.2
    alignment_tolerance: float = 0.08
    coarse_weight: float = 1.0
    use_registered_depth: bool = False
    entity_center_weight: float = 1.0
    min_motion_mask_area_ratio: float = 0.8
    soft_mask_training: bool = False


@dataclass
class ModelConfig:
    backbone_checkpoint: Path | None = None
    backbone_autocast: bool = False
    num_entity_queries: int = 16
    entity_dim: int = 256
    entity_attention_heads: int = 8
    write_scene_registers: bool = True
    predict_contact: bool = False
    action_labels: list[str] = field(default_factory=list)
    noun_labels: list[str] = field(default_factory=list)
    segmentation_labels: list[str] = field(default_factory=list)
    segmentation_use_entities: bool = True
    anticipation_horizon_sec: float = 2.0
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    # Reserved hand slots are included in num_entity_queries.
    num_hand_queries: int = 0
    entity_temporal_attention: bool = False
    entity_pair_bias: bool = False
    forecast_last_query: bool = False
    entity_num_classes: int = 0
    forecast_layers: int = 0
    forecast_align_slots: bool = False
    forecast_pair_motion: bool = False
    backbone_embed_dim: int = 1024
    refine_masks: bool = False
    compact_relations: bool = False
    multiscale_masks: bool = False
    mask_quality: bool = False
    entity_v2: bool = False
    detail_ownership: bool = False
    geometry_ownership: bool = False
    interaction_pointer: bool = False
    instance_competition: bool = False
    spatial_penalty: float = 0.0
    coarse_masks: bool = False
    mask_focus: float = 0.0
    query_competition: float = 0.0


@dataclass
class AnticipationConfig:
    enabled: bool = False
    predict_nouns: bool = False
    excluded_actions: list[str] = field(default_factory=lambda: ["rest", "stop"])
    event_weight: float = 1.0
    verb_weight: float = 1.0
    weak_target_weight: float = 0.0
    target_weight: float = 1.0
    onset_weight: float = 1.0
    noun_weight: float = 1.0
    semantic_weight: float = 0.0
    semantic_noun_indices: list[int] = field(default_factory=list)
    instance_nouns: dict[str, int] = field(default_factory=dict)
    action_weight: float = 1.0


@dataclass
class ActionSegmentationConfig:
    enabled: bool = False
    weight: float = 1.0


@dataclass
class EntityLossConfig:
    mask_bce: float = 1.0
    mask_dice: float = 1.0
    mask_boundary: float = 0.0
    box_l1: float = 5.0
    box_giou: float = 2.0
    visibility: float = 1.0
    contact: float = 1.0
    entity_no_object: float = 0.0
    duplicate: float = 0.0
    entity_category: float = 1.0
    mask_quality: float = 0.0
    redundant_mask: float = 0.0
    aux_mask: float = 0.0
    ownership: float = 0.0
    object_noun: float = 0.0
    coarse_mask: float = 0.0


@dataclass
class MatchingConfig:
    independent: bool = False
    mask_bce: float = 1.0
    mask_dice: float = 1.0
    box_l1: float = 5.0
    box_giou: float = 2.0
    visibility: float = 1.0


@dataclass
class TrainingConfig:
    epochs: int = 1
    log_every: int = 0
    save_every: int = 0
    preview_every: int = 0
    epoch_source: str | None = None
    require_visor_masks: bool = False
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float | None = None
    freeze_backbone: bool = True
    backbone_warmup_epochs: int | None = None
    backbone_train_from_layer: int | None = None
    freeze_geometry_heads: bool = False
    backbone_checkpointing: bool = False
    backbone_lr: float | None = None
    anticipation_lr: float | None = None
    accumulation_steps: int = 1
    require_warm_start: bool = False
    seed: int = 42
    max_batches_per_epoch: int | None = None
    loss: EntityLossConfig = field(default_factory=EntityLossConfig)
    matching: MatchingConfig = field(default_factory=MatchingConfig)
    initialize_from: Path | None = None


@dataclass
class EvaluationConfig:
    visibility_threshold: float = 0.5
    mask_threshold: float = 0.5
    iou_threshold: float = 0.5
    max_batches: int | None = None
    action_probes: bool = False
    min_mask_score: float = 0.0


@dataclass
class RunConfig:
    data: DataConfig = field(default_factory=DataConfig)
    loader: LoaderConfig = field(default_factory=LoaderConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    anticipation: AnticipationConfig = field(default_factory=AnticipationConfig)
    segmentation: ActionSegmentationConfig = field(default_factory=ActionSegmentationConfig)
    device: str = "auto"
    output_dir: Path = Path("outputs/e3a")
    sources: dict[str, DataConfig] = field(default_factory=dict)
    source_weights: dict[str, int] = field(default_factory=dict)
    selection_source: str | None = None


def load_config(config_dir: str | Path, *, overrides: Sequence[str] = ()) -> RunConfig:
    """Compose an experiment without a command-line or global Hydra session."""
    ConfigStore.instance().store(name="e3a_schema", node=RunConfig)
    with initialize_config_dir(
        config_dir=str(Path(config_dir).expanduser().resolve()), version_base="1.3"
    ):
        config = compose(config_name="config", overrides=list(overrides))
    return OmegaConf.to_object(config)
