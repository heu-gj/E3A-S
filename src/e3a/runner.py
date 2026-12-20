import hashlib
import json
import os
import warnings
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from uuid import uuid4

import torch
from omegaconf import OmegaConf

from .artifacts import atomic_output
from .checkpoint import checkpoint_model_config, load_checkpoint, model_metadata
from .config import (
    ActionSegmentationConfig,
    AnticipationConfig,
    MatchingConfig,
    ModelConfig,
    RunConfig,
)
from .data import build_dataloader
from .data.action_segmentation import segmentation_supervised
from .data.loader import uses_memory
from .distributed import rank, world_size
from .evaluation.loop import EvaluationResult, evaluate
from .evaluation.quick import QuickValidation
from .experiments import (
    action_supervised,
    anticipation_targets,
    data_sources,
    resolve_model_config,
)
from .models import E3A
from .preview import Previews
from .progress import Progress, validation_table
from .semantics import epic_names, noun_links, training_names
from .training.backbone import build_optimizer, configure_backbone
from .training.loop import EpochResult, parallel_loss, train_epoch
from .training.sources import SourceBatches, TrainingSource


@dataclass(frozen=True)
class TrainingResult:
    last_checkpoint: Path
    best_checkpoint: Path | None
    epochs: tuple[EpochResult, ...]
    validation: EvaluationResult | None
    optimizer_steps: int
    validations: dict[str, EvaluationResult] = field(default_factory=dict)


def _device(config: RunConfig, *, training: bool = False) -> torch.device:
    name = config.device
    if name == "auto":
        name = "cuda" if training or torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for this run, but the current Python process cannot see a CUDA GPU."
        )
    return device


def build_model(config: RunConfig) -> E3A:
    """Build the same model as train(), including a vocabulary resolved on training data."""
    architecture, _ = resolve_model_config(config, data_sources(config))
    return _initialize_model(architecture, config.training.seed)


def _initialize_model(architecture: ModelConfig, seed: int) -> E3A:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return E3A(architecture)


def _training_contract(config: RunConfig, sources: dict[str, RunConfig]) -> dict:
    settings = config.training
    source_data = {
        name: OmegaConf.to_container(
            OmegaConf.structured(source.data), resolve=True, enum_to_str=True
        )
        for name, source in sources.items()
    }
    for source in source_data.values():
        if source.get("epic_separate_visor") and source.get("target_annotations"):
            source["target_sha256"] = hashlib.sha256(
                Path(source["target_annotations"]).expanduser().read_bytes()
            ).hexdigest()
        if source.get("epic_verified_frames"):
            source["verified_sha256"] = hashlib.sha256(
                Path(source["epic_verified_frames"]).expanduser().read_bytes()
            ).hexdigest()
        for key in (
            "root",
            "target_annotations",
            "epic_annotations",
            "epic_rgb_root",
            "segmentation_manifest",
        ):
            if source[key] is not None:
                source[key] = os.fspath(source[key])
    return {
        "epoch_source": settings.epoch_source,
        "world_size": world_size(),
        "freeze_backbone": settings.freeze_backbone,
        "backbone_warmup_epochs": settings.backbone_warmup_epochs,
        "backbone_train_from_layer": settings.backbone_train_from_layer,
        "freeze_geometry_heads": settings.freeze_geometry_heads,
        "backbone_checkpointing": settings.backbone_checkpointing,
        "backbone_lr": settings.backbone_lr,
        "anticipation_lr": settings.anticipation_lr,
        "accumulation_steps": settings.accumulation_steps,
        "learning_rate": settings.learning_rate,
        "weight_decay": settings.weight_decay,
        "source_names": list(config.sources),
        "source_weights": config.source_weights,
        "selection_source": config.selection_source,
        "source_data": source_data,
        "optimization_protocol": {
            "seed": settings.seed,
            "matching": asdict(settings.matching),
            "loss": asdict(settings.loss),
            "max_batches_per_epoch": settings.max_batches_per_epoch,
            "max_grad_norm": settings.max_grad_norm,
            "batch_size": config.loader.batch_size,
            "anticipation": asdict(config.anticipation),
            "segmentation": asdict(config.segmentation),
            "evaluation": asdict(config.evaluation),
        },
    }


def _comparable_contract(contract):
    sources = {}
    for name, source in contract.get("source_data", {}).items():
        source = {
            "epic_separate_visor": False,
            "epic_verified_frames": None,
            "epic_skip_bad_rgb": False,
            "epic_weak_grounding": False,
            "visor_auto_categories": False,
            "visor_exhaustive_hands": False,
            "epic_rgb_root": None,
            "epic_sample_period_sec": 0.5,
            "entityseg_buckets": [],
            "epic_use_visor_train_only": False,
            "segmentation_manifest": None,
            "supervise_segmentation": None,
            **source,
        }
        root = source.get("root")
        if source.get("source") in {"visor", "epic_visor"} and root is not None:
            mapping = Path(root).expanduser() / "frame_mapping.json"
            if mapping.is_file():
                source = {**source, "root": str(mapping.resolve().parent)}
        sources[name] = source
    comparable = {
        "freeze_geometry_heads": False,
        "backbone_checkpointing": False,
        "backbone_lr": None,
        "anticipation_lr": None,
        "accumulation_steps": 1,
        "world_size": 1,
        "epoch_source": None,
        **contract,
        "source_data": sources,
    }
    if "optimization_protocol" in contract:
        comparable["optimization_protocol"] = {
            "matching": asdict(MatchingConfig()),
            "segmentation": asdict(ActionSegmentationConfig()),
            **contract["optimization_protocol"],
        }
        if "evaluation" in contract["optimization_protocol"]:
            comparable["optimization_protocol"]["evaluation"] = {
                "min_mask_score": 0.0,
                "action_probes": False,
                **contract["optimization_protocol"]["evaluation"],
            }
        if "loss" in contract["optimization_protocol"]:
            comparable["optimization_protocol"]["loss"] = {
                "mask_quality": 0.0,
                "coarse_mask": 0.0,
                "aux_mask": 0.0,
                "ownership": 0.0,
                "object_noun": 0.0,
                "redundant_mask": 0.0,
                "entity_no_object": 0.0,
                "duplicate": 0.0,
                "mask_boundary": 0.0,
                "entity_category": 1.0,
                **contract["optimization_protocol"]["loss"],
            }
        anticipation = comparable["optimization_protocol"].get("anticipation")
        if anticipation is not None:
            legacy_weight = (
                0.0 if anticipation.get("predict_nouns") else AnticipationConfig().action_weight
            )
            comparable["optimization_protocol"]["anticipation"] = {
                "semantic_weight": 0.0,
                "semantic_noun_indices": [],
                "instance_nouns": {},
                "weak_target_weight": 0.0,
                "action_weight": legacy_weight,
                **anticipation,
            }
    return comparable


def _primary_score(result, source, targets):
    metrics = result.metrics
    if targets is not None:
        if not targets.sparse_epic and metrics["verified_multi_candidate_count"]:
            return metrics["verified_multi_candidate_joint_accuracy"]
        if targets.sparse_epic:
            if targets.nouns:
                return metrics["future_action_top5_macro_recall"]
            return metrics["future_verb_top5_macro_recall"]
        return metrics["future_verb_accuracy_all"]
    if segmentation_supervised(source):
        return metrics["action_segmentation_f1_at_50"]
    if source.data.source == "egoexo_relations" and (
        source.data.paired_windows or uses_memory(source)
    ):
        return metrics["identity_continuation_accuracy"]
    if source.data.source == "egoexo_correspondence":
        return metrics["cross_view_identity_recall"]
    return metrics["mask_recall"]


def train(
    config: RunConfig,
    *,
    model: E3A | None = None,
    resume_from: str | Path | None = None,
) -> TrainingResult:
    """Optimize a single E3A over source-aware batches and save full architecture metadata."""
    settings = config.training
    if settings.require_warm_start and resume_from is None and settings.initialize_from is None:
        raise ValueError("Fine-tuning requires an E3A checkpoint via E3A_INIT or --checkpoint")
    if settings.accumulation_steps < 1:
        raise ValueError("accumulation_steps must be positive")
    if settings.preview_every < 0:
        raise ValueError("training.preview_every must be nonnegative")
    if settings.save_every < 0:
        raise ValueError("training.save_every must be nonnegative")
    if settings.log_every < 0:
        raise ValueError("training.log_every must be nonnegative.")
    if settings.epochs < 1:
        raise ValueError("training.epochs must be positive.")
    if settings.max_batches_per_epoch is not None and settings.max_batches_per_epoch < 1:
        raise ValueError("training.max_batches_per_epoch must be positive.")
    if settings.backbone_warmup_epochs is not None and settings.backbone_warmup_epochs < 0:
        raise ValueError("backbone_warmup_epochs must be nonnegative.")
    torch.manual_seed(settings.seed)
    device = _device(config, training=True)

    configs = data_sources(config)
    primary = config.selection_source or next(iter(configs))
    train_loaders = {
        name: build_dataloader(source, split="train") for name, source in configs.items()
    }
    architecture, namespaces = resolve_model_config(config, configs, train_loaders)
    if settings.require_visor_masks and not any(
        source.data.source in {"epic_visor", "visor"}
        and getattr(train_loaders[name].dataset, "coverage", {}).get(
            "annotated_frame_occurrences", 0
        )
        for name, source in configs.items()
    ):
        raise ValueError(
            "No aligned training VISOR masks. Check VISOR_ROOT, frame_mapping.json, "
            "annotation JSONs and extracted sparse JPEGs before running EPIC + VISOR."
        )
    if (
        architecture.num_hand_queries
        and rank() == 0
        and all(
            getattr(loader.dataset, "coverage", {}).get("annotated_frame_occurrences") == 0
            for loader in train_loaders.values()
        )
    ):
        warnings.warn(
            "No aligned VISOR masks in training. Action labels alone do not supervise "
            "left/right hand identity or instance segmentation. Check VISOR_ROOT.",
            stacklevel=2,
        )
    category_names = training_names(loader.dataset for loader in train_loaders.values())
    config = replace(config, model=architecture)
    if config.training.loss.object_noun:
        if (
            not architecture.entity_v2
            or not architecture.noun_labels
            or not architecture.entity_num_classes
        ):
            raise ValueError("Object noun loss requires V2 with both vocabulary heads")
        links = noun_links(category_names, epic_names(config.data.epic_annotations, "noun"))
        positions = {label: i for i, label in enumerate(architecture.noun_labels)}
        indices = [positions.get(links.get(i), -1) for i in range(architecture.entity_num_classes)]
        if architecture.instance_competition:
            # A VISOR class id can have several names. Use the actual instance label
            # for supervision, and only unambiguous class ids for inference reports.
            names = {
                name: name
                for loader in train_loaders.values()
                for aliases in getattr(loader.dataset, "category_names", {}).values()
                for name in aliases
            }
            exact = noun_links(names, epic_names(config.data.epic_annotations, "noun"))
            lookup = {name: positions[label] for name, label in exact.items() if label in positions}
            config = replace(
                config, anticipation=replace(config.anticipation, instance_nouns=lookup)
            )
        if not any(i >= 0 for i in indices) and not config.anticipation.instance_nouns:
            warnings.warn(
                "No exact VISOR to EPIC noun links. Object noun loss inactive.", stacklevel=2
            )
        config = replace(
            config, anticipation=replace(config.anticipation, semantic_noun_indices=indices)
        )
    if config.anticipation.semantic_weight:
        roots = {
            src.data.epic_annotations
            for key, src in configs.items()
            if src.data.source == "epic_visor"
            and getattr(train_loaders[key].dataset, "coverage", {}).get("verified_targets", 0)
        }
        if len(roots) != 1 or not architecture.noun_labels or not architecture.entity_num_classes:
            raise ValueError(
                "Semantic consistency requires verified EPIC instance links and both vocabulary heads"
            )
        links = noun_links(category_names, epic_names(roots.pop(), "noun"))
        positions = {label: i for i, label in enumerate(architecture.noun_labels)}
        indices = [positions.get(links.get(i), -1) for i in range(architecture.entity_num_classes)]
        if not any(i >= 0 for i in indices):
            raise ValueError("No unambiguous VISOR to EPIC noun links")
        config = replace(
            config, anticipation=replace(config.anticipation, semantic_noun_indices=indices)
        )
    contract = _training_contract(config, configs)

    checkpoint = load_checkpoint(resume_from) if resume_from is not None else None
    warm = None
    if checkpoint is None and settings.initialize_from is not None:
        path = Path(settings.initialize_from).expanduser()
        if path.resolve().parent == Path(config.output_dir).expanduser().resolve():
            raise ValueError("Choose a separate output directory for warm start")
        warm = load_checkpoint(path)
        previous = checkpoint_model_config(architecture, warm)
        if model_metadata(
            replace(
                previous,
                detail_ownership=architecture.detail_ownership,
                geometry_ownership=architecture.geometry_ownership,
                interaction_pointer=architecture.interaction_pointer,
                instance_competition=architecture.instance_competition,
                spatial_penalty=architecture.spatial_penalty,
                mask_quality=architecture.mask_quality,
                coarse_masks=architecture.coarse_masks,
                mask_focus=architecture.mask_focus,
                query_competition=architecture.query_competition,
                multiscale_masks=architecture.multiscale_masks,
                geometry=replace(
                    previous.geometry, soft_mask_training=architecture.geometry.soft_mask_training
                ),
            )
        ) != model_metadata(architecture):
            raise ValueError("Incompatible initialization architecture or vocabulary")
    if settings.loss.aux_mask and not architecture.entity_v2:
        raise ValueError("Auxiliary masks require model.entity_v2")
    if settings.loss.coarse_mask and not architecture.coarse_masks:
        raise ValueError("coarse_mask loss needs model.coarse_masks=true")
    if settings.loss.mask_quality and not architecture.mask_quality:
        raise ValueError("mask_quality loss needs model.mask_quality=true")
    run_id = uuid4().hex
    if checkpoint is not None:
        previous_world = checkpoint.get("training_contract", {}).get("world_size", 1)
        if previous_world != world_size():
            raise ValueError(
                f"Resume with the original world size {previous_world}, got {world_size()}."
            )
        run_id = checkpoint.get("run_id", run_id)
        saved_architecture = checkpoint_model_config(architecture, checkpoint)
        if model_metadata(saved_architecture) != model_metadata(architecture):
            raise ValueError("Resume requires the same model architecture and action vocabulary.")
        if "training_contract" in checkpoint:
            previous_contract = _comparable_contract(checkpoint["training_contract"])
            current_contract = _comparable_contract(contract)
            if "optimization_protocol" not in previous_contract:
                current_contract.pop("optimization_protocol")
            if previous_contract != current_contract:
                raise ValueError("Resume requires the same training and evaluation protocol.")
        if (saved := checkpoint.get("anticipation")) is not None and (
            saved["excluded_actions"] != config.anticipation.excluded_actions
            or saved.get("namespaces", {}) != namespaces
        ):
            raise ValueError("Resume requires the same action supervision protocol.")

    if model is None:
        if (
            checkpoint is None
            and warm is None
            and architecture.backbone_checkpoint is None
            and (
                settings.backbone_warmup_epochs > 0
                if settings.backbone_warmup_epochs is not None
                else settings.freeze_backbone
            )
        ):
            warnings.warn(
                "Training will freeze a randomly initialized VGGT-Ω backbone.",
                stacklevel=2,
            )
        initial = (
            replace(architecture, backbone_checkpoint=None) if checkpoint or warm else architecture
        )
        model = _initialize_model(initial, settings.seed)
    elif hasattr(model, "config") and model_metadata(model.config) != model_metadata(architecture):
        raise ValueError(
            "The supplied model differs from the resolved architecture. Use build_model(config)."
        )
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"], strict=True)
    if warm is not None:
        missing, extra = model.load_state_dict(warm["model"], strict=False)
        allowed = (
            "entity_head.query_residual.",
            "entity_head.fusion.",
            "entity_head.patch_decoder.",
        )
        if architecture.mask_quality and not previous.mask_quality:
            allowed += ("entity_head.quality.",)
        if architecture.detail_ownership and not previous.detail_ownership:
            allowed += ("entity_head.rgb_detail.",)
            # Frame visibility replaces the old product with window existence.
            extra = [
                k
                for k in extra
                if k not in {"entity_head.present.weight", "entity_head.present.bias"}
            ]
        if architecture.geometry_ownership and not previous.geometry_ownership:
            allowed += ("entity_head.xyz_projection.",)
        if architecture.interaction_pointer and not previous.interaction_pointer:
            allowed += ("anticipation_head.pointer.",)
        if extra or any(not k.startswith(allowed) for k in missing):
            raise ValueError(f"Incompatible initialization weights: {missing}, {extra}")
        if not rank():
            print(
                f"Warm start {settings.initialize_from}, fresh optimizer, initialized {len(missing)} new tensors",
                flush=True,
            )
        del warm
    model.to(device)
    configure_backbone(model, settings, epoch=None)
    optimizer = build_optimizer(model, settings)
    if not rank() and settings.log_every:
        for group in optimizer.param_groups:
            print(
                f"{group['name']} parameters={sum(p.numel() for p in group['params']):,} lr={group['lr']:g}",
                flush=True,
            )
        print(
            f"accumulation={settings.accumulation_steps} checkpointing={settings.backbone_checkpointing} geometry_heads_frozen={settings.freeze_geometry_heads}",
            flush=True,
        )
    targets = {
        name: anticipation_targets(source, architecture, namespaces.get(name))
        for name, source in configs.items()
    }
    val_loaders = {
        name: build_dataloader(source, split="val")
        for name, source in configs.items()
        if source.data.source != "hoi4d" or source.data.sequences.get("val")
    }
    training_sources = {
        name: TrainingSource(
            train_loaders[name],
            targets[name],
            uses_memory(source),
            source.data.source == "hoi4d" and architecture.geometry.use_registered_depth,
            segmentation_supervised(source),
        )
        for name, source in configs.items()
    }
    train_batches = SourceBatches(training_sources, config.source_weights, settings.epoch_source)

    output_dir = Path(config.output_dir).expanduser()
    last_path, best_path = output_dir / "last.pt", output_dir / "best.pt"
    completed = optimizer_steps = 0
    best_score = best_checkpoint = None
    log: list[dict] = []
    pending_epoch = None
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
        completed, optimizer_steps = checkpoint["epoch"], checkpoint["optimizer_steps"]
        log = checkpoint["history"]
        pending_epoch = checkpoint.get("pending_epoch")
        if pending_epoch and pending_epoch["phase"] == "train" and not settings.save_every:
            raise ValueError("Keep training.save_every positive for mid-epoch resume.")
        if (
            Path(resume_from).expanduser().resolve().parent == output_dir.resolve()
            and best_path.is_file()
        ):
            best = load_checkpoint(best_path)
            if (
                best.get("run_id") == run_id
                and best["epoch"] <= completed
                and best["best_score"] == checkpoint["best_score"]
            ):
                best_score, best_checkpoint = best["best_score"], best_path
            del best
        del checkpoint
    if settings.epochs <= completed:
        raise ValueError(f"training.epochs must exceed the {completed} completed epochs.")

    if rank() == 0:
        with atomic_output(output_dir / "config.yaml") as pending:
            OmegaConf.save(OmegaConf.structured(config), pending, resolve=True)
        if settings.log_every:
            print(
                f"world_size={world_size()} batch_per_rank={config.loader.batch_size} "
                f"global_batch={world_size() * config.loader.batch_size}",
                flush=True,
            )
            for name, loader in train_loaders.items():
                print(
                    f"{name} train: {getattr(loader.dataset, 'coverage', {})}",
                    flush=True,
                )

    history = []
    validation = None
    validations = {}
    parallel = None

    previews = (
        Previews(output_dir, val_loaders, configs, device, config.evaluation, category_names)
        if settings.preview_every and rank() == 0
        else None
    )

    quick = None
    interval = int(os.getenv("E3A_QUICK_EVERY", "0"))
    sample_batches = int(os.getenv("E3A_QUICK_BATCHES", "8"))
    if interval < 0 or (interval and sample_batches < 1):
        raise ValueError("Invalid E3A_QUICK_EVERY or E3A_QUICK_BATCHES")
    if interval and val_loaders:
        if any(s.segment_actions or s.use_memory for s in training_sources.values()):
            raise ValueError("Fixed subset validation requires independent windows")
        quick = QuickValidation(
            val_loaders, targets, config.evaluation, device, interval, sample_batches, settings.seed
        )

    def make_state(finished):
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "run_id": run_id,
            "epoch": finished,
            "optimizer_steps": optimizer_steps,
            "best_score": best_score,
            "history": log,
            "visor_category_names": category_names,
            "model_config": model_metadata(architecture),
            "training_contract": contract,
        }
        if architecture.action_labels:
            state["anticipation"] = {
                "labels": architecture.action_labels,
                "horizon_sec": architecture.anticipation_horizon_sec,
                "excluded_actions": config.anticipation.excluded_actions,
                "namespaces": namespaces,
                "sources": sorted(
                    {source.data.source for source in configs.values() if action_supervised(source)}
                ),
            }
        return state

    def snapshot(partial=None, *, result=None):
        phase = "train" if result is None else "val"
        local = {"cpu": torch.get_rng_state()}
        if device.type == "cuda":
            local["cuda"] = torch.cuda.get_rng_state(device)
        states = [local]
        if world_size() > 1:
            states = [None] * world_size()
            torch.distributed.all_gather_object(states, local)
        if rank() == 0:
            state = make_state(epoch - 1)
            state["pending_epoch"] = {
                "phase": phase,
                "partial": partial,
                "rng": states,
                "result": asdict(result) if result is not None else None,
            }
            with atomic_output(last_path) as pending:
                torch.save(state, pending)
            step = partial["steps"] if partial else result.optimizer_steps
            print(
                f"\nSaved {last_path} epoch={epoch} step={step} resume={phase}",
                flush=True,
            )
        if world_size() > 1:
            torch.distributed.barrier()

    for epoch in range(completed + 1, settings.epochs + 1):
        torch.manual_seed(settings.seed + epoch + rank())
        for loader in train_loaders.values():
            sampler = getattr(loader, "batch_sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
        if rank() == 0 and settings.log_every:
            print(f"epoch={epoch}/{settings.epochs}", flush=True)
        configure_backbone(model, settings, epoch=epoch)
        # The reducer captures the set of trainable parameters at construction.
        if world_size() > 1 and (parallel is None or settings.backbone_warmup_epochs == epoch - 1):
            parallel = None
            parallel = parallel_loss(model, device)
        partial = None
        if pending_epoch:
            rng = pending_epoch["rng"][rank()]
            torch.set_rng_state(rng["cpu"])
            if device.type == "cuda" and "cuda" in rng:
                torch.cuda.set_rng_state(rng["cuda"], device)
            partial = pending_epoch["partial"]
            print(f"Resuming epoch {epoch} phase={pending_epoch['phase']}", flush=True)
        if pending_epoch and pending_epoch["phase"] == "val":
            result = EpochResult(**pending_epoch["result"])
        else:
            total = min(len(train_batches), settings.max_batches_per_epoch or len(train_batches))
            offset = sum(partial["source_steps"].values()) + partial["skipped"] if partial else 0
            progress = Progress(
                output_dir,
                epoch,
                settings.epochs,
                "train",
                total,
                settings.log_every,
                offset,
                sources=tuple(configs),
            )
            result = train_epoch(
                model,
                train_batches,
                optimizer,
                settings,
                device,
                anticipation_config=config.anticipation,
                memory_config=architecture.memory if architecture.memory.enabled else None,
                segmentation_config=config.segmentation,
                parallel=parallel,
                progress=progress,
                snapshot=snapshot,
                previews=previews,
                quick=quick,
                partial=partial,
            )
            if val_loaders:
                snapshot(result=result)
        pending_epoch = None
        if settings.require_visor_masks and not any(
            counts.get("mask_dice") or counts.get("mask_bce")
            for name, counts in result.source_loss_counts.items()
            if configs[name].data.source in {"epic_visor", "visor"}
        ):
            raise ValueError(
                "No supervised mask matches in this epoch. Check VISOR alignment or increase "
                "training.max_batches_per_epoch."
            )
        if (
            rank() == 0
            and any(source.data.epic_weak_grounding for source in configs.values())
            and not any(result.loss_counts.get(k) for k in ("future_target", "future_weak_target"))
        ):
            warnings.warn(
                "No EPIC target supervision in this epoch. Check noun names, aligned VISOR frames and EPIC_TARGETS.",
                stacklevel=2,
            )
        history.append(result)
        optimizer_steps += result.optimizer_steps
        validations = {
            name: evaluate(
                model,
                loader,
                config.evaluation,
                device,
                anticipation_targets=targets[name],
                use_memory=training_sources[name].use_memory,
                segment_actions=training_sources[name].segment_actions,
                progress=Progress(
                    output_dir,
                    epoch,
                    settings.epochs,
                    f"val/{name}",
                    min(len(loader), config.evaluation.max_batches or len(loader)),
                    settings.log_every,
                ),
            )
            for name, loader in val_loaders.items()
        }
        if rank() == 0 and settings.log_every and validations:
            validation_table(validations)
        validation = validations.get(primary)
        score = (
            _primary_score(validation, configs[primary], targets[primary]) if validation else None
        )
        if validation and validation.metrics.get("excluded_decode_windows"):
            score = None  # Incomplete validation cannot select the best checkpoint.
        improved = score is not None and (best_score is None or score > best_score)
        if improved:
            best_score = score
        log.append(
            {
                "epoch": epoch,
                **asdict(result),
                "validation": validation.metrics if validation is not None else None,
                "validations": {name: value.metrics for name, value in validations.items()},
            }
        )
        state = make_state(epoch)
        if improved:
            best_checkpoint = best_path
        if rank() == 0:
            with atomic_output(last_path) as pending:
                torch.save(state, pending)
            if improved:
                with atomic_output(best_path) as pending_best:
                    pending_best.unlink()
                    os.link(last_path, pending_best)
            with atomic_output(output_dir / "metrics.json") as pending:
                pending.write_text(
                    json.dumps(log, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
            if settings.log_every:
                print(
                    f"epoch={epoch} steps={optimizer_steps} validation_score={score} "
                    f"last={last_path}",
                    flush=True,
                )
        if world_size() > 1:
            torch.distributed.barrier()
    return TrainingResult(
        last_path,
        best_checkpoint,
        tuple(history),
        validation,
        optimizer_steps,
        validations,
    )


def _evaluate_split(config, split, model, checkpoint, source):
    if (model is None) == (checkpoint is None):
        raise ValueError("Provide exactly one of model or checkpoint.")
    configs = data_sources(config)
    name = source or config.selection_source or next(iter(configs))
    if name not in configs:
        raise ValueError(f"Unknown evaluation source: {name}.")
    architecture = config.model
    if model is None:
        saved = load_checkpoint(checkpoint)
        architecture = checkpoint_model_config(config.model, saved)
        if (metadata := saved.get("anticipation")) is not None:
            excluded = metadata["excluded_actions"]
            if (
                action_supervised(configs[name])
                and "sources" in metadata
                and configs[name].data.source not in metadata["sources"]
            ):
                raise ValueError("The checkpoint has no action supervision for this dataset.")
        else:
            excluded = config.anticipation.excluded_actions
        model = E3A(architecture)
        model.load_state_dict(saved["model"], strict=True)
        del saved
    else:
        architecture = getattr(model, "config", architecture)
        excluded = config.anticipation.excluded_actions

    source_config = replace(
        configs[name],
        model=architecture,
        anticipation=replace(config.anticipation, excluded_actions=excluded),
    )
    namespaced = any(
        label.startswith(("hoi4d/", "epic_visor/")) for label in architecture.action_labels
    )
    namespace = source_config.data.source if namespaced else None
    future_targets = anticipation_targets(source_config, architecture, namespace)
    segment_actions = segmentation_supervised(source_config)
    if segment_actions and not architecture.segmentation_labels:
        raise ValueError("This model has no action segmentation vocabulary.")
    loader = build_dataloader(source_config, split=split)
    device = _device(config)
    model.to(device)
    output = Path(config.output_dir).expanduser()
    if config.sources:
        output /= name
    path = output / "test_predictions.jsonl" if split == "test" else None
    return evaluate(
        model,
        loader,
        config.evaluation,
        device,
        path,
        anticipation_targets=future_targets,
        use_memory=uses_memory(source_config),
        segment_actions=segment_actions,
        progress=Progress(
            output,
            1,
            1,
            f"{split}/{name}",
            min(len(loader), config.evaluation.max_batches or len(loader)),
            config.training.log_every,
        )
        if split == "val"
        else None,
    )


def val(
    config: RunConfig,
    *,
    model: E3A | None = None,
    checkpoint: str | Path | None = None,
    source: str | None = None,
) -> EvaluationResult:
    return _evaluate_split(config, "val", model, checkpoint, source)


def test(
    config: RunConfig,
    *,
    model: E3A | None = None,
    checkpoint: str | Path | None = None,
    source: str | None = None,
) -> EvaluationResult:
    return _evaluate_split(config, "test", model, checkpoint, source)
