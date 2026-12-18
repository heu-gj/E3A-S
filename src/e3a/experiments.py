from dataclasses import replace
from itertools import product
from pathlib import Path

from torch.utils.data import DataLoader

from .config import DataConfig, ModelConfig, RunConfig
from .data import build_dataset
from .data.action_segmentation import hoi4d_segmentation_manifest, segmentation_supervised
from .data.anticipation import AnticipationTargets, training_action_labels


def data_sources(config: RunConfig) -> dict[str, RunConfig]:
    def with_manifest(data: DataConfig) -> DataConfig:
        manifest = hoi4d_segmentation_manifest(data)
        if manifest is None:
            return data
        return replace(
            data, sequences={split: list(rows) for split, rows in manifest.splits.items()}
        )

    if not config.sources:
        if config.source_weights or config.selection_source is not None:
            raise ValueError("source_weights and selection_source require named data sources.")
        return {config.data.source: replace(config, data=with_manifest(config.data))}
    if config.selection_source is not None and config.selection_source not in config.sources:
        raise ValueError("selection_source must match a configured source name.")
    if not all(
        name and Path(name).name == name and name not in {".", ".."} for name in config.sources
    ):
        raise ValueError("Source names must be nonempty path components.")
    types = {data.source for data in config.sources.values()}
    shares_visor_media = {"visor", "epic_visor"} <= types
    if shares_visor_media and any(
        data.source == "visor" and not data.hold_out_epic_eval for data in config.sources.values()
    ):
        raise ValueError("Hold out EPIC evaluation videos from VISOR when using both sources.")
    splits = {}
    sources = {name: with_manifest(data) for name, data in config.sources.items()}
    for data in sources.values():
        family = "egoexo" if data.source.startswith("egoexo_") else data.source
        for split, ids in data.sequences.items():
            for sequence in ids:
                key = family, sequence
                previous = splits.setdefault(key, split)
                if previous != split:
                    raise ValueError(f"{sequence} belongs to both {previous} and {split}.")
    return {
        name: replace(
            config,
            data=replace(data, epic_use_visor_train_only=True)
            if shares_visor_media and data.source == "epic_visor" and not data.epic_separate_visor
            else data,
        )
        for name, data in sources.items()
    }


def action_supervised(config: RunConfig) -> bool:
    supported = config.data.source in {"hoi4d", "epic_visor"}
    if config.data.supervise_actions and (not supported or not config.anticipation.enabled):
        raise ValueError(f"Action supervision is unavailable for {config.data.source}.")
    return config.anticipation.enabled and supported and config.data.supervise_actions is not False


def resolve_model_config(
    config: RunConfig, sources: dict[str, RunConfig], loaders: dict[str, DataLoader] | None = None
) -> tuple[ModelConfig, dict[str, str]]:
    action_sources = {name: source for name, source in sources.items() if action_supervised(source)}
    if config.anticipation.enabled and not action_sources:
        raise ValueError("Enable a data source with future action supervision.")
    namespaces = (
        {name: source.data.source for name, source in action_sources.items()}
        if (len({source.data.source for source in action_sources.values()}) > 1)
        else {}
    )
    labels = list(config.model.action_labels)
    nouns = list(config.model.noun_labels)
    epic = {
        name: loaders[name].dataset if loaders is not None else build_dataset(source, "train")
        for name, source in action_sources.items()
        if source.data.source == "epic_visor"
        and (
            not labels
            or config.anticipation.predict_nouns
            and not nouns
            or source.data.visor_auto_categories
        )
    }
    if action_sources and not labels:
        combined = set()
        for name, source in action_sources.items():
            local_labels = (
                epic[name].action_labels if name in epic else training_action_labels(source)
            )
            if not local_labels:
                raise ValueError(f"No training action labels found for {name}.")
            prefix = f"{namespaces[name]}/" if name in namespaces else ""
            combined.update(f"{prefix}{label}" for label in local_labels)
        labels = sorted(combined)
    if labels and not config.anticipation.enabled:
        raise ValueError("Model action labels require anticipation.enabled=true.")
    if config.anticipation.predict_nouns:
        if not any(source.data.source == "epic_visor" for source in action_sources.values()):
            raise ValueError("Noun supervision requires an EPIC-100 source with noun labels.")
        if not nouns:
            nouns = sorted({noun for dataset in epic.values() for noun in dataset.noun_labels})
            if not nouns:
                raise ValueError("No EPIC training noun labels found.")
    elif nouns:
        raise ValueError("Explicit noun labels require anticipation.predict_nouns=true.")
    seg_sources = [source for source in sources.values() if segmentation_supervised(source)]
    if config.segmentation.enabled and not seg_sources:
        raise ValueError("Enable a HOI4D source with action segmentation supervision.")
    seg_labels = tuple(config.model.segmentation_labels)
    for source in seg_sources:
        manifest = hoi4d_segmentation_manifest(source.data)
        if manifest is not None:
            if seg_labels and seg_labels != manifest.labels:
                raise ValueError(
                    "The segmentation vocabulary must follow the manifest class order."
                )
            seg_labels = manifest.labels
    if seg_sources and not seg_labels:
        seg_labels = tuple(
            sorted(
                {
                    label
                    for source in seg_sources
                    for label in training_action_labels(source, include_all=True)
                }
            )
        )
        if not seg_labels:
            raise ValueError("No labeled training actions found for action segmentation.")
    if seg_labels and not config.segmentation.enabled:
        raise ValueError("Segmentation labels require segmentation.enabled=true.")
    classes = config.model.entity_num_classes
    if any(source.data.visor_auto_categories for source in sources.values()):
        for name, source in sources.items():
            if not source.data.visor_auto_categories:
                continue
            if source.data.source not in {"epic_visor", "visor"}:
                raise ValueError("Automatic categories need VISOR training annotations.")
            dataset = loaders[name].dataset if loaders is not None else epic.get(name)
            if dataset is None:
                dataset = build_dataset(source, "train")
            classes = max(classes, dataset.category_count)
        if not 1 <= classes <= 4096:
            raise ValueError(f"Check VISOR class IDs: inferred {classes} categories.")
    architecture = replace(
        config.model,
        entity_num_classes=classes,
        action_labels=labels,
        noun_labels=nouns,
        segmentation_labels=list(seg_labels),
    )
    if any(
        not any(label.startswith(f"{namespace}/") for label in labels)
        for namespace in namespaces.values()
    ):
        raise ValueError(
            "Explicit action labels must use the dataset/verb namespace for each source."
        )
    return architecture, namespaces


def anticipation_targets(
    config: RunConfig, architecture: ModelConfig, namespace: str | None
) -> AnticipationTargets | None:
    if action_supervised(config):
        if not architecture.action_labels:
            raise ValueError("The model has no action vocabulary for this source.")
        if config.data.source == "epic_visor":
            labels = (
                [
                    label.split("/", 1)[1]
                    for label in architecture.action_labels
                    if label.startswith(f"{namespace}/")
                ]
                if namespace
                else architecture.action_labels
            )
            if not labels or not all(label.isascii() and label.isdecimal() for label in labels):
                raise ValueError("EPIC anticipation requires EPIC-100 numeric verb class IDs.")
            if config.anticipation.predict_nouns and not architecture.noun_labels:
                raise ValueError("The model has no EPIC noun prediction head.")
        return AnticipationTargets(
            config,
            tuple(architecture.action_labels),
            architecture.anticipation_horizon_sec,
            namespace=namespace,
            noun_labels=tuple(architecture.noun_labels)
            if config.anticipation.predict_nouns and config.data.source == "epic_visor"
            else (),
        )
    return None


def _temporal_source(data: DataConfig) -> bool:
    return data.source in {"hoi4d", "egoexo_relations"} and data.use_memory is not False


def _ablation_source(data: DataConfig, memory: bool) -> DataConfig:
    if _temporal_source(data):
        return replace(data, paired_windows=True, use_memory=memory)
    return data


def geometry_memory_ablation(config: RunConfig) -> dict[str, RunConfig]:
    """Keep episode sampling and auxiliary geometry training fixed across four arms."""
    data_sources = config.sources.values() if config.sources else (config.data,)
    if not any(_temporal_source(data) for data in data_sources):
        raise ValueError("A memory ablation needs at least one temporal data source.")
    runs = {}
    for geometry, memory in product((False, True), repeat=2):
        name = f"geometry_{int(geometry)}_memory_{int(memory)}"
        runs[name] = replace(
            config,
            data=_ablation_source(config.data, memory) if not config.sources else config.data,
            sources={key: _ablation_source(data, memory) for key, data in config.sources.items()},
            model=replace(
                config.model,
                memory=replace(config.model.memory, enabled=memory),
                entity_pair_bias=geometry and config.model.entity_pair_bias,
                forecast_pair_motion=geometry and config.model.forecast_pair_motion,
                geometry=replace(
                    config.model.geometry,
                    enabled=True,
                    use_hints=geometry,
                    align_windows=False,
                ),
            ),
            output_dir=Path(config.output_dir) / name,
        )
    return runs
