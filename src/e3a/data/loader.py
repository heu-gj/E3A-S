from typing import Literal

from torch.utils.data import DataLoader, Dataset

from ..config import RunConfig
from .collate import collate_window_pairs, collate_windows
from .datasets import HOI4DDataset
from .datasets.egoexo import EgoExoRelationsDataset
from .datasets.visor import VISORDataset
from .windows import PairedWindows


def uses_memory(config: RunConfig) -> bool:
    data = config.data
    single_window = data.source in {"visor", "epic_visor", "egoexo_correspondence"}
    if data.use_memory is True and (single_window or not config.model.memory.enabled):
        raise ValueError("This source or model cannot run persistent memory.")
    return config.model.memory.enabled and not single_window and data.use_memory is not False


def build_dataset(config: RunConfig, split: str) -> Dataset:
    data = config.data
    if data.root is None:
        raise ValueError("Set config.data.root to the dataset directory.")
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown data split: {split!r}")
    sequence_ids = data.sequences.get(split, [])
    if len(sequence_ids) != len(set(sequence_ids)):
        raise ValueError(f"Duplicate sequence IDs in the {split} split.")
    if data.source == "hoi4d" and not sequence_ids:
        raise ValueError(f"Provide HOI4D sequence IDs in config.data.sequences[{split!r}].")
    for other_split, other_ids in data.sequences.items():
        if split != other_split and (overlap := set(sequence_ids).intersection(other_ids)):
            raise ValueError(f"Splits {split!r} and {other_split!r} overlap: {sorted(overlap)}")

    if data.image_size is not None and (len(data.image_size) != 2 or min(data.image_size) < 1):
        raise ValueError("image_size must contain a positive (height, width).")
    if min(data.frames_per_window, data.frame_stride, data.window_stride) < 1:
        raise ValueError("Window length and strides must be positive.")
    if data.source != "hoi4d" and (data.include_depth or data.target_annotations is not None):
        raise ValueError("Registered depth and verified target links use the HOI4D format.")
    if data.source in {"visor", "epic_visor"}:
        if data.paired_windows:
            raise ValueError("VISOR manual masks supply frame-level instances for E3A.")
        return VISORDataset(data, split, sequence_ids)
    if data.source == "egoexo_correspondence" and data.paired_windows:
        raise ValueError("Synchronized camera views are grouped within one observation window.")
    if data.source in {"egoexo_relations", "egoexo_correspondence"}:
        return EgoExoRelationsDataset(data, split, sequence_ids)
    if data.source != "hoi4d":
        raise ValueError(f"Unknown dataset source: {data.source!r}")
    if config.model.geometry.use_registered_depth and not data.include_depth:
        raise ValueError("Registered geometry supervision requires HOI4D depth input.")
    return HOI4DDataset(
        data.root,
        sequence_ids,
        frames_per_window=data.frames_per_window,
        frame_stride=data.frame_stride,
        window_stride=data.window_stride,
        image_size=data.image_size,
        include_depth=data.include_depth,
        exhaustive_motion_masks=data.exhaustive_motion_masks,
    )


def build_dataloader(
    config: RunConfig, *, split: Literal["train", "val", "test"] = "train"
) -> DataLoader:
    memory = uses_memory(config)
    paired = memory or config.data.paired_windows
    if memory and config.model.geometry.align_windows:
        data = config.data
        if (
            data.window_stride % data.frame_stride
            or data.window_stride // data.frame_stride >= data.frames_per_window
        ):
            raise ValueError("Window alignment needs shared sampled frames. Reduce window_stride.")
    dataset = build_dataset(config, split)
    return DataLoader(
        PairedWindows(
            dataset,
            shared_context=config.data.paired_windows,
            length=config.data.episode_windows,
        )
        if paired
        else dataset,
        batch_size=config.loader.batch_size,
        shuffle=split == "train",
        num_workers=config.loader.num_workers,
        pin_memory=config.loader.pin_memory,
        collate_fn=collate_window_pairs if paired else collate_windows,
    )
