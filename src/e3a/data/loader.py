from typing import Literal

from torch import Generator
from torch.utils.data import DataLoader, Dataset

from ..config import RunConfig
from ..distributed import world_size
from .action_segmentation import hoi4d_segmentation_manifest, segmentation_supervised
from .collate import collate_window_pairs, collate_windows
from .datasets import HOI4DDataset
from .datasets.egoexo import EgoExoRelationsDataset
from .datasets.visor import VISORDataset
from .windows import EpisodeBatchSampler, PairedWindows, RankBatches


def uses_memory(config: RunConfig) -> bool:
    data = config.data
    single_window = data.source in {
        "visor",
        "epic_visor",
        "entityseg",
        "egoexo_correspondence",
    }
    if data.use_memory is True and (single_window or not config.model.memory.enabled):
        raise ValueError("This source or model cannot run persistent memory.")
    return config.model.memory.enabled and not single_window and data.use_memory is not False


def build_dataset(config: RunConfig, split: str) -> Dataset:
    data = config.data
    if data.epic_rgb_root is not None and data.source != "epic_visor":
        raise ValueError("epic_rgb_root only applies to epic_visor.")
    if data.root is None and data.epic_rgb_root is None:
        raise ValueError("Set config.data.root to the dataset directory.")
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown data split: {split!r}")
    manifest = hoi4d_segmentation_manifest(data)
    splits = (
        data.sequences
        if manifest is None
        else {name: list(recordings) for name, recordings in manifest.splits.items()}
    )
    sequence_ids = splits.get(split, [])
    if len(sequence_ids) != len(set(sequence_ids)):
        raise ValueError(f"Duplicate sequence IDs in the {split} split.")
    if data.source == "hoi4d" and not sequence_ids:
        raise ValueError(f"Provide HOI4D sequence IDs in config.data.sequences[{split!r}].")
    for other_split, other_ids in splits.items():
        if split != other_split and (overlap := set(sequence_ids).intersection(other_ids)):
            raise ValueError(f"Splits {split!r} and {other_split!r} overlap: {sorted(overlap)}")

    if data.image_size is not None and (len(data.image_size) != 2 or min(data.image_size) < 1):
        raise ValueError("image_size must contain a positive (height, width).")
    if min(data.frames_per_window, data.frame_stride, data.window_stride) < 1:
        raise ValueError("Window length and strides must be positive.")
    if data.source != "hoi4d" and data.include_depth:
        raise ValueError("Registered depth requires HOI4D.")
    if data.source not in {"hoi4d", "epic_visor"} and data.target_annotations is not None:
        raise ValueError("Verified targets require HOI4D or EPIC VISOR.")
    if data.entityseg_buckets and data.source != "entityseg":
        raise ValueError("Aspect buckets are only available for EntitySeg")
    if data.source == "entityseg":
        from .datasets.entityseg import EntitySegDataset

        if sequence_ids or data.frames_per_window != 1 or data.paired_windows:
            raise ValueError("EntitySeg uses the original splits and single images.")
        return EntitySegDataset(data.root, split, data.image_size, buckets=data.entityseg_buckets)
    if data.source in {"visor", "epic_visor"}:
        if data.paired_windows:
            raise ValueError("VISOR manual masks supply frame-level instances for E3A.")
        return VISORDataset(
            data,
            split,
            sequence_ids,
            separate_hands=bool(config.model.num_hand_queries),
        )
    if data.source == "egoexo_correspondence" and data.paired_windows:
        raise ValueError("Synchronized camera views are grouped within one observation window.")
    if data.source in {"egoexo_relations", "egoexo_correspondence"}:
        return EgoExoRelationsDataset(data, split, sequence_ids)
    if data.source != "hoi4d":
        raise ValueError(f"Unknown dataset source: {data.source!r}")
    if config.model.geometry.use_registered_depth and not data.include_depth:
        raise ValueError("Registered geometry supervision requires HOI4D depth input.")
    segment_actions = segmentation_supervised(config)
    if (
        segment_actions
        and manifest is not None
        and (
            config.model.segmentation_labels
            and tuple(config.model.segmentation_labels) != manifest.labels
        )
    ):
        raise ValueError("The action segmentation class order differs from the manifest.")
    return HOI4DDataset(
        data.root,
        sequence_ids,
        frames_per_window=data.frames_per_window,
        frame_stride=data.frame_stride,
        window_stride=data.window_stride,
        image_size=data.image_size,
        include_depth=data.include_depth,
        exhaustive_motion_masks=data.exhaustive_motion_masks,
        segment_actions=segment_actions,
        segmentation_recordings=manifest.splits[split] if manifest is not None else None,
        segmentation_official=bool(manifest is not None and manifest.official),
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
    batch_size = config.loader.batch_size
    shuffle = split == "train"
    batching = {"batch_size": batch_size, "shuffle": shuffle}
    include_short = paired and segmentation_supervised(config)
    if paired:
        dataset = PairedWindows(
            dataset,
            shared_context=config.data.paired_windows,
            length=config.data.episode_windows,
            include_short=include_short,
        )
        if include_short:
            batching = {"batch_sampler": EpisodeBatchSampler(dataset, batch_size, shuffle=shuffle)}
    # Segment metrics require complete recordings. Test export retains dataset order.
    if (
        (shuffle and config.training.save_every)
        or config.data.entityseg_buckets
        or (
            world_size() > 1
            and (shuffle or (split == "val" and not segmentation_supervised(config)))
        )
    ):
        batching = {
            "batch_sampler": RankBatches(
                dataset,
                batch_size,
                train=shuffle,
                seed=config.training.seed,
                episodes=paired and include_short,
                limit=None if shuffle else config.evaluation.max_batches,
            )
        }
    if shuffle and config.training.save_every:
        # Reopening a loader on resume must not advance model RNG.
        batching["generator"] = Generator().manual_seed(config.training.seed)
    # Forking a worker after CUDA/NCCL initialization can deadlock in the decoder.
    if config.loader.num_workers and world_size() > 1:
        batching.update(multiprocessing_context="spawn", persistent_workers=shuffle)
    return DataLoader(
        dataset,
        num_workers=config.loader.num_workers,
        pin_memory=config.loader.pin_memory,
        collate_fn=collate_window_pairs if paired else collate_windows,
        **batching,
    )
