from collections.abc import Iterator
from itertools import islice

import torch
from torch.utils.data import BatchSampler, Dataset, RandomSampler, SequentialSampler

from ..distributed import rank, world_size


def sample_observation_windows(
    num_frames: int, *, frames_per_window: int, frame_stride: int, window_stride: int
) -> Iterator[range]:
    """Yield complete windows and align the final window to the last source frame."""
    if min(frames_per_window, frame_stride, window_stride) < 1:
        raise ValueError("Window length and strides must be positive.")

    span = (frames_per_window - 1) * frame_stride + 1
    last_start = num_frames - span
    if last_start < 0:
        return

    for start in range(0, last_start + 1, window_stride):
        yield range(start, start + span, frame_stride)
    if last_start % window_stride:
        yield range(last_start, num_frames, frame_stride)


class PairedWindows(Dataset):
    """Sample ordered windows from the same recording as one episode."""

    def __init__(
        self,
        dataset,
        *,
        shared_context: bool = False,
        length: int = 2,
        include_short: bool = False,
    ) -> None:
        if length < 2:
            raise ValueError("A temporal episode needs at least two windows.")
        self.dataset = dataset
        self.shared_context = shared_context
        next_window = dict(dataset.adjacent_window_pairs())
        starts = set(range(len(dataset))) - set(next_window.values()) if include_short else set()
        self.episodes = []
        for start in sorted(next_window.keys() | starts):
            indices = [start]
            while len(indices) < length and indices[-1] in next_window:
                indices.append(next_window[indices[-1]])
            if len(indices) == length or start in starts:
                self.episodes.append(tuple(indices))
        if not self.episodes:
            raise ValueError(f"No recording contains {length} consecutive observation windows.")

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, index: int) -> tuple[dict, ...]:
        return tuple(self.dataset[window] for window in self.episodes[index])


class GroupedBatchSampler:
    """Form homogeneous batches before shuffling and assigning them to ranks."""

    def __init__(
        self,
        keys,
        batch_size: int,
        *,
        shuffle: bool,
        generator: torch.Generator | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")
        self.groups = {}
        for index, key in enumerate(keys):
            self.groups.setdefault(key, []).append(index)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.generator = generator

    def __iter__(self) -> Iterator[list[int]]:
        batches = []
        for indices in self.groups.values():
            if self.shuffle:
                indices = [
                    indices[i]
                    for i in torch.randperm(len(indices), generator=self.generator).tolist()
                ]
            batches.extend(
                indices[start : start + self.batch_size]
                for start in range(0, len(indices), self.batch_size)
            )
        order = (
            torch.randperm(len(batches), generator=self.generator).tolist()
            if self.shuffle
            else range(len(batches))
        )
        yield from (batches[index] for index in order)

    def __len__(self) -> int:
        return sum(
            (len(group) + self.batch_size - 1) // self.batch_size for group in self.groups.values()
        )


class EpisodeBatchSampler(GroupedBatchSampler):
    def __init__(self, dataset: PairedWindows, batch_size: int, *, shuffle: bool, generator=None):
        super().__init__(
            map(len, dataset.episodes), batch_size, shuffle=shuffle, generator=generator
        )


class RankBatches:
    """Stride through the same global batches. Empty tail slots participate only in training."""

    def __init__(self, dataset, batch_size, *, train, seed, episodes=False, limit=None):
        self.rank = rank()
        self.world = world_size()
        self.train = train
        self.seed = seed
        self.generator = torch.Generator()
        if getattr(dataset, "bucket_sizes", None) is not None:
            self.batches = GroupedBatchSampler(
                dataset.bucket_sizes,
                batch_size,
                shuffle=train,
                generator=self.generator,
            )
        elif episodes:
            self.batches = EpisodeBatchSampler(
                dataset, batch_size, shuffle=train, generator=self.generator
            )
        else:
            sampler = (
                RandomSampler(dataset, generator=self.generator)
                if train
                else SequentialSampler(dataset)
            )
            self.batches = BatchSampler(sampler, batch_size, drop_last=False)
        self.set_epoch(0)
        self.total = len(self.batches)
        if limit is not None:
            self.total = min(self.total, limit)

    def set_epoch(self, epoch):
        self.skip_once = 0
        self.generator.manual_seed(self.seed + epoch)

    def __len__(self):
        start = 0 if self.train else self.rank
        return len(range(start, self.total, self.world))

    def __iter__(self):
        skip, self.skip_once = self.skip_once, 0
        yield from islice(self._rank_batches(), skip, None)

    def _rank_batches(self):
        yield from islice(self.batches, self.rank, self.total, self.world)
        if self.train and self.total % self.world and self.rank >= self.total % self.world:
            yield []
