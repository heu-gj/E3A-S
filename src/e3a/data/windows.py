from collections.abc import Iterator

import torch
from torch.utils.data import Dataset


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
        self, dataset, *, shared_context: bool = False, length: int = 2, include_short: bool = False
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


class EpisodeBatchSampler:
    """Batch episodes of equal length so every element has real observations."""

    def __init__(self, dataset: PairedWindows, batch_size: int, *, shuffle: bool) -> None:
        if batch_size < 1:
            raise ValueError("Batch size must be positive.")
        self.groups: dict[int, list[int]] = {}
        for index, episode in enumerate(dataset.episodes):
            self.groups.setdefault(len(episode), []).append(index)
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self) -> Iterator[list[int]]:
        batches = []
        for indices in self.groups.values():
            if self.shuffle:
                indices = [indices[i] for i in torch.randperm(len(indices)).tolist()]
            batches.extend(
                indices[start : start + self.batch_size]
                for start in range(0, len(indices), self.batch_size)
            )
        order = torch.randperm(len(batches)).tolist() if self.shuffle else range(len(batches))
        yield from (batches[index] for index in order)

    def __len__(self) -> int:
        return sum(
            (len(group) + self.batch_size - 1) // self.batch_size for group in self.groups.values()
        )
