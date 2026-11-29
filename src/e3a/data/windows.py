from collections.abc import Iterator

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
    """Sample two ordered observations from the same recording as one episode."""

    def __init__(self, dataset, *, shared_context: bool = False, length: int = 2) -> None:
        if length < 2:
            raise ValueError("A temporal episode needs at least two windows.")
        self.dataset = dataset
        self.shared_context = shared_context
        next_window = dict(dataset.adjacent_window_pairs())
        self.episodes = []
        for start in next_window:
            indices = [start]
            while len(indices) < length and indices[-1] in next_window:
                indices.append(next_window[indices[-1]])
            if len(indices) == length:
                self.episodes.append(tuple(indices))
        if not self.episodes:
            raise ValueError(f"No recording contains {length} consecutive observation windows.")

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, index: int) -> tuple[dict, ...]:
        return tuple(self.dataset[window] for window in self.episodes[index])
