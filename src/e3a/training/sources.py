from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from ..data.anticipation import AnticipationTargets


@dataclass(frozen=True)
class TrainingSource:
    loader: Iterable
    targets: AnticipationTargets | None
    use_memory: bool | None
    registered_depth: bool | None
    segment_actions: bool = False


class SourceBatches:
    """Yield one homogeneous batch at a time with a deterministic weighted schedule."""

    def __init__(self, sources: dict[str, TrainingSource], weights: dict[str, int]) -> None:
        self.sources = sources
        if set(weights).difference(sources):
            raise ValueError("source_weights contains unknown training sources.")
        self.weights = {name: weights.get(name, 1) for name in sources}
        if not all(type(weight) is int and weight > 0 for weight in self.weights.values()):
            raise ValueError("Every source weight must be a positive integer.")
        lengths = [len(source.loader) for source in sources.values()]
        if not all(lengths):
            raise ValueError("Each training source must contain a batch.")
        self.batches = sum(lengths)

    def __len__(self) -> int:
        return self.batches

    def __iter__(self) -> Iterator[tuple[str, TrainingSource, object]]:
        credit = dict.fromkeys(self.sources, 0)
        total = sum(self.weights.values())
        streams = {}
        for _ in range(self.batches):
            for name in credit:
                credit[name] += self.weights[name]
            name = max(credit, key=credit.get)
            credit[name] -= total
            source = self.sources[name]
            if name not in streams:
                streams[name] = iter(source.loader)
            try:
                batch = next(streams[name])
            except StopIteration:
                streams[name] = iter(source.loader)
                batch = next(streams[name])
            yield name, source, batch
