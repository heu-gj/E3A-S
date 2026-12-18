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

    def __init__(
        self, sources: dict[str, TrainingSource], weights: dict[str, int], epoch_source=None
    ) -> None:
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
        if epoch_source is not None:
            if epoch_source not in sources:
                raise ValueError("Unknown epoch_source")
            # Count the schedule through the last batch of the anchor dataset.
            goal = len(sources[epoch_source].loader)
            cycles, rest = divmod(goal, self.weights[epoch_source])
            self.batches = cycles * sum(self.weights.values())
            credit = dict.fromkeys(sources, 0)
            while rest:
                for name in credit:
                    credit[name] += self.weights[name]
                name = max(credit, key=credit.get)
                credit[name] -= sum(self.weights.values())
                self.batches += 1
                rest -= int(name == epoch_source)

    def __len__(self) -> int:
        return self.batches

    def __iter__(self) -> Iterator[tuple[str, TrainingSource, object]]:
        yield from self.from_batch(0)

    def from_batch(self, offset):
        # Replay the schedule and sampler indices only, without decoding earlier windows.
        credit = dict.fromkeys(self.sources, 0)
        total = sum(self.weights.values())
        streams = {}
        pending = dict.fromkeys(self.sources, 0)
        for index in range(self.batches):
            for name in credit:
                credit[name] += self.weights[name]
            name = max(credit, key=credit.get)
            credit[name] -= total
            source = self.sources[name]
            if index < offset:
                pending[name] += 1
                continue
            if name not in streams:
                sampler = getattr(source.loader, "batch_sampler", None)
                if hasattr(sampler, "skip_once"):
                    cycles, offset_in_cycle = divmod(pending[name], len(source.loader))
                    for _ in range(cycles):
                        for _batch in sampler:
                            pass
                    sampler.skip_once = offset_in_cycle
                    streams[name] = iter(source.loader)
                else:
                    streams[name] = iter(source.loader)
                    for _ in range(pending[name]):
                        try:
                            next(streams[name])
                        except StopIteration:
                            streams[name] = iter(source.loader)
                            next(streams[name])
            try:
                batch = next(streams[name])
            except StopIteration:
                streams[name] = iter(source.loader)
                batch = next(streams[name])
            yield name, source, batch
