import json
import math
from dataclasses import dataclass
from pathlib import Path

from ..config import RunConfig
from .datasets.hoi4d_annotations import read_action_segments
from .loader import build_dataset


@dataclass(frozen=True)
class FutureEvent:
    occurs: bool
    verb_index: int | None = None
    onset_sec: float | None = None
    target_instance_id: int | None = None
    event_valid: bool = True
    verb_label: str | None = None
    candidate_instance_ids: tuple[int, ...] = ()
    noun_index: int | None = None
    noun_label: str | None = None
    weak_target: bool = False


def training_action_labels(config: RunConfig, *, include_all: bool = False) -> list[str]:
    if config.data.source == "epic_visor":
        return sorted(build_dataset(config, "train").action_labels)
    if config.data.source != "hoi4d":
        return []
    if config.data.root is None:
        raise ValueError("Set the HOI4D root before preparing the action vocabulary.")
    root = Path(config.data.root).expanduser()
    if (root / "extracted").is_dir():
        root /= "extracted"
    annotations = root / "annotations/HOI4D_annotations"
    excluded = (
        set()
        if include_all
        else {label.strip().casefold() for label in config.anticipation.excluded_actions}
    )
    return sorted(
        {
            segment.label.casefold()
            for sequence in config.data.sequences.get("train", [])
            for segment in read_action_segments(annotations / sequence / "action/color.json") or ()
            if segment.label.casefold() not in excluded
        }
    )


class AnticipationTargets:
    """Resolve window labels from source events and separately verified instance links."""

    def __init__(
        self,
        config: RunConfig,
        action_labels: tuple[str, ...],
        horizon_sec: float,
        *,
        namespace: str | None = None,
        noun_labels: tuple[str, ...] = (),
    ) -> None:
        self.verbs = {label: index for index, label in enumerate(action_labels)}
        self.namespace = namespace
        self.nouns = {label: index for index, label in enumerate(noun_labels)}
        prefix = f"{namespace}/" if namespace else ""
        self.valid_indices = tuple(
            index for label, index in self.verbs.items() if label.startswith(prefix)
        )
        if not self.valid_indices:
            raise ValueError(f"No action vocabulary entries for {namespace or config.data.source}.")
        self.horizon_sec = horizon_sec
        self.sparse_epic = config.data.source == "epic_visor"
        self.excluded = {label.strip().casefold() for label in config.anticipation.excluded_actions}
        self.links: dict[tuple[str, float, str], tuple[int, tuple[int, ...]]] = {}
        if config.data.target_annotations is not None and not self.sparse_epic:
            path = Path(config.data.target_annotations).expanduser()
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                key = (
                    record["sequence_id"],
                    float(record["event_start_sec"]),
                    record["verb"].strip().casefold(),
                )
                instance = record["target_instance_id"]
                candidates = record.get("candidate_instance_ids", [])
                if (
                    key in self.links
                    or not math.isfinite(key[1])
                    or type(instance) is not int
                    or instance < 1
                    or not isinstance(candidates, list)
                    or any(type(candidate) is not int or candidate < 1 for candidate in candidates)
                    or len(set(candidates)) != len(candidates)
                    or (candidates and (len(candidates) < 2 or instance not in candidates))
                ):
                    raise ValueError(
                        f"Invalid or duplicate target instance link in {path}: {record}"
                    )
                self.links[key] = instance, tuple(candidates)

    def label(self, verb: str) -> str:
        return f"{self.namespace}/{verb}" if self.namespace is not None else verb

    def __call__(self, batch: dict) -> list[FutureEvent | None]:
        annotations = batch["annotations"]
        events = []
        for index, cutoff in enumerate(batch["cutoff_sec"].tolist()):
            segments = annotations["action_segments"][index]
            if segments is None:
                events.append(None)
                continue
            if self.sparse_epic:
                label = self.label(segments[0].label.casefold())
                noun = segments[0].noun if self.nouns else None
                target = (
                    int(annotations["grounding_id"][index]) if "grounding_id" in annotations else -1
                )
                weak = target > 0 and bool(annotations["weak_grounding"][index])
                events.append(
                    FutureEvent(
                        True,
                        self.verbs.get(label),
                        event_valid=False,
                        target_instance_id=target if target > 0 else None,
                        weak_target=weak,
                        verb_label=label,
                        noun_index=self.nouns.get(noun),
                        noun_label=noun,
                    )
                )
                continue

            end = cutoff + self.horizon_sec
            upcoming = next(
                (
                    segment
                    for segment in segments
                    if cutoff < segment.start_sec <= end
                    and segment.label.casefold() not in self.excluded
                ),
                None,
            )
            if upcoming is None:
                covered = annotations["action_coverage_end_sec"][index].item() >= end
                events.append(FutureEvent(False) if covered else None)
                continue

            label = upcoming.label.casefold()
            link = (batch["sequence_id"][index], upcoming.start_sec, label)
            instance, candidates = self.links.get(link, (None, ()))
            label = self.label(label)
            events.append(
                FutureEvent(
                    True,
                    self.verbs.get(label),
                    upcoming.start_sec - cutoff,
                    instance,
                    verb_label=label,
                    candidate_instance_ids=candidates,
                )
            )
        return events
