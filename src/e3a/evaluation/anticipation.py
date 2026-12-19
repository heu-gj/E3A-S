from collections import Counter
from dataclasses import dataclass, field

import torch
from torch import Tensor

from ..data.anticipation import FutureEvent
from ..data.entity_targets import EntityTargets
from ..models.heads.anticipation import future_log_joint
from .metrics import match_track_slots


@dataclass(frozen=True)
class Forecast:
    event_probability: float
    verb: str
    onset_sec: float
    target_slot: int | None
    grounded_verb: str
    grounded_onset_sec: float
    joint_probability: float
    top_verbs: tuple[str, ...] = ()
    top_nouns: tuple[str, ...] = ()
    top_actions: tuple[tuple[str, str], ...] = ()
    ranked_targets: tuple[int | None, ...] = ()


def decode_forecasts(
    outputs: dict[str, Tensor],
    labels: tuple[str, ...],
    verb_indices: tuple[int, ...] | None = None,
    noun_labels: tuple[str, ...] = (),
) -> list[Forecast]:
    joint = future_log_joint(outputs, verb_indices).exp()
    # Marginal target ranking is distinct from the joint (target, verb) argmax.
    # The scene option occupies a rank; masked hand slots cannot be recalled.
    target_scores = outputs["future_target_logits"].float()
    values, indices = target_scores.topk(min(5, target_scores.shape[-1]), dim=-1)
    ranked = indices.masked_fill(~values.isfinite() | (indices == joint.shape[1] - 1), -1)
    verb_probabilities = joint.sum(dim=1)
    verb_index = verb_probabilities.argmax(dim=1)
    joint_score, joint_index = joint.flatten(1).max(dim=1)
    windows = torch.arange(joint.shape[0], device=joint.device)
    num_actions = len(labels)
    slots, grounded_verbs = joint_index // num_actions, joint_index % num_actions
    times = outputs["future_onset_sec"].float()
    marginal_times = (joint * times).sum(dim=1) / verb_probabilities.clamp_min(1e-12)
    top_verbs = verb_probabilities.topk(
        min(5, len(verb_indices) if verb_indices is not None else num_actions), dim=1
    ).indices.tolist()
    top_nouns = top_actions = [[] for _ in top_verbs]
    if noun_labels:
        noun_probs = outputs["future_noun_logits"].float().softmax(dim=-1)
        noun_marginal = (joint.sum(dim=-1, keepdim=True) * noun_probs).sum(dim=1)
        action_probs = (joint.transpose(1, 2) @ noun_probs).flatten(1)
        top_nouns = noun_marginal.topk(min(5, len(noun_labels)), dim=1).indices.tolist()
        valid_verbs = len(verb_indices) if verb_indices is not None else num_actions
        top_actions = action_probs.topk(
            min(5, valid_verbs * len(noun_labels)), dim=1
        ).indices.tolist()
    return [
        Forecast(
            event_probability,
            labels[verb],
            onset,
            None if slot == joint.shape[1] - 1 else slot,
            labels[grounded_verb],
            joint_onset,
            joint_score,
            tuple(labels[index] for index in top),
            tuple(noun_labels[index] for index in nouns),
            tuple(
                (labels[index // len(noun_labels)], noun_labels[index % len(noun_labels)])
                for index in actions
            ),
            tuple(i if i >= 0 else None for i in ranking),
        )
        for (
            event_probability,
            verb,
            onset,
            slot,
            grounded_verb,
            joint_onset,
            joint_score,
            top,
            nouns,
            actions,
            ranking,
        ) in zip(
            outputs["future_event_logits"].float().sigmoid().tolist(),
            verb_index.tolist(),
            marginal_times[windows, verb_index].tolist(),
            slots.tolist(),
            grounded_verbs.tolist(),
            times[windows, slots, grounded_verbs].tolist(),
            joint_score.tolist(),
            top_verbs,
            top_nouns,
            top_actions,
            ranked.tolist(),
            strict=True,
        )
    ]


@dataclass
class AnticipationMetrics:
    events: int = 0
    event_hits: int = 0
    verbs: int = 0
    verb_hits: int = 0
    onsets: int = 0
    onset_error: float = 0.0
    grounded: int = 0
    grounded_hits: int = 0
    targets: int = 0
    target_hits: int = 0
    target_top1_hits: int = 0
    target_top5_hits: int = 0
    scene_hits: int = 0
    probe_examples: Counter = field(default_factory=Counter)
    object_hits: Counter = field(default_factory=Counter)
    shuffled_examples: Counter = field(default_factory=Counter)
    shuffled_hits: Counter = field(default_factory=Counter)
    paired_hits: Counter = field(default_factory=Counter)
    entropy_sum: float = 0.0
    scene_sum: float = 0.0

    verb_examples: Counter = field(default_factory=Counter)
    verb_top5_hits: Counter = field(default_factory=Counter)
    unseen_verbs: int = 0
    noun_examples: Counter = field(default_factory=Counter)
    noun_hits: Counter = field(default_factory=Counter)
    action_examples: Counter = field(default_factory=Counter)
    action_hits: Counter = field(default_factory=Counter)
    verified_multi_candidate: int = 0
    verified_multi_candidate_hits: int = 0
    verified_multi_candidate_joint_hits: int = 0
    verified_multi_candidate_matched: int = 0
    verified_multi_candidate_unlocalized: int = 0
    verified_visibility: dict[str, Counter] = field(default_factory=dict)

    def probe(self, event, forecast, no_scene, shuffled, stats):
        if not event.occurs or event.verb_label is None or event.noun_label is None:
            return
        pair = (event.verb_label, event.noun_label)
        self.probe_examples[pair] += 1
        self.scene_hits += int(stats[0])
        self.scene_sum += stats[1]
        self.entropy_sum += stats[2]
        self.object_hits[pair] += no_scene is not None and pair in no_scene.top_actions
        if shuffled is not None:
            self.shuffled_examples[pair] += 1
            self.shuffled_hits[pair] += pair in shuffled.top_actions
            self.paired_hits[pair] += pair in forecast.top_actions

    def update(
        self,
        forecast: Forecast,
        event: FutureEvent,
        labels: tuple[str, ...],
        masks: Tensor,
        targets: EntityTargets,
        threshold: float,
        track_slots: dict[int, int] | None = None,
        known_tracks: set[int] | None = None,
    ) -> None:
        predicts_event = not event.event_valid or forecast.event_probability >= 0.5
        if event.event_valid:
            self.events += 1
            self.event_hits += predicts_event == event.occurs
        if not event.occurs:
            return
        label = labels[event.verb_index] if event.verb_index is not None else None
        if event.onset_sec is not None:
            self.onsets += 1
            self.onset_error += abs(forecast.onset_sec - event.onset_sec)
        ground_truth = event.verb_label if event.verb_label is not None else label
        if ground_truth is not None:
            self.verb_examples[ground_truth] += 1
            self.verb_top5_hits[ground_truth] += ground_truth in (
                forecast.top_verbs or (forecast.verb,)
            )
            self.unseen_verbs += label is None
        if event.noun_label is not None:
            noun = event.noun_label
            self.noun_examples[noun] += 1
            self.noun_hits[noun] += noun in forecast.top_nouns
            if ground_truth is not None:
                action = (ground_truth, noun)
                self.action_examples[action] += 1
                self.action_hits[action] += action in forecast.top_actions
        if label is not None:
            self.verbs += 1
            self.verb_hits += forecast.verb == label
        if event.target_instance_id is None or event.weak_target:
            return
        tracks = torch.where(targets.instance_ids == event.target_instance_id)[0]
        observed_ids = (
            known_tracks if known_tracks is not None else set(targets.instance_ids.tolist())
        )
        verified = bool(event.candidate_instance_ids) and observed_ids.issuperset(
            event.candidate_instance_ids
        )
        if tracks.numel() or (
            known_tracks is not None and event.target_instance_id in known_tracks
        ):
            self.targets += 1
            if track_slots is None:
                track_slots = match_track_slots(masks, targets, threshold)
            expected_slot = track_slots.get(event.target_instance_id)
            target_hit = expected_slot is not None and forecast.target_slot == expected_slot
            self.target_hits += target_hit
            ranking = forecast.ranked_targets or (forecast.target_slot,)
            self.target_top1_hits += expected_slot is not None and expected_slot in ranking[:1]
            self.target_top5_hits += expected_slot is not None and expected_slot in ranking[:5]
            if verified:
                joint_hit = (
                    predicts_event
                    and target_hit
                    and label is not None
                    and forecast.grounded_verb == label
                )
                self.verified_multi_candidate += 1
                self.verified_multi_candidate_hits += target_hit
                self.verified_multi_candidate_matched += expected_slot is not None
                self.verified_multi_candidate_unlocalized += forecast.target_slot is None
                self.verified_multi_candidate_joint_hits += joint_hit
                if targets.available[-1]:
                    name = (
                        "visible_at_cutoff" if targets.visible[-1, tracks].any() else "earlier_only"
                    )
                    self.verified_visibility.setdefault(name, Counter()).update(
                        count=1,
                        target_accuracy=target_hit,
                        joint_accuracy=joint_hit,
                        match_coverage=expected_slot is not None,
                        unlocalized_rate=forecast.target_slot is None,
                    )
            if label is not None:
                self.grounded += 1
                self.grounded_hits += (
                    predicts_event and target_hit and forecast.grounded_verb == label
                )

    def compute(self) -> dict[str, int | float | None]:
        all_verbs = self.verbs + self.unseen_verbs
        n = sum(self.probe_examples.values())
        metrics = {
            "scene_top1_rate": self.scene_hits / n if n else None,
            "scene_mean_probability": self.scene_sum / n if n else None,
            "target_entropy_nats": self.entropy_sum / n if n else None,
            "object_only_action_r5": _macro_recall(self.probe_examples, self.object_hits),
            "paired_action_r5": _macro_recall(self.shuffled_examples, self.paired_hits),
            "shuffled_object_action_r5": _macro_recall(self.shuffled_examples, self.shuffled_hits),
            "shuffled_count": sum(self.shuffled_examples.values()),
            "future_event_count": self.events,
            "future_event_accuracy": self.event_hits / self.events if self.events else None,
            "future_verb_count": self.verbs,
            "future_verb_accuracy": self.verb_hits / self.verbs if self.verbs else None,
            "future_verb_accuracy_all": self.verb_hits / all_verbs if all_verbs else None,
            "future_verb_vocabulary_coverage": self.verbs / all_verbs if all_verbs else None,
            "future_verb_top5_macro_recall": _macro_recall(self.verb_examples, self.verb_top5_hits),
            "future_verb_eval_classes": len(self.verb_examples),
            "future_verb_unseen_count": self.unseen_verbs,
            "future_noun_count": sum(self.noun_examples.values()),
            "future_noun_top5_macro_recall": _macro_recall(self.noun_examples, self.noun_hits),
            "future_action_top5_macro_recall": _macro_recall(
                self.action_examples, self.action_hits
            ),
            "future_onset_count": self.onsets,
            "future_onset_mae_sec": self.onset_error / self.onsets if self.onsets else None,
            "future_target_count": self.targets,
            "future_target_recall_at_1": self.target_top1_hits / self.targets
            if self.targets
            else None,
            "future_target_recall_at_5": self.target_top5_hits / self.targets
            if self.targets
            else None,
            "future_target_accuracy": self.target_hits / self.targets if self.targets else None,
            "future_joint_count": self.grounded,
            "future_joint_accuracy": self.grounded_hits / self.grounded if self.grounded else None,
            "verified_multi_candidate_count": self.verified_multi_candidate,
            "verified_multi_candidate_match_coverage": (
                self.verified_multi_candidate_matched / self.verified_multi_candidate
                if self.verified_multi_candidate
                else None
            ),
            "verified_multi_candidate_unlocalized_rate": (
                self.verified_multi_candidate_unlocalized / self.verified_multi_candidate
                if self.verified_multi_candidate
                else None
            ),
            "verified_multi_candidate_target_accuracy": (
                self.verified_multi_candidate_hits / self.verified_multi_candidate
                if self.verified_multi_candidate
                else None
            ),
            "verified_multi_candidate_joint_accuracy": (
                self.verified_multi_candidate_joint_hits / self.verified_multi_candidate
                if self.verified_multi_candidate
                else None
            ),
        }
        for name in ("visible_at_cutoff", "earlier_only"):
            counts = self.verified_visibility.get(name, Counter())
            total = counts["count"]
            prefix = f"verified_multi_candidate_{name}"
            metrics[f"{prefix}_count"] = total
            for metric in (
                "target_accuracy",
                "joint_accuracy",
                "match_coverage",
                "unlocalized_rate",
            ):
                metrics[f"{prefix}_{metric}"] = counts[metric] / total if total else None
        return metrics


def _macro_recall(examples: Counter, hits: Counter) -> float | None:
    return (
        sum(hits[label] / count for label, count in examples.items()) / len(examples)
        if examples
        else None
    )
