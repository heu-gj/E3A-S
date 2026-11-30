import json
from dataclasses import replace

import torch

from e3a.config import AnticipationConfig, EntityLossConfig, EvaluationConfig, RunConfig
from e3a.data.anticipation import AnticipationTargets, FutureEvent
from e3a.data.datasets.hoi4d_annotations import ActionSegment
from e3a.data.entity_targets import build_entity_targets
from e3a.evaluation.anticipation import AnticipationMetrics, decode_forecasts
from e3a.evaluation.loop import evaluate
from e3a.models.episode import forecast_slot_valid, remember_frame_ids
from e3a.training.losses import compute_entity_loss


def test_cutoff_coverage_and_verified_target_link(tmp_path):
    path = tmp_path / "targets.jsonl"
    path.write_text(
        json.dumps(
            {"sequence_id": "a", "event_start_sec": 2.0, "verb": "Grasp", "target_instance_id": 7}
        )
        + "\n"
    )
    config = RunConfig()
    config.data.target_annotations = path
    resolve = AnticipationTargets(config, ("grasp",), horizon_sec=1.0)
    events = (ActionSegment("Stop", 1.1, 1.2), ActionSegment("Grasp", 2.0, 2.5))
    labels = resolve(
        {
            "sequence_id": ["a", "a", "a", "a", "a"],
            "cutoff_sec": torch.tensor([1.0, 2.0, 2.0, 1.0, 1.0]),
            "annotations": {
                "action_segments": [
                    events,
                    events,
                    events,
                    None,
                    (ActionSegment("Push", 1.5, 1.9),),
                ],
                "action_coverage_end_sec": torch.tensor([3.0, 3.0, 2.9, 3.0, 3.0]),
            },
        }
    )
    assert labels == [
        FutureEvent(True, 0, 1.0, 7, verb_label="grasp"),
        FutureEvent(False),
        None,
        None,
        FutureEvent(True, None, 0.5, verb_label="push"),
    ]


def test_joint_loss_and_metric_use_the_verified_instance_slot():
    instances = torch.tensor([[[[7, 0], [0, 0]]]])
    annotations = {
        "instance_map": instances,
        "pixel_valid": instances >= 0,
        "mask_available": torch.ones((1, 1), dtype=torch.bool),
    }
    predictions = {
        "mask_logits": torch.tensor([[[[[-8.0, -8], [-8, -8]], [[8.0, -8], [-8, -8]]]]]),
        "boxes_cxcywh": torch.tensor([[[[0.75, 0.75, 0.5, 0.5], [0.25, 0.25, 0.5, 0.5]]]]),
        "visibility_logits": torch.ones((1, 1, 2)),
        "future_event_logits": torch.tensor([3.0]),
        "future_target_logits": torch.tensor([[0.0, 4.0, 0.0]], requires_grad=True),
        "future_verb_logits": torch.tensor([[[0.0, 0], [0.0, 3], [0.0, 0]]]),
        "future_onset_sec": torch.full((1, 3, 2), 0.5),
    }
    event = FutureEvent(True, 1, 0.5, 7)
    loss = compute_entity_loss(
        predictions,
        annotations,
        EntityLossConfig(),
        future_events=[event],
        future_config=AnticipationConfig(),
    )
    assert loss.future_counts == {
        "future_event": 1,
        "future_target": 1,
        "future_verb": 1,
        "future_onset": 1,
    }
    loss.total.backward()
    assert predictions["future_target_logits"].grad[0, 1] < 0
    labels = ("push", "grasp")
    forecast = decode_forecasts(predictions, labels)[0]
    metrics = AnticipationMetrics()
    metrics.update(
        forecast,
        event,
        labels,
        predictions["mask_logits"][0] > 0,
        build_entity_targets(annotations, 0, torch.device("cpu")),
        0.5,
    )
    assert metrics.compute()["future_joint_accuracy"] == 1
    metrics.update(
        forecast,
        FutureEvent(True, verb_label="unseen"),
        labels,
        predictions["mask_logits"][0] > 0,
        build_entity_targets(annotations, 0, torch.device("cpu")),
        0.5,
    )
    coverage = metrics.compute()
    assert coverage["future_verb_accuracy"] == 1.0
    assert (
        coverage["future_verb_accuracy_all"] == coverage["future_verb_vocabulary_coverage"] == 0.5
    )

    verified = AnticipationMetrics()
    verified.update(
        forecast,
        replace(event, candidate_instance_ids=(7, 12)),
        labels,
        predictions["mask_logits"][0] > 0,
        build_entity_targets(annotations, 0, torch.device("cpu")),
        0.5,
        track_slots={7: 1},
        known_tracks={7, 12},
    )
    assert verified.compute()["verified_multi_candidate_joint_accuracy"] == 1

    unknown = compute_entity_loss(
        predictions,
        annotations,
        EntityLossConfig(),
        future_events=[FutureEvent(True, 1, 0.5, 99)],
        future_config=AnticipationConfig(),
    )
    assert "future_target" not in unknown.future_counts
    assert unknown.future_counts["future_verb"] == 1


def test_grounding_matches_an_eligible_slot_after_id_reuse():
    instances = torch.tensor([[[[7, 0], [0, 0]]]])
    predictions = {
        "mask_logits": torch.tensor([[[[[8.0, -8.0], [-8.0, -8.0]], [[4.0, -4.0], [-4.0, -4.0]]]]]),
        "boxes_cxcywh": torch.tensor([[[[0.25, 0.25, 0.5, 0.5], [0.25, 0.25, 0.5, 0.5]]]]),
        "visibility_logits": torch.ones(1, 1, 2),
        "future_event_logits": torch.zeros(1),
        "future_target_logits": torch.zeros(1, 3, requires_grad=True),
        "future_verb_logits": torch.zeros(1, 3, 2),
        "future_onset_sec": torch.zeros(1, 3, 2),
    }
    loss = compute_entity_loss(
        predictions,
        {
            "instance_map": instances,
            "pixel_valid": instances >= 0,
            "mask_available": torch.ones(1, 1, dtype=torch.bool),
        },
        EntityLossConfig(),
        future_events=[FutureEvent(True, 1, target_instance_id=7)],
        future_config=AnticipationConfig(),
        forecast_slots_valid=torch.tensor([[[False, True]]]),
    )
    assert loss.future_counts["future_target"] == 1
    loss.total.backward()
    assert predictions["future_target_logits"].grad[0, 1] < 0


def test_epic_noun_loss_and_joint_action_ranking():
    predictions = {
        "mask_logits": torch.zeros(1, 1, 1, 2, 2),
        "visibility_logits": torch.zeros(1, 1, 1),
        "boxes_cxcywh": torch.zeros(1, 1, 1, 4),
        "future_event_logits": torch.zeros(1),
        "future_target_logits": torch.tensor([[0.0, 8.0]]),
        "future_verb_logits": torch.tensor([[[6.0, 0.0], [0.0, 6.0]]]),
        "future_noun_logits": torch.tensor([[[4.0, 0.0], [0.0, 4.0]]], requires_grad=True),
        "future_onset_sec": torch.zeros(1, 2, 2),
    }
    instances = torch.zeros((1, 1, 2, 2), dtype=torch.long)
    annotations = {
        "instance_map": instances,
        "pixel_valid": instances >= 0,
        "mask_available": torch.ones((1, 1), dtype=torch.bool),
    }
    event = FutureEvent(
        True, 1, event_valid=False, verb_label="pour", noun_index=1, noun_label="cup"
    )
    loss = compute_entity_loss(
        predictions,
        annotations,
        EntityLossConfig(),
        future_events=[event],
        future_config=AnticipationConfig(),
    )
    assert loss.future_counts == {"future_verb": 1, "future_noun": 1, "future_action": 1}
    loss.total.backward()
    assert predictions["future_noun_logits"].grad[0, 1, 1] < 0
    forecast = decode_forecasts(predictions, ("open", "pour"), noun_labels=("jug", "cup"))[0]
    assert forecast.top_nouns[0] == "cup"
    assert forecast.top_actions[0] == ("pour", "cup")

    equal_slots = {**predictions, "future_target_logits": torch.zeros(1, 2)}
    reversed_nouns = {
        **equal_slots,
        "future_noun_logits": equal_slots["future_noun_logits"].flip(dims=(1,)),
    }
    aligned, misaligned = [
        compute_entity_loss(
            output,
            annotations,
            EntityLossConfig(),
            future_events=[event],
            future_config=AnticipationConfig(),
        ).components
        for output in (equal_slots, reversed_nouns)
    ]
    for name in ("future_verb", "future_noun"):
        torch.testing.assert_close(aligned[name], misaligned[name])
    assert misaligned["future_action"] > aligned["future_action"]


def test_overlap_grounding_preserves_denominator_and_rejects_recycled_ids(tmp_path):
    def observation(frames, target_visible):
        ids = torch.tensor([[[[7, 0], [0, 12]], [[7 if target_visible else 0, 0], [0, 12]]]])
        times = torch.tensor([frames], dtype=torch.float64)
        return {
            "frame_indices": times.long(),
            "frame_timestamps_sec": times,
            "cutoff_sec": times[:, -1],
            "sequence_id": ["recording"],
            "rgb": ids,
            "annotations": {
                "instance_map": ids,
                "pixel_valid": ids >= 0,
                "mask_available": torch.ones((1, 2), dtype=torch.bool),
                "track_ids_verified": torch.tensor([False]),
                "action_segments": [(ActionSegment("Grasp", 2.5, 3.0),)],
            },
        }

    class ForecastModel(torch.nn.Module):
        action_labels = ("grasp",)

        def __init__(self, recycled=False):
            super().__init__()
            self.recycled = recycled

        def forward(self, rgb, timestamps, memory=None):
            masks = torch.stack((rgb == 7, rgb == 12), dim=2)
            visibility = masks.flatten(3).any(dim=-1)
            visible = torch.where(visibility, 8.0, -8.0)
            novel = torch.ones_like(timestamps, dtype=torch.bool)
            if memory is not None:
                novel[:, 0] = False
            ids = torch.tensor([[3 if self.recycled and memory is not None else 1, 2]])
            frame_ids = ids[:, None].expand_as(visible).masked_fill(~novel[..., None], 0)
            return {
                "visibility_logits": visible,
                "mask_logits": 16.0 * masks.float() - 8.0,
                "boxes_cxcywh": torch.tensor(
                    [[[[0.25, 0.25, 0.5, 0.5], [0.75, 0.75, 0.5, 0.5]]] * 2]
                ),
                "future_event_logits": torch.ones(1),
                "future_target_logits": torch.tensor([[8.0, -8.0, -8.0]]),
                "future_verb_logits": torch.zeros(1, 3, 1),
                "future_onset_sec": torch.zeros(1, 3, 1),
                "entity_frame_ids": frame_ids,
                "entity_ids": ids,
                "entity_observed": visibility & novel[..., None],
                "new_observation_frames": novel,
            }, True

    earlier = observation([0, 1], True)
    final = observation([1, 2], False)
    path = tmp_path / "targets.jsonl"
    path.write_text(
        '{"sequence_id":"recording","event_start_sec":2.5,"verb":"grasp",'
        '"target_instance_id":7,"candidate_instance_ids":[7,12]}\n'
    )
    config = RunConfig()
    config.data.target_annotations = path
    targets = AnticipationTargets(config, ("grasp",), horizon_sec=1.0)
    cpu = torch.device("cpu")

    for recycled in (False, True):
        model = ForecastModel(recycled)
        single = evaluate(model, [final], EvaluationConfig(), cpu, anticipation_targets=targets)
        paired = evaluate(
            model, [(earlier, final)], EvaluationConfig(), cpu, anticipation_targets=targets
        )
        assert single.metrics["verified_multi_candidate_count"] == 1
        assert paired.metrics["verified_multi_candidate_count"] == 1
        assert paired.metrics["verified_multi_candidate_target_accuracy"] == float(not recycled)
        assert paired.metrics["verified_multi_candidate_match_coverage"] == float(not recycled)
        assert paired.metrics["visible_targets"] == 1

        history = []
        first, memory = model(earlier["rgb"], earlier["frame_timestamps_sec"])
        remember_frame_ids(earlier, first, history)
        last, _ = model(final["rgb"], final["frame_timestamps_sec"], memory)
        supervision = compute_entity_loss(
            last,
            final["annotations"],
            EntityLossConfig(),
            future_events=targets(final),
            future_config=AnticipationConfig(),
            forecast_slots_valid=forecast_slot_valid(final, last, history, training=True),
        )
        assert supervision.future_counts.get("future_target", 0) == int(not recycled)
        assert supervision.matched_observations == 1
