import json
from dataclasses import replace

import torch

from e3a.config import AnticipationConfig, EntityLossConfig, RunConfig
from e3a.data.anticipation import AnticipationTargets, FutureEvent
from e3a.data.datasets.hoi4d_annotations import ActionSegment
from e3a.data.entity_targets import build_entity_targets
from e3a.evaluation.anticipation import AnticipationMetrics, decode_forecasts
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
    assert loss.future_counts == {"future_verb": 1, "future_noun": 1}
    loss.total.backward()
    assert predictions["future_noun_logits"].grad[0, 1, 1] < 0
    forecast = decode_forecasts(predictions, ("open", "pour"), noun_labels=("jug", "cup"))[0]
    assert forecast.top_nouns[0] == "cup"
    assert forecast.top_actions[0] == ("pour", "cup")
