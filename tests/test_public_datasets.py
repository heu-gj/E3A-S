import json

import cv2
import numpy as np
import pytest
import torch

from e3a.config import AnticipationConfig, DataConfig, EntityLossConfig, ModelConfig, RunConfig
from e3a.data.anticipation import AnticipationTargets, FutureEvent
from e3a.data.loader import build_dataloader
from e3a.evaluation.loop import evaluate
from e3a.experiments import anticipation_targets, data_sources, geometry_memory_ablation
from e3a.training.losses import compute_entity_loss


def test_sparse_epic_uses_its_split_and_only_causal_mapped_frames(tmp_path):
    video = "P01_01"
    root = tmp_path / "visor"
    frame_dir = root / "GroundTruth-SparseAnnotations/rgb_frames/train/P01" / video
    frame_dir.mkdir(parents=True)
    encoded = cv2.imencode(".jpg", np.zeros((16, 16, 3), dtype=np.uint8))[1]
    names = [f"{video}_frame_{i:010d}.jpg" for i in range(51, 56)]
    for name in names:
        (frame_dir / name).write_bytes(encoded.tobytes())
    (root / "frame_mapping.json").write_text(
        json.dumps({video: {name: f"frame_{i:010d}.jpg" for i, name in enumerate(names, 1)}})
    )
    folder = root / "GroundTruth-SparseAnnotations/annotations/train"
    folder.mkdir(parents=True)
    entry = {"class_id": 3, "segments": [[[1, 1], [7, 1], [1, 7]]]}
    (folder / f"{video}.json").write_text(
        json.dumps(
            {"video_annotations": [{"image": {"name": n}, "annotations": [entry]} for n in names]}
        )
    )
    epic = tmp_path / "epic"
    epic.mkdir()
    (epic / "EPIC_100_video_info.csv").write_text(f"video_id,fps\n{video},1\n")
    (epic / "EPIC_100_validation.csv").write_text(
        "video_id,narration_id,start_timestamp,stop_timestamp,verb,verb_class\n"
        f"{video},event,00:00:04,00:00:05,picked,7\n"
    )

    config = RunConfig()
    config.data.source = "epic_visor"
    config.data.root = root
    config.data.epic_annotations = epic
    config.data.frames_per_window = 2
    config.data.image_size = [16, 16]
    batch = next(iter(build_dataloader(config, split="val")))
    assert batch["sample_id"] == ["event"]
    assert batch["frame_timestamps_sec"].tolist() == [[2.0, 3.0]]
    assert batch["protocol_cutoff_sec"].tolist() == [3.0]
    events = AnticipationTargets(config, ("7", "8"), horizon_sec=0.5)(batch)
    assert events[0].verb_index == 0 and not events[0].event_valid
    assert events[0].onset_sec is None

    predictions = {
        "mask_logits": torch.zeros((1, 2, 1, 16, 16)),
        "boxes_cxcywh": torch.full((1, 2, 1, 4), 0.5),
        "visibility_logits": torch.ones((1, 2, 1)),
        "future_event_logits": torch.zeros(1),
        "future_target_logits": torch.zeros((1, 2)),
        "future_verb_logits": torch.zeros((1, 2, 2)),
        "future_onset_sec": torch.zeros((1, 2, 2)),
    }
    result = compute_entity_loss(
        predictions,
        batch["annotations"],
        EntityLossConfig(),
        future_events=events,
        future_config=AnticipationConfig(),
    )
    assert result.matched_observations == 2
    assert result.future_counts == {"future_verb": 1}

    config.data.source = "visor"
    batch = next(iter(build_dataloader(config)))
    assert batch["frame_indices"][0, 1] - batch["frame_indices"][0, 0] == 1
    assert batch["frame_indices"].min() >= 51


def test_geometry_memory_ablation_shares_episode_sampling_and_geometry_auxiliary():
    config = RunConfig()
    config.model.geometry.align_windows = True
    arms = geometry_memory_ablation(config)
    assert len(arms) == 4
    assert all(run.data.paired_windows and run.model.geometry.enabled for run in arms.values())
    assert len({run.output_dir for run in arms.values()}) == 4
    for name, run in arms.items():
        _, geometry, _, memory = name.split("_")
        assert run.model.geometry.use_hints == (geometry == "1")
        assert run.model.memory.enabled == (memory == "1")
        assert not run.model.geometry.align_windows


def test_joint_aliases_cannot_put_one_recording_in_two_splits(tmp_path):
    config = RunConfig(
        sources={
            "ego": DataConfig(
                source="egoexo_relations", root=tmp_path, sequences={"train": ["take"]}
            ),
            "views": DataConfig(
                source="egoexo_correspondence", root=tmp_path, sequences={"val": ["take"]}
            ),
        }
    )
    with pytest.raises(ValueError, match="take belongs to both train and val"):
        data_sources(config)


def test_epic_requires_its_own_vocabulary_and_optional_noun_head():
    config = RunConfig()
    config.data.source = "epic_visor"
    config.anticipation.enabled = True
    with pytest.raises(ValueError, match="numeric verb class"):
        anticipation_targets(config, ModelConfig(action_labels=["grasp"]), None)
    config.anticipation.predict_nouns = True
    with pytest.raises(ValueError, match="noun prediction head"):
        anticipation_targets(config, ModelConfig(action_labels=["7"]), None)


def test_identity_continuation_rejects_a_recycled_slot():
    class FixedSlot(torch.nn.Module):
        def __init__(self, next_id):
            super().__init__()
            self.next_id = next_id

        def forward(self, rgb, timestamps, memory=None):
            return {
                "mask_logits": torch.full((1, 1, 1, 2, 2), 8.0),
                "boxes_cxcywh": torch.tensor([[[[0.5, 0.5, 1.0, 1.0]]]]),
                "visibility_logits": torch.full((1, 1, 1), 8.0),
                "entity_observed": torch.ones((1, 1, 1), dtype=torch.bool),
                "entity_ids": torch.tensor([[11 if memory is None else self.next_id]]),
            }, True

    def window(time):
        return {
            "rgb": torch.zeros((1, 1, 3, 2, 2)),
            "frame_timestamps_sec": torch.tensor([[time]]),
            "cutoff_sec": torch.tensor([time]),
            "annotations": {
                "instance_map": torch.full((1, 1, 2, 2), 7),
                "pixel_valid": torch.ones((1, 1, 2, 2), dtype=torch.bool),
                "mask_available": torch.ones((1, 1), dtype=torch.bool),
                "track_ids_verified": torch.tensor([True]),
            },
        }

    paired = [(window(0.0), window(1.0))]
    for next_id, expected in ((11, 1.0), (12, 0.0)):
        metrics = evaluate(
            FixedSlot(next_id), paired, RunConfig().evaluation, torch.device("cpu")
        ).metrics
        assert metrics["identity_anchor_coverage"] == 1.0
        assert metrics["identity_continuation_accuracy"] == expected
    for window_batch in paired[0]:
        window_batch["annotations"].pop("track_ids_verified")
    metrics = evaluate(FixedSlot(11), paired, RunConfig().evaluation, torch.device("cpu")).metrics
    assert metrics["identity_continuation_count"] == 0


def test_forecast_does_not_credit_a_slot_now_matching_a_different_track():
    class ForecastModel(torch.nn.Module):
        action_labels = ("grasp",)

        def forward(self, rgb, timestamps):
            return {
                "mask_logits": torch.full((1, 1, 1, 2, 2), 8.0),
                "boxes_cxcywh": torch.tensor([[[[0.5, 0.5, 1.0, 1.0]]]]),
                "visibility_logits": torch.full((1, 1, 1), 8.0),
                "future_event_logits": torch.tensor([8.0]),
                "future_target_logits": torch.tensor([[8.0, 0.0]]),
                "future_verb_logits": torch.zeros((1, 2, 1)),
                "future_onset_sec": torch.full((1, 2, 1), 0.5),
            }, None

    class ForecastTargets:
        sparse_epic = False

        def __call__(self, batch):
            return [FutureEvent(True, 0, 0.5, 7)]

    def window(time, track):
        return {
            "rgb": torch.zeros((1, 1, 3, 2, 2)),
            "frame_timestamps_sec": torch.tensor([[time]]),
            "cutoff_sec": torch.tensor([time]),
            "annotations": {
                "instance_map": torch.full((1, 1, 2, 2), track),
                "pixel_valid": torch.ones((1, 1, 2, 2), dtype=torch.bool),
                "mask_available": torch.ones((1, 1), dtype=torch.bool),
                "track_ids_verified": torch.tensor([True]),
            },
        }

    metrics = evaluate(
        ForecastModel(),
        [(window(0.0, 7), window(1.0, 8))],
        RunConfig().evaluation,
        torch.device("cpu"),
        anticipation_targets=ForecastTargets(),
    ).metrics
    assert metrics["future_target_count"] == 1
    assert metrics["future_target_accuracy"] == 0.0
