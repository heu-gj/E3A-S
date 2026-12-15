import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from e3a import runner
from e3a.config import load_config
from e3a.data.action_segmentation import IGNORE_ACTION, SegmentationManifest, segmentation_targets
from e3a.data.datasets import hoi4d
from e3a.data.datasets.hoi4d_annotations import ActionSegment
from e3a.evaluation.action_segmentation import (
    ActionSegmentationEvaluator,
    ActionSegmentationMetrics,
)
from e3a.models import e3a


def test_raw_targets_ignore_gaps_and_conflicts_but_count_unseen_classes():
    window = {
        "frame_timestamps_sec": torch.arange(7, dtype=torch.float64)[None],
        "annotations": {
            "action_segments": [
                (
                    ActionSegment("rest", 0, 2),
                    ActionSegment("grasp", 1, 3),
                    ActionSegment("unknown", 4, 6),
                )
            ]
        },
    }
    labels = segmentation_targets(window, ("grasp", "rest"))
    assert labels.tolist() == [[1, IGNORE_ACTION, 0, IGNORE_ACTION, 2, 2, IGNORE_ACTION]]
    metrics = ActionSegmentationMetrics()
    metrics.update(np.array([1, 0, 0, 1, 0, 0, 1]), labels[0].numpy(), num_classes=2)
    values = metrics.compute()
    assert values["action_segmentation_accuracy"] == 50
    assert values["action_segmentation_vocabulary_coverage"] == 0.5
    assert values["action_segmentation_f1_at_50"] == pytest.approx(200 / 3)


class _Backbone(nn.Module):
    token_dim = 8
    pixel_dim = 3

    def __init__(self, checkpoint, *, autocast, embed_dim):
        super().__init__()
        self.projection = nn.Linear(3, 2 * self.token_dim)

    def forward(self, rgb, *, token_interaction, return_dense_features):
        scene = self.projection(rgb.mean(dim=(-1, -2))).unsqueeze(2)
        token_interaction(11, scene[..., : self.token_dim].expand(-1, -1, 2, -1), 1)
        return {"camera_and_register_tokens": scene, "dense_features": rgb}, None


@pytest.mark.parametrize("manifest_mode", [False, True])
def test_segmentation_trains_without_masks_and_exports_whole_video(
    monkeypatch, tmp_path, manifest_mode
):
    monkeypatch.setattr(e3a, "VGGTOmegaBackbone", _Backbone)
    monkeypatch.setattr(
        hoi4d, "video_info", lambda path: (3 if path.parts[-3] == "T4" else 8, 1.0, (16, 16))
    )
    monkeypatch.setattr(
        hoi4d, "read_frames", lambda _, ids, size: np.zeros((len(ids), *size, 3), dtype=np.uint8)
    )
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    config = load_config(config_dir, overrides=["experiment=hoi4d_action_segmentation"])
    assert config.device == "cuda"
    config.device = "cpu"
    config.data.root = tmp_path
    config.output_dir = tmp_path / "run"
    config.data.image_size = [16, 16]
    config.data.frames_per_window = 3
    config.data.window_stride = 2
    config.data.paired_windows = True
    config.model.memory.enabled = True
    config.loader.batch_size = 2
    config.training.freeze_backbone = False
    config.model.num_entity_queries = 2
    config.model.entity_dim = 8
    config.model.entity_attention_heads = 2
    ids = [f"ZY20210800001/H1/C8/N11/S321/s03/T{i}" for i in range(1, 5)]
    for sequence in ids[:2]:
        annotation = tmp_path / "annotations/HOI4D_annotations" / sequence / "action/color.json"
        annotation.parent.mkdir(parents=True)
        annotation.write_text(
            json.dumps(
                {
                    "events": [
                        {"event": "Rest", "startTime": 0, "endTime": 4},
                        {"event": "Grasp", "startTime": 4, "endTime": 7},
                    ],
                    "duration": 8,
                }
            )
        )
    splits = {"train": ids[:1], "val": ids[1:2], "test": ids[2:]}
    frames = list(range(8))
    if manifest_mode:
        frames = [0, 1, 3, 4, 6, 7]
        manifest = tmp_path / "mapping.json"
        manifest.write_text(
            json.dumps(
                {
                    "labels": ["rest", "grasp"],
                    "splits": {
                        name: [
                            {
                                "sequence_id": sequence,
                                "frame_indices": [0, 1, 2] if sequence == ids[-1] else frames,
                                "labels": None if name == "test" else [0, 0, 0, 1, 1, 1],
                            }
                            for sequence in items
                        ]
                        for name, items in splits.items()
                    },
                }
            )
        )
        config.data.segmentation_manifest = manifest
    else:
        config.data.sequences = splits

    trained = runner.train(config)
    assert trained.best_checkpoint is not None
    losses = trained.epochs[0].loss_counts
    assert losses.keys() == {"action_segmentation"}
    assert losses["action_segmentation"] > 0
    assert runner.val(config, checkpoint=trained.best_checkpoint) == trained.validation
    assert trained.validation.metrics["action_segmentation_labeled_frames"] == (
        6 if manifest_mode else 7
    )
    result = runner.test(config, checkpoint=trained.best_checkpoint)
    assert result.metrics["action_segmentation_accuracy"] is None
    assert result.metrics["action_segmentation_labeled_frames"] == 0
    record, short = map(json.loads, result.segmentation_predictions_path.read_text().splitlines())
    assert record["sequence_id"] == ids[-2]
    assert short["sequence_id"] == ids[-1]
    assert short["frame_indices"] == [0, 1, 2]
    assert len(short["action_ids"]) == 3
    assert record["frame_indices"] == frames
    assert len(record["action_ids"]) == len(frames)
    assert record["segments"][0]["first_frame"] == 0
    assert record["segments"][-1]["last_frame"] == 7
    assert result.segmentation_submission_path is None

    config.segmentation.enabled = False
    disabled = runner.test(config, checkpoint=trained.best_checkpoint)
    assert disabled.segmentation_predictions_path is None
    assert "action_segmentation_sequences" not in disabled.metrics


def test_manifest_rejects_split_leakage_and_action_submissions_keep_row_order(tmp_path):
    identifier = "ZY20210800001/H1/C8/N11/S321/s03/T1"
    row = {"sequence_id": identifier, "frame_indices": [0, 1], "labels": [0, 1]}
    manifest = tmp_path / "mapping.json"
    manifest.write_text(
        json.dumps(
            {
                "labels": ["grasp", "rest"],
                "splits": {"train": [row], "val": [], "test": [row]},
            }
        )
    )
    with pytest.raises(ValueError, match="duplicate"):
        SegmentationManifest.load(manifest)

    sequences = tuple(str(i) for i in range(891, -1, -1))
    evaluator = ActionSegmentationEvaluator(("grasp", "rest"), sequences)
    positions = torch.arange(150).expand(len(sequences), -1)
    actions = torch.tensor([int(seq) % 2 for seq in sequences])
    logits = torch.nn.functional.one_hot(actions, 2).float()[:, None].expand(-1, 150, -1)
    window = {
        "sequence_id": list(reversed(sequences)),
        "frame_indices": positions * 2,
        "segmentation_positions": positions,
        "segmentation_length": torch.full((len(sequences),), 150),
        "annotations": {"segmentation_labels": torch.full_like(positions, IGNORE_ACTION)},
    }
    evaluator.update(window, {"action_segmentation_logits": logits.flip(0)})
    path = tmp_path / "pred.npy"
    metrics = evaluator.finish(submission_path=path)
    prediction = np.load(path, allow_pickle=False)
    assert prediction.shape == (892, 150)
    assert np.array_equal(prediction[:, 0], actions.numpy())
    assert metrics["action_segmentation_labeled_frames"] == 0
