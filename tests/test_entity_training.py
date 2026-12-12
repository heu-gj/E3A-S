import json

import pytest
import torch
from torch import nn

from e3a import runner
from e3a.config import EntityLossConfig, RunConfig
from e3a.data.entity_targets import build_entity_targets
from e3a.evaluation.metrics import EntityMetrics
from e3a.training.loop import train_epoch
from e3a.training.losses import compute_entity_loss
from e3a.training.matching import match_entities
from e3a.training.sources import SourceBatches, TrainingSource


def _annotations(*frames):
    ids = torch.tensor([frames])
    return {
        "instance_map": ids,
        "pixel_valid": ids >= 0,
        "mask_available": (ids >= 0).flatten(-2).any(-1),
    }


def test_match_is_clip_consistent_for_swapped_positions():
    annotations = _annotations([[1, 0], [0, 2]], [[2, 0], [0, 1]])
    targets = build_entity_targets(annotations, 0, torch.device("cpu"))
    prediction = {
        "mask_logits": targets.masks[:, [1, 0]].float() * 16 - 8,
        "boxes_cxcywh": targets.boxes_cxcywh[:, [1, 0]],
        "visibility_logits": torch.full((2, 2), 8.0),
    }
    slots, tracks = match_entities(prediction, targets, EntityLossConfig())
    assert list(zip(slots.tolist(), tracks.tolist(), strict=True)) == [(0, 1), (1, 0)]


def test_unknown_pixels_and_missing_tracks_do_not_create_negatives():
    annotations = _annotations([[1, -1], [0, 0]], [[-1, -1], [-1, -1]])
    prediction = {
        "mask_logits": torch.zeros(1, 2, 2, 2, 2, requires_grad=True),
        "boxes_cxcywh": torch.full((1, 2, 2, 4), 0.5, requires_grad=True),
        "visibility_logits": torch.tensor([[[3.0, -3.0], [0.0, 0.0]]], requires_grad=True),
    }
    loss = compute_entity_loss(prediction, annotations, EntityLossConfig())
    assert loss.matched_observations == loss.visibility_observations == 1
    loss.total.backward()
    assert prediction["mask_logits"].grad[0, 0, 0, 0, 1] == 0
    assert torch.count_nonzero(prediction["mask_logits"].grad[0, 1]) == 0
    assert prediction["visibility_logits"].grad[0, 0, 0] < 0
    assert torch.count_nonzero(prediction["visibility_logits"].grad) == 1


def test_evaluation_requires_a_detected_slot_and_counts_each_target_once():
    annotations = _annotations([[1, 0], [0, 2]])
    targets = build_entity_targets(annotations, 0, torch.device("cpu"))
    metrics = EntityMetrics()
    metrics.update(
        targets.masks[:, [0, 0, 1]],
        targets.boxes_cxcywh[:, [0, 0, 1]],
        torch.tensor([[True, True, False]]),
        targets,
        threshold=0.5,
    )
    result = metrics.compute()
    assert result["visible_targets"] == 2
    assert result["mask_recall"] == result["box_recall"] == 0.5
    assert result["mask_precision"] == 0.5
    assert result["duplicate_predictions"] == 1
    assert result["mask_duplicate_rate"] == 0.5


class TinyEntityModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Identity()
        self.score = nn.Parameter(torch.tensor(0.1))

    def forward(self, rgb, timestamps):
        signal = self.backbone(rgb)[:, :, :1]
        return {
            "mask_logits": signal * self.score,
            "boxes_cxcywh": self.score.sigmoid().expand(1, 1, 1, 4),
            "visibility_logits": self.score.expand(1, 1, 1),
        }, None


def test_auto_training_requires_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="cannot see a CUDA GPU"):
        runner.train(RunConfig(device="auto"))


def test_runner_trains_resumes_and_exports_unlabeled_test(monkeypatch, tmp_path):
    def make_loader(config, *, split):
        foreground = [[1, 0], [0, 0]] if split != "test" else [[-1, -1], [-1, -1]]
        return [
            {
                "rgb": torch.ones(1, 1, 3, 2, 2),
                "frame_timestamps_sec": torch.zeros(1, 1),
                "frame_indices": torch.zeros(1, 1, dtype=torch.long),
                "cutoff_sec": torch.zeros(1),
                "sequence_id": [split],
                "annotations": _annotations(foreground),
            }
        ]

    monkeypatch.setattr(runner, "build_dataloader", make_loader)
    monkeypatch.setattr(runner, "E3A", lambda config: TinyEntityModel())
    config = RunConfig(device="cpu", output_dir=tmp_path)
    config.data.sequences["val"] = ["validation"]

    model = TinyEntityModel()
    initial_score = model.score.detach().clone()
    fitted = runner.train(config, model=model)
    assert fitted.optimizer_steps == 1 and not torch.equal(initial_score, model.score)
    assert runner.val(config, checkpoint=fitted.best_checkpoint) == fitted.validation
    export = runner.test(config, model=model)
    assert export.metrics["mask_recall"] is None
    prediction = json.loads(export.predictions_path.read_text())
    assert prediction["sequence_id"] == "test"
    assert prediction["entities"][0]["mask"] == {"size": [2, 2], "counts": [0, 4]}

    config.training.epochs = 2
    config.training.seed += 1
    with pytest.raises(ValueError, match="same training and evaluation protocol"):
        runner.train(config, resume_from=fitted.last_checkpoint)
    config.training.seed -= 1
    resumed = runner.train(config, resume_from=fitted.last_checkpoint)
    assert resumed.optimizer_steps == 2
    assert [entry["epoch"] for entry in json.loads((tmp_path / "metrics.json").read_text())] == [
        1,
        2,
    ]


def test_source_steps_and_loss_counts_stay_attached_to_the_source():
    batch = {
        "rgb": torch.ones(1, 1, 3, 2, 2),
        "frame_timestamps_sec": torch.zeros(1, 1),
        "cutoff_sec": torch.zeros(1),
        "annotations": _annotations([[1, 0], [0, 0]]),
    }
    sources = {
        name: TrainingSource([batch, batch], None, False, False)
        for name in ("hoi4d", "visor", "egoexo")
    }
    model = TinyEntityModel()
    config = RunConfig().training
    config.max_batches_per_epoch = 4
    result = train_epoch(
        model,
        SourceBatches(sources, {"hoi4d": 2}),
        torch.optim.AdamW(model.parameters()),
        config,
        torch.device("cpu"),
    )
    assert result.source_steps == {"hoi4d": 2, "visor": 1, "egoexo": 1}
    assert result.source_loss_counts["hoi4d"]["mask_dice"] == 2


def test_only_annotated_absence_trains_track_visibility():
    annotations = _annotations([[1, 0], [0, 0]], [[0, 0], [0, 0]], [[0, 0], [0, 0]])
    annotations["track_absent"] = torch.tensor([[[False, False], [False, True], [False, False]]])
    prediction = {
        "mask_logits": torch.zeros(1, 3, 1, 2, 2),
        "boxes_cxcywh": torch.full((1, 3, 1, 4), 0.5),
        "visibility_logits": torch.zeros(1, 3, 1, requires_grad=True),
    }
    loss = compute_entity_loss(prediction, annotations, EntityLossConfig())
    loss.total.backward()
    grad = prediction["visibility_logits"].grad.flatten().tolist()
    assert grad[0] < 0 < grad[1] and grad[2] == 0


def test_nonfinite_gradient_does_not_update_parameters():
    class SingularModel(TinyEntityModel):
        def forward(self, rgb, timestamps):
            predictions, memory = super().forward(rgb, timestamps)
            predictions["visibility_logits"] = self.score.sqrt().expand(1, 1, 1)
            return predictions, memory

    batch = {
        "rgb": torch.ones(1, 1, 3, 2, 2),
        "frame_timestamps_sec": torch.zeros(1, 1),
        "cutoff_sec": torch.zeros(1),
        "annotations": _annotations([[1, 0], [0, 0]]),
    }
    model = SingularModel()
    with torch.no_grad():
        model.score.zero_()
    optimizer = torch.optim.AdamW(model.parameters())
    with pytest.raises(RuntimeError, match="non-finite"):
        train_epoch(model, [batch], optimizer, RunConfig().training, torch.device("cpu"))
    assert model.score.item() == 0 and not optimizer.state



def test_proposal_objectness_ignores_unknown_and_unverified_background_pixels():
    annotations = _annotations([[1, -1], [0, 0]])
    predictions = {
        "mask_logits": torch.zeros(1, 1, 1, 2, 2, requires_grad=True),
        "boxes_cxcywh": torch.full((1, 1, 1, 4), 0.5, requires_grad=True),
        "visibility_logits": torch.zeros(1, 1, 1, requires_grad=True),
        "proposal_logits": torch.zeros(1, 1, 2, 2, requires_grad=True),
    }

    loss = compute_entity_loss(
        predictions, annotations, EntityLossConfig(proposal_bce=1.0)
    )
    assert loss.future_counts["proposal_bce"] == 1
    loss.total.backward()
    gradient = predictions["proposal_logits"].grad[0, 0]
    assert gradient[0, 0] < 0
    assert torch.count_nonzero(gradient) == 1


def test_entity_metrics_report_region_and_boundary_quality_for_perfect_masks():
    annotations = _annotations([[1, 0], [0, 2]])
    targets = build_entity_targets(annotations, 0, torch.device("cpu"))
    metrics = EntityMetrics()
    metrics.update(
        targets.masks,
        targets.boxes_cxcywh,
        torch.ones(1, 2, dtype=torch.bool),
        targets,
        threshold=0.5,
    )

    result = metrics.compute()
    assert result["mask_miou"] == 1.0
    assert result["mask_dice"] == 1.0
    assert result["boundary_f"] == 1.0
    assert result["mask_quality_matches"] == 2
    assert result["mask_precision"] == 1.0
    assert result["mask_recall"] == 1.0
    assert result["mask_f1"] == 1.0
    assert result["duplicate_predictions"] == 0



def test_proposal_supervision_selects_one_center_per_labeled_instance():
    annotations = _annotations([[1, 1], [1, 1]])
    predictions = {
        "mask_logits": torch.zeros(1, 1, 1, 2, 2, requires_grad=True),
        "boxes_cxcywh": torch.full((1, 1, 1, 4), 0.5, requires_grad=True),
        "visibility_logits": torch.zeros(1, 1, 1, requires_grad=True),
        "proposal_logits": torch.zeros(1, 1, 2, 2, requires_grad=True),
    }

    loss = compute_entity_loss(
        predictions, annotations, EntityLossConfig(proposal_bce=1.0)
    )
    assert loss.future_counts["proposal_bce"] == 4
    loss.total.backward()
    gradient = predictions["proposal_logits"].grad[0, 0]
    assert (gradient < 0).sum() == 1
    assert (gradient > 0).sum() == 3
