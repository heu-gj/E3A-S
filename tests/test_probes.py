import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from e3a.models.heads.anticipation import AnticipationHead
from e3a.models.v2 import WindowDecoder, resolve_instances
from e3a.probe_features import capture, separation
from e3a.probe_masks import Probe, assign, calibration, components
from e3a.probe_tasks import aggregate, conflicts, interventions


def test_stage_loss(tmp_path):
    x = torch.full((1, 1, 5, 32, 32), -3.0)
    x[:, :, 2:4, :8] = 2
    x[:, :, 4, 12, 12] = 3
    s = torch.tensor([[[-5.0, -5.0, 2.0, 1.0, -1.0]]])
    masks, scores = resolve_instances(x, s, pixel_only=True)
    out = dict(
        raw_mask_logits=x,
        raw_instance_score_logits=s,
        raw_visibility_logits=s,
        mask_quality_logits=s,
        mask_logits=masks,
        instance_score_logits=scores,
        aux_mask_logits=x[..., ::4, ::4],
    )
    p = Probe()
    p.frame(out, 0, x[0, 0, [2, 4]] > 0, torch.ones((32, 32), dtype=torch.bool), True, 0.5, True)
    report = p.report(True)
    from e3a.probe_masks import score_plot

    score_plot(tmp_path / "scores.png", p, True)
    json.dumps(report, allow_nan=False)
    stages = report["stages"]
    assert stages["oracle"]["small"]["r75"] == 1
    assert stages["gate"]["small"]["r75"] == 0
    assert stages["final"]["all"]["r50"] == 0.5
    assert report["raw_gt_multiple_hits50"] == 1
    assert report["rejected_high_iou"] == 1
    assert report["transitions75"]["one_to_one->gate"]["all"]["lost"] == 1
    assert stages["final"]["all"]["precision50"] == 1
    assert stages["gt_stride_4"]["small"]["r50"] == 0
    assert len(report["slots"]) == 3


def test_empty_and_ties():
    assert assign(np.zeros((0, 2)), 0.75)[0].tolist() == [0, 0]
    assert assign(np.array([[0.6, 0.7]]), 0.5)[0].tolist() == [0, 0.7]
    assert calibration(np.array([0.5, 0.5]), np.array([0.0, 1.0]))["auc50"] == 0.5
    assert components(np.array([[1, 0, 1]])) == [2, 0.5]
    assert (
        conflicts({"a": [{"q": torch.ones(2)}], "b": [{"q": -torch.ones(2)}]})["a/b"]["q"][
            "negative"
        ]
        == 1
    )


def test_separation():
    labels = torch.tensor([[1, 1], [2, 2]])
    f = torch.eye(2)[labels - 1]
    assert separation(f, labels)["margin"] == pytest.approx(1)


@torch.inference_mode()
def test_attention_capture(monkeypatch):
    import sys
    from types import ModuleType

    stub = ModuleType("e3a.models.v3")
    stub.geometry_grid = lambda g, size: (None, None, torch.zeros(1, 2, *size, 3))
    stub.ownership_scores = lambda x, b: torch.cat((x, torch.zeros_like(x[:, :1])), 1)
    monkeypatch.setitem(sys.modules, "e3a.models.v3", stub)
    cfg = SimpleNamespace(
        entity_dim=16,
        instance_competition=True,
        spatial_penalty=0,
        entity_attention_heads=2,
        geometry=SimpleNamespace(visibility_threshold=0.5),
        detail_ownership=True,
        geometry_ownership=True,
    )
    head = WindowDecoder(cfg, 8, 16).eval()
    model = SimpleNamespace(
        entity_head=head,
        entity_queries=torch.randn(5, 16),
        backbone=SimpleNamespace(
            patch_size=16, model=SimpleNamespace(aggregator=torch.nn.Identity())
        ),
    )
    batch = {"rgb": torch.randn(1, 2, 3, 32, 64)}
    args = (
        model.entity_queries,
        torch.randn(1, 2, 16),
        torch.randn(1, 2, 8, 8, 16),
        torch.randn(2, 2, 4, 16),
        (32, 64),
    )
    expected = head(*args, rgb=batch["rgb"])
    with capture(model, batch, 1) as (features, q, attn):
        actual = head(*args, rgb=batch["rgb"])
    torch.testing.assert_close(expected["mask_logits"], actual["mask_logits"])
    assert len(q) == 5 and len(attn) == 4
    assert features["Mask features"].shape == (8, 16, 64)
    assert attn[3].shape == (5, 2, 4, 8)
    assert not head.layers[0].multihead_attn._forward_pre_hooks


@torch.inference_mode()
def test_interventions():
    head = AnticipationHead(
        8, 4, 1.0, 5, readout_heads=2, hand_slots=2, interaction_pointer=True
    ).eval()
    x = torch.randn(1, 3, 6, 8)
    v = torch.ones(1, 3, 6)
    p = v.sigmoid().amax(1)
    inputs = ((x, v, p), dict(frame_valid=None, temporal_context=None))
    kept = torch.ones_like(p, dtype=torch.bool)
    original = head(x, v, p)
    runs = dict(interventions(head, inputs, kept, (inputs, kept)))
    assert len(runs) == 7
    torch.testing.assert_close(original, runs["baseline"])
    assert torch.isneginf(runs["no_objects"]["future_target_logits"][0, :-1]).all()
    torch.testing.assert_close(head(x, v, p), original)
    scores = dict(top_action=("a", "b"), **{"noun@1": 1})
    assert (
        aggregate([dict(scores=dict(baseline=scores))])["baseline"]["paired_delta"]["noun@1"] == 0
    )


def test_checkpoint_drift():
    from e3a.probe_tasks import drift

    model = torch.nn.Linear(2, 3, bias=False)
    report = drift(model, {"weight": model.weight.detach() / 2})
    assert report["modules"]["weight"]["relative"] == pytest.approx(1)


@torch.inference_mode()
def test_render_snapshots(tmp_path):
    from e3a.probe_features import snapshots

    batch = dict(rgb=torch.rand(1, 2, 3, 32, 64))
    spatial = {"VGGT 5": torch.rand(2, 4, 8), "Mask features": torch.rand(8, 16, 8)}
    queries = {f"q{i}": torch.rand(5, 8) for i in range(5)}
    attn = {i: torch.rand(5, 2, 4, 8) for i in range(4)}
    out = dict(
        raw_mask_logits=torch.randn(1, 2, 5, 32, 64),
        mask_logits=torch.randn(1, 2, 5, 32, 64),
        raw_instance_score_logits=torch.randn(1, 2, 5),
    )
    labels = torch.zeros(32, 64, dtype=torch.long)
    labels[2:10, 2:12] = 3
    report = snapshots(tmp_path, batch, 1, out, (spatial, queries, attn), labels)
    json.dumps(report, allow_nan=False)
    assert (tmp_path / "gt_points.jpg").is_file()
    assert len(np.load(tmp_path / "similarities.npz").files) == 10
