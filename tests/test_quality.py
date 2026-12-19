from types import SimpleNamespace

import torch

from e3a.config import EntityLossConfig, EvaluationConfig
from e3a.evaluation.loop import _action_probes
from e3a.evaluation.mask_scores import composite, mask_scores
from e3a.geometry.entity_state import _mask_weights
from e3a.models.heads.anticipation import AnticipationHead
from e3a.models.heads.entity import EntityHead
from e3a.training.losses import compute_entity_loss


def test_quality_and_sparse_redundancy_gradients():
    # Two identical objects, one wholly unknown slot and two hands.
    ids = torch.tensor([[[[1, 1], [-1, 0]]]])
    ann = {
        "instance_map": ids,
        "pixel_valid": ids >= 0,
        "frame_local_instances": torch.tensor([True]),
        "hand_instance_ids": torch.tensor([[[-1, -1]]]),
        "mask_available": torch.tensor([[True]]),
    }
    v = torch.zeros(1, 1, 5, requires_grad=True)
    q = torch.zeros_like(v, requires_grad=True)
    masks = torch.full((1, 1, 5, 2, 2), -4.0)
    masks[0, 0, 2:4, 0] = 4
    masks[0, 0, 4, 1] = 4
    masks.requires_grad_()
    output = {
        "visibility_logits": v,
        "hand_visible": v[:, :, :2] > 0,
        "mask_logits": masks,
        "boxes_cxcywh": torch.full((1, 1, 5, 4), 0.5),
        "mask_quality_logits": q,
    }
    loss = compute_entity_loss(
        output, ann, EntityLossConfig(mask_quality=1, entity_no_object=1, redundant_mask=0.1)
    )
    slot = int(loss.reservations[0][1][0])
    assert loss.future_counts["redundant_mask"] == loss.future_counts["entity_no_object"] == 1
    loss.total.backward()
    assert q.grad[0, 0, slot] < 0 and q.grad.count_nonzero() == 1
    assert (masks.grad[0, 0, 5 - slot, 0] > 0).all()
    assert masks.grad[0, 0, 5 - slot, 1].count_nonzero() == 0
    assert (
        masks.grad[0, 0, [0, 1, 4]].count_nonzero() == v.grad[0, 0, [0, 1, 4]].count_nonzero() == 0
    )


def test_warm_mask_decoder_preserves_logits():
    old = EntityHead(8, 4, refine=True)
    new = EntityHead(8, 4, refine=True, token_dim=12, quality=True)
    new.load_state_dict(old.state_dict(), strict=False)
    x = torch.randn(1, 2, 4, 8)
    dense = torch.randn(1, 2, 4, 4, 8)
    rgb = torch.randn(1, 2, 3, 16, 32)
    base = old(x, dense, (16, 32), rgb=rgb)
    result = new(x, dense, (16, 32), rgb=rgb, patch_grid=torch.randn(2, 1, 2, 12))
    for key, value in base.items():
        torch.testing.assert_close(result[key], value)
    assert result["mask_quality_logits"].shape == (1, 2, 4)


def test_training_geometry_below_threshold():
    logits = torch.tensor([[[[[1.0, -0.5, -0.5]]]]], requires_grad=True)
    valid = torch.tensor([[[[True, True, False]]]])
    soft, area = _mask_weights(logits, valid, 0.5, soft=True)
    hard, _ = _mask_weights(logits, valid, 0.5)
    assert area.item() == 1 and hard.flatten()[1] == 0
    soft.sum().backward()
    assert logits.grad.flatten()[1] > 0 and logits.grad.flatten()[2] == 0


def test_quality_ranking_and_scene_probe():
    v = torch.ones(2, 1, 4) * 4
    out = {
        "visibility_logits": v,
        "mask_quality_logits": torch.tensor([[[-6.0, -6.0, 1.0, -4.0]]]).expand_as(v),
        "hand_visible": v[:, :, :2] > 0,
    }
    _, active, rank = mask_scores(out, EvaluationConfig(min_mask_score=0.15))
    assert active[0, 0].tolist() == [True, True, True, False]
    assert composite(torch.full((4, 2, 2), 0.7), active[0, 0], rank[0, 0], 0.5).unique().item() == 3
    head = AnticipationHead(8, 2, 1, num_nouns=2, hand_slots=2, readout_heads=2).eval()
    model = SimpleNamespace(
        config=SimpleNamespace(num_hand_queries=2), action_labels=("a", "b"), anticipation_head=head
    )
    targets = SimpleNamespace(valid_indices=(0, 1), nouns=("x", "y"))
    relations = torch.randn(2, 1, 4, 8)
    v[0] = -10
    out.update(head(relations, v), entity_relation_features=relations)
    results = _action_probes(model, out, targets)
    assert results[0][0] is None and results[0][2][0] == 1
    assert results[1][0] is not None and results[1][1] is not None
