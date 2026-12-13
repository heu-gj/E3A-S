import pytest
import torch

from e3a.models.heads.anticipation import AnticipationHead
from e3a.models.heads.forecast_history import ForecastHistory, _pair_features, _slot_weights


def test_history_aligns_by_mask_content_without_changing_the_anchor():
    # The same object occupies the left pixel in both frames but changes slot.
    dense = torch.tensor([[[[[1.0, 0.0]], [[0.0, 1.0]]]]]).expand(1, 2, 2, 1, 2)
    masks = torch.tensor([[[[[-6.0, 6.0]], [[6.0, -6.0]]], [[[6.0, -6.0]], [[-6.0, 6.0]]]]])
    visibility = torch.ones(1, 2, 2)
    association = _slot_weights(dense, masks, visibility)
    torch.testing.assert_close(association[0, 0], torch.eye(2).flip(0))
    torch.testing.assert_close(association[0, 1], torch.eye(2))


def test_forecast_is_invariant_to_earlier_slot_permutations_and_time_origin():
    torch.manual_seed(1)
    history = ForecastHistory(8, 2, 2, align_slots=True, motion=True).eval()
    head = AnticipationHead(8, 3, 2.0, num_nouns=4).eval()
    times = torch.tensor([[100.0, 100.5, 101.0], [20.0, 22.0, 23.0]])
    dense = torch.randn(2, 3, 4, 2, 2)
    relations = torch.randn(2, 3, 3, 8, requires_grad=True)
    pred = {
        "mask_logits": torch.randn(2, 3, 3, 4, 4, requires_grad=True),
        "visibility_logits": torch.randn(2, 3, 3),
        "entity_centers_3d": torch.randn(2, 3, 3, 3),
        "entity_center_valid": torch.ones(2, 3, 3, dtype=torch.bool),
    }

    def forecast(features, data, timestamps, lag):
        rel, vis, context = history(
            features, data, dense, timestamps, timestamps[:, -1] + lag, None
        )
        return head(rel, vis, temporal_context=context)

    def permute(value):
        return torch.cat((value[:, :-1].flip(2), value[:, -1:]), dim=1)

    first = forecast(relations, pred, times, 0.25)
    swapped = forecast(
        permute(relations), {k: permute(v) for k, v in pred.items()}, times + 8, 0.25
    )
    for key in first:
        torch.testing.assert_close(first[key], swapped[key], atol=1e-5, rtol=1e-5)
    later = forecast(relations, pred, times, 1.0)
    assert not torch.allclose(first["future_verb_logits"], later["future_verb_logits"])
    first["future_noun_logits"].square().mean().backward()
    for param in (history.query, history.motion.weight, relations, pred["mask_logits"]):
        assert param.grad.isfinite().all() and param.grad.abs().sum() > 0


def test_motion_uses_elapsed_seconds_and_respects_missing_geometry():
    centers = torch.tensor([[[[0, 0, 1], [2, 0, 1]], [[0, 0, 1], [1, 0, 1]]]]).float()
    valid = torch.ones(1, 2, 2, dtype=torch.bool)
    times = torch.tensor([[0.0, 0.5]])
    pairs = _pair_features(centers, valid, times)
    torch.testing.assert_close(pairs, _pair_features(centers * 7, valid, times))
    assert not pairs[:, :, 0, 0].any()
    assert pairs[0, 0, 0, 1, 5] == 0
    assert pairs[0, 1, 0, 1, 5] == 1
    assert pairs[0, 1, 0, 1, 4] > _pair_features(centers, valid, times * 2)[0, 1, 0, 1, 4] > 0
    valid[:, 0, 1] = False
    centers[:, 0, 1] = torch.nan
    masked = _pair_features(centers, valid, times)
    assert not masked[:, 0].any()
    assert not masked[..., 4:].any()
    assert not _pair_features(centers, torch.zeros_like(valid), times).any()


def test_history_respects_reserved_memory_and_all_invalid_frames():
    history = ForecastHistory(8, 2, 1, align_slots=True, motion=True)
    head = AnticipationHead(8, 2, 1.0)
    features = torch.randn(1, 2, 2, 8, requires_grad=True)
    times = torch.tensor([[1.0, 2.0]])
    valid = torch.tensor([[[False, False], [True, False]]])
    pred = {
        "visibility_logits": torch.ones(1, 2, 2),
        "entity_centers_3d": torch.full((1, 2, 2, 3), torch.nan),
        "entity_center_valid": torch.zeros_like(valid),
    }

    def forecast(x):
        rel, vis, context = history(x, pred, torch.empty(0), times, times[:, -1], valid)
        return head(rel, vis, frame_valid=valid, temporal_context=context)["future_verb_logits"]

    logits = forecast(features)
    assert logits.isfinite().all()
    torch.testing.assert_close(logits, forecast(features.masked_fill(~valid[..., None], 1000)))
    logits.sum().backward()
    assert features.grad.isfinite().all()
    assert not features.grad[~valid].any()


@pytest.mark.parametrize("slots", [1, 3])
def test_single_frame_no_geometry(slots):
    history = ForecastHistory(8, 2, 1, align_slots=True, motion=False)
    relations = torch.randn(1, 1, slots, 8)
    pred = {"visibility_logits": torch.zeros(1, 1, slots)}
    times = torch.zeros(1, 1)
    output, _, context = history(relations, pred, torch.empty(0), times, times[:, -1], None)
    torch.testing.assert_close(output, relations)
    assert context.shape == (1, slots, 8) and context.isfinite().all()
