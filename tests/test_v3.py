import torch
from torch.nn import functional as F

from e3a.models.heads.anticipation import AnticipationHead
from e3a.models.v2 import resolve_instances
from e3a.models.v3 import geometry_grid, ownership_scores


def test_pointer_preserves_slots_history_and_unlocalized_fallback():
    head = AnticipationHead(16, 3, 1, 4, readout_heads=2, hand_slots=2, interaction_pointer=True)
    x = torch.randn(2, 3, 5, 16)
    vis = torch.full((2, 3, 5), -30.0)
    vis[:, :, 0] = 10
    vis[0, 0, 3] = 10
    out = head.eval()(x, vis)
    target = out["future_target_logits"]
    assert target.shape == (2, 6)
    assert target.isfinite().tolist() == [
        [False, False, False, True, False, True],
        [False, False, False, False, False, True],
    ]
    assert target.softmax(-1)[1, -1] == 1
    F.cross_entropy(target, torch.tensor([3, 5])).backward()
    assert head.pointer.weight.grad.abs().sum() > 0
    assert out["future_noun_logits"].shape == (2, 6, 4)


def test_ownership_background_hand_reservation_and_gradients():
    logits = torch.tensor(
        [[[8.0, -9.0], [-9.0, -9.0], [10.0, -9.0], [10.0, -9.0]]], requires_grad=True
    )
    vis = torch.tensor([[8.0, -8.0, 9.0, 8.0]], requires_grad=True)
    scores = ownership_scores(logits, F.logsigmoid(vis))
    probs = scores.softmax(1)
    assert probs[0, -1, 1] > 0.99
    torch.testing.assert_close(probs.sum(1), torch.ones(1, 2))
    F.cross_entropy(scores[:, :, 0], torch.tensor([0])).backward()
    assert logits.grad[0, 0, 0] < 0 and vis.grad[0, 2] > 0
    masks, _ = resolve_instances(logits.view(1, 1, 4, 1, 2), vis[:, None], ownership=True)
    assert (masks >= 0).flatten().tolist() == [True, False] + [False] * 6


def test_geometry_common_scale_and_invalid_window():
    depth = torch.ones(2, 2, 8, 8, 1)
    depth[0, 1] *= 2
    depth[1] = 0
    data = {
        "depth": depth,
        "camera_from_world": torch.eye(3, 4).expand(2, 2, 3, 4),
        "intrinsics": torch.eye(3).expand(2, 2, 3, 3),
    }
    _, valid, pos = geometry_grid(data, (4, 4))
    assert not valid[1].any() and not pos[1].any()
    assert (pos[0, 1, ..., 2] > pos[0, 0, ..., 2]).all()
    torch.testing.assert_close(pos, geometry_grid(dict(data, depth=depth * 13), (4, 4))[2])


def test_pointer_uses_hand_side_without_adding_candidates():
    torch.manual_seed(13)
    head = AnticipationHead(16, 3, 1, readout_heads=2, hand_slots=2, interaction_pointer=True)
    x = torch.randn(1, 2, 4, 16)
    vis = torch.ones(1, 2, 4)

    def scores(t):
        return head(t, vis)["future_target_logits"][:, 2:]

    swapped = x[:, :, [1, 0, 2, 3]]
    torch.testing.assert_close(scores(x), scores(swapped))
    with torch.no_grad():
        head.pointer.weight[:, 16:32].copy_(torch.eye(16))
    assert not torch.allclose(scores(x), scores(swapped))
