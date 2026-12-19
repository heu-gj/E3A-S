import torch

from e3a.config import EntityLossConfig
from e3a.models.v2 import resolve_instances
from e3a.training.losses import compute_entity_loss


def test_exclusive_surfaces_missing_hand_duplicates_and_empty():
    x = torch.full((1, 2, 6, 4, 4), -4.0)
    x[:, :, :3, :, :2] = 4  # both hands and generic duplicate
    x[:, :, 3:5, :, 2:] = 4  # duplicate object
    x[:, 1, 1, :, :2] = -4
    vis = torch.tensor([[[2.0, 1.0, 6.0, 4.0, 3.0, 1.0], [2.0, -1.0, 6.0, 4.0, 3.0, 1.0]]])
    masks, scores = resolve_instances(x, vis)
    assert (scores >= 0).tolist() == [[[True, False, False, True, False, False]] * 2]
    assert ((masks >= 0).sum(2) == 1).all()
    assert torch.equal(masks[:, :, 0] >= 0, x[:, :, 0] >= 0)
    assert torch.equal(masks[:, :, 3] >= 0, x[:, :, 3] >= 0)
    # An entirely absent pair must not force a winner.
    assert (resolve_instances(x, vis.fill_(-3))[1] < 0).all()


def test_ownership_positive_hand_unknown_side_and_void():
    ids = torch.tensor([[[[1, 0], [-1, -1]]]])
    ann = {
        "instance_map": ids,
        "pixel_valid": ids >= 0,
        "mask_available": torch.tensor([[True]]),
        "frame_local_instances": torch.tensor([True]),
        "hand_instance_ids": torch.tensor([[[1, -1]]]),
    }
    logits = torch.zeros(1, 1, 4, 2, 2, requires_grad=True)
    vis = torch.zeros(1, 1, 4, requires_grad=True)
    pred = {
        "hand_visible": vis[:, :, :2] > 0,
        "visibility_logits": vis,
        "mask_logits": logits,
        "boxes_cxcywh": torch.full((1, 1, 4, 4), 0.5),
    }
    loss = compute_entity_loss(pred, ann, EntityLossConfig(ownership=1))
    loss.components["ownership"].backward(retain_graph=True)
    grad = logits.grad[0, 0]
    assert grad[0, 0, 0] < 0 and (grad[1:, 0, 0] > 0).all()
    assert grad[:, :, 1].count_nonzero() == grad[:, 1, :].count_nonzero() == 0
    loss.total.backward()
    assert vis.grad[0, 0, 1] == 0


def test_decoder_can_fit_one_hand_and_an_object():
    """Controlled optimization check, not a generalization benchmark."""
    from e3a.config import MatchingConfig, ModelConfig
    from e3a.models.v2 import WindowDecoder

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        cfg = ModelConfig(entity_dim=64, num_hand_queries=2, num_entity_queries=8)
        head = WindowDecoder(cfg, 32, 64)
        q = torch.nn.Parameter(0.02 * torch.randn(8, 64))
        opt = torch.optim.AdamW([q, *head.parameters()], lr=0.001)
        ids = torch.zeros(1, 1, 64, 64, dtype=torch.long)
        ids[:, :, 8:32, 8:32] = 1
        ids[:, :, 35:55, 40:55] = 2
        ann = {
            "instance_map": ids,
            "pixel_valid": ids >= 0,
            "mask_available": torch.tensor([[True]]),
            "frame_local_instances": torch.tensor([True]),
            "hand_instance_ids": torch.tensor([[[1, 0]]]),
            "exhaustive_objects": torch.tensor([[True]]),
        }
        args = (
            q,
            torch.zeros(1, 1, 64),
            torch.randn(1, 1, 32, 16, 16),
            torch.randn(1, 4, 4, 64),
            (64, 64),
        )
        for _ in range(40):
            out = head(*args)
            out["hand_visible"] = out["visibility_logits"][:, :, :2] > 0
            loss = compute_entity_loss(
                out,
                ann,
                EntityLossConfig(
                    ownership=0.5, aux_mask=1, mask_dice=4, mask_bce=2, box_l1=0, box_giou=0
                ),
                matching=MatchingConfig(box_l1=0, box_giou=0),
            )
            opt.zero_grad()
            loss.total.backward()
            opt.step()
        assert loss.components["mask_dice"] < 0.15
        with torch.no_grad():
            pred = head.eval()(*args)
            active = pred["visibility_logits"][0, 0] >= 0
            assert active[0] and not active[1] and active[2:].sum() == 1
            for mask, instance in zip(pred["mask_logits"][0, 0, active] >= 0, [1, 2], strict=True):
                truth = ids[0, 0] == instance
                assert (mask & truth).sum() > 0.8 * (mask | truth).sum()


def test_resolved_pool_drops_foreign_pixels_and_empty_queries():
    from e3a.models.v2 import pool_instances

    pixels = torch.tensor([[[[2.0, 200.0]]]])
    scores = torch.tensor([[[[5.0, -20.0]], [[-20.0, -20.0]]]])
    pooled = pool_instances(scores, pixels, resolved=True)
    torch.testing.assert_close(pooled, torch.tensor([[[2.0], [0.0]]]))
    # Tiny raw probabilities must not produce the global feature average.
    scores.requires_grad_()
    result = pool_instances(scores, pixels)
    assert result[0, 1].abs().max() < 0.001
    result.sum().backward()
    assert scores.grad.isfinite().all()


def test_peak_3d_cost_scale_invalid_geometry_and_hands():
    from e3a.models.v2 import spatial_cost

    logits = torch.full((1, 4, 5, 9), -6.0)
    logits[:, :, :, :4] = 6
    xyz = torch.zeros(1, 1, 5, 9, 3)
    xyz[:, :, :, 5:, 0] = 2
    depth = torch.ones(1, 1, 5, 9)
    valid = depth.bool()
    cost = spatial_cost(logits, xyz, valid, depth)
    assert not cost[:, :2].any()
    assert not cost[:, :, 2, 1].any()
    assert cost[0, 2, 2, 7] > 0.99
    torch.testing.assert_close(cost, spatial_cost(logits, xyz * 5, valid, depth * 5))
    assert not spatial_cost(logits, xyz * float("nan"), ~valid, depth).any()
