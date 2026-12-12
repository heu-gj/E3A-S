import torch

from e3a.models.heads.entity import EntityHead


def test_entity_head_seeds_queries_and_decodes_competitive_refined_masks():
    torch.manual_seed(7)
    head = EntityHead(entity_dim=8, pixel_dim=6, num_queries=3)
    entities = torch.randn(2, 2, 3, 8, requires_grad=True)
    dense = torch.randn(2, 2, 6, 8, 12, requires_grad=True)
    rgb = torch.rand(2, 2, 3, 32, 48)

    seeded, proposal_logits = head.seed_entities(entities, dense)
    outputs = head(
        seeded,
        dense,
        (32, 48),
        rgb=rgb,
        proposal_logits=proposal_logits,
    )

    assert seeded.shape == entities.shape
    assert proposal_logits.shape == (2, 2, 8, 12)
    assert outputs["proposal_logits"].shape == (2, 2, 8, 12)
    assert outputs["mask_logits"].shape == (2, 2, 3, 32, 48)
    assert outputs["entity_assignment_logits"].shape == (2, 2, 4, 8, 12)

    assignment = outputs["entity_assignment_logits"].softmax(dim=2)
    torch.testing.assert_close(assignment.sum(dim=2), torch.ones_like(assignment[:, :, 0]))
    mask_probabilities = outputs["mask_logits"].sigmoid()
    assert torch.all(mask_probabilities.sum(dim=2) <= 1 + 1e-5)

    objective = outputs["mask_logits"].square().mean() + proposal_logits.square().mean()
    objective.backward()
    assert entities.grad is not None and entities.grad.abs().sum() > 0
    assert head.proposal_score.weight.grad is not None
    assert head.proposal_score.weight.grad.abs().sum() > 0
    assert head.proposal_projection.weight.grad is not None
    assert head.proposal_projection.weight.grad.abs().sum() > 0
    assert head.background_projection.weight.grad is not None
    assert head.background_projection.weight.grad.abs().sum() > 0
    assert head.refine_half.output.weight.grad is not None
    assert head.refine_full.output.weight.grad is not None


def test_spatial_proposals_do_not_overwrite_persistent_slots():
    torch.manual_seed(11)
    head = EntityHead(entity_dim=8, pixel_dim=6, num_queries=3)
    entities = torch.randn(1, 2, 3, 8)
    dense = torch.randn(1, 2, 6, 8, 12)
    slot_mask = torch.tensor([[False, True, False]])

    seeded, _ = head.seed_entities(entities, dense, slot_mask=slot_mask)

    torch.testing.assert_close(seeded[:, :, 0], entities[:, :, 0])
    torch.testing.assert_close(seeded[:, :, 2], entities[:, :, 2])
    assert not torch.equal(seeded[:, :, 1], entities[:, :, 1])


def test_only_real_local_maxima_seed_available_slots():
    head = EntityHead(entity_dim=4, pixel_dim=1, num_queries=3)
    with torch.no_grad():
        head.proposal_score.weight.fill_(1)
        head.proposal_score.bias.zero_()
    entities = torch.zeros(1, 1, 3, 4)
    dense = torch.arange(8 * 8, dtype=torch.float32).reshape(1, 1, 1, 8, 8)

    seeded, _ = head.seed_entities(entities, dense)

    assert not torch.equal(seeded[:, :, 0], entities[:, :, 0])
    torch.testing.assert_close(seeded[:, :, 1:], entities[:, :, 1:])
