import torch

from e3a.models.heads.entity import EntityHead


def test_entity_head_rgb_refinement_shapes_and_gradients():
    torch.manual_seed(7)
    head = EntityHead(entity_dim=32, pixel_dim=24)
    entities = torch.randn(2, 3, 4, 32, requires_grad=True)
    dense = torch.randn(2, 3, 24, 8, 12, requires_grad=True)
    rgb = torch.rand(2, 3, 3, 32, 48, requires_grad=True)

    outputs = head(entities, dense, (32, 48), rgb=rgb)

    assert outputs["mask_logits"].shape == (2, 3, 4, 32, 48)
    assert outputs["visibility_logits"].shape == (2, 3, 4)
    assert outputs["boxes_cxcywh"].shape == (2, 3, 4, 4)
    assert torch.isfinite(outputs["mask_logits"]).all()

    outputs["mask_logits"].square().mean().backward()
    assert entities.grad is not None and torch.isfinite(entities.grad).all()
    assert dense.grad is not None and torch.isfinite(dense.grad).all()
    final_projection = head.mask_refinement[-1]
    assert final_projection.weight.grad is not None
    assert final_projection.weight.grad.abs().sum() > 0


def test_entity_head_keeps_legacy_rgb_optional_path():
    head = EntityHead(entity_dim=32, pixel_dim=24)
    entities = torch.randn(1, 2, 3, 32)
    dense = torch.randn(1, 2, 24, 8, 12)

    outputs = head(entities, dense, (32, 48))

    assert outputs["mask_logits"].shape == (1, 2, 3, 32, 48)
    assert torch.isfinite(outputs["mask_logits"]).all()


def test_entity_head_rejects_misaligned_rgb_shape():
    head = EntityHead(entity_dim=32, pixel_dim=24)
    entities = torch.randn(1, 2, 3, 32)
    dense = torch.randn(1, 2, 24, 8, 12)
    rgb = torch.rand(1, 2, 1, 32, 48)

    try:
        head(entities, dense, (32, 48), rgb=rgb)
    except ValueError as error:
        assert "rgb must have shape" in str(error)
    else:
        raise AssertionError("Invalid RGB shape should be rejected.")
