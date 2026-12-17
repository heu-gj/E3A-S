"""Full-resolution geometry must preserve the old reductions and gradients."""

import pytest
import torch

from e3a.geometry import entity_state as geometry


@pytest.mark.parametrize("length", [1, 6, 17, 65536, 65537])
def test_sorted_median(length):
    rows = torch.randn(5, length, generator=torch.Generator().manual_seed(7))
    rows[0] = 1
    rows[1, 0] = float("nan")
    rows[2, 0] = float("inf")
    rows[3, -1] = -float("inf")
    actual = geometry._sorted_median(rows)
    torch.testing.assert_close(actual, rows.median(dim=1).values, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("grad", [True, False])
@pytest.mark.parametrize("threshold", [0.3, 0.5, 1.0])
def test_mask_geometry_parity(grad, threshold):
    gen = torch.Generator().manual_seed(11)
    points = torch.randn(2, 3, 9, 13, 3, generator=gen)
    valid = torch.rand(2, 3, 9, 13, generator=gen) > 0.25
    valid[0, 0] = False
    points[~valid] = float("nan")
    logits = torch.randn(2, 3, 5, 9, 13, generator=gen)
    logits[:, :, 0] = 0  # exactly on the default decision boundary
    original = logits.clone()
    inputs = logits.requires_grad_(grad), points.requires_grad_(grad)
    prob = logits.sigmoid()
    support = prob >= threshold
    expected = geometry.pool_centers(points, valid, prob.masked_fill(~support, 0))
    weights, area = geometry._mask_weights(logits, valid, threshold)
    actual = geometry._moments(points, valid, weights)
    torch.testing.assert_close(logits, original, atol=0, rtol=0)
    torch.testing.assert_close(area, (support & valid.unsqueeze(2)).sum((-1, -2)))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    if grad:

        def gradients(values):
            return torch.autograd.grad(values[0].sum() + values[2].sum(), inputs)

        torch.testing.assert_close(gradients(actual), gradients(expected), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_epic_depth_scale():
    depth = torch.rand(1, 8, 432, 768, 1, device="cuda")
    torch.testing.assert_close(
        geometry._depth_median(depth), depth.flatten(1).median(dim=1).values, atol=0, rtol=0
    )
