from dataclasses import replace

import torch

from e3a.config import GeometryConfig
from e3a.geometry.alignment import GeometryMemory, Similarity, align_windows
from e3a.geometry.entity_state import commit_geometry, measure_entities
from e3a.training.geometry import geometry_losses
from e3a.training.losses import EntityLoss


def _anchors(points):
    anchors = points.flatten(2, 3)
    return GeometryMemory(
        grid=points.shape[-3:-1],
        timestamps=torch.tensor([[1.0]]),
        indices=torch.arange(anchors.shape[-2])[None, None],
        coarse_anchors=anchors,
        fine_anchors=anchors,
        valid=torch.ones_like(anchors[..., 0], dtype=torch.bool),
        coarse_centers=torch.zeros(1, 1, 3),
        coarse_center_valid=torch.ones(1, 1, dtype=torch.bool),
        fine_centers=torch.tensor([[[0.0, 0.0, 2.0]]]),
        fine_center_valid=torch.ones(1, 1, dtype=torch.bool),
        center_times=torch.tensor([[1.0]]),
        center_mask_areas=torch.tensor([[16]]),
        reference_from_window=Similarity.identity(points, valid=True),
        reference_start_sec=torch.tensor([0.0]),
    )


def test_sim3_handles_pose_scale_outliers_and_rejects_degenerate_anchors():
    y, x = torch.meshgrid(torch.arange(6), torch.arange(7), indexing="ij")
    source = torch.stack((x, y, torch.ones_like(x)), dim=-1).float()[None, None]
    rotation = torch.tensor([[0.0, -1, 0], [1.0, 0, 0], [0.0, 0, 1]])
    target = 1.7 * (source @ rotation.T) + torch.tensor([0.5, -2.0, 3.0])
    noisy = target.clone()
    noisy[:, :, 0, :5] += 20
    memory = _anchors(noisy)
    times = torch.tensor([[1.0]])
    valid = memory.valid.unflatten(-1, source.shape[-3:-1])
    config = GeometryConfig()
    estimated = align_windows(source, valid, times, memory, config, coarse=False)
    assert estimated.valid.all()
    torch.testing.assert_close(estimated.apply(source), target, atol=1e-4, rtol=0)
    assert not align_windows(source, valid, times + 1, memory, config, coarse=True).valid.any()
    assert not align_windows(source, ~valid, times, memory, config, coarse=True).valid.any()
    line = source.clone()
    line[..., 1] = 0
    assert not align_windows(line, valid, times, _anchors(line), config, coarse=False).valid.any()


def test_visible_surface_center_and_alignment_failure_start_a_new_reference():
    depth = torch.full((1, 1, 4, 4, 1), 2.0)
    camera = torch.eye(4)[:3][None, None]
    intrinsics = torch.tensor([[[[2.0, 0, 2], [0, 2.0, 2], [0, 0, 1.0]]]])
    predictions = {
        "depth": depth,
        "camera_from_world": camera,
        "intrinsics": intrinsics,
        "mask_logits": torch.full((1, 1, 1, 4, 4), 6.0),
        "visibility_logits": torch.tensor([[[6.0]]]),
        "new_observation_frames": torch.ones(1, 1, dtype=torch.bool),
    }
    config = GeometryConfig()
    measure_entities(predictions, config)
    torch.testing.assert_close(
        predictions["entity_centers_3d"], torch.tensor([[[[0.0, 0.0, 2.0]]]])
    )
    points = torch.ones(1, 1, 2, 2, 3)
    valid = torch.ones_like(points[..., 0], dtype=torch.bool)
    predictions.update(
        coarse_points=points,
        coarse_valid=valid,
        coarse_confidence_logits=torch.ones_like(valid, dtype=torch.float32),
    )
    previous = _anchors(points)
    shift = torch.tensor([[1.0, 0.0, 0.0]])
    transform = replace(Similarity.identity(points, valid=True), translation=shift)
    memory = commit_geometry(
        predictions, torch.tensor([[2.0]]), points, valid, config, previous, transform
    )
    assert predictions["entity_displacement_valid"].all()
    torch.testing.assert_close(predictions["entity_velocity_3d"], shift[:, None])
    assert memory.reference_start_sec.item() == 0
    predictions["entity_center_valid"].zero_()
    occluded = commit_geometry(
        predictions, torch.tensor([[3.0]]), points, valid, config, memory, transform
    )
    assert occluded.fine_center_valid.all()
    assert occluded.center_times.item() == 2
    assert not predictions["entity_displacement_valid"].any()
    assert occluded.center_mask_areas.item() == 16
    predictions["mask_logits"][..., 2:] = -6
    measure_entities(predictions, config)
    identity = Similarity.identity(points, valid=True)
    partial = commit_geometry(
        predictions, torch.tensor([[3.5]]), points, valid, config, memory, identity
    )
    assert partial.center_mask_areas.item() == 8
    assert predictions["entity_center_valid"].all()
    assert not predictions["entity_displacement_valid"].any()
    assert predictions["entity_velocity_3d"].count_nonzero() == 0
    predictions["entity_center_valid"].fill_(True)
    failed = Similarity.identity(points, valid=False)
    memory = commit_geometry(
        predictions, torch.tensor([[4.0]]), points, valid, config, occluded, failed
    )
    assert not predictions["entity_displacement_valid"].any()
    assert predictions["entity_velocity_3d"].count_nonzero() == 0
    assert memory.reference_start_sec.item() == 4


def test_registered_depth_and_matched_centers_operate_without_metric_scale():
    depth = torch.arange(1.0, 17).reshape(1, 1, 4, 4, 1)
    camera = torch.eye(4)[:3][None, None]
    intrinsics = torch.tensor([[[[2.0, 0, 2], [0, 2.0, 2], [0, 0, 1.0]]]])
    predictions = {
        "depth": depth,
        "camera_from_world": camera,
        "intrinsics": intrinsics,
        "coarse_depth": torch.ones(1, 1, 2, 2, requires_grad=True),
        "coarse_confidence_logits": torch.zeros(1, 1, 2, 2),
        "coarse_camera_from_world": camera,
        "coarse_intrinsics": intrinsics,
        "mask_logits": torch.full((1, 1, 1, 4, 4), 6.0, requires_grad=True),
    }
    annotations = {
        "depth_raw": (depth.squeeze(-1) * 1000).unsqueeze(2),
        "depth_valid": torch.ones(1, 1, 1, 4, 4, dtype=torch.bool),
        "instance_map": torch.ones(1, 1, 4, 4, dtype=torch.long),
        "pixel_valid": torch.ones(1, 1, 4, 4, dtype=torch.bool),
        "mask_available": torch.ones(1, 1, dtype=torch.bool),
        "intrinsics": intrinsics[:, 0],
        "intrinsics_valid": torch.ones(1, dtype=torch.bool),
    }
    supervision = EntityLoss(
        torch.tensor(0.0), {}, 0, 0, {}, [(torch.tensor([1]), torch.tensor([0]))], []
    )
    losses = geometry_losses(
        predictions, annotations, GeometryConfig(use_registered_depth=True), supervision
    )
    assert losses["registered_depth"][0].item() > 0
    assert losses["registered_centers"][0].item() < 1e-10
    losses["registered_depth"][0].backward()
    assert predictions["coarse_depth"].grad.norm() > 0
