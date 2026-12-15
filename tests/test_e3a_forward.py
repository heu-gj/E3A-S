import io
from dataclasses import replace

import pytest
import torch
from torch import nn

from e3a import E3A, E3AStream
from e3a.config import ModelConfig
from e3a.models import e3a as model_module
from e3a.models.entity_interaction import EntityInteraction


class BackboneStub(nn.Module):
    token_dim = 8
    pixel_dim = 3

    def __init__(self, checkpoint, *, autocast, embed_dim):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, rgb, *, token_interaction, return_dense_features):
        scene = rgb.mean(dim=(2, 3, 4))[:, :, None, None] * self.scale
        return {
            "depth": rgb.mean(dim=2, keepdim=True) * self.scale,
            "dense_features": rgb,
            "camera_and_register_tokens": scene.expand(-1, -1, 2, 2 * self.token_dim),
        }, None


def test_e3a_forwards_rgb_and_saves_the_backbone_state(monkeypatch):
    monkeypatch.setattr(model_module, "VGGTOmegaBackbone", BackboneStub)
    config = ModelConfig(num_entity_queries=3, entity_dim=8, entity_attention_heads=2)
    model = E3A(config)
    rgb = torch.ones(1, 2, 3, 16, 16)
    timestamps = torch.tensor([[0.0, 1.0]])
    with torch.no_grad():
        model.backbone.scale.fill_(2)

    predictions, memory = model(rgb, timestamps)
    assert memory is None
    assert predictions["entity_tokens"].shape == (1, 2, 3, 8)
    assert predictions["mask_logits"].shape == (1, 2, 3, 16, 16)
    assert predictions["boxes_cxcywh"].shape == (1, 2, 3, 4)
    assert predictions["visibility_logits"].shape == (1, 2, 3)
    assert "action_segmentation_logits" not in predictions
    torch.testing.assert_close(predictions["depth"], torch.full((1, 2, 1, 16, 16), 2.0))
    with pytest.raises(ValueError, match="frame_timestamps_sec"):
        model(rgb, timestamps[:, :1])
    with pytest.raises(ValueError, match="finite and strictly increasing"):
        model(rgb, timestamps.flip(dims=(1,)))
    with pytest.raises(ValueError, match="finite and strictly increasing"):
        model(rgb, torch.tensor([[0.0, torch.inf]]))

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = E3A(config)
    restored.load_state_dict(torch.load(buffer, weights_only=True), strict=True)
    torch.testing.assert_close(restored(rgb, timestamps)[0]["depth"], predictions["depth"])


def test_memory_ablation_uses_identical_shared_parameter_initialization(monkeypatch):
    monkeypatch.setattr(model_module, "VGGTOmegaBackbone", BackboneStub)
    base = ModelConfig(
        num_entity_queries=3, entity_dim=8, entity_attention_heads=2, action_labels=["grasp"]
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        without_memory = E3A(base).state_dict()
        torch.manual_seed(42)
        with_memory = E3A(replace(base, memory=replace(base.memory, enabled=True))).state_dict()

    for name, parameter in without_memory.items():
        assert torch.equal(parameter, with_memory[name]), name


def test_segmentation_head_trains_shared_entities_alongside_forecast(monkeypatch):
    monkeypatch.setattr(model_module, "VGGTOmegaBackbone", BackboneStub)
    config = ModelConfig(
        num_entity_queries=3,
        entity_dim=8,
        entity_attention_heads=2,
        action_labels=["grasp"],
        segmentation_labels=["grasp", "rest"],
    )
    model = E3A(config)
    rgb = torch.rand(1, 3, 3, 16, 16)
    timestamps = torch.arange(3)[None].float()
    predictions, _ = model(rgb, timestamps)
    actions = predictions["action_segmentation_logits"]
    assert actions.shape == (1, 3, 2)
    assert "future_verb_logits" in predictions
    actions[..., 0].sum().backward()
    assert model.entity_queries.grad.abs().sum() > 0
    assert model.relation_head.sender.weight.grad.abs().sum() > 0
    disabled, _ = model(rgb, timestamps, segment_actions=False)
    assert "action_segmentation_logits" not in disabled
    assert "future_verb_logits" in disabled


def test_entity_interaction_reads_in_both_modes_and_writes_only_scene_registers():
    layer = EntityInteraction(backbone_dim=8, entity_dim=8, num_heads=2)
    tokens = torch.randn(1, 2, 6, 8)
    queries = torch.randn(1, 2, 3, 8, requires_grad=True)

    unchanged, read_only = layer(tokens, queries, 3, write_scene_registers=False)
    updated, read_write = layer(tokens, queries, 3, write_scene_registers=True)

    assert unchanged is tokens
    assert not torch.equal(read_only, queries)
    torch.testing.assert_close(read_write, read_only)
    assert torch.equal(updated[:, :, :1], tokens[:, :, :1])
    assert torch.equal(updated[:, :, 3:], tokens[:, :, 3:])
    assert not torch.equal(updated[:, :, 1:3], tokens[:, :, 1:3])

    updated[:, :, 1:3].square().mean().backward()
    assert queries.grad is not None and queries.grad.abs().sum() > 0
    assert layer.write_gate.grad is not None and layer.write_gate.grad.abs() > 0


def test_synchronized_views_share_slots_and_require_matching_timestamps(monkeypatch):
    monkeypatch.setattr(model_module, "VGGTOmegaBackbone", BackboneStub)
    model = E3A(ModelConfig(num_entity_queries=3, entity_dim=8, entity_attention_heads=2))
    rgb = torch.ones(1, 4, 3, 16, 16)
    times = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    views = torch.tensor([[0, 1, 0, 1]])
    outputs, memory = model(rgb, times, view_indices=views)
    assert outputs["mask_logits"].shape[:3] == (1, 4, 3)
    assert memory is None
    with pytest.raises(ValueError, match="alternating ego/exo"):
        model(rgb, times, view_indices=views.flip(dims=(1,)))


def test_stream_returns_only_current_frame_and_rolls_observations(monkeypatch):
    monkeypatch.setattr(model_module, "VGGTOmegaBackbone", BackboneStub)
    model = E3A(ModelConfig(num_entity_queries=3, entity_dim=8, entity_attention_heads=2)).eval()
    stream = E3AStream(model, window_size=2)
    for time in range(3):
        image = torch.full((1, 3, 16, 16), time / 2)
        prediction = stream.step(image, time)
        assert prediction.frame["depth"].shape == (1, 1, 16, 16)
        torch.testing.assert_close(prediction.frame["depth"], image[:, :1])
    assert list(stream.timestamps) == [torch.tensor([1.0]), torch.tensor([2.0])]
    with pytest.raises(ValueError, match="increase"):
        stream.step(image, 2)
    stream.reset()
    assert stream.step(image, 0).timestamp_sec.item() == 0


def test_episode_passes_epic_cutoff_only_to_forecast_and_loads_legacy_weights(monkeypatch):
    from e3a.checkpoint import checkpoint_model_config, model_metadata
    from e3a.models.episode import forward_window

    monkeypatch.setattr(model_module, "VGGTOmegaBackbone", BackboneStub)
    config = ModelConfig(
        num_entity_queries=3,
        entity_dim=8,
        entity_attention_heads=2,
        action_labels=["0", "1"],
        noun_labels=["0", "1"],
    )
    old = E3A(config)
    metadata = {k: v for k, v in model_metadata(config).items() if not k.startswith("forecast_")}
    upgraded = replace(config, forecast_align_slots=True, forecast_layers=1)
    restored = E3A(checkpoint_model_config(upgraded, {"model_config": metadata}))
    restored.load_state_dict(old.state_dict(), strict=True)
    assert restored.forecast_history is None
    model = E3A(upgraded)
    window = {
        "rgb": torch.rand(1, 3, 3, 16, 16),
        "frame_timestamps_sec": torch.tensor([[0.0, 0.5, 1.0]], dtype=torch.float64),
        "protocol_cutoff_sec": torch.tensor([1.5]),
    }
    predicted, _ = forward_window(model, window, "cpu")
    current, _ = model(window["rgb"], window["frame_timestamps_sec"])
    torch.testing.assert_close(predicted["mask_logits"], current["mask_logits"])
    assert not torch.allclose(predicted["future_noun_logits"], current["future_noun_logits"])
    window["protocol_cutoff_sec"] = torch.tensor([0.5])
    with pytest.raises(ValueError, match="Protocol cutoff"):
        forward_window(model, window, "cpu")
    with pytest.raises(ValueError, match="pair motion"):
        E3A(replace(upgraded, forecast_pair_motion=True))
