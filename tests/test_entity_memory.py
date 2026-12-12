from dataclasses import replace

import torch

from e3a.config import EntityLossConfig, MemoryConfig
from e3a.data.entity_targets import build_entity_targets
from e3a.models.entity_memory import EntityMemoryUpdate
from e3a.models.heads.anticipation import AnticipationHead
from e3a.training.matching import match_entities


def _memory_module(config=None):
    module = EntityMemoryUpdate(2, 2, config or MemoryConfig()).eval()
    with torch.no_grad():
        module.query.weight.copy_(torch.eye(2))
        module.query.bias.zero_()
        module.background.weight.zero_()
        module.background.bias.zero_()
    return module


def test_short_occlusion_preserves_id_and_expired_slots_get_new_ids():
    module = _memory_module(MemoryConfig(retire_after_sec=3.0))
    queries = torch.eye(2).unsqueeze(0)
    entities = queries.unsqueeze(1).expand(-1, 2, -1, -1)
    patches = torch.tensor([[[[1.0, 0.0]], [[1.0, 0.0]]]])
    reliable = torch.full((1, 2, 2), 10.0)
    times = torch.tensor([[0.0, 1.0]])
    initial = module.initial(queries, times)

    born, _ = module.commit(initial, entities, patches, reliable, times)
    assert born.ids.tolist() == [[1, 0]]
    occluded, status = module.commit(
        born, entities, patches, reliable * torch.tensor([[[1], [-1]]]), torch.tensor([[1.0, 2.0]])
    )
    assert status["new_observation_frames"].tolist() == [[False, True]]
    assert status["entity_occluded"].tolist() == [[True, False]]
    assert torch.equal(born.identity, occluded.identity)
    assert occluded.last_seen_sec[0, 0] == 1.0

    lost, status = module.commit(occluded, entities, patches, -reliable, torch.tensor([[3.0, 4.0]]))
    assert status["entity_lost"].tolist() == [[True, False]]
    assert not module.read_tokens(lost).any()
    recovered, status = module.commit(lost, entities, patches, reliable, torch.tensor([[4.0, 5.0]]))
    assert recovered.ids.tolist() == [[2, 0]]
    assert status["entity_lost"].tolist() == [[False, False]]
    assert recovered.last_seen_sec[0, 0] == 5.0
    assert module.initial(queries, times).ids.count_nonzero() == 0


def test_slot_retirement_and_birth_are_independent_of_window_boundaries():
    module = _memory_module(MemoryConfig(retire_after_sec=4.0))
    queries = torch.tensor([[[1.0, 0.0]]])
    entities = torch.eye(2)[None, :, None, :]
    visibility = torch.full((1, 2, 1), 10.0)
    times = torch.tensor([[0.0, 10.0]])
    initial = module.initial(queries, times)

    combined, full = module.commit(
        initial, entities, entities, visibility, times, initial_queries=queries
    )
    first, _ = module.commit(
        initial,
        entities[:, :1],
        entities[:, :1],
        visibility[:, :1],
        times[:, :1],
        initial_queries=queries,
    )
    split, overlap = module.commit(
        first, entities, entities, visibility, times, initial_queries=queries
    )

    assert full["entity_frame_ids"].tolist() == [[[1], [2]]]
    assert overlap["entity_frame_ids"].tolist() == [[[0], [2]]]
    assert combined.ids.tolist() == split.ids.tolist() == [[2]]
    assert combined.first_seen_sec.tolist() == split.first_seen_sec.tolist() == [[10.0]]
    torch.testing.assert_close(combined.identity, split.identity)
    torch.testing.assert_close(combined.state, split.state)

    expired, status = module.commit(
        first, entities, entities, -visibility, times, initial_queries=queries
    )
    assert expired.ids.tolist() == [[0]]
    assert not status["entity_lost"].any()


def test_second_window_forecast_trains_the_first_window_existing_identity_write():
    module = _memory_module().train()
    head = AnticipationHead(2, 2, 2.0)
    queries = torch.eye(2).unsqueeze(0)
    entities = queries.unsqueeze(1)
    patches = torch.tensor([[[[0.8, 0.6]]]])
    visibility = torch.full((1, 1, 2), 9.0)
    times = torch.tensor([[1.0]])
    incoming = replace(
        module.initial(queries, times),
        ids=torch.tensor([[1, 0]]),
        presence=torch.tensor([[0.8, 0.0]]),
        cutoff_sec=torch.zeros(1),
        first_seen_sec=torch.tensor([[0.0, -torch.inf]]),
        last_seen_sec=torch.tensor([[0.0, -torch.inf]]),
        next_id=torch.tensor([2]),
    )

    def forecast(detach):
        first, diagnostics = module.commit(incoming, entities, patches, visibility, times)
        first.identity.retain_grad()
        diagnostics["entity_identity_gate"].retain_grad()
        later = entities + module.read_tokens(first.detach() if detach else first).unsqueeze(1)
        outputs = head(later, visibility)
        outputs["future_event_logits"].sum().backward()
        return first.identity.grad, diagnostics["entity_identity_gate"].grad

    identity_grad, gate_grad = forecast(detach=False)
    assert identity_grad[0, 0].abs().sum() > 0
    assert gate_grad[0, 0].abs() > 0
    assert forecast(detach=True) == (None, None)


def test_dormant_identity_can_only_reactivate_with_matching_appearance():
    module = _memory_module(MemoryConfig(retire_after_sec=6.0))
    queries = torch.tensor([[[1.0, 0.0]]])
    entity = queries.unsqueeze(1)
    presence = torch.full((1, 1, 1), 10.0)
    initial = module.initial(queries, torch.tensor([[0.0]]))
    born, _ = module.commit(initial, entity, entity, presence, torch.tensor([[0.0]]))
    dormant, info = module.commit(born, entity, entity, -presence, torch.tensor([[3.0]]))
    assert info["entity_lost"].item() and not module.read_tokens(dormant).any()
    _, unrelated = module.commit(
        dormant, entity.flip([-1]), entity.flip([-1]), presence, torch.tensor([[4.0]])
    )
    assert unrelated["entity_lost"].item() and not unrelated["entity_observed"].item()
    _, seen = module.commit(dormant, entity, entity, presence, torch.tensor([[4.0]]))
    assert seen["entity_ids"].item() == 1 and seen["entity_observed"].item()


def test_later_matching_reserves_an_absent_earlier_track_slot():
    ids = torch.tensor([[[[2, 0], [0, 0]]]])
    targets = build_entity_targets(
        {
            "instance_map": ids,
            "pixel_valid": ids >= 0,
            "mask_available": torch.ones(1, 1, dtype=torch.bool),
        },
        0,
        torch.device("cpu"),
    )
    predictions = {
        "mask_logits": torch.zeros(1, 2, 2, 2),
        "boxes_cxcywh": torch.full((1, 2, 4), 0.5),
        "visibility_logits": torch.tensor([[9.0, -9.0]]),
    }
    slots, tracks = match_entities(
        predictions, targets, EntityLossConfig(), reserved=(torch.tensor([1]), torch.tensor([0]))
    )
    assert slots.tolist() == [1]
    assert tracks.tolist() == [0]



def test_memory_consumes_the_mask_heads_shared_entity_pixel_assignment():
    module = _memory_module()
    queries = torch.eye(2).unsqueeze(0)
    entities = queries.unsqueeze(1)
    patches = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    visibility = torch.full((1, 1, 2), 10.0)
    timestamps = torch.tensor([[0.0]])
    assignment = torch.tensor(
        [[[[[10.0, -10.0]], [[-10.0, -10.0]], [[-10.0, 10.0]]]]]
    )

    memory, diagnostics = module.commit(
        module.initial(queries, timestamps),
        entities,
        patches,
        visibility,
        timestamps,
        assignment_logits=assignment,
        patch_grid=(1, 2),
    )

    assert memory.ids.tolist() == [[1, 0]]
    patch_logits = diagnostics["entity_patch_logits"]
    assert patch_logits.shape == (1, 1, 3, 2)
    assert patch_logits[0, 0, 0, 0] > patch_logits[0, 0, -1, 0]
    assert patch_logits[0, 0, -1, 1] > patch_logits[0, 0, 0, 1]
