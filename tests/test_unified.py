import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from e3a import E3A
from e3a.checkpoint import checkpoint_model_config, model_metadata
from e3a.config import EntityLossConfig, ModelConfig, load_config
from e3a.data.datasets.visor import _hand_ids
from e3a.data.entity_targets import build_entity_targets
from e3a.data.loader import build_dataset
from e3a.evaluation.metrics import HandMetrics
from e3a.models.entity_interaction import EntityInteraction
from e3a.models.heads.anticipation import AnticipationHead
from e3a.training.losses import compute_entity_loss

ROOT = Path(__file__).resolve().parents[1]


def test_temporal_update_connects_frames_without_mixing_batch_items():
    torch.manual_seed(11)
    layer = EntityInteraction(8, 8, 2, temporal=True)
    tokens = torch.randn(2, 3, 6, 8, requires_grad=True)
    slots = torch.randn(2, 3, 4, 8)
    _, out = layer(tokens, slots, 2, write_scene_registers=False)
    out[0, -1].square().sum().backward()
    assert tokens.grad[0, 0].abs().sum() > 0
    assert tokens.grad[1].count_nonzero() == 0


def test_occluded_object_remains_a_candidate_but_hands_never_are():
    torch.manual_seed(12)
    head = AnticipationHead(8, 3, 2, num_nouns=4, readout_heads=2, hand_slots=2)
    features = torch.randn(1, 3, 4, 8, requires_grad=True)
    logits = torch.full((1, 3, 4), 8.0)
    logits[:, -1, 2] = -torch.inf
    for training in (True, False):
        out = head.train(training)(features, logits)
        probs = out["future_target_logits"].softmax(-1)
        assert probs[0, :2].sum() == 0 and probs[0, 2] > 0
        assert probs[0, -1] > 0
    out["future_verb_logits"][0, 2].sum().backward()
    assert features.grad[0, 0, 2].abs().sum() > 0
    assert features.grad[0, -1, 2].count_nonzero() == 0
    invisible = head(features, torch.full_like(logits, -20.0))
    assert invisible["future_target_logits"].softmax(-1)[0, -1] == 1
    empty = head(features, logits, frame_valid=torch.zeros_like(logits, dtype=torch.bool))
    assert empty["future_target_logits"].softmax(-1)[0, -1] == 1
    assert torch.isfinite(empty["future_noun_logits"]).all()


def test_fixed_side_matching_missing_masks_and_object_categories():
    ids = torch.tensor([[[[1, 2], [3, 0]], [[4, 0], [0, 0]], [[-1, -1], [-1, -1]]]])
    ann = {
        "instance_map": ids,
        "pixel_valid": ids >= 0,
        "mask_available": torch.tensor([[True, True, False]]),
        "frame_local_instances": torch.tensor([True]),
        "hand_instance_ids": torch.tensor([[[3, 1], [0, -1], [-1, -1]]]),
        "semantic_map": torch.tensor([[[[301, 2], [300, 0]], [[1, 0], [0, 0]], [[-1] * 2] * 2]]),
    }
    # Intentionally make each hand query prefer the wrong side.
    masks = torch.full((1, 3, 3, 2, 2), -3.0)
    masks[0, 0, 0, 0, 0] = masks[0, 0, 1, 1, 0] = 3
    vis = torch.zeros(1, 3, 3, requires_grad=True)
    pred = {
        "hand_visible": vis[:, :, :2] > 0,
        "visibility_logits": vis,
        "mask_logits": masks,
        "boxes_cxcywh": torch.full((1, 3, 3, 4), 0.5),
        "entity_class_logits": torch.zeros(1, 3, 3, 3, requires_grad=True),
    }
    loss = compute_entity_loss(pred, ann, EntityLossConfig())
    targets, slots = loss.reservations[0]
    assert dict(zip(targets.tolist(), slots.tolist())) == {1: 1, 2: 2, 3: 0, 4: 2}
    assert loss.visibility_observations == 5
    assert loss.future_counts["entity_category"] == 2
    loss.total.backward()
    assert vis.grad[0, 1, 0] > 0 and vis.grad[0, 1, 1] == 0
    assert vis.grad[0, 2].count_nonzero() == 0
    metrics = HandMetrics()
    metrics.update(
        masks[0] > 0,
        vis[0] >= 0,
        build_entity_targets(ann, 0, "cpu"),
        ann["hand_instance_ids"][0],
        0.5,
    )
    assert metrics.compute()["hand_mask_recall"] == 0
    assert metrics.compute()["hand_absent_fpr"] == 1
    assert _hand_ids([{"name": "glove", "on_which_hand": "right"}], 5, True) == [0, 6]
    assert _hand_ids([], 0, False) == [-1, -1]
    assert _hand_ids([{"name": "hand"}], 0, True) == [-1, -1]


def test_unified_rejects_slot_remapping_and_restores_legacy_config():
    config = ModelConfig(num_hand_queries=2, forecast_last_query=True, forecast_align_slots=True)
    with pytest.raises(ValueError, match="slot remapping"):
        E3A(config)
    with pytest.raises(ValueError, match="hand queries"):
        E3A(ModelConfig(num_entity_queries=2, num_hand_queries=2))
    old = model_metadata(ModelConfig())
    for key in (
        "num_hand_queries",
        "forecast_last_query",
        "entity_temporal_attention",
        "entity_pair_bias",
        "entity_num_classes",
    ):
        old.pop(key)
    assert checkpoint_model_config(config, {"model_config": old}) == ModelConfig()


@pytest.fixture
def unified_clip(tmp_path, monkeypatch):
    monkeypatch.setenv("EPIC_RGB_ROOT", str(tmp_path))
    monkeypatch.setenv("EPIC_ANNOTATIONS", str(tmp_path))
    monkeypatch.setenv("VISOR_ROOT", str(tmp_path))
    monkeypatch.delenv("VGGT_OMEGA_CHECKPOINT", raising=False)
    (tmp_path / "EPIC_100_video_info.csv").write_text("video_id,fps\nP01_01,4\n")
    (tmp_path / "EPIC_100_train.csv").write_text(
        "video_id,narration_id,start_timestamp,stop_timestamp,verb_class,noun_class\n"
        "P01_01,clip,00:00:05.10,00:00:06,2,5\n"
    )
    video = tmp_path / "P01/videos/P01_01.MP4"
    video.parent.mkdir(parents=True)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 4, (64, 64))
    if not writer.isOpened():
        pytest.skip("mp4v encoder not available")
    for i in range(24):
        writer.write(np.full((64, 64, 3), 10 * i, dtype=np.uint8))
    writer.release()
    root = tmp_path / "GroundTruth-SparseAnnotations"
    frames = root / "rgb_frames/train/P01/P01_01"
    frames.mkdir(parents=True)
    labels = root / "annotations/train"
    labels.mkdir(parents=True)
    name = "P01_01_frame_0000000017.jpg"
    assert cv2.imwrite(str(frames / name), np.zeros((64, 64, 3), np.uint8))
    (tmp_path / "frame_mapping.json").write_text(json.dumps({"P01_01": {name: name}}))
    row = {
        "image": {"name": name},
        "annotations": [
            {
                "id": "a",
                "name": "left hand",
                "in_contact_object": "b",
                "class_id": 300,
                "segments": [[[1, 1], [10, 1], [1, 10]]],
            },
            {"id": "b", "name": "cup", "class_id": 5, "segments": [[[13, 13], [45, 13], [13, 45]]]},
        ],
    }
    (labels / "P01_01.json").write_text(json.dumps({"video_annotations": [row]}))
    return load_config(
        ROOT / "configs",
        overrides=[
            "experiment=epic_unified",
            "device=cpu",
            "model.backbone_autocast=false",
            "data.image_size=[64,64]",
            "data.visor_exhaustive_hands=true",
        ],
    )


def test_original_mp4_and_exact_visor_alignment(unified_clip):
    sample = build_dataset(unified_clip, "train")[0]
    assert sample["frame_indices"].tolist() == list(range(3, 18, 2))
    assert sample["cutoff_sec"].item() == 4
    assert sample["protocol_cutoff_sec"] == pytest.approx(4.1)
    assert sample["rgb"][-1].mean().item() == pytest.approx(160 / 255, abs=0.03)
    assert sample["annotations"]["mask_available"].tolist() == [False] * 7 + [True]
    assert sample["annotations"]["hand_instance_ids"].tolist() == [[-1, -1]] * 7 + [[1, 0]]


@pytest.mark.parametrize("grounded", [True, False])
def test_end_to_end_unified_training_with_narrow_omega(
    unified_clip, monkeypatch, tmp_path, grounded
):
    from e3a.data.loader import build_dataloader
    from e3a.evaluation.loop import evaluate
    from e3a.experiments import anticipation_targets
    from e3a.training.loop import train_epoch

    monkeypatch.syspath_prepend(str(ROOT / "third_party/vggt-omega"))
    # Exercise the real patch, register, camera and dense paths at reduced width.
    unified_clip.model.backbone_embed_dim = 64
    torch.manual_seed(3)
    cfg = unified_clip
    cfg.model.refine_masks = grounded
    if grounded:
        cfg.model.coarse_masks = True
        cfg.model.mask_focus = 1.0
        cfg.model.query_competition = 0.5
        cfg.training.loss.coarse_mask = 0.5
    cfg.training.loss.mask_boundary = float(grounded)
    if grounded:
        cfg.data.target_annotations = tmp_path / "links.jsonl"
        cfg.data.target_annotations.write_text(
            json.dumps(
                {
                    "sample_id": "clip",
                    "image": "P01_01_frame_0000000017.jpg",
                    "target_object_id": "b",
                }
            )
        )
        cfg.anticipation.target_weight = 1.0
    cfg.model.action_labels = ["1", "2"]
    cfg.model.noun_labels = ["4", "5"]
    cfg.model.entity_num_classes = 6
    model = E3A(cfg.model)
    model.backbone.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    loader = build_dataloader(cfg, split="train")
    batch = next(iter(loader))
    times = batch["frame_timestamps_sec"]
    with pytest.raises(ValueError, match="Protocol cutoff"):
        model(batch["rgb"], times, protocol_cutoff_sec=times[:, -2])
    out, memory = model(batch["rgb"], times)
    assert memory is None and model.forecast_history is None
    assert out["entity_tokens"].shape == (1, 8, 34, 256)
    if grounded:
        assert out["coarse_mask_logits"].shape[:3] == (1, 8, 34)
    assert out["hand_visible"].shape == (1, 8, 2)
    assert out["entity_centers_3d"].shape == (1, 8, 34, 3)
    assert out["future_target_logits"].shape == (1, 35)
    del out
    result = train_epoch(
        model,
        loader,
        optimizer,
        cfg.training,
        torch.device("cpu"),
        anticipation_targets=anticipation_targets(cfg, cfg.model, None),
        anticipation_config=cfg.anticipation,
    )
    if grounded:
        assert result.loss_counts["future_target"] == 1
        assert result.losses["coarse_mask"] > 0
        assert result.losses["mask_boundary"] > 0
        assert model.entity_head.detail.rgb[1].weight.grad.abs().sum() > 0
    for key in ("future_action", "entity_category", "visibility", "contact"):
        assert np.isfinite(result.losses[key])
    for block in model.entity_interactions.values():
        assert block.temporal.self_attn.in_proj_weight.grad.abs().sum() > 0
    assert model.anticipation_head.readout.query.grad.abs().sum() > 0
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())

    output_path = tmp_path / "predictions.jsonl"
    metrics = evaluate(
        model,
        loader,
        cfg.evaluation,
        torch.device("cpu"),
        output_path,
        anticipation_targets=anticipation_targets(cfg, cfg.model, None),
    ).metrics
    if grounded:
        assert metrics["future_target_count"] == 1
    assert metrics["hand_visible_count"] == metrics["hand_absent_count"] == 1
    assert metrics["epic_dataset_annotated_frame_occurrences"] == 1
    records = [json.loads(row) for row in output_path.read_text().splitlines()]
    assert len(records) == 8
    assert records[-1]["forecast"]["target_slot"] not in [0, 1]
    assert all("role" in entity for record in records for entity in record["entities"])


def test_checkpoint_width_is_restored_and_validated():
    old = model_metadata(ModelConfig())
    old.pop("backbone_embed_dim")
    state = {
        "model_config": old,
        "model": {"backbone.model.aggregator.camera_token": torch.empty(1, 2, 1, 64)},
    }
    assert checkpoint_model_config(ModelConfig(), state).backbone_embed_dim == 64
    old["backbone_embed_dim"] = 1024
    with pytest.raises(ValueError, match="width"):
        checkpoint_model_config(ModelConfig(), state)


def test_grounded_gradients_and_duplicate_suppression():
    from e3a.config import AnticipationConfig
    from e3a.data.anticipation import FutureEvent

    ids = torch.tensor([[[[1, 0], [0, 0]]]])
    ann = {
        "instance_map": ids,
        "pixel_valid": ids >= 0,
        "mask_available": torch.tensor([[True]]),
        "frame_local_instances": torch.tensor([True]),
        "hand_instance_ids": torch.tensor([[[0, -1]]]),
    }
    masks = torch.full((1, 1, 5, 2, 2), -5.0)
    masks[0, 0, 2:4, 0, 0] = 5
    vis = torch.zeros(1, 1, 5, requires_grad=True)
    scores = torch.tensor([[-torch.inf, -torch.inf, 0.0, 0.0, 0.0, 4.0]], requires_grad=True)
    pred = {
        "hand_visible": vis[:, :, :2] > 0,
        "visibility_logits": vis,
        "mask_logits": masks,
        "boxes_cxcywh": torch.full((1, 1, 5, 4), 0.5),
        "future_target_logits": scores,
        "future_verb_logits": torch.zeros(1, 6, 2),
        "future_onset_sec": torch.zeros(1, 6, 2),
        "future_event_logits": torch.zeros(1),
    }

    def objective():
        return compute_entity_loss(
            pred,
            ann,
            EntityLossConfig(duplicate=0.1),
            future_events=[FutureEvent(True, 0, event_valid=False, target_instance_id=1)],
            future_config=AnticipationConfig(),
        )

    loss = objective()
    slot = int(loss.reservations[0][1].item())
    assert slot in (2, 3)
    assert loss.future_counts["duplicate"] == 1
    loss.total.backward()
    assert scores.grad[0, slot] < 0 and scores.grad[0, -1] > 0
    assert vis.grad[0, 0, 0] > 0 and vis.grad[0, 0, 1] == 0
    assert vis.grad[0, 0, 5 - slot] > 0 and vis.grad[0, 0, 4] == 0
    with torch.no_grad():
        scores[0, -1] = 0
        scores[0, slot] = 4
    assert objective().total < loss.total
    ann["semantic_map"] = ids
    pred["entity_class_logits"] = torch.tensor([0.0, 3.0]).repeat(1, 1, 5, 1).requires_grad_()
    pred["future_noun_logits"] = torch.zeros(1, 6, 2, requires_grad=True)

    def linked(weak=False, noun=0):
        return compute_entity_loss(
            pred,
            ann,
            EntityLossConfig(),
            future_events=[
                FutureEvent(
                    True,
                    0,
                    event_valid=False,
                    target_instance_id=1,
                    noun_index=noun,
                    weak_target=weak,
                )
            ],
            future_config=AnticipationConfig(semantic_weight=0.2, semantic_noun_indices=[1, 0]),
        )

    semantic = linked()
    noun_grad = torch.autograd.grad(
        semantic.components["future_noun"], pred["future_noun_logits"], retain_graph=True
    )[0]
    assert noun_grad[0, slot, 0] < 0 and noun_grad[0, -1].count_nonzero() == 0
    assert semantic.future_counts["future_semantic"] == 1
    semantic.components["future_semantic"].backward()
    assert pred["future_noun_logits"].grad[0, slot, 0] < 0
    assert pred["entity_class_logits"].grad is None
    assert "future_semantic" not in linked(weak=True).components
    assert "future_semantic" not in linked(noun=1).components


def test_epic_verified_and_weak_targets(unified_clip, tmp_path):
    from e3a.data.loader import build_dataloader
    from e3a.experiments import anticipation_targets, data_sources, resolve_model_config

    cfg = load_config(
        ROOT / "configs",
        overrides=[
            "experiment=epic_grounded",
            "device=cpu",
            "loader.num_workers=0",
            "loader.pin_memory=false",
        ],
    )
    csv = tmp_path / "EPIC_100_train.csv"
    csv.write_text(
        csv.read_text().replace("noun_class", "noun_class,noun").replace(",2,5", ",2,5,cup")
    )
    model, _ = resolve_model_config(cfg, data_sources(cfg))
    assert model.entity_num_classes == 301

    def event(split):
        batch = next(iter(build_dataloader(cfg, split=split)))
        return anticipation_targets(cfg, model, None)(batch)[0], batch["annotations"]

    weak, _ = event("train")
    assert weak.weak_target and weak.target_instance_id == 2
    (tmp_path / "EPIC_100_validation.csv").write_text(csv.read_text())
    assert event("val")[0].target_instance_id is None
    link = tmp_path / "target.jsonl"
    cfg.data.target_annotations = link
    row = {
        "sample_id": "clip",
        "image": "P01_01_frame_0000000017.jpg",
        "target_object_id": "b",
        "absent_hands": ["right"],
        "exhaustive_objects": True,
    }
    link.write_text(json.dumps(row))
    target, ann = event("train")
    assert not target.weak_target and target.target_instance_id == 2
    assert ann["hand_instance_ids"][0, -1].tolist() == [1, 0]
    assert ann["exhaustive_objects"].sum() == 1
    link.write_text(json.dumps(dict(row, image="future.jpg")))
    with pytest.raises(ValueError, match="outside"):
        event("train")


def test_target_recall_uses_marginals_and_excludes_weak_links():
    from e3a.data.anticipation import FutureEvent
    from e3a.evaluation.anticipation import AnticipationMetrics, decode_forecasts

    ids = torch.tensor([[[[1, 0], [0, 0]]]])
    labels = {
        "instance_map": ids,
        "pixel_valid": ids >= 0,
        "mask_available": torch.tensor([[True]]),
    }
    targets = build_entity_targets(labels, 0, "cpu")
    outputs = {
        "future_event_logits": torch.tensor([-100.0]),
        "future_target_logits": torch.tensor([[-torch.inf, -torch.inf, 1.0, 0.9, -2.0]]),
        "future_verb_logits": torch.tensor(
            [[[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [10.0, 0.0], [0.0, 0.0]]]
        ),
        "future_onset_sec": torch.zeros(1, 5, 2),
    }
    forecast = decode_forecasts(outputs, ("take", "put"))[0]
    assert forecast.target_slot == 3
    assert forecast.ranked_targets[:2] == (2, 3)
    stats = AnticipationMetrics()
    for weak in (False, True):
        event = FutureEvent(True, 0, event_valid=False, target_instance_id=1, weak_target=weak)
        stats.update(forecast, event, ("take", "put"), ids[0], targets, 0.5, {1: 3})
    metrics = stats.compute()
    assert metrics["future_target_count"] == 1
    assert metrics["future_target_recall_at_1"] == 0
    assert metrics["future_target_recall_at_5"] == 1
    assert metrics["future_joint_accuracy"] == 1


@pytest.mark.parametrize(
    "three,upgrade",
    [
        (False, None),
        (True, "epic_quality"),
        (True, "epic_focus"),
        (True, "epic_v2"),
        (True, "epic_v21"),
    ],
)
def test_entityseg_shards_and_joint_training(unified_clip, tmp_path, monkeypatch, three, upgrade):
    from pycocotools import mask as coco

    from e3a.data.datasets.entityseg import GROUPS, EntitySegDataset, build_index, sources
    from e3a.runner import train

    monkeypatch.setenv("ENTITYSEG_ROOT", str(tmp_path))
    monkeypatch.syspath_prepend(str(ROOT / "third_party/vggt-omega"))
    for split, group, file in sources(tmp_path):
        file.parent.mkdir(exist_ok=True, parents=True)
        name = "im.jpg" if group else GROUPS[0] + "/val.jpg"
        rgb = tmp_path / "images" / (group or "") / name
        rgb.parent.mkdir(exist_ok=True, parents=True)
        assert cv2.imwrite(str(rgb), np.zeros((64, 64, 3), dtype=np.uint8))
        anns = []
        for i in range(3):
            pixels = np.zeros((64, 64), dtype=np.uint8, order="F")
            pixels[:24, i * 16 : i * 16 + 16] = 1
            seg = coco.encode(pixels)
            seg["counts"] = seg["counts"].decode()
            anns.append(
                {
                    "image_id": 0,
                    "id": i,
                    "category_id": 0,
                    "segmentation": seg,
                    "remove": int(i == 1),
                    "iscrowd": int(i == 2),
                }
            )
        file.write_text(
            json.dumps(
                {
                    "images": [{"id": 0, "file_name": name, "height": 64, "width": 64}],
                    "annotations": anns,
                }
            )
        )
    build_index(tmp_path)
    import runpy

    monkeypatch.setattr("sys.argv", ["prepare_entityseg.py"])
    runpy.run_path(str(ROOT / "tools/prepare_entityseg.py"), run_name="__main__")
    assert (tmp_path / "preview_val.jpg").exists()
    ds = EntitySegDataset(tmp_path, "train", (64, 64))
    assert len({ds[i]["sequence_id"] for i in range(len(ds))}) == 3
    ann = ds[0]["annotations"]
    assert ann["instance_map"][0, 0, 0] == 1 and not ann["pixel_valid"][0, 0, 16:48].any()
    assert "semantic_map" not in ann
    (tmp_path / "EPIC_100_validation.csv").write_text((tmp_path / "EPIC_100_train.csv").read_text())
    if three:
        import shutil

        ann = tmp_path / "EPIC_100_train.csv"
        row = ann.read_text().splitlines()[1]
        ann.write_text(ann.read_text() + row.replace("clip", "two") + "\n")
        (tmp_path / "EPIC_100_validation.csv").write_text(
            ann.read_text().replace("P01_01", "P01_02")
        )
        (tmp_path / "EPIC_100_noun_classes.csv").write_text("id,key\n5,cup\n")
        (tmp_path / "EPIC_100_test_timestamps.csv").write_text("video_id\nP03_01\n")
        (tmp_path / "EPIC_100_video_info.csv").write_text("video_id,fps\nP01_01,4\nP01_02,4\n")
        (tmp_path / "frame_mapping.json").unlink()
        video = tmp_path / "P01/videos"
        shutil.copy(video / "P01_01.MP4", video / "P01_02.MP4")
        sparse = tmp_path / "GroundTruth-SparseAnnotations"
        jpg = next(sparse.rglob("*.jpg"))
        js = next(sparse.rglob("*.json"))
        for split in ("train", "val"):
            d = sparse / "rgb_frames" / split / "P01"
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy(jpg, d / jpg.name.replace("P01_01", "P01_02"))
            folder = sparse / "annotations" / split
            folder.mkdir(exist_ok=True)
            (folder / "P01_02.json").write_text(js.read_text().replace("P01_01", "P01_02"))
        if upgrade in ("epic_v2", "epic_v21"):
            for image in list(sparse.rglob("*.jpg")):
                shutil.copy(image, image.with_name(image.name.replace("0017", "0018")))
            for path in sparse.rglob("*.json"):
                contents = json.loads(path.read_text())
                row = contents["video_annotations"][0]
                contents["video_annotations"].append(
                    json.loads(json.dumps(row).replace("0017", "0018"))
                )
                path.write_text(json.dumps(contents))
    cfg = load_config(
        ROOT / "configs",
        overrides=[
            f"experiment={upgrade}"
            if upgrade in ("epic_v2", "epic_v21")
            else "experiment=epic_three"
            if three
            else "experiment=epic_entityseg",
            "device=cpu",
            "data.image_size=[64,64]",
            "model.backbone_embed_dim=64",
            "model.backbone_autocast=false",
            "loader.num_workers=0",
            "loader.pin_memory=false",
            "training.max_batches_per_epoch=2",
            "training.epochs=1",
            f"output_dir={tmp_path}/out",
        ],
    )
    if three:
        from types import SimpleNamespace

        monkeypatch.setenv("E3A_CACHE_DIR", str(tmp_path / "cache"))
        monkeypatch.setattr(
            "e3a.data.cache.shutil.disk_usage", lambda _: SimpleNamespace(free=100 * 1024**3)
        )
        before = ds[0]
        after = ds[0]
        assert torch.equal(before["rgb"], after["rgb"])
        assert torch.equal(
            before["annotations"]["instance_map"], after["annotations"]["instance_map"]
        )
        from e3a.experiments import data_sources

        cfg.training.max_batches_per_epoch = None
        cfg.training.preview_every = 4
        cfg.sources["entity"].entityseg_buckets = [[64, 64]]
        monkeypatch.setenv("E3A_QUICK_EVERY", "2")
        joint = data_sources(cfg)
        epic = build_dataset(joint["epic"], "train")
        assert not epic[0]["annotations"]["mask_available"].any()
        jpgs = build_dataset(joint["visor"], "train")
        assert len(jpgs) == 1 and jpgs[0]["sequence_id"] == "P01_01"
        assert jpgs[0]["rgb"].sum() == 0 and jpgs[0]["annotations"]["mask_available"].all()
        verified = tmp_path / "approved.json"
        verified.write_text(json.dumps({"P01_01": {jpg.name: 17}}))
        joint["epic"].data.epic_verified_frames = str(verified)
        assert build_dataset(joint["epic"], "train")[0]["annotations"]["mask_available"].sum() == 1
        joint["epic"].data.epic_verified_frames = None
        if upgrade == "epic_v21":
            link = tmp_path / "targets.jsonl"
            link.write_text(
                json.dumps({"sample_id": "clip", "image": jpg.name, "target_object_id": "b"})
            )
            joint["epic"].data.target_annotations = link
            with pytest.raises(ValueError, match="verified JPEG"):
                build_dataset(joint["epic"], "train")
            for data in (cfg.data, cfg.sources["epic"]):
                data.epic_verified_frames = str(verified)
                data.target_annotations = link
            linked = data_sources(cfg)["epic"]
            assert build_dataset(linked, "train")[0]["annotations"]["grounding_id"] == 2
            assert not build_dataset(linked, "val")[0]["annotations"]["mask_available"].any()
    cfg.data.epic_weak_grounding = False
    cfg.sources["epic"].epic_weak_grounding = False
    with pytest.warns(UserWarning, match="randomly initialized"):
        result = train(cfg)
    assert result.optimizer_steps == (4 if three else 2)
    counts = result.epochs[0].source_loss_counts
    if three:
        if upgrade in ("epic_v2", "epic_v21"):
            import zipfile

            if upgrade == "epic_v21":
                assert counts["epic"]["future_target"] == 1
            assert counts["visor"]["object_noun"] == 2
            assert counts["visor"]["aux_mask"] == counts["visor"]["ownership"] == 4
            assert counts["epic"]["future_action"] == 2
            monkeypatch.setattr(
                "sys.argv",
                [
                    "inspect_queries.py",
                    "--checkpoint",
                    str(tmp_path / "out/last.pt"),
                    "--device",
                    "cpu",
                    "--diagnose",
                    "--grad-samples",
                    "1",
                    "--output",
                    str(tmp_path / "diag"),
                ],
            )
            runpy.run_path(str(ROOT / "tools/inspect_queries.py"), run_name="__main__")
            with zipfile.ZipFile(next((tmp_path / "diag").glob("*.zip"))) as archive:
                assert "visor/decoder_masks.jpg" in archive.namelist()
                assert "epic/anticipation_resolved_probe.jpg" in archive.namelist()
                assert (
                    "raw_duplicate_pairs"
                    in json.loads(archive.read("summary.json"))["epic"]["mask_probe"]["window"]
                )
                assert "last_only" in json.loads(archive.read("summary.json"))["epic"]["mask_probe"]
            if upgrade == "epic_v21":
                from e3a.checkpoint import load_checkpoint

                ft = load_config(ROOT / "configs", overrides=["experiment=epic_v22"])
                cfg.training = ft.training
                cfg.training.initialize_from = tmp_path / "out/last.pt"
                cfg.output_dir = tmp_path / "finetune"
                cfg.training.save_every = 2
                tuned = train(cfg)
                assert tuned.optimizer_steps == 2
                previous = load_checkpoint(cfg.training.initialize_from)["model"]
                saved = load_checkpoint(cfg.output_dir / "last.pt")
                current = saved["model"]
                groups = saved["optimizer"]["param_groups"]
                assert {g["name"]: g["lr"] for g in groups} == {
                    "entity": 5e-5,
                    "anticipation": 1e-4,
                    "backbone": 2e-6,
                }
                for prefix in [
                    "backbone.model.camera_head.",
                    "backbone.model.dense_head.",
                    "backbone.model.aggregator.frame_blocks.19.",
                ]:
                    tensors = [k for k in current if k.startswith(prefix)]
                    assert tensors and all(torch.equal(current[k], previous[k]) for k in tensors)
                for prefix in [
                    "backbone.model.aggregator.frame_blocks.23.",
                    "backbone.model.aggregator.inter_frame_blocks.23.",
                    "entity_head.",
                    "anticipation_head.",
                ]:
                    assert any(
                        not torch.equal(current[k], previous[k])
                        for k in current
                        if k.startswith(prefix)
                    ), prefix
                v3 = load_config(ROOT / "configs", overrides=["experiment=epic_v3"])
                cfg.model.geometry_ownership = v3.model.geometry_ownership
                cfg.model.interaction_pointer = v3.model.interaction_pointer
                cfg.model.spatial_penalty = v3.model.spatial_penalty
                cfg.training.initialize_from = cfg.output_dir / "last.pt"
                cfg.output_dir = tmp_path / "v3"
                result3 = train(cfg)
                assert result3.epochs[0].source_loss_counts["epic"]["future_target"] == 1
                updated = load_checkpoint(cfg.output_dir / "last.pt")["model"]
                for key in (
                    "entity_head.xyz_projection.weight",
                    "anticipation_head.pointer.weight",
                ):
                    assert updated[key].isfinite().all() and updated[key].abs().sum() > 0
                v31 = load_config(ROOT / "configs", overrides=["experiment=epic_v31"])
                cfg.model.detail_ownership = v31.model.detail_ownership
                cfg.model.mask_quality = v31.model.mask_quality
                cfg.training.loss.mask_quality = v31.training.loss.mask_quality
                cfg.output_dir = tmp_path / "v31"
                result31 = train(cfg)
                for source in ("entity", "visor"):
                    assert result31.epochs[0].source_loss_counts[source]["mask_quality"] > 0
                updated = load_checkpoint(cfg.output_dir / "last.pt")["model"]
                for key in ("entity_head.rgb_detail.4.weight", "entity_head.quality.2.weight"):
                    assert updated[key].isfinite().all() and updated[key].abs().sum() > 0
                assert "entity_head.present.weight" not in updated
            if upgrade == "epic_v2":
                # V2.1 can warm-start from V2 with no manual links or extra weights.
                cfg.model.instance_competition = True
                cfg.model.spatial_penalty = 1.0
                cfg.training.initialize_from = tmp_path / "out/last.pt"
                cfg.output_dir = tmp_path / "warm"
                resumed = train(cfg)
                assert not resumed.epochs[0].source_loss_counts["epic"].get("future_target")
            return
        assert counts["visor"]["mask_dice"] == 2
        assert not counts["epic"].get("mask_dice")
        assert "future_action" not in counts["visor"]
        assert result.validations["visor"].metrics["windows"] == 1
        assert (tmp_path / "out/previews/visor_latest.jpg").exists()
        assert (tmp_path / "out/previews/anticipation_latest.jpg").exists()
        timing = json.loads((tmp_path / "out/timing_rank0.jsonl").read_text().splitlines()[-1])
        quick = json.loads((tmp_path / "out/quick_val.jsonl").read_text())
        assert quick["batch"] == 2
        assert quick["metrics"]["visor"]["windows"] == 1
        assert "mean_mask_iou" in quick["metrics"]["entity"]
        assert timing["mean_ms"]["epic"]["forward"] > 0
        assert timing["mean_ms"]["visor"]["backward"] > 0
        for name in ("entity", "visor", "anticipation"):
            preview = tmp_path / "out/previews"
            assert (preview / f"{name}_queries_latest.jpg").exists()
            assert (preview / f"{name}_iou_latest.jpg").exists()
            record = json.loads((preview / f"{name}_queries_latest.json").read_text())
            assert len(record["top_objects"]) == 16
            assert min(record["top_objects"]) >= 2
            if name == "anticipation":
                assert "target_slot" in record
                forecast = json.loads((preview / "anticipation_latest.json").read_text())
                assert not forecast["grounding"]["instance_verified"]
                assert (preview / "anticipation_e001_b000004.json").exists()
        argv = [
            "inspect_queries.py",
            "--checkpoint",
            str(tmp_path / "out/last.pt"),
            "--device",
            "cpu",
            "--output",
            str(tmp_path / "probe"),
        ]
        monkeypatch.setattr("sys.argv", argv)
        runpy.run_path(str(ROOT / "tools/inspect_queries.py"), run_name="__main__")
        monkeypatch.setattr(
            "sys.argv", argv + ["--source", "entity", "--fit-steps", "2", "--component-grads"]
        )
        runpy.run_path(str(ROOT / "tools/inspect_queries.py"), run_name="__main__")
        row = json.loads(
            next((tmp_path / "probe").rglob("entity_fit.jsonl")).read_text().splitlines()[-1]
        )
        assert row["preclip_grad_l2"]["entity_head.mask_embedding"] > 0
        assert "best_raw_iou" in row["final"]
        upgraded = load_config(ROOT / "configs", overrides=[f"experiment={upgrade}"])
        cfg.model.coarse_masks = upgraded.model.coarse_masks
        cfg.model.mask_focus = upgraded.model.mask_focus
        cfg.model.query_competition = upgraded.model.query_competition
        cfg.model.multiscale_masks = True
        cfg.model.mask_quality = True
        cfg.model.geometry.soft_mask_training = True
        cfg.training.loss = upgraded.training.loss
        cfg.training.matching = upgraded.training.matching
        cfg.evaluation = upgraded.evaluation
        cfg.training.initialize_from = tmp_path / "out/last.pt"
        cfg.output_dir = tmp_path / "quality"
        improved = train(cfg)
        assert improved.optimizer_steps == 4
        assert "before_quality_mask_recall75" in improved.validations["visor"].metrics
        assert improved.validations["epic"].metrics["scene_top1_rate"] is not None
        assert (
            json.loads(
                next((tmp_path / "probe").rglob("entity_fit.jsonl")).read_text().splitlines()[0]
            )["weighted_query_grad_l2"]["mask_dice"]
            > 0
        )
        assert improved.epochs[0].source_loss_counts["entity"]["mask_quality"] == 1
        assert improved.epochs[0].source_loss_counts["visor"]["mask_quality"] == 2
        assert "mask_scores" in json.loads(
            (tmp_path / "quality/previews/visor_queries_latest.json").read_text()
        )
        import zipfile

        monkeypatch.setattr(
            "sys.argv",
            [
                "inspect_queries.py",
                "--device",
                "cpu",
                "--checkpoint",
                str(tmp_path / "quality/last.pt"),
                "--diagnose",
                "--epic-samples",
                "2",
                "--grad-samples",
                "1",
                "--output",
                str(tmp_path / "diagnostics"),
            ],
        )
        runpy.run_path(str(ROOT / "tools/inspect_queries.py"), run_name="__main__")
        with zipfile.ZipFile(next((tmp_path / "diagnostics").glob("*.zip"))) as z:
            assert {
                "dashboard.html",
                "epic/timeline.jpg",
                "epic/grounding.jpg",
                "entity/features.jpg",
                "visor/attention.jpg",
            } <= set(z.namelist())
            stats = json.loads(z.read("summary.json"))
            assert stats["entity"]["train"][0]["gradient_l2"]["entity_queries"] > 0
            assert len(stats["conflicts"]) == 3
            assert 0 < stats["epic_probe"]["windows"] <= 2
            assert stats["visor_to_noun"]["5"] == "5"
            assert stats["epic"]["forecast"]["grounding"]["action"][1] == "5"
            if upgrade == "epic_focus":
                assert "coarse_mask" in stats["entity"]["train"][0]["weighted_losses"]
                assert "coarse_peak" in next(iter(stats["visor"]["attention"].values()))
                assert improved.epochs[0].source_loss_counts["visor"]["coarse_mask"] == 2
            assert not any(name.endswith(".pt") for name in z.namelist())
    assert counts["entity"]["mask_dice"] == 1
    assert "entity_category" not in counts["entity"] and "future_action" not in counts["entity"]
    assert counts["epic"]["future_action"] == (2 if three else 1)
    assert result.validations["entity"].metrics["visible_targets"] == 1


def test_letterbox_mp4_visor_alignment(unified_clip):
    reference = build_dataset(unified_clip, "train")[0]
    unified_clip.data.image_size = [64, 96]
    fitted = build_dataset(unified_clip, "train")[0]
    torch.testing.assert_close(fitted["rgb"], torch.nn.functional.pad(reference["rgb"], (16, 16)))
    for key, value in (("instance_map", -1), ("semantic_map", -1), ("pixel_valid", False)):
        expected = torch.nn.functional.pad(reference["annotations"][key], (16, 16), value=value)
        torch.testing.assert_close(fitted["annotations"][key], expected)


def test_detail_config_and_boundary_ignore():
    from e3a.training.losses import boundary_loss

    cfg = load_config(ROOT / "configs", overrides=["experiment=epic_entityseg_detail"])
    assert cfg.model.refine_masks and cfg.model.num_entity_queries == 66
    assert (
        cfg.training.loss.mask_boundary == 1 and len(cfg.sources["entity"].entityseg_buckets) == 7
    )
    valid = torch.ones(1, 9, 16, dtype=torch.bool)
    valid[:, :, :3] = False
    positive = valid.clone()
    bce = torch.ones_like(valid, dtype=torch.float, requires_grad=True)
    assert boundary_loss(bce, positive, valid).item() == 0
    positive[:, :, 9:] = False
    loss = boundary_loss(bce, positive, valid)
    assert loss.item() == 1
    loss.sum().backward()
    assert bce.grad[0, :, 7:11].min() > 0
    assert bce.grad[0, :, :7].count_nonzero() == 0 and bce.grad[0, :, 11:].count_nonzero() == 0


def test_small_and_edge_scores_include_misses():
    from e3a.evaluation.metrics import EntityMetrics

    ids = torch.zeros(1, 1, 32, 32, dtype=torch.long)
    ids[0, 0, 2:4, 2:4] = 1
    ids[0, 0, 10:26, 10:26] = 2
    target = build_entity_targets(
        {
            "instance_map": ids,
            "pixel_valid": ids >= 0,
            "mask_available": torch.ones(1, 1, dtype=torch.bool),
        },
        0,
        "cpu",
    )
    stats = EntityMetrics()
    for detected in (True, False):
        stats.update(target.masks, target.boxes_cxcywh, torch.full((1, 2), detected), target, 0.5)
    scores = stats.compute()
    assert scores["small_mask_targets"] == 2
    assert (
        scores["mean_mask_iou"]
        == scores["mask_recall75"]
        == scores["small_mask_recall75"]
        == scores["inner_edge_iou_2px"]
        == 0.5
    )


def test_benchmark_cli(unified_clip, monkeypatch, tmp_path):
    import runpy
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(ROOT / "third_party/vggt-omega"))
    module = runpy.run_path(str(ROOT / "tools/benchmark_e3a.py"))
    assert len(set(module["cases"](True))) == 8
    cfg = load_config(
        ROOT / "configs",
        overrides=["experiment=epic_entityseg_detail", "model.backbone_embed_dim=64"],
    )
    main = module["main"]
    case = module["Case"](8, 64, 64, 8)
    monkeypatch.setitem(main.__globals__, "load_config", lambda *a, **kw: cfg)
    monkeypatch.setitem(
        main.__globals__, "cases", lambda sweep: [case, replace(case, detail=False, compact=True)]
    )
    path = tmp_path / "test.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "benchmark_e3a.py",
            "--compare-geometry",
            "--random-init",
            "--device",
            "cpu",
            "--runs",
            "1",
            "--warmup",
            "1",
            "--train-runs",
            "1",
            "--output",
            str(path),
        ],
    )
    main()
    result, baseline = json.loads(path.read_text())["results"]
    assert result["estimated_forward_gflops"] > 0
    assert result["reference_stage_ms"]["depth_median"] > 0
    assert result["exclusive_stage_ms"]["mask_weights_area"] > 0
    assert "future_target_logits" in result["checked_outputs"]
    assert result["parameters"]["all"]["total"] > baseline["parameters"]["all"]["total"]
    assert result["training_counts"]["mask_dice"] > 0
    assert result["inference"]["median_ms"] > 0
    assert result["training"]["median_ms"] > 0
    assert result["exclusive_stage_ms"]["mask_detail"] > 0
    assert "mask_detail" not in baseline["exclusive_stage_ms"]


def test_compact_and_window_scale():
    from e3a.geometry.motion import pair_features
    from e3a.models.heads.relation import CompactRelationHead, EntityRelationHead

    cfg = load_config(ROOT / "configs", overrides=["experiment=epic_entityseg_compact"])
    assert cfg.model.compact_relations and cfg.model.refine_masks
    assert cfg.model.num_entity_queries == 66
    compact = CompactRelationHead(256, predict_contact=True, pair_bias=True)
    baseline = EntityRelationHead(256, predict_contact=True, pair_bias=True)
    assert sum(p.numel() for p in compact.parameters()) < sum(
        p.numel() for p in baseline.parameters()
    )
    centers = torch.randn(1, 4, 6, 3)
    valid = torch.ones(1, 4, 6, dtype=torch.bool)
    valid[:, 1, 3] = False
    time = torch.arange(4)[None]
    motion = pair_features(centers, valid, time)
    torch.testing.assert_close(motion, pair_features(centers * 12, valid, time))
    features, contact = compact(
        torch.randn(1, 4, 6, 256), torch.rand(1, 4, 6, 4), torch.zeros(1, 4, 6), motion=motion
    )
    assert contact.shape == (1, 4, 6, 8) and contact.diagonal(dim1=-2, dim2=-1).isneginf().all()
    (features.square().mean() + contact.softmax(-1)[..., 0].mean()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in compact.parameters())


def test_view_interactions(unified_clip, monkeypatch, tmp_path):
    import runpy

    monkeypatch.syspath_prepend(str(ROOT / "third_party/vggt-omega"))
    (tmp_path / "EPIC_100_validation.csv").write_text((tmp_path / "EPIC_100_train.csv").read_text())
    cfg = unified_clip.model
    cfg.backbone_embed_dim = 64
    cfg.compact_relations = True
    cfg.refine_masks = True
    cfg.action_labels = ["2"]
    cfg.noun_labels = ["5"]
    cfg.geometry.visibility_threshold = 0
    model = E3A(cfg)
    ckpt = tmp_path / "view.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": model_metadata(cfg),
            "training_contract": {"source_data": {"epic": {"image_size": [64, 64]}}},
        },
        ckpt,
    )
    html = tmp_path / "view.html"
    monkeypatch.setattr(
        "sys.argv",
        [
            "view_interactions.py",
            "--device",
            "cpu",
            "--checkpoint",
            str(ckpt),
            "--output",
            str(html),
        ],
    )
    runpy.run_path(str(ROOT / "tools/view_interactions.py"), run_name="__main__")
    page = html.read_text()
    assert "__SCENE__" not in page and page.count("data:image/jpeg;base64,") == 16
    scene = json.loads(page.split("const data=")[1].split(";\n")[0])
    assert scene["slots"] == 34 and len(scene["frames"]) == 8
    assert scene["frames"][0]["points"]


def test_relation_comparison():
    import runpy

    tool = runpy.run_path(str(ROOT / "tools/compare_relations.py"))
    validations = {s: dict.fromkeys(keys, 0.5) for s, keys in tool["METRICS"].items()}
    run = [{"epoch": 1, "optimizer_steps": 20, "validations": validations}]
    other = json.loads(json.dumps(run))
    assert tool["compare"](run, other)
    other[0]["validations"]["epic"]["contact_recall"] = 0.4
    assert not tool["compare"](run, other)
    other[0]["optimizer_steps"] = 1
    with pytest.raises(ValueError, match="optimizer"):
        tool["compare"](run, other)


def test_epic_decode_retry_and_exclusion(unified_clip, monkeypatch):
    from e3a.data.datasets import visor

    data = build_dataset(unified_clip, "train")
    read = visor.read_frames_with_layout
    expected = data[0]["rgb"]
    calls = []

    def retry(*args, **kwargs):
        calls.append(kwargs.get("preroll", 0))
        if not kwargs:
            raise OSError("seek failed")
        return read(*args, **kwargs)

    monkeypatch.setattr(visor, "read_frames_with_layout", retry)
    torch.testing.assert_close(data[0]["rgb"], expected)
    assert calls == [0, 120]

    def broken(*args, **kwargs):
        raise OSError("broken stream")

    monkeypatch.setattr(visor, "read_frames_with_layout", broken)
    with pytest.raises(OSError, match="broken stream"):
        data[0]
    unified_clip.data.epic_skip_bad_rgb = True
    record = build_dataset(unified_clip, "train")[0]["_decode_error"]
    assert record["sample"] == "clip"
    assert record["frames"] == list(range(2, 17, 2))


def test_visor_alignment_search(unified_clip, tmp_path):
    import runpy

    from e3a.data.video import read_frames

    check = runpy.run_path(str(ROOT / "tools/check_visor_alignment.py"))["check"]
    dataset = build_dataset(unified_clip, "train")
    frame = dataset.windows[0].frames[-1]
    ref = read_frames(frame.path, [frame.index - 3], (64, 64))[0]
    assert cv2.imwrite(str(frame.visor_image), cv2.cvtColor(ref, cv2.COLOR_RGB2BGR))
    report = check(dataset, 0, 7, 4, tmp_path)
    assert report["best_offset"] == -2
    assert report["input_mae"] > report["best_mae"]
    assert (tmp_path / "P01_01_w0_f8.png").is_file()


def test_entity_no_object_respects_unknown_pixels_and_hands():
    ids = torch.tensor([[[[1, 1], [0, -1]]]])
    ann = {
        "instance_map": ids,
        "pixel_valid": ids >= 0,
        "mask_available": torch.tensor([[True]]),
        "frame_local_instances": torch.tensor([True]),
        "object_slots_only": torch.tensor([True]),
    }
    vis = torch.zeros(1, 1, 6, requires_grad=True)
    masks = torch.full((1, 1, 6, 2, 2), -5.0)
    masks[0, 0, 2, 0, :] = 5.0
    masks[0, 0, 4, 1, 1] = 5.0
    masks[0, 0, 5, 0, 0] = 5.0
    pred = {
        "hand_visible": vis[:, :, :2] > 0,
        "visibility_logits": vis,
        "mask_logits": masks,
        "boxes_cxcywh": torch.full((1, 1, 6, 4), 0.5),
    }
    cfg = EntityLossConfig(entity_no_object=0.25)
    loss = compute_entity_loss(pred, ann, cfg)
    assert loss.future_counts["entity_no_object"] == 2
    loss.total.backward()
    assert vis.grad[0, 0, 2] < 0 and vis.grad[0, 0, 3] > 0 and vis.grad[0, 0, 5] > 0
    assert vis.grad[0, 0, [0, 1, 4]].count_nonzero() == 0
    del ann["object_slots_only"]
    assert "entity_no_object" not in compute_entity_loss(pred, ann, cfg).future_counts


def test_focus_competition_and_global_fallback():
    from e3a.models.entity_interaction import spatial_prior

    x = torch.zeros(2, 2, 4, 5, 7, requires_grad=True)
    assert not spatial_prior(x, 2, 1, 0.5).any()
    x = x.detach()
    x[0, 0, 2, 2, 2] = 9
    bias = spatial_prior(x, 2, 0, 1)
    assert not bias[:, :2].any() and not bias[1:].any()
    assert bias[0, 2, 16] == bias[0, 2, 17] > bias[0, 2, 0]
    x[0, 0, :2] = 100
    assert torch.equal(bias, spatial_prior(x, 2, 0, 1))
    x[0, 0, 3, 2, 2] = 11
    x[0, 0, 2, 2, 5] = 9
    assert spatial_prior(x, 2, 0, 1)[0, 2, 16] < spatial_prior(x, 2, 0, 1)[0, 2, 19]
    assert spatial_prior(x, 2, 1, 0)[0, 2, 16] == spatial_prior(x, 2, 1, 0)[0, 2, 19]


def test_coarse_mask_validity_and_gradients():
    from e3a.training.losses import coarse_mask_loss

    x = torch.zeros(1, 2, 2, requires_grad=True)
    valid = torch.ones(1, 4, 4, dtype=torch.bool)
    valid[:, :2, :2] = False
    target = torch.zeros_like(valid, dtype=torch.float32)
    target[:, 2:, 2:] = 1
    value = coarse_mask_loss(x, target, valid)
    assert torch.equal(value, coarse_mask_loss(x, target + ~valid, valid))
    value.sum().backward()
    assert x.grad[0, 0, 0] == 0 and x.grad[0, 1, 1] < 0 < x.grad[0, 0, 1]


def test_focus_reuses_weights(unified_clip, monkeypatch):
    from dataclasses import replace

    monkeypatch.syspath_prepend(str(ROOT / "third_party/vggt-omega"))
    cfg = load_config(ROOT / "configs", overrides=["experiment=epic_focus"])
    assert (
        cfg.model.mask_quality and cfg.model.multiscale_masks and cfg.training.loss.coarse_mask > 0
    )
    base = replace(
        unified_clip.model, backbone_embed_dim=64, mask_quality=True, multiscale_masks=True
    )
    old = E3A(base).eval()
    new = E3A(replace(base, coarse_masks=True)).eval()
    new.load_state_dict(old.state_dict(), strict=True)
    rgb = torch.rand(1, 2, 64, 96, 3).permute(0, 1, 4, 2, 3)
    times = torch.tensor([[0.0, 1.0]])
    with torch.no_grad():
        before = old(rgb, times)[0]
        after = new(rgb, times)[0]
        assert torch.equal(before["mask_logits"], after["mask_logits"])
        assert "coarse_mask_logits" not in before
        new.config.mask_focus = 1.0
        new.config.query_competition = 0.5
        focused = new(rgb, times)[0]
        assert torch.equal(after["coarse_mask_logits"], focused["coarse_mask_logits"])
        assert not torch.equal(after["entity_tokens"], focused["entity_tokens"])


def test_semantics_and_action_contribution():
    from types import SimpleNamespace

    from e3a.action_grounding import grounding
    from e3a.config import EvaluationConfig
    from e3a.semantics import noun_links, training_names

    names = training_names(
        [SimpleNamespace(category_names={0: {"cup"}, 1: {"jug", "bottle"}, 2: {"plate"}})]
    )
    nouns = {"12": "cup", "14": "plate", "19": "Plate"}
    assert noun_links(names, nouns) == {0: "12"}
    model = SimpleNamespace(action_labels=["3", "4"], noun_labels=["12", "14"])
    out = {
        "future_target_logits": torch.tensor([[1.0, 0.0, -5.0]]),
        "future_verb_logits": torch.tensor([[[0.0, 10.0], [5.0, 0.0], [0.0, 1.0]]]),
        "future_noun_logits": torch.tensor([[[0.0, 10.0], [5.0, 0.0], [0.0, 1.0]]]),
        "entity_class_logits": torch.tensor([3.0, 1.0, 0.0]).repeat(1, 2, 2, 1),
        "visibility_logits": torch.full((1, 2, 2), 5.0),
        "mask_logits": torch.ones(1, 2, 2, 2, 2),
    }
    out["mask_logits"][0, 1, 1] = -10

    def explain():
        return grounding(out, model, ("3", "12"), EvaluationConfig(), names, nouns)

    r = explain()
    assert r["target_slot"] == 0 and r["action_slot"] == 1
    assert r["candidates"][0]["frame"] == 1 and r["candidates"][0]["agrees_with_action"]
    assert sum(x["action_share"] for x in r["candidates"]) == pytest.approx(1.0)
    out["mask_logits"].fill_(-10)
    assert explain()["candidates"][0]["frame"] is None
    out["future_target_logits"][0, 2] = 20.0
    assert explain()["action_slot"] is None and explain()["candidates"][0]["category"] is None


def test_offline_epic_exact(unified_clip, tmp_path, monkeypatch):
    from e3a.data.datasets import visor
    from e3a.data.epic_frames import extract, folder

    monkeypatch.delenv("E3A_EPIC_FRAMES", raising=False)
    monkeypatch.delenv("E3A_EPIC_STRICT", raising=False)
    monkeypatch.setenv("E3A_JPEG_QUALITY", "95")
    ds = build_dataset(unified_clip, "train")
    original = ds[0]
    video = ds.windows[0].frames[0].path
    numbers = original["frame_indices"].tolist()
    root = tmp_path / "frames"
    job = (root, video, ds.image_size, 95, numbers + numbers, 0)
    assert extract(job)["written"] == 8
    assert extract(job)["reused"] == 8
    monkeypatch.setenv("E3A_EPIC_FRAMES", str(root))
    monkeypatch.setenv("E3A_CACHE_DIR", str(tmp_path / "unused"))
    offline = build_dataset(unified_clip, "train")
    with monkeypatch.context() as ctx:
        ctx.setattr(
            visor, "read_frames_with_layout", lambda *a, **kw: pytest.fail("unexpected MP4")
        )
        result = offline[0]
    for k in ("frame_indices", "frame_timestamps_sec", "protocol_cutoff_sec", "cutoff_sec"):
        assert torch.equal(torch.as_tensor(original[k]), torch.as_tensor(result[k]))
    for k in ("instance_map", "hand_instance_ids", "pixel_valid", "mask_available"):
        assert torch.equal(original["annotations"][k], result["annotations"][k])
    torch.testing.assert_close(original["rgb"], result["rgb"], rtol=0, atol=0.02)
    directory = folder(root, video, ds.image_size, 95)
    files = sorted(directory.glob("*.jpg"))
    files[0].write_bytes(files[1].read_bytes())
    with pytest.warns(UserWarning, match="Offline EPIC miss"):
        torch.testing.assert_close(offline[0]["rgb"], original["rgb"])
    monkeypatch.setenv("E3A_EPIC_STRICT", "1")
    with pytest.raises(RuntimeError, match="Invalid offline window"):
        offline[0]
    assert extract(job)["written"] == 1
    torch.testing.assert_close(offline[0]["rgb"], result["rgb"])
    assert not (tmp_path / "unused" / "epic").exists()
    assert folder(root, video, (512, 512), 95) != directory


def test_epic_timestamp_drift_rejected():
    from e3a.data.video import EpicOrigin, check_epic_position

    class Skipped:
        def getBackendName(self):
            return "FFMPEG"

        def get(self, key):
            return 42

    with pytest.raises(OSError, match="alignment mismatch"):
        check_epic_position(Skipped(), 41, EpicOrigin(0, 0, 30))


def test_offline_early_eof_preserves_numbers(unified_clip, tmp_path):
    from e3a.data.epic_frames import extract, read_window

    ds = build_dataset(unified_clip, "train")
    video = ds.windows[0].frames[0].path
    root = tmp_path / "frames"
    result = extract((root, video, ds.image_size, 95, [3, 24, 25, 28], 0))
    assert result["missing"] == 2 and "frame 25" in result["problem"]
    frames, _ = read_window(root, video, ds.image_size, 95, [23, 2])
    assert frames[0].mean() > frames[1].mean()
    with pytest.raises(FileNotFoundError):
        read_window(root, video, ds.image_size, 95, [24])


@pytest.mark.parametrize(
    "origin,start", [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (-2.0, 0.0), (17.0, 3.0)]
)
def test_epic_origin_keeps_frame_identity(origin, start):
    from e3a.data.video import check_epic_position, epic_origin

    class Capture:
        def getBackendName(self):
            return "FFMPEG"

        def __init__(self):
            self.data = {
                cv2.CAP_PROP_PTS: origin,
                cv2.CAP_PROP_POS_FRAMES: 1,
                cv2.CAP_PROP_POS_MSEC: start * 1000 / 30,
                cv2.CAP_PROP_FPS: 30,
            }

        def get(self, key):
            return self.data[key]

    capture = Capture()
    base = epic_origin(capture)
    assert base.pts == origin
    capture.data.update(
        {
            cv2.CAP_PROP_POS_FRAMES: 101,
            cv2.CAP_PROP_PTS: origin + 100,
            cv2.CAP_PROP_POS_MSEC: (start + 100) * 1000 / 30,
        }
    )
    check_epic_position(capture, 100, base)
    for key, unit in [
        (cv2.CAP_PROP_PTS, 1),
        (cv2.CAP_PROP_POS_FRAMES, 1),
        (cv2.CAP_PROP_POS_MSEC, 1000 / 30),
    ]:
        correct = capture.data[key]
        for delta in (-unit, unit):
            capture.data[key] = correct + delta
            with pytest.raises(OSError, match="alignment mismatch"):
                check_epic_position(capture, 100, base)
        capture.data[key] = correct


@pytest.mark.parametrize("repeated", [False, True])
def test_offline_epic_nonzero_clocks(unified_clip, tmp_path, monkeypatch, repeated):
    from e3a.data.epic_frames import digest, extract, folder, lookup
    from e3a.data.video import read_frames_with_layout

    video = build_dataset(unified_clip, "train").windows[0].frames[0].path
    size = (64, 64)
    ids = [0, 1, 2, 7, 11, 18]
    expected, _ = read_frames_with_layout(video, ids, size)
    real = cv2.VideoCapture

    class DelayedClock:
        def __init__(self, *args):
            self.cap = real(*args)

        def __getattr__(self, name):
            return getattr(self.cap, name)

        def get(self, key):
            if key in (cv2.CAP_PROP_PTS, cv2.CAP_PROP_POS_MSEC):
                index = self.cap.get(cv2.CAP_PROP_POS_FRAMES) - 1
                return (max(1, index) if repeated else index + 1) * (
                    1 if key == cv2.CAP_PROP_PTS else 1000 / self.cap.get(cv2.CAP_PROP_FPS)
                )
            return self.cap.get(key)

    monkeypatch.setattr(cv2, "VideoCapture", DelayedClock)
    result = extract((tmp_path, video, size, 95, [i + 1 for i in ids], 0))
    assert result["missing"] == 0
    _, records = lookup(folder(tmp_path, video, size, 95))
    assert all(
        records[str(i + 1)][1] == digest(frame) for i, frame in zip(ids, expected, strict=True)
    )
    sought, _ = read_frames_with_layout(video, ids[1:], size, check_epic=True)
    np.testing.assert_array_equal(sought, expected[1:])


def test_epic_startup_must_recover_and_recheck(unified_clip, tmp_path, monkeypatch):
    import runpy

    from e3a.data.epic_frames import read_window
    from e3a.data.video import _epic_origin_for_file

    video = build_dataset(unified_clip, "train").windows[0].frames[0].path
    full = runpy.run_path(str(ROOT / "tools/prepare_epic_frames.py"))["full_video"]
    job = (tmp_path, video, (64, 64), 95, [3, 5, 9], 0)
    checks = [(3, 5, 9)]
    assert not full(job, checks)["missing"]
    real = cv2.VideoCapture

    class BadClock:
        def __init__(self, *args):
            self.cap = real(*args)

        def __getattr__(self, name):
            return getattr(self.cap, name)

        def get(self, key):
            if key in (cv2.CAP_PROP_PTS, cv2.CAP_PROP_POS_MSEC):
                index = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                return (1 if index < 3 else index) * (1 if key == cv2.CAP_PROP_PTS else 250)
            return self.cap.get(key)

    _epic_origin_for_file.cache_clear()
    with monkeypatch.context() as ctx:
        ctx.setattr(cv2, "VideoCapture", BadClock)
        failed = full(job, checks)
    assert failed["missing"] == 3 and "frame 3" in failed["problem"]
    with pytest.raises(ValueError, match="Unverified"):
        read_window(tmp_path, video, (64, 64), 95, [2, 4, 8])
    assert not full(job, checks)["missing"]
    assert read_window(tmp_path, video, (64, 64), 95, [2, 4, 8])[0].shape[0] == 3
