import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from e3a.config import load_config
from e3a.data.loader import build_dataloader, build_dataset
from e3a.runner import _comparable_contract, _training_contract


@pytest.fixture
def epic_rgb(tmp_path, monkeypatch):
    csv_root = tmp_path / "annotations"
    csv_root.mkdir()
    (csv_root / "EPIC_100_video_info.csv").write_text("video_id,fps\nP01_01,4\n")
    (csv_root / "EPIC_100_validation.csv").write_text(
        "video_id,narration_id,start_timestamp,stop_timestamp,verb_class,noun_class\n"
        "P01_01,near_start,00:00:01.5,00:00:02,2,9\n"
        "P01_01,observed,00:00:03.24,00:00:04,2,9\n"
        "P01_01,same_rgb,00:00:03.20,00:00:04,3,9\n"
        "P01_01,missing,00:00:04,00:00:05,7,8\n"
    )
    folder = tmp_path / "rgb/P01/rgb_frames/P01_01"
    folder.mkdir(parents=True)
    for index in range(1, 13):
        image = np.full((16, 16, 3), index, dtype=np.uint8)
        assert cv2.imwrite(str(folder / f"frame_{index:010d}.jpg"), image)
    monkeypatch.delenv("VISOR_ROOT", raising=False)
    monkeypatch.setenv("EPIC_ANNOTATIONS", str(csv_root))
    monkeypatch.setenv("EPIC_RGB_ROOT", str(tmp_path / "rgb"))
    return load_config(
        Path(__file__).resolve().parents[1] / "configs",
        overrides=[
            "experiment=epic_rgb_anticipation",
            "data.frames_per_window=3",
            "data.image_size=[16,16]",
        ],
    )


def test_time_grid_does_not_enter_gap_or_duplicate_missing_frames(epic_rgb):
    dataset = build_dataset(epic_rgb, "val")
    assert dataset.coverage["official_actions"] == 4
    assert dataset.coverage["insufficient_history"] == 1
    assert dataset.coverage["missing_rgb_windows"] == 1
    assert dataset.coverage["unique_rgb_windows"] == 1
    assert dataset.coverage["conflicting_rgb_windows"] == 1
    assert dataset.coverage["annotated_frame_occurrences"] == 0
    assert len(dataset) == 2
    assert dataset.action_labels == {"2", "3"} and dataset.noun_labels == {"9"}
    batch = next(iter(build_dataloader(epic_rgb, split="val")))
    assert batch["sample_id"] == ["observed"]
    assert batch["frame_indices"].tolist() == [[5, 7, 9]]
    assert batch["frame_timestamps_sec"].tolist() == [[1.0, 1.5, 2.0]]
    assert batch["cutoff_sec"].item() <= batch["protocol_cutoff_sec"].item() < 2.25
    assert not batch["annotations"]["mask_available"].any()
    assert not batch["annotations"]["pixel_valid"].any()
    assert epic_rgb.model.forecast_layers == 2
    assert epic_rgb.model.forecast_align_slots and epic_rgb.model.forecast_pair_motion
    contract = _training_contract(epic_rgb, {"epic": epic_rgb})
    rgb_root = contract["source_data"]["epic"]["epic_rgb_root"]
    assert rgb_root == str(epic_rgb.data.epic_rgb_root)


@pytest.mark.parametrize("nested", [True, False])
def test_dense_masks_require_exact_mapping_and_use_visor_grid(epic_rgb, tmp_path, nested):
    root = tmp_path / "visor"
    epic_rgb.data.root = root
    folder = root / "GroundTruth-SparseAnnotations/rgb_frames/train/P01/P01_01"
    if not nested:
        folder = folder.parent
    folder.mkdir(parents=True)
    name = "P01_01_frame_0000000005.jpg"
    assert cv2.imwrite(str(folder / name), np.zeros((8, 8, 3), dtype=np.uint8))
    mapping = {"P01_01": {name: "frame_0000000007.jpg"}}
    (root / "frame_mapping.json").write_text(json.dumps(mapping))
    labels = root / "GroundTruth-SparseAnnotations/annotations/train"
    labels.mkdir(parents=True)
    obj = {"class_id": 3, "segments": [[[1, 1], [7, 1], [1, 7]]]}
    entry = {"image": {"name": name}, "annotations": [obj]}
    (labels / "P01_01.json").write_text(json.dumps({"video_annotations": [entry]}))
    dataset = build_dataset(epic_rgb, "val")
    assert dataset.coverage["annotated_frame_occurrences"] == 2
    sample = dataset[0]
    assert sample["annotations"]["mask_available"].tolist() == [False, True, False]
    assert sample["annotations"]["instance_map"][1, 2, 12] == 1
    assert sample["rgb"][1].mean().item() == pytest.approx(7 / 255)


def test_unlabeled_epic_test_and_split_guard(epic_rgb):
    (epic_rgb.data.epic_annotations / "EPIC_100_test_timestamps.csv").write_text(
        "video_id,narration_id,start_timestamp\nP01_01,test,00:00:03\n"
    )
    assert build_dataset(epic_rgb, "test")[0]["annotations"]["action_segments"] is None
    epic_rgb.data.sequences["val"] = ["P02_01"]
    with pytest.raises(ValueError, match="outside the official EPIC"):
        build_dataset(epic_rgb, "val")
    epic_rgb.data.sequences["val"] = []
    epic_rgb.data.epic_sample_period_sec = 0.1
    with pytest.raises(ValueError, match="shorter than one frame"):
        build_dataset(epic_rgb, "val")


def test_old_training_contract_uses_sparse_defaults(epic_rgb):
    epic_rgb.data.epic_rgb_root = None
    contract = _training_contract(epic_rgb, {"epic": epic_rgb})
    expected = _comparable_contract(contract)
    for key in ("epic_rgb_root", "epic_sample_period_sec"):
        del contract["source_data"]["epic"][key]
    assert _comparable_contract(contract) == expected


def test_sparse_temporal_preset_preserves_baseline_sampling(monkeypatch):
    monkeypatch.delenv("EPIC_RGB_ROOT", raising=False)
    configs = Path(__file__).resolve().parents[1] / "configs"
    base = load_config(configs, overrides=["experiment=epic_visor_actions"])
    temporal = load_config(configs, overrides=["experiment=epic_visor_temporal"])
    assert base.data == temporal.data
    assert base.anticipation == temporal.anticipation
    assert not base.model.forecast_layers and not base.model.forecast_align_slots
    assert temporal.model.forecast_layers == 2 and temporal.model.forecast_align_slots
    assert temporal.model.forecast_pair_motion and temporal.model.geometry.use_hints
    assert temporal.output_dir != base.output_dir
