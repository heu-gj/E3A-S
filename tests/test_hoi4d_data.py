import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from e3a.config import load_config
from e3a.data.collate import collate_hoi4d
from e3a.data.datasets.hoi4d import motion_mask_dir
from e3a.data.datasets.hoi4d_annotations import (
    ActionSegment,
    read_action_segments,
    read_motion_mask,
)
from e3a.data.windows import sample_observation_windows


def test_config_loads_independently_in_one_process(tmp_path):
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    first = load_config(config_dir, overrides=[f"data.root={tmp_path}", "loader.num_workers=3"])
    second = load_config(config_dir)
    assert first.loader.num_workers == 3
    first.loader.num_workers = 2
    first.data.sequences["train"].append("sequence")
    assert first.data.root == tmp_path
    assert second.loader.num_workers == 0
    assert second.data.sequences["train"] == []


def test_smoke_preset_selects_a_sequence_and_accepts_overrides():
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    config = load_config(
        config_dir, overrides=["experiment=hoi4d_smoke", "data.frames_per_window=4"]
    )
    assert config.data.sequences["train"] == ["ZY20210800001/H1/C20/N30/S295/s04/T4"]
    assert config.data.frames_per_window == 4
    assert config.loader.num_workers == 0


def test_observation_windows_align_an_incomplete_tail():
    windows = sample_observation_windows(10, frames_per_window=3, frame_stride=2, window_stride=4)
    assert [list(window) for window in windows] == [[0, 2, 4], [4, 6, 8], [5, 7, 9]]


def test_unknown_mask_color_remains_invalid_after_downsampling(tmp_path):
    indices = np.zeros((4, 4), dtype=np.uint8)
    indices[1, 1] = 2
    indices[2:, 2:] = 1
    path = tmp_path / "00000.png"
    image = Image.fromarray(indices)
    image.putpalette([0, 0, 0, 128, 0, 0, 0, 0, 128])
    image.save(path)

    semantic, instances = read_motion_mask(path, "C20", (4, 4), (2, 2))
    assert semantic.tolist() == [[-1, 0], [0, 2]]
    assert instances.tolist() == [[-1, 0], [0, 1]]
    _, mixed_scale_instances = read_motion_mask(path, "C20", (4, 4), (2, 8))
    np.testing.assert_array_equal(
        mixed_scale_instances, np.pad(instances, ((0, 0), (3, 3)), constant_values=-1)
    )
    assert read_motion_mask(tmp_path / "00001.png", "C20", (4, 4), (2, 2)) is None


def test_legacy_action_and_missing_action_remain_distinct_after_collation(tmp_path):
    annotation = tmp_path / "color.json"
    assert read_action_segments(annotation) is None

    annotation.write_text(json.dumps({"events": []}))
    assert read_action_segments(annotation) == ()

    annotation.write_text(
        json.dumps(
            {
                "markResult": {
                    "marks": [
                        {"event": "Pick", "hdTimeStart": 1, "hdTimeEnd": 2},
                        {"event": "Put", "hdTimeStart": 3, "hdTimeEnd": 4},
                    ]
                }
            }
        )
    )
    action_segments = read_action_segments(annotation)
    assert action_segments == (ActionSegment("Pick", 1, 2), ActionSegment("Put", 3, 4))

    samples = [
        {
            "rgb": torch.zeros(2, 3, 4, 4),
            "annotations": {
                "pixel_valid": torch.zeros(2, 4, 4, dtype=torch.bool),
                "action_segments": events,
            },
        }
        for events in (action_segments, None)
    ]
    batch = collate_hoi4d(samples)
    assert batch["rgb"].shape == (2, 2, 3, 4, 4)
    assert batch["annotations"]["action_segments"] == [action_segments, None]


def test_shift_mask_fallback_and_palette(tmp_path):
    primary = tmp_path / "2Dseg/mask"
    shifted = primary.with_name("shift_mask")
    primary.mkdir(parents=True)
    shifted.mkdir()
    path = shifted / "00164.png"
    Image.new("RGB", (2, 2), (128, 0, 0)).save(path)
    assert motion_mask_dir(tmp_path) == shifted
    _, ids = read_motion_mask(path, "C1", (2, 2), (2, 2))
    assert (ids == 1).all()
    Image.new("L", (2, 2), 1).save(path)
    with pytest.raises(ValueError, match="encoding"):
        read_motion_mask(path, "C1", (2, 2), (2, 2))
    Image.new("RGB", (2, 2)).save(primary / path.name)
    assert motion_mask_dir(tmp_path) == primary


def test_letterbox_intrinsics_and_depth():
    from e3a.data.video import Letterbox

    layout = Letterbox((6, 12), (9, 8))
    depth = layout.transform(np.full((6, 12), 3000, np.uint16), discrete=True)
    np.testing.assert_array_equal(depth, np.pad(np.full((4, 8), 3000), ((2, 3), (0, 0))))
    matrix = np.array([[9.0, 0, 6], [0, 9, 3], [0, 0, 1]])
    np.testing.assert_allclose(layout.intrinsics(matrix), [[6, 0, 4], [0, 6, 4], [0, 0, 1]])
    assert Letterbox((1080, 1920), (432, 768)).content == (432, 768)
