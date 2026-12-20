from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from e3a.config import ModelConfig, load_config
from e3a.data.cache import cached_arrays
from e3a.evaluation.mask_scores import mask_scores
from e3a.models.v2 import WindowDecoder
from e3a.models.v3 import measure_owned


def test_v31_resolution():
    cfg = load_config(
        Path(__file__).resolve().parents[1] / "configs", overrides=["experiment=epic_v31"]
    )
    assert list(cfg.data.image_size) == [576, 1024]
    assert list(cfg.sources["visor"].image_size) == [576, 1024]
    assert max(max(hw) for hw in cfg.sources["entity"].entityseg_buckets) == 1024


def test_read_through_and_read_only(tmp_path, monkeypatch):
    monkeypatch.setenv("E3A_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("E3A_CACHE_READ_ONLY", raising=False)
    monkeypatch.setattr(
        "e3a.data.cache.shutil.disk_usage", lambda _: SimpleNamespace(free=100 * 1024**3)
    )
    calls = []

    def fetch(size):
        def decode():
            calls.append(size)
            return np.array([size]), np.array([1])

        return cached_arrays("epic", [Path(__file__)], ([1, 2], size), decode)[0].item()

    assert fetch(768) == fetch(768) == 768
    assert fetch(1024) == 1024
    monkeypatch.setenv("E3A_CACHE_READ_ONLY", "1")
    assert fetch(1024) == 1024 and fetch(960) == fetch(960) == 960
    assert calls == [768, 1024, 960, 960]


def test_v31_hands_visibility_and_quality():
    cfg = ModelConfig(
        entity_dim=32,
        num_hand_queries=2,
        num_entity_queries=5,
        geometry_ownership=True,
        detail_ownership=True,
        mask_quality=True,
    )
    head = WindowDecoder(cfg, 16, 32)
    queries = torch.randn(5, 32)
    args = (
        queries,
        torch.zeros(2, 1, 32),
        torch.randn(2, 1, 16, 8, 8),
        torch.randn(2, 2, 2, 32),
        (32, 32),
    )
    kw = {
        "geometry": {
            "depth": torch.ones(2, 1, 32, 32, 1),
            "intrinsics": torch.eye(3).expand(2, 1, 3, 3),
            "camera_from_world": torch.eye(3, 4).expand(2, 1, 3, 4),
        },
        "rgb": torch.rand(2, 1, 3, 32, 32),
        "object_slots_only": torch.tensor([True, False]),
    }
    with torch.no_grad():
        head.visible.weight.zero_()
        head.visible.bias.fill_(-0.4)
        head.quality[-1].bias.fill_(2.0)
        out = head(*args, **kw)
        mass = out["ownership_grid"][-1]
        assert not mass[0, :, :2].any() and mass[1, :, :2].sum() > 0
        vis, active, _ = mask_scores(
            out, SimpleNamespace(visibility_threshold=0.5, min_mask_score=0)
        )
        assert (vis < 0.5).all() and active[:, :, 2:].all() and not active[0, :, :2].any()
        head.visible.bias.fill_(5)
        changed = head(*args, **kw)
        torch.testing.assert_close(mass, changed["ownership_grid"][-1])
        assert changed["visibility_logits"][1, :, :2].min() > 0
        measure_owned(out, cfg.geometry)
        assert not out["entity_center_valid"][0, :, :2].any()
