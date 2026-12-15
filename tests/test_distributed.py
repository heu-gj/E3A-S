from collections import Counter
from pathlib import Path

import pytest
import torch

from e3a import distributed
from e3a.config import load_config
from e3a.data import windows
from e3a.data.collate import collate_window_pairs, collate_windows
from e3a.evaluation.anticipation import AnticipationMetrics
from e3a.runner import train


def shards(monkeypatch, size, *, workers=2, batch=1, train=True, limit=None, epoch=1):
    monkeypatch.setattr(windows, "world_size", lambda: workers)
    result = []
    for worker in range(workers):
        monkeypatch.setattr(windows, "rank", lambda worker=worker: worker)
        sampler = windows.RankBatches(range(size), batch, train=train, seed=17, limit=limit)
        sampler.set_epoch(epoch)
        local = list(sampler)
        assert len(local) == len(sampler)
        result.append(local)
    return result


@pytest.mark.parametrize("size,batch,workers", [(1, 1, 2), (5, 2, 2), (20, 3, 4), (19, 1, 3)])
def test_no_duplicate_training_or_validation_tail(monkeypatch, size, batch, workers):
    for train_mode in [True, False]:
        parts = shards(monkeypatch, size, workers=workers, batch=batch, train=train_mode)
        if train_mode:
            assert len({len(p) for p in parts}) == 1
        else:
            assert all(item for p in parts for item in p)
        assert sorted(i for p in parts for item in p for i in item) == list(range(size))
    assert collate_windows([]) == {} and collate_window_pairs([]) == ()


def test_limit_is_global_and_resume_order_is_reproducible(monkeypatch):
    assert shards(monkeypatch, 7, train=False, limit=3) == [[[0], [2]], [[1]]]
    a = shards(monkeypatch, 41, epoch=1)
    assert a == shards(monkeypatch, 41, epoch=1)
    assert a != shards(monkeypatch, 41, epoch=2)


def test_reduce_classes_before_macro_recall(monkeypatch):
    stats = AnticipationMetrics()
    stats.verb_examples.update(a=9)
    stats.verb_top5_hits.update(a=9)
    other = AnticipationMetrics()
    other.verb_examples.update(a=1, b=1)
    other.verified_visibility["earlier_only"] = Counter(count=1)

    def gather(out, local):
        out[:] = [local, ([vars(other)], {"windows": 2})]

    monkeypatch.setattr(distributed.dist, "all_gather_object", gather)
    totals = distributed.merge_metrics(stats, windows=9)
    assert totals["windows"] == 11
    assert stats.verified_visibility["earlier_only"]["count"] == 1
    assert stats.compute()["future_verb_top5_macro_recall"] == pytest.approx(0.45)


def test_strict_visor_checks_masks_before_building_model(tmp_path, monkeypatch):
    for name in ("VISOR_ROOT", "EPIC_ANNOTATIONS", "EPIC_RGB_ROOT"):
        monkeypatch.setenv(name, str(tmp_path))
    cfg = load_config(
        Path(__file__).resolve().parents[1] / "configs",
        overrides=["experiment=epic_unified_visor", "device=cpu", "loader.num_workers=0"],
    )
    assert cfg.training.require_visor_masks
    (tmp_path / "frame_mapping.json").write_text("{}")
    (tmp_path / "EPIC_100_video_info.csv").write_text("video_id,fps\nP01_01,4\n")
    (tmp_path / "EPIC_100_train.csv").write_text(
        "video_id,narration_id,start_timestamp,stop_timestamp,verb_class,noun_class\n"
        "P01_01,clip,00:00:05.10,00:00:06,2,5\n"
    )
    (tmp_path / "P01_01").mkdir()
    for i in range(1, 18):
        (tmp_path / "P01_01" / f"frame_{i:010d}.jpg").touch()
    with pytest.raises(ValueError, match="No aligned training VISOR"):
        train(cfg)


def test_gpu_binding_fails_early(monkeypatch):
    from e3a.config import RunConfig

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with (
        pytest.raises(RuntimeError, match="LOCAL_RANK"),
        distributed.launch(RunConfig(device="cuda")),
    ):
        pass
