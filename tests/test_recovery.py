import json

import pytest
import torch
from torch.utils.data import DataLoader

from e3a import runner
from e3a.config import RunConfig
from e3a.data.collate import collate_windows
from e3a.data.windows import RankBatches
from e3a.progress import Progress
from e3a.training import loop
from e3a.training.sources import SourceBatches, TrainingSource


def test_rank_resume_across_cycles():
    def schedule():
        sources = {}
        for name, n in (("a", 3), ("b", 17)):
            data = list(range(n))
            sampler = RankBatches(data, 2, train=True, seed=32)
            sampler.set_epoch(7)
            sources[name] = TrainingSource(
                DataLoader(data, batch_sampler=sampler), None, False, False
            )
        return SourceBatches(sources, {"a": 2})

    def items(stream):
        return [(name, batch.tolist()) for name, _, batch in stream]

    reference = items(schedule())
    for offset in range(len(reference)):
        assert items(schedule().from_batch(offset)) == reference[offset:]


def test_failed_window(tmp_path):
    err = {"sample": "x", "error": "could not decode"}
    bad = {"_decode_error": err}
    good = {"x": 2, "annotations": {"action_segments": []}}
    progress = Progress(tmp_path, 1, 10, "val/epic", 2, 1)
    batches = list(progress.track([collate_windows([bad]), collate_windows([good, bad])]))
    assert len(batches) == 1 and batches[0]["x"].tolist() == [2]
    assert progress.failed == 2
    assert len((tmp_path / "decode_errors_rank0.jsonl").read_text().splitlines()) == 2
    assert json.loads((tmp_path / "progress.jsonl").read_text().splitlines()[-1])["batch"] == 2


def test_resume_train_and_validation(tmp_path, monkeypatch):
    config = RunConfig(device="cpu", output_dir=tmp_path)
    config.data.source = "entityseg"
    config.training.save_every = 2
    config.training.log_every = 2
    monkeypatch.setattr(runner, "resolve_model_config", lambda *args: (config.model, {}))
    monkeypatch.setattr(runner, "build_dataloader", lambda *args, **kw: DataLoader(list(range(5))))
    monkeypatch.setattr(runner, "anticipation_targets", lambda *args: None)
    seen = []

    def losses(model, batch, *args):
        seen.append(batch.item())
        if len(seen) == 3:
            raise RuntimeError("simulated crash")
        return {"mask_bce": model.weight.square().sum()}, {"mask_bce": 1}

    monkeypatch.setattr(loop, "_batch_losses", losses)

    def fail(*args, **kwargs):
        raise RuntimeError("simulated validation failure")

    monkeypatch.setattr(runner, "evaluate", fail)

    def run(path=None):
        model = torch.nn.Linear(1, 1)
        model.backbone = torch.nn.Identity()
        return runner.train(config, model=model, resume_from=path)

    with pytest.raises(RuntimeError, match="simulated crash"):
        run()
    path = tmp_path / "last.pt"
    assert runner.load_checkpoint(path)["pending_epoch"]["partial"]["steps"] == 2
    with pytest.raises(RuntimeError, match="validation failure"):
        run(path)
    assert seen == [0, 1, 2, 2, 3, 4]
    assert runner.load_checkpoint(path)["pending_epoch"]["phase"] == "val"
    monkeypatch.setattr(
        runner,
        "evaluate",
        lambda *args, **kw: runner.EvaluationResult({"mask_recall": 0.5}, None),
    )
    result = run(path)
    assert result.optimizer_steps == 5 and len(seen) == 6
    assert runner.load_checkpoint(path)["epoch"] == 1
    assert result.best_checkpoint.is_file()


def test_live_progress(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("E3A_LIVE", "1")
    monkeypatch.setenv("COLUMNS", "130")
    progress = Progress(tmp_path, 2, 10, "train", 500, 20, 100)
    progress.latest.update(epic=4.2, entity=1.3)
    progress.update(102, lr=1e-4)
    line = capsys.readouterr().out
    assert "\r" in line and "102/500" in line and "4.200" in line and "ETA" in line
    assert len((tmp_path / "progress.jsonl").read_text().splitlines()) == 1


def test_fixed_preview(tmp_path):
    from types import SimpleNamespace

    import cv2

    from e3a.preview import Previews

    class Model(torch.nn.Module):
        def forward(self, rgb, times, **kwargs):
            assert not self.training and not torch.is_grad_enabled()
            return {
                "mask_logits": torch.ones(1, 1, 1, 64, 128),
                "visibility_logits": torch.ones(1, 1, 1),
            }, None

    model = Model()
    model.backbone = torch.nn.Identity().eval()
    cfg = RunConfig()
    cfg.data.source = "entityseg"
    sample = {
        "rgb": torch.zeros(1, 3, 64, 128),
        "frame_timestamps_sec": torch.zeros(1),
        "annotations": {
            "mask_available": torch.tensor([True]),
            "instance_map": torch.ones(1, 64, 128, dtype=torch.int32),
            "action_segments": None,
        },
    }
    loader = SimpleNamespace(dataset=[sample])
    previews = Previews(
        tmp_path, {"entity": loader}, {"entity": cfg}, torch.device("cpu"), cfg.evaluation
    )
    previews.save(model, 1, 20)
    root = tmp_path / "previews"
    image = cv2.imread(str(root / "entity_latest.jpg"))
    assert image.shape == (102, 384, 3)
    assert image[70, 300].max() > 50
    assert (root / "entity_e001_b000020.jpg").is_file()
    assert model.training and not model.backbone.training


def test_three_source_epoch_and_resume():
    from collections import Counter

    sources = {
        name: TrainingSource(list(range(n)), None, False, False)
        for name, n in (("epic", 6), ("entity", 12), ("visor", 2))
    }
    stream = SourceBatches(sources, {"epic": 2}, epoch_source="epic")
    batches = list(stream)
    assert len(stream) == 12
    assert Counter(key for key, _, _ in batches) == {"epic": 6, "visor": 3, "entity": 3}
    assert list(stream.from_batch(7)) == batches[7:]


def test_cache_reuse_and_file_change(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from e3a.data.cache import cached_arrays

    monkeypatch.setenv("E3A_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(
        "e3a.data.cache.shutil.disk_usage", lambda _: SimpleNamespace(free=100 * 1024**3)
    )
    source = tmp_path / "example"
    source.write_bytes(b"1")
    calls = []

    def build():
        calls.append(1)
        return np.array([1, 2, 3], dtype=np.uint8), np.array([-1, 3], dtype=np.int32)

    for size in [4, 4, 5]:
        rgb, ids = cached_arrays("entity", [source], size, build)
        assert rgb.tolist() == [1, 2, 3] and ids.tolist() == [-1, 3]
    assert len(calls) == 2
    source.write_bytes(b"12")
    cached_arrays("entity", [source], 5, build)
    assert len(calls) == 3


def test_quick_disjoint_fixed_batches():
    from e3a.evaluation.quick import fixed_loader

    data = list(range(55))
    sampler = RankBatches(data, 4, train=False, seed=5)
    original = DataLoader(data, batch_sampler=sampler)
    ranks = []
    for i in range(2):
        sampler.rank = i
        sampler.world = 2
        loader = fixed_loader(original, 7, 42)
        ranks.append(list(loader.batch_sampler))
        assert ranks[-1] == list(loader.batch_sampler)
    assert len(ranks[0]) + len(ranks[1]) == 7
    assert not {x for b in ranks[0] for x in b}.intersection(x for b in ranks[1] for x in b)
    assert sampler.total == 14


def test_live_speed_diagnostics(tmp_path, capsys):
    import runpy
    import time
    from pathlib import Path

    from e3a.training.timing import BatchTimer

    report = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "diagnose_speed.py"))[
        "report"
    ]
    timer = BatchTimer(torch.device("cpu"), Progress(tmp_path, 1, 1, "train", 1, 1))
    timer.begin("epic", time.perf_counter())
    for k in (
        "forward",
        "local_loss",
        "stats_sync",
        "local_loss",
        "check_sync",
        "loss",
        "backward",
        "update",
    ):
        timer.mark(k)
    row = timer.finish(1)["epic"]
    assert row["loss"] == pytest.approx(
        sum(row[k] for k in ("local_loss", "stats_sync", "check_sync")), abs=0.021
    )
    first = tmp_path / "timing_rank0.jsonl"
    second = tmp_path / "timing_rank1.jsonl"
    second.write_text(first.read_text() + '{"epoch":')
    report(tmp_path, 10, "epic", 2)
    assert "paired steps: 1" in capsys.readouterr().out
    old = json.loads(first.read_text())
    old.pop("steps_ms")
    second.write_text(json.dumps(old) + "\n")
    report(tmp_path, 10, "epic", 2)
    assert "interval means" in capsys.readouterr().out


def test_query_preview_separates_gating_and_overlap(tmp_path):
    from e3a.query_preview import query_preview

    batch = {
        "rgb": torch.zeros(1, 1, 3, 2, 2),
        "annotations": {
            "mask_available": torch.tensor([[True]]),
            "instance_map": torch.tensor([[[[1, 1], [2, 2]]]]),
        },
    }
    pred = {
        "visibility_logits": torch.tensor([[[2.0, 1.0, -2.0]]]),
        "mask_logits": torch.tensor(
            [
                [
                    [
                        [[1.0, 1.0], [-1.0, -1.0]],
                        [[2.0, -1.0], [-1.0, -1.0]],
                        [[-1.0, -1.0], [2.0, 2.0]],
                    ]
                ]
            ]
        ),
        "future_target_logits": torch.tensor([[1.0, 1.0, 1.0, 2.0]]),
    }
    report = query_preview(batch, pred, 0, RunConfig().evaluation, tmp_path, "anticipation", "test")
    assert report["target_slot"] is None
    assert report["best_raw_iou"] == [1, 1]
    assert report["best_active_iou"] == [1, 0]
    assert report["best_composite_iou"] == [0.5, 0]
    assert report["pair_iou"][0][1] == 0.5
