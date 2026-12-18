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
