from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch import nn

from e3a.config import TrainingConfig, load_config
from e3a.runner import train
from e3a.training import loop
from e3a.training.sources import SourceBatches, TrainingSource


def test_finetune_requires_trained_e3a(monkeypatch):
    monkeypatch.delenv("E3A_INIT", raising=False)
    cfg = load_config(
        Path(__file__).resolve().parents[1] / "configs", overrides=["experiment=epic_v22"]
    )
    with pytest.raises(ValueError, match="E3A_INIT"):
        train(cfg)


def test_accumulate_skip_short_tail_and_resume(monkeypatch):
    def losses(model, batch, *args):
        if batch is None:
            return {}, {}
        return {"mask_bce": model.weight.sum() * batch}, {"mask_bce": 1}

    monkeypatch.setattr(loop, "_batch_losses", losses)
    model = nn.Linear(1, 1, bias=False)
    model.backbone = nn.Identity()
    model.weight.data.zero_()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    data = SourceBatches({"a": TrainingSource([1.0, None, 3.0, 5.0, None], None, None, None)}, {})
    cfg = TrainingConfig(accumulation_steps=2, save_every=1)
    saves = []

    def snapshot(partial):
        saves.append((deepcopy(partial), deepcopy(model.state_dict())))

    def run(**kw):
        return loop.train_epoch(model, data, optimizer, cfg, torch.device("cpu"), **kw)

    result = run(snapshot=snapshot)
    assert result.optimizer_steps == 2 and result.skipped_batches == 2
    assert len(saves) == 1 and saves[0][0]["source_steps"] == {"a": 2}
    assert model.weight.item() == pytest.approx(-0.7)
    model.load_state_dict(saves[0][1])
    assert run(partial=saves[0][0]) == result
    assert model.weight.item() == pytest.approx(-0.7)
