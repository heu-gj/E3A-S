"""Fixed, disjoint validation batches for inexpensive in-epoch feedback."""

import json
import random
import time
from copy import copy
from dataclasses import replace

import torch
from torch.utils.data import DataLoader

from ..data.windows import RankBatches
from ..distributed import rank
from ..progress import Progress, validation_table
from .loop import evaluate


def fixed_loader(loader, count, seed):
    # Sample whole batches so aspect-ratio buckets stay homogeneous.
    original = loader.batch_sampler
    if isinstance(original, RankBatches):
        sampler = copy(original)
        batches = list(original.batches)[: original.total]
    else:
        sampler = RankBatches(loader.dataset, 1, train=False, seed=seed)
        batches = list(original)
    sampler.batches = random.Random(seed).sample(batches, min(count, len(batches)))
    sampler.total = len(sampler.batches)
    sampler.skip_once = 0
    return DataLoader(
        loader.dataset,
        batch_sampler=sampler,
        collate_fn=loader.collate_fn,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )


class QuickValidation:
    def __init__(self, loaders, targets, config, device, every, count, seed):
        self.every = every
        self.loaders = {k: fixed_loader(v, count, seed) for k, v in loaders.items()}
        self.targets = targets
        self.config = replace(config, max_batches=None)
        self.device = device

    def __call__(self, model, progress, done):
        if done % self.every or done >= progress.total:
            return
        start = time.monotonic()
        if not rank():
            print(f"\nFixed validation E{progress.epoch} B{done} (subset only)", flush=True)
        modes = [(m, m.training) for m in model.modules()]
        devices = [self.device] if self.device.type == "cuda" else []
        try:
            with torch.random.fork_rng(devices=devices):
                results = {}
                for name, loader in self.loaders.items():
                    if not loader.batch_sampler.total:
                        continue
                    results[name] = evaluate(
                        model,
                        loader,
                        self.config,
                        self.device,
                        anticipation_targets=self.targets[name],
                        use_memory=False,
                        progress=Progress(
                            progress.directory,
                            progress.epoch,
                            progress.epochs,
                            f"quick/{name}",
                            len(loader),
                            0,
                        ),
                    )
        finally:
            for module, training in modes:
                module.training = training
        if not rank():
            validation_table(results)
            record = {
                "epoch": progress.epoch,
                "batch": done,
                "seconds": round(time.monotonic() - start, 2),
                "metrics": {k: v.metrics for k, v in results.items()},
            }
            progress.directory.mkdir(parents=True, exist_ok=True)
            with (progress.directory / "quick_val.jsonl").open("a") as out:
                print(json.dumps(record, allow_nan=False), file=out)
            print(f"Fixed validation took {record['seconds']}s", flush=True)
