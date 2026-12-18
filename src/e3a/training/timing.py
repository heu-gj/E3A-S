"""Per-rank loader wall time and stream intervals, resolved once per log interval."""

import itertools
import json
import time

import torch

from ..distributed import rank


class BatchTimer:
    def __init__(self, device, progress):
        self.device = device
        self.progress = progress
        self.pending = []

    def begin(self, source, wait_start):
        self.source = source
        self.wait_ms = (time.perf_counter() - wait_start) * 1000
        self.events = []
        self.mark("start")

    def mark(self, name):
        if self.device.type == "cuda":
            stamp = torch.cuda.Event(enable_timing=True)
            stamp.record(torch.cuda.current_stream(self.device))
        else:
            stamp = time.perf_counter()
        self.events.append((name, stamp))

    def finish(self, done):
        self.pending.append((self.source, self.wait_ms, self.events))
        p = self.progress
        if done % p.every and done != p.total:
            return {}
        if self.device.type == "cuda":
            self.events[-1][1].synchronize()
        result = {}
        for source, wait, events in self.pending:
            row = result.setdefault(
                source,
                dict.fromkeys(("batches", "data", "forward", "loss", "backward", "update"), 0),
            )
            row["batches"] += 1
            row["data"] += wait
            for (_, a), (name, b) in itertools.pairwise(events):
                row[name] += a.elapsed_time(b) if self.device.type == "cuda" else (b - a) * 1000
        for row in result.values():
            for name in row:
                if name != "batches":
                    row[name] = round(row[name] / row["batches"], 2)
        self.pending.clear()
        p.directory.mkdir(parents=True, exist_ok=True)
        with (p.directory / f"timing_rank{rank()}.jsonl").open("a") as f:
            print(json.dumps({"epoch": p.epoch, "batch": done, "mean_ms": result}), file=f)
        return result
