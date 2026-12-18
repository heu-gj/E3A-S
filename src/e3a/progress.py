"""Line-oriented output stays readable in tmux, tee and detached jobs."""

import json
import time

from .distributed import rank


class Progress:
    def __init__(self, directory, epoch, epochs, phase, total, every, offset=0):
        self.directory = directory
        self.phase = phase
        self.epoch, self.epochs = epoch, epochs
        self.total, self.every, self.offset = total, every, offset
        self.started = time.monotonic()
        self.latest = {}
        self.failed = 0
        self.update(offset, start=True)

    def filter(self, batch):
        if isinstance(batch, dict) and "_decode_errors" in batch:
            batch = batch.copy()
            errors = batch.pop("_decode_errors")
            self.failed += len(errors)
            path = self.directory / f"decode_errors_rank{rank()}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf8") as out:
                for error in errors:
                    print(
                        json.dumps(dict(epoch=self.epoch, phase=self.phase, **error)),
                        file=out,
                    )
                    print(
                        f"[rank {rank()}] excluded {error['sample']} {error['error']}",
                        flush=True,
                    )
        return batch

    def track(self, batches):
        for i, batch in enumerate(batches, 1):
            batch = self.filter(batch)
            if not isinstance(batch, dict) or batch:
                yield batch
            self.update(i)

    def update(self, i, *, start=False, **fields):
        if (
            not self.every
            or rank()
            or not (start or i == self.total or i % self.every == 0 or i == self.offset + 1)
        ):
            return
        elapsed = time.monotonic() - self.started
        speed = (i - self.offset) / max(elapsed, 1e-8)
        eta = round((self.total - i) / speed) if speed else None
        duration = "--" if eta is None else f"{eta // 3600:02}:{eta // 60 % 60:02}:{eta % 60:02}"
        ratio = i / max(1, self.total)
        bar = ("#" * int(20 * ratio)).ljust(20, "-")
        losses = " ".join(f"{k}={v:.4f}" for k, v in self.latest.items())
        extra = " ".join(f"{k}={v}" for k, v in fields.items())
        print(
            f"Epoch {self.epoch}/{self.epochs} {self.phase} [{bar}] {i}/{self.total} {ratio:.1%} {speed:.2f} batch/s ETA {duration} {losses} {extra}",
            flush=True,
        )
        record = dict(
            time=time.time(),
            epoch=self.epoch,
            phase=self.phase,
            batch=i,
            total=self.total,
            eta_sec=eta,
            batches_per_sec=speed,
            latest_loss=self.latest,
            local_decode_failures=self.failed,
            **fields,
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / "progress.jsonl").open("a", encoding="utf8") as out:
            print(json.dumps(record, allow_nan=False), file=out)
