"""torchrun process lifecycle, deterministic global batch order and metric reduction."""

import os
from collections import Counter
from contextlib import contextmanager
from datetime import timedelta

import torch
import torch.distributed as dist


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


@contextmanager
def launch(config):
    """Only the command line owns the process group. Library callers can supply one."""
    if dist.is_initialized() or int(os.environ.get("WORLD_SIZE", "1")) == 1:
        yield
        return
    cuda = config.device == "auto" or torch.device(config.device).type == "cuda"
    if cuda:
        local = int(os.environ["LOCAL_RANK"])
        if not 0 <= local < torch.cuda.device_count():
            raise RuntimeError(f"No visible CUDA device for LOCAL_RANK={local}.")
        if config.device not in ("auto", "cuda"):
            raise ValueError("Use device=cuda and select GPUs with CUDA_VISIBLE_DEVICES.")
        torch.cuda.set_device(local)
    elif config.device != "cpu":
        raise ValueError("Distributed E3A supports device=cuda or device=cpu.")
    dist.init_process_group(backend="nccl" if cuda else "gloo", timeout=timedelta(minutes=60))
    try:
        yield
    finally:
        dist.destroy_process_group()


def _merge(target, values):
    for name, value in values.items():
        if isinstance(value, Counter):
            target.setdefault(name, Counter()).update(value)
        elif isinstance(value, dict):
            _merge(target.setdefault(name, {}), value)
        else:
            target[name] = target.get(name, 0) + value


@torch.inference_mode(False)
def merge_metrics(*stats, **totals):
    """Sum raw counters before computing ratios, including classes absent on some ranks."""
    if world_size() == 1:
        return totals
    collected = [None] * world_size()
    dist.all_gather_object(collected, ([vars(stat) for stat in stats], totals))
    for i, (others, extra) in enumerate(collected):
        if i != rank():
            for stat, other in zip(stats, others, strict=True):
                _merge(vars(stat), other)
            _merge(totals, extra)
    return totals
