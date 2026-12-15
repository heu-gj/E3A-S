"""Two-rank numerical smoke test for sparse supervision. No dataset or weights needed."""

import argparse

import torch
from torch import nn

from e3a.config import EntityLossConfig, RunConfig
from e3a.distributed import launch, rank, world_size
from e3a.training.loop import train_epoch


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Identity()
        self.scale = nn.Parameter(torch.tensor(0.1))
        self.unused = nn.Parameter(torch.tensor(0.5))

    def forward(self, rgb, timestamps):
        b = rgb.shape[0]
        return {
            "mask_logits": self.scale * rgb[:, :, :1],
            "boxes_cxcywh": self.scale.sigmoid().expand(b, 1, 1, 4),
            "visibility_logits": self.scale.expand(b, 1, 1),
        }, None


def batch(values):
    if not values:
        return {}
    ids = torch.tensor([[[[1, 0], [0, 0]]]]).repeat(len(values), 1, 1, 1)
    ids[torch.tensor(values) == 0] = -1
    return {
        "rgb": torch.tensor(values).float().view(-1, 1, 1, 1, 1).expand(-1, 1, 3, 2, 2),
        "frame_timestamps_sec": torch.zeros(len(values), 1),
        "annotations": {
            "instance_map": ids,
            "pixel_valid": ids >= 0,
            "mask_available": (ids >= 0).flatten(-2).any(-1),
        },
    }


def run_probe(device):
    if world_size() != 2:
        raise RuntimeError("Run with torchrun --standalone --nproc-per-node=2 tools/check_ddp.py")
    model = Probe().to(device)
    cfg = RunConfig().training
    cfg.loss = EntityLossConfig(mask_dice=0, box_l1=0, box_giou=0, visibility=0)
    lr = 0.05
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    # One labeled rank, no valid labels anywhere, uneven counts, then one empty rank.
    plan = [([1], [0]), ([0], [0]), ([1, 2], [3]), ([2], [])]
    batches = [batch(pair[rank()]) for pair in plan]
    result = train_epoch(model, batches, optimizer, cfg, device)
    expected = torch.tensor(0.1)
    for left, right in plan:
        x = torch.tensor([v for v in left + right if v]).float()
        if len(x):
            expected -= lr * ((torch.sigmoid(expected * x) - 0.25) * x).mean()
    torch.testing.assert_close(model.scale.detach().cpu(), expected, rtol=1e-5, atol=1e-6)
    if (
        result.optimizer_steps != 3
        or result.skipped_batches != 1
        or result.loss_counts != {"mask_bce": 5}
    ):
        raise AssertionError(result)
    if model.unused.grad is not None:
        raise AssertionError("An unused head received a gradient")
    torch.distributed.barrier()
    if rank() == 0:
        print(
            f"PASS: 2 ranks, 5 labeled masks, 3 updates, 1 skipped step. scale={expected.item():.7f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    with launch(RunConfig(device=args.device)):
        run_probe(torch.device(args.device))
