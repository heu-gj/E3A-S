"""Fixed validation examples for visual checks during joint training."""

import warnings
from copy import copy

import cv2
import numpy as np
import torch

from .artifacts import atomic_output
from .data.collate import collate_windows
from .models.episode import forward_window


def _example(dataset, epic):
    indices = range(min(16, len(dataset)))
    if epic:
        indices = (
            i
            for i, w in enumerate(dataset.windows)
            if any(f.visor_image and f.visor_image.name in w.objects for f in w.frames)
        )
    for index in indices:
        sample = dataset[index]
        if "_decode_error" in sample:
            continue
        labels = sample["annotations"]
        valid = labels["mask_available"] & (labels["instance_map"] > 0).flatten(1).any(1)
        if valid.any():
            return collate_windows([sample]), int(valid.nonzero()[-1, 0]), index
    raise ValueError("No readable labeled example")


def _overlay(rgb, ids, title):
    out = rgb.copy()
    for k in np.unique(ids):
        if k <= 0:
            continue
        mask = ids == k
        color = cv2.cvtColor(np.uint8([[[int(k) * 67 % 180, 200, 255]]]), cv2.COLOR_HSV2RGB)[0, 0]
        out[mask] = 0.48 * rgb[mask] + 0.52 * color
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(out, contours, -1, color.tolist(), 1)
    out = cv2.copyMakeBorder(out, 38, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 30, 42))
    cv2.putText(
        out, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1, cv2.LINE_AA
    )
    return out


@torch.inference_mode()
def render(model, example, device, config, label):
    batch, t, index = example
    outputs, _ = forward_window(model, batch, device, use_memory=False, segment_actions=False)
    active = outputs["visibility_logits"][0, t].float().sigmoid() >= config.visibility_threshold
    if "entity_observed" in outputs:
        active &= outputs["entity_observed"][0, t]
    if "object_slots_only" in batch["annotations"] and "hand_visible" in outputs:
        active[: outputs["hand_visible"].shape[-1]] = False
    # Display the strongest passing slot at overlapping pixels.
    prob = outputs["mask_logits"][0, t].float().sigmoid()
    prob[~active] = -1
    values, ids = prob.max(0)
    pred = torch.where(values >= config.mask_threshold, ids + 1, 0).cpu().numpy()
    gt = batch["annotations"]["instance_map"][0, t].numpy()
    rgb = batch["rgb"][0, t].permute(1, 2, 0).mul(255).round().clamp(0, 255).byte().numpy().copy()
    return np.concatenate(
        [
            _overlay(rgb, np.zeros_like(gt), f"{label}  val #{index}  frame {t + 1}"),
            _overlay(rgb, gt, "Ground truth"),
            _overlay(
                rgb,
                pred,
                "Prediction  |  " + str(len(np.unique(pred[pred > 0]))) + " visible masks",
            ),
        ],
        axis=1,
    )


class Previews:
    def __init__(self, directory, loaders, configs, device, evaluation):
        self.directory = directory / "previews"
        self.sources = {
            name: (loader.dataset, configs[name].data.source == "epic_visor")
            for name, loader in loaders.items()
            if configs[name].data.source in ("epic_visor", "entityseg", "visor")
            and not (
                configs[name].data.source == "epic_visor" and configs[name].data.epic_separate_visor
            )
        }
        self.examples = {}
        self.device = device
        self.evaluation = evaluation

    def save(self, model, epoch, done):
        modes = [(m, m.training) for m in model.modules()]
        devices = [torch.cuda.current_device()] if self.device.type == "cuda" else []
        try:
            model.eval()
            with torch.random.fork_rng(devices=devices):
                for name, (dataset, epic) in self.sources.items():
                    try:
                        if name not in self.examples:
                            # Keep lazy SQLite connections off the dataset sent to spawned workers.
                            self.examples[name] = _example(copy(dataset), epic)
                        label = f"{name} E{epoch} B{done}"
                        image = render(
                            model, self.examples[name], self.device, self.evaluation, label
                        )
                        ok, encoded = cv2.imencode(
                            ".jpg",
                            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 94],
                        )
                        if not ok:
                            raise OSError("JPEG encoding failed")
                        for filename in (
                            f"{name}_e{epoch:03}_b{done:06}.jpg",
                            f"{name}_latest.jpg",
                        ):
                            with atomic_output(self.directory / filename) as tmp:
                                tmp.write_bytes(encoded.tobytes())
                    except (OSError, ValueError, cv2.error, torch.cuda.OutOfMemoryError) as exc:
                        warnings.warn(f"Preview {name} skipped: {exc}", stacklevel=2)
        finally:
            for m, mode in modes:
                m.training = mode
