"""Fixed validation examples for visual checks during joint training."""

import json
import warnings
from copy import copy

import cv2
import numpy as np
import torch

from .action_grounding import grounding, grounding_panel
from .artifacts import atomic_output
from .data.collate import collate_windows
from .data.video import Letterbox
from .evaluation.anticipation import decode_forecasts
from .evaluation.mask_scores import composite, mask_scores
from .models.episode import forward_window
from .query_preview import query_preview
from .semantics import epic_names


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
def render(model, example, device, config, label, *, queries=None):
    batch, t, index = example
    outputs, _ = forward_window(model, batch, device, use_memory=False, segment_actions=False)
    if queries:
        query_preview(batch, outputs, t, config, *queries)
    _, gates, ranking = mask_scores(outputs, config)
    active = gates[0, t]
    if "object_slots_only" in batch["annotations"] and "hand_visible" in outputs:
        active[: outputs["hand_visible"].shape[-1]] = False
    # Display the strongest passing slot at overlapping pixels.
    prob = outputs["mask_logits"][0, t].float().sigmoid()
    pred = composite(prob, active, ranking[0, t], config.mask_threshold).cpu().numpy()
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


@torch.inference_mode()
def action_preview(
    model, batch, device, labels, *, evaluation, category_names, queries=None, out=None
):
    if out is None:
        out, _ = forward_window(model, batch, device, use_memory=False, segment_actions=False)
    if queries:
        query_preview(batch, out, batch["rgb"].shape[1] - 1, *queries)
    forecast = decode_forecasts(out, model.action_labels, noun_labels=model.noun_labels)[0]
    event = batch["annotations"]["action_segments"][0][0]
    gt = (event.label, event.noun)

    def title(pair):
        v, n = pair
        return f"{labels[0].get(v, v)} / {labels[1].get(n, n)}"

    sample = batch["sample_id"][0]
    record = {
        "sample": sample,
        "gt": gt,
        "top5": forecast.top_actions,
        "hit": gt in forecast.top_actions,
    }
    frames = batch["rgb"][0].permute(0, 2, 3, 1).mul(255).round().clamp(0, 255).byte().numpy()
    grid = np.zeros((144 * ((len(frames) + 3) // 4) + 214, 1024, 3), dtype=np.uint8)
    for i, frame in enumerate(frames):
        r, c = divmod(i, 4)
        fit = Letterbox(frame.shape[:2], (144, 256))
        grid[r * 144 : r * 144 + 144, c * 256 : c * 256 + 256] = fit.transform(frame)
    lines = [f"{sample}   GT: {title(gt)}   Top5 hit: {record['hit']}"] + [
        f"{j}. {title(pair)}" for j, pair in enumerate(forecast.top_actions, 1)
    ]
    for j, line in enumerate(lines):
        cv2.putText(
            grid,
            line,
            (14, grid.shape[0] - 183 + j * 33),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (100, 235, 180) if j == 0 else (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
    if forecast.top_actions:
        report = grounding(
            out, model, forecast.top_actions[0], evaluation, category_names, labels[1]
        )
        record["grounding"] = report
        grid = np.vstack((grid, grounding_panel(frames, out, report, evaluation.mask_threshold)))
    return grid, record


class Previews:
    def __init__(self, directory, loaders, configs, device, evaluation, category_names=None):
        self.category_names = category_names or {}
        self.directory = directory / "previews"
        self.sources = {
            name: (loader.dataset, configs[name].data.source == "epic_visor")
            for name, loader in loaders.items()
            if configs[name].data.source in ("epic_visor", "entityseg", "visor")
            and not (
                configs[name].data.source == "epic_visor" and configs[name].data.epic_separate_visor
            )
        }
        self.action_batch = None
        self.action_labels = None
        if "epic" in loaders and configs["epic"].data.epic_separate_visor:
            self.sources["anticipation"] = (loaders["epic"].dataset, False)
            root = configs["epic"].data.epic_annotations
            self.action_labels = (epic_names(root, "verb"), epic_names(root, "noun"))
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
                        queries = (self.directory, name, f"e{epoch:03}_b{done:06}")
                        if name == "anticipation":
                            if self.action_batch is None:
                                for i in range(min(12, len(dataset))):
                                    item = dataset[i]
                                    if "_decode_error" not in item:
                                        self.action_batch = collate_windows([item])
                                        break
                            if self.action_batch is None:
                                raise ValueError("No readable EPIC preview window")
                            image, record = action_preview(
                                model,
                                self.action_batch,
                                self.device,
                                self.action_labels,
                                evaluation=self.evaluation,
                                category_names=self.category_names,
                                queries=(self.evaluation, *queries),
                            )
                            record.update(epoch=epoch, batch=done)
                            for suffix in ("latest", queries[-1]):
                                with atomic_output(
                                    self.directory / f"anticipation_{suffix}.json"
                                ) as tmp:
                                    tmp.write_text(json.dumps(record, indent=2))
                            print(
                                f"\nEPIC {record['sample']} GT={record['gt']} Top5={record['top5']} hit={record['hit']}",
                                flush=True,
                            )
                        elif name not in self.examples:
                            # Keep lazy SQLite connections off the dataset sent to spawned workers.
                            self.examples[name] = _example(copy(dataset), epic)
                        label = f"{name} E{epoch} B{done}"
                        if name != "anticipation":
                            image = render(
                                model,
                                self.examples[name],
                                self.device,
                                self.evaluation,
                                label,
                                queries=queries,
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
