"""Export one EPIC validation window from a trained E3A checkpoint to standalone HTML."""

import argparse
import base64
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from e3a.checkpoint import checkpoint_model_config, load_checkpoint
from e3a.config import EvaluationConfig, load_config
from e3a.data.collate import collate_windows
from e3a.data.loader import build_dataset
from e3a.evaluation.anticipation import decode_forecasts
from e3a.evaluation.mask_scores import composite, mask_scores
from e3a.experiments import anticipation_targets, data_sources
from e3a.geometry.camera import first_camera_frame, to_world, unproject, valid_camera
from e3a.geometry.motion import window_scale
from e3a.models import E3A
from e3a.models.episode import forward_window

ROOT = Path(__file__).resolve().parents[1]


def jpeg(rgb):
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("JPEG encoding failed")
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def names(root, kind):
    path = Path(root) / f"EPIC_100_{kind}_classes.csv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig") as file:
        return {
            row["id"]: row["key"] for row in csv.DictReader(file) if "id" in row and "key" in row
        }


def scene(batch, out, forecast, stride, evaluation=None):
    evaluation = evaluation or EvaluationConfig()
    _, active, rank = mask_scores(out, evaluation)
    centers = out["entity_centers_3d"]
    valid = active & out["entity_center_valid"] & centers.isfinite().all(-1)
    scale = window_scale(centers, valid)
    centers = (centers / scale[:, None, None, None])[0].cpu()
    valid = valid[0].cpu()
    depth = out["depth"].squeeze(-1)
    camera = first_camera_frame(out["camera_from_world"])
    intrinsic = out["intrinsics"]
    cloud = to_world(unproject(depth, intrinsic), camera)[0] / scale[0]
    good = (
        (depth[0] > 0)
        & cloud.isfinite().all(-1)
        & valid_camera(intrinsic, camera)[0, :, None, None]
    )
    target = forecast.target_slot
    contact = out["contact_logits"][0, :, :2].argmax(-1).cpu()
    frames = []
    slots = centers.shape[1]
    for t, image in enumerate(batch["rgb"][0]):
        rgb = (image.permute(1, 2, 0) * 255).round().byte().cpu().numpy()
        colors = np.array(
            [[65, 169, 255], [245, 103, 117]] + [[80, 212, 164]] * (slots - 2), np.uint8
        )
        if target is not None:
            colors[target] = [255, 194, 61]
        labels = (
            composite(
                out["mask_logits"][0, t].float().sigmoid(),
                active[0, t],
                rank[0, t],
                evaluation.mask_threshold,
            )
            - 1
        )
        fg = (labels >= 0).cpu().numpy()
        overlay = rgb.copy()
        overlay[fg] = 0.45 * rgb[fg] + 0.55 * colors[labels.cpu().numpy()[fg]]
        keep = good[t, ::stride, ::stride]
        xyz = cloud[t, ::stride, ::stride][keep].float().cpu().numpy()
        rgb_values = overlay[::stride, ::stride][keep.cpu().numpy()]
        packed = np.hstack([xyz, rgb_values]).astype("<f4")
        nodes = {str(k): centers[t, k].tolist() for k in range(slots) if valid[t, k]}
        frames.append(
            {
                "rgb": jpeg(rgb),
                "overlay": jpeg(overlay),
                "nodes": nodes,
                "points": base64.b64encode(packed.tobytes()).decode("ascii"),
                "contact": [None if not active[0, t, i] else int(contact[t, i]) for i in range(2)],
                "time": float(
                    batch["frame_timestamps_sec"][0, t] - batch["protocol_cutoff_sec"][0]
                ),
            }
        )
    return {
        "frames": frames,
        "target": target,
        "slots": slots,
        "sample": batch["sample_id"][0],
        "targets": out["future_target_logits"][0].float().softmax(-1).cpu().tolist(),
    }


def write_html(payload, path):
    template = Path(__file__).with_name("interaction.html").read_text(encoding="utf-8")
    encoded = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace("__SCENE__", encoded), encoding="utf-8")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path, default=Path("outputs/interaction.html"))
    args = p.parse_args()
    if args.stride < 1 or args.output.suffix.lower() != ".html":
        p.error("Use positive point stride and .html output")
    cfg = load_config(ROOT / "configs", overrides=["experiment=epic_entityseg_detail"])
    source = data_sources(cfg)["epic"]
    saved = load_checkpoint(args.checkpoint)
    arch = checkpoint_model_config(cfg.model, saved)
    if not (
        arch.num_hand_queries == 2
        and arch.geometry.enabled
        and arch.predict_contact
        and arch.noun_labels
    ):
        p.error("Expected a unified EPIC action checkpoint with hands, geometry, contact and nouns")
    settings = saved.get("training_contract", {}).get("source_data", {}).get("epic", {})
    for key in (
        "image_size",
        "frames_per_window",
        "epic_sample_period_sec",
        "epic_gap_sec",
        "epic_lookback_sec",
    ):
        if key in settings:
            setattr(source.data, key, settings[key])
    source.data.epic_weak_grounding = False
    source.data.target_annotations = None
    arch.backbone_autocast = torch.device(args.device).type == "cuda"
    model = E3A(arch)
    model.load_state_dict(saved["model"], strict=True)
    evaluation = EvaluationConfig(
        **saved.get("training_contract", {}).get("optimization_protocol", {}).get("evaluation", {})
    )
    del saved
    model.to(args.device).eval()
    dataset = build_dataset(source, "val")
    batch = collate_windows([dataset[args.index]])
    out, _ = forward_window(model, batch, torch.device(args.device))
    targets = anticipation_targets(source, arch, None)
    forecast = decode_forecasts(out, model.action_labels, targets.valid_indices, model.noun_labels)[
        0
    ]
    payload = scene(batch, out, forecast, args.stride, evaluation)
    verbs = names(source.data.epic_annotations, "verb")
    nouns = names(source.data.epic_annotations, "noun")
    payload["actions"] = [f"{verbs.get(v, v)} · {nouns.get(n, n)}" for v, n in forecast.top_actions]
    write_html(payload, args.output)
    print(args.output.resolve(), payload["sample"], "relative coordinates only")


if __name__ == "__main__":
    main()
