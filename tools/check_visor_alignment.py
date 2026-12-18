"""Compare a real E3A input with its VISOR JPEG and a local MP4 frame search."""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from e3a.config import load_config
from e3a.data.loader import build_dataset
from e3a.data.video import Letterbox, read_frames, video_info
from e3a.experiments import data_sources


def contour(rgb, ids, title):
    image = rgb.copy()
    for k in np.unique(ids):
        if k > 0:
            lines, _ = cv2.findContours(
                (ids == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(image, lines, -1, (0, 255, 255), 1, cv2.LINE_AA)
    image = cv2.copyMakeBorder(image, 36, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 30, 42))
    cv2.putText(
        image, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.57, (255, 255, 255), 1, cv2.LINE_AA
    )
    return image


def check(dataset, index, position, radius, out):
    window = dataset.windows[index]
    frame = window.frames[position]
    if frame.visor_image is None or frame.visor_image.name not in window.objects:
        raise ValueError("No VISOR polygons at this frame")
    sample = dataset[index]
    if "_decode_error" in sample:
        raise OSError(sample["_decode_error"])
    actual = sample["rgb"][position].permute(1, 2, 0).mul(255).round().byte().numpy().copy()
    ids = sample["annotations"]["instance_map"][position].numpy()
    n, fps, size = video_info(frame.path)
    layout = Letterbox(size, actual.shape[:2])
    jpg = cv2.imread(str(frame.visor_image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if jpg is None:
        raise OSError(frame.visor_image)
    ref = layout.pad(
        cv2.resize(
            cv2.cvtColor(jpg, cv2.COLOR_BGR2RGB), layout.content[::-1], interpolation=cv2.INTER_AREA
        )
    )
    center = frame.index - 1
    numbers = range(max(0, center - radius), min(n, center + radius + 1))
    candidates = read_frames(frame.path, numbers, layout.canvas)

    def error(rgb):
        return float(cv2.absdiff(rgb, ref)[layout.region].mean())

    scores = [error(rgb) for rgb in candidates]
    best = min(range(len(numbers)), key=lambda i: (scores[i], abs(numbers[i] - center)))
    offset = numbers[best] - center
    result = {
        "sample": window.narration_id,
        "video": window.video,
        "visor": frame.visor_image.name,
        "frame_one_based": frame.index,
        "fps": fps,
        "input_mae": error(actual),
        "search_center_mae": scores[numbers.index(center)],
        "best_offset": offset,
        "best_mae": scores[best],
        "mae_by_offset": {i - center: s for i, s in zip(numbers, scores)},
    }
    panels = [
        contour(rgb, ids, title)
        for rgb, title in [
            (ref, "VISOR original JPEG"),
            (actual, f"E3A input / frame {frame.index}"),
            (candidates[best], f"Closest MP4 / offset {offset:+d} (diagnostic only)"),
        ]
    ]
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{window.video}_w{index}_f{position + 1}"
    if not cv2.imwrite(
        str(stem.with_suffix(".png")), cv2.cvtColor(np.vstack(panels), cv2.COLOR_RGB2BGR)
    ):
        raise OSError(stem)
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2))
    print(stem.with_suffix(".png"), json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=268)
    parser.add_argument(
        "--frame", type=int, default=2, help="One-based position within the input window"
    )
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--radius", type=int, default=12)
    args = parser.parse_args()
    if args.frame < 1 or args.index < 0 or not 0 <= args.radius <= 60:
        parser.error("Expected a nonnegative index, positive frame and radius 0..60")
    base = Path("/data2/gaojia")
    os.environ.setdefault("EPIC_RGB_ROOT", str(base / "datasets/EPIC-KITCHENS"))
    os.environ.setdefault("VISOR_ROOT", str(base / "datasets/EPIC-VISOR/VISOR"))
    os.environ.setdefault(
        "EPIC_ANNOTATIONS", str(base / "code/epic-kitchen/epic-kitchens-100-annotations")
    )
    cfg = load_config(
        Path(__file__).resolve().parents[1] / "configs",
        overrides=["experiment=epic_entityseg_detail"],
    )
    dataset = build_dataset(data_sources(cfg)["epic"], args.split)
    check(
        dataset,
        args.index,
        args.frame - 1,
        args.radius,
        Path("outputs/visor_alignment") / args.split,
    )


if __name__ == "__main__":
    main()
