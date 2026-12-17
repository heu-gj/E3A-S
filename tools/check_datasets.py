"""Read-only CPU checks using E3A's real observation windows and annotation decoders."""

import os
import sys
from collections import Counter
from pathlib import Path

from e3a.config import load_config
from e3a.data.datasets.hoi4d import HOI4DDataset, motion_mask_dir
from e3a.data.loader import build_dataset


def report(sample):
    labels = sample["annotations"]
    ids = labels["instance_map"]
    print(
        "sample",
        sample["sequence_id"],
        "RGB",
        tuple(sample["rgb"].shape),
        "masks",
        int(labels["mask_available"].sum()),
        "foreground_pixels",
        int((ids > 0).sum()),
    )
    if "hand_instance_ids" in labels:
        print("left/right positive frames", (labels["hand_instance_ids"] > 0).sum(0).tolist())


def check_epic(split):
    config = load_config(
        Path(__file__).resolve().parents[1] / "configs",
        overrides=["experiment=epic_grounded", "device=cpu"],
    )
    print(
        split, config.data.epic_rgb_root, config.data.epic_annotations, config.data.root, flush=True
    )
    dataset = build_dataset(config, split)
    hits = [
        i
        for i, window in enumerate(dataset.windows)
        if any(f.visor_image and f.visor_image.name in window.objects for f in window.frames)
    ]
    print(split, dataset.coverage, "VISOR windows", len(hits), "/", len(dataset))
    linked = [i for i in hits if dataset.windows[i].grounding.target > 0]
    if split == "train":
        print("VISOR category head width", dataset.category_count)
        if not linked:
            print("WARNING: no training targets matched. Check VISOR names and EPIC_TARGETS.")
    report(dataset[(linked or hits or [0])[0]])
    for i in (linked or hits)[:2]:
        window = dataset.windows[i]
        for f in reversed(window.frames):
            if f.visor_image and f.visor_image.name in window.objects:
                print(
                    "sample_id",
                    window.narration_id,
                    "image",
                    f.visor_image.name,
                    "VISOR id/name",
                    [(o.get("id"), o.get("name")) for o in window.objects[f.visor_image.name]],
                )
                break
    if split == "train" and not hits:
        raise ValueError(
            "No exact VISOR training matches. Check frame_mapping.json, JPGs and JSON."
        )


def check_hoi():
    root = Path(os.environ.get("HOI4D_ROOT", "/data2/gaojia/datasets/HOI4D")).expanduser()
    base = root / "extracted" if (root / "extracted").is_dir() else root
    release = base / "release/HOI4D_release"
    counts = Counter(rgb=0, actions=0, mask=0, shift_mask=0, intrinsics=0, depth=0)
    examples = {}
    for video in sorted(release.glob("*/*/*/*/*/*/*/align_rgb/image.mp4")):
        seq = video.parents[1].relative_to(release)
        ann = base / "annotations/HOI4D_annotations" / seq
        action = (ann / "action/color.json").is_file()
        counts["rgb"] += 1
        counts["actions"] += action
        counts["intrinsics"] += (
            base / "camera_params/camera_params" / seq.parts[0] / "intrin.npy"
        ).is_file()
        counts["depth"] += (
            base / "depth/HOI4D_depth_video" / seq / "align_depth/depth_video.avi"
        ).is_file()
        masks = motion_mask_dir(ann)
        if any(masks.glob("*.png")):
            counts[masks.name] += 1
            if action and (masks / "00001.png").is_file():
                examples.setdefault(masks.name, seq.as_posix())
    print(
        "HOI4D",
        root,
        dict(counts),
        "depth archives",
        len(list((root / "DEPTH").glob("*.tar.gz[0-9]*"))),
    )
    if not examples:
        raise ValueError("No paired HOI4D RGB, action and 00001.png sample found.")
    for kind, seq in examples.items():
        print(kind, seq, flush=True)
        sample = HOI4DDataset(root, [seq], image_size=(288, 512))[0]
        report(sample)
        print("action segments", len(sample["annotations"]["action_segments"] or ()))
        if not sample["annotations"]["mask_available"].any():
            raise ValueError(f"No decoded mask in first window of {seq}")


if __name__ == "__main__":
    failed = []
    for name, check in [
        ("train", lambda: check_epic("train")),
        ("val", lambda: check_epic("val")),
        ("HOI4D", check_hoi),
    ]:
        try:
            check()
        except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError) as error:
            failed.append(name)
            print(name, type(error).__name__, str(error), file=sys.stderr, flush=True)
    sys.exit(1 if failed else 0)
