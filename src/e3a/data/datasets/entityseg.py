"""Original-resolution Adobe EntitySeg. Stream the shards once, read one image per sample."""

import json
import os
import sqlite3
import tempfile
import unicodedata
import warnings
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..cache import cached_arrays
from ..video import Letterbox

GROUPS = ("entity_01_11580", "entity_02_11598", "entity_03_10049")
INDEX = "entityseg-v2.sqlite"
MAX_PIXELS = 80_000_000
REPORT = "entityseg-size-report.jsonl"


def sources(root):
    folder = root / "annotations/entity_segmentation"
    for i, group in enumerate(GROUPS, 1):
        yield "train", group, folder / f"entityseg_train_{i:02d}.json"
    yield "val", None, folder / "entityseg_val.json"


def signature(root):
    return str([(p.stat().st_size, p.stat().st_mtime_ns) for _, _, p in sources(root)])


def _layout(size, expected, orientation):
    # Preserve the original raw-pixel convention when the annotation already fits.
    if size == expected:
        return "raw"
    if orientation in (5, 6, 7, 8) and size[::-1] == expected:
        return "exif"
    return "skip"


def _header(path, expected):
    """Bound both the mask allocation and actual RGB decode before loading pixels."""
    from PIL import Image

    w, h = expected
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid annotation dimensions for {path}: {expected}")
    if w * h > MAX_PIXELS:
        return None, None, "annotation_pixel_limit"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                if image.width * image.height > MAX_PIXELS:
                    return image.size, None, "rgb_pixel_limit"
                orientation = image.getexif().get(274, 1) if image.size != expected else 1
                return image.size, orientation, None
    except (Image.DecompressionBombWarning, Image.DecompressionBombError):
        return None, None, "pillow_pixel_limit"
    except FileNotFoundError:
        return None, None, "missing_file"
    except Image.UnidentifiedImageError:
        return None, None, "unidentified_image"


def _resolve_unicode(path, directories):
    """Only after an exact miss. Never guess between canonical duplicates."""
    folder = path.parent
    if folder not in directories:
        names = {}
        # Missing directories and permission errors must still fail the build.
        for entry in folder.iterdir():
            if entry.is_file():
                names.setdefault(unicodedata.normalize("NFC", entry.name), []).append(entry.name)
        directories[folder] = names
    return directories[folder].get(unicodedata.normalize("NFC", path.name), [])


def _read_rgb(path, expected):
    from PIL import Image, ImageOps

    size, orientation, reason = _header(path, expected)
    if reason:
        raise ValueError(f"{reason}: {path}. Rebuild the EntitySeg index.")
    action = _layout(size, expected, orientation)
    if action == "exif":
        with Image.open(path) as image:
            corrected = ImageOps.exif_transpose(image)
            if corrected.size == expected:
                return np.array(corrected.convert("RGB"))
    if action == "raw":
        rgb = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if rgb is not None and rgb.shape[:2] == expected[::-1]:
            return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    raise ValueError(f"Invalid or changed image: {path}, RGB={size}, expected={expected}")


def build_index(root, *, strict=False):
    import ijson

    root = Path(root).expanduser().resolve()
    stamp = signature(root)
    issues = []
    directories = {}
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / INDEX
        with closing(sqlite3.connect(path)) as db:
            db.executescript("""
            CREATE TABLE metadata(stamp TEXT);
            CREATE TABLE images(key INTEGER PRIMARY KEY, split TEXT, name TEXT UNIQUE, h INTEGER,w INTEGER);
            CREATE TABLE masks(img INTEGER, counts BLOB, ignored INTEGER);
            CREATE INDEX by_image ON masks(img);
            """)
            db.execute("INSERT INTO metadata VALUES(?)", (stamp,))
            for split, group, file in sources(root):
                print("Indexing", file.name, flush=True)
                lookup = {}
                skipped = corrected = oversized = 0
                resolved = missing = ambiguous = 0
                with file.open("rb") as f:
                    for img in ijson.items(f, "images.item"):
                        name = Path(img["file_name"])
                        if len(name.parts) == 1 and group:
                            name = Path(group) / name
                        if (
                            len(name.parts) != 2
                            or name.parts[0] not in GROUPS
                            or (group and name.parts[0] != group)
                        ):
                            raise ValueError(f"Unexpected image path: {name}")
                        if img["id"] in lookup:
                            raise ValueError(f"Duplicate image ID within {file}")
                        h, w = img["height"], img["width"]
                        image_path = root / "images" / name
                        size, orientation, reason = _header(image_path, (w, h))
                        if reason == "missing_file":
                            matches = _resolve_unicode(image_path, directories)
                            if len(matches) == 1:
                                actual = name.with_name(matches[0])
                                issues.append(
                                    {
                                        "split": split,
                                        "file": str(name),
                                        "resolved_file": str(actual),
                                        "action": "resolve",
                                        "reason": "unicode_normalization",
                                    }
                                )
                                resolved += 1
                                name = actual
                                size, orientation, reason = _header(root / "images" / name, (w, h))
                            elif matches:
                                reason = "ambiguous_filename"
                                ambiguous += 1
                            if reason == "missing_file":
                                missing += 1
                        if size != (w, h) or reason:
                            if reason:
                                action = "skip"
                                oversized += reason.endswith("_pixel_limit")
                            else:
                                action = _layout(size, (w, h), orientation)
                                reason = "unconfirmed"
                                if abs(size[0] * h - size[1] * w) <= max(w, h):
                                    reason = "similar_aspect"
                                elif size == (h, w):
                                    reason = "swapped_axes"
                            record = {
                                "split": split,
                                "file": str(name),
                                "rgb_wh": size,
                                "annotation_wh": (w, h),
                                "exif": orientation,
                                "action": action,
                                "reason": reason,
                            }
                            issues.append(record)
                            if len(issues) <= 5:
                                print(record, flush=True)
                            if action == "skip":
                                if strict:
                                    raise ValueError(f"Unresolved RGB image: {record}")
                                skipped += 1
                                lookup[img["id"]] = None
                                continue
                            corrected += 1
                        key = db.execute(
                            "INSERT INTO images(split,name,h,w) VALUES(?,?,?,?)",
                            (split, str(name), h, w),
                        ).lastrowid
                        lookup[img["id"]] = (key, h, w)
                count = ignored = 0
                with file.open("rb") as f:
                    for ann in ijson.items(f, "annotations.item"):
                        entry = lookup[ann["image_id"]]
                        if entry is None:
                            continue
                        key, h, w = entry
                        rle = ann["segmentation"]
                        if (
                            rle["size"] != [h, w]
                            or not isinstance(rle["counts"], str)
                            or not rle["counts"]
                        ):
                            raise ValueError(
                                f"Expected compressed COCO RLE: {file.name} {ann['id']}"
                            )
                        skip = bool(int(ann.get("remove", 0)) or int(ann.get("iscrowd", 0)))
                        db.execute(
                            "INSERT INTO masks VALUES(?,?,?)",
                            (key, rle["counts"].encode("ascii"), skip),
                        )
                        count += 1
                        ignored += skip
                print(
                    f"{len(lookup) - skipped}/{len(lookup)} images, EXIF corrected={corrected}, "
                    f"Unicode resolved={resolved}, skipped={skipped} (oversized={oversized}, "
                    f"missing={missing}, ambiguous={ambiguous}), {count} retained masks, {ignored} ignored",
                    flush=True,
                )
                if not lookup or count == ignored:
                    raise ValueError(f"No usable samples: {file}")
                db.commit()

            if signature(root) != stamp:
                raise ValueError("Annotations changed during indexing")
        report = Path(tmp) / REPORT
        report.write_text("".join(json.dumps(row) + "\n" for row in issues), encoding="utf-8")
        report.replace(root / REPORT)
        path.replace(root / INDEX)
        print(f"Size report: {root / REPORT} ({len(issues)} records)", flush=True)


class EntitySegDataset(Dataset):
    def __init__(self, root, split, image_size, *, buckets=()):
        if split not in {"train", "val"}:
            raise ValueError("EntitySeg supports train and val.")
        self.root = Path(root).expanduser().resolve()
        path = self.root / INDEX
        if not path.is_file():
            raise FileNotFoundError(f"Run python tools/prepare_entityseg.py --root {self.root}")
        self.uri = path.as_uri() + "?mode=ro"
        self.size = image_size
        self.db = None
        self.pid = None
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            if db.execute("SELECT stamp FROM metadata").fetchone()[0] != signature(self.root):
                raise ValueError("Stale EntitySeg index. Run tools/prepare_entityseg.py --rebuild")
            self.rows = db.execute(
                "SELECT key,name,h,w FROM images WHERE split=? ORDER BY key", (split,)
            ).fetchall()

        self.bucket_sizes = None
        if buckets:
            sizes = [tuple(hw) for hw in buckets]
            if any(len(hw) != 2 or any(x <= 0 or x % 16 for x in hw) for hw in sizes):
                raise ValueError("EntitySeg bucket dimensions must be positive multiples of 16")
            # Choose the canvas with the smallest fraction of padding.
            self.bucket_sizes = [
                max(sizes, key=lambda hw: min(h * hw[1], w * hw[0]) / max(h * hw[1], w * hw[0]))
                for _, _, h, w in self.rows
            ]

    def __getstate__(self):
        return {**self.__dict__, "db": None, "pid": None}

    def __len__(self):
        return len(self.rows)

    def _decode(self, index):
        from pycocotools import mask as coco

        if self.pid != os.getpid():
            self.db = sqlite3.connect(self.uri, uri=True)
            self.pid = os.getpid()
        key, name, h, w = self.rows[index]
        path = self.root / "images" / name
        rgb = _read_rgb(path, (w, h))
        height, width = self.bucket_sizes[index] if self.bucket_sizes else self.size or (h, w)
        layout = Letterbox((h, w), (height, width))
        rgb = layout.transform(rgb)
        ids = np.zeros(layout.content, dtype=np.int32)
        rows = self.db.execute(
            "SELECT counts,ignored FROM masks WHERE img=? ORDER BY rowid", (key,)
        )
        for i, (counts, ignored) in enumerate(rows, 1):
            mask = coco.decode({"size": [h, w], "counts": counts})
            inside = (
                cv2.resize(mask, layout.content[::-1], interpolation=cv2.INTER_NEAREST_EXACT) != 0
            )
            ids[inside] = np.where((ids[inside] == 0) & (not ignored), i, -1)
        return rgb, layout.pad(ids, -1)

    def __getitem__(self, index):
        key, name, h, w = self.rows[index]
        size = self.bucket_sizes[index] if self.bucket_sizes else self.size
        rgb, ids = cached_arrays(
            "entity",
            [self.root / "images" / name, self.root / INDEX],
            (key, h, w, size),
            lambda: self._decode(index),
        )
        rgb = torch.from_numpy(rgb).permute(2, 0, 1)
        masks = torch.from_numpy(ids)[None]
        return {
            "sequence_id": name,
            "rgb": rgb[None].float() / 255,
            "frame_indices": torch.tensor([0]),
            "frame_timestamps_sec": torch.zeros(1, dtype=torch.float64),
            "cutoff_sec": torch.tensor(0.0, dtype=torch.float64),
            "annotations": {
                "instance_map": masks,
                "pixel_valid": masks >= 0,
                "mask_available": (masks > 0).flatten(1).any(1),
                "object_slots_only": torch.tensor(True),
                "frame_local_instances": torch.tensor(True),
                "track_ids_verified": torch.tensor(False),
                "action_segments": None,
            },
        }
