"""Build the shared EntitySeg index and preview RGB/mask alignment."""

import argparse
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

from e3a.data.datasets.entityseg import INDEX, EntitySegDataset, build_index


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=Path(os.getenv("ENTITYSEG_ROOT", "/data2/gaojia/datasets/EntitySeg")),
    )
    p.add_argument("--rebuild", action="store_true")
    args = p.parse_args()
    root = args.root.expanduser()
    if args.rebuild or not (root / INDEX).exists():
        build_index(root)
    rng = np.random.default_rng(42)
    for split in ("train", "val"):
        ds = EntitySegDataset(root, split, (288, 512))
        with closing(sqlite3.connect(ds.uri, uri=True)) as db:
            counts = np.array(
                [
                    row[0]
                    for row in db.execute(
                        """
                SELECT count(m.img) FROM images i LEFT JOIN masks m
                ON i.key=m.img AND m.ignored=0 WHERE i.split=? GROUP BY i.key
            """,
                        (split,),
                    )
                ]
            )
        print(
            split,
            "non-ignored masks before resize",
            int(counts.sum()),
            "images >32",
            int((counts > 32).sum()),
            "images >64",
            int((counts > 64).sum()),
            "images without usable masks",
            int((counts == 0).sum()),
        )
        previews = []
        for idx in np.linspace(0, len(ds) - 1, 6, dtype=int):
            sample = ds[int(idx)]
            rgb = sample["rgb"][0].permute(1, 2, 0).numpy() * 255
            ids = sample["annotations"]["instance_map"][0].numpy()
            colors = rng.integers(0, 256, size=(max(1, int(ids.max()) + 1), 3))
            overlay = rgb.copy()
            valid = ids > 0
            overlay[valid] = 0.45 * rgb[valid] + 0.55 * colors[ids[valid]]
            previews.append(np.hstack([rgb, overlay]))
        file = root / f"preview_{split}.jpg"
        Image.fromarray(np.vstack(previews).astype(np.uint8)).save(file, quality=95)
        print(split, len(ds), file)


if __name__ == "__main__":
    main()
