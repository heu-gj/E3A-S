import json

import numpy as np
import pytest
from PIL import Image
from pycocotools import mask as coco

from e3a.data.datasets.entityseg import GROUPS, REPORT, EntitySegDataset, build_index, sources


def test_exif_and_quarantine(tmp_path):
    pixels = np.zeros((16, 32, 3), np.uint8)
    pixels[:, :16, 0] = 255
    encoded = coco.encode(np.asfortranarray(np.zeros((32, 16), np.uint8)))
    encoded["counts"] = encoded["counts"].decode()
    for split, group, file in sources(tmp_path):
        file.parent.mkdir(parents=True, exist_ok=True)
        folder = tmp_path / "images" / (group or GROUPS[0])
        folder.mkdir(parents=True, exist_ok=True)
        images = []
        annotations = []
        for i in [0, 1, 2]:
            name = f"{split}_{i}.jpg"
            exif = Image.Exif()
            exif[274] = 6 if i == 0 else 1
            image = Image.fromarray(pixels)
            if i == 2:
                image = image.resize((32, 64))
            image.save(folder / name, exif=exif)
            images.append(
                {
                    "file_name": name if group else GROUPS[0] + "/" + name,
                    "id": i,
                    "height": 32,
                    "width": 16,
                }
            )
            annotations.append({"image_id": i, "id": i, "segmentation": encoded})
        file.write_text(json.dumps({"images": images, "annotations": annotations}))
    build_index(tmp_path)
    report = [json.loads(line) for line in (tmp_path / REPORT).read_text().splitlines()]
    assert [r["action"] for r in report] == ["exif", "skip", "skip"] * 4
    assert report[2]["reason"] == "similar_aspect"
    with pytest.raises(ValueError, match="Unresolved RGB"):
        build_index(tmp_path, strict=True)
    ds = EntitySegDataset(tmp_path, "train", None)
    assert len(ds) == 3 and len(EntitySegDataset(tmp_path, "val", None)) == 1
    rgb = ds[0]["rgb"]
    assert rgb.shape == (1, 3, 32, 16)
    assert rgb[0, 0, 3, 3] > 0.9 and rgb[0, 0, -4, 3] < 0.1
