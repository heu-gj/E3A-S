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
    fitted = EntitySegDataset(tmp_path, "train", (32, 64))[0]
    assert (fitted["rgb"][..., 24:40] == rgb).all()
    valid = fitted["annotations"]["pixel_valid"]
    assert valid[..., 24:40].all() and valid.sum() == 32 * 16
    assert (fitted["annotations"]["instance_map"][~valid] == -1).all()


def test_oversize_isolation(tmp_path, monkeypatch):
    from e3a.data.datasets.entityseg import _read_rgb

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    for split, group, file in sources(tmp_path):
        folder = tmp_path / "images" / (group or GROUPS[0])
        folder.mkdir(parents=True, exist_ok=True)
        file.parent.mkdir(parents=True, exist_ok=True)
        images, annotations = [], []
        for i, size in enumerate([8, 12, 16, None]):
            name = f"{split}_{i}.jpg"
            if size:
                Image.new("RGB", (size, size)).save(folder / name)
            images.append(
                {
                    "id": i,
                    "file_name": name if group else GROUPS[0] + "/" + name,
                    "width": 8 if size else 20000,
                    "height": 8 if size else 11000,
                }
            )
            annotations.append({"image_id": i, "segmentation": {"size": [8, 8], "counts": "P2"}})
        file.write_text(json.dumps({"images": images, "annotations": annotations}))
    build_index(tmp_path)
    assert Image.MAX_IMAGE_PIXELS == 100
    report = [json.loads(line) for line in (tmp_path / REPORT).read_text().splitlines()]
    assert [r["reason"] for r in report] == [
        "pillow_pixel_limit",
        "pillow_pixel_limit",
        "annotation_pixel_limit",
    ] * 4
    assert len(EntitySegDataset(tmp_path, "train", None)) == 3
    assert len(EntitySegDataset(tmp_path, "val", None)) == 1
    with pytest.raises(ValueError, match="pixel_limit"):
        _read_rgb(folder / "val_2.jpg", (8, 8))
    with pytest.raises(ValueError, match="pixel_limit"):
        build_index(tmp_path, strict=True)
