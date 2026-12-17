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
    bucketed = EntitySegDataset(tmp_path, "train", (32, 64), buckets=[[32, 16], [16, 32]])
    assert bucketed[0]["rgb"].shape == (1, 3, 32, 16)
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


def test_unicode_filenames_and_missing_images(tmp_path):
    import unicodedata

    encoded = coco.encode(np.ones((8, 8), dtype=np.uint8, order="F"))
    encoded["counts"] = encoded["counts"].decode()
    for split, group, file in sources(tmp_path):
        folder = tmp_path / "images" / (group or GROUPS[0])
        folder.mkdir(parents=True, exist_ok=True)
        file.parent.mkdir(parents=True, exist_ok=True)
        actual = f"{split}_personinter_pexels-joão-jesus-3512506.jpg"
        requested = unicodedata.normalize("NFD", actual)
        Image.new("RGB", (8, 8), "red").save(folder / actual)
        if (folder / requested).exists():
            pytest.skip("Filesystem normalizes Unicode filenames")
        for suffix in ("Ǻ", "Å\u0301"):
            Image.new("RGB", (8, 8)).save(folder / f"{split}_{suffix}.jpg")
        (folder / f"{split}_bad.jpg").write_bytes(b"bad")
        names = [
            requested,
            f"{split}_missing.jpg",
            f"{split}_A\u030a\u0301.jpg",
            f"{split}_bad.jpg",
        ]
        images = [
            {
                "id": i,
                "file_name": name if group else GROUPS[0] + "/" + name,
                "width": 8,
                "height": 8,
            }
            for i, name in enumerate(names)
        ]
        anns = [{"image_id": i, "segmentation": encoded} for i in range(len(names))]
        file.write_text(json.dumps({"images": images, "annotations": anns}))
    build_index(tmp_path)
    records = [json.loads(line) for line in (tmp_path / REPORT).read_text().splitlines()]
    assert [r["reason"] for r in records] == [
        "unicode_normalization",
        "missing_file",
        "ambiguous_filename",
        "unidentified_image",
    ] * 4
    with pytest.raises(ValueError, match="missing_file"):
        build_index(tmp_path, strict=True)
    for split, count in (("train", 3), ("val", 1)):
        ds = EntitySegDataset(tmp_path, split, None)
        assert len(ds) == count
        assert "joão" in ds[0]["sequence_id"]
        assert ds[0]["rgb"][0, 0].mean() > 0.9
        assert (ds[0]["annotations"]["instance_map"] == 1).all()
