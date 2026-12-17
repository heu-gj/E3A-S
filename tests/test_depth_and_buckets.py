import io
import runpy
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from e3a.config import load_config
from e3a.data import windows

ROOT = Path(__file__).resolve().parents[1]


def test_bucket_batches(monkeypatch):
    cfg = load_config(ROOT / "configs", overrides=["experiment=epic_entityseg_buckets"])
    assert len(cfg.sources["entity"].entityseg_buckets) == 7
    assert cfg.sources["epic"].image_size == [432, 768]
    sizes = [(432, 768), (768, 432), (576, 576)] * 3
    dataset = SimpleNamespace(bucket_sizes=sizes)
    monkeypatch.setattr(windows, "world_size", lambda: 2)
    batches = []
    for rank in range(2):
        monkeypatch.setattr(windows, "rank", lambda r=rank: r)
        sampler = windows.RankBatches(dataset, 2, train=True, seed=19)
        sampler.set_epoch(3)
        local = list(sampler)
        assert len(local) == 3
        batches.extend(local)
    assert all(len({sizes[i] for i in batch}) == 1 for batch in batches)
    assert sorted(i for batch in batches for i in batch) == list(range(9))


def test_stream_parts(tmp_path):
    mod = runpy.run_path(str(ROOT / "tools/prepare_hoi4d_depth.py"))
    base = tmp_path / "extracted"
    seq = Path("ZY001/H1/C1/N1/S1/s01/T1")
    rgb = base / "release/HOI4D_release" / seq / "align_rgb/image.mp4"
    rgb.parent.mkdir(parents=True)
    rgb.touch()
    out = base / "depth/HOI4D_depth_video" / seq / mod["SUFFIX"]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo(str(Path("HOI4D_depth_video") / seq / mod["SUFFIX"]))
        info.size = 5
        tar.addfile(info, io.BytesIO(b"depth"))
    data = buf.getvalue()
    (tmp_path / "DEPTH").mkdir()
    for i in range(7):
        part = tmp_path / "DEPTH" / f"HOI4D_depth_video.tar.gz{i}"
        part.write_bytes(data[i * len(data) // 7 : (i + 1) * len(data) // 7])
    last = part.read_bytes()
    part.write_bytes(last[:-5])
    with pytest.raises((OSError, tarfile.TarError)):
        mod["extract"](tmp_path)
    assert not out.exists()
    part.write_bytes(last)
    mod["extract"](tmp_path)
    assert out.read_bytes() == b"depth"
    with pytest.raises(FileExistsError):
        mod["extract"](tmp_path)
