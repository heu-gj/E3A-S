import json
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from e3a.data.epic_frames import (
    _check_pts,
    _frame_step,
    extract_pyav,
    filter_retry_windows,
    folder,
    read_window,
)


def test_exact_epic_ticks():
    stream = SimpleNamespace(
        start_time=0, time_base=Fraction(1, 60000), average_rate=Fraction(60000, 1001)
    )
    frame = SimpleNamespace(is_corrupt=False, time_base=stream.time_base, pts=157157)
    _check_pts(frame, stream, 158, _frame_step(stream))
    for invalid in (None, 157158, 158158, 156156):
        frame.pts = invalid
        with pytest.raises(ValueError):
            _check_pts(frame, stream, 158, _frame_step(stream))


def test_average_rate_does_not_shift_epic_pts():
    ratio = Fraction(241137886847, 241140660000)
    stream = SimpleNamespace(
        start_time=0, time_base=Fraction(1, 60000), average_rate=Fraction(60000, 1001) * ratio
    )
    step = _frame_step(stream)
    assert step == 1001
    for n in (2, 158, 792, 50000):
        frame = SimpleNamespace(is_corrupt=False, time_base=stream.time_base, pts=(n - 1) * 1001)
        _check_pts(frame, stream, n, step)
        frame.pts += 1
        with pytest.raises(ValueError, match="expected_pts"):
            _check_pts(frame, stream, n, step)


def test_epic_pyav_repair(tmp_path):
    av = pytest.importorskip("av")
    video = tmp_path / "P01_10.MP4"
    with av.open(str(video), "w") as container:
        stream = container.add_stream("libx264", rate=Fraction(60000, 1001))
        stream.codec_context.width, stream.codec_context.height = 64, 48
        stream.codec_context.pix_fmt = "yuv420p"
        for i in range(800):
            frame = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), (i % 8) * 30, np.uint8), format="rgb24"
            )
            frame.pts = i
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    numbers = [1, 59, 158, 792]
    job = (tmp_path, video, (48, 64), 95, numbers, 0)
    checks = [(1, 59), (158,), (792,)]
    assert extract_pyav(job, checks)["written"] == 4
    directory = folder(*job[:4])
    (directory / "frame_0000000158.jpg").write_bytes(b"broken")
    (directory / "unverified").touch()
    result = extract_pyav(job, checks)
    assert result["reused"] == 3 and result["written"] == 1
    images, _ = read_window(*job[:4], [n - 1 for n in numbers])
    for image, n in zip(images, numbers, strict=True):
        assert abs(image.mean() - ((n - 1) % 8) * 30) < 6
    with pytest.raises(ValueError):
        extract_pyav((*job[:4], [801], 0), [])
    with pytest.raises(ValueError, match="Unverified"):
        read_window(*job[:4], [0])


def test_ordinal_keeps_pictures_across_pts_gap(tmp_path):
    av = pytest.importorskip("av")
    video = tmp_path / "P02_09.MP4"
    with av.open(str(video), "w") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.codec_context.width, stream.codec_context.height = 64, 48
        stream.codec_context.pix_fmt = "yuv420p"
        for i in range(100):
            frame = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), (i % 8) * 30, np.uint8), format="rgb24"
            )
            frame.pts = i + (2 if i >= 60 else 0)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    job = (tmp_path, video, (48, 64), 95, [60, 61, 62], 0)
    checks = [(60, 61), (62,)]
    result = extract_pyav(job, checks, ordinal=True, cutoffs=[(62, 2.05, "late")])
    assert result["pts_changes"] == 1 and result["first_changes"][0][0] == 61
    assert result["decoded"] == 100 and result["late_windows"] == ["late"]
    with pytest.raises(ValueError, match="Unverified"):
        read_window(*job[:4], [61])
    broken = tmp_path / "P30_08.MP4"
    broken.touch()
    bad = folder(tmp_path, broken, (48, 64), 95)
    bad.mkdir(parents=True)
    (bad / "unverified").write_text("decode failed")
    report = tmp_path / "retry.json"
    report.write_text(
        json.dumps(
            {
                "experiment": "epic_v31",
                "decoder": "ordinal",
                "quality": 95,
                "size": [48, 64],
                "unique_frames": 4,
                "videos": [
                    result,
                    {
                        "video": str(broken),
                        "requested": 1,
                        "missing": 1,
                        "problem": "decode failed",
                    },
                ],
            }
        )
    )
    windows = [
        SimpleNamespace(frames=[SimpleNamespace(path=path)], narration_id=uid)
        for path, uid in [(video, "ok"), (video, "late"), (broken, "bad")]
    ]
    kept, permits, counts = filter_retry_windows(windows, tmp_path, (48, 64), 95, report)
    assert kept == windows[:1] and counts == {"excluded_decode": 1, "excluded_late": 1}
    read_window(*job[:4], [59], permit=permits[video])
    (bad / "unverified").write_text("changed")
    with pytest.raises(ValueError):
        filter_retry_windows(windows, tmp_path, (48, 64), 95, report)
    result = extract_pyav(job, checks, ordinal=True, cutoffs=[(62, 2.1, "safe")])
    assert result["missing"] == 0 and result["reused"] == 3
    images, _ = read_window(*job[:4], [59, 60, 61])
    for i, img in enumerate(images, 59):
        assert abs(img.mean() - (i % 8) * 30) < 6
