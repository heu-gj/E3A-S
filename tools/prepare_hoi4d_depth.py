"""Stream the seven HOI4D depth volumes into E3A's registered depth directory."""

import argparse
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

SUFFIX = Path("align_depth/depth_video.avi")


def extract(root):
    parts = [root / "DEPTH" / f"HOI4D_depth_video.tar.gz{i}" for i in range(7)]
    for part in parts:
        if not part.is_file() or not part.stat().st_size:
            raise FileNotFoundError(f"Missing or empty volume: {part}")
    base = root / "extracted"
    destination = base / "depth/HOI4D_depth_video"
    release = base / "release/HOI4D_release"
    sequences = {
        p.parents[1].relative_to(release) for p in release.glob("*/*/*/*/*/*/*/align_rgb/image.mp4")
    }
    if not sequences:
        raise ValueError(f"No RGB sequences under {release}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {destination}. Use --check-only to inspect.")
    seen = set()
    written = 0
    print(
        f"Free space: {shutil.disk_usage(base).free / 2**30:.1f} GiB. Streaming 7 parts to {destination}",
        flush=True,
    )
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "HOI4D_depth_video"
        with (
            subprocess.Popen(["cat", *parts], stdout=subprocess.PIPE) as cat,
            subprocess.Popen(["gzip", "-dc"], stdin=cat.stdout, stdout=subprocess.PIPE) as gzip,
        ):
            cat.stdout.close()
            with gzip.stdout as stream:
                with tarfile.open(fileobj=stream, mode="r|", bufsize=1024 * 1024) as archive:
                    for member in archive:
                        path = PurePosixPath(member.name)
                        if not member.isfile() or path.parts[-2:] != SUFFIX.parts:
                            continue
                        if path.is_absolute() or ".." in path.parts or len(path.parts) < 9:
                            raise ValueError(f"Unsafe or invalid member: {path}")
                        seq = Path(*path.parts[-9:-2])
                        if seq not in sequences:
                            continue
                        if seq in seen or member.size <= 0:
                            raise ValueError(f"Duplicate or empty depth video: {path}")
                        if shutil.disk_usage(base).free < member.size + 1024**3:
                            raise OSError("Insufficient free space for depth extraction")
                        out = stage / seq / SUFFIX
                        out.parent.mkdir(parents=True, exist_ok=True)
                        with archive.extractfile(member) as src, out.open("xb") as dst:
                            shutil.copyfileobj(src, dst, 1024 * 1024)
                        if out.stat().st_size != member.size:
                            raise OSError(f"Truncated depth video: {path}")
                        seen.add(seq)
                        written += member.size
                        if len(seen) == 1 or len(seen) % 50 == 0:
                            print(
                                f"{len(seen)}/{len(sequences)} videos, {written / 2**30:.2f} GiB",
                                flush=True,
                            )
                # Read through the gzip trailer so CRC failures are reported.
                while stream.read(1024 * 1024):
                    pass
            if gzip.wait() or cat.wait():
                raise OSError("Failed to concatenate or decompress HOI4D volumes")
        if not seen:
            raise ValueError("No matching align_depth/depth_video.avi entries in the archive")
        stage.rename(destination)
    print(f"Extracted {len(seen)}/{len(sequences)} paired videos. Original volumes preserved.")


def check(root):
    from e3a.data.video import read_frames, video_info

    base = root / "extracted"
    release = base / "release/HOI4D_release"
    videos = sorted(release.glob("*/*/*/*/*/*/*/align_rgb/image.mp4"))
    pairs = []
    for rgb in videos:
        depth = base / "depth/HOI4D_depth_video" / rgb.parents[1].relative_to(release) / SUFFIX
        if depth.is_file() and depth.stat().st_size:
            pairs.append((rgb, depth))
    print(f"Paired depth/RGB: {len(pairs)}/{len(videos)}", flush=True)
    if not pairs:
        raise ValueError("No paired depth videos")
    for i in sorted({0, len(pairs) // 2, len(pairs) - 1}):
        rgb, depth = pairs[i]
        n, fps, size = video_info(rgb)
        m, rate, dims = video_info(depth)
        if (n, size) != (m, dims) or abs(fps - rate) > fps * 1e-4:
            raise ValueError(
                f"RGB/depth layouts differ: {depth}: {(n, fps, size)} vs {(m, rate, dims)}"
            )
        frame = read_frames(depth, [m // 2], dims, depth=True)[0]
        print(depth, frame.dtype, frame.shape, "range", frame.min(), frame.max(), flush=True)
        if frame.dtype.itemsize < 2 or not frame.any():
            raise ValueError(
                "Check depth codec and OpenCV support before enabling depth supervision"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(os.getenv("HOI4D_ROOT", "/data2/gaojia/datasets/HOI4D"))
    )
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if not args.check_only:
        extract(root)
    check(root)
