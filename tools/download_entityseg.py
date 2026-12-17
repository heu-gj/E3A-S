#!/usr/bin/env python3
"""Download Adobe EntitySeg masks and matching RGB images for E3A (Linux)."""

import argparse
import fcntl
import getpass
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from time import sleep
from zipfile import BadZipFile, ZipFile

RELEASE = "https://github.com/adobe-research/EntitySeg-Dataset/releases/download/v1.0"
REPO = "datasets/qqlu1992/Adobe_EntitySeg/resolve/main"
GROUPS = ("entity_01_11580", "entity_02_11598", "entity_03_10049")
# Sizes from the v1.0 release and the author's HF tree. Skip *_split.z* duplicates.
IMAGES = {
    "lr": (5150023447, 3990737516, 3129594563),
    "original": (17116414086, 25707982901, 19071027015),
}
LABELS = {
    "lr": {"train_lr": 824006539, "val_lr": 33589082},
    "original": {
        "train_01": 633657717,
        "train_02": 1051383328,
        "train_03": 751643678,
        "val": 99273346,
    },
}


def manifest(root, version, endpoint):
    folder = "images_lr" if version == "lr" else "images"
    for label, size in LABELS[version].items():
        name = f"entityseg_{label}.json"
        yield f"{RELEASE}/{name}", root / "annotations/entity_segmentation" / name, size, None
    for group, size in zip(GROUPS, IMAGES[version], strict=True):
        name = group + ".zip"
        if version == "original" and group == GROUPS[2]:
            name = "images_03_10049.zip"
        yield (
            f"{endpoint.rstrip('/')}/{REPO}/{folder}/{name}",
            root / "archives" / folder / name,
            size,
            root / folder / group,
        )


def check(path, size, archive):
    if path.stat().st_size != size:
        raise ValueError(f"Unexpected length: {path}")
    if archive:
        with ZipFile(path) as z:
            if not z.namelist():
                raise ValueError(f"Empty archive: {path}")
    else:
        with path.open("rb") as f:
            prefix = f.read(256).lstrip()
            f.seek(-min(256, size), 2)
            if not prefix.startswith(b"{") or not f.read().rstrip().endswith(b"}"):
                raise ValueError(f"Invalid JSON envelope: {path}")


def get_token():
    token = os.getenv("HF_TOKEN")
    home = Path(os.getenv("HF_HOME", "~/.cache/huggingface")).expanduser()
    path = Path(os.getenv("HF_TOKEN_PATH", str(home / "token"))).expanduser()
    if not token and path.is_file():
        token = path.read_text().strip()
    if not token and sys.stdin.isatty():
        token = getpass.getpass("Hugging Face read token (hidden, not saved): ").strip()
    if not token or not re.fullmatch(r"hf_[a-zA-Z0-9_-]+", token):
        raise ValueError("Provide a valid HF_TOKEN or run interactively.")
    return token


def download(url, dest, size, attempts, token=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    archive = dest.suffix == ".zip"
    if dest.exists():
        check(dest, size, archive)
        print("Already present:", dest)
        return
    part = dest.with_name(dest.name + ".part")
    for i in range(attempts):
        offset = part.stat().st_size if part.exists() else 0
        if offset > size:
            raise ValueError(f"Oversized partial file: {part}")
        if offset == size:
            break
        print(f"Attempt {i + 1}/{attempts}, {offset / 1e9:.3f} / {size / 1e9:.3f} GB", flush=True)
        auth = token and url.startswith("https://huggingface.co/")
        result = subprocess.run(
            [
                "curl",
                "-q",
                *(["--header", "@-"] if auth else []),
                "--write-out",
                "%{http_code}",
                "--fail",
                "--location",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--connect-timeout",
                "30",
                "--speed-time",
                "120",
                "--speed-limit",
                "1024",
                "--continue-at",
                "-",
                "--output",
                str(part),
                url,
            ],
            input=f"Authorization: Bearer {token}\n".encode() if auth else b"",
            env={k: v for k, v in os.environ.items() if k != "HF_TOKEN"},
            stdout=subprocess.PIPE,
            check=False,
        )
        code = result.returncode
        if result.stdout in (b"401", b"403", b"404"):
            raise RuntimeError(
                f"HTTP {result.stdout.decode()} for {url}. Check access, token permissions or URL."
            )
        if part.exists() and part.stat().st_size == size:
            break
        if code in (23, 33, 36, 63):
            raise RuntimeError(f"curl {code}: check disk or range support. Partial file: {part}")
        if i + 1 < attempts:
            sleep(min(60, 2 ** min(i + 1, 6)))
    if not part.exists() or part.stat().st_size != size:
        raise RuntimeError(f"Download incomplete, rerun to resume: {dest}")
    check(part, size, archive)
    part.replace(dest)


def extract(archive, target):
    target.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z:
        files = {}
        for info in z.infolist():
            p = Path(info.filename)
            if info.is_dir() or "__MACOSX" in p.parts or p.name.startswith("."):
                continue
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
                continue
            if p.name in files:
                raise ValueError(f"Duplicate image basename: {info.filename}")
            files[p.name] = info
        if not files:
            raise ValueError(f"No images: {archive}")
        print(f"Extracting {len(files)} images to {target}", flush=True)
        for i, (name, info) in enumerate(files.items(), 1):
            dest = target / name
            if dest.exists():
                if dest.stat().st_size != info.file_size:
                    raise ValueError(f"Existing image size mismatch: {dest}")
                continue
            tmp = dest.with_name(name + ".part")
            with z.open(info) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
            tmp.replace(dest)
            if i % 1000 == 0:
                print(f"  {i}/{len(files)}", flush=True)
        return len(files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/data2/gaojia/datasets/EntitySeg"))
    p.add_argument("--version", choices=IMAGES, default="lr")
    p.add_argument("--attempts", type=int, default=20)
    p.add_argument("--plan", action="store_true")
    p.add_argument("--no-extract", action="store_true")
    args = p.parse_args()
    if args.attempts < 1:
        p.error("--attempts must be positive")
    root = args.root.expanduser().resolve()
    jobs = list(manifest(root, args.version, "https://huggingface.co"))
    total = sum(job[2] for job in jobs)
    print(f"EntitySeg {args.version}, {total / 1e9:.3f} GB before extraction", root)
    if args.plan:
        for url, dest, size, _ in jobs:
            print(f"{size / 1e9:.3f} GB {url} -> {dest}")
        return
    if not shutil.which("curl"):
        raise RuntimeError("Install curl first")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        remaining = 0
        for _, dest, size, target in jobs:
            part = dest.with_name(dest.name + ".part")
            if not dest.exists():
                remaining += max(0, size - (part.stat().st_size if part.exists() else 0))
            if target and not args.no_extract:
                existing = sum(f.stat().st_size for f in target.glob("*") if f.is_file())
                remaining += max(0, int(1.1 * size) - existing)
        if shutil.disk_usage(root).free < remaining:
            raise RuntimeError(f"Estimated additional space required: {remaining / 1e9:.2f} GB")
        token = get_token() if any(t and not d.exists() for _, d, _, t in jobs) else None
        jobs.sort(key=lambda job: job[3] is None)
        count = 0
        for i, (url, dest, size, target) in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {dest.name}", flush=True)
            download(url, dest, size, args.attempts, token)
            if target and not args.no_extract:
                count += extract(dest, target)
        print("Finished:", root)
        if not args.no_extract:
            print("Images in archives:", count)
            if count != 33227:
                print("Check image count against annotations before training.", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, BadZipFile) as exc:
        sys.exit(f"EntitySeg: {exc}")
