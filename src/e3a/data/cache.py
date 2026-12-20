"""Optional read-through cache of deterministic CPU preprocessing only."""

import hashlib
import os
import shutil
import warnings
import zipfile
from pathlib import Path

import cv2
import numpy as np

from ..artifacts import atomic_output


def cached_arrays(kind, files, options, build):
    root = os.environ.get("E3A_CACHE_DIR")
    if not root:
        return build()
    stamps = []
    for file in files:
        stat = file.stat()
        stamps.append((str(file.resolve()), stat.st_size, stat.st_mtime_ns))
    key = hashlib.sha256(repr((1, cv2.__version__, stamps, options)).encode()).hexdigest()
    path = Path(root).expanduser() / kind / key[:2] / (key + ".npz")
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as archive:
                return archive["rgb"], archive["extra"]
        except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
            warnings.warn(f"Rebuilding unreadable cache entry {path}", stacklevel=2)
    if os.environ.get("E3A_CACHE_READ_ONLY") == "1":
        return build()
    rgb, extra = build()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(path.parent).free < 50 * 1024**3:
            warnings.warn("Cache writes paused below 50 GiB free", stacklevel=2)
        else:
            with atomic_output(path) as tmp, tmp.open("wb") as stream:
                np.savez(stream, rgb=rgb, extra=extra)
    except OSError as exc:
        warnings.warn(f"Cache write failed: {exc}", stacklevel=2)
    return rgb, extra
