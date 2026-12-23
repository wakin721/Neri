"""Version of a local image, shared by EXIF, event and feature caches."""
from __future__ import annotations

import os

FileIdentity = tuple[int, int, int, int, int]


def file_identity(info: os.stat_result) -> FileIdentity:
    # On Windows Python exposes different ctime semantics through paths and
    # handles. Device and file IDs still distinguish a same-stamp replacement.
    changed = info.st_ctime_ns if os.name != "nt" else 0
    return info.st_size, info.st_mtime_ns, changed, info.st_dev, info.st_ino
