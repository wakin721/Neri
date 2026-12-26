"""Bounded, disposable local index for large, fully checkpointed camera databases.

Only original detection JSON is persisted. Validation flags, file metadata,
review history and overlays are always resolved by the live preview pipeline.
"""
from __future__ import annotations

import hashlib
import logging
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import struct
import tempfile
import zlib


_MIN_DB = 16 * 1024 * 1024
_MAX_ROW = 16 * 1024 * 1024
_MAX_INDEX = 128 * 1024 * 1024
_HEADER = struct.Struct("<II")
_LOG = logging.getLogger(__name__)


def _directory():
    override = os.getenv("NERI_PREVIEW_INDEX_DIR")
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2] / "temp" / "validation_index_cache"


def trim(limit):
    """Remove only managed index files, including when caching is disabled."""
    try:
        entries = sorted(_directory().glob("*.nvi"), key=lambda p: p.stat().st_mtime_ns,
                         reverse=True)
    except OSError:
        return
    for entry in entries:
        if len(entry.stem) != 64 or any(c not in "0123456789abcdef" for c in entry.stem):
            continue
        try:
            size = entry.stat().st_size
            if not limit or size > limit:
                entry.unlink()
            else:
                limit -= size
        except OSError:
            _LOG.debug("Could not trim preview index", exc_info=True)


def generation(path):
    """Never trust main-file contents alone when SQLite has pending pages."""
    try:
        stat = path.stat()
        if stat.st_size < _MIN_DB or not stat.st_ino:
            return None
        for suffix in ("-wal", "-journal"):
            try:
                if Path(str(path) + suffix).stat().st_size:
                    return None
            except FileNotFoundError:
                pass
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns,
                stat.st_ctime_ns)
    except OSError:
        return None


def prefetch(path, conn, count, check):
    """Read the source once in disk order and bind the index to the exact bytes.

    Called inside a pinned SQLite snapshot. Opening and closing another fd on
    POSIX would release this process's SQLite locks, so use only on Windows.
    A WAL checkpoint need not advance the SQLite header change counter.
    """
    if os.name != "nt":
        return None
    try:
        size = path.stat().st_size
        if not _MIN_DB <= size <= 768 * 1024**2:
            return None
        # Avoid scanning a whole DB for a partial directory or a legacy schema.
        total = conn.execute(
            "SELECT count(*) FROM detections INDEXED BY idx_det_imgfile"
        ).fetchone()[0]
        if count * 2 < total:
            return None
        digest = hashlib.sha256()
        block = memoryview(bytearray(min(size, 2 * 1024**2)))
        with path.open("rb", buffering=0) as source:
            remaining = size
            while remaining:
                check()
                read = source.readinto(block[:remaining])
                if not read:
                    return None
                digest.update(block[:read])
                remaining -= read
        return digest.digest()
    except (OSError, sqlite3.Error):
        # Prefetch is only a hint. SQLite is the authoritative reader.
        return None


class Index:
    """One atomic, checksummed snapshot per camera and filename selection."""

    def __init__(self, path, digest, payload, limit):
        key = hashlib.sha256(os.fsencode(path)).hexdigest()
        self.path = _directory() / (key + ".nvi")
        self.signature = hashlib.sha256(
            repr((1, key, digest)).encode() + payload.encode("utf-8")
        ).digest()
        self.limit = limit
        self.rows = bytearray()
        self._jobs = deque()
        self._worker = None

    def load(self):
        try:
            with self.path.open("rb") as file:
                size = os.fstat(file.fileno()).st_size
                if (size > min(self.limit, _MAX_INDEX)
                        or file.read(32) != self.signature):
                    return None
                digest = file.read(32)
                data = file.read(size)
            if len(data) + 64 != size or hashlib.sha256(data).digest() != digest:
                return None
            return data
        except OSError:
            return None

    @staticmethod
    def unpack(data):
        try:
            yield from Index._unpack(data)
        except (ValueError, struct.error, zlib.error) as exc:
            raise OSError("Invalid preview index") from exc

    @staticmethod
    def _unpack(data):
        offset = 0
        while offset < len(data):
            name_size, size = _HEADER.unpack_from(data, offset)
            offset += _HEADER.size
            name = data[offset:offset + name_size].decode("utf-8")
            offset += name_size
            decoder = zlib.decompressobj()
            raw = decoder.decompress(data[offset:offset + size], _MAX_ROW + 1)
            if not decoder.eof or len(raw) > _MAX_ROW or offset + size > len(data):
                raise ValueError("Invalid cached detection")
            offset += size
            yield name, raw.decode("utf-8")

    def add(self, name, raw):
        if self.rows is None:
            return
        if not isinstance(raw, str) or len(raw) > _MAX_ROW:
            self.rows = None
            return
        value = raw.encode("utf-8")
        if len(value) > _MAX_ROW:
            self.rows = None
            return
        # Overlap zlib (which releases the GIL) with parsing the next rows.
        # Bound the queue even when the camera contains unusually large videos.
        try:
            if self._worker is None:
                self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="preview-index")
            self._jobs.append((name.encode("utf-8"), self._worker.submit(zlib.compress, value, 1)))
        except (OSError, RuntimeError):
            self.rows = None
            return
        if len(self._jobs) >= 4:
            self._append_next()

    def _append_next(self):
        key, job = self._jobs.popleft()
        try:
            packed = job.result()
        except (OSError, RuntimeError, zlib.error):
            self.rows = None
            return
        if len(self.rows) + _HEADER.size + len(key) + len(packed) + 64 > min(self.limit, _MAX_INDEX):
            self.rows = None
            return
        self.rows.extend(_HEADER.pack(len(key), len(packed)))
        self.rows.extend(key)
        self.rows.extend(packed)

    def close(self):
        if self._worker is not None:
            self._worker.shutdown(wait=False, cancel_futures=True)
            self._worker = None

    def finish(self):
        while self._jobs and self.rows is not None:
            self._append_next()

    def save(self):
        if not self.rows:
            return
        directory = self.path.parent
        temp = None
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as file:
                temp = Path(file.name)
                file.write(self.signature)
                file.write(hashlib.sha256(self.rows).digest())
                file.write(self.rows)
            temp.replace(self.path)
            temp = None
            trim(self.limit)
        except OSError:
            _LOG.debug("Preview index unavailable", exc_info=True)
        finally:
            if temp is not None:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass
