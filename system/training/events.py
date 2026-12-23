"""Group camera-trap images into trigger events using capture timestamps."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
from stat import S_ISREG
from typing import Any, Iterator, NamedTuple

from PIL import Image

from system.media_identity import FileIdentity as _FileIdentity
from system.media_identity import file_identity as _file_identity

from .policy import IMAGE_SUFFIXES

EVENT_GAP_SECONDS = 10
DETECTION_DB_FILENAME = "detections.db"
_MAX_FILE_TIME_CACHE = 50000
_MAX_DIR_EVENT_CACHE = 512
_MAX_DB_CAPTURE_CACHE = 512
_DatabaseStamp = tuple[_FileIdentity, _FileIdentity | None]
_EventMap = dict[str, tuple[_FileIdentity, str]]
_DETECTION_CAPTURE_SQL = """
SELECT image_filename,
       json_extract(detection_json, '$.capture_time') AS capture_time_json
FROM detections
WHERE image_filename IS NOT NULL
  AND json_valid(detection_json) = 1
"""


class _StoredCapture(NamedTuple):
    captured: datetime
    source_identity: _FileIdentity


class _BatchState:
    __slots__ = ("generation", "directories")

    def __init__(self, generation: int) -> None:
        self.generation = generation
        self.directories: dict[
            Path,
            tuple[int | None, _DatabaseStamp | None],
        ] = {}


def _complete_identity(identity: _FileIdentity | None) -> bool:
    return identity is not None and identity[4] != 0


def _parse_extracted_json(raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, bytes):
        try:
            raw = raw.decode("utf-8")
        except UnicodeDecodeError:
            return None
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return None


def _parse_trusted_capture_time(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    from system.backend.media_time import parse_embedded_capture_time

    captured = parse_embedded_capture_time(value)
    if captured is None:
        return None
    # Keep the recorded camera clock so EXIF grouping stays byte-for-byte stable.
    return captured.replace(tzinfo=None)


def _coerce_source_identity(capture: dict[str, Any]) -> _FileIdentity | None:
    raw = capture.get("source_identity")
    if not isinstance(raw, (list, tuple)) or len(raw) != 5:
        return None
    if any(isinstance(part, bool) or not isinstance(part, int) for part in raw):
        return None
    size, mtime_ns, change_time, dev, ino = raw
    if size < 0 or ino == 0:
        return None
    return size, mtime_ns, change_time, dev, ino


def _parse_stored_capture(
    capture_raw: Any,
) -> _StoredCapture | None:
    capture = _parse_extracted_json(capture_raw)
    if not isinstance(capture, dict) or capture.get("timestamp_reliable") is not True:
        return None
    captured = _parse_trusted_capture_time(capture.get("date_taken"))
    if captured is None:
        return None
    source_identity = _coerce_source_identity(capture)
    if source_identity is None:
        return None
    return _StoredCapture(captured, source_identity)


class TriggerEventResolver:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._file_time_cache: dict[tuple[str, _FileIdentity], datetime | None] = {}
        self._dir_event_cache: dict[
            tuple[str, str],
            tuple[int, _DatabaseStamp | None, _EventMap],
        ] = {}
        self._db_capture_cache: dict[
            Path,
            tuple[_DatabaseStamp, dict[str, _StoredCapture]],
        ] = {}
        self._generation = 0
        self._batch_local = threading.local()

    @contextmanager
    def batch(self) -> Iterator[TriggerEventResolver]:
        """Share database probes and directory stats for one enqueue batch."""
        stack = getattr(self._batch_local, "stack", None)
        if stack is None:
            stack = []
            self._batch_local.stack = stack
        stack.append(_BatchState(self._generation))
        try:
            yield self
        finally:
            stack.pop()

    def invalidate(self) -> None:
        """Drop reusable metadata caches after an explicit external write."""
        with self._lock:
            self._file_time_cache.clear()
            self._dir_event_cache.clear()
            self._db_capture_cache.clear()
            self._generation += 1

    def _active_batch(self) -> _BatchState | None:
        stack = getattr(self._batch_local, "stack", None)
        if not stack:
            return None
        state = stack[-1]
        generation = self._generation
        if state.generation != generation:
            state.directories.clear()
            state.generation = generation
        return state

    @staticmethod
    def _capture_time(path: Path) -> datetime | None:
        try:
            with Image.open(path) as image:
                exif = image.getexif()
                raw = exif.get(36867) or exif.get(306)
        except (OSError, ValueError):
            return None
        if not raw:
            return None
        text = str(raw).strip()
        for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(text, fmt)
            except ValueError:
                continue
        return None

    @staticmethod
    def _stat_identity(path: Path) -> _FileIdentity | None:
        try:
            info = os.stat(path)
        except OSError:
            return None
        if not S_ISREG(info.st_mode):
            return None
        identity = _file_identity(info)
        return identity if identity[4] != 0 else None

    @staticmethod
    def _stat_db_file(path: Path) -> _FileIdentity | None:
        try:
            info = os.stat(path)
        except OSError:
            return None
        if not S_ISREG(info.st_mode):
            return None
        return _file_identity(info)

    def _detection_db_signature(self, db_path: Path) -> _DatabaseStamp | None:
        main = self._stat_db_file(db_path)
        if main is None:
            return None
        wal = self._stat_db_file(Path(f"{db_path}-wal"))
        if wal is not None and wal[0] <= 0:
            wal = None
        # SHM is a transient reader/writer coordination file, not data identity.
        return main, wal

    def _load_detection_captures(self, db_path: Path) -> dict[str, _StoredCapture]:
        captures: dict[str, _StoredCapture] = {}
        try:
            uri = f"{db_path.resolve().as_uri()}?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=1.0)) as conn:
                cursor = conn.execute(_DETECTION_CAPTURE_SQL)
                for filename, capture_raw in cursor:
                    if not isinstance(filename, str) or not filename:
                        continue
                    if os.path.splitext(filename)[1].lower() not in IMAGE_SUFFIXES:
                        continue
                    stored = _parse_stored_capture(capture_raw)
                    if stored is not None:
                        captures[filename] = stored
        except (OSError, ValueError, sqlite3.Error):
            return {}
        return captures

    def _cached_detection_captures(
        self,
        parent_dir: Path,
        db_path: Path,
        db_signature: _DatabaseStamp | None,
    ) -> dict[str, _StoredCapture]:
        if db_signature is None:
            return {}
        with self._lock:
            cached = self._db_capture_cache.get(parent_dir)
            if cached is not None and cached[0] == db_signature:
                return cached[1]
        loaded = self._load_detection_captures(db_path)
        with self._lock:
            if len(self._db_capture_cache) >= _MAX_DB_CAPTURE_CACHE:
                self._db_capture_cache.pop(next(iter(self._db_capture_cache)))
            self._db_capture_cache[parent_dir] = (db_signature, loaded)
        return loaded

    def _directory_probe(
        self,
        parent_dir: Path,
        db_path: Path,
        batch: _BatchState | None,
    ) -> tuple[int | None, _DatabaseStamp | None]:
        if batch is not None:
            cached = batch.directories.get(parent_dir)
            if cached is not None:
                return cached
        try:
            dir_mtime_ns = parent_dir.stat().st_mtime_ns
        except OSError:
            dir_mtime_ns = None
        signature = self._detection_db_signature(db_path)
        result = (dir_mtime_ns, signature)
        if batch is not None:
            batch.directories[parent_dir] = result
        return result

    def _store_capture_time(
        self,
        path: Path,
        identity: _FileIdentity | None,
        db_captures: dict[str, _StoredCapture],
    ) -> datetime | None:
        if _complete_identity(identity):
            stored = db_captures.get(path.name)
            if stored is not None and stored.source_identity == identity:
                return stored.captured
        return self._cached_capture_time(path, identity)

    def _cached_capture_time(
        self,
        path: Path,
        identity: _FileIdentity | None,
    ) -> datetime | None:
        if not _complete_identity(identity):
            return self._capture_time(path)
        cache_key = (str(path), identity)
        with self._lock:
            if cache_key in self._file_time_cache:
                return self._file_time_cache[cache_key]
        captured = self._capture_time(path)
        with self._lock:
            if len(self._file_time_cache) >= _MAX_FILE_TIME_CACHE:
                self._file_time_cache.pop(next(iter(self._file_time_cache)))
            self._file_time_cache[cache_key] = captured
        return captured

    @staticmethod
    def _entry_identity(
        entry_stat: os.stat_result,
        candidate: Path,
    ) -> _FileIdentity | None:
        identity = _file_identity(entry_stat)
        if identity[4] != 0:
            return identity
        # Windows directory-entry stats do not carry the file index.
        try:
            info = os.stat(candidate)
        except OSError:
            return None
        if not S_ISREG(info.st_mode):
            return None
        identity = _file_identity(info)
        return identity if identity[4] != 0 else None

    def event_key(self, path: Path, *, folder_key: str) -> str:
        path = Path(path)
        batch = self._active_batch()
        try:
            resolved_target = path.resolve()
        except OSError:
            resolved_target = path
        target_identity = self._stat_identity(resolved_target)
        resolved_target_key = str(resolved_target)
        parent_dir = resolved_target.parent
        db_path = parent_dir / DETECTION_DB_FILENAME
        dir_mtime_ns, db_signature = self._directory_probe(parent_dir, db_path, batch)
        dir_cache_key = (str(parent_dir), folder_key)
        if dir_mtime_ns is not None and _complete_identity(target_identity):
            with self._lock:
                cached_entry = self._dir_event_cache.get(dir_cache_key)
                if (
                    cached_entry is not None
                    and cached_entry[0] == dir_mtime_ns
                    and cached_entry[1] == db_signature
                ):
                    cached_target = cached_entry[2].get(resolved_target_key)
                    if cached_target is not None and cached_target[0] == target_identity:
                        return cached_target[1]

        db_captures = self._cached_detection_captures(
            parent_dir,
            db_path,
            db_signature,
        )
        target_time = self._store_capture_time(
            resolved_target,
            target_identity,
            db_captures,
        )
        if target_time is None:
            identity = f"{folder_key}|file|{resolved_target_key}"
            return hashlib.sha256(identity.encode("utf-8")).hexdigest()

        timed: list[tuple[datetime, Path, _FileIdentity | None]] = []
        event_map: _EventMap = {}
        try:
            with os.scandir(parent_dir) as directory_entries:
                for entry in directory_entries:
                    if os.path.splitext(entry.name)[1].lower() not in IMAGE_SUFFIXES:
                        continue
                    try:
                        if not entry.is_file():
                            continue
                        entry_stat = entry.stat()
                        # parent_dir has already been resolved. Only links may
                        # point elsewhere, outside the scope of this camera DB.
                        candidate = Path(entry.path)
                        link = entry.is_symlink()
                        if link:
                            candidate = candidate.resolve()
                    except OSError:
                        continue
                    if candidate == resolved_target:
                        entry_identity = target_identity
                        captured = target_time
                    else:
                        entry_identity = self._entry_identity(entry_stat, candidate)
                        captured = self._store_capture_time(
                            candidate,
                            entry_identity,
                            {} if link else db_captures,
                        )
                    if captured is not None:
                        timed.append((captured, candidate, entry_identity))
                    elif _complete_identity(entry_identity):
                        identity = f"{folder_key}|file|{candidate}"
                        event_map[str(candidate)] = (
                            entry_identity,
                            hashlib.sha256(identity.encode("utf-8")).hexdigest(),
                        )
        except OSError:
            timed = [(target_time, resolved_target, target_identity)]
            event_map.clear()

        timed.sort(key=lambda item: (item[0], item[1].name.casefold()))

        digest = ""
        previous_time: datetime | None = None
        target_event_key: str | None = None
        for captured, candidate, entry_identity in timed:
            if (
                previous_time is None
                or (captured - previous_time).total_seconds() > EVENT_GAP_SECONDS
            ):
                cluster_start = captured.isoformat()
                identity = f"{folder_key}|event|{cluster_start}"
                digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
            candidate_key = str(candidate)
            if _complete_identity(entry_identity):
                event_map[candidate_key] = (entry_identity, digest)
            if candidate_key == resolved_target_key:
                target_event_key = digest
            previous_time = captured

        if dir_mtime_ns is not None and event_map:
            with self._lock:
                if len(self._dir_event_cache) >= _MAX_DIR_EVENT_CACHE:
                    self._dir_event_cache.pop(next(iter(self._dir_event_cache)))
                self._dir_event_cache[dir_cache_key] = (
                    dir_mtime_ns,
                    db_signature,
                    event_map,
                )

        if target_event_key is None:
            identity = f"{folder_key}|time|{target_time.isoformat()}"
            return hashlib.sha256(identity.encode("utf-8")).hexdigest()
        return target_event_key
