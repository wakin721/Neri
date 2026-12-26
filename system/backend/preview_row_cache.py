"""Short-lived, versioned SQLite readers for interactive directory previews."""
from __future__ import annotations

import gc
import hashlib
import json
import logging
import marshal
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from . import preview_disk_cache as disk

try:
    from msgspec import DecodeError as _FastDecodeError
    from msgspec.json import decode as _fast_json
except ImportError:  # Lightweight deployments may only have the stdlib.
    _fast_json = None
    _FastDecodeError = ValueError


_MAX_MB = 256
_limit_bytes = _MAX_MB * 1024 * 1024
_disk_limit = 512 * 1024 * 1024
_MAX_READERS = 16
_IDLE_SECONDS = 30
_RECORDS_IDLE_SECONDS = 300
_log = logging.getLogger(__name__)


@dataclass
class _Reader:
    conn: sqlite3.Connection | None
    identity: tuple[int, int]
    version: int | None = None
    # Only bytes produced here from json.loads. Never unmarshal disk or DB bytes.
    # Rehydrate a private tree per request so box edits cannot leak into the cache.
    records: dict[str, tuple[bytes, bytes] | None] = field(default_factory=dict)
    size: int = 0
    expires: float = 0
    records_expires: float = 0

    def close(self):
        if self.conn is None:
            return
        try:
            self.conn.close()
        except sqlite3.Error:
            _log.warning("Unable to close preview reader", exc_info=True)
        finally:
            self.conn = None
            self.version = None


_idle: OrderedDict[Path, _Reader] = OrderedDict()
_active: dict[int, int] = {}
_lock = threading.Lock()
_epoch = 0
_timer: threading.Timer | None = None


def _prune():
    global _timer
    evicted = False
    with _lock:
        _timer = None
        now = time.monotonic()
        for path, reader in list(_idle.items()):
            if reader.expires <= now:
                reader.close()
            if reader.records_expires <= now:
                reader.records.clear()
                reader.size = 0
                if reader.conn is None:
                    _idle.pop(path, None)
                    evicted = True
        _schedule()
    if evicted:
        gc.collect()


def _schedule():
    global _timer
    if _timer is not None:
        return
    deadlines: list[float] = []
    for reader in _idle.values():
        if reader.conn is not None:
            deadlines.append(reader.expires)
        if reader.records or reader.conn is None:
            deadlines.append(reader.records_expires)
    if deadlines:
        delay = min(deadlines) - time.monotonic()
        _timer = threading.Timer(max(0, delay), _prune)
        _timer.daemon = True
        _timer.start()


def clear():
    global _epoch, _timer
    with _lock:
        _epoch += 1
        timer = _timer
        _timer = None
        while _idle:
            reader = _idle.popitem()[1]
            reader.close()
            reader.records.clear()
            reader.size = 0
    if timer is not None:
        timer.cancel()


def configure(settings):
    """Respect the user's scan cache setting, with a separate ceiling for RAM."""
    global _limit_bytes, _disk_limit
    limit_mb = settings.get("preview_cache_max_mb") if isinstance(settings, dict) else None
    try:
        requested = int(limit_mb)
    except (ValueError, TypeError, OverflowError):
        requested = _MAX_MB
    limit = (requested if 0 <= requested <= _MAX_MB else _MAX_MB) * 1024 * 1024
    disk_limit = (requested if 0 <= requested <= 16384 else 512) * 1024 * 1024
    if limit != _limit_bytes or disk_limit != _disk_limit:
        _disk_limit = disk_limit
        _limit_bytes = limit
        clear()
    disk.trim(disk_limit)


def enabled():
    return _limit_bytes > 0


def _identity(path):
    stat = path.stat()
    if not stat.st_ino:
        raise OSError("Cannot identify preview source")
    return stat.st_dev, stat.st_ino


def _checkout(path):
    identity = _identity(path)
    with _lock:
        epoch = _epoch
        reader = _idle.pop(path, None)
        if reader is not None:
            _active[id(reader)] = reader.size
    if reader is not None:
        if (reader.conn is not None and reader.identity == identity
                and reader.expires > time.monotonic()):
            return epoch, reader
        reader.close()
    try:
        conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True,
                               check_same_thread=False, timeout=0.25)
    except BaseException:
        with _lock:
            _active.pop(id(reader), None)
        raise
    # After closing an idle handle, keep the bounded decoded entries only.
    # Reopening forces a live query and a byte comparison for every result.
    fresh = _Reader(conn, identity)
    with _lock:
        _active.pop(id(reader), None)
        if reader is not None and reader.identity == identity:
            fresh.records, reader.records = reader.records, {}
            fresh.size = reader.size
            _active[id(fresh)] = fresh.size
    return epoch, fresh


def _reserve(reader, extra):
    """Account for concurrent scans without blocking a foreground reader."""
    with _lock:
        active = sum(_active.values()) + extra
        if active > _limit_bytes:
            return False
        while _idle and active + sum(r.size for r in _idle.values()) > _limit_bytes:
            _idle.popitem(last=False)[1].close()
        _active[id(reader)] = _active.get(id(reader), 0) + extra
        return True


def _release(path, epoch, reader):
    with _lock:
        _active.pop(id(reader), None)
        remaining = _limit_bytes - sum(_active.values())
        if not reader.records or epoch != _epoch or path in _idle or reader.size > remaining:
            reader.close()
            return
        now = time.monotonic()
        reader.expires = now + _IDLE_SECONDS
        reader.records_expires = now + _RECORDS_IDLE_SECONDS
        _idle[path] = reader
        while len(_idle) > _MAX_READERS or sum(r.size for r in _idle.values()) > remaining:
            evicted = _idle.popitem(last=False)[1]
            evicted.close()
            evicted.records.clear()
            evicted.size = 0
        _schedule()


def _decode(raw, old):
    # A validation-only commit also bumps data_version. On a changed DB,
    # verify the actual bytes, never a filename or a seconds-resolution date.
    if not isinstance(raw, (str, bytes)):
        return None, None
    digest = hashlib.sha256(raw.encode("utf-8") if isinstance(raw, str) else raw).digest()
    if old is not None and old[0] == digest:
        return marshal.loads(old[1]), old
    try:
        if _fast_json is not None and len(raw) >= 4096:
            try:
                data = _fast_json(raw)
            except (_FastDecodeError, ValueError, OverflowError, RecursionError):
                # Retain compatibility with legacy JSON (e.g. non-finite numbers).
                data = json.loads(raw)
        else:
            data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, None
    if not isinstance(data, dict):
        return None, None
    return data, (digest, marshal.dumps(data))


def read(path, filenames, payload, *, detection_sql, validation_sql, check, report):
    """Read a single camera snapshot. Each checked-out reader has one owner.

    data_version is comparable only on the same connection. A new connection
    always reads the source, including after replacement, expiry or clearing.
    """
    path = path.absolute()
    epoch, reader = _checkout(path)
    conn = reader.conn
    assert conn is not None
    pending = None
    try:
        stamp = disk.generation(path)
        conn.execute("BEGIN")
        # Pin the read snapshot before sampling the version. Read all flags
        # live, including false and missing, even on a full detection hit.
        flags = {}
        for name, flag in conn.execute(validation_sql, (payload,)):
            check()
            flags.setdefault(str(name), bool(flag))
        version = conn.execute("PRAGMA data_version").fetchone()[0]
        previous = reader.records if version == reader.version else {}
        records = {}
        detections = {}
        missing = []
        for name in filenames:
            check()
            if name not in previous:
                missing.append(name)
                continue
            entry = records[name] = previous[name]
            if entry is not None:
                detections[name] = marshal.loads(entry[1])
            report(len(records))

        if missing:
            wanted = payload if len(missing) == len(filenames) else json.dumps(sorted(missing), ensure_ascii=False)
            retain = True
            cached = None
            if len(missing) == len(filenames) and _disk_limit:
                digest = disk.prefetch(path, conn, len(missing), check)
                if digest is not None and stamp is not None:
                    index = disk.Index(path, digest, payload, _disk_limit)
                    cached = index.load()
                    if cached is None:
                        pending = index
            if cached is not None:
                rows = disk.Index.unpack(cached)
            else:
                rows = ((name, raw) for _, name, raw in conn.execute(detection_sql, (wanted,)))
            for name, raw in rows:
                check()
                if cached is not None and name not in filenames:
                    raise OSError("Unexpected preview index row")
                if name in detections:
                    continue
                old = reader.records.pop(name, None)
                data, entry = _decode(raw, old)
                if entry is not None:
                    if pending is not None:
                        pending.add(name, raw)
                    detections[name] = data
                    if retain and entry is not old:
                        extra = len(entry[1]) - len(old[1]) if old else len(entry[1]) + 288 + 4 * len(name)
                        retain = _reserve(reader, extra)
                    if retain:
                        records[name] = entry
                    report(len(detections))
            if retain:
                for name in missing:
                    records.setdefault(name, None)
            else:
                # Never retain a partial result as negative cache entries.
                records.clear()
        if pending is not None:
            pending.finish()
        conn.rollback()
        if conn.execute("PRAGMA data_version").fetchone()[0] != version:
            # A WAL writer committed during decoding. Discard this snapshot
            # and let the caller perform a fresh combined SELECT.
            raise OSError("Preview source changed while reading")
        if _identity(path) != reader.identity:
            raise OSError("Preview source replaced while reading")
        if stamp is not None and disk.generation(path) != stamp:
            raise OSError("Preview source changed while reading")
        check()
        reader.version = version
        reader.records = records
        reader.size = sum(288 + len(k) * 4 + (len(v[1]) if v else 0) for k, v in records.items())
    except BaseException:
        with _lock:
            _active.pop(id(reader), None)
        reader.close()
        raise
    finally:
        if pending is not None:
            pending.close()
    if pending is not None:
        with _lock:
            if epoch == _epoch:
                pending.save()
    _release(path, epoch, reader)
    return detections, flags
