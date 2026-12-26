"""Local, reconstructible camera index for interactive false-positive review.

Coordinates are stored in an R-tree only for the broad phase. The matcher
always checks the original double precision geometry and current human labels.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, closing
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
from time import time_ns

import numpy as np

from system.dino.state import default_state_root
from system.config import SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_VIDEO_EXTENSIONS
from . import false_positive_match as match

log = logging.getLogger(__name__)
# Bump on descriptor, geometry or indexing policy changes.
_VERSION = 2
_BATCH = 64


class IndexConflict(RuntimeError):
    pass


def _directory_key(directory):
    return hashlib.sha256(os.path.normcase(str(directory)).encode()).hexdigest()


def index_path(directory):
    directory = Path(directory).expanduser().resolve()
    root = default_state_root() / "false_positive_index"
    return root / f"{_directory_key(directory)}-v{_VERSION}.sqlite3"


def _database_stamp(db):
    def info(path):
        try:
            stat = path.stat()
            # A reader on an idle WAL database can create an empty sidecar.
            # Its presence alone says nothing about committed camera records.
            if not stat.st_size:
                return None
            return stat.st_size, stat.st_mtime_ns, stat.st_ino
        except FileNotFoundError:
            return None

    return (info(db), info(db.with_name(db.name + "-wal")), info(db.with_name(db.name + "-journal")))


def database_stamp(db):
    return _database_stamp(db)


def record_hash(raw, validated):
    return hashlib.sha256(f"{validated}/{raw}".encode()).hexdigest()


def read_db_rows(db, names=None):
    rows = {}
    with closing(sqlite3.connect(Path(db).as_uri() + "?mode=ro", uri=True)) as conn:
        query = ("SELECT d.image_filename,d.detection_json,v.is_validated FROM detections d "
                 "LEFT JOIN validation v ON v.image_filename=d.image_filename")
        if names is None:
            cursor = conn.execute(query)
        else:
            requested = [str(name) for name in sorted(set(names))]
            if not requested:
                return rows
            cursor = _selected_db_rows(conn, query, requested)
        for name, raw, flag in cursor:
            if not name or Path(name).name != name:
                continue
            if not isinstance(raw, str):
                raw = str(raw)
            rows[name] = (raw, flag, record_hash(raw, flag))
    return rows


def _selected_db_rows(conn, query, requested):
    batch_size = 500
    if hasattr(conn, "getlimit"):
        batch_size = min(batch_size, conn.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER))
    # All batches must see the same validation and detection snapshot.
    if len(requested) > batch_size:
        conn.execute("BEGIN")
    for start in range(0, len(requested), batch_size):
        batch = requested[start:start + batch_size]
        placeholders = ",".join("?" for _ in batch)
        yield from conn.execute(query + f" WHERE d.image_filename IN ({placeholders})", batch)


def geometry_record(path, data):
    boxes = [None] * len(data["检测框"]) if isinstance(data["检测框"], list) else []
    for i, box in match._record_box_entries(data):
        boxes[i] = {
            "边界框": match._raw_bbox_values(box),
            "frame_index": match._frame_index(path, data, box),
            "false_positive_protected": match._manual_box(box),
        }
    record = {"检测框": boxes, "is_video": match._is_video(path, data)}
    size = match._MatchContext.record_dimensions(data)
    if size:
        record["width"], record["height"] = size
    return record


def record_extent(record):
    max_x = 1.0
    max_y = 1.0
    if record is not None:
        for _, box in match._record_box_entries(record):
            values = match._raw_bbox_values(box)
            if values is None:
                continue
            if all(0.0 <= value <= 1.0 for value in values):
                continue
            max_x = max(max_x, abs(values[0]), abs(values[2]))
            max_y = max(max_y, abs(values[1]), abs(values[3]))
    return max(max_x, 1.0), max(max_y, 1.0)


def project_database_rows(directory, rows, names=None):
    from .false_positive import _is_manual

    directory = Path(directory)
    records = {}
    validated = set()
    selected = set(rows) if names is None else set(names)
    for name in sorted(selected):
        if name not in rows:
            continue
        raw, flag, _ = rows[name]
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if not isinstance(data, dict) or not data.get("检测框"):
            continue
        path = directory / name
        records[path] = geometry_record(path, data)
        if flag or _is_manual(data):
            validated.add(path)
    return records, validated


def media_stamps(directory, check):
    # On Windows scandir already has the size and last-write timestamp.
    stamps = {}
    with os.scandir(directory) as entries:
        for i, entry in enumerate(entries):
            if i % _BATCH == 0:
                check()
            if not entry.is_file(follow_symlinks=False) or entry.is_symlink():
                continue
            if not entry.name.lower().endswith(SUPPORTED_IMAGE_EXTENSIONS + SUPPORTED_VIDEO_EXTENSIONS):
                continue
            try:
                stat = entry.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            stamps[directory / entry.name] = (stat.st_size, stat.st_mtime_ns)
    return stamps


_SCHEMA = """
    CREATE TABLE IF NOT EXISTS metadata (
        id INTEGER PRIMARY KEY CHECK(id=1), signature TEXT, width REAL, height REAL
    );
    CREATE TABLE IF NOT EXISTS dimensions (
        name TEXT PRIMARY KEY, size INTEGER, mtime INTEGER, width INTEGER, height INTEGER
    );
    CREATE VIRTUAL TABLE IF NOT EXISTS bounds USING rtree(
        id, x1, x2, y1, y2, +name, +idx
    );
    CREATE TABLE IF NOT EXISTS features (
        name TEXT, idx INTEGER, stamp BLOB, target BLOB, background BLOB,
        PRIMARY KEY(name,idx)
    );
    CREATE TABLE IF NOT EXISTS files (
        name TEXT PRIMARY KEY, size INTEGER NOT NULL, mtime INTEGER NOT NULL,
        record_hash TEXT, extent_x REAL NOT NULL, extent_y REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS index_state (
        id INTEGER PRIMARY KEY CHECK(id=1), version INTEGER NOT NULL,
        complete INTEGER NOT NULL DEFAULT 0,
        bounds_count INTEGER NOT NULL DEFAULT 0,
        file_count INTEGER NOT NULL DEFAULT 0
    );
"""

_REQUIRED_COLUMNS = {
    "metadata": {"id", "signature", "width", "height"},
    "dimensions": {"name", "size", "mtime", "width", "height"},
    "bounds": {"id", "x1", "x2", "y1", "y2", "name", "idx"},
    "features": {"name", "idx", "stamp", "target", "background"},
    "files": {"name", "size", "mtime", "record_hash", "extent_x", "extent_y"},
    "index_state": {"id", "version", "complete", "bounds_count", "file_count"},
}


def _schema_matches(conn):
    for table, expected in _REQUIRED_COLUMNS.items():
        columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        if not expected.issubset(columns):
            return False
    return True


def _initialize_schema(conn):
    conn.executescript(_SCHEMA)
    if _schema_matches(conn):
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        for table in ("bounds", "features", "dimensions", "files", "index_state", "metadata"):
            conn.execute(f"DROP TABLE IF EXISTS {table}")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    conn.executescript(_SCHEMA)


def _connect_index(path):
    conn = sqlite3.connect(path, timeout=10)
    try:
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        _initialize_schema(conn)
    except Exception:
        conn.close()
        raise
    return conn


def _is_corrupt_database(error):
    text = str(error).lower()
    return isinstance(error, sqlite3.DatabaseError) and any(
        token in text for token in ("malformed", "not a database", "database disk image")
    )


def _quarantine_index(path):
    suffix = f".corrupt-{os.getpid()}-{time_ns()}"
    moved = []
    try:
        for side in (path, path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")):
            if side.exists():
                target = side.with_name(side.name + suffix)
                side.replace(target)
                moved.append((side, target))
    except OSError:
        for original, target in reversed(moved):
            try:
                target.replace(original)
            except OSError:
                pass
        return False
    for _, target in moved:
        try:
            target.unlink()
        except OSError:
            pass
    return True


@contextmanager
def camera_index(directory):
    directory = Path(directory).expanduser().resolve()
    path = index_path(directory)
    conn = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            conn = _connect_index(path)
        except sqlite3.DatabaseError as exc:
            if not _is_corrupt_database(exc) or not _quarantine_index(path):
                raise
            log.warning("Camera index file was corrupt; rebuilding", exc_info=True)
            conn = _connect_index(path)
    except (OSError, sqlite3.Error):
        if conn is not None:
            conn.close()
        log.warning("Camera index unavailable; using direct search", exc_info=True)
        yield None
        return
    with closing(conn):
        index = CameraIndex(directory, conn)
        try:
            yield index
        finally:
            index.flush()


class CameraIndex:
    def __init__(self, directory, conn):
        self.directory = Path(directory).expanduser().resolve()
        self.conn = conn
        self.pending = []
        self.stamps = {}
        self.extent = None
        self.sizes = {}
        self.published_signature = None
        self.published_extent = None
        self.schema_ready = False

    def signature(self, db, stamps=None, db_stamp=None):
        current = self.stamps if stamps is None else stamps
        source_stamp = _database_stamp(db) if db_stamp is None else db_stamp
        h = hashlib.sha256(repr(source_stamp).encode())
        for path, stamp in sorted(current.items(), key=lambda entry: entry[0].name):
            h.update(repr((path.name, stamp)).encode())
        return h.hexdigest()

    def load(self, signature):
        row = self.conn.execute("SELECT signature,width,height FROM metadata WHERE id=1").fetchone()
        state = self.conn.execute(
            "SELECT version,complete,bounds_count,file_count FROM index_state WHERE id=1"
        ).fetchone()
        self.published_signature = row[0] if row else None
        self.published_extent = None
        if row and row[1] is not None and row[2] is not None:
            width, height = float(row[1]), float(row[2])
            if math.isfinite(width) and math.isfinite(height):
                self.published_extent = (width, height)
        self.schema_ready = bool(
            state and int(state[0]) == _VERSION and int(state[1]) == 1
        )
        self.sizes = {}
        for name, size, mtime, width, height in self.conn.execute("SELECT * FROM dimensions"):
            path = self.directory / name
            if self.stamps.get(path) == (size, mtime):
                self.sizes[path] = (width, height)
        if self.schema_ready:
            actual_bounds = self.conn.execute("SELECT count(*) FROM bounds").fetchone()[0]
            actual_files = self.conn.execute("SELECT count(*) FROM files").fetchone()[0]
            if actual_bounds != int(state[2]) or actual_files != int(state[3]):
                log.warning("Camera index tables are inconsistent; rebuilding")
                self.schema_ready = False
                self.extent = None
                return False
        if self.schema_ready and row and row[0] == signature and self.published_extent is not None:
            self.extent = self.published_extent
            return True
        self.extent = None
        return False

    def manifest(self):
        return {
            name: (size, mtime, digest, extent_x, extent_y)
            for name, size, mtime, digest, extent_x, extent_y
            in self.conn.execute("SELECT * FROM files")
        }

    def _read_photo_sizes(self, work, check, report=None, start=0.0, span=0.0):
        if not work:
            return

        def read_size(path):
            check()
            try:
                return match._photo_dimensions(path, *self.stamps[path])
            except (OSError, ValueError, SyntaxError):
                return None

        if report:
            report("读取照片尺寸", 0, len(work), start)
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="neri-photo-size") as pool:
            for offset in range(0, len(work), _BATCH):
                check()
                chunk = work[offset:offset + _BATCH]
                for i, (path, size) in enumerate(zip(chunk, pool.map(read_size, chunk)), 1):
                    check()
                    if size:
                        self.sizes[path] = size
                    n = offset + i
                    if report:
                        report("读取照片尺寸", n, len(work), start + span * n / len(work))

    def _missing_size_work(self, context, validated):
        work = []
        for path, data in context.rows:
            if path in validated or match._is_video(path, data) or path in self.sizes:
                continue
            if path not in self.stamps or context.record_dimensions(data) is not None:
                continue
            if any((v := match._raw_bbox_values(b)) and max(v) > 1 for _, b in context.boxes(path, data)):
                work.append(path)
        return work

    def _dimension_rows(self, names=None):
        return [
            (path.name, *self.stamps[path], *size)
            for path, size in self.sizes.items()
            if path in self.stamps and (names is None or path.name in names)
        ]

    def _feature_keys(self, context, path, data):
        keys = {}
        for index, box in context.boxes(path, data):
            ref = match._BoxRef(path, index, box, data)
            if context.geometry(ref) is None:
                continue
            key = self.feature_key(context, ref)
            if key is not None:
                keys[index] = key
        return keys

    def _prune_features(self, valid_by_name, names=None):
        stale = []
        if names is None:
            rows = self.conn.execute("SELECT name,idx,stamp FROM features")
        else:
            selected = sorted(set(names))
            if not selected:
                return
            rows = []
            for start in range(0, len(selected), 500):
                chunk = selected[start:start + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows.extend(self.conn.execute(
                    f"SELECT name,idx,stamp FROM features WHERE name IN ({placeholders})",
                    chunk,
                ))
        for name, index, stamp in rows:
            key = valid_by_name.get(name, {}).get(index)
            if key is None or stamp != key:
                stale.append((name, index))
        for start in range(0, len(stale), 500):
            self.conn.executemany(
                "DELETE FROM features WHERE name=? AND idx=?", stale[start:start + 500],
            )

    def _apply_finish(self, signature, check, *, files=None, dimensions=None, bounds_count=0):
        if files is not None:
            self.conn.execute("DELETE FROM files")
            if files:
                self.conn.executemany("INSERT INTO files VALUES(?,?,?,?,?,?)", files)
        if dimensions is not None:
            self.conn.execute("DELETE FROM dimensions")
            if dimensions:
                self.conn.executemany("INSERT INTO dimensions VALUES(?,?,?,?,?)", dimensions)
        file_count = self.conn.execute("SELECT count(*) FROM files").fetchone()[0]
        self.conn.execute("INSERT OR REPLACE INTO metadata VALUES(1,?,?,?)",
                          (signature, *self.extent))
        self.conn.execute(
            "INSERT OR REPLACE INTO index_state VALUES(1,?,1,?,?)",
            (_VERSION, bounds_count, file_count),
        )
        self.published_signature = signature
        self.published_extent = self.extent
        self.schema_ready = True

    def _manifest_entries(self, records, validated, manifest):
        entries = {}
        if manifest:
            for path, (digest, extent_x, extent_y) in manifest.items():
                stamp = self.stamps.get(path)
                if stamp:
                    entries[path.name] = (
                        int(stamp[0]), int(stamp[1]), digest,
                        float(extent_x), float(extent_y),
                    )
        for path in set(records) | set(validated):
            stamp = self.stamps.get(path)
            if not stamp or path.name in entries:
                continue
            record = records.get(path)
            extent_x, extent_y = record_extent(record)
            entries[path.name] = (
                int(stamp[0]), int(stamp[1]), None,
                float(extent_x), float(extent_y),
            )
        return entries

    def build(self, records, validated, signature, check, report, *, prepare=None,
              manifest=None, verify=None):
        context = match._MatchContext(records)
        self.extent = None
        self.configure(context)
        work = self._missing_size_work(context, validated)
        self._read_photo_sizes(work, check, report, .08, .32)
        for path in work:
            context.dimensions_cache[path] = self.sizes.get(path)
        self.extent = context._fallback_extent()
        if prepare is not None:
            prepare()
        report("建立空间索引", 0, len(context.rows), .40)
        bounds = []
        valid_keys = {}
        for n, (path, data) in enumerate(context.rows, 1):
            check()
            if path in validated:
                continue
            file_bounds = []
            for i, box in context.boxes(path, data):
                if match._manual_box(box):
                    continue
                geom = context.geometry(match._BoxRef(path, i, box, data))
                if geom is not None:
                    file_bounds.append((geom.x1, geom.x2, geom.y1, geom.y2, path.name, i))
            if file_bounds:
                bounds.extend(file_bounds)
                valid_keys[path.name] = self._feature_keys(context, path, data)
            if n % _BATCH == 0:
                report("建立空间索引", n, len(context.rows), .40 + .05 * n / len(context.rows))
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            check()
            if verify is not None:
                verify()
            self.conn.execute("DELETE FROM bounds")
            for i in range(0, len(bounds), 512):
                check()
                self.conn.executemany("INSERT INTO bounds VALUES(NULL,?,?,?,?,?,?)", bounds[i:i+512])
            check()
            self._prune_features(valid_keys)
            entries = self._manifest_entries(records, validated, manifest)
            self._apply_finish(
                signature, check,
                files=[(name, *entry) for name, entry in sorted(entries.items())],
                dimensions=self._dimension_rows(),
                bounds_count=len(bounds),
            )
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        return context

    def configure(self, context):
        for path, data in context.rows:
            if path in self.sizes and context.record_dimensions(data) is None:
                context.dimensions_cache[path] = self.sizes[path]
        context._extent = self.extent
        context.feature_store = self
        context._feature_mask = None

    def overlapping(self, geom):
        if geom is None:
            return {}
        hits = {}
        # SQLite rounds lower bounds down and upper bounds up. False hits
        # are harmless; even boxes just on the IoU threshold are retained.
        for name, i in self.conn.execute(
            "SELECT name,idx FROM bounds WHERE x1<=? AND x2>=? AND y1<=? AND y2>=?",
            (geom.x2, geom.x1, geom.y2, geom.y1),
        ):
            hits.setdefault(self.directory / name, set()).add(i)
        return hits

    def feature_key(self, context, ref):
        stamp = self.stamps.get(ref.path)
        if not stamp:
            return None
        # A context fixes the boxes for a file. Reuse the serialized mask for
        # consecutive frames, retaining only the current file's geometry.
        cached = getattr(context, "_feature_mask", None)
        if cached is None or cached[0] != ref.path:
            mask = tuple((g.x1, g.y1, g.x2, g.y2) for g in context.all_geometries(ref.path, ref.record))
            cached = context._feature_mask = (ref.path, repr(mask).encode())
        frame = context._image_cache_key(ref)[1]
        # Preserve the exact stored tuple representation without copying the
        # potentially large mask into a new string for every observation.
        digest = hashlib.sha256(f"({stamp!r}, {frame!r}, ".encode())
        digest.update(cached[1])
        digest.update(f", {context.geometry(ref)!r})".encode())
        return digest.digest()

    def get(self, ref, key):
        if key is None:
            return None
        try:
            row = self.conn.execute(
                "SELECT target,background FROM features WHERE name=? AND idx=? AND stamp=?",
                (ref.path.name, ref.index, key),
            ).fetchone()
            if row:
                arrays = tuple(np.frombuffer(v, dtype="<f8") for v in row)
                if all(a.size and np.isfinite(a).all() for a in arrays):
                    return arrays
        except (sqlite3.Error, ValueError, TypeError):
            pass
        return None

    def put(self, ref, key, target, background):
        if key is None or target is None or background is None:
            return
        self.pending.append((ref.path.name, ref.index, key, target.astype("<f8", copy=False).tobytes(),
                             background.astype("<f8", copy=False).tobytes()))
        if len(self.pending) >= _BATCH:
            self.flush()

    def update(self, records, validated, dirty_paths, removed, entries, signature,
               expected_signature, expected_extent, new_extent, check, report=None,
               *, prepare=None, verify=None):
        if new_extent != expected_extent:
            raise IndexConflict("Camera extent changed; rebuild required")
        self.extent = expected_extent
        dirty_paths = {Path(path) for path in dirty_paths}
        removed = {str(name) for name in removed}
        dirty_names = {path.name for path in dirty_paths}
        work = []
        for path in sorted(dirty_paths):
            data = records.get(path)
            if data is None or path in validated or match._is_video(path, data):
                continue
            if path in self.sizes or path not in self.stamps:
                continue
            if match._MatchContext.record_dimensions(data) is not None:
                continue
            context = match._MatchContext({path: data})
            if any((v := match._raw_bbox_values(b)) and max(v) > 1
                   for _, b in context.boxes(path, data)):
                work.append(path)
        self._read_photo_sizes(work, check, report, .02, .04)

        bounds_by_name = {}
        valid_keys = {}
        for path in sorted(dirty_paths):
            data = records.get(path)
            if data is None or path in validated:
                bounds_by_name[path.name] = []
                continue
            context = match._MatchContext({path: data})
            self.configure(context)
            file_bounds = []
            for i, box in context.boxes(path, data):
                if match._manual_box(box):
                    continue
                geom = context.geometry(match._BoxRef(path, i, box, data))
                if geom is not None:
                    file_bounds.append((geom.x1, geom.x2, geom.y1, geom.y2, path.name, i))
            bounds_by_name[path.name] = file_bounds
            if file_bounds:
                valid_keys[path.name] = self._feature_keys(context, path, data)

        if prepare is not None:
            prepare()
        check()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            current_state = self.conn.execute("SELECT version,complete FROM index_state WHERE id=1").fetchone()
            current_metadata = self.conn.execute("SELECT signature,width,height FROM metadata WHERE id=1").fetchone()
            if (not current_state or int(current_state[0]) != _VERSION or int(current_state[1]) != 1
                    or not current_metadata or current_metadata[0] != expected_signature):
                raise IndexConflict("Camera index changed concurrently")
            if verify is not None:
                verify()
            for name in sorted(dirty_names | removed):
                self.conn.execute("DELETE FROM bounds WHERE name=?", (name,))
                self.conn.execute("DELETE FROM dimensions WHERE name=?", (name,))
                self.conn.execute("DELETE FROM files WHERE name=?", (name,))
            for name in sorted(dirty_names):
                check()
                file_bounds = bounds_by_name.get(name, [])
                for start in range(0, len(file_bounds), 512):
                    check()
                    self.conn.executemany(
                        "INSERT INTO bounds VALUES(NULL,?,?,?,?,?,?)",
                        file_bounds[start:start + 512],
                    )
            if dirty_names:
                self._prune_features(valid_keys, dirty_names)
            for name in sorted(dirty_names | removed):
                if name not in valid_keys:
                    self.conn.execute("DELETE FROM features WHERE name=?", (name,))
            by_name = {path.name: path for path in dirty_paths}
            for name in sorted(dirty_names):
                path = by_name[name]
                size = self.sizes.get(path)
                if size and path in self.stamps:
                    self.conn.execute(
                        "INSERT INTO dimensions VALUES(?,?,?,?,?)",
                        (name, *self.stamps[path], *size),
                    )
            file_rows = []
            for path, (digest, extent_x, extent_y) in entries.items():
                stamp = self.stamps.get(path)
                if stamp and path.name in dirty_names:
                    file_rows.append((
                        path.name, int(stamp[0]), int(stamp[1]), digest,
                        float(extent_x), float(extent_y),
                    ))
            if file_rows:
                self.conn.executemany("INSERT INTO files VALUES(?,?,?,?,?,?)", file_rows)
            self.conn.execute(
                "UPDATE metadata SET signature=?,width=?,height=? WHERE id=1",
                (signature, *expected_extent),
            )
            bounds_count = self.conn.execute("SELECT count(*) FROM bounds").fetchone()[0]
            file_count = self.conn.execute("SELECT count(*) FROM files").fetchone()[0]
            self.conn.execute(
                "INSERT OR REPLACE INTO index_state VALUES(1,?,1,?,?)",
                (_VERSION, bounds_count, file_count),
            )
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        self.published_signature = signature
        self.published_extent = expected_extent

    def flush(self):
        if not self.pending:
            return
        try:
            with self.conn:
                self.conn.executemany("INSERT OR REPLACE INTO features VALUES(?,?,?,?,?)", self.pending)
        except sqlite3.Error:
            log.warning("Could not store review features", exc_info=True)
        self.pending.clear()
