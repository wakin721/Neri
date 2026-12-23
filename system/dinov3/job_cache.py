"""Transactional, job-scoped photo features for resumable sequence inference."""
from __future__ import annotations

from contextlib import closing
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import sqlite3

import numpy as np

from .processor import (
    DinoV3CropCollector, DinoV3CropRecord, _expected_detection_box_indices,
    _has_completed_empty_detection, _photo_file_version,
)

logger = logging.getLogger(__name__)


def _path_key(path):
    return os.path.normcase(os.path.abspath(str(path)))


def file_stamp(path):
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns]


class DinoV3JobCache:
    VERSION = 3

    @staticmethod
    def path_for(state_path: Path, job_id: str) -> Path:
        name = hashlib.sha256(job_id.encode("utf-8")).hexdigest()
        return state_path.parent / "dinov3_features" / f"{name}.sqlite3"

    def __init__(self, state_path: Path, job_id: str, signature: dict):
        self.path = self.path_for(state_path, job_id)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._wal_ready = False
        signature = json.dumps(
            {"version": self.VERSION, **signature}, sort_keys=True, ensure_ascii=False,
        )
        with closing(self._connect()) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS metadata(signature TEXT NOT NULL)")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS photos("
                "path TEXT PRIMARY KEY, stamp TEXT NOT NULL, result TEXT NOT NULL, "
                "crops TEXT NOT NULL, features BLOB NOT NULL, "
                "content_digest TEXT, source_identity TEXT)"
            )
            columns = {row[1] for row in conn.execute("PRAGMA table_info(photos)")}
            if "content_digest" not in columns:
                conn.execute("ALTER TABLE photos ADD COLUMN content_digest TEXT")
            if "source_identity" not in columns:
                conn.execute("ALTER TABLE photos ADD COLUMN source_identity TEXT")
            previous = conn.execute("SELECT signature FROM metadata").fetchone()
            if previous is None or previous[0] != signature:
                conn.execute("DELETE FROM photos")
                conn.execute("DELETE FROM metadata")
                conn.execute("INSERT INTO metadata VALUES(?)", (signature,))

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        try:
            if not self._wal_ready:
                conn.execute("PRAGMA journal_mode=WAL")
                self._wal_ready = True
            conn.execute("PRAGMA synchronous=NORMAL")
            return conn
        except Exception:
            conn.close()
            raise

    @staticmethod
    def _validate(item, crops):
        data = item.detection_data or {}
        expected = _expected_detection_box_indices(item)
        if item.error or data.get("detection_completed") is not True or expected is None:
            return False
        if tuple(c.box_index for c in crops) != expected:
            return False
        if not crops:
            return _has_completed_empty_detection(item)
        return all(
            _path_key(c.image_path) == _path_key(item.path)
            and len(c.bbox) == 4 and np.isfinite(c.bbox).all()
            and np.isfinite(c.detection_confidence)
            and c.raw_embedding.ndim == 1 and c.raw_embedding.size > 0
            and c.raw_embedding.dtype.kind == "f" and np.isfinite(c.raw_embedding).all()
            and c.detector_category in {None, "animal", "person", "vehicle"}
            and (
                c.sharpness is None
                or (
                    isinstance(c.sharpness, (int, float, np.number))
                    and not isinstance(c.sharpness, (bool, np.bool_))
                    and np.isfinite(c.sharpness)
                    and float(c.sharpness) >= 0.0
                )
            )
            for c in crops
        )

    def save_batch(self, items, collector, source_stamps):
        """Commit metadata, zero-box completion and full-precision features together."""
        if collector is None:
            return
        eligible = []
        for item in items:
            key = _path_key(item.path)
            stamp = source_stamps.get(str(item.path))
            try:
                if stamp is None:
                    continue
                stat = Path(item.path).stat()
                if ([stat.st_size, stat.st_mtime_ns] != stamp
                        or not collector.photo_source_matches(item.path, stat)):
                    continue
                crops = collector.get_crops_for_path(item.path)
                if not self._validate(item, crops):
                    continue
                eligible.append((item, key, stamp, stat, crops))
            except (OSError, ValueError, TypeError):
                logger.warning("Cannot checkpoint DINOv3 photo %s", item.path, exc_info=True)
        digest_paths = dict.fromkeys(item.path for item, _, _, _, crops in eligible if crops)
        if digest_paths:
            collector.prepare_photo_digests(digest_paths)
        rows = []
        for item, key, stamp, stat, crops in eligible:
            try:
                digest = collector.image_digest(item.path, stamp) if crops else None
                if crops and digest is None and collector.has_photo_identity(item.path):
                    continue
                features = (np.stack([c.raw_embedding for c in crops]) if crops
                            else np.empty((0, 0), dtype=np.float32))
                buffer = io.BytesIO()
                np.save(buffer, features, allow_pickle=False)
                metadata = [dict(box_index=c.box_index, bbox=list(c.bbox),
                                 image_size=c.image_size,
                                 detection_confidence=c.detection_confidence,
                                 detector_category=c.detector_category,
                                 partzoom_data=c.partzoom_data,
                                 sharpness=(
                                     float(c.sharpness)
                                     if c.sharpness is not None
                                     else None
                                 )) for c in crops]
                rows.append((key, json.dumps(stamp), item.model_dump_json(),
                             json.dumps(metadata), buffer.getvalue(), digest,
                             json.dumps(_photo_file_version(stat))))
            except (OSError, ValueError, TypeError):
                logger.warning("Cannot checkpoint DINOv3 photo %s", item.path, exc_info=True)
        with closing(self._connect()) as conn, conn:
            conn.executemany(
                "INSERT OR REPLACE INTO photos("
                "path,stamp,result,crops,features,content_digest,source_identity"
                ") VALUES(?,?,?,?,?,?,?)",
                rows,
            )

    def restore(self, files, collector: DinoV3CropCollector, *, progress_fn=None):
        from system.backend.models import DetectionItem

        restored = []
        invalid = []
        keys = [_path_key(path) for path in files]
        rows_by_key = {}
        with closing(self._connect()) as conn:
            for begin in range(0, len(keys), 500):
                chunk = keys[begin:begin + 500]
                placeholders = ",".join("?" for _ in chunk)
                for row in conn.execute(
                    "SELECT path,stamp,result,crops,features,content_digest,source_identity "
                    f"FROM photos WHERE path IN ({placeholders})",
                    chunk,
                ).fetchall():
                    rows_by_key[row[0]] = row[1:]
            for index, (path, key) in enumerate(zip(files, keys)):
                if progress_fn is not None:
                    progress_fn(index, len(files))
                row = rows_by_key.get(key)
                if row is None:
                    continue
                try:
                    stamp = json.loads(row[0])
                    # Legacy rows cannot distinguish a same-size replacement
                    # with a preserved mtime. Rebuild them on first use.
                    stored_identity = json.loads(row[5]) if row[5] else None
                    stat = Path(path).stat()
                    current_identity = list(_photo_file_version(stat))
                    if (stamp != [stat.st_size, stat.st_mtime_ns]
                            or not isinstance(stored_identity, list)
                            or len(stored_identity) != len(current_identity)
                            or any(type(value) is not int for value in stored_identity)
                            or stored_identity != current_identity):
                        raise ValueError("Source photo changed")
                    item = DetectionItem.model_validate_json(row[1])
                    metadata = json.loads(row[2])
                    features = np.load(io.BytesIO(row[3]), allow_pickle=False)
                    if features.ndim != 2 or len(features) != len(metadata):
                        raise ValueError("Incomplete cached features")
                    crops = [DinoV3CropRecord(
                        image_path=str(path), box_index=m["box_index"], bbox=tuple(m["bbox"]),
                        detection_confidence=m["detection_confidence"], raw_embedding=f.copy(),
                        detector_category=m.get("detector_category"), partzoom_data=m.get("partzoom_data"),
                        sharpness=m.get("sharpness"),
                        image_size=tuple(m["image_size"]) if m.get("image_size") else None,
                    ) for m, f in zip(metadata, features)]
                    if _path_key(item.path) != key or not self._validate(item, crops):
                        raise ValueError("Incomplete cached detection")
                except (OSError, ValueError, TypeError, KeyError, EOFError):
                    invalid.append((key,))
                    logger.warning("Ignoring invalid DINOv3 photo checkpoint: %s", path)
                    continue
                collector.record_crops(crops)
                if row[4]:
                    collector.record_image_digest(path, row[4], stamp, source_stat=stat)
                restored.append(item)
            with conn:
                conn.executemany("DELETE FROM photos WHERE path=?", invalid)
        if progress_fn is not None:
            progress_fn(len(files), len(files))
        return restored

    @classmethod
    def remove(cls, state_path: Path, job_id: str):
        cls.path_for(state_path, job_id).unlink(missing_ok=True)
