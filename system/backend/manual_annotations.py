"""Helpers for detecting and skipping files with existing manual annotations."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
from threading import Lock
from typing import Any
from weakref import WeakValueDictionary

_MAX_CACHED_DBS = 256
_CACHE_LOCK = Lock()
_DB_LOCKS: WeakValueDictionary[str, Lock] = WeakValueDictionary()
_DB_CACHE: OrderedDict[
    tuple, tuple[frozenset[str], frozenset[str]]
] = OrderedDict()


def is_whole_file_manual_record(
    data: Mapping[str, Any] | None,
    is_validated: bool | None = None,
) -> bool:
    """Return True when a file is validated or carries a whole-image manual label."""
    if bool(is_validated):
        return True
    if not isinstance(data, Mapping):
        return False
    if str(data.get("最低置信度") or "").strip() == "人工校验":
        return True
    return isinstance(data.get("image_annotation"), Mapping)


def is_manually_annotated_record(
    data: Mapping[str, Any] | None,
    is_validated: bool | None = None,
) -> bool:
    """Return True when a file has whole-file validation or any box-level manual label."""
    if is_whole_file_manual_record(data, is_validated):
        return True
    if not isinstance(data, Mapping):
        return False
    boxes = data.get("检测框")
    if not isinstance(boxes, list):
        return False
    for box in boxes:
        if not isinstance(box, Mapping):
            continue
        # "Keep" protects a detection without confirming the predicted species.
        if box.get("false_positive_protected") is True or box.get("label_source") == "image_annotation":
            return True
        feedback = str(box.get("feedback_status") or "").strip().casefold()
        if feedback not in {"", "unverified"}:
            return True
    return False


class ManualAnnotationConflict(RuntimeError):
    """Another editor annotated an item after the job's input scan."""


def guard_detection_writes(conn: sqlite3.Connection, rows) -> None:
    """Check one batch inside the camera write transaction, including legacy stem keys."""
    if not rows:
        return
    keys = json.dumps([(base, name) for base, name, _ in rows], ensure_ascii=False)
    # A validation flag can exist without a detection, and old databases key
    # rows by stem, so guard the row being replaced as well as the input name.
    for name, existing, raw, confirmed, existing_confirmed in conn.execute("""
        SELECT json_extract(k.value,'$[1]'), d.image_filename, d.detection_json,
               v.is_validated, old.is_validated
          FROM json_each(?) k
          LEFT JOIN detections d ON d.base_name = json_extract(k.value,'$[0]')
          LEFT JOIN validation v ON v.image_filename = json_extract(k.value,'$[1]')
          LEFT JOIN validation old ON old.image_filename = d.image_filename
    """, (keys,)):
        if existing is None:
            data = {}
        else:
            try:
                data = json.loads(raw)
                if not isinstance(data, dict):
                    raise ValueError("invalid detection")
            except (ValueError, TypeError) as exc:
                raise ManualAnnotationConflict(f"无法读取 {existing} 的标注，已取消本批写入。") from exc
        if is_manually_annotated_record(data, confirmed or existing_confirmed):
            target = name if confirmed else existing
            raise ManualAnnotationConflict(f"{target} 已有人工标注，本批未写入。请刷新标注后重新开始任务。")


def _db_stamp(db_path: Path) -> tuple:
    info = db_path.stat()
    try:
        wal = db_path.with_name(db_path.name + "-wal").stat()
    except FileNotFoundError:
        wal = None
    # Reading a WAL database can create an empty WAL and SHM. Neither changes
    # its contents. A replacement of the main file must invalidate the cache.
    return (
        os.path.normcase(str(db_path)), info.st_dev, info.st_ino,
        info.st_size, info.st_mtime_ns,
        (wal.st_ino, wal.st_size, wal.st_mtime_ns) if wal and wal.st_size else None,
    )


def _lock_for_db(db_key: str) -> Lock:
    with _CACHE_LOCK:
        return _DB_LOCKS.setdefault(db_key, Lock())


def _manual_rows(db_path: Path, *, names=None, cancelled=None):
    """Read both tables in one snapshot. Only absent legacy tables are optional."""
    from .job_manager import _raise_if_cancelled

    where = ""
    params = ()
    if names is not None:
        where = " WHERE image_filename IN (SELECT value FROM json_each(?))"
        params = (json.dumps(sorted(names), ensure_ascii=False),)
    try:
        with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True, timeout=5.0)) as conn:
            conn.execute("BEGIN")
            tables = {row[0].lower() for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table','view')"
            )}
            if not tables.intersection({"detections", "validation"}):
                if db_path.name.casefold() == "detections.db":
                    raise ValueError(f"检测库没有可读的标注表：{db_path}")
                return  # A different SQLite application can share the folder.
            flags = {}
            if "validation" in tables:
                flags = {
                    filename: bool(flag)
                    for filename, flag in conn.execute(
                        "SELECT image_filename, is_validated FROM validation" + where, params,
                    )
                }
            if "detections" in tables:
                for filename, raw in conn.execute(
                    "SELECT image_filename, detection_json FROM detections" + where, params,
                ):
                    _raise_if_cancelled(cancelled)
                    validated = flags.pop(filename, None)
                    # Never silently treat an unreadable row as safe to overwrite.
                    try:
                        data = json.loads(raw)
                    except (ValueError, TypeError) as exc:
                        raise ValueError(f"无法解析人工标注：{db_path} / {filename}") from exc
                    if not isinstance(data, dict):
                        raise ValueError(f"检测记录格式无效：{db_path} / {filename}")
                    if is_manually_annotated_record(data, validated):
                        yield filename, data, validated
            for filename, validated in flags.items():
                if validated:
                    yield filename, {}, True
    except sqlite3.Error as exc:
        raise OSError(f"无法完整检查标注数据库 {db_path}：{exc}") from exc


def _scan_camera_db(db_path: Path) -> tuple[frozenset[str], frozenset[str]]:
    db_key = os.path.normcase(str(db_path))
    with _lock_for_db(db_key):
        for _ in range(2):
            stamp = _db_stamp(db_path)
            with _CACHE_LOCK:
                cached = _DB_CACHE.get(stamp)
                if cached is not None:
                    _DB_CACHE.move_to_end(stamp)
                    return cached
            whole, partial = set(), set()
            for name, data, flag in _manual_rows(db_path):
                (whole if is_whole_file_manual_record(data, flag) else partial).add(name)
            if _db_stamp(db_path) != stamp:
                continue  # Do not assign a stale snapshot to the new file version.
            result = frozenset(whole), frozenset(partial - whole)
            with _CACHE_LOCK:
                _DB_CACHE[stamp] = result
                _DB_CACHE.move_to_end(stamp)
                while len(_DB_CACHE) > _MAX_CACHED_DBS:
                    _DB_CACHE.popitem(last=False)
            return result
        raise OSError(f"标注数据库正在更新，请稍后重试：{db_path}")


def _camera_databases(folder: Path) -> list[Path]:
    from .job_manager import _candidate_detection_dbs_for_roots

    return _candidate_detection_dbs_for_roots([folder], recursive=False, strict=True)


def manual_records(files, *, cancelled=None):
    """Use the same sources as preflight, preferring confirmed records over automatic rows."""
    from .job_manager import _raise_if_cancelled

    grouped = {}
    for path in files:
        grouped.setdefault(path.parent, set()).add(path.name)
    result = {}
    for folder, names in grouped.items():
        _raise_if_cancelled(cancelled)
        chosen = {}
        for db_path in _camera_databases(folder):
            for filename, data, flag in _manual_rows(db_path, names=names, cancelled=cancelled):
                # Same-name camera files in different directories never share a label.
                # Prefer labelled data, then a whole-file confirmation. Ties retain
                # the canonical DB's precedence. Preserve independent legacy flags.
                old_data, old_flag = chosen.get(filename, ({}, None))
                rank = (bool(data), is_whole_file_manual_record(data, flag), bool(flag))
                previous = (bool(old_data), is_whole_file_manual_record(old_data, old_flag), bool(old_flag))
                chosen[filename] = (data if rank > previous else old_data,
                                    True if flag or old_flag else flag if flag is not None else old_flag)
        result.update({folder / name: item for name, item in chosen.items()})
    return result


def _collect_media_by_dir(
    input_dir: str | None,
    input_paths: Sequence[str],
) -> dict[Path, set[str]]:
    raw_inputs: list[str] = []
    if input_dir and input_dir.strip():
        raw_inputs.append(input_dir.strip())
    for item in input_paths:
        if item and item.strip():
            raw_inputs.append(item.strip())
    if not raw_inputs:
        raise ValueError("input_dir 或 input_paths 至少需要提供一个。")

    from .job_manager import _resolve_supported_inputs

    media_by_dir: dict[Path, set[str]] = {}
    for raw in raw_inputs:
        resolved = Path(raw).expanduser().resolve()
        for path in _resolve_supported_inputs(resolved):
            media_by_dir.setdefault(path.parent, set()).add(path.name)
    return media_by_dir


def inspect_manual_annotations(
    input_dir: str | None = None,
    input_paths: Sequence[str] = (),
) -> dict[str, Any]:
    """Scan camera-local detection databases read-only for existing manual annotations."""
    media_by_dir = _collect_media_by_dir(input_dir, input_paths)
    total_media_files = sum(len(names) for names in media_by_dir.values())
    validated_count = 0
    partial_box_manual_count = 0
    camera_count = 0

    for folder, existing_names in sorted(media_by_dir.items(), key=lambda pair: str(pair[0])):
        if not existing_names:
            continue
        databases = _camera_databases(folder)
        if not databases:
            continue
        whole, partial = set(), set()
        for database in databases:
            known, boxes = _scan_camera_db(database)
            whole.update(known & existing_names)
            partial.update(boxes & existing_names)
        camera_count += 1
        validated_count += len(whole)
        partial_box_manual_count += len(partial - whole)

    manual_annotated_count = validated_count + partial_box_manual_count
    return {
        "has_manual_annotations": manual_annotated_count > 0,
        "manual_annotated_count": manual_annotated_count,
        "validated_count": validated_count,
        "partial_box_manual_count": partial_box_manual_count,
        "total_media_files": total_media_files,
        "camera_count": camera_count,
    }
