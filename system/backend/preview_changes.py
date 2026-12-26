"""Refresh edited files and the fixed-false-positive projection of their cameras."""
from __future__ import annotations

from collections import defaultdict, OrderedDict
from copy import deepcopy
import json
import logging
from pathlib import Path
import sqlite3
from threading import Lock, Timer
import time

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from . import false_positive_index as storage
from .false_positive import annotate_records
from .models import DetectionItem
from .preview_fast import _compact_preview_detection_data, load_media_indexes

log = logging.getLogger(__name__)
router = APIRouter()

# Key by the exact JSON + validation digest used by the file index, never
# by filename or second-resolution updated_at. Cache only decoded source
# rows, not decisions, and keep large video payloads out of the cache.
_cache_lock = Lock()
_decoded = OrderedDict()
_decoded_chars = 0
_MAX_CHARS = 16 * 1024 * 1024
_DECODED_IDLE_SECONDS = 300.0
_decoded_last_touch = 0.0
_decoded_timer: Timer | None = None


def _prune_decoded() -> None:
    global _decoded_chars, _decoded_timer
    with _cache_lock:
        _decoded_timer = None
        if not _decoded:
            return
        remaining = _DECODED_IDLE_SECONDS - (time.monotonic() - _decoded_last_touch)
        if remaining > 0:
            timer = Timer(remaining, _prune_decoded)
            timer.daemon = True
            _decoded_timer = timer
            timer.start()
            return
        _decoded.clear()
        _decoded_chars = 0


def _schedule_decoded_locked() -> None:
    global _decoded_last_touch, _decoded_timer
    _decoded_last_touch = time.monotonic()
    if _decoded_timer is None and _decoded:
        timer = Timer(_DECODED_IDLE_SECONDS, _prune_decoded)
        timer.daemon = True
        _decoded_timer = timer
        timer.start()


def _decode(raw, digest):
    global _decoded_chars
    if len(raw) > 512 * 1024:
        return json.loads(raw)
    with _cache_lock:
        cached = _decoded.get(digest)
        if cached is not None:
            _decoded.move_to_end(digest)
            _schedule_decoded_locked()
            return cached[1]
    record = json.loads(raw)
    with _cache_lock:
        if digest not in _decoded:
            _decoded[digest] = (len(raw), record)
            _decoded_chars += len(raw)
            while _decoded_chars > _MAX_CHARS or len(_decoded) > 10000:
                _decoded_chars -= _decoded.popitem(last=False)[1][0]
        _schedule_decoded_locked()
    return record


class PreviewChangesRequest(BaseModel):
    input_path: str = Field(min_length=1)
    paths: list[str] = Field(min_length=1)
    marked_paths: list[str] = Field(default_factory=list)
    defer_false_positives: bool = False


class PreviewChangesResponse(BaseModel):
    items: list[DetectionItem]


def _local_paths(root, names):
    for name in names:
        path = Path(name).expanduser()
        if not path.is_absolute() or path.is_symlink():
            raise ValueError("局部刷新需要原文件的完整路径")
        resolved = path.resolve()
        if not resolved.is_relative_to(root) or resolved == root:
            raise ValueError("文件不在当前输入目录内")
        yield resolved


def _camera_changes(directory, changes, previously_marked):
    from . import job_manager
    from .false_positive_review import refresh_camera_index

    stamps = storage.media_stamps(directory, lambda: None)
    if not changes.issubset(stamps):
        raise ValueError("已修改的媒体文件发生变化，请手动刷新目录")
    dbs = job_manager._candidate_detection_dbs_for_roots([directory], recursive=False)
    if not dbs or any(db.parent != directory for db in dbs):
        raise ValueError("找不到本机位标注库，请手动刷新目录")

    def generation():
        return tuple(storage.database_stamp(db) for db in dbs)

    initial = generation()

    def check_current():
        if generation() != initial:
            raise RuntimeError("标注已更新，正在重新读取机位")

    from system.detection_db import get_db_path
    rows = None
    if len(dbs) == 1 and dbs[0] == Path(get_db_path(str(directory))):
        try:
            rows = storage.read_db_rows(dbs[0])
        except sqlite3.OperationalError as exc:
            if "no such table: validation" not in str(exc):
                raise
    if rows is not None:
        check_current()
        records, flags = {}, {}
        for path in stamps:
            row = rows.get(path.name)
            if row is None:
                continue
            raw, flag, digest = row
            record = _decode(raw, digest)
            if isinstance(record, dict):
                records[path] = record
            if flag is not None:
                flags[str(path)] = bool(flag)
    else:
        # Preserve the preview reader's precedence for legacy multi-DB folders.
        data, flags = load_media_indexes(stamps, job_manager._candidate_detection_dbs_for_roots)
        records = {path: data[str(path)] for path in stamps if str(path) in data}
    if not changes.issubset(records):
        raise ValueError("未能读取已保存的标注，请手动刷新目录")
    validated = {p for p in records if flags.get(str(p))}
    check_current()
    projected = None
    if rows is not None:
        try:
            with storage.camera_index(directory) as index:
                if index is not None:
                    signature = refresh_camera_index(
                        directory, changes, rows=rows, stamps=stamps,
                        db_stamp=initial[0], index_cache=index,
                    )
                    check_current()
                    if signature and index.load(signature):
                        projected = annotate_records(records, validated, index_cache=index,
                                                     check_current=check_current)
        except (OSError, sqlite3.Error):
            log.warning("Reading review cache failed for %s", directory, exc_info=True)
    if projected is None:
        projected = annotate_records(records, validated, check_current=check_current)
    check_current()

    # Include old matches as well as new ones: restoring a single animal may
    # revoke a rule and must clear exclusions from untouched burst groups.
    send = changes | previously_marked.intersection(stamps)
    send.update(path for path, record in projected.items()
                if any(isinstance(box, dict) and box.get("false_positive")
                       for box in record.get("检测框") or []))
    for path in sorted(send):
        item = job_manager._build_fast_metadata_item(path)
        item = job_manager._apply_validation_state(item, str(path), flags)
        record = projected.get(path)
        if record:
            item = job_manager._apply_detection_data(item, deepcopy(record))
        yield _compact_preview_detection_data(item)


def _saved_items(paths):
    """Echo the actual edits immediately, without matching an entire camera."""
    from . import job_manager
    from .false_positive import strip_false_positive_markers

    data, flags = load_media_indexes(paths, job_manager._candidate_detection_dbs_for_roots)
    for path in paths:
        if not path.is_file() or str(path) not in data:
            raise ValueError("未能读取已保存的标注，请手动刷新目录")
        item = job_manager._build_fast_metadata_item(path)
        item = job_manager._apply_validation_state(item, str(path), flags)
        item = job_manager._apply_detection_data(item, strip_false_positive_markers(data[str(path)]))
        yield _compact_preview_detection_data(item)


def preview_changes(input_path: str, paths: list[str], marked_paths: list[str], *,
                    defer_false_positives=False) -> list[DetectionItem]:
    root = Path(input_path).expanduser().resolve()
    if not root.is_dir() or not paths:
        raise ValueError("请输入有效的目录和已修改文件")
    by_camera = defaultdict(set)
    for path in _local_paths(root, paths):
        by_camera[path.parent].add(path)
    if defer_false_positives:
        return list(_saved_items([p for group in by_camera.values() for p in sorted(group)]))
    marked = defaultdict(set)
    for path in _local_paths(root, marked_paths):
        if path.parent in by_camera:
            marked[path.parent].add(path)
    result = []
    for directory, changed in by_camera.items():
        for attempt in range(2):
            try:
                updated = list(_camera_changes(directory, changed, marked[directory]))
                break
            except RuntimeError:
                if attempt:
                    raise
        result.extend(updated)
    return result


@router.post("/api/preview/changes", response_model=PreviewChangesResponse)
def refresh_preview_changes(request: PreviewChangesRequest):
    try:
        return {"items": preview_changes(request.input_path, request.paths, request.marked_paths,
                                         defer_false_positives=request.defer_false_positives)}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except (RuntimeError, OSError, sqlite3.Error) as exc:
        raise HTTPException(409, f"局部刷新未完成：{exc}") from exc
