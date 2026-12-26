from __future__ import annotations

from contextlib import closing, suppress
import json
import logging
import sqlite3
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from . import preview_row_cache

_PROGRESS_INTERVAL = 64
logger = logging.getLogger(__name__)

_DETECTION_INDEX_SQL = (
    "SELECT base_name, image_filename, detection_json FROM detections "
    "WHERE image_filename IN (SELECT value FROM json_each(?))"
)
_VALIDATION_INDEX_SQL = (
    "SELECT image_filename, is_validated FROM validation "
    "WHERE image_filename IN (SELECT value FROM json_each(?))"
)
_COMBINED_INDEX_SQL = (
    "SELECT 0, base_name, image_filename, detection_json, NULL FROM detections "
    "WHERE image_filename IN (SELECT value FROM json_each(?)) "
    "UNION ALL "
    "SELECT 1, NULL, image_filename, NULL, is_validated FROM validation "
    "WHERE image_filename IN (SELECT value FROM json_each(?))"
)
_SINGLE_SOURCE_SQL = (
    "SELECT d.detection_json, v.is_validated "
    "FROM (SELECT ? AS base_name, ? AS image_filename) AS wanted "
    "LEFT JOIN detections AS d "
    "ON d.base_name=wanted.base_name AND d.image_filename=wanted.image_filename "
    "LEFT JOIN validation AS v ON v.image_filename=wanted.image_filename"
)


def _raise_if_cancelled(cancelled) -> None:
    if cancelled is not None and cancelled():
        raise RuntimeError('Preview scan superseded')


def _filename_payload(filenames: Iterable[str]) -> str:
    return json.dumps(sorted(filenames), ensure_ascii=False)


def _incomplete_schema(error: sqlite3.OperationalError) -> bool:
    return str(error).lower().startswith(('no such table:', 'no such column:'))


def _index_rows(conn, payload: str, *, include_validation: bool):
    """Stream matching records, including when a legacy DB lacks one table."""
    if include_validation:
        try:
            rows = conn.execute(_COMBINED_INDEX_SQL, (payload, payload))
        except sqlite3.OperationalError as exc:
            if not _incomplete_schema(exc):
                raise
        else:
            yield from rows
            return
    with suppress(sqlite3.OperationalError):
        for base, filename, raw in conn.execute(_DETECTION_INDEX_SQL, (payload,)):
            yield 0, base, filename, raw, None
    if include_validation:
        with suppress(sqlite3.OperationalError):
            for filename, flag in conn.execute(_VALIDATION_INDEX_SQL, (payload,)):
                yield 1, None, filename, None, flag


def load_detection_index_for_filenames(
    db_paths: Iterable[Path],
    filenames: set[str],
    *,
    key_by_filename: bool = False,
    cancelled=None,
    progress=None,
) -> dict[str, dict[str, Any]]:
    """Load detection payloads only for the requested media filenames."""
    if not filenames:
        return {}

    paths = tuple(Path(path) for path in db_paths)
    started = time.perf_counter()
    payload = _filename_payload(filenames)
    detection_index: dict[str, dict[str, Any]] = {}
    total_batches = len(paths)
    completed_batches = 0
    _raise_if_cancelled(cancelled)
    if progress is not None and total_batches:
        progress(0, total_batches)
    for raw_db_path in paths:
        _raise_if_cancelled(cancelled)
        try:
            with closing(sqlite3.connect(str(raw_db_path))) as conn:
                _raise_if_cancelled(cancelled)
                rows = conn.execute(_DETECTION_INDEX_SQL, (payload,))
                for base_name, image_filename, detection_json in rows:
                    _raise_if_cancelled(cancelled)
                    key = str(image_filename if key_by_filename else base_name)
                    if key in detection_index:
                        continue
                    try:
                        data = json.loads(detection_json)
                    except (TypeError, json.JSONDecodeError):
                        continue
                    if isinstance(data, dict):
                        detection_index[key] = data
                completed_batches += 1
                if progress is not None and total_batches:
                    progress(completed_batches, total_batches)
        except (OSError, sqlite3.Error):
            continue
    logger.info(
        'Indexed detection lookup: filenames=%d dbs=%d elapsed=%.3fs',
        len(filenames),
        len(paths),
        time.perf_counter() - started,
    )
    return detection_index


def load_validation_index_for_filenames(
    db_paths: Iterable[Path],
    filenames: set[str],
    *,
    cancelled=None,
    progress=None,
) -> dict[str, bool]:
    """Load validation flags only for the requested media filenames."""
    if not filenames:
        return {}

    paths = tuple(Path(path) for path in db_paths)
    started = time.perf_counter()
    payload = _filename_payload(filenames)
    validation_index: dict[str, bool] = {}
    total_batches = len(paths)
    completed_batches = 0
    _raise_if_cancelled(cancelled)
    if progress is not None and total_batches:
        progress(0, total_batches)
    for raw_db_path in paths:
        _raise_if_cancelled(cancelled)
        try:
            with closing(sqlite3.connect(str(raw_db_path))) as conn:
                _raise_if_cancelled(cancelled)
                rows = conn.execute(_VALIDATION_INDEX_SQL, (payload,))
                for image_filename, is_validated in rows:
                    _raise_if_cancelled(cancelled)
                    validation_index.setdefault(
                        str(image_filename),
                        bool(is_validated),
                    )
                completed_batches += 1
                if progress is not None and total_batches:
                    progress(completed_batches, total_batches)
        except (OSError, sqlite3.Error):
            continue
    logger.info(
        'Indexed validation lookup: filenames=%d dbs=%d elapsed=%.3fs',
        len(filenames),
        len(paths),
        time.perf_counter() - started,
    )
    return validation_index


def load_preview_indexes(
    db_paths: Iterable[Path],
    filenames: set[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, bool]]:
    """Load only rows needed by the current preview file list."""
    return _load_targeted_indexes(db_paths, filenames, key_by_filename=False, include_validation=True)


def _load_targeted_indexes(db_paths, filenames, *, key_by_filename, include_validation,
                           cancelled=None, on_read=None):
    paths = tuple(Path(path) for path in db_paths)
    if not filenames or not paths:
        return {}, {}
    payload = _filename_payload(filenames)
    detections: dict[str, dict[str, Any]] = {}
    validations: dict[str, bool] = {}
    for raw_db_path in paths:
        _raise_if_cancelled(cancelled)
        try:
            with closing(sqlite3.connect(str(raw_db_path))) as conn:
                rows = _index_rows(conn, payload, include_validation=include_validation)
                for kind, base_name, image_filename, detection_json, flag in rows:
                    _raise_if_cancelled(cancelled)
                    if kind == 0:
                        key = str(image_filename if key_by_filename else base_name)
                        if key in detections:
                            continue
                        try:
                            data = json.loads(detection_json)
                        except (TypeError, json.JSONDecodeError):
                            continue
                        if isinstance(data, dict):
                            detections[key] = data
                            if on_read and len(detections) % _PROGRESS_INTERVAL == 0:
                                on_read(len(detections))
                    elif kind == 1:
                        validations.setdefault(str(image_filename), bool(flag))
        except (OSError, sqlite3.Error):
            continue
    return detections, validations


def load_media_indexes(
    files: Iterable[Path],
    candidate_dbs: Callable[..., Iterable[Path]],
    *,
    include_validation: bool = True,
    cancelled=None,
    progress=None,
    reuse_detections: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, bool]]:
    """Index each camera directory separately and return full-path keys.

    Legacy databases identify records by filename, so a parent or sibling
    database cannot establish ownership of a nested photo with the same name.
    Keep the legacy on-disk schema while retaining directory identity in memory.
    """
    grouped: dict[Path, list[Path]] = {}
    total_files = 0
    _raise_if_cancelled(cancelled)
    for path in files:
        _raise_if_cancelled(cancelled)
        grouped.setdefault(path.parent, []).append(path)
        total_files += 1
    detections: dict[str, dict[str, Any]] = {}
    validations: dict[str, bool] = {}
    completed_files = 0
    last_reported = 0
    if progress is not None:
        progress(0, total_files)
    for parent, paths in grouped.items():
        _raise_if_cancelled(cancelled)
        databases = tuple(candidate_dbs([parent], recursive=False))
        _raise_if_cancelled(cancelled)
        filenames = {path.name for path in paths}
        parent_total = len(paths)

        def report_read(count):
            nonlocal last_reported
            # Report while decoding the directory, before its validation rows
            # and full-path mapping have finished. Reserve completion for them.
            done = completed_files + count
            if progress is not None and count < parent_total and done > last_reported:
                last_reported = done
                progress(done, total_files)
                _raise_if_cancelled(cancelled)

        result = None
        if (reuse_detections and preview_row_cache.enabled() and include_validation and len(databases) == 1
                and len(filenames) >= _PROGRESS_INTERVAL):
            # Retain the original merge order for legacy multi-DB cameras.
            # An unavailable reader or incomplete schema uses the normal path.
            try:
                result = preview_row_cache.read(
                    Path(databases[0]), filenames, _filename_payload(filenames),
                    detection_sql=_DETECTION_INDEX_SQL, validation_sql=_VALIDATION_INDEX_SQL,
                    check=lambda: _raise_if_cancelled(cancelled),
                    report=lambda n: report_read(n) if n % _PROGRESS_INTERVAL == 0 else None,
                )
            except (OSError, sqlite3.Error):
                logger.debug("Unable to reuse preview records", exc_info=True)
        if result is None:
            result = _load_targeted_indexes(
                databases, filenames, key_by_filename=True, include_validation=include_validation,
                cancelled=cancelled, on_read=report_read if progress is not None else None,
            )
        local_detections, local_validations = result
        for index, path in enumerate(paths):
            if progress is not None and index and index % _PROGRESS_INTERVAL == 0:
                report_read(index)
            _raise_if_cancelled(cancelled)
            if path.name in local_detections:
                detections[str(path)] = local_detections[path.name]
            if path.name in local_validations:
                validations[str(path)] = local_validations[path.name]
        _raise_if_cancelled(cancelled)
        completed_files += parent_total
        if progress is not None and completed_files != last_reported:
            last_reported = completed_files
            progress(completed_files, total_files)
    return detections, validations


_PREVIEW_STRIPPED_DATA_KEYS = frozenset({
    "检测框",
    "tracks",
    "detect_results",
    "objects",
    "names_map",
    "video_reference",
})


def _compact_preview_detection_data(item: Any) -> Any:
    """Drop raw box/track payloads duplicated in detection_boxes for bulk preview."""
    data = getattr(item, "detection_data", None)
    if not isinstance(data, dict) or not data:
        return item
    has_boxes = bool(getattr(item, "detection_boxes", None))
    compact = None
    for key, value in data.items():
        drop = key in _PREVIEW_STRIPPED_DATA_KEYS or (
            key in ("all_confidences", "all_classes") and (has_boxes or not value)
        )
        if drop:
            if compact is None:
                compact = {}
                for prev_key, prev_value in data.items():
                    if prev_key == key:
                        break
                    compact[prev_key] = prev_value
        elif compact is not None:
            compact[key] = value
    if compact is None:
        return item
    return item.model_copy(update={"detection_data": compact})


def make_preview_media_items(services_module: Any):
    """Build a drop-in replacement for services.preview_media_items."""

    def preview_media_items(
        input_dir: str,
        output_dir: str | None = None,
        *,
        include_cached: bool = True,
        cancelled=None,
        defer_false_positives: bool = False,
        compact_detection_data: bool = False,
        progress=None,
    ):
        input_path = Path(input_dir).expanduser().resolve()
        if not input_path.exists():
            raise ValueError(f'输入路径不存在: {input_path}')

        _raise_if_cancelled(cancelled)
        if progress is not None:
            progress('listing', 0, 0)
        resolve_kwargs = {"cancelled": cancelled} if cancelled is not None else {}
        files: list[Path] = []
        listing_done = 0
        try:
            for path in services_module._resolve_supported_inputs(
                input_path, **resolve_kwargs
            ):
                _raise_if_cancelled(cancelled)
                files.append(path)
                listing_done += 1
                if progress is not None:
                    progress('listing', listing_done, 0)
        except RuntimeError as exc:
            if str(exc) == 'Preview scan superseded':
                raise
            if cancelled is not None and cancelled():
                raise RuntimeError('Preview scan superseded') from None
            raise
        _raise_if_cancelled(cancelled)
        if not files:
            return []

        detection_index: dict[str, dict[str, Any]] = {}
        validation_index: dict[str, bool] = {}
        review_history = None
        if include_cached:
            index_progress = None
            if progress is not None:
                def index_progress(done: int, total: int) -> None:
                    progress('indexing', done, total)

            index_kwargs = {"reuse_detections": True}
            if cancelled is not None:
                index_kwargs['cancelled'] = cancelled
            if index_progress is not None:
                index_kwargs['progress'] = index_progress
            detection_index, validation_index = load_media_indexes(
                files,
                services_module._candidate_detection_dbs_for_roots,
                **index_kwargs,
            )
            _raise_if_cancelled(cancelled)
            if detection_index:
                from .annotation_review import review_snapshot

                review_history = review_snapshot()
            if detection_index and not defer_false_positives:
                from .false_positive import annotate_records
                projected = annotate_records(
                    {path: detection_index[str(path)] for path in files if str(path) in detection_index},
                    {path for path in files if validation_index.get(str(path)) is True},
                    review_history=review_history,
                    **({"cancelled": cancelled} if cancelled is not None else {}),
                )
                detection_index = {str(path): data for path, data in projected.items()}
                _raise_if_cancelled(cancelled)

        strip_markers = None
        if defer_false_positives and detection_index:
            from .false_positive import strip_false_positive_markers as strip_markers

        items = []
        total_files = len(files)
        if progress is not None:
            progress('preparing', 0, total_files)
        for index, path in enumerate(files, start=1):
            _raise_if_cancelled(cancelled)
            item = services_module._build_fast_metadata_item(path)
            if include_cached:
                item = services_module._apply_validation_state(item, str(path), validation_index)
                data = detection_index.pop(str(path), None)
                if data:
                    if strip_markers is not None:
                        data = strip_markers(data)
                    item = services_module._apply_detection_data(item, data, review_history=review_history)
            if compact_detection_data:
                item = _compact_preview_detection_data(item)
            _raise_if_cancelled(cancelled)
            items.append(item)
            if progress is not None:
                progress('preparing', index, total_files)
        detection_index.clear()
        validation_index.clear()
        _raise_if_cancelled(cancelled)
        return items

    setattr(preview_media_items, '_neri_filtered_preview_sql', True)
    setattr(preview_media_items, '_neri_compact_preview_supported', True)
    return preview_media_items


def load_source_media_state(
    path: Path,
    db_paths: Iterable[Path],
    *,
    include_validation: bool = True,
) -> tuple[dict[str, Any], bool | None]:
    """Get the first matching detection and validation from source-local databases."""
    from system.dinov3.detection_categories import normalize_detector_categories

    detection = None
    validated = None
    for db_path in db_paths:
        detection_json = None
        local_validation = None
        try:
            with closing(sqlite3.connect(str(db_path))) as conn:
                if detection is None:
                    try:
                        row = conn.execute(
                            _SINGLE_SOURCE_SQL,
                            (path.stem, path.name),
                        ).fetchone()
                    except sqlite3.OperationalError as exc:
                        if not _incomplete_schema(exc):
                            raise
                        with suppress(sqlite3.OperationalError):
                            row = conn.execute(
                                'SELECT detection_json FROM detections '
                                'WHERE base_name=? AND image_filename=?',
                                (path.stem, path.name),
                            ).fetchone()
                            detection_json = row[0] if row is not None else None
                        with suppress(sqlite3.OperationalError):
                            validation_row = conn.execute(
                                'SELECT is_validated FROM validation WHERE image_filename=?',
                                (path.name,),
                            ).fetchone()
                            if validation_row is not None:
                                local_validation = bool(validation_row[0])
                    else:
                        if row is not None:
                            detection_json, flag = row
                            if flag is not None:
                                local_validation = bool(flag)
                elif include_validation and validated is None:
                    with suppress(sqlite3.OperationalError):
                        validation_row = conn.execute(
                            'SELECT is_validated FROM validation WHERE image_filename=?',
                            (path.name,),
                        ).fetchone()
                        if validation_row is not None:
                            local_validation = bool(validation_row[0])
        except (OSError, sqlite3.Error):
            continue
        if local_validation is not None and validated is None:
            validated = local_validation
        if detection_json is not None:
            try:
                data = json.loads(detection_json)
            except (TypeError, ValueError):
                continue
            if isinstance(data, dict):
                # Category normalization depends on the flag from this detection's DB.
                detection = normalize_detector_categories(
                    data, human_confirmed=local_validation is True,
                )
        if detection is not None and (validated is not None or not include_validation):
            break
    return detection if detection is not None else {}, validated


def _build_single_media_item(services_module: Any, path: Path):
    item = services_module._build_metadata_item(path)
    db_paths = services_module._candidate_detection_dbs_for_roots(
        [path.parent], recursive=False,
    )
    detection, validated = load_source_media_state(path, db_paths)
    validation_index = {path.name: validated} if validated is not None else {}
    item = services_module._apply_validation_state(item, path.name, validation_index)
    return services_module._apply_detection_data(item, detection) if detection else item


def make_preview_media_item(services_module: Any):
    """Build a single-item preview loader with targeted validation SQL."""

    def preview_media_item(
        file_path: str,
        input_dir: str | None = None,
        output_dir: str | None = None,
    ):
        path = Path(file_path).expanduser().resolve()
        if not path.exists() or not path.is_file():
            raise ValueError(f'文件不存在: {path}')
        supported = tuple(
            getattr(services_module, 'SUPPORTED_IMAGE_EXTENSIONS', ())
        ) + tuple(getattr(services_module, 'SUPPORTED_VIDEO_EXTENSIONS', ()))
        if supported and path.suffix.lower() not in supported:
            raise ValueError(f'不支持的媒体文件: {path}')

        return _build_single_media_item(services_module, path)

    setattr(preview_media_item, '_neri_filtered_single_preview_sql', True)
    return preview_media_item


def make_reload_validation_item(services_module: Any):
    """Build a validation reload helper that avoids a full validation scan."""

    def reload_validation_item(path: Path, input_path: Path):
        return _build_single_media_item(services_module, path)

    setattr(
        reload_validation_item,
        '_neri_filtered_validation_reload_sql',
        True,
    )
    return reload_validation_item
