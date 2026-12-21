from __future__ import annotations

from contextlib import closing
import json
import logging
import sqlite3
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

_SQLITE_IN_CHUNK = 400
logger = logging.getLogger(__name__)


def _raise_if_cancelled(cancelled) -> None:
    if cancelled is not None and cancelled():
        raise RuntimeError('Preview scan superseded')


def _batch_count(count: int) -> int:
    return (count + _SQLITE_IN_CHUNK - 1) // _SQLITE_IN_CHUNK


def _chunks(values: Iterable[str], size: int = _SQLITE_IN_CHUNK):
    batch: list[str] = []
    for value in values:
        batch.append(value)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def _in_clause(size: int) -> str:
    return ','.join('?' for _ in range(size))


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
    ordered_filenames = sorted(filenames)
    detection_index: dict[str, dict[str, Any]] = {}
    total_batches = len(paths) * _batch_count(len(ordered_filenames))
    completed_batches = 0
    _raise_if_cancelled(cancelled)
    if progress is not None and total_batches:
        progress(0, total_batches)
    for raw_db_path in paths:
        _raise_if_cancelled(cancelled)
        try:
            with closing(sqlite3.connect(str(raw_db_path))) as conn:
                _raise_if_cancelled(cancelled)
                for chunk in _chunks(ordered_filenames):
                    _raise_if_cancelled(cancelled)
                    placeholders = _in_clause(len(chunk))
                    rows = conn.execute(
                        'SELECT base_name, image_filename, detection_json '
                        f'FROM detections WHERE image_filename IN ({placeholders})',
                        chunk,
                    )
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
    ordered_filenames = sorted(filenames)
    validation_index: dict[str, bool] = {}
    total_batches = len(paths) * _batch_count(len(ordered_filenames))
    completed_batches = 0
    _raise_if_cancelled(cancelled)
    if progress is not None and total_batches:
        progress(0, total_batches)
    for raw_db_path in paths:
        _raise_if_cancelled(cancelled)
        try:
            with closing(sqlite3.connect(str(raw_db_path))) as conn:
                _raise_if_cancelled(cancelled)
                for chunk in _chunks(ordered_filenames):
                    _raise_if_cancelled(cancelled)
                    placeholders = _in_clause(len(chunk))
                    rows = conn.execute(
                        'SELECT image_filename, is_validated '
                        f'FROM validation WHERE image_filename IN ({placeholders})',
                        chunk,
                    )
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
    paths = tuple(Path(path) for path in db_paths)
    return (
        load_detection_index_for_filenames(paths, filenames),
        load_validation_index_for_filenames(paths, filenames),
    )


def load_media_indexes(
    files: Iterable[Path],
    candidate_dbs: Callable[..., Iterable[Path]],
    *,
    include_validation: bool = True,
    cancelled=None,
    progress=None,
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
        detection_batches = len(databases) * _batch_count(len(filenames))
        total_batches = detection_batches * (2 if include_validation else 1)
        batches_done = 0

        def report_batch_progress() -> None:
            nonlocal last_reported
            if progress is None or total_batches <= 0:
                return
            parent_done = min(
                parent_total,
                parent_total * batches_done // total_batches,
            )
            done = completed_files + parent_done
            if done == last_reported:
                return
            last_reported = done
            progress(done, total_files)

        ordered_filenames = sorted(filenames)
        local_detections: dict[str, dict[str, Any]] = {}
        local_validations: dict[str, bool] = {}
        for raw_db_path in databases:
            _raise_if_cancelled(cancelled)
            try:
                with closing(sqlite3.connect(str(raw_db_path))) as conn:
                    _raise_if_cancelled(cancelled)
                    for chunk in _chunks(ordered_filenames):
                        _raise_if_cancelled(cancelled)
                        placeholders = _in_clause(len(chunk))
                        rows = conn.execute(
                            'SELECT base_name, image_filename, detection_json '
                            f'FROM detections WHERE image_filename IN ({placeholders})',
                            chunk,
                        )
                        for _base_name, image_filename, detection_json in rows:
                            _raise_if_cancelled(cancelled)
                            key = str(image_filename)
                            if key in local_detections:
                                continue
                            try:
                                data = json.loads(detection_json)
                            except (TypeError, json.JSONDecodeError):
                                continue
                            if isinstance(data, dict):
                                local_detections[key] = data
                        batches_done += 1
                        report_batch_progress()
                    if include_validation:
                        for chunk in _chunks(ordered_filenames):
                            _raise_if_cancelled(cancelled)
                            placeholders = _in_clause(len(chunk))
                            rows = conn.execute(
                                'SELECT image_filename, is_validated '
                                f'FROM validation WHERE image_filename IN ({placeholders})',
                                chunk,
                            )
                            for image_filename, is_validated in rows:
                                _raise_if_cancelled(cancelled)
                                local_validations.setdefault(
                                    str(image_filename),
                                    bool(is_validated),
                                )
                            batches_done += 1
                            report_batch_progress()
            except (OSError, sqlite3.Error):
                continue
        for path in paths:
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


def make_preview_media_items(services_module: Any):
    """Build a drop-in replacement for services.preview_media_items."""

    def preview_media_items(
        input_dir: str,
        output_dir: str | None = None,
        *,
        include_cached: bool = True,
        cancelled=None,
        defer_false_positives: bool = False,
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
        if include_cached:
            index_progress = None
            if progress is not None:
                def index_progress(done: int, total: int) -> None:
                    progress('indexing', done, total)

            index_kwargs = {}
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
            if detection_index and not defer_false_positives:
                from .false_positive import annotate_records
                projected = annotate_records(
                    {path: detection_index[str(path)] for path in files if str(path) in detection_index},
                    {path for path in files if validation_index.get(str(path)) is True},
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
                data = detection_index.get(str(path))
                if data:
                    if strip_markers is not None:
                        data = strip_markers(data)
                    item = services_module._apply_detection_data(item, data)
            _raise_if_cancelled(cancelled)
            items.append(item)
            if progress is not None:
                progress('preparing', index, total_files)
        _raise_if_cancelled(cancelled)
        return items

    setattr(preview_media_items, '_neri_filtered_preview_sql', True)
    return preview_media_items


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

        item = services_module._build_metadata_item(path)
        roots: list[Path] = [path.parent]
        db_paths = services_module._candidate_detection_dbs_for_roots(
            roots,
            recursive=False,
        )
        validation_index = load_validation_index_for_filenames(
            db_paths,
            {path.name},
        )
        item = services_module._apply_validation_state(item, path.name, validation_index)
        data = services_module._load_detection_data_for_path(
            path,
            roots,
            recursive=False,
        )
        if data:
            item = services_module._apply_detection_data(item, data)
        return item

    setattr(preview_media_item, '_neri_filtered_single_preview_sql', True)
    return preview_media_item


def make_reload_validation_item(services_module: Any):
    """Build a validation reload helper that avoids a full validation scan."""

    def reload_validation_item(path: Path, input_path: Path):
        roots = [path.parent]
        item = services_module._build_metadata_item(path)
        data = services_module._load_detection_data_for_path(path, roots, recursive=False)
        db_paths = services_module._candidate_detection_dbs_for_roots(
            roots,
            recursive=False,
        )
        validation_index = load_validation_index_for_filenames(
            db_paths,
            {path.name},
        )
        item = services_module._apply_validation_state(
            item,
            path.name,
            validation_index,
        )
        return services_module._apply_detection_data(item, data) if data else item

    setattr(
        reload_validation_item,
        '_neri_filtered_validation_reload_sql',
        True,
    )
    return reload_validation_item
