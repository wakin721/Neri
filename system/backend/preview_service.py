"""Media preview, targeted index lookup and validation reloads."""
from __future__ import annotations

import sys

from system.config import SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_VIDEO_EXTENSIONS

from .job_manager import (
    _apply_detection_data,
    _apply_validation_state,
    _build_fast_metadata_item,
    _build_metadata_item,
    _candidate_detection_dbs_for_roots,
    _load_detection_data_for_path,
    _load_detection_index as _load_full_detection_index,
    _load_validation_index as _load_full_validation_index,
    _resolve_supported_inputs,
)
from .preview_fast import (
    load_detection_index_for_filenames, load_validation_index_for_filenames,
    make_preview_media_item, make_preview_media_items, make_reload_validation_item,
)


def _load_detection_index(roots, recursive=False, filenames=None):
    if filenames is None:
        return _load_full_detection_index(roots, recursive=recursive)
    databases = _candidate_detection_dbs_for_roots(roots, recursive=recursive)
    return load_detection_index_for_filenames(databases, set(filenames))


def _load_validation_index(roots, recursive=False, filenames=None):
    if filenames is None:
        return _load_full_validation_index(roots, recursive=recursive)
    databases = _candidate_detection_dbs_for_roots(roots, recursive=recursive)
    return load_validation_index_for_filenames(databases, set(filenames))


_helpers = sys.modules[__name__]
preview_media_items = make_preview_media_items(_helpers)
preview_media_item = make_preview_media_item(_helpers)
_reload_validation_item = make_reload_validation_item(_helpers)
