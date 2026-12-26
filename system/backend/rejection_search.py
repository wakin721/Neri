"""Fast, read-only, dataset-centered full-dim cosine search across rejected DINOv3 boxes."""
from __future__ import annotations

import base64
from collections import OrderedDict
from concurrent.futures import Future, TimeoutError as FutureTimeoutError
from contextlib import ExitStack
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import SpooledTemporaryFile
from threading import Event, Lock, Thread, Timer
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .camera_records import discover_databases as _discover_camera_dbs, search_databases, search_records
from .rejection_search_progress import (
    SearchAlreadyActive,
    SearchCancelled,
    SimilarSearchNotFound,
    cancel_search as cancel_similar_search,
    begin_search,
    finish_search,
    get_search_progress as get_similar_search_progress,
)
from system.dinov3.observation_support import (
    _box_bbox,
    _box_observation_ids,
    decode_saved_box_id,
    make_dinov3_observation_id,
)

_REJECTED_BOX_SPECIES = frozenset({"", "Unknown", "unknown", "拒识/Unknown", "拒识/unknown"})
_MAX_CACHED_ROOTS = 4
_MAX_CACHE_BYTES = 256 * 1024**2
_MAX_MAPPED_BYTES = 1024 * 1024**2
_CACHE_IDLE_SECONDS = 300.0
_VECTOR_BUFFER_BYTES = 32 * 1024**2
_BLOCK_ROWS = 1024
_FEATURE_SPACE_VERSION = 1
_LEGACY_FEATURE_SPACE = "legacy-v0:unversioned"
_UNIDENTIFIED_SOURCE_PREFIX = "unidentified-source-v0:"
_MISSING_FINGERPRINTS = frozenset({"", "unversioned", "none", "null", "unknown"})
_CACHE_LOCK = Lock()
_INDEX_CACHE: OrderedDict[str, tuple[tuple, _SearchIndex]] = OrderedDict()
_INDEX_EXPIRES: dict[str, float] = {}
_CACHE_TIMER: Timer | None = None
_BUILDING: dict[tuple, _BuildTask] = {}


def _cancel_cache_timer_locked() -> Timer | None:
    global _CACHE_TIMER
    timer = _CACHE_TIMER
    _CACHE_TIMER = None
    return timer


def _schedule_cache_timer_locked() -> None:
    global _CACHE_TIMER
    if _CACHE_TIMER is not None or not _INDEX_EXPIRES:
        return
    delay = max(0.0, min(_INDEX_EXPIRES.values()) - time.monotonic())
    timer = Timer(delay, _prune_search_cache)
    timer.daemon = True
    _CACHE_TIMER = timer
    timer.start()


def _close_indices(indices: list[_SearchIndex]) -> None:
    if not indices:
        return
    for entry in indices:
        try:
            entry.close()
        except Exception:
            pass
    gc.collect()


def _retire_indices_locked(indices, closing: list[_SearchIndex]) -> None:
    seen: set[_SearchIndex] = set()
    for entry in indices:
        if entry is None or entry in seen:
            continue
        seen.add(entry)
        entry._retired = True
        if entry._reader_count <= 0 and not entry._closed:
            closing.append(entry)


def _retain_index_locked(index: _SearchIndex) -> bool:
    if index._closed:
        return False
    index._reader_count += 1
    return True


def _release_index(index: _SearchIndex) -> None:
    closing: list[_SearchIndex] = []
    with _CACHE_LOCK:
        if index._reader_count > 0:
            index._reader_count -= 1
        if index._retired and index._reader_count <= 0 and not index._closed:
            closing.append(index)
    _close_indices(closing)


def _prune_search_cache() -> None:
    global _CACHE_TIMER
    evicted: list[_SearchIndex] = []
    with _CACHE_LOCK:
        _CACHE_TIMER = None
        now = time.monotonic()
        for root_key, expires_at in list(_INDEX_EXPIRES.items()):
            if expires_at > now:
                continue
            _INDEX_EXPIRES.pop(root_key, None)
            cached = _INDEX_CACHE.pop(root_key, None)
            if cached is not None:
                _retire_indices_locked([cached[1]], evicted)
        _schedule_cache_timer_locked()
    _close_indices(evicted)


class _BuildTask:
    """Run one shared cache build and fan progress out to every waiting search."""

    def __init__(
        self,
        key: tuple,
        root: Path,
        db_paths: list[Path],
        tracked: list[Path],
        db_stamps: tuple,
        stamps: tuple,
        skipped_directory_count: int,
        file_counts: dict[Path, int],
    ):
        self.key = key
        self.root = root
        self.db_paths = db_paths
        self.tracked = tracked
        self.db_stamps = db_stamps
        self.stamps = stamps
        self.skipped_directory_count = skipped_directory_count
        self.file_counts = file_counts
        self.future: Future = Future()
        self.cancel_event = Event()
        self._lock = Lock()
        self._listeners: dict[object, Callable] = {}
        self._latest: tuple | None = None
        self._waiters = 0
        self._result_index: _SearchIndex | None = None
        self._result_cached = False
        self._result_ready = False
        self._thread = Thread(
            target=self._run,
            name=f"rejection-search-build-{id(self):x}",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def attach(
        self,
        listener: Callable | None,
        *,
        require_existing_waiters: bool = False,
    ) -> object | None:
        with self._lock:
            if self.future.done() or self.cancel_event.is_set():
                return None
            if require_existing_waiters and self._waiters <= 0:
                return None
            token = object()
            self._waiters += 1
            if listener is not None:
                self._listeners[token] = listener
                latest = self._latest
            else:
                latest = None
        if listener is not None and latest is not None:
            listener(*latest)
        return token

    def detach(self, token: object, *, cancel_if_empty: bool = False) -> _SearchIndex | None:
        released = None
        with self._lock:
            self._listeners.pop(token, None)
            self._waiters = max(0, self._waiters - 1)
            if cancel_if_empty and self._waiters == 0:
                self.cancel_event.set()
            if self._waiters == 0 and self._result_ready:
                released = self._result_index
                self._result_index = None
                self._result_ready = False
        return released

    @property
    def waiter_count(self) -> int:
        with self._lock:
            return self._waiters

    @property
    def result_cached(self) -> bool:
        with self._lock:
            return self._result_cached

    def emit(self, phase, completed, total, progress, unit) -> None:
        value = (phase, completed, total, progress, unit)
        with self._lock:
            self._latest = value
            listeners = list(self._listeners.values())
        for listener in listeners:
            listener(*value)

    def check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise SearchCancelled("相似检索已取消")

    def _run(self) -> None:
        index = None
        error: BaseException | None = None
        evicted: list[_SearchIndex] = []
        try:
            total_files = (
                1
                if self.root.is_file()
                else sum(
                    self.file_counts.get(folder, 0)
                    for folder in {path.parent for path in self.db_paths}
                )
            )
            self.emit("读取标注文件", 0, total_files, 0.10, "文件")
            index = _build_index(
                self.root,
                self.db_paths,
                self.emit,
                self.check_cancelled,
                self.file_counts,
            )
            if self.cancel_event.is_set():
                raise SearchCancelled("相似检索已取消")
            unavailable = index.skipped_database_count
            index.skipped_database_count += len(self.tracked) - len(self.db_paths)
            index.skipped_directory_count = self.skipped_directory_count
            if self.db_stamps != tuple(_db_stamp(path) for path in self.tracked):
                raise RuntimeError("检索期间标注已变化，请重试。")
            with _CACHE_LOCK:
                if self.cancel_event.is_set() or _BUILDING.get(self.key) is not self:
                    raise SearchCancelled("相似检索已取消")
                with self._lock:
                    if self.cancel_event.is_set() or self._waiters <= 0:
                        raise SearchCancelled("相似检索已取消")
                    cacheable = (
                        _MAX_CACHED_ROOTS > 0
                        and not unavailable
                        and not self.skipped_directory_count
                        and index.cache_bytes <= _MAX_CACHE_BYTES
                        and index.mapped_bytes <= _MAX_MAPPED_BYTES
                    )
                    if cacheable:
                        root_key = self.key[0]
                        previous = _INDEX_CACHE.pop(root_key, None)
                        if previous is not None:
                            _retire_indices_locked([previous[1]], evicted)
                        _INDEX_CACHE[root_key] = (self.stamps, index)
                        _INDEX_EXPIRES[root_key] = time.monotonic() + _CACHE_IDLE_SECONDS
                        while (
                            len(_INDEX_CACHE) > _MAX_CACHED_ROOTS
                            or sum(entry.cache_bytes for _, entry in _INDEX_CACHE.values()) > _MAX_CACHE_BYTES
                            or sum(entry.mapped_bytes for _, entry in _INDEX_CACHE.values()) > _MAX_MAPPED_BYTES
                        ):
                            evicted_key, entry = _INDEX_CACHE.popitem(last=False)
                            _INDEX_EXPIRES.pop(evicted_key, None)
                            _retire_indices_locked([entry[1]], evicted)
                        _schedule_cache_timer_locked()
                    _retain_index_locked(index)
                    self._result_index = index
                    self._result_cached = cacheable
                    self._result_ready = True
        except BaseException as exc:
            error = exc
        finally:
            cleanup: list[_SearchIndex] = []
            with _CACHE_LOCK:
                if _BUILDING.get(self.key) is self:
                    del _BUILDING[self.key]
                if error is not None and index is not None:
                    root_key = self.key[0]
                    cached = _INDEX_CACHE.get(root_key)
                    if cached is not None and cached[1] is index:
                        _INDEX_CACHE.pop(root_key, None)
                        _INDEX_EXPIRES.pop(root_key, None)
                    with self._lock:
                        if self._result_index is index:
                            self._result_index = None
                            self._result_ready = False
                            if index._reader_count > 0:
                                index._reader_count -= 1
                    index._retired = True
                    if index._reader_count <= 0 and not index._closed:
                        cleanup.append(index)
            _close_indices(evicted)
            _close_indices(cleanup)
            if error is None:
                self.future.set_result(index)
            else:
                self.future.set_exception(error)


class _FeatureSpaceIndex:
    """Keep small matrices in RAM and stream larger ones from a private temporary file."""

    def __init__(self, version, identity, dim, obs_ids, raw, meta):
        self.version = version
        self.identity = identity
        self.dim = dim
        self.obs_ids = obs_ids
        self.meta = meta
        self.e_raw = raw
        self.center = raw.mean(axis=0, keepdims=True) if len(raw) >= 2 else None
        self.e_centered = None
        if self.center is not None and not isinstance(raw, np.memmap):
            self.e_centered = _unit_rows(raw - self.center)
        self.mapped_bytes = raw.nbytes if isinstance(raw, np.memmap) else 0
        # Include Python containers and strings, not just the feature matrix.
        self.cache_bytes = (
            raw.nbytes - self.mapped_bytes
            + (self.e_centered.nbytes if self.e_centered is not None else 0)
            + (self.center.nbytes if self.center is not None else 0)
            + sys.getsizeof(obs_ids) + sys.getsizeof(meta)
            + sum(sys.getsizeof(row) + sum(map(sys.getsizeof, row.values()))
                  + sum(map(sys.getsizeof, row["bbox"])) for row in meta)
        )

    def close(self) -> None:
        raw = self.e_raw
        if isinstance(raw, np.memmap):
            mmap = getattr(raw, "_mmap", None)
            if mmap is not None:
                try:
                    mmap.close()
                except Exception:
                    pass
        self.e_raw = None
        self.e_centered = None
        self.center = None

    def centered(self, selection):
        if self.center is None:
            return self.e_raw[selection]
        if self.e_centered is not None:
            return self.e_centered[selection]
        return _unit_rows(self.e_raw[selection] - self.center)

    def score(self, query, raw_query, *, progress=None, check_cancelled=None):
        if self.e_centered is not None:
            if check_cancelled is not None:
                check_cancelled()
            if progress is not None:
                progress(0, 1)
            scores = self.e_centered @ query
            raw_scores = self.e_raw @ raw_query
            if check_cancelled is not None:
                check_cancelled()
            if progress is not None:
                progress(1, 1)
            return scores, raw_scores
        scores = np.empty(len(self.obs_ids), dtype=np.float32)
        raw_scores = np.empty_like(scores)
        block_total = (
            (len(scores) + _BLOCK_ROWS - 1) // _BLOCK_ROWS
            if len(scores) else 0
        )
        if progress is not None:
            progress(0, block_total)
        for block_number, start in enumerate(range(0, len(scores), _BLOCK_ROWS), 1):
            if check_cancelled is not None:
                check_cancelled()
            block = slice(start, start + _BLOCK_ROWS)
            scores[block] = self.centered(block) @ query
            raw_scores[block] = self.e_raw[block] @ raw_query
            if progress is not None:
                progress(block_number, block_total)
        return scores, raw_scores


class _SearchIndex:
    """Index all stored feature spaces without ever scoring across them."""

    def __init__(
        self,
        spaces,
        missing_feature_count,
        skipped_database_count=0,
        skipped_directory_count=0,
    ):
        self.skipped_database_count = skipped_database_count
        self.skipped_directory_count = skipped_directory_count
        self.spaces = spaces
        self.missing_feature_count = missing_feature_count
        self.obs_ids = []
        self.meta = []
        self.obs_to_location = {}
        aliases = {}
        for space_key, group in spaces.items():
            for index, observation_id in enumerate(group.obs_ids):
                self.obs_ids.append(observation_id)
                self.meta.append(group.meta[index])
                self.obs_to_location[observation_id] = (space_key, index)
                alias = group.meta[index].pop("_legacy_id", None)
                if alias:
                    # Legacy counters like "obs-1" may repeat across cameras.
                    aliases[alias] = None if alias in aliases else observation_id
        self.legacy_ids = {key: value for key, value in aliases.items() if value is not None}
        self.obs_to_idx = {
            observation_id: index for index, observation_id in enumerate(self.obs_ids)
        }
        self._reader_count = 0
        self._retired = False
        self._closed = False
        self.cache_bytes = (
            sum(group.cache_bytes for group in spaces.values())
            + sys.getsizeof(self.obs_ids)
            + sys.getsizeof(self.meta)
            + sys.getsizeof(self.obs_to_location)
            + sys.getsizeof(self.obs_to_idx)
            + sys.getsizeof(self.legacy_ids)
            + len(self.obs_ids) * 160
        )
        self.mapped_bytes = sum(group.mapped_bytes for group in spaces.values())

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for group in self.spaces.values():
            group.close()
        self.spaces.clear()
        self.obs_ids.clear()
        self.meta.clear()
        self.obs_to_location.clear()
        self.obs_to_idx.clear()
        self.legacy_ids.clear()


def _matrix(buffer, count, dim, *, check_cancelled=None):
    if not count:
        return np.empty((0, 0), dtype=np.float32)
    shape = (count, dim)
    if buffer.tell() <= _VECTOR_BUFFER_BYTES:
        buffer.seek(0)
        return _unit_rows(np.frombuffer(buffer.read(), dtype=np.float32).reshape(shape))
    # The mapping owns the file after the temporary file handle closes. No path
    # is persisted. Each query needs just one bounded block of centered vectors.
    buffer.flush()
    raw = np.memmap(buffer, dtype=np.float32, mode="r+", shape=shape)
    for start in range(0, count, _BLOCK_ROWS):
        if check_cancelled is not None:
            check_cancelled()
        block = slice(start, start + _BLOCK_ROWS)
        raw[block] = _unit_rows(raw[block])
    if check_cancelled is not None:
        check_cancelled()
    raw.flags.writeable = False
    return raw


def _unit_rows(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / np.maximum(norms, np.float32(1e-12))).astype(np.float32, copy=False)


def _unit_vec(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12 or not np.isfinite(norm):
        return np.zeros_like(arr)
    return (arr / norm).astype(np.float32, copy=False)


def _scaled_progress(start: float, end: float, completed: int, total: int) -> float:
    if total <= 0:
        return start
    ratio = min(1.0, max(0.0, completed / total))
    return start + (end - start) * ratio


def _db_stamp(db_path: Path) -> tuple:
    st = db_path.stat()
    try:
        wal = db_path.with_name(db_path.name + "-wal").stat()
    except FileNotFoundError:
        wal = None
    return (str(db_path), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns,
            (wal.st_ino, wal.st_size, wal.st_mtime_ns) if wal and wal.st_size else None)


def _saved_descriptor(box_index: int, box: Mapping[str, Any], record: Mapping[str, Any]):
    saved = record.get("fp_features")
    if not isinstance(saved, Mapping):
        return None
    descriptor = saved.get(str(box_index))
    track_id = box.get("track_id")
    if (descriptor is None and record.get("classification_scope") == "video_track"
            and track_id is not None and str(track_id).strip()):
        descriptor = saved.get(f"track:{track_id}")
    return descriptor if isinstance(descriptor, Mapping) else None


def _decode_box_vector(box_index: int, box: Mapping[str, Any], record: Mapping[str, Any]) -> np.ndarray | None:
    raw_emb = box.get("raw_embedding")
    if raw_emb is None:
        raw_emb = box.get("embedding")
    if raw_emb is not None:
        try:
            vec = np.asarray(raw_emb, dtype=np.float32).reshape(-1)
            if vec.size > 0 and np.isfinite(vec).all() and float(np.linalg.norm(vec)) > 1e-12:
                return _unit_vec(vec)
        except (TypeError, ValueError):
            pass
    descriptor = _saved_descriptor(box_index, box, record)
    if descriptor is None:
        return None
    box_bb = _box_bbox(box)
    desc_bb = descriptor.get("bbox")
    if box_bb and isinstance(desc_bb, (list, tuple)) and len(desc_bb) == 4:
        try:
            if any(abs(float(a) - float(b)) > 1e-2 for a, b in zip(box_bb, desc_bb)):
                return None
        except (TypeError, ValueError):
            return None
    encoded = descriptor.get("int8")
    if not isinstance(encoded, str) or not encoded:
        return None
    try:
        codes = base64.b64decode(encoded, validate=True)
        vec = np.frombuffer(codes, dtype=np.int8).astype(np.float32)
    except (ValueError, TypeError):
        return None
    if vec.size == 0 or not np.isfinite(vec).all() or float(np.linalg.norm(vec)) <= 1e-12:
        return None
    return _unit_vec(vec)


def _is_whole_image_manual(data: Mapping[str, Any]) -> bool:
    return (
        data.get("最低置信度") == "人工校验"
        or isinstance(data.get("image_annotation"), Mapping)
    )


def _is_eligible_rejected_box(box: Mapping[str, Any]) -> bool:
    if box.get("sequence_pending") is True:
        return False
    if box.get("accepted") is True:
        return False
    if box.get("false_positive_protected") or box.get("false_positive"):
        return False
    if box.get("label_source") == "image_annotation":
        return False
    fb = str(box.get("feedback_status") or "").strip().casefold()
    if fb not in {"", "unverified"}:
        return False
    species = str(box.get("物种") or box.get("species") or "").strip()
    return species in _REJECTED_BOX_SPECIES


def _search_identifiers(file_path: Path, box_index: int, box: Mapping[str, Any]):
    identifiers = _box_observation_ids(box)
    alias = None
    for identifier in identifiers:
        if identifier.startswith(("dinov3:", "box:")):
            return identifier, alias
        alias = alias or identifier
    # An opaque legacy ID alone cannot locate a crop for preview or review.
    return make_dinov3_observation_id(file_path, box_index, _box_bbox(box)), alias


def _is_sha256_token(value: str) -> bool:
    return len(value) == 64 and all(char in "0123456789abcdef" for char in value.lower())


def _encoder_space_identity(encoder_sha256: str, backend: str, encoder_weight_sha256: str) -> str:
    return (
        f"encoder-v{_FEATURE_SPACE_VERSION}:{backend}:"
        f"{encoder_sha256.lower()}:{encoder_weight_sha256.lower()}"
    )


def _feature_space_from_fingerprint(fingerprint: Any) -> tuple[int, str]:
    text = str(fingerprint or "").strip()
    if text.casefold() in _MISSING_FINGERPRINTS:
        return 0, _LEGACY_FEATURE_SPACE
    parts = text.split(":")
    if (
        len(parts) >= 4
        and parts[0] == "litert"
        and all(_is_sha256_token(part) for part in parts[1:4])
    ):
        return (
            _FEATURE_SPACE_VERSION,
            _encoder_space_identity(parts[2], "litert", parts[1]),
        )
    if len(parts) >= 2 and all(_is_sha256_token(part) for part in parts[:2]):
        return (
            _FEATURE_SPACE_VERSION,
            _encoder_space_identity(parts[0], "pytorch", parts[0]),
        )
    # Older records may only carry an opaque fingerprint. Keep that exact group
    # searchable, but never merge it with a newer encoder-versioned group.
    return 0, f"legacy-fingerprint-v0:{text}"


def _unidentified_source_identity(source: Any) -> str:
    path = Path(str(source)).expanduser()
    try:
        normalized = os.path.normcase(os.path.abspath(str(path.resolve())))
    except OSError:
        normalized = os.path.normcase(os.path.abspath(str(path.absolute())))
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return _UNIDENTIFIED_SOURCE_PREFIX + digest


def _is_unidentified_feature_space(identity: str) -> bool:
    return (
        identity == _LEGACY_FEATURE_SPACE
        or identity.startswith(_UNIDENTIFIED_SOURCE_PREFIX)
    )


def _box_fingerprint(box: Mapping[str, Any], record=None, box_index=None) -> str:
    """A cluster cannot silently override conflicting evidence on the actual crop."""
    candidates = box.get("候选项") or box.get("candidates")
    primary = candidates[0] if isinstance(candidates, list) and candidates else None
    descriptor = _saved_descriptor(box_index, box, record) if record is not None else None
    fingerprints = []
    for source in (box, box.get("rejection_cluster"), primary, descriptor, record):
        if isinstance(source, Mapping):
            value = str(source.get("model_fingerprint") or "").strip()
            if value.casefold() not in _MISSING_FINGERPRINTS and value not in fingerprints:
                fingerprints.append(value)
    if len(fingerprints) > 1 and len({_feature_space_from_fingerprint(fp) for fp in fingerprints}) > 1:
        raise ValueError("检测框与保存的特征模型身份冲突，请重新识别后再检索")
    return fingerprints[0] if fingerprints else ""


def _observation_source(
    identifier: Any,
    resolved_paths: dict[str, Path] | None = None,
) -> Path | None:
    text = str(identifier or "").strip()
    if not text:
        return None
    try:
        decoded = decode_saved_box_id(text, resolved_paths=resolved_paths)
    except KeyError:
        return None
    return decoded[0] if decoded is not None else None


def _box_observation_source(
    box: Mapping[str, Any],
    resolved_paths: dict[str, Path] | None = None,
) -> Path | None:
    source = _observation_source(box.get("observation_id"), resolved_paths)
    if source is not None:
        return source
    candidates = box.get("候选项") or box.get("candidates")
    if isinstance(candidates, list):
        for entry in candidates:
            if not isinstance(entry, Mapping):
                continue
            source = _observation_source(entry.get("observation_id"), resolved_paths)
            if source is not None:
                return source
    return None


def _box_feature_space(
    box: Mapping[str, Any],
    *,
    source: Any = None,
    resolved_paths: dict[str, Path] | None = None,
    record: Mapping[str, Any] | None = None,
    box_index: int | None = None,
) -> tuple[int, str]:
    fingerprint = _box_fingerprint(box, record, box_index)
    if fingerprint:
        return _feature_space_from_fingerprint(fingerprint)
    if source is None:
        source = _box_observation_source(box, resolved_paths)
    if source is not None:
        return 0, _unidentified_source_identity(source)
    return 0, _LEGACY_FEATURE_SPACE


def _selected_model_feature_space(model_path: Any) -> tuple[int, str]:
    from . import job_manager

    text = str(model_path or "").strip()
    if not text:
        raise ValueError("所选分类模型路径为空")
    resolved = job_manager._resolve_classification_model_path(text)
    if resolved is None or not resolved.is_file():
        raise FileNotFoundError(f"分类模型文件不存在: {text}")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"所选分类模型清单无法读取: {exc}") from exc
    if not isinstance(payload, Mapping) or payload.get("backend") != "dinov3":
        raise ValueError("所选模型不是 DINOv3 联合模型")
    backend = str(payload.get("encoder_backend", "pytorch"))
    encoder_sha256 = str(payload.get("encoder_sha256") or "")
    if backend == "litert":
        encoder_weight_sha256 = str(payload.get("encoder_litert_sha256") or "")
    elif backend == "pytorch":
        encoder_weight_sha256 = encoder_sha256
    else:
        raise ValueError("所选分类模型的编码器后端无效")
    if not _is_sha256_token(encoder_sha256) or not _is_sha256_token(encoder_weight_sha256):
        raise ValueError("所选分类模型缺少可校验的编码器身份")
    return (
        _FEATURE_SPACE_VERSION,
        _encoder_space_identity(encoder_sha256, backend, encoder_weight_sha256),
    )


def _build_index(
    root: Path,
    db_paths: list[Path],
    progress: Callable | None = None,
    check_cancelled: Callable[[], None] | None = None,
    file_counts: Mapping[Path, int] | None = None,
) -> _SearchIndex:
    single_file = root.is_file()
    missing_feature_count = 0
    seen_obs: set[tuple] = set()
    space_obs: dict[tuple[int, str, int], list[str]] = {}
    space_meta: dict[tuple[int, str, int], list[dict[str, Any]]] = {}
    if single_file:
        total_files = 1
    elif file_counts is None:
        total_files = 0
    else:
        total_files = sum(
            file_counts.get(folder, 0)
            for folder in {path.parent for path in db_paths}
        )

    def report_records(completed: int, total: int) -> None:
        if progress is not None:
            progress(
                "读取标注文件",
                completed,
                total,
                _scaled_progress(0.10, 0.72, completed, total),
                "文件",
            )

    if progress is not None:
        progress("读取标注文件", 0, total_files, 0.10, "文件")

    with ExitStack() as stack:
        vectors: dict[tuple[int, str, int], Any] = {}
        buffered_bytes: dict[tuple[int, str, int], int] = {}
        spilled_spaces: set[tuple[int, str, int]] = set()
        buffered_total = 0
        skipped: set[Path] = set()
        for file_path, raw_json in search_records(
            db_paths,
            only=root if single_file else None,
            skipped=skipped,
            total_files=total_files,
            progress=report_records if progress is not None else None,
            check_cancelled=check_cancelled,
        ):
            if check_cancelled is not None:
                check_cancelled()
            camera_name = file_path.parent.name
            try:
                data = json.loads(raw_json)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict) or _is_whole_image_manual(data) or data.get("sequence_pending"):
                continue
            boxes = data.get("检测框")
            if not isinstance(boxes, list) or not boxes:
                continue
            for idx, box in enumerate(boxes):
                if check_cancelled is not None:
                    check_cancelled()
                if not isinstance(box, Mapping) or not _is_eligible_rejected_box(box):
                    continue
                vec = _decode_box_vector(idx, box, data)
                if vec is None:
                    missing_feature_count += 1
                    continue
                oid, legacy_id = _search_identifiers(file_path, idx, box)
                observation_key = (os.path.normcase(str(file_path)), idx)
                if observation_key in seen_obs:
                    continue
                seen_obs.add(observation_key)
                try:
                    version, identity = _box_feature_space(
                        box, source=file_path, record=data, box_index=idx,
                    )
                except ValueError:
                    missing_feature_count += 1
                    continue
                space_key = (version, identity, int(vec.size))
                buffer = vectors.get(space_key)
                if buffer is None:
                    buffer = stack.enter_context(SpooledTemporaryFile(
                        max_size=max(1, _VECTOR_BUFFER_BYTES),
                    ))
                    vectors[space_key] = buffer
                    buffered_bytes[space_key] = 0
                rc = box.get("rejection_cluster") if isinstance(box.get("rejection_cluster"), Mapping) else {}
                num_raw = rc.get("candidate_number")
                try:
                    cluster_num = int(num_raw) if num_raw not in (None, "") else 0
                except (TypeError, ValueError):
                    cluster_num = 0
                status = str(rc.get("status") or "").strip().casefold()
                is_noise = bool(rc.get("is_noise") is True or status == "noise")
                conf_raw = box.get("置信度") if box.get("置信度") is not None else box.get("confidence")
                try:
                    conf = float(conf_raw) if conf_raw is not None else None
                except (TypeError, ValueError):
                    conf = None
                space_obs.setdefault(space_key, []).append(oid)
                buffer.write(vec.tobytes())
                if space_key not in spilled_spaces:
                    buffered_bytes[space_key] += vec.nbytes
                    buffered_total += vec.nbytes
                    if buffered_total > _VECTOR_BUFFER_BYTES:
                        victim = max(buffered_bytes, key=buffered_bytes.get)
                        buffered_total -= buffered_bytes.pop(victim)
                        vectors[victim].rollover()
                        spilled_spaces.add(victim)
                space_meta.setdefault(space_key, []).append(
                    {
                        "observation_id": oid,
                        "_legacy_id": legacy_id,
                        "file_path": str(file_path),
                        "filename": file_path.name,
                        "camera": camera_name,
                        "bbox": list(_box_bbox(box) or []),
                        "frame_index": box.get("frame_index"),
                        "timestamp": box.get("timestamp"),
                        "cluster_id": str(rc.get("cluster_id") or ""),
                        "cluster_number": 0 if is_noise else cluster_num,
                        "is_noise": is_noise,
                        "track_id": str(box.get("track_id") or ""),
                        "best_known_species": str(box.get("best_known_species") or ""),
                        "confidence": conf,
                    }
                )

        spaces = {}
        space_total = len(vectors)
        if progress is not None:
            progress("整理特征索引", 0, space_total, 0.72, "特征空间")
        for space_number, (space_key, buffer) in enumerate(vectors.items(), 1):
            if check_cancelled is not None:
                check_cancelled()
            version, identity, dim = space_key
            group_obs = space_obs[space_key]
            raw = _matrix(buffer, len(group_obs), dim, check_cancelled=check_cancelled)
            spaces[space_key] = _FeatureSpaceIndex(
                version,
                identity,
                dim,
                group_obs,
                raw,
                space_meta[space_key],
            )
            if check_cancelled is not None:
                check_cancelled()
            if progress is not None:
                progress(
                    "整理特征索引",
                    space_number,
                    space_total,
                    _scaled_progress(0.72, 0.76, space_number, space_total),
                    "特征空间",
                )
    return _SearchIndex(spaces, missing_feature_count, len(skipped))


def _wait_for_build(
    build: _BuildTask,
    task,
    timing: dict | None,
    token: object,
    *,
    lease: bool = False,
) -> _SearchIndex:
    registered = task is not None and task.registered
    wait_started = time.perf_counter()

    def finish_waiter(*, cancel_if_empty: bool = False, retire_uncached: bool = False) -> None:
        released = build.detach(token, cancel_if_empty=cancel_if_empty)
        if released is None:
            return
        closing: list[_SearchIndex] = []
        with _CACHE_LOCK:
            if retire_uncached and not build.result_cached:
                released._retired = True
            if released._reader_count > 0:
                released._reader_count -= 1
            if released._retired and released._reader_count <= 0 and not released._closed:
                closing.append(released)
        _close_indices(closing)

    try:
        if registered:
            while True:
                task.check_cancelled()
                try:
                    result = build.future.result(timeout=0.05)
                    break
                except FutureTimeoutError:
                    if build.future.done():
                        result = build.future.result()
                        break
                    continue
        else:
            result = build.future.result()
    except BaseException:
        finish_waiter(cancel_if_empty=True, retire_uncached=True)
        raise
    else:
        retained = True
        if lease:
            with _CACHE_LOCK:
                retained = _retain_index_locked(result)
                if retained and not build.result_cached:
                    result._retired = True
        if not retained:
            finish_waiter(cancel_if_empty=True, retire_uncached=True)
            raise RuntimeError("检索索引已回收，请重试。")
        finish_waiter()
        if timing is not None:
            timing["build_ms"] = round((time.perf_counter() - wait_started) * 1000, 3)
        return result


def _get_index(
    root: Path,
    timing: dict | None = None,
    *,
    task=None,
    lease: bool = False,
) -> _SearchIndex:
    started = time.perf_counter()
    root_key = os.path.normcase(str(root.resolve()))
    skipped_directories: list[Path] = []
    media_stamps: dict[Path, int] = {}
    file_counts: dict[Path, int] = {}
    registered = task is not None and task.registered
    check_cancelled = task.check_cancelled if registered else None
    if registered:
        task.check_cancelled()
        task.update("扫描标注目录", 0, 0, 0.0, "目录")
    directories_seen = 0

    def scan_progress(completed: int) -> None:
        nonlocal directories_seen
        directories_seen = completed
        if registered:
            task.update("扫描标注目录", completed, 0, 0.0, "目录")

    discovered = _discover_camera_dbs(
        root,
        skipped_directories=skipped_directories,
        media_stamps=media_stamps,
        file_counts=file_counts,
        progress=scan_progress if registered else None,
        check_cancelled=check_cancelled,
    )
    if registered:
        if root.is_file():
            task.update("扫描标注目录", 1, 1, 0.04, "目录")
        else:
            task.update("扫描标注目录", directories_seen, directories_seen, 0.04, "目录")

    def database_progress(completed: int, total: int) -> None:
        if registered:
            task.update(
                "检查标注数据库",
                completed,
                total,
                _scaled_progress(0.04, 0.10, completed, total),
                "数据库",
            )

    tracked, db_paths, db_stamps = search_databases(
        discovered,
        _db_stamp,
        progress=database_progress if registered else None,
        check_cancelled=check_cancelled,
    )
    if registered:
        task.update(
            "检查标注数据库",
            len(discovered),
            len(discovered),
            _scaled_progress(0.04, 0.10, len(discovered), len(discovered)),
            "数据库",
        )
    stamps = (db_stamps, tuple(media_stamps.get(path.parent) for path in tracked))
    skipped_directory_count = len(skipped_directories)
    key = (
        root_key,
        stamps,
        tuple(os.path.normcase(str(path)) for path in skipped_directories),
    )
    if timing is not None:
        timing["scan_ms"] = round((time.perf_counter() - started) * 1000, 3)
    evicted: list[_SearchIndex] = []
    start_released: _SearchIndex | None = None
    try:
        with _CACHE_LOCK:
            now = time.monotonic()
            cached = _INDEX_CACHE.get(root_key)
            expires_at = _INDEX_EXPIRES.get(root_key)
            expired = expires_at is not None and expires_at <= now
            if (
                cached
                and not expired
                and cached[0] == stamps
                and not skipped_directory_count
            ):
                if not lease or _retain_index_locked(cached[1]):
                    _INDEX_CACHE.move_to_end(root_key)
                    _INDEX_EXPIRES[root_key] = now + _CACHE_IDLE_SECONDS
                    _schedule_cache_timer_locked()
                    if timing is not None:
                        timing["cache_hit"] = True
                        timing["build_ms"] = 0.0
                    return cached[1]
            # Retire an out-of-date root before building its replacement.
            # Callers already scoring against the old snapshot hold a lease.
            if cached is not None:
                _INDEX_CACHE.pop(root_key, None)
                _INDEX_EXPIRES.pop(root_key, None)
                _retire_indices_locked([cached[1]], evicted)
                _schedule_cache_timer_locked()
            listener = task.update if registered else None
            build = _BUILDING.get(key)
            token = (
                build.attach(listener, require_existing_waiters=True)
                if build is not None else None
            )
            owner = token is None
            if owner:
                build = _BuildTask(
                    key,
                    root,
                    db_paths,
                    tracked,
                    db_stamps,
                    stamps,
                    skipped_directory_count,
                    file_counts,
                )
                token = build.attach(listener)
                assert token is not None
                _BUILDING[key] = build
                try:
                    build.start()
                except BaseException:
                    start_released = build.detach(token, cancel_if_empty=True)
                    if _BUILDING.get(key) is build:
                        del _BUILDING[key]
                    raise
            elif timing is not None:
                timing["shared_build"] = True
    except BaseException:
        _close_indices(evicted)
        if start_released is not None:
            _release_index(start_released)
        raise
    _close_indices(evicted)
    return _wait_for_build(build, task, timing, token, lease=lease)


def clear_search_cache() -> None:
    closing: list[_SearchIndex] = []
    with _CACHE_LOCK:
        tasks = list(_BUILDING.values())
        timer = _cancel_cache_timer_locked()
        _retire_indices_locked(
            [entry[1] for entry in _INDEX_CACHE.values()],
            closing,
        )
        _INDEX_CACHE.clear()
        _INDEX_EXPIRES.clear()
        _BUILDING.clear()
    if timer is not None:
        timer.cancel()
    for task in tasks:
        task.cancel_event.set()
    if closing:
        _close_indices(closing)
    else:
        gc.collect()


def _selected_space(
    index: _SearchIndex,
    positive_indexes: list[tuple],
    negative_indexes: list[tuple],
    model_path: Any,
) -> tuple[int, str, int]:
    space_keys = {
        space_key
        for space_key, _local_index in [*positive_indexes, *negative_indexes]
    }
    if len(space_keys) != 1:
        raise ValueError("所选正例或负例属于不同的模型/编码器特征空间或特征维度，请保持同一特征空间后重试")
    selected_key = next(iter(space_keys))
    version, identity, _dim = selected_key
    text = str(model_path or "").strip()
    if not text:
        return selected_key

    if _is_unidentified_feature_space(identity):
        raise ValueError("所选种子缺少可校验的模型身份，请重新识别后再检索")
    expected_version, expected_identity = _selected_model_feature_space(text)
    if version == _FEATURE_SPACE_VERSION:
        if (version, identity) != (expected_version, expected_identity):
            raise ValueError("所选种子不属于当前分类模型的编码器特征空间，请重新识别或切换模型")
        return selected_key

    # Legacy rows without a parseable identity can still be searched as one
    # exact opaque group. Once any encoder-versioned rows exist in the root,
    # adopting unversioned rows under an arbitrary selected model is ambiguous.
    if any(
        candidate_version == _FEATURE_SPACE_VERSION
        for candidate_version, _candidate_identity, _candidate_dim in index.spaces
    ):
        raise ValueError("旧标注缺少可校验的模型身份，且目录中已有新版特征空间，请重新识别后再检索")
    return selected_key


def _check_expected_space(request: Any, identity: str, dimension: int | None) -> None:
    expected = getattr(request, "expected_feature_space", None)
    expected_dim = getattr(request, "expected_feature_dimension", None)
    if ((expected is not None and expected != identity)
            or (expected_dim is not None and expected_dim != dimension)):
        raise ValueError("检索后模型特征空间或特征维度已变化，请重新检索")


def validate_similar_selection(
    request: Any, boxes: Sequence[Mapping[str, Any]], *,
    records: Mapping[str, tuple[Mapping[str, Any], int]] | None = None,
) -> None:
    """Reject a similar-review submission spanning incompatible feature spaces."""
    selected_boxes = list(boxes or [])
    if not selected_boxes:
        raise ValueError("请选择要标注的检测框")
    observation_ids = [str(value).strip() for value in getattr(request, "observation_ids", None) or []]
    if observation_ids and len(observation_ids) != len(selected_boxes):
        raise ValueError("相似检索提交列表与当前检测框不一致，请刷新后重试")

    selected_spaces: set[tuple[int, str]] = set()
    dimensions: set[int] = set()
    unidentified_sources: list[Path | None] = []
    resolved_paths: dict[str, Path] = {}
    for index, box in enumerate(selected_boxes):
        if not isinstance(box, Mapping):
            raise ValueError("相似检索提交包含无效检测框")
        identifier = observation_ids[index] if observation_ids else None
        source = (
            _observation_source(identifier, resolved_paths)
            if identifier
            else _box_observation_source(box, resolved_paths)
        )
        record, box_index = records[identifier] if records is not None else (None, index)
        space = _box_feature_space(
            box, source=source, resolved_paths=resolved_paths, record=record, box_index=box_index,
        )
        vector = _decode_box_vector(box_index, box, record or {})
        dimension = int(vector.size) if vector is not None else None
        _check_expected_space(request, space[1], dimension)
        if dimension is not None:
            dimensions.add(dimension)
            if len(dimensions) > 1:
                raise ValueError("所选检测框的特征维度不同，请重新检索")
        selected_spaces.add(space)
        if _is_unidentified_feature_space(space[1]):
            unidentified_sources.append(source)
    model_path = str(getattr(request, "classification_model_path", None) or "").strip()
    if model_path and unidentified_sources:
        raise ValueError("所选检测框缺少可校验的模型身份，请重新识别后再检索")
    if len(selected_spaces) != 1:
        raise ValueError("所选检测框混合了不同的模型/编码器特征空间，请刷新后重新选择")
    version, identity = next(iter(selected_spaces))

    if not model_path or version != _FEATURE_SPACE_VERSION:
        if (
            not model_path
            and _is_unidentified_feature_space(identity)
            and len(selected_boxes) > 1
        ):
            if any(source is None for source in unidentified_sources):
                raise ValueError("所选检测框缺少模型身份，无法确认来自同一来源，请刷新后重新选择")
            normalized_sources = {
                os.path.normcase(os.path.abspath(str(source)))
                for source in unidentified_sources
                if source is not None
            }
            if len(normalized_sources) != 1:
                raise ValueError("所选检测框混合了不同来源的未标识特征空间，请刷新后重新选择")
        return
    if (version, identity) != _selected_model_feature_space(model_path):
        raise ValueError("所选检测框不属于当前分类模型的编码器特征空间，请重新检索")


def _sorted_indices(scores: np.ndarray) -> np.ndarray:
    return np.argsort(-scores)


def search_similar_rejections(request: Any) -> dict[str, Any]:
    """Search eligible rejected boxes within one encoder/version feature space."""
    search_id = getattr(request, "search_id", None)
    if search_id == "":
        search_id = None
    task = begin_search(search_id)
    try:
        return _search_similar_rejections(request, task)
    finally:
        finish_search(task)


def _search_similar_rejections(request: Any, task) -> dict[str, Any]:
    root = Path(str(getattr(request, "input_path", "") or "")).expanduser().resolve()
    pos_raw = list(getattr(request, "positive_observation_ids", None) or [])
    neg_raw = list(getattr(request, "negative_observation_ids", None) or [])
    limit = max(1, min(1000, int(getattr(request, "limit", 200) or 200)))
    min_similarity = float(getattr(request, "min_similarity", 0.0) or 0.0)
    if not (-1.0 <= min_similarity <= 1.0):
        raise ValueError("min_similarity 必须在 -1 到 1 之间")
    include_noise = bool(getattr(request, "include_noise", True))

    pos_ids = list(dict.fromkeys(str(x).strip() for x in pos_raw if str(x).strip()))
    neg_ids = [x for x in dict.fromkeys(str(x).strip() for x in neg_raw if str(x).strip()) if x not in pos_ids]
    if not pos_ids:
        raise ValueError("请选择至少一个正例目标框")

    t0 = time.perf_counter()
    timing = {"cache_hit": False, "shared_build": False}
    index = _get_index(root, timing, task=task, lease=True)
    try:
        return _score_similar_index(
            request,
            task,
            index,
            pos_ids,
            neg_ids,
            limit,
            min_similarity,
            include_noise,
            t0,
            timing,
        )
    finally:
        _release_index(index)


def _score_similar_index(
    request: Any,
    task,
    index: _SearchIndex,
    pos_ids: list[str],
    neg_ids: list[str],
    limit: int,
    min_similarity: float,
    include_noise: bool,
    t0: float,
    timing: dict[str, Any],
) -> dict[str, Any]:
    task.check_cancelled()
    if index.legacy_ids:
        pos_ids = list(dict.fromkeys(index.legacy_ids.get(oid, oid) for oid in pos_ids))
        neg_ids = list(dict.fromkeys(index.legacy_ids.get(oid, oid) for oid in neg_ids))
        neg_ids = [oid for oid in neg_ids if oid not in pos_ids]
    scoring = time.perf_counter()
    pos_locations = [
        index.obs_to_location[oid] for oid in pos_ids if oid in index.obs_to_location
    ]
    neg_locations = [
        index.obs_to_location[oid] for oid in neg_ids if oid in index.obs_to_location
    ]
    if len(pos_locations) != len(pos_ids) or len(neg_locations) != len(neg_ids):
        if index.skipped_database_count or index.skipped_directory_count:
            unavailable = []
            if index.skipped_database_count:
                unavailable.append(f"{index.skipped_database_count} 个数据库")
            if index.skipped_directory_count:
                unavailable.append(f"{index.skipped_directory_count} 个目录")
            raise ValueError(f"有 {'、'.join(unavailable)}无法读取，部分所选样本不可用，请检查后重试")
        if not pos_locations:
            raise ValueError("所选目标框缺少已保存的视觉特征，请重新识别当前目录后再使用以例搜图")
        raise ValueError("部分正例或负例已失效或缺少视觉特征，请刷新后重新选择")

    selected_space_key = _selected_space(
        index,
        pos_locations,
        neg_locations,
        getattr(request, "classification_model_path", None),
    )
    _check_expected_space(request, selected_space_key[1], selected_space_key[2])
    group = index.spaces[selected_space_key]
    pos_idx = [local_index for space_key, local_index in pos_locations]
    neg_idx = [local_index for space_key, local_index in neg_locations]

    pos_c = _unit_vec(group.centered(pos_idx).mean(axis=0))
    if neg_idx:
        neg_c = _unit_vec(group.centered(neg_idx).mean(axis=0))
        q = _unit_vec(pos_c - np.float32(0.5) * neg_c)
        if float(np.linalg.norm(q)) <= 1e-12:
            q = pos_c
    else:
        q = pos_c
    pos_r = _unit_vec(group.e_raw[pos_idx].mean(axis=0))
    task.check_cancelled()
    score_blocks = (
        1
        if group.e_centered is not None or not len(group.obs_ids)
        else (len(group.obs_ids) + _BLOCK_ROWS - 1) // _BLOCK_ROWS
    )
    task.update("特征比对", 0, score_blocks, 0.76, "批")

    def score_progress(completed: int, total: int) -> None:
        task.update(
            "特征比对",
            completed,
            total,
            _scaled_progress(0.76, 0.92, completed, total),
            "批",
        )

    scores, raw_scores = group.score(
        q,
        pos_r,
        progress=score_progress if task.registered else None,
        check_cancelled=task.check_cancelled if task.registered else None,
    )
    task.check_cancelled()
    sorting = time.perf_counter()

    pos_set = set(pos_idx)
    neg_set = set(neg_idx)
    items: list[dict[str, Any]] = []
    for idx in pos_idx:
        items.append(
            {
                **group.meta[idx],
                "similarity": 1.0,
                "raw_similarity": float(np.clip(raw_scores[idx], -1.0, 1.0)),
                "role": "positive",
            }
        )

    task.update("排序结果", 0, len(scores), 0.92, "候选")
    order = _sorted_indices(scores)
    task.check_cancelled()
    task.update("排序结果", len(scores), len(scores), 0.96, "候选")
    rank_goal = min(limit, max(0, len(scores) - len(pos_set) - len(neg_set)))
    result_total = len(items) + rank_goal
    task.update("整理结果", len(items), result_total, 0.96, "结果框")
    added = 0
    report_step = max(1, rank_goal // 20) if rank_goal else 1
    for raw_i in order:
        task.check_cancelled()
        idx = int(raw_i)
        if idx in pos_set or idx in neg_set:
            continue
        if not include_noise and group.meta[idx]["is_noise"]:
            continue
        sim = float(np.clip(scores[idx], -1.0, 1.0))
        if sim < min_similarity:
            break
        items.append(
            {
                **group.meta[idx],
                "similarity": sim,
                "raw_similarity": float(np.clip(raw_scores[idx], -1.0, 1.0)),
                "role": "candidate",
            }
        )
        added += 1
        if task.registered and added % report_step == 0:
            task.update(
                "整理结果",
                len(items),
                result_total,
                _scaled_progress(0.96, 1.0, added, rank_goal),
                "结果框",
            )
        if added >= limit:
            break

    task.check_cancelled()
    finished = time.perf_counter()
    query_ms = (finished - t0) * 1000.0
    incompatible_feature_count = sum(
        len(candidate.obs_ids)
        for space_key, candidate in index.spaces.items()
        if space_key != selected_space_key
    )
    version, identity, _dim = selected_space_key
    result = {
        "items": items,
        "indexed_count": len(group.obs_ids),
        "missing_feature_count": index.missing_feature_count,
        "skipped_database_count": index.skipped_database_count,
        "skipped_directory_count": index.skipped_directory_count,
        "incompatible_feature_count": incompatible_feature_count,
        "feature_space": identity,
        "feature_space_version": version,
        "feature_dimension": group.dim,
        "positive_count": len(pos_idx),
        "negative_count": len(neg_idx),
        "query_ms": round(query_ms, 3),
        "build_ms": round(float(timing.get("build_ms", 0.0)), 3),
        "index_ms": round((scoring - t0) * 1000, 3),
        "score_ms": round((sorting - scoring) * 1000, 3),
        "rank_ms": round((finished - sorting) * 1000, 3),
        "cache_bytes": index.cache_bytes,
        "mapped_bytes": index.mapped_bytes,
        **timing,
    }
    task.check_cancelled()
    task.update("整理结果", len(items), len(items), 1.0, "结果框")
    return result
