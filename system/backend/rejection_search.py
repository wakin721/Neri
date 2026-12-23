"""Fast, read-only, dataset-centered full-dim cosine search across rejected DINOv3 boxes."""
from __future__ import annotations

import base64
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import ExitStack, closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import SpooledTemporaryFile
from threading import Lock
import time
from typing import Any, Mapping, Sequence

import numpy as np

from system.detection_db import get_db_path
from system.dinov3.observation_support import (
    _box_bbox,
    decode_saved_box_id,
    make_dinov3_observation_id,
)

_REJECTED_BOX_SPECIES = frozenset({"", "Unknown", "unknown", "拒识/Unknown", "拒识/unknown"})
_MAX_CACHED_ROOTS = 4
_MAX_CACHE_BYTES = 256 * 1024**2
_MAX_MAPPED_BYTES = 1024 * 1024**2
_VECTOR_BUFFER_BYTES = 32 * 1024**2
_BLOCK_ROWS = 1024
_FEATURE_SPACE_VERSION = 1
_LEGACY_FEATURE_SPACE = "legacy-v0:unversioned"
_UNIDENTIFIED_SOURCE_PREFIX = "unidentified-source-v0:"
_CACHE_LOCK = Lock()
_INDEX_CACHE: OrderedDict[str, tuple[tuple, _SearchIndex]] = OrderedDict()
_BUILDING: dict[tuple, Future] = {}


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

    def centered(self, selection):
        if self.center is None:
            return self.e_raw[selection]
        if self.e_centered is not None:
            return self.e_centered[selection]
        return _unit_rows(self.e_raw[selection] - self.center)

    def score(self, query, raw_query):
        if self.e_centered is not None:
            return self.e_centered @ query, self.e_raw @ raw_query
        scores = np.empty(len(self.obs_ids), dtype=np.float32)
        raw_scores = np.empty_like(scores)
        for start in range(0, len(scores), _BLOCK_ROWS):
            block = slice(start, start + _BLOCK_ROWS)
            scores[block] = self.centered(block) @ query
            raw_scores[block] = self.e_raw[block] @ raw_query
        return scores, raw_scores


class _SearchIndex:
    """Index all stored feature spaces without ever scoring across them."""

    def __init__(self, spaces, missing_feature_count):
        self.spaces = spaces
        self.missing_feature_count = missing_feature_count
        self.obs_ids = []
        self.meta = []
        self.obs_to_location = {}
        for space_key, group in spaces.items():
            for index, observation_id in enumerate(group.obs_ids):
                self.obs_ids.append(observation_id)
                self.meta.append(group.meta[index])
                self.obs_to_location[observation_id] = (space_key, index)
        self.obs_to_idx = {
            observation_id: index for index, observation_id in enumerate(self.obs_ids)
        }
        self.cache_bytes = sum(group.cache_bytes for group in spaces.values())
        self.mapped_bytes = sum(group.mapped_bytes for group in spaces.values())


def _matrix(buffer, count, dim):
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
        block = slice(start, start + _BLOCK_ROWS)
        raw[block] = _unit_rows(raw[block])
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


def _discover_camera_dbs(root: Path) -> list[Path]:
    resolved = root.expanduser().resolve()
    if not resolved.exists():
        raise ValueError(f"输入路径不存在: {resolved}")
    if resolved.is_file():
        db = Path(get_db_path(str(resolved.parent)))
        return [db] if db.is_file() and not db.is_symlink() else []
    found: list[Path] = []
    seen: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(resolved):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d != "__pycache__")
        folder = Path(dirpath)
        for name in filenames:
            if name.lower() != "detections.db":
                continue
            candidate = folder / name
            if candidate.is_symlink() or not candidate.is_file():
                continue
            key = os.path.normcase(str(candidate.resolve()))
            if key not in seen:
                seen.add(key)
                found.append(candidate.resolve())
    return sorted(found, key=lambda p: str(p))


def _db_stamp(db_path: Path) -> tuple:
    st = db_path.stat()
    try:
        wal = db_path.with_name(db_path.name + "-wal").stat()
    except FileNotFoundError:
        wal = None
    return (str(db_path), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns,
            (wal.st_ino, wal.st_size, wal.st_mtime_ns) if wal and wal.st_size else None)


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
    saved = record.get("fp_features")
    if not isinstance(saved, Mapping):
        return None
    descriptor = saved.get(str(box_index))
    if descriptor is None and record.get("classification_scope") == "video_track" and box.get("track_id"):
        descriptor = saved.get(f"track:{box['track_id']}")
    if not isinstance(descriptor, Mapping):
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


def _box_observation_id(file_path: Path, box_index: int, box: Mapping[str, Any]) -> str:
    explicit = str(box.get("observation_id") or "").strip()
    if explicit:
        return explicit
    candidates = box.get("候选项") or box.get("candidates")
    if isinstance(candidates, list):
        for entry in candidates:
            if isinstance(entry, Mapping):
                cid = str(entry.get("observation_id") or "").strip()
                if cid:
                    return cid
    bbox = _box_bbox(box) or [0.0, 0.0, 0.0, 0.0]
    return make_dinov3_observation_id(file_path, box_index, bbox)


def _is_sha256_token(value: str) -> bool:
    return len(value) == 64 and all(char in "0123456789abcdef" for char in value.lower())


def _encoder_space_identity(encoder_sha256: str, backend: str, encoder_weight_sha256: str) -> str:
    return (
        f"encoder-v{_FEATURE_SPACE_VERSION}:{backend}:"
        f"{encoder_sha256.lower()}:{encoder_weight_sha256.lower()}"
    )


def _feature_space_from_fingerprint(fingerprint: Any) -> tuple[int, str]:
    text = str(fingerprint or "").strip()
    if not text:
        return 0, _LEGACY_FEATURE_SPACE
    parts = [part for part in text.split(":") if part]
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


def _box_fingerprint(box: Mapping[str, Any]) -> str:
    cluster = box.get("rejection_cluster")
    fingerprint = (
        cluster.get("model_fingerprint")
        if isinstance(cluster, Mapping)
        else None
    )
    if not fingerprint:
        fingerprint = box.get("model_fingerprint")
    return str(fingerprint or "").strip()


def _observation_source(identifier: Any) -> Path | None:
    text = str(identifier or "").strip()
    if not text:
        return None
    try:
        decoded = decode_saved_box_id(text)
    except KeyError:
        return None
    return decoded[0] if decoded is not None else None


def _box_observation_source(box: Mapping[str, Any]) -> Path | None:
    source = _observation_source(box.get("observation_id"))
    if source is not None:
        return source
    candidates = box.get("候选项") or box.get("candidates")
    if isinstance(candidates, list):
        for entry in candidates:
            if not isinstance(entry, Mapping):
                continue
            source = _observation_source(entry.get("observation_id"))
            if source is not None:
                return source
    return None


def _box_feature_space(
    box: Mapping[str, Any],
    *,
    source: Any = None,
) -> tuple[int, str]:
    fingerprint = _box_fingerprint(box)
    if fingerprint:
        return _feature_space_from_fingerprint(fingerprint)
    if source is None:
        source = _box_observation_source(box)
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


def _build_index(root: Path, db_paths: list[Path]) -> _SearchIndex:
    single_file = root.is_file()
    missing_feature_count = 0
    seen_obs: set[str] = set()
    space_obs: dict[tuple[int, str, int], list[str]] = {}
    space_meta: dict[tuple[int, str, int], list[dict[str, Any]]] = {}

    with ExitStack() as stack:
        vectors: dict[tuple[int, str, int], Any] = {}
        buffered_bytes: dict[tuple[int, str, int], int] = {}
        spilled_spaces: set[tuple[int, str, int]] = set()
        buffered_total = 0
        for db_path in db_paths:
            camera_dir = db_path.parent
            camera_name = camera_dir.name
            uri = db_path.as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT d.image_filename, d.detection_json, v.is_validated "
                    "FROM detections AS d "
                    "LEFT JOIN validation AS v ON v.image_filename = d.image_filename"
                )
                for row in rows:
                    if row["is_validated"]:
                        continue
                    raw_json = row["detection_json"]
                    if not isinstance(raw_json, str):
                        continue
                    try:
                        data = json.loads(raw_json)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(data, dict) or _is_whole_image_manual(data) or data.get("sequence_pending"):
                        continue
                    boxes = data.get("检测框")
                    if not isinstance(boxes, list) or not boxes:
                        continue
                    file_path = camera_dir / str(row["image_filename"])
                    if single_file and file_path != root:
                        continue
                    for idx, box in enumerate(boxes):
                        if not isinstance(box, Mapping) or not _is_eligible_rejected_box(box):
                            continue
                        vec = _decode_box_vector(idx, box, data)
                        if vec is None:
                            missing_feature_count += 1
                            continue
                        oid = _box_observation_id(file_path, idx, box)
                        if oid in seen_obs:
                            continue
                        seen_obs.add(oid)
                        version, identity = _box_feature_space(box, source=file_path)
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
        for space_key, buffer in vectors.items():
            version, identity, dim = space_key
            group_obs = space_obs[space_key]
            raw = _matrix(buffer, len(group_obs), dim)
            spaces[space_key] = _FeatureSpaceIndex(
                version,
                identity,
                dim,
                group_obs,
                raw,
                space_meta[space_key],
            )
    return _SearchIndex(spaces, missing_feature_count)


def _get_index(root: Path, timing: dict | None = None) -> _SearchIndex:
    started = time.perf_counter()
    root_key = os.path.normcase(str(root.resolve()))
    db_paths = _discover_camera_dbs(root)
    stamps = tuple(_db_stamp(p) for p in db_paths)
    key = (root_key, stamps)
    if timing is not None:
        timing["scan_ms"] = round((time.perf_counter() - started) * 1000, 3)
    with _CACHE_LOCK:
        cached = _INDEX_CACHE.get(root_key)
        if cached and cached[0] == stamps:
            _INDEX_CACHE.move_to_end(root_key)
            if timing is not None:
                timing["cache_hit"] = True
                timing["build_ms"] = 0.0
            return cached[1]
        # Drop an out-of-date root before building its replacement. Callers
        # already scoring against the old snapshot retain their own reference.
        _INDEX_CACHE.pop(root_key, None)
        future = _BUILDING.get(key)
        owner = future is None
        if owner:
            future = _BUILDING[key] = Future()
    if not owner:
        if timing is not None:
            timing["shared_build"] = True
        wait_started = time.perf_counter()
        shared = future.result()
        if timing is not None:
            timing["build_ms"] = round((time.perf_counter() - wait_started) * 1000, 3)
        return shared

    try:
        build_started = time.perf_counter()
        index = _build_index(root, db_paths)
        if timing is not None:
            timing["build_ms"] = round((time.perf_counter() - build_started) * 1000, 3)
        if stamps != tuple(_db_stamp(p) for p in db_paths):
            raise RuntimeError("检索期间标注已变化，请重试。")
        with _CACHE_LOCK:
            if (_BUILDING.get(key) is future
                    and index.cache_bytes <= _MAX_CACHE_BYTES
                    and index.mapped_bytes <= _MAX_MAPPED_BYTES):
                _INDEX_CACHE[root_key] = (stamps, index)
                while (len(_INDEX_CACHE) > _MAX_CACHED_ROOTS
                       or sum(entry.cache_bytes for _, entry in _INDEX_CACHE.values()) > _MAX_CACHE_BYTES
                       or sum(entry.mapped_bytes for _, entry in _INDEX_CACHE.values()) > _MAX_MAPPED_BYTES):
                    _INDEX_CACHE.popitem(last=False)
        future.set_result(index)
        return index
    except BaseException as exc:
        future.set_exception(exc)
        raise
    finally:
        with _CACHE_LOCK:
            if _BUILDING.get(key) is future:
                del _BUILDING[key]


def clear_search_cache() -> None:
    with _CACHE_LOCK:
        _INDEX_CACHE.clear()
        _BUILDING.clear()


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


def validate_similar_selection(request: Any, boxes: Sequence[Mapping[str, Any]]) -> None:
    """Reject a similar-review submission spanning incompatible feature spaces."""
    selected_boxes = list(boxes or [])
    if not selected_boxes:
        raise ValueError("请选择要标注的检测框")
    observation_ids = list(getattr(request, "observation_ids", None) or [])
    if observation_ids and len(observation_ids) != len(selected_boxes):
        raise ValueError("相似检索提交列表与当前检测框不一致，请刷新后重试")

    selected_spaces: set[tuple[int, str]] = set()
    unidentified_sources: list[Path | None] = []
    for index, box in enumerate(selected_boxes):
        if not isinstance(box, Mapping):
            raise ValueError("相似检索提交包含无效检测框")
        identifier = observation_ids[index] if observation_ids else None
        source = _observation_source(identifier) if identifier else _box_observation_source(box)
        space = _box_feature_space(box, source=source)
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


def search_similar_rejections(request: Any) -> dict[str, Any]:
    """Search eligible rejected boxes within one encoder/version feature space."""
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
    index = _get_index(root, timing)
    scoring = time.perf_counter()
    pos_locations = [
        index.obs_to_location[oid] for oid in pos_ids if oid in index.obs_to_location
    ]
    if not pos_locations:
        raise ValueError("所选目标框缺少已保存的视觉特征，请重新识别当前目录后再使用以例搜图")
    neg_locations = [
        index.obs_to_location[oid] for oid in neg_ids if oid in index.obs_to_location
    ]
    if len(pos_locations) != len(pos_ids) or len(neg_locations) != len(neg_ids):
        raise ValueError("部分正例或负例已失效或缺少视觉特征，请刷新后重新选择")

    selected_space_key = _selected_space(
        index,
        pos_locations,
        neg_locations,
        getattr(request, "classification_model_path", None),
    )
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
    scores, raw_scores = group.score(q, pos_r)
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

    order = np.argsort(-scores)
    added = 0
    for raw_i in order:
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
        if added >= limit:
            break

    finished = time.perf_counter()
    query_ms = (finished - t0) * 1000.0
    incompatible_feature_count = sum(
        len(candidate.obs_ids)
        for space_key, candidate in index.spaces.items()
        if space_key != selected_space_key
    )
    version, identity, _dim = selected_space_key
    return {
        "items": items,
        "indexed_count": len(group.obs_ids),
        "missing_feature_count": index.missing_feature_count,
        "incompatible_feature_count": incompatible_feature_count,
        "feature_space": identity,
        "feature_space_version": version,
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
