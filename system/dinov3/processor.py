"""DINOv3 sequence aggregation and crop collection processor.

Collects raw embeddings and detection boxes across batch-level processing,
then performs complete-sequence temporal causal context adaptation and joint
re-classification at job completion.
"""
from __future__ import annotations

from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
import hashlib
import logging
import os
from pathlib import Path
from threading import RLock
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from system.media_identity import FileIdentity as _PhotoVersion, file_identity as _photo_file_version

from .context import (
    FastCausalHistoryIndex,
    HistoryConfig,
    camera_id_for_path,
    group_job_events,
    parse_capture_time,
)
from .observation_support import encode_review_feature, make_dinov3_observation_id
from .history_acceleration import adapt_history_for_job
from .display import model_display_name
from .video import normalized_box

logger = logging.getLogger(__name__)

SEQUENCE_STATUS_COMPLETE = "complete"
SEQUENCE_STATUS_PARTIAL = "partial"
SEQUENCE_STATUS_PENDING = "pending"
SEQUENCE_STATUS_FAILED = "failed"
_SEQUENCE_SAVE_CHUNK_SIZE = 512
_PHOTO_SOURCE_BYTES_LIMIT = 64 * 1024 * 1024
_PHOTO_HASH_POOL = ThreadPoolExecutor(
    max_workers=min(8, os.cpu_count() or 1), thread_name_prefix="neri-photo-hash",
)


def _compressed_digest(encoded: bytes) -> str:
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class _PhotoDigestTask:
    key: str
    source: bytes | None
    version: _PhotoVersion
    accept_result: bool = True
    retain_source: bool = True


def _run_photo_digest(task: _PhotoDigestTask) -> str | None:
    source = task.source
    if source is None or not task.accept_result:
        return None
    return _compressed_digest(source)


class DinoV3SequenceFinalizationError(RuntimeError):
    """Raised when a full DINOv3 sequence summary cannot be completed safely."""


class _SequenceCancelled(Exception):
    pass


@dataclass
class DinoV3CropRecord:
    image_path: str
    box_index: int
    bbox: tuple[float, float, float, float]
    detection_confidence: float
    raw_embedding: np.ndarray
    initial_prediction: Any = None
    initial_candidate: dict[str, Any] = field(default_factory=dict)
    detector_category: str | None = None
    partzoom_data: str | None = None
    sharpness: float | None = None
    image_size: tuple[int, int] | None = None


def _source_size(item, crop, frame_meta):
    """Prefer the decoded dimensions, including when resuming a photo job."""
    width = frame_meta.get("width") or getattr(item, "width", None)
    height = frame_meta.get("height") or getattr(item, "height", None)
    if width and height:
        return width, height
    if getattr(crop, "image_size", None):
        return crop.image_size
    if not frame_meta:
        # Older checkpoints predate image_size. Read only the image header.
        from PIL import Image
        try:
            with Image.open(item.path) as image:
                return image.size
        except (OSError, ValueError):
            pass
    return None, None


def _hash_image_file(source) -> str:
    file_digest = getattr(hashlib, "file_digest", None)
    if file_digest is not None:
        return file_digest(source, "sha256").hexdigest()
    digest = hashlib.sha256()
    while chunk := source.read(65536):
        digest.update(chunk)
    return digest.hexdigest()


def _image_file_digest(path: str | Path) -> str:
    """Compute the content identity for inputs without a decoded source version."""
    try:
        with open(path, "rb") as source:
            return _hash_image_file(source)
    except OSError:
        return hashlib.sha256(os.path.normcase(os.path.abspath(str(path))).encode("utf-8")).hexdigest()


def read_image_with_digest(
    path: str | Path,
    collector: DinoV3CropCollector,
    *,
    color: str = "bgr",
):
    """Decode the photo and retain its source for fingerprinting on demand."""
    import cv2

    if color not in {"bgr", "rgb"}:
        raise ValueError(f"Unsupported image color order: {color}")
    with open(path, "rb") as source:
        before = _photo_file_version(os.fstat(source.fileno()))
        encoded = source.read()
        after = _photo_file_version(os.fstat(source.fileno()))
    if not encoded or before != after or len(encoded) != after[0]:
        return None
    rgb_flag = getattr(cv2, "IMREAD_COLOR_RGB", None)
    flag = rgb_flag if color == "rgb" and rgb_flag is not None else cv2.IMREAD_COLOR
    image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), flag)
    if image is not None and color == "rgb" and rgb_flag is None:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image is not None:
        collector.record_photo_source(path, encoded, after)
    return image


class DinoV3CropCollector:
    """Deduplicating collector for crop embeddings during batch detection."""

    def __init__(self):
        # Index by photo as well as box to keep checkpointing/restore linear
        # in job size, while deduplicating OOM retries.
        self._records_by_path: dict[str, dict[int, DinoV3CropRecord]] = {}
        self._image_digests: dict[str, tuple[tuple[int, int], str]] = {}
        self._photo_versions: dict[str, _PhotoVersion] = {}
        self._photo_sources: dict[str, bytes] = {}
        self._pending_digests: dict[str, Future[str | None]] = {}
        self._digest_tasks: dict[Future[str | None], _PhotoDigestTask] = {}
        self._photo_source_bytes = 0
        self._photo_lock = RLock()
        self.review_prebuilder = None

    @staticmethod
    def _photo_key(path) -> str:
        return os.path.normcase(os.path.abspath(str(path)))

    def _settle_photo_digest(
        self,
        future: Future[str | None],
        task: _PhotoDigestTask,
        digest: str | None,
    ) -> None:
        with self._photo_lock:
            if self._digest_tasks.pop(future, None) is not task:
                return
            if self._pending_digests.get(task.key) is future:
                del self._pending_digests[task.key]
            source = task.source
            task.source = None
            if source is not None:
                self._photo_source_bytes -= len(source)
            version_matches = self._photo_versions.get(task.key) == task.version
            if digest is not None and task.accept_result and version_matches:
                self._image_digests[task.key] = (task.version[:2], digest)
            if (source is not None and task.retain_source and version_matches
                    and task.key not in self._photo_sources):
                self._photo_sources[task.key] = source
                self._photo_source_bytes += len(source)

    def _on_photo_digest_done(
        self,
        task: _PhotoDigestTask,
        future: Future[str | None],
    ) -> None:
        digest = None
        if not future.cancelled():
            try:
                digest = future.result()
            except Exception:
                logger.warning("DINOv3 photo digest failed for %s", task.key, exc_info=True)
        self._settle_photo_digest(future, task, digest)

    def record_photo_source(self, path, encoded: bytes, version: _PhotoVersion) -> None:
        key = self._photo_key(path)
        with self._photo_lock:
            if self._photo_versions.get(key) != version:
                self._image_digests.pop(key, None)
                pending = self._pending_digests.pop(key, None)
                if pending is not None:
                    task = self._digest_tasks.get(pending)
                    if task is not None:
                        task.accept_result = False
                        task.retain_source = False
                    if not pending.done():
                        pending.cancel()
            elif key in self._pending_digests:
                # The in-flight task already owns the verified bytes for this
                # version. Keeping another copy would consume the same budget
                # twice without making progress.
                task = self._digest_tasks.get(self._pending_digests[key])
                if task is not None and task.retain_source and task.source is not None:
                    return
            self._photo_versions[key] = version
            previous = self._photo_sources.pop(key, None)
            if previous is not None:
                self._photo_source_bytes -= len(previous)
            if self._photo_source_bytes + len(encoded) <= _PHOTO_SOURCE_BYTES_LIMIT:
                self._photo_sources[key] = encoded
                self._photo_source_bytes += len(encoded)
                return
            if key in self._image_digests or key in self._pending_digests:
                return
        # A prefetch must not evict compressed images still in inference. Under
        # pressure hash the incoming buffer before dropping it, outside the lock.
        # This can hash an empty photo, but never reopens it on a network share.
        digest = _compressed_digest(encoded)
        with self._photo_lock:
            if self._photo_versions.get(key) == version:
                self._image_digests[key] = (version[:2], digest)

    def prepare_photo_digests(self, paths: Iterable[str | Path]) -> None:
        """Schedule selected originals so hashing can overlap inference and saving."""
        with self._photo_lock:
            if not self._photo_sources:
                return
        seen = set()
        for path in paths:
            key = self._photo_key(path)
            if key in seen:
                continue
            seen.add(key)
            with self._photo_lock:
                if key in self._image_digests or key in self._pending_digests:
                    continue
                source = self._photo_sources.pop(key, None)
                if not source:
                    if source is not None:
                        self._photo_sources[key] = source
                    continue
                version = self._photo_versions.get(key)
                if version is None:
                    self._photo_sources[key] = source
                    continue
                task = _PhotoDigestTask(key=key, source=source, version=version)
                try:
                    future = _PHOTO_HASH_POOL.submit(_run_photo_digest, task)
                except RuntimeError:
                    self._photo_sources[key] = source
                    continue
                self._pending_digests[key] = future
                self._digest_tasks[future] = task
                future.add_done_callback(
                    lambda done, task=task: self._on_photo_digest_done(task, done)
                )

    def pop_photo_source(self, path) -> tuple[bytes, tuple[int, int]] | None:
        """Hand the original compressed bytes to review and release our reference."""
        key = self._photo_key(path)
        with self._photo_lock:
            encoded = self._photo_sources.pop(key, None)
            if encoded is not None:
                self._photo_source_bytes -= len(encoded)
                return encoded, self._photo_versions[key][:2]
            future = self._pending_digests.get(key)
            task = self._digest_tasks.get(future) if future is not None else None
            if task is not None and task.retain_source and task.source is not None:
                task.retain_source = False
                return task.source, task.version[:2]
        return None

    def release_photo_sources(self) -> None:
        with self._photo_lock:
            for encoded in self._photo_sources.values():
                self._photo_source_bytes -= len(encoded)
            self._photo_sources.clear()
            futures = []
            for future, task in list(self._digest_tasks.items()):
                task.retain_source = False
                futures.append(future)
            for future in futures:
                if not future.done():
                    future.cancel()

    def photo_source_matches(self, path, stat: os.stat_result) -> bool:
        """Validate the decode version when a checkpoint is about to commit."""
        key = self._photo_key(path)
        with self._photo_lock:
            version = self._photo_versions.get(key)
            cached = self._image_digests.get(key)
        if version is not None:
            return version == _photo_file_version(stat)
        return cached is None or cached[0] == (stat.st_size, stat.st_mtime_ns)

    def record_image_digest(self, path, digest, stamp, *, source_stat: os.stat_result | None = None) -> None:
        key = self._photo_key(path)
        with self._photo_lock:
            new_version = _photo_file_version(source_stat) if source_stat is not None else None
            pending = self._pending_digests.pop(key, None)
            if pending is not None:
                task = self._digest_tasks.get(pending)
                if task is not None:
                    task.accept_result = False
                    if new_version is not None and new_version != task.version:
                        task.retain_source = False
                if not pending.done():
                    pending.cancel()
            if source_stat is not None:
                self._photo_versions[key] = new_version
            self._image_digests[key] = (tuple(stamp), digest)

    def image_digest(self, path, stamp=None) -> str | None:
        key = self._photo_key(path)
        with self._photo_lock:
            cached = self._image_digests.get(key)
            version = self._photo_versions.get(key)
            encoded = self._photo_sources.get(key)
            future = self._pending_digests.get(key)
            task = self._digest_tasks.get(future) if future is not None else None
        if cached is None and version is None:
            return None
        if future is not None and task is not None:
            pending_version = version
            try:
                digest = future.result()
            except CancelledError:
                self._settle_photo_digest(future, task, None)
                return None
            self._settle_photo_digest(future, task, digest)
            with self._photo_lock:
                if self._photo_versions.get(key) != pending_version:
                    return None
                cached = self._image_digests.get(key)
                version = self._photo_versions.get(key)
                encoded = self._photo_sources.get(key)
        if cached is None and version is None:
            return None
        if stamp is None or version is not None:
            try:
                current_version = _photo_file_version(os.stat(path))
            except OSError:
                return None
            if version is not None and version != current_version:
                return None
            if stamp is not None and tuple(stamp) != current_version[:2]:
                return None
            stamp = current_version[:2]
        if cached is not None and cached[0] == tuple(stamp):
            return cached[1]
        if version is None:
            return None

        try:
            if encoded is not None:
                digest = _compressed_digest(encoded)
            else:
                # A caller may have explicitly released the source before saving.
                with open(path, "rb") as source:
                    if _photo_file_version(os.fstat(source.fileno())) != version:
                        return None
                    digest = _hash_image_file(source)
                    if _photo_file_version(os.fstat(source.fileno())) != version:
                        return None
            if _photo_file_version(os.stat(path)) != version:
                return None
        except OSError:
            return None
        with self._photo_lock:
            if self._photo_versions.get(key) != version:
                return None
            self._image_digests[key] = (version[:2], digest)
        return digest

    def has_photo_identity(self, path) -> bool:
        key = self._photo_key(path)
        with self._photo_lock:
            return key in self._photo_versions or key in self._image_digests

    def record_crop(self, record: DinoV3CropRecord) -> None:
        path = os.path.normcase(os.path.abspath(record.image_path))
        self._records_by_path.setdefault(path, {})[record.box_index] = record

    def discard_paths(self, paths: Iterable[str | Path]) -> None:
        """Discard any recorded crops for the given paths before batch retry."""
        targets = {os.path.normcase(os.path.abspath(str(p))) for p in paths}
        for path in targets:
            self._records_by_path.pop(path, None)

    def clear_path(self, path: str | Path) -> None:
        self.discard_paths([path])

    def record_crops(self, records: Sequence[DinoV3CropRecord]) -> None:
        for r in records:
            self.record_crop(r)

    def get_crops_for_path(self, path: str | Path) -> list[DinoV3CropRecord]:
        norm_path = os.path.normcase(os.path.abspath(str(path)))
        matching = self._records_by_path.get(norm_path, {}).values()
        return sorted(matching, key=lambda c: c.box_index)

    def get_all_crops(self) -> list[DinoV3CropRecord]:
        return [r for crops in self._records_by_path.values() for r in crops.values()]

    def clear(self) -> None:
        self._records_by_path.clear()
        with self._photo_lock:
            futures = []
            for future, task in list(self._digest_tasks.items()):
                task.accept_result = False
                task.retain_source = False
                futures.append(future)
            self._pending_digests.clear()
            self._image_digests.clear()
            self._photo_versions.clear()
            for encoded in self._photo_sources.values():
                self._photo_source_bytes -= len(encoded)
            self._photo_sources.clear()
            for future in futures:
                if not future.done():
                    future.cancel()


def _annotate_sequence_state(
    item: Any,
    *,
    status: str,
    reason: str | None = None,
    processed_count: int | None = None,
    total_count: int | None = None,
    apply_data_fn: Callable[[Any, dict[str, Any]], Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    if getattr(item, "error", None) and status in {SEQUENCE_STATUS_PENDING, SEQUENCE_STATUS_PARTIAL}:
        status = SEQUENCE_STATUS_FAILED
    complete = status == SEQUENCE_STATUS_COMPLETE
    pending = status in {SEQUENCE_STATUS_PENDING, SEQUENCE_STATUS_PARTIAL}
    data = dict(getattr(item, "detection_data", {}) or {})
    if status == SEQUENCE_STATUS_FAILED:
        data["error"] = getattr(item, "error", None)
    data["sequence_completed"] = complete
    data["sequence_pending"] = pending
    data["sequence_status"] = status
    if reason:
        data["sequence_reason"] = reason
    else:
        data.pop("sequence_reason", None)
    if processed_count is not None:
        data["sequence_processed_count"] = int(processed_count)
    if total_count is not None:
        data["sequence_total_count"] = int(total_count)

    source_boxes = data.get("检测框")
    if not isinstance(source_boxes, list):
        source_boxes = list(getattr(item, "detection_boxes", []) or [])
    boxes: list[dict[str, Any]] = []
    for raw_box in source_boxes:
        if not isinstance(raw_box, dict):
            continue
        box = dict(raw_box)
        if not complete:
            box.pop("rejection_cluster", None)
        box["sequence_pending"] = pending
        box["sequence_status"] = status
        raw_candidates = box.get("候选项")
        if isinstance(raw_candidates, list):
            candidates = []
            for raw_candidate in raw_candidates:
                if not isinstance(raw_candidate, dict):
                    continue
                candidate = dict(raw_candidate)
                candidate["sequence_pending"] = pending
                candidate["sequence_status"] = status
                candidates.append(candidate)
            box["候选项"] = candidates
        boxes.append(box)
    data["检测框"] = boxes

    if apply_data_fn is not None:
        return apply_data_fn(item, data), data
    return item.model_copy(
        update={
            "detection_boxes": boxes,
            "detection_data": data,
        }
    ), data


def mark_dinov3_sequence_incomplete(
    results: list[Any],
    *,
    reason: str,
    status: str = SEQUENCE_STATUS_PENDING,
    processed_count: int | None = None,
    total_count: int | None = None,
    input_path: Path | None = None,
    save_batch_fn: Callable[[list[tuple[Path, dict[str, Any]]], Path], None] | None = None,
    apply_data_fn: Callable[[Any, dict[str, Any]], Any] | None = None,
) -> list[Any]:
    """Mark results as intentionally incomplete without inventing a summary."""
    if status not in {SEQUENCE_STATUS_PARTIAL, SEQUENCE_STATUS_PENDING}:
        raise ValueError(f"Unsupported incomplete sequence status: {status}")
    updated_results: list[Any] = []
    payloads: list[tuple[Path, dict[str, Any]]] = []
    for item in results:
        updated_item, data = _annotate_sequence_state(
            item,
            status=status,
            reason=reason,
            processed_count=processed_count,
            total_count=total_count,
            apply_data_fn=apply_data_fn,
        )
        updated_results.append(updated_item)
        path = getattr(updated_item, "path", None)
        if path:
            payloads.append((Path(path), data))
    if save_batch_fn is not None and payloads:
        _save_in_chunks(payloads, input_path, save_batch_fn)
    return updated_results


def _save_in_chunks(
    payloads: Sequence[tuple[Path, dict[str, Any]]],
    input_path: Path | None,
    save_batch_fn: Callable[[list[tuple[Path, dict[str, Any]]], Path], None],
    progress_fn=None,
) -> None:
    if not payloads:
        return
    root = input_path or (payloads[0][0].parent if payloads else Path.cwd())
    for start in range(0, len(payloads), _SEQUENCE_SAVE_CHUNK_SIZE):
        save_batch_fn(list(payloads[start:start + _SEQUENCE_SAVE_CHUNK_SIZE]), root)
        if progress_fn is not None:
            progress_fn(min(start + _SEQUENCE_SAVE_CHUNK_SIZE, len(payloads)), len(payloads))


def ensure_dinov3_sequences_completed(results: Sequence[Any]) -> None:
    """Fail closed when any result still represents an incomplete sequence."""
    incomplete: list[str] = []
    for item in results:
        data = dict(getattr(item, "detection_data", {}) or {})
        if (
            getattr(item, "error", None)
            and data.get("sequence_status") == SEQUENCE_STATUS_FAILED
            and data.get("sequence_pending") is False
        ):
            continue
        if getattr(item, "error", None) or data.get("sequence_completed") is not True:
            incomplete.append(str(getattr(item, "path", getattr(item, "filename", "<unknown>"))))
    if incomplete:
        preview = ", ".join(incomplete[:3])
        suffix = f" (+{len(incomplete) - 3})" if len(incomplete) > 3 else ""
        raise DinoV3SequenceFinalizationError(
            f"DINOv3 sequence summary incomplete for {len(incomplete)} results: {preview}{suffix}"
        )


def _expected_detection_box_indices(item: Any) -> tuple[int, ...] | None:
    data = dict(getattr(item, "detection_data", {}) or {})
    raw_indices = data.get("detection_box_indices")
    if isinstance(raw_indices, list):
        try:
            parsed_indices = [int(index) for index in raw_indices]
        except (TypeError, ValueError):
            raise DinoV3SequenceFinalizationError(
                f"DINOv3 detection box indices are invalid for {getattr(item, 'path', '')}"
            )
        if any(index < 0 for index in parsed_indices) or len(set(parsed_indices)) != len(parsed_indices):
            raise DinoV3SequenceFinalizationError(
                f"DINOv3 detection box indices are inconsistent for {getattr(item, 'path', '')}"
            )
        indices = tuple(sorted(parsed_indices))
        raw_count = data.get("detection_box_count")
        if raw_count is not None and (
            type(raw_count) is not int
            or raw_count < 0
            or raw_count != len(indices)
        ):
            raise DinoV3SequenceFinalizationError(
                f"DINOv3 detection box count/index mismatch for {getattr(item, 'path', '')}"
            )
        return indices
    raw_count = data.get("detection_box_count")
    if type(raw_count) is int and raw_count >= 0:
        return tuple(range(raw_count))
    return None


def _has_completed_empty_detection(item: Any) -> bool:
    data = dict(getattr(item, "detection_data", {}) or {})
    boxes = data.get("检测框")
    return (
        data.get("detection_completed") is True
        and isinstance(boxes, list)
        and not boxes
        and _expected_detection_box_indices(item) == ()
    )


def _mark_completed_without_crops(
    results: list[Any],
    *,
    complete_sequence: bool,
    incomplete_reason: str,
    processed_count: int,
    total_photos: int | None,
    input_path: Path,
    save_batch_fn: Callable[[list[tuple[Path, dict[str, Any]]], Path], None] | None,
    apply_data_fn: Callable[[Any, dict[str, Any]], Any] | None,
    mutate_job: Callable[..., None] | None,
    progress_fn=None,
    model_name="联合模型",
) -> list[Any]:
    status = SEQUENCE_STATUS_COMPLETE if complete_sequence else SEQUENCE_STATUS_PARTIAL
    updated_results: list[Any] = []
    payloads: list[tuple[Path, dict[str, Any]]] = []
    for item in results:
        updated_item, data = _annotate_sequence_state(
            item,
            status=status,
            reason=None if complete_sequence else incomplete_reason,
            processed_count=None if complete_sequence else processed_count,
            total_count=None if complete_sequence else total_photos,
            apply_data_fn=apply_data_fn,
        )
        updated_results.append(updated_item)
        if getattr(updated_item, "path", None):
            payloads.append((Path(updated_item.path), data))
    if save_batch_fn is not None:
        _save_in_chunks(payloads, input_path, save_batch_fn, progress_fn=progress_fn)
    if mutate_job is not None:
        mutate_job(
            results=updated_results,
            message=(
                f"{model_name}序列聚合完成: {len(updated_results)} 张空照片已确认"
                if complete_sequence
                else f"{model_name}序列部分聚合: {len(updated_results)} 张空照片，任务仍需继续"
            ),
        )
    if complete_sequence:
        ensure_dinov3_sequences_completed(updated_results)
    return updated_results


def _rejection_event_groups(grouped_events):
    """Reuse trajectories when full directories induce the same camera partition."""
    directories = {}
    forward, reverse = {}, {}
    reusable = True
    for record in grouped_events:
        parent = Path(record["path"]).parent
        if parent not in directories:
            directories[parent] = camera_id_for_path(record["path"])
        old, new = record["camera_id"], directories[parent]
        if forward.setdefault(old, new) != new or reverse.setdefault(new, old) != old:
            reusable = False
    records = []
    for record in grouped_events:
        new = directories[Path(record["path"]).parent]
        item = {**record, "camera_id": new}
        if reusable:
            prefix = f"event:{record['camera_id']}:"
            for key in ("event_id", "track_id", "sequence_id"):
                value = record[key]
                if value.startswith(prefix):
                    item[key] = f"event:{new}:" + value[len(prefix):]
        records.append(item)
    if reusable:
        return records
    # Browsing by physical subdirectory must not dissolve a video's own
    # trajectories into missing-time frames or merge distinct clips.
    videos = [record for record in records if str(record.get("event_id", "")).startswith("video:")]
    photos = [record for record in records if not str(record.get("event_id", "")).startswith("video:")]
    return [*group_job_events(photos), *videos]


def finalize_photo_job(
    detector: Any,
    results: list[Any],
    input_path: Path,
    *,
    is_cancelled: Callable[[], bool] | None = None,
    mutate_job: Callable[..., None] | None = None,
    save_batch_fn: Callable[[list[tuple[Path, dict[str, Any]]], Path], None] | None = None,
    apply_data_fn: Callable[[Any, dict[str, Any]], Any] | None = None,
    job_id: str | None = None,
    complete_sequence: bool = True,
    incomplete_reason: str = "incomplete_job",
    total_photos: int | None = None,
    progress_fn: Callable[[str, int, int], None] | None = None,
    media_metadata: dict[str, dict[str, Any]] | None = None,
) -> list[Any]:
    """Hook called when all photo batches have finished inference.

    Groups all crops in the job into camera + 30-min events, computes frozen
    causal history context via FastCausalHistoryIndex, adapts features via Q/K
    attention, and runs a single full-sequence classifier.classify_features pass.
    Rewrites detection_data preserving rejected Unknown boxes and candidate metadata.
    """
    if complete_sequence and is_cancelled is not None and is_cancelled():
        logger.info("DINOv3 job cancelled before finalization; skipping final sequence aggregation")
        return results

    processed_count = len(results)
    partial_status = SEQUENCE_STATUS_PARTIAL
    classifier = getattr(detector, "dinov3_classifier", None)
    if classifier is None:
        classifier = getattr(detector, "dino_classifier", None)
    model_name = model_display_name({"display_name": getattr(classifier, "display_name", None)})
    if classifier is None or getattr(classifier, "backend", None) != "dinov3":
        if complete_sequence:
            raise DinoV3SequenceFinalizationError("DINOv3 classifier is unavailable")
        return mark_dinov3_sequence_incomplete(
            results,
            reason=incomplete_reason,
            processed_count=processed_count,
            total_count=total_photos,
            input_path=input_path,
            save_batch_fn=save_batch_fn,
            apply_data_fn=apply_data_fn,
        )

    collector: DinoV3CropCollector | None = getattr(detector, "_dinov3_collector", None)
    if collector is None or not hasattr(collector, "get_crops_for_path"):
        if complete_sequence:
            raise DinoV3SequenceFinalizationError("DINOv3 crop collector is unavailable")
        return mark_dinov3_sequence_incomplete(
            results,
            reason=incomplete_reason,
            processed_count=processed_count,
            total_count=total_photos,
            input_path=input_path,
            save_batch_fn=save_batch_fn,
            apply_data_fn=apply_data_fn,
        )

    summary_started = time.perf_counter()
    stage_started = summary_started
    current_stage = None

    def log_stage():
        if current_stage is not None:
            logger.info("DINOv3 sequence timing: job=%s stage=%s elapsed=%.3fs",
                        job_id or "", current_stage, time.perf_counter() - stage_started)

    def report(stage, done=0, total=0):
        nonlocal current_stage, stage_started
        if media_metadata:
            stage = stage.replace("照片", "媒体")
        if stage != current_stage:
            log_stage()
            current_stage, stage_started = stage, time.perf_counter()
        if complete_sequence and is_cancelled is not None and is_cancelled():
            raise _SequenceCancelled()
        if progress_fn is not None:
            progress_fn(stage, done, total)
        if complete_sequence and is_cancelled is not None and is_cancelled():
            raise _SequenceCancelled()

    try:
        report("校验照片特征", 0, len(results))
        failed_items = [item for item in results if getattr(item, "error", None)]
        if failed_items:
            # A bad source file has no embedding to aggregate. Keep its error
            # visible while completing the full available sequence of valid photos.
            valid_items = [item for item in results if not getattr(item, "error", None)]
            completed_valid = (
                finalize_photo_job(
                    detector, valid_items, input_path,
                    is_cancelled=is_cancelled, save_batch_fn=save_batch_fn,
                    apply_data_fn=apply_data_fn, job_id=job_id,
                    complete_sequence=complete_sequence,
                    incomplete_reason=incomplete_reason, total_photos=total_photos,
                    progress_fn=progress_fn,
                    media_metadata=media_metadata,
                )
                if valid_items else []
            )
            if complete_sequence and is_cancelled is not None and is_cancelled():
                completed_by_path = {str(item.path): item for item in completed_valid}
                return [completed_by_path.get(str(item.path), item) for item in results]
            failed_results = []
            failed_payloads = []
            for item in failed_items:
                updated, data = _annotate_sequence_state(
                    item, status=SEQUENCE_STATUS_FAILED, reason="file_error",
                    apply_data_fn=apply_data_fn,
                )
                failed_results.append(updated)
                failed_payloads.append((Path(item.path), data))
            if complete_sequence and is_cancelled is not None and is_cancelled():
                by_path = {str(item.path): item for item in [*completed_valid, *failed_results]}
                return [by_path[str(item.path)] for item in results]
            if save_batch_fn is not None:
                _save_in_chunks(failed_payloads, input_path, save_batch_fn)
            by_path = {str(item.path): item for item in [*completed_valid, *failed_results]}
            updated_results = [by_path[str(item.path)] for item in results]
            if complete_sequence and not (is_cancelled and is_cancelled()):
                ensure_dinov3_sequences_completed(updated_results)
            if mutate_job is not None:
                mutate_job(results=updated_results)
            return updated_results

        crop_items: list[tuple[Any, DinoV3CropRecord]] = []
        crops_by_path: dict[str, list[DinoV3CropRecord]] = {}
        for item in results:
            item_path = getattr(item, "path", None)
            if not item_path:
                continue
            crops = collector.get_crops_for_path(item_path)
            path_key = os.path.normcase(os.path.abspath(str(item_path)))
            crops_by_path[path_key] = crops
            for crop in crops:
                crop_items.append((item, crop))

        for photo_index, item in enumerate(results):
            item_path = getattr(item, "path", None)
            if not item_path:
                continue
            path_key = os.path.normcase(os.path.abspath(str(item_path)))
            crops = crops_by_path.get(path_key, [])
            data = dict(getattr(item, "detection_data", {}) or {})
            if data.get("detection_completed") is False:
                raise DinoV3SequenceFinalizationError(
                    f"DINOv3 detection output is incomplete for {item_path}"
                )
            expected_indices = _expected_detection_box_indices(item)
            actual_indices = tuple(sorted(crop.box_index for crop in crops))
            if expected_indices is not None and actual_indices != expected_indices:
                raise DinoV3SequenceFinalizationError(
                    "DINOv3 crop collection is incomplete for "
                    f"{item_path}: expected box indices {list(expected_indices)}, "
                    f"collected {list(actual_indices)}"
                )
            if not crops and not _has_completed_empty_detection(item):
                raise DinoV3SequenceFinalizationError(
                    "DINOv3 sequence summary requires completed detection output for empty photo: "
                    f"{item_path}"
                )
            report("校验照片特征", photo_index + 1, len(results))

        if not crop_items:
            logger.info(
                "DINOv3 finalization found no crops across %d successfully completed empty photos",
                len(results),
            )
            report("写入序列结果", 0, len(results))
            updated = _mark_completed_without_crops(
                results,
                complete_sequence=complete_sequence,
                incomplete_reason=incomplete_reason,
                processed_count=processed_count,
                total_photos=total_photos,
                input_path=input_path,
                save_batch_fn=save_batch_fn,
                apply_data_fn=apply_data_fn,
                mutate_job=mutate_job,
                progress_fn=lambda done, total: report("写入序列结果", done, total),
                model_name=model_name,
            )
            report("写入序列结果", len(results), len(results))
            return updated

        logger.info("DINOv3 finalization starting: %d total crops across %d photos", len(crop_items), len(results))

        # Precompute file SHA-256 digests for unique images for true content deduplication
        image_digests: dict[str, str] = {}
        digest_paths = dict.fromkeys(str(item.path) for item, _ in crop_items)
        digest_total = len(digest_paths)
        report("计算照片指纹", 0, digest_total)
        collector.prepare_photo_digests(
            p for p in digest_paths if not (media_metadata or {}).get(p, {}).get("content_digest")
        )
        for p in digest_paths:
            context = (media_metadata or {}).get(p, {})
            digest = context.get("content_digest") or collector.image_digest(p)
            if digest is None and collector.has_photo_identity(p):
                raise DinoV3SequenceFinalizationError(f"无法验证照片源内容，请重新处理：{p}")
            image_digests[p] = digest or _image_file_digest(p)
            report("计算照片指纹", len(image_digests), digest_total)

        dual_evidence = getattr(classifier, "uses_dual_evidence", False) is True
        # Prepare metadata for event grouping
        event_input_records: list[dict[str, Any]] = []
        photo_context: dict[str, tuple[str, Any]] = {}
        source_sizes = {}
        for crop_idx, (item, crop) in enumerate(crop_items):
            path_str = str(item.path)
            if path_str not in photo_context:
                # Resolve each source once: file symlinks in a shared parent
                # can still resolve into different camera directories.
                source_path = (media_metadata or {}).get(path_str, {}).get("source_path", path_str)
                photo_context[path_str] = (
                    camera_id_for_path(source_path, root=None if dual_evidence else input_path),
                    parse_capture_time(getattr(item, "date_taken", None)),
                )
            cam_id, date_taken = photo_context[path_str]
            content_hash = f"{image_digests[path_str]}:{crop.box_index}"
            frame_meta = (media_metadata or {}).get(path_str, {})
            if path_str not in source_sizes:
                source_sizes[path_str] = _source_size(item, crop, frame_meta)
            width, height = source_sizes[path_str]
            photo_data = getattr(item, "detection_data", None) or {}
            # Compare positions across native still-photo and movie resolutions.
            boundary_box = normalized_box(crop.bbox, width, height)
            event_input_records.append(
                {
                    "crop_idx": crop_idx,
                    "box_index": int(crop.box_index),
                    "bbox": list(crop.bbox),
                    "width": width,
                    "height": height,
                    "burst_id": photo_data.get("burst_id") or photo_data.get("burst_group_id"),
                    "normalized_box": boundary_box,
                    "sample_order": frame_meta.get("sample_order",0),
                    "raw_embedding": crop.raw_embedding,
                    "detector_category": crop.detector_category,
                    "path": path_str,
                    "camera_id": cam_id,
                    "date_taken": date_taken,
                    "content_hash": content_hash,
                    "content_id": content_hash,
                }
            )

        report("划分事件与目标轨迹")
        if media_metadata:
            from .video import group_video_trajectories
            grouped_events = group_job_events([
                record for record in event_input_records if record["path"] not in media_metadata
            ], gap_seconds=1800)
            video_records = {}
            for record in event_input_records:
                context = media_metadata.get(record["path"])
                if context is not None:
                    video_records.setdefault(context["source_path"], []).append({
                        **record, "frame_seconds": context["timestamp"],
                    })
            for source, records in video_records.items():
                grouped_events.extend(group_video_trajectories(records, source))
        else:
            grouped_events = group_job_events(event_input_records, gap_seconds=1800)
        by_crop_idx = {g["crop_idx"]: g for g in grouped_events}

        def observation_id(item, crop):
            context = (media_metadata or {}).get(str(item.path), {})
            source = context.get("source_path", item.path)
            index = context.get("observation_indices", {}).get(crop.box_index, crop.box_index)
            return make_dinov3_observation_id(source, index, crop.bbox)

        history_records: list[dict[str, Any]] = []
        track_sequence_ids: list[str] = []
        for crop_idx in range(len(crop_items)):
            g = by_crop_idx[crop_idx]
            event_id = str(g.get("event_id", g["sequence_id"]))
            track_id = str(g.get("track_id", g["sequence_id"]))
            track_sequence_ids.append(track_id)
            history_records.append(
                {
                    "camera_id": g["camera_id"],
                    "seq_id": event_id,
                    "datetime": g.get("datetime"),
                    "content_hash": g["content_hash"],
                    "content_id": (
                        f"video-track:{media_metadata[str(crop_items[crop_idx][0].path)]['source_path']}:{track_id}"
                        if media_metadata and str(crop_items[crop_idx][0].path) in media_metadata
                        else g["content_hash"]
                    ),
                }
            )

        if complete_sequence and is_cancelled is not None and is_cancelled():
            return results

        # Stack raw embeddings preserving source precision
        raw_features = np.stack([crop.raw_embedding for _, crop in crop_items], axis=0)
        adapted_features = None
        photo_links = {}
        if not dual_evidence:
            # Build causal history index
            config = HistoryConfig(days=7.0, max_history=64, short_term=0, seed=20261105)
            report("构建因果历史", 0, len(history_records))
            eligible_history = [i for i, (item, _) in enumerate(crop_items)
                                if (media_metadata or {}).get(str(item.path), {}).get("reference_source") != "burst_group"]
            history_partition = [{**record, "camera_id": (
                f"{record['camera_id']}#detector:{crop_items[i][1].detector_category}"
                if crop_items[i][1].detector_category is not None else record["camera_id"]
            )} for i, record in enumerate(history_records)]
            history_index = FastCausalHistoryIndex(
                history_partition, config=config,
                **({"candidate_indices": eligible_history} if media_metadata else {}),
            )
            history = np.full((len(history_records), config.max_history), -1, dtype=np.int64)
            for start in range(0, len(history_records), 256):
                end = min(start + 256, len(history_records))
                history[start:end] = history_index.build(range(start, end)).indices
                report("构建因果历史", end, len(history_records))

            if media_metadata and getattr(classifier, "uses_partzoom", False) is True:
                from .photo_video_match import photo_video_links
                photo_links = photo_video_links(grouped_events, media_metadata)
                for i, track in enumerate(track_sequence_ids):
                    if track in photo_links:
                        # Direct support already includes this burst.
                        history[i, np.isin(history[i], photo_links[track]["indices"])] = -1

            report("整合历史特征", 0, len(raw_features))
            encoder_device = getattr(getattr(classifier, "encoder", None), "device", None)
            adapted_features = adapt_history_for_job(
                raw_features, history, temperature=0.1, alpha=0.1,
                device=encoder_device if isinstance(encoder_device, str) else None,
                progress_fn=lambda done, total: report("整合历史特征", done, total),
            )

        camera_ids = [r["camera_id"] for r in history_records]
        sequence_ids = track_sequence_ids
        content_ids = [r["content_hash"] for r in history_records]

        if complete_sequence and is_cancelled is not None and is_cancelled():
            return results

        try:
            from threadpoolctl import threadpool_limits
            t_ctx = threadpool_limits(limits=4)
        except Exception:
            t_ctx = nullcontext()

        report("全序列分类")
        extra = {}
        from .evidence import track_completeness
        completeness = track_completeness(event_input_records, camera_ids, sequence_ids)
        if completeness is not None:
            extra["evidence_weights"] = completeness
        if dual_evidence:
            extra.update(
                sharpness=[crop.sharpness for _, crop in crop_items],
                capture_times=[record["datetime"] for record in history_records],
                event_ids=[record["seq_id"] for record in history_records],
                frame_order=[(by_crop_idx[i].get("sample_order", 0),
                              str(item.path), crop.box_index)
                             for i, (item, crop) in enumerate(crop_items)],
                history_eligible=[
                    crop.detector_category not in {"person", "vehicle"}
                    and (media_metadata or {}).get(str(item.path), {}).get("reference_source") != "burst_group"
                    for item, crop in crop_items
                ],
            )
        elif getattr(classifier, "uses_partzoom", False) is True:
            from .partzoom import restore_views
            extra["part_views"] = restore_views([crop for _,crop in crop_items])
            if photo_links:
                extra["photo_links"] = photo_links
        with t_ctx:
            predictions = classifier.classify_features(
                raw_features, camera_ids=camera_ids, sequence_ids=sequence_ids,
                content_ids=content_ids, site_ids=camera_ids, adapted_features=adapted_features, **extra,
            )

        # Check cancellation immediately after classification before writing DB
        if complete_sequence and is_cancelled is not None and is_cancelled():
            logger.info("DINOv3 job cancelled after classification; skipping DB writes")
            return results

        if len(predictions) != len(crop_items):
            raise RuntimeError(
                f"DINOv3 classifier returned {len(predictions)} predictions for {len(crop_items)} crops"
            )

        # One fit across the entire task, after final sequence decisions. Use
        # raw crop features and individual tracks even for experiment_full.
        rejection_clusters = {}
        if complete_sequence:
            report("聚类拒识目标")
            from .rejection_clustering import (
                ClusteringCancelled, cluster_rejections, failed_rejections,
            )
            rejected = [i for i, pred in enumerate(predictions) if not bool(pred.accepted)
                        and crop_items[i][1].detector_category not in {"person", "vehicle"}]
            rejected_ids = [observation_id(*crop_items[i]) for i in rejected]
            fingerprint = getattr(classifier, "model_fingerprint", None)
            if not isinstance(fingerprint, str):
                fingerprint = ""
            try:
                # Directory proxies for clustering must not depend on which
                # selected input root happened to be listed first. Keep the
                # original classifier context/gates unchanged; regroup target
                # tracks using full source directories for this browsing step.
                cluster_groups = _rejection_event_groups(grouped_events) if rejected else []
                cluster_by_crop = {g["crop_idx"]: g for g in cluster_groups}
                rejection_clusters = cluster_rejections(
                    raw_features[rejected], rejected_ids,
                    [cluster_by_crop[i]["camera_id"] for i in rejected],
                    [cluster_by_crop[i]["track_id"] for i in rejected],
                    [f"{image_digests[str(crop_items[i][0].path)]}:"
                     f"{tuple(float(v) for v in crop_items[i][1].bbox)}" for i in rejected],
                    model_fingerprint=fingerprint, scope_id=job_id or "",
                    is_cancelled=is_cancelled,
                    predicted_species=[str(getattr(predictions[i], "best_known_species", "") or "") for i in rejected],
                    **({"part_views":tuple(v[rejected] for v in extra["part_views"])} if "part_views" in extra else {}),
                )
            except ClusteringCancelled:
                return results
            except Exception:
                logger.exception("HDBSCAN rejection clustering failed; preserving sequence decisions")
                rejection_clusters = failed_rejections(
                    rejected_ids, model_fingerprint=fingerprint, scope_id=job_id or "")
            if is_cancelled is not None and is_cancelled():
                return results

        from .review_quality import review_quality
        review_metrics = review_quality(
            raw_features,
            (crop.sharpness for _, crop in crop_items),
            [(camera_ids[i], history_records[i]["seq_id"], track) if track else None
             for i, track in enumerate(track_sequence_ids)],
        )

        # Map predictions back by (path_key, box_index)
        final_preds_by_path: dict[str, dict[int, tuple[DinoV3CropRecord, Any, dict[str, Any]]]] = {}
        for crop_idx, ((item, crop), pred) in enumerate(zip(crop_items, predictions)):
            key = os.path.normcase(os.path.abspath(str(item.path)))
            final_preds_by_path.setdefault(key, {})[crop.box_index] = (
                crop,
                pred,
                {**by_crop_idx[crop_idx], "review_metrics": review_metrics[crop_idx]},
            )

        updated_results: list[Any] = []
        detections_to_save: list[tuple[Path, dict[str, Any]]] = []

        report("生成序列结果", 0, len(results))
        for item in results:
            key = os.path.normcase(os.path.abspath(str(item.path)))
            item_preds = final_preds_by_path.get(key)
            if not item_preds:
                expected_indices = _expected_detection_box_indices(item)
                if expected_indices != () or not _has_completed_empty_detection(item):
                    raise DinoV3SequenceFinalizationError(
                        f"DINOv3 crop collection is incomplete or detection is unconfirmed for {item.path}"
                    )
                updated_item, existing_data = _annotate_sequence_state(
                    item,
                    status=SEQUENCE_STATUS_COMPLETE if complete_sequence else partial_status,
                    reason=None if complete_sequence else incomplete_reason,
                    processed_count=None if complete_sequence else processed_count,
                    total_count=None if complete_sequence else total_photos,
                    apply_data_fn=apply_data_fn,
                )
                updated_results.append(updated_item)
                detections_to_save.append((Path(item.path), existing_data))
                report("生成序列结果", len(updated_results), len(results))
                continue

            new_boxes: list[dict[str, Any]] = []
            review_features = {}
            species_counts: dict[str, int] = {}
            confidences: list[float] = []

            for box_index in sorted(item_preds.keys()):
                crop, pred, group_meta = item_preds[box_index]
                if crop.detector_category in {"person", "vehicle"}:
                    from .detection_categories import detector_category_box
                    box_dict = detector_category_box(
                        crop.detector_category, crop.detection_confidence, crop.bbox,
                        observation_id=observation_id(item, crop), track_id=group_meta["track_id"],
                        event_id=group_meta["event_id"], complete=complete_sequence,
                    )
                    new_boxes.append(box_dict)
                    species_counts[box_dict["物种"]] = species_counts.get(box_dict["物种"], 0) + 1
                    confidences.append(crop.detection_confidence)
                    continue
                accepted = bool(pred.accepted)
                best_known = str(pred.best_known_species)
                box_name = best_known if accepted else "Unknown"
                box_conf = float(pred.confidence)
                box_known_score = float(
                    pred.box_known_score
                    if getattr(pred, "box_known_score", None) is not None
                    else pred.known_score
                )
                box_threshold = float(
                    pred.box_threshold
                    if getattr(pred, "box_threshold", None) is not None
                    else pred.threshold
                )
                box_accepted = bool(
                    pred.box_accepted
                    if getattr(pred, "box_accepted", None) is not None
                    else accepted
                )
                box_confidence = float(
                    pred.box_confidence
                    if getattr(pred, "box_confidence", None) is not None
                    else box_conf
                )
                gate_mode = getattr(pred, "gate_mode", "box_and_sequence")
                inference_recipe = getattr(pred, "inference_recipe", "production_dual")
                if gate_mode == "sequence":
                    box_known_score = box_threshold = box_accepted = box_confidence = None
                sequence_known_score = float(
                    pred.sequence_known_score
                    if getattr(pred, "sequence_known_score", None) is not None
                    else pred.known_score
                )
                sequence_threshold = float(
                    pred.sequence_threshold
                    if getattr(pred, "sequence_threshold", None) is not None
                    else pred.threshold
                )
                sequence_accepted = bool(
                    pred.sequence_accepted
                    if getattr(pred, "sequence_accepted", None) is not None
                    else accepted
                )
                sequence_confidence = float(
                    pred.sequence_confidence
                    if getattr(pred, "sequence_confidence", None) is not None
                    else box_conf
                )
                raw_ridge_score = float(
                    pred.raw_ridge_score
                    if getattr(pred, "raw_ridge_score", None) is not None
                    else pred.ridge_score
                )
                within_margin = (
                    float(pred.within_margin)
                    if getattr(pred, "within_margin", None) is not None
                    else None
                )
                whitened_norm = (
                    float(pred.whitened_norm)
                    if getattr(pred, "whitened_norm", None) is not None
                    else None
                )
                track_id = str(
                    getattr(pred, "track_id", None)
                    or group_meta.get("track_id")
                    or group_meta.get("sequence_id")
                    or ""
                )
                event_id = str(
                    group_meta.get("event_id")
                    or group_meta.get("sequence_id")
                    or ""
                )
                obs_id = observation_id(item, crop)

                candidate = pred.as_candidate(detection_confidence=crop.detection_confidence)
                candidate.update(group_meta["review_metrics"])
                candidate["observation_id"] = obs_id
                candidate["sequence_pending"] = not complete_sequence
                candidate["sequence_status"] = (
                    SEQUENCE_STATUS_COMPLETE if complete_sequence else partial_status
                )
                if not accepted:
                    candidate["name"] = "Unknown"
                candidate["best_known_species"] = best_known
                candidate["predicted_species"] = best_known
                candidate["accepted"] = accepted
                candidate["gate_mode"] = gate_mode
                candidate["inference_recipe"] = inference_recipe
                candidate["known_score"] = float(pred.known_score)
                candidate["threshold"] = float(pred.threshold)
                candidate["score_threshold"] = float(pred.threshold)
                candidate["box_known_score"] = box_known_score
                candidate["box_threshold"] = box_threshold
                candidate["box_accepted"] = box_accepted
                candidate["box_confidence"] = box_confidence
                candidate["sequence_known_score"] = sequence_known_score
                candidate["sequence_threshold"] = sequence_threshold
                candidate["sequence_accepted"] = sequence_accepted
                candidate["sequence_confidence"] = sequence_confidence
                candidate["ridge_score"] = float(pred.ridge_score)
                candidate["raw_ridge_score"] = raw_ridge_score
                candidate["within_score"] = float(pred.within_score)
                if within_margin is not None:
                    candidate["within_margin"] = within_margin
                if whitened_norm is not None:
                    candidate["whitened_norm"] = whitened_norm
                if track_id:
                    candidate["track_id"] = track_id
                if event_id:
                    candidate["event_id"] = event_id

                # Format candidate list for inspection
                cand_list = [candidate]
                if hasattr(pred, "candidates") and pred.candidates:
                    for c in pred.candidates:
                        if isinstance(c, dict):
                            cand_list.append(dict(c))

                box_dict = {
                    "物种": box_name,
                    "置信度": box_conf,
                    "边界框": list(crop.bbox),
                    "候选项": cand_list,
                    "observation_id": obs_id,
                    "accepted": accepted,
                    "gate_mode": gate_mode,
                    "inference_recipe": inference_recipe,
                    "confidence_kind": getattr(pred, "confidence_kind", "sigmoid_gate_margin"),
                    "frame_classification_score": getattr(pred, "frame_classification_score", None),
                    "frame_classification_margin": getattr(pred, "frame_classification_margin", None),
                    "frame_classification_confidence": (
                        box_conf if getattr(pred, "confidence_kind", "") == "sigmoid_frame_class_margin" else None
                    ),
                    "known_score": float(pred.known_score),
                    "threshold": float(pred.threshold),
                    "box_known_score": box_known_score,
                    "box_threshold": box_threshold,
                    "box_accepted": box_accepted,
                    "box_confidence": box_confidence,
                    "sequence_known_score": sequence_known_score,
                    "sequence_threshold": sequence_threshold,
                    "sequence_accepted": sequence_accepted,
                    "sequence_confidence": sequence_confidence,
                    "ridge_score": float(pred.ridge_score),
                    "raw_ridge_score": raw_ridge_score,
                    "within_score": float(pred.within_score),
                    "raw_det_conf": float(crop.detection_confidence),
                    "best_known_species": best_known,
                    "sequence_pending": not complete_sequence,
                    "sequence_status": (
                        SEQUENCE_STATUS_COMPLETE if complete_sequence else partial_status
                    ),
                }
                for key in ("compatibility_evidence", "discrimination_evidence", "trust_score", "top3_cosine"):
                    if key in candidate:
                        box_dict[key] = candidate[key]
                if within_margin is not None:
                    box_dict["within_margin"] = within_margin
                if whitened_norm is not None:
                    box_dict["whitened_norm"] = whitened_norm
                if track_id:
                    box_dict["track_id"] = track_id
                    if track_id in photo_links:
                        link = photo_links[track_id]
                        support = {k: v for k, v in link.items() if k != "indices"}
                        names = sorted({predictions[j].best_known_species for j in link["indices"] if predictions[j].accepted})
                        support.update(photo_species=names, review_recommended=bool(names and
                                       (not accepted or names != [box_name])))
                        box_dict["photo_track_support"] = support
                        candidate["photo_track_support"] = support
                if event_id:
                    box_dict["event_id"] = event_id
                if not accepted and obs_id in rejection_clusters:
                    box_dict["rejection_cluster"] = rejection_clusters[obs_id]
                # Photos also need accepted crops for camera-level review.
                # For video, retain only rejected crops after the job cache expires.
                if complete_sequence and (not accepted or str(item.path) not in (media_metadata or {})):
                    feature = encode_review_feature(crop.raw_embedding, crop.bbox)
                    if feature is not None:
                        review_features[str(len(new_boxes))] = feature
                new_boxes.append(box_dict)
                species_counts[box_name] = species_counts.get(box_name, 0) + 1
                confidences.append(box_conf)

            min_conf_str = f"{min(confidences):.3f}" if confidences else None
            species_str = ",".join(species_counts.keys()) if species_counts else "无"
            count_str = ",".join(str(species_counts[k]) for k in species_counts) if species_counts else "0"

            existing_data = dict(getattr(item, "detection_data", {}) or {})
            existing_data.pop("fp_features", None)
            if review_features:
                existing_data["fp_features"] = review_features
            existing_data.update(
                {
                    "物种名称": species_str,
                    "物种数量": count_str,
                    "最低置信度": min_conf_str,
                    "检测框": new_boxes,
                    "sequence_completed": complete_sequence,
                    "sequence_pending": not complete_sequence,
                    "sequence_status": (
                        SEQUENCE_STATUS_COMPLETE if complete_sequence else partial_status
                    ),
                    "confidence_priority": existing_data.get("confidence_priority", "classification"),
                }
            )
            if complete_sequence:
                existing_data.pop("sequence_reason", None)
                existing_data.pop("sequence_processed_count", None)
                existing_data.pop("sequence_total_count", None)
            else:
                existing_data["sequence_reason"] = incomplete_reason
                existing_data["sequence_processed_count"] = processed_count
                if total_photos is not None:
                    existing_data["sequence_total_count"] = int(total_photos)

            if apply_data_fn is not None:
                updated_item = apply_data_fn(item, existing_data)
            else:
                updated_item = item.model_copy(
                    update={
                        "species": list(species_counts.keys()),
                        "confidence": min(confidences) if confidences else None,
                        "detection_boxes": new_boxes,
                        "detection_data": existing_data,
                    }
                )

            updated_results.append(updated_item)
            detections_to_save.append((Path(item.path), existing_data))
            report("生成序列结果", len(updated_results), len(results))

        if save_batch_fn is not None and detections_to_save:
            report("写入序列结果", 0, len(detections_to_save))
            _save_in_chunks(
                detections_to_save, input_path, save_batch_fn,
                progress_fn=lambda done, total: report("写入序列结果", done, total),
            )

        if mutate_job is not None:
            mutate_job(
                results=updated_results,
                message=(
                    f"{model_name}序列聚合完成: {len(updated_results)} 张照片已确认"
                    if complete_sequence
                    else f"{model_name}序列部分聚合: {len(updated_results)} 张照片，任务仍需继续"
                ),
            )

        logger.info(
            "DINOv3 %s finalization completed: %d items updated",
            "full" if complete_sequence else "partial",
            len(updated_results),
        )
        if complete_sequence:
            ensure_dinov3_sequences_completed(updated_results)
        return updated_results
    except _SequenceCancelled:
        return results
    finally:
        log_stage()
        logger.info("DINOv3 sequence timing: job=%s total=%.3fs",
                    job_id or "", time.perf_counter() - summary_started)
        collector.clear()
