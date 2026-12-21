"""Processing services used by the FastAPI application.

The service intentionally reuses the existing Neri domain modules instead of
forking the detection logic.  Lightweight metadata indexing is available by
default; YOLO inference can be enabled per job when the runtime has the model
and ML dependencies installed.
"""

from __future__ import annotations

import csv
import gc
import importlib.util
import json
import logging
import os
import re
import shutil
import sqlite3
import stat
import threading
import time
import uuid
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from system.config import SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_VIDEO_EXTENSIONS, XPU_ENABLED
from system.dinov3.observation_support import (
    is_dinov3_box_mapping, make_dinov3_observation_id, make_local_box_id,
)
from system.dinov3.display import model_display_name
from system.metadata_extractor import ImageMetadataExtractor
from system.utils import resource_path
from .preview_fast import load_media_indexes
from .inference_batching import InferenceBatcher, prefetched_path_batches
from .acceleration import backend_summary, resolve_request
from system.dinov3.tensorrt_video import ENGINE_MAX_BATCH, backend_metadata, configure_detector
from system.host_memory import HostMemoryPressure, is_host_memory_error

from .models import (
    CreateJobRequest,
    DetectionItem,
    JobState,
    JobSummary,
    ModelClassInfo,
    ModelInfo,
    ValidationBatchMarkRequest,
    ValidationExportRequest,
    ValidationExportResponse,
    ValidationMarkRequest,
)

logger = logging.getLogger(__name__)


class MediaStorageError(RuntimeError):
    """Storage access failed; do not mark an unread or unsaved batch complete."""

    def __init__(self, path: str | Path, operation: str, cause: Exception):
        super().__init__(
            f"{operation}失败：{path}。存储设备或文件夹暂不可访问，请检查磁盘连接、读写权限及可用空间。"
            f"恢复访问后可继续任务。原始错误：{cause}"
        )


class _LazyVideoItems:
    """Read metadata when a decoded video first reaches inference, not all upfront."""

    def __init__(self, paths, build):
        self.paths = paths
        self.build = build
        self.cache = {}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if index not in self.cache:
            self.cache[index] = self.build(self.paths[index])
        return self.cache[index]


def _checked_media_file(path: Path) -> bool:
    # Unlike is_file on newer Python versions, do not suppress device errors.
    try:
        return stat.S_ISREG(path.stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as exc:
        raise MediaStorageError(path, "读取媒体文件", exc) from exc


_BATCH_LOG_RETENTION = 5
_BATCH_LOGGER_NAMES = (
    __name__, "system.image_processor", "system.dino.image_processor",
    "system.backend.inference_batching",
    "system.backend.job_state_store",
    "system.dinov3",
    "system.adaptive_batch",
)


class _BatchLogSession:
    def __init__(
        self,
        path: Path,
        handler: logging.FileHandler,
        logger_levels: list[tuple[logging.Logger, int]],
    ) -> None:
        self.path = path
        self._handler = handler
        self._logger_levels = logger_levels
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for target_logger, previous_level in self._logger_levels:
            try:
                target_logger.removeHandler(self._handler)
                target_logger.setLevel(previous_level)
            except Exception:
                pass
        try:
            self._handler.flush()
        except Exception:
            pass
        try:
            self._handler.close()
        except Exception:
            pass


def batch_log_directory() -> Path:
    return Path(__file__).resolve().parents[2] / "logs" / "batch"


def _start_batch_log_session(
    job_id: str,
    *,
    log_dir: Path | None = None,
    retention: int = _BATCH_LOG_RETENTION,
) -> _BatchLogSession | None:
    target_dir = log_dir or batch_log_directory()
    handler: logging.FileHandler | None = None
    logger_levels: list[tuple[logging.Logger, int]] = []
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_job_id = re.sub(r"[^A-Za-z0-9_-]+", "_", job_id)[:32] or "unknown"
        log_path = target_dir / f"batch_{timestamp}_{safe_job_id}.log"
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setLevel(logging.INFO)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s.%(msecs)03d %(levelname)s "
                "[%(threadName)s] %(name)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )

        for logger_name in _BATCH_LOGGER_NAMES:
            target_logger = logging.getLogger(logger_name)
            logger_levels.append((target_logger, target_logger.level))
            target_logger.setLevel(logging.INFO)
            target_logger.addHandler(handler)

        session = _BatchLogSession(log_path, handler, logger_levels)
        _prune_batch_logs(
            target_dir,
            protected_path=log_path,
            retention=max(1, int(retention)),
        )
        return session
    except Exception as exc:  # noqa: BLE001 - logging must never block a job
        if handler is not None:
            for target_logger, previous_level in logger_levels:
                try:
                    target_logger.removeHandler(handler)
                    target_logger.setLevel(previous_level)
                except Exception:
                    pass
            try:
                handler.close()
            except Exception:
                pass
        logger.warning("Failed to start batch log: %s", exc)
        return None


def _prune_batch_logs(
    log_dir: Path,
    *,
    protected_path: Path,
    retention: int,
) -> None:
    candidates: list[tuple[int, Path]] = []
    for path in log_dir.glob("batch_*.log"):
        if path == protected_path:
            continue
        try:
            candidates.append((path.stat().st_mtime_ns, path))
        except OSError:
            continue
    candidates.sort(key=lambda item: (item[0], item[1].name), reverse=True)
    previous_log_limit = max(0, retention - 1)
    for _, old_log in candidates[previous_log_limit:]:
        try:
            old_log.unlink()
        except OSError as exc:
            logger.warning("Failed to remove old batch log %s: %s", old_log, exc)


class JobNotFoundError(KeyError):
    """Raised when a requested job id is not present in memory."""


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp suitable for API responses."""

    return datetime.now(timezone.utc).isoformat()


def _clear_torch_runtime_cache() -> None:
    try:
        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        xpu = getattr(torch, "xpu", None) if XPU_ENABLED else None
        if xpu is not None and xpu.is_available() and hasattr(xpu, "empty_cache"):
            xpu.empty_cache()
    except Exception:
        pass


def model_directory() -> Path:
    """Return the canonical detection-model root."""

    from .model_services import model_directory as canonical_model_directory

    return canonical_model_directory()


def classification_model_directory() -> Path:
    """Return the canonical classification-model root."""

    from .model_services import (
        classification_model_directory as canonical_classification_model_directory,
    )

    return canonical_classification_model_directory()


def job_state_path() -> Path:
    """Return the persistent job progress file."""

    return Path("temp/job_state.json").resolve()


def _video_burst_settings() -> dict[str, Any]:
    """Snapshot UI grouping options without initializing or writing user settings."""
    defaults = dict(burst_size=3, gap_seconds=30, detect_burst=True)
    try:
        data = json.loads((job_state_path().parent / "settings.json").read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, json.JSONDecodeError, UnicodeError):
        return defaults
    if not isinstance(data, dict):
        return defaults
    for stored, key, maximum in (("auto_group_burst_size", "burst_size", 20),
                                  ("auto_group_gap_seconds", "gap_seconds", 3600)):
        value = data.get(stored)
        if isinstance(value, int) and not isinstance(value, bool):
            defaults[key] = max(1, min(maximum, value))
    flag = data.get("auto_group_detect_burst")
    if isinstance(flag, bool):
        defaults["detect_burst"] = flag
    return defaults


def list_available_models() -> list[ModelInfo]:
    """List detection models from canonical user and sync directories."""

    from .model_services import list_available_models as canonical_list_available_models

    return canonical_list_available_models()


def list_available_classification_models() -> list[ModelInfo]:
    """List classification models from canonical user and sync directories."""

    from .model_services import (
        list_available_classification_models as canonical_list_available_classification_models,
    )

    return canonical_list_available_classification_models()


def list_model_classes(model_path: str | None) -> list[ModelClassInfo]:
    """Load a YOLO model and expose its class names for the settings UI."""

    missing = missing_yolo_dependencies()
    if missing:
        raise RuntimeError(f"缺少 YOLO 处理依赖: {', '.join(missing)}")

    resolved_model_path = _resolve_model_path(model_path)
    if not resolved_model_path.exists() or not resolved_model_path.is_file():
        raise FileNotFoundError(f"模型文件不存在: {resolved_model_path}")
    return list(_cached_model_classes(str(resolved_model_path)))


@lru_cache(maxsize=8)
def _cached_model_classes(resolved_model_path: str) -> tuple[ModelClassInfo, ...]:
    detector = _load_detector(resolved_model_path)
    names = _detector_model_names(detector)
    translation_dict = getattr(detector, "translation_dict", {}) or {}
    class_infos: list[ModelClassInfo] = []

    for class_id, raw_name in sorted(names.items()):
        translated_name = str(translation_dict.get(raw_name, raw_name))
        display_name = (
            translated_name
            if translated_name == raw_name
            else f"{translated_name} ({raw_name})"
        )
        class_infos.append(
            ModelClassInfo(
                id=class_id,
                name=raw_name,
                display_name=display_name,
            )
        )
    return tuple(class_infos)


def _list_model_files(directory: Path, patterns: tuple[str, ...]) -> list[ModelInfo]:
    if not directory.exists() or not directory.is_dir():
        return []

    models: list[ModelInfo] = []
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(directory.glob(pattern))
    for path in sorted(set(paths), key=lambda item: item.name.lower()):
        try:
            size_bytes = path.stat().st_size
        except OSError:
            size_bytes = None
        models.append(ModelInfo(name=path.name, path=str(path), size_bytes=size_bytes))
    return models


@lru_cache(maxsize=4)
def _load_species_types_cached(
    resolved_path: str, size: int, mtime_ns: int
) -> tuple[tuple[str, str], ...]:
    del size, mtime_ns
    entries: list[tuple[str, str]] = []
    with closing(sqlite3.connect(resolved_path)) as conn:
        rows = conn.execute("SELECT 中文名, 物种类型 FROM species").fetchall()
    for name, species_type in rows:
        clean_name = str(name or "").strip()
        clean_type = str(species_type or "").strip()
        if clean_name and clean_type:
            entries.append((clean_name, clean_type))
    return tuple(entries)


def load_species_types() -> dict[str, str]:
    """Load species type labels from res/species_database.db with file-stamp caching."""

    db_path = Path(resource_path("res/species_database.db"))
    try:
        resolved = db_path.resolve()
        file_stat = resolved.stat()
        return dict(
            _load_species_types_cached(
                os.path.normcase(str(resolved)),
                file_stat.st_size,
                file_stat.st_mtime_ns,
            )
        )
    except Exception:
        return {}


load_species_types.cache_clear = _load_species_types_cached.cache_clear


def detect_gpu_available() -> bool:
    """Best-effort hardware acceleration check used by the settings UI."""

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        xpu = getattr(torch, "xpu", None) if XPU_ENABLED else None
        xpu_available = bool(xpu is not None and xpu.is_available())
        return cuda_available or xpu_available
    except Exception:
        return False


def _effective_processing_request(
    request: CreateJobRequest,
) -> CreateJobRequest:
    if not request.options.enable_detection:
        return request
    request = resolve_request(request, list_available_models)
    if (
        request.options.batch_size in (0, 1)
        and not request.options.use_fp16
    ):
        return request
    if detect_gpu_available():
        return request
    options = request.options.model_copy(
        update={
            "batch_size": 0 if request.options.batch_size == 0 else 1,
            "use_fp16": False,
        }
    )
    return request.model_copy(update={"options": options})


def missing_yolo_dependencies() -> list[str]:
    """Return Python modules required before YOLO inference can run."""

    required_modules = {
        "torch": "torch",
        "torchvision": "torchvision",
        "ultralytics": "ultralytics",
    }
    return [
        package_name
        for module_name, package_name in required_modules.items()
        if importlib.util.find_spec(module_name) is None
    ]


def preview_media_items(
    input_dir: str,
    output_dir: str | None = None,
    *,
    include_cached: bool = True,
    cancelled=None,
) -> list[DetectionItem]:
    """Return previewable media without running YOLO.

    When include_cached is false this stays intentionally shallow: it only
    lists supported files and basic stat data so the UI can show a folder
    quickly, then fetch full metadata for the selected file on demand.
    """

    input_path = Path(input_dir).expanduser().resolve()
    if not input_path.exists():
        raise ValueError(f"输入路径不存在: {input_path}")

    files = list(_resolve_supported_inputs(input_path, cancelled=cancelled))
    if not files:
        return []

    detection_index, validation_index = (
        load_media_indexes(files, _candidate_detection_dbs_for_roots)
        if include_cached else ({}, {})
    )
    items: list[DetectionItem] = []
    for path in files:
        _raise_if_cancelled(cancelled)
        item = _build_fast_metadata_item(path)
        if include_cached:
            item = _apply_validation_state(item, str(path), validation_index)
            db_detection_data = detection_index.get(str(path))
            if db_detection_data:
                item = _apply_detection_data(item, db_detection_data)
        items.append(item)
    return items


def preview_media_item(file_path: str, input_dir: str | None = None, output_dir: str | None = None) -> DetectionItem:
    """Return full metadata and cached detections for one preview item."""

    path = Path(file_path).expanduser().resolve()
    if not path.exists() or not path.is_file():
        raise ValueError(f"文件不存在: {path}")
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS + SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError(f"不支持的媒体文件: {path}")

    item = _build_metadata_item(path)
    roots: list[Path] = [path.parent]
    validation_index = _load_validation_index(roots, recursive=False)
    item = _apply_validation_state(item, path.name, validation_index)
    db_detection_data = _load_detection_data_for_path(path, roots, recursive=False)
    if db_detection_data:
        item = _apply_detection_data(item, db_detection_data)
    return item


class ProcessingJobManager:
    """Small in-memory job runner for local Neri deployments."""

    def __init__(self, max_workers: int = 1) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="neri-job")
        self._jobs: dict[str, JobSummary] = {}
        self._job_requests: dict[str, CreateJobRequest] = {}
        self._cancelled_jobs: set[str] = set()
        self._deleted_jobs: set[str] = set()
        self._active_job_ids: set[str] = set()
        self._lock = threading.Lock()
        self._load_state()

    def create_job(
        self,
        request: CreateJobRequest,
        initial_results: list[DetectionItem] | None = None,
        resumed_from: str | None = None,
    ) -> JobSummary:
        """Create a job and start it on a background worker."""

        request = _effective_processing_request(request)
        initial_results = _unique_detection_items(initial_results or [])
        job_id = uuid.uuid4().hex
        now = utc_now()
        initial_count = len(initial_results)
        job = JobSummary(
            id=job_id,
            state=JobState.QUEUED,
            input_dir=_request_input_label(request),
            output_dir=request.output_dir,
            processed=initial_count,
            failed_count=sum(bool(item.error) for item in initial_results),
            message=(
                "继续任务已加入队列"
                if resumed_from is not None
                else ("预扫描已加入队列" if not request.options.enable_detection else "任务已加入队列")
            ),
            results=initial_results,
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._jobs[job_id] = job
            self._job_requests[job_id] = request.model_copy(deep=True)
            self._cancelled_jobs.discard(job_id)
            self._deleted_jobs.discard(job_id)
            self._save_state_unlocked()
            snapshot = job.model_copy(update={"results": list(job.results)})
        self._executor.submit(self._run_job, job_id, request, initial_results)
        return snapshot

    def cancel_job(self, job_id: str) -> JobSummary:
        """Request cancellation for a queued or running job."""

        with self._lock:
            job = self._get_job_unlocked(job_id)
            if job.state in {JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED}:
                return job.model_copy(deep=True)
            self._cancelled_jobs.add(job_id)
            self._jobs[job_id] = job.model_copy(update={
                "state": JobState.CANCELLED,
                "message": "任务已停止",
                "updated_at": utc_now(),
            })
            self._save_state_unlocked()
            snapshot = self._snapshot_unlocked(job_id)
        _clear_torch_runtime_cache()
        return snapshot

    def resume_job(self, job_id: str) -> JobSummary:
        """Continue a cancelled or failed job in-place."""

        with self._lock:
            job = self._get_job_unlocked(job_id)
            if job_id in self._active_job_ids:
                raise ValueError("任务仍在停止收尾，请稍后继续。")
            if job.state in {JobState.QUEUED, JobState.RUNNING}:
                raise ValueError("任务仍在运行，不能继续。")
            if job.state == JobState.COMPLETED:
                raise ValueError("任务已完成，无需继续。")
            request = self._job_requests.get(job_id)
            if request is None:
                raise ValueError("缺少原始任务参数，无法继续。")
            initial_results = [item.model_copy(deep=True) for item in job.results]
            self._jobs[job_id] = job.model_copy(update={
                "state": JobState.QUEUED,
                "message": "继续任务已加入队列",
                "error": None,
                "updated_at": utc_now(),
            })
            self._cancelled_jobs.discard(job_id)
            self._deleted_jobs.discard(job_id)
            self._save_state_unlocked()
            request = request.model_copy(deep=True)
            snapshot = self._snapshot_unlocked(job_id)

        self._executor.submit(self._run_job, job_id, request, initial_results)
        return snapshot

    def retry_failed_job(self, job_id: str) -> JobSummary:
        """Start a separate, explicitly selected task for failed source files."""
        with self._lock:
            job = self._get_job_unlocked(job_id)
            if job_id in self._active_job_ids or job.state in {JobState.QUEUED, JobState.RUNNING}:
                raise ValueError("任务仍在运行，请等待任务结束后重试失败文件。")
            request = self._job_requests.get(job_id)
            if request is None:
                raise ValueError("缺少原始任务参数，无法重试。")
            failed_paths = list(dict.fromkeys(item.path for item in job.results if item.error))
            if not failed_paths:
                raise ValueError("没有需要重试的失败文件。")
            retry_request = request.model_copy(
                update={"input_paths": failed_paths, "output_dir": None}, deep=True,
            )
        # Keep the previous results and exports. The retry is its own selected
        # input scope and never overwrites the successful parent task's table.
        return self.create_job(retry_request)

    def delete_job(self, job_id: str) -> None:
        """Delete one job from the visible progress list."""

        with self._lock:
            if job_id not in self._jobs:
                raise JobNotFoundError(job_id)
            self._cancelled_jobs.add(job_id)
            self._deleted_jobs.add(job_id)
            self._jobs.pop(job_id, None)
            self._job_requests.pop(job_id, None)
            self._save_state_unlocked()

    def clear_jobs(self) -> None:
        """Delete all jobs from the visible progress list."""

        with self._lock:
            self._cancelled_jobs.update(self._jobs.keys())
            self._deleted_jobs.update(self._jobs.keys())
            self._jobs.clear()
            self._job_requests.clear()
            self._save_state_unlocked()

    def get_job(self, job_id: str) -> JobSummary:
        """Return a snapshot of a job."""

        with self._lock:
            raw_job, active, raw_results = self._collect_snapshot_unlocked(job_id)
        return self._finalize_job_snapshot(raw_job, active, raw_results, include_results=True)

    def list_jobs(self, *, include_results: bool = True) -> list[JobSummary]:
        """Return all jobs with newest first."""

        with self._lock:
            collected = [
                self._collect_snapshot_unlocked(
                    job_id,
                    include_results=include_results,
                )
                for job_id in self._jobs
            ]
        jobs = [
            self._finalize_job_snapshot(
                raw_job,
                active,
                raw_results,
                include_results=include_results,
            )
            for raw_job, active, raw_results in collected
        ]
        return sorted(jobs, key=lambda item: item.created_at, reverse=True)

    def _get_job_unlocked(self, job_id: str, *, include_results: bool = True) -> JobSummary:
        job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        return job

    def _collect_snapshot_unlocked(
        self,
        job_id: str,
        *,
        include_results: bool = True,
    ) -> tuple[JobSummary, bool, list[DetectionItem]]:
        job = self._get_job_unlocked(job_id, include_results=include_results)
        results = list(job.results) if include_results else []
        return job, job_id in self._active_job_ids, results

    @staticmethod
    def _finalize_job_snapshot(
        job: JobSummary,
        active: bool,
        results: list[DetectionItem],
        *,
        include_results: bool = True,
    ) -> JobSummary:
        if include_results and results:
            from system.dinov3.detection_categories import normalize_detector_categories
            for index, item in enumerate(results):
                data = normalize_detector_categories(item.detection_data, human_confirmed=item.validated is True)
                if data is not item.detection_data:
                    results[index] = _apply_detection_data(item, data)
                elif item.review_status is None:
                    results[index] = _apply_detection_data(item, data) if data else item.model_copy(
                        update={"review_status": "pending"},
                    )
        return job.model_copy(
            update={
                "active": active,
                "results": results,
            },
            deep=False,
        )

    def _snapshot_unlocked(
        self,
        job_id: str,
        *,
        include_results: bool = True,
    ) -> JobSummary:
        job, active, results = self._collect_snapshot_unlocked(
            job_id,
            include_results=include_results,
        )
        return self._finalize_job_snapshot(
            job,
            active,
            results,
            include_results=include_results,
        )

    def _mutate_job(self, job_id: str, *, persist: bool = True, **changes: object) -> None:
        with self._lock:
            current = self._jobs.get(job_id)
            if current is None or job_id in self._deleted_jobs:
                return
            self._mutate_job_unlocked(job_id, current, persist=persist, **changes)

    def _mutate_job_unlocked(
        self,
        job_id: str,
        current: JobSummary,
        *,
        persist: bool,
        appended_results: list[DetectionItem] | None = None,
        **changes: object,
    ) -> None:
        if "results" in changes:
            results = list(changes["results"])  # type: ignore[arg-type]
            changes["results"] = results
            changes["failed_count"] = sum(bool(item.error) for item in results)
        elif appended_results is not None:
            changes["failed_count"] = current.failed_count + sum(bool(item.error) for item in appended_results)
            # The manager owns this list. Readers get a separate list under the same lock.
            current.results.extend(appended_results)
        changes["updated_at"] = utc_now()
        self._jobs[job_id] = current.model_copy(update=changes, deep=False)
        if persist:
            self._save_state_unlocked()

    def _is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            return (
                job_id in self._deleted_jobs
                or job_id in self._cancelled_jobs
                or job is not None
                and job.state == JobState.CANCELLED
            )

    def _mark_cancelled(self, job_id: str, results: list[DetectionItem] | None = None) -> None:
        changes: dict[str, object] = {
            "state": JobState.CANCELLED,
            "message": "任务已停止",
        }
        if results is not None:
            changes["results"] = results
            changes["processed"] = len(results)
        self._mutate_job(job_id, **changes)

    def _load_state(self) -> None:
        state_path = job_state_path()
        if not state_path.exists():
            return
        try:
            data = json.loads(state_path.read_text(encoding="utf-8"))
            raw_jobs = data.get("jobs", {})
            raw_requests = data.get("requests", {})
            if not isinstance(raw_jobs, dict) or not isinstance(raw_requests, dict):
                return
            for job_id, raw_job in raw_jobs.items():
                if not isinstance(raw_job, dict):
                    continue
                job = JobSummary(**raw_job).model_copy(update={"active": False})
                if job.state in {JobState.QUEUED, JobState.RUNNING}:
                    job = job.model_copy(
                        update={
                            "state": JobState.CANCELLED,
                            "message": "后端已重启，任务已暂停，可继续任务",
                            "updated_at": utc_now(),
                        }
                    )
                self._jobs[str(job_id)] = job
            for job_id, raw_request in raw_requests.items():
                if not isinstance(raw_request, dict):
                    continue
                self._job_requests[str(job_id)] = CreateJobRequest(**raw_request)
            self._save_state_unlocked()
        except Exception:
            self._jobs.clear()
            self._job_requests.clear()

    def _save_state_unlocked(self) -> None:
        state_path = job_state_path()
        try:
            state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "jobs": {
                    job_id: job.model_copy(update={"active": False}).model_dump()
                    for job_id, job in self._jobs.items()
                },
                "requests": {
                    job_id: request.model_dump()
                    for job_id, request in self._job_requests.items()
                    if job_id in self._jobs
                },
            }
            state_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _resolve_inputs(self, job_id: str, request: CreateJobRequest) -> tuple[Path, list[Path]]:
        self._mutate_job(job_id, persist=False, message="正在预扫描输入文件")
        return _resolve_job_inputs(request, cancelled=lambda: self._is_cancelled(job_id))

    def _run_job(
        self,
        job_id: str,
        request: CreateJobRequest,
        initial_results: list[DetectionItem] | None = None,
    ) -> None:
        with self._lock:
            if job_id in self._deleted_jobs:
                return
            self._active_job_ids.add(job_id)
        results = list(initial_results or [])
        batch_log_session = None
        detector = None
        dinov3_cache = None
        video_feature_cache = None
        video_sequences = {}
        joint_media = False
        video_signature = None
        burst_settings = None
        restored_collector = None
        review_prebuilder = None
        checkpoint_dinov3_cancellation = None

        def mark_cancelled_results(current_results):
            if joint_media and checkpoint_dinov3_cancellation is not None:
                current_results = checkpoint_dinov3_cancellation(current_results)
            self._mark_cancelled(job_id, current_results)

        try:
            request = _effective_processing_request(request)
            _validate_dino_job_options(
                request.options.model_path,
                request.options.classification_model_path,
                request.options.video_mode,
            )
            batch_log_session = _start_batch_log_session(job_id)
            logger.info(
                "Batch job started: job_id=%s input=%s output=%s resumed=%d options=%s",
                job_id,
                _request_input_label(request),
                request.output_dir or "",
                len(initial_results or []),
                json.dumps(
                    request.options.model_dump(mode="json"),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            )
            if self._is_cancelled(job_id):
                self._mark_cancelled(job_id, initial_results)
                return
            self._mutate_job(
                job_id,
                persist=False,
                state=JobState.RUNNING,
                sequence_stage=None,
                sequence_processed=0,
                sequence_total=0,
                message="正在读取任务文件清单",
            )
            input_path, files = self._resolve_inputs(job_id, request)
            image_count = sum(
                path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
                for path in files
            )
            video_count = sum(
                path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
                for path in files
            )
            logger.info(
                (
                    "Batch inputs resolved: job_id=%s root=%s total=%d "
                    "images=%d videos=%d"
                ),
                job_id,
                input_path,
                len(files),
                image_count,
                video_count,
            )
            file_keys = {_path_key(path) for path in files}
            photo_files = [
                path for path in files if path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            ]
            photo_file_keys = {_path_key(path) for path in photo_files}
            video_file_keys = {
                _path_key(path)
                for path in files
                if path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
            }
            result_order = {_path_key(path): index for index, path in enumerate(files)}
            joint_payload = (
                _dino_manifest_payload(_resolve_classification_model_path(request.options.classification_model_path))
                if request.options.enable_detection else None
            )
            is_dinov3_job = joint_payload is not None and joint_payload.get("backend") == "dinov3"
            joint_media = bool(is_dinov3_job and video_count and request.options.video_mode == "fast")
            joint_model_name = model_display_name(joint_payload)
            if is_dinov3_job:
                from system.dinov3.runtime import supports_tracked_video
                if (video_count and request.options.video_mode not in {"fast", "skip"}
                        and not supports_tracked_video(joint_payload)):
                    raise ValueError(
                        f"{joint_model_name} 暂不支持完整视频追踪，请使用快速识别或跳过视频。"
                    )
                preserved_video_results = []
                from system.dinov3.job_cache import DinoV3JobCache, file_stamp
                from system.dinov3.processor import DinoV3CropCollector

                model_path = _resolve_model_path(request.options.model_path)
                signature = {
                    "options": request.options.model_dump(mode="json"),
                    "manifest": joint_payload,
                    "detector_path": str(model_path),
                    "detector_stamp": file_stamp(model_path) if model_path.exists() else None,
                }
                if "partzoom" in joint_payload:
                    signature["partzoom_inference_version"] = 3
                if joint_payload.get("inference_recipe") == "dual_evidence_c1":
                    signature["dual_evidence_inference_version"] = 1
                if joint_payload.get("inference_recipe") == "tgef":
                    signature["tgef_inference_version"] = 1
                if joint_media:
                    from system.dinov3.media_cache import DinoV3VideoCache
                    from system.dinov3.mixed_media import (
                        MEDIA_SEQUENCE_VERSION, video_result_signature,
                    )

                    signature.update(media_sequence_version=MEDIA_SEQUENCE_VERSION, camera_clock_policy="recorded_wall_time")
                    burst_settings = _video_burst_settings()
                    signature["video_burst_settings"] = burst_settings
                    video_signature = video_result_signature(signature)
                    # Track context/fallback may change when a photo is recovered.
                    # Serialized decisions alone cannot support re-finalization.
                    preserved_video_results = []
                    video_feature_cache = DinoV3VideoCache(job_state_path(), job_id, signature)
                    video_sequences = video_feature_cache.restore([
                        path for path in files if path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
                    ], progress_fn=lambda done, total: _raise_if_cancelled(lambda: self._is_cancelled(job_id)))
                dinov3_cache = DinoV3JobCache(job_state_path(), job_id, signature)
                restored_collector = DinoV3CropCollector()
                last_restore_publish = 0.0

                def restore_progress(done, total):
                    nonlocal last_restore_publish
                    _raise_if_cancelled(lambda: self._is_cancelled(job_id))
                    now = time.monotonic()
                    if done == total or now - last_restore_publish >= 0.2:
                        self._mutate_job(
                            job_id, persist=False,
                            message=f"正在检查 {joint_model_name}照片特征缓存 {done}/{total}",
                        )
                        last_restore_publish = now

                # Serialized classifications alone are insufficient. Only skip
                # photos whose complete features and source identity are valid.
                restored_photo_results = dinov3_cache.restore(
                    photo_files, restored_collector, progress_fn=restore_progress,
                )
                self._mutate_job(
                    job_id, persist=False,
                    message=(
                        f"{joint_model_name}已恢复 {len(restored_photo_results)} 张照片特征，"
                        f"待处理 {len(photo_files) - len(restored_photo_results)} 张"
                        + (
                            f"，保留 {len(preserved_video_results)} 个已完成视频"
                            if preserved_video_results
                            else ""
                        )
                    ),
                )
                initial_results = [*restored_photo_results, *preserved_video_results,
                                   *[entry[0] for entry in video_sequences.values()]]
            results = [
                item.model_copy(deep=True)
                for item in _unique_detection_items(initial_results or [])
                if _path_key(item.path) in file_keys
            ]
            skipped_paths = {_path_key(item.path) for item in results}
            remaining_files = [path for path in files if _path_key(path) not in skipped_paths]
            processed = len(results)
            job_started_at = time.monotonic()
            start_processed = processed
            speed_started_at = job_started_at
            speed_start_processed = start_processed
            total_files = len(files)
            missing_file_keys: set[str] = set()
            published_result_count = 0

            def publish_results(*, replace: bool = False, **changes: object) -> None:
                nonlocal published_result_count
                if replace:
                    self._mutate_job(job_id, results=results, **changes)
                else:
                    self._mutate_job(job_id, appended_results=results[published_result_count:], **changes)
                published_result_count = len(results)

            def active_photo_count() -> int:
                return sum(
                    1
                    for path in photo_files
                    if _path_key(path) not in missing_file_keys
                )

            def checkpoint_dinov3_cancellation(
                current_results: list[DetectionItem],
                *,
                reason: str = "cancelled",
            ) -> list[DetectionItem]:
                if joint_media:
                    from system.dinov3.processor import mark_dinov3_sequence_incomplete

                    pending = [item for item in current_results if _path_key(item.path) in photo_file_keys
                               or str(item.path) in video_sequences]
                    kwargs = dict(reason=reason, status="partial", processed_count=len(pending),
                                  total_count=total_files, input_path=input_path, apply_data_fn=_apply_detection_data)
                    try:
                        checkpointed = mark_dinov3_sequence_incomplete(
                            pending, save_batch_fn=_save_detection_data_batch, **kwargs)
                    except Exception:
                        logger.warning("Cannot persist partial mixed-media results; retaining them in task state", exc_info=True)
                        checkpointed = mark_dinov3_sequence_incomplete(pending, **kwargs)
                    by_key = {_path_key(item.path): item for item in checkpointed}
                    return [by_key.get(_path_key(item.path), item) for item in current_results]
                photo_items = [
                    item
                    for item in current_results
                    if _path_key(item.path) in photo_file_keys
                ]
                if (
                    not is_dinov3_job
                    or detector is None
                    or not photo_items
                    or all(
                        item.error
                        or (item.detection_data or {}).get("sequence_completed") is True
                        for item in photo_items
                    )
                ):
                    return current_results
                from system.dinov3.processor import (
                    finalize_photo_job,
                    mark_dinov3_sequence_incomplete,
                )

                photo_total = active_photo_count()
                try:
                    checkpointed = finalize_photo_job(
                        detector,
                        photo_items,
                        input_path,
                        is_cancelled=None,
                        save_batch_fn=_save_detection_data_batch,
                        apply_data_fn=_apply_detection_data,
                        complete_sequence=False,
                        incomplete_reason=reason,
                        total_photos=photo_total,
                    )
                    logger.info(
                        "DINOv3 cancellation checkpoint completed: job_id=%s photos=%d reason=%s",
                        job_id,
                        len(checkpointed),
                        reason,
                    )
                except Exception as exc:  # noqa: BLE001 - retain pending state on cleanup failure
                    logger.warning(
                        "DINOv3 cancellation checkpoint failed; retaining pending state: "
                        "job_id=%s error=%s",
                        job_id,
                        exc,
                    )
                    try:
                        checkpointed = mark_dinov3_sequence_incomplete(
                            photo_items,
                            reason=reason,
                            status="partial",
                            processed_count=len(photo_items),
                            total_count=photo_total,
                            input_path=input_path,
                            save_batch_fn=_save_detection_data_batch,
                            apply_data_fn=_apply_detection_data,
                        )
                    except Exception as mark_exc:  # noqa: BLE001 - state checkpoint still must be safe
                        logger.warning(
                            "DINOv3 pending-state persistence failed; checkpointing in job state only: "
                            "job_id=%s error=%s",
                            job_id,
                            mark_exc,
                        )
                        checkpointed = mark_dinov3_sequence_incomplete(
                            photo_items,
                            reason=reason,
                            status="partial",
                            processed_count=len(photo_items),
                            total_count=photo_total,
                            apply_data_fn=_apply_detection_data,
                        )
                checkpointed_by_key = {
                    _path_key(item.path): item for item in checkpointed
                }
                return [
                    checkpointed_by_key.get(_path_key(item.path), item)
                    for item in current_results
                ]

            def progress_metrics(current_processed: int) -> dict[str, object]:
                now = time.monotonic()
                elapsed = max(0.0, now - job_started_at)
                speed_elapsed = max(0.0, now - speed_started_at)
                completed_for_speed = max(
                    0,
                    current_processed - speed_start_processed,
                )
                speed = (
                    completed_for_speed / speed_elapsed
                    if speed_elapsed > 0
                    else 0.0
                )
                remaining = max(0, total_files - current_processed)
                remaining_seconds = remaining / speed if speed > 0 else None
                return {
                    "elapsed_seconds": elapsed,
                    "speed": speed,
                    "remaining_seconds": remaining_seconds,
                }

            def reset_speed_metrics(current_processed: int) -> None:
                nonlocal speed_started_at, speed_start_processed
                speed_started_at = time.monotonic()
                speed_start_processed = current_processed

            def existing_paths(paths: Iterable[Path]) -> list[Path]:
                nonlocal total_files
                existing: list[Path] = []
                removed = 0
                for path in paths:
                    if _checked_media_file(path):
                        existing.append(path)
                        continue
                    key = _path_key(path)
                    if key in missing_file_keys:
                        continue
                    missing_file_keys.add(key)
                    removed += 1
                    logger.info("Skipping deleted input file: %s", path)
                if removed:
                    total_files = max(processed, total_files - removed)
                    publish_results(
                        replace=True,
                        persist=False,
                        total=total_files,
                        processed=min(processed, total_files),
                        **progress_metrics(min(processed, total_files)),
                        message=f"已跳过 {len(missing_file_keys)} 个已删除文件",
                    )
                return existing

            publish_results(
                replace=True,
                state=JobState.RUNNING,
                total=total_files,
                processed=processed,
                **progress_metrics(processed),
                message=(
                    f"继续任务：已完成 {processed}/{total_files}，剩余 {len(remaining_files)} 个文件"
                    if processed > 0
                    else f"预扫描发现 {total_files} 个支持的媒体文件"
                    if not request.options.enable_detection
                    else (
                        f"继续任务：已完成 {processed}/{total_files}，剩余 {len(remaining_files)} 个文件"
                        if processed > 0
                        else f"发现 {total_files} 个支持的媒体文件"
                    )
                ),
            )

            detection_index, _ = (
                load_media_indexes(
                    remaining_files, _candidate_detection_dbs_for_roots,
                    include_validation=False,
                )
                if request.options.enable_detection else ({}, {})
            )
            if request.options.enable_detection:
                detector = _load_detector(
                    request.options.model_path,
                    request.options.classification_model_path,
                    request.options.model_acceleration,
                )
                configure_detector(detector, request.options)
                classifier = getattr(detector, "dinov3_classifier", None)
                if getattr(classifier, "uses_partzoom", False) is True:
                    classifier.partzoom.set_precision(request.options.use_fp16)
                if restored_collector is not None:
                    from .false_positive_prebuild import ReviewPrebuilder

                    review_prebuilder = ReviewPrebuilder(lambda: self._is_cancelled(job_id))
                    restored_collector.review_prebuilder = review_prebuilder
                    detector._dinov3_collector = restored_collector
                logger.info(
                    "Batch detector ready: detection_model=%s classification_model=%s",
                    request.options.model_path or "",
                    request.options.classification_model_path or "",
                )

            if detector is None:
                last_progress_publish = time.monotonic()
                for path in remaining_files:
                    if self._is_cancelled(job_id):
                        mark_cancelled_results(results)
                        return
                    if not existing_paths([path]):
                        continue
                    item = _build_fast_metadata_item(path)
                    results.append(item)
                    processed += 1
                    media_label = "照片" if path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS else "视频"
                    now = time.monotonic()
                    if (
                        processed >= total_files
                        or now - last_progress_publish >= 0.2
                    ):
                        publish_results(
                            persist=False,
                            processed=processed,
                            **progress_metrics(processed),
                            message=f"正在预扫描{media_label} {processed}/{total_files}: {path.name}",
                        )
                        last_progress_publish = now
            else:
                image_files = [
                    path for path in remaining_files if path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
                ]
                video_files = [
                    path for path in remaining_files if path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
                ]
                inference_batcher = InferenceBatcher(request.options)
                if image_files and hasattr(detector, "_photo_memory_guard"):
                    detector._photo_memory_guard = inference_batcher.host_guard
                image_batches = prefetched_path_batches(
                    image_files, lambda: inference_batcher.batch_size,
                    getattr(detector, "preload_batch_data", None),
                    memory_guard=inference_batcher.host_guard,
                    check_cancelled=lambda: _raise_if_cancelled(lambda: self._is_cancelled(job_id)),
                )

                def take_preloaded(future):
                    if future is None:
                        return None
                    try:
                        return future.result()
                    except Exception as exc:
                        logger.warning("Image batch preload failed: %s", exc)
                        return None

                with closing(image_batches):
                    for batch_index, (original_batch, preload_future) in enumerate(image_batches):
                        if self._is_cancelled(job_id):
                            results = checkpoint_dinov3_cancellation(results)
                            mark_cancelled_results(results)
                            return
                        batch_started = time.perf_counter()
                        batch = existing_paths(original_batch)
                        metadata_paths = list(batch)
                        metadata_started = time.perf_counter()
                        batch_items: list[DetectionItem] = []
                        for path in batch:
                            item = _build_metadata_item(path)
                            db_detection_data = detection_index.get(str(path))
                            if db_detection_data:
                                item = _apply_detection_data(item, db_detection_data)
                            batch_items.append(item)
                        metadata_elapsed = time.perf_counter() - metadata_started

                        preload_wait_started = time.perf_counter()
                        preloaded_data = take_preloaded(preload_future)
                        preload_wait_elapsed = time.perf_counter() - preload_wait_started
                        batch = existing_paths(batch)
                        if batch != original_batch:
                            # Preloaded indices refer to the original batch.
                            # Reload the surviving paths so deleted files cannot
                            # remain processable merely because they were read ahead.
                            preloaded_data = None
                            surviving_items = {
                                path: item
                                for path, item in zip(metadata_paths, batch_items)
                            }
                            batch_items = [
                                surviving_items[path]
                                for path in batch
                                if path in surviving_items
                            ]
                        if not batch:
                            preloaded_data = None
                            preload_future = None
                            continue
                        detect_started = time.perf_counter()
                        source_stamps = {}
                        if dinov3_cache is not None:
                            for path in batch:
                                try:
                                    source_stamps[str(path)] = file_stamp(path)
                                except OSError:
                                    pass
                        try:
                            detected_items = _detect_image_batch(
                                detector, batch, batch_items, request, input_path,
                                preloaded_data=preloaded_data, inference_batcher=inference_batcher,
                                **({"defer_sequence": True} if joint_media else {}),
                            )
                            if dinov3_cache is not None:
                                dinov3_cache.save_batch(
                                    detected_items, detector._dinov3_collector, source_stamps,
                                )
                            if review_prebuilder is not None:
                                review_prebuilder.photos(detected_items, restored_collector)
                        finally:
                            preloaded_data = None
                            preload_future = None
                            release = getattr(detector, "release_batch_images", None)
                            if callable(release):
                                release()
                        detect_elapsed = time.perf_counter() - detect_started
                        logger.info(
                            (
                                "Image batch timing: index=%d size=%d "
                                "metadata=%.3fs preload_wait=%.3fs detect_save=%.3fs total=%.3fs"
                            ),
                            batch_index + 1,
                            len(batch),
                            metadata_elapsed,
                            preload_wait_elapsed,
                            detect_elapsed,
                            time.perf_counter() - batch_started,
                        )
                        results.extend(detected_items)
                        processed += len(detected_items)
                        if self._is_cancelled(job_id):
                            results = checkpoint_dinov3_cancellation(results)
                            mark_cancelled_results(results)
                            return
                        last_path = batch[min(len(batch), len(detected_items)) - 1] if detected_items else batch[-1]
                        publish_results(
                            persist=False,
                            processed=processed,
                            **progress_metrics(processed),
                            message=(
                                f"正在批处理照片 {processed}/{total_files} "
                                f"(batch={len(batch)}): {last_path.name}"
                            ),
                        )
                if is_dinov3_job and not joint_media:
                    if self._is_cancelled(job_id):
                        results = checkpoint_dinov3_cancellation(results)
                        mark_cancelled_results(results)
                        return
                    from system.dinov3.processor import (
                        ensure_dinov3_sequences_completed,
                        finalize_photo_job,
                    )
                    # Restore input order, including photos inferred after a
                    # cache miss, so sequence outputs match an uninterrupted run.
                    results.sort(key=lambda item: result_order.get(_path_key(item.path), len(files)))
                    photo_results = [
                        item for item in results if _path_key(item.path) in photo_file_keys
                    ]
                    video_results = [
                        item for item in results if _path_key(item.path) in video_file_keys
                    ]
                    if photo_results:
                        last_sequence_publish = 0.0
                        last_sequence_stage = None

                        def sequence_progress(stage, done, total):
                            nonlocal last_sequence_publish, last_sequence_stage
                            now = time.monotonic()
                            if stage != last_sequence_stage or done == total or now - last_sequence_publish >= 0.2:
                                suffix = f" {done}/{total}" if total else ""
                                self._mutate_job(
                                    job_id, persist=False,
                                    sequence_stage=stage, sequence_processed=done, sequence_total=total,
                                    message=f"{joint_model_name}序列汇总：{stage}{suffix}",
                                    elapsed_seconds=max(0.0, now - job_started_at),
                                    speed=0.0, remaining_seconds=None,
                                )
                                last_sequence_stage, last_sequence_publish = stage, now

                        photo_results = finalize_photo_job(
                            detector, photo_results, input_path,
                            is_cancelled=lambda: self._is_cancelled(job_id),
                            save_batch_fn=_save_detection_data_batch,
                            apply_data_fn=_apply_detection_data,
                            complete_sequence=True,
                            total_photos=active_photo_count(),
                            job_id=job_id,
                            progress_fn=sequence_progress,
                        )
                        results = sorted(
                            [*photo_results, *video_results],
                            key=lambda item: result_order.get(_path_key(item.path), len(files)),
                        )
                        if self._is_cancelled(job_id):
                            results = checkpoint_dinov3_cancellation(results)
                            mark_cancelled_results(results)
                            return
                        ensure_dinov3_sequences_completed(results)
                        publish_results(
                            replace=True, persist=False, sequence_stage=None,
                            sequence_processed=0, sequence_total=0, message=f"{joint_model_name}完整序列判定完成",
                        )
                    elif video_results:
                        ensure_dinov3_sequences_completed(results)
                video_files = existing_paths(video_files)
                if video_files:
                    reset_speed_metrics(processed)
                    publish_results(
                        replace=True,
                        persist=False,
                        processed=processed,
                        **progress_metrics(processed),
                        message=f"正在准备处理视频 0/{len(video_files)}",
                    )
                    logger.info(
                        (
                            "Progress speed baseline reset for video phase: "
                            "job_id=%s processed=%d remaining_videos=%d"
                        ),
                        job_id,
                        processed,
                        len(video_files),
                    )

                if video_files and request.options.video_mode == "fast":
                    last_video_publish = 0.0

                    def build_video_item(path):
                        item = _build_metadata_item(path)
                        data = detection_index.get(str(path))
                        if data and item.detection_data.get("capture_time") is not None:
                            data = {**data, "capture_time": item.detection_data["capture_time"]}
                        return _apply_detection_data(item, data) if data else item

                    def video_completed(index, item):
                        nonlocal processed, last_video_publish
                        if not existing_paths([video_files[index]]):
                            return
                        results.append(item)
                        processed += 1
                        now = time.monotonic()
                        if processed < total_files and now - last_video_publish < 0.2:
                            return
                        last_video_publish = now
                        publish_results(
                            persist=False, processed=processed,
                            **progress_metrics(processed),
                            message=f"正在快速处理视频 {processed}/{total_files}: {item.filename}",
                        )

                    base_results = list(results)

                    def collect_video_features(index, item, frames, info):
                        from system.dinov3.media_cache import file_stamp
                        data = _build_fast_video_detection_data(
                            detector, Path(item.path), info,
                            [(order, frame_index, frame_data) for order, frame_index, frame_data, _ in frames],
                        )
                        data.update(capture_time=item.detection_data.get("capture_time"),
                                    sequence_completed=False, sequence_pending=True, sequence_status="pending")
                        if item.detection_data.get("burst_group_id") is not None:
                            data["burst_group_id"] = item.detection_data["burst_group_id"]
                        pending = _apply_detection_data(item, data)
                        stamp = info.get("source_stamp") or file_stamp(item.path)
                        info = {**info, "source_stamp": stamp}
                        if not video_feature_cache.save(pending, frames, info, stamp):
                            raise RuntimeError("视频采样特征不完整或源文件已变化，无法加入联合序列")
                        if review_prebuilder is not None:
                            review_prebuilder.video(Path(item.path), data, stamp)
                        video_sequences[str(item.path)] = (pending, frames, info)
                        return pending

                    detected_items = _detect_video_fast_batch(
                        detector, video_files, _LazyVideoItems(video_files, build_video_item),
                        request, input_path,
                        cancelled=lambda: self._is_cancelled(job_id),
                        inference_batcher=inference_batcher,
                        on_item_ready=video_completed,
                        **({"on_video_features": collect_video_features} if joint_media else {}),
                        **({"result_signature": video_signature} if joint_media else {}),
                    )
                    # Preserve input order in the final export; progress is
                    # published as each video is saved, regardless of decode order.
                    results = sorted(
                        [
                            *base_results,
                            *[
                                item
                                for item in detected_items
                                if _path_key(item.path) not in missing_file_keys
                            ],
                        ],
                        key=lambda item: result_order.get(_path_key(item.path), len(files)),
                    )
                    if self._is_cancelled(job_id):
                        mark_cancelled_results(results)
                        return
                    if is_dinov3_job and not joint_media:
                        from system.dinov3.processor import ensure_dinov3_sequences_completed

                        ensure_dinov3_sequences_completed([
                            item
                            for item in results
                            if not (item.error and _path_key(item.path) in video_file_keys)
                        ])
                elif video_files:
                    video_items: list[DetectionItem] = []
                    for path in video_files:
                        item = _build_metadata_item(path)
                        db_detection_data = detection_index.get(str(path))
                        if db_detection_data:
                            item = _apply_detection_data(item, db_detection_data)
                        video_items.append(item)

                    # TGEF keeps both the detector and the feature encoder on the device.
                    video_worker_count = 1 if is_dinov3_job else _tracked_video_worker_count(len(video_files))
                    if video_worker_count <= 1:
                        for path, item in zip(video_files, video_items):
                            if self._is_cancelled(job_id):
                                mark_cancelled_results(results)
                                return
                            if not existing_paths([path]):
                                continue

                            item = _detect_video(
                                detector,
                                path,
                                item,
                                request,
                                input_path,
                                cancelled=lambda: self._is_cancelled(job_id),
                            )
                            if self._is_cancelled(job_id):
                                mark_cancelled_results(results)
                                return
                            results.append(item)
                            processed += 1
                            publish_results(
                                processed=processed,
                                **progress_metrics(processed),
                                message=f"正在处理视频 {processed}/{total_files}: {path.name}",
                            )
                    else:
                        logger.info(
                            "Tracked video parallel workers: videos=%d workers=%d",
                            len(video_files),
                            video_worker_count,
                        )
                        base_result_count = len(results)
                        completed_video_indices: list[int] = []
                        worker_state = threading.local()
                        primary_detector_lock = threading.Lock()
                        primary_detector_available = True

                        def detector_for_worker():
                            nonlocal primary_detector_available
                            worker_detector = getattr(worker_state, "detector", None)
                            if worker_detector is not None:
                                return worker_detector
                            with primary_detector_lock:
                                if primary_detector_available:
                                    primary_detector_available = False
                                    worker_state.detector = detector
                                    return detector
                            worker_detector = _load_detector(
                                request.options.model_path,
                                request.options.classification_model_path,
                                request.options.model_acceleration,
                            )
                            configure_detector(worker_detector, request.options)
                            worker_state.detector = worker_detector
                            return worker_detector

                        def detect_one_video(video_index: int) -> tuple[int, DetectionItem]:
                            _raise_if_cancelled(lambda: self._is_cancelled(job_id))
                            path = video_files[video_index]
                            if not _checked_media_file(path):
                                raise FileNotFoundError(f"文件已删除: {path}")
                            item = video_items[video_index]
                            detected_item = _detect_video(
                                detector_for_worker(),
                                path,
                                item,
                                request,
                                input_path,
                                cancelled=lambda: self._is_cancelled(job_id),
                            )
                            return video_index, detected_item

                        with ThreadPoolExecutor(
                            max_workers=video_worker_count,
                            thread_name_prefix="neri-video",
                        ) as video_executor:
                            future_to_index = {
                                video_executor.submit(detect_one_video, index): index
                                for index in range(len(video_files))
                            }
                            for future in as_completed(future_to_index):
                                if self._is_cancelled(job_id):
                                    mark_cancelled_results(results)
                                    return
                                video_index = future_to_index[future]
                                try:
                                    completed_index, item = future.result()
                                except MediaStorageError:
                                    raise
                                except Exception as exc:
                                    if self._is_cancelled(job_id):
                                        mark_cancelled_results(results)
                                        return
                                    completed_index = video_index
                                    if not video_files[completed_index].is_file():
                                        existing_paths(
                                            [video_files[completed_index]]
                                        )
                                        continue
                                    item = video_items[completed_index].model_copy(
                                        update={"error": f"视频检测失败: {exc}"}
                                    )
                                insert_earlier = bool(
                                    completed_video_indices and completed_index < completed_video_indices[-1]
                                )
                                if insert_earlier:
                                    position = bisect_left(completed_video_indices, completed_index)
                                    completed_video_indices.insert(position, completed_index)
                                    results.insert(base_result_count + position, item)
                                else:
                                    completed_video_indices.append(completed_index)
                                    results.append(item)
                                processed += 1
                                publish_results(
                                    replace=insert_earlier,
                                    processed=processed,
                                    **progress_metrics(processed),
                                    message=(
                                        f"正在并发处理视频 {processed}/{total_files} "
                                        f"(workers={video_worker_count}): "
                                        f"{video_files[completed_index].name}"
                                    ),
                                )
                        _clear_torch_runtime_cache()

            if joint_media and detector is not None:
                existing_paths([Path(item.path) for item in results])
                from system.dinov3.mixed_media import finalize_mixed_media_job
                from system.dinov3.processor import ensure_dinov3_sequences_completed

                def media_progress(stage, done, total):
                    self._mutate_job(job_id, persist=False, sequence_stage=stage,
                                     sequence_processed=done, sequence_total=total,
                                     message=f"{joint_model_name}轨迹与时间上下文汇总：{stage} {done}/{total}")

                results = finalize_mixed_media_job(
                    detector, results, input_path, video_sequences=video_sequences,
                    is_cancelled=lambda: self._is_cancelled(job_id),
                    save_batch_fn=_save_detection_data_batch, apply_data_fn=_apply_detection_data,
                    build_video_data_fn=lambda path, info, frames: _build_fast_video_detection_data(
                        detector, path, info, frames), progress_fn=media_progress, job_id=job_id,
                    burst_settings=burst_settings,
                )
                if not self._is_cancelled(job_id):
                    ensure_dinov3_sequences_completed([item for item in results if not item.error])
                    publish_results(replace=True, persist=False, sequence_stage=None,
                                    sequence_processed=0, sequence_total=0)
            if self._is_cancelled(job_id):
                if joint_media:
                    results = checkpoint_dinov3_cancellation(results)
                mark_cancelled_results(results)
                return
            results = [
                item
                for item in results
                if item.path and _checked_media_file(Path(item.path))
            ]
            total_files = len(results)
            if self._is_cancelled(job_id):
                mark_cancelled_results(results)
                return
            successful_results = [item for item in results if not item.error]
            if review_prebuilder is not None and successful_results:
                self._mutate_job(job_id, persist=False, message="正在准备相似框特征和空间索引")
                last_review_update = time.monotonic()

                def review_progress(phase, done, total, _fraction):
                    nonlocal last_review_update
                    now = time.monotonic()
                    if now - last_review_update >= 0.3:
                        self._mutate_job(job_id, persist=False, message=f"{phase} {done}/{total}")
                        last_review_update = now

                review_prebuilder.finish((Path(item.path) for item in successful_results), review_progress)
                if self._is_cancelled(job_id):
                    self._mark_cancelled(job_id, results)
                    return
            failed_count = len(results) - len(successful_results)
            exported_path = (
                _export_results(request.output_dir, successful_results)
                if successful_results else None
            )
            message = "预扫描完成" if not request.options.enable_detection else "处理完成"
            if request.options.enable_detection and (used := backend_summary(successful_results)):
                message += f"，探测后端 {used}"
            if failed_count:
                message += f"，{failed_count} 个文件失败"
            if exported_path is not None:
                message += f"，结果已导出到 {exported_path}"
            all_failed = bool(results) and not successful_results
            if all_failed:
                message = f"处理失败，{failed_count} 个文件失败"
            self._mutate_job(
                job_id,
                state=JobState.FAILED if all_failed else JobState.COMPLETED,
                total=total_files,
                processed=total_files,
                results=results,
                **progress_metrics(total_files),
                message=message,
                failed_count=failed_count,
                error=(f"全部文件处理失败。首个错误：{results[0].error}" if all_failed else None),
            )
            logger.info(
                "Batch job completed: job_id=%s processed=%d exported=%s elapsed=%.3fs",
                job_id,
                total_files,
                exported_path or "",
                time.monotonic() - job_started_at,
            )
        except Exception as exc:  # noqa: BLE001 - converted to an API-visible job failure
            logger.exception("Batch job failed: job_id=%s error=%s", job_id, exc)
            if self._is_cancelled(job_id):
                if joint_media:
                    try:
                        results = checkpoint_dinov3_cancellation(results)
                    except Exception:
                        logger.warning("Cannot checkpoint partial mixed-media results", exc_info=True)
                mark_cancelled_results(results)
            else:
                if isinstance(exc, OSError):
                    exc = MediaStorageError(
                        exc.filename or _request_input_label(request), "访问任务文件", exc,
                    )
                message = (
                    "存储访问失败，恢复访问后可继续任务"
                    if isinstance(exc, MediaStorageError) else "处理失败"
                )
                if isinstance(exc, HostMemoryPressure):
                    message = "内存不足，释放内存后可继续任务"
                # UI updates are throttled; completed local results may be newer
                # than the last published snapshot when a later file fails.
                self._mutate_job(
                    job_id, state=JobState.FAILED, error=str(exc), message=message,
                    results=results, processed=len(results),
                )
        finally:
            if review_prebuilder is not None:
                restored_collector.review_prebuilder = None
                review_prebuilder.close()
            if detector is not None:
                runtime = getattr(detector, "dino_runtime", None)
                if runtime is not None:
                    try:
                        runtime.close()
                    except Exception as exc:  # noqa: BLE001 - cleanup should not mask job status
                        logger.warning("DINOv3 runtime cleanup failed: %s", exc)
            if detector is not None and hasattr(detector, "cleanup_runtime_cache"):
                try:
                    detector.cleanup_runtime_cache(clear_cuda_cache=self._is_cancelled(job_id))
                except Exception as exc:  # noqa: BLE001 - cleanup should not mask job status
                    logger.warning("Detector cleanup failed: %s", exc)
            with self._lock:
                cache_job = self._jobs.get(job_id)
                remove_features = job_id in self._deleted_jobs or (
                    cache_job is not None and cache_job.state == JobState.COMPLETED
                )
            if dinov3_cache is not None and remove_features:
                try:
                    dinov3_cache.remove(job_state_path(), job_id)
                except OSError:
                    logger.warning("Cannot remove completed DINOv3 features: %s", job_id, exc_info=True)
            if video_feature_cache is not None and remove_features:
                try:
                    video_feature_cache.remove(job_state_path(), job_id)
                except OSError:
                    logger.warning("Cannot remove completed DINOv3 video features: %s", job_id, exc_info=True)
            final_job: JobSummary | None = None
            with self._lock:
                self._active_job_ids.discard(job_id)
                final_job = self._jobs.get(job_id)
                self._save_state_unlocked()
            if final_job is not None:
                logger.info(
                    (
                        "Batch job closed: job_id=%s state=%s "
                        "processed=%d/%d elapsed=%.3fs"
                    ),
                    job_id,
                    final_job.state.value,
                    final_job.processed,
                    final_job.total,
                    final_job.elapsed_seconds,
                )
            if batch_log_session is not None:
                logger.info("Batch log saved: %s", batch_log_session.path)
                batch_log_session.close()


def _request_input_label(request: CreateJobRequest) -> str:
    if request.input_paths:
        if len(request.input_paths) == 1:
            return request.input_paths[0]
        return f"已选择 {len(request.input_paths)} 个输入路径"
    return request.input_dir or ""


def _resolve_job_inputs(
    request: CreateJobRequest,
    *,
    cancelled=None,
) -> tuple[Path, list[Path]]:
    raw_inputs = request.input_paths or (
        [request.input_dir] if request.input_dir else []
    )
    sources: list[Path] = []
    for raw_input in raw_inputs:
        if not raw_input:
            continue
        source = Path(raw_input).expanduser().resolve()
        if not source.exists():
            raise ValueError(f"输入路径不存在: {source}")
        sources.append(source)

    files: list[Path] = []
    seen: set[str] = set()
    skip_videos = request.options.video_mode == "skip"
    for source in sources:
        _raise_if_cancelled(cancelled)
        for path in _resolve_supported_inputs(source, cancelled=cancelled):
            if (
                skip_videos
                and path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
            ):
                continue
            key = _path_key(path)
            if key in seen:
                continue
            seen.add(key)
            files.append(path)

    if not files:
        if skip_videos:
            raise ValueError(
                "输入路径中没有支持的图片（视频处理模式已设置为跳过视频）"
            )
        raise ValueError(
            f"输入路径中没有支持的媒体文件: {_request_input_label(request)}"
        )

    input_path = sources[0] if len(sources) == 1 else _common_input_root(files)
    return input_path, files


def _common_input_root(files: list[Path]) -> Path:
    if not files:
        return Path.cwd()
    roots = [path.parent for path in files]
    if len(roots) == 1:
        return roots[0]
    try:
        common_path = Path(os.path.commonpath([str(root) for root in roots]))
    except ValueError:
        return roots[0]
    return (
        common_path
        if common_path in roots and common_path.exists() and common_path.is_dir()
        else roots[0]
    )


def _resolve_supported_inputs(
    input_path: Path,
    *,
    cancelled=None,
) -> Iterable[Path]:
    supported = SUPPORTED_IMAGE_EXTENSIONS + SUPPORTED_VIDEO_EXTENSIONS
    if input_path.is_file():
        if input_path.suffix.lower() in supported:
            yield input_path
        return

    if input_path.is_dir():
        yield from _iter_supported_files(input_path, cancelled=cancelled)


def _chunked(items: list[Any], size: int) -> Iterable[list[Any]]:
    size = max(1, size)
    for index in range(0, len(items), size):
        yield items[index : index + size]


def _tracked_video_worker_count(item_count: int) -> int:
    if item_count <= 1 or not detect_gpu_available():
        return 1
    cpu_count = os.cpu_count() or 1
    # Each tracking worker owns a separate model and tracker. Keep this more
    # conservative than CPU-only decoding to avoid multiplying GPU memory use.
    return max(1, min(item_count, 2, cpu_count // 4))


def _fast_video_sample_worker_count(item_count: int) -> int:
    cpu_count = os.cpu_count() or 1
    # Reserve CPU capacity for frame preprocessing. The pipeline also caps each
    # codec's threads and applies backpressure when inference or storage is slow.
    return max(1, min(item_count, 8, cpu_count // 2))


def _unique_detection_items(items: Iterable[DetectionItem]) -> list[DetectionItem]:
    unique_items: list[DetectionItem] = []
    seen: set[str] = set()
    for item in items:
        key = _path_key(item.path)
        if not key or key in seen:
            continue
        seen.add(key)
        unique_items.append(item.model_copy(deep=True))
    return unique_items


def _path_key(path: str | Path) -> str:
    text = str(path or "").strip()
    if not text:
        return ""
    try:
        return str(Path(text).expanduser().resolve()).casefold()
    except Exception:
        return text.replace("\\", "/").casefold()


def _iter_supported_files(
    input_dir: Path,
    *,
    cancelled=None,
) -> Iterable[Path]:
    supported = set(SUPPORTED_IMAGE_EXTENSIONS + SUPPORTED_VIDEO_EXTENSIONS)
    image_files: list[Path] = []
    video_files: list[Path] = []
    if _is_generated_favorite_export_path(input_dir):
        return

    def scan_error(exc: OSError) -> None:
        raise MediaStorageError(exc.filename or input_dir, "扫描输入文件夹", exc) from exc

    for root, directory_names, file_names in os.walk(input_dir, onerror=scan_error):
        _raise_if_cancelled(cancelled)
        root_path = Path(root)
        directory_names[:] = sorted(
            name
            for name in directory_names
            if not _is_generated_favorite_export_path(root_path / name)
        )
        for file_name in sorted(file_names):
            _raise_if_cancelled(cancelled)
            path = root_path / file_name
            suffix = path.suffix.lower()
            if suffix not in supported:
                continue
            if suffix in SUPPORTED_IMAGE_EXTENSIONS:
                image_files.append(path)
            else:
                video_files.append(path)
    yield from image_files
    yield from video_files


def _is_generated_favorite_export_path(path: Path) -> bool:
    return any(
        part.endswith(("_收藏照片", "_收藏媒体"))
        for part in path.parts
    )


def _file_size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def _file_modified_at(path: Path) -> str | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).isoformat()
    except OSError:
        return None


def _build_fast_metadata_item(path: Path) -> DetectionItem:
    return DetectionItem(
        filename=path.name,
        path=str(path),
        file_type=path.suffix.lower().lstrip("."),
        modified_at=_file_modified_at(path),
        size_bytes=_file_size(path),
        review_status="pending",
    )


def _build_metadata_item(path: Path) -> DetectionItem:
    size_bytes = _file_size(path)

    if path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS:
        from .media_time import video_capture_time

        capture_time = video_capture_time(path)
        return DetectionItem(
            filename=path.name,
            path=str(path),
            file_type=path.suffix.lower().lstrip("."),
            modified_at=_file_modified_at(path),
            size_bytes=size_bytes,
            date_taken=capture_time.get("date_taken"),
            detection_data={"capture_time": capture_time},
            review_status="pending",
        )

    try:
        metadata, image = ImageMetadataExtractor.extract_metadata(str(path), path.name)
        width = metadata.get("宽度")
        height = metadata.get("高度")
        if image is not None:
            width = width or image.width
            height = height or image.height
            image.close()
        captured_at = metadata.get("拍摄日期对象")
        if isinstance(captured_at, datetime):
            date_taken = captured_at.isoformat()
        else:
            date_taken = metadata.get("拍摄日期")
            capture_time = metadata.get("拍摄时间")
            if date_taken and capture_time:
                date_taken = f"{date_taken}T{capture_time}"
        return DetectionItem(
            filename=path.name,
            path=str(path),
            file_type=path.suffix.lower().lstrip("."),
            date_taken=str(date_taken) if date_taken else None,
            modified_at=_file_modified_at(path),
            width=int(width) if width else None,
            height=int(height) if height else None,
            size_bytes=size_bytes,
            review_status="pending",
        )
    except Exception as exc:  # noqa: BLE001 - per-file errors should not fail the whole job
        return DetectionItem(
            filename=path.name,
            path=str(path),
            file_type=path.suffix.lower().lstrip("."),
            modified_at=_file_modified_at(path),
            size_bytes=size_bytes,
            error=str(exc),
            review_status="pending",
        )



def _dino_manifest_payload(model_path: str | Path | None) -> dict[str, Any] | None:
    if not model_path:
        return None
    path = Path(model_path).expanduser()
    if not path.is_file() or not path.name.endswith(".neri.json"):
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("backend") != "dinov3":
        return None
    from system.dinov3.runtime import read_manifest

    return read_manifest(path)


def _validate_dino_job_options(
    model_path: str | None,
    classification_model_path: str | None,
    video_mode: str,
) -> None:
    if (
        model_path
        and Path(model_path).suffix.lower() in {".tflite", ".litert"}
        and video_mode == "all"
    ):
        raise ValueError(
            "LiteRT 探测暂不支持完整视频追踪，请使用快速识别或跳过视频。"
        )
    payload = _dino_manifest_payload(classification_model_path)
    if payload is None:
        return
    if not model_path:
        raise ValueError(f"{model_display_name(payload)} 分类模型必须同时选择探测模型。")
    from system.dinov3.runtime import supports_tracked_video
    if video_mode == "all" and not supports_tracked_video(payload):
        raise ValueError(f"{model_display_name(payload)} 暂不支持视频完整识别，请选择跳过视频。")


def _persist_dino_observations(
    detector,
    paths: list[Path],
    items: list[DetectionItem],
    input_path: Path,
    *,
    source_paths: list[Path] | None = None,
    frame_indices: list[int | None] | None = None,
    timestamp_seconds: list[float | None] | None = None,
    preloaded_data: Any = None,
) -> None:
    return None


def _load_detector(model_path: str | None, classification_model_path: str | None = None,
                   model_acceleration: str = "auto"):
    from system.dino.image_processor import ImageProcessor

    resolved_model_path = _resolve_model_path(model_path) if model_path else None
    resolved_classification_path = _resolve_classification_model_path(classification_model_path)
    if classification_model_path and resolved_classification_path is None:
        raise FileNotFoundError(f"分类模型文件不存在: {classification_model_path}")
    if resolved_model_path is None and resolved_classification_path is None:
        raise ValueError("探测模型和分类模型至少需要选择一个。")

    suffix = resolved_model_path.suffix.lower() if resolved_model_path is not None else ""
    if suffix in {".tflite", ".litert"}:
        if resolved_classification_path is not None:
            raise ValueError(
                "LiteRT 探测暂不支持搭配分类模型；请取消分类模型或安装 PyTorch。"
            )
        from system.dino.litert_image_processor import LiteRtImageProcessor

        try:
            return LiteRtImageProcessor(str(resolved_model_path))
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "LiteRT 运行库未安装；请安装 requirements-privacy.txt 中的 "
                "ai-edge-litert，或安装 PyTorch 后使用 .pt 模型。"
            ) from exc
    if (
        resolved_model_path is not None
        and importlib.util.find_spec("torch") is None
        and resolved_classification_path is None
    ):
        raise RuntimeError(
            "当前环境未安装 PyTorch。请选择 .tflite LiteRT 探测模型，"
            "或在环境维护中安装 PyTorch。"
        )
    if (
        resolved_classification_path is not None
        and importlib.util.find_spec("torch") is None
    ):
        raise RuntimeError("分类模型需要 PyTorch；请安装 PyTorch 或取消分类模型。")

    dino_payload = _dino_manifest_payload(resolved_classification_path)
    if dino_payload is not None and resolved_model_path is None:
        raise ValueError(f"{model_display_name(dino_payload)} 分类模型必须同时选择探测模型。")
    if dino_payload is not None and importlib.util.find_spec("torch") is None:
        raise RuntimeError(f"{model_display_name(dino_payload)} 分类需要 PyTorch；请先安装 PyTorch 或取消分类模型。")

    detector = ImageProcessor(
        str(resolved_model_path) if resolved_model_path is not None else None
    )
    if resolved_classification_path is not None:
        if dino_payload is not None:
            from system.dinov3.runtime import load_dinov3_model

            runtime = load_dinov3_model(resolved_classification_path, model_acceleration=model_acceleration)
            detector.load_dino_classifier(runtime.classifier)
            detector.dino_registry = None
            detector.dino_feedback = None
            detector.dino_runtime = runtime
        else:
            detector.load_cls_model(str(resolved_classification_path))
    if (
        detector.model is None
        and detector.cls_model is None
        and getattr(detector, "dino_classifier", None) is None
    ):
        raise RuntimeError("未能加载所选的探测模型或分类模型。")
    return detector


def _detector_model_names(detector) -> dict[int, str]:
    model = getattr(detector, "model", None)
    if model is None:
        model = getattr(detector, "cls_model", None)
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        normalized: dict[int, str] = {}
        for raw_class_id, raw_name in names.items():
            try:
                class_id = int(raw_class_id)
            except (TypeError, ValueError):
                continue
            normalized[class_id] = str(raw_name)
        return normalized
    if isinstance(names, (list, tuple)):
        return {index: str(name) for index, name in enumerate(names)}
    return {}


def _selected_species_class_ids(detector, selected_species_names: list[str]) -> list[int] | None:
    selected_names = {
        _normalize_species_key(name)
        for name in selected_species_names
        if _normalize_species_key(name)
    }
    if not selected_names:
        return None

    translation_dict = getattr(detector, "translation_dict", {}) or {}
    matched_class_ids: list[int] = []
    for class_id, raw_name in _detector_model_names(detector).items():
        translated_name = str(translation_dict.get(raw_name, raw_name))
        display_name = (
            translated_name
            if translated_name == raw_name
            else f"{translated_name} ({raw_name})"
        )
        aliases = {
            _normalize_species_key(str(class_id)),
            _normalize_species_key(raw_name),
            _normalize_species_key(translated_name),
            _normalize_species_key(display_name),
        }
        if aliases & selected_names:
            matched_class_ids.append(class_id)

    return sorted(set(matched_class_ids)) if matched_class_ids else None


def _selected_inference_class_ids(
    detector,
    selected_species_names: list[str],
) -> list[int] | None:
    if (
        getattr(detector, "model", None) is not None
        and getattr(detector, "cls_model", None) is not None
    ):
        # With both models enabled the species selection refers to the
        # classifier that provides the final name. Keep all detector classes
        # so potentially relevant crops are not discarded before classifying.
        return None
    return _selected_species_class_ids(detector, selected_species_names)


def _normalize_species_key(value: str) -> str:
    return value.strip().casefold()


def _resolve_model_path(model_path: str | None) -> Path:
    default_model_dir = model_directory()
    if model_path:
        raw_candidate = Path(model_path).expanduser()
        if raw_candidate.is_absolute():
            candidate = raw_candidate
        else:
            named_model = default_model_dir / raw_candidate
            candidate = named_model if named_model.exists() else Path(resource_path(str(raw_candidate)))
    else:
        candidate = default_model_dir

    if candidate.is_dir():
        preferred_model = candidate / "11s_1225.pt"
        if preferred_model.exists():
            return preferred_model
        models = sorted(candidate.glob("*.pt"))
        if models:
            return models[0]
        lite_models = sorted(candidate.glob("*.tflite")) + sorted(
            candidate.glob("*.litert")
        )
        if lite_models:
            return lite_models[0]
        raise FileNotFoundError(f"模型文件夹中未找到 .pt/.tflite 模型: {candidate}")

    return candidate


def _resolve_classification_model_path(model_path: str | None) -> Path | None:
    if not model_path:
        return None
    raw_candidate = Path(model_path).expanduser()
    if raw_candidate.is_absolute():
        candidate = raw_candidate
    else:
        default_model_dir = classification_model_directory()
        named_model = default_model_dir / raw_candidate
        candidate = named_model if named_model.exists() else Path(resource_path(str(raw_candidate)))
    return candidate if candidate.exists() and candidate.is_file() else None


def _detection_db_search_roots(input_path: Path, output_dir: str | None) -> list[Path]:
    roots: list[Path] = []
    roots.append(input_path if input_path.is_dir() else input_path.parent)
    if output_dir:
        roots.append(Path(output_dir).expanduser())

    return _unique_existing_dirs(roots)


def _preview_detection_db_roots(
    input_path: Path,
    output_dir: str | None,
    files: list[Path],
) -> list[Path]:
    roots: list[Path] = [
        *_detection_db_search_roots(input_path, output_dir),
        *(path.parent for path in files),
    ]
    return _unique_existing_dirs(roots)


def _unique_existing_dirs(roots: Iterable[Path]) -> list[Path]:
    unique_roots: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        try:
            resolved = root.resolve()
        except OSError:
            resolved = root
        if resolved in seen or not resolved.exists() or not resolved.is_dir():
            continue
        seen.add(resolved)
        unique_roots.append(resolved)
    return unique_roots


def _candidate_detection_dbs(
    path: Path,
    search_roots: list[Path],
    *,
    recursive: bool = True,
) -> list[Path]:
    return _candidate_detection_dbs_for_roots(
        [path.parent, *search_roots],
        recursive=recursive,
    )


def _candidate_detection_dbs_for_roots(
    roots: list[Path],
    *,
    recursive: bool = True,
) -> list[Path]:
    candidates: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        try:
            resolved_root = root.resolve()
        except OSError:
            resolved_root = root
        if not resolved_root.exists() or not resolved_root.is_dir():
            continue

        try:
            from system.detection_db import get_db_path

            preferred = Path(get_db_path(str(resolved_root)))
            db_paths = [
                preferred,
                *sorted(resolved_root.glob("*.db"), key=lambda item: item.name.lower()),
            ]
            if recursive:
                db_paths.extend(
                    sorted(resolved_root.rglob("*.db"), key=lambda item: str(item).lower())
                )
        except Exception:
            db_paths = (
                sorted(resolved_root.rglob("*.db"), key=lambda item: str(item).lower())
                if recursive
                else sorted(resolved_root.glob("*.db"), key=lambda item: item.name.lower())
            )

        for db_path in db_paths:
            try:
                resolved_db = db_path.resolve()
            except OSError:
                resolved_db = db_path
            if resolved_db in seen or not resolved_db.exists() or not resolved_db.is_file():
                continue
            seen.add(resolved_db)
            candidates.append(resolved_db)

    return candidates


def _load_detection_index(
    search_roots: list[Path],
    *,
    recursive: bool = True,
    filenames: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for db_path in _candidate_detection_dbs_for_roots(search_roots, recursive=recursive):
        try:
            with closing(sqlite3.connect(str(db_path))) as conn:
                rows = conn.execute(
                    "SELECT base_name, image_filename, detection_json FROM detections"
                ).fetchall()
            for base_name, image_filename, detection_json in rows:
                if filenames is not None and str(image_filename) not in filenames:
                    continue
                if base_name in index:
                    continue
                data = json.loads(detection_json)
                if isinstance(data, dict):
                    index[str(base_name)] = data
        except Exception:
            continue
    return index


def _load_validation_index(search_roots: list[Path], *, recursive: bool = True) -> dict[str, bool]:
    index: dict[str, bool] = {}
    for db_path in _candidate_detection_dbs_for_roots(search_roots, recursive=recursive):
        try:
            with closing(sqlite3.connect(str(db_path))) as conn:
                rows = conn.execute("SELECT image_filename, is_validated FROM validation").fetchall()
            for image_filename, is_validated in rows:
                key = str(image_filename)
                if key not in index:
                    index[key] = bool(is_validated)
        except Exception:
            continue
    return index


def _load_detection_data_for_path(
    path: Path,
    search_roots: list[Path],
    *,
    recursive: bool = True,
) -> dict[str, Any]:
    """Read a source-local legacy DB; retain arguments for existing callers."""
    base_name = path.stem
    # A bare filename in another directory's legacy DB has no reliable
    # association with this file, even when the selected input is its ancestor.
    for db_path in _candidate_detection_dbs_for_roots([path.parent], recursive=False):
        try:
            with closing(sqlite3.connect(str(db_path))) as conn:
                row = conn.execute(
                    (
                        "SELECT image_filename, detection_json "
                        "FROM detections WHERE base_name = ?"
                    ),
                    (base_name,),
                ).fetchone()
                try:
                    validation = conn.execute(
                        "SELECT is_validated FROM validation WHERE image_filename = ?", (path.name,),
                    ).fetchone()
                except sqlite3.OperationalError:
                    validation = None
            if row is None or str(row[0]) != path.name:
                continue
            data = json.loads(row[1])
            if isinstance(data, dict):
                from system.dinov3.detection_categories import normalize_detector_categories
                return normalize_detector_categories(data, human_confirmed=bool(validation and validation[0]))
        except Exception:
            continue
    return {}


def _apply_validation_state(
    item: DetectionItem,
    filename: str,
    validation_index: dict[str, bool],
) -> DetectionItem:
    updates: dict[str, Any] = {}
    if filename in validation_index:
        updates["validated"] = validation_index[filename]
    if item.review_status is None:
        updates["review_status"] = "pending"
    if not updates:
        return item
    return item.model_copy(update=updates)


def _value_from_keys(data: dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return None


def _coerce_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coerce_int(value: Any) -> int | None:
    number = _coerce_float(value)
    if number is None:
        return None
    return int(round(number))


def _extract_species_list(data: dict[str, Any], boxes: list[dict[str, Any]] | None = None) -> list[str]:
    raw_species = _value_from_keys(data, ("物种名称", "species", "species_names"))
    species: list[str] = []
    if isinstance(raw_species, str):
        pieces = raw_species.replace("、", ",").replace("，", ",").split(",")
        species.extend(piece.strip() for piece in pieces)
    elif isinstance(raw_species, list):
        species.extend(str(item).strip() for item in raw_species)

    if boxes:
        species.extend(str(box.get("species", "")).strip() for box in boxes)

    ignored = {"", "空", "none", "None", "unknown", "Unknown"}
    unique_species: list[str] = []
    for item in species:
        if item in ignored or item in unique_species:
            continue
        unique_species.append(item)
    return unique_species


def _coerce_bbox(value: Any) -> list[float]:
    if isinstance(value, dict):
        value = [
            _value_from_keys(value, ("x1", "left", "xmin")),
            _value_from_keys(value, ("y1", "top", "ymin")),
            _value_from_keys(value, ("x2", "right", "xmax")),
            _value_from_keys(value, ("y2", "bottom", "ymax")),
        ]
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return []
    bbox: list[float] = []
    for item in value[:4]:
        number = _coerce_float(item)
        if number is None:
            return []
        bbox.append(number)
    return bbox


def _normalize_detection_boxes(
    data: dict[str, Any],
    *,
    file_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    raw_boxes = _value_from_keys(data, ("检测框", "detect_results", "objects"))
    if not isinstance(raw_boxes, list):
        raw_tracks = data.get("tracks")
        raw_boxes = _boxes_from_tracks(raw_tracks)
    if not isinstance(raw_boxes, list):
        return []

    boxes: list[dict[str, Any]] = []
    for box_index, raw_box in enumerate(raw_boxes):
        if not isinstance(raw_box, dict):
            continue
        bbox = _coerce_bbox(_value_from_keys(raw_box, ("边界框", "bbox", "box", "xyxy")))
        if not bbox:
            continue
        species = _value_from_keys(raw_box, ("物种", "species", "class_name", "name"))
        confidence = _coerce_float(_value_from_keys(raw_box, ("置信度", "confidence", "conf", "score")))
        candidates = _value_from_keys(raw_box, ("候选项", "candidates"))
        frame_index = _coerce_int(_value_from_keys(raw_box, ("frame_index", "frameIndex", "frame", "帧索引", "帧序号")))
        timestamp = _coerce_float(_value_from_keys(raw_box, ("timestamp", "time", "时间", "秒")))
        track_id = _value_from_keys(raw_box, ("track_id", "trackId", "id", "目标ID"))
        box_data = {
            "species": str(species or "Unknown"),
            "confidence": confidence,
            "bbox": bbox,
            "candidates": candidates if isinstance(candidates, list) else [],
        }
        candidate_metadata = None
        if isinstance(candidates, list):
            for candidate in candidates:
                if isinstance(candidate, dict) and candidate.get("observation_id"):
                    candidate_metadata = candidate
                    break
        metadata_source = candidate_metadata or raw_box
        observation_id = _value_from_keys(metadata_source, ("observation_id",))
        registry_id = _coerce_int(_value_from_keys(metadata_source, ("registry_id",)))
        predicted_species = _value_from_keys(metadata_source, ("predicted_species",))
        if predicted_species is None:
            predicted_species = _value_from_keys(metadata_source, ("best_known_species",))
        if predicted_species is None:
            predicted_species = _value_from_keys(raw_box, ("best_known_species",))
        if (
            observation_id is None
            and file_path is not None
            and is_dinov3_box_mapping(raw_box, data)
        ):
            observation_id = make_dinov3_observation_id(file_path, box_index, bbox)
        if observation_id is not None:
            box_data["observation_id"] = str(observation_id)
        elif file_path is not None and raw_boxes is data.get("检测框"):
            # Use the original database index, before any filtering. Do not
            # invent learning observations for YOLO boxes or derived tracks.
            box_data["edit_id"] = make_local_box_id(file_path, box_index, bbox)
        if registry_id is not None:
            box_data["registry_id"] = registry_id
        if predicted_species is not None:
            box_data["predicted_species"] = str(predicted_species)
        feedback_status = _value_from_keys(raw_box, ("feedback_status",))
        if feedback_status is not None:
            box_data["feedback_status"] = str(feedback_status)
        if frame_index is not None:
            box_data["frame_index"] = frame_index
        if timestamp is not None:
            box_data["timestamp"] = timestamp
        if track_id is not None:
            box_data["track_id"] = str(track_id)
        sequence_pending = raw_box.get("sequence_pending")
        if isinstance(sequence_pending, bool):
            box_data["sequence_pending"] = sequence_pending
        sequence_status = raw_box.get("sequence_status")
        if sequence_status is not None:
            box_data["sequence_status"] = str(sequence_status)
        rejection_cluster = raw_box.get("rejection_cluster")
        if isinstance(rejection_cluster, dict):
            box_data["rejection_cluster"] = dict(rejection_cluster)
        false_positive = raw_box.get("false_positive")
        if isinstance(false_positive, dict):
            box_data["false_positive"] = dict(false_positive)
        boxes.append(box_data)
    return boxes


def _boxes_from_tracks(raw_tracks: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_tracks, dict):
        return []

    boxes: list[dict[str, Any]] = []
    for track_id, points in raw_tracks.items():
        if not isinstance(points, list):
            continue
        species_votes: dict[str, int] = {}
        for point in points:
            if not isinstance(point, dict):
                continue
            species = str(_value_from_keys(point, ("species", "物种", "name", "class_name")) or "").strip()
            if species:
                species_votes[species] = species_votes.get(species, 0) + 1
        voted_species = max(species_votes.items(), key=lambda item: item[1])[0] if species_votes else "Unknown"

        for point in points:
            if not isinstance(point, dict):
                continue
            bbox = _coerce_bbox(point.get("bbox"))
            if not bbox:
                continue
            species = str(_value_from_keys(point, ("species", "物种", "name", "class_name")) or voted_species)
            frame_index = _coerce_int(_value_from_keys(point, ("frame_index", "frameIndex", "frame", "帧索引", "帧序号")))
            timestamp = _coerce_float(_value_from_keys(point, ("timestamp", "time", "时间", "秒")))
            box_data = {
                "species": voted_species if species == "Unknown" else species,
                "confidence": _coerce_float(_value_from_keys(point, ("confidence", "置信度", "conf", "score"))),
                "bbox": bbox,
                "candidates": [],
                "track_id": str(track_id),
            }
            if frame_index is not None:
                box_data["frame_index"] = frame_index
            if timestamp is not None:
                box_data["timestamp"] = timestamp
            boxes.append(box_data)
    return boxes


def _apply_detection_data(item: DetectionItem, detection_data: dict[str, Any]) -> DetectionItem:
    from .annotation_review import review_status_from_reviewed_data, with_annotation_review
    from .dinov3_image_feedback import restore_frozen_image_labels
    from system.dinov3.detection_categories import normalize_detector_categories
    detection_data = restore_frozen_image_labels(detection_data, Path(item.path))
    detection_data = normalize_detector_categories(detection_data, human_confirmed=item.validated is True)
    detection_data = with_annotation_review(Path(item.path), detection_data, item.validated is True)
    status = review_status_from_reviewed_data(detection_data)
    if "fp_features" in detection_data:
        detection_data = {k: v for k, v in detection_data.items() if k != "fp_features"}
    boxes = _normalize_detection_boxes(detection_data, file_path=item.path)
    species = _extract_species_list(detection_data, boxes)
    confidence = _coerce_float(_value_from_keys(detection_data, ("最低置信度", "confidence", "max_confidence")))
    if confidence is None and boxes:
        box_confidences = [box["confidence"] for box in boxes if box.get("confidence") is not None]
        confidence = min(box_confidences) if box_confidences else None
    return item.model_copy(
        update={
            "species": species,
            "confidence": confidence,
            "detection_boxes": boxes,
            "detection_data": detection_data,
            "review_status": status,
            **({"error": detection_data["error"]} if "error" in detection_data else {}),
        }
    )


def _serialize_detector_output(detector, detection: dict[str, Any]) -> dict[str, Any]:
    is_dinov3_detection = getattr(detector, "dinov3_classifier", None) is not None
    confidence_raw = _value_from_keys(detection, ("最低置信度", "confidence", "max_confidence"))
    raw_species = _value_from_keys(detection, ("物种名称", "species", "species_names"))
    species = raw_species if isinstance(raw_species, str) else ",".join(_extract_species_list({"species": raw_species}))
    boxes: list[dict[str, Any]] = []
    all_confidences: list[float] = []
    all_classes: list[float] = []
    names_map: dict[Any, str] = {}

    results = detection.get("detect_results") or []
    detection_output_seen = bool(results)
    detection_shape_valid = True
    detection_box_count = 0
    detection_box_indices: list[int] = []
    for result in results:
        result_boxes = getattr(result, "boxes", None)
        if result_boxes is None:
            detection_shape_valid = False
            continue
        box_count = len(result_boxes)
        box_start = detection_box_count
        detection_box_count += box_count
        detection_box_indices.extend(range(box_start, detection_box_count))

        names = getattr(result, "names", {}) or {}
        candidates_data = getattr(result, "candidates_data", {}) or {}
        selected_candidates_data = (
            getattr(result, "selected_candidates_data", {}) or {}
        )
        classification_filtered_boxes = (
            getattr(result, "classification_filtered_boxes", set()) or set()
        )
        translation_dict = getattr(detector, "translation_dict", {}) or {}
        names_map = {
            class_id: translation_dict.get(english_name, english_name)
            for class_id, english_name in names.items()
        }
        try:
            all_confidences = result_boxes.conf.tolist()
            all_classes = result_boxes.cls.tolist()
        except Exception:
            pass

        for index, box in enumerate(result_boxes):
            if index in classification_filtered_boxes:
                continue
            try:
                cls_id = int(box.cls.item())
                raw_name = names.get(cls_id, str(cls_id))
                translated_name = translation_dict.get(raw_name, raw_name)
                box_confidence = float(box.conf.item())
                bbox = [float(value) for value in box.xyxy.tolist()[0]]
            except Exception:
                continue

            candidates = candidates_data.get(index, [])
            if candidates:
                best_candidate = selected_candidates_data.get(
                    index,
                    candidates[0],
                )
                translated_name = str(best_candidate.get("name", translated_name))
                box_confidence = _coerce_float(best_candidate.get("conf")) or box_confidence

            box_data = {
                "物种": translated_name,
                "置信度": box_confidence,
                "边界框": bbox,
                "候选项": candidates if isinstance(candidates, list) else [],
            }
            if is_dinov3_detection:
                box_data.update(
                    {
                        "sequence_pending": True,
                        "sequence_status": "pending",
                    }
                )
            boxes.append(box_data)

    detection_data = {
        **backend_metadata(detector),
        "物种名称": species,
        "物种数量": detection.get("物种数量", ""),
        "最低置信度": confidence_raw,
        "检测时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "检测框": boxes,
        "分类候选项": detection.get("分类候选项", []),
        "confidence_priority": detection.get("confidence_priority"),
        "confidence_weights": detection.get("confidence_weights"),
        "all_confidences": all_confidences,
        "all_classes": all_classes,
        "names_map": names_map,
    }
    if is_dinov3_detection:
        detection_completed = detection_output_seen and detection_shape_valid
        detection_error = detection.get("error")
        if not detection_completed and not detection_error:
            detection_error = "图片未返回有效检测结果，请检查文件是否为空、损坏或无法解码。"
        detection_data.update(
            {
                "detection_completed": detection_completed,
                "error": detection_error,
                "detection_box_count": detection_box_count,
                "detection_box_indices": detection_box_indices,
                "sequence_completed": False,
                "sequence_pending": True,
                "sequence_status": "pending",
            }
        )
    return detection_data


def _save_detection_data_for_path(path: Path, detection_data: dict[str, Any], input_path: Path) -> None:
    _save_detection_data_batch([(path, detection_data)], input_path)


def _save_detection_data_batch(detections: Iterable[tuple[Path, dict[str, Any]]], input_path: Path) -> None:
    """Keep old-format DBs beside media, without mirroring filename keys upward."""
    payloads_by_root: dict[Path, list[tuple[str, str, dict[str, Any]]]] = {}
    validations_by_root: dict[Path, list[tuple[str, bool]]] = {}
    resolved_roots: dict[Path, Path] = {}
    for path, detection_data in detections:
        if not _checked_media_file(path):
            logger.info("Not saving detection data for deleted file: %s", path)
            continue
        root = path.parent
        if root not in resolved_roots:
            try:
                resolved_roots[root] = root.resolve()
            except OSError:
                resolved_roots[root] = root
        resolved = resolved_roots[root]
        payloads_by_root.setdefault(resolved, []).append(
            (path.stem, path.name, detection_data)
        )
        validations_by_root.setdefault(resolved, []).append((path.name, False))

    if not payloads_by_root:
        return

    try:
        from system.detection_db import (
            get_db_path,
            upsert_media_batch,
        )
    except Exception as exc:
        logger.warning("Detection DB bulk helpers unavailable: %s", exc)
        return

    for root, payloads in payloads_by_root.items():
        try:
            db_path = get_db_path(str(root))
            upsert_media_batch(db_path, payloads, validations_by_root.get(root, []))
        except (OSError, sqlite3.Error) as exc:
            raise MediaStorageError(root, "保存检测结果", exc) from exc


def _detect_image_batch(
    detector,
    paths: list[Path],
    items: list[DetectionItem],
    request: CreateJobRequest,
    input_path: Path,
    preloaded_data: Any = None,
    inference_batcher: InferenceBatcher | None = None,
    defer_sequence: bool = False,
) -> list[DetectionItem]:
    surviving_pairs = [
        (path, item)
        for path, item in zip(paths, items)
        if _checked_media_file(path)
    ]
    if not surviving_pairs:
        return []
    if len(surviving_pairs) != len(paths):
        paths = [path for path, _ in surviving_pairs]
        items = [item for _, item in surviving_pairs]
        preloaded_data = None
    try:
        selected_class_ids = _selected_inference_class_ids(
            detector,
            request.options.selected_species_names,
        )
        inference_batcher = inference_batcher or InferenceBatcher(request.options)
        detect_started = time.perf_counter()
        batches = inference_batcher.detect(
            detector,
            [str(path) for path in paths],
            conf=request.options.confidence,
            iou=request.options.iou,
            use_fp16=request.options.use_fp16,
            augment=request.options.use_augment,
            agnostic_nms=request.options.use_agnostic_nms,
            classes=selected_class_ids,
            imgsz=request.options.imgsz,
            confidence_priority=request.options.confidence_priority,
            selected_species_names=request.options.selected_species_names,
            preloaded_data=preloaded_data,
            **({"defer_dinov3_sequence": True} if defer_sequence else {}),
        )
        detect_elapsed = 0.0
        serialize_elapsed = 0.0
        persist_elapsed = 0.0
        detected_items: list[DetectionItem] = []
        detection_payloads: list[tuple[Path, dict[str, Any]]] = []
        for batch in batches:
            detect_elapsed += time.perf_counter() - detect_started
            batch_paths = paths[batch.start:batch.end]
            batch_items = items[batch.start:batch.end]
            serialize_started = time.perf_counter()
            for index, (path, item) in enumerate(zip(batch_paths, batch_items)):
                detection = batch.detections[index] if index < len(batch.detections) else {}
                if not isinstance(detection, dict):
                    detection = {}
                detection_data = _serialize_detector_output(detector, detection)
                if item.detection_data.get("burst_group_id") is not None:
                    detection_data["burst_group_id"] = item.detection_data["burst_group_id"]
                detection_payloads.append((path, detection_data))
                detected_items.append(_apply_detection_data(item, detection_data))
            serialize_elapsed += time.perf_counter() - serialize_started
            persist_started = time.perf_counter()
            _persist_dino_observations(
                detector, batch_paths, batch_items, input_path,
                preloaded_data=batch.preloaded_data,
            )
            persist_elapsed += time.perf_counter() - persist_started
            detect_started = time.perf_counter()
        save_started = time.perf_counter()
        _save_detection_data_batch(detection_payloads, input_path)
        save_elapsed = time.perf_counter() - save_started
        logger.info(
            (
                "Image batch backend timing: size=%d detect=%.3fs "
                "serialize=%.3fs persist=%.3fs save=%.3fs"
            ),
            len(paths),
            detect_elapsed,
            serialize_elapsed,
            persist_elapsed,
            save_elapsed,
        )
        return detected_items
    except MediaStorageError:
        raise
    except Exception as exc:  # noqa: BLE001 - preserve per-file metadata on batch failure
        if is_host_memory_error(exc):
            raise HostMemoryPressure("批量处理的主内存不足，已停止任务；释放内存后可继续。") from exc
        return [item.model_copy(update={"error": f"批量检测失败: {exc}"}) for item in items]


def _detect_image(detector, path: Path, item: DetectionItem, request: CreateJobRequest, input_path: Path) -> DetectionItem:
    try:
        selected_class_ids = _selected_inference_class_ids(
            detector,
            request.options.selected_species_names,
        )
        detections = detector.detect_batch_species(
            [str(path)],
            conf=request.options.confidence,
            iou=request.options.iou,
            use_fp16=request.options.use_fp16,
            augment=request.options.use_augment,
            agnostic_nms=request.options.use_agnostic_nms,
            classes=selected_class_ids,
            imgsz=request.options.imgsz,
            confidence_priority=request.options.confidence_priority,
            selected_species_names=request.options.selected_species_names,
        )
        detection = detections[0] if detections else {}
        _persist_dino_observations(detector, [path], [item], input_path)
        detection_data = _serialize_detector_output(detector, detection)
        _save_detection_data_for_path(path, detection_data, input_path)
        return _apply_detection_data(item, detection_data)
    except MediaStorageError:
        raise
    except Exception as exc:  # noqa: BLE001 - preserve metadata and report detection failure per file
        return item.model_copy(update={"error": f"检测失败: {exc}"})


def _detect_video(
    detector,
    path: Path,
    item: DetectionItem,
    request: CreateJobRequest,
    input_path: Path,
    cancelled=None,
) -> DetectionItem:
    classification_only = (
        getattr(detector, "model", None) is None
        and getattr(detector, "cls_model", None) is not None
    )
    if request.options.video_mode == "fast" or classification_only:
        return _detect_video_fast(detector, path, item, request, input_path, cancelled=cancelled)
    return _detect_video_track(detector, path, item, request, input_path, cancelled=cancelled)


def _detect_video_track(
    detector,
    path: Path,
    item: DetectionItem,
    request: CreateJobRequest,
    input_path: Path,
    cancelled=None,
) -> DetectionItem:
    output_dir: Path | None = None
    try:
        if getattr(detector, "dinov3_classifier", None) is not None:
            from system.dinov3.tracked_video import classify_tracked_video

            data = classify_tracked_video(
                detector, path, request.options, check_cancelled=lambda: _raise_if_cancelled(cancelled),
            )
            _raise_if_cancelled(cancelled)
            _save_detection_data_for_path(path, data, input_path)
            return _apply_detection_data(item, data)

        selected_class_ids = _selected_species_class_ids(
            detector,
            request.options.selected_species_names,
        )
        output_dir = _video_processing_temp_dir()
        extra_db_dir = str(path.parent)

        def status_callback(*_args):
            if cancelled is not None and cancelled():
                raise RuntimeError("用户取消任务")

        video_result = detector.detect_video_species(
            str(path),
            str(output_dir),
            use_fp16=request.options.use_fp16,
            iou=request.options.iou,
            conf=request.options.confidence,
            augment=request.options.use_augment,
            agnostic_nms=request.options.use_agnostic_nms,
            classes=selected_class_ids,
            status_callback=status_callback,
            vid_stride=request.options.vid_stride,
            imgsz=request.options.imgsz,
            extra_db_dir=extra_db_dir,
        )
        if video_result.get("status") != "success":
            return item.model_copy(update={"error": f"视频检测失败: {video_result.get('error', '未知错误')}"})

        detection_data: dict[str, Any] = {}
        json_path = video_result.get("json_path")
        if json_path:
            try:
                with Path(str(json_path)).open("r", encoding="utf-8") as handle:
                    loaded = json.load(handle)
                if isinstance(loaded, dict):
                    detection_data = loaded
            except Exception:
                detection_data = {}
        if not detection_data:
            # The processing directory belongs to this video invocation.
            from .preview_fast import load_detection_index_for_filenames
            detection_data = load_detection_index_for_filenames(
                _candidate_detection_dbs_for_roots(
                    [output_dir, path.parent], recursive=False,
                ),
                {path.name}, key_by_filename=True,
            ).get(path.name, {})
        if detection_data:
            _save_detection_data_for_path(path, detection_data, input_path)
            return _apply_detection_data(item, detection_data)
        return item
    except MediaStorageError:
        raise
    except Exception as exc:  # noqa: BLE001 - preserve metadata and report detection failure per file
        return item.model_copy(update={"error": f"视频检测失败: {exc}"})
    finally:
        if output_dir is not None:
            shutil.rmtree(output_dir, ignore_errors=True)


def _detect_video_fast(
    detector,
    path: Path,
    item: DetectionItem,
    request: CreateJobRequest,
    input_path: Path,
    cancelled=None,
) -> DetectionItem:
    return _detect_video_fast_batch(
        detector,
        [path],
        [item],
        request,
        input_path,
        cancelled=cancelled,
    )[0]


def _detect_video_fast_batch(
    detector,
    paths: list[Path],
    items: list[DetectionItem],
    request: CreateJobRequest,
    input_path: Path,
    cancelled=None,
    inference_batcher: InferenceBatcher | None = None,
    on_item_ready=None,
    on_video_features=None,
    result_signature=None,
) -> list[DetectionItem]:
    from .video_frames import VideoSampleResult, prepared_video_batches

    dino_classifier = getattr(detector, "dinov3_classifier", None)
    dino_collector = getattr(detector, "_dinov3_collector", None) if dino_classifier is not None else None
    dino_frame_keys: set[str] = set()
    result_items: list[DetectionItem | None] = [None] * len(paths)
    video_infos: list[dict[str, Any] | None] = [None] * len(paths)
    # DINO records also carry this frame's crops until sequence finalization.
    detections_by_video: list[list[tuple]] = [
        [] for _ in paths
    ]
    completed: set[int] = set()
    save_elapsed = 0.0

    def publish_finished(indices):
        nonlocal save_elapsed
        ready = []
        payloads = []
        for index in sorted(set(indices) - completed):
            result = result_items[index]
            info = video_infos[index]
            if result is None:
                if info is None or len(detections_by_video[index]) < len(info.get("frame_points", [])):
                    continue
                frame_records = sorted(detections_by_video[index], key=lambda record: record[0])
                if dino_classifier is not None:
                    from system.dinov3.video import finalize_video_frames

                    try:
                        deferred = (on_video_features(index, items[index], frame_records, info)
                                    if on_video_features is not None else None)
                        if deferred is not None:
                            ready.append((index, deferred))
                            payloads.append((paths[index], deferred.detection_data))
                            continue
                        frame_records = finalize_video_frames(
                            dino_classifier, paths[index], frame_records,
                            fps=info.get("fps") or 25, input_path=input_path,
                            frame_size=(info.get("width"),info.get("height")),
                            check_cancelled=lambda: _raise_if_cancelled(cancelled),
                        )
                    except Exception as exc:
                        _raise_if_cancelled(cancelled)
                        ready.append((index, items[index].model_copy(
                            update={"error": f"视频序列判定失败: {exc}"},
                        )))
                        continue
                data = _build_fast_video_detection_data(
                    detector, paths[index], info,
                    frame_records,
                    video_mode=request.options.video_mode,
                )
                if dino_classifier is not None:
                    data.update(sequence_completed=True, sequence_pending=False, sequence_status="complete")
                    if items[index].detection_data.get("capture_time") is not None:
                        data["capture_time"] = items[index].detection_data["capture_time"]
                    if result_signature is not None:
                        data["video_inference_signature"] = result_signature
                        data["video_source_stamp"] = info.get("source_stamp")
                result = _apply_detection_data(items[index], data)
                payloads.append((paths[index], data))
            ready.append((index, result))
        if payloads:
            started = time.perf_counter()
            _save_detection_data_batch(payloads, input_path)
            save_elapsed += time.perf_counter() - started
        for index, result in ready:
            result_items[index] = result
            completed.add(index)
            detections_by_video[index].clear()
            if on_item_ready is not None:
                on_item_ready(index, result)

    try:
        batch_started = time.perf_counter()
        sample_count = max(1, int(request.options.vid_stride or 1))
        classification_only = (
            getattr(detector, "model", None) is None
            and getattr(detector, "cls_model", None) is not None
        )
        frame_stride = sample_count if classification_only and request.options.video_mode == "all" else None
        sample_workers = _fast_video_sample_worker_count(len(paths))
        decoder_threads = max(1, min(4, (os.cpu_count() or 1) // sample_workers))
        selected_class_ids = _selected_inference_class_ids(
            detector, request.options.selected_species_names,
        )
        frame_count = 0
        pipeline_wait = 0.0
        preload_elapsed = 0.0
        inference_elapsed = 0.0
        persistence_elapsed = 0.0
        serialize_elapsed = 0.0
        inference_batcher = inference_batcher or InferenceBatcher(request.options)
        # Feed the engine whole batches in file order. Larger host batches can
        # split at the RAM limit and change which frames share an FP16 pass.
        use_engine_batches = (
            frame_stride is None and backend_metadata(detector).get("detector_backend") == "tensorrt"
        )

        def video_batch_size():
            size = inference_batcher.batch_size
            return min(size, ENGINE_MAX_BATCH) if use_engine_batches else size

        stream = prepared_video_batches(
            paths, sample_count=sample_count,
            batch_size=video_batch_size,
            workers=sample_workers, decoder_threads=decoder_threads,
            preload=detector.preload_frame_data,
            frame_stride=frame_stride, cancelled=cancelled,
        )
        wait_started = time.perf_counter()
        with closing(stream):
            for value in stream:
                pipeline_wait += time.perf_counter() - wait_started
                _raise_if_cancelled(cancelled)
                if isinstance(value, VideoSampleResult):
                    if value.error is not None:
                        result_items[value.video_index] = items[value.video_index].model_copy(
                            update={"error": f"视频快速检测失败: {value.error}"}
                        )
                    else:
                        video_infos[value.video_index] = value.info
                    publish_finished([value.video_index])
                    wait_started = time.perf_counter()
                    continue

                frames = value.frames
                frame_count += len(frames)
                preload_elapsed += value.preload_seconds
                original_paths = [paths[frame.video_index] for frame in frames]
                inference_paths = [str(path) for path in original_paths]
                if dino_classifier is not None:
                    from system.dinov3.video import video_frame_key

                    inference_paths = [video_frame_key(path, frame.frame_index)
                                       for path, frame in zip(original_paths, frames)]
                    dino_frame_keys.update(inference_paths)
                frame_items = [items[frame.video_index] for frame in frames]
                inference_started = time.perf_counter()
                batches = inference_batcher.detect(
                    detector,
                    inference_paths,
                    conf=request.options.confidence,
                    iou=request.options.iou,
                    use_fp16=request.options.use_fp16,
                    augment=request.options.use_augment,
                    agnostic_nms=request.options.use_agnostic_nms,
                    classes=selected_class_ids,
                    imgsz=request.options.imgsz,
                    confidence_priority=request.options.confidence_priority,
                    selected_species_names=request.options.selected_species_names,
                    preloaded_data=value.preloaded_data,
                    **({"defer_dinov3_sequence": True} if dino_classifier is not None else {}),
                    check_cancelled=lambda: _raise_if_cancelled(cancelled),
                )
                for batch in batches:
                    inference_elapsed += time.perf_counter() - inference_started
                    _raise_if_cancelled(cancelled)
                    batch_frames = frames[batch.start:batch.end]
                    batch_paths = original_paths[batch.start:batch.end]
                    persistence_started = time.perf_counter()
                    _persist_dino_observations(
                        detector, batch_paths, frame_items[batch.start:batch.end], input_path,
                        source_paths=batch_paths,
                        frame_indices=[frame.frame_index for frame in batch_frames],
                        timestamp_seconds=[frame.frame_index / frame.fps for frame in batch_frames],
                        preloaded_data=batch.preloaded_data,
                    )
                    persistence_elapsed += time.perf_counter() - persistence_started
                    _raise_if_cancelled(cancelled)
                    serialize_started = time.perf_counter()
                    for index, frame in enumerate(batch_frames):
                        if frame.video_index in completed:
                            continue
                        detection = batch.detections[index] if index < len(batch.detections) else {}
                        if not isinstance(detection, dict):
                            detection = {}
                        record = (frame.frame_order, frame.frame_index,
                                  _serialize_detector_output(detector, detection))
                        if dino_classifier is not None:
                            import hashlib
                            record[2]["_frame_digest"] = hashlib.sha256(memoryview(frame.bgr)).hexdigest()
                            frame_key = inference_paths[batch.start + index]
                            frame_crops = dino_collector.get_crops_for_path(frame_key)
                            record[2]["检测框"] = [dict(
                                物种="Unknown", 边界框=list(crop.bbox), raw_det_conf=crop.detection_confidence,
                                sequence_pending=True, sequence_status="pending",
                            ) for crop in frame_crops]
                            review = getattr(dino_collector, "review_prebuilder", None)
                            if frame_crops and review is not None:
                                review.remember_frame(paths[frame.video_index], frame.frame_index, frame.bgr)
                            record += (frame_crops,)
                        detections_by_video[frame.video_index].append(record)
                    if dino_collector is not None:
                        batch_keys = inference_paths[batch.start:batch.end]
                        dino_collector.discard_paths(batch_keys)
                        dino_frame_keys.difference_update(batch_keys)
                    serialize_elapsed += time.perf_counter() - serialize_started
                    publish_finished(frame.video_index for frame in batch_frames)
                    inference_started = time.perf_counter()
                wait_started = time.perf_counter()

        _raise_if_cancelled(cancelled)
        serialize_started = time.perf_counter()
        for index, (path, item) in enumerate(zip(paths, items)):
            if index in completed:
                continue
            info = video_infos[index]
            if info is None or len(detections_by_video[index]) != len(info.get("frame_points", [])):
                result_items[index] = item.model_copy(
                    update={"error": "视频快速检测失败: 无法从视频中提取有效帧"}
                )
        publish_finished(range(len(paths)))
        serialize_elapsed += time.perf_counter() - serialize_started
        logger.info(
            (
                "Fast video batch timing: videos=%d sample_workers=%d decoder_threads=%d "
                "frames=%d pipeline_wait=%.3fs preload=%.3fs infer=%.3fs "
                "persistence=%.3fs serialize=%.3fs save=%.3fs total=%.3fs"
            ),
            len(paths), sample_workers, decoder_threads, frame_count,
            pipeline_wait, preload_elapsed, inference_elapsed, persistence_elapsed,
            serialize_elapsed, save_elapsed, time.perf_counter() - batch_started,
        )
        return [result if result is not None else item for item, result in zip(items, result_items)]
    except MediaStorageError:
        raise
    except Exception as exc:
        _raise_if_cancelled(cancelled)
        for index in range(len(paths)):
            if index not in completed:
                result_items[index] = items[index].model_copy(
                    update={"error": f"视频批量快速检测失败: {exc}"},
                )
        publish_finished(range(len(paths)))
        return result_items
    finally:
        if dino_collector is not None:
            dino_collector.discard_paths(dino_frame_keys)


def _raise_if_cancelled(cancelled) -> None:
    if cancelled is not None and cancelled():
        raise RuntimeError("用户取消任务")


def _build_fast_video_detection_data(
    detector,
    path: Path,
    video_info: dict[str, Any],
    frame_detections: list[tuple[int, int, dict[str, Any]]],
    video_mode: str = "fast",
) -> dict[str, Any]:
    from collections import Counter

    species_votes: Counter[str] = Counter()
    max_counts: dict[str, int] = {}
    boxes: list[dict[str, Any]] = []
    min_confidence: float | None = None
    names_map: dict[Any, str] = {}
    all_confidences: list[float] = []
    all_classes: list[float] = []
    fps = video_info.get("fps") or 25

    for _frame_order, frame_index, detection_data in frame_detections:
        frame_species = _extract_species_list(detection_data)
        if detection_data.get("sequence_completed") is True:
            # Rejected DINO targets still occupy boxes and count as Unknown.
            # The generic species extractor deliberately omits that label.
            frame_species = [name.strip() for name in str(detection_data.get("物种名称") or "").split(",")
                             if name.strip() not in {"", "空"}]
        for species in frame_species:
            species_votes[species] += 1
        raw_counts = str(detection_data.get("物种数量") or "")
        count_values = [value.strip() for value in raw_counts.replace("，", ",").split(",")]
        for species_index, species in enumerate(frame_species):
            count = 1
            if species_index < len(count_values):
                count = int(count_values[species_index]) if count_values[species_index].isdigit() else 1
            max_counts[species] = max(max_counts.get(species, 0), count)

        confidence = _coerce_float(detection_data.get("最低置信度"))
        if confidence is not None:
            min_confidence = confidence if min_confidence is None else min(min_confidence, confidence)
        names_map.update(detection_data.get("names_map") or {})
        all_confidences.extend(detection_data.get("all_confidences") or [])
        all_classes.extend(detection_data.get("all_classes") or [])
        timestamp = frame_index / fps if fps else None
        for box in detection_data.get("检测框") or []:
            if not isinstance(box, dict):
                continue
            box_data = dict(box)
            box_data["frame_index"] = frame_index
            box_data["timestamp"] = timestamp
            boxes.append(box_data)

    species_names = list(max_counts.keys())
    total_frames = int(video_info.get("total_frames") or 0)
    return {
        **backend_metadata(detector),
        "video_source": str(path),
        "error": None,
        "video_mode": video_mode,
        "sampled_frames": video_info.get("frame_points") or [],
        "width": int(video_info.get("width") or 0),
        "height": int(video_info.get("height") or 0),
        "total_frames": total_frames,
        "total_frames_processed": total_frames,
        "vid_stride": 1,
        "物种名称": ",".join(species_names) if species_names else "空",
        "物种数量": ",".join(str(max_counts[name]) for name in species_names) if species_names else "空",
        "最低置信度": f"{min_confidence:.3f}" if min_confidence is not None else None,
        "检测时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "检测框": boxes,
        "all_confidences": all_confidences,
        "all_classes": all_classes,
        "names_map": names_map,
        "species_votes": dict(species_votes),
    }


def _video_processing_temp_dir() -> Path:
    import tempfile

    return Path(tempfile.mkdtemp(prefix="neri_video_track_"))


DEFAULT_EXPORT_COLUMNS = [
    "文件名",
    "相对路径",
    "格式",
    "检测状态",
    "拍摄日期",
    "拍摄时间",
    "工作天数",
    "物种名称",
    "学名",
    "目名",
    "目拉丁名",
    "科名",
    "科拉丁名",
    "属名",
    "属拉丁名",
    "物种类型",
    "物种数量",
    "最低置信度",
    "独立探测首只",
    "备注",
]

def _update_species_database(species_name_str: str, species_type_str: str) -> None:
    """如果前端传来了物种名称和物种类型，则自动更新至物种数据库以供后续使用。"""
    if not species_name_str or not species_type_str:
        return

    # 按中英文逗号分割并清理空格
    names = [n.strip() for n in species_name_str.replace("，", ",").split(",") if n.strip()]
    types = [t.strip() for t in species_type_str.replace("，", ",").split(",") if t.strip()]

    if not names or not types:
        return

    db_path = Path(resource_path("res/species_database.db"))
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(db_path)) as conn:
            cursor = conn.cursor()
            # 兼容：如果表不存在则自动创建，匹配 load_species_types 查询的 'species' 表
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS species (
                    中文名 TEXT PRIMARY KEY,
                    物种类型 TEXT
                )
            """)

            for i, name in enumerate(names):
                if name in ("空", "未知鸟"):
                    continue
                # 若类型的数量少于物种数量，则使用最后一个类型补齐
                t = types[i] if i < len(types) else types[-1]
                
                if t and t != "待补全" and t != "空":
                    row = cursor.execute("SELECT 中文名 FROM species WHERE 中文名 = ?", (name,)).fetchone()
                    if row:
                        cursor.execute("UPDATE species SET 物种类型 = ? WHERE 中文名 = ?", (t, name))
                    else:
                        cursor.execute("INSERT INTO species (中文名, 物种类型) VALUES (?, ?)", (name, t))
            conn.commit()
    except Exception as e:
        print(f"Failed to auto-update species_database.db: {e}")


def _learnable_observations_for_file(
    classification_model_path: str,
    file_path: Path,
):
    """Keep joint-model annotations local; reviewed learning has its own service."""
    return []


def _eligible_auto_feedback(observations):
    learnable = [observation for observation in observations if getattr(observation, "id", "")]
    return learnable[0] if len(learnable) == 1 else None


def _checkpoint_species_for_model(classification_model_path: str) -> set[str] | None:
    return None


def _record_validation_registry_feedback(
    classification_model_path: str,
    observation,
    operation_id: str,
    confirmed_species: str,
):
    return None


def _record_validation_feedback(
    classification_model_path: str,
    observation,
    operation_id: str,
    action: str,
    confirmed_species: str | None,
):
    return None


def mark_validation_item(request: ValidationMarkRequest) -> DetectionItem:
    items = mark_validation_items(
        ValidationBatchMarkRequest(
            input_path=request.input_path,
            file_paths=[request.file_path],
            action=request.action,
            species_name=request.species_name,
            species_count=request.species_count,
            species_type=request.species_type,
            remark=request.remark,
            classification_model_path=request.classification_model_path,
            feedback_operation_id=request.feedback_operation_id,
            confidence_settings=getattr(request, "confidence_settings", None),
            min_frame_ratio=getattr(request, "min_frame_ratio", 0.0),
        )
    )
    if not items:
        raise ValueError("没有可标记的文件")
    return items[0]


def mark_validation_items(request: ValidationBatchMarkRequest) -> list[DetectionItem]:
    input_path = Path(request.input_path).expanduser().resolve()
    if not input_path.exists():
        raise ValueError(f"输入路径不存在: {input_path}")

    paths: list[Path] = []
    seen_paths: set[Path] = set()
    for raw_path in request.file_paths:
        path = Path(raw_path).expanduser().resolve()
        if not path.exists() or not path.is_file():
            raise ValueError(f"文件不存在: {path}")
        if path in seen_paths:
            continue
        seen_paths.add(path)
        paths.append(path)
    if not paths:
        return []

    detection_indexes: dict[Path, dict[str, dict[str, Any]]] = {}
    filenames = {path.name for path in paths}

    def detection_data_for(path: Path) -> dict[str, Any]:
        for root in _unique_existing_dirs([path.parent]):
            index = detection_indexes.get(root)
            if index is None:
                index = _load_detection_index(
                    [root],
                    recursive=False,
                    filenames=filenames,
                )
                detection_indexes[root] = index
            data = index.get(path.stem)
            if isinstance(data, dict):
                return dict(data)
        return {}

    updates: list[tuple[Path, dict[str, Any], bool | None]] = []
    updated_items: list[DetectionItem] = []
    species_database_updates: set[tuple[str, str]] = set()
    for path in paths:
        detection_data, validated = _build_validation_update(
            request,
            path,
            detection_data_for(path),
        )
        updates.append((path, detection_data, validated))

        item = _build_fast_metadata_item(path)
        item = item.model_copy(update={"validated": validated})
        if detection_data:
            item = _apply_detection_data(item, detection_data)
        updated_items.append(item)

        if request.species_type is not None:
            species_type = request.species_type.strip()
            species_name = str(detection_data.get("物种名称") or "").strip()
            if species_name and species_type:
                species_database_updates.add((species_name, species_type))

    _persist_validation_updates(updates, input_path)
    for species_name, species_type in species_database_updates:
        _update_species_database(species_name, species_type)

    # Only journal after the user's local decision is saved. Compression/network run
    # on an independent worker; this optional feature must never break annotation.
    try:
        from system.training import get_queue
        contribution_queue = get_queue()
        enqueue_many_async = getattr(contribution_queue, "enqueue_many_async", None)
        if callable(enqueue_many_async):
            enqueue_many_async(
                (path, detection_data, validated is True)
                for path, detection_data, validated in updates
            )
        else:
            for path, detection_data, validated in updates:
                contribution_queue.enqueue(path, detection_data, validated=validated is True)
    except Exception as error:
        logger.warning("Training queue unavailable (%s)", type(error).__name__)

    return updated_items


def _build_validation_update(
    request: ValidationMarkRequest | ValidationBatchMarkRequest,
    path: Path,
    existing_data: dict[str, Any],
) -> tuple[dict[str, Any], bool | None]:
    from system.dinov3.detection_categories import normalize_detector_categories
    repaired = normalize_detector_categories(existing_data)
    human_confirmed = False
    if repaired is not existing_data:
        from .preview_fast import load_validation_index_for_filenames
        flags = load_validation_index_for_filenames(
            _candidate_detection_dbs_for_roots([path.parent], recursive=False), {path.name})
        human_confirmed = flags.get(path.name) is True
    existing_data = dict(existing_data if human_confirmed else repaired)
    existing_item = _build_fast_metadata_item(path)
    if human_confirmed:
        existing_item = existing_item.model_copy(update={"validated": True})
    if existing_data:
        existing_item = _apply_detection_data(existing_item, existing_data)
    validated: bool | None = True
    detection_data = existing_data

    if request.action == "unverified":
        if detection_data.get("最低置信度") == "人工校验":
            for key in ["最低置信度", "物种名称", "物种类型", "物种数量", "备注", "检测时间"]:
                detection_data.pop(key, None)
        validated = None
    else:
        species_name = (request.species_name or "").strip()
        species_count = (request.species_count or "").strip()

        if request.action == "empty":
            species_name = "空"
            species_count = "空"
        elif request.action == "correct":
            annotation = detection_data.get("image_annotation")
            manual = detection_data.get("最低置信度") == "人工校验" or (
                isinstance(annotation, dict) and annotation.get("source") == "human"
            )
            has_evidence = any(key in detection_data for key in (
                "tracks", "检测框", "分类候选项", "all_classes",
            ))
            if not manual and has_evidence:
                from system.data_processor import (
                    _resolve_confidence_settings, select_image_detections, select_track_detections,
                )

                thresholds = _resolve_confidence_settings(
                    getattr(request, "confidence_settings", None) or {"global": 0.25},
                )
                if "tracks" in detection_data:
                    counts, _ = select_track_detections(
                        detection_data, thresholds, getattr(request, "min_frame_ratio", 0.0),
                    )
                else:
                    counts, _ = select_image_detections(detection_data, thresholds)
                species_name = species_name or ",".join(counts) or "空"
                if not species_count:
                    names = [name.strip() for name in re.split("[,，、]", species_name) if name.strip()]
                    species_count = (
                        ",".join(str(counts.get(name, 1)) for name in names)
                        if species_name != "空" else "空"
                    )
            else:
                species_name = species_name or str(detection_data.get("物种名称") or "").strip()
                if not species_name and existing_item.species:
                    species_name = ",".join(existing_item.species)
                species_count = species_count or str(detection_data.get("物种数量") or "").strip()
                if not species_count:
                    species_count = (
                        ",".join("1" for name in re.split("[,，、]", species_name) if name.strip())
                        if species_name and species_name != "空" else "空"
                    )

        old_species = tuple(name.strip() for name in re.split(
            "[,，、]", str(existing_data.get("物种名称") or ""),
        ) if name.strip())
        new_species = tuple(name.strip() for name in re.split("[,，、]", species_name) if name.strip())
        if request.species_type is None and species_name and (
            species_name == "空" or old_species != new_species
        ):
            detection_data.pop("物种类型", None)
        if species_name:
            detection_data["物种名称"] = species_name
        if species_count:
            detection_data["物种数量"] = species_count
        if request.species_type is not None:
            species_type = request.species_type.strip()
            if species_type:
                detection_data["物种类型"] = species_type
            else:
                detection_data.pop("物种类型", None)
        if request.remark is not None:
            detection_data["备注"] = request.remark
        detection_data["最低置信度"] = "人工校验"
        detection_data["检测时间"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    return detection_data, validated


def export_validation_data(request: ValidationExportRequest) -> ValidationExportResponse:
    input_path = Path(request.input_path).expanduser().resolve()
    if not input_path.exists():
        raise ValueError(f"输入路径不存在: {input_path}")
    if request.per_directory and (not input_path.is_dir() or request.output_path):
        raise ValueError("逐目录导出需要输入文件夹，且不能指定单个输出文件")

    files = list(_resolve_supported_inputs(input_path))
    if not files:
        raise ValueError(f"输入路径中没有支持的媒体文件: {input_path}")

    # Export always uses a fresh, full projection. A background preview (or a
    # late client list of empty photos) is never authoritative for deletion.
    from .false_positive_index import database_stamp
    camera_dirs = sorted({path.parent for path in files})

    def annotation_versions():
        return {db: database_stamp(db) for db in
                _candidate_detection_dbs_for_roots(camera_dirs, recursive=False)}

    export_versions = annotation_versions()

    def check_export_versions():
        if annotation_versions() != export_versions:
            raise RuntimeError("导出期间标注发生变化，请重新导出。")

    detection_index, export_validation_index = load_media_indexes(
        files, _candidate_detection_dbs_for_roots, include_validation=True,
    )
    rows_by_directory: dict[Path, list[dict[str, Any]]] = {}
    relative_root = input_path if input_path.is_dir() else input_path.parent
    from .dinov3_image_feedback import restore_frozen_image_labels
    from system.dinov3.detection_categories import normalize_detector_categories

    records: dict[Path, dict[str, Any]] = {}
    validated: set[Path] = set()
    metadata_by_path: dict[Path, dict[str, Any]] = {}
    for path in files:
        metadata_by_path[path] = _build_export_metadata(path)
        detection_data = detection_index.get(str(path))
        if detection_data:
            detection_data = restore_frozen_image_labels(detection_data, path)
            human_confirmed = export_validation_index.get(str(path)) is True
            detection_data = normalize_detector_categories(
                detection_data, human_confirmed=human_confirmed)
            records[path] = detection_data
        if export_validation_index.get(str(path)) is True:
            validated.add(path)

    from .false_positive import annotate_records
    annotated_records = annotate_records(records, validated, for_export=True)
    from .annotation_review import review_status_from_reviewed_data

    for path in files:
        metadata = metadata_by_path[path]
        detection_data = annotated_records.get(path, records.get(path))
        if detection_data:
            metadata.update({key: value for key, value in detection_data.items() if key != "fp_features"})
        metadata["review_status"] = (
            review_status_from_reviewed_data(detection_data)
            if detection_data
            else "pending"
        )
        metadata["文件名"] = path.name
        metadata["格式"] = path.suffix.lstrip(".").upper()
        metadata["相对路径"] = path.relative_to(relative_root).as_posix()
        metadata["检测状态"] = (
            "人工校验" if detection_data and detection_data.get("最低置信度") == "人工校验"
            else "已检测" if detection_data else "未检测"
        )
        metadata["_source_path"] = str(path)
        rows_by_directory.setdefault(path.parent, []).append(metadata)

    from system.data_processor import DataProcessor, summarize_auto_exclusions

    confidence_settings = dict(request.confidence_settings or {"global": 0.25})
    excluded_box_count = 0
    excluded_file_count = 0
    protected_empty_keys: set[str] = set()
    for path in files:
        detection_data = annotated_records.get(path)
        if not detection_data:
            continue
        file_excluded_count, auto_emptied = summarize_auto_exclusions(
            detection_data, confidence_settings,
        )
        # Never delete an automatic empty or a mixed photo on a stale empty-list request.
        if auto_emptied or file_excluded_count or detection_data.get("annotation_review"):
            protected_empty_keys.add(_path_key(path))
        if file_excluded_count:
            excluded_box_count += file_excluded_count
            excluded_file_count += 1

    processed_data: list[dict[str, Any]] = []
    processed_by_directory: dict[Path, list[dict[str, Any]]] = {}
    # Camera folders have independent event timelines and deployment dates.
    for directory, rows in rows_by_directory.items():
        # The date sort is stable: resolve same-second ties in CSV display order.
        rows.sort(key=_export_filename_sort_key)
        camera_rows = DataProcessor.process_independent_detection(
            rows, confidence_settings, min_frame_ratio=request.min_frame_ratio,
        )
        earliest_date = min(
            (row["拍摄日期对象"] for row in rows
             if isinstance(row.get("拍摄日期对象"), datetime)),
            default=None,
        )
        if earliest_date:
            camera_rows = DataProcessor.calculate_working_days(camera_rows, earliest_date)
        camera_rows.sort(key=_export_filename_sort_key)
        processed_data.extend(camera_rows)
        processed_by_directory[directory] = camera_rows

    processed_data.sort(key=_export_filename_sort_key)

    check_export_versions()
    columns = request.columns_to_export or DEFAULT_EXPORT_COLUMNS
    output_paths: list[Path] = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batches = (
        ((directory, rows) for directory, rows in sorted(
            processed_by_directory.items(), key=lambda entry: str(entry[0]).lower(),
        ))
        if request.per_directory else ((input_path, processed_data),)
    )
    for directory, rows in batches:
        output_path = _resolve_validation_export_path(directory, request, timestamp=timestamp)
        try:
            success = DataProcessor.export_to_excel(
                rows,
                str(output_path),
                confidence_settings,
                file_format=request.file_format,
                columns_to_export=columns,
                min_frame_ratio=request.min_frame_ratio,
            )
        except Exception as exc:
            completed = "、".join(str(path) for path in output_paths)
            raise RuntimeError(f"导出文件失败：{directory}。已生成：{completed or '无'}。原因：{exc}") from exc
        if not success:
            completed = "、".join(str(path) for path in output_paths)
            raise RuntimeError(f"导出文件失败：{directory}。已生成：{completed or '无'}")
        output_paths.append(output_path)

    favorite_output_dir: Path | None = None
    favorite_exported_count = 0
    deleted_empty_photo_count = 0
    empty_photo_delete_failed_count = 0
    try:
        if request.export_favorite_photos:
            species_by_path = _export_species_by_path(processed_data)
            for output_path in output_paths:
                directory_files = (
                    [path for path in files if path.parent == output_path.parent]
                    if request.per_directory else files
                )
                favorite_dir, count = _export_favorite_photos(
                    directory_files, request.favorite_photo_paths, output_path, species_by_path,
                )
                if favorite_output_dir is None:
                    favorite_output_dir = favorite_dir
                favorite_exported_count += count

        if request.delete_empty_photos:
            check_export_versions()
            species_now = _export_species_by_path(processed_data)
            for path in records:
                key = _path_key(path)
                if species_now.get(key) != "空":
                    protected_empty_keys.add(key)
            (
                deleted_empty_photo_count,
                empty_photo_delete_failed_count,
            ) = _delete_empty_photos(
                files,
                request.empty_photo_paths,
                protected_keys=protected_empty_keys,
            )
    except Exception as exc:
        completed = "、".join(str(path) for path in output_paths)
        raise RuntimeError(f"导出后处理失败。已生成：{completed}。原因：{exc}") from exc

    return ValidationExportResponse(
        output_path=str(output_paths[0]),
        output_paths=[str(path) for path in output_paths],
        file_format=request.file_format,
        exported_count=len(processed_data),
        favorite_output_dir=str(favorite_output_dir) if favorite_output_dir else None,
        favorite_exported_count=favorite_exported_count,
        deleted_empty_photo_count=deleted_empty_photo_count,
        empty_photo_delete_failed_count=empty_photo_delete_failed_count,
        excluded_box_count=excluded_box_count,
        excluded_file_count=excluded_file_count,
    )


_FILENAME_SORT_PART_PATTERN = re.compile(r"\d+|\D+")


def _export_filename_sort_key(row: dict[str, Any]) -> tuple[tuple[int, int | str, int | str], ...]:
    filename = str(row.get("文件名") or row.get("filename") or "")
    parts: list[tuple[int, int | str, int | str]] = []
    for part in _FILENAME_SORT_PART_PATTERN.findall(filename):
        if part.isdigit():
            parts.append((0, int(part), len(part)))
        else:
            parts.append((1, part.casefold(), part))
    return tuple(parts)


def _reload_validation_item(path: Path, input_path: Path) -> DetectionItem:
    roots = [path.parent]
    item = _build_metadata_item(path)
    detection_data = _load_detection_data_for_path(path, roots)
    validation_index = _load_validation_index(roots, recursive=False)
    item = _apply_validation_state(item, path.name, validation_index)
    return _apply_detection_data(item, detection_data) if detection_data else item


def _persist_validation_update(
    path: Path,
    input_path: Path,
    detection_data: dict[str, Any],
    validated: bool | None,
) -> None:
    _persist_validation_updates([(path, detection_data, validated)], input_path)


def _persist_validation_updates(
    updates: Iterable[tuple[Path, dict[str, Any], bool | None]],
    input_path: Path,
) -> None:
    from system.detection_db import (
        delete_validation_bulk,
        get_db_path,
        init_db,
        upsert_detections_bulk,
        upsert_validation_bulk,
    )

    payloads_by_root: dict[Path, list[tuple[str, str, dict[str, Any]]]] = {}
    validation_upserts_by_root: dict[Path, list[tuple[str, bool]]] = {}
    validation_deletes_by_root: dict[Path, list[str]] = {}

    for path, detection_data, validated in updates:
        roots = [path.parent]

        seen: set[Path] = set()
        for root in roots:
            try:
                resolved = root.resolve()
            except OSError:
                resolved = root
            if resolved in seen or not resolved.exists() or not resolved.is_dir():
                continue
            seen.add(resolved)
            payloads_by_root.setdefault(resolved, []).append(
                (path.stem, path.name, detection_data)
            )
            if validated is None:
                validation_deletes_by_root.setdefault(resolved, []).append(
                    path.name
                )
            else:
                validation_upserts_by_root.setdefault(resolved, []).append(
                    (path.name, validated)
                )

    for root, payloads in payloads_by_root.items():
        db_path = get_db_path(str(root))
        init_db(db_path)
        upsert_detections_bulk(db_path, payloads)
        deletes = validation_deletes_by_root.get(root, [])
        if deletes:
            delete_validation_bulk(db_path, deletes)
        upserts = validation_upserts_by_root.get(root, [])
        if upserts:
            upsert_validation_bulk(db_path, upserts)


def _build_export_metadata(path: Path) -> dict[str, Any]:
    if path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS:
        dt_obj = datetime.fromtimestamp(path.stat().st_mtime)
        return {
            "文件名": path.name,
            "格式": path.suffix.replace(".", "").upper(),
            "拍摄日期": dt_obj.strftime("%Y-%m-%d"),
            "拍摄时间": dt_obj.strftime("%H:%M:%S"),
            "拍摄日期对象": dt_obj,
        }

    image = None
    try:
        metadata, image = ImageMetadataExtractor.extract_metadata(str(path), path.name)
        return metadata
    except Exception:
        return {
            "文件名": path.name,
            "格式": path.suffix.replace(".", "").upper(),
        }
    finally:
        if image is not None:
            try:
                image.close()
            except Exception:
                pass


def _export_favorite_photos(
    files: Iterable[Path],
    favorite_photo_paths: Iterable[str],
    output_path: Path,
    species_by_path: dict[str, str],
) -> tuple[Path | None, int]:
    favorite_keys: list[str] = []
    seen_keys: set[str] = set()
    for path in favorite_photo_paths:
        key = _path_key(path)
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        favorite_keys.append(key)
    if not favorite_keys:
        return None, 0

    available_media = {
        _path_key(path): path
        for path in files
        if path.suffix.lower()
        in SUPPORTED_IMAGE_EXTENSIONS + SUPPORTED_VIDEO_EXTENSIONS
    }
    selected_files = [
        available_media[key]
        for key in favorite_keys
        if key in available_media and available_media[key].is_file()
    ]
    if not selected_files:
        return None, 0

    target_dir = output_path.parent / f"{output_path.stem}_收藏媒体"
    target_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for source in selected_files:
        species_folder = target_dir / _species_export_folder_name(
            species_by_path.get(_path_key(source))
        )
        species_folder.mkdir(parents=True, exist_ok=True)
        destination = _unique_favorite_export_path(species_folder, source.name)
        shutil.copy2(source, destination)
        copied += 1

    return target_dir, copied


def _delete_empty_photos(
    files: Iterable[Path],
    empty_photo_paths: Iterable[str],
    *,
    protected_keys: set[str] | None = None,
) -> tuple[int, int]:
    requested_keys: list[str] = []
    seen_keys: set[str] = set()
    for path in empty_photo_paths:
        key = _path_key(path)
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        requested_keys.append(key)
    if not requested_keys:
        return 0, 0

    available_images = {
        _path_key(path): path
        for path in files
        if path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    }
    protected = protected_keys or set()
    selected_files = [
        available_images[key]
        for key in requested_keys
        if key in available_images and key not in protected
    ]

    deleted = 0
    failed = 0
    for source in selected_files:
        try:
            source.unlink()
            deleted += 1
        except OSError as exc:
            failed += 1
            logger.warning("删除空照片失败: %s: %s", source, exc)
    logger.info(
        "空照片删除完成: requested=%d matched=%d deleted=%d failed=%d",
        len(requested_keys),
        len(selected_files),
        deleted,
        failed,
    )
    return deleted, failed


def _export_species_by_path(rows: Iterable[dict[str, Any]]) -> dict[str, str]:
    species_by_path: dict[str, str] = {}
    for row in rows:
        key = _path_key(row.get("_source_path"))
        if not key:
            continue
        species = str(row.get("物种名称") or "").strip()
        if species:
            species_by_path[key] = species
    return species_by_path


def _species_export_folder_name(species: str | None) -> str:
    name = (species or "").strip() or "未知物种"
    name = re.sub(r"\s*[,，]\s*", "、", name)
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    name = re.sub(r"\s+", " ", name).strip(" .")
    if not name:
        name = "未知物种"
    return name[:80]


def _unique_favorite_export_path(target_dir: Path, filename: str) -> Path:
    source_name = Path(filename)
    stem = source_name.stem or "media"
    suffix = source_name.suffix
    candidate = target_dir / source_name.name
    if not candidate.exists():
        return candidate

    index = 2
    while True:
        candidate = target_dir / f"{stem}_{index}{suffix}"
        if not candidate.exists():
            return candidate
        index += 1


def _resolve_validation_export_path(
    input_path: Path, request: ValidationExportRequest, *, timestamp: str | None = None,
) -> Path:
    extension = ".xlsx" if request.file_format == "excel" else ".csv"
    if request.output_path:
        output_path = Path(request.output_path).expanduser()
        if not output_path.suffix:
            output_path = output_path.with_suffix(extension)
    else:
        target_dir = input_path if input_path.is_dir() else input_path.parent
        folder_name = target_dir.name or "neri"
        timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = target_dir / f"{folder_name}_validation_data_{timestamp}{extension}"

    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def _export_results(output_dir: str | None, results: list[DetectionItem]) -> Path | None:
    if not output_dir:
        return None
    target_dir = Path(output_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / "neri_results.csv"
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["filename", "path", "file_type", "date_taken", "width", "height", "species", "confidence", "error"],
            extrasaction="ignore",
        )
        writer.writeheader()
        for item in results:
            row = item.model_dump(include=set(writer.fieldnames))
            row["species"] = ",".join(item.species)
            writer.writerow(row)
    return output_path
