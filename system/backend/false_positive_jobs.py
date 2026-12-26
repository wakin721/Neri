"""Thread-safe background jobs for camera-wide false-positive searches."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
import logging
import math
from threading import Event, Lock, RLock, Timer
import time
from typing import Any, Callable
from uuid import uuid4


logger = logging.getLogger(__name__)

MAX_SEARCH_WORKERS = 2
MAX_ACTIVE_SEARCHES = 16
SEARCH_TERMINAL_TTL = 600.0
MAX_TERMINAL_SEARCHES = 32

_TERMINAL_STATES = frozenset({"done", "cancelled", "error"})


class SearchCancelled(Exception):
    """Raised by preview_review when a queued or running search is cancelled."""


class JobNotFound(LookupError):
    """Raised when a search job is unknown or has expired."""


class SearchCapacityError(RuntimeError):
    """Raised when too many search jobs are already active."""


@dataclass
class _Job:
    job_id: str
    request: Any
    created_at: float
    cancel_event: Event = field(default_factory=Event)
    state: str = "running"
    phase: str = "准备查找相似框"
    completed: int = 0
    total: int = 0
    progress: float = 0.0
    photos_ready: bool = False
    photo_count: int = 0
    camera_photo_total: int | None = None
    camera_video_total: int | None = None
    photos_requested: bool = False
    error: str | None = None
    result: Any = None
    finished_at: float | None = None
    future: Future | None = None


def _nonnegative_int(value, fallback: int) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return fallback


def _unit_progress(value, fallback: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return fallback
    if not math.isfinite(number):
        return fallback
    return min(1.0, max(0.0, number))


def _phase_text(value, fallback: str) -> str:
    text = str(value).strip() if value is not None else ""
    return text or fallback


def _error_text(exc: BaseException) -> str:
    text = str(exc).strip()
    return text or exc.__class__.__name__


def _copy_request(request):
    try:
        if hasattr(request, "model_copy"):
            return request.model_copy(deep=True)
        return deepcopy(request)
    except Exception:
        return request


def _result_review_id(result) -> str | None:
    if not isinstance(result, dict):
        return None
    review_id = result.get("review_id")
    return review_id if isinstance(review_id, str) and review_id else None


def _discard_review(review_id: str | None) -> None:
    if not review_id:
        return
    try:
        from . import false_positive_review

        false_positive_review.discard_review(review_id)
    except Exception:
        logger.exception("Failed to discard false-positive review %s", review_id)


def _discard_jobs(jobs: list[_Job]) -> None:
    _discard_ids([_result_review_id(job.result) for job in jobs])


def _discard_ids(review_ids: list[str | None]) -> None:
    for review_id in dict.fromkeys(review_id for review_id in review_ids if review_id):
        _discard_review(review_id)


class FalsePositiveSearchJobs:
    """Run camera-wide searches on a bounded pool and expire finished jobs."""

    def __init__(
        self,
        *,
        max_workers: int = MAX_SEARCH_WORKERS,
        max_active: int = MAX_ACTIVE_SEARCHES,
        terminal_ttl: float = SEARCH_TERMINAL_TTL,
        max_terminal: int = MAX_TERMINAL_SEARCHES,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        if max_active < max_workers:
            raise ValueError("max_active must be at least max_workers")
        if max_terminal < 1:
            raise ValueError("max_terminal must be at least 1")
        if terminal_ttl < 0:
            raise ValueError("terminal_ttl must not be negative")
        self._max_active = int(max_active)
        self._terminal_ttl = float(terminal_ttl)
        self._max_terminal = int(max_terminal)
        self._clock = clock if clock is not None else (lambda: time.monotonic())
        self._lock = RLock()
        self._jobs: dict[str, _Job] = {}
        self._closed = False
        self._cleanup_timer: Timer | None = None
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="neri-fp-search",
        )

    def start(self, request) -> dict:
        submitted = _copy_request(request)
        is_burst = getattr(submitted, "scope", None) == "burst"
        job_id = uuid4().hex
        job = _Job(job_id=job_id, request=submitted, created_at=self._clock())
        expired: list[_Job] = []
        capacity_error: str | None = None
        payload: dict | None = None
        with self._lock:
            expired = self._maintain_locked(self._clock())
            if self._closed:
                capacity_error = "后台查找服务已关闭"
            elif not is_burst and self._active_count_locked() >= self._max_active:
                capacity_error = "后台查找任务已达并发上限，请稍后重试"
            else:
                self._jobs[job_id] = job
                if not is_burst:
                    try:
                        job.future = self._executor.submit(self._run_job, job_id)
                    except Exception as exc:
                        self._jobs.pop(job_id, None)
                        capacity_error = f"无法启动后台查找任务：{exc}"
                    else:
                        payload = self._snapshot_locked(job)
        _discard_jobs(expired)
        if capacity_error is not None:
            raise SearchCapacityError(capacity_error)
        if not is_burst:
            return payload

        self._run_job(job_id)
        with self._lock:
            return self._snapshot_locked(job)

    def get(self, job_id: str) -> dict:
        expired: list[_Job] = []
        missing = False
        with self._lock:
            expired = self._maintain_locked(self._clock())
            job = self._jobs.get(job_id)
            if job is None:
                missing = True
                payload = {}
            else:
                payload = self._snapshot_locked(job)
        _discard_jobs(expired)
        if missing:
            raise JobNotFound(job_id)
        return payload

    def cancel(self, job_id: str) -> dict:
        expired: list[_Job] = []
        review_ids: list[str | None] = []
        missing = False
        now = self._clock()
        with self._lock:
            expired = self._maintain_locked(now)
            review_ids.extend(_result_review_id(job.result) for job in expired)
            job = self._jobs.get(job_id)
            if job is None:
                missing = True
                payload = {}
            else:
                if job.state == "running":
                    job.cancel_event.set()
                    if job.future is not None:
                        job.future.cancel()
                    job.state = "cancelled"
                    job.phase = "已取消"
                    job.finished_at = now
                    if job.result is not None:
                        review_ids.append(_result_review_id(job.result))
                        job.result = None
                elif job.state == "done":
                    review_ids.append(_result_review_id(job.result))
                    job.state = "cancelled"
                    job.phase = "已取消"
                    job.result = None
                    job.finished_at = now
                review_ids.extend(
                    _result_review_id(removed.result)
                    for removed in self._trim_terminal_locked(now)
                )
                self._schedule_cleanup_locked(now)
                payload = self._snapshot_locked(job)
        _discard_ids(review_ids)
        if missing:
            raise JobNotFound(job_id)
        return payload

    def request_photos_only(self, job_id: str) -> dict:
        expired: list[_Job] = []
        missing = False
        with self._lock:
            expired = self._maintain_locked(self._clock())
            job = self._jobs.get(job_id)
            if job is None:
                missing = True
                payload = {}
            else:
                if job.state == "running":
                    job.photos_requested = True
                payload = self._snapshot_locked(job)
        _discard_jobs(expired)
        if missing:
            raise JobNotFound(job_id)
        return payload

    def close(self, *, wait: bool = True) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            timer = self._cancel_cleanup_timer_locked()
            terminal = list(self._jobs.values())
            self._jobs.clear()
        if timer is not None:
            timer.cancel()
        self._executor.shutdown(wait=wait, cancel_futures=True)
        _discard_ids([_result_review_id(job.result) for job in terminal])

    def _run_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.state != "running" or job.cancel_event.is_set():
                return
            request = job.request

        result = None
        error: Exception | None = None
        cancelled = False
        try:
            from . import false_positive_review

            result = false_positive_review.preview_review(
                request,
                progress=lambda phase, completed, total, progress, photos_ready=False, photo_count=0: (
                    self._update_progress(
                        job_id,
                        job,
                        phase,
                        completed,
                        total,
                        progress,
                        photos_ready=photos_ready,
                        photo_count=photo_count,
                    )
                ),
                cancelled=lambda: self._is_cancelled(job_id, job),
                photos_only=lambda: self._photos_only(job_id, job),
                inventory=lambda photos, videos: self._set_inventory(job_id, job, photos, videos),
            )
        except SearchCancelled:
            cancelled = True
        except Exception as exc:
            error = exc
        self._finish(job_id, job, result=result, error=error, cancelled=cancelled)

    def _finish(
        self,
        job_id: str,
        job: _Job,
        *,
        result,
        error: Exception | None,
        cancelled: bool,
    ) -> None:
        now = self._clock()
        review_ids: list[str | None] = []
        with self._lock:
            current = self._jobs.get(job_id)
            if current is not job:
                if result is not None:
                    review_ids.append(_result_review_id(result))
            else:
                if job.state == "cancelled" or job.cancel_event.is_set() or cancelled:
                    job.state = "cancelled"
                    job.phase = "已取消"
                    job.result = None
                    job.finished_at = now
                    if result is not None:
                        review_ids.append(_result_review_id(result))
                elif error is not None:
                    job.state = "error"
                    job.phase = "查找失败"
                    job.error = _error_text(error)
                    job.result = None
                    job.finished_at = now
                elif result is None:
                    job.state = "error"
                    job.phase = "查找失败"
                    job.error = "查找未返回结果"
                    job.result = None
                    job.finished_at = now
                else:
                    job.state = "done"
                    job.phase = "查找完成"
                    job.progress = 1.0
                    job.photos_ready = True
                    job.result = result
                    job.error = None
                    job.finished_at = now
                review_ids.extend(
                    _result_review_id(removed.result)
                    for removed in self._trim_terminal_locked(now)
                )
                self._schedule_cleanup_locked(now)
        _discard_ids(review_ids)

    def _set_inventory(self, job_id: str, job: _Job, photos: int, videos: int) -> None:
        with self._lock:
            if self._jobs.get(job_id) is job and job.state == "running":
                job.camera_photo_total = photos
                job.camera_video_total = videos

    def _update_progress(
        self,
        job_id: str,
        job: _Job,
        phase,
        completed,
        total,
        progress,
        *,
        photos_ready=False,
        photo_count=0,
    ) -> None:
        with self._lock:
            current = self._jobs.get(job_id)
            if current is not job or job.state != "running":
                return
            job.phase = _phase_text(phase, job.phase)
            job.completed = _nonnegative_int(completed, job.completed)
            job.total = _nonnegative_int(total, job.total)
            job.progress = _unit_progress(progress, job.progress)
            job.photos_ready = job.photos_ready or bool(photos_ready)
            job.photo_count = max(
                job.photo_count,
                _nonnegative_int(photo_count, job.photo_count),
            )

    def _is_cancelled(self, job_id: str, job: _Job) -> bool:
        with self._lock:
            current = self._jobs.get(job_id)
            return current is not job or job.cancel_event.is_set() or job.state != "running"

    def _photos_only(self, job_id: str, job: _Job) -> bool:
        with self._lock:
            current = self._jobs.get(job_id)
            return (
                current is job
                and job.state == "running"
                and job.photos_requested
                and job.photos_ready
            )

    def _snapshot_locked(self, job: _Job) -> dict:
        payload = {
            "job_id": job.job_id,
            "state": job.state,
            "phase": job.phase,
            "completed": job.completed,
            "total": job.total,
            "progress": job.progress,
            "photos_ready": job.photos_ready,
            "photo_count": job.photo_count,
        }
        if job.camera_photo_total is not None:
            payload["camera_photo_total"] = job.camera_photo_total
            payload["camera_video_total"] = job.camera_video_total
        if job.state == "error":
            payload["error"] = job.error or "查找失败"
        elif job.state == "done":
            payload["result"] = deepcopy(job.result)
        return payload

    def _active_count_locked(self) -> int:
        return sum(job.state == "running" for job in self._jobs.values())

    def _cancel_cleanup_timer_locked(self) -> Timer | None:
        timer = self._cleanup_timer
        self._cleanup_timer = None
        return timer

    def _schedule_cleanup_locked(self, now: float | None = None) -> None:
        if self._closed or self._cleanup_timer is not None:
            return
        deadlines = [
            job.finished_at + self._terminal_ttl
            for job in self._jobs.values()
            if job.state in _TERMINAL_STATES and job.finished_at is not None
        ]
        if not deadlines:
            return
        current = self._clock() if now is None else now
        delay = max(0.0, min(deadlines) - current)
        timer = Timer(delay, self._run_cleanup)
        timer.daemon = True
        self._cleanup_timer = timer
        timer.start()

    def _run_cleanup(self) -> None:
        removed: list[_Job] = []
        with self._lock:
            self._cleanup_timer = None
            if self._closed:
                return
            now = self._clock()
            removed = self._trim_terminal_locked(now)
            self._schedule_cleanup_locked(now)
        _discard_jobs(removed)

    def _maintain_locked(self, now: float) -> list[_Job]:
        return self._trim_terminal_locked(now)

    def _trim_terminal_locked(self, now: float) -> list[_Job]:
        removed: list[_Job] = []
        for job_id, job in list(self._jobs.items()):
            if (
                job.state in _TERMINAL_STATES
                and job.finished_at is not None
                and now - job.finished_at > self._terminal_ttl
            ):
                removed.append(self._jobs.pop(job_id))
        terminal = [
            (job.finished_at if job.finished_at is not None else job.created_at, job)
            for job in self._jobs.values()
            if job.state in _TERMINAL_STATES
        ]
        while len(terminal) > self._max_terminal:
            terminal.sort(key=lambda item: item[0])
            _, oldest = terminal.pop(0)
            removed.append(self._jobs.pop(oldest.job_id))
        return removed


_manager_lock = Lock()
_manager: FalsePositiveSearchJobs | None = None


def get_job_manager() -> FalsePositiveSearchJobs:
    global _manager
    if _manager is None:
        with _manager_lock:
            if _manager is None:
                _manager = FalsePositiveSearchJobs()
    return _manager


def start_search(request) -> dict:
    return get_job_manager().start(request)


def get_search(job_id: str) -> dict:
    return get_job_manager().get(job_id)


def cancel_search(job_id: str) -> dict:
    return get_job_manager().cancel(job_id)


def request_search_photos(job_id: str) -> dict:
    return get_job_manager().request_photos_only(job_id)
