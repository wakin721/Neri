"""Thread-safe progress and cancellation state for similar rejection searches."""
from __future__ import annotations

import math
import re
from threading import Event, Lock


_SEARCH_ID_PATTERN = re.compile(r"^[A-Za-z0-9._~:-]+$")
_MAX_SEARCH_ID_LENGTH = 128


class SearchCancelled(Exception):
    """Raised when an in-flight similar rejection search is cancelled."""


class SearchAlreadyActive(Exception):
    """Raised when an active similar rejection search already uses the ID."""


class SimilarSearchNotFound(LookupError):
    """Raised when a similar rejection search is missing or already finished."""


def _nonnegative_int(value, fallback: int = 0) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return fallback


def _unit_progress(value, fallback: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return fallback
    if not math.isfinite(number):
        return fallback
    return min(1.0, max(0.0, number))


def _text(value, fallback: str) -> str:
    text = str(value).strip() if value is not None else ""
    return text or fallback


def validate_search_id(value: str) -> str:
    text = str(value)
    if (
        not text
        or len(text) > _MAX_SEARCH_ID_LENGTH
        or not _SEARCH_ID_PATTERN.fullmatch(text)
    ):
        raise ValueError("search_id 必须为 1-128 位 ASCII 字母、数字或 ._~:- 字符")
    return text


class SimilarSearchTask:
    """One search's progress sink; unregistered tasks are used by legacy callers."""

    def __init__(self, search_id: str | None, *, registered: bool):
        self.search_id = search_id
        self.registered = registered
        self.cancel_event = Event()
        self._lock = Lock()
        self._phase = "准备相似检索"
        self._completed = 0
        self._total = 0
        self._progress = 0.0
        self._unit = "项"
        self._cancelled = False

    def update(
        self,
        phase,
        completed=0,
        total=0,
        progress=0.0,
        unit="项",
    ) -> None:
        with self._lock:
            if self._cancelled:
                return
            self._phase = _text(phase, self._phase)
            self._completed = _nonnegative_int(completed, self._completed)
            self._total = _nonnegative_int(total, self._total)
            self._progress = _unit_progress(progress, self._progress)
            self._unit = _text(unit, self._unit)

    def check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise SearchCancelled("相似检索已取消")

    def mark_cancelled(self) -> None:
        with self._lock:
            self._cancelled = True
            self._phase = "已取消"
            self.cancel_event.set()

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            return {
                "phase": self._phase,
                "completed": self._completed,
                "total": self._total,
                "progress": self._progress,
                "unit": self._unit,
            }


class SimilarSearchRegistry:
    """Own active search IDs and remove them as soon as a search ends."""

    def __init__(self):
        self._lock = Lock()
        self._tasks: dict[str, SimilarSearchTask] = {}

    def begin(self, search_id: str | None) -> SimilarSearchTask:
        if search_id is None:
            return SimilarSearchTask(None, registered=False)
        validated = validate_search_id(search_id)
        task = SimilarSearchTask(validated, registered=True)
        with self._lock:
            if validated in self._tasks:
                raise SearchAlreadyActive("该 search_id 已有相似检索正在运行")
            self._tasks[validated] = task
        return task

    def finish(self, task: SimilarSearchTask) -> None:
        if not task.registered or task.search_id is None:
            return
        with self._lock:
            if self._tasks.get(task.search_id) is task:
                del self._tasks[task.search_id]

    def progress(self, search_id: str) -> dict[str, object]:
        with self._lock:
            task = self._tasks.get(search_id)
        if task is None:
            raise SimilarSearchNotFound(search_id)
        return task.snapshot()

    def cancel(self, search_id: str) -> dict[str, object]:
        with self._lock:
            task = self._tasks.pop(search_id, None)
        if task is None:
            raise SimilarSearchNotFound(search_id)
        task.mark_cancelled()
        return task.snapshot()


_REGISTRY = SimilarSearchRegistry()


def begin_search(search_id: str | None) -> SimilarSearchTask:
    return _REGISTRY.begin(search_id)


def finish_search(task: SimilarSearchTask) -> None:
    _REGISTRY.finish(task)


def get_search_progress(search_id: str) -> dict[str, object]:
    return _REGISTRY.progress(search_id)


def cancel_search(search_id: str) -> dict[str, object]:
    return _REGISTRY.cancel(search_id)
