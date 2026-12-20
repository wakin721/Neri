from __future__ import annotations

import threading
from collections import deque
from concurrent.futures import Future


class _Scan:
    def __init__(self, key):
        self.key = key
        self.result = Future()
        self.subscribers = set()
        self.cancel = threading.Event()
        self.status = {"stage": "listing", "processed": 0, "total": 0}

    def report(self, stage, processed, total):
        self.status = {"stage": stage, "processed": processed, "total": total}


class PreviewScanCoordinator:
    """Share an in-flight result within one lane, never cache completed data."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._generation = 0
        self._active: _Scan | None = None
        # A cancel request may reach a different HTTP worker before the GET.
        self._cancelled = deque(maxlen=64)

    def _advance(self) -> int:
        if self._active is not None:
            self._active.cancel.set()
        self._generation += 1
        return self._generation

    def begin(self) -> int:
        with self._lock:
            return self._advance()

    def is_current(self, generation: int) -> bool:
        with self._lock:
            return generation == self._generation

    def status(self, token: str):
        with self._lock:
            if self._active and token in self._active.subscribers:
                return self._active.status
            return None

    def cancel(self, token: str) -> None:
        with self._lock:
            self._cancelled.append(token)
            if self._active:
                self._active.subscribers.discard(token)
                if not self._active.subscribers:
                    self._active.cancel.set()

    def run(self, key, token: str | None, operation):
        subscriber = token or object()
        with self._lock:
            if subscriber in self._cancelled:
                raise ScanSuperseded()
            scan = self._active
            owner = scan is None or scan.key != key or scan.cancel.is_set()
            if owner:
                self._advance()
                scan = self._active = _Scan(key)
            scan.subscribers.add(subscriber)
        if owner:
            try:
                value = operation(scan.cancel.is_set, scan.report)
                if scan.cancel.is_set():
                    raise ScanSuperseded()
                scan.result.set_result(value)
            except Exception as exc:
                scan.result.set_exception(ScanSuperseded() if scan.cancel.is_set() else exc)
            finally:
                with self._lock:
                    if self._active is scan:
                        self._active = None
        value = scan.result.result()
        if subscriber not in scan.subscribers:
            raise ScanSuperseded()
        return value


class ScanSuperseded(RuntimeError):
    pass


foreground_scans = PreviewScanCoordinator()
root_scans = PreviewScanCoordinator()
memory_scans = PreviewScanCoordinator()
