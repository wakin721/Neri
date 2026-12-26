"""Coordinate foreground previews ahead of background root scans."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
import threading


_WAIT_POLL_SECONDS = 0.05
_condition = threading.Condition()
_foreground_tokens: set[object] = set()


@contextmanager
def foreground_scan():
    """Keep background preview checkpoints yielded while this scan runs."""

    token = object()
    with _condition:
        _foreground_tokens.add(token)
    try:
        yield
    finally:
        with _condition:
            _foreground_tokens.discard(token)
            if not _foreground_tokens:
                _condition.notify_all()


def background_cancelled(cancelled):
    """Wrap a background scan's cancellation check with a resumable yield.

    The callback blocks only the background worker. Foreground registration and
    release never wait for background scans. Polling while yielded keeps scan
    cancellation responsive even though the coordinator exposes an Event
    through a plain callable.
    """

    def check():
        while True:
            if cancelled is not None and cancelled():
                return True
            with _condition:
                if not _foreground_tokens:
                    return False
                _condition.wait(_WAIT_POLL_SECONDS)

    return check


async def run_background_review(request, inputs, lock, callback, result_key):
    """Allow one cancellable request per review operation across camera scopes."""
    if not lock.acquire(blocking=False):
        return {"busy": True}
    stop = threading.Event()

    def work():
        try:
            return callback(inputs.input_path, inputs.tracks, stop.is_set)
        except InterruptedError:
            return {}
        finally:
            lock.release()

    try:
        task = asyncio.get_running_loop().run_in_executor(None, work)
    except RuntimeError:
        lock.release()
        raise
    try:
        while not task.done():
            await asyncio.wait([task], timeout=.1)
            if not task.done() and await request.is_disconnected():
                stop.set()
        return {result_key: task.result()}
    finally:
        stop.set()
