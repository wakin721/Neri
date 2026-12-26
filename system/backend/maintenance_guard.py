"""File locks shared by launchers, recovery, and the process actually running pip."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import runpy
import sys
import time


class MaintenanceBusy(RuntimeError):
    def __init__(self):
        super().__init__("已有环境维护任务正在执行，请等待其完成。")


@contextmanager
def guard(status_path: Path, *, start=0, length=2, timeout=0.0):
    """Byte 0 serializes status changes. Byte 1 protects an in-progress pip command.

    Launch and recovery need both bytes. The worker must still be able to write
    progress while its pip child holds byte 1, even across a parent crash.
    """
    status_path.parent.mkdir(parents=True, exist_ok=True)
    with Path(str(status_path) + ".lock").open("a+b") as handle:
        handle.seek(start)
        deadline = time.monotonic() + timeout
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, length)
                else:
                    import fcntl
                    fcntl.lockf(handle, fcntl.LOCK_EX | fcntl.LOCK_NB, length, start)
                break
            except (PermissionError, BlockingIOError):
                if time.monotonic() >= deadline:
                    raise MaintenanceBusy() from None
                time.sleep(0.05)
        # Closing the handle releases the lock, including on process death.
        yield


def run_pip(status_path: Path, maintenance_id: str, args: list[str]) -> None:
    # The worker may die before this interpreter even starts. Never run a
    # delayed command after recovery or on behalf of a different task.
    with guard(status_path, start=1, length=1):
        state = json.loads(status_path.read_bytes())
        if state.get("maintenance_id") != maintenance_id or state.get("state") != "running":
            raise SystemExit("Maintenance task is no longer active")
        sys.argv = ["pip", *args]
        runpy.run_module("pip", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    run_pip(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
