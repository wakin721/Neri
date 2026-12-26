from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Barrier
from types import SimpleNamespace

import pytest

from system.backend import dinov3_maintenance, maintenance


@pytest.fixture
def status_path(tmp_path, monkeypatch):
    path = tmp_path / "status.json"
    monkeypatch.setattr(maintenance, "project_root", lambda: tmp_path)
    monkeypatch.setattr(maintenance, "maintenance_status_path", lambda: path)
    monkeypatch.setattr(maintenance, "toolkit_python", lambda: Path(sys.executable))
    monkeypatch.setattr(maintenance, "resolve_package_source", lambda _: ("official", "", ""))
    return path


@pytest.mark.parametrize("state", sorted(maintenance.ACTIVE_STATES))
def test_exited_worker_is_reported_and_persisted_as_failed(status_path, state):
    with subprocess.Popen([sys.executable, "-c", "pass"]) as child:
        child.wait(timeout=15)
        maintenance._write_status({
            "state": state, "maintenance_pid": child.pid,
            "operation": "install_dinov3", "progress": 65, "log_path": "maintenance.log",
        }, replace=True)
        recovered = maintenance.read_maintenance_status()
    assert recovered["state"] == "failed"
    assert recovered["return_code"] == 1
    assert recovered["error"]
    assert recovered["progress"] == 65
    assert recovered["log_path"] == "maintenance.log"
    assert json.loads(status_path.read_text(encoding="utf-8")) == recovered
    assert maintenance.read_maintenance_status() == recovered


def test_missing_pid_has_startup_grace_but_cannot_block_forever(status_path):
    maintenance._write_status({"state": "starting"}, replace=True)
    assert maintenance.read_maintenance_status()["state"] == "starting"
    old = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    status_path.write_text(json.dumps({"state": "starting", "updated_at": old}), encoding="utf-8")
    assert maintenance.read_maintenance_status()["state"] == "failed"


def test_completed_worker_wins_race_with_exit_probe(status_path, monkeypatch):
    maintenance._write_status({"state": "restarting", "maintenance_pid": 42}, replace=True)

    def exited(status):
        maintenance._write_status({"state": "completed", "return_code": 0})
        return True

    monkeypatch.setattr(maintenance, "_worker_exited", exited)
    assert maintenance.read_maintenance_status()["state"] == "completed"
    assert json.loads(status_path.read_text(encoding="utf-8"))["return_code"] == 0


def test_denied_worker_probe_does_not_unlock_maintenance(status_path, monkeypatch):
    maintenance._write_status({"state": "running", "maintenance_pid": 42}, replace=True)

    def denied(*args):
        raise PermissionError("access denied")

    if os.name == "nt":
        import _winapi
        monkeypatch.setattr(_winapi, "OpenProcess", denied)
    else:
        monkeypatch.setattr(os, "kill", denied)
    assert maintenance.read_maintenance_status()["state"] == "running"


def test_terminal_and_running_workers_are_not_interrupted(status_path, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("worker already active"))
    for state in ("completed", "failed", "running"):
        maintenance._write_status({"state": state, "maintenance_pid": os.getpid()}, replace=True)
        before = status_path.read_bytes()
        assert maintenance.read_maintenance_status()["state"] == state
        assert status_path.read_bytes() == before
    with pytest.raises(RuntimeError, match="已有环境维护"):
        maintenance._start_maintenance("reinstall_package", [], "start")
    with pytest.raises(RuntimeError, match="已有环境维护"):
        dinov3_maintenance.start_dinov3_remove()


@pytest.mark.parametrize("dino", [False, True])
def test_spawn_failure_does_not_prevent_retry(status_path, monkeypatch, dino):
    def start():
        if dino:
            return dinov3_maintenance.start_dinov3_remove()
        return maintenance._start_maintenance("reinstall_package", [], "start")

    def fail(*args, **kwargs):
        raise OSError("process launch failed")

    monkeypatch.setattr(subprocess, "Popen", fail)
    with pytest.raises(OSError, match="process launch failed"):
        start()
    assert maintenance.read_maintenance_status()["state"] == "failed"
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: SimpleNamespace(pid=os.getpid()))
    assert start()["maintenance_pid"] == os.getpid()
    status = maintenance.read_maintenance_status()
    assert status["state"] == "starting"
    assert "error" not in status


def test_simultaneous_starts_share_one_worker(status_path, monkeypatch):
    barrier = Barrier(2)
    launches = []

    def launch(command, **kwargs):
        launches.append(command)
        return SimpleNamespace(pid=os.getpid())

    def start(dino):
        barrier.wait(timeout=10)
        try:
            if dino:
                dinov3_maintenance.start_dinov3_remove()
            else:
                maintenance._start_maintenance("reinstall_package", [], "start")
        except RuntimeError as exc:
            assert "已有环境维护" in str(exc)
            return False
        return True

    monkeypatch.setattr(subprocess, "Popen", launch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(start, [True, False])) == [False, True]
    assert len(launches) == 1
