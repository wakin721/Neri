from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import socket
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


def test_unpublished_pid_cannot_authorize_an_install(status_path, monkeypatch):
    launched = []
    write = maintenance._write_status

    def fail_pid(updates, **kwargs):
        if "maintenance_pid" in updates:
            raise PermissionError("PID write denied")
        write(updates, **kwargs)

    def launch(command, **kwargs):
        launched.append(command)
        return SimpleNamespace(pid=os.getpid())

    monkeypatch.setattr(maintenance, "_write_status", fail_pid)
    monkeypatch.setattr(subprocess, "Popen", launch)
    with pytest.raises(PermissionError, match="PID write denied"):
        maintenance._start_maintenance("reinstall_package", [], "start")
    command = launched[0]
    assert not maintenance._claim_worker(command[command.index("--maintenance-id") + 1])
    assert maintenance.read_maintenance_status()["state"] == "failed"


@pytest.mark.parametrize("dino", [False, True])
@pytest.mark.parametrize("blocked", ["process", "port"])
def test_timeout_never_installs_or_restarts_over_an_existing_backend(status_path, monkeypatch, dino, blocked):
    def unexpected(*args, **kwargs):
        pytest.fail("old backend is still active")

    monkeypatch.setattr(maintenance, "_run_package_reinstall", unexpected)
    monkeypatch.setattr(dinov3_maintenance, "remove_dinov3_component", unexpected)
    monkeypatch.setattr(maintenance, "_start_backend", unexpected)
    wait_pid = maintenance._wait_for_process_exit
    wait_port = maintenance._wait_for_port_release
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        monkeypatch.setattr(maintenance, "BACKEND_PORT", str(listener.getsockname()[1]))
        monkeypatch.setattr(maintenance, "_wait_for_process_exit",
                            lambda pid: wait_pid(pid, 0) if blocked == "process" else None)
        monkeypatch.setattr(maintenance, "_wait_for_port_release", lambda: wait_port(0.1))
        run = dinov3_maintenance._run if dino else maintenance._run_cli
        operation = "remove_dinov3" if dino else "reinstall_package"
        assert run(["--operation", operation, "--backend-pid", str(os.getpid())]) == 1
    state = maintenance.read_maintenance_status()
    assert state["state"] == "failed"
    assert "超时" in state["error"]


def test_delayed_worker_cannot_overwrite_new_task(status_path, monkeypatch):
    task = {"maintenance_pid": os.getpid(), "maintenance_id": "first", "state": "starting"}
    maintenance._write_status(task, replace=True)
    monkeypatch.setattr(maintenance, "_WORKER_ID", None)
    assert not maintenance._claim_worker("wrong")
    assert maintenance._claim_worker("first")
    maintenance._write_status({"state": "running"})
    newer = dict(task, maintenance_id="second")
    status_path.write_text(json.dumps(newer), encoding="utf-8")
    with pytest.raises(RuntimeError, match="已被替换"):
        maintenance._write_status({"state": "failed"})
    assert maintenance.read_maintenance_status() == newer


@pytest.mark.parametrize("event", ["recovered", "replaced", "dead", "active", "user_shutdown"])
def test_delayed_shutdown_rechecks_worker_and_task_ownership(status_path, monkeypatch, event):
    callbacks = []
    exits = []
    # Patch this module only. Other managers can schedule cache eviction
    # concurrently and must keep using the real threading.Timer.
    monkeypatch.setattr(maintenance, "threading", SimpleNamespace(
        Timer=lambda delay, fn: SimpleNamespace(start=lambda: callbacks.append(fn)),
    ))
    monkeypatch.setattr(os, "_exit", exits.append)
    task = {"maintenance_id": "first", "maintenance_pid": os.getpid(), "state": "starting"}
    maintenance._write_status(task, replace=True)
    if event == "user_shutdown":
        maintenance.schedule_backend_shutdown(0.2)
    else:
        maintenance.schedule_backend_shutdown(maintenance_id="first")
    if event in ("recovered", "dead"):
        monkeypatch.setattr(maintenance, "_worker_exited", lambda status: True)
        if event == "recovered":
            assert maintenance.read_maintenance_status()["state"] == "failed"
    if event == "replaced":
        maintenance._write_status({"maintenance_id": "second"})
    assert len(callbacks) == 1
    callbacks[0]()
    assert exits == ([0] if event in ("active", "user_shutdown") else [])


def test_surviving_pip_prevents_recovery_and_a_second_launcher(status_path, monkeypatch):
    # Run the real command wrapper with a stand-in pip module. The process
    # holds its own lock while the launcher PID is already gone.
    task = {"maintenance_id": "test", "state": "running", "maintenance_pid": 123}
    maintenance._write_status(task, replace=True)
    monkeypatch.setattr(maintenance, "_process_exited", lambda pid: True)
    def unexpected(*args, **kwargs):
        pytest.fail("cannot start a new worker while pip is active")

    root = Path(maintenance.__file__).resolve().parents[2]
    monkeypatch.setattr(maintenance, "project_root", lambda: root)
    cmd = maintenance._guard_pip_command(
        [sys.executable, *maintenance.PYTHON_ISOLATION_ARGS, "-m", "pip", "--version"], "test",
    )
    # Substitute only the pip entry point, leaving the guard's own runpy launch intact.
    code_index = cmd.index("-c") + 1
    cmd[code_index] = (
        "import runpy,sys; original=runpy.run_module; "
        "runpy.run_module=lambda name,**kw: input('locked\\n') if name=='pip' else original(name,**kw); "
        + cmd[code_index]
    )
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
        try:
            assert child.stdout.readline().strip() == "locked"
            assert maintenance.read_maintenance_status()["state"] == "running"
            with monkeypatch.context() as patch:
                patch.setattr(subprocess, "Popen", unexpected)
                with pytest.raises(RuntimeError, match="已有环境维护"):
                    maintenance._start_maintenance("reinstall_package", [], "start")
        finally:
            child.communicate("\n", timeout=15)
    assert child.returncode == 0
    assert maintenance.read_maintenance_status()["state"] == "failed"
