from pathlib import Path
import sys

import pytest

from scripts.verify_python_isolation import (
    REQUIRED_ACCELERATION_FILES,
    verify,
    verify_acceleration_bootstrap,
    verify_lite_dependencies,
)
from system.python_runtime import python_environment


def _acceleration_package(root):
    for relative in REQUIRED_ACCELERATION_FILES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    for relative in (
        "system/__init__.py",
        "system/backend/__init__.py",
        "system/dinov3/__init__.py",
        "system/model_sync/__init__.py",
        "system/model_sync/catalog.py",
        "system/backend/dinov3_environment.py",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    return root


def test_python_environment_preserves_application_and_os_settings():
    parent = {
        "Path": "system-tools",
        "APPDATA": "user-data",
        "NERI_PARENT_PID": "123",
        "HTTPS_PROXY": "http://proxy.test",
        "PIP_INDEX_URL": "https://packages.test/simple",
        "PythonPath": "foreign-packages",
        "PYTHONHOME": "foreign-interpreter",
        "pythonNOUSERsite": "0",
    }
    environment = python_environment(parent)
    assert environment == {
        key: value for key, value in parent.items()
        if not key.upper().startswith("PYTHON")
    } | {"PYTHONNOUSERSITE": "1"}
    assert parent["PythonPath"] == "foreign-packages"


@pytest.mark.parametrize("relative", ["ensurepip", "encodings/__pycache__"])
def test_lite_dependency_probe_rejects_build_artifacts(tmp_path, relative):
    artifact = tmp_path / "toolkit" / "Lib" / relative
    artifact.mkdir(parents=True)
    with pytest.raises(RuntimeError, match=artifact.name):
        verify_lite_dependencies(tmp_path)


@pytest.mark.parametrize("residue", ["python313.zip", "python313._pth", "_asyncio.pyd", "pyvenv.cfg"])
def test_lite_dependency_probe_rejects_mixed_python_layout(tmp_path, residue):
    toolkit = tmp_path / "toolkit"
    for name in ["python.exe", "python313.dll", "DLLs/_asyncio.pyd", "Lib/os.py", residue]:
        path = toolkit / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    with pytest.raises(RuntimeError, match="Unexpected embedded Python file"):
        verify_lite_dependencies(tmp_path)


def test_uvicorn_imports_bundled_dependencies_despite_host_pollution():
    root = Path(__file__).resolve().parents[1]
    assert verify(root, python_executable=sys.executable)["passed"]


@pytest.mark.parametrize("incomplete_flags", [(), ("-E",)])
def test_pollution_probe_detects_missing_isolation(incomplete_flags):
    root = Path(__file__).resolve().parents[1]
    with pytest.raises(RuntimeError, match="Python isolation probe failed"):
        verify(root, python_executable=sys.executable, isolation_args=incomplete_flags)


def test_acceleration_bootstrap_imports_without_gpu_packages(tmp_path):
    root = _acceleration_package(tmp_path)
    original_search_path = sys.path.copy()
    report = verify_acceleration_bootstrap(
        root,
        python_executable=sys.executable,
        isolation_args=("-I", "-S"),
    )
    assert report["passed"]
    assert report["gpu_modules_loaded"] == []
    assert report["required_files"] == list(REQUIRED_ACCELERATION_FILES)
    assert sys.path == original_search_path


@pytest.mark.parametrize("relative", REQUIRED_ACCELERATION_FILES)
def test_acceleration_bootstrap_rejects_incomplete_package(tmp_path, relative):
    root = _acceleration_package(tmp_path)
    (root / relative).unlink()
    with pytest.raises(FileNotFoundError, match=Path(relative).name):
        verify_acceleration_bootstrap(
            root,
            python_executable=sys.executable,
            isolation_args=("-I", "-S"),
        )


@pytest.mark.parametrize("package_name", ["torch", "tensorrt"])
def test_acceleration_bootstrap_rejects_preinstalled_gpu_packages(tmp_path, package_name):
    root = _acceleration_package(tmp_path)
    (root / f"{package_name}.py").write_text("", encoding="utf-8")
    with pytest.raises(RuntimeError, match=f"must not preinstall {package_name}"):
        verify_acceleration_bootstrap(
            root,
            python_executable=sys.executable,
            isolation_args=("-I", "-S"),
        )


def test_acceleration_bootstrap_rejects_gpu_imports_during_basic_imports(tmp_path):
    root = _acceleration_package(tmp_path)
    (root / "system/backend/tensorrt_setup.py").write_text(
        "import sys, types\nsys.modules['tensorrt'] = types.ModuleType('tensorrt')\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Basic imports loaded GPU-only modules: tensorrt"):
        verify_acceleration_bootstrap(
            root,
            python_executable=sys.executable,
            isolation_args=("-I", "-S"),
        )


def test_acceleration_bootstrap_rejects_bundled_engine(tmp_path):
    root = _acceleration_package(tmp_path)
    engine = root / "toolkit/video_trt/larch-fp16.engine"
    engine.parent.mkdir(parents=True)
    engine.write_bytes(b"machine-specific")
    with pytest.raises(ValueError, match="must not bundle TensorRT"):
        verify_acceleration_bootstrap(
            root,
            python_executable=sys.executable,
            isolation_args=("-I", "-S"),
        )


def test_backend_restart_and_workers_propagate_clean_environment(monkeypatch, tmp_path):
    from system.backend import maintenance
    from system.backend import dinov3_maintenance

    calls = []
    class Child:
        pid = 42

    def start(command, **kwargs):
        calls.append((command, kwargs))
        return Child()

    monkeypatch.setenv("PYTHONHOME", "foreign-python")
    monkeypatch.setenv("PYTHONPATH", "foreign-packages")
    monkeypatch.setattr(maintenance.subprocess, "Popen", start)
    monkeypatch.setattr(maintenance, "read_maintenance_status", lambda: {})
    monkeypatch.setattr(maintenance, "_write_status", lambda *args, **kwargs: None)
    monkeypatch.setattr(maintenance, "toolkit_python", lambda: Path(sys.executable))
    monkeypatch.setattr(maintenance, "resolve_package_source", lambda _: ("official", "official", "https://pypi.org/simple"))
    monkeypatch.setattr(maintenance, "logs_dir", lambda: tmp_path)
    monkeypatch.setattr(maintenance, "_backend_is_ready", lambda: True, raising=False)
    maintenance._start_backend()
    maintenance._start_maintenance("reinstall_package", [], "test")
    dinov3_maintenance._start("remove_dinov3")
    assert len(calls) == 3
    for command, options in calls:
        assert command[1:3] == ["-E", "-s"]
        environment = options["env"]
        assert "PYTHONHOME" not in environment
        assert "PYTHONPATH" not in environment
        assert environment["PYTHONNOUSERSITE"] == "1"


def test_backend_restart_waits_for_health_and_captures_logs(monkeypatch, tmp_path):
    from system.backend import maintenance
    from types import SimpleNamespace

    checks, launches = [], []
    def ready():
        checks.append(True)
        return len(checks) == 3
    def start(command, **options):
        launches.append((command, options))
        return SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(maintenance, 'logs_dir', lambda: tmp_path)
    monkeypatch.setattr(maintenance.subprocess, 'Popen', start)
    monkeypatch.setattr(maintenance, '_backend_is_ready', ready, raising=False)
    monkeypatch.setattr(maintenance.time, 'sleep', lambda _: None)
    maintenance._start_backend()
    assert len(checks) == 3
    command, options = launches[0]
    assert '-c' in command and 'uvicorn' in command
    assert options['stdin'] == maintenance.subprocess.DEVNULL
    assert options['stderr'] == maintenance.subprocess.STDOUT
    assert options['stdout'].name == str(tmp_path/'backend_restart.log')


def test_backend_restart_detects_child_exit(monkeypatch, tmp_path):
    from system.backend import maintenance
    from types import SimpleNamespace
    monkeypatch.setattr(maintenance, 'logs_dir', lambda: tmp_path)
    monkeypatch.setattr(maintenance, '_backend_is_ready', lambda: False, raising=False)
    monkeypatch.setattr(maintenance.subprocess, 'Popen', lambda *a, **kw:
                        SimpleNamespace(poll=lambda: 61))
    with pytest.raises(RuntimeError, match='61'):
        maintenance._start_backend()


def test_package_region_shares_probe_without_holding_cache_lock(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from system.backend import maintenance

    started = Event()
    complete = Event()
    calls = []

    def public_ip_country():
        assert maintenance._package_source_cache_lock.acquire(blocking=False)
        maintenance._package_source_cache_lock.release()
        calls.append(True)
        started.set()
        assert complete.wait(timeout=5)
        return 'CN'

    monkeypatch.setattr(maintenance, '_package_source_cache', None)
    monkeypatch.setattr(maintenance, '_package_source_probe', None)
    monkeypatch.setattr(maintenance, '_local_timezone_indicates_mainland_china', lambda: False)
    monkeypatch.setattr(maintenance, '_public_ip_country_code', public_ip_country)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(maintenance.is_mainland_china)
        try:
            assert started.wait(timeout=5)
            second = executor.submit(maintenance.is_mainland_china)
        finally:
            complete.set()
        assert first.result(timeout=5) is True
        assert second.result(timeout=5) is True
    assert maintenance.resolve_package_source()[0] == 'aliyun'
    assert calls == [True]


def test_backend_restart_terminates_unready_child(monkeypatch, tmp_path):
    from system.backend import maintenance
    from types import SimpleNamespace
    stopped = []
    child = SimpleNamespace(poll=lambda: None,
        terminate=lambda: stopped.append(True), wait=lambda **kw: None)
    monkeypatch.setattr(maintenance, 'logs_dir', lambda: tmp_path)
    monkeypatch.setattr(maintenance, '_backend_is_ready', lambda: False, raising=False)
    monkeypatch.setattr(maintenance.subprocess, 'Popen', lambda *a, **kw: child)
    with pytest.raises(RuntimeError, match='就绪'):
        maintenance._start_backend(timeout_seconds=0)
    assert stopped == [True]
