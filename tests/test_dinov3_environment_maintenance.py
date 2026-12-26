"""Backend environment-maintenance contracts for DINOv3 acceleration."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest


def _prepare_worker_paths(tmp_path, monkeypatch):
    from system.backend import dinov3_maintenance as worker
    from system.backend import maintenance, tensorrt_setup

    monkeypatch.setattr(maintenance, "project_root", lambda: tmp_path)
    monkeypatch.setattr(
        maintenance,
        "maintenance_status_path",
        lambda: tmp_path / "status.json",
    )
    monkeypatch.setattr(
        maintenance,
        "maintenance_log_path",
        lambda: tmp_path / "maintenance.log",
    )
    monkeypatch.setattr(maintenance, "_wait_for_process_exit", lambda _pid: None)
    monkeypatch.setattr(maintenance, "_wait_for_port_release", lambda: None)
    monkeypatch.setattr(maintenance, "_start_backend", lambda: None)
    monkeypatch.setattr(tensorrt_setup, "prepare", lambda *_args: ([], []))
    return worker, maintenance


def _capture_install(worker, monkeypatch):
    from system.backend import maintenance

    calls: dict[str, object] = {
        "pytorch": [],
        "dino_deps": [],
        "yolo_deps": [],
        "component": [],
    }
    monkeypatch.setattr(
        worker,
        "_ensure_gpu_pytorch_environment",
        lambda *args, **kwargs: calls["pytorch"].append((args, kwargs)),
    )
    monkeypatch.setattr(
        worker,
        "_install_dino_python_dependencies",
        lambda *args, **kwargs: calls["dino_deps"].append((args, kwargs)),
    )
    monkeypatch.setattr(
        worker,
        "_ensure_yolo_python_dependencies",
        lambda *args, **kwargs: calls["yolo_deps"].append((args, kwargs)),
    )
    monkeypatch.setattr(
        worker,
        "install_dinov3_component",
        lambda **kwargs: (
            calls["component"].append(kwargs)
            or {"healthy": True, "manifest": "Neri.neri.json"}
        ),
    )
    monkeypatch.setattr(
        worker,
        "_capture_selected_classification_context",
        lambda: None,
    )
    monkeypatch.setattr(worker, "_migrate_selected_classification_model", lambda *a: None)
    return calls


def test_install_request_acceleration_and_repair_only_contract(monkeypatch):
    from system.backend import dinov3_environment as env_api
    from system.backend.main import app

    calls = []

    def fake_start(
        env_choice="自动检测",
        package_source="auto",
        runtime_choice="auto",
        acceleration="auto",
        repair_only=False,
    ):
        calls.append(
            (env_choice, package_source, runtime_choice, acceleration, repair_only)
        )
        return {
            "operation": "install_dinov3",
            "maintenance_id": "test-install",
            "state": "starting",
            "message": "ok",
            "progress": 0,
            "runtime_choice": runtime_choice,
            "acceleration": acceleration,
            "repair_only": repair_only,
        }

    monkeypatch.setattr(env_api, "start_dinov3_install", fake_start)
    monkeypatch.setattr(env_api, "schedule_backend_shutdown", lambda *, maintenance_id: None)
    with TestClient(app) as client:
        default_response = client.post("/api/environment/install-dinov3", json={})
        litert_response = client.post(
            "/api/environment/install-dinov3",
            json={"runtime_choice": "cpu", "acceleration": "litert"},
        )
        repair_response = client.post(
            "/api/environment/install-dinov3",
            json={
                "runtime_choice": "gpu",
                "acceleration": "pytorch",
                "repair_only": True,
            },
        )
        trt_response = client.post(
            "/api/environment/install-dinov3",
            json={"runtime_choice": "gpu", "acceleration": "tensorrt_fp16"},
        )
        bad_response = client.post(
            "/api/environment/install-dinov3",
            json={"acceleration": "cuda"},
        )

    assert default_response.status_code == 202
    assert default_response.json()["acceleration"] == "auto"
    assert default_response.json()["repair_only"] is False
    assert litert_response.status_code == 202
    assert repair_response.status_code == 202
    assert repair_response.json()["repair_only"] is True
    assert trt_response.status_code == 202
    assert bad_response.status_code == 422
    assert calls == [
        ("自动检测", "auto", "auto", "auto", False),
        ("自动检测", "auto", "cpu", "litert", False),
        ("自动检测", "auto", "gpu", "pytorch", True),
        ("自动检测", "auto", "gpu", "tensorrt_fp16", False),
    ]


def test_start_install_passes_acceleration_and_repair_only_to_worker(
    tmp_path,
    monkeypatch,
):
    from system.backend import dinov3_maintenance as worker
    from system.backend import maintenance

    monkeypatch.setattr(maintenance, "project_root", lambda: tmp_path)
    monkeypatch.setattr(
        maintenance,
        "maintenance_status_path",
        lambda: tmp_path / "status.json",
    )
    monkeypatch.setattr(
        maintenance,
        "maintenance_log_path",
        lambda: tmp_path / "maintenance.log",
    )
    monkeypatch.setattr(maintenance, "read_maintenance_status", lambda: {})
    monkeypatch.setattr(maintenance, "toolkit_python", lambda: Path(sys.executable))
    monkeypatch.setattr(
        maintenance,
        "resolve_package_source",
        lambda _source: ("official", "官方源", "https://pypi.org/simple"),
    )
    commands = []
    monkeypatch.setattr(
        worker.subprocess,
        "Popen",
        lambda command, **kwargs: (
            commands.append(command) or SimpleNamespace(pid=4321)
        ),
    )

    status = worker.start_dinov3_install(
        "自动检测",
        "official",
        "gpu",
        acceleration="tensorrt_fp16",
        repair_only=True,
    )
    assert status["acceleration"] == "tensorrt_fp16"
    assert status["repair_only"] is True
    command = commands[0]
    assert command[command.index("--acceleration") + 1] == "tensorrt_fp16"
    assert "--repair-only" in command

    with pytest.raises(ValueError):
        worker.start_dinov3_install(acceleration="unsupported")
    with pytest.raises(ValueError):
        worker.start_dinov3_install(runtime_choice="cpu", acceleration="pytorch")


def test_missing_dino_dependencies_include_scipy_and_runtime_specific_packages(
    monkeypatch,
):
    from system.backend import dinov3_maintenance as worker

    monkeypatch.setattr(worker.importlib.util, "find_spec", lambda _name: None)
    assert worker._missing_dino_dependencies(runtime="cpu") == [
        "numpy",
        "pillow>=11.2.1",
        "opencv-python-headless>=4.5.5",
        "scipy",
        "scikit-learn>=1.3,<2",
        "ai-edge-litert==2.3.0",
    ]
    assert worker._missing_dino_dependencies(runtime="gpu") == [
        "numpy",
        "pillow>=11.2.1",
        "opencv-python-headless>=4.5.5",
        "scipy",
        "scikit-learn>=1.3,<2",
    ]


def test_yolo_dependency_install_runs_only_when_ultralytics_missing(
    tmp_path,
    monkeypatch,
):
    from system.backend import dinov3_maintenance as worker
    from system.backend import maintenance

    _prepare_worker_paths(tmp_path, monkeypatch)
    installs = []
    status_updates = []
    monkeypatch.setattr(
        maintenance,
        "_write_status",
        lambda updates, **kwargs: status_updates.append(updates),
    )
    monkeypatch.setattr(
        maintenance,
        "_run_ultralytics_install",
        lambda *args, **kwargs: installs.append((args, kwargs)),
    )
    monkeypatch.setattr(worker.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(
        worker.importlib.metadata,
        "version",
        lambda _name: worker._tensorrt_video._ULTRALYTICS,
    )
    worker._ensure_yolo_python_dependencies("official")
    assert installs == []

    monkeypatch.setattr(worker.importlib.util, "find_spec", lambda _name: None)
    worker._ensure_yolo_python_dependencies("official", progress_start=50, progress_end=60)
    assert installs == [(("official",), {"progress_start": 50, "progress_end": 60})]
    assert status_updates == [
        {
            "state": "running",
            "message": f"正在补齐 YOLO 探测所需的 ultralytics=={worker._tensorrt_video._ULTRALYTICS} 运行依赖...",
            "progress": 50,
        }
    ]


def test_gpu_pytorch_install_repairs_missing_torchvision(tmp_path, monkeypatch):
    from system.backend import dinov3_maintenance as worker
    from system.backend import maintenance

    _prepare_worker_paths(tmp_path, monkeypatch)
    calls = _capture_install(worker, monkeypatch)
    monkeypatch.setattr(
        worker.importlib.util,
        "find_spec",
        lambda name: None if name == "torchvision" else object(),
    )
    monkeypatch.setattr(worker, "_installed_torch_supports_gpu", lambda: True)

    assert (
        worker._run(
            [
                "--operation",
                "install_dinov3",
                "--backend-pid",
                "0",
                "--runtime-choice",
                "gpu",
                "--acceleration",
                "pytorch",
            ]
        )
        == 0
    )
    assert len(calls["pytorch"]) == 1
    assert len(calls["dino_deps"]) == 1
    assert calls["dino_deps"][0][1]["runtime"] == "gpu"
    assert len(calls["yolo_deps"]) == 1
    assert calls["component"][0]["resolved_runtime_choice"] == "gpu"


def test_cpu_litert_install_skips_torch_and_yolo_dependencies(tmp_path, monkeypatch):
    from system.backend import dinov3_maintenance as worker

    _prepare_worker_paths(tmp_path, monkeypatch)
    calls = _capture_install(worker, monkeypatch)

    assert (
        worker._run(
            [
                "--operation",
                "install_dinov3",
                "--backend-pid",
                "0",
                "--runtime-choice",
                "cpu",
                "--acceleration",
                "litert",
            ]
        )
        == 0
    )
    assert calls["pytorch"] == []
    assert calls["yolo_deps"] == []
    assert calls["dino_deps"][0][1]["runtime"] == "cpu"
    status = json.loads((tmp_path / "status.json").read_text("utf-8"))
    assert status["resolved_runtime_choice"] == "cpu"
    assert status["resolved_acceleration"] == "litert"


@pytest.mark.parametrize("requested_acceleration", ["auto", "tensorrt_fp16"])
def test_existing_compatible_tensorrt_engine_is_reused(
    tmp_path,
    monkeypatch,
    requested_acceleration,
):
    from system.backend import dinov3_maintenance as worker

    _prepare_worker_paths(tmp_path, monkeypatch)
    calls = _capture_install(worker, monkeypatch)
    monkeypatch.setattr(
        worker,
        "_inspect_existing_tensorrt",
        lambda **kwargs: {"available": True, "detector": "larch.pt"},
    )
    monkeypatch.setattr(
        worker,
        "_build_tensorrt_engine",
        lambda *_args, **_kwargs: pytest.fail("existing engine should be reused"),
    )

    assert (
        worker._run(
            [
                "--operation",
                "install_dinov3",
                "--backend-pid",
                "0",
                "--runtime-choice",
                "gpu",
                "--acceleration",
                requested_acceleration,
            ]
        )
        == 0
    )
    assert len(calls["component"]) == 1
    status = json.loads((tmp_path / "status.json").read_text("utf-8"))
    assert status["resolved_acceleration"] == "tensorrt_fp16"
    assert status["tensorrt_reused"] is True
    assert status["tensorrt_build_attempted"] is False
    assert status["tensorrt_unavailable"] is False
    assert "已复用兼容的本机 TensorRT FP16 引擎" in status["message"]


def test_explicit_tensorrt_missing_build_inputs_reports_actionable_reason(
    tmp_path,
    monkeypatch,
):
    from system.backend import dinov3_maintenance as worker

    _prepare_worker_paths(tmp_path, monkeypatch)
    calls = _capture_install(worker, monkeypatch)
    monkeypatch.setattr(
        worker,
        "_inspect_existing_tensorrt",
        lambda **kwargs: {"available": False, "reason": "未找到本机引擎。"},
    )
    monkeypatch.setattr(
        worker,
        "_check_tensorrt_build_readiness",
        lambda: {
            "ready": False,
            "issues": ["未找到可信本机 Larch 权重（不会自动下载）。"],
            "weights": None,
        },
    )
    monkeypatch.setattr(
        worker,
        "_build_tensorrt_engine",
        lambda *_args, **_kwargs: pytest.fail("unsafe build must not start"),
    )

    assert (
        worker._run(
            [
                "--operation",
                "install_dinov3",
                "--backend-pid",
                "0",
                "--runtime-choice",
                "gpu",
                "--acceleration",
                "tensorrt_fp16",
            ]
        )
        == 0
    )
    assert len(calls["component"]) == 1
    status = json.loads((tmp_path / "status.json").read_text("utf-8"))
    assert status["state"] == "completed"
    assert status["resolved_acceleration"] == "pytorch"
    assert status["tensorrt_unavailable"] is True
    assert status["tensorrt_build_attempted"] is False
    assert "回退自动加速" not in status["message"]
    assert "可使用 PyTorch" in status["message"]
    assert "切换到自动检测" in status["message"]
    assert "未找到可信本机 Larch 权重" in status["message"]


def test_explicit_tensorrt_local_build_success_and_failure_fallback(
    tmp_path,
    monkeypatch,
):
    from system.backend import dinov3_maintenance as worker

    _prepare_worker_paths(tmp_path, monkeypatch)
    _capture_install(worker, monkeypatch)
    weights = tmp_path / "larch.pt"
    weights.write_bytes(b"weights")
    monkeypatch.setattr(
        worker,
        "_inspect_existing_tensorrt",
        lambda **kwargs: {"available": False, "reason": "未找到本机引擎。"},
    )
    monkeypatch.setattr(
        worker,
        "_check_tensorrt_build_readiness",
        lambda: {"ready": True, "issues": [], "weights": weights},
    )
    built = []
    monkeypatch.setattr(
        worker,
        "_build_tensorrt_engine",
        lambda path: built.append(path) or "larch.pt",
    )

    assert (
        worker._run(
            [
                "--operation",
                "install_dinov3",
                "--backend-pid",
                "0",
                "--runtime-choice",
                "gpu",
                "--acceleration",
                "tensorrt_fp16",
            ]
        )
        == 0
    )
    assert built == [weights]
    built_status = json.loads((tmp_path / "status.json").read_text("utf-8"))
    assert built_status["resolved_acceleration"] == "tensorrt_fp16"
    assert built_status["tensorrt_build_attempted"] is True
    assert built_status["tensorrt_unavailable"] is False
    assert "本机构建并启用" in built_status["message"]

    def fail_build(_path):
        raise RuntimeError("TensorRT engine build failed")

    monkeypatch.setattr(worker, "_build_tensorrt_engine", fail_build)
    assert (
        worker._run(
            [
                "--operation",
                "install_dinov3",
                "--backend-pid",
                "0",
                "--runtime-choice",
                "gpu",
                "--acceleration",
                "tensorrt_fp16",
            ]
        )
        == 0
    )
    failed_status = json.loads((tmp_path / "status.json").read_text("utf-8"))
    assert failed_status["resolved_acceleration"] == "pytorch"
    assert failed_status["tensorrt_build_attempted"] is True
    assert failed_status["tensorrt_unavailable"] is True
    assert "可使用 PyTorch" in failed_status["message"]
    assert "TensorRT engine build failed" in failed_status["message"]


def test_build_weights_must_come_from_trusted_model_directories(monkeypatch, tmp_path):
    from system.backend import dinov3_maintenance as worker

    bundled = tmp_path / "detect" / "bundled"
    user = tmp_path / "detect" / "user"
    sync = tmp_path / "detect" / "sync"
    for directory in (bundled, user, sync):
        directory.mkdir(parents=True)
    layout = SimpleNamespace(
        detect_bundled=bundled,
        detect_user=user,
        detect_sync=sync,
    )
    monkeypatch.setattr(
        "system.model_sync.layout.get_model_layout",
        lambda: layout,
    )
    user_weights = user / "md_v1000.0.0-larch.pt"
    user_weights.write_bytes(b"official-larch")
    digest = hashlib.sha256(b"official-larch").hexdigest()
    assert worker._find_larch_weights(digest, trusted_only=True) is None

    sync_weights = sync / "md_v1000.0.0-larch.pt"
    sync_weights.write_bytes(b"official-larch")
    assert worker._find_larch_weights(digest, trusted_only=True) == sync_weights


def test_larch_build_preflight_requires_pinned_offline_toolchain(
    tmp_path,
    monkeypatch,
):
    from scripts import build_larch_tensorrt as builder

    weights = tmp_path / "md_v1000.0.0-larch.pt"
    weights.write_bytes(b"trusted-local-weights")
    monkeypatch.setattr(
        builder,
        "LARCH_SHA256",
        hashlib.sha256(b"trusted-local-weights").hexdigest(),
    )
    modules = {
        "onnx": SimpleNamespace(__version__="1.23.2"),
        "torch": SimpleNamespace(
            __version__="2.14.0+cu132",
            version=SimpleNamespace(cuda="13.2"),
            cuda=SimpleNamespace(is_available=lambda: True),
        ),
        "ultralytics": SimpleNamespace(__version__="8.4.244"),
        "tensorrt": SimpleNamespace(__version__="10.16.1.11"),
    }
    monkeypatch.setattr(
        builder.importlib,
        "import_module",
        lambda name: modules[name],
    )

    report = builder.preflight(weights)
    assert report["ok"] is True
    assert report["issues"] == []

    modules["ultralytics"].__version__ = "8.4.50"
    modules["torch"].version.cuda = "12.8"
    failed = builder.preflight(weights)
    assert failed["ok"] is False
    assert any("ultralytics==8.4.244" in issue for issue in failed["issues"])
    assert any("PyTorch CUDA 13.x" in issue for issue in failed["issues"])


def test_tensorrt_install_failure_restores_previous_engine_files(
    tmp_path,
    monkeypatch,
):
    from system.backend import dinov3_maintenance as worker

    target = tmp_path / "video_trt"
    target.mkdir()
    (target / "larch-fp16.engine").write_bytes(b"old-engine")
    (target / "engine-info.json").write_text('{"enabled":true}', encoding="utf-8")
    (target / "runtime").mkdir()
    (target / "runtime" / "marker").write_text("keep", encoding="utf-8")
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "larch-fp16.engine").write_bytes(b"new-engine")
    (candidate / "engine-info.json").write_text('{"enabled":true}', encoding="utf-8")
    monkeypatch.setattr(
        worker,
        "_inspect_existing_tensorrt",
        lambda **kwargs: {"available": False, "reason": "validation failed"},
    )

    with pytest.raises(RuntimeError, match="validation failed"):
        worker._install_tensorrt_bundle_files(candidate, target)

    assert (target / "larch-fp16.engine").read_bytes() == b"old-engine"
    assert (target / "engine-info.json").read_text("utf-8") == '{"enabled":true}'
    assert (target / "runtime" / "marker").read_text("utf-8") == "keep"
    assert not list(target.glob("*.backup-*"))


def test_failed_local_build_leaves_existing_tensorrt_files_untouched(
    tmp_path,
    monkeypatch,
):
    from system.backend import dinov3_maintenance as worker
    from system.backend import maintenance

    target = tmp_path / "toolkit" / "video_trt"
    target.mkdir(parents=True)
    (target / "larch-fp16.engine").write_bytes(b"old-engine")
    (target / "engine-info.json").write_text('{"enabled":true}', encoding="utf-8")
    script = tmp_path / "build.py"
    script.write_text("# build", encoding="utf-8")
    weights = tmp_path / "larch.pt"
    weights.write_bytes(b"weights")
    monkeypatch.setattr(maintenance, "project_root", lambda: tmp_path)
    monkeypatch.setattr(worker, "_tensorrt_bundle_root", lambda: target)
    monkeypatch.setattr(worker, "_tensorrt_build_script", lambda: script)
    monkeypatch.setattr(worker, "_tensorrt_builder_python", lambda: Path(sys.executable))
    monkeypatch.setattr(
        worker.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="RuntimeError: build failed",
        ),
    )

    with pytest.raises(RuntimeError, match="build failed"):
        worker._build_tensorrt_engine(weights)

    assert (target / "larch-fp16.engine").read_bytes() == b"old-engine"
    assert (target / "engine-info.json").read_text("utf-8") == '{"enabled":true}'
    assert not list(target.parent.glob(".video_trt-build-*"))


def test_repair_only_fixes_dependencies_without_replacing_model_or_migrating(
    tmp_path,
    monkeypatch,
):
    from system.backend import dinov3_maintenance as worker

    _prepare_worker_paths(tmp_path, monkeypatch)
    calls = _capture_install(worker, monkeypatch)
    monkeypatch.setattr(
        worker,
        "dinov3_component_status",
        lambda **kwargs: {
            "installed": True,
            "healthy": True,
            "resolved_runtime_choice": "gpu",
        },
    )
    monkeypatch.setattr(
        worker,
        "install_dinov3_component",
        lambda **kwargs: pytest.fail("repair_only must not replace the model"),
    )
    monkeypatch.setattr(
        worker,
        "_capture_selected_classification_context",
        lambda: pytest.fail("repair_only must not migrate model selection"),
    )
    monkeypatch.setattr(
        worker,
        "_migrate_selected_classification_model",
        lambda *args: pytest.fail("repair_only must not migrate model selection"),
    )

    assert (
        worker._run(
            [
                "--operation",
                "install_dinov3",
                "--backend-pid",
                "0",
                "--runtime-choice",
                "gpu",
                "--acceleration",
                "pytorch",
                "--repair-only",
            ]
        )
        == 0
    )
    assert len(calls["pytorch"]) == 1
    assert len(calls["dino_deps"]) == 1
    assert len(calls["yolo_deps"]) == 1
    status = json.loads((tmp_path / "status.json").read_text("utf-8"))
    assert status["state"] == "completed"
    assert status["repair_only"] is True
    assert "模型未被下载或更新" in status["message"]


@pytest.mark.parametrize(
    "component_status",
    [
        {"installed": False, "healthy": False, "message": "未安装"},
        {"installed": True, "healthy": False, "message": "文件校验失败"},
        {
            "installed": True,
            "healthy": True,
            "resolved_runtime_choice": "cpu",
        },
    ],
)
def test_repair_only_rejects_missing_unhealthy_or_mismatched_component(
    tmp_path,
    monkeypatch,
    component_status,
):
    from system.backend import dinov3_maintenance as worker

    _prepare_worker_paths(tmp_path, monkeypatch)
    dependency_calls = []
    monkeypatch.setattr(
        worker,
        "_ensure_gpu_pytorch_environment",
        lambda *args, **kwargs: dependency_calls.append(args),
    )
    monkeypatch.setattr(
        worker,
        "_install_dino_python_dependencies",
        lambda *args, **kwargs: dependency_calls.append(args),
    )
    monkeypatch.setattr(
        worker,
        "_ensure_yolo_python_dependencies",
        lambda *args, **kwargs: dependency_calls.append(args),
    )
    monkeypatch.setattr(
        worker,
        "install_dinov3_component",
        lambda **kwargs: pytest.fail("repair_only must not download the model"),
    )
    monkeypatch.setattr(
        worker,
        "dinov3_component_status",
        lambda **kwargs: component_status,
    )

    assert (
        worker._run(
            [
                "--operation",
                "install_dinov3",
                "--backend-pid",
                "0",
                "--runtime-choice",
                "gpu",
                "--acceleration",
                "pytorch",
                "--repair-only",
            ]
        )
        == 1
    )
    assert dependency_calls == []
    status = json.loads((tmp_path / "status.json").read_text("utf-8"))
    assert status["state"] == "failed"
    assert "repair_only" in status["message"]
