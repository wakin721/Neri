"""Environment-maintenance worker for the offline DINOv3 component."""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
from typing import Any, Literal, Sequence
import uuid

from system.dinov3 import tensorrt_video as _tensorrt_video
from system.dinov3.component import (
    _component_root,
    dinov3_component_status,
    install_dinov3_component,
    remove_dinov3_component,
)
from system.dinov3.runtime_selection import (
    RUNTIME_CHOICES,
    resolve_runtime_choice,
    validate_runtime_choice,
)
from system.python_runtime import PYTHON_ISOLATION_ARGS, python_environment, python_module_command
from system.dinov3.download_diagnostics import event_line, exception_details, redact, sanitize_tree

from . import maintenance as _maintenance

ACCELERATION_CHOICES = ("auto", "litert", "pytorch", "tensorrt_fp16")
AccelerationChoice = Literal["auto", "litert", "pytorch", "tensorrt_fp16"]
LARCH_SHA256 = "029b81bcbe58f22b8e86a8d47232b925409ad7b8122f4f48617a7b9d3fe2f273"
TENSORRT_TRT_VERSION = "10.16.1.11"
TENSORRT_BUILD_TIMEOUT_SECONDS = 30 * 60

DINO_OPTIONAL_DEPENDENCIES = {
    "numpy": "numpy",
    "PIL": "pillow>=11.2.1",
    "cv2": "opencv-python-headless>=4.5.5",
    "scipy": "scipy",
    "sklearn": "scikit-learn>=1.3,<2",
}
DINO_CPU_OPTIONAL_DEPENDENCIES = {
    **DINO_OPTIONAL_DEPENDENCIES,
    "ai_edge_litert": "ai-edge-litert==2.3.0",
}
_LEGACY_PREVIEW_FILENAMES = frozenset(
    {
        "neri1.2preview.neri.json",
        "neri1.2preview-litert.neri.json",
    }
)
_LEGACY_PREVIEW_DISPLAY_NAMES = frozenset(
    {
        "neri1.2preview",
        "neri1.2preview·litert",
        "neri1.2preview（litert fp32 cpu）",
    }
)


def validate_acceleration(acceleration: object) -> AccelerationChoice:
    if not isinstance(acceleration, str) or acceleration not in ACCELERATION_CHOICES:
        raise ValueError(
            f"Unsupported acceleration: {acceleration!r}; expected one of "
            "'auto', 'litert', 'pytorch', 'tensorrt_fp16'."
        )
    return acceleration  # type: ignore[return-value]


def _validate_install_choices(
    runtime_choice: str,
    acceleration: str,
) -> tuple[str, AccelerationChoice]:
    requested_runtime = validate_runtime_choice(runtime_choice)
    validated_acceleration = validate_acceleration(acceleration)
    if validated_acceleration == "litert" and requested_runtime == "gpu":
        raise ValueError("acceleration=litert 与 runtime_choice=gpu 不匹配。")
    if validated_acceleration in ("pytorch", "tensorrt_fp16") and requested_runtime == "cpu":
        raise ValueError(
            f"acceleration={validated_acceleration} 与 runtime_choice=cpu 不匹配。"
        )
    return requested_runtime, validated_acceleration


def _resolve_install_runtime(runtime_choice: str, acceleration: str) -> str:
    requested_runtime, validated_acceleration = _validate_install_choices(
        runtime_choice,
        acceleration,
    )
    if validated_acceleration == "litert":
        return "cpu"
    if validated_acceleration in ("pytorch", "tensorrt_fp16"):
        return "gpu"
    return resolve_runtime_choice(requested_runtime)


def _installed_torch_supports_gpu() -> bool:
    # Loading torch here would lock its DLLs during the following pip repair.
    # subprocess.run waits for the probe to exit before any packages are changed.
    if importlib.util.find_spec("torch") is None:
        return False
    probe = (
        "import json; import torch; "
        "xpu=getattr(torch,'xpu',None); "
        "available=bool(torch.cuda.is_available()) or "
        f"({bool(_maintenance.XPU_ENABLED)!r} and xpu is not None and bool(xpu.is_available())); "
        "print(json.dumps({'gpu_available':bool(available)}))"
    )
    try:
        result = subprocess.run(
            [str(_maintenance.toolkit_python()), *PYTHON_ISOLATION_ARGS, "-c", probe],
            capture_output=True, text=True, timeout=60,
            env=python_environment(), creationflags=_maintenance._creation_flags(),
        )
        if result.returncode != 0:
            return False
        value = json.loads(result.stdout)
        return isinstance(value, dict) and value.get('gpu_available') is True
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False


def _resolve_gpu_pytorch_env_choice(env_choice: str) -> tuple[str, dict[str, Any]]:
    plan = _maintenance.resolve_pytorch_install_plan(env_choice)
    cpu_index = _maintenance.PYTORCH_CPU_INDEX_URL.rstrip("/")
    if plan["index_url"].rstrip("/") == cpu_index and (env_choice or "").strip() != "自动检测":
        auto_plan = _maintenance.resolve_pytorch_install_plan("自动检测")
        if auto_plan["index_url"].rstrip("/") != cpu_index:
            return "自动检测", auto_plan
    return env_choice, plan


def _ensure_gpu_pytorch_environment(
    env_choice: str,
    package_source: str,
    *,
    progress_start: int = 5,
    progress_end: int = 35,
) -> None:
    effective_env_choice, plan = _resolve_gpu_pytorch_env_choice(env_choice)
    cpu_index = _maintenance.PYTORCH_CPU_INDEX_URL.rstrip("/")
    torch_missing = importlib.util.find_spec("torch") is None
    torchvision_missing = importlib.util.find_spec("torchvision") is None
    needs_gpu_repair = (
        plan["index_url"].rstrip("/") != cpu_index
        and not _installed_torch_supports_gpu()
    )
    if not torch_missing and not torchvision_missing and not needs_gpu_repair:
        return
    message = (
        "未检测到 PyTorch，正在安装共享 PyTorch 运行环境..."
        if torch_missing
        else (
            "检测到 PyTorch 缺少 torchvision，正在补齐共享 PyTorch 运行环境..."
            if torchvision_missing
            else "检测到当前 PyTorch 不支持 GPU，正在安装 GPU 版本 PyTorch 运行环境..."
        )
    )
    _maintenance._write_status({"message": message, "progress": progress_start})
    _maintenance._run_pytorch_install(
        effective_env_choice,
        package_source,
        progress_start=progress_start,
        progress_end=progress_end,
    )


def _settings_file_path() -> Path:
    return _maintenance.project_root() / "temp" / "settings.json"


def _is_legacy_preview_selection(saved_value: str) -> bool:
    trimmed = saved_value.strip()
    if not trimmed:
        return False
    folded = trimmed.casefold()
    if folded in _LEGACY_PREVIEW_DISPLAY_NAMES or folded in _LEGACY_PREVIEW_FILENAMES:
        return True
    normalized = trimmed.replace("\\", "/").casefold()
    return any(
        normalized.endswith(suffix)
        for suffix in (
            "/model/cls/bundled/neri1.2preview-litert.neri.json",
            "/model/cls/bundled/neri1.2preview.neri.json",
            "/model/dinov3/neri1.2preview-litert.neri.json",
            "/model/dinov3/neri1.2preview.neri.json",
        )
    )


def _capture_selected_classification_context() -> dict[str, Any] | None:
    settings_path = _settings_file_path()
    if not settings_path.is_file():
        return None
    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(settings, dict):
        return None
    saved = (
        settings.get("selected_classification_model")
        if "selected_classification_model" in settings
        else settings.get("selected_cls_model")
    )
    if not isinstance(saved, str) or not saved.strip():
        return None
    raw_value = saved.strip()
    candidate = Path(raw_value)
    if not candidate.is_absolute():
        candidate = _maintenance.project_root() / candidate
    previous_family: str | None = None
    previous_preview_base = False
    if candidate.is_file() and candidate.name.casefold().endswith(".neri.json"):
        from system.dinov3.shared_learning import PREVIEW_BASE, family_descriptor

        previous = family_descriptor(candidate)
        if previous:
            previous_family = previous["id"]
            previous_preview_base = previous["base_sha256"] == PREVIEW_BASE
    return {
        "settings_path": settings_path,
        "previous_family": previous_family,
        "legacy_preview": _is_legacy_preview_selection(raw_value),
        "selected_component": candidate.resolve().parent == _component_root().resolve(),
        "previous_preview_base": previous_preview_base,
        "saved_value": saved,
    }


def _migrate_selected_classification_model(
    context: dict[str, Any] | None,
    installed_status: dict[str, Any],
) -> None:
    if not context or not isinstance(installed_status, dict):
        return
    manifest_name = installed_status.get("manifest")
    if not isinstance(manifest_name, str) or not manifest_name:
        return
    from system.dinov3.shared_learning import PREVIEW_BASE, PREVIEW_ENCODER, family_descriptor

    new_manifest = (_component_root() / manifest_name).resolve()
    if context.get("selected_component") and context.get("saved_value"):
        previous = _component_root() / Path(context["saved_value"]).name
        if previous.name.lower().endswith(".neri.json") and previous.is_file():
            new_manifest = previous.resolve()
    if not new_manifest.is_file():
        return
    try:
        new_payload = json.loads(new_manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return
    should_migrate = False
    from system.dinov3.runtime import CANDIDATE_MEMORY_MODE
    descriptor = family_descriptor(new_manifest, new_payload)
    if new_payload.get("local_learning_mode") == CANDIDATE_MEMORY_MODE:
        should_migrate = (context.get("selected_component") or context.get("previous_preview_base")
                          or context["legacy_preview"])
    elif descriptor is None:
        return
    elif context["previous_family"] is not None:
        should_migrate = descriptor["id"] == context["previous_family"]
    elif context["legacy_preview"]:
        should_migrate = (
            new_payload.get("encoder_sha256") == PREVIEW_ENCODER
            and descriptor.get("base_sha256") == PREVIEW_BASE
        )
    if not should_migrate:
        return
    settings_path: Path = context["settings_path"]
    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return
    if not isinstance(settings, dict):
        return
    if "saved_value" in context and settings.get("selected_classification_model", settings.get("selected_cls_model")) != context["saved_value"]:
        return
    target_value = str(new_manifest)
    if settings.get("selected_classification_model") == target_value:
        return
    settings["selected_classification_model"] = target_value
    settings_path.write_text(
        json.dumps(settings, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )


def _missing_dino_dependencies(*, runtime: str = "gpu") -> list[str]:
    dependencies = (
        DINO_CPU_OPTIONAL_DEPENDENCIES if runtime == "cpu" else DINO_OPTIONAL_DEPENDENCIES
    )
    return [
        package_spec
        for module_name, package_spec in dependencies.items()
        if importlib.util.find_spec(module_name) is None
    ]


def _install_dino_python_dependencies(
    package_source: str = "auto",
    *,
    runtime: str = "gpu",
    progress_start: int = 35,
    progress_end: int = 55,
) -> None:
    missing = _missing_dino_dependencies(runtime=runtime)
    if not missing:
        return
    python_exe = _maintenance.toolkit_python()
    _, source_label, source_url = _maintenance.resolve_package_source(package_source)
    command = [
        str(python_exe),
        *PYTHON_ISOLATION_ARGS,
        "-m",
        "pip",
        "install",
        "--progress-bar",
        "raw",
        "--timeout",
        str(_maintenance.PIP_NETWORK_TIMEOUT_SECONDS),
        "--retries",
        str(_maintenance.PIP_NETWORK_RETRIES),
        "--cache-dir",
        str(_maintenance.maintenance_pip_cache_dir()),
        "--upgrade",
        *missing,
        "-i",
        source_url,
    ]
    message = f"正在从{source_label}安装 DINOv3 Python 依赖..."
    _maintenance._write_status(
        {"state": "running", "message": message, "progress": progress_start}
    )
    _maintenance._run_commands(
        [command],
        progress_start=progress_start,
        progress_end=progress_end,
        progress_message=message,
    )


_VERSION_ASSIGNMENT_RE = re.compile(
    r"""^\s*__version__\s*=\s*["']([^"']+)["']""",
    re.MULTILINE,
)


def _installed_ultralytics_version() -> str | None:
    spec = importlib.util.find_spec("ultralytics")
    if spec is None:
        return None
    origin = getattr(spec, "origin", None)
    if origin:
        try:
            text = Path(origin).read_text("utf-8", errors="ignore")
        except OSError:
            text = ""
        match = _VERSION_ASSIGNMENT_RE.search(text)
        if match:
            return match.group(1).strip()
    try:
        return importlib.metadata.version("ultralytics")
    except importlib.metadata.PackageNotFoundError:
        return None


def _ensure_yolo_python_dependencies(
    package_source: str = "auto",
    *,
    progress_start: int = 50,
    progress_end: int = 60,
) -> None:
    required = _tensorrt_video._ULTRALYTICS
    installed = _installed_ultralytics_version()
    if installed == required:
        return
    metadata_version: str | None = None
    if installed is not None:
        try:
            metadata_version = importlib.metadata.version("ultralytics")
        except importlib.metadata.PackageNotFoundError:
            metadata_version = None
    force_reinstall = bool(installed and metadata_version == required and installed != required)
    message = (
        f"正在将 ultralytics 从 {installed} 更新到 {required}..."
        if installed
        else f"正在补齐 YOLO 探测所需的 ultralytics=={required} 运行依赖..."
    )
    _maintenance._write_status(
        {"state": "running", "message": message, "progress": progress_start}
    )
    if force_reinstall:
        _maintenance._run_ultralytics_install(
            package_source,
            progress_start=progress_start,
            progress_end=progress_end,
            force_reinstall=True,
        )
    else:
        _maintenance._run_ultralytics_install(
            package_source,
            progress_start=progress_start,
            progress_end=progress_end,
        )


def _tensorrt_bundle_root() -> Path:
    return Path(_tensorrt_video._BUNDLE)


def _tensorrt_build_script() -> Path:
    return _maintenance.project_root() / "scripts" / "build_larch_tensorrt.py"


def _tensorrt_builder_python() -> Path:
    override = os.environ.get("NERI_TRT_BUILDER_PYTHON", "").strip()
    if override:
        return Path(override)
    bundle = _tensorrt_bundle_root()
    for candidate in (
        bundle / "builder" / "python.exe",
        bundle / "builder" / "Scripts" / "python.exe",
        bundle / "builder" / "bin" / "python",
    ):
        if candidate.is_file():
            return candidate
    return _maintenance.toolkit_python()


def _local_detector_model_paths() -> list[str]:
    try:
        from system.model_sync.catalog import discover_models
        from system.model_sync.layout import get_model_layout

        models = discover_models(get_model_layout(), "detect")
    except Exception:  # noqa: BLE001 - model discovery is best effort
        return []
    return [
        str(model.path)
        for model in models
        if str(model.path).lower().endswith(".pt")
    ]


def _find_larch_weights(
    expected_sha256: str | None = None,
    *,
    trusted_only: bool = False,
) -> Path | None:
    try:
        from system.model_sync.layout import get_model_layout

        layout = get_model_layout()
    except Exception:  # noqa: BLE001 - status/reporting boundary
        return None
    candidates: list[Path] = []
    directories = (
        (layout.detect_bundled, layout.detect_sync)
        if trusted_only
        else (layout.detect_bundled, layout.detect_user, layout.detect_sync)
    )
    for directory in directories:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.pt"), key=lambda item: item.name.casefold()):
            if not path.is_file() or "larch" not in path.stem.casefold():
                continue
            try:
                path.resolve().relative_to(directory.resolve())
            except ValueError:
                continue
            candidates.append(path)
    for path in candidates:
        if expected_sha256 is None:
            return path
        try:
            if _tensorrt_video._sha256(path) == expected_sha256:
                return path
        except OSError:
            continue
    return None


def _load_tensorrt_profile() -> tuple[dict[str, Any] | None, str | None]:
    bundle = _tensorrt_bundle_root()
    try:
        if not _tensorrt_video.has_profile():
            return None, "未找到本机 TensorRT FP16 引擎及配置文件。"
        profile = json.loads(
            (bundle / "engine-info.json").read_text(encoding="utf-8-sig")
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return None, f"本机 TensorRT 引擎配置无法读取: {redact(exc)}"
    if not isinstance(profile, dict):
        return None, "本机 TensorRT 引擎配置格式无效。"
    if profile.get("enabled") is not True:
        return None, "本机 TensorRT 引擎配置已禁用。"
    return profile, None


def _tensorrt_incompatibility_reason(profile: dict[str, Any]) -> str:
    if profile.get("engine") != _tensorrt_video._ENGINE:
        return "TensorRT 配置中的引擎文件名不匹配。"
    if profile.get("imgsz") != 640 or profile.get("max_batch") != 8:
        return "TensorRT 配置的输入尺寸或批次上限不匹配。"
    try:
        import torch
        import ultralytics
    except Exception as exc:  # noqa: BLE001 - compatibility boundary
        return f"TensorRT 推理依赖不可用: {redact(exc)}"
    installed_ultralytics = str(getattr(ultralytics, "__version__", ""))
    if installed_ultralytics != _tensorrt_video._ULTRALYTICS:
        return (
            f"Ultralytics 版本为 {installed_ultralytics or '未知'}，"
            f"TensorRT 引擎需要 {_tensorrt_video._ULTRALYTICS}。"
        )
    if not _tensorrt_video.nvidia_available():
        return "未检测到可用的 NVIDIA CUDA GPU，或当前 PyTorch 不支持 CUDA。"
    try:
        current = {
            "cc": list(torch.cuda.get_device_capability()),
            "gpu": torch.cuda.get_device_name(),
            "cuda": torch.version.cuda,
        }
    except Exception as exc:  # noqa: BLE001 - compatibility boundary
        return f"无法读取当前 CUDA GPU 信息: {redact(exc)}"
    labels = {
        "cc": "GPU 计算能力",
        "gpu": "GPU 型号",
        "cuda": "PyTorch CUDA 版本",
    }
    for key, actual in current.items():
        if profile.get(key) != actual:
            return f"TensorRT 配置的{labels[key]}与当前环境不匹配。"
    engine_path = _tensorrt_bundle_root() / _tensorrt_video._ENGINE
    try:
        engine_digest = _tensorrt_video._sha256(engine_path)
    except OSError as exc:
        return f"无法读取 TensorRT 引擎文件: {redact(exc)}"
    if engine_digest != profile.get("sha256"):
        return "TensorRT 引擎文件 SHA-256 校验失败。"
    try:
        runtime_version = str(_tensorrt_video._runtime_version())
    except Exception as exc:  # noqa: BLE001 - compatibility boundary
        return f"缺少与目标引擎匹配的本机 TensorRT 运行库: {redact(exc)}"
    if runtime_version != profile.get("trt"):
        return (
            f"TensorRT 运行库版本为 {runtime_version}，"
            f"引擎需要 {profile.get('trt') or '未知'}。"
        )
    weights_digest = profile.get("weights")
    if not isinstance(weights_digest, str) or not _find_larch_weights(weights_digest):
        if _find_larch_weights() is None:
            return "未找到本机 Larch 探测权重（不会自动下载）。"
        return "本机 Larch 探测权重与 TensorRT 配置不匹配。"
    return "TensorRT 引擎配置与当前环境不兼容。"


def _inspect_existing_tensorrt(*, bundle: Path | None = None) -> dict[str, Any]:
    previous_bundle = _tensorrt_video._BUNDLE
    if bundle is not None:
        _tensorrt_video._BUNDLE = Path(bundle)
    try:
        profile, reason = _load_tensorrt_profile()
        if profile is None:
            return {"available": False, "reason": reason or "TensorRT 引擎不可用。"}
        model_paths = _local_detector_model_paths()
        models = [SimpleNamespace(path=path) for path in model_paths]
        try:
            detector = _tensorrt_video.compatible_detector(models, None)
        except Exception as exc:  # noqa: BLE001 - engine validation boundary
            return {
                "available": False,
                "reason": f"TensorRT 引擎校验失败: {redact(exc)}",
            }
        if detector:
            return {
                "available": True,
                "detector": str(detector),
                "profile": profile,
                "reason": "",
            }
        return {
            "available": False,
            "reason": _tensorrt_incompatibility_reason(profile),
        }
    finally:
        _tensorrt_video._BUNDLE = previous_bundle


def _parse_last_json_object(text: str) -> dict[str, Any] | None:
    for line in reversed(text.splitlines()):
        candidate = line.strip()
        if not candidate.startswith("{"):
            continue
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    return None


def _command_error_summary(prefix: str, completed: subprocess.CompletedProcess) -> str:
    output = "\n".join(
        part for part in (completed.stderr or "", completed.stdout or "") if part
    )
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    keywords = ("error", "exception", "failed", "mismatch", "缺少", "不匹配")
    selected = next(
        (
            line
            for line in reversed(lines)
            if any(keyword in line.lower() for keyword in keywords)
        ),
        lines[-1] if lines else f"退出码 {completed.returncode}",
    )
    return f"{prefix}: {redact(selected)[:600]}"


def _check_tensorrt_build_readiness() -> dict[str, Any]:
    issues: list[str] = []
    weights = _find_larch_weights(LARCH_SHA256, trusted_only=True)
    if weights is None:
        issues.append(
            "官方或同步模型目录中未找到 SHA-256 匹配的 Larch 权重"
            "（不会自动下载）。"
        )
    target = _tensorrt_bundle_root()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        issues.append(f"TensorRT 目录不可写: {redact(exc)}")
    try:
        runtime_version = str(_tensorrt_video._runtime_version())
    except Exception as exc:  # noqa: BLE001 - local runtime boundary
        issues.append(
            "当前运行环境缺少匹配的 TensorRT 运行库（不会自动安装或下载）: "
            f"{redact(exc)}"
        )
    else:
        if runtime_version != TENSORRT_TRT_VERSION:
            issues.append(
                f"当前 TensorRT 运行库版本为 {runtime_version}，"
                f"需要 {TENSORRT_TRT_VERSION}。"
            )
    script = _tensorrt_build_script()
    if not script.is_file():
        issues.append(f"缺少本机 TensorRT 引擎构建脚本: {script}")
    builder_python = _tensorrt_builder_python()
    if not builder_python.is_file():
        issues.append(f"缺少可用的 TensorRT 本机构建 Python: {builder_python}")
    if weights is not None and script.is_file() and builder_python.is_file():
        environment = python_environment()
        environment["YOLO_AUTOINSTALL"] = "false"
        environment["YOLO_OFFLINE"] = "true"
        try:
            completed = subprocess.run(
                [
                    str(builder_python),
                    *PYTHON_ISOLATION_ARGS,
                    str(script),
                    "--check",
                    str(weights),
                ],
                cwd=str(_maintenance.project_root()),
                env=environment,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                creationflags=_maintenance._creation_flags(),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            issues.append(f"无法检查 TensorRT 构建环境: {redact(exc)}")
        else:
            payload = _parse_last_json_object(completed.stdout or "")
            if completed.returncode in (0, 2) and payload is not None:
                reported = payload.get("issues")
                if isinstance(reported, list):
                    issues.extend(
                        str(item) for item in reported if str(item).strip()
                    )
                elif completed.returncode != 0:
                    issues.append("TensorRT 构建环境检查未通过。")
            else:
                issues.append(
                    _command_error_summary("TensorRT 构建环境检查失败", completed)
                )
    deduplicated = list(dict.fromkeys(issues))
    return {
        "ready": not deduplicated,
        "issues": deduplicated,
        "weights": weights,
    }


def _install_tensorrt_bundle_files(candidate: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    filenames = (_tensorrt_video._ENGINE, "engine-info.json")
    backups: dict[str, Path] = {}
    installed: list[str] = []
    try:
        for filename in filenames:
            source = candidate / filename
            destination = target / filename
            if not source.is_file():
                raise RuntimeError(f"TensorRT 构建输出缺少 {filename}。")
            if destination.exists():
                backup = target / f".{filename}.backup-{uuid.uuid4().hex}"
                destination.replace(backup)
                backups[filename] = backup
            source.replace(destination)
            installed.append(filename)
        validation = _inspect_existing_tensorrt(bundle=target)
        if not validation.get("available"):
            raise RuntimeError(
                validation.get("reason") or "新构建的 TensorRT 引擎验证失败。"
            )
    except Exception:
        for filename in installed:
            (target / filename).unlink(missing_ok=True)
        for filename, backup in backups.items():
            if backup.exists():
                backup.replace(target / filename)
        raise
    else:
        for backup in backups.values():
            try:
                backup.unlink(missing_ok=True)
            except OSError:
                pass


def _build_tensorrt_engine(weights: Path) -> str:
    target = _tensorrt_bundle_root()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(
        tempfile.mkdtemp(prefix=".video_trt-build-", dir=target.parent)
    )
    candidate = temporary_root / _tensorrt_video._BUNDLE.name
    try:
        environment = python_environment()
        environment["YOLO_AUTOINSTALL"] = "false"
        environment["YOLO_OFFLINE"] = "true"
        completed = subprocess.run(
            [
                str(_tensorrt_builder_python()),
                *PYTHON_ISOLATION_ARGS,
                str(_tensorrt_build_script()),
                str(weights),
                str(candidate),
            ],
            cwd=str(_maintenance.project_root()),
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TENSORRT_BUILD_TIMEOUT_SECONDS,
            creationflags=_maintenance._creation_flags(),
        )
        if completed.returncode != 0:
            raise RuntimeError(
                _command_error_summary("本机 TensorRT 引擎构建失败", completed)
            )
        validation = _inspect_existing_tensorrt(bundle=candidate)
        if not validation.get("available"):
            raise RuntimeError(
                validation.get("reason") or "新构建的 TensorRT 引擎验证失败。"
            )
        _install_tensorrt_bundle_files(candidate, target)
        return str(validation.get("detector") or "")
    finally:
        shutil.rmtree(temporary_root, ignore_errors=True)


def _prepare_install_acceleration(
    acceleration: AccelerationChoice,
    resolved_runtime: str,
) -> dict[str, Any]:
    base = {
        "resolved_acceleration": "litert" if resolved_runtime == "cpu" else "pytorch",
        "message": "",
        "reason": "",
        "tensorrt_reused": False,
        "tensorrt_build_attempted": False,
        "tensorrt_unavailable": False,
    }
    if resolved_runtime == "cpu" or acceleration == "pytorch":
        return base

    _maintenance._write_status(
        {
            "state": "running",
            "message": "正在检查可复用的 TensorRT FP16 本机引擎...",
            "progress": 86,
        }
    )
    importlib.invalidate_caches()
    try:
        existing = _inspect_existing_tensorrt()
    except Exception as exc:  # noqa: BLE001 - acceleration fallback boundary
        existing = {
            "available": False,
            "reason": f"TensorRT 兼容性检查失败: {redact(exc)}",
        }
    if existing.get("available"):
        return {
            **base,
            "resolved_acceleration": "tensorrt_fp16",
            "message": "已复用兼容的本机 TensorRT FP16 引擎。",
            "tensorrt_reused": True,
        }
    existing_reason = str(
        existing.get("reason") or "未检测到兼容的本机 TensorRT FP16 引擎。"
    )
    if acceleration == "auto":
        return {**base, "reason": existing_reason}

    _maintenance._write_status(
        {
            "state": "running",
            "message": "正在评估安全的 TensorRT FP16 本机引擎构建条件...",
            "progress": 88,
        }
    )
    try:
        readiness = _check_tensorrt_build_readiness()
    except Exception as exc:  # noqa: BLE001 - acceleration fallback boundary
        readiness = {
            "ready": False,
            "issues": [f"TensorRT 构建评估失败: {redact(exc)}"],
            "weights": None,
        }
    if not readiness.get("ready"):
        issues = [
            str(item) for item in readiness.get("issues") or [] if str(item).strip()
        ]
        reason = "；".join(issues) or existing_reason
        return {
            **base,
            "message": (
                "TensorRT FP16 未启用，模型加速设置未修改；"
                f"可使用 PyTorch，或切换到自动检测。原因：{reason}"
            ),
            "reason": reason,
            "tensorrt_unavailable": True,
        }
    _maintenance._write_status(
        {
            "state": "running",
            "message": "正在本机离线构建 TensorRT FP16 引擎...",
            "progress": 90,
        }
    )
    try:
        _build_tensorrt_engine(readiness["weights"])
    except Exception as exc:  # noqa: BLE001 - acceleration fallback boundary
        reason = redact(exc)
        return {
            **base,
            "message": (
                "TensorRT FP16 未启用，模型加速设置未修改；"
                f"可使用 PyTorch，或切换到自动检测。原因：{reason}"
            ),
            "reason": reason,
            "tensorrt_build_attempted": True,
            "tensorrt_unavailable": True,
        }
    return {
        **base,
        "resolved_acceleration": "tensorrt_fp16",
        "message": "已在本机构建并启用 TensorRT FP16 引擎。",
        "tensorrt_build_attempted": True,
    }


def _encoder_status(runtime, acceleration, component):
    """Report the encoder separately. Larch availability does not decide it."""
    if runtime == "cpu":
        return "litert", ""
    if acceleration == "pytorch":
        return "pytorch", ""
    if not component or not component.get("manifest"):
        return "pytorch", ""
    from system.dinov3 import tensorrt_encoder
    from system.dinov3.runtime import read_manifest
    try:
        manifest = _component_root() / component["manifest"]
        payload = read_manifest(manifest)
        if payload.get("inference_recipe") != "tgef":
            return "pytorch", ""
        if tensorrt_encoder.matches(payload, tensorrt_encoder.available_weights()):
            return "tensorrt_fp16", "DINOv3 分类特征可复用本机 TensorRT FP16 引擎。"
    except (ValueError, OSError, KeyError, TypeError):
        pass
    return "pytorch", "未找到匹配的 DINOv3 引擎，分类特征将使用 PyTorch。"


def _assert_repair_only_target(resolved_runtime: str) -> dict[str, Any]:
    status = dinov3_component_status(root=_component_root(), deep=True)
    if not status.get("installed") or not status.get("healthy"):
        detail = str(status.get("message") or "组件未安装或不健康")
        raise RuntimeError(
            "repair_only 仅支持已安装且健康的官方联合模型组件；"
            f"当前状态: {detail}"
        )
    installed_runtime = status.get("resolved_runtime_choice")
    if installed_runtime != resolved_runtime:
        raise RuntimeError(
            "repair_only 不会切换联合模型运行时；"
            f"当前组件运行时为 {installed_runtime or '未知'}，"
            f"请求目标为 {resolved_runtime}。"
        )
    return status


def _start(
    operation: str,
    *,
    env_choice: str = "自动检测",
    package_source: str = "auto",
    runtime_choice: str = "auto",
    acceleration: str = "auto",
    repair_only: bool = False,
) -> dict[str, Any]:
    validated_runtime = validate_runtime_choice(runtime_choice)
    validated_acceleration = validate_acceleration(acceleration)
    if operation == "install_dinov3":
        _validate_install_choices(validated_runtime, validated_acceleration)
    python_exe = _maintenance.toolkit_python()
    if not python_exe.exists():
        raise FileNotFoundError(f"未找到嵌入式 Python: {python_exe}")
    current = _maintenance.read_maintenance_status()
    if current.get("state") in _maintenance.ACTIVE_STATES:
        raise RuntimeError("已有环境维护任务正在执行，请等待其完成。")
    source_key, _, _ = _maintenance.resolve_package_source(package_source)
    message = (
        (
            "联合模型组件依赖修复已开始。"
            if repair_only
            else "联合模型组件安装已开始。"
        )
        if operation == "install_dinov3"
        else "联合模型组件删除已开始。"
    )
    status = {
        "operation": operation,
        "state": "starting",
        "message": message,
        "progress": 0,
        "started_at": _maintenance._utc_now(),
        "updated_at": _maintenance._utc_now(),
        "log_path": str(_maintenance.maintenance_log_path()),
        "status_path": str(_maintenance.maintenance_status_path()),
    }
    if operation == "install_dinov3":
        status["runtime_choice"] = validated_runtime
        status["acceleration"] = validated_acceleration
        status["repair_only"] = bool(repair_only)
    _maintenance._write_status(status, replace=True)
    command = python_module_command(
        python_exe,
        _maintenance.project_root(),
        "system.backend.dinov3_maintenance",
        "--operation",
        operation,
        "--backend-pid",
        str(os.getpid()),
        "--env-choice",
        (env_choice or "自动检测").strip(),
        "--package-source",
        source_key,
        "--runtime-choice",
        validated_runtime,
        "--acceleration",
        validated_acceleration,
    )
    if repair_only:
        command.append("--repair-only")
    process = subprocess.Popen(
        command,
        cwd=str(_maintenance.project_root()),
        env=python_environment(),
        creationflags=_maintenance._creation_flags(),
        close_fds=True,
    )
    status["maintenance_pid"] = process.pid
    _maintenance._write_status({"maintenance_pid": process.pid})
    return status


def start_dinov3_install(
    env_choice: str = "自动检测",
    package_source: str = "auto",
    runtime_choice: str = "auto",
    acceleration: str = "auto",
    repair_only: bool = False,
) -> dict[str, Any]:
    return _start(
        "install_dinov3",
        env_choice=env_choice,
        package_source=package_source,
        runtime_choice=runtime_choice,
        acceleration=acceleration,
        repair_only=repair_only,
    )


def start_dinov3_remove() -> dict[str, Any]:
    return _start("remove_dinov3")


def _progress(start: int, end: int):
    span = max(0, end - start)

    def callback(value: int, message: str) -> None:
        progress = start + round(span * max(0, min(100, int(value))) / 100)
        _maintenance._write_status(
            {"state": "running", "message": message, "progress": progress}
        )

    return callback


def _download_event(event: dict) -> None:
    log = _maintenance.maintenance_log_path()
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a', encoding='utf-8') as stream:
        stream.write(event_line(event) + '\n')
    fields = {f'download_{key}': event[key] for key in
              ('phase', 'file', 'attempt', 'http_status', 'server_detail', 'offset') if key in event}
    if fields:
        _maintenance._write_status(fields)


def _failure(exc: Exception, *, phase: str) -> dict:
    details = exception_details(exc)
    details.update(sanitize_tree(getattr(exc, 'details', {})))
    try:
        _download_event({**details, 'state': 'failed', 'phase': details.get('phase', phase)})
    except OSError:
        pass
    return details


def _run(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--operation",
        choices=["install_dinov3", "remove_dinov3"],
        required=True,
    )
    parser.add_argument("--backend-pid", type=int, required=True)
    parser.add_argument("--env-choice", default="自动检测")
    parser.add_argument("--package-source", default="auto")
    parser.add_argument("--runtime-choice", choices=list(RUNTIME_CHOICES), default="auto")
    parser.add_argument(
        "--acceleration",
        choices=list(ACCELERATION_CHOICES),
        default="auto",
    )
    parser.add_argument("--repair-only", action="store_true")
    args = parser.parse_args(argv)

    _maintenance._write_status(
        {
            "state": "running",
            "message": "正在准备联合模型组件环境维护...",
            "progress": 2,
        }
    )
    try:
        _maintenance._wait_for_process_exit(args.backend_pid)
        _maintenance._wait_for_port_release()
        if args.operation == "install_dinov3":
            _, validated_acceleration = _validate_install_choices(
                args.runtime_choice,
                args.acceleration,
            )
            resolved_runtime = _resolve_install_runtime(
                args.runtime_choice,
                validated_acceleration,
            )
            _maintenance._write_status(
                {
                    "runtime_choice": args.runtime_choice,
                    "resolved_runtime_choice": resolved_runtime,
                    "acceleration": validated_acceleration,
                    "repair_only": bool(args.repair_only),
                }
            )
            if args.repair_only:
                installed_status = _assert_repair_only_target(resolved_runtime)
            if resolved_runtime == "gpu":
                _ensure_gpu_pytorch_environment(
                    args.env_choice,
                    args.package_source,
                    progress_start=5,
                    progress_end=35,
                )
                _install_dino_python_dependencies(
                    args.package_source,
                    runtime=resolved_runtime,
                    progress_start=35,
                    progress_end=50,
                )
                _ensure_yolo_python_dependencies(
                    args.package_source,
                    progress_start=50,
                    progress_end=60,
                )
                component_progress = (60, 86)
            else:
                _install_dino_python_dependencies(
                    args.package_source,
                    runtime=resolved_runtime,
                    progress_start=35,
                    progress_end=55,
                )
                component_progress = (55, 92)
            if args.repair_only:
                final_message = (
                    "联合模型组件依赖已修复，模型未被下载或更新，"
                    "Python 后端已重启。"
                )
            else:
                selection_context = _capture_selected_classification_context()
                installed_status = install_dinov3_component(
                    runtime_choice=args.runtime_choice,
                    resolved_runtime_choice=resolved_runtime,
                    on_progress=_progress(*component_progress),
                    on_event=_download_event,
                )
                _migrate_selected_classification_model(
                    selection_context,
                    installed_status,
                )
                final_message = "联合模型组件安装完成，Python 后端已重启。"
            from . import tensorrt_setup
            built, setup_errors = tensorrt_setup.prepare(
                installed_status, validated_acceleration, resolved_runtime,
            )
            acceleration_result = _prepare_install_acceleration(
                validated_acceleration,
                resolved_runtime,
            )
            if "Larch" in built:
                acceleration_result.update(
                    tensorrt_reused=False, tensorrt_build_attempted=True,
                    message="已为当前显卡构建并验证 TensorRT FP16 引擎。",
                )
            encoder_backend, encoder_message = _encoder_status(
                resolved_runtime, validated_acceleration, installed_status,
            )
            if "DINOv3" in built:
                encoder_message = "已为当前显卡构建并验证 DINOv3 TensorRT FP16 引擎。"
            _maintenance._write_status(
                {
                    "tensorrt_built": built,
                    "tensorrt_setup_errors": setup_errors,
                    "resolved_encoder_backend": encoder_backend,
                    "encoder_message": encoder_message,
                    "resolved_acceleration": acceleration_result[
                        "resolved_acceleration"
                    ],
                    "acceleration_message": (
                        acceleration_result["message"]
                        or acceleration_result["reason"]
                    ),
                    "tensorrt_reused": acceleration_result["tensorrt_reused"],
                    "tensorrt_build_attempted": acceleration_result[
                        "tensorrt_build_attempted"
                    ],
                    "tensorrt_unavailable": acceleration_result[
                        "tensorrt_unavailable"
                    ],
                }
            )
            if acceleration_result.get("message") and (
                acceleration_result["tensorrt_reused"]
                or acceleration_result["tensorrt_unavailable"]
                or acceleration_result["resolved_acceleration"]
                == "tensorrt_fp16"
            ):
                final_message = (
                    f"{final_message} Larch 探测：{acceleration_result['message']}"
                )
            if encoder_message:
                final_message += " " + encoder_message
            if setup_errors:
                final_message += " " + " ".join(setup_errors) + " 未加速的模块可用 PyTorch，稍后可修复环境。"
        else:
            _maintenance._write_status(
                {"message": "正在删除联合模型组件资产...", "progress": 55}
            )
            remove_dinov3_component()
            final_message = "联合模型组件已删除；共享 PyTorch 环境已保留。"

        _maintenance._write_status(
            {
                "state": "restarting",
                "message": "正在重启 Python 后端...",
                "progress": 95,
                "return_code": 0,
            }
        )
        _maintenance._start_backend()
        _maintenance._write_status(
            {
                "state": "completed",
                "message": final_message,
                "progress": 100,
                "return_code": 0,
            }
        )
        return 0
    except Exception as exc:  # noqa: BLE001 - maintenance boundary
        details = _failure(exc, phase='maintenance')
        current = _maintenance.read_maintenance_status()
        _maintenance._write_status(
            {
                "state": "failed",
                "message": f"联合模型组件环境维护失败: {redact(exc)}",
                "progress": min(99, max(0, int(current.get('progress') or 0))),
                "return_code": 1,
                "error": redact(exc),
                "error_details": details,
                "download_cache_preserved": args.operation == 'install_dinov3',
            }
        )
        try:
            _maintenance._start_backend()
        except Exception as restart_exc:  # noqa: BLE001
            _failure(restart_exc, phase='backend_restart')
            _maintenance._write_status(
                {
                    "message": f"联合模型组件环境维护失败，且 Python 后端恢复失败: {redact(restart_exc)}",
                    "error": f"{redact(exc)}; restart failed: {redact(restart_exc)}",
                }
            )
        return 1


if __name__ == "__main__":
    raise SystemExit(_run())
