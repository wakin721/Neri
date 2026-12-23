"""Lifecycle helpers for Neri's offline DINOv3 joint-model component."""
from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

from system.model_sync.layout import get_model_layout

from .encoder import FEATURE_DIM, sha256
from .runtime import read_manifest, resolve_manifest_asset, verified_frozen_summary
from .experiment import PREVIEW_DISPLAY_NAME, PRODUCTION_RECIPE, head_type
from .runtime_selection import (
    RUNTIME_CHOICES,
    expected_encoder_backend,
    resolve_runtime_choice,
    runtime_choice_from_encoder_backend,
    validate_resolved_runtime,
    validate_runtime_choice,
)

COMPONENT_VERSION = 1
DINO_COMPONENT_ARCHITECTURE = "DINOv3 ViT-B/16"
DINO_COMPONENT_DISPLAY_NAME = PREVIEW_DISPLAY_NAME
_MANIFEST_SUFFIX = ".neri.json"
_RUNTIME_META_FILE = ".dinov3_runtime.json"


@dataclass(frozen=True)
class DinoV3ComponentPaths:
    root: Path
    manifest: Path | None


def _component_root(root: Path | None = None) -> Path:
    if root is not None:
        return Path(root).resolve()
    return get_model_layout().dinov3_root.resolve()


def _component_paths(root: Path | None = None) -> DinoV3ComponentPaths:
    component_root = _component_root(root)
    manifests = sorted(
        component_root.glob(f"*{_MANIFEST_SUFFIX}"),
        key=lambda path: path.name.casefold(),
    )
    return DinoV3ComponentPaths(
        root=component_root,
        manifest=manifests[0] if len(manifests) == 1 else None,
    )


def _component_manifests(root: Path) -> list[tuple[Path, dict]]:
    candidates = sorted(
        root.glob(f"*{_MANIFEST_SUFFIX}"),
        key=lambda path: path.name.casefold(),
    )
    valid: list[tuple[Path, dict]] = []
    legacy = False
    for candidate in candidates:
        try:
            valid.append((candidate, read_manifest(candidate)))
        except (OSError, ValueError, json.JSONDecodeError):
            try:
                previous = json.loads(candidate.read_text(encoding="utf-8"))
                legacy |= (isinstance(previous, dict) and previous.get("backend") == "dinov3"
                           and previous.get("schema_version") == 1
                           and previous.get("head_type") is None
                           and previous.get("event_aggregation") == "mean_l2_normalized_crop_embeddings")
            except (OSError, ValueError):
                pass
            continue
    if not valid:
        if legacy:
            raise ValueError("检测到旧版 DINOv3 多原型组件，需迁移为当前联合模型格式；独立安装的用户模型不受影响。")
        raise ValueError("未找到有效的联合模型清单。")
    inventory = root / "package_inventory.json"
    if inventory.is_file():
        receipt = json.loads(inventory.read_text("utf8"))
        if isinstance(receipt, dict) and "manifests" in receipt:
            names = receipt["manifests"]
            by_name = {path.name: (path, payload) for path, payload in valid}
            if (
                not isinstance(names, list)
                or not all(isinstance(name, str) for name in names)
                or len(names) != len(candidates)
                or len(names) != len(by_name)
                or set(names) != set(by_name)
                or len({payload.get("encoder_backend", "pytorch") for _, payload in valid}) != 1
            ):
                raise ValueError("联合模型包清单缺失或运行时不一致。")
            return [by_name[name] for name in names]
    if len(valid) > 1:
        raise ValueError("DINOv3 组件中包含多个模型清单。")
    return valid


def _model_manifest_summary(checkpoint: Path) -> tuple[int, int]:
    with zipfile.ZipFile(checkpoint, mode="r") as archive:
        names = set(archive.namelist())
        if "manifest.json" not in names:
            raise ValueError("模型文件缺少 manifest.json。")
        payload = json.loads(archive.read("manifest.json").decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("模型 manifest 不是 JSON 对象。")
    if (
        payload.get("backend") != "dinov3"
        or payload.get("head_type") != head_type(payload.get("inference_recipe", PRODUCTION_RECIPE))
        or payload.get("schema_version") != 1
        or payload.get("is_calibrated") is not True
        or payload.get("dimension") != 768
    ):
        raise ValueError("模型文件契约不匹配。")
    classes = payload.get("classes")
    if not isinstance(classes, list) or not classes:
        raise ValueError("模型文件没有已知物种。")
    return len(classes), int(payload["dimension"])


def _validate_assets(manifest_path, payload, checked, *, deep=False):
    from .dual_evidence import FROZEN_RECIPES

    def verify(path, digest, message):
        if path not in checked:
            checked[path] = sha256(path)
        if checked[path] != digest:
            raise ValueError(message)

    checkpoint = resolve_manifest_asset(manifest_path, payload["checkpoint"])
    weights = resolve_manifest_asset(manifest_path, payload["encoder_weights"])
    frozen = payload.get("inference_recipe") in FROZEN_RECIPES
    verify(checkpoint, payload["checkpoint_sha256"], "模型文件 SHA-256 不匹配。")
    encoder_backend = payload.get("encoder_backend", "pytorch")
    if encoder_backend == "litert":
        if not weights.is_file() or weights.suffix.lower() not in {".tflite", ".litert"}:
            raise ValueError("LiteRT 编码器权重文件无效。")
        verify(weights, payload["encoder_litert_sha256"], "LiteRT 编码器权重 SHA-256 不匹配。")
    else:
        if not weights.is_file() or weights.suffix.lower() not in {".pth", ".pt"}:
            raise ValueError("编码器权重文件无效。")
        verify(weights, payload["encoder_sha256"], "编码器权重 SHA-256 不匹配。")
        code = resolve_manifest_asset(manifest_path, payload["encoder_code"])
        if not code.is_dir():
            raise ValueError("编码器源码目录不存在。")
        if not (code / "LICENSE.md").is_file():
            raise ValueError("编码器源码缺少 LICENSE.md。")
        if not (code / "dinov3" / "hub" / "backbones.py").is_file():
            raise ValueError("编码器源码不完整。")
    if "calibration" in payload:
        calibration = resolve_manifest_asset(manifest_path, payload["calibration"])
        verify(calibration, payload["calibration_sha256"], "校准集 SHA-256 不匹配。")
    for key, asset in payload.get("partzoom", {}).items():
        verify(
            resolve_manifest_asset(manifest_path, asset["path"]),
            asset["sha256"],
            f"Part-Zoom {key} SHA-256 不匹配。",
        )
    if frozen:
        summary = verified_frozen_summary(manifest_path, payload, deep=deep)
        return len(summary.classes), FEATURE_DIM
    return _model_manifest_summary(checkpoint)


@dataclass(frozen=True)
class _ComponentHealth:
    healthy: bool
    message: str
    payload: dict | None = None
    class_count: int | None = None
    feature_dim: int | None = None
    manifest_name: str | None = None
    manifests: tuple[tuple[Path, dict], ...] = ()


def _component_health(root: Path, *, deep=False) -> _ComponentHealth:
    if not root.is_dir() or not any(root.iterdir()):
        return _ComponentHealth(False, "联合模型组件未安装。")
    try:
        manifests = _component_manifests(root)
        checked = {}
        summaries = [_validate_assets(path, item, checked, deep=deep) for path, item in manifests]
        manifest, payload = manifests[0]
        class_count, feature_dim = summaries[0]
    except Exception as exc:  # noqa: BLE001 - status boundary
        return _ComponentHealth(False, str(exc))
    message = f"{payload.get('display_name') or DINO_COMPONENT_DISPLAY_NAME} 已安装。"
    return _ComponentHealth(True, message, payload, class_count, feature_dim, manifest.name, tuple(manifests))


def _read_runtime_metadata(root: Path, resolved_runtime: str | None) -> str | None:
    if resolved_runtime is None:
        return None
    meta_path = root / _RUNTIME_META_FILE
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(meta, dict):
        return None
    if meta.get("resolved_runtime_choice") != resolved_runtime:
        return None
    choice = meta.get("runtime_choice")
    return choice if isinstance(choice, str) and choice in RUNTIME_CHOICES else None


def _write_runtime_metadata(root: Path, runtime_choice: str, resolved_runtime: str) -> None:
    meta_path = root / _RUNTIME_META_FILE
    meta_path.write_text(
        json.dumps(
            {
                "runtime_choice": runtime_choice,
                "resolved_runtime_choice": resolved_runtime,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def dinov3_component_status(*, root: Path | None = None, deep: bool = False) -> dict:
    """Poll verified metadata, or validate all model values for maintenance."""
    component_root = _component_root(root)
    installed = component_root.is_dir() and any(component_root.iterdir())
    health = _component_health(component_root, deep=deep)
    payload = health.payload
    encoder_backend = (
        str(payload.get("encoder_backend", "pytorch")) if payload else None
    )
    resolved_runtime = runtime_choice_from_encoder_backend(encoder_backend)
    recorded_choice = _read_runtime_metadata(component_root, resolved_runtime)
    result = {
        "installed": installed,
        "healthy": health.healthy,
        "architecture": DINO_COMPONENT_ARCHITECTURE,
        "component_version": COMPONENT_VERSION,
        "display_name": (
            str(payload.get("display_name") or DINO_COMPONENT_DISPLAY_NAME)
            if payload
            else DINO_COMPONENT_DISPLAY_NAME
        ),
        "class_count": health.class_count,
        "feature_dim": health.feature_dim,
        "manifest": health.manifest_name,
        "message": health.message,
        "encoder_backend": encoder_backend,
        "runtime_choice": recorded_choice,
        "resolved_runtime_choice": resolved_runtime,
    }
    return result


def verified_component_manifests(*, root: Path | None = None) -> tuple[tuple[Path, dict], ...]:
    """Return exactly the validated inventory snapshot, or no models on failure."""
    return _component_health(_component_root(root)).manifests


def installed_dinov3_manifests(*, root: Path | None = None) -> list[Path]:
    component_root = _component_root(root)
    result: list[Path] = []
    for candidate in sorted(
        component_root.glob(f"*{_MANIFEST_SUFFIX}"),
        key=lambda path: path.name.casefold(),
    ):
        try:
            read_manifest(candidate)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        result.append(candidate)
    return result


def remove_dinov3_component(*, root: Path | None = None) -> dict:
    component_root = _component_root(root)
    if component_root.exists():
        shutil.rmtree(component_root)
    return dinov3_component_status(root=component_root)


def _emit_event(on_event, **event) -> None:
    """Forward a lifecycle event without letting diagnostics fail an install."""
    if on_event is not None:
        try:
            on_event(event)
        except Exception:
            pass


def _cleanup_backup(backup: Path, *, on_event=None) -> bool:
    """Delete a backup tree or defer cleanup without force-removing locked files."""
    try:
        shutil.rmtree(backup)
        return True
    except OSError as exc:
        _emit_event(
            on_event,
            phase="cleanup",
            state="deferred",
            action="deferred_cleanup",
            message=f"deferred cleanup: {backup.name}",
            path=str(backup),
            exception_type=type(exc).__name__,
            reason=str(exc),
        )
        return False


def _prepare_backup_path(component_root: Path, *, on_event=None) -> Path:
    """Return a free backup sibling path without overwriting locked backups."""
    default_backup = component_root.with_name(component_root.name + ".old")
    if not default_backup.exists() and not default_backup.is_symlink():
        return default_backup
    if _cleanup_backup(default_backup, on_event=on_event):
        return default_backup
    index = 1
    while True:
        candidate = component_root.with_name(f"{component_root.name}.old.{index}")
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
        index += 1


def install_dinov3_component(
    *,
    root: Path | None = None,
    distribution_client=None,
    seed_dir: Path | None = None,
    runtime_choice: str | None = None,
    resolved_runtime_choice: str | None = None,
    on_progress=None,
    on_event=None,
) -> dict:
    validated_choice = (
        validate_runtime_choice(runtime_choice) if runtime_choice is not None else None
    )
    resolved_runtime = (
        validate_resolved_runtime(resolved_runtime_choice)
        if resolved_runtime_choice is not None
        else None
    )
    component_root = _component_root(root)
    component_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=".dinov3-stage-", dir=component_root.parent)
    )
    try:
        if seed_dir is not None:
            source = Path(seed_dir)
            for child in source.iterdir():
                target = staging / child.name
                if child.is_dir():
                    shutil.copytree(child, target)
                else:
                    shutil.copy2(child, target)
        else:
            if distribution_client is None and validated_choice is None:
                validated_choice = "auto"
            if validated_choice is not None and resolved_runtime is None:
                resolved_runtime = resolve_runtime_choice(validated_choice)
            if distribution_client is None:
                from .distribution import DinoV3DistributionClient

                distribution_client = DinoV3DistributionClient(
                    cache_dir=component_root.parent / '.dinov3-download-cache',
                    on_event=on_event,
                    runtime=resolved_runtime,
                    current=True,
                    installed_dir=component_root,
                )
            if resolved_runtime is None:
                distribution_client.download_tree("", staging, on_progress=on_progress)
            else:
                distribution_client.download_tree(
                    "",
                    staging,
                    on_progress=on_progress,
                    runtime=resolved_runtime,
                )

        health = _component_health(staging, deep=True)
        if not health.healthy:
            raise RuntimeError(health.message)
        actual_backend = str(health.payload.get("encoder_backend", "pytorch"))
        if seed_dir is None and resolved_runtime is not None:
            expected_backend = expected_encoder_backend(resolved_runtime)
            if actual_backend != expected_backend:
                raise RuntimeError(
                    f"下载的 DINOv3 组件 ({actual_backend}) 与目标运行时 ({resolved_runtime}) 不匹配。"
                )
        if validated_choice is not None:
            actual_resolved = runtime_choice_from_encoder_backend(actual_backend)
            if actual_resolved is not None:
                _write_runtime_metadata(staging, validated_choice, actual_resolved)

        backup: Path | None = None
        if component_root.exists():
            backup = _prepare_backup_path(component_root, on_event=on_event)
            component_root.replace(backup)
        try:
            staging.replace(component_root)
        except Exception:
            if backup is not None and backup.exists() and not component_root.exists():
                backup.replace(component_root)
            raise
        if backup is not None and backup.exists():
            _cleanup_backup(backup, on_event=on_event)
        return dinov3_component_status(root=component_root)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
