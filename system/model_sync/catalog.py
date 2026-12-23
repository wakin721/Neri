"""Discovery and compatibility resolution for user and synchronized models."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Literal, Sequence

from .layout import ModelLayout

from system.dinov3.component import verified_component_manifests


ModelKind = Literal["detect", "cls"]
ModelSource = Literal["bundled", "user", "sync"]
ModelBackend = Literal["yolo", "dinov3", "litert"]
_DETECT_EXTENSIONS = frozenset({".pt", ".tflite", ".litert"})
_CLS_EXTENSIONS = frozenset({".pt", ".onnx", ".engine"})
_MANIFEST_SUFFIX = ".neri.json"
_SOURCE_ORDER: dict[ModelSource, int] = {"bundled": 0, "user": 1, "sync": 2}
_LEGACY_BUNDLED_NAMES: dict[str, str] = {
    "Neri1.2preview（LiteRT FP32 CPU）": "Neri1.2preview·LiteRT",
}
_LEGACY_PREVIEW_NAMES = frozenset(
    {
        "neri1.2preview",
        "neri1.2preview·litert",
        "neri1.2preview（litert fp32 cpu）",
    }
)
_LEGACY_PREVIEW_FILENAMES = frozenset(
    {
        "neri1.2preview.neri.json",
        "neri1.2preview-litert.neri.json",
    }
)
_LEGACY_PREVIEW_SUFFIXES = tuple(
    "/model/" + directory + "/" + filename
    for directory in ("cls/bundled", "dinov3")
    for filename in _LEGACY_PREVIEW_FILENAMES
)


@dataclass(frozen=True)
class DiscoveredModel:
    name: str
    path: str
    size_bytes: int | None
    source: ModelSource
    kind: ModelKind
    backend: ModelBackend = "yolo"
    architecture: str | None = None
    feature_dim: int | None = None
    requires_detector: bool = False
    supports_video_fast: bool = True
    supports_video_all: bool = True
    checkpoint_path: str | None = None
    encoder_backend: str | None = None
    learning_family_id: str | None = None
    inference_recipe: str | None = None
    local_learning_mode: str | None = None


def _size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def _discovered_model_name(
    path: Path,
    source: ModelSource,
    kind: ModelKind,
    backend: ModelBackend,
) -> str:
    if source == "bundled" and kind == "detect" and backend == "litert":
        return f"{path.stem}·LiteRT"
    return path.name


def _read_manifest(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _manifest_checkpoint(path: Path, payload: dict | None) -> Path | None:
    if not payload or payload.get("backend") != "dinov3":
        return None
    name = payload.get("checkpoint")
    if not isinstance(name, str) or not name.strip():
        return None
    checkpoint = (path.parent / name).resolve()
    return checkpoint if checkpoint.is_file() else None


def _validated_manifest(path: Path) -> dict | None:
    try:
        from system.dinov3.runtime import read_manifest

        return read_manifest(path)
    except Exception:
        return None


def _manifest_model(
    path: Path, source: ModelSource, payload: dict | None, checkpoint: Path | None,
) -> DiscoveredModel | None:
    if payload is None or checkpoint is None:
        return None
    from system.dinov3.runtime import supports_tracked_video
    from system.dinov3.shared_learning import family_id

    dim = payload.get("feature_dim")
    dim = dim if isinstance(dim, int) else 768
    name = str(payload.get("display_name") or path.name)
    try:
        identifier = family_id(path, payload)
    except (OSError, ValueError):
        return None
    return DiscoveredModel(
        name,
        str(path.resolve()),
        _size(checkpoint),
        source,
        "cls",
        "dinov3",
        str(payload.get("architecture") or "") or None,
        dim,
        bool(payload.get("requires_detector", True)),
        True,
        supports_tracked_video(payload),
        str(checkpoint),
        str(payload.get("encoder_backend", "pytorch")),
        identifier,
        payload.get("inference_recipe"),
        payload.get("local_learning_mode"),
    )


def _scan(
    directory: Path,
    source: ModelSource,
    kind: ModelKind,
) -> list[DiscoveredModel]:
    extensions = _DETECT_EXTENSIONS if kind == "detect" else _CLS_EXTENSIONS
    if not directory.is_dir():
        return []
    items: list[DiscoveredModel] = []
    referenced: set[Path] = set()
    if kind == "cls":
        for manifest in sorted(
            directory.glob(f"*{_MANIFEST_SUFFIX}"),
            key=lambda path: path.name.casefold(),
        ):
            valid_payload = _validated_manifest(manifest)
            # Invalid manifests can still refer to assets that must be hidden.
            payload = valid_payload if valid_payload is not None else _read_manifest(manifest)
            checkpoint = _manifest_checkpoint(manifest, payload)
            if checkpoint is not None:
                # DINOv3 model checkpoints must remain hidden so they cannot
                # fall through as YOLO models.
                referenced.add(checkpoint)
            if payload and payload.get("backend") == "dinov3":
                weights_name = payload.get("encoder_weights")
                if isinstance(weights_name, str) and weights_name.strip():
                    weights_path = (manifest.parent / weights_name).resolve()
                    if weights_path.is_file():
                        referenced.add(weights_path)
            model = _manifest_model(manifest, source, valid_payload, checkpoint)
            if model is not None:
                items.append(model)
    for path in sorted(directory.iterdir(), key=lambda item: item.name.casefold()):
        if (
            path.is_file()
            and path.suffix.lower() in extensions
            and path.resolve() not in referenced
        ):
            backend: ModelBackend = (
                "litert"
                if kind == "detect"
                and path.suffix.lower() in {".tflite", ".litert"}
                else "yolo"
            )
            items.append(
                DiscoveredModel(
                    _discovered_model_name(path, source, kind, backend),
                    str(path.resolve()),
                    _size(path),
                    source,
                    kind,
                    backend,
                    None,
                    None,
                    False,
                    True,
                    backend != "litert",
                )
            )
    return sorted(items, key=lambda item: item.name.casefold())


def discover_models(layout: ModelLayout, kind: ModelKind) -> list[DiscoveredModel]:
    if kind == "detect":
        directories: tuple[tuple[Path, ModelSource], ...] = (
            (layout.detect_bundled, 'bundled'),
            (layout.detect_user, "user"),
            (layout.detect_sync, "sync"),
        )
    elif kind == "cls":
        directories = (
            (layout.cls_bundled, "bundled"),
            (layout.cls_user, "user"),
            (layout.cls_sync, "sync"),
        )
    else:
        raise ValueError(f"Unsupported model kind: {kind}")

    models: list[DiscoveredModel] = []
    for directory, source in directories:
        models.extend(_scan(directory, source, kind))

    if kind == "cls":
        manifests = verified_component_manifests(root=layout.dinov3_root)
        if manifests:
            known_paths = {model.path for model in models}
            known_models = {
                (model.name.casefold(), (model.encoder_backend or "").casefold())
                for model in models
            }
            for manifest, payload in manifests:
                checkpoint = _manifest_checkpoint(manifest, payload)
                model = _manifest_model(manifest, "sync", payload, checkpoint)
                if model is None:
                    continue
                identity = (
                    model.name.casefold(),
                    (model.encoder_backend or "").casefold(),
                )
                if model.path in known_paths or identity in known_models:
                    continue
                models.append(model)
                known_paths.add(model.path)
                known_models.add(identity)

    unique: dict[str, DiscoveredModel] = {}
    for model in models:
        unique.setdefault(model.path, model)
    return sorted(
        unique.values(),
        key=lambda item: (_SOURCE_ORDER[item.source], item.name.casefold()),
    )


def _saved_path_matches(saved: str, current: str) -> bool:
    if saved == current:
        return True
    return os.name == "nt" and os.path.normcase(
        os.path.normpath(saved)
    ) == os.path.normcase(os.path.normpath(current))


def resolve_saved_model_path(
    saved: object,
    models: Sequence[DiscoveredModel],
) -> str | None:
    if not isinstance(saved, str) or not saved.strip():
        return None
    value = saved.strip()
    for model in models:
        if _saved_path_matches(value, model.path) or (
            model.checkpoint_path
            and _saved_path_matches(value, model.checkpoint_path)
        ):
            return model.path
    # Older lite builds put the built-in detector in the cloud-owned folder.
    # Preserve that saved selection when upgrading to the isolated bundle.
    normalized = value.replace('\\', '/').casefold()
    for model in models:
        if model.source == 'bundled' and normalized.endswith(
                '/model/detect/sync/' + Path(model.path).name.casefold()):
            return model.path
    named = [
        model
        for model in models
        if model.name == value
        or Path(model.path).name == value
        or (
            model.source == "bundled"
            and _LEGACY_BUNDLED_NAMES.get(value) == model.name
        )
    ]
    if not named:
        return None
    return next(
        (model.path for model in named if model.source == "user"),
        named[0].path,
    )


def _legacy_preview_value(value: object) -> bool:
    if not isinstance(value, str):
        return False
    normalized = value.strip().replace("\\", "/").casefold()
    if not normalized:
        return False
    if normalized in _LEGACY_PREVIEW_NAMES:
        return True
    if normalized in _LEGACY_PREVIEW_FILENAMES:
        return True
    return any(normalized.endswith(suffix) for suffix in _LEGACY_PREVIEW_SUFFIXES)


def _is_legacy_preview_model(model: Any) -> bool:
    return (
        getattr(model, "source", None) == "bundled"
        and getattr(model, "backend", None) == "dinov3"
        and (
            _legacy_preview_value(getattr(model, "path", None))
            or _legacy_preview_value(getattr(model, "name", None))
        )
    )


def preferred_installed_dinov3_model(
    models: Sequence[Any],
    *,
    component_root: Path | None = None,
) -> Any | None:
    """Return the component entry point recorded by a healthy package."""
    if component_root is None:
        from .layout import get_model_layout

        component_root = get_model_layout().dinov3_root
    try:
        root = Path(component_root).resolve()
    except (OSError, RuntimeError):
        return None
    component_models: list[Any] = []
    for model in models:
        if (
            getattr(model, "source", None) != "sync"
            or getattr(model, "backend", None) != "dinov3"
        ):
            continue
        raw_path = getattr(model, "path", None)
        if not isinstance(raw_path, str) or not raw_path.strip():
            continue
        try:
            parent = Path(raw_path).resolve().parent
        except (OSError, RuntimeError):
            continue
        if _saved_path_matches(str(parent), str(root)):
            component_models.append(model)
    if not component_models:
        return None

    inventory = root / "package_inventory.json"
    if inventory.is_file():
        try:
            receipt = json.loads(inventory.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return None
        manifests = receipt.get("manifests") if isinstance(receipt, dict) else None
        if (
            not isinstance(manifests, list)
            or not manifests
            or not all(isinstance(name, str) and name.strip() for name in manifests)
        ):
            return None
        try:
            preferred_path = (root / manifests[0]).resolve()
        except (OSError, RuntimeError):
            return None
        if not _saved_path_matches(str(preferred_path.parent), str(root)):
            return None
        for model in component_models:
            if _saved_path_matches(str(getattr(model, "path", "")), str(preferred_path)):
                return model
        return None
    return component_models[0] if len(component_models) == 1 else None


def resolve_classification_model_selection(
    saved: object,
    models: Sequence[Any],
    *,
    component_root: Path | None = None,
) -> str | None:
    """Migrate only the legacy bundled preview default to an installed package."""
    resolved = resolve_saved_model_path(saved, models)
    if resolved is None:
        if not _legacy_preview_value(saved):
            return None
    else:
        resolved_model = next(
            (
                model
                for model in models
                if _saved_path_matches(resolved, str(getattr(model, "path", "")))
            ),
            None,
        )
        if resolved_model is None or not _is_legacy_preview_model(resolved_model):
            return resolved

    preferred = preferred_installed_dinov3_model(
        models,
        component_root=component_root,
    )
    return str(preferred.path) if preferred is not None else resolved
