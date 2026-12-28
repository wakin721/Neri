"""Backend model discovery and class lists for YOLO and DINO manifests."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from system.model_sync.layout import get_model_layout

from .models import ModelClassInfo, ModelInfo


def model_directory() -> Path:
    return get_model_layout().root / "detect"


def classification_model_directory() -> Path:
    return get_model_layout().root / "cls"


def _to_model_info(item) -> ModelInfo:
    return ModelInfo(
        name=item.name,
        path=item.path,
        size_bytes=item.size_bytes,
        source=item.source,
        kind=item.kind,
        backend=item.backend,
        architecture=item.architecture,
        feature_dim=item.feature_dim,
        requires_detector=item.requires_detector,
        supports_video_fast=item.supports_video_fast,
        supports_video_all=item.supports_video_all,
        checkpoint_path=item.checkpoint_path,
        encoder_backend=item.encoder_backend,
        learning_family_id=item.learning_family_id,
        inference_recipe=item.inference_recipe,
        local_learning_mode=item.local_learning_mode,
    )


def list_available_models() -> list[ModelInfo]:
    from system.model_sync.catalog import discover_models
    return [_to_model_info(item) for item in discover_models(get_model_layout(), "detect")]


def list_available_classification_models() -> list[ModelInfo]:
    from system.model_sync.catalog import discover_models
    return [_to_model_info(item) for item in discover_models(get_model_layout(), "cls")]


def _read_classification_manifest(path: Path) -> dict[str, object] | None:
    from .model_manifests import read_classification_manifest

    return read_classification_manifest(path, strict_read=True)


@lru_cache(maxsize=8)
def _cached_model_classes(resolved_model_path: str) -> tuple[ModelClassInfo, ...]:
    from .job_manager import _detector_model_names, _load_detector

    detector = _load_detector(resolved_model_path)
    names = _detector_model_names(detector)
    translation_dict = getattr(detector, "translation_dict", {}) or {}
    class_infos: list[ModelClassInfo] = []
    for class_id, raw_name in sorted(names.items()):
        translated_name = str(translation_dict.get(raw_name, raw_name))
        display_name = (
            translated_name
            if translated_name == raw_name
            else f"{translated_name} ({raw_name})"
        )
        class_infos.append(ModelClassInfo(
            id=class_id,
            name=raw_name,
            display_name=display_name,
        ))
    return tuple(class_infos)


def _load_dinov3_model_classes(
    manifest_path: Path,
    manifest: dict[str, object],
) -> list[ModelClassInfo]:
    from system.dinov3.runtime import load_manifest_checkpoint
    from system.dinov3.shared_learning import family_descriptor
    if family_descriptor(manifest_path,manifest) is not None:
        from .dinov3_learning import resolve_learning_snapshot
        manifest_path,manifest=resolve_learning_snapshot(manifest_path,manifest)

    from system.dinov3.dual_evidence import FROZEN_RECIPES, TGEF_RECIPE
    from system.dinov3.runtime import verified_frozen_summary

    recipe = manifest.get("inference_recipe")
    if recipe == TGEF_RECIPE:
        from . import tgef_adaptation
        tgef_adaptation.prepare_for_load(manifest_path, manifest)
    if recipe == TGEF_RECIPE and tgef_adaptation.snapshot_id(manifest):
        # A configured local gate may add species outside the frozen inventory.
        base = load_manifest_checkpoint(manifest_path, manifest)
        adapted, _ = tgef_adaptation.resolve(base, manifest)
        classes = adapted.classes
    elif recipe in FROZEN_RECIPES:
        classes = verified_frozen_summary(manifest_path, manifest).classes
    else:
        classes = load_manifest_checkpoint(manifest_path, manifest).classes
    return [
        ModelClassInfo(id=index, name=str(name), display_name=str(name))
        for index, name in enumerate(classes)
    ]


def list_model_classes(model_path: str | None) -> list[ModelClassInfo]:
    """Expose classes for versioned DINO manifests or YOLO model files."""
    from . import job_manager

    resolved_model_path = job_manager._resolve_model_path(model_path)
    if not resolved_model_path.exists() or not resolved_model_path.is_file():
        raise FileNotFoundError(f"模型文件不存在: {resolved_model_path}")

    manifest = _read_classification_manifest(resolved_model_path)
    if manifest is not None:
        return _load_dinov3_model_classes(resolved_model_path, manifest)

    if resolved_model_path.suffix.lower() in {".tflite", ".litert"}:
        from system.dino.litert_detector import read_model_classes

        translations = {"animal": "动物", "person": "人", "vehicle": "车辆"}
        return [
            ModelClassInfo(
                id=index,
                name=name,
                display_name=translations.get(name, name),
            )
            for index, name in sorted(
                read_model_classes(resolved_model_path).items()
            )
        ]

    missing = job_manager.missing_yolo_dependencies()
    if missing:
        raise RuntimeError(f"缺少 YOLO 处理依赖: {', '.join(missing)}")
    return list(_cached_model_classes(str(resolved_model_path)))
