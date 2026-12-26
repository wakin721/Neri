"""Validation annotations, species updates and persistence."""
from __future__ import annotations

import logging
import re
import sqlite3
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from system.utils import resource_path
from .job_manager import (
    _apply_detection_data, _build_fast_metadata_item, _candidate_detection_dbs_for_roots,
)
from .models import DetectionItem, ValidationBatchMarkRequest, ValidationMarkRequest
from .preview_fast import load_validation_index_for_filenames
from .preview_service import _load_detection_index
from .validation_fast import make_mark_validation_items

logger = logging.getLogger(__name__)


def _update_species_database(species_name_str: str, species_type_str: str) -> None:
    """如果前端传来了物种名称和物种类型，则自动更新至物种数据库以供后续使用。"""
    if not species_name_str or not species_type_str:
        return

    # 按中英文逗号分割并清理空格
    names = [n.strip() for n in species_name_str.replace("，", ",").split(",") if n.strip()]
    types = [t.strip() for t in species_type_str.replace("，", ",").split(",") if t.strip()]

    if not names or not types:
        return

    db_path = Path(resource_path("res/species_database.db"))
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(db_path)) as conn:
            cursor = conn.cursor()
            # 兼容：如果表不存在则自动创建，匹配 load_species_types 查询的 'species' 表
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS species (
                    中文名 TEXT PRIMARY KEY,
                    物种类型 TEXT
                )
            """)

            for i, name in enumerate(names):
                if name in ("空", "未知鸟"):
                    continue
                # 若类型的数量少于物种数量，则使用最后一个类型补齐
                t = types[i] if i < len(types) else types[-1]

                if t and t != "待补全" and t != "空":
                    row = cursor.execute("SELECT 中文名 FROM species WHERE 中文名 = ?", (name,)).fetchone()
                    if row:
                        cursor.execute("UPDATE species SET 物种类型 = ? WHERE 中文名 = ?", (t, name))
                    else:
                        cursor.execute("INSERT INTO species (中文名, 物种类型) VALUES (?, ?)", (name, t))
            conn.commit()
    except Exception as e:
        print(f"Failed to auto-update species_database.db: {e}")

def _learnable_observations_for_file(
    classification_model_path: str,
    file_path: Path,
):
    """Keep joint-model annotations local; reviewed learning has its own service."""
    return []

def _validation_flags_by_directory(paths: Iterable[Path]):
    """Read existing flags once for each camera with a legacy detection to repair."""
    from .preview_fast import load_validation_index_for_filenames

    filenames_by_dir: dict[Path, set[str]] = {}
    for path in paths:
        filenames_by_dir.setdefault(path.parent, set()).add(path.name)

    @lru_cache(maxsize=None)
    def flags(directory: Path) -> dict[str, bool]:
        return load_validation_index_for_filenames(
            _candidate_detection_dbs_for_roots([directory], recursive=False),
            filenames_by_dir[directory],
        )

    return flags

def _build_validation_update(
    request: ValidationMarkRequest | ValidationBatchMarkRequest,
    path: Path,
    existing_data: dict[str, Any],
    *,
    validation_flags=None,
    metadata_item: DetectionItem | None = None,
    review_history=None,
    label_all_plans: dict[Path, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], bool | None]:
    from system.dinov3.detection_categories import normalize_detector_categories
    repaired = normalize_detector_categories(existing_data)
    human_confirmed = False
    if repaired is not existing_data:
        if validation_flags is None:
            validation_flags = _validation_flags_by_directory([path])
        human_confirmed = validation_flags(path.parent).get(path.name) is True
    existing_data = dict(existing_data if human_confirmed else repaired)
    validated: bool | None = True
    detection_data = existing_data

    if request.action == "unverified":
        if detection_data.get("最低置信度") == "人工校验":
            for key in ["最低置信度", "物种名称", "物种类型", "物种数量", "备注", "检测时间"]:
                detection_data.pop(key, None)
        validated = None
    else:
        species_name = (request.species_name or "").strip()
        species_count = (request.species_count or "").strip()

        if request.action == "empty":
            species_name = "空"
            species_count = "空"
        elif request.action == "label_all_boxes":
            from .dinov3_image_feedback import prepare_label_all_boxes

            species_name, species_count, plan = prepare_label_all_boxes(
                detection_data, path, species_name,
            )
            if label_all_plans is not None:
                label_all_plans[path] = plan
        elif request.action == "correct":
            annotation = detection_data.get("image_annotation")
            manual = detection_data.get("最低置信度") == "人工校验" or (
                isinstance(annotation, dict) and annotation.get("source") == "human"
            )
            has_evidence = any(key in detection_data for key in (
                "tracks", "检测框", "分类候选项", "all_classes",
            ))
            if not manual and has_evidence:
                from system.data_processor import (
                    _resolve_confidence_settings, select_image_detections, select_track_detections,
                )

                thresholds = _resolve_confidence_settings(
                    getattr(request, "confidence_settings", None) or {"global": 0.25},
                )
                if "tracks" in detection_data:
                    counts, _ = select_track_detections(
                        detection_data, thresholds, getattr(request, "min_frame_ratio", 0.0),
                    )
                else:
                    counts, _ = select_image_detections(detection_data, thresholds)
                species_name = species_name or ",".join(counts) or "空"
                if not species_count:
                    names = [name.strip() for name in re.split("[,，、]", species_name) if name.strip()]
                    species_count = (
                        ",".join(str(counts.get(name, 1)) for name in names)
                        if species_name != "空" else "空"
                    )
            else:
                species_name = species_name or str(detection_data.get("物种名称") or "").strip()
                if not species_name and existing_data:
                    existing_item = metadata_item if metadata_item is not None else _build_fast_metadata_item(path)
                    if human_confirmed:
                        existing_item = existing_item.model_copy(update={"validated": True})
                    existing_item = _apply_detection_data(existing_item, existing_data, review_history=review_history)
                    species_name = ",".join(existing_item.species)
                species_count = species_count or str(detection_data.get("物种数量") or "").strip()
                if not species_count:
                    species_count = (
                        ",".join("1" for name in re.split("[,，、]", species_name) if name.strip())
                        if species_name and species_name != "空" else "空"
                    )

        old_species = tuple(name.strip() for name in re.split(
            "[,，、]", str(existing_data.get("物种名称") or ""),
        ) if name.strip())
        new_species = tuple(name.strip() for name in re.split("[,，、]", species_name) if name.strip())
        if request.species_type is None and species_name and (
            species_name == "空" or old_species != new_species
        ):
            detection_data.pop("物种类型", None)
        if species_name:
            detection_data["物种名称"] = species_name
        if species_count:
            detection_data["物种数量"] = species_count
        if request.species_type is not None:
            species_type = request.species_type.strip()
            if species_type:
                detection_data["物种类型"] = species_type
            else:
                detection_data.pop("物种类型", None)
        if request.remark is not None:
            detection_data["备注"] = request.remark
        detection_data["最低置信度"] = "人工校验"
        detection_data["检测时间"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    return detection_data, validated

def _persist_validation_update(
    path: Path,
    input_path: Path,
    detection_data: dict[str, Any],
    validated: bool | None,
) -> None:
    _persist_validation_updates([(path, detection_data, validated)], input_path)

def _persist_validation_updates(
    updates: Iterable[tuple[Path, dict[str, Any], bool | None]],
    input_path: Path,
) -> None:
    from system.detection_db import get_db_path, upsert_media_batch

    payloads_by_root: dict[Path, list[tuple[str, str, dict[str, Any]]]] = {}
    validation_upserts_by_root: dict[Path, list[tuple[str, bool]]] = {}
    validation_deletes_by_root: dict[Path, list[str]] = {}
    directories: dict[Path, Path | None] = {}

    for path, detection_data, validated in updates:
        root = path.parent
        if root not in directories:
            try:
                resolved = root.resolve()
            except OSError:
                resolved = root
            directories[root] = resolved if resolved.is_dir() else None
        directory = directories[root]
        if directory is None:
            continue
        payloads_by_root.setdefault(directory, []).append((path.stem, path.name, detection_data))
        if validated is None:
            validation_deletes_by_root.setdefault(directory, []).append(path.name)
        else:
            validation_upserts_by_root.setdefault(directory, []).append((path.name, validated))

    for root, payloads in payloads_by_root.items():
        upsert_media_batch(
            get_db_path(str(root)),
            payloads,
            validation_upserts_by_root.get(root, []),
            validation_deletes=validation_deletes_by_root.get(root, []),
        )

_helpers = sys.modules[__name__]
mark_validation_items = make_mark_validation_items(_helpers)

def mark_validation_item(request):
    """Keep single-file marks on the same staged-learning path as batch marks."""
    items = mark_validation_items(ValidationBatchMarkRequest(
        input_path=request.input_path, file_paths=[request.file_path], action=request.action,
        species_name=request.species_name, species_count=request.species_count,
        species_type=request.species_type, remark=request.remark,
        classification_model_path=request.classification_model_path,
        feedback_operation_id=request.feedback_operation_id,
        confidence_settings=getattr(request, "confidence_settings", None),
        min_frame_ratio=getattr(request, "min_frame_ratio", 0.0)))
    if not items:
        raise ValueError("没有可标记的文件")
    return items[0]
