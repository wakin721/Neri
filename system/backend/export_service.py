"""Validation export, result formatting and media post-processing."""
from __future__ import annotations

import csv
import logging
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from system.config import SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_VIDEO_EXTENSIONS
from system.metadata_extractor import ImageMetadataExtractor
from .job_manager import _candidate_detection_dbs_for_roots, _path_key, _resolve_supported_inputs
from .models import DetectionItem, ValidationExportRequest, ValidationExportResponse
from .preview_fast import load_media_indexes

logger = logging.getLogger(__name__)


DEFAULT_EXPORT_COLUMNS = [
    "文件名",
    "相对路径",
    "格式",
    "检测状态",
    "拍摄日期",
    "拍摄时间",
    "工作天数",
    "物种名称",
    "学名",
    "目名",
    "目拉丁名",
    "科名",
    "科拉丁名",
    "属名",
    "属拉丁名",
    "物种类型",
    "物种数量",
    "最低置信度",
    "独立探测首只",
    "备注",
]

def export_validation_data(request: ValidationExportRequest) -> ValidationExportResponse:
    input_path = Path(request.input_path).expanduser().resolve()
    if not input_path.exists():
        raise ValueError(f"输入路径不存在: {input_path}")
    if request.per_directory and (not input_path.is_dir() or request.output_path):
        raise ValueError("逐目录导出需要输入文件夹，且不能指定单个输出文件")

    files = list(_resolve_supported_inputs(input_path))
    if not files:
        raise ValueError(f"输入路径中没有支持的媒体文件: {input_path}")

    # Export always uses a fresh, full projection. A background preview (or a
    # late client list of empty photos) is never authoritative for deletion.
    from .false_positive_index import database_stamp
    camera_dirs = sorted({path.parent for path in files})

    def annotation_versions():
        return {db: database_stamp(db) for db in
                _candidate_detection_dbs_for_roots(camera_dirs, recursive=False)}

    export_versions = annotation_versions()

    def check_export_versions():
        if annotation_versions() != export_versions:
            raise RuntimeError("导出期间标注发生变化，请重新导出。")

    detection_index, export_validation_index = load_media_indexes(
        files, _candidate_detection_dbs_for_roots, include_validation=True,
    )
    rows_by_directory: dict[Path, list[dict[str, Any]]] = {}
    relative_root = input_path if input_path.is_dir() else input_path.parent
    from .dinov3_image_feedback import restore_frozen_image_labels
    from system.dinov3.detection_categories import normalize_detector_categories

    records: dict[Path, dict[str, Any]] = {}
    validated: set[Path] = set()
    metadata_by_path: dict[Path, dict[str, Any]] = {}
    for path in files:
        metadata_by_path[path] = _build_export_metadata(path)
        detection_data = detection_index.get(str(path))
        if detection_data:
            detection_data = restore_frozen_image_labels(detection_data, path)
            human_confirmed = export_validation_index.get(str(path)) is True
            detection_data = normalize_detector_categories(
                detection_data, human_confirmed=human_confirmed)
            records[path] = detection_data
        if export_validation_index.get(str(path)) is True:
            validated.add(path)

    from .false_positive import annotate_records
    annotated_records = annotate_records(records, validated, for_export=True)
    from .annotation_review import review_status_from_reviewed_data

    for path in files:
        metadata = metadata_by_path[path]
        detection_data = annotated_records.get(path, records.get(path))
        if detection_data:
            metadata.update({key: value for key, value in detection_data.items() if key != "fp_features"})
        metadata["review_status"] = (
            review_status_from_reviewed_data(detection_data)
            if detection_data
            else "pending"
        )
        metadata["文件名"] = path.name
        metadata["格式"] = path.suffix.lstrip(".").upper()
        metadata["相对路径"] = path.relative_to(relative_root).as_posix()
        metadata["检测状态"] = (
            "人工校验" if detection_data and detection_data.get("最低置信度") == "人工校验"
            else "已检测" if detection_data else "未检测"
        )
        metadata["_source_path"] = str(path)
        rows_by_directory.setdefault(path.parent, []).append(metadata)

    from system.data_processor import DataProcessor, summarize_auto_exclusions

    confidence_settings = dict(request.confidence_settings or {"global": 0.25})
    excluded_box_count = 0
    excluded_file_count = 0
    protected_empty_keys: set[str] = set()
    for path in files:
        detection_data = annotated_records.get(path)
        if not detection_data:
            continue
        file_excluded_count, auto_emptied = summarize_auto_exclusions(
            detection_data, confidence_settings,
        )
        # Never delete an automatic empty or a mixed photo on a stale empty-list request.
        if auto_emptied or file_excluded_count or detection_data.get("annotation_review"):
            protected_empty_keys.add(_path_key(path))
        if file_excluded_count:
            excluded_box_count += file_excluded_count
            excluded_file_count += 1

    processed_data: list[dict[str, Any]] = []
    processed_by_directory: dict[Path, list[dict[str, Any]]] = {}
    # Camera folders have independent event timelines and deployment dates.
    for directory, rows in rows_by_directory.items():
        # The date sort is stable: resolve same-second ties in CSV display order.
        rows.sort(key=_export_filename_sort_key)
        camera_rows = DataProcessor.process_independent_detection(
            rows, confidence_settings, min_frame_ratio=request.min_frame_ratio,
        )
        earliest_date = min(
            (row["拍摄日期对象"] for row in rows
             if isinstance(row.get("拍摄日期对象"), datetime)),
            key=datetime.date,
            default=None,
        )
        if earliest_date:
            camera_rows = DataProcessor.calculate_working_days(camera_rows, earliest_date)
        camera_rows.sort(key=_export_filename_sort_key)
        processed_data.extend(camera_rows)
        processed_by_directory[directory] = camera_rows

    processed_data.sort(key=_export_filename_sort_key)

    check_export_versions()
    columns = request.columns_to_export or DEFAULT_EXPORT_COLUMNS
    output_paths: list[Path] = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batches = (
        ((directory, rows) for directory, rows in sorted(
            processed_by_directory.items(), key=lambda entry: str(entry[0]).lower(),
        ))
        if request.per_directory else ((input_path, processed_data),)
    )
    for directory, rows in batches:
        output_path = _resolve_validation_export_path(directory, request, timestamp=timestamp)
        try:
            success = DataProcessor.export_to_excel(
                rows,
                str(output_path),
                confidence_settings,
                file_format=request.file_format,
                columns_to_export=columns,
                min_frame_ratio=request.min_frame_ratio,
            )
        except Exception as exc:
            completed = "、".join(str(path) for path in output_paths)
            raise RuntimeError(f"导出文件失败：{directory}。已生成：{completed or '无'}。原因：{exc}") from exc
        if not success:
            completed = "、".join(str(path) for path in output_paths)
            raise RuntimeError(f"导出文件失败：{directory}。已生成：{completed or '无'}")
        output_paths.append(output_path)

    favorite_output_dir: Path | None = None
    favorite_exported_count = 0
    deleted_empty_photo_count = 0
    empty_photo_delete_failed_count = 0
    try:
        if request.export_favorite_photos:
            species_by_path = _export_species_by_path(processed_data)
            for output_path in output_paths:
                directory_files = (
                    [path for path in files if path.parent == output_path.parent]
                    if request.per_directory else files
                )
                favorite_dir, count = _export_favorite_photos(
                    directory_files, request.favorite_photo_paths, output_path, species_by_path,
                )
                if favorite_output_dir is None:
                    favorite_output_dir = favorite_dir
                favorite_exported_count += count

        if request.delete_empty_photos:
            check_export_versions()
            species_now = _export_species_by_path(processed_data)
            for path in records:
                key = _path_key(path)
                if species_now.get(key) != "空":
                    protected_empty_keys.add(key)
            (
                deleted_empty_photo_count,
                empty_photo_delete_failed_count,
            ) = _delete_empty_photos(
                files,
                request.empty_photo_paths,
                protected_keys=protected_empty_keys,
            )
    except Exception as exc:
        completed = "、".join(str(path) for path in output_paths)
        raise RuntimeError(f"导出后处理失败。已生成：{completed}。原因：{exc}") from exc

    return ValidationExportResponse(
        output_path=str(output_paths[0]),
        output_paths=[str(path) for path in output_paths],
        file_format=request.file_format,
        exported_count=len(processed_data),
        favorite_output_dir=str(favorite_output_dir) if favorite_output_dir else None,
        favorite_exported_count=favorite_exported_count,
        deleted_empty_photo_count=deleted_empty_photo_count,
        empty_photo_delete_failed_count=empty_photo_delete_failed_count,
        excluded_box_count=excluded_box_count,
        excluded_file_count=excluded_file_count,
    )

_FILENAME_SORT_PART_PATTERN = re.compile(r"\d+|\D+")

def _export_filename_sort_key(row: dict[str, Any]) -> tuple[tuple[int, int | str, int | str], ...]:
    filename = str(row.get("文件名") or row.get("filename") or "")
    parts: list[tuple[int, int | str, int | str]] = []
    for part in _FILENAME_SORT_PART_PATTERN.findall(filename):
        if part.isdigit():
            parts.append((0, int(part), len(part)))
        else:
            parts.append((1, part.casefold(), part))
    return tuple(parts)

def _build_export_metadata(path: Path) -> dict[str, Any]:
    if path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS:
        dt_obj = datetime.fromtimestamp(path.stat().st_mtime)
        return {
            "文件名": path.name,
            "格式": path.suffix.replace(".", "").upper(),
            "拍摄日期": dt_obj.strftime("%Y-%m-%d"),
            "拍摄时间": dt_obj.strftime("%H:%M:%S"),
            "拍摄日期对象": dt_obj,
        }

    image = None
    try:
        metadata, image = ImageMetadataExtractor.extract_metadata(str(path), path.name)
        return metadata
    except Exception:
        return {
            "文件名": path.name,
            "格式": path.suffix.replace(".", "").upper(),
        }
    finally:
        if image is not None:
            try:
                image.close()
            except Exception:
                pass

def _export_favorite_photos(
    files: Iterable[Path],
    favorite_photo_paths: Iterable[str],
    output_path: Path,
    species_by_path: dict[str, str],
) -> tuple[Path | None, int]:
    favorite_keys: list[str] = []
    seen_keys: set[str] = set()
    for path in favorite_photo_paths:
        key = _path_key(path)
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        favorite_keys.append(key)
    if not favorite_keys:
        return None, 0

    available_media = {
        _path_key(path): path
        for path in files
        if path.suffix.lower()
        in SUPPORTED_IMAGE_EXTENSIONS + SUPPORTED_VIDEO_EXTENSIONS
    }
    selected_files = [
        available_media[key]
        for key in favorite_keys
        if key in available_media and available_media[key].is_file()
    ]
    if not selected_files:
        return None, 0

    target_dir = output_path.parent / f"{output_path.stem}_收藏媒体"
    target_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for source in selected_files:
        species_folder = target_dir / _species_export_folder_name(
            species_by_path.get(_path_key(source))
        )
        species_folder.mkdir(parents=True, exist_ok=True)
        destination = _unique_favorite_export_path(species_folder, source.name)
        shutil.copy2(source, destination)
        copied += 1

    return target_dir, copied

def _delete_empty_photos(
    files: Iterable[Path],
    empty_photo_paths: Iterable[str],
    *,
    protected_keys: set[str] | None = None,
) -> tuple[int, int]:
    requested_keys: list[str] = []
    seen_keys: set[str] = set()
    for path in empty_photo_paths:
        key = _path_key(path)
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        requested_keys.append(key)
    if not requested_keys:
        return 0, 0

    available_images = {
        _path_key(path): path
        for path in files
        if path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    }
    protected = protected_keys or set()
    selected_files = [
        available_images[key]
        for key in requested_keys
        if key in available_images and key not in protected
    ]

    deleted = 0
    failed = 0
    for source in selected_files:
        try:
            source.unlink()
            deleted += 1
        except OSError as exc:
            failed += 1
            logger.warning("删除空照片失败: %s: %s", source, exc)
    logger.info(
        "空照片删除完成: requested=%d matched=%d deleted=%d failed=%d",
        len(requested_keys),
        len(selected_files),
        deleted,
        failed,
    )
    return deleted, failed

def _export_species_by_path(rows: Iterable[dict[str, Any]]) -> dict[str, str]:
    species_by_path: dict[str, str] = {}
    for row in rows:
        key = _path_key(row.get("_source_path"))
        if not key:
            continue
        species = str(row.get("物种名称") or "").strip()
        if species:
            species_by_path[key] = species
    return species_by_path

def _species_export_folder_name(species: str | None) -> str:
    name = (species or "").strip() or "未知物种"
    name = re.sub(r"\s*[,，]\s*", "、", name)
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    name = re.sub(r"\s+", " ", name).strip(" .")
    if not name:
        name = "未知物种"
    return name[:80]

def _unique_favorite_export_path(target_dir: Path, filename: str) -> Path:
    source_name = Path(filename)
    stem = source_name.stem or "media"
    suffix = source_name.suffix
    candidate = target_dir / source_name.name
    if not candidate.exists():
        return candidate

    index = 2
    while True:
        candidate = target_dir / f"{stem}_{index}{suffix}"
        if not candidate.exists():
            return candidate
        index += 1

def _resolve_validation_export_path(
    input_path: Path, request: ValidationExportRequest, *, timestamp: str | None = None,
) -> Path:
    extension = ".xlsx" if request.file_format == "excel" else ".csv"
    if request.output_path:
        output_path = Path(request.output_path).expanduser()
        if not output_path.suffix:
            output_path = output_path.with_suffix(extension)
    else:
        target_dir = input_path if input_path.is_dir() else input_path.parent
        folder_name = target_dir.name or "neri"
        timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = target_dir / f"{folder_name}_validation_data_{timestamp}{extension}"

    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path

def _export_results(output_dir: str | None, results: list[DetectionItem]) -> Path | None:
    if not output_dir:
        return None
    target_dir = Path(output_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / "neri_results.csv"
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["filename", "path", "file_type", "date_taken", "width", "height", "species", "confidence", "error"],
            extrasaction="ignore",
        )
        writer.writeheader()
        for item in results:
            row = item.model_dump(include=set(writer.fieldnames))
            row["species"] = ",".join(item.species)
            writer.writerow(row)
    return output_path