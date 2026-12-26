"""Processing services used by the FastAPI application.

The service intentionally reuses the existing Neri domain modules instead of
forking the detection logic.  Lightweight metadata indexing is available by
default; YOLO inference can be enabled per job when the runtime has the model
and ML dependencies installed.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import logging
import os
import re
import shutil
import sqlite3
import stat
import threading
import time
import uuid
from bisect import bisect_left
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from threading import Event, Lock, get_ident
from typing import Any, Iterable

from system.config import SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_VIDEO_EXTENSIONS, XPU_ENABLED
from system.dinov3.observation_support import (
    is_dinov3_box_mapping, make_dinov3_observation_id, make_local_box_id,
)
from system.dinov3.display import model_display_name
from system.metadata_extractor import ImageMetadataExtractor
from system.media_identity import file_identity
from system.utils import resource_path
from system.settings_manager import read_settings_json
from .manual_annotations import ManualAnnotationConflict, guard_detection_writes
from .preview_fast import load_media_indexes, load_source_media_state
from .inference_batching import InferenceBatcher, prefetched_path_batches
from .acceleration import backend_summary, resolve_request
from system.dinov3.tensorrt_video import ENGINE_MAX_BATCH, backend_metadata, configure_detector
from system.host_memory import HostMemoryPressure, is_host_memory_error

from .models import (
    CreateJobRequest,
    DetectionItem,
    JobState,
    JobSummary,
)
from .model_services import list_available_models

from .preview_fast import load_detection_index_for_filenames, load_validation_index_for_filenames
from .model_manifests import dino_manifest_payload as _dino_manifest_payload

logger = logging.getLogger(__name__)


class MediaStorageError(RuntimeError):
    """Storage access failed; do not mark an unread or unsaved batch complete."""

    def __init__(self, path: str | Path, operation: str, cause: Exception):
        super().__init__(
            f"{operation}失败：{path}。存储设备或文件夹暂不可访问，请检查磁盘连接、读写权限及可用空间。"
            f"恢复访问后可继续任务。原始错误：{cause}"
        )

class _LazyVideoItems:
    """Read metadata when a decoded video first reaches inference, not all upfront."""

    def __init__(self, paths, build):
        self.paths = paths
        self.build = build
        self.cache = {}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if index not in self.cache:
            self.cache[index] = self.build(self.paths[index])
        return self.cache[index]

def _checked_media_file(path: Path) -> bool:
    # Unlike is_file on newer Python versions, do not suppress device errors.
    try:
        return stat.S_ISREG(path.stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as exc:
        raise MediaStorageError(path, "读取媒体文件", exc) from exc

_BATCH_LOG_RETENTION = 5

_BATCH_LOGGER_NAMES = (
    __name__, "system.image_processor", "system.dino.image_processor",
    "system.backend.inference_batching",
    "system.backend.job_state_store",
    "system.dinov3",
    "system.adaptive_batch",
)

class _BatchLogSession:
    def __init__(
        self,
        path: Path,
        handler: logging.FileHandler,
        logger_levels: list[tuple[logging.Logger, int]],
    ) -> None:
        self.path = path
        self._handler = handler
        self._logger_levels = logger_levels
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for target_logger, previous_level in self._logger_levels:
            try:
                target_logger.removeHandler(self._handler)
                target_logger.setLevel(previous_level)
            except Exception:
                pass
        try:
            self._handler.flush()
        except Exception:
            pass
        try:
            self._handler.close()
        except Exception:
            pass

def batch_log_directory() -> Path:
    return Path(__file__).resolve().parents[2] / "logs" / "batch"

def _start_batch_log_session(
    job_id: str,
    *,
    log_dir: Path | None = None,
    retention: int = _BATCH_LOG_RETENTION,
) -> _BatchLogSession | None:
    target_dir = log_dir or batch_log_directory()
    handler: logging.FileHandler | None = None
    logger_levels: list[tuple[logging.Logger, int]] = []
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_job_id = re.sub(r"[^A-Za-z0-9_-]+", "_", job_id)[:32] or "unknown"
        log_path = target_dir / f"batch_{timestamp}_{safe_job_id}.log"
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setLevel(logging.INFO)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s.%(msecs)03d %(levelname)s "
                "[%(threadName)s] %(name)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )

        for logger_name in _BATCH_LOGGER_NAMES:
            target_logger = logging.getLogger(logger_name)
            logger_levels.append((target_logger, target_logger.level))
            target_logger.setLevel(logging.INFO)
            target_logger.addHandler(handler)

        session = _BatchLogSession(log_path, handler, logger_levels)
        _prune_batch_logs(
            target_dir,
            protected_path=log_path,
            retention=max(1, int(retention)),
        )
        return session
    except Exception as exc:  # noqa: BLE001 - logging must never block a job
        if handler is not None:
            for target_logger, previous_level in logger_levels:
                try:
                    target_logger.removeHandler(handler)
                    target_logger.setLevel(previous_level)
                except Exception:
                    pass
            try:
                handler.close()
            except Exception:
                pass
        logger.warning("Failed to start batch log: %s", exc)
        return None

def _prune_batch_logs(
    log_dir: Path,
    *,
    protected_path: Path,
    retention: int,
) -> None:
    candidates: list[tuple[int, Path]] = []
    for path in log_dir.glob("batch_*.log"):
        if path == protected_path:
            continue
        try:
            candidates.append((path.stat().st_mtime_ns, path))
        except OSError:
            continue
    candidates.sort(key=lambda item: (item[0], item[1].name), reverse=True)
    previous_log_limit = max(0, retention - 1)
    for _, old_log in candidates[previous_log_limit:]:
        try:
            old_log.unlink()
        except OSError as exc:
            logger.warning("Failed to remove old batch log %s: %s", old_log, exc)

class JobNotFoundError(KeyError):
    """Raised when a requested job id is not present in memory."""

def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp suitable for API responses."""

    return datetime.now(timezone.utc).isoformat()

def _clear_torch_runtime_cache() -> None:
    try:
        gc.collect()
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        xpu = getattr(torch, "xpu", None) if XPU_ENABLED else None
        if xpu is not None and xpu.is_available() and hasattr(xpu, "empty_cache"):
            xpu.empty_cache()
    except Exception:
        pass

def job_state_path() -> Path:
    """Return the persistent job progress file."""

    return Path("temp/job_state.json").resolve()

def _video_burst_settings() -> dict[str, Any]:
    """Snapshot UI grouping options without initializing or writing user settings."""
    defaults = dict(burst_size=3, gap_seconds=30, detect_burst=True)
    try:
        data = read_settings_json(job_state_path().parent / "settings.json")
    except (OSError, json.JSONDecodeError, UnicodeError):
        return defaults
    if not isinstance(data, dict):
        return defaults
    for stored, key, maximum in (("auto_group_burst_size", "burst_size", 20),
                                  ("auto_group_gap_seconds", "gap_seconds", 3600)):
        value = data.get(stored)
        if isinstance(value, int) and not isinstance(value, bool):
            defaults[key] = max(1, min(maximum, value))
    flag = data.get("auto_group_detect_burst")
    if isinstance(flag, bool):
        defaults["detect_burst"] = flag
    return defaults

@lru_cache(maxsize=4)
def _load_species_types_cached(
    resolved_path: str, size: int, mtime_ns: int
) -> tuple[tuple[str, str], ...]:
    del size, mtime_ns
    entries: list[tuple[str, str]] = []
    with closing(sqlite3.connect(resolved_path)) as conn:
        rows = conn.execute("SELECT 中文名, 物种类型 FROM species").fetchall()
    for name, species_type in rows:
        clean_name = str(name or "").strip()
        clean_type = str(species_type or "").strip()
        if clean_name and clean_type:
            entries.append((clean_name, clean_type))
    return tuple(entries)

def load_species_types() -> dict[str, str]:
    """Load species type labels from res/species_database.db with file-stamp caching."""

    db_path = Path(resource_path("res/species_database.db"))
    try:
        resolved = db_path.resolve()
        file_stat = resolved.stat()
        return dict(
            _load_species_types_cached(
                os.path.normcase(str(resolved)),
                file_stat.st_size,
                file_stat.st_mtime_ns,
            )
        )
    except Exception:
        return {}

load_species_types.cache_clear = _load_species_types_cached.cache_clear

def detect_gpu_available() -> bool:
    """Best-effort hardware acceleration check used by the settings UI."""

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        xpu = getattr(torch, "xpu", None) if XPU_ENABLED else None
        xpu_available = bool(xpu is not None and xpu.is_available())
        return cuda_available or xpu_available
    except Exception:
        return False

def _effective_processing_request(
    request: CreateJobRequest,
) -> CreateJobRequest:
    if not request.options.enable_detection:
        return request
    request = resolve_request(request, list_available_models)
    if (
        request.options.batch_size in (0, 1)
        and not request.options.use_fp16
    ):
        return request
    if detect_gpu_available():
        return request
    options = request.options.model_copy(
        update={
            "batch_size": 0 if request.options.batch_size == 0 else 1,
            "use_fp16": False,
        }
    )
    return request.model_copy(update={"options": options})

def missing_yolo_dependencies() -> list[str]:
    """Return Python modules required before YOLO inference can run."""

    required_modules = {
        "torch": "torch",
        "torchvision": "torchvision",
        "ultralytics": "ultralytics",
    }
    return [
        package_name
        for module_name, package_name in required_modules.items()
        if importlib.util.find_spec(module_name) is None
    ]

def _request_input_label(request: CreateJobRequest) -> str:
    if request.input_paths:
        if len(request.input_paths) == 1:
            return request.input_paths[0]
        return f"已选择 {len(request.input_paths)} 个输入路径"
    return request.input_dir or ""

def _resolve_job_inputs(
    request: CreateJobRequest,
    *,
    cancelled=None,
) -> tuple[Path, list[Path]]:
    raw_inputs = request.input_paths or (
        [request.input_dir] if request.input_dir else []
    )
    sources: list[Path] = []
    for raw_input in raw_inputs:
        if not raw_input:
            continue
        source = Path(raw_input).expanduser().resolve()
        if not source.exists():
            raise ValueError(f"输入路径不存在: {source}")
        sources.append(source)

    files: list[Path] = []
    seen: set[str] = set()
    skip_videos = request.options.video_mode == "skip"
    for source in sources:
        _raise_if_cancelled(cancelled)
        for path in _resolve_supported_inputs(source, cancelled=cancelled):
            if (
                skip_videos
                and path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
            ):
                continue
            key = _path_key(path)
            if key in seen:
                continue
            seen.add(key)
            files.append(path)

    if not files:
        if skip_videos:
            raise ValueError(
                "输入路径中没有支持的图片（视频处理模式已设置为跳过视频）"
            )
        raise ValueError(
            f"输入路径中没有支持的媒体文件: {_request_input_label(request)}"
        )

    input_path = sources[0] if len(sources) == 1 else _common_input_root(files)
    return input_path, files

def _common_input_root(files: list[Path]) -> Path:
    if not files:
        return Path.cwd()
    roots = [path.parent for path in files]
    if len(roots) == 1:
        return roots[0]
    try:
        common_path = Path(os.path.commonpath([str(root) for root in roots]))
    except ValueError:
        return roots[0]
    return (
        common_path
        if common_path in roots and common_path.exists() and common_path.is_dir()
        else roots[0]
    )

def _resolve_supported_inputs(
    input_path: Path,
    *,
    cancelled=None,
) -> Iterable[Path]:
    supported = SUPPORTED_IMAGE_EXTENSIONS + SUPPORTED_VIDEO_EXTENSIONS
    if input_path.is_file():
        if input_path.suffix.lower() in supported:
            yield input_path
        return

    if input_path.is_dir():
        yield from _iter_supported_files(input_path, cancelled=cancelled)

def _chunked(items: list[Any], size: int) -> Iterable[list[Any]]:
    size = max(1, size)
    for index in range(0, len(items), size):
        yield items[index : index + size]

def _tracked_video_worker_count(item_count: int) -> int:
    if item_count <= 1 or not detect_gpu_available():
        return 1
    cpu_count = os.cpu_count() or 1
    # Each tracking worker owns a separate model and tracker. Keep this more
    # conservative than CPU-only decoding to avoid multiplying GPU memory use.
    return max(1, min(item_count, 2, cpu_count // 4))

def _fast_video_sample_worker_count(item_count: int) -> int:
    cpu_count = os.cpu_count() or 1
    # Reserve CPU capacity for frame preprocessing. The pipeline also caps each
    # codec's threads and applies backpressure when inference or storage is slow.
    return max(1, min(item_count, 8, cpu_count // 2))

def _unique_detection_items(items: Iterable[DetectionItem]) -> list[DetectionItem]:
    unique_items: list[DetectionItem] = []
    seen: set[str] = set()
    for item in items:
        key = _path_key(item.path)
        if not key or key in seen:
            continue
        seen.add(key)
        unique_items.append(item.model_copy(deep=True))
    return unique_items

def _path_key(path: str | Path) -> str:
    text = str(path or "").strip()
    if not text:
        return ""
    try:
        return str(Path(text).expanduser().resolve()).casefold()
    except Exception:
        return text.replace("\\", "/").casefold()

def _iter_supported_files(
    input_dir: Path,
    *,
    cancelled=None,
) -> Iterable[Path]:
    supported = set(SUPPORTED_IMAGE_EXTENSIONS + SUPPORTED_VIDEO_EXTENSIONS)
    image_files: list[Path] = []
    video_files: list[Path] = []
    if _is_generated_favorite_export_path(input_dir):
        return

    def scan_error(exc: OSError) -> None:
        raise MediaStorageError(exc.filename or input_dir, "扫描输入文件夹", exc) from exc

    for root, directory_names, file_names in os.walk(input_dir, onerror=scan_error):
        _raise_if_cancelled(cancelled)
        root_path = Path(root)
        directory_names[:] = sorted(
            name
            for name in directory_names
            if not _is_generated_favorite_export_path(root_path / name)
        )
        for file_name in sorted(file_names):
            _raise_if_cancelled(cancelled)
            path = root_path / file_name
            suffix = path.suffix.lower()
            if suffix not in supported:
                continue
            if suffix in SUPPORTED_IMAGE_EXTENSIONS:
                image_files.append(path)
            else:
                video_files.append(path)
    yield from image_files
    yield from video_files

def _is_generated_favorite_export_path(path: Path) -> bool:
    return any(
        part.endswith(("_收藏照片", "_收藏媒体"))
        for part in path.parts
    )

def _file_size_and_modified_at(path: Path) -> tuple[int | None, str | None]:
    try:
        info = path.stat()
    except OSError:
        return None, None
    try:
        modified_at = datetime.fromtimestamp(info.st_mtime).isoformat()
    except OSError:
        modified_at = None
    return info.st_size, modified_at

def _build_fast_metadata_item(path: Path) -> DetectionItem:
    size_bytes, modified_at = _file_size_and_modified_at(path)
    return DetectionItem(
        filename=path.name,
        path=str(path),
        file_type=path.suffix.lower().lstrip("."),
        modified_at=modified_at,
        size_bytes=size_bytes,
        review_status="pending",
    )

def _build_metadata_item(path: Path) -> DetectionItem:
    size_bytes, modified_at = _file_size_and_modified_at(path)

    if path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS:
        from .media_time import video_capture_time

        capture_time = video_capture_time(path)
        return DetectionItem(
            filename=path.name,
            path=str(path),
            file_type=path.suffix.lower().lstrip("."),
            modified_at=modified_at,
            size_bytes=size_bytes,
            date_taken=capture_time.get("date_taken"),
            detection_data={"capture_time": capture_time},
            review_status="pending",
        )

    try:
        metadata, image = ImageMetadataExtractor.extract_metadata(str(path), path.name)
        width = metadata.get("宽度")
        height = metadata.get("高度")
        captured_at = metadata.get("拍摄日期对象")
        event_stamp = None
        if image is not None:
            try:
                width = width or image.width
                height = height or image.height
                if isinstance(captured_at, datetime):
                    # Pillow keeps getexif() in memory. The display parser also
                    # accepts sub-IFD dates and day-first dates. Reuse only a
                    # clock the existing training reader would have chosen.
                    root_exif = image.getexif()
                    raw = str(root_exif.get(36867) or root_exif.get(306) or "").strip()
                    if raw in (captured_at.strftime("%Y:%m:%d %H:%M:%S"),
                               captured_at.strftime("%Y-%m-%d %H:%M:%S")):
                        stat = os.fstat(image.fp.fileno())
                        event_stamp = file_identity(stat)
            except (AttributeError, OSError, ValueError):
                # Unsupported reader or closed file handle: rely on EXIF at enqueue.
                pass
            finally:
                image.close()
        if isinstance(captured_at, datetime):
            date_taken = captured_at.isoformat()
        else:
            date_taken = metadata.get("拍摄日期")
            capture_time = metadata.get("拍摄时间")
            if date_taken and capture_time:
                date_taken = f"{date_taken}T{capture_time}"
        item = DetectionItem(
            filename=path.name,
            path=str(path),
            file_type=path.suffix.lower().lstrip("."),
            date_taken=str(date_taken) if date_taken else None,
            modified_at=modified_at,
            width=int(width) if width else None,
            height=int(height) if height else None,
            size_bytes=size_bytes,
            review_status="pending",
        )
        item._event_source_stamp = event_stamp
        return item
    except Exception as exc:  # noqa: BLE001 - per-file errors should not fail the whole job
        return DetectionItem(
            filename=path.name,
            path=str(path),
            file_type=path.suffix.lower().lstrip("."),
            modified_at=modified_at,
            size_bytes=size_bytes,
            error=str(exc),
            review_status="pending",
        )

def _trusted_image_capture_time(path: Path, item: DetectionItem) -> dict[str, Any] | None:
    stamp = getattr(item, "_event_source_stamp", None)
    if stamp is None:
        return None
    raw_date = item.date_taken
    if not isinstance(raw_date, str):
        return None
    text = raw_date.strip()
    if not text or ("T" not in text and " " not in text):
        return None
    from .media_time import _result_from_datetime, parse_embedded_capture_time

    captured = parse_embedded_capture_time(text)
    if captured is None:
        return None
    try:
        info = path.stat()
        if not stamp[-1] or stamp != file_identity(info):
            # The file changed between metadata extraction and inference.
            # Never bind a previous photo's capture time to its replacement.
            return None
    except (OSError, ValueError, OverflowError):
        return None
    metadata = _result_from_datetime(captured, "image:exif")
    if metadata.get("timestamp_reliable") is not True:
        return None
    metadata["source_stamp"] = list(stamp[:2])
    metadata["source_identity"] = list(stamp)
    return metadata

def _validate_dino_job_options(
    model_path: str | None,
    classification_model_path: str | None,
    video_mode: str,
) -> None:
    if (
        model_path
        and Path(model_path).suffix.lower() in {".tflite", ".litert"}
        and video_mode == "all"
    ):
        raise ValueError(
            "LiteRT 探测暂不支持完整视频追踪，请使用快速识别或跳过视频。"
        )
    payload = _dino_manifest_payload(classification_model_path)
    if payload is None:
        return
    if not model_path:
        raise ValueError(f"{model_display_name(payload)} 分类模型必须同时选择探测模型。")
    from system.dinov3.runtime import supports_tracked_video
    if video_mode == "all" and not supports_tracked_video(payload):
        raise ValueError(
            f"{model_display_name(payload)} 暂不支持完整视频追踪，请使用快速识别或跳过视频。"
        )

def _load_detector(model_path: str | None, classification_model_path: str | None = None,
                   model_acceleration: str = "auto"):
    from system.dino.image_processor import ImageProcessor

    resolved_model_path = _resolve_model_path(model_path) if model_path else None
    resolved_classification_path = _resolve_classification_model_path(classification_model_path)
    if classification_model_path and resolved_classification_path is None:
        raise FileNotFoundError(f"分类模型文件不存在: {classification_model_path}")
    if resolved_model_path is None and resolved_classification_path is None:
        raise ValueError("探测模型和分类模型至少需要选择一个。")

    suffix = resolved_model_path.suffix.lower() if resolved_model_path is not None else ""
    payload = _dino_manifest_payload(resolved_classification_path)
    if suffix in {".tflite", ".litert"} and payload is None:
        if resolved_classification_path is not None:
            raise ValueError(
                "LiteRT 探测暂不支持搭配分类模型；请取消分类模型或安装 PyTorch。"
            )
        from system.dino.litert_image_processor import LiteRtImageProcessor

        try:
            return LiteRtImageProcessor(str(resolved_model_path))
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "LiteRT 运行库未安装；请安装 requirements-privacy.txt 中的 "
                "ai-edge-litert，或安装 PyTorch 后使用 .pt 模型。"
            ) from exc
    if (
        resolved_model_path is not None
        and importlib.util.find_spec("torch") is None
        and resolved_classification_path is None
    ):
        raise RuntimeError(
            "当前环境未安装 PyTorch。请选择 .tflite LiteRT 探测模型，"
            "或在环境维护中安装 PyTorch。"
        )
    if (
        resolved_classification_path is not None
        and importlib.util.find_spec("torch") is None
        and (payload is None or payload.get("encoder_backend", "pytorch") != "litert")
    ):
        raise RuntimeError("分类模型需要 PyTorch；请安装 PyTorch 或取消分类模型。")

    if payload is not None and resolved_model_path is None:
        raise ValueError(f"{model_display_name(payload)} 分类模型必须同时选择探测模型。")
    if (payload is not None and payload.get("encoder_backend", "pytorch") != "litert"
            and importlib.util.find_spec("torch") is None):
        raise RuntimeError(f"{model_display_name(payload)} 分类需要 PyTorch；请先安装 PyTorch 或取消分类模型。")

    detector = ImageProcessor(
        str(resolved_model_path) if resolved_model_path is not None else None
    )
    if resolved_classification_path is not None:
        if payload is not None:
            from system.dinov3.runtime import load_dinov3_model

            runtime = load_dinov3_model(resolved_classification_path, model_acceleration=model_acceleration)
            detector.load_dino_classifier(runtime.classifier)
            detector.dino_registry = None
            detector.dino_feedback = None
            detector.dino_runtime = runtime
        else:
            detector.load_cls_model(str(resolved_classification_path))
    if (
        detector.model is None
        and getattr(detector, "cls_model", None) is None
        and getattr(detector, "dino_classifier", None) is None
    ):
        raise RuntimeError("未能加载所选的探测模型或分类模型。")
    return detector

def _detector_model_names(detector) -> dict[int, str]:
    model = getattr(detector, "model", None)
    if model is None:
        model = getattr(detector, "cls_model", None)
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        normalized: dict[int, str] = {}
        for raw_class_id, raw_name in names.items():
            try:
                class_id = int(raw_class_id)
            except (TypeError, ValueError):
                continue
            normalized[class_id] = str(raw_name)
        return normalized
    if isinstance(names, (list, tuple)):
        return {index: str(name) for index, name in enumerate(names)}
    return {}

def _selected_species_class_ids(detector, selected_species_names: list[str]) -> list[int] | None:
    selected_names = {
        _normalize_species_key(name)
        for name in selected_species_names
        if _normalize_species_key(name)
    }
    if not selected_names:
        return None

    translation_dict = getattr(detector, "translation_dict", {}) or {}
    matched_class_ids: list[int] = []
    for class_id, raw_name in _detector_model_names(detector).items():
        translated_name = str(translation_dict.get(raw_name, raw_name))
        display_name = (
            translated_name
            if translated_name == raw_name
            else f"{translated_name} ({raw_name})"
        )
        aliases = {
            _normalize_species_key(str(class_id)),
            _normalize_species_key(raw_name),
            _normalize_species_key(translated_name),
            _normalize_species_key(display_name),
        }
        if aliases & selected_names:
            matched_class_ids.append(class_id)

    return sorted(set(matched_class_ids)) if matched_class_ids else None

def _selected_inference_class_ids(
    detector,
    selected_species_names: list[str],
) -> list[int] | None:
    if (
        getattr(detector, "model", None) is not None
        and getattr(detector, "cls_model", None) is not None
    ):
        # With both models enabled the species selection refers to the
        # classifier that provides the final name. Keep all detector classes
        # so potentially relevant crops are not discarded before classifying.
        return None
    return _selected_species_class_ids(detector, selected_species_names)

def _normalize_species_key(value: str) -> str:
    return value.strip().casefold()

def _resolve_model_path(model_path: str | None) -> Path:
    from .model_services import model_directory

    default_model_dir = model_directory()
    if model_path:
        raw_candidate = Path(model_path).expanduser()
        if raw_candidate.is_absolute():
            candidate = raw_candidate
        else:
            named_model = default_model_dir / raw_candidate
            candidate = named_model if named_model.exists() else Path(resource_path(str(raw_candidate)))
    else:
        candidate = default_model_dir

    if candidate.is_dir():
        preferred_model = candidate / "11s_1225.pt"
        if preferred_model.exists():
            return preferred_model
        models = sorted(candidate.glob("*.pt"))
        if models:
            return models[0]
        lite_models = sorted(candidate.glob("*.tflite")) + sorted(
            candidate.glob("*.litert")
        )
        if lite_models:
            return lite_models[0]
        raise FileNotFoundError(f"模型文件夹中未找到 .pt/.tflite 模型: {candidate}")

    return candidate

def _resolve_classification_model_path(model_path: str | None) -> Path | None:
    if not model_path:
        return None
    raw_candidate = Path(model_path).expanduser()
    if raw_candidate.is_absolute():
        candidate = raw_candidate
    else:
        from .model_services import classification_model_directory

        default_model_dir = classification_model_directory()
        named_model = default_model_dir / raw_candidate
        candidate = named_model if named_model.exists() else Path(resource_path(str(raw_candidate)))
    return candidate if candidate.exists() and candidate.is_file() else None

def _detection_db_search_roots(input_path: Path, output_dir: str | None) -> list[Path]:
    roots: list[Path] = []
    roots.append(input_path if input_path.is_dir() else input_path.parent)
    if output_dir:
        roots.append(Path(output_dir).expanduser())

    return _unique_existing_dirs(roots)

def _preview_detection_db_roots(
    input_path: Path,
    output_dir: str | None,
    files: list[Path],
) -> list[Path]:
    roots: list[Path] = [
        *_detection_db_search_roots(input_path, output_dir),
        *(path.parent for path in files),
    ]
    return _unique_existing_dirs(roots)

def _unique_existing_dirs(roots: Iterable[Path]) -> list[Path]:
    unique_roots: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        try:
            resolved = root.resolve()
        except OSError:
            resolved = root
        if resolved in seen or not resolved.exists() or not resolved.is_dir():
            continue
        seen.add(resolved)
        unique_roots.append(resolved)
    return unique_roots

def _candidate_detection_dbs(
    path: Path,
    search_roots: list[Path],
    *,
    recursive: bool = True,
) -> list[Path]:
    return _candidate_detection_dbs_for_roots(
        [path.parent, *search_roots],
        recursive=recursive,
    )

def _candidate_detection_dbs_for_roots(
    roots: list[Path],
    *,
    recursive: bool = True,
    strict: bool = False,
) -> list[Path]:
    candidates: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        try:
            resolved_root = root.resolve()
        except OSError:
            if strict:
                raise
            resolved_root = root
        if not strict and not resolved_root.is_dir():
            continue

        try:
            from system.detection_db import get_db_path

            preferred = Path(get_db_path(str(resolved_root)))
            # glob suppresses directory errors. Preflight and protection must
            # distinguish an unreadable directory from one without a database.
            with os.scandir(resolved_root) as entries:
                local = [Path(entry.path) for entry in entries if entry.name.lower().endswith(".db")
                         and entry.is_file()]
            db_paths = sorted(local, key=lambda item: (item != preferred, item.name.casefold()))
            if recursive:
                db_paths.extend(
                    sorted(resolved_root.rglob("*.db"), key=lambda item: str(item).lower())
                )
        except Exception:
            if strict:
                raise
            db_paths = (
                sorted(resolved_root.rglob("*.db"), key=lambda item: str(item).lower())
                if recursive
                else sorted(resolved_root.glob("*.db"), key=lambda item: item.name.lower())
            )

        for db_path in db_paths:
            if strict and db_path.is_symlink():
                raise OSError(f"无法安全检查链接的标注数据库：{db_path}")
            try:
                resolved_db = db_path.resolve(strict=strict)
            except OSError:
                if strict:
                    raise
                resolved_db = db_path
            if resolved_db in seen or (not strict and not resolved_db.is_file()):
                continue
            seen.add(resolved_db)
            candidates.append(resolved_db)

    return candidates

def _load_detection_data_for_path(
    path: Path,
    search_roots: list[Path],
    *,
    recursive: bool = True,
) -> dict[str, Any]:
    """Read a source-local legacy DB; retain arguments for existing callers."""
    databases = _candidate_detection_dbs_for_roots([path.parent], recursive=False)
    detection, _ = load_source_media_state(path, databases, include_validation=False)
    return detection

def _apply_validation_state(
    item: DetectionItem,
    filename: str,
    validation_index: dict[str, bool],
) -> DetectionItem:
    updates: dict[str, Any] = {}
    if filename in validation_index:
        updates["validated"] = validation_index[filename]
    if item.review_status is None:
        updates["review_status"] = "pending"
    if not updates:
        return item
    return item.model_copy(update=updates)

def _value_from_keys(data: dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return None

def _coerce_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def _coerce_int(value: Any) -> int | None:
    number = _coerce_float(value)
    if number is None:
        return None
    return int(round(number))

def _extract_species_list(data: dict[str, Any], boxes: list[dict[str, Any]] | None = None) -> list[str]:
    raw_species = _value_from_keys(data, ("物种名称", "species", "species_names"))
    species: list[str] = []
    if isinstance(raw_species, str):
        pieces = raw_species.replace("、", ",").replace("，", ",").split(",")
        species.extend(piece.strip() for piece in pieces)
    elif isinstance(raw_species, list):
        species.extend(str(item).strip() for item in raw_species)

    if boxes:
        species.extend(str(box.get("species", "")).strip() for box in boxes)

    ignored = {"", "空", "none", "None", "unknown", "Unknown"}
    unique_species: list[str] = []
    for item in species:
        if item in ignored or item in unique_species:
            continue
        unique_species.append(item)
    return unique_species

def _coerce_bbox(value: Any) -> list[float]:
    if isinstance(value, dict):
        value = [
            _value_from_keys(value, ("x1", "left", "xmin")),
            _value_from_keys(value, ("y1", "top", "ymin")),
            _value_from_keys(value, ("x2", "right", "xmax")),
            _value_from_keys(value, ("y2", "bottom", "ymax")),
        ]
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return []
    bbox: list[float] = []
    for item in value[:4]:
        number = _coerce_float(item)
        if number is None:
            return []
        bbox.append(number)
    return bbox

def _normalize_detection_boxes(
    data: dict[str, Any],
    *,
    file_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    raw_boxes = _value_from_keys(data, ("检测框", "detect_results", "objects"))
    if not isinstance(raw_boxes, list):
        raw_tracks = data.get("tracks")
        raw_boxes = _boxes_from_tracks(raw_tracks)
    if not isinstance(raw_boxes, list):
        return []

    boxes: list[dict[str, Any]] = []
    for box_index, raw_box in enumerate(raw_boxes):
        if not isinstance(raw_box, dict):
            continue
        bbox = _coerce_bbox(_value_from_keys(raw_box, ("边界框", "bbox", "box", "xyxy")))
        if not bbox:
            continue
        species = _value_from_keys(raw_box, ("物种", "species", "class_name", "name"))
        confidence = _coerce_float(_value_from_keys(raw_box, ("置信度", "confidence", "conf", "score")))
        candidates = _value_from_keys(raw_box, ("候选项", "candidates"))
        frame_index = _coerce_int(_value_from_keys(raw_box, ("frame_index", "frameIndex", "frame", "帧索引", "帧序号")))
        timestamp = _coerce_float(_value_from_keys(raw_box, ("timestamp", "time", "时间", "秒")))
        track_id = _value_from_keys(raw_box, ("track_id", "trackId", "id", "目标ID"))
        box_data = {
            "species": str(species or "Unknown"),
            "confidence": confidence,
            "bbox": bbox,
            "candidates": candidates if isinstance(candidates, list) else [],
        }
        candidate_metadata = None
        if isinstance(candidates, list):
            for candidate in candidates:
                if isinstance(candidate, dict) and candidate.get("observation_id"):
                    candidate_metadata = candidate
                    break
        metadata_source = candidate_metadata or raw_box
        observation_id = _value_from_keys(metadata_source, ("observation_id",))
        registry_id = _coerce_int(_value_from_keys(metadata_source, ("registry_id",)))
        predicted_species = _value_from_keys(metadata_source, ("predicted_species",))
        if predicted_species is None:
            predicted_species = _value_from_keys(metadata_source, ("best_known_species",))
        if predicted_species is None:
            predicted_species = _value_from_keys(raw_box, ("best_known_species",))
        if (
            observation_id is None
            and file_path is not None
            and is_dinov3_box_mapping(raw_box, data)
        ):
            observation_id = make_dinov3_observation_id(file_path, box_index, bbox)
        if observation_id is not None:
            box_data["observation_id"] = str(observation_id)
        elif file_path is not None and raw_boxes is data.get("检测框"):
            # Use the original database index, before any filtering. Do not
            # invent learning observations for YOLO boxes or derived tracks.
            box_data["edit_id"] = make_local_box_id(file_path, box_index, bbox)
        if registry_id is not None:
            box_data["registry_id"] = registry_id
        if predicted_species is not None:
            box_data["predicted_species"] = str(predicted_species)
        feedback_status = _value_from_keys(raw_box, ("feedback_status",))
        if feedback_status is not None:
            box_data["feedback_status"] = str(feedback_status)
        if frame_index is not None:
            box_data["frame_index"] = frame_index
        if timestamp is not None:
            box_data["timestamp"] = timestamp
        if track_id is not None:
            box_data["track_id"] = str(track_id)
        sequence_pending = raw_box.get("sequence_pending")
        if isinstance(sequence_pending, bool):
            box_data["sequence_pending"] = sequence_pending
        sequence_status = raw_box.get("sequence_status")
        if sequence_status is not None:
            box_data["sequence_status"] = str(sequence_status)
        rejection_cluster = raw_box.get("rejection_cluster")
        if isinstance(rejection_cluster, dict):
            box_data["rejection_cluster"] = dict(rejection_cluster)
        false_positive = raw_box.get("false_positive")
        if isinstance(false_positive, dict):
            box_data["false_positive"] = dict(false_positive)
        false_positive_protected = raw_box.get("false_positive_protected")
        if isinstance(false_positive_protected, bool):
            box_data["false_positive_protected"] = false_positive_protected
        label_source = raw_box.get("label_source")
        if label_source is not None:
            box_data["label_source"] = str(label_source)
        accepted = raw_box.get("accepted")
        if isinstance(accepted, bool):
            box_data["accepted"] = accepted
        source = raw_box.get("source")
        if source is not None:
            box_data["source"] = str(source)
        boxes.append(box_data)
    return boxes

def _boxes_from_tracks(raw_tracks: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_tracks, dict):
        return []

    boxes: list[dict[str, Any]] = []
    for track_id, points in raw_tracks.items():
        if not isinstance(points, list):
            continue
        species_votes: dict[str, int] = {}
        for point in points:
            if not isinstance(point, dict):
                continue
            species = str(_value_from_keys(point, ("species", "物种", "name", "class_name")) or "").strip()
            if species:
                species_votes[species] = species_votes.get(species, 0) + 1
        voted_species = max(species_votes.items(), key=lambda item: item[1])[0] if species_votes else "Unknown"

        for point in points:
            if not isinstance(point, dict):
                continue
            bbox = _coerce_bbox(point.get("bbox"))
            if not bbox:
                continue
            species = str(_value_from_keys(point, ("species", "物种", "name", "class_name")) or voted_species)
            frame_index = _coerce_int(_value_from_keys(point, ("frame_index", "frameIndex", "frame", "帧索引", "帧序号")))
            timestamp = _coerce_float(_value_from_keys(point, ("timestamp", "time", "时间", "秒")))
            box_data = {
                "species": voted_species if species == "Unknown" else species,
                "confidence": _coerce_float(_value_from_keys(point, ("confidence", "置信度", "conf", "score"))),
                "bbox": bbox,
                "candidates": [],
                "track_id": str(track_id),
            }
            if frame_index is not None:
                box_data["frame_index"] = frame_index
            if timestamp is not None:
                box_data["timestamp"] = timestamp
            boxes.append(box_data)
    return boxes

def _apply_detection_data(
    item: DetectionItem, detection_data: dict[str, Any], *, review_history=None,
) -> DetectionItem:
    from .annotation_review import review_status_from_reviewed_data, with_annotation_review
    from .dinov3_image_feedback import restore_frozen_image_labels
    from system.dinov3.detection_categories import normalize_detector_categories
    detection_data = restore_frozen_image_labels(detection_data, Path(item.path))
    detection_data = normalize_detector_categories(detection_data, human_confirmed=item.validated is True)
    detection_data = with_annotation_review(
        Path(item.path), detection_data, item.validated is True, history=review_history,
    )
    status = review_status_from_reviewed_data(detection_data)
    if "fp_features" in detection_data:
        detection_data = {k: v for k, v in detection_data.items() if k != "fp_features"}
    boxes = _normalize_detection_boxes(detection_data, file_path=item.path)
    species = _extract_species_list(detection_data, boxes)
    confidence = _coerce_float(_value_from_keys(detection_data, ("最低置信度", "confidence", "max_confidence")))
    if confidence is None and boxes:
        box_confidences = [box["confidence"] for box in boxes if box.get("confidence") is not None]
        confidence = min(box_confidences) if box_confidences else None
    return item.model_copy(
        update={
            "species": species,
            "confidence": confidence,
            "detection_boxes": boxes,
            "detection_data": detection_data,
            "review_status": status,
            **({"error": detection_data["error"]} if "error" in detection_data else {}),
        }
    )

def _serialize_detector_output(detector, detection: dict[str, Any]) -> dict[str, Any]:
    is_dinov3_detection = getattr(detector, "dinov3_classifier", None) is not None
    confidence_raw = _value_from_keys(detection, ("最低置信度", "confidence", "max_confidence"))
    raw_species = _value_from_keys(detection, ("物种名称", "species", "species_names"))
    species = raw_species if isinstance(raw_species, str) else ",".join(_extract_species_list({"species": raw_species}))
    boxes: list[dict[str, Any]] = []
    all_confidences: list[float] = []
    all_classes: list[float] = []
    names_map: dict[Any, str] = {}

    results = detection.get("detect_results") or []
    detection_output_seen = bool(results)
    detection_shape_valid = True
    detection_box_count = 0
    detection_box_indices: list[int] = []
    for result in results:
        result_boxes = getattr(result, "boxes", None)
        if result_boxes is None:
            detection_shape_valid = False
            continue
        box_count = len(result_boxes)
        box_start = detection_box_count
        detection_box_count += box_count
        detection_box_indices.extend(range(box_start, detection_box_count))

        names = getattr(result, "names", {}) or {}
        candidates_data = getattr(result, "candidates_data", {}) or {}
        selected_candidates_data = (
            getattr(result, "selected_candidates_data", {}) or {}
        )
        classification_filtered_boxes = (
            getattr(result, "classification_filtered_boxes", set()) or set()
        )
        translation_dict = getattr(detector, "translation_dict", {}) or {}
        names_map = {
            class_id: translation_dict.get(english_name, english_name)
            for class_id, english_name in names.items()
        }
        try:
            all_confidences = result_boxes.conf.tolist()
            all_classes = result_boxes.cls.tolist()
        except Exception:
            pass

        for index, box in enumerate(result_boxes):
            if index in classification_filtered_boxes:
                continue
            try:
                cls_id = int(box.cls.item())
                raw_name = names.get(cls_id, str(cls_id))
                translated_name = translation_dict.get(raw_name, raw_name)
                box_confidence = float(box.conf.item())
                bbox = [float(value) for value in box.xyxy.tolist()[0]]
            except Exception:
                continue

            candidates = candidates_data.get(index, [])
            if candidates:
                best_candidate = selected_candidates_data.get(
                    index,
                    candidates[0],
                )
                translated_name = str(best_candidate.get("name", translated_name))
                box_confidence = _coerce_float(best_candidate.get("conf")) or box_confidence

            box_data = {
                "物种": translated_name,
                "置信度": box_confidence,
                "边界框": bbox,
                "候选项": candidates if isinstance(candidates, list) else [],
            }
            if is_dinov3_detection:
                box_data.update(
                    {
                        "sequence_pending": True,
                        "sequence_status": "pending",
                    }
                )
            boxes.append(box_data)

    detection_data = {
        **backend_metadata(detector),
        "物种名称": species,
        "物种数量": detection.get("物种数量", ""),
        "最低置信度": confidence_raw,
        "检测时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "检测框": boxes,
        "分类候选项": detection.get("分类候选项", []),
        "confidence_priority": detection.get("confidence_priority"),
        "confidence_weights": detection.get("confidence_weights"),
        "all_confidences": all_confidences,
        "all_classes": all_classes,
        "names_map": names_map,
    }
    if is_dinov3_detection:
        detection_completed = detection_output_seen and detection_shape_valid
        detection_error = detection.get("error")
        if not detection_completed and not detection_error:
            detection_error = "图片未返回有效检测结果，请检查文件是否为空、损坏或无法解码。"
        detection_data.update(
            {
                "detection_completed": detection_completed,
                "error": detection_error,
                "detection_box_count": detection_box_count,
                "detection_box_indices": detection_box_indices,
                "sequence_completed": False,
                "sequence_pending": True,
                "sequence_status": "pending",
            }
        )
    return detection_data

def _save_detection_data_for_path(
    path: Path, detection_data: dict[str, Any], input_path: Path, request: CreateJobRequest | None = None,
) -> None:
    _save_job_batch([(path, detection_data)], input_path, request)


def _save_job_batch(detections, input_path: Path, request: CreateJobRequest | None) -> None:
    if request is not None and getattr(request.options, "skip_manual_annotations", False):
        _save_detection_data_batch(detections, input_path, protect_manual=True)
    else:
        _save_detection_data_batch(detections, input_path)


def _save_detection_data_batch(
    detections: Iterable[tuple[Path, dict[str, Any]]], input_path: Path, *, protect_manual: bool = False,
) -> None:
    """Keep old-format DBs beside media, without mirroring filename keys upward."""
    payloads_by_root: dict[Path, list[tuple[str, str, dict[str, Any]]]] = {}
    validations_by_root: dict[Path, list[tuple[str, bool]]] = {}
    resolved_roots: dict[Path, Path] = {}
    for path, detection_data in detections:
        if not _checked_media_file(path):
            logger.info("Not saving detection data for deleted file: %s", path)
            continue
        root = path.parent
        if root not in resolved_roots:
            try:
                resolved_roots[root] = root.resolve()
            except OSError:
                resolved_roots[root] = root
        resolved = resolved_roots[root]
        payloads_by_root.setdefault(resolved, []).append(
            (path.stem, path.name, detection_data)
        )
        validations_by_root.setdefault(resolved, []).append((path.name, False))

    if not payloads_by_root:
        return

    try:
        from system.detection_db import (
            get_db_path,
            upsert_media_batch,
        )
    except Exception as exc:
        logger.warning("Detection DB bulk helpers unavailable: %s", exc)
        return

    for root, payloads in payloads_by_root.items():
        try:
            db_path = get_db_path(str(root))
            validations = validations_by_root.get(root, [])
            if protect_manual:
                upsert_media_batch(db_path, payloads, validations, before_write=guard_detection_writes)
            else:
                upsert_media_batch(db_path, payloads, validations)
        except (OSError, sqlite3.Error) as exc:
            raise MediaStorageError(root, "保存检测结果", exc) from exc

def _detect_image_batch(
    detector,
    paths: list[Path],
    items: list[DetectionItem],
    request: CreateJobRequest,
    input_path: Path,
    preloaded_data: Any = None,
    inference_batcher: InferenceBatcher | None = None,
    defer_sequence: bool = False,
) -> list[DetectionItem]:
    surviving_pairs = [
        (path, item)
        for path, item in zip(paths, items)
        if _checked_media_file(path)
    ]
    if not surviving_pairs:
        return []
    if len(surviving_pairs) != len(paths):
        paths = [path for path, _ in surviving_pairs]
        items = [item for _, item in surviving_pairs]
        preloaded_data = None
    try:
        selected_class_ids = _selected_inference_class_ids(
            detector,
            request.options.selected_species_names,
        )
        inference_batcher = inference_batcher or InferenceBatcher(request.options)
        detect_started = time.perf_counter()
        batches = inference_batcher.detect(
            detector,
            [str(path) for path in paths],
            conf=request.options.confidence,
            iou=request.options.iou,
            use_fp16=request.options.use_fp16,
            augment=request.options.use_augment,
            agnostic_nms=request.options.use_agnostic_nms,
            classes=selected_class_ids,
            imgsz=request.options.imgsz,
            confidence_priority=request.options.confidence_priority,
            selected_species_names=request.options.selected_species_names,
            preloaded_data=preloaded_data,
            **({"defer_dinov3_sequence": True} if defer_sequence else {}),
        )
        detect_elapsed = 0.0
        serialize_elapsed = 0.0
        persist_elapsed = 0.0
        detected_items: list[DetectionItem] = []
        detection_payloads: list[tuple[Path, dict[str, Any]]] = []
        for batch in batches:
            detect_elapsed += time.perf_counter() - detect_started
            batch_paths = paths[batch.start:batch.end]
            batch_items = items[batch.start:batch.end]
            serialize_started = time.perf_counter()
            for index, (path, item) in enumerate(zip(batch_paths, batch_items)):
                detection = batch.detections[index] if index < len(batch.detections) else {}
                if not isinstance(detection, dict):
                    detection = {}
                detection_data = _serialize_detector_output(detector, detection)
                capture_time = _trusted_image_capture_time(path, item)
                if capture_time is not None:
                    detection_data["capture_time"] = capture_time
                if item.detection_data.get("burst_group_id") is not None:
                    detection_data["burst_group_id"] = item.detection_data["burst_group_id"]
                detection_payloads.append((path, detection_data))
                detected_items.append(_apply_detection_data(item, detection_data))
            serialize_elapsed += time.perf_counter() - serialize_started
            detect_started = time.perf_counter()
        save_started = time.perf_counter()
        _save_job_batch(detection_payloads, input_path, request)
        save_elapsed = time.perf_counter() - save_started
        logger.info(
            (
                "Image batch backend timing: size=%d detect=%.3fs "
                "serialize=%.3fs persist=%.3fs save=%.3fs"
            ),
            len(paths),
            detect_elapsed,
            serialize_elapsed,
            persist_elapsed,
            save_elapsed,
        )
        return detected_items
    except (MediaStorageError, ManualAnnotationConflict):
        raise
    except Exception as exc:  # noqa: BLE001 - preserve per-file metadata on batch failure
        if is_host_memory_error(exc):
            raise HostMemoryPressure("批量处理的主内存不足，已停止任务；释放内存后可继续。") from exc
        return [item.model_copy(update={"error": f"批量检测失败: {exc}"}) for item in items]

def _detect_image(detector, path: Path, item: DetectionItem, request: CreateJobRequest, input_path: Path) -> DetectionItem:
    try:
        selected_class_ids = _selected_inference_class_ids(
            detector,
            request.options.selected_species_names,
        )
        detections = detector.detect_batch_species(
            [str(path)],
            conf=request.options.confidence,
            iou=request.options.iou,
            use_fp16=request.options.use_fp16,
            augment=request.options.use_augment,
            agnostic_nms=request.options.use_agnostic_nms,
            classes=selected_class_ids,
            imgsz=request.options.imgsz,
            confidence_priority=request.options.confidence_priority,
            selected_species_names=request.options.selected_species_names,
        )
        detection = detections[0] if detections else {}
        detection_data = _serialize_detector_output(detector, detection)
        capture_time = _trusted_image_capture_time(path, item)
        if capture_time is not None:
            detection_data["capture_time"] = capture_time
        _save_detection_data_for_path(path, detection_data, input_path, request)
        return _apply_detection_data(item, detection_data)
    except (MediaStorageError, ManualAnnotationConflict):
        raise
    except Exception as exc:  # noqa: BLE001 - preserve metadata and report detection failure per file
        return item.model_copy(update={"error": f"检测失败: {exc}"})

def _detect_video(
    detector,
    path: Path,
    item: DetectionItem,
    request: CreateJobRequest,
    input_path: Path,
    cancelled=None,
) -> DetectionItem:
    classification_only = (
        getattr(detector, "model", None) is None
        and getattr(detector, "cls_model", None) is not None
    )
    if request.options.video_mode == "fast" or classification_only:
        return _detect_video_fast(detector, path, item, request, input_path, cancelled=cancelled)
    return _detect_video_track(detector, path, item, request, input_path, cancelled=cancelled)

def _detect_video_track(
    detector,
    path: Path,
    item: DetectionItem,
    request: CreateJobRequest,
    input_path: Path,
    cancelled=None,
) -> DetectionItem:
    output_dir: Path | None = None
    try:
        if getattr(detector, "dinov3_classifier", None) is not None:
            from system.dinov3.tracked_video import classify_tracked_video

            data = classify_tracked_video(
                detector, path, request.options, check_cancelled=lambda: _raise_if_cancelled(cancelled),
                lazy_retry_views=getattr(request.options, "lazy_retry_views", False),
            )
            _raise_if_cancelled(cancelled)
            _save_detection_data_for_path(path, data, input_path, request)
            return _apply_detection_data(item, data)

        selected_class_ids = _selected_species_class_ids(
            detector,
            request.options.selected_species_names,
        )
        output_dir = _video_processing_temp_dir()
        extra_db_dir = str(path.parent)

        def status_callback(*_args):
            if cancelled is not None and cancelled():
                raise RuntimeError("用户取消任务")

        video_result = detector.detect_video_species(
            str(path),
            str(output_dir),
            use_fp16=request.options.use_fp16,
            iou=request.options.iou,
            conf=request.options.confidence,
            augment=request.options.use_augment,
            agnostic_nms=request.options.use_agnostic_nms,
            classes=selected_class_ids,
            status_callback=status_callback,
            vid_stride=request.options.vid_stride,
            imgsz=request.options.imgsz,
            extra_db_dir=extra_db_dir,
        )
        if video_result.get("status") != "success":
            return item.model_copy(update={"error": f"视频检测失败: {video_result.get('error', '未知错误')}"})

        detection_data: dict[str, Any] = {}
        json_path = video_result.get("json_path")
        if json_path:
            try:
                with Path(str(json_path)).open("r", encoding="utf-8") as handle:
                    loaded = json.load(handle)
                if isinstance(loaded, dict):
                    detection_data = loaded
            except Exception:
                detection_data = {}
        if not detection_data:
            # The processing directory belongs to this video invocation.
            from .preview_fast import load_detection_index_for_filenames
            detection_data = load_detection_index_for_filenames(
                _candidate_detection_dbs_for_roots(
                    [output_dir, path.parent], recursive=False,
                ),
                {path.name}, key_by_filename=True,
            ).get(path.name, {})
        if detection_data:
            _save_detection_data_for_path(path, detection_data, input_path, request)
            return _apply_detection_data(item, detection_data)
        return item
    except (MediaStorageError, ManualAnnotationConflict):
        raise
    except Exception as exc:  # noqa: BLE001 - preserve metadata and report detection failure per file
        return item.model_copy(update={"error": f"视频检测失败: {exc}"})
    finally:
        if output_dir is not None:
            shutil.rmtree(output_dir, ignore_errors=True)

def _detect_video_fast(
    detector,
    path: Path,
    item: DetectionItem,
    request: CreateJobRequest,
    input_path: Path,
    cancelled=None,
) -> DetectionItem:
    return _detect_video_fast_batch(
        detector,
        [path],
        [item],
        request,
        input_path,
        cancelled=cancelled,
    )[0]

def _detect_video_fast_batch(
    detector,
    paths: list[Path],
    items: list[DetectionItem],
    request: CreateJobRequest,
    input_path: Path,
    cancelled=None,
    inference_batcher: InferenceBatcher | None = None,
    on_item_ready=None,
    on_video_features=None,
    result_signature=None,
) -> list[DetectionItem]:
    from .video_frames import VideoSampleResult, prepared_video_batches

    dino_classifier = getattr(detector, "dinov3_classifier", None)
    dino_collector = getattr(detector, "_dinov3_collector", None) if dino_classifier is not None else None
    dino_frame_keys: set[str] = set()
    result_items: list[DetectionItem | None] = [None] * len(paths)
    video_infos: list[dict[str, Any] | None] = [None] * len(paths)
    # DINO records also carry this frame's crops until sequence finalization.
    detections_by_video: list[list[tuple]] = [
        [] for _ in paths
    ]
    completed: set[int] = set()
    save_elapsed = 0.0

    def publish_finished(indices):
        nonlocal save_elapsed
        ready = []
        payloads = []
        for index in sorted(set(indices) - completed):
            result = result_items[index]
            info = video_infos[index]
            if result is None:
                if info is None or len(detections_by_video[index]) < len(info.get("frame_points", [])):
                    continue
                frame_records = sorted(detections_by_video[index], key=lambda record: record[0])
                if dino_classifier is not None:
                    from system.dinov3.video import finalize_video_frames

                    try:
                        deferred = (on_video_features(index, items[index], frame_records, info)
                                    if on_video_features is not None else None)
                        if deferred is not None:
                            ready.append((index, deferred))
                            payloads.append((paths[index], deferred.detection_data))
                            continue
                        frame_records = finalize_video_frames(
                            dino_classifier, paths[index], frame_records,
                            fps=info.get("fps") or 25, input_path=input_path,
                            frame_size=(info.get("width"),info.get("height")),
                            check_cancelled=lambda: _raise_if_cancelled(cancelled),
                        )
                    except Exception as exc:
                        _raise_if_cancelled(cancelled)
                        ready.append((index, items[index].model_copy(
                            update={"error": f"视频序列判定失败: {exc}"},
                        )))
                        continue
                data = _build_fast_video_detection_data(
                    detector, paths[index], info,
                    frame_records,
                    video_mode=request.options.video_mode,
                )
                if dino_classifier is not None:
                    data.update(sequence_completed=True, sequence_pending=False, sequence_status="complete")
                    if items[index].detection_data.get("capture_time") is not None:
                        data["capture_time"] = items[index].detection_data["capture_time"]
                    if result_signature is not None:
                        data["video_inference_signature"] = result_signature
                        data["video_source_stamp"] = info.get("source_stamp")
                        data["video_source_identity"] = info.get("source_identity")
                result = _apply_detection_data(items[index], data)
                payloads.append((paths[index], data))
            ready.append((index, result))
        if payloads:
            started = time.perf_counter()
            _save_job_batch(payloads, input_path, request)
            save_elapsed += time.perf_counter() - started
        for index, result in ready:
            result_items[index] = result
            completed.add(index)
            detections_by_video[index].clear()
            if on_item_ready is not None:
                on_item_ready(index, result)

    try:
        batch_started = time.perf_counter()
        sample_count = max(1, int(request.options.vid_stride or 1))
        classification_only = (
            getattr(detector, "model", None) is None
            and getattr(detector, "cls_model", None) is not None
        )
        frame_stride = sample_count if classification_only and request.options.video_mode == "all" else None
        sample_workers = _fast_video_sample_worker_count(len(paths))
        decoder_threads = max(1, min(4, (os.cpu_count() or 1) // sample_workers))
        selected_class_ids = _selected_inference_class_ids(
            detector, request.options.selected_species_names,
        )
        frame_count = 0
        pipeline_wait = 0.0
        preload_elapsed = 0.0
        inference_elapsed = 0.0
        persistence_elapsed = 0.0
        serialize_elapsed = 0.0
        inference_batcher = inference_batcher or InferenceBatcher(request.options)
        # Feed the engine whole batches in file order. Larger host batches can
        # split at the RAM limit and change which frames share an FP16 pass.
        use_engine_batches = (
            frame_stride is None and backend_metadata(detector).get("detector_backend") == "tensorrt"
        )

        def video_batch_size():
            size = inference_batcher.batch_size
            return min(size, ENGINE_MAX_BATCH) if use_engine_batches else size

        stream = prepared_video_batches(
            paths, sample_count=sample_count,
            batch_size=video_batch_size,
            workers=sample_workers, decoder_threads=decoder_threads,
            preload=detector.preload_frame_data,
            frame_stride=frame_stride, cancelled=cancelled,
        )
        wait_started = time.perf_counter()
        with closing(stream):
            for value in stream:
                pipeline_wait += time.perf_counter() - wait_started
                _raise_if_cancelled(cancelled)
                if isinstance(value, VideoSampleResult):
                    if value.error is not None:
                        result_items[value.video_index] = items[value.video_index].model_copy(
                            update={"error": f"视频快速检测失败: {value.error}"}
                        )
                    else:
                        video_infos[value.video_index] = value.info
                    publish_finished([value.video_index])
                    wait_started = time.perf_counter()
                    continue

                frames = value.frames
                frame_count += len(frames)
                preload_elapsed += value.preload_seconds
                original_paths = [paths[frame.video_index] for frame in frames]
                inference_paths = [str(path) for path in original_paths]
                if dino_classifier is not None:
                    from system.dinov3.video import video_frame_key

                    inference_paths = [video_frame_key(path, frame.frame_index)
                                       for path, frame in zip(original_paths, frames)]
                    dino_frame_keys.update(inference_paths)
                frame_items = [items[frame.video_index] for frame in frames]
                inference_started = time.perf_counter()
                batches = inference_batcher.detect(
                    detector,
                    inference_paths,
                    conf=request.options.confidence,
                    iou=request.options.iou,
                    use_fp16=request.options.use_fp16,
                    augment=request.options.use_augment,
                    agnostic_nms=request.options.use_agnostic_nms,
                    classes=selected_class_ids,
                    imgsz=request.options.imgsz,
                    confidence_priority=request.options.confidence_priority,
                    selected_species_names=request.options.selected_species_names,
                    preloaded_data=value.preloaded_data,
                    **({"defer_dinov3_sequence": True} if dino_classifier is not None else {}),
                    check_cancelled=lambda: _raise_if_cancelled(cancelled),
                )
                for batch in batches:
                    inference_elapsed += time.perf_counter() - inference_started
                    _raise_if_cancelled(cancelled)
                    batch_frames = frames[batch.start:batch.end]
                    batch_paths = original_paths[batch.start:batch.end]
                    _raise_if_cancelled(cancelled)
                    serialize_started = time.perf_counter()
                    for index, frame in enumerate(batch_frames):
                        if frame.video_index in completed:
                            continue
                        detection = batch.detections[index] if index < len(batch.detections) else {}
                        if not isinstance(detection, dict):
                            detection = {}
                        record = (frame.frame_order, frame.frame_index,
                                  _serialize_detector_output(detector, detection))
                        if dino_classifier is not None:
                            import hashlib
                            record[2]["_frame_digest"] = hashlib.sha256(memoryview(frame.bgr)).hexdigest()
                            frame_key = inference_paths[batch.start + index]
                            frame_crops = dino_collector.get_crops_for_path(frame_key)
                            record[2]["检测框"] = [dict(
                                物种="Unknown", 边界框=list(crop.bbox), raw_det_conf=crop.detection_confidence,
                                sequence_pending=True, sequence_status="pending",
                            ) for crop in frame_crops]
                            review = getattr(dino_collector, "review_prebuilder", None)
                            if frame_crops and review is not None:
                                review.remember_frame(paths[frame.video_index], frame.frame_index, frame.bgr)
                            record += (frame_crops,)
                        detections_by_video[frame.video_index].append(record)
                    if dino_collector is not None:
                        batch_keys = inference_paths[batch.start:batch.end]
                        dino_collector.discard_paths(batch_keys)
                        dino_frame_keys.difference_update(batch_keys)
                    serialize_elapsed += time.perf_counter() - serialize_started
                    publish_finished(frame.video_index for frame in batch_frames)
                    inference_started = time.perf_counter()
                wait_started = time.perf_counter()

        _raise_if_cancelled(cancelled)
        serialize_started = time.perf_counter()
        for index, (path, item) in enumerate(zip(paths, items)):
            if index in completed:
                continue
            info = video_infos[index]
            if info is None or len(detections_by_video[index]) != len(info.get("frame_points", [])):
                result_items[index] = item.model_copy(
                    update={"error": "视频快速检测失败: 无法从视频中提取有效帧"}
                )
        publish_finished(range(len(paths)))
        serialize_elapsed += time.perf_counter() - serialize_started
        logger.info(
            (
                "Fast video batch timing: videos=%d sample_workers=%d decoder_threads=%d "
                "frames=%d pipeline_wait=%.3fs preload=%.3fs infer=%.3fs "
                "persistence=%.3fs serialize=%.3fs save=%.3fs total=%.3fs"
            ),
            len(paths), sample_workers, decoder_threads, frame_count,
            pipeline_wait, preload_elapsed, inference_elapsed, persistence_elapsed,
            serialize_elapsed, save_elapsed, time.perf_counter() - batch_started,
        )
        return [result if result is not None else item for item, result in zip(items, result_items)]
    except (MediaStorageError, ManualAnnotationConflict):
        raise
    except Exception as exc:
        _raise_if_cancelled(cancelled)
        for index in range(len(paths)):
            if index not in completed:
                result_items[index] = items[index].model_copy(
                    update={"error": f"视频批量快速检测失败: {exc}"},
                )
        publish_finished(range(len(paths)))
        return result_items
    finally:
        if dino_collector is not None:
            dino_collector.discard_paths(dino_frame_keys)

def _raise_if_cancelled(cancelled) -> None:
    if cancelled is not None and cancelled():
        raise RuntimeError("用户取消任务")

def _build_fast_video_detection_data(
    detector,
    path: Path,
    video_info: dict[str, Any],
    frame_detections: list[tuple[int, int, dict[str, Any]]],
    video_mode: str = "fast",
) -> dict[str, Any]:
    from collections import Counter

    species_votes: Counter[str] = Counter()
    max_counts: dict[str, int] = {}
    boxes: list[dict[str, Any]] = []
    review_features: dict[str, dict[str, Any]] = {}
    min_confidence: float | None = None
    names_map: dict[Any, str] = {}
    all_confidences: list[float] = []
    all_classes: list[float] = []
    fps = video_info.get("fps") or 25

    for _frame_order, frame_index, detection_data in frame_detections:
        frame_species = _extract_species_list(detection_data)
        if detection_data.get("sequence_completed") is True:
            # Rejected DINO targets still occupy boxes and count as Unknown.
            # The generic species extractor deliberately omits that label.
            frame_species = [name.strip() for name in str(detection_data.get("物种名称") or "").split(",")
                             if name.strip() not in {"", "空"}]
        for species in frame_species:
            species_votes[species] += 1
        raw_counts = str(detection_data.get("物种数量") or "")
        count_values = [value.strip() for value in raw_counts.replace("，", ",").split(",")]
        for species_index, species in enumerate(frame_species):
            count = 1
            if species_index < len(count_values):
                count = int(count_values[species_index]) if count_values[species_index].isdigit() else 1
            max_counts[species] = max(max_counts.get(species, 0), count)

        confidence = _coerce_float(detection_data.get("最低置信度"))
        if confidence is not None:
            min_confidence = confidence if min_confidence is None else min(min_confidence, confidence)
        names_map.update(detection_data.get("names_map") or {})
        all_confidences.extend(detection_data.get("all_confidences") or [])
        all_classes.extend(detection_data.get("all_classes") or [])
        timestamp = frame_index / fps if fps else None
        frame_features = detection_data.get("fp_features")
        for local_index, box in enumerate(detection_data.get("检测框") or []):
            if not isinstance(box, dict):
                continue
            if isinstance(frame_features, dict):
                feature = frame_features.get(str(local_index))
                if isinstance(feature, dict):
                    review_features[str(len(boxes))] = feature
            box_data = dict(box)
            box_data["frame_index"] = frame_index
            box_data["timestamp"] = timestamp
            boxes.append(box_data)

    species_names = list(max_counts.keys())
    total_frames = int(video_info.get("total_frames") or 0)
    return {
        **backend_metadata(detector),
        "video_source": str(path),
        **({"fp_features": review_features} if review_features else {}),
        "error": None,
        "video_mode": video_mode,
        "sampled_frames": video_info.get("frame_points") or [],
        "width": int(video_info.get("width") or 0),
        "height": int(video_info.get("height") or 0),
        "total_frames": total_frames,
        "total_frames_processed": total_frames,
        "vid_stride": 1,
        "物种名称": ",".join(species_names) if species_names else "空",
        "物种数量": ",".join(str(max_counts[name]) for name in species_names) if species_names else "空",
        "最低置信度": f"{min_confidence:.3f}" if min_confidence is not None else None,
        "检测时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "检测框": boxes,
        "all_confidences": all_confidences,
        "all_classes": all_classes,
        "names_map": names_map,
        "species_votes": dict(species_votes),
    }

def _video_processing_temp_dir() -> Path:
    import tempfile

    return Path(tempfile.mkdtemp(prefix="neri_video_track_"))


def _export_job_results(output_dir: str | None, results: list[DetectionItem]):
    if not results:
        return None
    from .export_service import _export_results

    return _export_results(output_dir, results)


def _fixed_review_results(results: list[DetectionItem], *, cancelled, progress) -> list[DetectionItem]:
    """Project hints onto the job view only, never into detection rows or export input."""
    from .fixed_memory import annotate_items

    items = [item for item in results if not item.error and item.detection_data.get("检测框")]
    if not items or cancelled():
        return results
    projected = annotate_items(items, cancelled=cancelled, progress=progress)
    updates = {}
    for original, updated in zip(items, projected, strict=True):
        if updated is original:
            continue
        boxes = _normalize_detection_boxes(updated.detection_data, file_path=original.path)
        updates[original.path] = updated.model_copy(update={"detection_boxes": boxes})
    return [updates.get(item.path, item) for item in results] if updates else results


class _JobCheckpointLock:
    """Run each mutation's checkpoints in order after releasing the job lock."""

    def __init__(self):
        self._lock = Lock()
        self._writer = Lock()
        self._owner = None
        self._pending = []
        self._queue = deque()

    def acquire(self, blocking=True, timeout=-1):
        acquired = self._lock.acquire(blocking, timeout)
        if acquired:
            self._owner = get_ident()
        return acquired

    __enter__ = acquire

    def held_by_current_thread(self):
        return self._owner == get_ident()

    def defer(self, callback):
        self._pending.append(callback)

    def release(self):
        done = None
        if self._pending:
            done = Event()
            self._queue.append((self._pending, done))
            self._pending = []
        self._owner = None
        self._lock.release()

        if done is not None and not done.is_set():
            with self._writer:
                while not done.is_set():
                    callbacks, finished = self._queue.popleft()
                    try:
                        for callback in callbacks:
                            callback()
                    finally:
                        finished.set()

    def __exit__(self, *_):
        self.release()

class ProcessingJobManager:
    'Small in-memory job runner for local Neri deployments.'
    _resume_checkpoint_interval_seconds = 1.0
    _MAX_HYDRATED_INACTIVE_JOBS = 1
    _HYDRATED_JOB_IDLE_SECONDS = 60.0

    def __init__(self, max_workers: int = 1) -> None:
        self._resume_checkpoint_at: dict[str, float] = {}
        self._unloaded_job_ids: set[str] = set()
        self._hydrated_order: OrderedDict[str, float] = OrderedDict()
        self._dehydrate_timer: threading.Timer | None = None
        self._checkpoint_lock = _JobCheckpointLock()
        self._history_load_lock = Lock()
        from .job_state_store import JobStateStore

        self._state_store = JobStateStore(job_state_path())
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="neri-job",
        )
        self._jobs: dict[str, JobSummary] = {}
        self._job_requests: dict[str, CreateJobRequest] = {}
        self._cancelled_jobs: set[str] = set()
        self._deleted_jobs: set[str] = set()
        self._active_job_ids: set[str] = set()
        self._lock = threading.Lock()
        try:
            self._load_state()
        except (sqlite3.DatabaseError, OSError, ValueError, KeyError, TypeError):
            # Never checkpoint an empty or partially loaded history over a bad DB.
            recovery = job_state_path().with_suffix(".recovery.json")
            logger.exception("Cannot load %s. Preserving it and using %s",
                             self._state_store.path, recovery.with_suffix(".sqlite3"))
            self._jobs.clear()
            self._job_requests.clear()
            self._unloaded_job_ids.clear()
            self._state_store = JobStateStore(recovery)
            self._load_state(migrate=False)
        self._lock = self._checkpoint_lock

    def create_job(
        self,
        request: CreateJobRequest,
        initial_results: list[DetectionItem] | None = None,
        resumed_from: str | None = None,
    ) -> JobSummary:
        """Create a job and start it on a background worker."""

        request = _effective_processing_request(request)
        initial_results = _unique_detection_items(initial_results or [])
        job_id = uuid.uuid4().hex
        now = utc_now()
        initial_count = len(initial_results)
        job = JobSummary(
            id=job_id,
            state=JobState.QUEUED,
            input_dir=_request_input_label(request),
            output_dir=request.output_dir,
            processed=initial_count,
            failed_count=sum(bool(item.error) for item in initial_results),
            message=(
                "继续任务已加入队列"
                if resumed_from is not None
                else ("预扫描已加入队列" if not request.options.enable_detection else "任务已加入队列")
            ),
            results=initial_results,
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._jobs[job_id] = job
            self._job_requests[job_id] = request.model_copy(deep=True)
            self._cancelled_jobs.discard(job_id)
            self._deleted_jobs.discard(job_id)
            self._hydrated_order.pop(job_id, None)
            if not self._hydrated_order:
                self._cancel_dehydrate_timer_unlocked()
            self._save_state_unlocked()
            snapshot = job.model_copy(update={"results": list(job.results)})
        self._executor.submit(self._run_job, job_id, request, initial_results)
        return snapshot

    def cancel_job(self, job_id: str) -> JobSummary:
        """Request cancellation for a queued or running job."""
        with self._locked_with_results(job_id):
            job = self._get_job_unlocked(job_id)
            if job.state in {JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED}:
                return job.model_copy(deep=True)
            self._cancelled_jobs.add(job_id)
            self._jobs[job_id] = job.model_copy(update={
                "state": JobState.CANCELLED,
                "message": "任务已停止",
                "updated_at": utc_now(),
            })
            self._save_state_unlocked()
            snapshot = self._snapshot_unlocked(job_id)
        _clear_torch_runtime_cache()
        return snapshot

    def resume_job(self, job_id: str) -> JobSummary:
        """Continue a cancelled or failed job in-place."""
        with self._locked_with_results(job_id):
            job = self._get_job_unlocked(job_id)
            if job_id in self._active_job_ids:
                raise ValueError("任务仍在停止收尾，请稍后继续。")
            if job.state in {JobState.QUEUED, JobState.RUNNING}:
                raise ValueError("任务仍在运行，不能继续。")
            if job.state == JobState.COMPLETED:
                raise ValueError("任务已完成，无需继续。")
            request = self._job_requests.get(job_id)
            if request is None:
                raise ValueError("缺少原始任务参数，无法继续。")
            initial_results = [item.model_copy(deep=True) for item in job.results]
            self._jobs[job_id] = job.model_copy(update={
                "state": JobState.QUEUED,
                "message": "继续任务已加入队列",
                "error": None,
                "updated_at": utc_now(),
            })
            self._cancelled_jobs.discard(job_id)
            self._deleted_jobs.discard(job_id)
            self._hydrated_order.pop(job_id, None)
            if not self._hydrated_order:
                self._cancel_dehydrate_timer_unlocked()
            self._save_state_unlocked()
            request = request.model_copy(deep=True)
            snapshot = self._snapshot_unlocked(job_id)
        self._executor.submit(self._run_job, job_id, request, initial_results)
        return snapshot

    def retry_failed_job(self, job_id: str) -> JobSummary:
        """Start a separate, explicitly selected task for failed source files."""
        with self._locked_with_results(job_id):
            job = self._get_job_unlocked(job_id)
            if (
                job_id in self._active_job_ids
                or job.state in {JobState.QUEUED, JobState.RUNNING}
            ):
                raise ValueError("任务仍在运行，请等待任务结束后重试失败文件。")
            request = self._job_requests.get(job_id)
            if request is None:
                raise ValueError("缺少原始任务参数，无法重试。")
            failed_paths = list(dict.fromkeys(
                item.path for item in job.results if item.error
            ))
            if not failed_paths:
                raise ValueError("没有需要重试的失败文件。")
            retry_request = request.model_copy(
                update={"input_paths": failed_paths, "output_dir": None},
                deep=True,
            )
        return self.create_job(retry_request)

    def delete_job(self, job_id: str) -> None:
        with self._lock:
            active = job_id in self._active_job_ids
        with self._lock:
            if job_id not in self._jobs:
                raise JobNotFoundError(job_id)
            self._cancelled_jobs.add(job_id)
            self._deleted_jobs.add(job_id)
            self._jobs.pop(job_id, None)
            self._job_requests.pop(job_id, None)
            self._unloaded_job_ids.discard(job_id)
            self._hydrated_order.pop(job_id, None)
            if not self._hydrated_order:
                self._cancel_dehydrate_timer_unlocked()
            self._save_state_unlocked()
        if not active:
            self._remove_photo_features([job_id])

    def clear_jobs(self) -> None:
        with self._lock:
            inactive = set(self._jobs) - self._active_job_ids
        with self._lock:
            self._cancelled_jobs.update(self._jobs.keys())
            self._deleted_jobs.update(self._jobs.keys())
            self._jobs.clear()
            self._job_requests.clear()
            self._unloaded_job_ids.clear()
            self._hydrated_order.clear()
            self._cancel_dehydrate_timer_unlocked()
            self._save_state_unlocked()
        self._remove_photo_features(inactive)

    def get_job(self, job_id: str) -> JobSummary:
        raw_job, active, raw_results = self._collect_loaded_snapshot(job_id)
        return self._finalize_job_snapshot(
            raw_job, active, raw_results, include_results=True,
        )

    def list_jobs(self, *, include_results: bool = True) -> list[JobSummary]:
        if include_results:
            with self._lock:
                job_ids = tuple(self._jobs)
            collected = []
            for job_id in job_ids:
                try:
                    collected.append(self._collect_loaded_snapshot(job_id))
                except JobNotFoundError:
                    continue
        else:
            with self._lock:
                collected = [
                    self._collect_snapshot_unlocked(
                        job_id,
                        include_results=False,
                    )
                    for job_id in self._jobs
                ]
        jobs = [
            self._finalize_job_snapshot(
                raw_job,
                active,
                raw_results,
                include_results=include_results,
            )
            for raw_job, active, raw_results in collected
        ]
        return sorted(jobs, key=lambda item: item.created_at, reverse=True)

    def _get_job_unlocked(self, job_id: str, *, include_results: bool = True) -> JobSummary:
        job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        return job

    def _collect_snapshot_unlocked(
        self,
        job_id: str,
        *,
        include_results: bool = True,
    ) -> tuple[JobSummary, bool, list[DetectionItem]]:
        job = self._get_job_unlocked(job_id, include_results=include_results)
        results = list(job.results) if include_results else []
        return job, job_id in self._active_job_ids, results

    def _collect_loaded_snapshot(
        self,
        job_id: str,
    ) -> tuple[JobSummary, bool, list[DetectionItem]]:
        with self._locked_with_results(job_id):
            raw_job, active, raw_results = self._collect_snapshot_unlocked(job_id)
            if not active and raw_job.state in {
                JobState.COMPLETED,
                JobState.CANCELLED,
                JobState.FAILED,
            }:
                self._touch_hydrated_unlocked(job_id)
            return raw_job, active, raw_results

    @staticmethod
    def _finalize_job_snapshot(
        job: JobSummary,
        active: bool,
        results: list[DetectionItem],
        *,
        include_results: bool = True,
    ) -> JobSummary:
        if include_results and results:
            from system.dinov3.detection_categories import normalize_detector_categories
            for index, item in enumerate(results):
                data = normalize_detector_categories(item.detection_data, human_confirmed=item.validated is True)
                if data is not item.detection_data:
                    results[index] = _apply_detection_data(item, data)
                elif item.review_status is None:
                    results[index] = _apply_detection_data(item, data) if data else item.model_copy(
                        update={"review_status": "pending"},
                    )
        return job.model_copy(
            update={
                "active": active,
                "results": results,
            },
            deep=False,
        )

    def _snapshot_unlocked(
        self,
        job_id: str,
        *,
        include_results: bool = True,
    ) -> JobSummary:
        job, active, results = self._collect_snapshot_unlocked(
            job_id,
            include_results=include_results,
        )
        return self._finalize_job_snapshot(
            job,
            active,
            results,
            include_results=include_results,
        )

    def _mutate_job(self, job_id: str, *, persist: bool = True, **changes: object) -> None:
        needs_results = "results" in changes or changes.get("appended_results") is not None
        with self._locked_with_results(job_id) if needs_results else self._lock:
            current = self._jobs.get(job_id)
            if current is None or job_id in self._deleted_jobs:
                return
            self._mutate_job_unlocked(job_id, current, persist=persist, **changes)

    def _mutate_job_unlocked(
        self,
        job_id: str,
        current: JobSummary,
        *,
        persist: bool,
        appended_results: list[DetectionItem] | None = None,
        **changes: object,
    ) -> None:
        checkpoint_progress = False
        if appended_results is not None or "results" in changes:
            checkpoint_progress = self._should_checkpoint_detection_progress(job_id, current, changes)
        if not persist and checkpoint_progress:
            now = time.monotonic()
            last = self._resume_checkpoint_at.get(job_id)
            if last is None or now - last >= self._resume_checkpoint_interval_seconds:
                persist = True
        if "results" in changes:
            results = list(changes["results"])  # type: ignore[arg-type]
            changes["results"] = results
            changes["failed_count"] = sum(bool(item.error) for item in results)
        elif appended_results is not None:
            changes["failed_count"] = current.failed_count + sum(
                bool(item.error) for item in appended_results
            )
            current.results.extend(appended_results)
        changes["updated_at"] = utc_now()
        self._jobs[job_id] = current.model_copy(update=changes, deep=False)
        if persist:
            self._save_state_unlocked(progress_job_id=job_id if checkpoint_progress else None)

    def _is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            return (
                job_id in self._deleted_jobs
                or job_id in self._cancelled_jobs
                or job is not None
                and job.state == JobState.CANCELLED
            )

    def _mark_cancelled(self, job_id: str, results: list[DetectionItem] | None = None) -> None:
        changes: dict[str, object] = {
            "state": JobState.CANCELLED,
            "message": "任务已停止",
        }
        if results is not None:
            changes["results"] = results
            changes["processed"] = len(results)
        self._mutate_job(job_id, **changes)

    def _load_state(self, *, migrate=True) -> None:
        data = self._state_store.load(include_results=False)
        if data is None:
            if not migrate:
                return
            # Import the previous JSON checkpoint once; retain it for recovery.
            state_path = job_state_path()
            if not state_path.exists():
                return
            try:
                legacy_data = json.loads(state_path.read_text(encoding="utf-8"))
                raw_jobs = legacy_data.get("jobs", {})
                raw_requests = legacy_data.get("requests", {})
                if not isinstance(raw_jobs, dict) or not isinstance(raw_requests, dict):
                    return
                for job_id, raw_job in raw_jobs.items():
                    if not isinstance(raw_job, dict):
                        continue
                    job = JobSummary(**raw_job).model_copy(update={"active": False})
                    if job.state in {JobState.QUEUED, JobState.RUNNING}:
                        job = job.model_copy(update={
                            "state": JobState.CANCELLED,
                            "message": "后端已重启，任务已暂停，可继续任务",
                            "updated_at": utc_now(),
                        })
                    self._jobs[str(job_id)] = job
                for job_id, raw_request in raw_requests.items():
                    if not isinstance(raw_request, dict):
                        continue
                    self._job_requests[str(job_id)] = CreateJobRequest(**raw_request)
                self._save_state_unlocked()
            except Exception:
                self._jobs.clear()
                self._job_requests.clear()
            return
        for job_id, raw_job in data["jobs"].items():
            job = JobSummary(**raw_job).model_copy(update={"active": False})
            self._jobs[job_id] = job
            self._unloaded_job_ids.add(job_id)
        self._job_requests = {
            job_id: CreateJobRequest(**request)
            for job_id, request in data["requests"].items()
        }
        self._state_store.remember(
            self._jobs, self._job_requests, unloaded_job_ids=self._unloaded_job_ids
        )
        for job_id, job in tuple(self._jobs.items()):
            if job.state in {JobState.QUEUED, JobState.RUNNING}:
                self._jobs[job_id] = job.model_copy(update={
                    "state": JobState.CANCELLED,
                    "message": "后端已重启，任务已暂停，可继续任务",
                    "updated_at": utc_now(),
                })
        self._save_state_unlocked()

    def _save_state_unlocked(self, *, progress_job_id: str | None = None) -> None:
        """Capture job metadata and result prefixes before releasing the state lock."""
        lock = self._checkpoint_lock
        if not lock.held_by_current_thread():
            with lock:
                self._defer_checkpoint(progress_job_id)
            return
        self._defer_checkpoint(progress_job_id)

    def _resolve_inputs(self, job_id: str, request: CreateJobRequest) -> tuple[Path, list[Path]]:
        # Scope the snapshot to this task and the settings that affect discovery.
        # Continuing a task processes its original files; a new task discovers additions.
        input_key = json.dumps({
            "version": 1, "input_dir": request.input_dir, "input_paths": request.input_paths,
            "skip_videos": request.options.video_mode == "skip",
        }, sort_keys=True, ensure_ascii=False)
        try:
            cached = self._state_store.load_inputs(job_id, input_key)
        except Exception:
            logger.warning("Failed to read cached job inputs; scanning again", exc_info=True)
            cached = None
        if cached is not None:
            # Check only the selected roots. Do not mistake a disconnected
            # source directory for thousands of individually deleted files.
            for raw in request.input_paths or [request.input_dir]:
                if raw:
                    try:
                        Path(raw).expanduser().stat()
                    except (FileNotFoundError, NotADirectoryError) as exc:
                        raise ValueError(f"输入路径不存在: {raw}") from exc
            logger.info("Reusing cached job inputs: job_id=%s files=%d", job_id, len(cached[1]))
            return cached

        self._mutate_job(job_id, persist=False, message="正在预扫描输入文件")
        root, files = _resolve_job_inputs(
            request, cancelled=lambda: self._is_cancelled(job_id),
        )
        _raise_if_cancelled(lambda: self._is_cancelled(job_id))
        with self._lock:
            if job_id not in self._jobs or job_id in self._deleted_jobs:
                raise RuntimeError("用户取消任务")
            self._save_state_unlocked()

            def write_inputs():
                try:
                    self._state_store.save_inputs(job_id, input_key, root, files)
                except Exception:
                    logger.warning("Failed to cache discovered job inputs", exc_info=True)

            self._checkpoint_lock.defer(write_inputs)
        return root, files

    def _run_job(
        self,
        job_id: str,
        request: CreateJobRequest,
        initial_results: list[DetectionItem] | None = None,
    ) -> None:
        with self._lock:
            if job_id in self._deleted_jobs:
                return
            self._active_job_ids.add(job_id)
        results = list(initial_results or [])
        batch_log_session = None
        detector = None
        dinov3_cache = None
        video_feature_cache = None
        video_sequences = {}
        detection_index = None
        active_results = None
        joint_media = False
        video_signature = None
        burst_settings = None
        restored_collector = None
        review_prebuilder = None
        checkpoint_dinov3_cancellation = None

        def mark_cancelled_results(current_results):
            if joint_media and checkpoint_dinov3_cancellation is not None:
                current_results = checkpoint_dinov3_cancellation(current_results)
            self._mark_cancelled(job_id, current_results)

        try:
            request = _effective_processing_request(request)
            _validate_dino_job_options(
                request.options.model_path,
                request.options.classification_model_path,
                request.options.video_mode,
            )
            batch_log_session = _start_batch_log_session(job_id)
            logger.info(
                "Batch job started: job_id=%s input=%s output=%s resumed=%d options=%s",
                job_id,
                _request_input_label(request),
                request.output_dir or "",
                len(initial_results or []),
                json.dumps(
                    request.options.model_dump(mode="json"),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            )
            if self._is_cancelled(job_id):
                self._mark_cancelled(job_id, initial_results)
                return
            self._mutate_job(
                job_id,
                persist=False,
                state=JobState.RUNNING,
                sequence_stage=None,
                sequence_processed=0,
                sequence_total=0,
                message="正在读取任务文件清单",
            )
            input_path, files = self._resolve_inputs(job_id, request)
            preserved_manual_items: list[DetectionItem] = []
            preserved_manual_keys: set[str] = set()
            if request.options.enable_detection and request.options.skip_manual_annotations and files:
                from .manual_annotations import manual_records

                # A resumed input snapshot can outlive individual media files.
                files = [path for path in files if _checked_media_file(path)]
                manual = manual_records(files, cancelled=lambda: self._is_cancelled(job_id))
                for path in files:
                    if path in manual:
                        det_data, is_val = manual[path]
                        preserved_manual_keys.add(_path_key(path))
                        preserved_item = _build_fast_metadata_item(path)
                        if is_val is not None:
                            preserved_item = preserved_item.model_copy(
                                update={"validated": bool(is_val)}
                            )
                        if det_data:
                            preserved_item = _apply_detection_data(preserved_item, det_data)
                        preserved_manual_items.append(preserved_item)

            active_files = [
                path for path in files if _path_key(path) not in preserved_manual_keys
            ]

            def safe_save_batch(
                detections: Iterable[tuple[Path, dict[str, Any]]],
                root_path: Path,
            ) -> None:
                filtered = [
                    (path, data)
                    for path, data in detections
                    if _path_key(path) not in preserved_manual_keys
                ]
                if filtered:
                    _save_job_batch(filtered, root_path, request)

            if (
                request.options.enable_detection
                and request.options.skip_manual_annotations
                and not active_files
            ):
                preserved_manual_items = [
                    item for item in preserved_manual_items if _checked_media_file(Path(item.path))
                ]
                if self._is_cancelled(job_id):
                    self._mark_cancelled(job_id, preserved_manual_items)
                    return
                exported_path = _export_job_results(
                    request.output_dir, preserved_manual_items,
                )
                message = (f"已跳过全部 {len(preserved_manual_items)} 个已有人工标注文件"
                           if preserved_manual_items else "没有仍然存在的可处理文件")
                if exported_path is not None:
                    message += f"，结果已导出到 {exported_path}"
                now_total = len(preserved_manual_items)
                self._mutate_job(
                    job_id,
                    state=JobState.COMPLETED,
                    total=now_total,
                    processed=now_total,
                    results=preserved_manual_items,
                    elapsed_seconds=0.0,
                    speed=0.0,
                    remaining_seconds=0.0,
                    message=message,
                    failed_count=0,
                    error=None,
                )
                logger.info(
                    "Batch job skipped all manually annotated files: job_id=%s skipped=%d",
                    job_id,
                    now_total,
                )
                return

            image_count = sum(
                path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
                for path in active_files
            )
            video_count = sum(
                path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
                for path in active_files
            )
            logger.info(
                (
                    "Batch inputs resolved: job_id=%s root=%s total=%d "
                    "active=%d skipped_manual=%d images=%d videos=%d"
                ),
                job_id,
                input_path,
                len(files),
                len(active_files),
                len(preserved_manual_items),
                image_count,
                video_count,
            )
            file_keys = {_path_key(path) for path in files}
            photo_files = [
                path for path in active_files if path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            ]
            photo_file_keys = {_path_key(path) for path in photo_files}
            video_file_keys = {
                _path_key(path)
                for path in active_files
                if path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
            }
            result_order = {_path_key(path): index for index, path in enumerate(files)}
            joint_payload = (
                _dino_manifest_payload(_resolve_classification_model_path(request.options.classification_model_path))
                if request.options.enable_detection else None
            )
            is_dinov3_job = joint_payload is not None and joint_payload.get("backend") == "dinov3"
            joint_media = bool(is_dinov3_job and video_count and request.options.video_mode == "fast")
            joint_model_name = model_display_name(joint_payload)
            if is_dinov3_job:
                from system.dinov3.runtime import supports_tracked_video
                if (video_count and request.options.video_mode not in {"fast", "skip"}
                        and not supports_tracked_video(joint_payload)):
                    raise ValueError(
                        f"{joint_model_name} 暂不支持完整视频追踪，请使用快速识别或跳过视频。"
                    )
                preserved_video_results = []
                from system.dinov3.job_cache import DinoV3JobCache, file_stamp
                from system.dinov3.processor import DinoV3CropCollector

                model_path = _resolve_model_path(request.options.model_path)
                signature = {
                    "options": request.options.model_dump(mode="json"),
                    "manifest": joint_payload,
                    "detector_path": str(model_path),
                    "detector_stamp": list(file_identity(model_path.stat())) if model_path.exists() else None,
                }
                # The default is numerically identical to the previous batching
                # policy. Do not invalidate existing photo or fast-video caches.
                if request.options.video_mode != "all" or not request.options.lazy_retry_views:
                    signature["options"].pop("lazy_retry_views", None)
                if "partzoom" in joint_payload:
                    signature["partzoom_inference_version"] = 3
                if joint_payload.get("inference_recipe") == "dual_evidence_c1":
                    signature["dual_evidence_inference_version"] = 1
                if joint_payload.get("inference_recipe") == "tgef":
                    signature["tgef_inference_version"] = 1
                if joint_media:
                    from system.dinov3.media_cache import DinoV3VideoCache
                    from system.dinov3.mixed_media import (
                        MEDIA_SEQUENCE_VERSION, video_result_signature,
                    )

                    signature.update(media_sequence_version=MEDIA_SEQUENCE_VERSION, camera_clock_policy="recorded_wall_time")
                    burst_settings = _video_burst_settings()
                    signature["video_burst_settings"] = burst_settings
                    video_signature = video_result_signature(signature)
                    # Track context/fallback may change when a photo is recovered.
                    # Serialized decisions alone cannot support re-finalization.
                    preserved_video_results = []
                    video_feature_cache = DinoV3VideoCache(job_state_path(), job_id, signature)
                    video_sequences = video_feature_cache.restore([
                        path for path in active_files if path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
                    ], progress_fn=lambda done, total: _raise_if_cancelled(lambda: self._is_cancelled(job_id)))
                dinov3_cache = DinoV3JobCache(job_state_path(), job_id, signature)
                restored_collector = DinoV3CropCollector()
                last_restore_publish = 0.0

                def restore_progress(done, total):
                    nonlocal last_restore_publish
                    _raise_if_cancelled(lambda: self._is_cancelled(job_id))
                    now = time.monotonic()
                    if done == total or now - last_restore_publish >= 0.2:
                        self._mutate_job(
                            job_id, persist=False,
                            message=f"正在检查 {joint_model_name}照片特征缓存 {done}/{total}",
                        )
                        last_restore_publish = now

                # Serialized classifications alone are insufficient. Only skip
                # photos whose complete features and source identity are valid.
                restored_photo_results = dinov3_cache.restore(
                    photo_files, restored_collector, progress_fn=restore_progress,
                )
                self._mutate_job(
                    job_id, persist=False,
                    message=(
                        f"{joint_model_name}已恢复 {len(restored_photo_results)} 张照片特征，"
                        f"待处理 {len(photo_files) - len(restored_photo_results)} 张"
                        + (
                            f"，保留 {len(preserved_video_results)} 个已完成视频"
                            if preserved_video_results
                            else ""
                        )
                    ),
                )
                initial_results = [*restored_photo_results, *preserved_video_results,
                                   *[entry[0] for entry in video_sequences.values()]]
            results = [
                item.model_copy(deep=True)
                for item in _unique_detection_items(
                    [
                        *preserved_manual_items,
                        *(
                            item
                            for item in (initial_results or [])
                            if _path_key(item.path) not in preserved_manual_keys
                        ),
                    ]
                )
                if _path_key(item.path) in file_keys
            ]
            skipped_paths = {_path_key(item.path) for item in results}
            remaining_files = [path for path in active_files if _path_key(path) not in skipped_paths]
            processed = len(results)
            job_started_at = time.monotonic()
            start_processed = processed
            speed_started_at = job_started_at
            speed_start_processed = start_processed
            total_files = len(files)
            missing_file_keys: set[str] = set()
            published_result_count = 0

            def publish_results(*, replace: bool = False, **changes: object) -> None:
                nonlocal published_result_count
                if replace:
                    self._mutate_job(job_id, results=results, **changes)
                else:
                    self._mutate_job(job_id, appended_results=results[published_result_count:], **changes)
                published_result_count = len(results)

            def active_photo_count() -> int:
                return sum(
                    1
                    for path in photo_files
                    if _path_key(path) not in missing_file_keys
                )

            def checkpoint_dinov3_cancellation(
                current_results: list[DetectionItem],
                *,
                reason: str = "cancelled",
            ) -> list[DetectionItem]:
                if joint_media:
                    from system.dinov3.processor import mark_dinov3_sequence_incomplete

                    pending = [
                        item for item in current_results
                        if _path_key(item.path) not in preserved_manual_keys
                        and (_path_key(item.path) in photo_file_keys or str(item.path) in video_sequences)
                    ]
                    kwargs = dict(reason=reason, status="partial", processed_count=len(pending),
                                  total_count=total_files, input_path=input_path, apply_data_fn=_apply_detection_data)
                    try:
                        checkpointed = mark_dinov3_sequence_incomplete(
                            pending, save_batch_fn=safe_save_batch, **kwargs)
                    except Exception:
                        logger.warning("Cannot persist partial mixed-media results; retaining them in task state", exc_info=True)
                        checkpointed = mark_dinov3_sequence_incomplete(pending, **kwargs)
                    by_key = {_path_key(item.path): item for item in checkpointed}
                    return [by_key.get(_path_key(item.path), item) for item in current_results]
                photo_items = [
                    item
                    for item in current_results
                    if _path_key(item.path) in photo_file_keys
                    and _path_key(item.path) not in preserved_manual_keys
                ]
                if (
                    not is_dinov3_job
                    or detector is None
                    or not photo_items
                    or all(
                        item.error
                        or (item.detection_data or {}).get("sequence_completed") is True
                        for item in photo_items
                    )
                ):
                    return current_results
                from system.dinov3.processor import (
                    finalize_photo_job,
                    mark_dinov3_sequence_incomplete,
                )

                photo_total = active_photo_count()
                try:
                    checkpointed = finalize_photo_job(
                        detector,
                        photo_items,
                        input_path,
                        is_cancelled=None,
                        save_batch_fn=safe_save_batch,
                        apply_data_fn=_apply_detection_data,
                        complete_sequence=False,
                        incomplete_reason=reason,
                        total_photos=photo_total,
                    )
                    logger.info(
                        "DINOv3 cancellation checkpoint completed: job_id=%s photos=%d reason=%s",
                        job_id,
                        len(checkpointed),
                        reason,
                    )
                except Exception as exc:  # noqa: BLE001 - retain pending state on cleanup failure
                    logger.warning(
                        "DINOv3 cancellation checkpoint failed; retaining pending state: "
                        "job_id=%s error=%s",
                        job_id,
                        exc,
                    )
                    try:
                        checkpointed = mark_dinov3_sequence_incomplete(
                            photo_items,
                            reason=reason,
                            status="partial",
                            processed_count=len(photo_items),
                            total_count=photo_total,
                            input_path=input_path,
                            save_batch_fn=safe_save_batch,
                            apply_data_fn=_apply_detection_data,
                        )
                    except Exception as mark_exc:  # noqa: BLE001 - state checkpoint still must be safe
                        logger.warning(
                            "DINOv3 pending-state persistence failed; checkpointing in job state only: "
                            "job_id=%s error=%s",
                            job_id,
                            mark_exc,
                        )
                        checkpointed = mark_dinov3_sequence_incomplete(
                            photo_items,
                            reason=reason,
                            status="partial",
                            processed_count=len(photo_items),
                            total_count=photo_total,
                            apply_data_fn=_apply_detection_data,
                        )
                checkpointed_by_key = {
                    _path_key(item.path): item for item in checkpointed
                }
                return [
                    checkpointed_by_key.get(_path_key(item.path), item)
                    for item in current_results
                ]

            def progress_metrics(current_processed: int) -> dict[str, object]:
                now = time.monotonic()
                elapsed = max(0.0, now - job_started_at)
                speed_elapsed = max(0.0, now - speed_started_at)
                completed_for_speed = max(
                    0,
                    current_processed - speed_start_processed,
                )
                speed = (
                    completed_for_speed / speed_elapsed
                    if speed_elapsed > 0
                    else 0.0
                )
                remaining = max(0, total_files - current_processed)
                remaining_seconds = remaining / speed if speed > 0 else None
                return {
                    "elapsed_seconds": elapsed,
                    "speed": speed,
                    "remaining_seconds": remaining_seconds,
                }

            def reset_speed_metrics(current_processed: int) -> None:
                nonlocal speed_started_at, speed_start_processed
                speed_started_at = time.monotonic()
                speed_start_processed = current_processed

            def existing_paths(paths: Iterable[Path]) -> list[Path]:
                nonlocal total_files
                existing: list[Path] = []
                removed = 0
                for path in paths:
                    if _checked_media_file(path):
                        existing.append(path)
                        continue
                    key = _path_key(path)
                    if key in missing_file_keys:
                        continue
                    missing_file_keys.add(key)
                    removed += 1
                    logger.info("Skipping deleted input file: %s", path)
                if removed:
                    total_files = max(processed, total_files - removed)
                    publish_results(
                        replace=True,
                        persist=False,
                        total=total_files,
                        processed=min(processed, total_files),
                        **progress_metrics(min(processed, total_files)),
                        message=f"已跳过 {len(missing_file_keys)} 个已删除文件",
                    )
                return existing

            publish_results(
                replace=True,
                state=JobState.RUNNING,
                total=total_files,
                processed=processed,
                **progress_metrics(processed),
                message=(
                    f"已跳过 {len(preserved_manual_items)} 个已有人工标注文件，待处理 {len(remaining_files)} 个文件"
                    if preserved_manual_items
                    else f"继续任务：已完成 {processed}/{total_files}，剩余 {len(remaining_files)} 个文件"
                    if processed > 0
                    else f"预扫描发现 {total_files} 个支持的媒体文件"
                    if not request.options.enable_detection
                    else f"发现 {total_files} 个支持的媒体文件"
                ),
            )

            detection_index, _ = (
                load_media_indexes(
                    remaining_files, _candidate_detection_dbs_for_roots,
                    include_validation=False,
                )
                if request.options.enable_detection else ({}, {})
            )
            if request.options.enable_detection:
                detector = _load_detector(
                    request.options.model_path,
                    request.options.classification_model_path,
                    request.options.model_acceleration,
                )
                configure_detector(detector, request.options)
                classifier = getattr(detector, "dinov3_classifier", None)
                if getattr(classifier, "uses_partzoom", False) is True:
                    classifier.partzoom.set_precision(request.options.use_fp16)
                if restored_collector is not None:
                    from .false_positive_prebuild import ReviewPrebuilder

                    review_prebuilder = ReviewPrebuilder(lambda: self._is_cancelled(job_id))
                    restored_collector.review_prebuilder = review_prebuilder
                    detector._dinov3_collector = restored_collector
                logger.info(
                    "Batch detector ready: detection_model=%s classification_model=%s",
                    request.options.model_path or "",
                    request.options.classification_model_path or "",
                )

            if detector is None:
                last_progress_publish = time.monotonic()
                for path in remaining_files:
                    if self._is_cancelled(job_id):
                        mark_cancelled_results(results)
                        return
                    if not existing_paths([path]):
                        continue
                    item = _build_fast_metadata_item(path)
                    results.append(item)
                    processed += 1
                    media_label = "照片" if path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS else "视频"
                    now = time.monotonic()
                    if (
                        processed >= total_files
                        or now - last_progress_publish >= 0.2
                    ):
                        publish_results(
                            persist=False,
                            processed=processed,
                            **progress_metrics(processed),
                            message=f"正在预扫描{media_label} {processed}/{total_files}: {path.name}",
                        )
                        last_progress_publish = now
            else:
                image_files = [
                    path for path in remaining_files if path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
                ]
                video_files = [
                    path for path in remaining_files if path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
                ]
                inference_batcher = InferenceBatcher(request.options)
                if image_files and hasattr(detector, "_photo_memory_guard"):
                    detector._photo_memory_guard = inference_batcher.host_guard
                image_batches = prefetched_path_batches(
                    image_files, lambda: inference_batcher.batch_size,
                    getattr(detector, "preload_batch_data", None),
                    memory_guard=inference_batcher.host_guard,
                    check_cancelled=lambda: _raise_if_cancelled(lambda: self._is_cancelled(job_id)),
                )

                def take_preloaded(future):
                    if future is None:
                        return None
                    try:
                        return future.result()
                    except Exception as exc:
                        logger.warning("Image batch preload failed: %s", exc)
                        return None

                with closing(image_batches):
                    for batch_index, (original_batch, preload_future) in enumerate(image_batches):
                        if self._is_cancelled(job_id):
                            results = checkpoint_dinov3_cancellation(results)
                            mark_cancelled_results(results)
                            return
                        batch_started = time.perf_counter()
                        batch = existing_paths(original_batch)
                        metadata_paths = list(batch)
                        metadata_started = time.perf_counter()
                        batch_items: list[DetectionItem] = []
                        for path in batch:
                            item = _build_metadata_item(path)
                            db_detection_data = detection_index.get(str(path))
                            if db_detection_data:
                                item = _apply_detection_data(item, db_detection_data)
                            batch_items.append(item)
                        metadata_elapsed = time.perf_counter() - metadata_started

                        preload_wait_started = time.perf_counter()
                        preloaded_data = take_preloaded(preload_future)
                        preload_wait_elapsed = time.perf_counter() - preload_wait_started
                        batch = existing_paths(batch)
                        if batch != original_batch:
                            # Preloaded indices refer to the original batch.
                            # Reload the surviving paths so deleted files cannot
                            # remain processable merely because they were read ahead.
                            preloaded_data = None
                            surviving_items = {
                                path: item
                                for path, item in zip(metadata_paths, batch_items)
                            }
                            batch_items = [
                                surviving_items[path]
                                for path in batch
                                if path in surviving_items
                            ]
                        if not batch:
                            preloaded_data = None
                            preload_future = None
                            continue
                        detect_started = time.perf_counter()
                        source_stamps = {}
                        if dinov3_cache is not None:
                            for path in batch:
                                try:
                                    source_stamps[str(path)] = file_stamp(path)
                                except OSError:
                                    pass
                        try:
                            detected_items = _detect_image_batch(
                                detector, batch, batch_items, request, input_path,
                                preloaded_data=preloaded_data, inference_batcher=inference_batcher,
                                **({"defer_sequence": True} if joint_media else {}),
                            )
                            if dinov3_cache is not None:
                                dinov3_cache.save_batch(
                                    detected_items, detector._dinov3_collector, source_stamps,
                                )
                            if review_prebuilder is not None:
                                review_prebuilder.photos(detected_items, restored_collector)
                        finally:
                            preloaded_data = None
                            preload_future = None
                            release = getattr(detector, "release_batch_images", None)
                            if callable(release):
                                release()
                        detect_elapsed = time.perf_counter() - detect_started
                        logger.info(
                            (
                                "Image batch timing: index=%d size=%d "
                                "metadata=%.3fs preload_wait=%.3fs detect_save=%.3fs total=%.3fs"
                            ),
                            batch_index + 1,
                            len(batch),
                            metadata_elapsed,
                            preload_wait_elapsed,
                            detect_elapsed,
                            time.perf_counter() - batch_started,
                        )
                        results.extend(detected_items)
                        processed += len(detected_items)
                        if self._is_cancelled(job_id):
                            results = checkpoint_dinov3_cancellation(results)
                            mark_cancelled_results(results)
                            return
                        last_path = batch[min(len(batch), len(detected_items)) - 1] if detected_items else batch[-1]
                        publish_results(
                            persist=False,
                            processed=processed,
                            **progress_metrics(processed),
                            message=(
                                f"正在批处理照片 {processed}/{total_files} "
                                f"(batch={len(batch)}): {last_path.name}"
                            ),
                        )
                if is_dinov3_job and not joint_media:
                    if self._is_cancelled(job_id):
                        results = checkpoint_dinov3_cancellation(results)
                        mark_cancelled_results(results)
                        return
                    from system.dinov3.processor import (
                        ensure_dinov3_sequences_completed,
                        finalize_photo_job,
                    )
                    # Restore input order, including photos inferred after a
                    # cache miss, so sequence outputs match an uninterrupted run.
                    results.sort(key=lambda item: result_order.get(_path_key(item.path), len(files)))
                    photo_results = [
                        item for item in results if _path_key(item.path) in photo_file_keys
                    ]
                    video_results = [
                        item for item in results if _path_key(item.path) in video_file_keys
                    ]
                    if photo_results:
                        last_sequence_publish = 0.0
                        last_sequence_stage = None

                        def sequence_progress(stage, done, total):
                            nonlocal last_sequence_publish, last_sequence_stage
                            now = time.monotonic()
                            if stage != last_sequence_stage or done == total or now - last_sequence_publish >= 0.2:
                                suffix = f" {done}/{total}" if total else ""
                                self._mutate_job(
                                    job_id, persist=False,
                                    sequence_stage=stage, sequence_processed=done, sequence_total=total,
                                    message=f"{joint_model_name}序列汇总：{stage}{suffix}",
                                    elapsed_seconds=max(0.0, now - job_started_at),
                                    speed=0.0, remaining_seconds=None,
                                )
                                last_sequence_stage, last_sequence_publish = stage, now

                        photo_results = finalize_photo_job(
                            detector, photo_results, input_path,
                            is_cancelled=lambda: self._is_cancelled(job_id),
                            save_batch_fn=safe_save_batch,
                            apply_data_fn=_apply_detection_data,
                            complete_sequence=True,
                            total_photos=active_photo_count(),
                            job_id=job_id,
                            progress_fn=sequence_progress,
                        )
                        results = sorted(
                            [*preserved_manual_items, *photo_results, *video_results],
                            key=lambda item: result_order.get(_path_key(item.path), len(files)),
                        )
                        if self._is_cancelled(job_id):
                            results = checkpoint_dinov3_cancellation(results)
                            mark_cancelled_results(results)
                            return
                        ensure_dinov3_sequences_completed([
                            item for item in results
                            if _path_key(item.path) not in preserved_manual_keys
                        ])
                        publish_results(
                            replace=True, persist=False, sequence_stage=None,
                            sequence_processed=0, sequence_total=0, message=f"{joint_model_name}完整序列判定完成",
                        )
                    elif video_results:
                        ensure_dinov3_sequences_completed([
                            item for item in results
                            if _path_key(item.path) not in preserved_manual_keys
                        ])
                video_files = existing_paths(video_files)
                if video_files:
                    reset_speed_metrics(processed)
                    publish_results(
                        replace=True,
                        persist=False,
                        processed=processed,
                        **progress_metrics(processed),
                        message=f"正在准备处理视频 0/{len(video_files)}",
                    )
                    logger.info(
                        (
                            "Progress speed baseline reset for video phase: "
                            "job_id=%s processed=%d remaining_videos=%d"
                        ),
                        job_id,
                        processed,
                        len(video_files),
                    )

                if video_files and request.options.video_mode == "fast":
                    last_video_publish = 0.0

                    def build_video_item(path):
                        item = _build_metadata_item(path)
                        data = detection_index.get(str(path))
                        if data and item.detection_data.get("capture_time") is not None:
                            data = {**data, "capture_time": item.detection_data["capture_time"]}
                        return _apply_detection_data(item, data) if data else item

                    def video_completed(index, item):
                        nonlocal processed, last_video_publish
                        if not existing_paths([video_files[index]]):
                            return
                        results.append(item)
                        processed += 1
                        now = time.monotonic()
                        if processed < total_files and now - last_video_publish < 0.2:
                            return
                        last_video_publish = now
                        publish_results(
                            persist=False, processed=processed,
                            **progress_metrics(processed),
                            message=f"正在快速处理视频 {processed}/{total_files}: {item.filename}",
                        )

                    base_results = list(results)

                    def collect_video_features(index, item, frames, info):
                        from system.dinov3.job_cache import file_stamp
                        data = _build_fast_video_detection_data(
                            detector, Path(item.path), info,
                            [(order, frame_index, frame_data) for order, frame_index, frame_data, _ in frames],
                        )
                        data.update(capture_time=item.detection_data.get("capture_time"),
                                    sequence_completed=False, sequence_pending=True, sequence_status="pending")
                        if item.detection_data.get("burst_group_id") is not None:
                            data["burst_group_id"] = item.detection_data["burst_group_id"]
                        pending = _apply_detection_data(item, data)
                        stamp = info.get("source_stamp") or file_stamp(item.path)
                        info = {**info, "source_stamp": stamp}
                        if not video_feature_cache.save(pending, frames, info, stamp):
                            raise RuntimeError("视频采样特征不完整或源文件已变化，无法加入联合序列")
                        if review_prebuilder is not None:
                            review_prebuilder.video(Path(item.path), data, stamp)
                        video_sequences[str(item.path)] = (pending, frames, info)
                        return pending

                    detected_items = _detect_video_fast_batch(
                        detector, video_files, _LazyVideoItems(video_files, build_video_item),
                        request, input_path,
                        cancelled=lambda: self._is_cancelled(job_id),
                        inference_batcher=inference_batcher,
                        on_item_ready=video_completed,
                        **({"on_video_features": collect_video_features} if joint_media else {}),
                        **({"result_signature": video_signature} if joint_media else {}),
                    )
                    # Preserve input order in the final export; progress is
                    # published as each video is saved, regardless of decode order.
                    results = sorted(
                        [
                            *base_results,
                            *[
                                item
                                for item in detected_items
                                if _path_key(item.path) not in missing_file_keys
                            ],
                        ],
                        key=lambda item: result_order.get(_path_key(item.path), len(files)),
                    )
                    if self._is_cancelled(job_id):
                        mark_cancelled_results(results)
                        return
                    if is_dinov3_job and not joint_media:
                        from system.dinov3.processor import ensure_dinov3_sequences_completed

                        ensure_dinov3_sequences_completed([
                            item
                            for item in results
                            if _path_key(item.path) not in preserved_manual_keys
                            and not (item.error and _path_key(item.path) in video_file_keys)
                        ])
                elif video_files:
                    video_items: list[DetectionItem] = []
                    for path in video_files:
                        item = _build_metadata_item(path)
                        db_detection_data = detection_index.get(str(path))
                        if db_detection_data:
                            item = _apply_detection_data(item, db_detection_data)
                        video_items.append(item)

                    # TGEF keeps both the detector and the feature encoder on the device.
                    video_worker_count = 1 if is_dinov3_job else _tracked_video_worker_count(len(video_files))
                    if video_worker_count <= 1:
                        for path, item in zip(video_files, video_items):
                            if self._is_cancelled(job_id):
                                mark_cancelled_results(results)
                                return
                            if not existing_paths([path]):
                                continue

                            item = _detect_video(
                                detector,
                                path,
                                item,
                                request,
                                input_path,
                                cancelled=lambda: self._is_cancelled(job_id),
                            )
                            if self._is_cancelled(job_id):
                                mark_cancelled_results(results)
                                return
                            results.append(item)
                            processed += 1
                            publish_results(
                                processed=processed,
                                **progress_metrics(processed),
                                message=f"正在处理视频 {processed}/{total_files}: {path.name}",
                            )
                    else:
                        logger.info(
                            "Tracked video parallel workers: videos=%d workers=%d",
                            len(video_files),
                            video_worker_count,
                        )
                        base_result_count = len(results)
                        completed_video_indices: list[int] = []
                        worker_state = threading.local()
                        primary_detector_lock = threading.Lock()
                        primary_detector_available = True

                        def detector_for_worker():
                            nonlocal primary_detector_available
                            worker_detector = getattr(worker_state, "detector", None)
                            if worker_detector is not None:
                                return worker_detector
                            with primary_detector_lock:
                                if primary_detector_available:
                                    primary_detector_available = False
                                    worker_state.detector = detector
                                    return detector
                            worker_detector = _load_detector(
                                request.options.model_path,
                                request.options.classification_model_path,
                                request.options.model_acceleration,
                            )
                            configure_detector(worker_detector, request.options)
                            worker_state.detector = worker_detector
                            return worker_detector

                        def detect_one_video(video_index: int) -> tuple[int, DetectionItem]:
                            _raise_if_cancelled(lambda: self._is_cancelled(job_id))
                            path = video_files[video_index]
                            if not _checked_media_file(path):
                                raise FileNotFoundError(f"文件已删除: {path}")
                            item = video_items[video_index]
                            detected_item = _detect_video(
                                detector_for_worker(),
                                path,
                                item,
                                request,
                                input_path,
                                cancelled=lambda: self._is_cancelled(job_id),
                            )
                            return video_index, detected_item

                        with ThreadPoolExecutor(
                            max_workers=video_worker_count,
                            thread_name_prefix="neri-video",
                        ) as video_executor:
                            future_to_index = {
                                video_executor.submit(detect_one_video, index): index
                                for index in range(len(video_files))
                            }
                            for future in as_completed(future_to_index):
                                if self._is_cancelled(job_id):
                                    mark_cancelled_results(results)
                                    return
                                video_index = future_to_index[future]
                                try:
                                    completed_index, item = future.result()
                                except (MediaStorageError, ManualAnnotationConflict):
                                    raise
                                except Exception as exc:
                                    if self._is_cancelled(job_id):
                                        mark_cancelled_results(results)
                                        return
                                    completed_index = video_index
                                    if not video_files[completed_index].is_file():
                                        existing_paths(
                                            [video_files[completed_index]]
                                        )
                                        continue
                                    item = video_items[completed_index].model_copy(
                                        update={"error": f"视频检测失败: {exc}"}
                                    )
                                insert_earlier = bool(
                                    completed_video_indices and completed_index < completed_video_indices[-1]
                                )
                                if insert_earlier:
                                    position = bisect_left(completed_video_indices, completed_index)
                                    completed_video_indices.insert(position, completed_index)
                                    results.insert(base_result_count + position, item)
                                else:
                                    completed_video_indices.append(completed_index)
                                    results.append(item)
                                processed += 1
                                publish_results(
                                    replace=insert_earlier,
                                    processed=processed,
                                    **progress_metrics(processed),
                                    message=(
                                        f"正在并发处理视频 {processed}/{total_files} "
                                        f"(workers={video_worker_count}): "
                                        f"{video_files[completed_index].name}"
                                    ),
                                )
                        _clear_torch_runtime_cache()

            if joint_media and detector is not None:
                existing_paths([Path(item.path) for item in results])
                from system.dinov3.mixed_media import finalize_mixed_media_job
                from system.dinov3.processor import ensure_dinov3_sequences_completed

                def media_progress(stage, done, total):
                    self._mutate_job(job_id, persist=False, sequence_stage=stage,
                                     sequence_processed=done, sequence_total=total,
                                     message=f"{joint_model_name}轨迹与时间上下文汇总：{stage} {done}/{total}")

                active_results = [
                    item for item in results if _path_key(item.path) not in preserved_manual_keys
                ]
                finalized_active = finalize_mixed_media_job(
                    detector, active_results, input_path, video_sequences=video_sequences,
                    is_cancelled=lambda: self._is_cancelled(job_id),
                    save_batch_fn=safe_save_batch, apply_data_fn=_apply_detection_data,
                    build_video_data_fn=lambda path, info, frames: _build_fast_video_detection_data(
                        detector, path, info, frames), progress_fn=media_progress, job_id=job_id,
                    burst_settings=burst_settings,
                )
                results = sorted(
                    [*preserved_manual_items, *finalized_active],
                    key=lambda item: result_order.get(_path_key(item.path), len(files)),
                )
                if not self._is_cancelled(job_id):
                    ensure_dinov3_sequences_completed([item for item in finalized_active if not item.error])
                    publish_results(replace=True, persist=False, sequence_stage=None,
                                    sequence_processed=0, sequence_total=0)
            if self._is_cancelled(job_id):
                if joint_media:
                    results = checkpoint_dinov3_cancellation(results)
                mark_cancelled_results(results)
                return
            results = [
                item
                for item in results
                if item.path and _checked_media_file(Path(item.path))
            ]
            total_files = len(results)
            if self._is_cancelled(job_id):
                mark_cancelled_results(results)
                return
            successful_results = [item for item in results if not item.error]
            if successful_results and request.options.enable_detection:
                last_review_update = time.monotonic()

                def review_progress(phase, done, total, _fraction):
                    nonlocal last_review_update
                    now = time.monotonic()
                    if now - last_review_update >= 0.3:
                        self._mutate_job(job_id, persist=False, message=f"{phase} {done}/{total}")
                        last_review_update = now

                if review_prebuilder is not None:
                    self._mutate_job(job_id, persist=False, message="正在准备相似框特征和空间索引")
                    review_prebuilder.finish(
                        (
                            Path(item.path)
                            for item in successful_results
                            if _path_key(item.path) not in preserved_manual_keys
                        ),
                        review_progress,
                    )
                try:
                    results = _fixed_review_results(
                        results, cancelled=lambda: self._is_cancelled(job_id),
                        progress=review_progress,
                    )
                except Exception:
                    if not self._is_cancelled(job_id):
                        logger.warning("Fixed-background review unavailable for job %s", job_id, exc_info=True)
                if self._is_cancelled(job_id):
                    self._mark_cancelled(job_id, results)
                    return
            failed_count = len(results) - len(successful_results)
            exported_path = _export_job_results(
                request.output_dir, successful_results,
            )
            message = "预扫描完成" if not request.options.enable_detection else "处理完成"
            if preserved_manual_items:
                skipped = sum(_path_key(item.path) in preserved_manual_keys for item in results)
                if skipped:
                    message += f"，已跳过 {skipped} 个已有人工标注文件"
            if request.options.enable_detection and (used := backend_summary(successful_results)):
                message += f"，探测后端 {used}"
            if failed_count:
                message += f"，{failed_count} 个文件失败"
            if exported_path is not None:
                message += f"，结果已导出到 {exported_path}"
            all_failed = bool(results) and not successful_results
            if all_failed:
                message = f"处理失败，{failed_count} 个文件失败"
            self._mutate_job(
                job_id,
                state=JobState.FAILED if all_failed else JobState.COMPLETED,
                total=total_files,
                processed=total_files,
                results=results,
                **progress_metrics(total_files),
                message=message,
                failed_count=failed_count,
                error=(f"全部文件处理失败。首个错误：{results[0].error}" if all_failed else None),
            )
            logger.info(
                "Batch job completed: job_id=%s processed=%d exported=%s elapsed=%.3fs",
                job_id,
                total_files,
                exported_path or "",
                time.monotonic() - job_started_at,
            )
        except Exception as exc:  # noqa: BLE001 - converted to an API-visible job failure
            logger.exception("Batch job failed: job_id=%s error=%s", job_id, exc)
            if self._is_cancelled(job_id):
                if joint_media:
                    try:
                        results = checkpoint_dinov3_cancellation(results)
                    except Exception:
                        logger.warning("Cannot checkpoint partial mixed-media results", exc_info=True)
                mark_cancelled_results(results)
            else:
                if isinstance(exc, OSError):
                    exc = MediaStorageError(
                        exc.filename or _request_input_label(request), "访问任务文件", exc,
                    )
                message = (
                    "存储访问失败，恢复访问后可继续任务"
                    if isinstance(exc, MediaStorageError) else "处理失败"
                )
                if isinstance(exc, ManualAnnotationConflict):
                    message = "人工标注已更新，本批未保存"
                if isinstance(exc, HostMemoryPressure):
                    message = "内存不足，释放内存后可继续任务"
                # UI updates are throttled; completed local results may be newer
                # than the last published snapshot when a later file fails.
                self._mutate_job(
                    job_id, state=JobState.FAILED, error=str(exc), message=message,
                    results=results, processed=len(results),
                )
        finally:
            if restored_collector is not None:
                restored_collector.review_prebuilder = None
                try:
                    restored_collector.release_photo_sources()
                except Exception:
                    logger.warning("Photo collector cleanup failed", exc_info=True)
            if review_prebuilder is not None:
                review_prebuilder.close()
            if detector is not None:
                engine = getattr(detector, "_neri_video_engine", None)
                if engine is not None and callable(getattr(engine, "close", None)):
                    try:
                        engine.close()
                    except Exception as exc:  # noqa: BLE001 - cleanup should not mask job status
                        logger.warning("Video engine cleanup failed: %s", exc)
                if hasattr(detector, "_neri_video_engine"):
                    detector._neri_video_engine = None
                runtime = getattr(detector, "dino_runtime", None)
                if runtime is not None:
                    try:
                        runtime.close()
                    except Exception as exc:  # noqa: BLE001 - cleanup should not mask job status
                        logger.warning("DINOv3 runtime cleanup failed: %s", exc)
                if callable(getattr(detector, "close", None)):
                    try:
                        detector.close()
                    except Exception as exc:  # noqa: BLE001 - cleanup should not mask job status
                        logger.warning("Detector close failed: %s", exc)
                if hasattr(detector, "cleanup_runtime_cache"):
                    try:
                        detector.cleanup_runtime_cache(clear_cuda_cache=False)
                    except Exception as exc:  # noqa: BLE001 - cleanup should not mask job status
                        logger.warning("Detector cleanup failed: %s", exc)
            if isinstance(video_sequences, dict):
                video_sequences.clear()
            if isinstance(detection_index, dict):
                detection_index.clear()
            detection_index = None
            restored_collector = None
            review_prebuilder = None
            active_results = None
            detector = None
            with self._lock:
                cache_job = self._jobs.get(job_id)
                remove_features = job_id in self._deleted_jobs or (
                    cache_job is not None and cache_job.state == JobState.COMPLETED
                )
            if dinov3_cache is not None and remove_features:
                try:
                    dinov3_cache.remove(job_state_path(), job_id)
                except OSError:
                    logger.warning("Cannot remove completed DINOv3 features: %s", job_id, exc_info=True)
            if video_feature_cache is not None and remove_features:
                try:
                    video_feature_cache.remove(job_state_path(), job_id)
                except OSError:
                    logger.warning("Cannot remove completed DINOv3 video features: %s", job_id, exc_info=True)
            final_job: JobSummary | None = None
            with self._lock:
                self._active_job_ids.discard(job_id)
                final_job = self._jobs.get(job_id)
                self._save_state_unlocked()
            if final_job is not None:
                logger.info(
                    (
                        "Batch job closed: job_id=%s state=%s "
                        "processed=%d/%d elapsed=%.3fs"
                    ),
                    job_id,
                    final_job.state.value,
                    final_job.processed,
                    final_job.total,
                    final_job.elapsed_seconds,
                )
                with self._lock:
                    if (
                        job_id in self._jobs
                        and job_id not in self._active_job_ids
                        and job_id not in self._unloaded_job_ids
                        and self._jobs[job_id].state in {
                            JobState.COMPLETED,
                            JobState.CANCELLED,
                            JobState.FAILED,
                        }
                    ):
                        self._touch_hydrated_unlocked(job_id)
            results = None
            initial_results = None
            final_job = None
            _clear_torch_runtime_cache()
            if batch_log_session is not None:
                logger.info("Batch log saved: %s", batch_log_session.path)
                batch_log_session.close()

    def _cancel_dehydrate_timer_unlocked(self) -> None:
        timer = self._dehydrate_timer
        self._dehydrate_timer = None
        if timer is not None:
            timer.cancel()

    def _dehydrate_job_unlocked(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if (
            job is None
            or job_id in self._active_job_ids
            or job_id in self._unloaded_job_ids
            or job.state not in {JobState.COMPLETED, JobState.CANCELLED, JobState.FAILED}
        ):
            self._hydrated_order.pop(job_id, None)
            return False
        if not self._state_store.can_dehydrate_results(job_id, job.results):
            return False
        self._jobs[job_id] = job.model_copy(update={"results": []})
        self._unloaded_job_ids.add(job_id)
        self._hydrated_order.pop(job_id, None)
        self._state_store.forget_results(job_id)
        return True

    def _schedule_dehydrate_unlocked(self) -> None:
        if self._dehydrate_timer is not None or not self._hydrated_order:
            return
        oldest_expiry = next(iter(self._hydrated_order.values()))
        delay = max(0.0, oldest_expiry - time.monotonic())
        timer = threading.Timer(delay, self._prune_hydrated_jobs)
        timer.daemon = True
        self._dehydrate_timer = timer
        timer.start()

    def _touch_hydrated_unlocked(self, job_id: str) -> None:
        now = time.monotonic()
        self._hydrated_order[job_id] = now + self._HYDRATED_JOB_IDLE_SECONDS
        self._hydrated_order.move_to_end(job_id)
        if len(self._hydrated_order) > self._MAX_HYDRATED_INACTIVE_JOBS:
            for candidate in list(self._hydrated_order):
                if len(self._hydrated_order) <= self._MAX_HYDRATED_INACTIVE_JOBS:
                    break
                if candidate == job_id:
                    continue
                self._dehydrate_job_unlocked(candidate)
        self._schedule_dehydrate_unlocked()

    def _prune_hydrated_jobs(self) -> None:
        dehydrated = False
        with self._lock:
            self._dehydrate_timer = None
            now = time.monotonic()
            for job_id, expires_at in list(self._hydrated_order.items()):
                if expires_at > now:
                    continue
                if self._dehydrate_job_unlocked(job_id):
                    dehydrated = True
            self._schedule_dehydrate_unlocked()
        if dehydrated:
            gc.collect()

    @contextmanager
    def _locked_with_results(self, job_id: str):
        """Keep a loaded job resident until the caller finishes its snapshot or edit."""
        with self._lock:
            if job_id not in self._unloaded_job_ids:
                yield
                return

        # Serialize historical reads, but allow live jobs and summary polling
        # to proceed during SQLite I/O. Recheck after waiting for another reader.
        with self._history_load_lock:
            with self._lock:
                if job_id not in self._unloaded_job_ids:
                    yield
                    return
            try:
                results = [DetectionItem(**raw) for raw in self._state_store.load_results(job_id)]
            except Exception:
                with self._lock:
                    if job_id in self._unloaded_job_ids:
                        raise
                results = None

            with self._lock:
                if job_id in self._unloaded_job_ids:
                    job = self._jobs[job_id]
                    self._jobs[job_id] = job.model_copy(update={"results": results})
                    self._state_store.remember_results(job_id, results)
                    self._unloaded_job_ids.remove(job_id)
                    self._touch_hydrated_unlocked(job_id)
                yield

    def _should_checkpoint_detection_progress(
        self,
        job_id: str,
        current: JobSummary,
        changes: dict[str, object],
    ) -> bool:
        if "processed" not in changes:
            return False
        try:
            next_processed = int(changes["processed"])
        except (TypeError, ValueError):
            return False
        request = self._job_requests.get(job_id)
        return bool(
            request is not None
            and request.options.enable_detection
            and next_processed > current.processed
        )

    def _defer_checkpoint(self, progress_job_id: str | None) -> None:
        try:
            self._unloaded_job_ids.intersection_update(self._jobs)
            snapshot = self._state_store.capture(
                self._jobs, self._job_requests, unloaded_job_ids=self._unloaded_job_ids,
                append_only_result_lists=True,
            )
        except Exception:
            logger.warning("Failed to capture job progress", exc_info=True)
            return

        if progress_job_id is not None:
            checkpoint_at = time.monotonic()
            self._resume_checkpoint_at[progress_job_id] = checkpoint_at

        def write_checkpoint():
            try:
                self._state_store.save_snapshot(snapshot)
            except Exception:
                if progress_job_id is not None:
                    with self._checkpoint_lock:
                        if self._resume_checkpoint_at.get(progress_job_id) == checkpoint_at:
                            self._resume_checkpoint_at.pop(progress_job_id, None)
                logger.warning("Failed to checkpoint job progress", exc_info=True)
            else:
                if progress_job_id is not None:
                    with self._checkpoint_lock:
                        if self._resume_checkpoint_at.get(progress_job_id) == checkpoint_at:
                            self._resume_checkpoint_at[progress_job_id] = time.monotonic()

        self._checkpoint_lock.defer(write_checkpoint)

    def _remove_photo_features(self, job_ids) -> None:
        from system.dinov3.job_cache import DinoV3JobCache
        from system.dinov3.media_cache import DinoV3VideoCache

        for job_id in job_ids:
            try:
                DinoV3JobCache.remove(job_state_path(), job_id)
                DinoV3VideoCache.remove(job_state_path(), job_id)
            except OSError:
                logger.warning("Cannot remove DINOv3 features: %s", job_id, exc_info=True)


def _load_detection_index(
    search_roots: list[Path],
    *,
    recursive: bool = True,
    filenames: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    databases = _candidate_detection_dbs_for_roots(search_roots, recursive=recursive)
    if filenames is not None:
        return load_detection_index_for_filenames(databases, set(filenames))
    index: dict[str, dict[str, Any]] = {}
    for db_path in databases:
        try:
            with closing(sqlite3.connect(str(db_path))) as conn:
                rows = conn.execute(
                    "SELECT base_name, image_filename, detection_json FROM detections"
                ).fetchall()
            for base_name, _image_filename, detection_json in rows:
                if base_name in index:
                    continue
                data = json.loads(detection_json)
                if isinstance(data, dict):
                    index[str(base_name)] = data
        except Exception:
            continue
    return index


def _load_validation_index(
    search_roots: list[Path],
    *,
    recursive: bool = True,
    filenames: set[str] | None = None,
) -> dict[str, bool]:
    databases = _candidate_detection_dbs_for_roots(search_roots, recursive=recursive)
    if filenames is not None:
        return load_validation_index_for_filenames(databases, set(filenames))
    index: dict[str, bool] = {}
    for db_path in databases:
        try:
            with closing(sqlite3.connect(str(db_path))) as conn:
                rows = conn.execute(
                    "SELECT image_filename, is_validated FROM validation"
                ).fetchall()
            for image_filename, is_validated in rows:
                key = str(image_filename)
                if key not in index:
                    index[key] = bool(is_validated)
        except Exception:
            continue
    return index
