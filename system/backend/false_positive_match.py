"""Independent matching for burst review and camera false-positive rules."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from functools import lru_cache
from threading import Lock
import base64
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
import hashlib
import math
import os
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np
from PIL import Image
from .semantics import BATCH_REVIEW_SOURCES, FALSE_POSITIVE_UNKNOWN as _UNKNOWN_SPECIES


_BOX_LIST_KEYS = ("检测框", "detections", "boxes", "objects")
_BBOX_KEYS = ("边界框", "bbox", "box", "xyxy")
_XYWH_KEYS = ("bbox_xywh", "xywh")
_SPECIES_KEYS = ("物种", "species")
_TARGET_FEATURE_KEYS = (
    "raw_embedding",
    "embedding",
    "feature",
    "features",
    "dino_embedding",
    "dinov3_embedding",
    "dino_features",
    "dinov3_features",
    "dino_feature",
    "dinov3_feature",
    "dino_vector",
    "dinov3_vector",
    "raw_feature",
    "embedding_vector",
    "feature_vector",
    "box_embedding",
    "box_feature",
    "appearance_embedding",
    "appearance_feature",
    "crop_embedding",
    "crop_feature",
    "visual_embedding",
    "特征",
    "特征向量",
)
_BACKGROUND_FEATURE_KEYS = (
    "background_embedding",
    "background_feature",
    "background_vector",
    "bg_embedding",
    "bg_feature",
    "bg_vector",
    "context_embedding",
    "scene_embedding",
    "scene_feature",
    "背景特征",
)
_TARGET_CONTAINERS = (
    "box_embeddings",
    "crop_embeddings",
    "raw_embeddings",
    "embeddings",
    "raw_embedding",
    "embedding",
    "dino_embeddings",
    "dinov3_embeddings",
    "dino_embedding",
    "dinov3_embedding",
    "box_features",
    "crop_features",
    "features",
    "embedding_by_box",
    "appearance_embeddings",
)
_BACKGROUND_CONTAINERS = (
    "background_embeddings",
    "background_features",
    "background_embedding",
    "bg_embeddings",
    "context_embeddings",
)
_VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".m4v",
    ".avi",
    ".mkv",
    ".webm",
    ".mpg",
    ".mpeg",
    ".wmv",
    ".flv",
    ".ts",
}
_FRAME_SUFFIX_RE = re.compile(r"\.neri-frame-(\d+)$", re.IGNORECASE)
_HUMAN_FEEDBACK = {"confirmed", "image_label"}
_HUMAN_SOURCES = {
    "box_annotation",
    "image_annotation",
    *BATCH_REVIEW_SOURCES,
    "manual",
    "human",
}
_EVENT_GAP_SECONDS = 1800
_GRID_CELL = 0.10
_GRID_RADIUS_CELLS = 3
_MAX_IMAGE_SIDE = 192
_IMAGE_CACHE_LIMIT = 12
_VISUAL_CACHE_LIMIT = 4096
# Cache only compact descriptors across preview and export, never source pixels.
_visuals = OrderedDict()
_visual_lock = Lock()
_PREVIEW_SCAN_SUPERSEDED = "Preview scan superseded"


def _raise_if_cancelled(cancelled) -> None:
    if cancelled is not None and cancelled():
        raise RuntimeError(_PREVIEW_SCAN_SUPERSEDED)


def _reraise_superseded(error: Exception) -> None:
    if isinstance(error, RuntimeError) and str(error) == _PREVIEW_SCAN_SUPERSEDED:
        raise error


class _FileProgress:
    def __init__(self, callback, total: int):
        self._callback = callback
        self.total = max(0, int(total))
        self._last = -1
        self._emit(0)

    def _emit(self, done: int) -> None:
        if self._callback is None:
            return
        done = max(self._last, min(self.total, int(done)))
        if done == self._last:
            return
        self._last = done
        self._callback(done, self.total)

    def step(self, done: int, count: int, low: float, high: float) -> None:
        if self._callback is None or self.total <= 0:
            return
        ratio = min(1.0, max(0.0, float(done) / float(count))) if count else 1.0
        self._emit(min(self.total - 1, int(self.total * (low + (high - low) * ratio))))

    def stage(self, fraction: float) -> None:
        if self._callback is None or self.total <= 0:
            return
        self._emit(min(self.total - 1, int(self.total * max(0.0, min(1.0, fraction)))))

    def finish(self) -> None:
        self._emit(self.total)


def _reduce_photo(source):
    with Image.open(source) as opened:
        size = opened.size
        try:
            opened.draft("RGB", (_MAX_IMAGE_SIDE, _MAX_IMAGE_SIDE))
        except Exception as error:
            _reraise_superseded(error)
            pass
        image = opened.convert("RGB")
        image.thumbnail((_MAX_IMAGE_SIDE, _MAX_IMAGE_SIDE), Image.Resampling.BILINEAR)
        return size, np.asarray(image, dtype=np.uint8).copy()


def _reduce_frame(frame):
    import cv2

    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    image.thumbnail((_MAX_IMAGE_SIDE, _MAX_IMAGE_SIDE), Image.Resampling.BILINEAR)
    return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


@lru_cache(maxsize=32768)
def _photo_dimensions(path: Path, size: int, mtime_ns: int):
    with Image.open(path) as image:
        return int(image.width), int(image.height)

_CLUSTER_IOU = 0.20
_CLUSTER_DIST = 0.18
_CLUSTER_SCALE = 0.30
_STANDARD_POSITION_IOU = 0.22
_STANDARD_POSITION_DIST = 0.17
_STANDARD_POSITION_SCALE = 0.30
_HIGH_POSITION_STRICT_IOU = 0.40
_HIGH_POSITION_STRICT_DIST = 0.09
_HIGH_POSITION_STANDARD_IOU = 0.25
_HIGH_POSITION_STANDARD_DIST = 0.14
_HIGH_POSITION_STANDARD_SCALE = 0.35

_TARGET_FLOOR_FEATURE = 0.62
_TARGET_FLOOR_VISUAL = 0.68
_BACKGROUND_FLOOR_FEATURE = 0.60
_BACKGROUND_FLOOR_VISUAL = 0.65
_TARGET_HIGH_FEATURE_HIGH = 0.84
_TARGET_HIGH_FEATURE_STANDARD = 0.73
_TARGET_HIGH_VISUAL_HIGH = 0.91
_TARGET_HIGH_VISUAL_STANDARD = 0.81
_BACKGROUND_HIGH_FEATURE_HIGH = 0.82
_BACKGROUND_HIGH_FEATURE_STANDARD = 0.72
_BACKGROUND_HIGH_VISUAL_HIGH = 0.89
_BACKGROUND_HIGH_VISUAL_STANDARD = 0.78

_BURST_TARGET_CONFLICT_FEATURE = 0.30
_BURST_TARGET_CONFLICT_VISUAL = 0.28
_BURST_TARGET_MIN_FEATURE = 0.52
_BURST_TARGET_MIN_VISUAL = 0.48
_BURST_BACKGROUND_CONFLICT = 0.25
_CROSS_TARGET_FEATURE = 0.62
_CROSS_TARGET_VISUAL = 0.68
_CROSS_BACKGROUND_FEATURE = 0.60
_CROSS_BACKGROUND_VISUAL = 0.65
_BURST_IOU_FLOOR = 0.30
_CROSS_IOU_FLOOR = 0.25
_CROSS_MIN_AREA_RATIO = 1.0 / 3.0

_POSITIVE_VETO_FEATURE = 0.76
_POSITIVE_VETO_VISUAL = 0.82
_POSITIVE_RULE_CONFLICT_FEATURE = 0.80
_POSITIVE_RULE_CONFLICT_VISUAL = 0.87


def _path_key(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path))).replace("\\", "/")


def _text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _species(box: Mapping[str, Any]) -> str:
    for key in _SPECIES_KEYS:
        value = box.get(key)
        if value is not None:
            return _text(value)
    return ""


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, float(value)))


def _normalized_records(
    records: Mapping[Path, Mapping[str, Any]],
    *,
    cancelled=None,
) -> list[tuple[Path, Mapping[str, Any]]]:
    rows: list[tuple[Path, Mapping[str, Any]]] = []
    for raw_path, record in records.items():
        _raise_if_cancelled(cancelled)
        if not isinstance(record, Mapping):
            continue
        path = raw_path if isinstance(raw_path, Path) else Path(str(raw_path))
        rows.append((path, record))
    rows.sort(key=lambda item: (_path_key(item[0]), str(item[0])))
    return rows


def _record_box_entries(record: Mapping[str, Any]) -> list[tuple[int, Mapping[str, Any]]]:
    for key in _BOX_LIST_KEYS:
        boxes = record.get(key)
        if isinstance(boxes, list):
            return [(index, box) for index, box in enumerate(boxes) if isinstance(box, Mapping)]
    return []


def _manual_whole_image(record: Mapping[str, Any]) -> bool:
    annotation = record.get("image_annotation")
    if annotation:
        return True
    if _text(record.get("最低置信度")).lower() in {"人工校验", "manual", "human"}:
        return True
    status = _text(record.get("feedback_status")).lower()
    source = _text(record.get("label_source")).lower()
    if status in _HUMAN_FEEDBACK and source in _HUMAN_SOURCES:
        return True
    return False


def _whole_image_empty(record: Mapping[str, Any]) -> bool:
    annotation = record.get("image_annotation")
    if isinstance(annotation, Mapping):
        for key in ("species", "物种", "label"):
            if key in annotation and annotation.get(key) is not None:
                return _text(annotation.get(key)).casefold() in _UNKNOWN_SPECIES
    species_name = _text(record.get("物种名称") or record.get("物种")).casefold()
    if species_name in _UNKNOWN_SPECIES and _manual_whole_image(record):
        return True
    source = _text(record.get("label_source")).lower()
    status = _text(record.get("feedback_status")).lower()
    if source == "image_annotation" and status in _HUMAN_FEEDBACK:
        return species_name in _UNKNOWN_SPECIES
    return False


def _manual_box(box: Mapping[str, Any]) -> bool:
    if box.get("false_positive_protected") is True:
        return True
    if _text(box.get("feedback_status")).lower() in _HUMAN_FEEDBACK:
        return True
    if _text(box.get("label_source")).lower() in _HUMAN_SOURCES:
        return True
    if box.get("image_annotation_original") is not None:
        return True
    if box.get("learning_excluded") is True:
        return True
    return False


def _manual_positive_box(record: Mapping[str, Any], box: Mapping[str, Any]) -> bool:
    if box.get("false_positive_protected") is True:
        return True
    species = _species(box)
    if species.casefold() in _UNKNOWN_SPECIES:
        return False
    status = _text(box.get("feedback_status")).lower()
    source = _text(box.get("label_source")).lower()
    if source == "image_annotation":
        learning = record.get("learning_feedback")
        if isinstance(learning, Mapping) and _text(learning.get("status")) in {
            "count_exceeded",
            "multiple_species",
            "unknown_species",
            "invalid_count",
        }:
            return False
        return status in _HUMAN_FEEDBACK
    if source == "box_annotation":
        return status == "confirmed"
    if source in _HUMAN_SOURCES:
        return status in _HUMAN_FEEDBACK or source in BATCH_REVIEW_SOURCES or source in {"manual", "human"}
    return status in _HUMAN_FEEDBACK and source not in {"auto", "automatic", "model"}


def _explicit_empty_evidence(record: Mapping[str, Any], box: Mapping[str, Any]) -> bool:
    if _whole_image_empty(record):
        return False
    if _species(box) != "空":
        return False
    if _text(box.get("label_source")).lower() != "box_annotation":
        return False
    if _text(box.get("feedback_status")).lower() != "confirmed":
        return False
    for key in ("auto", "automatic", "is_auto", "automatic_false_positive"):
        if box.get(key) is True or record.get(key) is True:
            return False
    return True


def _feature_id_payload(path: Path, index: int, box: Mapping[str, Any]) -> str:
    observation = _text(box.get("observation_id"))
    if observation:
        return observation
    bbox: list[str] = []
    for value in _raw_bbox_values(box) or ():
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
            bbox.append(f"{float(value):.2f}")
        else:
            bbox.append("?")
    bbox_text = ",".join(bbox) if bbox else "-"
    return f"fpv1:{hashlib.sha256(f'{_path_key(path)}|{int(index)}|{bbox_text}'.encode('utf-8')).hexdigest()[:24]}"


def evidence_id(path: Path, index: int, box: dict) -> str:
    """Return a stable identifier for one persisted detection box."""
    box_mapping = box if isinstance(box, Mapping) else {}
    return _feature_id_payload(Path(path), int(index), box_mapping)


def _parse_time(value: Any) -> datetime | None:
    if isinstance(value, Mapping):
        for key in (
            "date_taken",
            "captured_at",
            "capture_time",
            "timestamp",
            "datetime",
            "onset_time",
            "拍摄日期对象",
            "拍摄日期",
        ):
            if key in value:
                parsed = _parse_time(value.get(key))
                if parsed is not None:
                    return parsed
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            return None
        number = float(value)
        if number > 1e11:
            number /= 1000.0
        if 1e8 <= number <= 5e9:
            try:
                return datetime.fromtimestamp(number, tz=timezone.utc)
            except (OverflowError, OSError, ValueError):
                return None
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "nan", "-1"}:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        try:
            return _parse_time(float(text))
        except ValueError:
            return None
    iso_text = text.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(iso_text)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except ValueError:
        pass
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y:%m:%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%d",
        "%Y%m%d_%H%M%S",
        "%Y%m%d-%H%M%S",
        "%Y%m%d_%H%M%S_%f",
        "%Y%m%d%H%M%S",
        "%a %b %d %H:%M:%S %Y",
    ):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _capture_time(path: Path, record: Mapping[str, Any], box: Mapping[str, Any]) -> datetime | None:
    for mapping in (box, record):
        for key in (
            "capture_time",
            "timestamp",
            "captured_at",
            "date_taken",
            "datetime",
            "onset_time",
            "拍摄日期对象",
            "拍摄日期",
        ):
            if key in mapping:
                value = mapping.get(key)
                if isinstance(value, Mapping) and value.get("timestamp_reliable") is False:
                    continue
                if mapping is record and mapping.get("timestamp_reliable") is False:
                    continue
                parsed = _parse_time(value)
                if parsed is not None:
                    return parsed
    return None


def _split_video_proxy(path: Path) -> tuple[Path, int | None, bool]:
    text = str(path)
    match = _FRAME_SUFFIX_RE.search(text)
    if match:
        return Path(text[: match.start()]), int(match.group(1)), True
    return path, None, False


def _is_video(path: Path, record: Mapping[str, Any]) -> bool:
    base, _, proxy = _split_video_proxy(path)
    if proxy or base.suffix.lower() in _VIDEO_EXTENSIONS:
        return True
    for key in ("media_type", "file_type", "type"):
        value = _text(record.get(key)).lower().lstrip(".")
        if "video" in value or f".{value}" in _VIDEO_EXTENSIONS:
            return True
    return bool(record.get("is_video") is True)


def _video_source(path: Path, record: Mapping[str, Any]) -> Path:
    base, _, _ = _split_video_proxy(path)
    if base.suffix.lower() in _VIDEO_EXTENSIONS:
        return base
    for key in ("video_path", "source_video", "source_path"):
        value = _text(record.get(key))
        if value and Path(value).suffix.lower() in _VIDEO_EXTENSIONS:
            return Path(value)
    return base


def _frame_index(path: Path, record: Mapping[str, Any], box: Mapping[str, Any]) -> int | None:
    _, proxy_index, _ = _split_video_proxy(path)
    if proxy_index is not None:
        return proxy_index
    for mapping in (box, record):
        for key in ("frame_index", "frame_idx", "frame"):
            value = mapping.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
            if isinstance(value, str) and value.strip().isdigit():
                return int(value.strip())
    return None


def _field_id(record: Mapping[str, Any], box: Mapping[str, Any], keys: tuple[str, ...]) -> str:
    for mapping in (box, record):
        for key in keys:
            value = mapping.get(key)
            if value is not None:
                text = str(value).strip()
                if text:
                    return text
    return ""


def _explicit_event_key(path: Path, record: Mapping[str, Any], box: Mapping[str, Any]) -> str:
    event_id = _field_id(record, box, ("event_id", "photo_event_id", "group_event_id"))
    if event_id:
        return f"event:{event_id}"
    burst_id = _field_id(record, box, ("empty_burst_id",))
    if burst_id:
        return f"empty_burst:{burst_id}"
    group_id = _field_id(record, box, ("burst_group_id", "group_id"))
    if group_id:
        return f"burst_group:{group_id}"
    if _is_video(path, record):
        return f"video:{_path_key(_video_source(path, record))}"
    return ""


@dataclass(frozen=True)
class _BoxRef:
    path: Path
    index: int
    box: Mapping[str, Any]
    record: Mapping[str, Any]


@dataclass(frozen=True)
class _Geometry:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)


@dataclass(frozen=True)
class _Spatial:
    iou: float
    center_dist: float
    scale: float
    score: float


@dataclass
class _Descriptors:
    feature: np.ndarray | None = None
    visual: np.ndarray | None = None
    background_feature: np.ndarray | None = None
    background_visual: np.ndarray | None = None


@dataclass
class _Evidence:
    ref: _BoxRef
    geom: _Geometry
    evidence_id: str
    event_key: str = ""
    event_reliable: bool = False
    timestamp: datetime | None = None


@dataclass
class _Positive:
    ref: _BoxRef
    geom: _Geometry


@dataclass
class _GeomCluster:
    members: list[_Evidence] = field(default_factory=list)
    sum_x1: float = 0.0
    sum_y1: float = 0.0
    sum_x2: float = 0.0
    sum_y2: float = 0.0

    @property
    def count(self) -> int:
        return len(self.members)

    @property
    def mean(self) -> _Geometry:
        if not self.members:
            return _Geometry(0.0, 0.0, 0.0, 0.0)
        count = float(len(self.members))
        return _Geometry(
            self.sum_x1 / count,
            self.sum_y1 / count,
            self.sum_x2 / count,
            self.sum_y2 / count,
        )

    def add(self, evidence: _Evidence) -> None:
        self.members.append(evidence)
        self.sum_x1 += evidence.geom.x1
        self.sum_y1 += evidence.geom.y1
        self.sum_x2 += evidence.geom.x2
        self.sum_y2 += evidence.geom.y2


@dataclass
class _Rule:
    rule_id: str
    level: str
    events: int
    score: float
    reason: str
    evidence: list[str]
    geom: _Geometry
    target_feature: np.ndarray | None
    target_visual: np.ndarray | None
    background_feature: np.ndarray | None
    background_visual: np.ndarray | None
    positive_conflict: bool = False
    related_evidence: list[str] = field(default_factory=list)

    def public(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "level": self.level,
            "events": int(self.events),
            "score": round(float(self.score), 4),
            "reason": self.reason,
            "evidence": list(self.evidence),
            "related_evidence": self.related_evidence,
            "prototype": {
                "bbox": [
                    round(float(self.geom.x1), 6),
                    round(float(self.geom.y1), 6),
                    round(float(self.geom.x2), 6),
                    round(float(self.geom.y2), 6),
                ],
                "target_feature": _serializable_vector(self.target_feature),
                "target_visual": _serializable_vector(self.target_visual),
                "background_feature": _serializable_vector(self.background_feature),
                "background_visual": _serializable_vector(self.background_visual),
            },
        }


def _serializable_vector(vector: np.ndarray | None) -> list[float] | None:
    if vector is None:
        return None
    return [round(float(value), 7) for value in vector.reshape(-1)]


def _raw_bbox_values(box: Mapping[str, Any]) -> list[float] | None:
    value: Any = None
    xywh = False
    for key in _BBOX_KEYS:
        if key in box and box[key] is not None:
            value = box[key]
            break
    if value is None:
        for key in _XYWH_KEYS:
            if key in box and box[key] is not None:
                value = box[key]
                xywh = True
                break
    if isinstance(value, Mapping):
        candidates = (
            ("x1", "y1", "x2", "y2"),
            ("left", "top", "right", "bottom"),
            ("xmin", "ymin", "xmax", "ymax"),
        )
        for keys in candidates:
            if all(key in value for key in keys):
                value = [value[key] for key in keys]
                break
        else:
            if all(key in value for key in ("x", "y", "width", "height")):
                value = [value["x"], value["y"], value["width"], value["height"]]
                xywh = True
            else:
                return None
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    try:
        numbers = [float(item) for item in value[:4]]
    except (TypeError, ValueError, OverflowError):
        return None
    if any(isinstance(item, bool) for item in value[:4]) or any(not math.isfinite(item) for item in numbers):
        return None
    if xywh:
        x, y, width, height = numbers
        numbers = [x, y, x + width, y + height]
    if numbers[2] < numbers[0]:
        numbers[0], numbers[2] = numbers[2], numbers[0]
    if numbers[3] < numbers[1]:
        numbers[1], numbers[3] = numbers[3], numbers[1]
    if numbers[2] <= numbers[0] or numbers[3] <= numbers[1]:
        return None
    return numbers


def _coerce_unit_vector(value: Any) -> np.ndarray | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Mapping):
        for key in ("embedding", "vector", "feature", "raw_embedding", "values", "data"):
            if key in value:
                result = _coerce_unit_vector(value.get(key))
                if result is not None:
                    return result
        return None
    if hasattr(value, "detach"):
        try:
            value = value.detach().cpu().numpy()
        except Exception as error:
            _reraise_superseded(error)
            return None
    elif hasattr(value, "tolist") and not isinstance(value, (str, bytes, list, tuple, np.ndarray)):
        try:
            value = value.tolist()
        except Exception as error:
            _reraise_superseded(error)
            return None
    if isinstance(value, memoryview):
        value = value.tobytes()
    if isinstance(value, (bytes, bytearray)):
        if len(value) < 16 or len(value) % 4:
            return None
        array = np.frombuffer(bytes(value), dtype="<f4").astype(np.float64)
    elif isinstance(value, str):
        return None
    else:
        try:
            array = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError):
            return None
    array = np.squeeze(array)
    if array.ndim == 0:
        return None
    if array.ndim == 2 and 1 in array.shape:
        array = array.reshape(-1)
    if array.ndim != 1 or array.size < 2 or not np.isfinite(array).all():
        return None
    norm = float(np.linalg.norm(array))
    if not math.isfinite(norm) or norm <= 1e-12:
        return None
    return (array / norm).astype(np.float64)


def _named_vector(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> np.ndarray | None:
    for key in keys:
        if key in mapping:
            vector = _coerce_unit_vector(mapping.get(key))
            if vector is not None:
                return vector
    return None


def _container_vector(
    container: Any,
    index: int,
    box: Mapping[str, Any],
    box_count: int,
) -> np.ndarray | None:
    if isinstance(container, Mapping):
        keys: list[Any] = [index, str(index)]
        for prefix in ("box_", "crop_", "idx_"):
            keys.extend([f"{prefix}{index}", f"{prefix}{str(index)}"])
        observation = _text(box.get("observation_id"))
        if observation:
            keys.append(observation)
        for key in ("crop_idx", "crop_index", "box_index"):
            value = box.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                keys.extend([value, str(value)])
        for key in keys:
            if key in container:
                vector = _coerce_unit_vector(container.get(key))
                if vector is not None:
                    return vector
        return None
    if isinstance(container, np.ndarray):
        if container.ndim == 2 and 0 <= index < container.shape[0]:
            return _coerce_unit_vector(container[index])
        if container.ndim == 1 and box_count == 1 and index == 0:
            return _coerce_unit_vector(container)
        return None
    if isinstance(container, (list, tuple)):
        if 0 <= index < len(container):
            vector = _coerce_unit_vector(container[index])
            if vector is not None:
                return vector
        if box_count == 1 and index == 0:
            return _coerce_unit_vector(container)
    return None


class _MatchContext:
    def __init__(
        self,
        records: Mapping[Path, Mapping[str, Any]],
        *,
        cancelled=None,
    ):
        self._cancelled = cancelled
        self.check_cancelled()
        self.rows = _normalized_records(records, cancelled=cancelled)
        self.records_by_key: dict[str, tuple[Path, Mapping[str, Any]]] = {
            _path_key(path): (path, record) for path, record in self.rows
        }
        self.boxes_cache: dict[Path, list[tuple[int, Mapping[str, Any]]]] = {}
        self.dimensions_cache: dict[Path, tuple[int, int] | None] = {}
        self.geometry_cache: dict[tuple[Path, int], _Geometry | None] = {}
        self.visual_cache: dict[tuple[Path, int], tuple[np.ndarray | None, np.ndarray | None]] = {}
        self.image_cache: OrderedDict[tuple[Path, int | None], np.ndarray | None] = OrderedDict()
        self.background_cache: dict[tuple[Path, int | None], np.ndarray | None] = {}
        self.explicit_cache: dict[tuple[Path, int], tuple[np.ndarray | None, np.ndarray | None]] = {}
        self.descriptor_cache: dict[tuple[Path, int, bool, bool], _Descriptors] = {}
        self._extent: tuple[float, float] | None = None
        self.feature_store = None

    def check_cancelled(self) -> None:
        _raise_if_cancelled(self._cancelled)

    def lookup(self, path: Path) -> tuple[Path, Mapping[str, Any]] | None:
        self.check_cancelled()
        exact = self.records_by_key.get(_path_key(path))
        if exact is not None:
            return exact
        return None

    def boxes(self, path: Path, record: Mapping[str, Any]) -> list[tuple[int, Mapping[str, Any]]]:
        if path not in self.boxes_cache:
            self.boxes_cache[path] = _record_box_entries(record)
        return self.boxes_cache[path]

    def ref(self, path: Path, record: Mapping[str, Any], index: int) -> _BoxRef | None:
        if index < 0:
            return None
        for current_index, box in self.boxes(path, record):
            if current_index == index:
                return _BoxRef(path, index, box, record)
        return None

    @staticmethod
    def record_dimensions(record: Mapping[str, Any]) -> tuple[int, int] | None:
        for mapping in (record, record.get("metadata"), record.get("meta"), record.get("image_meta")):
            if not isinstance(mapping, Mapping):
                continue
            width_value = None
            height_value = None
            for key in ("width", "image_width", "img_width", "w", "宽度"):
                if key in mapping:
                    width_value = mapping.get(key)
                    break
            for key in ("height", "image_height", "img_height", "h", "高度"):
                if key in mapping:
                    height_value = mapping.get(key)
                    break
            try:
                width = int(width_value)
                height = int(height_value)
            except (TypeError, ValueError, OverflowError):
                continue
            if width > 1 and height > 1:
                return width, height
        return None

    def dimensions(self, path: Path, record: Mapping[str, Any]) -> tuple[int, int] | None:
        self.check_cancelled()
        if path in self.dimensions_cache:
            return self.dimensions_cache[path]
        dimensions = self.record_dimensions(record)
        base, _, proxy = _split_video_proxy(path)
        source = base if proxy else path
        if dimensions is None and source.is_file() and source.suffix.lower() not in _VIDEO_EXTENSIONS:
            self.check_cancelled()
            try:
                stamp = source.stat()
                dimensions = _photo_dimensions(source, stamp.st_size, stamp.st_mtime_ns)
            except Exception as error:
                _reraise_superseded(error)
                dimensions = None
            self.check_cancelled()
        self.dimensions_cache[path] = dimensions
        return dimensions

    def _fallback_extent(self) -> tuple[float, float]:
        self.check_cancelled()
        if self._extent is not None:
            return self._extent
        max_x = 1.0
        max_y = 1.0
        for path, record in self.rows:
            self.check_cancelled()
            for _, box in _record_box_entries(record):
                self.check_cancelled()
                values = _raw_bbox_values(box)
                if values is None:
                    continue
                if all(0.0 <= value <= 1.0 for value in values):
                    continue
                max_x = max(max_x, abs(values[0]), abs(values[2]))
                max_y = max(max_y, abs(values[1]), abs(values[3]))
        self._extent = (max(1.0, max_x), max(1.0, max_y))
        return self._extent

    def geometry(self, ref: _BoxRef) -> _Geometry | None:
        self.check_cancelled()
        key = (ref.path, ref.index)
        if key in self.geometry_cache:
            return self.geometry_cache[key]
        values = _raw_bbox_values(ref.box)
        if values is None:
            self.geometry_cache[key] = None
            return None
        if all(0.0 <= value <= 1.0 for value in values):
            geometry = _Geometry(*values)
        else:
            dimensions = self.dimensions(ref.path, ref.record)
            if dimensions is not None:
                width, height = dimensions
                geometry = _Geometry(
                    _clamp(values[0] / width),
                    _clamp(values[1] / height),
                    _clamp(values[2] / width),
                    _clamp(values[3] / height),
                )
                if geometry.x2 <= geometry.x1 or geometry.y2 <= geometry.y1:
                    sides = _raw_bbox_values(ref.box)
                    if sides is not None and all(value > 1 for value in sides):
                        fallback_width, fallback_height = self._fallback_extent()
                        geometry = _Geometry(
                            _clamp(sides[0] / fallback_width),
                            _clamp(sides[1] / fallback_height),
                            _clamp(sides[2] / fallback_width),
                            _clamp(sides[3] / fallback_height),
                        )
                    else:
                        geometry = None
            else:
                fallback_width, fallback_height = self._fallback_extent()
                geometry = _Geometry(
                    _clamp(values[0] / fallback_width),
                    _clamp(values[1] / fallback_height),
                    _clamp(values[2] / fallback_width),
                    _clamp(values[3] / fallback_height),
                )
        if geometry is not None and (geometry.x2 - geometry.x1 <= 1e-9 or geometry.y2 - geometry.y1 <= 1e-9):
            geometry = None
        self.geometry_cache[key] = geometry
        return geometry

    def all_geometries(self, path: Path, record: Mapping[str, Any]) -> list[_Geometry]:
        result: list[_Geometry] = []
        for index, box in self.boxes(path, record):
            self.check_cancelled()
            geometry = self.geometry(_BoxRef(path, index, box, record))
            if geometry is not None:
                result.append(geometry)
        return result

    def explicit_features(self, ref: _BoxRef) -> tuple[np.ndarray | None, np.ndarray | None]:
        self.check_cancelled()
        key = (ref.path, ref.index)
        if key in self.explicit_cache:
            return self.explicit_cache[key]
        target = _named_vector(ref.box, _TARGET_FEATURE_KEYS)
        saved = ref.record.get("fp_features")
        if target is None and isinstance(saved, Mapping):
            descriptor = saved.get(str(ref.index))
            if isinstance(descriptor, Mapping) and descriptor.get("bbox") == _raw_bbox_values(ref.box):
                try:
                    codes = base64.b64decode(descriptor["int8"], validate=True)
                    target = _coerce_unit_vector(np.frombuffer(codes, dtype=np.int8))
                except (ValueError, TypeError, KeyError):
                    pass
        background = _named_vector(ref.box, _BACKGROUND_FEATURE_KEYS)
        box_count = len(self.boxes(ref.path, ref.record))
        if target is None:
            for container_key in _TARGET_CONTAINERS:
                self.check_cancelled()
                if container_key in ref.record:
                    target = _container_vector(ref.record.get(container_key), ref.index, ref.box, box_count)
                    if target is not None:
                        break
        if target is None and box_count == 1 and ref.index == 0:
            target = _named_vector(ref.record, _TARGET_FEATURE_KEYS)
        if background is None:
            for container_key in _BACKGROUND_CONTAINERS:
                self.check_cancelled()
                if container_key in ref.record:
                    background = _container_vector(
                        ref.record.get(container_key), ref.index, ref.box, box_count
                    )
                    if background is not None:
                        break
        if background is None and box_count == 1 and ref.index == 0:
            background = _named_vector(ref.record, _BACKGROUND_FEATURE_KEYS)
        self.explicit_cache[key] = (target, background)
        return target, background

    def _read_frame_image(
        self,
        video_path: Path,
        frame_index: int | None,
    ) -> np.ndarray | None:
        self.check_cancelled()
        try:
            import cv2
        except Exception as error:
            _reraise_superseded(error)
            return None
        self.check_cancelled()
        capture = None
        frame = None
        try:
            capture = cv2.VideoCapture(str(video_path))
            if not capture.isOpened():
                return None
            if frame_index is not None:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = capture.read()
            if not ok or frame is None:
                return None
        except Exception as error:
            _reraise_superseded(error)
            return None
        finally:
            if capture is not None:
                try:
                    capture.release()
                except Exception as error:
                    _reraise_superseded(error)
                    pass
        self.check_cancelled()
        image = _reduce_frame(frame)
        self.check_cancelled()
        return image

    def _image_cache_key(self, ref: _BoxRef) -> tuple[Path, int | None]:
        base, _, proxy = _split_video_proxy(ref.path)
        if proxy or _is_video(ref.path, ref.record):
            return base, _frame_index(ref.path, ref.record, ref.box)
        return ref.path, None

    def _store_image(self, key: tuple[Path, int | None], image: np.ndarray | None) -> None:
        self.image_cache[key] = image
        self.image_cache.move_to_end(key)
        while len(self.image_cache) > _IMAGE_CACHE_LIMIT:
            self.image_cache.popitem(last=False)

    def reduced_image(self, ref: _BoxRef) -> np.ndarray | None:
        self.check_cancelled()
        cache_key = self._image_cache_key(ref)
        if cache_key in self.image_cache:
            self.image_cache.move_to_end(cache_key)
            return self.image_cache[cache_key]
        base, _, proxy = _split_video_proxy(ref.path)
        source = base if proxy else ref.path
        if not source.is_file():
            self.check_cancelled()
            self._store_image(cache_key, None)
            return None
        if proxy or _is_video(ref.path, ref.record) or source.suffix.lower() in _VIDEO_EXTENSIONS:
            frame_index = _frame_index(ref.path, ref.record, ref.box)
            self.check_cancelled()
            image = self._read_frame_image(source, frame_index)
            self.check_cancelled()
            self._store_image(cache_key, image)
            return image
        self.check_cancelled()
        try:
            _, array = _reduce_photo(source)
        except Exception as error:
            _reraise_superseded(error)
            array = None
        self.check_cancelled()
        self._store_image(cache_key, array)
        return array

    def background_visual(self, ref: _BoxRef) -> np.ndarray | None:
        self.check_cancelled()
        cache_key = self._image_cache_key(ref)
        if cache_key in self.background_cache:
            return self.background_cache[cache_key]
        image = self.reduced_image(ref)
        self.check_cancelled()
        if image is None:
            self.background_cache[cache_key] = None
            return None
        height, width = image.shape[:2]
        mask = np.zeros((height, width), dtype=bool)
        for geometry in self.all_geometries(ref.path, ref.record):
            self.check_cancelled()
            x1 = max(0, int(math.floor(geometry.x1 * width)) - 2)
            y1 = max(0, int(math.floor(geometry.y1 * height)) - 2)
            x2 = min(width, int(math.ceil(geometry.x2 * width)) + 2)
            y2 = min(height, int(math.ceil(geometry.y2 * height)) + 2)
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = True
        unmasked = ~mask
        unmasked_count = int(unmasked.sum())
        self.check_cancelled()
        if unmasked_count < max(16, int(height * width * 0.08)):
            self.background_cache[cache_key] = None
            return None
        pixels = image[unmasked]
        bins = (pixels // 43).astype(np.int64)
        indices = (bins[:, 0] * 6 + bins[:, 1]) * 6 + bins[:, 2]
        counts = np.bincount(indices, minlength=216).astype(np.float64)
        histogram = _unit_vector(counts)
        self.check_cancelled()
        layout_image = Image.fromarray(image).resize((12, 12), Image.Resampling.BILINEAR)
        layout = np.asarray(layout_image, dtype=np.float64).reshape(-1, 3) / 255.0
        small_mask = np.asarray(
            Image.fromarray((mask.astype(np.uint8) * 255)).resize((12, 12), Image.Resampling.NEAREST),
            dtype=np.uint8,
        ).reshape(-1) > 127
        self.check_cancelled()
        mean_color = pixels.astype(np.float64).mean(axis=0) / 255.0
        if small_mask.any():
            layout[small_mask] = mean_color
        layout_vector = _unit_vector(layout.reshape(-1))
        background = _concat_weighted_blocks(
            ((histogram, 0.65), (layout_vector, 0.35)),
        )
        self.check_cancelled()
        self.background_cache[cache_key] = background
        return background

    def _ensure_visual(self, ref: _BoxRef) -> tuple[np.ndarray | None, np.ndarray | None]:
        self.check_cancelled()
        key = (ref.path, ref.index)
        if key in self.visual_cache:
            return self.visual_cache[key]
        store = self.feature_store
        if store is not None:
            persistent_key = store.feature_key(self, ref)
            self.check_cancelled()
            hit = store.get(ref, persistent_key)
            self.check_cancelled()
            if hit is not None:
                self.visual_cache[key] = hit
                return hit
        signature = None
        if not _is_video(ref.path, ref.record):
            try:
                stamp = ref.path.stat()
                # Neighbouring boxes affect the background mask too.
                mask = tuple((g.x1, g.y1, g.x2, g.y2) for g in self.all_geometries(ref.path, ref.record))
                signature = (key, stamp.st_mtime_ns, stamp.st_size, mask)
                with _visual_lock:
                    cached = _visuals.get(signature)
                    if cached is not None:
                        _visuals.move_to_end(signature)
                if cached is not None:
                    self.check_cancelled()
                    self.visual_cache[key] = cached
                    if store is not None:
                        store.put(ref, persistent_key, *cached)
                        self.check_cancelled()
                    return cached
            except OSError:
                pass
        self.check_cancelled()
        image = self.reduced_image(ref)
        self.check_cancelled()
        if image is None:
            target = None
        else:
            geometry = self.geometry(ref)
            if geometry is None:
                target = None
            else:
                height, width = image.shape[:2]
                x1 = max(0, min(width - 1, int(math.floor(geometry.x1 * width))))
                y1 = max(0, min(height - 1, int(math.floor(geometry.y1 * height))))
                x2 = max(x1 + 1, min(width, int(math.ceil(geometry.x2 * width))))
                y2 = max(y1 + 1, min(height, int(math.ceil(geometry.y2 * height))))
                crop = image[y1:y2, x1:x2]
                self.check_cancelled()
                target = _crop_visual(crop)
                self.check_cancelled()
        self.check_cancelled()
        background = self.background_visual(ref)
        self.check_cancelled()
        self.visual_cache[key] = (target, background)
        if store is not None:
            store.put(ref, persistent_key, target, background)
            self.check_cancelled()
        if signature is not None and target is not None and background is not None:
            self.check_cancelled()
            with _visual_lock:
                _visuals[signature] = (target, background)
                if len(_visuals) > _VISUAL_CACHE_LIMIT:
                    _visuals.popitem(last=False)
        return target, background

    def descriptors(
        self,
        ref: _BoxRef,
        *,
        force_visual: bool = False,
        need_background: bool = True,
    ) -> _Descriptors:
        self.check_cancelled()
        cache_key = (ref.path, ref.index, bool(force_visual), bool(need_background))
        if cache_key in self.descriptor_cache:
            return self.descriptor_cache[cache_key]
        feature, background_feature = self.explicit_features(ref)
        need_visual = force_visual or feature is None or (need_background and background_feature is None)
        if need_visual:
            visual, background_visual = self._ensure_visual(ref)
        else:
            visual, background_visual = self.visual_cache.get((ref.path, ref.index), (None, None))
        result = _Descriptors(feature, visual, background_feature, background_visual)
        self.check_cancelled()
        self.descriptor_cache[cache_key] = result
        return result


def _unit_vector(values: Any) -> np.ndarray | None:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0 or not np.isfinite(array).all():
        return None
    norm = float(np.linalg.norm(array))
    if not math.isfinite(norm) or norm <= 1e-12:
        return None
    return array / norm


def _concat_weighted_blocks(blocks: tuple[tuple[np.ndarray | None, float], ...]) -> np.ndarray | None:
    pieces: list[np.ndarray] = []
    for vector, weight in blocks:
        if vector is None:
            continue
        normalized = _unit_vector(vector)
        if normalized is None:
            continue
        pieces.append(normalized * float(weight))
    if not pieces:
        return None
    return _unit_vector(np.concatenate(pieces))


def _crop_visual(crop: np.ndarray) -> np.ndarray | None:
    if crop is None or crop.ndim != 3 or crop.shape[0] < 2 or crop.shape[1] < 2:
        return None
    height, width = crop.shape[:2]
    inset_y = int(height * 0.08) if height >= 12 else 0
    inset_x = int(width * 0.08) if width >= 12 else 0
    if height - 2 * inset_y >= 2 and width - 2 * inset_x >= 2:
        crop = crop[inset_y : height - inset_y, inset_x : width - inset_x]
    pil_crop = Image.fromarray(crop.astype(np.uint8, copy=False))
    hsv = np.asarray(
        pil_crop.resize((16, 16), Image.Resampling.BILINEAR).convert("HSV"),
        dtype=np.uint8,
    )
    h_bins = (hsv[:, :, 0].astype(np.int64) * 8) // 256
    s_bins = (hsv[:, :, 1].astype(np.int64) * 4) // 256
    v_bins = (hsv[:, :, 2].astype(np.int64) * 4) // 256
    hist_indices = (h_bins * 4 + s_bins) * 4 + v_bins
    histogram = _unit_vector(np.bincount(hist_indices.reshape(-1), minlength=128))
    rgb_small = np.asarray(
        pil_crop.resize((8, 8), Image.Resampling.BILINEAR),
        dtype=np.float64,
    ) / 255.0
    centered = rgb_small - rgb_small.mean(axis=(0, 1), keepdims=True)
    layout = _unit_vector(centered.reshape(-1))
    gray = (
        0.299 * rgb_small[:, :, 0]
        + 0.587 * rgb_small[:, :, 1]
        + 0.114 * rgb_small[:, :, 2]
    )
    grad_y, grad_x = np.gradient(gray)
    magnitude = np.hypot(grad_x, grad_y)
    angle = np.mod(np.arctan2(grad_y, grad_x) + 2.0 * math.pi, 2.0 * math.pi)
    grad_indices = np.minimum((angle / (2.0 * math.pi) * 8.0).astype(np.int64), 7)
    gradient = _unit_vector(np.bincount(grad_indices.reshape(-1), weights=magnitude.reshape(-1), minlength=8))
    return _concat_weighted_blocks(((histogram, 0.55), (layout, 0.30), (gradient, 0.15)))


def _position_metrics(left: _Geometry, right: _Geometry) -> _Spatial:
    inter_x1 = max(left.x1, right.x1)
    inter_y1 = max(left.y1, right.y1)
    inter_x2 = min(left.x2, right.x2)
    inter_y2 = min(left.y2, right.y2)
    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    union = left.area + right.area - inter_area
    iou = inter_area / union if union > 1e-12 else 0.0
    left_center = left.center
    right_center = right.center
    center_dist = math.hypot(left_center[0] - right_center[0], left_center[1] - right_center[1])
    if left.area <= 1e-12 or right.area <= 1e-12:
        scale = 0.0
    else:
        scale = math.sqrt(min(left.area, right.area) / max(left.area, right.area))
    distance_score = math.exp(-((center_dist / 0.22) ** 2))
    score = _clamp(0.65 * iou + 0.25 * distance_score * scale + 0.10 * scale)
    return _Spatial(_clamp(iou), center_dist, _clamp(scale), score)


def _cluster_position_ok(spatial: _Spatial) -> bool:
    return (
        spatial.iou >= _CLUSTER_IOU
        or (spatial.center_dist <= _CLUSTER_DIST and spatial.scale >= _CLUSTER_SCALE)
    )


def _standard_position_ok(spatial: _Spatial) -> bool:
    return (
        spatial.iou >= _STANDARD_POSITION_IOU
        or (spatial.center_dist <= _STANDARD_POSITION_DIST and spatial.scale >= _STANDARD_POSITION_SCALE)
    )


def _burst_position_ok(spatial: _Spatial, same_track: bool) -> bool:
    if spatial.iou >= _BURST_IOU_FLOOR:
        return True
    if spatial.center_dist <= 0.20 and spatial.scale >= 0.35:
        return True
    return same_track and spatial.center_dist <= 0.34 and spatial.scale >= 0.25


def _cross_position_ok(spatial: _Spatial) -> bool:
    # A small animal may sit inside a much larger spurious box. Close centres
    # and similar night-time backgrounds alone do not establish a shared target.
    return (spatial.iou >= _CROSS_IOU_FLOOR
            and spatial.scale * spatial.scale >= _CROSS_MIN_AREA_RATIO)


def _configured_high_position_ok(spatial: _Spatial, mode: str) -> bool:
    # Neighbouring small boxes can have near-identical centres in image
    # coordinates, but disjoint boxes must never cause automatic exclusion.
    if mode == "high":
        return (
            spatial.iou >= _HIGH_POSITION_STRICT_IOU
            and spatial.center_dist <= _HIGH_POSITION_STRICT_DIST
            and spatial.scale >= 0.65
        )
    return (
        spatial.iou >= _HIGH_POSITION_STANDARD_IOU
        and spatial.center_dist <= _HIGH_POSITION_STANDARD_DIST and spatial.scale >= _HIGH_POSITION_STANDARD_SCALE
    )


def _dot(left: np.ndarray | None, right: np.ndarray | None) -> float | None:
    if left is None or right is None or left.shape != right.shape:
        return None
    return _clamp(float(np.dot(left, right)))


def _compare_field(
    left_feature: np.ndarray | None,
    left_visual: np.ndarray | None,
    right_feature: np.ndarray | None,
    right_visual: np.ndarray | None,
) -> tuple[str, float] | None:
    if left_feature is not None and right_feature is not None and left_feature.shape == right_feature.shape:
        score = _dot(left_feature, right_feature)
        if score is not None:
            return "feature", score
    if left_visual is not None and right_visual is not None and left_visual.shape == right_visual.shape:
        score = _dot(left_visual, right_visual)
        if score is not None:
            return "visual", score
    return None


def _compare_target(left: _Descriptors, right: _Descriptors) -> tuple[str, float] | None:
    return _compare_field(left.feature, left.visual, right.feature, right.visual)


def _compare_background(left: _Descriptors, right: _Descriptors) -> tuple[str, float] | None:
    return _compare_field(
        left.background_feature,
        left.background_visual,
        right.background_feature,
        right.background_visual,
    )


def _compare_rule_target(
    feature: np.ndarray | None,
    visual: np.ndarray | None,
    candidate: _Descriptors,
) -> tuple[str, float] | None:
    return _compare_field(feature, visual, candidate.feature, candidate.visual)


def _compare_rule_background(
    feature: np.ndarray | None,
    visual: np.ndarray | None,
    candidate: _Descriptors,
) -> tuple[str, float] | None:
    return _compare_field(
        feature,
        visual,
        candidate.background_feature,
        candidate.background_visual,
    )


def _mean_prototype(vectors: list[np.ndarray | None]) -> np.ndarray | None:
    present = [vector for vector in vectors if vector is not None]
    if not present:
        return None
    shapes: dict[tuple[int, ...], int] = {}
    for vector in present:
        shapes[vector.shape] = shapes.get(vector.shape, 0) + 1
    shape = max(shapes.items(), key=lambda item: (item[1], -len(item[0]), item[0]))[0]
    matching = [vector for vector in present if vector.shape == shape]
    return _unit_vector(np.mean(matching, axis=0))


def _cell(geometry: _Geometry) -> tuple[int, int]:
    cx, cy = geometry.center
    return int(math.floor(cx / _GRID_CELL)), int(math.floor(cy / _GRID_CELL))


def _neighbor_cells(cell: tuple[int, int], radius: int = _GRID_RADIUS_CELLS):
    cx, cy = cell
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            yield (cx + dx, cy + dy)


def _assign_time_event_keys(evidence: list[_Evidence], *, check=None) -> None:
    timed: list[tuple[datetime, str, int, _Evidence]] = []
    unknown: list[_Evidence] = []
    for item in evidence:
        if check is not None:
            check()
        if item.event_key:
            item.event_reliable = True
            continue
        if item.timestamp is None:
            unknown.append(item)
        else:
            timed.append((item.timestamp, _path_key(item.ref.path), item.ref.index, item))
    timed.sort(key=lambda row: (row[0], row[1], row[2]))
    cluster_index = 0
    previous: datetime | None = None
    start: datetime | None = None
    for timestamp, _, _, item in timed:
        if check is not None:
            check()
        if previous is None or (timestamp - previous).total_seconds() >= _EVENT_GAP_SECONDS:
            if previous is not None:
                cluster_index += 1
            start = timestamp
        item.event_key = f"time:{start.isoformat() if start else ''}:{cluster_index}"
        item.event_reliable = True
        previous = timestamp
    for item in unknown:
        if check is not None:
            check()
        item.event_key = "unknown_event"
        item.event_reliable = False

    # A user-selected burst and a model event may have different boundaries.
    # Neither may vote twice, even when the two sets overlap only partially.
    parents = {}

    def root(key):
        while key in parents:
            key = parents[key]
        return key

    for item in evidence:
        if check is not None:
            check()
        burst_id = _text(item.ref.box.get("empty_burst_id"))
        if not burst_id:
            continue
        event = root(item.event_key)
        burst = root(f"empty_burst:{burst_id}")
        if event != burst:
            parents[event] = burst
    if parents:
        for item in evidence:
            if check is not None:
                check()
            item.event_key = root(item.event_key)


def _collect_evidence(context: _MatchContext, *, tracker=None) -> list[_Evidence]:
    evidence: list[_Evidence] = []
    for row_index, (path, record) in enumerate(context.rows, 1):
        context.check_cancelled()
        if tracker is not None:
            tracker.step(row_index, len(context.rows), 0.08, 0.28)
        for index, box in context.boxes(path, record):
            context.check_cancelled()
            if not _explicit_empty_evidence(record, box):
                continue
            ref = _BoxRef(path, index, box, record)
            geometry = context.geometry(ref)
            context.check_cancelled()
            if geometry is None:
                continue
            event_key = _explicit_event_key(path, record, box)
            evidence.append(
                _Evidence(
                    ref=ref,
                    geom=geometry,
                    evidence_id=_feature_id_payload(path, index, box),
                    event_key=event_key,
                    timestamp=None if event_key else _capture_time(path, record, box),
                )
            )
    _assign_time_event_keys(evidence, check=context.check_cancelled)
    context.check_cancelled()
    return evidence


def _collect_positives(context: _MatchContext, *, tracker=None) -> list[_Positive]:
    positives: list[_Positive] = []
    for row_index, (path, record) in enumerate(context.rows, 1):
        context.check_cancelled()
        if tracker is not None:
            tracker.step(row_index, len(context.rows), 0.72, 0.84)
        for index, box in context.boxes(path, record):
            context.check_cancelled()
            if not _manual_positive_box(record, box):
                continue
            ref = _BoxRef(path, index, box, record)
            geometry = context.geometry(ref)
            context.check_cancelled()
            if geometry is not None:
                positives.append(_Positive(ref=ref, geom=geometry))
    return positives


def _cluster_evidence(evidence: list[_Evidence], *, check=None) -> list[_GeomCluster]:
    clusters: list[_GeomCluster] = []
    buckets: dict[tuple[int, int], list[_GeomCluster]] = {}
    for item in evidence:
        if check is not None:
            check()
        nearest: _GeomCluster | None = None
        nearest_score = -1.0
        for cell in _neighbor_cells(_cell(item.geom), radius=2):
            for cluster in buckets.get(cell, ()):
                if check is not None:
                    check()
                spatial = _position_metrics(item.geom, cluster.mean)
                if _cross_position_ok(spatial) and spatial.score > nearest_score:
                    nearest = cluster
                    nearest_score = spatial.score
        if nearest is None:
            nearest = _GeomCluster()
            nearest.add(item)
            clusters.append(nearest)
            buckets.setdefault(_cell(nearest.mean), []).append(nearest)
            continue
        old_cell = _cell(nearest.mean)
        nearest.add(item)
        new_cell = _cell(nearest.mean)
        if new_cell != old_cell:
            old_bucket = buckets.get(old_cell)
            if old_bucket and nearest in old_bucket:
                old_bucket.remove(nearest)
            buckets.setdefault(new_cell, []).append(nearest)
    return clusters


def _deduplicate_cluster_events(cluster: _GeomCluster, *, check=None) -> list[_Evidence]:
    mean = cluster.mean
    by_event: dict[str, tuple[float, str, _Evidence]] = {}
    for item in cluster.members:
        if check is not None:
            check()
        spatial = _position_metrics(item.geom, mean)
        score = spatial.score
        current = by_event.get(item.event_key)
        candidate = (score, item.evidence_id, item)
        if current is None or candidate[:2] > current[:2]:
            by_event[item.event_key] = candidate
    return sorted(
        (row[2] for row in by_event.values()),
        key=lambda item: (_path_key(item.ref.path), item.ref.index),
    )


def _point_target_similarity(left: _Descriptors, right: _Descriptors) -> tuple[str, float] | None:
    return _compare_target(left, right)


def _point_background_similarity(left: _Descriptors, right: _Descriptors) -> tuple[str, float] | None:
    return _compare_background(left, right)


def _floor_for_kind(kind: str, target: bool) -> float:
    if target:
        return _TARGET_FLOOR_FEATURE if kind == "feature" else _TARGET_FLOOR_VISUAL
    return _BACKGROUND_FLOOR_FEATURE if kind == "feature" else _BACKGROUND_FLOOR_VISUAL


def _configured_high_threshold(kind: str, target: bool, mode: str) -> float:
    if target:
        if kind == "feature":
            return _TARGET_HIGH_FEATURE_HIGH if mode == "high" else _TARGET_HIGH_FEATURE_STANDARD
        return _TARGET_HIGH_VISUAL_HIGH if mode == "high" else _TARGET_HIGH_VISUAL_STANDARD
    if kind == "feature":
        return _BACKGROUND_HIGH_FEATURE_HIGH if mode == "high" else _BACKGROUND_HIGH_FEATURE_STANDARD
    return _BACKGROUND_HIGH_VISUAL_HIGH if mode == "high" else _BACKGROUND_HIGH_VISUAL_STANDARD


def _descriptor_key(item: _Evidence) -> tuple[str, int]:
    return _path_key(item.ref.path), item.ref.index


def _prototypes_for(
    items: list[_Evidence],
    descriptors: dict[tuple[str, int], _Descriptors],
    *,
    check=None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    if check is not None:
        check()
    rows = [descriptors[_descriptor_key(item)] for item in items]
    return (
        _mean_prototype([row.feature for row in rows]),
        _mean_prototype([row.visual for row in rows]),
        _mean_prototype([row.background_feature for row in rows]),
        _mean_prototype([row.background_visual for row in rows]),
    )


def _prepare_descriptors(
    context: _MatchContext,
    reps: list[_Evidence],
) -> dict[tuple[str, int], _Descriptors]:
    descriptors: dict[tuple[str, int], _Descriptors] = {}
    for item in reps:
        context.check_cancelled()
        descriptors[_descriptor_key(item)] = context.descriptors(
            item.ref, need_background=True
        )
    feature_rows = [row for row in descriptors.values() if row.feature is not None]
    visual_only_rows = [row for row in descriptors.values() if row.feature is None and row.visual is not None]
    bg_feature_rows = [row for row in descriptors.values() if row.background_feature is not None]
    bg_visual_only_rows = [
        row for row in descriptors.values() if row.background_feature is None and row.background_visual is not None
    ]
    if (feature_rows and visual_only_rows) or (bg_feature_rows and bg_visual_only_rows):
        for item in reps:
            context.check_cancelled()
            key = _descriptor_key(item)
            row = descriptors[key]
            if (row.feature is not None and row.visual is None) or (
                row.background_feature is not None and row.background_visual is None
            ):
                descriptors[key] = context.descriptors(
                    item.ref, force_visual=True, need_background=True
                )
    context.check_cancelled()
    return descriptors


def _select_compatible_subset(
    reps: list[_Evidence],
    descriptors: dict[tuple[str, int], _Descriptors],
    min_events: int,
    *,
    check=None,
) -> list[_Evidence]:
    if len(reps) < min_events:
        return []
    anchor_indices: list[int] = []
    for index, item in enumerate(reps):
        if check is not None:
            check()
        desc = descriptors[_descriptor_key(item)]
        if desc.feature is not None or desc.visual is not None:
            anchor_indices.append(index)
            if len(anchor_indices) >= 3:
                break
    if not anchor_indices:
        anchor_indices = list(range(min(3, len(reps))))
    best_group: list[_Evidence] = []
    best_key: tuple[int, int, float] = (-1, -1, -1.0)
    for anchor_index in anchor_indices:
        if check is not None:
            check()
        anchor = reps[anchor_index]
        anchor_desc = descriptors[_descriptor_key(anchor)]
        group: list[_Evidence] = []
        for item in reps:
            if check is not None:
                check()
            desc = descriptors[_descriptor_key(item)]
            match = _point_target_similarity(anchor_desc, desc)
            if match is None or match[1] >= _floor_for_kind(match[0], True):
                group.append(item)
        bg_anchor_desc = anchor_desc if (
            anchor_desc.background_feature is not None or anchor_desc.background_visual is not None
        ) else None
        if bg_anchor_desc is None:
            for item in group:
                if check is not None:
                    check()
                desc = descriptors[_descriptor_key(item)]
                if desc.background_feature is not None or desc.background_visual is not None:
                    bg_anchor_desc = desc
                    break
        if bg_anchor_desc is not None:
            filtered: list[_Evidence] = []
            for item in group:
                if check is not None:
                    check()
                desc = descriptors[_descriptor_key(item)]
                match = _point_background_similarity(bg_anchor_desc, desc)
                if match is None or match[1] >= _floor_for_kind(match[0], False):
                    filtered.append(item)
            group = filtered
        complete = 0
        score_total = 0.0
        score_count = 0
        for item in group:
            if check is not None:
                check()
            desc = descriptors[_descriptor_key(item)]
            target_match = _point_target_similarity(anchor_desc, desc)
            bg_match = _point_background_similarity(bg_anchor_desc, desc) if bg_anchor_desc else None
            if target_match is not None and bg_match is not None:
                complete += 1
            for match in (target_match, bg_match):
                if match is not None:
                    score_total += match[1]
                    score_count += 1
        key = (len(group), complete, score_total / score_count if score_count else 0.0)
        if key > best_key:
            best_key = key
            best_group = group
    return best_group if len(best_group) >= min_events else []


def _filter_group_against_prototypes(
    group: list[_Evidence],
    descriptors: dict[tuple[str, int], _Descriptors],
    prototypes: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None],
    *,
    check=None,
) -> list[_Evidence]:
    target_feature, target_visual, background_feature, background_visual = prototypes
    kept: list[_Evidence] = []
    for item in group:
        if check is not None:
            check()
        desc = descriptors[_descriptor_key(item)]
        target_match = _compare_rule_target(target_feature, target_visual, desc)
        background_match = _compare_rule_background(background_feature, background_visual, desc)
        if target_match is not None and target_match[1] < _floor_for_kind(target_match[0], True):
            continue
        if background_match is not None and background_match[1] < _floor_for_kind(background_match[0], False):
            continue
        kept.append(item)
    return kept


def _build_rule_candidates(
    context: _MatchContext,
    clusters: list[_GeomCluster],
    min_events: int,
    position_mode: str,
    appearance_mode: str,
) -> list[_Rule]:
    rules: list[_Rule] = []
    for cluster in clusters:
        context.check_cancelled()
        reps = _deduplicate_cluster_events(cluster, check=context.check_cancelled)
        if len(reps) < min_events:
            continue
        descriptors = _prepare_descriptors(context, reps)
        remaining = list(reps)
        while len(remaining) >= min_events:
            context.check_cancelled()
            selected = _select_compatible_subset(
                remaining, descriptors, min_events, check=context.check_cancelled
            )
            if not selected:
                break
            prototypes = _prototypes_for(
                selected, descriptors, check=context.check_cancelled
            )
            selected = _filter_group_against_prototypes(
                selected, descriptors, prototypes, check=context.check_cancelled
            )
            if len(selected) < min_events:
                break
            mean_geom = _mean_geometry([item.geom for item in selected])
            selected = [
                item
                for item in selected
                if _cross_position_ok(_position_metrics(item.geom, mean_geom))
            ]
            if len(selected) < min_events:
                break
            prototypes = _prototypes_for(
                selected, descriptors, check=context.check_cancelled
            )
            mean_geom = _mean_geometry([item.geom for item in selected])
            context.check_cancelled()
            rule = _make_rule(
                selected,
                descriptors,
                prototypes,
                mean_geom,
                min_events,
                position_mode,
                appearance_mode,
                check=context.check_cancelled,
            )
            if rule is not None:
                # Only one vote per event, but forgetting must also retire the
                # other frames that could take the representative's place.
                events = {item.event_key for item in selected}
                rule.related_evidence = [
                    item.evidence_id for item in cluster.members if item.event_key in events
                ]
                rules.append(rule)
            selected_keys = {_descriptor_key(item) for item in selected}
            remaining = [
                item
                for item in remaining
                if _descriptor_key(item) not in selected_keys
            ]
    return rules


def _mean_geometry(geometries: list[_Geometry]) -> _Geometry:
    count = float(len(geometries))
    return _Geometry(
        sum(item.x1 for item in geometries) / count,
        sum(item.y1 for item in geometries) / count,
        sum(item.x2 for item in geometries) / count,
        sum(item.y2 for item in geometries) / count,
    )


def _make_rule(
    selected: list[_Evidence],
    descriptors: dict[tuple[str, int], _Descriptors],
    prototypes: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None],
    mean_geom: _Geometry,
    min_events: int,
    position_mode: str,
    appearance_mode: str,
    *,
    check=None,
) -> _Rule | None:
    target_feature, target_visual, background_feature, background_visual = prototypes
    target_matches: list[tuple[str, float]] = []
    background_matches: list[tuple[str, float]] = []
    for item in selected:
        if check is not None:
            check()
        desc = descriptors[_descriptor_key(item)]
        target_match = _compare_rule_target(target_feature, target_visual, desc)
        background_match = _compare_rule_background(background_feature, background_visual, desc)
        if target_match is not None:
            target_matches.append(target_match)
        if background_match is not None:
            background_matches.append(background_match)
    events = len(selected)
    target_complete = len(target_matches) == events
    background_complete = len(background_matches) == events
    if any(score < _floor_for_kind(kind, True) for kind, score in target_matches):
        return None
    if any(score < _floor_for_kind(kind, False) for kind, score in background_matches):
        return None
    all_events_reliable = all(item.event_reliable for item in selected)
    contains_video = any(_is_video(item.ref.path, item.ref.record) for item in selected)
    position_metrics = [_position_metrics(item.geom, mean_geom) for item in selected]
    position_high_count = sum(_configured_high_position_ok(metric, position_mode) for metric in position_metrics)
    target_high_count = sum(
        score >= _configured_high_threshold(kind, True, appearance_mode)
        for kind, score in target_matches
    )
    background_high_count = sum(
        score >= _configured_high_threshold(kind, False, appearance_mode)
        for kind, score in background_matches
    )
    required = max(1, int(math.ceil(events * 0.9)))
    high = (
        events >= min_events
        and all_events_reliable
        and not contains_video
        and target_complete
        and background_complete
        and position_high_count >= required
        and target_high_count >= required
        and background_high_count >= required
    )
    missing_visual = not target_complete or not background_complete
    position_score = sum(metric.score for metric in position_metrics) / events
    target_score = (
        sum(score for _, score in target_matches) / len(target_matches) if target_matches else 0.0
    )
    background_score = (
        sum(score for _, score in background_matches) / len(background_matches)
        if background_matches
        else 0.0
    )
    if target_matches and background_matches:
        score = 0.25 * position_score + 0.45 * target_score + 0.30 * background_score
    elif target_matches or background_matches:
        available = target_score if target_matches else background_score
        score = min(0.68, 0.45 * position_score + 0.55 * available)
    else:
        score = min(0.55, 0.30 + 0.25 * position_score)
    if high:
        level = "high"
        reason = f"{events}个独立事件在相近位置单框标空，目标外观与背景匹配，形成高可信排除规则"
    else:
        level = "suspect"
        notes: list[str] = []
        if not all_events_reliable:
            notes.append("部分证据缺少可靠事件信息")
        if contains_video:
            notes.append("包含视频证据")
        if missing_visual:
            notes.append("缺少外观或背景证据")
        if not notes:
            notes.append("外观、背景或位置匹配强度不足")
        reason = f"{events}组事件位置相近，{'；'.join(notes)}，仅作待复核提示"
        score = min(score, 0.74)
    ordered = sorted(selected, key=lambda item: (_path_key(item.ref.path), item.ref.index))
    evidence_ids = list(
        dict.fromkeys(_feature_id_payload(item.ref.path, item.ref.index, item.ref.box) for item in ordered)
    )
    signature = (
        f"{mean_geom.x1:.2f}|{mean_geom.y1:.2f}|{mean_geom.x2:.2f}|{mean_geom.y2:.2f}|"
        f"{min(evidence_ids) if evidence_ids else ''}"
    )
    rule_id = "fp-" + hashlib.sha256(signature.encode("utf-8")).hexdigest()[:16]
    rule = _Rule(
        rule_id=rule_id,
        level=level,
        events=events,
        score=score,
        reason=reason,
        evidence=evidence_ids,
        geom=mean_geom,
        target_feature=target_feature,
        target_visual=target_visual,
        background_feature=background_feature,
        background_visual=background_visual,
    )
    return rule


def _index_rules(rules: list[_Rule], *, check=None) -> dict[tuple[int, int], list[_Rule]]:
    buckets: dict[tuple[int, int], list[_Rule]] = {}
    for rule in rules:
        if check is not None:
            check()
        buckets.setdefault(_cell(rule.geom), []).append(rule)
    return buckets


def _query_rules(
    buckets: dict[tuple[int, int], list[_Rule]],
    geometry: _Geometry,
    *,
    check=None,
) -> list[_Rule]:
    result: list[_Rule] = []
    seen: set[str] = set()
    for cell in _neighbor_cells(_cell(geometry), radius=3):
        if check is not None:
            check()
        for rule in buckets.get(cell, ()):
            if check is not None:
                check()
            if rule.rule_id not in seen:
                seen.add(rule.rule_id)
                result.append(rule)
    return result


def _index_positives(
    positives: list[_Positive],
    *,
    check=None,
) -> dict[tuple[int, int], list[_Positive]]:
    buckets: dict[tuple[int, int], list[_Positive]] = {}
    for positive in positives:
        if check is not None:
            check()
        buckets.setdefault(_cell(positive.geom), []).append(positive)
    return buckets


def _query_positives(
    buckets: dict[tuple[int, int], list[_Positive]],
    geometry: _Geometry,
    *,
    check=None,
) -> list[_Positive]:
    result: list[_Positive] = []
    for cell in _neighbor_cells(_cell(geometry), radius=3):
        if check is not None:
            check()
        result.extend(buckets.get(cell, ()))
    return result


def _apply_positive_conflicts(
    context: _MatchContext,
    rules: list[_Rule],
    positives: list[_Positive],
) -> None:
    if not rules or not positives:
        return
    positive_buckets = _index_positives(positives, check=context.check_cancelled)
    for rule in rules:
        context.check_cancelled()
        nearby = _query_positives(
            positive_buckets, rule.geom, check=context.check_cancelled
        )
        conflict = False
        for positive in nearby:
            context.check_cancelled()
            spatial = _position_metrics(rule.geom, positive.geom)
            if not _cluster_position_ok(spatial):
                continue
            desc = context.descriptors(positive.ref, need_background=True)
            context.check_cancelled()
            target_match = _compare_rule_target(rule.target_feature, rule.target_visual, desc)
            if target_match is None and rule.target_visual is not None:
                desc = context.descriptors(positive.ref, force_visual=True, need_background=True)
                target_match = _compare_rule_target(rule.target_feature, rule.target_visual, desc)
            if target_match is not None:
                kind, score = target_match
                threshold = (
                    _POSITIVE_RULE_CONFLICT_FEATURE
                    if kind == "feature"
                    else _POSITIVE_RULE_CONFLICT_VISUAL
                )
                if score >= threshold:
                    conflict = True
                    break
            elif spatial.iou >= 0.35 or spatial.center_dist <= 0.08:
                background_match = _compare_rule_background(
                    rule.background_feature, rule.background_visual, desc
                )
                if background_match is not None and background_match[1] >= 0.82:
                    conflict = True
                    break
        if conflict:
            rule.positive_conflict = True
            if rule.level == "high":
                rule.level = "suspect"
                rule.score = min(rule.score, 0.74)
                rule.reason += "；同位置存在外观相似的人工正例，降为待复核"


def _manual_positive_veto(
    context: _MatchContext,
    candidate_ref: _BoxRef,
    candidate_geom: _Geometry,
    candidate_desc: _Descriptors,
    nearby_positives: list[_Positive],
) -> bool:
    for positive in nearby_positives:
        context.check_cancelled()
        spatial = _position_metrics(candidate_geom, positive.geom)
        if not _standard_position_ok(spatial):
            continue
        positive_desc = context.descriptors(positive.ref, need_background=True)
        context.check_cancelled()
        target_match = _compare_target(candidate_desc, positive_desc)
        background_match = _compare_background(candidate_desc, positive_desc)
        if target_match is None and (candidate_desc.feature is not None or positive_desc.feature is not None):
            candidate_force = context.descriptors(candidate_ref, force_visual=True, need_background=True)
            positive_force = context.descriptors(positive.ref, force_visual=True, need_background=True)
            context.check_cancelled()
            target_match = _compare_target(candidate_force, positive_force)
            if target_match is not None:
                background_match = _compare_background(candidate_force, positive_force)
        if target_match is not None:
            kind, score = target_match
            threshold = _POSITIVE_VETO_FEATURE if kind == "feature" else _POSITIVE_VETO_VISUAL
            if score >= threshold:
                if background_match is None:
                    return True
                background_kind, background_score = background_match
                background_floor = 0.55 if background_kind == "feature" else 0.60
                if background_score >= background_floor or score >= threshold + 0.06:
                    return True
        elif background_match is not None:
            if (spatial.iou >= 0.35 or spatial.center_dist <= 0.08) and background_match[1] >= 0.78:
                return True
    return False


def _same_identity_values(left: _BoxRef, right: _BoxRef) -> bool:
    left_track = _text(left.box.get("track_id"))
    right_track = _text(right.box.get("track_id"))
    if not left_track or left_track != right_track:
        return False
    left_event = _field_id(left.record, left.box, ("event_id", "burst_group_id", "empty_burst_id"))
    right_event = _field_id(right.record, right.box, ("event_id", "burst_group_id", "empty_burst_id"))
    return bool(left_event and left_event == right_event)


def _video_pair_possible(seed_ref: _BoxRef, candidate_ref: _BoxRef, spatial: _Spatial) -> bool:
    """Apply only necessary conditions from _video_reliable before seeking a frame."""
    if _same_identity_values(seed_ref, candidate_ref):
        return True
    track = _text(seed_ref.box.get("track_id"))
    if (track and track == _text(candidate_ref.box.get("track_id"))
            and _is_video(seed_ref.path, seed_ref.record)
            and _is_video(candidate_ref.path, candidate_ref.record)
            and _path_key(_video_source(seed_ref.path, seed_ref.record))
            == _path_key(_video_source(candidate_ref.path, candidate_ref.record))):
        return True
    if spatial.iou < 0.36 and (spatial.center_dist > 0.08 or spatial.scale < 0.50):
        return False
    left = _capture_time(seed_ref.path, seed_ref.record, seed_ref.box)
    right = _capture_time(candidate_ref.path, candidate_ref.record, candidate_ref.box)
    return left is not None and right is not None and abs((left - right).total_seconds()) <= 10.0


def _video_reliable(
    context: _MatchContext,
    seed_ref: _BoxRef,
    seed_geom: _Geometry,
    seed_desc: _Descriptors,
    candidate_ref: _BoxRef,
    candidate_geom: _Geometry,
    candidate_desc: _Descriptors,
    *,
    burst: bool,
    recurring_background: bool = False,
) -> bool:
    context.check_cancelled()
    seed_video = _is_video(seed_ref.path, seed_ref.record)
    candidate_video = _is_video(candidate_ref.path, candidate_ref.record)
    if not seed_video and not candidate_video:
        return True
    seed_track = _text(seed_ref.box.get("track_id"))
    candidate_track = _text(candidate_ref.box.get("track_id"))
    same_track = bool(seed_track and seed_track == candidate_track)
    seed_source = _video_source(seed_ref.path, seed_ref.record)
    candidate_source = _video_source(candidate_ref.path, candidate_ref.record)
    same_source = seed_video and candidate_video and _path_key(seed_source) == _path_key(candidate_source)
    if same_track and (same_source or burst or _same_identity_values(seed_ref, candidate_ref)):
        context.check_cancelled()
        target_match = _compare_target(seed_desc, candidate_desc)
        if target_match is None:
            return True
        kind, target_score = target_match
        conflict = _BURST_TARGET_CONFLICT_FEATURE if kind == "feature" else _BURST_TARGET_CONFLICT_VISUAL
        if target_score >= conflict:
            return True
    target_match = _compare_target(seed_desc, candidate_desc)
    background_match = _compare_background(seed_desc, candidate_desc)
    if target_match is None or background_match is None:
        return False
    target_kind, target_score = target_match
    background_kind, background_score = background_match
    spatial = _position_metrics(seed_geom, candidate_geom)
    strong_target = target_score >= (0.86 if target_kind == "feature" else 0.93)
    strong_background = background_score >= (0.80 if background_kind == "feature" else 0.86)
    if not strong_target or not strong_background:
        return False
    if not (
        spatial.iou >= 0.36
        or (spatial.center_dist <= 0.08 and spatial.scale >= 0.50)
    ):
        return False
    seed_time = _capture_time(seed_ref.path, seed_ref.record, seed_ref.box)
    candidate_time = _capture_time(candidate_ref.path, candidate_ref.record, candidate_ref.box)
    temporal_match = (
        seed_time is not None
        and candidate_time is not None
        and abs((seed_time - candidate_time).total_seconds()) <= 10.0
    )
    same_group = _same_identity_values(seed_ref, candidate_ref)
    return temporal_match or same_group or burst or recurring_background


def _format_visual_reason(
    prefix: str,
    spatial: _Spatial,
    target_match: tuple[str, float] | None,
    background_match: tuple[str, float] | None,
    *,
    missing_note: str = "缺少外观或背景证据",
) -> str:
    parts = [prefix, f"IoU={spatial.iou:.2f}"]
    if target_match is not None:
        parts.append(f"外观={target_match[1]:.2f}")
    if background_match is not None:
        parts.append(f"背景={background_match[1]:.2f}")
    if target_match is None or background_match is None:
        parts.append(missing_note)
    return "；".join(parts)


def find_candidates(
    records: dict[Path, dict],
    seed: tuple[Path, int],
    *,
    burst: bool,
    settings: dict,
    validated: set[Path],
    context=None,
    candidates=None,
    progress=None,
    check=None,
    photos_only=None,
) -> list[dict]:
    """Find similar boxes for one seed, including the seed itself."""
    from .annotation_review import review_issue, review_snapshot
    from .fixed_background import recurring_video_pair

    history = review_snapshot()
    context = context or _MatchContext(records)
    seed_path = seed[0] if isinstance(seed[0], Path) else Path(str(seed[0]))
    seed_index = int(seed[1])
    located = context.lookup(seed_path)
    if located is None:
        return []
    actual_seed_path, seed_record = located
    if seed_record.get("annotation_review") or review_issue(
            actual_seed_path, seed_record, actual_seed_path in validated, history=history):
        return []
    seed_ref = context.ref(actual_seed_path, seed_record, seed_index)
    if seed_ref is None:
        return []
    seed_result = {
        "path": str(actual_seed_path),
        "index": seed_index,
        "score": 1.0,
        "reason": "种子框",
    }
    seed_geom = context.geometry(seed_ref)
    if seed_geom is None:
        return [seed_result]
    seed_desc = context.descriptors(seed_ref, need_background=not burst)
    validated_keys = {_path_key(path) for path in (validated or set())}
    seed_path_key = _path_key(actual_seed_path)
    seed_track = _text(seed_ref.box.get("track_id"))
    best_by_path: dict[str, dict[str, Any]] = {}
    review_tracks = {}
    rows = [
        (path, record) for path, record in context.rows
        if candidates is None or path in candidates
    ]
    rows.sort(key=lambda row: _is_video(*row))
    first_video = next((i for i, row in enumerate(rows) if _is_video(*row)), len(rows))
    photo_count = 0
    for row_number, (candidate_path, candidate_record) in enumerate(rows):
        if check:
            check()
        if row_number == first_video:
            photo_count = len(best_by_path)
        if progress:
            if row_number < first_video:
                progress("比对照片", row_number, first_video, .45 + .35 * row_number / first_video)
            else:
                count = len(rows) - first_video
                progress("比对视频帧", row_number - first_video, count,
                         .80 + .15 * (row_number - first_video) / count, True, photo_count)
        if row_number >= first_video and photos_only and photos_only():
            break
        if _path_key(candidate_path) == seed_path_key:
            continue
        if _path_key(candidate_path) in validated_keys or _manual_whole_image(candidate_record):
            continue
        if candidate_record.get("annotation_review") or review_issue(candidate_path, candidate_record, history=history):
            continue
        for candidate_index, candidate_box in context.boxes(candidate_path, candidate_record):
            if candidates is not None and candidate_index not in candidates[candidate_path]:
                continue
            if check:
                check()
            if row_number >= first_video and photos_only and photos_only():
                break
            if _manual_box(candidate_box):
                continue
            candidate_ref = _BoxRef(candidate_path, candidate_index, candidate_box, candidate_record)
            candidate_geom = context.geometry(candidate_ref)
            if candidate_geom is None:
                continue
            candidate_track = _text(candidate_box.get("track_id"))
            if burst and seed_track and candidate_track and seed_track != candidate_track:
                continue
            same_track = bool(burst and seed_track and seed_track == candidate_track)
            spatial = _position_metrics(seed_geom, candidate_geom)
            if burst:
                if not _burst_position_ok(spatial, same_track):
                    continue
            elif not _cross_position_ok(spatial):
                continue
            video_review = _is_video(actual_seed_path, seed_record) or _is_video(
                candidate_path, candidate_record
            )
            recurring_background = False
            if video_review and not burst and not _video_pair_possible(seed_ref, candidate_ref, spatial):
                # A recurring background can be days apart. Only bypass the
                # time gate for vetted pairs, retaining both visual checks.
                recurring_background = recurring_video_pair(
                    context, seed_ref, candidate_ref, spatial, review_tracks, check,
                )
                if not recurring_background:
                    continue
            candidate_desc = context.descriptors(
                candidate_ref,
                need_background=not burst,
            )
            if not burst:
                seed_desc = context.descriptors(seed_ref, need_background=True)
                target_match = _compare_target(seed_desc, candidate_desc)
                background_match = _compare_background(seed_desc, candidate_desc)
                if (target_match is None or background_match is None):
                    seed_force = context.descriptors(seed_ref, force_visual=True, need_background=True)
                    candidate_force = context.descriptors(candidate_ref, force_visual=True, need_background=True)
                    target_match = _compare_target(seed_force, candidate_force)
                    background_match = _compare_background(seed_force, candidate_force)
                    if target_match is not None and background_match is not None:
                        seed_desc = seed_force
                        candidate_desc = candidate_force
            else:
                target_match = _compare_target(seed_desc, candidate_desc)
                background_match = _compare_background(seed_desc, candidate_desc)
                if target_match is None:
                    seed_force = context.descriptors(seed_ref, force_visual=True, need_background=False)
                    candidate_force = context.descriptors(
                        candidate_ref, force_visual=True, need_background=False
                    )
                    target_match = _compare_target(seed_force, candidate_force)
                    background_match = _compare_background(seed_force, candidate_force)
                    if target_match is not None:
                        seed_desc = seed_force
                        candidate_desc = candidate_force
            if video_review and not _video_reliable(
                context,
                seed_ref,
                seed_geom,
                seed_desc,
                candidate_ref,
                candidate_geom,
                candidate_desc,
                burst=burst,
                recurring_background=recurring_background,
            ):
                continue
            if burst:
                if target_match is not None:
                    kind, target_score = target_match
                    conflict = (
                        _BURST_TARGET_CONFLICT_FEATURE
                        if kind == "feature"
                        else _BURST_TARGET_CONFLICT_VISUAL
                    )
                    minimum = (
                        _BURST_TARGET_MIN_FEATURE
                        if kind == "feature"
                        else _BURST_TARGET_MIN_VISUAL
                    )
                    if target_score < conflict:
                        continue
                    if not same_track and target_score < minimum:
                        continue
                if (
                    background_match is not None
                    and background_match[1] < _BURST_BACKGROUND_CONFLICT
                    and (target_match is None or target_match[1] < 0.80)
                ):
                    continue
                if target_match is not None and background_match is not None:
                    score = 0.50 * spatial.score + 0.38 * target_match[1] + 0.12 * background_match[1]
                elif target_match is not None:
                    score = 0.56 * spatial.score + 0.44 * target_match[1]
                    score = min(score, 0.82)
                elif background_match is not None:
                    score = 0.68 * spatial.score + 0.32 * background_match[1]
                    score = min(score, 0.72)
                elif same_track and (spatial.iou >= 0.20 or spatial.center_dist <= 0.24):
                    score = min(0.79, 0.60 + 0.22 * spatial.score)
                elif spatial.iou >= 0.36:
                    score = min(0.66, 0.40 + 0.25 * spatial.iou)
                else:
                    continue
                if same_track:
                    score = score + 0.06 * (1.0 - score)
                if target_match is None or background_match is None:
                    score = min(score, 0.74 if not same_track else 0.80)
                if score < 0.38:
                    continue
                prefix = "连拍同轨迹" if same_track else "连拍候选"
                reason = _format_visual_reason(prefix, spatial, target_match, background_match)
            else:
                if target_match is None or background_match is None:
                    continue
                target_kind, target_score = target_match
                background_kind, background_score = background_match
                target_floor = (
                    _CROSS_TARGET_FEATURE if target_kind == "feature" else _CROSS_TARGET_VISUAL
                )
                background_floor = (
                    _CROSS_BACKGROUND_FEATURE
                    if background_kind == "feature"
                    else _CROSS_BACKGROUND_VISUAL
                )
                if target_score < target_floor or background_score < background_floor:
                    continue
                score = 0.35 * spatial.score + 0.40 * target_score + 0.25 * background_score
                if score < 0.58:
                    continue
                reason = _format_visual_reason("同机位同位置", spatial, target_match, background_match)
            if video_review:
                score = min(score, 0.88)
                reason = ("同簇跨视频固定背景待复核；" if recurring_background else "视频待复核；") + reason
            path_key = _path_key(candidate_path)
            current = best_by_path.get(path_key)
            record = {
                "path": str(candidate_path),
                "index": candidate_index,
                "score": round(_clamp(score), 4),
                "reason": reason,
            }
            if current is None or (record["score"], -candidate_index) > (
                current["score"],
                -current["index"],
            ):
                best_by_path[path_key] = record
    candidates = sorted(
        best_by_path.values(),
        key=lambda item: (-item["score"], item["path"], item["index"]),
    )
    if photos_only and photos_only():
        candidates = [row for row in candidates if not _is_video(Path(row["path"]), records[Path(row["path"])])]
    return [seed_result, *candidates]


def _parse_settings(settings: Mapping[str, Any] | None) -> tuple[
    bool,
    int,
    str,
    str,
    set[str],
]:
    payload = settings if isinstance(settings, Mapping) else {}
    enabled = bool(payload.get("enabled", False))
    try:
        min_events = int(payload.get("min_events", 3))
    except (TypeError, ValueError, OverflowError):
        min_events = 3
    min_events = max(3, min_events)
    position_mode = _text(payload.get("position")).lower()
    if position_mode not in {"high", "standard"}:
        position_mode = "standard"
    appearance_mode = _text(payload.get("appearance")).lower()
    if appearance_mode not in {"high", "standard"}:
        appearance_mode = "standard"
    ignored_raw = payload.get("ignored_evidence") or []
    if isinstance(ignored_raw, (str, bytes)):
        ignored_raw = [ignored_raw]
    ignored = {str(item).strip() for item in ignored_raw if str(item).strip()}
    return enabled, min_events, position_mode, appearance_mode, ignored


def _restore_archived_rules(
    archived_rules: Any,
    min_events: int,
    ignored: set[str],
    *,
    check=None,
) -> list[_Rule]:
    if not isinstance(archived_rules, list):
        return []
    restored: list[_Rule] = []
    seen_ids: set[str] = set()
    for entry in archived_rules:
        if check is not None:
            check()
        if not isinstance(entry, Mapping):
            continue
        prototype = entry.get("prototype")
        if not isinstance(prototype, Mapping):
            continue
        raw_bbox = prototype.get("bbox")
        if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
            continue
        try:
            bbox = [_clamp(float(value)) for value in raw_bbox]
        except (TypeError, ValueError, OverflowError):
            continue
        if not all(math.isfinite(value) for value in bbox):
            continue
        geometry = _Geometry(*bbox)
        if geometry.x2 <= geometry.x1 or geometry.y2 <= geometry.y1:
            continue
        target_feature = _coerce_unit_vector(prototype.get("target_feature"))
        target_visual = _coerce_unit_vector(prototype.get("target_visual"))
        background_feature = _coerce_unit_vector(prototype.get("background_feature"))
        background_visual = _coerce_unit_vector(prototype.get("background_visual"))
        try:
            events = int(entry.get("events") or 0)
        except (TypeError, ValueError, OverflowError):
            continue
        if events < min_events:
            continue
        raw_evidence = entry.get("evidence")
        evidence = (
            [str(item).strip() for item in raw_evidence if str(item).strip()]
            if isinstance(raw_evidence, (list, tuple))
            else []
        )
        if any(item in ignored for item in evidence):
            continue
        level = "high" if _text(entry.get("level")).lower() == "high" else "suspect"
        if level == "high" and (
            (target_feature is None and target_visual is None)
            or (background_feature is None and background_visual is None)
        ):
            level = "suspect"
        rule_id = _text(entry.get("rule_id"))
        if not rule_id:
            signature = (
                f"{geometry.x1:.2f}|{geometry.y1:.2f}|{geometry.x2:.2f}|{geometry.y2:.2f}|"
                f"{min(evidence) if evidence else 'archived'}"
            )
            rule_id = "fp-" + hashlib.sha256(signature.encode("utf-8")).hexdigest()[:16]
        if rule_id in seen_ids:
            continue
        try:
            score = _clamp(float(entry.get("score") or 0.0))
        except (TypeError, ValueError, OverflowError):
            score = 0.0
        reason = _text(entry.get("reason")) or "恢复已归档的机位误检规则"
        restored.append(
            _Rule(
                rule_id=rule_id,
                level=level,
                events=events,
                score=score,
                reason=reason,
                evidence=evidence,
                geom=geometry,
                target_feature=target_feature,
                target_visual=target_visual,
                background_feature=background_feature,
                background_visual=background_visual,
            )
        )
        seen_ids.add(rule_id)
    return restored


def evaluate_camera(
    records: dict[Path, dict],
    *,
    settings: dict,
    validated: set[Path],
    rules: list[dict] | None = None,
    index_cache=None,
    cancelled=None,
    progress=None,
) -> dict[tuple[Path, int], dict]:
    """Return unlabelled boxes matching camera-level manual-empty rules."""
    from .annotation_review import review_issue, review_snapshot

    total_files = len(records)
    _raise_if_cancelled(cancelled)
    tracker = _FileProgress(progress, total_files)
    _raise_if_cancelled(cancelled)
    enabled, min_events, position_mode, appearance_mode, ignored = _parse_settings(settings)
    if not enabled:
        tracker.finish()
        return {}
    history = review_snapshot()
    blocked: set[Path] = set()
    for index, (path, data) in enumerate(records.items(), 1):
        _raise_if_cancelled(cancelled)
        if data.get("annotation_review") or review_issue(
            path, data, path in validated, history=history
        ):
            blocked.add(path)
        tracker.step(index, total_files, 0.0, 0.08)
    _raise_if_cancelled(cancelled)
    if blocked:
        filtered = {}
        for path, data in records.items():
            _raise_if_cancelled(cancelled)
            if path not in blocked:
                filtered[path] = data
        records = filtered
    context = _MatchContext(records, cancelled=cancelled)
    context.check_cancelled()
    if index_cache is not None:
        # Excluded/conflicting records can change the fallback coordinate
        # extent. Never use bounds built in a different coordinate system.
        context.check_cancelled()
        extent = context._fallback_extent()
        context.check_cancelled()
        index_cache.configure(context)
        context.check_cancelled()
        context._extent = extent
    tracker.stage(0.08)
    evidence = _collect_evidence(context, tracker=tracker)
    filtered_evidence: list[_Evidence] = []
    for item in evidence:
        context.check_cancelled()
        if item.evidence_id not in ignored:
            filtered_evidence.append(item)
    evidence = filtered_evidence
    rules_built: list[_Rule] = []
    if len(evidence) >= min_events:
        tracker.stage(0.30)
        clusters = _cluster_evidence(evidence, check=context.check_cancelled)
        rules_built = _build_rule_candidates(
            context,
            clusters,
            min_events,
            position_mode,
            appearance_mode,
        )
        context.check_cancelled()
    tracker.stage(0.65)
    archived_source = settings.get("archived_rules") if isinstance(settings, Mapping) else None
    if blocked and archived_source:
        names = {path.name.casefold() for path in blocked}
        filtered_archived = []
        for archived_rule in archived_source:
            context.check_cancelled()
            if not isinstance(archived_rule, Mapping):
                continue
            if any(
                name.casefold() in names
                for name in archived_rule.get("source_names", [])
            ):
                continue
            filtered_archived.append(archived_rule)
        archived_source = filtered_archived
    archived = _restore_archived_rules(
        archived_source,
        min_events,
        ignored,
        check=context.check_cancelled,
    )
    context.check_cancelled()
    current_ids = {rule.rule_id for rule in rules_built}
    for rule in archived:
        context.check_cancelled()
        if rule.rule_id not in current_ids:
            rules_built.append(rule)
            current_ids.add(rule.rule_id)
    if not rules_built:
        tracker.finish()
        return {}
    tracker.stage(0.72)
    positives = _collect_positives(context, tracker=tracker)
    context.check_cancelled()
    _apply_positive_conflicts(context, rules_built, positives)
    context.check_cancelled()
    tracker.stage(0.86)
    context.image_cache.clear()
    context.check_cancelled()
    rules_built.sort(
        key=lambda rule: (
            rule.geom.y1,
            rule.geom.x1,
            rule.geom.y2,
            rule.geom.x2,
            rule.rule_id,
        )
    )
    context.check_cancelled()
    if rules is not None:
        known_rule_ids = set()
        for item in rules:
            context.check_cancelled()
            if isinstance(item, Mapping) and item.get("rule_id") is not None:
                known_rule_ids.add(str(item.get("rule_id")))
        for rule in rules_built:
            context.check_cancelled()
            if rule.rule_id not in known_rule_ids:
                rules.append(rule.public())
                known_rule_ids.add(rule.rule_id)
    tracker.stage(0.90)
    rule_buckets = _index_rules(rules_built, check=context.check_cancelled)
    positive_buckets = _index_positives(positives, check=context.check_cancelled)
    candidate_boxes = None
    if index_cache is not None and index_cache.extent == context._fallback_extent():
        # Cross-event matches require a positive IoU. Evidence, protected
        # animals and rule withdrawal must still see the entire camera.
        candidate_boxes = defaultdict(set)
        for rule in rules_built:
            context.check_cancelled()
            overlaps = index_cache.overlapping(rule.geom)
            context.check_cancelled()
            for path, indices in overlaps.items():
                context.check_cancelled()
                candidate_boxes[path].update(indices)
    validated_keys: set[str] = set()
    for path in validated or set():
        context.check_cancelled()
        validated_keys.add(_path_key(path))
    results: dict[tuple[Path, int], dict] = {}
    for row_index, (path, record) in enumerate(context.rows, 1):
        context.check_cancelled()
        tracker.step(row_index, len(context.rows), 0.90, 0.99)
        if candidate_boxes is not None and path not in candidate_boxes:
            continue
        if _path_key(path) in validated_keys or _manual_whole_image(record):
            continue
        candidate_is_video = _is_video(path, record)
        for index, box in context.boxes(path, record):
            context.check_cancelled()
            if candidate_boxes is not None and index not in candidate_boxes[path]:
                continue
            if _manual_box(box):
                continue
            ref = _BoxRef(path, index, box, record)
            geometry = context.geometry(ref)
            context.check_cancelled()
            if geometry is None:
                continue
            nearby_rules = []
            for rule in _query_rules(
                rule_buckets, geometry, check=context.check_cancelled
            ):
                spatial = _position_metrics(geometry, rule.geom)
                if _cross_position_ok(spatial):
                    nearby_rules.append((rule, spatial))
            if not nearby_rules:
                continue
            candidate_desc = context.descriptors(ref, need_background=True)
            context.check_cancelled()
            nearby_positives = _query_positives(
                positive_buckets, geometry, check=context.check_cancelled
            )
            if nearby_positives and _manual_positive_veto(
                context, ref, geometry, candidate_desc, nearby_positives
            ):
                continue
            best: dict[str, Any] | None = None
            best_key: tuple[int, float, int] = (-1, -1.0, -1)
            for rule, spatial in nearby_rules:
                context.check_cancelled()
                target_match = _compare_rule_target(
                    rule.target_feature, rule.target_visual, candidate_desc
                )
                background_match = _compare_rule_background(
                    rule.background_feature, rule.background_visual, candidate_desc
                )
                if target_match is None and (
                    rule.target_feature is not None or rule.target_visual is not None
                ):
                    context.check_cancelled()
                    candidate_force = context.descriptors(
                        ref, force_visual=True, need_background=True
                    )
                    context.check_cancelled()
                    target_match = _compare_rule_target(
                        rule.target_feature, rule.target_visual, candidate_force
                    )
                    if target_match is not None:
                        candidate_desc = candidate_force
                        background_match = _compare_rule_background(
                            rule.background_feature, rule.background_visual, candidate_desc
                        )
                if background_match is None and (
                    rule.background_feature is not None or rule.background_visual is not None
                ):
                    context.check_cancelled()
                    candidate_force = context.descriptors(
                        ref, force_visual=True, need_background=True
                    )
                    context.check_cancelled()
                    background_match = _compare_rule_background(
                        rule.background_feature, rule.background_visual, candidate_force
                    )
                    if background_match is not None:
                        candidate_desc = candidate_force
                        target_match = _compare_rule_target(
                            rule.target_feature, rule.target_visual, candidate_desc
                        )
                if rule.positive_conflict and (
                    target_match is None or target_match[1] >= _floor_for_kind(target_match[0], True)
                ):
                    continue
                if target_match is not None and target_match[1] < _floor_for_kind(target_match[0], True):
                    continue
                if background_match is not None and background_match[1] < _floor_for_kind(
                    background_match[0], False
                ):
                    continue
                if target_match is not None and background_match is not None:
                    target_score = target_match[1]
                    background_score = background_match[1]
                    score = 0.30 * spatial.score + 0.42 * target_score + 0.28 * background_score
                    high = (
                        rule.level == "high"
                        and not candidate_is_video
                        and _configured_high_position_ok(spatial, position_mode)
                        and target_score
                        >= _configured_high_threshold(target_match[0], True, appearance_mode)
                        and background_score
                        >= _configured_high_threshold(background_match[0], False, appearance_mode)
                    )
                    if high:
                        level = "high"
                        reason = (
                            f"匹配机位误检规则（{rule.events}个独立事件单框标空），"
                            "位置相近，外观与背景一致"
                        )
                    else:
                        level = "suspect"
                        score = min(score, 0.74)
                        if candidate_is_video:
                            reason = (
                                f"匹配机位误检线索（{rule.events}组事件），"
                                "视频仅作待复核提示"
                            )
                        else:
                            reason = (
                                f"匹配机位误检线索（{rule.events}组事件），"
                                "位置相近，但匹配强度不足，仅作待复核提示"
                            )
                elif target_match is not None or background_match is not None:
                    available_kind, available_score = (
                        target_match if target_match is not None else background_match
                    )
                    score = min(
                        0.68,
                        0.45 * spatial.score + 0.55 * available_score,
                    )
                    level = "suspect"
                    reason = (
                        f"匹配机位误检线索（{rule.events}组事件），"
                        "缺少候选侧外观或背景证据"
                        + ("，视频仅作待复核提示" if candidate_is_video else "，仅作待复核提示")
                    )
                else:
                    score = min(0.55, 0.30 + 0.25 * spatial.score)
                    level = "suspect"
                    reason = (
                        f"匹配机位误检线索（{rule.events}组事件），"
                        "仅位置相近且缺少视觉证据"
                        + ("，视频仅作待复核提示" if candidate_is_video else "，仅作待复核提示")
                    )
                result = {
                    "rule_id": rule.rule_id,
                    "level": level,
                    "events": int(rule.events),
                    "score": round(_clamp(score), 4),
                    "reason": reason,
                    "evidence": list(rule.evidence),
                }
                rank = (1 if level == "high" else 0, result["score"], rule.events)
                if best is None or rank > best_key:
                    best = result
                    best_key = rank
            if best is not None:
                results[(path, index)] = best
    context.check_cancelled()
    tracker.finish()
    return results
