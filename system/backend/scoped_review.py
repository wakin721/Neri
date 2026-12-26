"""Validation and labeling rules for scoped human review batches."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Mapping

from system.dinov3.detection_categories import category_from_label
from system.dinov3.observation_support import (
    _UNKNOWN_SPECIES,
    _box_bbox,
    _same_observation_bbox,
)


KEEP_ORIGINAL_SPECIES = "保留原识别"
_SCOPES = frozenset({"rejected", "animals", "track", "complete", "keep"})
_UNKNOWN_KEYS = {str(value).strip().casefold() for value in _UNKNOWN_SPECIES}
_PROTECTED_LABELS = {
    "人员": "person",
    "人": "person",
    "工作人员": "person",
    "person": "person",
    "people": "person",
    "human": "person",
    "车辆": "vehicle",
    "vehicle": "vehicle",
}
_MULTI_SPECIES = re.compile(r"[,，、;；\r\n]")
_CLUSTER_REJECTION = re.compile(r"^簇\d+$")


@dataclass(frozen=True)
class ScopedReviewSpec:
    scope: str
    label: str
    previous_boxes: dict[str, list[Any]]
    previous_species: dict[str, str]
    previous_tracks: dict[str, str]


def _text(value: Any) -> str:
    return str(value or "").strip()


def _box_species(box: Mapping[str, Any]) -> str:
    for key in ("物种", "species"):
        value = box.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def box_track_id(box: Mapping[str, Any]) -> str:
    sources = [box, _primary_candidate(box)]
    for source in sources:
        for key in ("track_id", "trackId"):
            value = source.get(key)
            if value is not None and str(value).strip():
                return str(value).strip()
    return ""


def _primary_candidate(box: Mapping[str, Any]) -> Mapping[str, Any]:
    candidates = box.get("候选项") or box.get("candidates")
    if isinstance(candidates, list) and candidates and isinstance(candidates[0], Mapping):
        return candidates[0]
    return {}


def _protected_label_category(value: Any) -> str:
    text = _text(value)
    if not text:
        return ""
    return _PROTECTED_LABELS.get(text.casefold(), "")


def _detector_category(box: Mapping[str, Any]) -> str:
    explicit = ""
    detector_source = False
    for source in (box, _primary_candidate(box)):
        if any(
            _text(source.get(key)).casefold() == "detector_category"
            for key in ("source", "classification_source")
        ):
            detector_source = True
        if "detector_category" not in source:
            continue
        raw = _text(source.get("detector_category"))
        if not raw:
            continue
        mapped = category_from_label(raw)
        if mapped in {"person", "vehicle"}:
            return mapped
        if not explicit:
            explicit = mapped or "unknown"
    for source in (box, _primary_candidate(box)):
        for key in ("物种", "species", "name", "predicted_species", "best_known_species"):
            value = source.get(key)
            protected = _protected_label_category(value)
            if protected:
                return protected
            mapped = category_from_label(value)
            if mapped in {"person", "vehicle"}:
                return mapped
            if mapped == "animal" and not explicit:
                explicit = "animal"
    if explicit:
        return explicit
    return "unknown" if detector_source else "animal"


def _is_animal(box: Mapping[str, Any]) -> bool:
    return _detector_category(box) == "animal"


def _looks_rejected_species(value: Any) -> bool:
    name = _text(value)
    if not name or name == "空":
        return False
    folded = name.casefold()
    if folded in _UNKNOWN_KEYS:
        return True
    return (
        name == "噪声"
        or bool(_CLUSTER_REJECTION.fullmatch(name))
        or "拒识" in name
        or name.startswith(("未知物种 #", "新模式候选 #"))
    )


def _normalize_scoped_label(scope: str, raw: Any) -> str:
    label = _text(raw)
    if scope == "keep":
        if label != KEEP_ORIGINAL_SPECIES:
            raise ValueError(
                f"保留原识别范围必须使用固定 species_name“{KEEP_ORIGINAL_SPECIES}”"
            )
        return label
    if not label:
        raise ValueError("请输入明确的物种名称，或使用“空”标记空框")
    if label == KEEP_ORIGINAL_SPECIES:
        raise ValueError(f"“{KEEP_ORIGINAL_SPECIES}”仅用于保留原识别范围")
    if label == "空":
        if scope == "complete":
            raise ValueError("补全标注不能使用“空”")
        return label
    if _MULTI_SPECIES.search(label):
        raise ValueError("一次只能标注一个明确的单一物种")
    if _looks_rejected_species(label):
        raise ValueError("请输入明确的单一物种名称，或使用“空”标记空框")
    return label


def _guard_species_key(value: Any) -> str:
    text = _text(value)
    if not text:
        return "unknown"
    return text.casefold()


def _valid_bbox(values: Any) -> bool:
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        return False
    coordinates: list[float] = []
    for value in values:
        if isinstance(value, bool):
            return False
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return False
        if not math.isfinite(number):
            return False
        coordinates.append(number)
    return coordinates[2] > coordinates[0] and coordinates[3] > coordinates[1]


def _normalize_previous_boxes(
    raw: Mapping[str, list[Any]],
    ordered_ids: list[str],
) -> dict[str, list[Any]]:
    normalized: dict[str, list[Any]] = {}
    for key, value in raw.items():
        identifier = _text(key)
        if not identifier or identifier in normalized or not _valid_bbox(value):
            raise ValueError("previous_boxes 格式无效，请刷新")
        normalized[identifier] = list(value)
    if set(normalized) != set(ordered_ids):
        raise ValueError("原检测框坐标不完整，请刷新")
    return normalized


def _normalize_previous_species(
    raw: Any,
    ordered_ids: list[str],
) -> dict[str, str]:
    if not isinstance(raw, Mapping):
        raise ValueError("previous_species 格式无效，请刷新")
    normalized: dict[str, str] = {}
    for key, value in raw.items():
        identifier = _text(key)
        if not identifier or identifier in normalized or not isinstance(value, str):
            raise ValueError("previous_species 格式无效，请刷新")
        normalized[identifier] = value.strip()
    if set(normalized) != set(ordered_ids):
        raise ValueError("原物种信息不完整，请刷新")
    return normalized


def _normalize_previous_tracks(
    raw: Any,
    ordered_ids: list[str],
) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("previous_tracks 格式无效，请刷新")
    normalized: dict[str, str] = {}
    for key, value in raw.items():
        identifier = _text(key)
        track = _text(value)
        if (
            not identifier
            or identifier in normalized
            or not isinstance(value, str)
            or not track
        ):
            raise ValueError("previous_tracks 格式无效，请刷新")
        normalized[identifier] = track
    if not set(normalized).issubset(set(ordered_ids)):
        raise ValueError("previous_tracks 包含未选择的检测框")
    return normalized


def parse_request(
    request: Any,
    ordered_ids: list[str],
    *,
    previous_boxes: Mapping[str, list[Any]],
) -> ScopedReviewSpec:
    scope = _text(getattr(request, "scope", None))
    if scope not in _SCOPES:
        raise ValueError("scope 无效，请刷新后重试")
    label = _normalize_scoped_label(scope, getattr(request, "species_name", None))
    return ScopedReviewSpec(
        scope=scope,
        label=label,
        previous_boxes=_normalize_previous_boxes(previous_boxes, ordered_ids),
        previous_species=_normalize_previous_species(
            getattr(request, "previous_species", None),
            ordered_ids,
        ),
        previous_tracks=_normalize_previous_tracks(
            getattr(request, "previous_tracks", None),
            ordered_ids,
        ),
    )


def _is_auto_excluded(box: Mapping[str, Any]) -> bool:
    if _text(box.get("feedback_status")).casefold() in {"confirmed", "image_label"}:
        return False
    annotation = box.get("false_positive")
    return (
        isinstance(annotation, Mapping)
        and annotation.get("level") == "high"
        and annotation.get("exclude") is True
    )


def _is_locked_box(box: Mapping[str, Any]) -> bool:
    status = _text(box.get("feedback_status")).casefold()
    source = _text(box.get("label_source")).casefold()
    if status not in {"", "unverified"}:
        return True
    if source == "image_annotation" or box.get("false_positive_protected") is True:
        return True
    if _is_auto_excluded(box):
        return True
    return _box_species(box) == "空"


def _is_rejected_animal(box: Mapping[str, Any]) -> bool:
    if not _is_animal(box):
        return False
    # A historical noise/failed cluster is not a current rejection decision.
    return _looks_rejected_species(_box_species(box)) or box.get("accepted") is False


def _is_accepted_animal(box: Mapping[str, Any]) -> bool:
    if not _is_animal(box):
        return False
    species = _box_species(box)
    if (
        not species
        or species == "空"
        or species == KEEP_ORIGINAL_SPECIES
        or _looks_rejected_species(species)
    ):
        return False
    accepted = box.get("accepted")
    if accepted is None:
        accepted = _primary_candidate(box).get("accepted")
    return accepted is None or accepted is True


def _is_complete_eligible(box: Mapping[str, Any]) -> bool:
    if not isinstance(box, Mapping):
        return False
    if not _valid_bbox(_box_bbox(box)):
        return False
    if box.get("sequence_pending") is True or _is_locked_box(box):
        return False
    return _box_species(box) != "空"


def _validate_previous_fields(
    spec: ScopedReviewSpec,
    identifier: str,
    box: Mapping[str, Any],
) -> None:
    current_bbox = _box_bbox(box)
    previous_bbox = spec.previous_boxes[identifier]
    if not _valid_bbox(current_bbox) or not _same_observation_bbox(previous_bbox, current_bbox):
        raise ValueError("检测框位置已改变，请刷新")
    current_species = _box_species(box)
    if _guard_species_key(spec.previous_species[identifier]) != _guard_species_key(current_species):
        raise ValueError("检测框物种已改变，请刷新")
    current_track = box_track_id(box)
    previous_track = spec.previous_tracks.get(identifier)
    if current_track:
        if previous_track != current_track:
            raise ValueError("检测框轨迹已改变，请刷新")
    elif previous_track is not None:
        raise ValueError("检测框轨迹已改变，请刷新")


def validate_box(
    spec: ScopedReviewSpec,
    identifier: str,
    box: Mapping[str, Any],
    *,
    path: Path,
) -> str:
    _validate_previous_fields(spec, identifier, box)
    if box.get("sequence_pending") is True:
        raise ValueError("该检测框的序列结果尚未完成，请刷新")
    if _is_locked_box(box):
        raise ValueError("该检测框已有人工标注、排除或保护，不能批量覆盖")

    current_species = _box_species(box)
    if spec.scope == "rejected":
        if not _is_animal(box):
            raise ValueError("拒识范围不能修改人员或车辆")
        if not _is_rejected_animal(box):
            raise ValueError("所选检测框不是拒识动物")
        return spec.label
    if spec.scope == "animals":
        if not _is_animal(box):
            raise ValueError("动物范围不能修改人员或车辆")
        return spec.label
    if spec.scope == "track":
        if not _is_animal(box):
            raise ValueError("轨迹范围不能修改人员或车辆")
        if not box_track_id(box):
            raise ValueError("所选检测框缺少非空轨迹")
        return spec.label
    if spec.scope == "keep":
        if not _is_accepted_animal(box):
            raise ValueError("保留原识别只能确认已接纳且可编辑的动物")
        return current_species
    if not _is_complete_eligible(box):
        raise ValueError("所选检测框不是可补全的有效未确认目标")
    return spec.label if _is_rejected_animal(box) else current_species


def validate_complete_file(data: Mapping[str, Any], targeted_indexes: set[int]) -> None:
    boxes = data.get("检测框")
    if not isinstance(boxes, list):
        raise ValueError("检测结果格式无效，请刷新")
    required = {
        index
        for index, box in enumerate(boxes)
        if isinstance(box, Mapping) and _is_complete_eligible(box)
    }
    if targeted_indexes != required:
        raise ValueError("补全标注必须包含该文件所有有效且未人工确认的检测框，请刷新后重试")


def validate_track_selection(paths: set[Path], tracks: set[str]) -> None:
    if len(paths) != 1:
        raise ValueError("轨迹标注的检测框必须来自同一视频")
    if len(tracks) != 1 or not next(iter(tracks)):
        raise ValueError("轨迹标注的检测框必须属于同一非空轨迹")
    from .video_learning import is_video

    if not is_video(next(iter(paths))):
        raise ValueError("轨迹标注仅支持视频文件")
