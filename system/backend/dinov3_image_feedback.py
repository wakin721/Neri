"""Human image labels and quantity-based admission of reviewed crops."""
from __future__ import annotations

from copy import deepcopy
import math
import re
from pathlib import Path

from system.dinov3.observation_support import is_dinov3_box_mapping, make_dinov3_observation_id
from .semantics import IMAGE_FEEDBACK_UNKNOWN as _UNKNOWN

_REASONS = {
    "eligible": "已按人工单物种标注更新检测框，符合数量条件的裁图将自动学习。",
    "count_exceeded": "已更新框上的物种；检测框数超过人工数量，本图不自动学习，请逐框核对。",
    "multiple_species": "整图包含多个物种，未向检测框分配物种，也未进行整图学习；可逐框确认。",
    "invalid_count": "已保存人工标注；数量须为明确的正整数，当前未自动学习。",
    "unknown_species": "已保存标注；物种尚未明确，当前未自动学习。",
    "no_boxes": "已保存人工物种和数量；没有可用的检测框，未加入学习。",
    "invalid_boxes": "已保存人工标注；检测框坐标无效或不是照片，本图未自动学习。",
    "empty": "已保存为空照片，并撤回该图对应的学习样本。",
    "unverified": "已取消人工校验，并撤回该图对应的学习样本。",
    "excluded": "已保存整图标注；这些检测框已设置不参与学习。",
}

_BOX_KEYS = ("边界框", "bbox", "box", "xyxy")


def _box_bbox_values(box):
    for key in _BOX_KEYS:
        bbox = box.get(key)
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        if any(isinstance(value, bool) for value in bbox):
            continue
        try:
            values = [float(value) for value in bbox]
        except (TypeError, ValueError):
            continue
        if all(math.isfinite(value) for value in values):
            return values
    return []


def _valid_crop(box):
    values = _box_bbox_values(box)
    if len(values) != 4:
        return False
    left, top, right, bottom = values
    return right > left and bottom > top


def _box_species(box):
    for key in ("物种", "species"):
        value = box.get(key)
        if value is not None:
            text = str(value).strip()
            if text:
                return text
    return ""


def _is_manually_empty_box(box):
    return (
        box.get("label_source") != "image_annotation"
        and box.get("feedback_status") == "confirmed"
        and _box_species(box) == "空"
    )


def _normalize_label_all_species(species_name):
    text = str(species_name or "").strip()
    names = [part.strip() for part in re.split(r"[,，、;；\n]+", text) if part.strip()]
    if len(names) != 1 or names[0] == "空" or names[0].casefold() in _UNKNOWN:
        raise ValueError("标记全部框需要提供一个明确的单一物种。")
    return names[0]


def _label_all_box_plan(data, path):
    if not isinstance(data, dict) or not isinstance(data.get("检测框"), list):
        raise ValueError(
            f"{Path(path).name} 缺少原始检测数据，无法标记全部框，请改用手动填写物种和数量。"
        )
    from system.data_processor import _is_auto_excluded_box

    candidates = [
        (index, box)
        for index, box in enumerate(data["检测框"])
        if isinstance(box, dict)
        and _valid_crop(box)
        and not _is_manually_empty_box(box)
        and not _is_auto_excluded_box(box)
    ]
    if not candidates:
        raise ValueError(
            f"{Path(path).name} 没有可标记的有效检测框，无法标记全部框，请改用手动填写物种和数量。"
        )
    from .video_learning import is_video

    video = is_video(Path(path)) or any(
        box.get("frame_index") is not None for _, box in candidates
    )
    video_groups, representatives = (
        _video_representatives(candidates) if video else ({}, set())
    )
    return {
        "candidates": candidates,
        "is_video": video,
        "representatives": representatives,
        "count": len(video_groups) if video else len(candidates),
    }


def prepare_label_all_boxes(data, path, species_name):
    species = _normalize_label_all_species(species_name)
    # Older jobs expose these boxes through the same preview as 检测框.
    # Preserve the source records and project edits into the canonical list.
    legacy_source = None
    if "检测框" not in data:
        for key in ("detect_results", "objects"):
            if isinstance(data.get(key), list):
                legacy_source = key
                data["检测框"] = data[key]
                break
        else:
            if isinstance(data.get("tracks"), dict):
                from .job_manager import _boxes_from_tracks
                legacy_source = "tracks"
                data["检测框"] = _boxes_from_tracks(data["tracks"])
    plan = _label_all_box_plan(data, path)
    plan["legacy_source"] = legacy_source
    return species, str(plan["count"]), plan


def _video_track_key(box, index):
    track_id = str(box.get("track_id") or "").strip()
    if track_id:
        return f"track:{track_id}"
    observation = str(box.get("observation_id") or "").strip()
    frame = box.get("frame_index")
    return f"frame:{frame}:{observation or index}"


def _video_representatives(candidates):
    """Choose one clear frame per tracked animal for learning."""
    groups = {}
    for index, box in candidates:
        groups.setdefault(_video_track_key(box, index), []).append((index, box))

    def quality(entry):
        _index, box = entry
        try:
            confidence = float(box.get("置信度") or box.get("confidence") or 0)
        except (TypeError, ValueError):
            confidence = 0.0
        try:
            sharpness = float(box.get("sharpness") or box.get("清晰度") or 0)
        except (TypeError, ValueError):
            sharpness = 0.0
        return confidence, sharpness

    representatives = {
        max(entries, key=quality)[0]
        for entries in groups.values()
    }
    return groups, representatives


def _original(box):
    original = box.get("image_annotation_original")
    return deepcopy(original if isinstance(original, dict) else box)


def _without_stale_unknown(data: dict) -> dict:
    """Repair only unmatched Unknown slots in legacy manual summaries.

    A confirmed empty box is retained for review and undo. It may still have
    a count in a 3.1.1 summary. Never infer a human count from the box count.
    """
    raw = str(data.get("物种名称") or "")
    if "unknown" not in raw.casefold():
        return data
    names = [s.strip() for s in re.split(r"[,，、]", raw)]
    counts = [s.strip() for s in re.split(r"[,，、]", str(data.get("物种数量") or ""))]
    if len(names) != len(counts) or not all(s.isdecimal() for s in counts):
        return data
    kept = [(s, n) for s, n in zip(names, counts) if s.casefold() not in {"unknown", "拒识/unknown"}]
    if not kept or len(kept) == len(names):
        return data
    boxes = data.get("检测框")
    if not isinstance(boxes, list) or not all(isinstance(b, dict) for b in boxes):
        return data
    remaining = set()
    excluded = 0
    for box in boxes:
        species = str(box.get("物种") or box.get("species") or "").strip()
        if species == "空" and box.get("feedback_status") == "confirmed":
            excluded += 1
        else:
            remaining.add(species)
    if not excluded or remaining != {s for s, _ in kept}:
        return data
    removed = sum(int(n) for s, n in zip(names, counts) if s.casefold() in {"unknown", "拒识/unknown"})
    if removed > excluded:
        return data
    return dict(data, 物种名称=",".join(s for s, _ in kept), 物种数量=",".join(n for _, n in kept))


def restore_frozen_image_labels(data: dict, path: Path) -> dict:
    """Project older summary-only TGEF/C1 labels without rewriting the source DB."""
    if data.get("最低置信度") != "人工校验" or isinstance(data.get("image_annotation"), dict):
        return data
    data = _without_stale_unknown(data)
    from system.dinov3.dual_evidence import FROZEN_RECIPES

    boxes = data.get("检测框")
    if not isinstance(boxes, list) or not any(
        isinstance(box, dict) and box.get("inference_recipe") in FROZEN_RECIPES for box in boxes
    ):
        return data
    restored = dict(data)
    prepare_image_feedback(restored, path, "update", "", allow_learning=False)
    return restored


def prepare_image_feedback(
    data: dict, path: Path, action: str, operation_id: str, *,
    allow_learning=True, label_all_plan=None,
):
    """Return (box, queue_action) pairs without replacing human image counts."""
    boxes = deepcopy(data.get("检测框") or [])
    label_all = action == "label_all_boxes"
    plan = (
        label_all_plan if label_all_plan is not None
        else _label_all_box_plan(data, path) if label_all
        else None
    )
    if plan is not None:
        targets = [(index, boxes[index]) for index, _box in plan["candidates"]]
    else:
        targets = [
            (index, box) for index, box in enumerate(boxes)
            if isinstance(box, dict) and (
                is_dinov3_box_mapping(box, data)
                or box.get("label_source") == "image_annotation"
            )
        ]
    species_text = str(data.get("物种名称") or "").strip()
    count_text = str(data.get("物种数量") or "").strip()
    names = list(dict.fromkeys(p.strip() for p in re.split(r"[,，、;；\n]+", species_text) if p.strip()))
    count = int(count_text) if re.fullmatch(r"\d+", count_text) else None

    if plan is not None:
        candidates = targets
        is_video = plan["is_video"]
        representatives = plan["representatives"]
        box_count = plan["count"]
    else:
        candidates = [(index, box) for index, box in targets if not _is_manually_empty_box(box)]
        is_video = any(box.get("frame_index") is not None for _, box in candidates)
        video_groups, representatives = _video_representatives(candidates) if is_video else ({}, set())
        box_count = len(video_groups) if is_video else len(candidates)
    if action == "unverified":
        status = "unverified"
    elif action == "empty" or species_text == "空" or count == 0:
        status = "empty"
    elif len(names) > 1:
        status = "multiple_species"
    elif not names or names[0].casefold() in _UNKNOWN:
        status = "unknown_species"
    elif count is None:
        status = "invalid_count"
    elif box_count == 0:
        status = "no_boxes"
    elif box_count > count:
        status = "count_exceeded"
    elif any(not _valid_crop(box) for _, box in candidates):
        status = "invalid_boxes"
    else:
        status = "eligible"

    if status == "empty":
        data["物种名称"] = species_text = "空"
    previous = data.get("image_annotation")
    legacy_source = previous.get("legacy_source") if isinstance(previous, dict) else None
    if plan is not None:
        legacy_source = plan.get("legacy_source") or legacy_source
    if status == "unverified":
        data.pop("image_annotation", None)
    else:
        data["image_annotation"] = {
            "species": species_text, "count": count_text, "source": "human", "operation_id": operation_id,
        }
        if legacy_source:
            data["image_annotation"]["legacy_source"] = legacy_source
    staged = []
    for index, box in targets:
        dino_box = is_dinov3_box_mapping(box, data)
        if _is_manually_empty_box(box):
            box["learning_eligible"] = False
            queue_action = "unverified"
        elif status in {"unverified", "multiple_species", "unknown_species"}:
            original = _original(box)
            if status == "unverified" and dino_box:
                original.pop("feedback_status", None)
            if dino_box:
                original["learning_eligible"] = False
            boxes[index] = box = original
            queue_action = "unverified"
        elif status == "empty":
            box.setdefault("image_annotation_original", _original(box))
            box.update(物种="空", feedback_status="confirmed", label_source="image_annotation", learning_eligible=False)
            queue_action = "unverified"
        else:
            box.setdefault("image_annotation_original", _original(box))
            representative = not is_video or index in representatives
            eligible = (allow_learning and status == "eligible" and dino_box and representative
                        and box.get("learning_excluded") is not True)
            box.update(物种=names[0], feedback_status="confirmed" if eligible else "image_label",
                       label_source="image_annotation", learning_eligible=eligible)
            queue_action = "update" if eligible else "unverified"
        if dino_box:
            box["observation_id"] = box.get("observation_id") or make_dinov3_observation_id(
                path, index, box.get("边界框") or box.get("bbox"))
        if queue_action == "update":
            staged.append((box, queue_action))
    if status == "unverified" and legacy_source in ("detect_results", "objects", "tracks") and legacy_source in data:
        data.pop("检测框", None)
    else:
        data["检测框"] = boxes
    if not allow_learning:
        data.pop("learning_feedback", None)
        return []
    learning_count = sum(queue_action == "update" for _, queue_action in staged)
    if status == "eligible" and learning_count == 0:
        status = "excluded"
    data["learning_feedback"] = {"status": status, "box_count": box_count, "manual_count": count, "learning_count": learning_count,
                                 "message": _REASONS[status]}
    return staged
