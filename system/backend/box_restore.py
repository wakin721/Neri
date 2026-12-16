"""Recover one confirmed empty box without rewriting other annotations."""
from __future__ import annotations

from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Mapping

from system.dinov3.observation_support import (
    _box_bbox,
    _box_observation_ids,
    _journal_path,
    _path_key,
    _same_dinov3_observation_id,
    _same_observation_bbox,
    is_dinov3_observation_id,
    parse_dinov3_observation_id,
)


EMPTY_ORIGINAL_KEY = "empty_feedback_original"
EMPTY_REVIEW_VERSION_KEY = "empty_review_version"
EMPTY_REVIEW_VERSION = 2
SNAPSHOT_VERSION = 1

_UNKNOWN_SPECIES = {
    "",
    "空",
    "empty",
    "unknown",
    "unknow",
    "未知",
    "未知物种",
    "待确认",
    "待核实",
    "无",
    "拒识/unknown",
}
_EXPLICIT_EMPTY_SPECIES = {"空", "empty", "无"}
_SIGNATURE_IGNORED = {
    "物种",
    "species",
    "feedback_status",
    "label_source",
    "observation_id",
    "learning_eligible",
    "learning_excluded",
    "false_positive_protected",
    "empty_burst_id",
    EMPTY_REVIEW_VERSION_KEY,
    EMPTY_ORIGINAL_KEY,
    "false_positive",
    "image_annotation_original",
}


@dataclass(frozen=True)
class WholeImageState:
    is_manual: bool
    is_empty: bool
    single_species: str | None
    has_species: bool = False


@dataclass(frozen=True)
class RestoreResolution:
    species: str
    source: str
    original_box: Mapping[str, Any] | None = None
    primary_candidate_name: str | None = None


@dataclass(frozen=True)
class _Evidence:
    source: str
    species: str
    box: Mapping[str, Any]
    signature: str | None
    rowid: int


def _normalize_species(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.casefold() in _UNKNOWN_SPECIES:
        return None
    return text


def _box_species(box: Mapping[str, Any]) -> str:
    if not isinstance(box, Mapping):
        return ""
    for key in ("物种", "species"):
        value = box.get(key)
        if value is not None:
            text = str(value).strip()
            if text:
                return text
    return ""


def _candidate_name(box: Mapping[str, Any]) -> str | None:
    if not isinstance(box, Mapping):
        return None
    for key in ("候选项", "candidates"):
        candidates = box.get(key)
        if isinstance(candidates, list) and candidates and isinstance(candidates[0], Mapping):
            return _normalize_species(candidates[0].get("name"))
    return None


def _box_id(box: Mapping[str, Any]) -> str:
    if not isinstance(box, Mapping):
        return ""
    own = str(box.get("observation_id") or "").strip()
    if own:
        return own
    for value in _box_observation_ids(box):
        text = str(value or "").strip()
        if text:
            return text
    return ""


def _same_id(left: str | None, right: str | None) -> bool:
    left_text = str(left or "").strip()
    right_text = str(right or "").strip()
    if not left_text or not right_text:
        return False
    return left_text == right_text or _same_dinov3_observation_id(left_text, right_text)


def _sanitized_box(box: Mapping[str, Any]) -> dict[str, Any]:
    clean = deepcopy(dict(box))
    for key in (EMPTY_ORIGINAL_KEY, EMPTY_REVIEW_VERSION_KEY, "false_positive", "empty_burst_id"):
        clean.pop(key, None)
    return clean


def build_empty_original_snapshot(
    box: Mapping[str, Any],
    *,
    operation_id: str | None = None,
    observation_id: str | None = None,
) -> dict[str, Any]:
    clean = _sanitized_box(box)
    snapshot: dict[str, Any] = {
        "version": SNAPSHOT_VERSION,
        "species": _box_species(clean),
        "box": clean,
    }
    identifier = str(observation_id or _box_id(clean) or "").strip()
    if identifier:
        snapshot["observation_id"] = identifier
    if operation_id:
        snapshot["operation_id"] = str(operation_id)
    return snapshot


def _snapshot_box(
    snapshot: Any,
    expected_observation_id: str | None,
) -> tuple[str | None, Mapping[str, Any] | None]:
    if not isinstance(snapshot, Mapping):
        return None, None
    nested = snapshot.get("box")
    if isinstance(nested, Mapping):
        original_box = nested
        raw_species = snapshot.get("species") or _box_species(original_box)
        snapshot_id = str(snapshot.get("observation_id") or _box_id(original_box) or "").strip()
    else:
        original_box = snapshot
        raw_species = snapshot.get("species") or _box_species(original_box)
        snapshot_id = _box_id(original_box)
    if expected_observation_id and snapshot_id and not _same_id(expected_observation_id, snapshot_id):
        return None, None
    return _normalize_species(raw_species), original_box


def save_empty_original_snapshot(
    box: dict[str, Any],
    *,
    operation_id: str | None = None,
    observation_id: str | None = None,
) -> dict[str, Any]:
    expected_id = str(observation_id or _box_id(box) or "").strip()
    existing_species, _ = _snapshot_box(box.get(EMPTY_ORIGINAL_KEY), expected_id)
    if existing_species and not _normalize_species(_box_species(box)):
        return box[EMPTY_ORIGINAL_KEY]
    snapshot = build_empty_original_snapshot(
        box,
        operation_id=operation_id,
        observation_id=expected_id,
    )
    box[EMPTY_ORIGINAL_KEY] = snapshot
    return snapshot


def _zero_count(value: str) -> bool:
    tokens = [part for part in re.split(r"[,，、;；\s]+", str(value or "").strip()) if part]
    return bool(tokens) and all(re.fullmatch(r"\d+", part) and int(part) == 0 for part in tokens)


def manual_summary(data: dict, validated: bool) -> dict:
    """Some legacy databases keep confirmation only in the validation table."""
    if validated and not data.get("image_annotation") and data.get("最低置信度") != "人工校验":
        return dict(data, 最低置信度="人工校验")
    return data


def whole_image_state(detection_data: Mapping[str, Any]) -> WholeImageState:
    annotation = detection_data.get("image_annotation")
    manual = False
    species_text = ""
    count_text = ""
    if isinstance(annotation, Mapping):
        manual = annotation.get("source") == "human" or any(
            key in annotation for key in ("species", "物种", "label")
        )
        for key in ("species", "物种", "label"):
            value = annotation.get(key)
            if value is not None:
                species_text = str(value).strip()
                break
        count_value = annotation.get("count")
        if count_value is not None:
            count_text = str(count_value).strip()
    elif str(detection_data.get("最低置信度") or "").strip() == "人工校验":
        manual = True
        species_text = str(
            detection_data.get("物种名称") or detection_data.get("物种") or ""
        ).strip()
        count_text = str(detection_data.get("物种数量", "")).strip()
    if not manual:
        return WholeImageState(False, False, None)
    parts = [part.strip() for part in re.split(r"[,，、;；\n]+", species_text) if part.strip()]
    if _zero_count(count_text) or (
        parts and all(part.casefold() in _EXPLICIT_EMPTY_SPECIES for part in parts)
    ):
        return WholeImageState(True, True, None)
    normalized_parts = [_normalize_species(part) for part in parts]
    valid_parts = [part for part in normalized_parts if part is not None]
    if not valid_parts or len(valid_parts) != len(parts):
        return WholeImageState(True, False, None, bool(valid_parts))
    unique_species = list(dict.fromkeys(valid_parts))
    single = unique_species[0] if len(unique_species) == 1 else None
    return WholeImageState(True, False, single, True)


def _decode_observation_id(observation_id: str) -> tuple[Path, int, list[float]] | None:
    if not is_dinov3_observation_id(observation_id):
        return None
    try:
        return parse_dinov3_observation_id(observation_id)
    except KeyError:
        return None


def _locate_in_boxes(
    boxes: Any,
    observation_id: str,
    decoded: tuple[Path, int, list[float]] | None,
    file_path: Path,
) -> Mapping[str, Any] | None:
    if not isinstance(boxes, list):
        return None
    for box in boxes:
        if not isinstance(box, Mapping):
            continue
        if any(_same_id(observation_id, stored) for stored in _box_observation_ids(box)):
            return box
    if decoded is None:
        return None
    decoded_path, decoded_index, decoded_bbox = decoded
    if _path_key(decoded_path) != _path_key(file_path):
        return None
    if not 0 <= decoded_index < len(boxes):
        return None
    candidate = boxes[decoded_index]
    if not isinstance(candidate, Mapping) or _box_observation_ids(candidate):
        return None
    if decoded_bbox and _same_observation_bbox(decoded_bbox, _box_bbox(candidate)):
        return candidate
    return None


def _box_signature(box: Mapping[str, Any]) -> str | None:
    if not isinstance(box, Mapping):
        return None
    clean = deepcopy(dict(box))
    for key in _SIGNATURE_IGNORED:
        clean.pop(key, None)
    for key in ("候选项", "candidates"):
        candidates = clean.get(key)
        if not isinstance(candidates, list):
            continue
        normalized = []
        for candidate in candidates:
            if isinstance(candidate, Mapping):
                item = deepcopy(dict(candidate))
                item.pop("observation_id", None)
                normalized.append(item)
            else:
                normalized.append(candidate)
        clean[key] = normalized
    try:
        return json.dumps(
            clean,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
    except (TypeError, ValueError):
        return None


def _open_readonly_sqlite(path: Path) -> sqlite3.Connection | None:
    if not path.is_file():
        return None
    try:
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    except sqlite3.Error:
        return None
    conn.row_factory = sqlite3.Row
    return conn


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone() is not None


def _like_contains(value: str) -> str:
    escaped = str(value).replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _journal_evidence(
    file_path: Path,
    observation_id: str,
    decoded: tuple[Path, int, list[float]] | None,
) -> list[_Evidence]:
    conn = _open_readonly_sqlite(_journal_path())
    if conn is None:
        return []
    evidence: list[_Evidence] = []
    try:
        with closing(conn):
            if not _table_exists(conn, "feedback_ecological_operations"):
                return []
            rows = conn.execute(
                "SELECT rowid, observation_id, file_path, detection_json "
                "FROM feedback_ecological_operations "
                "WHERE observation_id=? OR lower(file_path) LIKE ? ESCAPE '\\' "
                "ORDER BY rowid DESC",
                (observation_id, _like_contains(file_path.name)),
            ).fetchall()
            for row in rows:
                if _path_key(row["file_path"]) != _path_key(file_path):
                    continue
                try:
                    data = json.loads(row["detection_json"])
                except (TypeError, ValueError):
                    continue
                if not isinstance(data, Mapping):
                    continue
                historical = _locate_in_boxes(
                    data.get("检测框"),
                    observation_id,
                    decoded,
                    file_path,
                )
                if historical is None:
                    continue
                species = _normalize_species(_box_species(historical))
                if species is None:
                    continue
                evidence.append(
                    _Evidence(
                        "journal",
                        species,
                        historical,
                        _box_signature(historical),
                        int(row["rowid"]),
                    )
                )
                if len(evidence) >= 12:
                    break
    except sqlite3.Error:
        return evidence
    return evidence


def _batch_evidence(
    file_path: Path,
    observation_id: str,
    decoded: tuple[Path, int, list[float]] | None,
) -> list[_Evidence]:
    from system.backend import dinov3_learning as learning
    from system.dino.state import default_state_root

    try:
        root = learning._state_root()
    except Exception:
        root = default_state_root()
    conn = _open_readonly_sqlite(Path(root) / "dinov3_learning.sqlite3")
    if conn is None:
        return []
    evidence: list[_Evidence] = []
    try:
        with closing(conn):
            if not _table_exists(conn, "false_positive_batches"):
                return []
            rows = conn.execute(
                "SELECT rowid, operation, camera, changes FROM false_positive_batches "
                "WHERE lower(camera)=lower(?) OR lower(changes) LIKE ? ESCAPE '\\' "
                "ORDER BY rowid DESC",
                (str(file_path.parent), _like_contains(file_path.name)),
            ).fetchall()
            for row in rows:
                try:
                    changes = json.loads(row["changes"])
                except (TypeError, ValueError):
                    continue
                if not isinstance(changes, list):
                    continue
                camera = Path(str(row["camera"]))
                for entry in changes:
                    if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                        continue
                    name, raw = entry[0], entry[1]
                    if not isinstance(name, str) or not isinstance(raw, str):
                        continue
                    if _path_key(camera / name) != _path_key(file_path):
                        continue
                    try:
                        data = json.loads(raw)
                    except (TypeError, ValueError):
                        continue
                    if not isinstance(data, Mapping):
                        continue
                    historical = _locate_in_boxes(
                        data.get("检测框"),
                        observation_id,
                        decoded,
                        file_path,
                    )
                    if historical is None:
                        continue
                    species = _normalize_species(_box_species(historical))
                    if species is None:
                        continue
                    evidence.append(
                        _Evidence(
                            "false_positive_batches",
                            species,
                            historical,
                            _box_signature(historical),
                            int(row["rowid"]),
                        )
                    )
                    if len(evidence) >= 12:
                        return evidence
    except sqlite3.Error:
        return evidence
    return evidence


def _select_evidence(evidence: list[_Evidence], target_box: Mapping[str, Any]) -> _Evidence | None:
    if not evidence:
        return None
    current_signature = _box_signature(target_box)
    exact = [
        item for item in evidence
        if current_signature is not None and item.signature == current_signature
    ]
    pool = exact or evidence
    species = {item.species for item in pool}
    if len(species) != 1:
        return None
    chosen = pool[0]
    for item in pool:
        if _candidate_name(item.box):
            chosen = item
            break
    return chosen


def validate_restore_target(
    target_box: Mapping[str, Any],
    detection_data: Mapping[str, Any],
) -> None:
    if _box_species(target_box) != "空":
        raise ValueError("目标框当前不是已标空状态，请刷新后再恢复")
    status = str(target_box.get("feedback_status") or "").strip().casefold()
    if status != "confirmed":
        raise ValueError("目标框不是已确认的逐框误检，无法恢复")
    if whole_image_state(detection_data).is_empty:
        raise ValueError("整图当前标为空，请先修改整图标注后再恢复单框")


def resolve_restore_label(
    *,
    detection_data: Mapping[str, Any],
    file_path: Path,
    observation_id: str,
    target_box: Mapping[str, Any],
    species_name: str | None = None,
) -> RestoreResolution:
    whole = whole_image_state(detection_data)
    if whole.is_empty:
        raise ValueError("整图当前标为空，请先修改整图标注后再恢复单框")
    explicit_text = str(species_name).strip() if species_name is not None else ""
    if explicit_text:
        explicit = _normalize_species(explicit_text)
        if explicit is None:
            raise ValueError("species_name 不是有效物种")
        return RestoreResolution(explicit, "species_name")
    if whole.single_species:
        return RestoreResolution(whole.single_species, "whole_image")
    snapshot_species, snapshot_box = _snapshot_box(
        target_box.get(EMPTY_ORIGINAL_KEY),
        observation_id,
    )
    if snapshot_species and snapshot_box is not None:
        return RestoreResolution(
            snapshot_species,
            "empty_feedback_original",
            snapshot_box,
            _candidate_name(snapshot_box),
        )
    decoded = _decode_observation_id(observation_id)
    evidence: list[_Evidence] = []
    original_species, original_box = _snapshot_box(
        target_box.get("image_annotation_original"),
        observation_id,
    )
    if original_species and original_box is not None:
        evidence.append(
            _Evidence(
                "image_annotation_original",
                original_species,
                original_box,
                _box_signature(original_box),
                0,
            )
        )
    evidence.extend(_journal_evidence(file_path, observation_id, decoded))
    evidence.extend(_batch_evidence(file_path, observation_id, decoded))
    chosen = _select_evidence(evidence, target_box)
    if chosen is None:
        raise ValueError("缺少可靠的原物种记录，请提供 species_name 手动选择物种后恢复")
    return RestoreResolution(
        chosen.species,
        chosen.source,
        chosen.box,
        _candidate_name(chosen.box),
    )


def apply_restore_box(
    target_box: dict[str, Any],
    detection_data: dict[str, Any],
    resolution: RestoreResolution,
) -> None:
    target_box["物种"] = resolution.species
    if "species" in target_box:
        target_box["species"] = resolution.species
    target_box["feedback_status"] = "confirmed"
    target_box["label_source"] = "box_annotation"
    target_box["learning_eligible"] = False
    target_box["learning_excluded"] = False
    target_box["false_positive_protected"] = True
    for key in (
        "empty_burst_id",
        EMPTY_REVIEW_VERSION_KEY,
        EMPTY_ORIGINAL_KEY,
        "false_positive",
    ):
        target_box.pop(key, None)
    if resolution.primary_candidate_name and not _candidate_name(target_box):
        candidates = target_box.get("候选项")
        if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
            candidates[0]["name"] = resolution.primary_candidate_name
    if not whole_image_state(detection_data).is_manual:
        from system.backend.dino_feedback_service import _recompute_detection_summary

        _recompute_detection_summary(detection_data)
