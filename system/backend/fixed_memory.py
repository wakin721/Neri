"""History-derived fixed-background hints for camera-local projections.

This channel is intentionally separate from the conservative camera rules in
``false_positive.py``. It only produces suspect markers and never participates
in automatic exclusion or archived-rule restoration.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from copy import copy as _copy
from dataclasses import dataclass
from contextlib import closing
from datetime import datetime
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
from threading import Event, Lock
import time
from typing import Any, Iterable, Mapping

from . import fixed_background
from . import false_positive_match as match

log = logging.getLogger(__name__)

_MIN_EVENTS = 2
_CACHE_LIMIT = 24
_EMPTY_SPECIES = {"空", "empty", "无"}
_SEED_SOURCES = {"box_annotation", "scoped_review"}
_HUMAN_SOURCES = {
    "box_annotation",
    "image_annotation",
    "cluster_review",
    "similar_review",
    "scoped_review",
    "manual",
    "human",
}
_CANCELLED = "Preview scan superseded"
_RECORD_FIELDS = (
    "检测时间", "capture_time", "width", "height", "media_type",
    "classification_scope", "video_mode", "is_video", "物种名称", "物种",
    "最低置信度", "feedback_status", "label_source",
)
_BOX_FIELDS = (
    "边界框", "bbox", "box", "xyxy", "bbox_xywh", "xywh",
    "frame_index", "frame_idx", "frame", "timestamp", "track_id", "trackId",
    "event_id", "group_id", "burst_group_id", "empty_burst_id", "sequence_id",
    "observation_id", "物种", "species", "feedback_status", "label_source",
    "false_positive_protected", "fixed_background_seed", "learning_excluded",
    "image_annotation_original", "auto", "automatic", "is_auto",
    "automatic_false_positive",
)
_FEATURE_FIELDS = (
    "raw_embedding", "embedding", "feature", "features", "dino_embedding",
    "dinov3_embedding", "raw_feature", "background_embedding",
    "background_feature", "background_vector", "bg_embedding", "bg_feature",
    "fp_features",
)

_cache: "OrderedDict[tuple[Any, ...], dict[str, Any]]" = OrderedDict()
_cache_lock = Lock()
_inflight: dict[tuple[Any, ...], Event] = {}


@dataclass(frozen=True)
class FixedProjection:
    annotations: dict[tuple[Path, int], dict[str, Any]]
    # None means the stored rules must be preserved (e.g. export cache miss or
    # unavailable matcher); an empty list means active history was revoked.
    rules: list[dict[str, Any]] | None


def _text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _path_text(path: Path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path))).replace("\\", "/")


def _camera_key(camera: Path) -> str:
    try:
        return _path_text(Path(camera).expanduser().resolve())
    except OSError:
        return _path_text(Path(camera).expanduser())


def _species(box: Mapping[str, Any]) -> str:
    for key in ("物种", "species"):
        value = box.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _whole_image_empty(record: Mapping[str, Any]) -> bool:
    return bool(match._whole_image_empty(record))


def _is_video(path: Path | None, record: Mapping[str, Any]) -> bool:
    if path is not None:
        return bool(match._is_video(Path(path), record))
    return (
        _text(record.get("media_type")).casefold() == "video"
        or _text(record.get("classification_scope")).casefold() == "video_track"
        or record.get("is_video") is True
    )


def is_explicit_empty(
    record: Mapping[str, Any],
    box: Mapping[str, Any],
    path: Path | None = None,
) -> bool:
    """Return whether a box is explicit, human-confirmed empty-history evidence."""
    if not isinstance(record, Mapping) or not isinstance(box, Mapping):
        return False
    marked_seed = box.get("fixed_background_seed") is True
    # Legacy ordinary-photo single-box empties remain governed exclusively by
    # the conservative min_events rule channel. Two-event history hints cover
    # explicit new multi-select seeds and manually emptied video observations.
    if not marked_seed and not _is_video(path, record):
        return False
    if record.get("annotation_review") or _whole_image_empty(record):
        return False
    if _text(box.get("feedback_status")).casefold() != "confirmed":
        return False
    if _species(box).casefold() not in _EMPTY_SPECIES:
        return False
    source = _text(box.get("label_source")).casefold()
    if source not in _SEED_SOURCES and not marked_seed:
        return False
    if source in {"auto", "automatic", "model", "image_annotation"}:
        return False
    for key in ("auto", "automatic", "is_auto", "automatic_false_positive"):
        if box.get(key) is True or record.get(key) is True:
            return False
    return True


def _is_manual_record(record: Mapping[str, Any]) -> bool:
    return (
        record.get("最低置信度") == "人工校验"
        or isinstance(record.get("image_annotation"), Mapping)
    )


def _is_protected_box(box: Mapping[str, Any]) -> bool:
    if not isinstance(box, Mapping):
        return True
    if box.get("false_positive_protected") is True:
        return True
    if _text(box.get("feedback_status")).casefold() in {"confirmed", "image_label"}:
        return True
    source = _text(box.get("label_source")).casefold()
    if source in _HUMAN_SOURCES:
        return True
    if box.get("image_annotation_original") is not None:
        return True
    if box.get("learning_excluded") is True:
        return True
    return _species(box).casefold() in _EMPTY_SPECIES


def _record_time(path: Path, record: Mapping[str, Any]) -> float:
    for key in ("检测时间", "capture_time"):
        value = record.get(key)
        if not value:
            continue
        try:
            text = str(value).strip().replace("Z", "+00:00")
            return datetime.fromisoformat(text).timestamp()
        except (ValueError, OverflowError, OSError):
            continue
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _event_id(record: Mapping[str, Any], box: Mapping[str, Any]) -> str:
    primary = {}
    for key in ("候选项", "candidates"):
        candidates = box.get(key)
        if isinstance(candidates, list) and candidates and isinstance(candidates[0], Mapping):
            primary = candidates[0]
            break
    for mapping in (box, primary, record):
        for key in (
            "event_id", "eventId", "photo_event_id", "group_event_id",
            "empty_burst_id", "burst_group_id", "group_id",
        ):
            value = _text(mapping.get(key))
            if value:
                return value
    return ""


def _seed_event_key(
    path: Path,
    index: int,
    record: Mapping[str, Any],
    box: Mapping[str, Any],
):
    """Collapse tracks that still belong to one independent capture event."""
    if _is_video(path, record):
        return ("video", _path_text(match._video_source(Path(path), record)))
    event = _event_id(record, box)
    if event:
        return ("event", event)
    return ("photo", _path_text(path))


def _record_stamp(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
        return int(stat.st_size), int(stat.st_mtime_ns)
    except OSError:
        return None


def _database_stamp(camera: Path) -> tuple[Any, ...] | None:
    db = Path(camera) / "detections.db"

    def side(path: Path):
        try:
            stat = path.stat()
            return (int(stat.st_size), int(stat.st_mtime_ns), int(stat.st_ino))
        except OSError:
            return None

    base = side(db)
    if base is None:
        return None
    return (base, side(db.with_name(db.name + "-wal")), side(db.with_name(db.name + "-journal")))


def _update_lightweight_fields(digest, mapping: Mapping[str, Any], fields) -> None:
    for key in fields:
        if key not in mapping:
            continue
        value = mapping.get(key)
        digest.update(key.encode("utf-8"))
        digest.update(b"=")
        digest.update(repr(value).encode("utf-8", "replace"))
        digest.update(b"\x1f")


def _records_fingerprint(
    camera: Path,
    records: Mapping[Path, Mapping[str, Any]],
    validated: set[Path],
    index_cache=None,
) -> str:
    digest = hashlib.sha256()
    db_stamp = _database_stamp(camera)
    validated_keys = sorted(_path_text(path) for path in validated)
    digest.update(repr(validated_keys).encode("utf-8"))
    stamps = getattr(index_cache, "stamps", None)
    stamps = stamps if isinstance(stamps, Mapping) else {}
    if db_stamp is not None:
        path_keys = sorted(_path_text(path) for path in records)
        # Keep the key identical across job-finish hooks and preview callers;
        # the camera database generation already covers annotation/new-task
        # changes without statting every media file again.
        digest.update(repr((db_stamp, path_keys)).encode("utf-8"))
        return digest.hexdigest()
    digest.update(b"no-db\n")
    for path in sorted(records, key=_path_text):
        record = records[path]
        digest.update(_path_text(path).encode("utf-8"))
        digest.update(b"\x1f")
        stamp = stamps.get(path)
        if stamp is None:
            stamp = _record_stamp(path)
        digest.update(repr(stamp).encode("ascii"))
        digest.update(b"\x1f")
        _update_lightweight_fields(digest, record, _RECORD_FIELDS)
        annotation = record.get("image_annotation")
        if isinstance(annotation, Mapping):
            digest.update(b"image_annotation=")
            digest.update(repr({
                key: annotation.get(key)
                for key in ("species", "物种", "label", "source", "count")
                if key in annotation
            }).encode("utf-8", "replace"))
            digest.update(b"\x1f")
        _update_lightweight_fields(digest, record, _FEATURE_FIELDS)
        boxes = record.get("检测框")
        if isinstance(boxes, list):
            for box in boxes:
                if not isinstance(box, Mapping):
                    digest.update(b"box=invalid\x1f")
                    continue
                _update_lightweight_fields(digest, box, _BOX_FIELDS)
                _update_lightweight_fields(digest, box, _FEATURE_FIELDS)
                digest.update(b"\x1e")
        digest.update(b"\n")
    return digest.hexdigest()


def _normalize_path_key(path: Path) -> str:
    return _path_text(Path(path))


def _has_two_seed_events(
    records: Mapping[Path, Mapping[str, Any]],
    ignored: set[str],
) -> bool:
    events = set()
    groups = set()
    for path in sorted(records, key=_path_text):
        record = records[path]
        if record.get("annotation_review"):
            continue
        boxes = record.get("检测框")
        if not isinstance(boxes, list):
            continue
        for index, box in enumerate(boxes):
            if not isinstance(box, Mapping) or not is_explicit_empty(record, box, path):
                continue
            identifier = match.evidence_id(path, index, dict(box))
            if identifier in ignored:
                continue
            events.add(_seed_event_key(path, index, record, box))
            groups.add(fixed_background.group_key(path, index, dict(box), record=record))
            if len(events) >= _MIN_EVENTS and len(groups) >= _MIN_EVENTS:
                return True
    return False


def _seed_groups(
    records: Mapping[Path, Mapping[str, Any]],
    ignored: set[str],
) -> tuple[
    list[list[tuple[Path, int]]],
    list[tuple[str, ...]],
    list[Any],
]:
    all_groups: dict[Any, list[tuple[Path, int]]] = defaultdict(list)
    eligible: list[tuple[Path, int, Any, str, Any]] = []
    for path in sorted(records, key=_path_text):
        record = records[path]
        if record.get("annotation_review"):
            continue
        boxes = record.get("检测框")
        if not isinstance(boxes, list):
            continue
        for index, box in enumerate(boxes):
            if not isinstance(box, Mapping):
                continue
            key = fixed_background.group_key(path, index, dict(box), record=record)
            if key[0] != "single" and not match._manual_positive_box(record, box):
                all_groups[key].append((path, index))
            if not is_explicit_empty(record, box, path):
                continue
            identifier = match.evidence_id(path, index, dict(box))
            if identifier in ignored:
                continue
            eligible.append((
                path,
                index,
                key,
                identifier,
                _seed_event_key(path, index, record, box),
            ))

    ordered: list[list[tuple[Path, int]]] = []
    evidence_by_group: list[set[str]] = []
    events_by_group: list[Any] = []
    group_positions: dict[Any, int] = {}
    for path, index, key, identifier, event_key in sorted(
        eligible, key=lambda item: (_path_text(item[0]), item[1])
    ):
        if key[0] == "single":
            group_position = len(ordered)
            ordered.append([(path, index)])
            evidence_by_group.append({identifier})
            events_by_group.append(event_key)
            continue
        group_position = group_positions.get(key)
        if group_position is None:
            group_position = len(ordered)
            group_positions[key] = group_position
            members = []
            seen = set()
            for member in all_groups.get(key, ()):
                if member not in seen:
                    seen.add(member)
                    members.append(member)
            if (path, index) not in seen:
                members.append((path, index))
            ordered.append(members)
            evidence_by_group.append(set())
            events_by_group.append(event_key)
        evidence_by_group[group_position].add(identifier)
    return (
        ordered,
        [tuple(sorted(group)) for group in evidence_by_group],
        events_by_group,
    )


def _candidate_keys(
    records: Mapping[Path, Mapping[str, Any]],
    validated: set[Path],
    skip: set[tuple[Path, int]],
) -> list[tuple[Path, int]]:
    validated_keys = {_normalize_path_key(path) for path in validated}
    skip_keys = {(_normalize_path_key(path), int(index)) for path, index in skip}
    candidates: list[tuple[Path, int]] = []
    for path in sorted(records, key=_path_text):
        record = records[path]
        if (
            _normalize_path_key(path) in validated_keys
            or record.get("annotation_review")
            or _is_manual_record(record)
        ):
            continue
        boxes = record.get("检测框")
        if not isinstance(boxes, list):
            continue
        for index, box in enumerate(boxes):
            if not isinstance(box, Mapping):
                continue
            if (_normalize_path_key(path), index) in skip_keys:
                continue
            if _is_protected_box(box):
                continue
            candidates.append((path, index))
    return candidates


def _camera_history(
    camera: Path,
    provided: Mapping[Path, Mapping[str, Any]],
    validated: set[Path],
    *,
    cancelled=None,
) -> tuple[dict[Path, Mapping[str, Any]] | None, set[Path], bool]:
    """Stream only potential evidence for incremental jobs, without loading all videos."""
    db = camera / "detections.db"
    records = dict(provided)
    flags = set(validated)
    if not db.is_file():
        return records, flags, False
    check = _cancel_check(cancelled)
    complete = True
    query = """
        SELECT d.image_filename, v.is_validated,
               CASE WHEN instr(d.detection_json, 'feedback_status')
                      OR instr(d.detection_json, 'image_annotation')
                    THEN d.detection_json END
        FROM detections d LEFT JOIN validation v ON v.image_filename=d.image_filename
    """
    try:
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            for i, (name, flag, raw) in enumerate(conn.execute(query)):
                if i % 32 == 0:
                    check()
                if not name or Path(name).name != name:
                    continue
                path = camera / name
                if path in provided and flag:
                    flags.add(path)
                if raw is None:
                    # Partial projections cannot replace all persisted camera rules.
                    if path not in provided:
                        complete = False
                    continue
                if path not in provided and (not path.is_file() or path.is_symlink()):
                    continue
                try:
                    record = json.loads(raw)
                except (TypeError, ValueError):
                    complete = False
                    continue
                if not isinstance(record, Mapping) or not record.get("检测框"):
                    continue
                if flag or _is_manual_record(record):
                    flags.add(path)
                if path not in provided:
                    if any(is_explicit_empty(record, box, path) for box in record["检测框"]):
                        records[path] = record
                    else:
                        complete = False
    except (OSError, sqlite3.Error, ValueError):
        log.warning("Could not read history for fixed background items in %s", camera, exc_info=True)
        return None, set(validated), False
    return records, flags, complete


def _cache_get(key):
    with _cache_lock:
        cached = _cache.get(key)
        if cached is not None:
            _cache.move_to_end(key)
        return cached


def _cache_put(key, value):
    with _cache_lock:
        _cache[key] = value
        _cache.move_to_end(key)
        while len(_cache) > _CACHE_LIMIT:
            _cache.popitem(last=False)


def invalidate(camera: Path | None = None) -> None:
    """Drop cached matches for one camera, or all cameras."""
    with _cache_lock:
        if camera is None:
            _cache.clear()
            return
        prefix = _camera_key(camera)
        for key in list(_cache):
            if key and key[0] == prefix:
                _cache.pop(key, None)


def _cancel_check(cancelled):
    def check():
        if cancelled is not None and cancelled():
            raise RuntimeError(_CANCELLED)
    return check


def _matches_for(
    camera: Path,
    records: Mapping[Path, Mapping[str, Any]],
    validated: set[Path],
    ignored: set[str],
    skip: set[tuple[Path, int]],
    *,
    allow_compute: bool,
    index_cache=None,
    cancelled=None,
    progress=None,
    photos_only=None,
) -> dict[str, Any] | None:
    skips = tuple(sorted(
        (_normalize_path_key(path), int(index)) for path, index in skip
    ))
    cache_key = (
        _camera_key(camera),
        _records_fingerprint(camera, records, validated, index_cache),
        tuple(sorted(_normalize_path_key(path) for path in validated)),
        tuple(sorted(ignored)),
        skips,
    )
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    if not allow_compute:
        return None

    check = _cancel_check(cancelled)
    if any(not isinstance(record, Mapping) or record.get("annotation_review")
           for record in records.values()):
        source_records = {
            path: record
            for path, record in records.items()
            if isinstance(record, Mapping) and not record.get("annotation_review")
        }
    else:
        source_records = records
    seed_groups, seed_evidence, seed_events = _seed_groups(source_records, ignored)
    if len(set(seed_events)) < _MIN_EVENTS:
        result = {
            "matches": [],
            "seed_groups": seed_groups,
            "seed_evidence": seed_evidence,
            "seed_events": seed_events,
        }
        _cache_put(cache_key, result)
        return result
    if not _candidate_keys(source_records, validated, skip):
        result = {
            "matches": [],
            "seed_groups": seed_groups,
            "seed_evidence": seed_evidence,
            "seed_events": seed_events,
        }
        _cache_put(cache_key, result)
        return result

    inflight = Event()
    with _cache_lock:
        existing = _cache.get(cache_key)
        if existing is not None:
            _cache.move_to_end(cache_key)
            return existing
        if cache_key in _inflight:
            return None
        _inflight[cache_key] = inflight
    try:
        check()
        matches = fixed_background.find_fixed_candidates(
            source_records,
            seed_groups,
            validated=set(validated),
            check=check,
            progress=progress,
            photos_only=photos_only,
            history=True,
        )
        check()
        normalized = []
        for row in matches or ():
            if not isinstance(row, Mapping):
                continue
            members = []
            for member in row.get("members") or ():
                if isinstance(member, (list, tuple)) and len(member) == 2:
                    members.append((Path(member[0]), int(member[1])))
            seed_indices = []
            for value in row.get("seed_indices") or ():
                if isinstance(value, int) and not isinstance(value, bool):
                    seed_indices.append(value)
            normalized.append({
                "path": Path(row.get("path")),
                "index": int(row.get("index", -1)),
                "score": row.get("score", 0.0),
                "reason": _text(row.get("reason")),
                "members": members,
                "seed_indices": seed_indices,
            })
        result = {
            "matches": normalized,
            "seed_groups": seed_groups,
            "seed_evidence": seed_evidence,
            "seed_events": seed_events,
        }
        _cache_put(cache_key, result)
        return result
    except RuntimeError as exc:
        if str(exc) == _CANCELLED or (cancelled is not None and cancelled()):
            raise
        log.warning("Fixed background matching failed for %s: %s", camera, exc)
        return None
    except Exception:
        if cancelled is not None and cancelled():
            raise RuntimeError(_CANCELLED)
        log.warning("Fixed background matching unavailable for %s", camera, exc_info=True)
        return None
    finally:
        with _cache_lock:
            _inflight.pop(cache_key, None)
        inflight.set()


def _created_for(
    indices: Iterable[int],
    seed_groups: list[list[tuple[Path, int]]],
    records: Mapping[Path, Mapping[str, Any]],
) -> float:
    latest = 0.0
    for index in indices:
        if index < 0 or index >= len(seed_groups):
            continue
        for path, box_index in seed_groups[index]:
            record = records.get(path)
            if isinstance(record, Mapping):
                latest = max(latest, _record_time(path, record))
    return latest if latest > 0 else time.time()


def _score(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return round(max(0.0, min(1.0, number)), 4)


def _rule_id(evidence: Iterable[str]) -> str:
    payload = "\x1f".join(sorted(set(evidence)))
    return "fpb-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _future_or_history_allowed(
    path: Path,
    record: Mapping[str, Any],
    created: float,
    settings: Mapping[str, Any],
) -> bool:
    apply_history = bool(settings.get("apply_history", True))
    apply_future = bool(settings.get("apply_future", True))
    if apply_history and apply_future:
        return True
    future = _record_time(path, record) > created
    return apply_future if future else apply_history


def project(
    camera: Path,
    records: Mapping[Path, Mapping[str, Any]],
    validated: set[Path],
    state: Mapping[str, Any],
    *,
    skip_candidates: set[tuple[Path, int]] | None = None,
    allow_compute: bool = True,
    index_cache=None,
    cancelled=None,
    progress=None,
    photos_only=None,
) -> FixedProjection:
    """Project cached/history fixed-background matches as suspect-only hints."""
    settings = state.get("settings") if isinstance(state, Mapping) else {}
    if not isinstance(settings, Mapping):
        settings = {}
    if not bool(settings.get("enabled", True)):
        return FixedProjection({}, None)

    ignored = {
        str(item).strip()
        for item in (state.get("ignored") or ())
        if str(item).strip()
    } if isinstance(state, Mapping) else set()
    if not _has_two_seed_events(records, ignored):
        return FixedProjection({}, [])
    skip = set(skip_candidates or ())
    raw = _matches_for(
        camera,
        records,
        validated,
        ignored,
        skip,
        allow_compute=allow_compute,
        index_cache=index_cache,
        cancelled=cancelled,
        progress=progress,
        photos_only=photos_only,
    )
    if raw is None:
        return FixedProjection({}, None)

    seed_groups = raw["seed_groups"]
    seed_evidence = raw["seed_evidence"]
    seed_events = raw["seed_events"]
    if len(set(seed_events)) < _MIN_EVENTS:
        return FixedProjection({}, [])
    evidence_by_event: dict[Any, set[str]] = defaultdict(set)
    for group_index, event_key in enumerate(seed_events):
        evidence_by_event[event_key].update(seed_evidence[group_index])

    by_path = {_normalize_path_key(path): Path(path) for path in records}
    seed_members = {
        (path, index) for group in seed_groups for path, index in group
    }
    skip_keys = {(_normalize_path_key(path), int(index)) for path, index in skip}
    protected_paths = {_normalize_path_key(path) for path in validated}
    previous = {
        str(rule.get("rule_id")): rule
        for rule in (state.get("fixed_rules") or ())
        if isinstance(rule, Mapping) and rule.get("rule_id")
    } if isinstance(state, Mapping) else {}

    merged: dict[tuple[Path, int], dict[str, Any]] = {}
    for row in raw["matches"]:
        original_path = Path(row["path"])
        indices = sorted({
            value for value in row["seed_indices"]
            if isinstance(value, int) and 0 <= value < len(seed_groups)
        })
        event_keys = {seed_events[group_index] for group_index in indices}
        if len(event_keys) < _MIN_EVENTS:
            continue
        evidence = {
            identifier
            for event_key in event_keys
            for identifier in evidence_by_event[event_key]
        }
        if not evidence:
            continue
        rule_id = _rule_id(evidence)
        created = float(previous[rule_id].get("created", 0.0)) if rule_id in previous else 0.0
        if created <= 0:
            created = _created_for(indices, seed_groups, records)
        score = _score(row["score"])
        reason = _text(row["reason"]) or (
            f"同机位固定背景相似（{len(event_keys)}个独立事件人工标空），仅作待复核提示"
        )
        members = list(row.get("members") or ())
        if not members:
            members = [(original_path, int(row["index"]))]
        seen_members = set()
        for raw_member_path, raw_member_index in members:
            member_path = by_path.get(_normalize_path_key(Path(raw_member_path)))
            if member_path is None:
                continue
            member_index = int(raw_member_index)
            member_key = (member_path, member_index)
            if member_key in seen_members:
                continue
            seen_members.add(member_key)
            record = records[member_path]
            boxes = record.get("检测框")
            if not isinstance(boxes, list) or member_index < 0 or member_index >= len(boxes):
                continue
            box = boxes[member_index]
            if not isinstance(box, Mapping):
                continue
            if member_key in seed_members:
                continue
            if (_normalize_path_key(member_path), member_index) in skip_keys:
                continue
            if (
                _normalize_path_key(member_path) in protected_paths
                or record.get("annotation_review")
                or _is_manual_record(record)
                or _is_protected_box(box)
            ):
                continue
            if not _future_or_history_allowed(member_path, record, created, settings):
                continue
            current = merged.get(member_key)
            if current is None:
                merged[member_key] = {
                    "path": member_path,
                    "index": member_index,
                    "rule_id": rule_id,
                    "events": len(event_keys),
                    "evidence": tuple(sorted(evidence)),
                    "seed_indices": set(indices),
                    "event_keys": set(event_keys),
                    "score": score,
                    "reason": reason,
                    "created": created,
                }
            else:
                current["seed_indices"].update(indices)
                current["evidence"] = tuple(
                    sorted(set(current["evidence"]).union(evidence))
                )
                current["rule_id"] = _rule_id(current["evidence"])
                current["event_keys"].update(event_keys)
                current["events"] = len(current["event_keys"])
                if score > current["score"]:
                    current["score"] = score
                    current["reason"] = reason

    show = bool(settings.get("show_boxes", True))
    annotations: dict[tuple[Path, int], dict[str, Any]] = {}
    rules_by_id: dict[str, dict[str, Any]] = {}
    for candidate_key in sorted(
        merged, key=lambda item: (_path_text(item[0]), item[1])
    ):
        candidate = merged[candidate_key]
        rule_id = candidate["rule_id"]
        marker = {
            "rule_id": rule_id,
            "number": 0,
            "kind": "fixed_background",
            "level": "suspect",
            "events": int(candidate["events"]),
            "score": float(candidate["score"]),
            "reason": candidate["reason"],
            "exclude": False,
            "show": show,
        }
        annotations[candidate_key] = marker
        rule = rules_by_id.get(rule_id)
        if rule is None:
            source_paths = []
            for group_index in candidate["seed_indices"]:
                if 0 <= group_index < len(seed_groups):
                    source_paths.extend(path.name for path, _ in seed_groups[group_index])
            rule = {
                "rule_id": rule_id,
                "number": 0,
                "kind": "fixed_background",
                "level": "suspect",
                "hint_only": True,
                "events": int(candidate["events"]),
                "score": float(candidate["score"]),
                "reason": (
                    f"固定背景线索（{candidate['events']}个独立事件人工标空），"
                    "仅作待复核提示"
                ),
                "evidence": list(candidate["evidence"]),
                "source_names": sorted(set(source_paths)),
                "created": float(candidate["created"]),
                "high_count": 0,
                "suspect_count": 0,
            }
            rules_by_id[rule_id] = rule
        rule["events"] = max(int(rule["events"]), int(candidate["events"]))
        rule["score"] = max(float(rule["score"]), float(candidate["score"]))
        rule["suspect_count"] = int(rule["suspect_count"]) + 1
    rules = sorted(
        rules_by_id.values(),
        key=lambda rule: (-int(rule["events"]), rule["rule_id"]),
    )
    # Both families share the camera's visible numbering, including rules
    # created when an incremental job finishes before the next preview.
    next_number = max(int(state.get("next_number", 1)),
                      max((r.get("number", 0) for r in state.get("rules", [])), default=0) + 1)
    for rule in rules:
        old = previous.get(rule["rule_id"])
        if old and old.get("number", 0) > 0:
            rule["number"] = old["number"]
        else:
            rule["number"] = next_number
            next_number += 1
    for marker in annotations.values():
        marker["number"] = rules_by_id[marker["rule_id"]]["number"]
    return FixedProjection(annotations, rules)


def annotate_items(
    items,
    *,
    validated: set[Path] | None = None,
    index_cache=None,
    allow_compute: bool = True,
    persist_rules: bool = True,
    cancelled=None,
    progress=None,
) -> list:
    """Return copy-on-write job results with cached/history fixed hints.

    Missing same-camera history is read read-only from ``detections.db`` so
    incremental jobs can match against old evidence. Inputs and detection
    databases are never modified; cache entries contain only immutable match
    metadata, never live camera/result objects.
    """
    result = list(items)
    grouped: dict[Path, list[tuple[int, Path, Any, Mapping[str, Any]]]] = defaultdict(list)
    for position, item in enumerate(result):
        raw_path = getattr(item, "path", None)
        data = getattr(item, "detection_data", None)
        if not raw_path or not isinstance(data, Mapping):
            continue
        path = Path(raw_path)
        grouped[path.parent].append((position, path, item, data))

    from .annotation_review import review_snapshot, with_annotation_review
    from .false_positive import _load, _store_fixed_rules

    history = review_snapshot()
    for camera, entries in grouped.items():
        state = _load(camera)
        if not state.get("settings", {}).get("enabled", True):
            continue
        provided = {path: data for _, path, _, data in entries}
        protected = {
            Path(path) for path in validated
        } if validated is not None else set()
        protected.update(
            path for _, path, item, _ in entries
            if getattr(item, "validated", None) is True
        )
        records, complete_records, complete = _camera_history(
            camera, provided, protected, cancelled=cancelled,
        )
        if records is None:
            continue
        records = {
            path: with_annotation_review(
                path, data, path in complete_records, history=history,
            )
            for path, data in records.items()
        }
        existing = set()
        for path, data in records.items():
            boxes = data.get("检测框")
            if not isinstance(boxes, list):
                continue
            for index, box in enumerate(boxes):
                if isinstance(box, Mapping) and isinstance(box.get("false_positive"), Mapping):
                    existing.add((path, index))
        projection = project(
            camera,
            records,
            complete_records,
            state,
            skip_candidates=existing,
            allow_compute=allow_compute,
            index_cache=index_cache,
            cancelled=cancelled,
            progress=progress,
        )
        if persist_rules and complete and projection.rules is not None:
            _store_fixed_rules(camera, state, projection.rules)
        by_path = defaultdict(dict)
        for (path, index), marker in projection.annotations.items():
            by_path[path][index] = marker
        for position, path, item, data in entries:
            boxes = data.get("检测框")
            if not isinstance(boxes, list):
                continue
            markers = by_path.get(path)
            if not markers:
                continue
            updated_boxes = list(boxes)
            for index, marker in markers.items():
                if 0 <= index < len(updated_boxes) and isinstance(updated_boxes[index], Mapping):
                    updated_boxes[index] = {
                        **updated_boxes[index],
                        "false_positive": dict(marker),
                    }
            updated_data = {**data, "检测框": updated_boxes}
            clone = item.model_copy(update={"detection_data": updated_data}) if hasattr(item, "model_copy") else None
            if clone is None:
                try:
                    clone = _copy(item)
                    setattr(clone, "detection_data", updated_data)
                except Exception:
                    continue
            result[position] = clone
    return result
