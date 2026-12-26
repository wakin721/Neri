"""Camera-local false-positive memory. Automatic decisions are projections only."""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import sqlite3
import time

from system.dino.state import default_state_root
from .annotation_review import review_snapshot, with_annotation_review

log = logging.getLogger(__name__)

DEFAULTS = dict(enabled=True, min_events=3, position="high", appearance="high",
                apply_history=True, apply_future=True, export_exclude=True, show_boxes=True)
_PREVIEW_SCAN_SUPERSEDED = "Preview scan superseded"


def _raise_if_cancelled(cancelled) -> None:
    if cancelled is not None and cancelled():
        raise RuntimeError(_PREVIEW_SCAN_SUPERSEDED)


def strip_false_positive_markers(data: dict) -> dict:
    """Copy-on-write removal of transient markers from one preview record."""
    boxes = data.get("检测框")
    if not isinstance(boxes, list):
        return data
    if not any(isinstance(box, dict) and "false_positive" in box for box in boxes):
        return data
    return {
        **data,
        "检测框": [
            {key: value for key, value in box.items() if key != "false_positive"}
            if isinstance(box, dict) else box
            for box in boxes
        ],
    }


def _state_file() -> Path:
    return default_state_root() / "fixed_false_positives.sqlite3"


def _key(camera: Path) -> str:
    return os.path.normcase(str(camera.resolve()))


def _load(camera: Path) -> dict:
    db = _state_file()
    if db.exists():
        with closing(sqlite3.connect(db)) as conn:
            row = conn.execute("SELECT data FROM cameras WHERE path=?", (_key(camera),)).fetchone()
            if row:
                return json.loads(row[0])
    return {"settings": dict(DEFAULTS), "rules": [], "ignored": [], "next_number": 1}


def _store(camera: Path, state: dict, *, expected: dict, check=None) -> bool:
    """A long-running preview must never undo a newer settings change."""
    db = _state_file()
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS cameras(path TEXT PRIMARY KEY,data TEXT NOT NULL)")
        conn.execute("BEGIN IMMEDIATE")
        key = _key(camera)
        row = conn.execute("SELECT data FROM cameras WHERE path=?", (key,)).fetchone()
        if row and json.loads(row[0]) != expected:
            return False
        if check is not None:
            check()
        conn.execute("INSERT OR REPLACE INTO cameras VALUES (?,?)",
                     (key, json.dumps(state, ensure_ascii=False)))
    return True


def _is_manual(data: dict) -> bool:
    return data.get("最低置信度") == "人工校验" or isinstance(data.get("image_annotation"), dict)


def _record_time(path: Path, data: dict) -> float:
    try:
        return datetime.fromisoformat(str(data.get("检测时间"))).timestamp()
    except (ValueError, OverflowError, OSError):
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0


def _project(camera, records, validated, *, index_cache=None, check_current=None,
             cancelled=None, progress=None, for_export=False):
    _raise_if_cancelled(cancelled)
    total = len(records)
    if progress is not None:
        progress(0, total)
    _raise_if_cancelled(cancelled)
    state = _load(camera)
    _raise_if_cancelled(cancelled)
    settings = state["settings"]
    if not settings["enabled"]:
        if progress is not None:
            progress(total, total)
        return {}
    # An explicit keep is positive evidence even if its species is still unknown.
    protected = set(validated)
    inputs = {}
    evidence_files = {}
    quarantined = set()
    from .false_positive_match import evidence_id
    for path, data in records.items():
        _raise_if_cancelled(cancelled)
        if data.get("annotation_review"):
            quarantined.add(path.name.casefold())
            continue
        if _is_manual(data):
            protected.add(path)
        boxes = data.get("检测框")
        if not isinstance(boxes, list) or not boxes:
            continue
        updated = None
        for index, box in enumerate(boxes):
            _raise_if_cancelled(cancelled)
            if not isinstance(box, dict):
                continue
            if box.get("false_positive_protected"):
                if updated is None:
                    updated = list(boxes)
                updated[index] = dict(box, feedback_status="confirmed", label_source="box_annotation")
            elif box.get("fixed_background_seed") is True and (
                    box.get("物种") == "空" and box.get("feedback_status") == "confirmed"):
                # Fixed-background seeds feed the suspect-only history channel.
                # Keep this copied old-rule input protected without allowing it
                # to lower or reconstruct the conservative exclusion rules.
                if updated is None:
                    updated = list(boxes)
                updated[index] = {
                    key: value for key, value in box.items()
                    if key != "fixed_background_seed"
                }
                updated[index]["label_source"] = "fixed_background_seed"
            elif (box.get("物种") == "空" and box.get("feedback_status") == "confirmed"
                  and box.get("label_source") == "box_annotation"):
                evidence_files[evidence_id(path, index, box)] = path.name
        inputs[path] = data if updated is None else dict(data, 检测框=updated)
    rules = []
    matches = {}
    modes = [settings["position"], settings["appearance"]]
    # A later card may contain none of the original photos. Only reuse saved
    # descriptors when all source files are gone, never after a local undo.
    archived = []
    for rule in state["rules"]:
        _raise_if_cancelled(cancelled)
        if not (rule.get("prototype") and rule.get("source_names")):
            continue
        if any(name.casefold() in quarantined for name in rule["source_names"]):
            continue
        source_present = False
        for name in rule["source_names"]:
            _raise_if_cancelled(cancelled)
            if (camera / name).is_file():
                source_present = True
                break
        if not source_present:
            archived.append(rule)
    reusable = []
    for rule in archived:
        _raise_if_cancelled(cancelled)
        if rule.get("modes") == modes:
            reusable.append(rule)
    evaluated_old_rules = False
    if len(evidence_files) >= settings["min_events"] or reusable:
        _raise_if_cancelled(cancelled)
        evaluated_old_rules = True
        from .false_positive_match import evaluate_camera
        evaluate_kwargs = {}
        if cancelled is not None:
            evaluate_kwargs["cancelled"] = cancelled
        if progress is not None:
            forwarded_progress = progress
            if len(inputs) != total:
                def forwarded_progress(done, inner_total):
                    mapped = 0 if inner_total <= 0 else min(
                        total, int(done) * total // int(inner_total)
                    )
                    progress(mapped, total)
            evaluate_kwargs["progress"] = forwarded_progress
        matches = evaluate_camera(
            inputs,
            validated=protected,
            rules=rules,
            index_cache=index_cache,
            settings={**settings, "ignored_evidence": state["ignored"],
                      "archived_rules": reusable},
            **evaluate_kwargs,
        )
        _raise_if_cancelled(cancelled)
    previous = {}
    for stored in state["rules"]:
        _raise_if_cancelled(cancelled)
        previous[stored["rule_id"]] = stored
    number = state["next_number"]
    now = time.time()
    active = {}
    assigned = set()
    for rule in rules:
        _raise_if_cancelled(cancelled)
        related = rule.pop("related_evidence", [])
        combined = set(rule["evidence"])
        for evidence in related:
            _raise_if_cancelled(cancelled)
            combined.add(evidence)
        rule["evidence"] = sorted(combined)
        old = previous.get(rule["rule_id"])
        if old is None:
            for stored in previous.values():
                _raise_if_cancelled(cancelled)
                if set(stored["evidence"]).intersection(rule["evidence"]):
                    old = stored
                    break
        if old and old["number"] in assigned:
            old = None
        source_set = set()
        for evidence in rule["evidence"]:
            _raise_if_cancelled(cancelled)
            if evidence in evidence_files:
                source_set.add(evidence_files[evidence])
        sources = sorted(source_set)
        rule.update(number=old["number"] if old else number, modes=modes,
                    source_names=sources or (old or {}).get("source_names", []),
                    created=old["created"] if old else now, high_count=0, suspect_count=0)
        assigned.add(rule["number"])
        if old is None:
            number += 1
        active[rule["rule_id"]] = rule
    annotations = {}
    for (path, index), result in matches.items():
        _raise_if_cancelled(cancelled)
        rule = active.get(result["rule_id"])
        if path in protected or not rule:
            continue
        box = records[path]["检测框"][index]
        if (box.get("feedback_status") in {"confirmed", "image_label"}
                or box.get("false_positive_protected") or box.get("物种") == "空"):
            continue
        if not (settings["apply_history"] and settings["apply_future"]):
            future = _record_time(path, records[path]) > rule["created"]
            if not settings["apply_future" if future else "apply_history"]:
                continue
        high = (result["level"] == "high" and rule["events"] >= settings["min_events"]
                and box.get("frame_index") is None)
        rule["high_count" if high else "suspect_count"] += 1
        annotations[path, index] = dict(
            rule_id=rule["rule_id"], number=rule["number"], level="high" if high else "suspect",
            events=rule["events"], score=float(result["score"]), reason=result["reason"],
            exclude=bool(high and settings["export_exclude"]), show=settings["show_boxes"],
        )
    # Do not discard dormant archived rules when the minimum or mode changes.
    for rule in archived:
        _raise_if_cancelled(cancelled)
        if rule["rule_id"] not in active:
            rules.append({**rule, "high_count": 0, "suspect_count": 0})
    fixed_rules = None
    try:
        from . import fixed_memory

        fixed_progress = None
        if progress is not None and not evaluated_old_rules:
            last_fixed_progress = 0

            def fixed_progress(phase, done, inner_total, fraction):
                nonlocal last_fixed_progress
                _raise_if_cancelled(cancelled)
                try:
                    ratio = float(fraction)
                except (TypeError, ValueError, OverflowError):
                    ratio = float(done) / float(inner_total) if inner_total else 1.0
                mapped = min(total, int(max(0.0, min(1.0, ratio)) * total))
                last_fixed_progress = max(last_fixed_progress, mapped)
                progress(last_fixed_progress, total)

        fixed_projection = fixed_memory.project(
            camera,
            records,
            protected,
            {**state, "next_number": number},
            skip_candidates=set(annotations),
            allow_compute=not for_export,
            index_cache=index_cache,
            cancelled=cancelled,
            progress=fixed_progress,
        )
    except RuntimeError:
        raise
    except Exception:
        log.warning("Fixed background projection unavailable for %s", camera, exc_info=True)
        fixed_projection = None
    if fixed_projection is not None:
        fixed_rules = fixed_projection.rules
        for fixed_rule in fixed_rules or ():
            number = max(number, fixed_rule["number"] + 1)
        for key, marker in fixed_projection.annotations.items():
            if key not in annotations:
                annotations[key] = marker
    rules_changed = rules != state["rules"]
    fixed_changed = (
        fixed_rules is not None
        and fixed_rules != state.get("fixed_rules", [])
    )
    if rules_changed or fixed_changed:
        if check_current is not None:
            check_current()
        _raise_if_cancelled(cancelled)
        stored_state = {**state, "rules": rules, "next_number": number}
        if fixed_rules is not None and (fixed_rules or "fixed_rules" in state):
            stored_state["fixed_rules"] = fixed_rules
        if cancelled is None:
            stored = _store(camera, stored_state, expected=state)
        else:
            stored = _store(
                camera,
                stored_state,
                expected=state,
                check=lambda: _raise_if_cancelled(cancelled),
            )
        if not stored:
            if check_current is not None:
                raise RuntimeError("机位规则已变更，请重新读取")
            if progress is not None:
                progress(total, total)
            return {}
    _raise_if_cancelled(cancelled)
    if progress is not None:
        progress(total, total)
    return annotations


def annotate_records(records: dict[Path, dict], validated: set[Path], *, for_export=False,
                     index_cache=None, check_current=None, cancelled=None, progress=None,
                     review_history=None):
    """Return a copy-on-write projection for a complete directory scan or export."""
    _raise_if_cancelled(cancelled)
    grouped = defaultdict(dict)
    output = {}
    history = review_snapshot() if review_history is None else review_history
    for path, data in records.items():
        _raise_if_cancelled(cancelled)
        # Do not trust a stale projection serialized by another client.
        data = strip_false_positive_markers(data)
        data = with_annotation_review(path, data, path in validated, history=history)
        _raise_if_cancelled(cancelled)
        output[path] = data
        grouped[path.parent][path] = data
    for camera, local in grouped.items():
        _raise_if_cancelled(cancelled)
        local_validated = validated.intersection(local)
        _raise_if_cancelled(cancelled)
        project_kwargs = {}
        if cancelled is not None:
            project_kwargs["cancelled"] = cancelled
        if progress is not None:
            project_kwargs["progress"] = progress
        try:
            markers = _project(camera, local, local_validated,
                               index_cache=index_cache, check_current=check_current,
                               for_export=for_export,
                               **project_kwargs)
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as error:
            if check_current is not None:
                raise
            _raise_if_cancelled(cancelled)
            # Missing, unreadable or incompatible evidence must never drop an animal.
            log.warning("Fixed false positive review unavailable for %s: %s", camera, error)
            continue
        for (path, index), marker in markers.items():
            _raise_if_cancelled(cancelled)
            if output[path] is local[path]:
                output[path] = dict(local[path], 检测框=list(local[path]["检测框"]))
            boxes = output[path]["检测框"]
            boxes[index] = dict(boxes[index], false_positive=marker)
    return output


def _store_fixed_rules(camera: Path, state: dict, rules: list[dict] | None) -> bool:
    """Persist only the suspect-only history rule metadata after a projection."""
    if rules is None or rules == state.get("fixed_rules", []):
        return True
    stored_state = {**state}
    for rule in rules:
        stored_state["next_number"] = max(stored_state["next_number"], rule["number"] + 1)
    if rules or "fixed_rules" in state:
        stored_state["fixed_rules"] = rules
    return _store(camera, stored_state, expected=state)


def camera_settings(camera_path, changes=None, forget=()):
    camera = Path(camera_path).expanduser().resolve()
    if not camera.is_dir():
        raise ValueError("机位目录不存在")
    state = _load(camera)
    stored_rules = list(state.get("rules") or ())
    fixed_rules = list(state.get("fixed_rules") or ())
    if changes is not None or forget:
        ignored = set(state["ignored"])
        forgotten = set(forget or ())
        for rule in [*stored_rules, *fixed_rules]:
            if rule["rule_id"] in forgotten:
                ignored.update(rule["evidence"])
                ignored.update(rule.get("related_evidence") or ())
        new = {**state, "settings": {**state["settings"], **(changes or {})},
               "ignored": sorted(ignored),
               "rules": [r for r in stored_rules if r["rule_id"] not in forgotten]}
        if fixed_rules or "fixed_rules" in state:
            new["fixed_rules"] = [
                r for r in fixed_rules if r["rule_id"] not in forgotten
            ]
        if not _store(camera, new, expected=state):
            raise ValueError("机位规则已更新，请重新打开后再保存")
        state = new
    visible_rules = [*(state.get("rules") or ()), *(state.get("fixed_rules") or ())]
    return {"settings": state["settings"], "camera_path": str(camera),
            "rules": [{k: v for k, v in r.items()
                       if k not in {"evidence", "source_names", "prototype"}}
                      for r in visible_rules]}
