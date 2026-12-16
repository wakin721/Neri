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


def _store(camera: Path, state: dict, *, expected: dict) -> bool:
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


def _project(camera, records, validated, *, index_cache=None, check_current=None):
    state = _load(camera)
    settings = state["settings"]
    if not settings["enabled"]:
        return {}
    # An explicit keep is positive evidence even if its species is still unknown.
    protected = set(validated)
    inputs = {}
    evidence_files = {}
    quarantined = set()
    from .false_positive_match import evidence_id
    for path, data in records.items():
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
            if not isinstance(box, dict):
                continue
            if box.get("false_positive_protected"):
                if updated is None:
                    updated = list(boxes)
                updated[index] = dict(box, feedback_status="confirmed", label_source="box_annotation")
            elif (box.get("物种") == "空" and box.get("feedback_status") == "confirmed"
                  and box.get("label_source") == "box_annotation"):
                evidence_files[evidence_id(path, index, box)] = path.name
        inputs[path] = data if updated is None else dict(data, 检测框=updated)
    rules = []
    matches = {}
    modes = [settings["position"], settings["appearance"]]
    # A later card may contain none of the original photos. Only reuse saved
    # descriptors when all source files are gone, never after a local undo.
    archived = [
        rule for rule in state["rules"]
        if rule.get("prototype") and rule.get("source_names")
        and not any(name.casefold() in quarantined for name in rule["source_names"])
        and not any((camera / name).is_file() for name in rule["source_names"])
    ]
    reusable = [rule for rule in archived if rule.get("modes") == modes]
    if len(evidence_files) >= settings["min_events"] or reusable:
        from .false_positive_match import evaluate_camera
        matches = evaluate_camera(inputs, validated=protected, rules=rules,
                                  index_cache=index_cache,
                                  settings={**settings, "ignored_evidence": state["ignored"],
                                            "archived_rules": reusable})
    previous = {rule["rule_id"]: rule for rule in state["rules"]}
    number = state["next_number"]
    now = time.time()
    active = {}
    assigned = set()
    for rule in rules:
        rule["evidence"] = sorted(set(rule["evidence"]).union(rule.pop("related_evidence", [])))
        old = previous.get(rule["rule_id"])
        if old is None:
            old = next((r for r in previous.values()
                        if set(r["evidence"]).intersection(rule["evidence"])), None)
        if old and old["number"] in assigned:
            old = None
        sources = sorted({evidence_files[eid] for eid in rule["evidence"] if eid in evidence_files})
        rule.update(number=old["number"] if old else number, modes=modes,
                    source_names=sources or (old or {}).get("source_names", []),
                    created=old["created"] if old else now, high_count=0, suspect_count=0)
        assigned.add(rule["number"])
        if old is None:
            number += 1
        active[rule["rule_id"]] = rule
    annotations = {}
    for (path, index), result in matches.items():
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
    rules.extend({**rule, "high_count": 0, "suspect_count": 0} for rule in archived
                 if rule["rule_id"] not in active)
    if rules != state["rules"]:
        if check_current is not None:
            check_current()
        if not _store(camera, {**state, "rules": rules, "next_number": number}, expected=state):
            if check_current is not None:
                raise RuntimeError("机位规则已变更，请重新读取")
            return {}
    return annotations


def annotate_records(records: dict[Path, dict], validated: set[Path], *, for_export=False,
                     index_cache=None, check_current=None):
    """Return a copy-on-write projection for a complete directory scan or export."""
    grouped = defaultdict(dict)
    output = {}
    history = review_snapshot()
    for path, data in records.items():
        # Do not trust a stale projection serialized by another client.
        boxes = data.get("检测框")
        if isinstance(boxes, list) and any(isinstance(b, dict) and "false_positive" in b for b in boxes):
            data = dict(data, 检测框=[{k: v for k, v in b.items() if k != "false_positive"}
                                      if isinstance(b, dict) else b for b in boxes])
        data = with_annotation_review(path, data, path in validated, history=history)
        output[path] = data
        grouped[path.parent][path] = data
    for camera, local in grouped.items():
        try:
            markers = _project(camera, local, validated.intersection(local),
                               index_cache=index_cache, check_current=check_current)
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as error:
            if check_current is not None:
                raise
            # Missing, unreadable or incompatible evidence must never drop an animal.
            log.warning("Fixed false positive review unavailable for %s: %s", camera, error)
            continue
        for (path, index), marker in markers.items():
            if output[path] is local[path]:
                output[path] = dict(local[path], 检测框=list(local[path]["检测框"]))
            boxes = output[path]["检测框"]
            boxes[index] = dict(boxes[index], false_positive=marker)
    return output


def camera_settings(camera_path, changes=None, forget=()):
    camera = Path(camera_path).expanduser().resolve()
    if not camera.is_dir():
        raise ValueError("机位目录不存在")
    state = _load(camera)
    if changes is not None or forget:
        ignored = set(state["ignored"])
        for rule in state["rules"]:
            if rule["rule_id"] in forget:
                ignored.update(rule["evidence"])
        new = {**state, "settings": {**state["settings"], **(changes or {})},
               "ignored": sorted(ignored),
               "rules": [r for r in state["rules"] if r["rule_id"] not in forget]}
        if not _store(camera, new, expected=state):
            raise ValueError("机位规则已更新，请重新打开后再保存")
        state = new
    return {"settings": state["settings"], "camera_path": str(camera),
            "rules": [{k: v for k, v in r.items()
                       if k not in {"evidence", "source_names", "prototype"}} for r in state["rules"]]}
