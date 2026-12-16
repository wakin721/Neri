"""Read-only checks for contradictory labels and legacy batch exclusions."""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from functools import lru_cache
import json
import logging
import math
from pathlib import Path
import sqlite3

from system.dino.state import default_state_root

log = logging.getLogger(__name__)


def _rect(box):
    values = box.get("边界框") or box.get("bbox")
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        return None
    try:
        rect = tuple(float(v) for v in values)
    except (TypeError, ValueError, OverflowError):
        return None
    if all(map(math.isfinite, rect)) and rect[0] < rect[2] and rect[1] < rect[3]:
        return rect
    return None


def _identity(box):
    return str(box.get("observation_id") or ""), _rect(box), box.get("frame_index")


def _stamp(path):
    try:
        info = path.stat()
        return info.st_mtime_ns, info.st_size
    except FileNotFoundError:
        return None


@lru_cache(maxsize=2)
def _batch_index(db, stamp, wal_stamp):
    """Keep only original box identities. The journal also contains model arrays."""
    index = defaultdict(list)
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=1)) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                            "AND name='false_positive_batches'").fetchone():
            return {}
        for camera, raw in conn.execute("SELECT camera, changes FROM false_positive_batches"):
            for name, before, _ in json.loads(raw):
                path = Path(camera) / name
                if path.parent != Path(camera):
                    continue
                for box in json.loads(before).get("检测框", []):
                    if isinstance(box, dict) and box.get("物种") != "空":
                        index[path].append(_identity(box))
    return dict(index)


def _legacy_index():
    db = default_state_root() / "dinov3_learning.sqlite3"
    try:
        stamp = _stamp(db)
        if stamp is None:
            return {}
        return _batch_index(db, stamp, _stamp(Path(str(db) + "-wal")))
    except (OSError, sqlite3.Error, ValueError, TypeError, AttributeError) as error:
        log.warning("Cannot check previous batch exclusions: %s", error)
        return None


def _same_box(box, original):
    identifier, rect, frame = _identity(box)
    prev_id, prev_rect, prev_frame = original
    if frame != prev_frame:
        return False
    if identifier and prev_id:
        return identifier == prev_id
    return rect is not None and rect == prev_rect


def _separate(box, kept):
    rect = _rect(box)
    if rect is None:
        return False
    x, y, r, t = rect
    for other in kept:
        bounds = _rect(other)
        if not bounds:
            return False
        a, b, c, d = bounds
        if max(x, a) < min(r, c) and max(y, b) < min(t, d):
            return False
    return True


def review_snapshot():
    """Lazy, request-local journal snapshot shared by every box in a scan."""
    return lru_cache(maxsize=1)(_legacy_index)


def review_issue(path: Path, data: dict, validated=False, *, history=None) -> dict | None:
    boxes = data.get("检测框")
    if not isinstance(boxes, list) or not boxes:
        return None
    confirmed = [box for box in boxes if isinstance(box, dict)
                 and box.get("feedback_status") == "confirmed"
                 and box.get("label_source") != "image_annotation"]
    if not confirmed:
        return None
    from .box_restore import manual_summary, whole_image_state

    whole = whole_image_state(manual_summary(data, validated))
    if whole.is_empty:
        if any(box.get("物种") not in (None, "", "空", "Unknown")
               and box.get("label_source") == "box_annotation" for box in confirmed):
            return {"kind": "conflict", "reason": "整图标为空，但仍有人工确认的目标框。请核对整图标注。"}
        return None
    excluded = [b for b in confirmed if b.get("物种") == "空"]
    if not excluded:
        return None
    kept = [b for b in boxes if isinstance(b, dict) and b.get("物种") != "空"]
    if whole.has_species and not kept:
        return {"kind": "conflict", "reason": "整图已人工标注有目标，但检测框全部标空。请核对并恢复误标的框。"}

    # Only flag exclusions traceable to an old batch. An overlapping duplicate
    # next to a retained target is not evidence of an annotation conflict.
    legacy = [b for b in excluded if b.get("empty_review_version") in (None, 0, 1, "1")
              and b.get("label_source") == "box_annotation"]
    if not legacy:
        return None
    index = (history or _legacy_index)()
    if index is None:
        return {"kind": "risk", "reason": "批量标空记录暂时无法读取，已暂停使用此文件的误检记忆。"}
    originals = index.get(path, ())
    for box in legacy:
        if not any(_same_box(box, old) for old in originals):
            continue
        others = [b for b in kept if b.get("frame_index") == box.get("frame_index")]
        if not others:
            return {"kind": "risk", "reason": "旧版批量标空后，同一画面没有剩余目标框。请核对是否漏标。"}
        if _separate(box, others):
            return {"kind": "risk", "reason": "旧版批量标空的框与保留框没有重叠。请核对是否为不同目标。"}
    return None


def with_annotation_review(path: Path, data: dict, validated=False, *, history=None) -> dict:
    """Rebuild transient flags from current labels, including after restore/undo."""
    issue = review_issue(path, data, validated, history=history)
    if issue:
        return dict(data, annotation_review=issue)
    if "annotation_review" in data:
        return {key: value for key, value in data.items() if key != "annotation_review"}
    return data
