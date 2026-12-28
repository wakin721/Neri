"""Admit human-confirmed batch targets in the same transaction as the review."""
from __future__ import annotations

from collections import defaultdict
import json
import logging
import math
from pathlib import Path

from system.dinov3.observation_support import _box_bbox
from . import dinov3_learning as learning, scoped_review, tgef_adaptation, video_learning

logger = logging.getLogger(__name__)


def eligible(path, box):
    """Keep review completion independent of whether a usable crop exists."""
    label = box.get("物种") or box.get("species")
    if (box.get("learning_excluded") or box.get("false_positive")
            or box.get("false_positive_protected")
            or not tgef_adaptation.is_animal_label(label)
            or not scoped_review._is_animal(box)
            or scoped_review._looks_rejected_species(label)):
        return False
    rect = _box_bbox(box)
    if (len(rect) != 4 or not all(map(math.isfinite, rect))
            or rect[2] <= rect[0] or rect[3] <= rect[1]):
        return False
    if video_learning.is_video(path):
        return video_learning._frame(box.get("frame_index")) is not None
    return box.get("frame_index") is None


def stage(conn, model_path, root, operation, records):
    """Do no media I/O here. The worker extracts and deduplicates crops after commit."""
    entries = []
    clips = {}
    for path, data, _validated in records:
        confirmed = [
            box for box in data["检测框"] if isinstance(box, dict)
            and box.get("cluster_review_operation") == operation
            and box.get("learning_eligible") is True
        ]
        if not confirmed:
            continue
        if video_learning.is_video(path):
            clips[path] = data, {video_learning._track(box) for box in confirmed}
        else:
            entries.extend((path, box, "update", None) for box in confirmed)
    if clips:
        key = learning._key(model_path)
        existing = defaultdict(dict)
        for row in learning._prefetch_samples(conn, key, {str(path) for path in clips}, by_path=True):
            sample = json.loads(row["data"])
            existing[Path(sample["file_path"])][row["observation"]] = sample
        for path, (data, tracks) in clips.items():
            _, changes = video_learning.track_feedback(path, data, tracks, existing[path])
            entries.extend(changes)
    return learning.stage_feedback_batch(model_path, root, entries, operation, connection=conn)


def revert(conn, operation, *, recovery=False):
    """Use the original encoder identity even if the selected manifest has changed."""
    row = conn.execute(
        "SELECT o.model, m.path FROM operations o LEFT JOIN candidate_manifests m ON m.model=o.model "
        "WHERE o.operation=? AND o.model LIKE 'candidate:%' LIMIT 1", (operation,),
    ).fetchone()
    if row is None:
        return None
    key, path = row
    if recovery:
        # A later correction can win while the camera journal is pending. Keep it,
        # but unlink the compensated decision from its undo history as well.
        conn.execute(
            "UPDATE operations AS newer SET previous=(SELECT old.previous FROM operations old "
            "WHERE old.model=newer.model AND old.observation=newer.observation AND old.operation=?) "
            "WHERE newer.model=? AND json_extract(newer.previous,'$.operation')=?",
            (operation, key, operation),
        )
        conn.execute(
            "DELETE FROM operations WHERE model=? AND operation=? AND EXISTS ("
            "SELECT 1 FROM samples s WHERE s.model=operations.model "
            "AND s.observation=operations.observation AND s.operation<>operations.operation)",
            (key, operation),
        )
    learning.revert_staged_feedback(key, operation, connection=conn)
    if path and Path(path).is_file() and learning._key(path) == key:
        return path
    return None


def notify(model_path):
    if model_path:
        try:
            learning.schedule_learning(model_path)
        except (OSError, ValueError, RuntimeError):
            # The pending samples are durable and resume_learning will retry on restart.
            logger.exception("Cannot start background learning for committed review")
