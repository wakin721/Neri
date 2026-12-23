"""Evaluate bounded burst support proposals; never changes installed decisions.

This diagnostic is deliberately not called by production inference. Its score
floor and geometry constraints need independent C/E validation before deployment.
"""
from __future__ import annotations

from datetime import datetime
from bisect import bisect_left, bisect_right
import numpy as np

MAX_SECONDS = 2.0
MAX_BOX_DEFICIT = .25
MIN_COSINE = .90
MIN_IOU = .50


def _timestamp(value):
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _iou(a, b):
    if len(a) != 4 or len(b) != 4 or not np.isfinite([*a, *b]).all():
        return 0.0
    if a[2] <= a[0] or a[3] <= a[1] or b[2] <= b[0] or b[3] <= b[1]:
        return 0.0
    intersection = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union > 0 else 0.0


def propose_support(features, cameras, times, frames, boxes, accepted, species,
                    box_scores, box_threshold, ranked_species):
    """Propose anchor links for weak rejected crops; labels are never truth inputs.

Only originally accepted observations anchor proposals. Same-frame crops,
unknown time/geometry, conflicting anchor labels and far-below-gate crops do
not qualify. Results remain suggestions, not calibrated acceptance decisions.
"""
    features = np.asarray(features, dtype=np.float64)
    n = len(features)
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("Finite feature matrix required")
    if any(len(x) != n for x in (cameras, times, frames, boxes, accepted, species, box_scores, ranked_species)):
        raise ValueError("Metadata must align with features")
    norms = np.linalg.norm(features, axis=1)
    if np.any(norms <= 0):
        raise ValueError("Nonzero features required")
    features = features/norms[:, None]
    timestamps = [_timestamp(t) for t in times]
    anchors = [i for i, ok in enumerate(accepted) if ok]
    by_camera = {}
    for j in anchors:
        if timestamps[j] is not None:
            by_camera.setdefault(cameras[j], []).append((timestamps[j], j))
    for values in by_camera.values():
        values.sort()
    anchor_times = {cam: [t for t, _ in values] for cam, values in by_camera.items()}
    result = {}
    for i in range(n):
        if accepted[i] or timestamps[i] is None or not np.isfinite(box_scores[i]):
            continue
        if box_scores[i] < box_threshold-MAX_BOX_DEFICIT:
            continue
        matches = []
        local = by_camera.get(cameras[i], [])
        local_times = anchor_times.get(cameras[i], [])
        start = bisect_left(local_times, timestamps[i]-MAX_SECONDS)
        stop = bisect_right(local_times, timestamps[i]+MAX_SECONDS)
        for _, j in local[start:stop]:
            if cameras[i] != cameras[j] or frames[i] == frames[j] or timestamps[j] is None:
                continue
            seconds = abs(timestamps[i]-timestamps[j])
            cosine = float(features[i] @ features[j])
            overlap = _iou(boxes[i], boxes[j])
            if seconds > MAX_SECONDS or cosine < MIN_COSINE or overlap < MIN_IOU:
                continue
            matches.append((j, str(species[j]), cosine, overlap, seconds))
        # Strong disagreement abstains even when one label appears in the weak
        # frame's top candidates; do not pick whichever anchor is convenient.
        if not matches or len({x[1] for x in matches}) != 1:
            continue
        label = matches[0][1]
        if label in {"", "Unknown"} or label not in ranked_species[i][:3]:
            continue
        j, label, cosine, overlap, seconds = max(matches, key=lambda x: (x[2], x[3], -x[4], -x[0]))
        result[i] = dict(anchor=j, species=label, cosine=cosine, iou=overlap, seconds=seconds,
                         original_box_score=float(box_scores[i]), original_box_threshold=float(box_threshold))
    return result
