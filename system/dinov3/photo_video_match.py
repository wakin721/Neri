"""Associate a short photo burst to targets visible at video onset, per camera."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np

from .context import _bbox_metrics

MAX_GAP_SECONDS = 5
MAX_BURST_SECONDS = 5
MIN_COSINE = 0.60
MIN_SCORE = 0.60
AMBIGUITY_MARGIN = 0.06


def _match_score(burst, video, gap):
    photo = burst[-1]
    a, b = photo["normalized_box"], video["normalized_box"]
    if a is None or b is None:
        return None
    spatial = _bbox_metrics(a, b)
    cosine = float(np.dot(photo["raw_embedding"], video["raw_embedding"]))
    _, distance, scale, spatial_score = spatial
    if cosine < MIN_COSINE or scale < .18 or distance > 1.5:
        return None
    score = .65 * cosine + .35 * spatial_score
    if distance <= 1.15 and score >= MIN_SCORE:
        return score
    # An animal may have moved significantly between the still and video
    # exposures. Only allow the wider gate for corroborated motion.
    if gap > 2 or cosine < .75 or len(burst) < 2:
        return None
    first = burst[0]["normalized_box"]
    if first is None:
        return None
    def center(box):
        return (np.asarray(box[:2]) + box[2:]) * .5
    motion = center(a)-center(first)
    continuation = center(b)-center(a)
    length = np.linalg.norm(motion)
    if length < 15 or np.linalg.norm(continuation) < 1:
        return None
    alignment = float(motion @ continuation / (length*np.linalg.norm(continuation)))
    if alignment < .8:
        return None
    return .60*cosine + .25*spatial_score + .15*alignment


def photo_video_links(records, media):
    """Return independent, unambiguous onset matches; IDs index the existing crop array."""
    photos = defaultdict(list)
    onsets = defaultdict(list)
    for r in records:
        if r.get("detector_category") in ("person", "vehicle") or not r.get("datetime"):
            continue
        frame = media.get(r["path"])
        if frame is None:
            photos[Path(r["path"]).parent].append(r)
        elif frame["frame_index"] == 0 and frame["reference_source"] in ("video", "burst_group"):
            onsets[frame["source_path"]].append(r)
    ordered = {}
    for camera, rows in photos.items():
        rows.sort(key=lambda r: (r["datetime"], r["path"], r["crop_idx"]))
        ordered[camera] = ([r["datetime"] for r in rows], rows)
    links = {}
    for clip, video_rows in onsets.items():
        directory = Path(clip).parent
        if directory not in ordered:
            continue
        reference = media[video_rows[0]["path"]]
        times, rows = ordered[directory]
        time = reference["onset_time"]
        if time is None:
            continue
        start = bisect_left(times, time-timedelta(seconds=MAX_GAP_SECONDS+MAX_BURST_SECONDS))
        end = bisect_right(times,time)
        members = reference.get("burst_members")
        candidates = defaultdict(list)
        for row in rows[start:end]:
            if members is not None and row["path"] not in members:
                continue
            candidates[row["track_id"]].append(row)
        edges = defaultdict(list)
        reverse = defaultdict(list)
        for track, group in candidates.items():
            last = group[-1]
            gap = (time-last["datetime"]).total_seconds()
            if not 0 <= gap <= MAX_GAP_SECONDS:
                continue
            distinct = {}
            for row in group:
                if (last["datetime"]-row["datetime"]).total_seconds() <= MAX_BURST_SECONDS:
                    distinct.setdefault(row["content_hash"],row)
            if len({r["path"] for r in distinct.values()}) < 2:
                continue
            burst = list(distinct.values())[-3:]
            for video in video_rows:
                score = _match_score(burst, video, gap)
                if score is None:
                    continue
                target = video["track_id"]
                edges[target].append((score,track))
                reverse[track].append((score,target))
            candidates[track] = burst
        def clear_best(values):
            values = sorted(values,reverse=True)
            if len(values)>1 and values[0][0]-values[1][0] < AMBIGUITY_MARGIN:
                return None
            return values[0]
        for target, alternatives in edges.items():
            best = clear_best(alternatives)
            if best is None:
                continue
            score, track = best
            if clear_best(reverse[track]) != (score,target):
                continue
            support = candidates[track]
            links[target] = dict(indices=[r["crop_idx"] for r in support], files=[r["path"] for r in support],
                                 photo_track=track, match_score=score,
                                 gap_seconds=(time-support[-1]["datetime"]).total_seconds())
    return links
