"""Read-only, per-camera empty-photo hints for the anomaly review grid."""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sqlite3
import threading

import numpy as np

from system.config import SUPPORTED_IMAGE_EXTENSIONS
from . import camera_records, false_positive_index as storage
from . import fixed_background as fixed, track_suggestions as saved
from .false_positive_match import _MatchContext
from .preview_priority import background_cancelled

worker = threading.Lock()


@dataclass
class _Sample:
    key: tuple
    confidence: float
    geometry: tuple | None
    vector: np.ndarray | None
    space: tuple | None


@dataclass(frozen=True)
class _Score:
    identifier: str
    evidence: float
    weak: float
    reason: str


def _key(path, index, box):
    track = fixed._track_id(box)
    event = fixed._event_id(box)
    if track and (event or track.startswith("event:")):
        return (event, track)
    # Short local IDs can restart in any burst. Only the reviewer's explicit
    # member list may link those photos.
    return (path.name, index)


def _pending(box, record):
    primary = saved._primary_candidate(box)
    confidence = box.get("raw_det_conf", primary.get("raw_det_conf"))
    return (
        box.get("accepted") is False
        and saved._box_species(box).casefold() in {"unknown", "拒识/unknown", "拒识"}
        and isinstance(confidence, (int, float)) and 0 <= confidence < .85
        and not fixed._candidate_protected("", record, box, set())
        and not any(box.get(k) for k in (
            "label_source", "feedback_status", "sequence_pending",
            "image_annotation_original", "empty_feedback_original", "protected",
        ))
        and not any(source.get(k) is True for source in (box, primary)
                    for k in ("accepted", "sequence_accepted", "box_accepted"))
        and fixed._track_reliable(box)
    )


def _dimensions(directory):
    """Borrow only the sizes in the camera index. Never create or refresh it."""
    path = storage.index_path(directory)
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=.02)) as conn:
            return {os.path.normcase(name): (size, stamp, w, h)
                    for name, size, stamp, w, h in conn.execute(
                        "SELECT name,size,mtime,width,height FROM dimensions")}
    except (OSError, sqlite3.Error, TypeError):
        return {}


def _size(path, data, sizes):
    dims = _MatchContext.record_dimensions(data)
    if dims:
        return dims
    entry = sizes.get(os.path.normcase(path.name))
    if entry:
        try:
            stat = path.stat()
            if entry[:2] == (stat.st_size, stat.st_mtime_ns) and min(entry[2:]) > 1:
                return entry[2:]
        except (OSError, TypeError):
            pass
    return None


def _sample(path, data, i, box, dims):
    primary = saved._primary_candidate(box)
    confidence = box.get("raw_det_conf", primary.get("raw_det_conf"))
    if not isinstance(confidence, (float, int)) or not 0 <= confidence <= 1:
        confidence = 1.0  # missing detection evidence must not count as weak
    geometry = None
    bbox = saved._finite_bbox(saved._box_bbox(box))
    if bbox:
        x, y, r, b = bbox
        if max(bbox) <= 1:
            dims = (1, 1)
        if dims and 0 <= x < r <= dims[0] and 0 <= y < b <= dims[1]:
            w, h = dims
            area = (r-x)*(b-y)/(w*h)
            edge = min(x/w, y/h, 1-r/w, 1-b/h) <= .015
            geometry = ((x+r)/(2*w), (y+b)/(2*h), area, edge)
    vector = space = None
    try:
        version, identity = saved._box_feature_space(box, source=path, record=data, box_index=i)
        if saved._trusted_feature_space(version, identity):
            vector = saved._decode_box_vector(i, box, data)
            if vector is not None:
                space = version, identity, vector.size
    except (TypeError, ValueError, OverflowError):
        pass
    return _Sample(_key(path, i, box), confidence, geometry, vector, space)


class _History:
    """Compare only saved descriptors from the same camera and encoder."""
    def __init__(self, empty, animals):
        self.positions = np.asarray([q.geometry[:3] for q in empty if q.geometry])
        self.vectors = {}
        for kind, samples in (("empty", empty), ("real", animals)):
            groups = defaultdict(list)
            for q in samples:
                if q.vector is not None:
                    groups[q.space].append(q.vector)
            for space, vectors in groups.items():
                self.vectors[kind, space] = np.stack(vectors)

    def similarity(self, kind, sample):
        matrix = self.vectors.get((kind, sample.space))
        if matrix is None:
            return None
        # A single-threaded reduction avoids competing with foreground inference.
        return float(np.einsum("ij,j->i", matrix, sample.vector).max().clip(0, 1))

    def repeat(self, sample):
        if not sample.geometry or not self.positions.size:
            return 0.
        x, y, area, _ = sample.geometry
        xs, ys, areas = self.positions.T
        overlap = np.sqrt(np.minimum(areas, area) / np.maximum(areas, area))
        return float((np.exp(-np.hypot(xs-x, ys-y)/.04) * overlap).max())


def _score(sample, history, static):
    empty = history.similarity("empty", sample)
    real = history.similarity("real", sample)
    # Treat strong animal evidence as a veto, not just a small score penalty.
    if real is not None and real >= .80 and real >= (empty or 0) - .02:
        return None
    repeat = history.repeat(sample)
    weak = 1 - sample.confidence
    odd = bool(sample.geometry and (sample.geometry[3] or sample.geometry[2] < .0005))
    score = (.30 * (.5 if empty is None else empty) + .25 * repeat
             + .15 * (.5 if real is None else 1-real) + .15 * static
             + .10 * weak + .05 * odd)
    # Neutral defaults can contribute to ranking, never to the evidence gate.
    # A stationary animal can occupy the same patch as an old false positive.
    # Let image evidence override a coincidental spatial match in either direction.
    favors_empty = empty is not None and empty > (real or 0) + .02
    if favors_empty and empty >= .80:
        reason = "与同机位已确认空片相似"
    elif favors_empty and repeat >= .55 and (static >= .70 or weak >= .50):
        reason = "与历史空片位置重合"
    elif favors_empty and weak >= .60 and empty >= .65:
        reason = "检测较弱且更接近已确认空片"
    elif empty is None and real is None and repeat >= .90 and static >= .85 and weak >= .50:
        reason = "弱检测在历史空片位置持续静止"
    else:
        reason = ""
    return score, weak, reason


def _fuse(scores):
    # Equal reciprocal rank fusion. Do not expose an uncalibrated probability.
    ranks = defaultdict(float)
    for field in ("evidence", "weak"):
        ordered = sorted(scores, key=lambda s: (-getattr(s, field), s.identifier))
        for i, score in enumerate(ordered, 1):
            ranks[score.identifier] += 1 / (60 + i)
    ordered = sorted(scores, key=lambda s: (-ranks[s.identifier], -s.evidence, s.identifier))
    return [{"id": s.identifier, "reason": s.reason} for s in ordered if s.reason]


def _camera_scores(rows, tracks, sizes, check):
    """Require evidence on every frame and every co-visible box, not just the cover."""
    requested = defaultdict(list)
    for track in tracks:
        for loc in track:
            requested[os.path.normcase(loc.path.name)].append(loc)
    empty, animals = [], []
    protected = set()
    located, photos = {}, {}
    for path, data, verified in rows:
        check()
        boxes = data.get("检测框")
        if not isinstance(boxes, list) or not boxes or not all(isinstance(b, dict) for b in boxes):
            continue
        keys = [_key(path, i, b) for i, b in enumerate(boxes)]
        name = os.path.normcase(path.name)
        label = data.get("image_annotation")
        invalid = (data.get("sequence_pending") or data.get("error")
                   or data.get("detection_completed") is False
                   or data.get("classification_scope") == "video_track")
        if invalid or verified or label or not all(_pending(b, data) for b in boxes):
            protected.update(keys)
            if (not invalid and verified and name not in requested and isinstance(label, dict)
                    and label.get("source") == "human" and label.get("species") == data.get("物种名称")):
                species = str(label.get("species") or "")
                if species == "空" or (len(boxes) == 1 and saved._is_named_species(species)):
                    dims = _size(path, data, sizes)
                    dest = empty if species == "空" else animals
                    dest.extend(_sample(path, data, i, box, dims) for i, box in enumerate(boxes))
            continue
        if name not in requested:
            continue
        positions = saved._box_positions(boxes, {loc.observation_id for loc in requested[name]})
        dims = _size(path, data, sizes)
        photos[name] = [_sample(path, data, i, box, dims) for i, box in enumerate(boxes)]
        for loc in requested[name]:
            index = saved._locate_box_index(boxes, loc, positions)
            if index is not None:
                located[loc.observation_id] = (name, index)

    history = _History(empty, animals)
    groups = defaultdict(list)
    for track in tracks:
        members = [located.get(loc.observation_id) for loc in track]
        keys = {photos[m[0]][m[1]].key for m in members if m is not None}
        if None in members:
            protected.update(keys)
            continue
        name, index = members[0]
        key = photos[name][index].key
        groups[key].append((track[0].observation_id, members))
    results = []
    for entries in groups.values():
        check()
        members = [member for _, track in entries for member in track]
        filenames = dict.fromkeys(n for n, _ in members)
        if any(q.key in protected for n in filenames for q in photos[n]):
            continue
        positions = [photos[n][i].geometry for n, i in members]
        static = .5
        if len(positions) > 1 and all(positions):
            xy = np.array([p[:2] for p in positions])
            static = math.exp(-math.hypot(*np.ptp(xy, axis=0))/.02)
        covered = set(members)
        scores = []
        for n in filenames:
            check()
            for i, q in enumerate(photos[n]):
                scores.append(_score(q, history, static if (n, i) in covered else .5))
        if None in scores:
            continue
        evidence = min(scores)[0]
        weak = min(s[1] for s in scores)
        reason = min(scores)[2] if all(s[2] for s in scores) else ""
        results.append(_Score(entries[0][0], evidence, weak, reason))
    return results


def _photos(directory, check):
    seen = set()
    for db in camera_records._lookup_order(directory):
        check()
        if db.is_symlink():
            continue
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=.05)) as conn:
            if "detections" not in camera_records._tables(conn):
                continue
            names = [name for name, in conn.execute("SELECT image_filename FROM detections")
                     if isinstance(name, str) and name.lower().endswith(SUPPORTED_IMAGE_EXTENSIONS)
                     and Path(name).name == name and os.path.normcase(name) not in seen]
            for offset in range(0, len(names), 128):
                check()
                for name, raw, verified in camera_records._read_rows(conn, names[offset:offset+128]):
                    key = os.path.normcase(name)
                    if key in seen:
                        continue
                    seen.add(key)
                    try:
                        data = json.loads(raw)
                    except (TypeError, ValueError):
                        continue
                    if isinstance(data, dict):
                        yield directory / name, data, verified == 1


def rank_tracks(input_path, tracks, cancelled=lambda: False):
    root = saved._resolve_root(input_path)
    if root is None:
        return []
    paused = background_cancelled(cancelled)

    def check():
        if paused():
            raise InterruptedError("empty photo ranking cancelled")

    resolved, cameras = {}, defaultdict(list)
    for ids in tracks:
        locations = []
        for identifier in ids:
            check()
            loc = saved._decode_location(identifier, root, resolved)
            if not loc or loc.path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                break
            locations.append(loc)
        if len(locations) == len(ids) and len({loc.camera_key for loc in locations}) == 1:
            cameras[locations[0].path.parent].append(locations)
    scores = []
    for directory, locations in cameras.items():
        check()
        try:
            scores.extend(_camera_scores(_photos(directory, check), locations, _dimensions(directory), check))
        except InterruptedError:
            raise
        except (OSError, sqlite3.Error, ValueError, TypeError):
            # Missing or locked camera data must never block ordinary review.
            continue
    return _fuse(scores)
