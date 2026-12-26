"""Idle, display-only measurements for existing detection tracks.

Never open a detector, classification head or writable camera database. Only
per-crop measurements are cached: a track can be split or regrouped later.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack, closing
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import threading
import time

import numpy as np

from system.config import SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_VIDEO_EXTENSIONS
from system.dino.state import default_state_root
from system.dinov3.dual_evidence import crop_sharpness
from system.dinov3.review_quality import review_quality
from . import false_positive_index as storage
from . import false_positive_match as match
from . import fixed_background as fixed
from . import track_suggestions as saved
from .camera_records import review_json
from .cluster_images import _frame_rect
from .preview_priority import background_cancelled, run_background_review


_worker = threading.Lock()
_CACHE_VERSION = 1


@dataclass
class _Crop:
    identifier: str
    ref: match._BoxRef
    stamp: tuple
    sharpness: float | None
    cosine: float | None
    dimensions: tuple[int, int] | None
    visual: np.ndarray | None = None
    needs_visual: bool = False

    @property
    def key(self):
        return hashlib.sha256(self.identifier.encode()).digest()

    @property
    def signature(self):
        box = self.ref.box
        return repr((_CACHE_VERSION, self.stamp, self.ref.index, saved._box_bbox(box),
                     box.get("frame_index"), box.get("timestamp")))


def _stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ino


def _number(box, *names):
    primary = saved._primary_candidate(box)
    for name in names:
        value = primary.get(name, box.get(name))
        if isinstance(value, (float, int)) and math.isfinite(value):
            return float(value)
    return None


def _observations(root, tracks, check):
    by_path = defaultdict(list)
    resolved = {}
    for track in tracks:
        for identifier in track:
            check()
            loc = saved._decode_location(identifier, root, resolved)
            if loc and loc.path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS + SUPPORTED_VIDEO_EXTENSIONS:
                by_path[loc.path].append(loc)
    crops = {}
    for path, locations in by_path.items():
        check()
        try:
            stamp = _stamp(path)
            record = json.loads(review_json(path))
            if not isinstance(record, dict) or record.get("sequence_pending"):
                continue
            boxes = record.get("检测框")
            if not isinstance(boxes, list):
                continue
            positions = saved._box_positions(boxes, {loc.observation_id for loc in locations})
            dimensions = match._MatchContext.record_dimensions(record)
            for loc in locations:
                idx = saved._locate_box_index(boxes, loc, positions)
                if idx is None:
                    continue
                box = boxes[idx]
                if not fixed._track_id(box) or not fixed._track_reliable(box):
                    continue
                sharp = _number(box, "review_sharpness", "sharpness", "清晰度")
                crops[loc.observation_id] = _Crop(
                    loc.observation_id, match._BoxRef(path, idx, box, record), stamp,
                    abs(sharp) if sharp is not None else None,
                    _number(box, "review_track_cosine"), dimensions,
                )
        except (OSError, sqlite3.Error, ValueError, TypeError, KeyError):
            continue
    return crops


def _group(crop):
    ref = crop.ref
    video = ref.path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
    event = fixed._event_id(ref.box) or fixed._event_id(ref.record)
    return (ref.path if video else ref.path.parent, event, fixed._track_id(ref.box))


def _saved_vectors(group):
    # A pooled video descriptor is the same for every frame. It cannot
    # distinguish views. Never mix it, or incompatible model spaces, with
    # actual per-crop directions.
    vectors = []
    space = None
    for crop in group:
        ref = crop.ref
        if saved._feature_origin(ref.record, ref.index, ref.box)[0] != "box":
            return None
        vector = saved._decode_box_vector(ref.index, ref.box, ref.record)
        if vector is None:
            return None
        identity = saved._box_feature_space(ref.box, source=ref.path, record=ref.record,
                                            box_index=ref.index)
        key = (identity, vector.size)
        if space is not None and space != key:
            return None
        space = key
        vectors.append(vector)
    return vectors


def _open_cache(stack):
    try:
        root = default_state_root()
        root.mkdir(parents=True, exist_ok=True)
        conn = stack.enter_context(closing(sqlite3.connect(root / "review_quality.sqlite3", timeout=.05)))
        conn.execute("CREATE TABLE IF NOT EXISTS crops (id BLOB PRIMARY KEY, signature TEXT, "
                     "sharpness REAL, width INTEGER, height INTEGER, visual BLOB)")
        return conn
    except (OSError, sqlite3.Error):
        return None


def _restore(conn, crop):
    if conn is None:
        return
    try:
        row = conn.execute("SELECT sharpness,width,height,visual FROM crops WHERE id=? AND signature=?",
                           (crop.key, crop.signature)).fetchone()
        if row is None:
            return
        sharp, width, height, vector = row
        if crop.sharpness is None and math.isfinite(sharp) and sharp >= 0:
            crop.sharpness = sharp
        if width > 0 and height > 0:
            crop.dimensions = width, height
        if crop.needs_visual and vector:
            crop.visual = _aligned_visual(match._unit_vector(np.frombuffer(vector, dtype="<f4")))
    except (ValueError, TypeError, sqlite3.Error):
        pass


def _save(conn, crops):
    if conn is None:
        return
    try:
        with conn:
            conn.executemany("INSERT OR REPLACE INTO crops VALUES (?,?,?,?,?,?)", (
                (c.key, c.signature, c.sharpness, *c.dimensions,
                 c.visual.astype("<f4").tobytes() if c.visual is not None else None)
                for c in crops if c.sharpness is not None and c.dimensions
            ))
    except sqlite3.Error:
        pass


def _aligned_visual(vector):
    # _crop_visual omits zero-energy blocks on e.g. a uniform night frame.
    # Restore those empty slots so HSV, RGB and gradient bins stay aligned.
    if vector is None or vector.size == 328:
        return vector
    if vector.size not in (128, 136, 320):
        return None
    aligned = np.zeros(328, dtype=np.float32)
    aligned[:128] = vector[:128]
    if vector.size == 320:
        aligned[128:320] = vector[128:]
    elif vector.size == 136:
        aligned[320:] = vector[128:]
    return aligned


def _indexed_visuals(directory, crops, check):
    """Read the existing camera cache without acquiring its writer lock."""
    path = storage.index_path(directory)
    if not path.is_file():
        return
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=.02)) as conn:
            index = storage.CameraIndex(directory, conn)
            index.stamps = {c.ref.path: c.stamp[:2] for c in crops}
            records = {c.ref.path: c.ref.record for c in crops}
            book = fixed._GeometryBook(records, check)
            images = fixed._ImageStore(check)
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            # Each lookup still verifies its own source stamps, box, mask,
            # frame and feature version. Never refresh or rebuild the index here.
            index.fixed_ready = "fixed_features" in tables
            for crop in crops:
                check()
                ref = crop.ref
                key = (ref.path.name, ref.index)
                if "features" in tables and conn.execute(
                    "SELECT 1 FROM features WHERE name=? AND idx=?", key
                ).fetchone():
                    crop.visual = _aligned_visual(index.fixed_compatible_target(book.context, ref))
                if crop.visual is not None or not index.fixed_ready or not conn.execute(
                    "SELECT 1 FROM fixed_features WHERE name=? AND idx=?", key
                ).fetchone():
                    continue
                target = fixed._Ref(ref.path, ref.index, ref.box, ref.record, fixed._norm_path(ref.path))
                cache_key = fixed._sample_cache_key(
                    index, target, book.geometry(target), book.frame_geometries(target), images.key_for(target),
                )
                hit = index.fixed_feature_get(target, cache_key, fixed._FIXED_FEATURE_VERSION)
                if hit is not None:
                    crop.visual = _aligned_visual(hit[0])
    except (sqlite3.Error, ValueError, OSError, TypeError):
        pass


def _read_missing(path, crops, check):
    """Share a decoder across a video and a decoded frame across its boxes."""
    import cv2
    video = path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
    frames = defaultdict(list)
    for crop in crops:
        box = crop.ref.box
        frame = match._frame_index(path, crop.ref.record, box) if video else 0
        if frame is None:
            timestamp = box.get("timestamp")
            if not isinstance(timestamp, (float, int)) or not math.isfinite(timestamp) or timestamp < 0:
                continue
            frames[("ms", timestamp * 1000)].append(crop)
        elif frame >= 0:
            frames[("frame", frame)].append(crop)
    if not frames:
        return
    capture = None
    try:
        if video:
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                return
        next_index = 0
        for (unit, position), members in sorted(frames.items()):
            check()
            if video:
                if unit == "ms":
                    if not capture.set(cv2.CAP_PROP_POS_MSEC, position):
                        continue
                elif position != next_index and not capture.set(cv2.CAP_PROP_POS_FRAMES, position):
                    continue
                ok, frame = capture.read()
                next_index = position + 1 if ok and unit == "frame" else None
                if not ok:
                    continue
            else:
                frame = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            height, width = frame.shape[:2]
            for crop in members:
                check()
                rect = _frame_rect(crop.ref.box, width, height)
                if not rect:
                    continue
                x, y, right, bottom = rect
                rgb = cv2.cvtColor(frame[y:bottom, x:right], cv2.COLOR_BGR2RGB)
                crop.dimensions = width, height
                if crop.sharpness is None:
                    crop.sharpness = crop_sharpness(rgb)
                if crop.needs_visual and crop.visual is None:
                    crop.visual = match._crop_visual(rgb)
            # Keep playback and interactive thumbnail requests ahead of a long clip.
            time.sleep(.006)
    except (cv2.error, ValueError, TypeError, OSError):
        pass
    finally:
        if capture is not None:
            capture.release()


def backfill(input_path, tracks, cancelled=lambda: False):
    root = saved._resolve_root(input_path)
    if root is None:
        return {}
    yield_to_preview = background_cancelled(cancelled)

    def check():
        if yield_to_preview():
            raise InterruptedError("review quality cancelled")

    crops = _observations(root, tracks, check)
    groups = []
    for ids in tracks:
        scoped = defaultdict(list)
        for identifier in ids:
            crop = crops.get(identifier)
            if crop is not None:
                scoped[_group(crop)].append(crop)
        for group in scoped.values():
            if len(group) < 2:
                continue
            vectors = None
            if any(c.cosine is None for c in group):
                vectors = _saved_vectors(group)
                if vectors is None:
                    for crop in group:
                        crop.needs_visual = True
            groups.append((group, vectors))

    if not groups:
        return {}
    with ExitStack() as stack:
        cache = _open_cache(stack)
        indexed = defaultdict(list)
        for group, _ in groups:
            for crop in group:
                check()
                _restore(cache, crop)
                if crop.needs_visual and crop.visual is None:
                    indexed[crop.ref.path.parent].append(crop)
        for directory, pending in indexed.items():
            _indexed_visuals(directory, pending, check)
        missing = defaultdict(list)
        for group, _ in groups:
            for crop in group:
                if crop.sharpness is None or (crop.needs_visual and crop.visual is None):
                    missing[crop.ref.path].append(crop)
        for path, pending in missing.items():
            check()
            _read_missing(path, pending, check)
            _save(cache, pending)

    result = {}
    stamps = {}
    for group, vectors in groups:
        check()
        for c in group:
            if c.ref.path not in stamps:
                try:
                    stamps[c.ref.path] = _stamp(c.ref.path)
                except OSError:
                    stamps[c.ref.path] = None
        if any(stamps[c.ref.path] != c.stamp for c in group):
            continue
        if vectors is None:
            vectors = [_aligned_visual(c.visual) for c in group]
        known = [(c, v) for c, v in zip(group, vectors) if v is not None]
        if len(known) > 1 and len({v.shape for _, v in known}) == 1:
            metrics = review_quality(np.stack([v for _, v in known]), [None] * len(known),
                                     [1] * len(known))
            for (crop, _), values in zip(known, metrics):
                if crop.cosine is None:
                    crop.cosine = values.get("review_track_cosine")
        for c in group:
            box = c.ref.box
            result[c.identifier] = {
                "bbox": saved._box_bbox(box), "frame_index": box.get("frame_index"),
                "review_sharpness": c.sharpness, "review_track_cosine": c.cosine,
                "raw_det_conf": _number(box, "raw_det_conf"),
                "width": c.dimensions[0] if c.dimensions else None,
                "height": c.dimensions[1] if c.dimensions else None,
            }
    return result


async def run_batch(request, inputs):
    return await run_background_review(request, inputs, _worker, backfill, "metrics")
