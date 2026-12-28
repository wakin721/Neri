"""Low-cost fixed-background false-positive matching across camera events."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from functools import cached_property
import math
import os
import re
from pathlib import Path
from typing import Any, Hashable, Mapping

import numpy as np
from PIL import Image

from . import false_positive_match as _base


_IMAGE_CACHE_SIZE = 12
_PROFILE_CACHE_SIZE = 64
_SEED_PROFILE_CACHE_SIZE = 1024
_REGISTRATION_CACHE_SIZE = 64
_MAX_GROUP_SAMPLES = 2
_MAX_SAMPLE_ATTEMPTS = 3
_FIXED_FEATURE_VERSION = 1

_SAME_IOU_MIN = 0.20
_SAME_CENTER_MAX = 0.11
_SAME_SCALE_MIN = 0.35
_CROSS_CENTER_MAX = 0.68
_CROSS_SCALE_MIN = 0.12
_CROSS_SCALE_MAX = 7.0
_CROSS_PREFILTER_CENTER_MAX = 0.12
_CROSS_PREFILTER_SCALE_MIN = 0.25
_CROSS_PREFILTER_IOU_MIN = 0.08
_SIGNATURE_PROBES = 2
_TARGET_MIN = 0.67
_BACKGROUND_MIN = 0.66
_SCORE_MIN = 0.58
_VIDEO_TARGET_STABLE_MIN = 0.66
_VIDEO_BACKGROUND_STABLE_MIN = 0.58
_MOTION_SPAN_MAX = 0.014
_MOTION_STEP_MAX = 0.016
# Only used to propose rejected regions for manual video review.
_REGION_MIN_AREA = 0.18
_REGION_MIN_IOU = 0.80
_REGION_MAX_DRIFT = 0.05
_REGION_EDGE_FRACTION = 0.12
_CAMERA_SHIFT_TOL = 0.015
_CAMERA_SCALE_TOL = 0.07
_CAMERA_ROTATION_TOL = 2.5
_INDEX_QUERY_GRID = 0.02
_INDEX_QUERY_LIMIT = 256
_INDEX_EPSILON = 1e-6

_HUMAN_STATUS = {"confirmed", "image_label"}
_HUMAN_SOURCES = set(getattr(_base, "_HUMAN_SOURCES", {
    "box_annotation", "image_annotation", "cluster_review", "similar_review",
    "scoped_review", "manual", "human",
}))
_EMPTY_LABELS = {"空", "无", "empty", "none"}
_PERSON_LABELS = {
    "人", "人类", "人员", "工作人员", "行人", "人脸", "牧民", "person", "people",
    "human", "pedestrian", "worker",
}
_VEHICLE_LABELS = {
    "车", "车辆", "汽车", "卡车", "货车", "摩托车", "自行车", "公交车", "车牌",
    "vehicle", "car", "truck", "bus", "van", "jeep", "suv", "motorcycle",
    "motorbike", "bicycle", "train", "boat", "airplane",
}
_MOTION_TRUE = {"moving", "motion", "active", "dynamic", "移动", "运动"}
_MOTION_FALSE = {
    "static", "stationary", "stable", "confirmed", "reliable", "ok",
    "静止", "稳定", "可靠",
}
_NIGHT_WORDS = (
    "night", "nighttime", "infrared", "infra-red", "dark", "ir mode",
    "夜晚", "夜间", "夜视", "红外", "黑夜", "低照",
)
_DAY_WORDS = (
    "day", "daytime", "daylight", "visible", "white light",
    "白天", "日间", "昼间", "可见光",
)
_AUTO = object()
_MISSING = object()


def _norm_path(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path))).replace("\\", "/")


def _text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _check_cancelled(check) -> None:
    if check is not None:
        check()


def _primary_candidate(box: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in ("候选项", "candidates"):
        candidates = box.get(key)
        if isinstance(candidates, list) and candidates and isinstance(candidates[0], Mapping):
            return candidates[0]
    return {}


def _track_id(box: Mapping[str, Any]) -> str:
    for source in (box, _primary_candidate(box)):
        for key in ("track_id", "trackId", "轨迹ID", "目标ID"):
            value = _text(source.get(key))
            if value:
                return value
    return ""


def _event_id(box: Mapping[str, Any]) -> str:
    for source in (box, _primary_candidate(box)):
        for key in (
            "event_id", "eventId", "photo_event_id", "group_event_id", "event_key",
            "empty_burst_id", "burst_group_id", "group_id", "事件ID",
        ):
            value = _text(source.get(key))
            if value:
                return value
    return ""


def _track_reliable(box: Mapping[str, Any]) -> bool:
    for source in (box, _primary_candidate(box)):
        for key in ("track_reliable", "tracking_reliable", "track_confirmed", "tracking_confirmed"):
            if source.get(key) is False:
                return False
        status = _text(
            source.get("tracking_status")
            or source.get("track_status")
            or source.get("track_quality")
            or source.get("轨迹状态")
        ).casefold()
        if status in {
            "unconfirmed", "pending", "lost", "unreliable", "failed", "invalid",
            "broken", "unknown", "未确认", "不可靠", "丢失",
        }:
            return False
    return True


def _is_video(path: Path, box: Mapping[str, Any] | None = None) -> bool:
    return _base._is_video(Path(path), box if isinstance(box, Mapping) else {})


def _video_source(path: Path, box: Mapping[str, Any]) -> Path:
    return Path(_base._video_source(Path(path), box))


_VIDEO_MARKER_KEYS = ("media_type", "file_type", "type", "is_video")
_VIDEO_SOURCE_KEYS = ("video_path", "source_video", "source_path")


def _group_key_impl(
    path: Path,
    index: int,
    box: Any,
    *,
    path_key: str,
    camera_key: str,
    video_hint: bool,
    video_key: str,
    record: Mapping[str, Any] | None = None,
) -> Hashable:
    track = _track_id(box) if isinstance(box, Mapping) else ""
    try:
        box_index = int(index)
    except (TypeError, ValueError, OverflowError):
        box_index = index
    if not track or not isinstance(box, Mapping) or not _track_reliable(box):
        return ("single", path_key, box_index)
    has_box_video_marker = any(key in box for key in _VIDEO_MARKER_KEYS)
    is_video = video_hint or (has_box_video_marker and _is_video(path, box))
    event = _event_id(box) or (_event_id(record) if record else "")
    if is_video:
        if any(key in box for key in _VIDEO_SOURCE_KEYS):
            source_key = _norm_path(_video_source(path, box))
        else:
            source_key = video_key
        return ("video-track", source_key, event, track)
    if not event and re.fullmatch(r"(?:track[-_ ]?)?\d+", track, re.IGNORECASE):
        # A local tracker can reuse this number in every burst.
        return ("single", path_key, box_index)
    return ("photo-track", camera_key, event, track)


def _group_key_cached(ref: "_Ref", row_meta: tuple[str, bool, str]) -> Hashable:
    camera_key, video_hint, video_key = row_meta
    return _group_key_impl(
        ref.path,
        ref.index,
        ref.box,
        path_key=ref.key,
        record=ref.record,
        camera_key=camera_key,
        video_hint=video_hint,
        video_key=video_key,
    )


def group_key(path: Path, index: int, box: dict, *, record=None) -> Hashable:
    """Group by reliable track and event; reused short track IDs stay separate."""
    path = Path(path)
    path_key = _norm_path(path)
    try:
        box_index = int(index)
    except (TypeError, ValueError, OverflowError):
        box_index = index
    track = _track_id(box) if isinstance(box, Mapping) else ""
    if not track or not isinstance(box, Mapping) or not _track_reliable(box):
        return ("single", path_key, box_index)
    camera_key = _norm_path(path.parent)
    video_hint = _is_video(path, {})
    video_key = _norm_path(_base._video_source(path, {}))
    return _group_key_impl(
        path,
        index,
        box,
        path_key=path_key,
        record=record,
        camera_key=camera_key,
        video_hint=video_hint,
        video_key=video_key,
    )


def _protected_identity(box: Mapping[str, Any]) -> bool:
    for source in (box, _primary_candidate(box)):
        raw_category = _text(source.get("detector_category")).casefold()
        if raw_category in _PERSON_LABELS or raw_category in _VEHICLE_LABELS:
            return True
        for key in ("物种", "species", "name", "predicted_species", "best_known_species", "label"):
            value = _text(source.get(key)).casefold()
            if value in _PERSON_LABELS or value in _VEHICLE_LABELS:
                return True
    return False


def _explicit_locked(mapping: Mapping[str, Any]) -> bool:
    for key in (
        "confirmed", "is_confirmed", "manual_confirmed", "manually_confirmed",
        "protected", "is_protected", "locked", "is_locked", "已确认", "受保护",
    ):
        if mapping.get(key) is True:
            return True
    return False


def _explicit_moving(mapping: Mapping[str, Any]) -> bool:
    for key in ("moving", "is_moving", "motion_detected", "移动"):
        if mapping.get(key) is True:
            return True
    for key in ("motion_status", "motion_state", "运动状态"):
        status = _text(mapping.get(key)).casefold()
        if status in _MOTION_TRUE:
            return True
    return False


def _candidate_protected(
    path_key: str,
    record: Mapping[str, Any],
    box: Mapping[str, Any],
    validated_keys: set[str],
) -> bool:
    if path_key in validated_keys:
        return True
    if _base._manual_whole_image(record):
        return True
    status = _text(record.get("feedback_status")).casefold()
    if status in _HUMAN_STATUS:
        return True
    if record.get("false_positive_protected") is True or record.get("learning_excluded") is True:
        return True
    if _explicit_locked(record):
        return True
    if box.get("false_positive_protected") is True:
        return True
    if box.get("learning_excluded") is True or box.get("image_annotation_original") is not None:
        return True
    if _explicit_locked(box):
        return True
    if _text(box.get("feedback_status")).casefold() in _HUMAN_STATUS:
        return True
    if _text(box.get("label_source")).casefold() in _HUMAN_SOURCES:
        return True
    if _explicit_moving(box) or _explicit_moving(record):
        return True
    species = _base._species(box).casefold()
    if species in _EMPTY_LABELS:
        return True
    if _protected_identity(box) or _protected_identity(record):
        return True
    return False


@dataclass(frozen=True)
class _Ref:
    path: Path
    index: int
    box: Mapping[str, Any]
    record: Mapping[str, Any]
    key: str

    @cached_property
    def lighting(self) -> str:
        return _declared_lighting(self)


@dataclass(frozen=True)
class _SeedGroup:
    index: int
    refs: tuple[_Ref, ...]
    geom: Any
    edge_jitter: bool = False


@dataclass(frozen=True)
class _Sample:
    ref: _Ref
    image_key: tuple[str, str, int | None]
    target: np.ndarray
    grayscale: np.ndarray
    background: np.ndarray
    luma: float
    chroma: float
    geoms: tuple[Any, ...]


@dataclass
class _Profile:
    refs: tuple[_Ref, ...]
    geom: Any
    samples: tuple[_Sample, ...]
    representative: _Ref
    is_video: bool


@dataclass(frozen=True)
class _Registration:
    matrix: np.ndarray
    pixel_matrix: np.ndarray
    inliers: int
    ratio: float
    ncc: float
    scale_min: float
    scale_max: float
    rotation: float
    overlap: float


def _median_geometry(geometries: list[Any]) -> Any:
    values = np.asarray(
        [(item.x1, item.y1, item.x2, item.y2) for item in geometries],
        dtype=np.float64,
    )
    median = np.median(values, axis=0)
    return _base._Geometry(*(float(value) for value in median))


def _index_axis_margin(size: float) -> float:
    overlap_margin = (0.5 - _SAME_IOU_MIN) * min(1.0, float(size) / _SAME_IOU_MIN)
    return max(_SAME_CENTER_MAX, overlap_margin) + _MOTION_SPAN_MAX + _INDEX_EPSILON


def _index_rectangles(geometries: list[Any]) -> set[tuple[float, float, float, float]]:
    rectangles = set()
    for geometry in geometries:
        margin_x = _index_axis_margin(geometry.x2 - geometry.x1)
        margin_y = _index_axis_margin(geometry.y2 - geometry.y1)
        low_x = math.floor((geometry.x1 - margin_x) / _INDEX_QUERY_GRID) * _INDEX_QUERY_GRID
        low_y = math.floor((geometry.y1 - margin_y) / _INDEX_QUERY_GRID) * _INDEX_QUERY_GRID
        high_x = math.ceil((geometry.x2 + margin_x) / _INDEX_QUERY_GRID) * _INDEX_QUERY_GRID
        high_y = math.ceil((geometry.y2 + margin_y) / _INDEX_QUERY_GRID) * _INDEX_QUERY_GRID
        rectangles.add((
            round(low_x, 9), round(low_y, 9),
            round(high_x, 9), round(high_y, 9),
        ))
    return rectangles


def _ref_order(ref: _Ref) -> tuple[int, int, str, int]:
    frame = _base._frame_index(ref.path, ref.record, ref.box)
    if isinstance(frame, int) and not isinstance(frame, bool):
        return (0, frame, ref.key, ref.index)
    return (1, 0, ref.key, ref.index)


def _is_moving_geometry(geometries: list[Any], *, require_span: float = _MOTION_SPAN_MAX) -> bool:
    if len(geometries) < 2:
        return False
    centers = [item.center for item in geometries]
    xs = [point[0] for point in centers]
    ys = [point[1] for point in centers]
    span = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    if span > require_span:
        return True
    steps = [
        math.hypot(right[0] - left[0], right[1] - left[1])
        for left, right in zip(centers, centers[1:])
    ]
    if steps and max(steps) > _MOTION_STEP_MAX:
        return True
    sizes = [max(item.width, item.height) for item in geometries if max(item.width, item.height) > 0]
    if sizes:
        relative_limit = max(0.006, float(np.median(sizes)) * 0.80)
        if span > relative_limit:
            return True
    return False


def _rejected_cluster(box):
    """Only a verified rejection from the same run can bridge different events."""
    cluster = box.get("rejection_cluster")
    if (not isinstance(cluster, Mapping) or cluster.get("density_verified") is not True
            or cluster.get("is_noise") or cluster.get("status") != "clustered"
            or box.get("accepted") is not False
            or _base._species(box).casefold() not in {"unknown", "拒识/unknown", "拒识"}
            or any(source.get(k) is True for source in (box, _primary_candidate(box))
                   for k in ("accepted", "box_accepted", "sequence_accepted"))):
        return None
    run = _text(cluster.get("run_id"))
    number = _text(cluster.get("candidate_number"))
    if (not run or not number.isdecimal() or not number.strip("0")
            or cluster.get("cluster_id") != f"{run}:{number}"):
        return None
    return cluster["cluster_id"], _text(cluster.get("model_fingerprint"))


def _stable_large_region(geometries):
    """Allow an edge to fluctuate, but not a whole box to translate."""
    if len(geometries) < 2 or any(g is None or g.area < _REGION_MIN_AREA for g in geometries):
        return False
    for start, end in (("x1", "x2"), ("y1", "y2")):
        edges = [(getattr(g, start), getattr(g, end)) for g in geometries]
        # At least one side on each axis must stay anchored across all frames.
        if min(max(side) - min(side) for side in zip(*edges)) > _MOTION_SPAN_MAX:
            return False
        centers = [(lo + hi) / 2 for lo, hi in edges]
        limit = min(_REGION_MAX_DRIFT, min(hi - lo for lo, hi in edges) * _REGION_EDGE_FRACTION)
        if max(centers) - min(centers) > limit:
            return False
    return True


def _reviewable_jitter(ref, geometries):
    return (_is_video(ref.path, ref.record) and geometries[0].area >= _REGION_MIN_AREA
            and _rejected_cluster(ref.box) is not None and _stable_large_region(geometries))


def _stationary_clusters(context, path, record, check):
    """Validate all track members once, including frames outside the index hit."""
    if record.get("error") or record.get("sequence_pending") or record.get("annotation_review"):
        return {}
    tracks = defaultdict(list)
    for index, box in context.boxes(path, record):
        _check_cancelled(check)
        track = _track_id(box)
        if track:
            tracks[_event_id(box), track].append(_base._BoxRef(path, index, box, record))
    eligible = {}
    for key, members in tracks.items():
        cluster = _rejected_cluster(members[0].box)
        if not cluster or len(members) < 2:
            continue
        frames = set()
        geometries = []
        for member in members:
            _check_cancelled(check)
            box = member.box
            frame = _base._frame_index(member.path, record, box)
            if (frame is None or frame in frames or _rejected_cluster(box) != cluster
                    or not _track_reliable(box) or box.get("sequence_pending")
                    or box.get("false_positive") or _base._manual_box(box)
                    or _candidate_protected("", record, box, set())):
                break
            frames.add(frame)
            geometries.append(context.geometry(member))
        else:
            if _stable_large_region(geometries):
                eligible[key] = cluster
    return eligible


def recurring_video_pair(context, left, right, spatial, track_cache, check):
    """Allow only overlapping, stationary rejection tracks from the same camera."""
    if (spatial.iou < _REGION_MIN_IOU or left.path == right.path
            or left.path.parent != right.path.parent
            or not _is_video(left.path, left.record) or not _is_video(right.path, right.record)):
        return False
    cluster = _rejected_cluster(left.box)
    if not cluster or cluster != _rejected_cluster(right.box):
        return False
    left_source = _base._video_source(left.path, left.record)
    right_source = _base._video_source(right.path, right.record)
    if left_source == right_source or left_source.parent != right_source.parent:
        return False
    for ref in (left, right):
        if ref.path not in track_cache:
            track_cache[ref.path] = _stationary_clusters(context, ref.path, ref.record, check)
        key = _event_id(ref.box), _track_id(ref.box)
        if track_cache[ref.path].get(key) != cluster:
            return False
    return True


class _GeometryBook:
    def __init__(self, records: Mapping[Path, Mapping[str, Any]], check, feature_store=None):
        self._check = check
        self.context = _base._MatchContext(records)
        configure = getattr(feature_store, "configure", None)
        if callable(configure):
            configure(self.context)
        self._geometry_cache: dict[tuple[str, int], Any] = {}
        self._frame_cache: dict[tuple[str, int | None, int | None], tuple[Any, ...]] = {}

    def check_cancelled(self) -> None:
        _check_cancelled(self._check)

    def geometry(self, ref: _Ref):
        self.check_cancelled()
        geometry_key = (ref.key, ref.index)
        if geometry_key in self._geometry_cache:
            return self._geometry_cache[geometry_key]
        result = self.context.geometry(_base._BoxRef(ref.path, ref.index, ref.box, ref.record))
        self.check_cancelled()
        self._geometry_cache[geometry_key] = result
        return result

    def frame_geometries(
        self,
        ref: _Ref,
        frame_index: int | None = _AUTO,
    ) -> tuple[Any, ...]:
        video = _is_video(ref.path, ref.record)
        if frame_index is _AUTO:
            frame_index = _base._frame_index(ref.path, ref.record, ref.box) if video else None
        cache_key = (
            ref.key,
            frame_index if isinstance(frame_index, int) and not isinstance(frame_index, bool) else None,
            None if not video else 1,
        )
        cached = self._frame_cache.get(cache_key)
        if cached is not None:
            return cached
        geometries = []
        for index, box in self.context.boxes(ref.path, ref.record):
            self.check_cancelled()
            item = _Ref(ref.path, index, box, ref.record, ref.key)
            if video and isinstance(frame_index, int) and not isinstance(frame_index, bool):
                box_frame = _base._frame_index(ref.path, ref.record, box)
                if isinstance(box_frame, int) and not isinstance(box_frame, bool) and box_frame != frame_index:
                    continue
            geometry = self.geometry(item)
            if geometry is not None:
                geometries.append(geometry)
        if not geometries:
            geometry = self.geometry(ref)
            if geometry is not None:
                geometries.append(geometry)
        result = tuple(geometries)
        self._frame_cache[cache_key] = result
        return result


def _read_video_frame(source: Path, frame_index: int | None, check) -> np.ndarray | None:
    _check_cancelled(check)
    if not source.is_file():
        return None
    try:
        import cv2
    except Exception:
        return None
    _check_cancelled(check)
    capture = None
    frame = None
    try:
        capture = cv2.VideoCapture(str(source))
        if capture.isOpened():
            if frame_index is not None:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = capture.read()
            if not ok:
                frame = None
    except Exception:
        frame = None
    finally:
        if capture is not None:
            try:
                capture.release()
            except Exception:
                pass
    _check_cancelled(check)
    if frame is None:
        return None
    try:
        reduced = _base._reduce_frame(frame)
    except Exception:
        reduced = None
    _check_cancelled(check)
    return reduced


class _ImageStore:
    def __init__(self, check):
        self._check = check
        self._cache: OrderedDict[tuple[str, str, int | None], np.ndarray | None] = OrderedDict()

    def key_for(self, ref: _Ref, frame_index: int | None = _AUTO) -> tuple[str, str, int | None]:
        video = _is_video(ref.path, ref.record)
        source = _video_source(ref.path, ref.record) if video else ref.path
        if frame_index is _AUTO:
            frame = _base._frame_index(ref.path, ref.record, ref.box) if video else None
        else:
            frame = frame_index
            video = True
        if not isinstance(frame, int) or isinstance(frame, bool):
            frame = None
        return ("v" if video else "p", _norm_path(source), frame)

    def get(self, ref: _Ref, frame_index: int | None = _AUTO) -> tuple[tuple[str, str, int | None], np.ndarray | None]:
        key = self.key_for(ref, frame_index)
        return key, self.get_key(key)

    def get_key(self, key: tuple[str, str, int | None]) -> np.ndarray | None:
        _check_cancelled(self._check)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        kind, source_text, frame_index = key
        source = Path(source_text)
        image = None
        if kind == "p":
            if source.is_file():
                try:
                    _, image = _base._reduce_photo(source)
                except Exception:
                    image = None
        else:
            image = _read_video_frame(source, frame_index, self._check)
        _check_cancelled(self._check)
        self._cache[key] = image
        self._cache.move_to_end(key)
        while len(self._cache) > _IMAGE_CACHE_SIZE:
            self._cache.popitem(last=False)
        return image


def _declared_lighting(ref: _Ref) -> str:
    for source in (ref.box, _primary_candidate(ref.box), ref.record):
        if not isinstance(source, Mapping):
            continue
        if source.get("is_night") is True or source.get("night") is True:
            return "night"
        if source.get("is_day") is True or source.get("day") is True:
            return "day"
        if source.get("infrared") is True:
            return "night"
        for key in ("day_night", "lighting", "light_mode", "scene_light", "昼夜", "日夜", "光照", "光照条件"):
            value = _text(source.get(key)).casefold()
            if not value:
                continue
            if any(word in value for word in _NIGHT_WORDS):
                return "night"
            if any(word in value for word in _DAY_WORDS):
                return "day"
    return ""


def _declared_lighting_conflict(left: _Ref, right: _Ref) -> bool:
    left_mode = left.lighting
    right_mode = right.lighting
    return bool(left_mode and right_mode and left_mode != right_mode)


def _image_lighting(image: np.ndarray) -> tuple[float, float]:
    array = image.astype(np.float32) / 255.0
    luma = float(
        np.mean(0.299 * array[:, :, 0] + 0.587 * array[:, :, 1] + 0.114 * array[:, :, 2])
    )
    chroma = float(np.mean(array.max(axis=2) - array.min(axis=2)))
    return luma, chroma


def _lighting_class(luma: float, chroma: float) -> str:
    if luma < 0.18 or (luma < 0.28 and chroma < 0.045):
        return "night"
    if luma > 0.55 and chroma > 0.05:
        return "day"
    if luma > 0.36 and chroma > 0.055:
        return "day"
    return ""


def _lighting_mismatch(left: _Sample, right: _Sample) -> bool:
    if _declared_lighting_conflict(left.ref, right.ref):
        return True
    if abs(left.luma - right.luma) > 0.20:
        return True
    left_class = _lighting_class(left.luma, left.chroma)
    right_class = _lighting_class(right.luma, right.chroma)
    if left_class and right_class and left_class != right_class:
        return True
    if left.chroma < 0.035 and right.chroma > 0.09 and abs(left.luma - right.luma) > 0.10:
        return True
    if right.chroma < 0.035 and left.chroma > 0.09 and abs(left.luma - right.luma) > 0.10:
        return True
    left_declared = left.ref.lighting
    right_declared = right.ref.lighting
    if left_declared and right_class and left_declared != right_class:
        return True
    if right_declared and left_class and right_declared != left_class:
        return True
    return False


def _crop_rect(geometry: Any, width: int, height: int) -> tuple[int, int, int, int] | None:
    x1 = max(0, min(width, int(math.floor(geometry.x1 * width))))
    y1 = max(0, min(height, int(math.floor(geometry.y1 * height))))
    x2 = max(0, min(width, int(math.ceil(geometry.x2 * width))))
    y2 = max(0, min(height, int(math.ceil(geometry.y2 * height))))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return x1, y1, x2, y2


def _gray_signature(crop: np.ndarray) -> np.ndarray:
    small = np.asarray(
        Image.fromarray(crop.astype(np.uint8, copy=False)).resize((16, 16), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    gray = 0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
    return gray.reshape(-1)


def _background_vector(image: np.ndarray, geometry: Any, all_geometries: tuple[Any, ...]) -> np.ndarray | None:
    height, width = image.shape[:2]
    rect = _crop_rect(geometry, width, height)
    if rect is None:
        return None
    box_x1, box_y1, box_x2, box_y2 = rect
    box_width = box_x2 - box_x1
    box_height = box_y2 - box_y1
    pad_x = max(4, box_width)
    pad_y = max(4, box_height)
    x1 = max(0, box_x1 - pad_x)
    y1 = max(0, box_y1 - pad_y)
    x2 = min(width, box_x2 + pad_x)
    y2 = min(height, box_y2 + pad_y)
    roi = image[y1:y2, x1:x2]
    if roi.shape[0] < 2 or roi.shape[1] < 2:
        return None
    mask = np.zeros(roi.shape[:2], dtype=bool)
    geometries = (geometry, *all_geometries)
    for item in geometries:
        gx1 = max(0, int(math.floor(item.x1 * width)) - 2 - x1)
        gy1 = max(0, int(math.floor(item.y1 * height)) - 2 - y1)
        gx2 = min(roi.shape[1], int(math.ceil(item.x2 * width)) + 2 - x1)
        gy2 = min(roi.shape[0], int(math.ceil(item.y2 * height)) + 2 - y1)
        if gx2 > gx1 and gy2 > gy1:
            mask[gy1:gy2, gx1:gx2] = True
    ring = ~mask
    if int(ring.sum()) < max(24, int(mask.size * 0.08)):
        roi = image
        mask = np.zeros((height, width), dtype=bool)
        for item in geometries:
            gx1 = max(0, int(math.floor(item.x1 * width)) - 3)
            gy1 = max(0, int(math.floor(item.y1 * height)) - 3)
            gx2 = min(width, int(math.ceil(item.x2 * width)) + 3)
            gy2 = min(height, int(math.ceil(item.y2 * height)) + 3)
            if gx2 > gx1 and gy2 > gy1:
                mask[gy1:gy2, gx1:gx2] = True
        ring = ~mask
        if int(ring.sum()) < 64:
            return None
    fill = np.mean(roi[ring].astype(np.float32), axis=0).astype(np.uint8)
    filled = roi.copy()
    filled[mask] = fill
    return _base._crop_visual(filled)


def _make_sample(
    ref: _Ref,
    image_key: tuple[str, str, int | None],
    image: np.ndarray,
    geometry_book: _GeometryBook,
    *,
    geoms: tuple[Any, ...] | None = None,
    target_override: np.ndarray | None = None,
) -> _Sample | None:
    geometry = geometry_book.geometry(ref)
    if geometry is None:
        return None
    height, width = image.shape[:2]
    rect = _crop_rect(geometry, width, height)
    if rect is None:
        return None
    x1, y1, x2, y2 = rect
    crop = image[y1:y2, x1:x2]
    target = target_override
    if (target is None or target.ndim != 1 or not target.size
            or not np.isfinite(target).all()):
        target = _base._crop_visual(crop)
    if target is None:
        return None
    frame_geoms = geoms if geoms is not None else geometry_book.frame_geometries(ref)
    background = _background_vector(image, geometry, frame_geoms)
    if background is None:
        return None
    if target.shape != background.shape:
        target = _base._crop_visual(crop)
        if target is None:
            return None
    luma, chroma = _image_lighting(image)
    return _Sample(
        ref=ref,
        image_key=image_key,
        target=target,
        grayscale=_gray_signature(crop),
        background=background,
        luma=luma,
        chroma=chroma,
        geoms=tuple(frame_geoms),
    )


def _sample_cache_key(
    store,
    ref: _Ref,
    geometry: Any,
    frame_geoms: tuple[Any, ...],
    image_key: tuple[str, str, int | None],
) -> bytes | None:
    if store is None:
        return None
    builder = getattr(store, "fixed_feature_key", None)
    if not callable(builder):
        return None
    try:
        return builder(ref, geometry, frame_geoms, image_key, _FIXED_FEATURE_VERSION)
    except Exception:
        return None


def _sample_for_image_key(
    ref: _Ref,
    image_key: tuple[str, str, int | None],
    images: _ImageStore,
    geometry_book: _GeometryBook,
    store,
    check,
    *,
    geoms: tuple[Any, ...] | None = None,
) -> _Sample | None:
    _check_cancelled(check)
    geometry = geometry_book.geometry(ref)
    if geometry is None:
        return None
    frame_geoms = geoms if geoms is not None else geometry_book.frame_geometries(ref)
    cache_key = _sample_cache_key(store, ref, geometry, frame_geoms, image_key)
    if cache_key is not None:
        try:
            cached = store.fixed_feature_get(ref, cache_key, _FIXED_FEATURE_VERSION)
        except Exception:
            cached = None
        if cached is not None:
            target, grayscale, background, luma, chroma = cached
            return _Sample(
                ref=ref,
                image_key=image_key,
                target=target,
                grayscale=grayscale,
                background=background,
                luma=luma,
                chroma=chroma,
                geoms=tuple(frame_geoms),
            )
    _check_cancelled(check)
    image = images.get_key(image_key)
    if image is None:
        return None
    compatible_target = None
    if image_key == images.key_for(ref):
        getter = getattr(store, "fixed_compatible_target", None)
        if callable(getter):
            try:
                compatible_target = getter(
                    geometry_book.context,
                    _base._BoxRef(ref.path, ref.index, ref.box, ref.record),
                )
            except Exception:
                compatible_target = None
    sample = _make_sample(
        ref,
        image_key,
        image,
        geometry_book,
        geoms=frame_geoms,
        target_override=compatible_target,
    )
    # The persistent slot belongs to (file, box), not to an adjacent
    # video frame used solely for a temporal check. Keep the main sample.
    if sample is not None and cache_key is not None and image_key == images.key_for(ref):
        try:
            store.fixed_feature_put(
                ref,
                cache_key,
                _FIXED_FEATURE_VERSION,
                sample.target,
                sample.grayscale,
                sample.background,
                sample.luma,
                sample.chroma,
            )
        except Exception:
            pass
    return sample


def _pearson(left: np.ndarray | None, right: np.ndarray | None) -> float | None:
    if left is None or right is None or left.shape != right.shape or left.size < 4:
        return None
    left_array = left.astype(np.float64, copy=False).reshape(-1)
    right_array = right.astype(np.float64, copy=False).reshape(-1)
    left_centered = left_array - left_array.mean()
    right_centered = right_array - right_array.mean()
    left_norm = float(np.linalg.norm(left_centered))
    right_norm = float(np.linalg.norm(right_centered))
    if left_norm <= 1e-9 or right_norm <= 1e-9:
        return None
    return _base._clamp(float(np.dot(left_centered, right_centered) / (left_norm * right_norm)), -1.0, 1.0)


def _target_similarity(left: _Sample, right: _Sample) -> float:
    if left.target.shape != right.target.shape:
        return 0.0
    cosine = _base._clamp(float(np.dot(left.target, right.target)))
    correlation = _pearson(left.grayscale, right.grayscale)
    if correlation is None:
        return cosine
    return _base._clamp(0.72 * cosine + 0.28 * max(0.0, correlation))


def _background_similarity(left: _Sample, right: _Sample) -> float:
    if left.background.shape != right.background.shape:
        return 0.0
    return _base._clamp(float(np.dot(left.background, right.background)))


class _ProfileCache:
    def __init__(
        self,
        images: _ImageStore,
        geometry_book: _GeometryBook,
        check,
        feature_store=None,
        limit: int = _PROFILE_CACHE_SIZE,
    ):
        self.images = images
        self.geometry_book = geometry_book
        self.feature_store = feature_store
        self.limit = limit
        self.check = check
        self.cache: OrderedDict[Any, _Profile | None] = OrderedDict()

    def get(self, cache_key: Any, refs: tuple[_Ref, ...], *, is_video: bool) -> _Profile | None:
        _check_cancelled(self.check)
        if cache_key in self.cache:
            self.cache.move_to_end(cache_key)
            return self.cache[cache_key]
        ordered = sorted(refs, key=_ref_order)
        representative = ordered[len(ordered) // 2]
        candidates: list[_Ref] = []
        if len(ordered) > 1:
            candidates.extend((ordered[0], ordered[-1]))
        else:
            candidates.append(ordered[0])
        if representative not in candidates:
            candidates.append(representative)
        samples: list[_Sample] = []
        seen_images: set[tuple[str, str, int | None]] = set()
        for ref in candidates[:_MAX_SAMPLE_ATTEMPTS]:
            _check_cancelled(self.check)
            image_key = self.images.key_for(ref)
            if image_key in seen_images:
                continue
            sample = _sample_for_image_key(
                ref,
                image_key,
                self.images,
                self.geometry_book,
                self.feature_store,
                self.check,
            )
            _check_cancelled(self.check)
            if sample is None:
                continue
            samples.append(sample)
            seen_images.add(image_key)
            if len(samples) >= _MAX_GROUP_SAMPLES:
                break
        geometries = [self.geometry_book.geometry(ref) for ref in refs]
        geometries = [item for item in geometries if item is not None]
        profile = None
        if samples and geometries:
            profile = _Profile(
                refs=tuple(refs),
                geom=_median_geometry(geometries),
                samples=tuple(samples),
                representative=representative,
                is_video=bool(is_video),
            )
        self.cache[cache_key] = profile
        self.cache.move_to_end(cache_key)
        while len(self.cache) > self.limit:
            self.cache.popitem(last=False)
        return profile


def _static_mask(image_shape: tuple[int, ...], geometries: tuple[Any, ...]) -> np.ndarray:
    height, width = image_shape[:2]
    mask = np.full((height, width), 255, dtype=np.uint8)
    for geometry in geometries:
        x1 = max(0, int(math.floor(geometry.x1 * width)) - 3)
        y1 = max(0, int(math.floor(geometry.y1 * height)) - 3)
        x2 = min(width, int(math.ceil(geometry.x2 * width)) + 3)
        y2 = min(height, int(math.ceil(geometry.y2 * height)) + 3)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 0
    return mask


def _gray_float(image: np.ndarray) -> np.ndarray:
    array = image.astype(np.float32)
    return 0.299 * array[:, :, 0] + 0.587 * array[:, :, 1] + 0.114 * array[:, :, 2]


def _estimate_registration(left: _Sample, left_image: np.ndarray, right: _Sample, right_image: np.ndarray, check) -> _Registration | None:
    _check_cancelled(check)
    try:
        import cv2
    except Exception:
        return None
    left_gray_float = _gray_float(left_image)
    right_gray_float = _gray_float(right_image)
    left_gray = np.clip(left_gray_float, 0, 255).astype(np.uint8)
    right_gray = np.clip(right_gray_float, 0, 255).astype(np.uint8)
    height_a, width_a = left_gray.shape[:2]
    height_b, width_b = right_gray.shape[:2]
    if min(height_a, width_a, height_b, width_b) < 16:
        return None
    mask_a = _static_mask(left_gray.shape, left.geoms)
    mask_b = _static_mask(right_gray.shape, right.geoms)
    if int((mask_a > 0).sum()) < 64 or int((mask_b > 0).sum()) < 64:
        return None
    _check_cancelled(check)
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        left_eq = clahe.apply(left_gray)
        right_eq = clahe.apply(right_gray)
        orb = cv2.ORB_create(nfeatures=600, edgeThreshold=12, patchSize=21, fastThreshold=8)
        key_a, desc_a = orb.detectAndCompute(left_eq, mask_a)
        key_b, desc_b = orb.detectAndCompute(right_eq, mask_b)
    except Exception:
        return None
    _check_cancelled(check)
    if desc_a is None or desc_b is None or len(key_a) < 8 or len(key_b) < 8:
        return None
    try:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        pairs = matcher.knnMatch(desc_a, desc_b, k=2)
    except Exception:
        return None
    _check_cancelled(check)
    good = []
    for pair in pairs:
        if len(pair) != 2:
            continue
        first, second = pair
        if first.distance <= 52 and first.distance < 0.78 * max(1, second.distance):
            good.append(first)
    if len(good) < 8:
        return None
    source_points = np.float32([key_a[item.queryIdx].pt for item in good])
    target_points = np.float32([key_b[item.trainIdx].pt for item in good])
    try:
        matrix, inlier_mask = cv2.estimateAffine2D(
            source_points,
            target_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=2.2,
            maxIters=2000,
            confidence=0.995,
            refineIters=10,
        )
    except Exception:
        return None
    _check_cancelled(check)
    if matrix is None or inlier_mask is None or not np.isfinite(matrix).all():
        return None
    inliers_array = np.asarray(inlier_mask).reshape(-1) > 0
    inlier_count = int(inliers_array.sum())
    if inlier_count < 8:
        return None
    ratio = inlier_count / max(1, len(good))
    if ratio < 0.45:
        return None
    src_inliers = source_points[inliers_array]
    dst_inliers = target_points[inliers_array]
    src_norm = np.column_stack((src_inliers[:, 0] / width_a, src_inliers[:, 1] / height_a))
    span_x = float(src_norm[:, 0].max() - src_norm[:, 0].min())
    span_y = float(src_norm[:, 1].max() - src_norm[:, 1].min())
    if max(span_x, span_y) < 0.16 or min(span_x, span_y) < 0.045:
        return None
    predicted = np.column_stack((src_inliers, np.ones(len(src_inliers), dtype=np.float32))) @ matrix.T
    residuals = np.linalg.norm(predicted - dst_inliers, axis=1)
    if float(np.median(residuals)) > 2.4:
        return None
    linear = matrix[:, :2].astype(np.float64)
    determinant = float(np.linalg.det(linear))
    if not math.isfinite(determinant) or determinant <= 0:
        return None
    singular = np.linalg.svd(linear, compute_uv=False)
    scale_min = float(singular[-1])
    scale_max = float(singular[0])
    if scale_min < 0.25 or scale_max > 4.0 or scale_max / max(scale_min, 1e-9) > 3.0:
        return None
    rotation = math.degrees(math.atan2(
        float(linear[1, 0] - linear[0, 1]),
        float(linear[0, 0] + linear[1, 1]),
    ))
    if abs(rotation) > 8.0:
        return None
    normalized = np.eye(3, dtype=np.float64)
    normalized[0, 0] = float(matrix[0, 0]) * width_a / width_b
    normalized[0, 1] = float(matrix[0, 1]) * height_a / width_b
    normalized[0, 2] = float(matrix[0, 2]) / width_b
    normalized[1, 0] = float(matrix[1, 0]) * width_a / height_b
    normalized[1, 1] = float(matrix[1, 1]) * height_a / height_b
    normalized[1, 2] = float(matrix[1, 2]) / height_b
    if not np.isfinite(normalized).all():
        return None
    _check_cancelled(check)
    try:
        inverse = cv2.invertAffineTransform(matrix)
        blurred_left = cv2.GaussianBlur(left_gray_float, (3, 3), 0)
        blurred_right = cv2.GaussianBlur(right_gray_float, (3, 3), 0)
        warped_right = cv2.warpAffine(
            blurred_right,
            inverse,
            (width_a, height_a),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        warped_mask = cv2.warpAffine(
            mask_b,
            inverse,
            (width_a, height_a),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        ) > 0
    except Exception:
        return None
    _check_cancelled(check)
    valid = (mask_a > 0) & warped_mask
    valid_count = int(valid.sum())
    warped_total = int((warped_mask > 0).sum())
    overlap = valid_count / max(1, min(int((mask_a > 0).sum()), warped_total))
    if overlap < 0.14 or valid_count < 96:
        return None
    left_values = blurred_left[valid].astype(np.float64)
    right_values = warped_right[valid].astype(np.float64)
    if left_values.std() < 1.5 or right_values.std() < 1.5:
        ncc = 1.0 if abs(float(left_values.mean() - right_values.mean())) < 8.0 else 0.0
    else:
        correlation = _pearson(left_values, right_values)
        ncc = 0.0 if correlation is None else _base._clamp(correlation)
    if ncc < 0.40:
        return None
    return _Registration(
        matrix=normalized,
        pixel_matrix=np.asarray(matrix, dtype=np.float64),
        inliers=inlier_count,
        ratio=float(ratio),
        ncc=float(ncc),
        scale_min=scale_min,
        scale_max=scale_max,
        rotation=float(rotation),
        overlap=float(overlap),
    )


def _camera_shifted(registration: _Registration) -> bool:
    center = registration.matrix @ np.array([0.5, 0.5, 1.0], dtype=np.float64)
    translation = math.hypot(float(center[0] - 0.5), float(center[1] - 0.5))
    singular = np.linalg.svd(registration.matrix[:2, :2], compute_uv=False)
    scale_deviation = max(abs(math.log(max(float(value), 1e-9))) for value in singular)
    return (
        translation > _CAMERA_SHIFT_TOL
        or scale_deviation > _CAMERA_SCALE_TOL
        or abs(registration.rotation) > _CAMERA_ROTATION_TOL
    )


def _phase_shift(left: _Sample, right: _Sample, left_image: np.ndarray, right_image: np.ndarray, check) -> tuple[float, float, float] | None:
    if left_image.shape[:2] != right_image.shape[:2]:
        return None
    try:
        import cv2
    except Exception:
        return None
    left_gray = _gray_float(left_image)
    right_gray = _gray_float(right_image)
    left_mask = _static_mask(left_image.shape, left.geoms) > 0
    right_mask = _static_mask(right_image.shape, right.geoms) > 0
    if left_mask.any():
        left_gray = left_gray.copy()
        left_gray[~left_mask] = float(left_gray[left_mask].mean())
    if right_mask.any():
        right_gray = right_gray.copy()
        right_gray[~right_mask] = float(right_gray[right_mask].mean())
    height, width = left_gray.shape[:2]
    window = cv2.createHanningWindow((width, height), cv2.CV_32F)
    _check_cancelled(check)
    try:
        shift, response = cv2.phaseCorrelate(
            left_gray.astype(np.float32),
            right_gray.astype(np.float32),
            window,
        )
    except Exception:
        return None
    _check_cancelled(check)
    if not math.isfinite(response) or response < 0.12:
        return None
    return float(response), float(shift[0]) / width, float(shift[1]) / height


class _RegistrationCache:
    def __init__(self, images: _ImageStore, check):
        self.images = images
        self.check = check
        self.cache: OrderedDict[
            tuple[tuple[str, str, int | None], tuple[str, str, int | None]],
            _Registration | None,
        ] = OrderedDict()

    def get(self, left: _Sample, right: _Sample) -> _Registration | None:
        _check_cancelled(self.check)
        cache_key = (left.image_key, right.image_key)
        if cache_key in self.cache:
            self.cache.move_to_end(cache_key)
            return self.cache[cache_key]
        result = _MISSING
        if left.image_key == right.image_key:
            result = _Registration(
                matrix=np.eye(3, dtype=np.float64),
                pixel_matrix=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
                inliers=0,
                ratio=1.0,
                ncc=1.0,
                scale_min=1.0,
                scale_max=1.0,
                rotation=0.0,
                overlap=1.0,
            )
        else:
            left_image = self.images.get_key(left.image_key)
            right_image = self.images.get_key(right.image_key)
            if left_image is not None and right_image is not None:
                result = _estimate_registration(left, left_image, right, right_image, self.check)
        registration = None if result is _MISSING else result
        self.cache[cache_key] = registration
        self.cache.move_to_end(cache_key)
        while len(self.cache) > _REGISTRATION_CACHE_SIZE:
            self.cache.popitem(last=False)
        return registration

    def camera_stable(self, left: _Sample, right: _Sample) -> bool:
        if left.image_key == right.image_key:
            return True
        registration = self.get(left, right)
        if registration is not None:
            return not _camera_shifted(registration)
        left_image = self.images.get_key(left.image_key)
        right_image = self.images.get_key(right.image_key)
        if left_image is None or right_image is None:
            return False
        phase = _phase_shift(left, right, left_image, right_image, self.check)
        if phase is not None and math.hypot(phase[1], phase[2]) > _CAMERA_SHIFT_TOL:
            return False
        return True


def _video_temporal_stable(
    profile: _Profile,
    images: _ImageStore,
    geometry_book: _GeometryBook,
    registrations: _RegistrationCache,
    check,
    feature_store=None,
) -> bool:
    samples = list(profile.samples)
    if len(samples) < 2:
        base = samples[0]
        kind, _, frame = base.image_key
        if kind != "v":
            return False
        neighbor_frames: list[int | None] = []
        if isinstance(frame, int):
            neighbor_frames.extend((frame + 1, frame - 1))
        else:
            neighbor_frames.extend((1, 0))
        neighbor = None
        for neighbor_frame in neighbor_frames:
            _check_cancelled(check)
            if isinstance(frame, int) and neighbor_frame is not None and neighbor_frame < 0:
                continue
            key = images.key_for(base.ref, neighbor_frame)
            if key == base.image_key:
                continue
            candidate = _sample_for_image_key(
                base.ref,
                key,
                images,
                geometry_book,
                feature_store,
                check,
                geoms=base.geoms,
            )
            _check_cancelled(check)
            if candidate is not None:
                neighbor = candidate
                break
        if neighbor is None:
            return False
        samples.append(neighbor)
    left, right = samples[0], samples[1]
    if _lighting_mismatch(left, right):
        return False
    if _target_similarity(left, right) < _VIDEO_TARGET_STABLE_MIN:
        return False
    if _background_similarity(left, right) < _VIDEO_BACKGROUND_STABLE_MIN:
        return False
    if not registrations.camera_stable(left, right):
        return False
    return True


def _map_geometry(geometry: Any, matrix: np.ndarray) -> tuple[Any, np.ndarray]:
    points = np.array([
        [geometry.x1, geometry.y1, 1.0],
        [geometry.x2, geometry.y1, 1.0],
        [geometry.x2, geometry.y2, 1.0],
        [geometry.x1, geometry.y2, 1.0],
    ], dtype=np.float64)
    mapped = points @ matrix.T
    mapped_points = mapped[:, :2]
    xs = mapped_points[:, 0]
    ys = mapped_points[:, 1]
    return _base._Geometry(
        float(xs.min()),
        float(ys.min()),
        float(xs.max()),
        float(ys.max()),
    ), mapped_points


def _inside_frame(points: np.ndarray) -> bool:
    return bool(
        np.all(points[:, 0] >= -0.002)
        and np.all(points[:, 0] <= 1.002)
        and np.all(points[:, 1] >= -0.002)
        and np.all(points[:, 1] <= 1.002)
    )


def _same_position_ok(spatial: Any) -> bool:
    return bool(
        spatial.iou >= _SAME_IOU_MIN
        or (
            spatial.center_dist <= _SAME_CENTER_MAX
            and spatial.scale >= _SAME_SCALE_MIN
        )
    )


def _coarse_position_ok(left: Any, right: Any, *, cross_media: bool) -> bool:
    # A gap larger than the center limit rules out both overlap and proximity.
    limit = _CROSS_CENTER_MAX if cross_media else _SAME_CENTER_MAX
    if (left.x1 - right.x2 > limit or right.x1 - left.x2 > limit
            or left.y1 - right.y2 > limit or right.y1 - left.y2 > limit):
        return False
    spatial = _base._position_metrics(left, right)
    if not cross_media:
        return _same_position_ok(spatial)
    return bool(
        spatial.center_dist <= _CROSS_CENTER_MAX
        and _CROSS_SCALE_MIN <= spatial.scale <= _CROSS_SCALE_MAX
    )


def _cross_prefilter_ok(spatial: Any) -> bool:
    return bool(
        spatial.iou >= _CROSS_PREFILTER_IOU_MIN
        or (
            spatial.center_dist <= _CROSS_PREFILTER_CENTER_MAX
            and spatial.scale >= _CROSS_PREFILTER_SCALE_MIN
        )
    )


@dataclass(frozen=True)
class _CandidateGroup:
    key: Hashable
    refs: tuple[_Ref, ...]
    geom: Any
    is_video: bool
    signature: Hashable | None
    edge_jitter: bool = False


def _media_signature(
    ref: _Ref,
    camera_key: str,
    geometry_book: _GeometryBook,
) -> Hashable | None:
    dimensions = _base._MatchContext.record_dimensions(ref.record)
    if dimensions is None:
        geometry_book.check_cancelled()
        dimensions = geometry_book.context.dimensions(ref.path, ref.record)
        geometry_book.check_cancelled()
    if dimensions is None:
        return None
    return (
        "video" if _is_video(ref.path, ref.record) else "photo",
        camera_key,
        int(dimensions[0]),
        int(dimensions[1]),
        ref.lighting,
    )


class _SignatureTransforms:
    def __init__(
        self,
        groups: list[_CandidateGroup],
        profiles: _ProfileCache,
        registrations: _RegistrationCache,
        check,
    ):
        self.groups = groups
        self.profiles = profiles
        self.registrations = registrations
        self.check = check
        self.by_signature: dict[Hashable, list[int]] = defaultdict(list)
        for index, group in enumerate(groups):
            if group.signature is not None:
                self.by_signature[group.signature].append(index)
        self.cache: dict[tuple[int, Hashable], tuple[np.ndarray, ...]] = {}

    def matrices(self, seed: _SeedGroup, seed_profile: _Profile, group_index: int) -> tuple[np.ndarray, ...]:
        signature = self.groups[group_index].signature
        if signature is None:
            return ()
        cache_key = (seed.index, signature)
        if cache_key in self.cache:
            return self.cache[cache_key]
        indices = self.by_signature.get(signature, [])
        seed_center = seed.geom.center
        ordered = sorted(
            indices,
            key=lambda index: (
                math.hypot(
                    self.groups[index].geom.center[0] - seed_center[0],
                    self.groups[index].geom.center[1] - seed_center[1],
                ),
                index,
            ),
        )
        matrices: list[np.ndarray] = []
        attempts = 0
        for candidate_index in ordered:
            if attempts >= _SIGNATURE_PROBES:
                break
            _check_cancelled(self.check)
            group = self.groups[candidate_index]
            if _declared_lighting_conflict(seed.refs[0], group.refs[0]):
                continue
            attempts += 1
            profile = self.profiles.get(
                ("candidate", group.key),
                group.refs,
                is_video=group.is_video,
            )
            if profile is None:
                continue
            if _lighting_mismatch(seed_profile.samples[0], profile.samples[0]):
                continue
            registration = self.registrations.get(seed_profile.samples[0], profile.samples[0])
            if registration is not None:
                matrices.append(registration.matrix)
        result = tuple(matrices)
        self.cache[cache_key] = result
        return result


def _profile_similarity(seed: _Profile, candidate: _Profile) -> tuple[float, float]:
    target_scores: list[float] = []
    background_scores: list[float] = []
    for candidate_sample in candidate.samples:
        best_pair = None
        for seed_sample in seed.samples:
            if _lighting_mismatch(seed_sample, candidate_sample):
                continue
            target = _target_similarity(seed_sample, candidate_sample)
            background = _background_similarity(seed_sample, candidate_sample)
            rank = 0.60 * target + 0.40 * background
            if best_pair is None or rank > best_pair[0]:
                best_pair = (rank, target, background)
        if best_pair is not None:
            target_scores.append(best_pair[1])
            background_scores.append(best_pair[2])
        else:
            target_scores.append(0.0)
            background_scores.append(0.0)
    if not target_scores:
        return 0.0, 0.0
    return min(target_scores), min(background_scores)


def indexed_candidate_files(
    index,
    records: Mapping[Path, Mapping[str, Any]],
    groups: list[list[tuple[Path, int]]],
    *,
    check=None,
    history: bool = False,
) -> set[str] | None:
    """Return a semantics-safe superset of candidate files from the camera index."""
    if history or index is None or not getattr(index, "fixed_ready", False):
        return None
    _check_cancelled(check)
    context = _base._MatchContext(records)
    configure = getattr(index, "configure", None)
    if callable(configure):
        configure(context)
    seed_geometries: list[Any] = []
    for raw_group in groups or []:
        _check_cancelled(check)
        geometries = []
        ordered = []
        is_video = False
        for raw_item in raw_group or []:
            try:
                path, box_index = Path(raw_item[0]), int(raw_item[1])
            except (TypeError, ValueError, OverflowError):
                continue
            record = records.get(path)
            if not isinstance(record, Mapping):
                continue
            ref = context.ref(path, record, box_index)
            if ref is None:
                continue
            geometry = context.geometry(ref)
            if geometry is not None:
                geometries.append(geometry)
                if len(groups) == 1:
                    ordered.append((_Ref(path, box_index, ref.box, record, _norm_path(path)), geometry))
            if _is_video(path, record):
                is_video = True
        if not geometries:
            continue
        # Right-click submits exactly one validated track. Use the same
        # frame order and full-precision geometry as find_fixed_candidates.
        # A moving seed remains reviewable but cannot produce any matches.
        # Keep the original search universe for mixed groups and probes.
        if ordered and getattr(index, "extent", None) is not None:
            ordered.sort(key=lambda pair: _ref_order(pair[0]))
            if any(_explicit_moving(ref.box) for ref, _ in ordered):
                return set()
            ordered_geoms = [geom for _, geom in ordered]
            if _is_moving_geometry(ordered_geoms):
                if not _reviewable_jitter(ordered[0][0], ordered_geoms):
                    return set()
                return set(index.fixed_video_names())
        if is_video:
            # Videos may register across a large camera movement or to a
            # cropped cross-media frame, so spatial bounds cannot narrow them.
            return set(index.fixed_all_names())
        seed_geometries.append(_median_geometry(geometries))
    if not seed_geometries:
        return set()
    rectangles = _index_rectangles(seed_geometries)
    if len(rectangles) > _INDEX_QUERY_LIMIT:
        return set(index.fixed_all_names())
    # Opposite-media candidates are never spatially truncated. Same-media
    # photo/photo candidates use the existing validated bounds RTree, with
    # outward-rounded per-axis expansion that retains nearby non-overlap.
    video_names = set(index.fixed_video_names())
    return index.fixed_group_candidates(sorted(rectangles), video_names)


def find_fixed_candidates(
    records: dict[Path, dict],
    seeds: list[list[tuple[Path, int]]],
    *,
    validated: set[Path],
    check,
    progress=None,
    photos_only=None,
    history: bool = False,
    feature_store=None,
) -> list[dict]:
    """Return new trajectory-level matches supported by one or more seed events."""
    _check_cancelled(check)
    rows: list[tuple[Path, Mapping[str, Any], str]] = []
    normalized_records: dict[Path, Mapping[str, Any]] = {}
    row_meta: dict[str, tuple[str, bool, str]] = {}
    for raw_path, record in records.items():
        _check_cancelled(check)
        if not isinstance(record, Mapping):
            continue
        path = raw_path if isinstance(raw_path, Path) else Path(raw_path)
        path_key = _norm_path(path)
        rows.append((path, record, path_key))
        normalized_records[path] = record
        if path_key not in row_meta:
            row_meta[path_key] = (
                _norm_path(path.parent),
                _is_video(path, {}),
                _norm_path(_base._video_source(path, {})),
            )
    rows.sort(key=lambda item: item[2])
    by_key = {key: (path, record) for path, record, key in rows}
    validated_keys = {_norm_path(path) for path in (validated or set())}
    geometry_book = _GeometryBook(normalized_records, check, feature_store)
    images = _ImageStore(check)
    profiles = _ProfileCache(images, geometry_book, check, feature_store=feature_store)
    # A pass over many seeds must not evict their descriptors on every
    # candidate. Only compact descriptors are retained, not decoded images.
    seed_profiles = _ProfileCache(
        images, geometry_book, check, feature_store=feature_store,
        limit=_SEED_PROFILE_CACHE_SIZE,
    )
    registrations = _RegistrationCache(images, check)

    last_fraction = 0.0

    def report(phase: str, done: int, total: int, fraction: float) -> None:
        nonlocal last_fraction
        if progress is None:
            return
        fraction = max(last_fraction, _base._clamp(fraction))
        last_fraction = fraction
        progress(phase, max(0, int(done)), max(0, int(total)), fraction)

    seed_boxes = {}

    def build_ref(path: Path, record: Mapping[str, Any], index: int, path_key: str) -> _Ref | None:
        if index < 0:
            return None
        if path not in seed_boxes:
            seed_boxes[path] = dict(geometry_book.context.boxes(path, record))
        box = seed_boxes[path].get(index)
        return _Ref(path, index, box, record, path_key) if box is not None else None

    seed_groups: list[_SeedGroup] = []
    seed_member_ids: set[tuple[str, int]] = set()
    seed_track_keys: set[Hashable] = set()
    raw_seed_groups = list(seeds or [])
    report("整理种子", 0, len(raw_seed_groups), 0.01)
    for seed_index, raw_group in enumerate(raw_seed_groups):
        _check_cancelled(check)
        refs: list[_Ref] = []
        seen_refs: set[tuple[str, int]] = set()
        for raw_item in raw_group or []:
            _check_cancelled(check)
            try:
                raw_path, raw_index = raw_item
                path_key = _norm_path(Path(raw_path))
                box_index = int(raw_index)
            except (TypeError, ValueError, OverflowError):
                continue
            located = by_key.get(path_key)
            if located is None:
                continue
            path, record = located
            ref = build_ref(path, record, box_index, path_key)
            if ref is None:
                continue
            identity = (ref.key, ref.index)
            if identity in seen_refs:
                continue
            geometry = geometry_book.geometry(ref)
            if geometry is None:
                continue
            refs.append(ref)
            seen_refs.add(identity)
        if not refs:
            report("整理种子", seed_index + 1, len(raw_seed_groups), 0.01 + 0.07 * (seed_index + 1) / max(1, len(raw_seed_groups)))
            continue
        ordered_refs = tuple(sorted(refs, key=_ref_order))
        geometries = [geometry_book.geometry(ref) for ref in ordered_refs]
        geometries = [item for item in geometries if item is not None]
        group_keys = {_group_key_cached(ref, row_meta[ref.key]) for ref in ordered_refs}
        has_explicit_moving = any(_explicit_moving(ref.box) for ref in ordered_refs)
        edge_jitter = _is_moving_geometry(geometries)
        if has_explicit_moving or (edge_jitter and (
                history or not _reviewable_jitter(ordered_refs[0], geometries))):
            report("整理种子", seed_index + 1, len(raw_seed_groups), 0.01 + 0.07 * (seed_index + 1) / max(1, len(raw_seed_groups)))
            continue
        seed_groups.append(_SeedGroup(seed_index, ordered_refs, _median_geometry(geometries), edge_jitter))
        seed_member_ids.update((ref.key, ref.index) for ref in ordered_refs)
        for key in group_keys:
            if key and key[0] != "single":
                seed_track_keys.add(key)
        report("整理种子", seed_index + 1, len(raw_seed_groups), 0.01 + 0.07 * (seed_index + 1) / max(1, len(raw_seed_groups)))
    if not seed_groups:
        report("完成", 1, 1, 1.0)
        return []

    candidate_buckets: dict[Hashable, list[_Ref]] = defaultdict(list)
    all_track_members: dict[Hashable, list[_Ref]] = defaultdict(list)
    for path, record, path_key in rows:
        _check_cancelled(check)
        if photos_only is not None and photos_only() and _is_video(path, record):
            continue
        record_protected = (
            path_key in validated_keys
            or _base._manual_whole_image(record)
            or _text(record.get("feedback_status")).casefold() in _HUMAN_STATUS
        )
        for index, box in geometry_book.context.boxes(path, record):
            _check_cancelled(check)
            if photos_only is not None and photos_only() and _is_video(path, record):
                break
            ref = _Ref(path, index, box, record, path_key)
            geometry = geometry_book.geometry(ref)
            if geometry is None:
                continue
            key = _group_key_cached(ref, row_meta[path_key])
            if key[0] != "single":
                all_track_members[key].append(ref)
            if record_protected or (path_key, index) in seed_member_ids or key in seed_track_keys:
                continue
            if _candidate_protected(path_key, record, box, validated_keys):
                continue
            candidate_buckets[key].append(ref)

    candidate_groups: list[_CandidateGroup] = []
    for key, refs in candidate_buckets.items():
        _check_cancelled(check)
        edge_jitter = False
        if key[0] != "single":
            track_refs = all_track_members.get(key, refs)
            track_geometries = [
                geometry_book.geometry(ref)
                for ref in sorted(track_refs, key=_ref_order)
            ]
            track_geometries = [item for item in track_geometries if item is not None]
            edge_jitter = _is_moving_geometry(track_geometries)
            if edge_jitter and (history or not _reviewable_jitter(track_refs[0], track_geometries)):
                continue
        ordered = tuple(sorted(refs, key=_ref_order))
        geometries = [geometry_book.geometry(ref) for ref in ordered]
        geometries = [item for item in geometries if item is not None]
        if not geometries:
            continue
        first = ordered[0]
        candidate_groups.append(_CandidateGroup(
            key=key,
            refs=ordered,
            geom=_median_geometry(geometries),
            is_video=_is_video(first.path, first.record),
            signature=_media_signature(first, row_meta[first.key][0], geometry_book),
            edge_jitter=edge_jitter,
        ))
    candidate_groups.sort(key=lambda item: (
        min(_ref_order(ref) for ref in item.refs),
        repr(item.key),
    ))

    seed_is_video = {
        seed.index: _is_video(seed.refs[0].path, seed.refs[0].record)
        for seed in seed_groups
    }
    signature_transforms = _SignatureTransforms(candidate_groups, profiles, registrations, check)
    results: list[dict] = []
    total_groups = len(candidate_groups)
    track_cache = {}
    report("比对固定背景", 0, total_groups, 0.08)
    for group_position, group in enumerate(candidate_groups, 1):
        _check_cancelled(check)
        key = group.key
        refs = group.refs
        candidate_video = group.is_video
        candidate_geom = group.geom
        if candidate_video and photos_only is not None and photos_only():
            report("比对固定背景", group_position, total_groups, 0.08 + 0.90 * group_position / max(1, total_groups))
            continue
        possible_seeds: list[tuple[_SeedGroup, bool]] = []
        for seed in seed_groups:
            _check_cancelled(check)
            seed_video = seed_is_video[seed.index]
            if _declared_lighting_conflict(seed.refs[0], refs[0]):
                continue
            cross_media = bool(seed_video != candidate_video)
            if not _coarse_position_ok(seed.geom, candidate_geom, cross_media=cross_media):
                continue
            if (seed.edge_jitter or group.edge_jitter) and not recurring_video_pair(
                geometry_book.context, seed.refs[0], refs[0],
                _base._position_metrics(seed.geom, candidate_geom), track_cache, check,
            ):
                continue
            possible_seeds.append((seed, cross_media))
        if not possible_seeds:
            report("比对固定背景", group_position, total_groups, 0.08 + 0.90 * group_position / max(1, total_groups))
            continue

        prefiltered_seeds: list[tuple[_SeedGroup, bool]] = []
        for seed, cross_media in possible_seeds:
            _check_cancelled(check)
            if not cross_media:
                prefiltered_seeds.append((seed, cross_media))
                continue
            if group.signature is None:
                continue
            seed_profile = seed_profiles.get(
                ("seed", seed.index),
                seed.refs,
                is_video=seed_is_video[seed.index],
            )
            if seed_profile is None:
                continue
            matrices = signature_transforms.matrices(seed, seed_profile, group_position - 1)
            if not matrices:
                continue
            supported = False
            for matrix in matrices:
                mapped_geom, mapped_points = _map_geometry(seed.geom, matrix)
                if not _inside_frame(mapped_points):
                    continue
                if _cross_prefilter_ok(_base._position_metrics(mapped_geom, candidate_geom)):
                    supported = True
                    break
            if not supported:
                continue
            prefiltered_seeds.append((seed, cross_media))
        if not prefiltered_seeds:
            report("比对固定背景", group_position, total_groups, 0.08 + 0.90 * group_position / max(1, total_groups))
            continue

        candidate_profile = profiles.get(("candidate", key), refs, is_video=candidate_video)
        if candidate_profile is None:
            report("比对固定背景", group_position, total_groups, 0.08 + 0.90 * group_position / max(1, total_groups))
            continue
        needs_temporal_check = candidate_video
        matched: list[tuple[float, int, Any, float, float, bool]] = []
        for seed, cross_media in prefiltered_seeds:
            _check_cancelled(check)
            seed_profile = seed_profiles.get(("seed", seed.index), seed.refs, is_video=seed_is_video[seed.index])
            if seed_profile is None:
                continue
            if _lighting_mismatch(seed_profile.samples[0], candidate_profile.samples[0]):
                continue
            # Reject visually incompatible pairs before decoding frames again
            # for registration. The same thresholds apply to both media types.
            target_score, background_score = _profile_similarity(seed_profile, candidate_profile)
            if target_score < _TARGET_MIN or background_score < _BACKGROUND_MIN:
                continue
            # A failed appearance test cannot be rescued by a stable video.
            # Decode neighbours and register frames only once for this
            # group, before the first otherwise viable pair can be emitted.
            if needs_temporal_check:
                if not _video_temporal_stable(
                    candidate_profile, images, geometry_book, registrations,
                    check, feature_store=feature_store,
                ):
                    break
                needs_temporal_check = False
            spatial = None
            if cross_media:
                registration = registrations.get(seed_profile.samples[0], candidate_profile.samples[0])
                if registration is None:
                    continue
                mapped_geom, mapped_points = _map_geometry(seed.geom, registration.matrix)
                if not _inside_frame(mapped_points):
                    continue
                spatial = _base._position_metrics(mapped_geom, candidate_geom)
                if not _same_position_ok(spatial):
                    continue
            else:
                spatial = _base._position_metrics(seed.geom, candidate_geom)
                if not _same_position_ok(spatial):
                    continue
                if not registrations.camera_stable(seed_profile.samples[0], candidate_profile.samples[0]):
                    continue
            score = _base._clamp(
                0.30 * spatial.score
                + 0.42 * target_score
                + 0.28 * background_score
            )
            if score < _SCORE_MIN:
                continue
            matched.append((
                score,
                seed.index,
                spatial,
                target_score,
                background_score,
                cross_media,
            ))
        if not matched:
            report("比对固定背景", group_position, total_groups, 0.08 + 0.90 * group_position / max(1, total_groups))
            continue
        matched.sort(key=lambda item: (-item[0], item[1]))
        best = matched[0]
        seed_indices = sorted({item[1] for item in matched})
        score = _base._clamp(best[0] + min(0.04, 0.015 * max(0, len(seed_indices) - 1)), 0.0, 0.99)
        reason_parts = [
            "固定背景重复误检",
            f"命中{len(seed_indices)}组种子",
            f"位置IoU={best[2].iou:.2f}",
            f"目标相似={best[3]:.2f}",
            f"背景相似={best[4]:.2f}",
        ]
        if best[5]:
            reason_parts.append("已按静态特征配准视野")
        if group.edge_jitter or any(s.edge_jitter and s.index == best[1] for s in seed_groups):
            reason_parts.append("同簇大框边界波动，需人工复核")
        if candidate_video:
            reason_parts.append("视频已通过稳定保护")
        member_pairs = [(ref.path, ref.index) for ref in refs]
        representative = candidate_profile.representative
        results.append({
            "path": representative.path,
            "index": representative.index,
            "score": round(float(score), 4),
            "reason": "；".join(reason_parts),
            "members": member_pairs,
            "seed_indices": seed_indices,
        })
        report("比对固定背景", group_position, total_groups, 0.08 + 0.90 * group_position / max(1, total_groups))
    results.sort(key=lambda item: (-item["score"], _norm_path(item["path"]), item["index"]))
    _check_cancelled(check)
    report("完成", total_groups, total_groups, 1.0)
    return results
