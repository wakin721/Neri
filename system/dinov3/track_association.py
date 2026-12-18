"""Burst-first target association for still-photo events.

The public entry point is :func:`associate_photo_tracks`, which mutates a
single camera event by assigning ``event_id``, ``track_id`` and ``sequence_id``
to every record.  Pixel ``bbox`` values are normalized with ``width`` and
``height`` when available; ``normalized_box`` values in either 0..1 or 0..1000
scale are accepted as a fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Any, Mapping, Sequence

import numpy as np


AUTO_BURST_GAP_SECONDS = 5.0
MAX_CROSS_BURST_SECONDS = 30.0
EDGE_MARGIN = 0.025
EDGE_MIN_CONTAINMENT = 0.80
EDGE_MIN_AREA_RATIO = 0.90
MIN_WITHIN_BURST_SCORE = 0.52
MIN_CROSS_BURST_SCORE = 0.58
MIN_APPEARANCE_SIMILARITY = 0.35
MIN_EDGE_APPEARANCE_SIMILARITY = 0.20
MIN_APPEARANCE_ONLY_SIMILARITY = 0.55
MIN_SIZE_RATIO = 0.20
MAX_CENTER_DISTANCE = 0.45


@dataclass(frozen=True)
class TrackAssociationConfig:
    """Thresholds for burst partitioning and photo trajectory matching."""

    burst_gap_seconds: float = AUTO_BURST_GAP_SECONDS
    max_cross_burst_seconds: float = MAX_CROSS_BURST_SECONDS
    edge_margin: float = EDGE_MARGIN
    edge_min_containment: float = EDGE_MIN_CONTAINMENT
    edge_min_area_ratio: float = EDGE_MIN_AREA_RATIO
    min_within_burst_score: float = MIN_WITHIN_BURST_SCORE
    min_cross_burst_score: float = MIN_CROSS_BURST_SCORE
    min_appearance_similarity: float = MIN_APPEARANCE_SIMILARITY
    min_edge_appearance_similarity: float = MIN_EDGE_APPEARANCE_SIMILARITY
    min_appearance_only_similarity: float = MIN_APPEARANCE_ONLY_SIMILARITY
    min_size_ratio: float = MIN_SIZE_RATIO
    max_center_distance: float = MAX_CENTER_DISTANCE

    def __post_init__(self) -> None:
        positive = (
            "burst_gap_seconds",
            "max_cross_burst_seconds",
        )
        for name in positive:
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        unit_interval = (
            "edge_margin",
            "edge_min_containment",
            "edge_min_area_ratio",
            "min_within_burst_score",
            "min_cross_burst_score",
            "min_size_ratio",
        )
        for name in unit_interval:
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be within 0..1")
        for name in (
            "min_appearance_similarity",
            "min_edge_appearance_similarity",
            "min_appearance_only_similarity",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not -1.0 <= value <= 1.0:
                raise ValueError(f"{name} must be within -1..1")
        if (
            isinstance(self.max_center_distance, bool)
            or not math.isfinite(self.max_center_distance)
            or self.max_center_distance <= 0
        ):
            raise ValueError("max_center_distance must be positive and finite")


@dataclass(frozen=True)
class _Observation:
    rows: tuple[int, ...]
    frame_key: str
    time: float | None
    box: tuple[float, float, float, float] | None
    center: tuple[float, float] | None
    embedding: np.ndarray | None
    category: str | None
    box_index: int | None


@dataclass
class _Track:
    observations: list[_Observation]

    def add(self, observation: _Observation) -> None:
        self.observations.append(observation)


@dataclass
class _GlobalTrack:
    observations: list[_Observation]
    last_local_velocity: tuple[float, float] | None
    multi_target_context: bool


@dataclass(frozen=True)
class _BoxMatch:
    iou: float
    center_distance: float
    size_ratio: float
    spatial_score: float
    edge_growth: bool


def _first(record: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = record.get(key)
        if value is not None and (not isinstance(value, str) or value.strip()):
            return value
    return None


def _parse_timestamp(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "nan"}:
        return None
    for candidate in (text, text.replace("Z", "+00:00")):
        try:
            dt = datetime.fromisoformat(candidate)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
    return None


def _positive_dimension(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _four_numbers(values: Any) -> tuple[float, float, float, float] | None:
    if values is None:
        return None
    try:
        if len(values) < 4:
            return None
        result = tuple(float(values[index]) for index in range(4))
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in result):
        return None
    return result  # type: ignore[return-value]


def _normalized_box(record: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    width = _positive_dimension(record.get("width"))
    height = _positive_dimension(record.get("height"))
    pixel_box = _four_numbers(record.get("bbox"))
    if pixel_box is not None and width is not None and height is not None:
        x1, y1, x2, y2 = pixel_box
        box = (x1 / width, y1 / height, x2 / width, y2 / height)
    else:
        raw_box = _four_numbers(
            _first(record, ("normalized_box", "normalized_bbox"))
        )
        if raw_box is None:
            return None
        largest = max(abs(value) for value in raw_box)
        if largest <= 1.5:
            box = raw_box
        elif largest <= 1001.0:
            box = tuple(value / 1000.0 for value in raw_box)
        elif width is not None and height is not None:
            x1, y1, x2, y2 = raw_box
            box = (x1 / width, y1 / height, x2 / width, y2 / height)
        else:
            return None
    x1, y1, x2, y2 = box
    x1, x2 = sorted((min(1.0, max(0.0, x1)), min(1.0, max(0.0, x2))))
    y1, y2 = sorted((min(1.0, max(0.0, y1)), min(1.0, max(0.0, y2))))
    if x2 - x1 <= 1e-9 or y2 - y1 <= 1e-9:
        return None
    return (x1, y1, x2, y2)


def _unit_embedding(record: Mapping[str, Any]) -> np.ndarray | None:
    value = _first(record, ("raw_embedding", "embedding", "feature"))
    if value is None:
        return None
    try:
        array = np.asarray(value, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return None
    if array.size == 0 or not np.isfinite(array).all():
        return None
    norm = float(np.linalg.norm(array))
    if norm <= 1e-12:
        return None
    return array / norm


def _representative_embedding(
    observations: Sequence[_Observation],
    *,
    tail: bool,
    limit: int = 3,
) -> np.ndarray | None:
    selected = observations[-limit:] if tail else observations[:limit]
    if len(selected) == 1:
        return selected[0].embedding
    weighted: list[tuple[float, np.ndarray]] = []
    for position, observation in enumerate(selected):
        if observation.embedding is None:
            continue
        distance = len(selected) - 1 - position if tail else position
        weighted.append((0.5 ** distance, observation.embedding))
    if not weighted:
        return None
    mean = np.sum(
        np.stack([weight * embedding for weight, embedding in weighted], axis=0),
        axis=0,
    )
    norm = float(np.linalg.norm(mean))
    if norm <= 1e-12:
        return None
    return (mean / norm).astype(np.float32)


def _category(record: Mapping[str, Any]) -> str | None:
    value = record.get("detector_category")
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return str(value)


def _box_index(record: Mapping[str, Any]) -> int | None:
    value = _first(record, ("box_index", "crop_index"))
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _frame_and_slot_keys(record: Mapping[str, Any], fallback_idx: int) -> tuple[str, str]:
    frame = _first(record, ("path", "image_id", "source_sha256"))
    box_index = _first(record, ("box_index", "crop_index"))
    content = _first(record, ("content_id",))
    if frame is not None and str(frame):
        frame_key = str(frame)
    elif content is not None and ":" in str(content):
        prefix, suffix = str(content).rsplit(":", 1)
        frame_key = prefix if suffix.isdigit() else str(content)
    elif content is not None and str(content):
        frame_key = str(content)
    else:
        frame_key = f"frame_{fallback_idx}"

    if box_index is not None and str(box_index):
        slot_key = f"box:{int(box_index)}"
    elif content is not None and str(content):
        slot_key = f"content:{content}"
    else:
        slot_key = f"row:{fallback_idx}"
    return frame_key, slot_key


def _burst_id(record: Mapping[str, Any]) -> str | None:
    value = _first(record, ("burst_id", "burst_group_id"))
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _build_frames(cluster: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    frames_by_key: dict[str, dict[str, Any]] = {}
    for row_index, record in enumerate(cluster):
        frame_key, slot_key = _frame_and_slot_keys(record, row_index)
        frame = frames_by_key.get(frame_key)
        if frame is None:
            frame = {
                "key": frame_key,
                "time": None,
                "burst_id": None,
                "slots": {},
            }
            frames_by_key[frame_key] = frame
        timestamp = _parse_timestamp(
            _first(record, ("datetime", "date_taken", "captured_at", "timestamp"))
        )
        if frame["time"] is None and timestamp is not None:
            frame["time"] = timestamp
        explicit_burst = _burst_id(record)
        if frame["burst_id"] is None and explicit_burst is not None:
            frame["burst_id"] = explicit_burst
        slot = frame["slots"].get(slot_key)
        if slot is None:
            slot = {"rows": [], "box": None, "embedding": None, "category": None, "box_index": None}
            frame["slots"][slot_key] = slot
        slot["rows"].append(row_index)
        if slot["box"] is None:
            slot["box"] = _normalized_box(record)
        if slot["embedding"] is None:
            slot["embedding"] = _unit_embedding(record)
        if slot["category"] is None:
            slot["category"] = _category(record)
        if slot["box_index"] is None:
            slot["box_index"] = _box_index(record)

    frames: list[dict[str, Any]] = []
    for frame in frames_by_key.values():
        slots = []
        for slot in frame["slots"].values():
            box = slot["box"]
            center = None if box is None else ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)
            slots.append(
                _Observation(
                    rows=tuple(slot["rows"]),
                    frame_key=frame["key"],
                    time=frame["time"],
                    box=box,
                    center=center,
                    embedding=slot["embedding"],
                    category=slot["category"],
                    box_index=slot["box_index"],
                )
            )
        slots.sort(
            key=lambda obs: (
                obs.box_index is None,
                obs.box_index if obs.box_index is not None else 0,
                obs.rows[0],
            )
        )
        frames.append(
            {
                "key": frame["key"],
                "time": frame["time"],
                "burst_id": frame["burst_id"],
                "slots": slots,
            }
        )
    frames.sort(
        key=lambda frame: (
            frame["time"] is None,
            frame["time"] if frame["time"] is not None else 0.0,
            frame["key"],
        )
    )
    return frames


def _partition_bursts(
    frames: Sequence[Mapping[str, Any]],
    gap_seconds: float,
) -> list[list[Mapping[str, Any]]]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    auto_index = 0
    current_auto_key: str | None = None
    previous_time: float | None = None

    for frame in frames:
        timestamp = frame["time"]
        explicit = frame["burst_id"]
        if timestamp is None:
            key = ("missing", str(frame["key"]))
        elif explicit is not None:
            key = ("explicit", explicit)
            current_auto_key = None
        else:
            if (
                current_auto_key is None
                or previous_time is None
                or timestamp - previous_time > gap_seconds
            ):
                current_auto_key = f"auto:{auto_index}"
                auto_index += 1
            key = ("auto", current_auto_key)
        grouped.setdefault(key, []).append(frame)
        previous_time = timestamp

    bursts = list(grouped.values())
    for burst in bursts:
        burst.sort(
            key=lambda frame: (
                frame["time"] is None,
                frame["time"] if frame["time"] is not None else 0.0,
                frame["key"],
            )
        )
    bursts.sort(
        key=lambda burst: (
            burst[0]["time"] is None,
            burst[0]["time"] if burst[0]["time"] is not None else 0.0,
            burst[0]["key"],
        )
    )
    return bursts


def _touched_edges(box: tuple[float, float, float, float], margin: float) -> set[str]:
    x1, y1, x2, y2 = box
    edges: set[str] = set()
    if x1 <= margin:
        edges.add("left")
    if x2 >= 1.0 - margin:
        edges.add("right")
    if y1 <= margin:
        edges.add("top")
    if y2 >= 1.0 - margin:
        edges.add("bottom")
    return edges


def _box_match(
    previous: tuple[float, float, float, float] | None,
    current: tuple[float, float, float, float] | None,
    config: TrackAssociationConfig,
) -> _BoxMatch | None:
    if previous is None or current is None:
        return None
    x1_a, y1_a, x2_a, y2_a = previous
    x1_b, y1_b, x2_b, y2_b = current
    width_a, height_a = x2_a - x1_a, y2_a - y1_a
    width_b, height_b = x2_b - x1_b, y2_b - y1_b
    area_a, area_b = width_a * height_a, width_b * height_b
    if area_a <= 1e-9 or area_b <= 1e-9:
        return None

    intersection_width = max(0.0, min(x2_a, x2_b) - max(x1_a, x1_b))
    intersection_height = max(0.0, min(y2_a, y2_b) - max(y1_a, y1_b))
    intersection = intersection_width * intersection_height
    union = area_a + area_b - intersection
    iou = intersection / union if union > 1e-9 else 0.0

    center_a = ((x1_a + x2_a) * 0.5, (y1_a + y2_a) * 0.5)
    center_b = ((x1_b + x2_b) * 0.5, (y1_b + y2_b) * 0.5)
    center_distance = math.hypot(center_a[0] - center_b[0], center_a[1] - center_b[1]) / math.sqrt(2.0)
    size_ratio = min(area_a, area_b) / max(area_a, area_b)

    center_similarity = math.exp(-4.0 * center_distance)
    spatial_score = 0.50 * iou + 0.30 * center_similarity + 0.20 * size_ratio

    containment = intersection / area_a
    area_ratio = area_b / area_a
    shared_edges = _touched_edges(previous, config.edge_margin) & _touched_edges(
        current, config.edge_margin
    )
    edge_growth = (
        bool(shared_edges)
        and containment >= config.edge_min_containment
        and area_ratio >= config.edge_min_area_ratio
    )
    if edge_growth:
        growth_component = min(1.5, area_ratio) / 1.5
        edge_score = 0.70 + 0.20 * min(1.0, containment) + 0.10 * growth_component
        spatial_score = max(spatial_score, min(1.0, edge_score))

    return _BoxMatch(
        iou=iou,
        center_distance=center_distance,
        size_ratio=size_ratio,
        spatial_score=spatial_score,
        edge_growth=edge_growth,
    )


def _unit_vector(vector: tuple[float, float] | None) -> tuple[float, float] | None:
    if vector is None:
        return None
    norm = math.hypot(vector[0], vector[1])
    if norm <= 1e-9:
        return None
    return (vector[0] / norm, vector[1] / norm)


def _dot(a: tuple[float, float] | None, b: tuple[float, float] | None) -> float | None:
    if a is None or b is None:
        return None
    return max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1]))


def _motion_vector(
    observations: Sequence[_Observation],
    *,
    tail: bool,
    limit: int = 3,
) -> tuple[float, float] | None:
    selected = observations[-limit:] if tail else observations[:limit]
    points = [
        (obs.time, obs.center[0], obs.center[1])
        for obs in selected
        if obs.time is not None and obs.center is not None
    ]
    if len(points) < 2:
        return None
    t0, x0, y0 = points[0]
    t1, x1, y1 = points[-1]
    elapsed = t1 - t0
    if elapsed <= 1e-6:
        return None
    if math.hypot(x1 - x0, y1 - y0) < 0.008:
        return None
    return ((x1 - x0) / elapsed, (y1 - y0) / elapsed)


def _within_burst_direction(
    track: _Track,
    current: _Observation,
) -> float | None:
    previous = track.observations[-1]
    if previous.center is None or current.center is None:
        return None
    delta = (current.center[0] - previous.center[0], current.center[1] - previous.center[1])
    if math.hypot(delta[0], delta[1]) < 0.004:
        return None
    alignment = _dot(_unit_vector(_motion_vector(track.observations, tail=True)), _unit_vector(delta))
    return None if alignment is None else 0.5 * (1.0 + alignment)


def _cross_burst_direction(
    previous_velocity: tuple[float, float] | None,
    next_velocity: tuple[float, float] | None,
    previous_center: tuple[float, float] | None,
    current_center: tuple[float, float] | None,
) -> float | None:
    if previous_center is None or current_center is None:
        return None
    bridge = (current_center[0] - previous_center[0], current_center[1] - previous_center[1])
    bridge_unit = _unit_vector(bridge) if math.hypot(bridge[0], bridge[1]) >= 0.008 else None
    previous_unit = _unit_vector(previous_velocity)
    next_unit = _unit_vector(next_velocity)
    alignments: list[tuple[float, float]] = []
    if previous_unit is not None and bridge_unit is not None:
        alignments.append((0.50, float(previous_unit[0] * bridge_unit[0] + previous_unit[1] * bridge_unit[1])))
    if previous_unit is not None and next_unit is not None:
        alignments.append((0.25, float(previous_unit[0] * next_unit[0] + previous_unit[1] * next_unit[1])))
    if next_unit is not None and bridge_unit is not None:
        alignments.append((0.25, float(next_unit[0] * bridge_unit[0] + next_unit[1] * bridge_unit[1])))
    if not alignments:
        return None
    total_weight = sum(weight for weight, _ in alignments)
    alignment = sum(weight * value for weight, value in alignments) / total_weight
    alignment = max(-1.0, min(1.0, alignment))
    return 0.5 * (1.0 + alignment)


def _compatible_categories(previous: str | None, current: str | None) -> bool:
    return previous is None or current is None or previous == current


def _appearance_similarity(
    previous: np.ndarray | None,
    current: np.ndarray | None,
) -> float | None:
    if previous is None or current is None or previous.shape != current.shape:
        return None
    return max(-1.0, min(1.0, float(np.dot(previous, current))))


def _score_pair(
    *,
    previous_box: tuple[float, float, float, float] | None,
    current_box: tuple[float, float, float, float] | None,
    previous_embedding: np.ndarray | None,
    current_embedding: np.ndarray | None,
    previous_category: str | None,
    current_category: str | None,
    direction_similarity: float | None,
    within_burst: bool,
    multi_target: bool,
    previous_box_index: int | None,
    current_box_index: int | None,
    config: TrackAssociationConfig,
) -> float | None:
    if not _compatible_categories(previous_category, current_category):
        return None

    spatial = _box_match(previous_box, current_box, config)
    appearance = _appearance_similarity(previous_embedding, current_embedding)

    if spatial is None and appearance is None:
        if not within_burst:
            return None
        if (
            previous_box_index is not None
            and current_box_index is not None
            and previous_box_index == current_box_index
        ):
            return 0.56
        return 0.60 if not multi_target else None

    if appearance is not None and spatial is not None:
        min_appearance = config.min_appearance_similarity
        if spatial.edge_growth:
            min_appearance = min(min_appearance, config.min_edge_appearance_similarity)
        if appearance < min_appearance:
            return None
        if not spatial.edge_growth:
            if multi_target and (
                spatial.center_distance > config.max_center_distance
                or spatial.size_ratio < config.min_size_ratio
            ):
                strong_motion = (
                    appearance >= 0.80
                    and direction_similarity is not None
                    and direction_similarity >= 0.70
                )
                if not strong_motion:
                    return None
            if spatial.spatial_score < 0.25 and appearance < 0.72:
                if direction_similarity is None or direction_similarity < 0.65:
                    return None
            if (
                not within_burst
                and spatial.center_distance > 0.65
                and appearance < 0.78
            ):
                return None
        if within_burst:
            # A running animal can traverse its own width in one frame.
            # With a single target, similar size and a nearby centre, a
            # lack of overlap alone is weak evidence for splitting it.
            if (not multi_target and appearance >= 0.50 and spatial.size_ratio >= 0.70
                    and spatial.center_distance <= 0.16 and direction_similarity is None):
                motion = 0.55 * spatial.size_ratio + 0.45 * math.exp(-4 * spatial.center_distance)
                return 0.55 * appearance + 0.45 * max(motion, spatial.spatial_score)
            if direction_similarity is None:
                return 0.55 * appearance + 0.45 * spatial.spatial_score
            return (
                0.45 * appearance
                + 0.35 * spatial.spatial_score
                + 0.20 * direction_similarity
            )
        if direction_similarity is None:
            return 0.55 * appearance + 0.45 * spatial.spatial_score
        return (
            0.45 * appearance
            + 0.30 * spatial.spatial_score
            + 0.25 * direction_similarity
        )

    if appearance is not None:
        minimum = config.min_appearance_only_similarity
        if within_burst and not multi_target:
            minimum = min(minimum, 0.40)
        return appearance if appearance >= minimum else None

    assert spatial is not None
    if not spatial.edge_growth and multi_target and (
        spatial.center_distance > config.max_center_distance
        or spatial.size_ratio < config.min_size_ratio
    ):
        return None
    if not within_burst and spatial.spatial_score < 0.32:
        if direction_similarity is None or direction_similarity < 0.75:
            return None
    if direction_similarity is None:
        return spatial.spatial_score
    return 0.65 * spatial.spatial_score + 0.35 * direction_similarity


def _score_track_to_observation(
    track: _Track,
    observation: _Observation,
    *,
    multi_target: bool,
    config: TrackAssociationConfig,
) -> float | None:
    previous = track.observations[-1]
    direction = _within_burst_direction(track, observation)
    return _score_pair(
        previous_box=previous.box,
        current_box=observation.box,
        previous_embedding=_representative_embedding(track.observations, tail=True),
        current_embedding=observation.embedding,
        previous_category=previous.category,
        current_category=observation.category,
        direction_similarity=direction,
        within_burst=True,
        multi_target=multi_target,
        previous_box_index=previous.box_index,
        current_box_index=observation.box_index,
        config=config,
    )


def _maximum_weight_assignment(
    scores: Sequence[Sequence[float]],
    threshold: float,
) -> list[tuple[int, int]]:
    if not scores or not scores[0]:
        return []
    rows = len(scores)
    columns = len(scores[0])
    if rows == 1 or columns == 1:
        score, i, j = max(
            ((value, i, j) for i, row in enumerate(scores) for j, value in enumerate(row)),
            key=lambda entry: entry[0],
        )
        return [(i, j)] if score >= threshold else []
    size = max(rows, columns)
    u = [0.0] * (size + 1)
    v = [0.0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)
    infinity = float("inf")

    for row in range(1, size + 1):
        p[0] = row
        column0 = 0
        minv = [infinity] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[column0] = True
            row0 = p[column0]
            delta = infinity
            column1 = 0
            for column in range(1, size + 1):
                if used[column]:
                    continue
                weight = (
                    scores[row0 - 1][column - 1]
                    if row0 <= rows and column <= columns
                    else 0.0
                )
                # A sub-threshold edge must not displace a valid match.
                if weight < threshold:
                    weight = 0.0
                current = -weight - u[row0] - v[column]
                if current < minv[column]:
                    minv[column] = current
                    way[column] = column0
                if minv[column] < delta:
                    delta = minv[column]
                    column1 = column
            for column in range(size + 1):
                if used[column]:
                    u[p[column]] += delta
                    v[column] -= delta
                else:
                    minv[column] -= delta
            column0 = column1
            if p[column0] == 0:
                break
        while True:
            column1 = way[column0]
            p[column0] = p[column1]
            column0 = column1
            if column0 == 0:
                break

    matches: list[tuple[int, int]] = []
    for column in range(1, size + 1):
        row = p[column]
        if 1 <= row <= rows and 1 <= column <= columns:
            if scores[row - 1][column - 1] >= threshold:
                matches.append((row - 1, column - 1))
    matches.sort()
    return matches


def _build_burst_tracks(
    burst: Sequence[Mapping[str, Any]],
    config: TrackAssociationConfig,
) -> tuple[list[_Track], bool]:
    multi_target = any(len(frame["slots"]) > 1 for frame in burst)
    tracks: list[_Track] = []
    for frame in burst:
        slots: list[_Observation] = frame["slots"]
        if not tracks:
            tracks.extend(_Track([slot]) for slot in slots)
            continue
        # A long chain of closely spaced triggers is not a license to
        # resurrect a target last seen many frames ago.
        active = [
            track for track in tracks
            if frame["burst_id"] is not None or frame["time"] is None or track.observations[-1].time is None
            or frame["time"] - track.observations[-1].time <= config.burst_gap_seconds
        ]
        scores: list[list[float]] = []
        for track in active:
            row_scores: list[float] = []
            for slot in slots:
                score = _score_track_to_observation(
                    track,
                    slot,
                    multi_target=multi_target,
                    config=config,
                )
                row_scores.append(score if score is not None else 0.0)
            scores.append(row_scores)
        matches = _maximum_weight_assignment(scores, config.min_within_burst_score)
        used_slots: set[int] = set()
        for track_index, slot_index in matches:
            active[track_index].add(slots[slot_index])
            used_slots.add(slot_index)
        for slot_index, slot in enumerate(slots):
            if slot_index not in used_slots:
                tracks.append(_Track([slot]))
    return tracks, multi_target or len(tracks) > 1


def _score_global_to_local(
    global_track: _GlobalTrack,
    local_track: _Track,
    *,
    multi_target: bool,
    config: TrackAssociationConfig,
) -> float | None:
    previous = global_track.observations[-1]
    current = local_track.observations[0]
    previous_time = _last_time(global_track.observations)
    current_time = _first_time(local_track.observations)
    if previous_time is None or current_time is None:
        return None
    gap = current_time - previous_time
    if gap < 0.0 or gap > config.max_cross_burst_seconds + 1e-6:
        return None
    direction = _cross_burst_direction(
        global_track.last_local_velocity,
        _motion_vector(local_track.observations, tail=False),
        previous.center,
        current.center,
    )
    return _score_pair(
        previous_box=previous.box,
        current_box=current.box,
        previous_embedding=_representative_embedding(global_track.observations, tail=True),
        current_embedding=_representative_embedding(local_track.observations, tail=False),
        previous_category=previous.category,
        current_category=current.category,
        direction_similarity=direction,
        within_burst=False,
        multi_target=multi_target or global_track.multi_target_context,
        previous_box_index=previous.box_index,
        current_box_index=current.box_index,
        config=config,
    )


def _first_time(observations: Sequence[_Observation]) -> float | None:
    for observation in observations:
        if observation.time is not None:
            return observation.time
    return None


def _last_time(observations: Sequence[_Observation]) -> float | None:
    for observation in reversed(observations):
        if observation.time is not None:
            return observation.time
    return None


def associate_photo_tracks(
    cluster: Sequence[Mapping[str, Any]],
    event_key: str,
    *,
    config: TrackAssociationConfig | None = None,
) -> None:
    """Assign event/track/sequence IDs to a single camera event in place.

    Records may provide pixel ``bbox`` plus ``width``/``height`` (preferred), or
    ``normalized_box`` in 0..1 or 0..1000 units.  Optional ``burst_id`` values
    override automatic burst partitioning.
    """
    if not cluster:
        return
    active_config = config or TrackAssociationConfig()
    frames = _build_frames(cluster)
    if not frames:
        return
    bursts = _partition_bursts(frames, active_config.burst_gap_seconds)

    global_tracks: list[_GlobalTrack] = []
    for burst in bursts:
        local_tracks, multi_target = _build_burst_tracks(burst, active_config)
        if not local_tracks:
            continue
        burst_times = [
            observation.time
            for local_track in local_tracks
            for observation in local_track.observations
            if observation.time is not None
        ]
        first_time = min(burst_times) if burst_times else None
        if global_tracks and first_time is not None:
            eligible_indices: list[int] = []
            for index, global_track in enumerate(global_tracks):
                previous_time = _last_time(global_track.observations)
                if previous_time is None:
                    continue
                gap = first_time - previous_time
                if 0.0 <= gap <= active_config.max_cross_burst_seconds + 1e-6:
                    eligible_indices.append(index)
            scores: list[list[float]] = []
            for global_index in eligible_indices:
                row_scores: list[float] = []
                for local_track in local_tracks:
                    score = _score_global_to_local(
                        global_tracks[global_index],
                        local_track,
                        multi_target=multi_target,
                        config=active_config,
                    )
                    row_scores.append(score if score is not None else 0.0)
                scores.append(row_scores)
            matches = _maximum_weight_assignment(scores, active_config.min_cross_burst_score)
        else:
            matches = []

        matched_locals: set[int] = set()
        for eligible_pos, local_index in matches:
            global_track = global_tracks[eligible_indices[eligible_pos]]
            local_track = local_tracks[local_index]
            global_track.observations.extend(local_track.observations)
            global_track.last_local_velocity = _motion_vector(
                local_track.observations, tail=True
            )
            global_track.multi_target_context = (
                global_track.multi_target_context or multi_target
            )
            matched_locals.add(local_index)

        for local_index, local_track in enumerate(local_tracks):
            if local_index in matched_locals:
                continue
            global_tracks.append(
                _GlobalTrack(
                    observations=list(local_track.observations),
                    last_local_velocity=_motion_vector(local_track.observations, tail=True),
                    multi_target_context=multi_target,
                )
            )

    global_tracks.sort(
        key=lambda track: (
            track.observations[0].time is None,
            track.observations[0].time if track.observations[0].time is not None else 0.0,
            track.observations[0].frame_key,
            track.observations[0].rows[0],
        )
    )
    multi_track = len(global_tracks) > 1
    for track_index, global_track in enumerate(global_tracks):
        track_key = f"{event_key}:track_{track_index:02d}" if multi_track else event_key
        for observation in global_track.observations:
            for row_index in observation.rows:
                cluster[row_index]["event_id"] = event_key
                cluster[row_index]["track_id"] = track_key
                cluster[row_index]["sequence_id"] = track_key


def should_use_photo_track_association(records: Sequence[Mapping[str, Any]]) -> bool:
    """Return whether a cluster should use the still-photo tracker.

    Video relative sequences (``frame_seconds``) always keep the existing video
    association path.  Still-photo jobs opt in by supplying image dimensions.
    """
    if not records:
        return False
    if any(record.get("frame_seconds") is not None for record in records):
        return False
    return any(
        _positive_dimension(record.get("width")) is not None
        and _positive_dimension(record.get("height")) is not None
        for record in records
    )
