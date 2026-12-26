"""Conservative track species suggestions from persisted DINOv3 features."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sqlite3
from typing import Any, Mapping, Sequence

import numpy as np

from system.config import SUPPORTED_VIDEO_EXTENSIONS
from system.dinov3.observation_support import (
    _UNKNOWN_SPECIES,
    _box_bbox,
    _box_observation_ids,
    _same_observation_bbox,
    decode_saved_box_id,
)

from .camera_records import review_json
from .rejection_search import (
    _FEATURE_SPACE_VERSION,
    _box_feature_space,
    _decode_box_vector,
    _is_unidentified_feature_space,
)


_MAX_QUERIES = 100
_MAX_SPECIES = 2
_MAX_REFERENCES = 3
_MIN_SIMILARITY = 0.80
_MIN_LEAD = 0.06
_MIN_NORM = 1e-12
_LOCAL_BOX_PREFIX = "box:"
_DINOV3_PREFIX = "dinov3:"
_REJECTED_REFERENCE_SPECIES = {
    str(value).strip().casefold() for value in _UNKNOWN_SPECIES
} | {"噪声", "拒识/unknown"}
_UNKNOWN_FEATURE_IDENTITIES = {"", "unknown", "unversioned", "none", "null"}


@dataclass(frozen=True)
class _Location:
    observation_id: str
    path: Path
    file_key: str
    camera_key: str
    box_index: int
    bbox: tuple[float, ...]


@dataclass(frozen=True)
class _Feature:
    vector: np.ndarray
    space: tuple[int, str, int]
    file_key: str
    box_index: int
    origin: tuple[str, int | str]
    species: str
    track_group: tuple[str, str, str] | None


@dataclass
class _LoadedFile:
    features: dict[str, _Feature]
    species: dict[str, str]


def _path_key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def _resolve_root(value: Any) -> Path | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        root = Path(text).expanduser().resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return None
    return root if root.is_file() or root.is_dir() else None


def _inside_root(root: Path, path: Path) -> bool:
    root_key = _path_key(root)
    path_key = _path_key(path)
    if root.is_file():
        return path_key == root_key
    try:
        return os.path.commonpath((root_key, path_key)) == root_key
    except ValueError:
        return False


def _finite_bbox(values: Any) -> tuple[float, ...] | None:
    if not isinstance(values, (list, tuple)):
        return None
    if not values:
        return ()
    if len(values) != 4:
        return None
    coordinates: list[float] = []
    for value in values:
        if isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(number):
            return None
        coordinates.append(number)
    return tuple(coordinates)


def _decode_location(
    observation_id: str,
    root: Path,
    resolved_paths: dict[str, Path],
) -> _Location | None:
    try:
        decoded = decode_saved_box_id(
            observation_id,
            resolved_paths=resolved_paths,
        )
    except (KeyError, OSError, RuntimeError, TypeError, ValueError):
        return None
    if decoded is None:
        return None
    path, box_index, raw_bbox = decoded
    try:
        path = path.resolve()
    except (OSError, RuntimeError):
        return None
    if box_index < 0 or not path.is_file() or not _inside_root(root, path):
        return None
    bbox = _finite_bbox(raw_bbox)
    if bbox is None:
        return None
    file_key = _path_key(path)
    return _Location(
        observation_id=observation_id,
        path=path,
        file_key=file_key,
        camera_key=_path_key(path.parent),
        box_index=box_index,
        bbox=bbox,
    )


def _normalize_observation_prefix(identifier: str) -> str:
    if identifier.startswith(_LOCAL_BOX_PREFIX):
        return _DINOV3_PREFIX + identifier[len(_LOCAL_BOX_PREFIX):]
    return identifier


def _primary_candidate(box: Mapping[str, Any]) -> Mapping[str, Any]:
    candidates = box.get("候选项") or box.get("candidates")
    if (
        isinstance(candidates, list)
        and candidates
        and isinstance(candidates[0], Mapping)
    ):
        return candidates[0]
    return {}


def _box_identifier_value(
    box: Mapping[str, Any],
    keys: tuple[str, ...],
) -> str:
    for source in (box, _primary_candidate(box)):
        for key in keys:
            value = source.get(key)
            if value is not None and str(value).strip():
                return str(value).strip()
    return ""


def _box_species(box: Mapping[str, Any]) -> str:
    for key in ("物种", "species"):
        value = box.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _is_named_species(value: str) -> bool:
    text = value.strip()
    if not text:
        return False
    folded = text.casefold()
    if folded in _REJECTED_REFERENCE_SPECIES or "拒识" in text:
        return False
    if text.startswith(("未知物种 #", "新模式候选 #")):
        return False
    return not (text.startswith("簇") and text[1:].isdecimal())


def _labels_match(declared: str, actual: str) -> bool:
    return (
        _is_named_species(declared)
        and _is_named_species(actual)
        and declared.strip().casefold() == actual.strip().casefold()
    )


def _trusted_feature_space(version: int, identity: str) -> bool:
    return (
        version >= _FEATURE_SPACE_VERSION
        and identity.strip().casefold() not in _UNKNOWN_FEATURE_IDENTITIES
        and not _is_unidentified_feature_space(identity)
    )


def _track_group(
    record: Mapping[str, Any],
    box: Mapping[str, Any],
    path: Path,
    file_key: str,
) -> tuple[str, str, str] | None:
    track_id = _box_identifier_value(box, ("track_id", "trackId"))
    if not track_id:
        return None
    is_video = (
        record.get("classification_scope") == "video_track"
        or path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
    )
    if is_video:
        return ("video", file_key, track_id)
    event_id = _box_identifier_value(box, ("event_id", "eventId"))
    return ("photo", event_id, track_id)


def _locate_box_index(
    boxes: Sequence[Any],
    location: _Location,
    positions: Mapping[str, int],
) -> int | None:
    position = positions.get(location.observation_id)
    if position is not None:
        box = boxes[position]
        if not isinstance(box, Mapping):
            return None
        if location.bbox and not _same_observation_bbox(
            location.bbox,
            _box_bbox(box),
        ):
            return None
        return position
    if not (0 <= location.box_index < len(boxes)):
        return None
    box = boxes[location.box_index]
    if not isinstance(box, Mapping):
        return None
    if location.bbox and not _same_observation_bbox(
        location.bbox,
        _box_bbox(box),
    ):
        return None
    identifiers = _box_observation_ids(box)
    if identifiers:
        wanted = _normalize_observation_prefix(location.observation_id)
        normalized = {
            _normalize_observation_prefix(identifier)
            for identifier in identifiers
        }
        if wanted not in normalized and any(
            identifier.startswith((_LOCAL_BOX_PREFIX, _DINOV3_PREFIX))
            for identifier in identifiers
        ):
            return None
    return location.box_index


def _valid_raw_embedding(value: Any) -> bool:
    if value is None:
        return False
    try:
        vector = np.asarray(value, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError, OverflowError):
        return False
    if vector.size == 0 or not np.isfinite(vector).all():
        return False
    return float(np.linalg.norm(vector)) > _MIN_NORM


def _feature_origin(
    record: Mapping[str, Any],
    box_index: int,
    box: Mapping[str, Any],
) -> tuple[str, int | str]:
    raw = box.get("raw_embedding")
    if raw is None:
        raw = box.get("embedding")
    if _valid_raw_embedding(raw):
        return ("box", box_index)
    saved = record.get("fp_features")
    if isinstance(saved, Mapping):
        if saved.get(str(box_index)) is not None:
            return ("box", box_index)
        track_id = str(box.get("track_id") or "").strip()
        if (
            record.get("classification_scope") == "video_track"
            and track_id
            and saved.get(f"track:{track_id}") is not None
        ):
            return ("track", track_id)
    return ("box", box_index)


def _box_positions(
    boxes: Sequence[Any],
    wanted: set[str],
) -> dict[str, int]:
    positions: dict[str, int] = {}
    for index, box in enumerate(boxes):
        if not isinstance(box, Mapping):
            continue
        for identifier in _box_observation_ids(box):
            if identifier in wanted and identifier not in positions:
                positions[identifier] = index
        if len(positions) == len(wanted):
            break
    return positions


def _load_file_features(
    path: Path,
    locations: Sequence[_Location],
) -> _LoadedFile:
    loaded = _LoadedFile(features={}, species={})
    try:
        data = json.loads(review_json(path))
    except (OSError, RuntimeError, sqlite3.Error, TypeError, ValueError):
        return loaded
    if not isinstance(data, Mapping) or data.get("sequence_pending") is True:
        return loaded
    boxes = data.get("检测框")
    if not isinstance(boxes, list) or not boxes:
        return loaded
    positions = _box_positions(
        boxes,
        {location.observation_id for location in locations},
    )
    for location in locations:
        box_index = _locate_box_index(boxes, location, positions)
        if box_index is None:
            continue
        box = boxes[box_index]
        if not isinstance(box, Mapping):
            continue
        actual_species = _box_species(box)
        loaded.species[location.observation_id] = actual_species
        if box.get("sequence_pending") is True:
            continue
        try:
            version, identity = _box_feature_space(
                box,
                source=location.path,
                record=data,
                box_index=box_index,
            )
        except (TypeError, ValueError):
            continue
        if not _trusted_feature_space(version, identity):
            continue
        try:
            vector = _decode_box_vector(box_index, box, data)
        except (TypeError, ValueError, OverflowError):
            vector = None
        if vector is None:
            continue
        loaded.features[location.observation_id] = _Feature(
            vector=vector,
            space=(version, identity, int(vector.size)),
            file_key=location.file_key,
            box_index=box_index,
            origin=_feature_origin(data, box_index, box),
            species=actual_species,
            track_group=_track_group(data, box, location.path, location.file_key),
        )
    return loaded


def _collect_locations(
    root: Path,
    observation_ids: set[str],
) -> dict[str, _Location]:
    resolved_paths: dict[str, Path] = {}
    locations: dict[str, _Location] = {}
    for observation_id in observation_ids:
        location = _decode_location(observation_id, root, resolved_paths)
        if location is not None:
            locations[observation_id] = location
    return locations


def _load_features(
    locations: Mapping[str, _Location],
) -> _LoadedFile:
    grouped: dict[str, tuple[Path, list[_Location]]] = {}
    for location in locations.values():
        key = location.file_key
        existing = grouped.get(key)
        if existing is None:
            grouped[key] = (location.path, [location])
        else:
            existing[1].append(location)
    loaded = _LoadedFile(features={}, species={})
    for path, file_locations in grouped.values():
        file_data = _load_file_features(path, file_locations)
        loaded.features.update(file_data.features)
        loaded.species.update(file_data.species)
    return loaded


def _normalize_queries(
    request: Any,
) -> list[tuple[str, dict[str, list[str]]]]:
    raw_queries = getattr(request, "queries", None)
    if (
        isinstance(raw_queries, (str, bytes))
        or not isinstance(raw_queries, Sequence)
        or not 1 <= len(raw_queries) <= _MAX_QUERIES
    ):
        return []
    normalized: list[tuple[str, dict[str, list[str]]]] = []
    for query in raw_queries:
        observation_id = str(
            getattr(query, "observation_id", "") or ""
        ).strip()
        raw_references = getattr(query, "references", None)
        if not observation_id or not isinstance(raw_references, Mapping):
            continue
        references: dict[str, list[str]] = {}
        valid = True
        for raw_species, raw_ids in raw_references.items():
            species = str(raw_species or "").strip()
            if (
                not species
                or species in references
                or isinstance(raw_ids, (str, bytes))
                or not isinstance(raw_ids, Sequence)
                or not 1 <= len(raw_ids) <= _MAX_REFERENCES
            ):
                valid = False
                break
            identifiers = [str(identifier or "").strip() for identifier in raw_ids]
            if any(not identifier for identifier in identifiers):
                valid = False
                break
            references[species] = identifiers
        if not valid or not 1 <= len(references) <= _MAX_SPECIES:
            continue
        normalized.append((observation_id, references))
    return normalized


def _same_feature_source(target: _Feature, reference: _Feature) -> bool:
    if target.file_key == reference.file_key and (
        target.box_index == reference.box_index
        or target.origin == reference.origin
    ):
        return True
    target_group = target.track_group
    reference_group = reference.track_group
    if target_group is None or reference_group is None:
        return False
    if (
        target_group[0] != reference_group[0]
        or target_group[2] != reference_group[2]
    ):
        return False
    if target_group[0] == "video":
        return target_group[1] == reference_group[1]
    return not (
        target_group[1]
        and reference_group[1]
        and target_group[1] != reference_group[1]
    )


def _species_vectors(
    target: _Feature,
    target_location: _Location,
    species: str,
    reference_ids: Sequence[str],
    locations: Mapping[str, _Location],
    loaded: _LoadedFile,
) -> list[np.ndarray] | None:
    vectors: list[np.ndarray] = []
    seen_origins: set[tuple[str, int, tuple[str, int | str]]] = set()
    for reference_id in reference_ids:
        reference_location = locations.get(reference_id)
        if (
            reference_location is None
            or reference_location.camera_key != target_location.camera_key
        ):
            continue
        if (
            reference_id in loaded.species
            and not _labels_match(species, loaded.species[reference_id])
        ):
            return None
        reference = loaded.features.get(reference_id)
        if (
            reference is None
            or reference.space != target.space
            or _same_feature_source(target, reference)
        ):
            continue
        origin = (
            (
                reference.file_key,
                0,
                reference.origin,
            )
            if reference.origin[0] == "track"
            else (
                reference.file_key,
                reference.box_index,
                reference.origin,
            )
        )
        if origin in seen_origins:
            continue
        seen_origins.add(origin)
        vectors.append(reference.vector)
    return vectors


def _query_suggestion(
    target_id: str,
    references: Mapping[str, Sequence[str]],
    locations: Mapping[str, _Location],
    loaded: _LoadedFile,
) -> dict[str, Any] | None:
    target_location = locations.get(target_id)
    target = loaded.features.get(target_id)
    if target_location is None or target is None:
        return None
    scores: list[tuple[float, str]] = []
    for species, reference_ids in references.items():
        vectors = _species_vectors(
            target,
            target_location,
            species,
            reference_ids,
            locations,
            loaded,
        )
        if vectors is None or not vectors:
            return None
        similarities: list[float] = []
        for vector in vectors:
            similarity = float(np.clip(np.dot(target.vector, vector), -1.0, 1.0))
            if not math.isfinite(similarity):
                return None
            similarities.append(similarity)
        scores.append((sum(similarities) / len(similarities), species))
    if not scores:
        return None
    scores.sort(key=lambda item: (-item[0], item[1]))
    best_similarity, best_species = scores[0]
    if best_similarity < _MIN_SIMILARITY:
        return None
    if len(scores) > 1 and best_similarity - scores[1][0] < _MIN_LEAD:
        return None
    return {"species": best_species, "similarity": best_similarity}


def suggest_tracks(request: Any) -> dict[str, Any]:
    """Return conservative species suggestions for requested track observations."""
    root = _resolve_root(getattr(request, "input_path", None))
    queries = _normalize_queries(request)
    if root is None or not queries:
        return {"suggestions": {}}
    needed_ids = {
        observation_id
        for target_id, references in queries
        for observation_id in (
            target_id,
            *(ref for ids in references.values() for ref in ids),
        )
    }
    locations = _collect_locations(root, needed_ids)
    loaded = _load_features(locations)
    results: dict[str, list[dict[str, Any] | None]] = {}
    for target_id, references in queries:
        results.setdefault(target_id, []).append(
            _query_suggestion(target_id, references, locations, loaded)
        )
    suggestions: dict[str, dict[str, Any]] = {}
    for target_id, outcomes in results.items():
        if any(outcome is None for outcome in outcomes):
            continue
        species = {outcome["species"] for outcome in outcomes if outcome is not None}
        if len(species) != 1:
            continue
        suggestions[target_id] = {
            "species": next(iter(species)),
            "similarity": min(
                float(outcome["similarity"])
                for outcome in outcomes
                if outcome is not None
            ),
        }
    return {"suggestions": suggestions}
