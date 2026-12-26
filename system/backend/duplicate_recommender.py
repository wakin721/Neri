"""DINOv3 + single LightGBM duplicate-box recommender.

The review flow already computes DINOv3 appearance similarity. This module
adds a small, persistent pairwise model on top of those scores and the box
geometry. Human keep-large/keep-small decisions are stored as labels and can
be used to refit one LightGBM classifier locally.

LightGBM is optional at runtime so an installation can still review data
before the dependency or the first trained model is available. In that case
the deterministic larger-box fallback is used and clearly reported to the UI.
"""
from __future__ import annotations

from contextlib import closing
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

_LGB_UNSET = object()
lgb: Any = _LGB_UNSET


def _lightgbm():
    global lgb
    if lgb is _LGB_UNSET:
        try:
            import lightgbm as _lgb
        except Exception:  # pragma: no cover - exercised on installations without it
            lgb = None
        else:
            lgb = _lgb
    return lgb

MODEL_KEY = "duplicate_i_dinov3_lightgbm"
MODEL_VERSION = 1
MIN_TRAINING_ROWS = 12


def _area(bbox: Sequence[float]) -> float:
    if len(bbox) < 4:
        return 0.0
    width = float(bbox[2]) - float(bbox[0])
    height = float(bbox[3]) - float(bbox[1])
    if not math.isfinite(width) or not math.isfinite(height) or width <= 0 or height <= 0:
        return 0.0
    return width * height


def _same_area(left_area: float, right_area: float) -> bool:
    return math.isclose(left_area, right_area, rel_tol=1e-12, abs_tol=0.0)


def _iou(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) < 4 or len(right) < 4:
        return 0.0
    x1 = max(float(left[0]), float(right[0]))
    y1 = max(float(left[1]), float(right[1]))
    x2 = min(float(left[2]), float(right[2]))
    y2 = min(float(left[3]), float(right[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = _area(left) + _area(right) - intersection
    return intersection / union if union > 1e-12 else 0.0


def _overlapping_boxes(
    current_bbox: Sequence[float],
    other_boxes: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Return valid companion boxes with a positive-area intersection."""
    return [
        other
        for other in other_boxes
        if other.get("auto_excluded") is not True
        and _area(other.get("bbox") or []) > 0
        and _iou(current_bbox, other.get("bbox") or []) > 0.0
    ]


def pair_features(
    current_bbox: Sequence[float],
    other_bbox: Sequence[float],
    *,
    dinov3_score: float = 0.0,
) -> list[float]:
    """Return the single LightGBM feature vector for current vs other box."""
    current_area = _area(current_bbox)
    other_area = _area(other_bbox)
    if current_area <= 0 or other_area <= 0:
        area_ratio = 1.0
        log_area_ratio = 0.0
    else:
        area_ratio = current_area / other_area
        log_area_ratio = math.log(max(area_ratio, 1e-9))
    current_cx = (float(current_bbox[0]) + float(current_bbox[2])) / 2 if len(current_bbox) >= 4 else 0.0
    current_cy = (float(current_bbox[1]) + float(current_bbox[3])) / 2 if len(current_bbox) >= 4 else 0.0
    other_cx = (float(other_bbox[0]) + float(other_bbox[2])) / 2 if len(other_bbox) >= 4 else 0.0
    other_cy = (float(other_bbox[1]) + float(other_bbox[3])) / 2 if len(other_bbox) >= 4 else 0.0
    center_distance = math.hypot(current_cx - other_cx, current_cy - other_cy)
    return [
        max(0.0, min(1.0, float(dinov3_score))),
        _iou(current_bbox, other_bbox),
        center_distance,
        max(0.0, min(1.0, area_ratio)),
        max(-8.0, min(8.0, log_area_ratio)),
        max(0.0, min(1.0, current_area)),
        max(0.0, min(1.0, other_area)),
    ]


def _ensure_tables(connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS duplicate_i_feedback(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            features TEXT NOT NULL,
            label INTEGER NOT NULL,
            keep_size TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS duplicate_i_models(
            model_key TEXT PRIMARY KEY,
            version INTEGER NOT NULL,
            model_text TEXT NOT NULL,
            sample_count INTEGER NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )


def _load_booster(connection):
    lib = _lightgbm()
    if lib is None:
        return None
    _ensure_tables(connection)
    row = connection.execute(
        "SELECT version, model_text FROM duplicate_i_models WHERE model_key=?",
        (MODEL_KEY,),
    ).fetchone()
    if row is None or int(row["version"]) != MODEL_VERSION:
        return None
    try:
        return lib.Booster(model_str=row["model_text"])
    except Exception:
        return None


def load_model(connection):
    """Load the current I-scheme model once for a review batch."""
    return _load_booster(connection)


def _feedback_version(connection) -> tuple[int, int]:
    row = connection.execute(
        "SELECT COUNT(*), COALESCE(MAX(id), 0) FROM duplicate_i_feedback"
    ).fetchone()
    if row is None:
        return (0, 0)
    return int(row[0]), int(row[1])


def fit_model_from_connection(connection) -> tuple[str, int, tuple[int, int]] | None:
    """Read feedback rows and fit the LightGBM recommender without holding a write lock."""
    lib = _lightgbm()
    if lib is None:
        return None
    _ensure_tables(connection)
    rows = connection.execute(
        "SELECT id, features, label FROM duplicate_i_feedback ORDER BY id"
    ).fetchall()
    if len(rows) < MIN_TRAINING_ROWS or len({int(row[2]) for row in rows}) < 2:
        return None
    version = (len(rows), int(rows[-1][0]))
    try:
        import numpy as np

        features = np.asarray([json.loads(row[1]) for row in rows], dtype="float32")
        labels = np.asarray([int(row[2]) for row in rows], dtype="int8")
        model = lib.LGBMClassifier(
            objective="binary",
            n_estimators=48,
            learning_rate=0.06,
            num_leaves=7,
            max_depth=4,
            min_child_samples=3,
            reg_lambda=1.0,
            verbosity=-1,
            random_state=20261120,
        )
        model.fit(features, labels)
        return model.booster_.model_to_string(), len(rows), version
    except Exception:
        return None


def save_fitted_model(
    connection,
    model_text: str,
    sample_count: int,
    *,
    expected_version: tuple[int, int] | None = None,
) -> bool:
    """Persist a fitted LightGBM booster string if the feedback snapshot is still current."""
    _ensure_tables(connection)
    if expected_version is not None and _feedback_version(connection) != expected_version:
        return False
    connection.execute(
        "INSERT OR REPLACE INTO duplicate_i_models "
        "(model_key,version,model_text,sample_count,updated_at) VALUES(?,?,?,?,datetime('now'))",
        (MODEL_KEY, MODEL_VERSION, model_text, int(sample_count)),
    )
    return True


def _fit_if_ready(connection) -> bool:
    fitted = fit_model_from_connection(connection)
    if fitted is None:
        return False
    model_text, sample_count, version = fitted
    return save_fitted_model(
        connection, model_text, sample_count, expected_version=version
    )


def record_feedback(
    connection,
    *,
    current_bbox: Sequence[float],
    other_boxes: Sequence[Mapping[str, Any]],
    keep_size: str,
    dinov3_score: float = 0.0,
    fit: bool = True,
) -> int:
    """Store pair labels and optionally refit when enough labels are available."""
    if keep_size not in {"larger", "smaller"}:
        return 0
    _ensure_tables(connection)
    inserted = 0
    current_area = _area(current_bbox)
    if current_area <= 0:
        return 0
    for other in _overlapping_boxes(current_bbox, other_boxes):
        other_bbox = other.get("bbox") or []
        other_area = _area(other_bbox)
        if _same_area(current_area, other_area):
            continue
        current_is_kept = current_area > other_area if keep_size == "larger" else current_area < other_area
        connection.execute(
            "INSERT INTO duplicate_i_feedback(features,label,keep_size,created_at) VALUES(?,?,?,datetime('now'))",
            (json.dumps(pair_features(current_bbox, other_bbox, dinov3_score=dinov3_score)),
             int(current_is_kept), keep_size),
        )
        connection.execute(
            "INSERT INTO duplicate_i_feedback(features,label,keep_size,created_at) VALUES(?,?,?,datetime('now'))",
            (json.dumps(pair_features(other_bbox, current_bbox, dinov3_score=dinov3_score)),
             int(not current_is_kept), keep_size),
        )
        inserted += 2
    if fit:
        _fit_if_ready(connection)
    return inserted


def recommend_keep(
    current_bbox: Sequence[float],
    other_boxes: Sequence[Mapping[str, Any]],
    *,
    dinov3_score: float = 0.0,
    connection=None,
    booster=None,
) -> dict[str, Any] | None:
    """Recommend which size to retain and identify the active model."""
    valid = _overlapping_boxes(current_bbox, other_boxes)
    current_area = _area(current_bbox)
    if not valid or current_area <= 0:
        return None
    keep = "larger"
    model_name = "几何兜底"
    confidence = 0.5
    owned = False
    if connection is None:
        try:
            from . import dinov3_learning as learning
            connection = learning._connect()
            owned = True
        except Exception:
            connection = None
    try:
        booster = booster or (_load_booster(connection) if connection is not None else None)
        if booster is not None:
            larger_votes = smaller_votes = 0
            for other in valid:
                other_area = _area(other["bbox"])
                if _same_area(current_area, other_area):
                    continue
                features = [pair_features(current_bbox, other["bbox"], dinov3_score=dinov3_score)]
                try:
                    current_probability = float(booster.predict(features)[0])
                except (IndexError, TypeError, ValueError):
                    continue
                if (
                    not math.isfinite(current_probability)
                    or not 0.0 <= current_probability <= 1.0
                    or current_probability == 0.5
                ):
                    continue
                # The model predicts the first box, not a size preference.
                current_is_kept = current_probability > 0.5
                if current_is_kept == (current_area > other_area):
                    larger_votes += 1
                else:
                    smaller_votes += 1
            if larger_votes or smaller_votes:
                keep = "larger" if larger_votes >= smaller_votes else "smaller"
                confidence = max(larger_votes, smaller_votes) / (larger_votes + smaller_votes)
                model_name = "DINOv3 + 单 LightGBM（I 方案）"
        return {
            "keep": keep,
            "confidence": round(float(confidence), 4),
            "model": model_name,
        }
    finally:
        if owned and connection is not None:
            connection.close()

