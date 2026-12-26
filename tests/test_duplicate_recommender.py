import sqlite3
from contextlib import closing

import pytest

from system.backend.duplicate_recommender import (
    pair_features,
    recommend_keep,
    record_feedback,
)


class _SequencedBooster:
    def __init__(self, probabilities):
        self._probabilities = iter(probabilities)

    def predict(self, features):
        assert len(features) == 1
        return [next(self._probabilities)]


def test_i_scheme_features_and_fallback_recommendation():
    current = [0.1, 0.1, 0.8, 0.8]
    other = [{"bbox": [0.2, 0.2, 0.5, 0.5]}]
    features = pair_features(current, other[0]["bbox"], dinov3_score=0.82)

    assert len(features) == 7
    assert features[0] == 0.82
    assert features[1] > 0

    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    recommendation = recommend_keep(current, other, dinov3_score=0.82, connection=connection)
    assert recommendation == {
        "keep": "larger",
        "confidence": 0.5,
        "model": "几何兜底",
    }


def test_keep_size_feedback_is_persisted_as_pair_labels():
    connection = sqlite3.connect(":memory:")
    current = [0.1, 0.1, 0.8, 0.8]
    other = [{"bbox": [0.2, 0.2, 0.5, 0.5]}]

    count = record_feedback(
        connection,
        current_bbox=current,
        other_boxes=other,
        keep_size="smaller",
        dinov3_score=0.82,
    )

    assert count == 2
    rows = connection.execute(
        "SELECT label, keep_size FROM duplicate_i_feedback ORDER BY id"
    ).fetchall()
    assert [(row[0], row[1]) for row in rows] == [(0, "smaller"), (1, "smaller")]


@pytest.mark.parametrize("keep, label", [("smaller", 1), ("larger", 0)])
def test_feedback_labels_smaller_current_and_skips_equal_areas(keep, label):
    with closing(sqlite3.connect(":memory:")) as connection:
        count = record_feedback(
            connection,
            current_bbox=[0.1, 0.1, 0.5, 0.5],
            other_boxes=[{"bbox": [0.0, 0.1, 0.8, 0.3]}, {"bbox": [0.05, 0.05, 0.95, 0.95]}],
            keep_size=keep,
            fit=False,
        )
        assert count == 2
        rows = connection.execute("SELECT label FROM duplicate_i_feedback ORDER BY id").fetchall()
        assert rows == [(label,), (1 - label,)]


@pytest.mark.parametrize("sizes, probabilities, keep, confidence", [
    ([0.8], [0.9], "smaller", 1.0),
    ([0.8], [0.1], "larger", 1.0),
    ([0.2], [0.9], "larger", 1.0),
    ([0.2], [0.1], "smaller", 1.0),
    ([0.2, 0.8], [0.9, 0.2], "larger", 1.0),
    ([0.2, 0.8], [0.9, 0.9], "larger", 0.5),
    ([0.8, 0.9, 0.2], [0.9, 0.8, 0.9], "smaller", 0.6667),
    ([0.5, 0.8], [0.8], "smaller", 1.0),
    ([0.5], [], "larger", 0.5),
])
def test_model_votes_by_relative_size_and_reports_winner_confidence(sizes, probabilities, keep, confidence):
    with closing(sqlite3.connect(":memory:")) as connection:
        recommendation = recommend_keep(
            [0, 0, 0.5, 0.5],
            [{"bbox": [0, 0, side, side]} for side in sizes],
            connection=connection,
            booster=_SequencedBooster(probabilities),
        )
    assert recommendation["keep"] == keep
    assert recommendation["confidence"] == confidence
    assert (recommendation["model"] == "几何兜底") == (not probabilities)


@pytest.mark.parametrize("probability", [0.5, float("nan"), float("inf"), -0.1, 1.1])
def test_neutral_or_invalid_model_probabilities_abstain_and_fall_back(probability):
    larger = [0, 0, 0.8, 0.8]
    smaller = [0, 0, 0.5, 0.5]
    expected = {"keep": "larger", "confidence": 0.5, "model": "几何兜底"}

    with closing(sqlite3.connect(":memory:")) as connection:
        original = recommend_keep(
            larger,
            [{"bbox": smaller}],
            connection=connection,
            booster=_SequencedBooster([probability]),
        )
        swapped = recommend_keep(
            smaller,
            [{"bbox": larger}],
            connection=connection,
            booster=_SequencedBooster([probability]),
        )

    assert original == swapped == expected


@pytest.mark.parametrize("probabilities, keep", [
    ([0.5, 0.9], "larger"),
    ([0.5, 0.1], "smaller"),
    ([float("nan"), 0.9, 1.1], "larger"),
    ([float("inf"), 0.1, -0.1], "smaller"),
])
def test_neutral_and_invalid_probabilities_do_not_dilute_valid_votes(probabilities, keep):
    sizes = [0.2, 0.5, 0.7][:len(probabilities)]
    with closing(sqlite3.connect(":memory:")) as connection:
        recommendation = recommend_keep(
            [0, 0, 0.8, 0.8],
            [{"bbox": [0, 0, side, side]} for side in sizes],
            connection=connection,
            booster=_SequencedBooster(probabilities),
        )

    assert recommendation == {
        "keep": keep,
        "confidence": 1.0,
        "model": "DINOv3 + 单 LightGBM（I 方案）",
    }


def test_real_lightgbm_neutral_prediction_uses_geometry_fallback_after_swap():
    lightgbm = pytest.importorskip("lightgbm")
    np = pytest.importorskip("numpy")
    larger = [0, 0, 0.8, 0.8]
    smaller = [0, 0, 0.5, 0.5]
    # The same pair in both orders with perfectly balanced human decisions.
    features = [pair_features(larger, smaller), pair_features(smaller, larger)] * 6
    data = lightgbm.Dataset(np.asarray(features), label=[1, 0, 0, 1] * 3)
    booster = lightgbm.train(
        {"objective": "binary", "num_threads": 1, "verbosity": -1}, data, num_boost_round=1,
    )
    assert float(booster.predict([features[0]])[0]) == 0.5
    with closing(sqlite3.connect(":memory:")) as connection:
        for current, other in [(larger, smaller), (smaller, larger)]:
            recommendation = recommend_keep(
                current, [{"bbox": other}], connection=connection, booster=booster,
            )
            assert recommendation == {"keep": "larger", "confidence": 0.5, "model": "几何兜底"}
