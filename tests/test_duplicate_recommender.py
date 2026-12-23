import sqlite3

from system.backend.duplicate_recommender import (
    pair_features,
    recommend_keep,
    record_feedback,
)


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
