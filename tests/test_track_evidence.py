import numpy as np
import pytest

from system.dinov3.dual_evidence import pool_events
from system.dinov3.evidence import representative_rows, track_completeness
from system.dinov3.track_association import _maximum_weight_assignment


def test_area_weight_only_compares_edge_views_within_one_camera_and_track():
    rows = [{"normalized_box": box} for box in [
        [950, 200, 1000, 400], [800, 180, 1000, 430], [565, 165, 900, 435],
        [950, 200, 1000, 400], [950, 200, 1000, 400],
    ]]
    weights = track_completeness(rows, ["a"] * 4 + ["b"], ["1", "1", "1", "2", "1"])
    assert 0 < weights[0] < weights[1] < weights[2] == 1
    assert weights[3] == weights[4] == 1
    assert track_completeness(rows[:1], ["a"], ["1"]) is None
    assert track_completeness([{}], ["a"], ["1"]) is None


def test_pooling_combines_clarity_and_completeness_without_merging_tracks():
    vectors = np.eye(3, dtype=np.float32)
    features, owner = pool_events(
        vectors, np.asarray([.2, 2, 1]), 1., ["a"] * 3, ["t", "t", "other"],
        ["a", "b", "c"], [None] * 3, ["same-event"] * 3, [0, 1, 2], [False] * 3,
        evidence_weights=[.3, 1, 1],
    )
    assert owner[0] == owner[1] != owner[2]
    assert features[owner[0], 1] > features[owner[0], 0] > 0
    np.testing.assert_allclose(features[owner[2]], vectors[2])
    rows = representative_rows(range(6), np.array([.2, 1, .8, 1, 1, .5]),
                               np.array([2, 2, 1, 2, 2, 1]), 1.)
    assert rows.tolist() == [1, 3, 4]


def test_invalid_assignment_edges_do_not_displace_a_match():
    assert _maximum_weight_assignment([[.8, .51], [.51, 0]], .52) == [(0, 0)]


def test_partzoom_precomputed_distances_are_symmetric_across_tiles(monkeypatch):
    pytest.importorskip("torch")
    from sklearn.cluster import HDBSCAN
    from system.dinov3 import partzoom, rejection_clustering as rc
    count = 134
    unit = np.zeros((count, 8), np.float32)
    unit[:67, 0] = 1
    unit[67:, 1] = 1
    views = np.repeat(unit[:, None, :], 5, axis=1)
    original = partzoom.co_support
    calls = []

    def jitter(left, lv, right, rv):
        result = original(left, lv, right, rv)
        result[0, -1] -= 1e-5
        return result

    def fit(self, matrix):
        np.testing.assert_array_equal(matrix, matrix.T)
        np.testing.assert_array_equal(matrix.diagonal(), 0)
        calls.append(matrix.shape)
        self.labels_ = np.arange(count) // 67
        self.probabilities_ = np.ones(count)
        return self

    monkeypatch.setattr(partzoom, "co_support", jitter)
    monkeypatch.setattr(HDBSCAN, "fit", fit)
    monkeypatch.setattr("system.host_memory.host_memory", lambda: None)
    ids = [f"obs-{i:03d}" for i in range(count)]
    result = rc.cluster_rejections(
        unit, ids, ["camera"] * count, ids, ids, model_fingerprint="fingerprint",
        part_views=(views, np.ones((count, 5)), -np.ones(count)),
    )
    assert calls == [(count, count)]
    assert all(item["center_similarity"] == pytest.approx(1) for item in result.values())
