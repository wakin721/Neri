from pathlib import Path

import numpy as np

from system.dinov3.review_quality import review_quality
from system.backend.false_positive_review import _linked_view
from tests.test_false_positive_workflow import FP, camera, post
from tests.test_fixed_review import _merge_photos, _save, _search


def test_cached_crop_quality_is_local_to_track_and_does_not_mutate_features():
    features = np.array([[1., 0], [2., 0], [0, 1.], [0, -1.], [0., 0.]])
    original = features.copy()
    scores = review_quality(features, [8, -7, None, None, np.nan], ["a", "a", "a", "b", "a"])
    assert scores[1]["review_sharpness"] == 7
    assert scores[0]["review_track_cosine"] == scores[1]["review_track_cosine"]
    assert scores[2]["review_track_cosine"] < scores[0]["review_track_cosine"]
    assert scores[3] == scores[4] == {}
    np.testing.assert_equal(features, original)


def test_linked_views_expose_small_metrics_without_source_pixels_or_embeddings():
    path = Path("cam/video.mov")
    entries = {"a": (path, 0, "rev")}
    data = {"width": 200, "height": 100, "检测框": [{
        "边界框": [10, 10, 50, 40], "置信度": .3, "frame_index": 20,
        "候选项": [{"raw_det_conf": .9, "review_sharpness": 18,
                   "review_track_cosine": .8, "embedding": [1, 2, 3]}],
    }]}
    view = _linked_view("a", entries, {path: data})
    assert view["raw_det_conf"] == .9 and view["review_sharpness"] == 18
    assert view["review_track_cosine"] == .8 and view["frame_index"] == 20
    assert "embedding" not in view and "候选项" not in view


def test_fixed_review_exposes_cached_metrics_for_each_linked_frame(camera, monkeypatch):
    from system.backend import fixed_review
    _merge_photos(camera, 0, 1)
    expected = {}
    for index in (0, 1):
        box = camera[3][index][1]["检测框"][0]
        box["review_sharpness"] = index + 5
        expected[box["observation_id"]] = index + 5
        _save(camera, index)
    monkeypatch.setattr(fixed_review, "find_fixed_candidates", lambda *args, **kwargs: [])
    result = post(camera[0], FP + "review", _search(camera, 0, 1))
    views = result["candidates"][0]["linked_views"]
    assert {v["observation_id"]: v["review_sharpness"] for v in views} == expected
    assert camera[0].delete(FP + "review/" + result["review_id"]).status_code == 200
