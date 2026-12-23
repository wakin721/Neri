"""Independent algebra and no-label-leakage checks for the branch benchmark."""
from copy import deepcopy
import numpy as np
import pytest

from scripts.experiments.compare_branch_methods import (
    current_query,
    fit_plain_ridge,
    plain_predict,
)


def test_plain_ridge_matches_augmented_least_squares_with_free_intercept():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(27, 5)) + 2
    y = np.asarray(["a", "b", "c"] * 9)
    ridge = .01
    model = fit_plain_ridge(x, y, ridge)
    target = (y[:, None] == model["classes"][None, :]).astype(float)
    design = np.c_[x, np.ones(len(x))]
    penalty = np.c_[np.sqrt(len(x) * ridge) * np.eye(x.shape[1]), np.zeros(x.shape[1])]
    oracle, *_ = np.linalg.lstsq(np.r_[design, penalty], np.r_[target, np.zeros((5, 3))], rcond=None)
    np.testing.assert_allclose(model["coef"], oracle[:-1], atol=1e-12)
    np.testing.assert_allclose(model["intercept"], oracle[-1], atol=1e-12)
    assert plain_predict(model, x)["accepted"].all()


def sample_query():
    return dict(raw=np.eye(3, dtype=np.float32)[[0, 1, 0, 1]],
                cameras=np.asarray(["cam"] * 4), dates=np.asarray(["2026-11-01T10:00:00"] * 2 + ["2026-11-01T10:00:01"] * 2),
                contents=np.asarray(["a:0", "a:1", "b:0", "b:1"]),
                frames=np.asarray(["a", "a", "b", "b"]), slots=np.asarray([0, 1, 0, 1]),
                labels=np.asarray(["sheep", "deer", "sheep", "deer"]))


def test_current_grouping_ignores_truth_and_separates_same_frame_targets():
    q = sample_query()
    boxes = [[0, 0, .2, .2], [.6, .6, .8, .8]] * 2
    result, _ = current_query(q, boxes)
    changed = deepcopy(q)
    changed["labels"][:] = "fake"
    other, _ = current_query(changed, boxes)
    np.testing.assert_array_equal(result["sequences"], other["sequences"])
    np.testing.assert_array_equal(result["adapted"], other["adapted"])
    assert result["sequences"][0] != result["sequences"][1]
    assert result["sequences"][0] == result["sequences"][2]
    assert result["sequences"][1] == result["sequences"][3]


def test_current_grouping_fails_closed_without_original_geometry():
    with pytest.raises(ValueError, match="verified bbox"):
        current_query(sample_query(), [None] * 4)


def test_current_history_is_separate_camera_and_strictly_earlier_event():
    q = sample_query()
    q["dates"] = np.asarray(["2026-11-01T10:00:00", "2026-11-01T11:00:00",
                              "2026-11-01T11:00:00", "2026-11-01T12:00:00"])
    q["cameras"] = np.asarray(["cam1", "cam1", "cam2", "cam2"])
    q["frames"] = np.asarray(["a", "b", "c", "d"])
    q["contents"] = q["frames"].copy()
    result, _ = current_query(q, [[0, 0, .2, .2]] * 4)
    assert set(result["history"][1][result["history"][1] >= 0]) == {0}
    assert set(result["history"][3][result["history"][3] >= 0]) == {2}
    assert not (result["history"][[0, 2]] >= 0).any()


def test_numerical_adapter_matches_real_photo_finalization(tmp_path):
    """Verify the adapter against the application's actual caller, not a copy."""
    import hashlib
    from types import SimpleNamespace
    from system.backend.models import DetectionItem
    from system.dinov3.classifier import DinoV3Prediction
    from system.dinov3.context import camera_id_for_path
    from system.dinov3.processor import DinoV3CropCollector, DinoV3CropRecord, finalize_photo_job

    collector, items, inputs, calls = DinoV3CropCollector(), [], [], []
    for frame, date in enumerate(("2026-11-01T10:00:00", "2026-11-01T10:00:01", "2026-11-01T11:00:00")):
        path = tmp_path / f"photo{frame}.jpg"
        path.write_bytes(f"photo {frame}".encode())
        frame_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        for slot in (0, 1):
            raw = np.zeros(768, np.float32)
            raw[slot] = 1
            bbox = (slot * .5, slot * .5, slot * .5 + .2, slot * .5 + .2)
            collector.record_crop(DinoV3CropRecord(str(path), slot, bbox, .9, raw))
            inputs.append((raw, camera_id_for_path(path, root=tmp_path), date, str(path),
                           f"{frame_hash}:{slot}", slot, bbox))
        items.append(DetectionItem(filename=path.name, path=str(path), file_type="jpg", date_taken=date,
                     detection_data={"detection_completed": True, "detection_box_indices": [0, 1],
                                     "detection_box_count": 2, "检测框": [{}, {}]}))

    def classify(raw, **kwargs):
        calls.append((raw.copy(), kwargs))
        return [DinoV3Prediction("a", True, "a", 1., 0., row, (), .8, .8) for row in raw]

    classifier = SimpleNamespace(backend="dinov3", encoder=SimpleNamespace(device="cpu"),
                                 model=SimpleNamespace(inference_recipe="experiment_full"),
                                 classify_features=classify)
    detector = SimpleNamespace(dinov3_classifier=classifier, _dinov3_collector=collector)
    finalize_photo_job(detector, items, tmp_path)
    q = dict(raw=np.stack([x[0] for x in inputs]), cameras=np.asarray([x[1] for x in inputs]),
             dates=np.asarray([x[2] for x in inputs]), frames=np.asarray([x[3] for x in inputs]),
             contents=np.asarray([x[4] for x in inputs]), slots=np.asarray([x[5] for x in inputs]))
    current, _ = current_query(q, [x[6] for x in inputs])
    assert len(calls) == 1
    actual_raw, actual = calls[0]
    np.testing.assert_array_equal(actual_raw, q["raw"])
    for key, argument in (("cameras", "camera_ids"), ("sequences", "sequence_ids"),
                           ("contents", "content_ids"), ("sites", "site_ids"),
                           ("adapted", "adapted_features")):
        np.testing.assert_array_equal(current[key], actual[argument])
    assert "evidence_weights" not in actual
