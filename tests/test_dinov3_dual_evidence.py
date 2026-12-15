import numpy as np
import pytest

from system.dinov3.classifier import DinoV3Classifier
from system.dinov3.dual_evidence import DualEvidenceModel, crop_sharpness


def _unit(rows):
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


@pytest.fixture
def classifier():
    bank = _unit(np.random.default_rng(22).normal(size=(8, 768)).astype(np.float32))
    head = DualEvidenceModel(dict(
        classes=np.array(["a", "b"]), bank_x=bank, bank_y=np.repeat([0, 1], 4),
        bases=np.array([0.1, 0.1]), centers=_unit(bank.reshape(2, 4, 768).mean(axis=1)),
        coef=bank[[1, 5]] * 8.0, intercept=np.zeros(2), geom_scale=[[0, 0, 0], [1, 1, 1]],
        ml_scale=[0, 1], geo_scale=[0, 1], threshold=0.4, bank_sharp_median=5.0,
    ))
    return DinoV3Classifier(head)


def classify(classifier, raw, positions, **overrides):
    meta = dict(camera_ids=["a"] * 6 + ["b"],
                sequence_ids=["past", "past", "target", "target", "target", "future", "other"],
                sharpness=[1, 3, 12, 20, 3, 0.01, 1000],
                capture_times=[1, 3, 4, 5, 6, 20, 3],
                content_ids=[f"frame-{i}" for i in range(7)])
    meta.update(overrides)
    return classifier.classify_features(raw[positions], **{
        key: [values[i] for i in positions] for key, values in meta.items()
    })


def test_fixed_gate_replays_across_permutations_and_future_changes(classifier):
    raw = classifier.model.bank_x[:7].copy()
    first = classify(classifier, raw, [0, 1, 2, 3, 4])[2:5]
    raw[[5, 6]] *= -1
    replay = classify(classifier, raw, [6, 3, 5, 1, 4, 0, 2])
    for left, right in zip(first, [replay[6], replay[1], replay[4]]):
        assert left.species == right.species
        assert left.known_score == right.known_score
        assert left.accepted == right.accepted == (left.known_score >= left.threshold)
        assert left.known_score == left.compatibility_evidence * left.discrimination_evidence
        assert left.as_candidate()["inference_recipe"] == "dual_evidence_c1"


def test_history_excludes_events_still_in_progress_at_target_start(classifier):
    raw = classifier.model.bank_x[:7]
    cold = classify(classifier, raw, [2, 3, 4])[0]
    overlap = classify(classifier, raw, [0, 1, 2, 3, 4], capture_times=[1, 4, 4, 5, 6, 20, 3])[2]
    completed = classify(classifier, raw, [0, 1, 2, 3, 4])[2]
    assert overlap.known_score == cold.known_score
    assert completed.known_score != cold.known_score


def test_only_three_ordered_frames_contribute(classifier):
    raw = classifier.model.bank_x[:5]
    kwargs = dict(camera_ids=["a"] * 5, sequence_ids=["event"] * 5, capture_times=list(range(5)),
                  sharpness=[1, 10000, 4, 10000, 7])
    predictions = classifier.classify_features(raw, **kwargs)
    keep = [0, 2, 4]
    reference = classifier.classify_features(raw[keep], **{
        key: [values[i] for i in keep] for key, values in kwargs.items()
    })
    assert all(row.known_score == reference[0].known_score for row in predictions)


def test_crop_sharpness_respects_color_and_image_content():
    flat = np.full((80, 80, 3), 16, dtype=np.uint8)
    pattern = flat.copy()
    pattern[::2, :, 0] = 255
    assert crop_sharpness(flat) == pytest.approx(0.0001)
    assert crop_sharpness(pattern) > 1.0
    assert crop_sharpness(pattern) == crop_sharpness(pattern[:, :, ::-1], array_color="bgr")
