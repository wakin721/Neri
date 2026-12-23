import numpy as np
import pytest

from scripts.training.export_tgef import density_mask
from system.dinov3.classifier import DinoV3Classifier
from system.dinov3.tgef import TGEFModel


def fixture_arrays():
    bank = np.eye(4, 768)
    return dict(classes=["甲", "乙"], bank_x=bank, bank_y=[0, 0, 1, 1],
                coef=bank[[1, 2]], intercept=[1.0, 0.0], threshold=-0.2,
                bank_sharp_median=2.0, trust_keep=[False, True, True, True],
                tgef_scales=[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])


def test_tgef_uses_predicted_class_filtered_trust_and_unfiltered_top3():
    model = TGEFModel(fixture_arrays())
    query = np.zeros((1, 768))
    query[0, :3] = [0.8, 0, 0.6]
    logits, score, parts = model.event_scores(query)
    # The predicted class wins by logit despite the closer retained competitor.
    np.testing.assert_allclose(logits, [[1, 0.6]])
    trust = np.sqrt(0.4)
    near = 1.4 / 3
    assert parts["trust_score"][0] == pytest.approx(trust)
    assert parts["top3_cosine"][0] == pytest.approx(near)
    assert score[0] == pytest.approx((np.log(trust) - 0.1) / 0.2
                                    + 0.3 * (near - 0.3) / 0.4 + 0.2 * (0.4 - 0.5) / 0.6)


def test_tgef_threshold_tie_and_rejection_apply_to_the_track():
    model = TGEFModel(fixture_arrays())
    classifier = DinoV3Classifier(model)
    query = np.repeat(model.bank_x[[0]], 2, axis=0)
    meta = dict(sharpness=[1, 1], camera_ids=["a"] * 2, sequence_ids=["one"] * 2)
    first = classifier.classify_features(query, **meta)
    assert first[0].known_score < 0
    model.threshold = first[0].known_score
    assert all(p.accepted for p in classifier.classify_features(query, **meta))
    model.threshold = np.nextafter(model.threshold, np.inf)
    for prediction in classifier.classify_features(query, **meta):
        candidate = prediction.as_candidate()
        assert not candidate["accepted"] and not candidate["sequence_accepted"]
        assert candidate["inference_recipe"] == classifier.rejection_metadata["gate"] == "tgef"
        assert candidate["trust_score"] == 1 and candidate["top3_cosine"] == pytest.approx(1 / 3)
        assert 0 < candidate["discrimination_evidence"] < 1
        assert "compatibility_evidence" not in candidate


def test_zero_distance_ties_and_saturated_probabilities_are_finite():
    arrays = fixture_arrays()
    arrays["bank_x"][2] = arrays["bank_x"][1]
    arrays["intercept"] = [1000, 0]
    model = TGEFModel(arrays)
    _, score, parts = model.event_scores(model.bank_x[[1]])
    assert np.isfinite(score[0]) and parts["trust_score"][0] == 1


@pytest.mark.parametrize("bad", [dict(trust_keep=[False, False, True, True]),
                                  dict(tgef_scales=[[0, 0]] * 3), dict(threshold=np.nan)])
def test_invalid_tgef_assets_are_rejected(bad):
    with pytest.raises(ValueError):
        TGEFModel({**fixture_arrays(), **bad})


def test_density_trim_is_per_class_and_preserves_ties():
    bank = np.repeat([[1.0, 0.0]], 26, axis=0)
    bank[10] = [-1.0, 0.0]
    labels = np.repeat([0, 1, 2], [11, 5, 10])
    np.testing.assert_array_equal(np.flatnonzero(~density_mask(bank, labels)), [10])
