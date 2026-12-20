import numpy as np
import pytest

from system.dinov3.tgef import TGEFModel
from system.dinov3.tgef_screened import ScreenedPolicy


def screened_arrays():
    bank = np.zeros((4, 768), dtype=np.float64)
    bank[0, 0] = 1.0
    bank[1, :2] = [0.8, 0.6]
    bank[2, 2] = 1.0
    bank[3, 2:4] = [0.8, 0.6]
    return dict(
        classes=np.array(["甲", "乙"]),
        bank_x=bank,
        bank_y=np.array([0, 0, 1, 1]),
        coef=np.vstack((bank[0], bank[2])),
        intercept=np.zeros(2),
        threshold=-10.0,
        bank_sharp_median=1.0,
        trust_keep=np.ones(4, dtype=bool),
        tgef_scales=np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]),
        screened_version=np.array("tgef-screened-v1"),
        screened_bank_cameras=np.array([0, 0, 1, 1], dtype=np.int32),
        screened_new=np.array([False, False]),
        screened_verify_x=bank.copy(),
        screened_verify_truth=np.array([0, 0, 1, 1], dtype=np.int32),
        screened_verify_hit=np.array([0, 0, 1, 1], dtype=np.int32),
        screened_verify_coef=np.zeros((2, 768)),
        screened_verify_intercept=np.zeros(2),
        screened_verify_valid=np.zeros(2, dtype=bool),
        screened_confirmed=np.ones(2, dtype=bool),
        screened_risk=np.zeros(2),
        screened_confusion=np.zeros(2),
        screened_old_weights=np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        screened_old_cut=np.array(0.5),
        screened_new_weights=np.zeros(4),
        screened_new_cut=np.array(999.0),
    )


def test_screened_model_replaces_threshold_and_rejects_unmatched_event():
    model = TGEFModel(screened_arrays())
    events = np.vstack((model.bank_x[[0, 2]], np.zeros((1, 768))))
    logits, score, evidence = model.event_scores(events)
    expected = np.array([True, True, False])
    np.testing.assert_array_equal(model.screened.accept(events, logits, evidence), expected)
    np.testing.assert_array_equal(
        model.accept_events(events, logits, score, evidence), expected)


def test_incremental_bind_tracks_local_camera_groups_and_new_class():
    base = TGEFModel(screened_arrays())
    local = np.zeros((3, 768), dtype=np.float64)
    local[0, 4] = 1.0
    local[1, 4] = 0.98
    local[1, 5] = np.sqrt(1.0 - 0.98 ** 2)
    local[2, 4] = 0.98
    local[2, 6] = np.sqrt(1.0 - 0.98 ** 2)
    arrays = dict(
        classes=np.array(["甲", "乙", "丙"]),
        bank_x=np.vstack((base.bank_x, local)),
        bank_y=np.array([0, 0, 1, 1, 2, 2, 2]),
        coef=np.vstack((base.coef, 10.0 * local[0])),
        intercept=np.zeros(3),
        threshold=base.threshold,
        bank_sharp_median=base.bank_sharp_median,
        trust_keep=np.ones(7, dtype=bool),
        tgef_scales=base.scales,
    )
    distinct = TGEFModel(arrays)
    same = TGEFModel(arrays)
    distinct.screened_policy = base.screened_policy
    distinct.screened = base.screened_policy.bind(distinct, ["a", "b", "c"])
    same.screened_policy = base.screened_policy
    same.screened = base.screened_policy.bind(same, ["a", "a", "a"])
    query = local[[0]]
    logits, scores, evidence = distinct.event_scores(query)
    assert distinct.screened.accept(query, logits, evidence)[0]
    logits, scores, evidence = same.event_scores(query)
    assert not same.screened.accept(query, logits, evidence)[0]


def test_screened_policy_requires_version_identifier():
    archive = screened_arrays()
    archive.pop("screened_version")
    with pytest.raises(ValueError, match="screened_version"):
        ScreenedPolicy(archive)
