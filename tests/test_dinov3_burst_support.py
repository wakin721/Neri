import numpy as np
import pytest
from scripts.experiments.diagnose_burst_support import propose_support


def case():
    return dict(features=np.array([[1., .01], [1., 0.], [1., -.01]]),
                cameras=["cam"]*3, times=["2025-11-27T02:52:25", "2025-11-27T02:52:26", "2025-11-27T02:52:26"],
                frames=["p1", "p2", "p3"], boxes=[[10., 10., 30., 30.]]*3,
                accepted=[False, True, False], species=["lynx", "hare", "hare"],
                box_scores=[-1.180, -.833, -1.116], box_threshold=-1.012,
                ranked_species=[["lynx", "hare"], ["hare", "fox"], ["hare", "deer"]])


def test_weak_frames_can_use_an_originally_accepted_burst_anchor():
    result = propose_support(**case())
    assert set(result) == {0, 2}
    assert result[0]["anchor"] == result[2]["anchor"] == 1
    assert result[0]["species"] == "hare"


@pytest.mark.parametrize("condition", ["same_frame", "other_camera", "too_late", "no_time", "distant_box", "different_appearance", "strong_rejection", "unsupported_label"])
def test_unsafe_borrowing_is_blocked(condition):
    data = case()
    if condition == "same_frame": data["frames"][0] = "p2"
    elif condition == "other_camera": data["cameras"][0] = "elsewhere"
    elif condition == "too_late": data["times"][0] = "2025-11-27T02:52:23"
    elif condition == "no_time": data["times"][0] = None
    elif condition == "distant_box": data["boxes"][0] = [50., 50., 70., 70.]
    elif condition == "different_appearance": data["features"][0] = [0., 1.]
    elif condition == "strong_rejection": data["box_scores"][0] = -2.
    else: data["ranked_species"][0] = ["lynx", "deer", "fox"]
    assert 0 not in propose_support(**data)


def test_new_suggestions_do_not_become_anchors():
    data = case()
    data["times"] = ["2025-11-27T02:52:24", "2025-11-27T02:52:26", "2025-11-27T02:52:22"]
    result = propose_support(**data)
    assert 0 in result and 2 not in result


def test_conflicting_anchor_labels_abstain():
    data = case()
    data["accepted"] = [True, True, False]
    assert 2 not in propose_support(**data)
