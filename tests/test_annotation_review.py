"""Contradictory manual decisions are visible but never evidence for exclusion."""
from contextlib import closing
from copy import deepcopy
import json
import sqlite3

import pytest

from system.backend import false_positive as memory
from system.backend.annotation_review import review_issue, with_annotation_review
from system.backend.false_positive_match import find_candidates


@pytest.fixture
def photo(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path))
    return tmp_path / "01" / "IMAG1121.JPG"


def empty(**extra):
    return {"物种": "空", "label_source": "box_annotation", "feedback_status": "confirmed",
            "边界框": [10, 10, 40, 40], "observation_id": "test-id", **extra}


def legacy(photo):
    original = {"检测框": [{"物种": "中亚兔", "边界框": [10, 10, 40, 40], "observation_id": "test-id"}]}
    with closing(sqlite3.connect(photo.parents[1] / "dinov3_learning.sqlite3")) as conn, conn:
        conn.execute("CREATE TABLE false_positive_batches(camera TEXT, changes TEXT)")
        conn.execute("INSERT INTO false_positive_batches VALUES(?,?)",
                     (str(photo.parent), json.dumps([[photo.name, json.dumps(original), "rev"]])))


def test_review_is_transient_and_does_not_flag_missing_boxes_or_mixed_photos(photo):
    data = {"image_annotation": {"source": "human", "species": "中亚兔", "count": 1},
            "检测框": [empty(empty_review_version=2)]}
    before = deepcopy(data)
    marked = with_annotation_review(photo, data)
    assert data == before
    assert marked["annotation_review"]["kind"] == "conflict"
    assert not review_issue(photo, dict(data, 检测框=[]))
    valid = {"物种": "中亚兔", "边界框": [100, 20, 130, 80]}
    mixed = dict(marked, 检测框=[empty(), valid])
    assert "annotation_review" not in with_annotation_review(photo, mixed)
    assert review_issue(photo, {"物种名称": "中亚兔", "检测框": [empty()]}, True)["kind"] == "conflict"
    assert not review_issue(photo, {"物种名称": "中亚兔", "检测框": [empty()]})
    assert not review_issue(photo, {"image_annotation": {"source": "human"}, "检测框": [empty()]})
    assert not review_issue(photo, {"image_annotation": {"species": "Unknown"}, "检测框": [empty()]})
    assert not review_issue(photo, dict(data, 检测框=[empty(label_source="image_annotation")]))
    assert review_issue(photo, {"image_annotation": {"species": "空"},
                               "检测框": [empty(物种="中亚兔")]})["kind"] == "conflict"


def test_legacy_journal_needs_exact_target_and_current_unreviewed_exclusion(photo):
    legacy(photo)
    record = {"检测框": [empty()]}
    assert review_issue(photo, record)["kind"] == "risk"
    assert not review_issue(photo.parent.with_name("02") / photo.name, record)
    assert not review_issue(photo, {"检测框": [empty(observation_id="other")]})
    assert not review_issue(photo, {"检测框": [empty(empty_review_version=2)]})
    assert not review_issue(photo, dict(record, image_annotation={"species": "空"}))
    kept = {"物种": "中亚兔", "边界框": [15, 15, 30, 30]}
    assert not review_issue(photo, {"检测框": [empty(), kept]})
    kept["边界框"] = [80, 80, 90, 90]
    assert review_issue(photo, {"检测框": [empty(), kept]})["kind"] == "risk"
    assert not find_candidates({photo: {"检测框": [empty(), kept]}}, (photo, 1),
                               burst=True, settings={}, validated=set())


def test_old_memory_is_not_reused_even_if_the_source_file_has_disappeared(photo):
    legacy(photo)
    state = memory._load(photo.parent)
    saved = dict(state, rules=[dict(rule_id="old", source_names=[photo.name], prototype=[1],
                                   number=1, evidence=["a"], modes=["high", "high"])])
    assert memory._store(photo.parent, saved, expected=state)
    data = {"检测框": [empty(false_positive={"exclude": True})]}
    result = memory.annotate_records({photo: data}, set(), for_export=True)[photo]
    assert result["annotation_review"]["kind"] == "risk"
    assert "false_positive" not in result["检测框"][0]
    assert "false_positive" in data["检测框"][0]
    assert not memory._load(photo.parent)["rules"]


@pytest.mark.parametrize("kind", ["conflict", "risk"])
def test_affected_records_never_reach_descriptor_matching(photo, kind, monkeypatch):
    legacy(photo)
    data = {"检测框": [empty()]}
    if kind == "conflict":
        data["image_annotation"] = {"species": "中亚兔", "source": "human", "count": 1}
    inputs = {photo: data}
    for i in range(3):
        inputs[photo.with_name(f"other-{i}.jpg")] = {"检测框": [empty(observation_id=f"other-{i}")]}
    seen = []

    def capture(records, **kwargs):
        seen.extend(records)
        return {}

    monkeypatch.setattr("system.backend.false_positive_match.evaluate_camera", capture)
    assert memory.annotate_records(inputs, set())[photo]["annotation_review"]["kind"] == kind
    assert set(seen) == set(inputs) - {photo}
