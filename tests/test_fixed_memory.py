"""Fixed-background history hints stay suspect-only and separate from old rules."""
from __future__ import annotations

from copy import deepcopy
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import pytest

from system.backend import fixed_background
from system.backend import false_positive as memory
from system.backend import false_positive_match as match
from system.backend import fixed_memory
from system.backend.models import DetectionItem


def _candidate(bbox=(100, 60, 180, 140), **extra):
    return {
        "物种": "Unknown",
        "边界框": list(bbox),
        **extra,
    }


def _empty(bbox=(100, 60, 180, 140), **extra):
    return {
        "物种": "空",
        "feedback_status": "confirmed",
        "label_source": "box_annotation",
        "empty_review_version": 2,
        "边界框": list(bbox),
        **extra,
    }


def _record(*boxes, **extra):
    return {"width": 320, "height": 240, "检测框": list(boxes), **extra}


def _install_matcher(monkeypatch, handler):
    calls = []

    def find_fixed_candidates(records, seeds, **kwargs):
        calls.append({
            "records": records,
            "seeds": seeds,
            **kwargs,
        })
        return handler(records, seeds, kwargs)

    monkeypatch.setattr(fixed_background, "find_fixed_candidates", find_fixed_candidates)
    return calls


@pytest.fixture(autouse=True)
def _state(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    fixed_memory.invalidate()
    yield tmp_path
    fixed_memory.invalidate()


def test_two_independent_events_project_suspect_only_and_reuse_cache(monkeypatch, tmp_path):
    camera = tmp_path / "camera"
    camera.mkdir()
    first = camera / "seed1.jpg"
    second = camera / "seed2.mp4"
    third = camera / "seed3.jpg"
    candidate = camera / "candidate.jpg"
    records = {
        first: _record(_empty(fixed_background_seed=True, track_id="one")),
        second: _record(_empty(track_id="two")),
        third: _record(_empty(
            label_source="scoped_review",
            fixed_background_seed=True,
            track_id="three",
        )),
        candidate: _record(_candidate(track_id="candidate")),
    }
    before = deepcopy(records)

    def find(_records, seeds, kwargs):
        assert kwargs["history"] is True
        assert len(seeds) == 3
        return [{
            "path": candidate,
            "index": 0,
            "score": 0.88,
            "reason": "固定背景相似，待复核",
            "members": [(first, 0), (candidate, 0)],
            "seed_indices": [0, 1],
        }]

    calls = _install_matcher(monkeypatch, find)
    projected = memory.annotate_records(records, set())
    marker = projected[candidate]["检测框"][0]["false_positive"]
    assert marker["level"] == "suspect"
    assert marker["kind"] == "fixed_background"
    assert marker["events"] == 2
    assert marker["exclude"] is False
    assert marker["show"] is True
    assert records == before
    assert len(calls) == 1

    memory.annotate_records(records, set())
    assert len(calls) == 1
    info = memory.camera_settings(camera)
    fixed = [rule for rule in info["rules"] if rule.get("kind") == "fixed_background"]
    assert len(fixed) == 1 and fixed[0]["events"] == 2
    assert fixed[0]["number"] == marker["number"] > 0


def test_same_trajectory_is_one_event_and_duplicate_seed_indices_do_not_count(monkeypatch, tmp_path):
    camera = tmp_path / "camera"
    camera.mkdir()
    first = camera / "one.jpg"
    second = camera / "two.jpg"
    candidate = camera / "candidate.jpg"
    records = {
        first: _record(_empty(fixed_background_seed=True, track_id="same")),
        second: _record(_empty(fixed_background_seed=True, track_id="same")),
        candidate: _record(_candidate(track_id="other")),
    }
    calls = _install_matcher(monkeypatch, lambda *_: [])
    projected = memory.annotate_records(records, set())
    assert calls == []
    assert all("false_positive" not in box for box in projected[candidate]["检测框"])

    third = camera / "three.jpg"
    records[third] = _record(_empty(fixed_background_seed=True, track_id="third"))
    calls = _install_matcher(monkeypatch, lambda *_: [])
    projected = memory.annotate_records(records, set())
    assert len(calls) == 1
    assert len(calls[0]["seeds"]) == 2
    assert all("false_positive" not in box for box in projected[candidate]["检测框"])


def test_fewer_than_two_independent_events_skips_fingerprint_and_matcher(
    monkeypatch, tmp_path,
):
    camera = tmp_path / "camera"
    camera.mkdir()
    records = {
        camera / "seed.jpg": _record(_empty(fixed_background_seed=True, track_id="same")),
        camera / "second.jpg": _record(_empty(fixed_background_seed=True, track_id="same")),
        camera / "candidate.jpg": _record(_candidate(track_id="other")),
    }
    calls = _install_matcher(monkeypatch, lambda *_: [])
    monkeypatch.setattr(
        fixed_memory,
        "_records_fingerprint",
        lambda *args, **kwargs: pytest.fail("fingerprint must not run without two events"),
    )
    projected = memory.annotate_records(records, set())
    assert calls == []
    assert all("false_positive" not in box for box in projected[camera / "candidate.jpg"]["检测框"])


def test_two_boxes_in_one_photo_are_one_event(tmp_path):
    records = {tmp_path / "single.jpg": _record(
        _empty(fixed_background_seed=True, track_id="left"),
        _empty(fixed_background_seed=True, track_id="right"),
    )}
    assert not fixed_memory._has_two_seed_events(records, set())


def test_same_event_id_across_different_tracks_counts_one_event(
    monkeypatch, tmp_path,
):
    camera = tmp_path / "camera"
    camera.mkdir()
    records = {
        camera / "event-a.jpg": _record(_empty(
            fixed_background_seed=True, track_id="track-a", event_id="burst-1",
        )),
        camera / "event-b.jpg": _record(_empty(
            fixed_background_seed=True, track_id="track-b", event_id="burst-1",
        )),
        camera / "candidate.jpg": _record(_candidate(track_id="candidate")),
    }
    groups, _, events = fixed_memory._seed_groups(records, set())
    assert len(groups) == 2
    assert len(set(events)) == 1
    calls = _install_matcher(monkeypatch, lambda *_: [])
    projected = memory.annotate_records(records, set())
    assert calls == []
    assert all(
        "false_positive" not in box
        for box in projected[camera / "candidate.jpg"]["检测框"]
    )


def test_same_video_multiple_tracks_counts_one_event(monkeypatch, tmp_path):
    camera = tmp_path / "camera"
    camera.mkdir()
    clip = camera / "clip.mp4"
    records = {
        clip: _record(
            _empty(track_id="track-a"),
            _empty(track_id="track-b"),
        ),
        camera / "candidate.jpg": _record(_candidate(track_id="candidate")),
    }
    groups, _, events = fixed_memory._seed_groups(records, set())
    assert len(groups) == 2
    assert len(set(events)) == 1
    calls = _install_matcher(monkeypatch, lambda *_: [])
    projected = memory.annotate_records(records, set())
    assert calls == []
    assert all(
        "false_positive" not in box
        for box in projected[camera / "candidate.jpg"]["检测框"]
    )


def test_video_match_expands_members_per_frame_and_uses_deduped_event_count(
    monkeypatch, tmp_path,
):
    camera = tmp_path / "camera"
    camera.mkdir()
    first = camera / "01-same-a.jpg"
    second = camera / "02-same-b.jpg"
    third = camera / "03-other.jpg"
    clip = camera / "clip.mp4"
    records = {
        first: _record(_empty(
            fixed_background_seed=True, track_id="same-a", event_id="same-event",
        )),
        second: _record(_empty(
            fixed_background_seed=True, track_id="same-b", event_id="same-event",
        )),
        third: _record(_empty(
            fixed_background_seed=True, track_id="other", event_id="other-event",
        )),
        clip: _record(
            _candidate(track_id="video-track", frame_index=0),
            _candidate(track_id="video-track", frame_index=1),
            {
                "物种": "赤狐",
                "feedback_status": "confirmed",
                "label_source": "box_annotation",
                "边界框": [100, 60, 180, 140],
                "track_id": "video-track",
                "frame_index": 2,
            },
            _candidate(track_id="video-track", frame_index=3),
        ),
    }

    def find(_records, seeds, kwargs):
        assert len(seeds) == 3
        return [{
            "path": clip,
            "index": 0,
            "score": 0.91,
            "reason": "fixed video",
            "members": [(clip, 0), (clip, 1), (clip, 2), (clip, 3)],
            "seed_indices": [0, 1, 2],
        }]

    calls = _install_matcher(monkeypatch, find)
    projected = memory.annotate_records(records, set())
    assert len(calls) == 1
    boxes = projected[clip]["检测框"]
    assert {index for index, box in enumerate(boxes) if "false_positive" in box} == {0, 1, 3}
    assert all(boxes[index]["false_positive"]["events"] == 2 for index in (0, 1, 3))
    assert all(boxes[index]["false_positive"]["exclude"] is False for index in (0, 1, 3))
    assert all("false_positive" not in box for box in records[clip]["检测框"])


def test_confirmed_animal_track_members_are_not_seed_negatives(monkeypatch, tmp_path):
    camera = tmp_path / "camera"
    camera.mkdir()
    mixed = camera / "mixed.jpg"
    animal = {
        "物种": "赤狐",
        "feedback_status": "confirmed",
        "label_source": "box_annotation",
        "边界框": [200, 100, 280, 180],
        "track_id": "same-track",
    }
    records = {
        mixed: _record(
            _empty(fixed_background_seed=True, track_id="same-track"),
            animal,
        ),
        camera / "second.jpg": _record(_empty(
            fixed_background_seed=True, track_id="second-track",
        )),
        camera / "candidate.jpg": _record(_candidate(track_id="candidate")),
    }
    calls = _install_matcher(monkeypatch, lambda *_: [])
    memory.annotate_records(records, set())
    assert len(calls) == 1
    members = [member for group in calls[0]["seeds"] for member in group]
    assert (mixed, 0) in members
    assert (mixed, 1) not in members


def test_new_fixed_seeds_never_enter_old_rule_evidence_or_lower_threshold(monkeypatch, tmp_path):
    camera = tmp_path / "camera"
    camera.mkdir()
    records = {}
    for index in range(2):
        records[camera / f"legacy-{index}.jpg"] = _record(_empty(track_id=f"legacy-{index}"))
    records[camera / "fixed.jpg"] = _record(_empty(
        fixed_background_seed=True, track_id="fixed",
    ))
    records[camera / "fixed-2.jpg"] = _record(_empty(
        fixed_background_seed=True, track_id="fixed-2",
    ))
    candidate = camera / "candidate.jpg"
    records[candidate] = _record(_candidate(track_id="candidate"))

    def forbidden_evaluate(*args, **kwargs):
        pytest.fail("fixed background seeds must not build old exclusion rules")

    monkeypatch.setattr(match, "evaluate_camera", forbidden_evaluate)
    calls = _install_matcher(monkeypatch, lambda *_: [{
        "path": candidate,
        "index": 0,
        "score": 0.8,
        "reason": "fixed",
        "members": [(candidate, 0)],
        "seed_indices": [0, 1],
    }])
    projected = memory.annotate_records(records, set())
    marker = projected[candidate]["检测框"][0]["false_positive"]
    assert marker["level"] == "suspect" and marker["exclude"] is False
    assert len(calls) == 1


def test_old_high_rule_threshold_still_requires_three_events_and_wins(monkeypatch, tmp_path):
    camera = tmp_path / "camera"
    camera.mkdir()
    records = {}
    bbox = (0.2, 0.2, 0.6, 0.6)
    for index in range(3):
        records[camera / f"empty-{index}.jpg"] = _record({
            "物种": "空",
            "feedback_status": "confirmed",
            "label_source": "box_annotation",
            "empty_review_version": 2,
            "边界框": list(bbox),
            "event_id": f"event-{index}",
            "raw_embedding": [1.0, 0.0, 0.0],
            "background_embedding": [0.0, 1.0, 0.0],
        })
    candidate = camera / "candidate.jpg"
    records[candidate] = _record({
        "物种": "Unknown",
        "边界框": list(bbox),
        "event_id": "candidate",
        "raw_embedding": [1.0, 0.0, 0.0],
        "background_embedding": [0.0, 1.0, 0.0],
    })
    calls = []
    monkeypatch.setattr(
        fixed_background,
        "find_fixed_candidates",
        lambda *args, **kwargs: calls.append(args) or [],
    )
    projected = memory.annotate_records(records, set())
    marker = projected[candidate]["检测框"][0]["false_positive"]
    assert marker["level"] == "high"
    assert marker["exclude"] is True
    assert calls == []


def test_history_future_enabled_switches_and_forget(monkeypatch, tmp_path):
    camera = tmp_path / "camera"
    camera.mkdir()
    first = camera / "seed1.jpg"
    second = camera / "seed2.jpg"
    past = camera / "past.jpg"
    future = camera / "future.jpg"
    records = {
        first: _record(
            _empty(fixed_background_seed=True, track_id="one"),
            检测时间="2026-01-01T00:00:00+00:00",
        ),
        second: _record(
            _empty(fixed_background_seed=True, track_id="two"),
            检测时间="2026-01-02T00:00:00+00:00",
        ),
        past: _record(_candidate(track_id="past"), 检测时间="2025-12-01T00:00:00+00:00"),
        future: _record(_candidate(track_id="future"), 检测时间="2099-01-01T00:00:00+00:00"),
    }

    def find(_records, seeds, kwargs):
        return [
            {
                "path": path, "index": 0, "score": 0.7, "reason": "fixed",
                "members": [(path, 0)], "seed_indices": [0, 1],
            }
            for path in (past, future)
        ]

    calls = _install_matcher(monkeypatch, find)
    projected = memory.annotate_records(records, set())
    assert "false_positive" in projected[past]["检测框"][0]
    assert "false_positive" in projected[future]["检测框"][0]
    assert len(calls) == 1

    memory.camera_settings(camera, changes={"apply_history": False})
    projected = memory.annotate_records(records, set())
    assert "false_positive" not in projected[past]["检测框"][0]
    assert "false_positive" in projected[future]["检测框"][0]
    assert len(calls) == 1

    memory.camera_settings(camera, changes={"apply_history": True, "apply_future": False})
    projected = memory.annotate_records(records, set())
    assert "false_positive" in projected[past]["检测框"][0]
    assert "false_positive" not in projected[future]["检测框"][0]
    assert len(calls) == 1

    memory.camera_settings(camera, changes={"enabled": False})
    projected = memory.annotate_records(records, set())
    assert all(
        "false_positive" not in box
        for path in (past, future) for box in projected[path]["检测框"]
    )

    memory.camera_settings(camera, changes={"enabled": True, "apply_future": True})
    marker = memory.annotate_records(records, set())[past]["检测框"][0]["false_positive"]
    fixed_rule = next(
        rule for rule in memory.camera_settings(camera)["rules"]
        if rule["rule_id"] == marker["rule_id"]
    )
    memory.camera_settings(camera, forget=[fixed_rule["rule_id"]])
    projected = memory.annotate_records(records, set())
    assert all(
        "false_positive" not in box
        for path in (past, future) for box in projected[path]["检测框"]
    )
    assert fixed_rule["rule_id"] not in {
        rule["rule_id"] for rule in memory.camera_settings(camera)["rules"]
    }


def test_manual_positives_are_never_candidates_and_history_seeds_can_be_validated(
    monkeypatch, tmp_path,
):
    camera = tmp_path / "camera"
    camera.mkdir()
    seed1 = camera / "seed1.jpg"
    seed2 = camera / "seed2.jpg"
    protected = camera / "protected.jpg"
    blocked_box = camera / "blocked-box.jpg"
    open_path = camera / "open.jpg"
    records = {
        seed1: _record(_empty(fixed_background_seed=True, track_id="one")),
        seed2: _record(_empty(fixed_background_seed=True, track_id="two")),
        protected: _record(_candidate(track_id="protected")),
        blocked_box: _record(_candidate(
            track_id="blocked", feedback_status="confirmed",
            label_source="box_annotation",
        )),
        open_path: _record(_candidate(track_id="open")),
    }
    validated = {seed1, protected}
    seen = {}

    def find(_records, seeds, kwargs):
        seen["seeds"] = seeds
        seen["validated"] = kwargs["validated"]
        return [
            {
                "path": path, "index": 0, "score": 0.86, "reason": "fixed",
                "members": [(path, 0)], "seed_indices": [0, 1],
            }
            for path in (protected, blocked_box, open_path)
        ]

    calls = _install_matcher(monkeypatch, find)
    projected = memory.annotate_records(records, validated)
    assert len(calls) == 1
    assert len(seen["seeds"]) == 2
    assert seed1 in seen["validated"]
    assert "false_positive" not in projected[protected]["检测框"][0]
    assert "false_positive" not in projected[blocked_box]["检测框"][0]
    assert projected[open_path]["检测框"][0]["false_positive"]["level"] == "suspect"


def test_undo_clears_fixed_history_without_archiving_and_export_never_blocks(
    monkeypatch, tmp_path,
):
    camera = tmp_path / "camera"
    camera.mkdir()
    seed1 = camera / "seed1.jpg"
    seed2 = camera / "seed2.jpg"
    candidate = camera / "candidate.jpg"
    records = {
        seed1: _record(_empty(fixed_background_seed=True, track_id="one")),
        seed2: _record(_empty(fixed_background_seed=True, track_id="two")),
        candidate: _record(_candidate(track_id="candidate")),
    }

    def find(_records, seeds, kwargs):
        return [{
            "path": candidate,
            "index": 0,
            "score": 0.82,
            "reason": "fixed",
            "members": [(candidate, 0)],
            "seed_indices": [0, 1],
        }]

    calls = _install_matcher(monkeypatch, find)
    cold_export = memory.annotate_records(records, set(), for_export=True)
    assert calls == []
    assert "false_positive" not in cold_export[candidate]["检测框"][0]

    warm = memory.annotate_records(records, set())
    assert "false_positive" in warm[candidate]["检测框"][0]
    assert len(calls) == 1
    reused = memory.annotate_records(records, set(), for_export=True)
    assert "false_positive" in reused[candidate]["检测框"][0]
    assert len(calls) == 1

    records[seed2] = _record(_candidate(track_id="two"))
    undone = memory.annotate_records(records, set())
    assert "false_positive" not in undone[candidate]["检测框"][0]
    assert memory._load(camera).get("fixed_rules", []) == []

    fresh = camera / "fresh.jpg"
    records[fresh] = _record(_candidate(track_id="fresh"))
    later = memory.annotate_records(records, set())
    assert "false_positive" not in later[fresh]["检测框"][0]
    assert fixed_background.find_fixed_candidates is not None


def test_new_task_content_invalidates_cache_once(monkeypatch, tmp_path):
    camera = tmp_path / "camera"
    camera.mkdir()
    seed1 = camera / "seed1.jpg"
    seed2 = camera / "seed2.jpg"
    candidate1 = camera / "candidate1.jpg"
    records = {
        seed1: _record(_empty(fixed_background_seed=True, track_id="one")),
        seed2: _record(_empty(fixed_background_seed=True, track_id="two")),
        candidate1: _record(_candidate(track_id="candidate1")),
    }

    def find(current, seeds, kwargs):
        return [{
            "path": path,
            "index": 0,
            "score": 0.8,
            "reason": "fixed",
            "members": [(path, 0)],
            "seed_indices": [0, 1],
        } for path in current if path not in (seed1, seed2)]

    calls = _install_matcher(monkeypatch, find)
    memory.annotate_records(records, set())
    memory.annotate_records(records, set())
    assert len(calls) == 1

    candidate2 = camera / "candidate2.jpg"
    records[candidate2] = _record(_candidate(track_id="candidate2"))
    projected = memory.annotate_records(records, set())
    assert len(calls) == 2
    assert "false_positive" in projected[candidate2]["检测框"][0]


def test_job_result_projection_is_copy_on_write_and_uses_same_cache(monkeypatch, tmp_path):
    camera = tmp_path / "camera"
    camera.mkdir()
    seed1 = camera / "seed1.jpg"
    seed2 = camera / "seed2.jpg"
    candidate = camera / "candidate.jpg"
    data = {
        seed1: _record(_empty(fixed_background_seed=True, track_id="one")),
        seed2: _record(_empty(fixed_background_seed=True, track_id="two")),
        candidate: _record(_candidate(track_id="candidate")),
    }

    def find(_records, seeds, kwargs):
        return [{
            "path": candidate,
            "index": 0,
            "score": 0.84,
            "reason": "fixed",
            "members": [(candidate, 0)],
            "seed_indices": [0, 1],
        }]

    calls = _install_matcher(monkeypatch, find)
    items = [
        DetectionItem(
            filename=path.name,
            path=str(path),
            file_type="image",
            detection_data=payload,
        )
        for path, payload in data.items()
    ]
    projected = fixed_memory.annotate_items(items)
    assert len(calls) == 1
    marker = projected[2].detection_data["检测框"][0]["false_positive"]
    assert marker["level"] == "suspect" and marker["exclude"] is False
    assert "false_positive" not in items[2].detection_data["检测框"][0]
    assert projected[2] is not items[2]

    fixed_memory.annotate_items(items)
    assert len(calls) == 1


def test_incremental_single_item_reads_same_camera_history_without_rewriting_db(
    monkeypatch, tmp_path,
):
    camera = tmp_path / "camera"
    camera.mkdir()
    seed1 = camera / "01-history-a.jpg"
    seed2 = camera / "02-history-b.jpg"
    candidate = camera / "03-new.jpg"
    for path in (seed1, seed2):
        path.write_bytes(b"fixture")
    db = camera / "detections.db"
    rows = {
        seed1.name: _record(_empty(fixed_background_seed=True, track_id="one")),
        seed2.name: _record(_empty(fixed_background_seed=True, track_id="two")),
    }
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE detections(image_filename TEXT PRIMARY KEY, detection_json TEXT)")
        conn.execute("CREATE TABLE validation(image_filename TEXT PRIMARY KEY, is_validated INTEGER)")
        conn.executemany(
            "INSERT INTO detections VALUES(?,?)",
            [(name, json.dumps(data)) for name, data in rows.items()],
        )
    before_rows = db.read_bytes()
    state = memory._load(camera)
    old_rule = {"rule_id": "old-rule", "evidence": ["old"], "number": 1,
                "source_names": [], "modes": ["high", "high"], "created": 1.0}
    assert memory._store(camera, {**state, "rules": [old_rule]}, expected=state)

    def find(records, seeds, kwargs):
        assert len(seeds) == 2
        assert candidate in records
        return [{
            "path": candidate,
            "index": 0,
            "score": 0.85,
            "reason": "fixed",
            "members": [(candidate, 0)],
            "seed_indices": [0, 1],
        }]

    calls = _install_matcher(monkeypatch, find)
    item = DetectionItem(
        filename=candidate.name,
        path=str(candidate),
        file_type="image",
        detection_data=_record(_candidate(track_id="candidate")),
    )
    before_item = deepcopy(item.detection_data)
    projected = fixed_memory.annotate_items([item], progress=lambda *_: None)
    assert len(calls) == 1
    assert "false_positive" in projected[0].detection_data["检测框"][0]
    assert item.detection_data == before_item
    assert db.read_bytes() == before_rows
    stored = memory._load(camera)
    assert stored["rules"] == [old_rule]
    assert any(rule.get("kind") == "fixed_background" for rule in stored["fixed_rules"])
    full_records = {
        **{camera / name: data for name, data in rows.items()},
        candidate: before_item,
    }
    reused = fixed_memory.project(
        camera, full_records, set(), memory._load(camera),
    )
    assert (candidate, 0) in reused.annotations
    assert len(calls) == 1


def test_incomplete_camera_items_never_clear_other_rules(monkeypatch, tmp_path):
    camera = tmp_path / "camera"
    camera.mkdir()
    state = memory._load(camera)
    old_rule = {"rule_id": "old-rule", "evidence": ["old"], "number": 1,
                "source_names": [], "modes": ["high", "high"], "created": 1.0}
    fixed_rule = {"rule_id": "fpb-keep", "kind": "fixed_background",
                  "evidence": ["a", "b"], "number": 0, "created": 1.0,
                  "events": 2, "reason": "keep"}
    assert memory._store(camera, {
        **state, "rules": [old_rule], "fixed_rules": [fixed_rule],
    }, expected=state)
    item = DetectionItem(
        filename="new.jpg",
        path=str(camera / "new.jpg"),
        file_type="image",
        detection_data=_record(_candidate(track_id="candidate")),
    )
    fixed_memory.annotate_items([item])
    stored = memory._load(camera)
    assert stored["rules"] == [old_rule]
    assert stored["fixed_rules"] == [fixed_rule]
