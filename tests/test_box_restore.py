"""Single-box restore, empty snapshots, and historical recovery tests."""
from __future__ import annotations

from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from system.backend import box_restore, dinov3_learning as learning
from system.backend import false_positive_review as review
from system.detection_db import get_detection, init_db, upsert_detections_bulk
from system.dinov3.observation_support import (
    apply_dinov3_box_feedback,
    make_dinov3_observation_id,
    revert_dinov3_feedback_operation,
)


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr("system.training.get_queue", lambda: Mock())
    monkeypatch.setattr("system.backend.dinov3_learning.schedule_learning", lambda *_: None)


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "fixed.neri.json"
    path.write_text(
        json.dumps({"backend": "dinov3", "head_type": "tgef", "inference_recipe": "tgef"}),
        encoding="utf-8",
    )
    return path


def _box(species: str, bbox, *, best: str | None = None, candidates=None, **extra):
    best = best or species
    if candidates is None:
        candidates = [
            {
                "name": species,
                "within_score": 0.8,
                "ridge_score": 0.6,
                "best_known_species": best,
            }
        ]
    return {
        "物种": species,
        "置信度": 0.9,
        "边界框": list(bbox),
        "best_known_species": best,
        "within_score": 0.8,
        "ridge_score": 0.6,
        "候选项": deepcopy(candidates),
        **extra,
    }


def _write_db(directory: Path, rows):
    db_path = directory / "detections.db"
    init_db(str(db_path))
    upsert_detections_bulk(
        str(db_path),
        [(path.stem, path.name, data) for path, data in rows],
    )
    return db_path


def _write_photo(directory: Path, name: str, boxes, **extra):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(b"test-media")
    data = {
        "检测框": boxes,
        "sequence_completed": True,
        "width": 200,
        "height": 150,
        **extra,
    }
    return path, data


def _request(
    model,
    source: Path,
    observation_id: str,
    action: str,
    *,
    species_name=None,
    bbox=None,
    previous_bbox=None,
    operation_id="op",
):
    return SimpleNamespace(
        input_path=str(source.parent),
        file_path=str(source),
        classification_model_path=str(model),
        observation_id=observation_id,
        action=action,
        species_name=species_name,
        bbox=bbox,
        previous_bbox=previous_bbox,
        feedback_operation_id=operation_id,
    )


def _raw_row(db_path: Path, filename: str):
    with closing(sqlite3.connect(str(db_path))) as conn:
        row = conn.execute(
            "SELECT d.detection_json,v.is_validated FROM detections d "
            "LEFT JOIN validation v ON v.image_filename=d.image_filename "
            "WHERE d.image_filename=?",
            (filename,),
        ).fetchone()
    return row[0], row[1]


def _model_evidence(candidates):
    return [
        {key: value for key, value in candidate.items() if key != "observation_id"}
        if isinstance(candidate, dict)
        else candidate
        for candidate in candidates
    ]


def test_single_empty_restore_snapshot_round_trip_and_no_auto_learning(
    model,
    tmp_path,
    monkeypatch,
):
    directory = tmp_path / "camera"
    original_box = _box(
        "中亚兔",
        (10, 20, 80, 90),
        candidates=[
            {"name": "中亚兔", "within_score": 0.82, "ridge_score": 0.61},
            {"name": "赤狐", "within_score": 0.31, "ridge_score": 0.22},
        ],
    )
    other_box = _box("赤狐", (90, 20, 150, 90))
    source, data = _write_photo(directory, "IMAG1121.JPG", [original_box, other_box])
    original_candidates = deepcopy(original_box["候选项"])
    db_path = _write_db(directory, [(source, data)])
    observation_id = make_dinov3_observation_id(source, 0, original_box["边界框"])

    apply_dinov3_box_feedback(
        _request(model, source, observation_id, "empty", operation_id="empty-1")
    )
    stored = get_detection(str(db_path), source.stem)
    empty_box = stored["检测框"][0]
    assert empty_box["物种"] == "空"
    assert empty_box["feedback_status"] == "confirmed"
    assert empty_box["empty_review_version"] == 2
    assert empty_box["empty_feedback_original"]["species"] == "中亚兔"
    assert _model_evidence(empty_box["候选项"]) == original_candidates
    assert empty_box["候选项"][0]["observation_id"] == observation_id
    assert stored["检测框"][1] == other_box

    stage_calls = []
    schedule_calls = []
    monkeypatch.setattr(learning, "stage_feedback", lambda *a, **k: stage_calls.append(a))
    monkeypatch.setattr(learning, "schedule_learning", lambda *a, **k: schedule_calls.append(a))
    result = apply_dinov3_box_feedback(
        _request(
            model,
            source,
            observation_id,
            "restore",
            previous_bbox=original_box["边界框"],
            operation_id="restore-1",
        )
    )
    assert stage_calls == []
    assert schedule_calls == []
    restored_box = result["item"].detection_data["检测框"][0]
    assert restored_box["物种"] == "中亚兔"
    assert restored_box["feedback_status"] == "confirmed"
    assert restored_box["label_source"] == "box_annotation"
    assert restored_box["learning_eligible"] is False
    assert restored_box["learning_excluded"] is False
    assert restored_box["false_positive_protected"] is True
    assert restored_box["边界框"] == [10.0, 20.0, 80.0, 90.0]
    assert _model_evidence(restored_box["候选项"]) == original_candidates
    assert "empty_feedback_original" not in restored_box
    assert "empty_review_version" not in restored_box
    assert result["item"].detection_data["检测框"][1] == other_box

    reverted = revert_dinov3_feedback_operation(
        SimpleNamespace(
            classification_model_path=str(model),
            feedback_operation_id="restore-1",
        )
    )
    undone_box = reverted["item"].detection_data["检测框"][0]
    assert undone_box["物种"] == "空"
    assert undone_box["feedback_status"] == "confirmed"
    assert undone_box["empty_review_version"] == 2
    assert undone_box["empty_feedback_original"]["species"] == "中亚兔"
    assert "false_positive_protected" not in undone_box


def test_restore_uses_journal_and_keeps_latest_geometry_and_manual_count(
    model,
    tmp_path,
):
    directory = tmp_path / "camera"
    first_box = _box("中亚兔", (10, 20, 80, 90))
    other_box = _box("赤狐", (90, 20, 150, 90))
    source, data = _write_photo(directory, "IMAG1121.JPG", [first_box, other_box])
    db_path = _write_db(directory, [(source, data)])
    observation_id = make_dinov3_observation_id(source, 0, first_box["边界框"])

    apply_dinov3_box_feedback(
        _request(model, source, observation_id, "empty", operation_id="empty-journal")
    )
    moved = apply_dinov3_box_feedback(
        _request(
            model,
            source,
            observation_id,
            "geometry",
            bbox=[15, 18, 95, 105],
            previous_bbox=[10, 20, 80, 90],
            operation_id="geometry-after-empty",
        )
    )
    assert moved["item"].detection_data["检测框"][0]["边界框"] == [15.0, 18.0, 95.0, 105.0]

    current = get_detection(str(db_path), source.stem)
    current["检测框"][0].pop("empty_feedback_original", None)
    current["检测框"][0].pop("empty_review_version", None)
    annotation = {
        "source": "human",
        "species": "赤狐,中亚兔",
        "count": "1,1",
        "operation_id": "whole-image",
    }
    current["image_annotation"] = deepcopy(annotation)
    current["物种名称"] = "赤狐,中亚兔"
    current["物种数量"] = "1,1"
    current["最低置信度"] = "人工校验"
    _write_db(directory, [(source, current)])

    result = apply_dinov3_box_feedback(
        _request(
            model,
            source,
            observation_id,
            "restore",
            previous_bbox=[15, 18, 95, 105],
            operation_id="restore-journal",
        )
    )
    detection_data = result["item"].detection_data
    restored = detection_data["检测框"][0]
    assert restored["物种"] == "中亚兔"
    assert restored["边界框"] == [15.0, 18.0, 95.0, 105.0]
    assert _model_evidence(restored["候选项"]) == first_box["候选项"]
    assert detection_data["检测框"][1] == other_box
    assert detection_data["image_annotation"] == annotation
    assert detection_data["物种名称"] == "赤狐,中亚兔"
    assert detection_data["物种数量"] == "1,1"

    reverted = revert_dinov3_feedback_operation(
        SimpleNamespace(
            classification_model_path=str(model),
            feedback_operation_id="restore-journal",
        )
    )
    undone = reverted["item"].detection_data
    assert undone["检测框"][0]["物种"] == "空"
    assert undone["检测框"][0]["边界框"] == [15.0, 18.0, 95.0, 105.0]
    assert undone["image_annotation"] == annotation
    assert undone["物种数量"] == "1,1"


def test_restore_prefers_single_whole_image_species_and_keeps_manual_count(
    model,
    tmp_path,
):
    directory = tmp_path / "camera"
    empty_box = _box(
        "空",
        (10, 20, 80, 90),
        best="中亚兔",
        candidates=[{"name": "空", "within_score": 0.8, "ridge_score": 0.6}],
        feedback_status="confirmed",
        label_source="box_annotation",
    )
    other_box = _box("赤狐", (90, 20, 150, 90))
    annotation = {
        "source": "human",
        "species": "中亚兔",
        "count": "2",
        "operation_id": "whole",
    }
    source, data = _write_photo(
        directory,
        "IMAG1121.JPG",
        [empty_box, other_box],
        image_annotation=deepcopy(annotation),
        物种名称="中亚兔",
        物种数量="2",
        最低置信度="人工校验",
    )
    _write_db(directory, [(source, data)])
    observation_id = make_dinov3_observation_id(source, 0, empty_box["边界框"])

    result = apply_dinov3_box_feedback(
        _request(
            model,
            source,
            observation_id,
            "restore",
            previous_bbox=empty_box["边界框"],
            operation_id="restore-whole",
        )
    )
    detection_data = result["item"].detection_data
    assert detection_data["检测框"][0]["物种"] == "中亚兔"
    assert detection_data["检测框"][1] == other_box
    assert detection_data["image_annotation"] == annotation
    assert detection_data["物种名称"] == "中亚兔"
    assert detection_data["物种数量"] == "2"
    assert detection_data["最低置信度"] == "人工校验"


def test_restore_preserves_summary_confirmed_in_validation_table_only(model, tmp_path):
    directory = tmp_path / "legacy"
    box = _box("空", (10, 20, 80, 90), feedback_status="confirmed", label_source="box_annotation")
    source, data = _write_photo(directory, "old.jpg", [box], 物种名称="中亚兔", 物种数量="3")
    db = _write_db(directory, [(source, data)])
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("INSERT OR REPLACE INTO validation(image_filename,is_validated) VALUES(?,1)",
                     (source.name,))
    identity = make_dinov3_observation_id(source, 0, box["边界框"])
    apply_dinov3_box_feedback(_request(model, source, identity, "restore", previous_bbox=box["边界框"]))
    record = get_detection(str(db), source.stem)
    assert record["检测框"][0]["物种"] == "中亚兔"
    assert record["物种数量"] == "3"
    assert record.get("最低置信度") == data.get("最低置信度")


def test_whole_image_state_only_marks_explicit_empty(model, tmp_path):
    assert box_restore.whole_image_state(
        {"image_annotation": {"source": "human", "species": "空", "count": "1"}}
    ).is_empty is True
    assert box_restore.whole_image_state(
        {"image_annotation": {"source": "human", "species": "中亚兔", "count": "0"}}
    ).is_empty is True
    unknown = box_restore.whole_image_state(
        {"image_annotation": {"source": "human", "species": "Unknown", "count": "1"}}
    )
    assert unknown.is_empty is False and unknown.single_species is None
    missing = box_restore.whole_image_state(
        {"image_annotation": {"source": "human", "species": "", "count": "1"}}
    )
    assert missing.is_empty is False and missing.single_species is None
    legacy_unknown = box_restore.whole_image_state(
        {"最低置信度": "人工校验", "物种名称": "未知"}
    )
    assert legacy_unknown.is_empty is False and legacy_unknown.single_species is None
    single = box_restore.whole_image_state(
        {"image_annotation": {"source": "human", "species": "中亚兔", "count": "1"}}
    )
    assert single.is_empty is False and single.single_species == "中亚兔"


def test_restore_reads_false_positive_batches_history_and_rejects_neighbor_guess(
    model,
    tmp_path,
):
    directory = tmp_path / "camera"
    original_box = _box(
        "中亚兔",
        (10, 20, 80, 90),
        candidates=[{"name": "中亚兔", "within_score": 0.85, "ridge_score": 0.65}],
    )
    other_box = _box("赤狐", (90, 20, 150, 90))
    source, original_data = _write_photo(
        directory,
        "IMAG1121.JPG",
        [original_box, other_box],
        image_annotation={"source": "human", "species": "赤狐", "count": "1"},
        物种名称="赤狐",
        物种数量="1",
    )
    empty_box = deepcopy(original_box)
    empty_box.update(
        物种="空",
        feedback_status="confirmed",
        label_source="box_annotation",
        observation_id=make_dinov3_observation_id(source, 0, original_box["边界框"]),
        learning_eligible=False,
        learning_excluded=False,
    )
    annotation = {
        "source": "human",
        "species": "赤狐,中亚兔",
        "count": "1,1",
        "operation_id": "renamed-later",
    }
    current_data = {
        "检测框": [empty_box, other_box],
        "sequence_completed": True,
        "width": 200,
        "height": 150,
        "image_annotation": deepcopy(annotation),
        "物种名称": "赤狐,中亚兔",
        "物种数量": "1,1",
        "最低置信度": "人工校验",
    }
    db_path = _write_db(directory, [(source, current_data)])
    with closing(learning._connect()) as conn:
        review._journal(conn)
        conn.execute(
            "INSERT INTO false_positive_batches VALUES(?,?,?,?)",
            (
                "fp:legacy",
                str(directory),
                str(model),
                json.dumps(
                    [(source.name, json.dumps(original_data, ensure_ascii=False), "old-revision")],
                    ensure_ascii=False,
                ),
            ),
        )
        conn.commit()

    result = apply_dinov3_box_feedback(
        _request(
            model,
            source,
            empty_box["observation_id"],
            "restore",
            previous_bbox=empty_box["边界框"],
            operation_id="restore-batch-history",
        )
    )
    detection_data = result["item"].detection_data
    assert detection_data["检测框"][0]["物种"] == "中亚兔"
    assert detection_data["检测框"][0]["候选项"] == original_box["候选项"]
    assert detection_data["检测框"][1] == other_box
    assert detection_data["image_annotation"] == annotation
    assert detection_data["物种数量"] == "1,1"
    assert get_detection(str(db_path), source.stem)["检测框"][0]["物种"] == "中亚兔"

    second = tmp_path / "second"
    lonely_empty = _box(
        "空",
        (10, 20, 80, 90),
        best="未知",
        candidates=[{"name": "Unknown", "within_score": 0.2}],
        feedback_status="confirmed",
        label_source="box_annotation",
    )
    neighbor = _box("赤狐", (90, 20, 150, 90))
    second_source, second_data = _write_photo(
        second,
        "no-history.JPG",
        [lonely_empty, neighbor],
    )
    second_db = _write_db(second, [(second_source, second_data)])
    second_id = make_dinov3_observation_id(second_source, 0, lonely_empty["边界框"])
    before = get_detection(str(second_db), second_source.stem)
    with pytest.raises(ValueError, match="species_name"):
        apply_dinov3_box_feedback(
            _request(
                model,
                second_source,
                second_id,
                "restore",
                previous_bbox=lonely_empty["边界框"],
                operation_id="restore-no-history",
            )
        )
    assert get_detection(str(second_db), second_source.stem) == before
    with pytest.raises(ValueError, match="有效物种"):
        apply_dinov3_box_feedback(
            _request(
                model,
                second_source,
                second_id,
                "restore",
                species_name="空",
                previous_bbox=lonely_empty["边界框"],
                operation_id="restore-invalid-species",
            )
        )
    manual = apply_dinov3_box_feedback(
        _request(
            model,
            second_source,
            second_id,
            "restore",
            species_name="中亚兔",
            previous_bbox=lonely_empty["边界框"],
            operation_id="restore-manual",
        )
    )
    assert manual["item"].detection_data["检测框"][0]["物种"] == "中亚兔"
    assert manual["item"].detection_data["检测框"][1]["物种"] == "赤狐"
    assert manual["item"].detection_data["检测框"][0]["候选项"] == lonely_empty["候选项"]


def test_batch_review_marks_version_2_and_restore_composes_with_existing_undo(
    model,
    tmp_path,
):
    directory = tmp_path / "camera"
    first_box = _box("中亚兔", (10, 20, 80, 90))
    other_box = _box("赤狐", (90, 20, 150, 90))
    source, data = _write_photo(directory, "IMAG1121.JPG", [first_box, other_box])
    db_path = _write_db(directory, [(source, data)])
    observation_id = make_dinov3_observation_id(source, 0, first_box["边界框"])
    raw, flag = _raw_row(db_path, source.name)
    proposal = review.Proposal(
        created=time.monotonic(),
        camera=directory,
        root=directory,
        model=str(model),
        burst_id=None,
        entries={observation_id: (source, 0, review._fingerprint(source, raw, flag))},
        frames=None,
    )
    review._proposals["test-batch-restore"] = proposal
    applied = review.apply_review(
        SimpleNamespace(review_id="test-batch-restore", observation_ids=[observation_id])
    )
    after_batch = get_detection(str(db_path), source.stem)
    marked = after_batch["检测框"][0]
    assert marked["物种"] == "空"
    assert marked["empty_review_version"] == 2
    assert marked["empty_feedback_original"]["species"] == "中亚兔"
    assert marked["empty_feedback_original"]["operation_id"] == applied["operation_id"]
    assert after_batch["检测框"][1] == other_box

    restored = apply_dinov3_box_feedback(
        _request(
            model,
            source,
            observation_id,
            "restore",
            previous_bbox=first_box["边界框"],
            operation_id="restore-after-batch",
        )
    )
    restored_box = restored["item"].detection_data["检测框"][0]
    assert restored_box["物种"] == "中亚兔"
    assert restored_box["false_positive_protected"] is True
    assert "empty_review_version" not in restored_box
    assert restored["item"].detection_data["检测框"][1] == other_box

    revert_dinov3_feedback_operation(
        SimpleNamespace(
            classification_model_path=str(model),
            feedback_operation_id="restore-after-batch",
        )
    )
    undo_batch = revert_dinov3_feedback_operation(
        SimpleNamespace(
            classification_model_path=str(model),
            feedback_operation_id=applied["operation_id"],
        )
    )
    assert undo_batch["restored_count"] == 1
    final = get_detection(str(db_path), source.stem)
    assert final["检测框"][0]["物种"] == "中亚兔"
    assert "empty_review_version" not in final["检测框"][0]
    assert "empty_feedback_original" not in final["检测框"][0]


def test_restore_rejects_stale_geometry_wrong_state_and_empty_whole_image(
    model,
    tmp_path,
):
    directory = tmp_path / "camera"
    empty_box = _box(
        "空",
        (10, 20, 80, 90),
        feedback_status="confirmed",
        label_source="box_annotation",
    )
    source, data = _write_photo(directory, "IMAG1121.JPG", [empty_box])
    db_path = _write_db(directory, [(source, data)])
    observation_id = make_dinov3_observation_id(source, 0, empty_box["边界框"])

    with pytest.raises(ValueError, match="previous_bbox"):
        apply_dinov3_box_feedback(
            _request(model, source, observation_id, "restore", operation_id="missing-bbox")
        )
    with pytest.raises(ValueError, match="stale"):
        apply_dinov3_box_feedback(
            _request(
                model,
                source,
                observation_id,
                "restore",
                previous_bbox=[11, 20, 80, 90],
                operation_id="stale-bbox",
            )
        )
    with pytest.raises(ValueError, match="degenerate"):
        apply_dinov3_box_feedback(
            _request(
                model,
                source,
                observation_id,
                "restore",
                previous_bbox=[10, 20, 10, 90],
                operation_id="degenerate-bbox",
            )
        )

    whole_empty = get_detection(str(db_path), source.stem)
    whole_empty["image_annotation"] = {
        "source": "human",
        "species": "空",
        "count": "1",
        "operation_id": "whole-empty",
    }
    whole_empty["物种名称"] = "空"
    whole_empty["物种数量"] = "1"
    _write_db(directory, [(source, whole_empty)])
    with pytest.raises(ValueError, match="整图"):
        apply_dinov3_box_feedback(
            _request(
                model,
                source,
                observation_id,
                "restore",
                species_name="中亚兔",
                previous_bbox=empty_box["边界框"],
                operation_id="whole-empty-reject",
            )
        )

    already_valid = get_detection(str(db_path), source.stem)
    already_valid.pop("image_annotation", None)
    already_valid["检测框"][0]["物种"] = "中亚兔"
    _write_db(directory, [(source, already_valid)])
    with pytest.raises(ValueError, match="已标空"):
        apply_dinov3_box_feedback(
            _request(
                model,
                source,
                observation_id,
                "restore",
                previous_bbox=empty_box["边界框"],
                operation_id="not-empty-reject",
            )
        )

    unconfirmed = get_detection(str(db_path), source.stem)
    unconfirmed["检测框"][0]["物种"] = "空"
    unconfirmed["检测框"][0]["feedback_status"] = "unverified"
    _write_db(directory, [(source, unconfirmed)])
    with pytest.raises(ValueError, match="已确认"):
        apply_dinov3_box_feedback(
            _request(
                model,
                source,
                observation_id,
                "restore",
                previous_bbox=empty_box["边界框"],
                operation_id="unconfirmed-reject",
            )
        )
