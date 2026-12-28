"""Read-only review status reconciliation across preview, feedback, and export."""
from __future__ import annotations
from system.backend import preview_service

from contextlib import closing
from copy import deepcopy
import csv
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from system.backend import services
from system.backend import dinov3_learning as learning
from system.backend.annotation_review import (
    REVIEW_COMPLETE,
    REVIEW_EMPTY,
    REVIEW_PARTIAL,
    REVIEW_PENDING,
    REVIEW_REVIEW,
    review_status,
    with_annotation_review,
)
from system.backend.models import (
    DetectionItem,
    ValidationBatchMarkRequest,
    ValidationExportRequest,
)
from system.detection_db import get_detection, init_db, upsert_detections_bulk
from system.dinov3.observation_support import (
    apply_dinov3_box_feedback,
    make_dinov3_observation_id,
)


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    state = tmp_path / "state"
    state.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(state))
    monkeypatch.setattr("system.training.get_queue", lambda: Mock())
    monkeypatch.setattr(learning, "schedule_learning", lambda *_: None)
    monkeypatch.setattr(learning, "stage_feedback", lambda *args, **kwargs: None)
    monkeypatch.setattr(learning, "revert_staged_feedback", lambda *args, **kwargs: None)
    return state


def make_box(species="fox", bbox=(10, 10, 50, 50), **extra):
    return {
        "物种": species,
        "置信度": 0.9,
        "边界框": list(bbox),
        **extra,
    }


def write_photo(directory: Path, name: str, boxes, **extra):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(b"fixture")
    data = {"检测框": boxes, "sequence_completed": True, **extra}
    return path, data


def write_db(directory: Path, rows):
    db_path = directory / "detections.db"
    init_db(str(db_path))
    upsert_detections_bulk(
        str(db_path),
        [(path.stem, path.name, data) for path, data in rows],
    )
    return db_path


def write_validation(db_path: Path, values: dict[str, bool]):
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.executemany(
            "INSERT OR REPLACE INTO validation(image_filename, is_validated) VALUES(?,?)",
            [(name, int(value)) for name, value in values.items()],
        )


def write_model(tmp_path: Path) -> Path:
    model = tmp_path / "fixed.neri.json"
    model.write_text(
        json.dumps({"backend": "dinov3", "head_type": "tgef", "inference_recipe": "tgef"}),
        encoding="utf-8",
    )
    return model


@pytest.mark.parametrize("video", [False, True])
def test_correct_partial_preserves_box_decisions_and_undo(tmp_path, video):
    camera = tmp_path / "camera"
    boxes = [
        make_box("家羊", feedback_status="confirmed", label_source="scoped_review", accepted=False),
        make_box("家羊", accepted=True),
        make_box("人员", accepted=True, detector_category="person"),
        make_box("空", feedback_status="confirmed", label_source="box_annotation",
                 empty_review_version=2),
    ]
    if video:
        for box in boxes:
            box["frame_index"] = 0
        boxes.append(make_box("家羊", accepted=True, frame_index=100))
    media = write_photo(camera, "sample.mov" if video else "sample.jpg", boxes,
                        物种名称="家羊,人员", 物种数量="2,1", 最低置信度=0.13)
    other = write_photo(camera, "second.jpg", [make_box("赤狐")], 物种名称="赤狐")
    db = write_db(camera, [media, other])
    original = get_detection(str(db), media[0].stem)

    def mark(action):
        return services.mark_validation_items(ValidationBatchMarkRequest(
            input_path=str(camera), file_paths=[str(media[0]), str(other[0])],
            action=action,
        ))

    assert review_status(media[0], original) == REVIEW_PARTIAL
    result = mark("correct")
    assert [item.review_status for item in result] == [REVIEW_COMPLETE, REVIEW_COMPLETE]
    saved = get_detection(str(db), media[0].stem)
    assert saved["检测框"] == original["检测框"]
    assert saved["物种名称"] == "家羊,人员" and saved["物种数量"] == "2,1"
    assert mark("correct")[0].review_status == REVIEW_COMPLETE
    assert get_detection(str(db), media[0].stem) == saved
    assert mark("unverified")[0].review_status == REVIEW_PARTIAL
    assert get_detection(str(db), media[0].stem) == original


@pytest.mark.parametrize("pending", [
    make_box("Unknown", accepted=False),
    make_box("家羊", accepted=False),
    make_box("家羊", false_positive_protected=True),
    make_box("家羊", false_positive={"level": "suspect", "exclude": False}),
])
def test_correct_partial_cannot_confirm_unknown_or_change_other_files(tmp_path, pending):
    camera = tmp_path / "camera"
    first = write_photo(camera, "first.jpg", [make_box("家羊")])
    partial = write_photo(camera, "partial.jpg", [
        make_box("家羊", feedback_status="confirmed", label_source="scoped_review"),
        pending,
    ])
    db = write_db(camera, [first, partial])
    before = [get_detection(str(db), path.stem) for path, _ in (first, partial)]
    with pytest.raises(ValueError, match="审核"):
        services.mark_validation_items(ValidationBatchMarkRequest(
            input_path=str(camera), file_paths=[str(first[0]), str(partial[0])], action="correct",
        ))
    assert [get_detection(str(db), path.stem) for path, _ in (first, partial)] == before


def test_detection_item_exposes_optional_review_status():
    default = DetectionItem(filename="a.jpg", path="a.jpg", file_type="jpg")
    assert default.review_status is None
    pending = DetectionItem(
        filename="a.jpg",
        path="a.jpg",
        file_type="jpg",
        review_status=REVIEW_PENDING,
    )
    assert pending.model_dump(mode="json")["review_status"] == "pending"


def test_whole_image_content_has_priority_and_bare_validated_does_not_override(tmp_path):
    path = tmp_path / "camera" / "photo.jpg"
    unconfirmed = [make_box("fox")]

    assert review_status(
        path,
        {"image_annotation": {"source": "human", "species": "fox", "count": "1"},
         "检测框": unconfirmed},
    ) == REVIEW_COMPLETE
    assert review_status(
        path,
        {"image_annotation": {"source": "human", "species": "空", "count": "0"},
         "检测框": unconfirmed},
    ) == REVIEW_EMPTY
    assert review_status(
        path,
        {"最低置信度": "人工校验", "物种名称": "fox", "物种数量": "1",
         "检测框": unconfirmed},
    ) == REVIEW_COMPLETE
    assert review_status(
        path,
        {"最低置信度": "人工校验", "物种名称": "空", "物种数量": "空",
         "检测框": []},
    ) == REVIEW_EMPTY
    # A legacy validation-table flag alone does not promote empty/no-box media.
    assert review_status(
        path,
        {"物种名称": "空", "物种数量": "空", "检测框": []},
        True,
    ) == REVIEW_PENDING
    assert review_status(
        path,
        {"物种名称": "fox", "物种数量": "1", "检测框": unconfirmed},
        True,
    ) == REVIEW_PENDING


def test_unresolved_whole_image_unknown_is_review_not_complete(tmp_path):
    path = tmp_path / "camera" / "photo.jpg"
    assert review_status(
        path,
        {"image_annotation": {"source": "human", "species": "Unknown", "count": "1"},
         "检测框": []},
    ) == REVIEW_REVIEW


def test_box_confirmations_classify_complete_empty_partial_and_pending(tmp_path):
    path = tmp_path / "camera" / "photo.jpg"
    confirmed_fox = make_box("fox", feedback_status="confirmed", label_source="box_annotation")
    confirmed_cat = make_box("cat", bbox=(60, 10, 90, 50),
                             feedback_status="confirmed", label_source="cluster_review")
    confirmed_empty = make_box("空", bbox=(10, 60, 50, 90),
                               feedback_status="confirmed", label_source="box_annotation")
    model_box = make_box("fox", bbox=(60, 10, 90, 50))
    auto_box = make_box("fox", bbox=(60, 10, 90, 50),
                        false_positive={"level": "high", "exclude": True})
    unknown_confirmed = make_box("Unknown", bbox=(60, 10, 90, 50),
                                 feedback_status="confirmed", label_source="box_annotation")

    assert review_status(path, {"检测框": []}) == REVIEW_PENDING
    assert review_status(path, {"物种名称": "空", "物种数量": "空", "检测框": []}) == REVIEW_PENDING
    assert review_status(path, {"检测框": [model_box, auto_box]}) == REVIEW_PENDING
    assert review_status(path, {"检测框": [unknown_confirmed]}) == REVIEW_PENDING
    assert review_status(path, {"检测框": [confirmed_fox, model_box]}) == REVIEW_PARTIAL
    assert review_status(path, {"检测框": [confirmed_fox, unknown_confirmed]}) == REVIEW_PARTIAL
    assert review_status(path, {"检测框": [confirmed_empty, model_box]}) == REVIEW_PARTIAL
    assert review_status(path, {"检测框": [confirmed_fox, confirmed_cat]}) == REVIEW_COMPLETE
    assert review_status(path, {"检测框": [confirmed_fox, confirmed_empty]}) == REVIEW_COMPLETE
    assert review_status(path, {"检测框": [confirmed_empty, confirmed_empty]}) == REVIEW_EMPTY
    assert review_status(
        path,
        {"检测框": [make_box("空", feedback_status="confirmed",
                             label_source="box_annotation")]},
    ) == REVIEW_EMPTY


@pytest.mark.parametrize("label_source", ["box_annotation", "cluster_review"])
def test_conflicts_take_priority_over_whole_image_and_box_state(tmp_path, label_source):
    path = tmp_path / "camera" / "photo.jpg"
    target_box = make_box(
        "fox",
        feedback_status="confirmed",
        label_source=label_source,
    )
    data = {
        "image_annotation": {"source": "human", "species": "空", "count": "0"},
        "检测框": [target_box],
    }
    assert review_status(path, data) == REVIEW_REVIEW
    assert with_annotation_review(path, data)["annotation_review"]["kind"] == "conflict"

    empty_box = make_box(
        "空",
        feedback_status="confirmed",
        label_source=label_source,
    )
    data = {
        "image_annotation": {"source": "human", "species": "fox", "count": "1"},
        "检测框": [empty_box],
    }
    assert review_status(path, data) == REVIEW_REVIEW
    assert with_annotation_review(path, data)["annotation_review"]["kind"] == "conflict"


def test_legacy_batch_risk_is_review_and_explicit_whole_image_wins(tmp_path, isolated_state):
    camera = tmp_path / "camera"
    path = camera / "photo.jpg"
    original = {"检测框": [make_box("fox")]}
    with closing(sqlite3.connect(isolated_state / "dinov3_learning.sqlite3")) as conn, conn:
        conn.execute("CREATE TABLE false_positive_batches(camera TEXT, changes TEXT)")
        conn.execute(
            "INSERT INTO false_positive_batches VALUES(?,?)",
            (str(camera), json.dumps([[path.name, json.dumps(original), "rev"]])),
        )
    risky = {
        "检测框": [make_box("空", feedback_status="confirmed",
                            label_source="box_annotation")]
    }
    assert review_status(path, risky) == REVIEW_REVIEW
    explicit = {
        **risky,
        "image_annotation": {"source": "human", "species": "空", "count": "0"},
    }
    assert review_status(path, explicit) == REVIEW_EMPTY


def test_preview_full_single_and_reload_agree_without_writing_source(tmp_path):
    camera = tmp_path / "camera"
    complete_path, complete = write_photo(
        camera,
        "complete.jpg",
        [
            make_box("fox", feedback_status="confirmed", label_source="box_annotation"),
            make_box("cat", bbox=(60, 10, 90, 50),
                     feedback_status="confirmed", label_source="cluster_review"),
        ],
    )
    empty_path, empty = write_photo(
        camera,
        "empty.jpg",
        [
            make_box("空", feedback_status="confirmed", label_source="box_annotation"),
            make_box("空", bbox=(60, 10, 90, 50),
                     feedback_status="confirmed", label_source="cluster_review"),
        ],
    )
    partial_path, partial = write_photo(
        camera,
        "partial.jpg",
        [
            make_box("fox", feedback_status="confirmed", label_source="box_annotation"),
            make_box("cat", bbox=(60, 10, 90, 50)),
        ],
    )
    review_path, review = write_photo(
        camera,
        "review.jpg",
        [make_box("空", feedback_status="confirmed", label_source="box_annotation")],
        image_annotation={"source": "human", "species": "fox", "count": "1"},
    )
    pending_path, pending = write_photo(camera, "pending.jpg", [make_box("fox")])
    video_path, video = write_photo(
        camera,
        "clip.mp4",
        [],
        物种名称="空",
        物种数量="空",
        最低置信度=None,
    )
    legacy_path, legacy = write_photo(camera, "legacy.jpg", [make_box("fox")])

    rows = [
        (complete_path, complete),
        (empty_path, empty),
        (partial_path, partial),
        (review_path, review),
        (pending_path, pending),
        (video_path, video),
        (legacy_path, legacy),
    ]
    db_path = write_db(camera, rows)
    write_validation(db_path, {"legacy.jpg": True})
    before = {
        path.name: get_detection(str(db_path), path.stem)
        for path, _ in rows
    }

    expected = {
        complete_path: "complete",
        empty_path: "empty",
        partial_path: "partial",
        review_path: "review",
        pending_path: "pending",
        video_path: "pending",
        legacy_path: "pending",
    }
    full = {Path(item.path): item for item in services.preview_media_items(str(camera))}
    for path, status in expected.items():
        assert full[path].review_status == status
        single = services.preview_media_item(str(path), str(camera))
        assert single.review_status == status
        reloaded = preview_service._reload_validation_item(path, camera)
        assert reloaded.review_status == status
    assert full[legacy_path].validated is True

    after = {
        path.name: get_detection(str(db_path), path.stem)
        for path, _ in rows
    }
    assert after == before
    for path in expected:
        original = before[path.name]
        if "image_annotation" in original:
            assert full[path].detection_data["image_annotation"] == original["image_annotation"]
        if "最低置信度" in original:
            assert full[path].detection_data["最低置信度"] == original["最低置信度"]


def test_feedback_restore_and_undo_keep_review_status_consistent(tmp_path):
    camera = tmp_path / "camera"
    first = make_box("fox", (10, 10, 50, 50))
    second = make_box("cat", (60, 10, 100, 50))
    source, data = write_photo(
        camera,
        "photo.jpg",
        [first, second],
        width=200,
        height=150,
    )
    db_path = write_db(camera, [(source, data)])
    model = write_model(tmp_path)
    first_id = make_dinov3_observation_id(source, 0, first["边界框"])
    second_id = make_dinov3_observation_id(source, 1, second["边界框"])

    def request(observation_id, action, operation_id, **extra):
        return SimpleNamespace(
            input_path=str(camera),
            file_path=str(source),
            classification_model_path=str(model),
            observation_id=observation_id,
            action=action,
            species_name=extra.get("species_name"),
            bbox=extra.get("bbox"),
            previous_bbox=extra.get("previous_bbox"),
            feedback_operation_id=operation_id,
        )

    first_empty = apply_dinov3_box_feedback(
        request(first_id, "empty", "empty-first"),
    )
    assert first_empty["item"].review_status == REVIEW_PARTIAL
    both_empty = apply_dinov3_box_feedback(
        request(second_id, "empty", "empty-second"),
    )
    assert both_empty["item"].review_status == REVIEW_EMPTY
    assert "image_annotation" not in both_empty["item"].detection_data

    restored = apply_dinov3_box_feedback(
        request(
            first_id,
            "restore",
            "restore-first",
            previous_bbox=first["边界框"],
        ),
    )
    restored_item = restored["item"]
    assert restored_item.review_status == REVIEW_COMPLETE
    assert restored_item.detection_data["检测框"][0]["物种"] == "fox"
    assert restored_item.detection_data["检测框"][0]["feedback_status"] == "confirmed"
    assert "image_annotation" not in restored_item.detection_data
    assert restored_item.detection_data.get("最低置信度") == data.get("最低置信度")

    restored_preview = preview_service._reload_validation_item(source, camera)
    assert restored_preview.review_status == REVIEW_COMPLETE
    # Undo the restore via the feedback journal and confirm the empty state returns.
    from system.dinov3.observation_support import revert_dinov3_feedback_operation

    undone = revert_dinov3_feedback_operation(SimpleNamespace(
        classification_model_path=str(model),
        feedback_operation_id="restore-first",
    ))
    assert undone["item"].review_status == REVIEW_EMPTY
    assert get_detection(str(db_path), source.stem)["检测框"][0]["物种"] == "空"


def test_validation_mark_and_export_share_review_status_and_keep_empty_rules(
    tmp_path, monkeypatch,
):
    from system import data_processor
    from system.backend import export_service as legacy

    root = tmp_path / "media"
    camera = root / "camera"
    complete_path, complete_data = write_photo(
        camera,
        "manual.jpg",
        [make_box("fox")],
    )
    manual_empty_path, manual_empty_data = write_photo(
        camera,
        "manual-empty.jpg",
        [make_box("空", feedback_status="confirmed", label_source="box_annotation")],
    )
    auto_path, auto_data = write_photo(camera, "auto-empty.jpg", [make_box("fox")])
    write_db(camera, [
        (complete_path, complete_data),
        (manual_empty_path, manual_empty_data),
        (auto_path, auto_data),
    ])

    updated = services.mark_validation_items(ValidationBatchMarkRequest(
        input_path=str(camera),
        file_paths=[str(complete_path)],
        action="update",
        species_name="fox",
        species_count="1",
    ))
    assert updated[0].review_status == REVIEW_COMPLETE
    assert updated[0].validated is True

    unverified = services.mark_validation_items(ValidationBatchMarkRequest(
        input_path=str(camera),
        file_paths=[str(complete_path)],
        action="unverified",
    ))
    assert unverified[0].review_status == REVIEW_PENDING
    assert unverified[0].validated is None

    services.mark_validation_items(ValidationBatchMarkRequest(
        input_path=str(camera),
        file_paths=[str(complete_path)],
        action="update",
        species_name="fox",
        species_count="1",
    ))

    monkeypatch.setattr(data_processor, "resource_path", lambda _: str(tmp_path / "missing.db"))
    monkeypatch.setattr(
        data_processor,
        "_resolve_confidence_settings",
        lambda values: dict(values or {}),
    )
    monkeypatch.setattr(
        legacy,
        "_build_export_metadata",
        lambda path: {
            "文件名": path.name,
            "格式": path.suffix.lstrip(".").upper(),
            "拍摄日期": "2026-12-17",
            "拍摄时间": "12:00:00",
            "拍摄日期对象": data_processor.datetime(2026, 12, 17, 12, 0),
        },
    )
    from system.backend import false_positive

    def annotate_auto_only(records, validated, *, for_export=False):
        output = {path: deepcopy(data) for path, data in records.items()}
        boxes = output[auto_path].get("检测框", [])
        if boxes:
            boxes[0]["false_positive"] = {
                "level": "high",
                "exclude": True,
                "rule_id": "rule",
                "events": 3,
                "score": 0.99,
            }
        return output

    monkeypatch.setattr(false_positive, "annotate_records", annotate_auto_only)
    result = services.export_validation_data(ValidationExportRequest(
        input_path=str(camera),
        output_path=str(tmp_path / "review.csv"),
        file_format="csv",
        columns_to_export=["文件名", "检测状态", "review_status"],
        confidence_settings={"global": 0.25},
        delete_empty_photos=True,
        empty_photo_paths=[str(manual_empty_path), str(auto_path)],
    ))
    with open(result.output_path, encoding="utf-8-sig", newline="") as stream:
        rows = {row["文件名"]: row for row in csv.DictReader(stream)}
    assert rows["manual.jpg"]["review_status"] == REVIEW_COMPLETE
    assert rows["manual.jpg"]["检测状态"] == "人工校验"
    assert rows["manual-empty.jpg"]["review_status"] == REVIEW_EMPTY
    assert rows["auto-empty.jpg"]["review_status"] == REVIEW_PENDING
    # Existing empty-deletion protection: automatic exclusion protects, manual empty does not.
    assert auto_path.exists()
    assert not manual_empty_path.exists()
    assert result.deleted_empty_photo_count == 1
