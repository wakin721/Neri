"""Automatic false-positive exclusions in validation exports."""
from __future__ import annotations
from system.backend import validation_service
from system.backend import export_service

from ast import literal_eval
from contextlib import closing
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import sqlite3
import sys
from types import ModuleType

import pandas as pd
import pytest

from system import data_processor
from system.backend import job_manager as legacy
from system.backend.models import (
    DinoV3BoxFeedbackRequest,
    ValidationExportRequest,
    ValidationExportResponse,
)


EXPORT_TIME = datetime(2026, 11, 13, 12, 0)


def make_box(species: str, confidence: float | None, **updates):
    return {
        "物种": species,
        "置信度": confidence,
        "边界框": [0, 0, 8, 8],
        **updates,
    }


def false_positive(level: str, *, exclude: bool, rule_id: str = "rule-1"):
    return {
        "level": level,
        "rule_id": rule_id,
        "events": 3,
        "score": 0.97,
        "reason": "连拍与机位复核命中",
        "exclude": exclude,
    }


@pytest.fixture
def export_context(tmp_path, monkeypatch):
    root = tmp_path / "media"
    root.mkdir()
    monkeypatch.setattr(
        data_processor, "resource_path", lambda _: str(tmp_path / "missing.db"),
    )
    monkeypatch.setattr(
        data_processor, "_resolve_confidence_settings", lambda values: dict(values or {}),
    )
    monkeypatch.setattr(
        export_service,
        "_build_export_metadata",
        lambda path: {
            "文件名": path.name,
            "格式": path.suffix.lstrip(".").upper(),
            "拍摄日期": "2026-11-13",
            "拍摄时间": "12:00:00",
            "拍摄日期对象": EXPORT_TIME,
        },
    )

    def create(relative: str, payload: dict | None = None, *, validated: bool | None = None) -> Path:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
        if payload is not None:
            validation_service._persist_validation_updates([(path, payload, validated)], root)
        return path.resolve()

    return root, create


def install_annotator(monkeypatch, markers: dict[Path, dict[int, dict]] | None = None):
    calls: list[dict] = []
    markers = markers or {}

    def annotate_records(records, validated, *, for_export=False):
        calls.append({
            "records": deepcopy(records),
            "validated": set(validated),
            "for_export": for_export,
        })
        output = {path: deepcopy(data) for path, data in records.items()}
        for path, boxes_to_mark in markers.items():
            boxes = output[path].get("检测框")
            if not isinstance(boxes, list):
                continue
            for index, marker in boxes_to_mark.items():
                boxes[index] = {**boxes[index], "false_positive": dict(marker)}
        return output

    module = sys.modules.get("system.backend.false_positive")
    if module is None:
        module = ModuleType("system.backend.false_positive")
        monkeypatch.setitem(sys.modules, "system.backend.false_positive", module)
        import system.backend as backend_package

        monkeypatch.setattr(backend_package, "false_positive", module, raising=False)
    monkeypatch.setattr(module, "annotate_records", annotate_records, raising=False)
    return calls


def export(root: Path, *, file_format: str = "csv", **kwargs):
    return export_service.export_validation_data(ValidationExportRequest(
        input_path=str(root), file_format=file_format, **kwargs,
    ))


def read_table(path: str | Path, file_format: str) -> list[dict]:
    if file_format == "csv":
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    else:
        frame = pd.read_excel(path, dtype=str, keep_default_na=False)
    return frame.to_dict("records")


def stored_detection(path: Path) -> dict:
    with closing(sqlite3.connect(path.parent / "detections.db")) as connection:
        row = connection.execute(
            "SELECT detection_json FROM detections WHERE image_filename=?",
            (path.name,),
        ).fetchone()
    return json.loads(row[0])


@pytest.mark.parametrize("file_format", ["csv", "excel"])
def test_default_csv_and_excel_and_optional_box_column_apply_same_exclusions(
    export_context, monkeypatch, file_format,
):
    root, create = export_context
    payload = {
        "物种名称": "fox,cat,bird",
        "物种数量": "2,1,1",
        "检测框": [
            make_box("fox", 0.95),
            make_box("fox", 0.85),
            make_box("cat", 0.9),
            make_box("bird", 0.8),
            make_box(
                "空", 0.9, feedback_status="confirmed",
                label_source="box_annotation", learning_eligible=False,
            ),
        ],
    }
    source = create("camera/photo.jpg", payload, validated=True)
    calls = install_annotator(monkeypatch, {
        source: {
            0: false_positive("high", exclude=True, rule_id="high-excluded"),
            1: false_positive("high", exclude=False, rule_id="kept-high"),
            2: false_positive("suspect", exclude=True, rule_id="suspect"),
        },
    })

    default_response = export(
        root, file_format=file_format, confidence_settings={"global": 0.25},
    )
    default_row = read_table(default_response.output_path, file_format)[0]
    assert default_row["物种名称"] == "fox,cat,bird"
    assert default_row["物种数量"] == "1,1,1"
    assert float(default_row["最低置信度"]) == pytest.approx(0.8)
    assert "检测框" not in default_row
    assert (default_response.excluded_box_count, default_response.excluded_file_count) == (1, 1)
    assert calls[0]["for_export"] is True
    assert set(calls[0]["records"]) == {source}
    assert calls[0]["validated"] == {source}
    assert "false_positive" not in calls[0]["records"][source]["检测框"][0]

    box_response = export(
        root,
        file_format=file_format,
        confidence_settings={"global": 0.25},
        columns_to_export=["物种名称", "物种数量", "检测框"],
    )
    assert (box_response.excluded_box_count, box_response.excluded_file_count) == (1, 1)
    box_row = read_table(box_response.output_path, file_format)[0]
    boxes = box_row["检测框"]
    if isinstance(boxes, str):
        boxes = literal_eval(boxes)
    assert [box["物种"] for box in boxes] == ["fox", "cat", "bird"]
    assert boxes[0]["false_positive"]["level"] == "high"
    assert boxes[0]["false_positive"]["exclude"] is False
    assert boxes[1]["false_positive"]["level"] == "suspect"
    assert "false_positive" not in boxes[2]


def test_only_real_auto_exclusions_count_and_source_database_stays_unchanged(
    export_context, monkeypatch,
):
    root, create = export_context
    effective_payload = {
        "检测框": [
            make_box("fox", 0.9),
            make_box("cat", 0.9),
            make_box("bird", 0.9),
            make_box("fox", 0.1),
            make_box("空", 0.9, feedback_status="confirmed"),
        ],
    }
    effective = create("camera/effective.jpg", effective_payload, validated=True)
    suspect_only = create(
        "camera/suspect.jpg",
        {"检测框": [make_box("dog", 0.9)]},
    )
    auto_empty = create(
        "camera/auto_empty.jpg",
        {"检测框": [make_box("fox", 0.9)]},
        validated=False,
    )
    manual_empty = create(
        "camera/manual_empty.jpg",
        {"检测框": [make_box("空", 0.9, feedback_status="confirmed")]},
    )
    low_confidence = create(
        "camera/low_confidence.jpg",
        {"检测框": [make_box("cat", 0.1)]},
    )
    invalid_exclude = create(
        "camera/invalid_exclude.jpg",
        {"检测框": [make_box("bird", 0.9)]},
    )

    calls = install_annotator(monkeypatch, {
        effective: {
            0: false_positive("high", exclude=True, rule_id="effective"),
            1: false_positive("high", exclude=False, rule_id="keep-high"),
            2: false_positive("suspect", exclude=True, rule_id="suspect"),
            3: false_positive("high", exclude=True, rule_id="low-confidence"),
            4: false_positive("high", exclude=True, rule_id="manual-empty"),
        },
        suspect_only: {0: false_positive("suspect", exclude=True)},
        auto_empty: {0: false_positive("high", exclude=True)},
        low_confidence: {0: false_positive("high", exclude=True)},
        invalid_exclude: {0: {**false_positive("high", exclude=True), "exclude": 1}},
    })

    response = export(root, confidence_settings={"global": 0.25})
    rows = {row["文件名"]: row for row in read_table(response.output_path, "csv")}

    assert (response.excluded_box_count, response.excluded_file_count) == (2, 2)
    assert calls[0]["validated"] == {effective}
    assert (rows["effective.jpg"]["物种名称"], rows["effective.jpg"]["物种数量"]) == (
        "cat,bird", "1,1",
    )
    assert float(rows["effective.jpg"]["最低置信度"]) == pytest.approx(0.9)
    assert (rows["suspect.jpg"]["物种名称"], rows["suspect.jpg"]["物种数量"]) == ("dog", "1")
    assert (rows["auto_empty.jpg"]["物种名称"], rows["auto_empty.jpg"]["物种数量"]) == ("空", "空")
    assert rows["auto_empty.jpg"]["独立探测首只"] == ""
    assert (rows["manual_empty.jpg"]["物种名称"], rows["manual_empty.jpg"]["物种数量"]) == ("空", "空")
    assert (rows["low_confidence.jpg"]["物种名称"], rows["low_confidence.jpg"]["物种数量"]) == ("空", "空")
    assert (rows["invalid_exclude.jpg"]["物种名称"], rows["invalid_exclude.jpg"]["物种数量"]) == ("bird", "1")
    assert stored_detection(effective) == effective_payload
    assert stored_detection(auto_empty) == {"检测框": [make_box("fox", 0.9)]}


def test_auto_emptied_photo_is_protected_but_existing_empty_rules_still_delete(
    export_context, monkeypatch,
):
    root, create = export_context
    auto_empty = create(
        "camera/auto.jpg",
        {"检测框": [make_box("fox", 0.9)]},
    )
    manual_empty = create(
        "camera/manual.jpg",
        {"检测框": [make_box("空", 0.9, feedback_status="confirmed")]},
    )
    low_confidence = create(
        "camera/low.jpg",
        {"检测框": [make_box("cat", 0.1)]},
    )
    install_annotator(monkeypatch, {
        auto_empty: {0: false_positive("high", exclude=True)},
        low_confidence: {0: false_positive("high", exclude=True)},
    })

    response = export(
        root,
        output_path=str(root / "result.csv"),
        confidence_settings={"global": 0.25},
        delete_empty_photos=True,
        empty_photo_paths=[str(auto_empty), str(manual_empty), str(low_confidence)],
    )

    assert (response.excluded_box_count, response.excluded_file_count) == (1, 1)
    assert response.deleted_empty_photo_count == 2
    assert response.empty_photo_delete_failed_count == 0
    assert auto_empty.exists()
    assert not manual_empty.exists()
    assert not low_confidence.exists()


def test_conflicts_and_old_batch_risks_survive_stale_delete_requests(export_context, monkeypatch):
    root, create = export_context
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(root.parent))
    box = make_box("空", 0.9, feedback_status="confirmed", label_source="box_annotation",
                   边界框=[10, 20, 50, 80], observation_id="original")
    conflict = create("camera/conflict.jpg", {
        "物种名称": "中亚兔", "物种数量": "1", "最低置信度": "人工校验", "检测框": [box],
        "image_annotation": {"source": "human", "species": "中亚兔", "count": "1"},
    }, validated=True)
    risk = create("camera/risk.jpg", {"物种名称": "空", "检测框": [box]})
    with closing(sqlite3.connect(root.parent / "dinov3_learning.sqlite3")) as db, db:
        db.execute("CREATE TABLE false_positive_batches(camera TEXT,changes TEXT)")
        before = json.dumps({"检测框": [dict(box, 物种="中亚兔")]})
        db.execute("INSERT INTO false_positive_batches VALUES(?,?)",
                   (str(risk.parent), json.dumps([[risk.name, before, "stamp"]])))
    response = export(root, output_path=str(root / "checked.csv"),
                      columns_to_export=["文件名", "物种名称", "物种数量"],
                      delete_empty_photos=True, empty_photo_paths=[str(conflict), str(risk)])
    assert conflict.exists() and risk.exists()
    assert response.deleted_empty_photo_count == 0
    rows = {row["文件名"]: row for row in read_table(response.output_path, "csv")}
    assert rows["conflict.jpg"]["物种名称"] == "中亚兔"
    assert rows["conflict.jpg"]["物种数量"] == "1"
    assert "annotation_review" not in stored_detection(conflict)


def test_manual_image_events_and_favorite_mapping_follow_excluded_detections(
    export_context, monkeypatch,
):
    root, create = export_context
    auto_empty = create(
        "camera/01_auto_empty.jpg",
        {"检测框": [make_box("fox", 0.9)]},
    )
    manual = create(
        "camera/02_manual.jpg",
        {
            "物种名称": "fox",
            "物种数量": "2",
            "最低置信度": "人工校验",
            "image_annotation": {"species": "fox", "count": "2", "source": "human"},
            "检测框": [make_box("fox", 0.9)],
        },
    )
    partial = create(
        "camera/03_partial.jpg",
        {
            "物种名称": "fox,bird",
            "物种数量": "1,1",
            "检测框": [make_box("fox", 0.9), make_box("bird", 0.9)],
        },
    )
    same_bird = create(
        "camera/04_same_bird.jpg",
        {"检测框": [make_box("bird", 0.9), make_box("cat", 0.9)]},
    )
    manual_box = create(
        "camera/05_manual_box.jpg",
        {
            "检测框": [make_box(
                "fox", 0.9, feedback_status="confirmed",
                label_source="box_annotation",
            )],
        },
    )
    install_annotator(monkeypatch, {
        auto_empty: {0: false_positive("high", exclude=True)},
        manual: {0: false_positive("high", exclude=True)},
        partial: {0: false_positive("high", exclude=True)},
        same_bird: {1: false_positive("high", exclude=True)},
        manual_box: {0: false_positive("high", exclude=True)},
    })

    output_path = root / "result.csv"
    response = export(
        root,
        output_path=str(output_path),
        confidence_settings={"global": 0.25},
        export_favorite_photos=True,
        favorite_photo_paths=[str(auto_empty), str(partial), str(manual_box)],
    )
    rows = {
        row["文件名"]: row
        for row in read_table(response.output_path, "csv")
    }

    assert (response.excluded_box_count, response.excluded_file_count) == (4, 4)
    assert [rows[name]["独立探测首只"] for name in sorted(rows)] == ["", "1", "1", "", ""]
    assert (rows["02_manual.jpg"]["物种名称"], rows["02_manual.jpg"]["物种数量"]) == ("fox", "2")
    assert rows["02_manual.jpg"]["最低置信度"] == "人工校验"
    assert (rows["03_partial.jpg"]["物种名称"], rows["03_partial.jpg"]["物种数量"]) == ("bird", "1")
    assert (rows["04_same_bird.jpg"]["物种名称"], rows["04_same_bird.jpg"]["物种数量"]) == ("bird", "1")
    assert (rows["05_manual_box.jpg"]["物种名称"], rows["05_manual_box.jpg"]["最低置信度"]) == (
        "fox", "人工校验",
    )

    favorite_dir = Path(response.favorite_output_dir)
    assert response.favorite_exported_count == 3
    assert (favorite_dir / "空" / auto_empty.name).is_file()
    assert (favorite_dir / "bird" / partial.name).is_file()
    assert (favorite_dir / "fox" / manual_box.name).is_file()
    assert not (favorite_dir / "fox" / auto_empty.name).exists()
    assert not (favorite_dir / "fox、bird" / partial.name).exists()


def test_export_contracts_keep_action_and_false_positive_passthrough():
    response = ValidationExportResponse(
        output_path="result.csv", file_format="csv", exported_count=0,
    )
    assert (response.excluded_box_count, response.excluded_file_count) == (0, 0)

    request = DinoV3BoxFeedbackRequest(
        input_path="camera",
        file_path="camera/photo.jpg",
        classification_model_path="model.neri.json",
        observation_id="dinov3:abc",
        action="keep",
        feedback_operation_id="operation-1",
    )
    assert request.action == "keep"

    marker = false_positive("high", exclude=True)
    boxes = legacy._normalize_detection_boxes({
        "检测框": [{
            **make_box("fox", 0.9),
            "false_positive": marker,
        }, {
            **make_box("cat", 0.9),
            "false_positive": "invalid",
        }],
    })
    assert boxes[0]["false_positive"] == marker
    assert "false_positive" not in boxes[1]
