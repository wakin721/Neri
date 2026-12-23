"""Whole-image human counts and crop learning must remain distinct."""
from system.backend import preview_service
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from system.backend import services
from system.backend.dinov3_image_feedback import prepare_image_feedback
from system.backend import dinov3_learning as learning
from system.backend.models import (
    ValidationBatchMarkRequest, ValidationExportRequest, ValidationMarkRequest,
)
from system.dinov3.observation_support import (
    apply_dinov3_box_feedback, make_dinov3_observation_id, _confirmed_empty_feedback,
)
from system.confidence import dinov3_final_species
from tests.test_dinov3_box_explanation_and_feedback import deployed as box_deployed, _box, _write_image, _write_detection_db
from tests.test_dinov3_deployment import deployed
from tests.test_dinov3_learning import ready, loaded


@pytest.fixture(autouse=True)
def isolate_workers(monkeypatch):
    monkeypatch.setattr(learning, "schedule_learning", lambda *args: None)
    import system.training
    monkeypatch.setattr(system.training, "get_queue", lambda: SimpleNamespace(
        enqueue_many_async=lambda values: None, enqueue_async=lambda *args, **kwargs: None))


def data(species="C", count="4", boxes=2):
    return {"物种名称": species, "物种数量": count, "最低置信度": "人工校验",
            "sequence_completed": True, "检测框": [_box("Unknown", accepted=False, bbox=(10+i*60, 10, 70+i*60, 80)) for i in range(boxes)]}


@pytest.mark.parametrize("species,count,box_count,status,learned", [
    ("C", "4", 2, "eligible", 2), ("C", "2", 2, "eligible", 2),
    ("C", "1", 2, "count_exceeded", 0), ("C,D", "1,1", 2, "multiple_species", 0),
    ("C、D", "2", 2, "multiple_species", 0), ("C", "4", 0, "no_boxes", 0),
    ("C", "", 2, "invalid_count", 0), ("C", "-1", 2, "invalid_count", 0),
    ("Unknown", "4", 2, "unknown_species", 0), ("C", "0", 2, "empty", 0),
])
def test_bulk_admission_table(tmp_path, species, count, box_count, status, learned):
    original = data(species, count, box_count)
    result = deepcopy(original)
    staged = prepare_image_feedback(result, tmp_path/"photo.jpg", "update", "bulk")
    assert result["learning_feedback"]["status"] == status
    assert sum(action == "update" for box, action in staged) == learned
    assert result["物种数量"] == count
    if status in {"eligible", "count_exceeded", "invalid_count"}:
        assert all(b["物种"] == species for b in result["检测框"])
    if status == "count_exceeded":
        assert all(b["feedback_status"] == "image_label" and b["learning_eligible"] is False for b in result["检测框"])
        assert all(dinov3_final_species(b) == "C" for b in result["检测框"])
    if status == "multiple_species":
        assert all(b["物种"] == "Unknown" for b in result["检测框"])
    assert original == data(species, count, box_count)


def test_video_feedback_deduplicates_boxes_by_track_and_stages_one_representative(tmp_path):
    result = data("C", "1", 0)
    result["检测框"] = [
        _box("Unknown", accepted=False, bbox=(10, 10, 70, 80),
             frame_index=10, timestamp=.4, track_id="video:animal:7", 置信度=.55),
        _box("Unknown", accepted=False, bbox=(12, 11, 72, 81),
             frame_index=20, timestamp=.8, track_id="video:animal:7", 置信度=.91),
        _box("Unknown", accepted=False, bbox=(13, 12, 73, 82),
             frame_index=30, timestamp=1.2, track_id="video:animal:7", 置信度=.72),
    ]

    staged = prepare_image_feedback(result, tmp_path / "clip.mov", "update", "video")

    assert result["learning_feedback"] == {
        "status": "eligible",
        "box_count": 1,
        "manual_count": 1,
        "learning_count": 1,
        "message": "已按人工单物种标注更新检测框，符合数量条件的裁图将自动学习。",
    }
    assert len(staged) == 1
    representative, action = staged[0]
    assert action == "update"
    assert representative["frame_index"] == 20
    assert representative["learning_eligible"] is True
    assert sum(box["learning_eligible"] is True for box in result["检测框"]) == 1


def test_video_learning_crop_reads_the_selected_frame(tmp_path):
    import cv2
    import numpy as np

    source = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(
        str(source),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (64, 48),
    )
    try:
        for value in (20, 180):
            writer.write(np.full((48, 64, 3), value, dtype=np.uint8))
    finally:
        writer.release()

    crop, sample_id, source_digest = learning._load_crop({
        "file_path": str(source),
        "bbox": [8, 8, 40, 40],
        "frame_index": 1,
        "size": source.stat().st_size,
        "mtime_ns": source.stat().st_mtime_ns,
    })

    assert crop.size > 0
    assert crop.shape[-1] == 3
    assert sample_id
    assert source_digest
    assert float(crop.mean()) > 100


def test_bulk_opt_out_and_false_positive_are_not_added_back(tmp_path):
    result = data(count="2", boxes=3)
    result["检测框"][0].update(物种="空", feedback_status="confirmed", label_source="box_annotation")
    staged = prepare_image_feedback(result, tmp_path/"photo.jpg", "update", "bulk")
    assert result["learning_feedback"]["box_count"] == 2
    assert sum(action == "update" for _, action in staged) == 2
    assert result["检测框"][0]["物种"] == "空"


def test_unverify_then_confirm_again_can_learn(tmp_path):
    result = data()
    prepare_image_feedback(result, tmp_path/"photo.jpg", "update", "first")
    prepare_image_feedback(result, tmp_path/"photo.jpg", "unverified", "undo")
    assert "image_annotation" not in result
    assert all(b["物种"] == "Unknown" for b in result["检测框"])
    result.update(物种名称="C", 物种数量="4", 最低置信度="人工校验")
    assert all(action == "update" for _, action in prepare_image_feedback(result, tmp_path/"photo.jpg", "update", "again"))


def test_multi_species_retracts_inferred_labels(tmp_path):
    result = data()
    prepare_image_feedback(result, tmp_path/"photo.jpg", "update", "first")
    result.update(物种名称="C,D", 物种数量="1,3")
    staged = prepare_image_feedback(result, tmp_path/"photo.jpg", "update", "multi")
    assert all(action == "unverified" for _, action in staged)
    assert all(b["物种"] == "Unknown" for b in result["检测框"])
    assert result["物种数量"] == "1,3"


def test_invalid_crop_never_enters_bulk_learning(tmp_path):
    result = data()
    result["检测框"][0]["边界框"] = [1, 1, 1, 5]
    staged = prepare_image_feedback(result, tmp_path/"photo.jpg", "update", "invalid")
    assert result["learning_feedback"]["status"] == "invalid_boxes"
    assert all(action == "unverified" for _, action in staged)


def test_explicit_box_opt_out_survives_bulk_label(tmp_path):
    result = data()
    result["检测框"][0]["learning_excluded"] = True
    result["检测框"][0]["label_source"] = "box_annotation"
    staged = prepare_image_feedback(result, tmp_path/"photo.jpg", "update", "bulk")
    assert sum(action == "update" for _, action in staged) == 1
    assert result["检测框"][0]["learning_eligible"] is False


def test_learning_opt_out_does_not_reduce_detection_count_for_admission(tmp_path):
    result = data(count="1", boxes=2)
    result["检测框"][0]["learning_excluded"] = True
    result["检测框"][0]["label_source"] = "box_annotation"
    staged = prepare_image_feedback(result, tmp_path/"photo.jpg", "update", "bulk")
    assert result["learning_feedback"]["box_count"] == 2
    assert result["learning_feedback"]["status"] == "count_exceeded"
    assert all(action == "unverified" for _, action in staged)


def _photo(tmp_path):
    source = tmp_path/"photo.jpg"
    _write_image(source, 130)
    _write_detection_db(tmp_path, [(source, data("A", "2"))])
    return source


def _mark(manifest, source, species, count, operation="bulk", action="update"):
    return services.mark_validation_item(ValidationMarkRequest(input_path=str(source.parent), file_path=str(source),
        classification_model_path=None if manifest is None else str(manifest),
        species_name=species, species_count=count,
        feedback_operation_id=operation, action=action))


def _reject_learning(monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail("unselected model must not trigger learning")

    monkeypatch.setattr(learning, "stage_feedback", reject)
    monkeypatch.setattr(learning, "reconcile_image_samples", reject)
    monkeypatch.setattr(learning, "schedule_learning", reject)


@pytest.mark.parametrize("model_path", [None, "", "   "])
def test_no_model_image_mark_empty_undo_and_export_use_non_learning_labels(tmp_path, monkeypatch, model_path):
    from ast import literal_eval

    import pandas as pd

    _reject_learning(monkeypatch)
    source = _photo(tmp_path)

    marked = _mark(model_path, source, "C", "4")
    data = marked.detection_data
    assert (data["物种名称"], data["物种数量"]) == ("C", "4")
    assert data["image_annotation"] == {
        "species": "C", "count": "4", "source": "human", "operation_id": "bulk",
    }
    assert "learning_feedback" not in data
    for box in data["检测框"]:
        assert (box["物种"], box["feedback_status"], box["label_source"], box["learning_eligible"]) == (
            "C", "image_label", "image_annotation", False,
        )
        assert box["image_annotation_original"]["物种"] == "Unknown"
        assert box["候选项"][0]["name"] == "A"

    exported = services.export_validation_data(ValidationExportRequest(
        input_path=str(tmp_path), output_path=str(tmp_path / "no-model.csv"), file_format="csv",
        columns_to_export=["物种名称", "物种数量", "检测框"],
    ))
    rows = pd.read_csv(exported.output_path, dtype=str, keep_default_na=False)
    boxes = literal_eval(rows.pop("检测框").iloc[0])
    assert rows.to_dict("records") == [{"物种名称": "C", "物种数量": "4"}]
    assert [box["物种"] for box in boxes] == ["C", "C"]

    emptied = _mark(model_path, source, None, None, operation="empty", action="empty")
    data = emptied.detection_data
    assert (data["物种名称"], data["物种数量"]) == ("空", "空")
    assert data["image_annotation"]["species"] == "空"
    assert "learning_feedback" not in data
    assert all(
        (box["物种"], box["feedback_status"], box["label_source"], box["learning_eligible"]) == (
            "空", "confirmed", "image_annotation", False,
        )
        for box in data["检测框"]
    )

    undone = _mark(model_path, source, None, None, operation="undo", action="unverified")
    data = undone.detection_data
    assert "image_annotation" not in data
    assert "learning_feedback" not in data
    assert [(box["物种"], box.get("feedback_status")) for box in data["检测框"]] == [
        ("Unknown", None), ("Unknown", None),
    ]
    assert all(box["learning_eligible"] is False for box in data["检测框"])


def test_no_model_batch_leaves_yolo_and_summary_only_records_untouched(tmp_path, monkeypatch):
    _reject_learning(monkeypatch)
    joint = _photo(tmp_path)
    yolo = tmp_path / "yolo.jpg"
    _write_image(yolo, 80)
    summary = tmp_path / "summary.jpg"
    _write_image(summary, 110)
    _write_detection_db(tmp_path, [
        (joint, data("A", "2")),
        (yolo, {
            "物种名称": "A", "物种数量": "1",
            "检测框": [{"物种": "A", "置信度": 0.8, "边界框": [10, 10, 80, 80]}],
        }),
        (summary, {"物种名称": "A", "物种数量": "3"}),
    ])

    results = services.mark_validation_items(ValidationBatchMarkRequest(
        input_path=str(tmp_path), file_paths=[str(joint), str(yolo), str(summary)],
        classification_model_path="", action="update", species_name="C", species_count="4",
        feedback_operation_id="batch-no-model",
    ))
    joint_item, yolo_item, summary_item = results
    assert joint_item.detection_data["image_annotation"]["operation_id"] == "batch-no-model"
    assert all(
        (box["物种"], box["feedback_status"], box["learning_eligible"]) == ("C", "image_label", False)
        for box in joint_item.detection_data["检测框"]
    )
    assert "learning_feedback" not in joint_item.detection_data

    yolo_data = yolo_item.detection_data
    assert (yolo_data["物种名称"], yolo_data["物种数量"]) == ("C", "4")
    assert yolo_data["检测框"][0]["物种"] == "A"
    assert "image_annotation" not in yolo_data
    assert "learning_feedback" not in yolo_data

    summary_data = summary_item.detection_data
    assert (summary_data["物种名称"], summary_data["物种数量"]) == ("C", "4")
    assert "检测框" not in summary_data
    assert "image_annotation" not in summary_data
    assert "learning_feedback" not in summary_data


def test_no_model_keeps_existing_image_count_and_box_annotation(tmp_path, monkeypatch):
    _reject_learning(monkeypatch)
    source = tmp_path / "reviewed.jpg"
    _write_image(source)
    payload = data("C", "4")
    original = deepcopy(payload["检测框"][1])
    payload["检测框"][0].update(
        物种="空", feedback_status="confirmed", label_source="box_annotation",
        learning_excluded=True,
    )
    payload["检测框"][1].update(
        物种="C", feedback_status="image_label", label_source="image_annotation",
        learning_eligible=False, image_annotation_original=original,
    )
    payload["image_annotation"] = {
        "species": "C", "count": "4", "source": "human", "operation_id": "earlier",
    }
    _write_detection_db(tmp_path, [(source, payload)])

    updated = _mark(None, source, None, None, operation="reapply")
    reviewed = updated.detection_data
    assert (reviewed["物种名称"], reviewed["物种数量"]) == ("C", "4")
    assert reviewed["image_annotation"]["count"] == "4"
    assert "learning_feedback" not in reviewed
    first, second = reviewed["检测框"]
    assert (first["物种"], first["feedback_status"], first["label_source"]) == (
        "空", "confirmed", "box_annotation",
    )
    assert (second["物种"], second["feedback_status"],
            second["label_source"], second["learning_eligible"]) == (
        "C", "image_label", "image_annotation", False,
    )
    assert second["image_annotation_original"]["物种"] == "Unknown"


def _frozen_photo(tmp_path, recipe, *, legacy=False):
    source = tmp_path / "photo.jpg"
    _write_image(source)
    result = data("中亚兔", "1")
    if not legacy:
        result.pop("最低置信度")
        result.update(物种名称="赤狐", 物种数量="1")
    result["检测框"] = [
        _box("赤狐", best="赤狐", inference_recipe=recipe),
        _box("空", best="中亚兔", bbox=(90, 10, 120, 80), inference_recipe=recipe,
             feedback_status="confirmed", label_source="box_annotation"),
    ]
    _write_detection_db(tmp_path, [(source, result)])
    return source


@pytest.mark.parametrize("recipe", ["tgef", "dual_evidence_c1"])
def test_frozen_image_label_excludes_empty_and_keeps_prediction(tmp_path, monkeypatch, recipe):
    manifest = tmp_path / "fixed.neri.json"
    manifest.write_text(json.dumps(dict(backend="dinov3", head_type=recipe, inference_recipe=recipe)))
    source = _frozen_photo(tmp_path, recipe)
    def reject_learning(*args, **kwargs):
        pytest.fail("frozen model cannot learn")

    monkeypatch.setattr(learning, "stage_feedback", reject_learning)
    monkeypatch.setattr(learning, "reconcile_image_samples", reject_learning)
    marked = _mark(manifest, source, "中亚兔", "1")
    for item in (marked, preview_service._reload_validation_item(source, tmp_path)):
        first, excluded = item.detection_data["检测框"]
        assert (first["物种"], first["feedback_status"], first["learning_eligible"]) == ("中亚兔", "image_label", False)
        assert first["候选项"][0]["name"] == "赤狐"
        assert (excluded["物种"], excluded["label_source"]) == ("空", "box_annotation")
        assert item.detection_data["image_annotation"]["count"] == "1"
        assert "learning_feedback" not in item.detection_data
    undone = _mark(manifest, source, None, None, action="unverified")
    assert "image_annotation" not in undone.detection_data
    assert undone.detection_data["检测框"][0]["物种"] == "赤狐"
    assert undone.detection_data["检测框"][1]["feedback_status"] == "confirmed"


def test_tgef_mark_then_exclude_exports_only_reviewed_rabbit(tmp_path, monkeypatch):
    from ast import literal_eval

    import pandas as pd
    from PIL import Image
    from system import data_processor

    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(data_processor, "resource_path", lambda _: str(tmp_path / "missing.db"))
    manifest = tmp_path / "fixed.neri.json"
    manifest.write_text(json.dumps(dict(backend="dinov3", head_type="tgef", inference_recipe="tgef")))
    source = tmp_path / "photo.jpg"
    exif = Image.Exif()
    exif[36867] = "2026:12:08 19:39:37"
    with Image.new("RGB", (160, 120)) as image:
        image.save(source, exif=exif)
    _write_detection_db(tmp_path, [(source, {
        "sequence_completed": True, "物种名称": "赤狐,中亚兔", "物种数量": "1,1",
        "检测框": [_box("赤狐", best="赤狐", inference_recipe="tgef"),
                   _box("中亚兔", best="中亚兔", bbox=(90, 10, 120, 80), inference_recipe="tgef")],
    })])
    marked = _mark(manifest, source, "中亚兔", "1")
    item = apply_dinov3_box_feedback(SimpleNamespace(
        input_path=str(tmp_path), file_path=str(source), classification_model_path=str(manifest),
        observation_id=marked.detection_boxes[1]["observation_id"], action="empty",
        species_name=None, feedback_operation_id="exclude",
    ))["item"]
    assert [box["species"] for box in item.detection_boxes] == ["中亚兔", "空"]
    assert data_processor.select_image_detections(item.detection_data, {"global": 1})[0] == {"中亚兔": 1}
    for fmt, suffix, read in [("csv", "csv", pd.read_csv), ("excel", "xlsx", pd.read_excel)]:
        result = services.export_validation_data(ValidationExportRequest(
            input_path=str(tmp_path), output_path=str(tmp_path / f"result.{suffix}"), file_format=fmt,
            columns_to_export=["物种名称", "物种数量", "独立探测首只", "检测框"],
        ))
        rows = read(result.output_path, dtype=str, keep_default_na=False)
        boxes = literal_eval(rows.pop("检测框").iloc[0])
        assert [(b["物种"], b["边界框"]) for b in boxes] == [("中亚兔", [10, 10, 80, 80])]
        assert rows.to_dict("records") == [{"物种名称": "中亚兔", "物种数量": "1", "独立探测首只": "1"}]


def test_legacy_tgef_image_label_is_visible_on_reload(tmp_path):
    source = _frozen_photo(tmp_path, "tgef", legacy=True)
    item = preview_service._reload_validation_item(source, tmp_path)
    assert [(b["species"], b.get("feedback_status")) for b in item.detection_boxes] == [
        ("中亚兔", "image_label"), ("空", "confirmed"),
    ]
    assert item.detection_boxes[0]["predicted_species"] == "赤狐"


def test_image_count_survives_per_box_feedback(box_deployed, tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path/"state"))
    source = _photo(tmp_path)
    marked = _mark(box_deployed, source, "C", "4")
    assert learning.learning_status(box_deployed)["pending_count"] == 2
    raw_box = marked.detection_data["检测框"][0]
    result = apply_dinov3_box_feedback(SimpleNamespace(input_path=str(tmp_path), file_path=str(source),
        classification_model_path=str(box_deployed), observation_id=raw_box["observation_id"],
        action="empty", species_name=None, feedback_operation_id="exclude"))
    assert result["item"].detection_data["物种数量"] == "4"
    assert result["item"].detection_data["物种名称"] == "C"
    assert learning.learning_status(box_deployed)["pending_count"] == 1
    assert not _confirmed_empty_feedback({"image_annotation": {"source":"human", "species":"C", "count":"4"},
        "检测框": [{"物种":"空", "feedback_status":"confirmed"}]})


@pytest.mark.parametrize("redetected_empty", [False, True])
def test_smaller_manual_count_withdraws_already_learned_image_crops(ready, tmp_path, redetected_empty):
    manifest, *_ = ready
    source = _photo(tmp_path)
    _mark(manifest, source, "C", "4")
    learning.update_model(manifest)
    assert "C" in loaded(manifest).classes
    assert learning.learning_status(manifest)["learned_count"] > 0
    if redetected_empty:
        _write_detection_db(tmp_path, [(source, data("C", "0", boxes=0))])
    count = "0" if redetected_empty else "1"
    changed = _mark(manifest, source, "C", count, "correct-count")
    assert changed.detection_data["物种数量"] == count
    assert changed.detection_data["learning_feedback"]["status"] == ("empty" if redetected_empty else "count_exceeded")
    learning.update_model(manifest)
    assert learning.learning_status(manifest)["learned_count"] == 0
    assert set(loaded(manifest).classes) == {"A", "B"}


def test_batch_rules_are_applied_per_photo_not_to_combined_counts(box_deployed, tmp_path, monkeypatch):
    from system.backend.models import ValidationBatchMarkRequest
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path/"state"))
    a = _photo(tmp_path)
    b = tmp_path/"other.jpg"
    _write_image(b)
    _write_detection_db(tmp_path, [(b, data("A", "1", boxes=1))])
    results = services.mark_validation_items(ValidationBatchMarkRequest(input_path=str(tmp_path), file_paths=[str(a),str(b)],
        classification_model_path=str(box_deployed), action="update", species_name="C", species_count="1", feedback_operation_id="batch"))
    assert [r.detection_data["learning_feedback"]["status"] for r in results] == ["count_exceeded", "eligible"]
    assert learning.learning_status(box_deployed)["species_counts"] == {"C":1}
