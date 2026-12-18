"""End-to-end review, projection, export and undo with a real, temporary camera DB."""
from __future__ import annotations

from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3
import time
from unittest.mock import Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from system.backend import services
from system.backend.dino_feedback_api import dino_feedback_router
from system.backend.models import ValidationExportRequest
from system.dinov3.observation_support import make_dinov3_observation_id
from tests.test_dinov3_box_explanation_and_feedback import _box, _write_detection_db

BASE = "/api/dino/feedback/"
FP = BASE + "false-positives/"
_OMIT = object()


@pytest.fixture
def camera(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr("system.training.get_queue", lambda: Mock())
    monkeypatch.setattr("system.backend.dinov3_learning.schedule_learning", lambda *_: None)
    directory = tmp_path / "camera"
    directory.mkdir()
    model = tmp_path / "fixed.neri.json"
    model.write_text(json.dumps({"backend": "dinov3", "head_type": "tgef", "inference_recipe": "tgef"}))
    image = np.random.default_rng(82).integers(30, 225, (240, 320, 3), dtype=np.uint8)
    rows = []
    for index in range(6):
        file = directory / f"img{index}.jpg"
        exif = Image.Exif()
        exif[36867] = f"2026:01:0{index+1} 09:00:00"
        Image.fromarray(image).save(file, exif=exif)
        event = f"camera@2026-01-0{index+1}T09:00:00+00:00"
        boxes = []
        for number, bbox in enumerate(([60, 60, 130, 135], [215, 95, 295, 175])):
            box = _box("赤狐" if number == 0 else "中亚兔", best="赤狐" if number == 0 else "中亚兔",
                       bbox=bbox, inference_recipe="tgef", event_id=event, track_id=f"{event}:{number}",
                       observation_id=make_dinov3_observation_id(file, number, bbox))
            boxes.append(box)
        if index in (3, 5):
            boxes.pop()
        rows.append((file, {"检测框": boxes, "sequence_completed": True,
                            "物种名称": "赤狐" if len(boxes)==1 else "赤狐,中亚兔",
                            "物种数量": "1" if len(boxes)==1 else "1,1",
                            "width": 320, "height": 240,
                            "capture_time": f"2026-01-0{index+1}T09:00:00"}))
    database = _write_detection_db(directory, rows)
    app = FastAPI()
    app.include_router(dino_feedback_router())
    with TestClient(app) as client:
        yield client, directory, str(model), rows, database


def snapshot(db):
    with closing(sqlite3.connect(db)) as conn:
        return dict(conn.execute("SELECT image_filename,detection_json FROM detections"))


def seed(camera, index=0):
    _, directory, model, rows, _ = camera
    file, data = rows[index]
    box = data["检测框"][0]
    return dict(input_path=str(directory), classification_model_path=model, file_path=str(file),
                observation_id=box["observation_id"], bbox=box["边界框"])


def post(client, path, body):
    result = client.post(path, json=body)
    assert result.status_code == 200, result.text[:400]
    return result.json()


def wait_search(client, initial, *, timeout=5.0):
    if initial["state"] != "running":
        return initial
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(FP + "search/" + initial["job_id"])
        assert response.status_code == 200, response.text[:400]
        payload = response.json()
        if payload["state"] != "running":
            return payload
        time.sleep(0.01)
    raise AssertionError("false-positive search did not finish")


def select(camera, scope="camera", indices=(0, 1)):
    client, _, _, rows, _ = camera
    body = dict(seed(camera), scope=scope, burst_paths=[str(p) for p,_ in rows[:3]] if scope=="burst" else [])
    result = post(client, FP+"review", body)
    candidates = result["candidates"]
    assert sum(c["seed"] for c in candidates) == 1
    assert all(c["species"] == "赤狐" for c in candidates)
    if scope=="burst":
        assert all(Path(c["path"]) in [r[0] for r in rows[:3]] for c in candidates)
    ids = [rows[i][1]["检测框"][0]["observation_id"] for i in indices]
    assert set(ids).issubset({c["observation_id"] for c in candidates})
    return {"review_id":result["review_id"],"observation_ids":ids}


@pytest.mark.parametrize("scope", ["burst", "camera"])
def test_review_commit_subset_and_undo(camera,scope):
    client, directory, model, rows, db = camera
    if scope == "burst":
        for _, data in rows[:3]:
            for i, box in enumerate(data["检测框"]):
                box.update(event_id="burst-1", track_id=f"burst-1:{i}")
        _write_detection_db(directory, rows[:3])
    before = snapshot(db)
    selection = select(camera, scope)
    assert snapshot(db)==before
    assert client.post(FP+"apply", json={**selection,"observation_ids":["not-selected"]}).status_code == 400
    applied = post(client, FP+"apply", selection)
    assert applied["count"]==2 and len(applied["paths"])==2
    assert {item["path"] for item in applied["items"]} == set(applied["paths"])
    for item in applied["items"]:
        assert item["species"] == ["中亚兔"]
        assert [b["species"] for b in item["detection_boxes"]] == ["空", "中亚兔"]
        assert item["detection_boxes"][0]["feedback_status"] == "confirmed"
        assert item["detection_data"]["物种数量"] == "1"
    after = snapshot(db)
    for filename in ["img0.jpg","img1.jpg"]:
        data=json.loads(after[filename])
        assert [b["物种"] for b in data["检测框"]] == ["空","中亚兔"]
        assert data["物种名称"]=="中亚兔"
    assert before["img2.jpg"]==after["img2.jpg"]
    assert client.post(FP+"apply",json=selection).status_code==400
    undo=post(client,BASE+"revert",dict(classification_model_path=model,feedback_operation_id=applied["operation_id"]))
    assert undo["restored_count"]==2 and snapshot(db)==before
    assert {item["path"] for item in undo["items"]} == set(applied["paths"])
    for item in undo["items"]:
        assert [b["species"] for b in item["detection_boxes"]] == ["赤狐", "中亚兔"]
        assert "feedback_status" not in item["detection_boxes"][0]


@pytest.mark.parametrize("scope", ["burst", "camera"])
@pytest.mark.parametrize(
    "model_field",
    [
        pytest.param(_OMIT, id="omitted"),
        pytest.param(None, id="none"),
        pytest.param("", id="empty"),
    ],
)
def test_linked_empty_without_model_searches_applies_and_reverts_without_learning(
    camera, monkeypatch, scope, model_field
):
    from system.backend import dinov3_learning as learning
    from system.backend import false_positive_jobs

    client, directory, _, rows, db = camera
    if scope == "burst":
        for _, data in rows[:3]:
            for i, box in enumerate(data["检测框"]):
                box.update(event_id="burst-1", track_id=f"burst-1:{i}")
        _write_detection_db(directory, rows[:3])

    learning_calls = []

    def forbidden_learning(*args, **kwargs):
        learning_calls.append(args)
        raise AssertionError("classification model learning must stay disabled")

    for name in (
        "stage_feedback",
        "schedule_learning",
        "revert_staged_feedback",
        "_is_fixed_dual_evidence",
        "prepare_shared_learning",
        "_load_model",
    ):
        monkeypatch.setattr(learning, name, forbidden_learning)

    body = dict(
        seed(camera),
        scope=scope,
        burst_paths=[str(path) for path, _ in rows[:3]] if scope == "burst" else [],
    )
    if model_field is _OMIT:
        body.pop("classification_model_path")
    else:
        body["classification_model_path"] = model_field

    before = snapshot(db)
    ids = [rows[i][1]["检测框"][0]["observation_id"] for i in (0, 1)]
    manager = false_positive_jobs.FalsePositiveSearchJobs()
    monkeypatch.setattr(false_positive_jobs, "get_job_manager", lambda: manager)
    try:
        searched = wait_search(client, post(client, FP + "search", body))
        assert searched["state"] == "done", searched
        review = post(client, FP + "review", body)
        for result in (searched["result"], review):
            candidates = {candidate["observation_id"]: candidate for candidate in result["candidates"]}
            assert set(ids).issubset(candidates)
            assert all(candidates[identifier]["species"] == "赤狐" for identifier in ids)
            assert sum(candidate["seed"] for candidate in result["candidates"]) == 1

        discarded = client.delete(FP + "review/" + review["review_id"])
        assert discarded.status_code == 200, discarded.text[:400]
        applied = post(
            client,
            FP + "apply",
            {"review_id": searched["result"]["review_id"], "observation_ids": ids},
        )
        assert applied["count"] == 2 and snapshot(db) != before
        after = snapshot(db)
        for identifier, (path, data) in zip(ids, rows[:2]):
            box = json.loads(after[path.name])["检测框"][0]
            assert box["observation_id"] == identifier
            assert box["边界框"] == data["检测框"][0]["边界框"]

        revert_body = {"feedback_operation_id": applied["operation_id"]}
        if model_field is not _OMIT:
            revert_body["classification_model_path"] = model_field
        reverted = post(client, BASE + "revert", revert_body)
        assert reverted["restored_count"] == 2
        assert snapshot(db) == before
    finally:
        manager.close(wait=True)
    assert learning_calls == []


def test_linked_empty_accepts_saved_detector_boxes_without_observations(camera):
    client, directory, _, rows, db = camera
    for _, data in rows[:3]:
        data.clear()
        data["检测框"] = [{"物种": "赤狐", "边界框": [60, 60, 130, 135],
                          "event_id": "burst-1", "track_id": "burst-1:0"}]
    _write_detection_db(directory, rows[:3])
    before = snapshot(db)
    path = rows[0][0]
    first = services.preview_media_item(str(path), str(directory)).detection_boxes[0]
    assert first["edit_id"].startswith("box:")
    review = post(client, FP + "review", {
        "input_path": str(directory), "file_path": str(path),
        "observation_id": first["edit_id"], "bbox": first["bbox"],
        "scope": "burst", "burst_paths": [str(file) for file, _ in rows[:3]],
    })
    ids = [entry["observation_id"] for entry in review["candidates"]]
    assert len(ids) == 3 and all(key.startswith("box:") for key in ids)
    applied = post(client, FP + "apply", {"review_id": review["review_id"], "observation_ids": ids})
    assert applied["count"] == 3
    post(client, BASE + "revert", {"feedback_operation_id": applied["operation_id"]})
    assert snapshot(db) == before


def test_reject_stale_review_and_foreign_directory(camera):
    client, directory, _, rows, db = camera
    proposal = select(camera)
    bad = dict(seed(camera), scope="burst", burst_paths=[str(rows[0][0]), str(directory.parent / "other.jpg")])
    assert client.post(FP+"review",json=bad).status_code==400
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("INSERT OR REPLACE INTO validation VALUES ('img1.jpg',1)")
    before = snapshot(db)
    assert client.post(FP+"apply",json=proposal).status_code==400
    assert snapshot(db)==before


def test_failed_write_and_later_edit_cannot_partially_change_batch(camera,monkeypatch):
    from system.backend import false_positive_review as review
    client, directory, model, rows, db = camera
    selection = select(camera)
    before = snapshot(db)
    original = review._replace
    written = []
    def interrupted(conn, path, raw):
        original(conn, path, raw)
        written.append(path)
        if len(written)==2:
            raise sqlite3.OperationalError("interrupted")
    with monkeypatch.context() as patch:
        patch.setattr(review, "_replace", interrupted)
        assert client.post(FP+"apply",json=selection).status_code==409
    assert len(written)==2 and snapshot(db)==before
    result = post(client, FP+"apply",selection)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE detections SET detection_json=detection_json || ' ' WHERE image_filename='img1.jpg'")
    current = snapshot(db)
    response = client.post(BASE+"revert",json=dict(classification_model_path=model,feedback_operation_id=result["operation_id"]))
    assert response.status_code==400 and snapshot(db)==current


def test_training_queue_follows_batch_and_undo(camera):
    from system.backend import dinov3_learning as learning
    client, directory, _, rows, db = camera
    model = str(directory.parent / "learning.neri.json")
    Path(model).write_text(json.dumps({"backend": "dinov3", "head_type": "ridge_within"}))
    for path, data in rows[:2]:
        learning.stage_feedback(model, directory, path, data["检测框"][0], "correct", "old")
    def sample_count():
        with closing(learning._connect()) as conn:
            return conn.execute("SELECT count(*) FROM samples WHERE model=?", (learning._key(model),)).fetchone()[0]
    assert sample_count()==2
    selection = select((client, directory, model, rows, db))
    result = post(client, FP+"apply",selection)
    assert sample_count()==0
    post(client, BASE+"revert",dict(classification_model_path=model,feedback_operation_id=result["operation_id"]))
    assert sample_count()==2


def test_a_single_burst_cannot_become_a_rule_from_several_model_events(camera):
    client, directory, _, rows, db = camera
    for _, data in rows[:3]:
        data["检测框"][0]["track_id"]="same-track"
    _write_detection_db(directory,rows[:3])
    post(client, FP+"apply",select(camera,"burst",(0,1,2)))
    assert all("false_positive" not in box
               for item in services.preview_media_items(str(directory)) for box in item.detection_boxes)
    assert post(client,FP+"settings",dict(camera_path=str(directory)))["rules"]==[]


def test_paired_video_preview_only_changes_reviewed_frame_and_releases_thumbnail(camera):
    import cv2
    client, directory, model, rows, db = camera
    photo, data = rows[0]
    movie = directory / "clip.avi"
    writer = cv2.VideoWriter(str(movie), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    assert writer.isOpened()
    try:
        writer.write(cv2.imread(str(photo)))
        writer.write(np.zeros((240,320,3),dtype=np.uint8))
    finally:
        writer.release()
    boxes = [
        {**data["检测框"][0], "frame_index":i, "timestamp":i/10,
         "observation_id":make_dinov3_observation_id(movie,i,[60,60,130,135])}
        for i in range(2)
    ]
    _write_detection_db(directory,[(movie, {**data,"检测框":boxes})])
    preview = post(client, FP+"review", {**seed(camera), "scope":"burst", "burst_paths":[str(photo),str(movie)]})
    linked, = [c for c in preview["candidates"] if not c["seed"]]
    assert linked["frame_index"]==0
    frame = Path(linked["preview_path"])
    with Image.open(frame) as thumb:
        assert thumb.size == (320,240)
    result = post(client,FP+"apply",{"review_id":preview["review_id"],"observation_ids":[linked["observation_id"]]})
    assert not frame.exists()
    assert [b["物种"] for b in json.loads(snapshot(db)[movie.name])["检测框"]]==["空","赤狐"]
    post(client,BASE+"revert",dict(classification_model_path=model,feedback_operation_id=result["operation_id"]))
    assert json.loads(snapshot(db)[movie.name])["检测框"]==boxes


def test_associated_review_excludes_other_cameras_and_protected_positives(camera):
    client, directory, model, rows, db = camera
    other = directory.parent / "other-camera"
    other.mkdir()
    local = rows[1][0]
    adjacent = other/local.name
    adjacent.write_bytes(local.read_bytes())
    _write_detection_db(other,[(adjacent,rows[1][1])])
    post(client,BASE+"box",dict(seed(camera,1),action="keep",feedback_operation_id="keep-1"))
    post(client,BASE+"box",dict(seed(camera,2),action="correct",feedback_operation_id="confirm-2"))
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("INSERT OR REPLACE INTO validation VALUES ('img3.jpg',1)")
    preview=post(client,FP+"review",{**seed(camera),"scope":"camera"})
    assert {Path(c["path"]) for c in preview["candidates"]}=={rows[i][0] for i in [0,4,5]}
    assert client.delete(FP+"review/"+preview["review_id"]).status_code==200
    assert client.post(FP+"apply",json={"review_id":preview["review_id"],"observation_ids":[seed(camera)["observation_id"]]}).status_code==400


def test_forgetting_a_rule_also_ignores_the_other_frames_in_each_event(camera):
    client, directory, _, rows, db = camera
    for i, (_,data) in enumerate(rows):
        data["检测框"][0]["event_id"]=f"group-{i//2}"
    _write_detection_db(directory,rows)
    post(client,FP+"apply",select(camera,"camera",tuple(range(6))))
    services.preview_media_items(str(directory))
    settings = dict(camera_path=str(directory))
    rule, = post(client,FP+"settings",settings)["rules"]
    assert rule["events"]==3
    post(client,FP+"settings",{**settings,"forget_rule_ids":[rule["rule_id"]]})
    services.preview_media_items(str(directory))
    assert not post(client,FP+"settings",settings)["rules"]


def test_real_memory_preview_export_keep_and_forget(camera):
    client, directory, model, rows, db = camera
    def preview():
        return {item.filename:item for item in services.preview_media_items(str(directory))}
    for index in range(3):
        post(client, BASE+"box",dict(seed(camera,index),action="empty",feedback_operation_id=f"single{index}"))
        if index == 1:
            assert "false_positive" not in preview()["img3.jpg"].detection_boxes[0]
    saved=snapshot(db)
    items=preview()
    marker=items["img3.jpg"].detection_boxes[0]["false_positive"]
    assert marker["level"]=="high" and marker["exclude"] and marker["events"]==3
    assert "false_positive" not in items["img4.jpg"].detection_boxes[1]
    info=post(client,FP+"settings",dict(camera_path=str(directory)))
    assert info["rules"][0]["rule_id"]==marker["rule_id"]
    auto_paths=[str(rows[3][0]), str(rows[5][0])]
    result=services.export_validation_data(ValidationExportRequest(
        input_path=str(directory), output_path=str(directory / "out.csv"),
        columns_to_export=["文件名","物种名称","物种数量"],delete_empty_photos=True,empty_photo_paths=auto_paths))
    assert result.deleted_empty_photo_count==0 and all(Path(p).is_file() for p in auto_paths)
    with open(result.output_path,encoding="utf-8-sig",newline="") as stream:
        exported={row["文件名"]:row for row in csv.DictReader(stream)}
    assert exported["img3.jpg"]["物种名称"]=="空"
    assert exported["img4.jpg"]["物种名称"]=="中亚兔"
    assert result.excluded_box_count==3 and result.excluded_file_count==3
    assert snapshot(db)==saved
    post(client,FP+"settings",dict(camera_path=str(directory),settings={"export_exclude":False,"show_boxes":False}))
    hidden=preview()["img3.jpg"].detection_boxes[0]["false_positive"]
    assert not hidden["exclude"] and not hidden["show"]
    post(client, BASE+"box",dict(seed(camera,3),action="keep",feedback_operation_id="keep3"))
    assert "false_positive" not in preview()["img3.jpg"].detection_boxes[0]
    post(client,BASE+"revert",dict(classification_model_path=model,feedback_operation_id="keep3"))
    assert "false_positive" in preview()["img3.jpg"].detection_boxes[0]
    post(client,FP+"settings",dict(camera_path=str(directory),forget_rule_ids=[marker["rule_id"]]))
    assert "false_positive" not in preview()["img3.jpg"].detection_boxes[0]
    assert post(client,FP+"settings",dict(camera_path=str(directory)))["rules"]==[]


def test_automatic_history_and_future_when_original_card_is_archived(camera):
    client, directory, model, rows, db = camera
    for index in range(3):
        post(client, BASE+"box",dict(seed(camera,index),action="empty",feedback_operation_id=f"manual{index}"))
    def markers():
        return {item.filename for item in services.preview_media_items(str(directory))
                if any("false_positive" in b for b in item.detection_boxes)}
    assert markers() == {"img3.jpg", "img4.jpg", "img5.jpg"}
    post(client, FP+"settings",dict(camera_path=str(directory),settings={"apply_history":False}))
    assert not markers()
    future = directory/"next.jpg"
    future.write_bytes(rows[3][0].read_bytes())
    _write_detection_db(directory,[(future,dict(rows[3][1], 检测时间="2099-01-01 01:00:00"))])
    assert markers()=={"next.jpg"}
    for file,_ in rows[:3]:
        file.rename(directory.parent/file.name)
    assert markers()=={"next.jpg"}
    post(client, FP+"settings",dict(camera_path=str(directory),settings={"apply_future":False}))
    assert "next.jpg" not in markers()
    post(client, FP+"settings",dict(camera_path=str(directory),settings={"enabled":False}))
    assert not markers()
