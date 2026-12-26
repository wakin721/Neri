"""Local refresh must agree with a fresh scan, including old rule removals."""
from system.backend import export_service
from system.backend import preview_service
from contextlib import closing
import csv
from pathlib import Path
import sqlite3

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from system.backend import preview_changes as delta, services, export_service
from system.backend.models import ValidationExportRequest
from system.backend.preview_fast import make_preview_media_items
from tests.test_false_positive_workflow import BASE, FP, camera, post, seed, select, snapshot


@pytest.fixture
def preview_client():
    app = FastAPI()
    app.include_router(delta.router)
    with TestClient(app) as client:
        yield client


def changes(client, root, paths, previous=()):
    result = post(client, "/api/preview/changes", {
        "input_path": str(root),
        "paths": list(map(str, paths)),
        "marked_paths": list(map(str, previous)),
    })
    return {Path(row["path"]): row for row in result["items"]}


def mark_empty(camera, index):
    return post(camera[0], BASE + "box", dict(
        seed(camera, index), action="empty", feedback_operation_id=f"empty-{index}",
    ))


def test_preview_publishes_saved_detections_before_camera_matching(camera, monkeypatch):
    from system.backend.main_core import app
    from system.backend import false_positive_match

    _, folder, _, rows, db = camera
    for i in range(3):
        mark_empty(camera, i)
    before = snapshot(db)
    original = false_positive_match.evaluate_camera
    calls = []

    def track(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(false_positive_match, "evaluate_camera", track)
    with TestClient(app) as client:
        base = client.get("/api/preview", params={
            "input_path": str(folder), "scan_id": "fast-read", "defer_false_positives": True,
        })
        assert base.status_code == 200
        assert base.headers["x-neri-deferred-memory"] == "1"
        assert len(base.json()) == len(rows)
        assert all("false_positive" not in b for item in base.json() for b in item["detection_boxes"])
        assert any(b.get("feedback_status") == "confirmed" for item in base.json()
                   for b in item["detection_boxes"])
        edited = client.post("/api/preview/changes", json={
            "input_path": str(folder), "paths": [str(rows[0][0])], "defer_false_positives": True,
        })
        assert edited.status_code == 200 and len(edited.json()["items"]) == 1
        updated = edited.json()["items"][0]
        baseline = next(item for item in base.json() if item["path"] == updated["path"])
        assert "检测框" not in updated["detection_data"]
        assert updated["detection_boxes"] == baseline["detection_boxes"]
        assert updated["review_status"] == baseline["review_status"]
        assert calls == []
        memory = client.post("/api/preview/memory", json={
            "input_path": str(folder), "scan_id": "memory-check",
        })
        assert memory.status_code == 200, memory.text
        assert calls == [True]
        markers = {Path(v["path"]): v["detection_boxes"] for v in memory.json()}
        assert set(markers) == {path for path, _ in rows[3:]}
        assert markers[rows[3][0]][0]["false_positive"]["exclude"]
        assert snapshot(db) == before


def test_camera_comparison_cancels_before_publishing(camera, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from time import monotonic, sleep
    from system.backend import preview_memory

    _, folder, _, _, _ = camera
    started = Event()

    def blocking(records, flags, *, cancelled, progress, **kwargs):
        progress(1, len(records))
        started.set()
        end = monotonic() + 5
        while not cancelled() and monotonic() < end:
            sleep(.005)
        return records

    monkeypatch.setattr(preview_memory, "annotate_records", blocking)
    app = FastAPI()
    app.include_router(preview_memory.router)
    token = {"scan_id": "cancel-camera"}
    with TestClient(app) as client, ThreadPoolExecutor(1) as pool:
        future = pool.submit(client.post, "/api/preview/memory",
                             json=dict(token, input_path=str(folder)))
        assert started.wait(2)
        status = client.get("/api/preview/progress", params=token).json()
        assert status["stage"] == "matching" and status["processed"] == 1
        assert client.delete("/api/preview/progress", params=token).status_code == 204
        assert future.result(timeout=2).status_code == 409


def test_delta_is_camera_local_and_clears_previous_matches(camera, preview_client, monkeypatch):
    client, folder, model, rows, db = camera
    edited = rows[2][0]
    sibling = folder.parent / "sibling"
    nested = folder / "nested"
    for other in [sibling, nested]:
        other.mkdir()
        (other / edited.name).write_bytes(b"same filename")
    visited = []
    original = delta.storage.media_stamps

    def track(directory, check, **kwargs):
        visited.append(directory)
        return original(directory, check, **kwargs)

    monkeypatch.setattr(delta.storage, "media_stamps", track)
    for i in range(3):
        mark_empty(camera, i)
    saved = snapshot(db)
    diff = changes(preview_client, folder.parent, [edited, edited], [sibling / edited.name])
    assert set(visited) == {folder}
    assert snapshot(db) == saved
    assert set(diff) == {edited, *(p for p, _ in rows[3:])}
    assert diff[rows[3][0]]["detection_boxes"][0]["false_positive"]["exclude"]
    assert all("检测框" not in row["detection_data"] for row in diff.values())
    post(client, BASE + "box", dict(seed(camera, 2), action="restore",
         previous_bbox=seed(camera, 2)["bbox"], species_name="赤狐", feedback_operation_id="restore"))
    cleared = changes(preview_client, folder, [edited], diff)
    assert set(cleared) == set(diff)
    assert all("false_positive" not in box for row in cleared.values() for box in row["detection_boxes"])
    complete = make_preview_media_items(preview_service)(str(folder), compact_detection_data=True)
    assert {Path(x.path): x.model_dump(mode="json") for x in complete if Path(x.path) in diff} == cleared
    post(client, BASE + "revert", dict(classification_model_path=model, feedback_operation_id="restore"))
    # Recreated rules may be assigned a new display number on undo.
    reinstated = changes(preview_client, folder, [edited])
    assert reinstated.keys() == diff.keys()
    complete = make_preview_media_items(preview_service)(str(folder), compact_detection_data=True)
    assert {Path(x.path): x.model_dump(mode="json") for x in complete if Path(x.path) in diff} == reinstated


def test_delta_batch_undo_returns_changed_paths(camera, preview_client):
    client, folder, model, _, db = camera
    before = snapshot(db)
    applied = post(client, FP + "apply", select(camera))
    delta_items = changes(preview_client, folder, applied["paths"])
    assert len(delta_items) == 2
    assert all(row["detection_boxes"][0]["species"] == "空" for row in delta_items.values())
    reverted = post(client, BASE + "revert", dict(classification_model_path=model,
                    feedback_operation_id=applied["operation_id"]))
    assert sorted(reverted["paths"]) == sorted(applied["paths"])
    items = changes(preview_client, folder, reverted["paths"])
    assert items.keys() == delta_items.keys()
    assert all(row["detection_boxes"][0]["species"] == "赤狐" for row in items.values())
    assert snapshot(db) == before


def test_delta_rejects_foreign_or_missing_files(camera, preview_client):
    _, folder, _, rows, _ = camera
    for path in [folder.parent / "other.jpg", folder / "missing.jpg", folder / "detections.db"]:
        result = preview_client.post("/api/preview/changes",
                                     json={"input_path": str(folder), "paths": [str(path)]})
        assert result.status_code == 400
    assert changes(preview_client, folder, [rows[0][0]]).keys() == {rows[0][0]}


def test_export_rechecks_disk_when_delta_is_still_pending(camera, tmp_path):
    client, folder, model, rows, _ = camera
    for i in range(3):
        mark_empty(camera, i)
    prior = make_preview_media_items(preview_service)(str(folder))
    assert any(b.get("false_positive") for x in prior for b in x.detection_boxes)
    post(client, BASE + "revert", dict(classification_model_path=model, feedback_operation_id="empty-2"))
    path = rows[3][0]
    result = services.export_validation_data(ValidationExportRequest(
        input_path=str(folder), output_path=str(tmp_path / "review.csv"),
        columns_to_export=["文件名", "物种名称"], delete_empty_photos=True,
        empty_photo_paths=[str(path)]))
    with open(result.output_path, encoding="utf-8-sig", newline="") as stream:
        table = {r["文件名"]: r["物种名称"] for r in csv.DictReader(stream)}
    assert table[path.name] == "赤狐" and path.is_file()
    assert result.excluded_box_count == result.deleted_empty_photo_count == 0


def test_export_rejects_concurrent_annotation_write(camera, monkeypatch, tmp_path):
    _, folder, _, _, db = camera
    original = export_service.load_media_indexes

    def interleave(*args, **kwargs):
        result = original(*args, **kwargs)
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("INSERT OR REPLACE INTO validation VALUES('img0.jpg', 1)")
        return result

    monkeypatch.setattr(export_service, "load_media_indexes", interleave)
    target = tmp_path / "review.csv"
    with pytest.raises(RuntimeError, match="标注发生变化"):
        services.export_validation_data(ValidationExportRequest(
            input_path=str(folder), output_path=str(target)))
    assert not target.exists()
