"""Local refresh must agree with a fresh scan, including old rule removals."""
from contextlib import closing
import csv
from pathlib import Path
import sqlite3

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from system.backend import preview_changes as delta, services, services_legacy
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

    def track(directory, check):
        visited.append(directory)
        return original(directory, check)

    monkeypatch.setattr(delta.storage, "media_stamps", track)
    for i in range(3):
        mark_empty(camera, i)
    saved = snapshot(db)
    diff = changes(preview_client, folder.parent, [edited, edited], [sibling / edited.name])
    assert set(visited) == {folder}
    assert snapshot(db) == saved
    assert set(diff) == {edited, *(p for p, _ in rows[3:])}
    assert diff[rows[3][0]]["detection_boxes"][0]["false_positive"]["exclude"]
    post(client, BASE + "box", dict(seed(camera, 2), action="restore",
         previous_bbox=seed(camera, 2)["bbox"], species_name="赤狐", feedback_operation_id="restore"))
    cleared = changes(preview_client, folder, [edited], diff)
    assert set(cleared) == set(diff)
    assert all("false_positive" not in box for row in cleared.values() for box in row["detection_boxes"])
    complete = make_preview_media_items(services)(str(folder))
    assert {Path(x.path): x.model_dump(mode="json") for x in complete if Path(x.path) in diff} == cleared
    post(client, BASE + "revert", dict(classification_model_path=model, feedback_operation_id="restore"))
    # Recreated rules may be assigned a new display number on undo.
    reinstated = changes(preview_client, folder, [edited])
    assert reinstated.keys() == diff.keys()
    complete = make_preview_media_items(services)(str(folder))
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
    prior = make_preview_media_items(services)(str(folder))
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
    original = services_legacy.load_media_indexes

    def interleave(*args, **kwargs):
        result = original(*args, **kwargs)
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("INSERT OR REPLACE INTO validation VALUES('img0.jpg', 1)")
        return result

    monkeypatch.setattr(services_legacy, "load_media_indexes", interleave)
    target = tmp_path / "review.csv"
    with pytest.raises(RuntimeError, match="标注发生变化"):
        services.export_validation_data(ValidationExportRequest(
            input_path=str(folder), output_path=str(target)))
    assert not target.exists()
