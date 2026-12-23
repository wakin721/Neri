"""Tests for manual-annotation preflight inspection and skip_manual_annotations."""
from __future__ import annotations

import json
import csv
import sqlite3
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from system.backend import main_core as core
from system.backend import job_manager as svc
from system.backend.manual_annotations import (
    inspect_manual_annotations,
    is_manually_annotated_record,
    is_whole_file_manual_record,
)
from system.backend.models import CreateJobRequest, DetectionItem, ProcessingOptions
from system.detection_db import get_db_path, init_db, upsert_media_batch


def _seed_camera(cam_dir: Path) -> dict[str, Path]:
    cam_dir.mkdir(parents=True, exist_ok=True)
    names = ["a_validated.jpg", "b_legacy_manual.jpg", "c_img_ann.jpg", "d_box_fb.jpg", "e_unverified.jpg"]
    paths = {}
    for name in names:
        p = cam_dir / name
        p.write_bytes(b"img")
        paths[name] = p

    db = get_db_path(str(cam_dir))
    init_db(db)
    payloads = [
        ("a_validated", "a_validated.jpg", {"物种名称": "鹅喉羚", "检测框": [{"species": "鹅喉羚"}]}),
        (
            "b_legacy_manual",
            "b_legacy_manual.jpg",
            {"物种名称": "中亚兔", "最低置信度": "人工校验", "检测框": [{"species": "中亚兔"}]},
        ),
        (
            "c_img_ann",
            "c_img_ann.jpg",
            {"物种名称": "赤狐", "image_annotation": {"mode": "species"}, "检测框": [{"species": "赤狐"}]},
        ),
        (
            "d_box_fb",
            "d_box_fb.jpg",
            {
                "物种名称": "Unknown",
                "检测框": [
                    {"species": "鹅喉羚", "feedback_status": "confirmed"},
                    {"species": "Unknown", "feedback_status": "unverified"},
                ],
            },
        ),
        (
            "e_unverified",
            "e_unverified.jpg",
            {"物种名称": "Unknown", "检测框": [{"species": "Unknown", "feedback_status": "unverified"}]},
        ),
        # Deleted file should not be counted
        ("z_deleted", "z_deleted.jpg", {"物种名称": "鹅喉羚", "最低置信度": "人工校验", "检测框": []}),
    ]
    validations = [
        ("a_validated.jpg", True),
        ("b_legacy_manual.jpg", False),
        ("c_img_ann.jpg", False),
        ("d_box_fb.jpg", False),
        ("e_unverified.jpg", False),
        ("z_deleted.jpg", True),
    ]
    upsert_media_batch(db, payloads, validations)
    return paths


def test_preflight_counts_and_http_endpoint(tmp_path: Path):
    cam = tmp_path / "cam01"
    _seed_camera(cam)

    summary = inspect_manual_annotations(str(tmp_path))
    assert summary == {
        "has_manual_annotations": True,
        "manual_annotated_count": 4,
        "validated_count": 3,
        "partial_box_manual_count": 1,
        "total_media_files": 5,
        "camera_count": 1,
    }
    assert is_whole_file_manual_record({"最低置信度": "人工校验"}, False) is True
    assert is_manually_annotated_record({"检测框": [{"feedback_status": "unverified"}]}, False) is False
    assert is_manually_annotated_record({"检测框": [{"label_source": "image_annotation"}]}, False) is True

    client = TestClient(core.app)
    resp = client.post("/api/jobs/preflight", json={"input_dir": str(tmp_path)})
    assert resp.status_code == 200
    assert resp.json() == summary

    empty_resp = client.post("/api/jobs/preflight", json={"input_dir": str(tmp_path / "missing")})
    assert empty_resp.status_code == 200
    assert empty_resp.json()["has_manual_annotations"] is False
    assert empty_resp.json()["manual_annotated_count"] == 0


def test_job_manager_skips_manual_annotations_and_preserves_db(tmp_path: Path, monkeypatch):
    cam = tmp_path / "cam01"
    paths = _seed_camera(cam)
    model_file = tmp_path / "detector.tflite"
    model_file.write_bytes(b"m")

    detected_paths: list[str] = []

    def fake_detect_batch(detector, batch_paths, batch_items, request, input_path, **kwargs):
        detected_paths.extend(p.name for p in batch_paths)
        out = []
        for p, item in zip(batch_paths, batch_items):
            data = {"物种名称": "野猪", "检测框": [{"species": "野猪"}], "最低置信度": "0.900"}
            svc._save_detection_data_for_path(p, data, input_path)
            out.append(svc._apply_detection_data(item, data))
        return out

    monkeypatch.setattr(svc, "_load_detector", lambda *a, **kw: SimpleNamespace(names={0: "野猪"}))
    monkeypatch.setattr(svc, "configure_detector", lambda *a, **kw: None)
    monkeypatch.setattr(svc, "_detect_image_batch", fake_detect_batch)
    monkeypatch.setattr(svc, "job_state_path", lambda: tmp_path / "jobs.json")

    manager = svc.ProcessingJobManager()
    req = CreateJobRequest(
        input_dir=str(cam),
        options=ProcessingOptions(
            model_path=str(model_file),
            enable_detection=True,
            video_mode="skip",
            skip_manual_annotations=True,
        ),
    )
    created = manager.create_job(req)
    manager._executor.shutdown(wait=True)
    finished = manager.get_job(created.id)

    assert finished.state == svc.JobState.COMPLETED
    assert detected_paths == ["e_unverified.jpg"]
    assert finished.total == 5
    assert finished.processed == 5
    assert "已跳过 4 个已有人工标注文件" in finished.message

    # Verify DB records for manually annotated files were not overwritten
    det_idx, val_idx = svc.load_media_indexes(
        list(paths.values()),
        svc._candidate_detection_dbs_for_roots,
        include_validation=True,
    )
    assert val_idx[str(paths["a_validated.jpg"])] is True
    assert det_idx[str(paths["a_validated.jpg"])]["物种名称"] == "鹅喉羚"
    assert det_idx[str(paths["b_legacy_manual.jpg"])]["最低置信度"] == "人工校验"
    assert det_idx[str(paths["c_img_ann.jpg"])]["image_annotation"] == {"mode": "species"}
    assert det_idx[str(paths["d_box_fb.jpg"])]["检测框"][0]["feedback_status"] == "confirmed"
    assert det_idx[str(paths["e_unverified.jpg"])]["物种名称"] == "野猪"


def test_job_manager_all_manual_fast_path_skips_model_load(tmp_path: Path, monkeypatch):
    cam = tmp_path / "cam01"
    cam.mkdir(parents=True, exist_ok=True)
    p = cam / "only.jpg"
    p.write_bytes(b"img")
    db = get_db_path(str(cam))
    init_db(db)
    upsert_media_batch(
        db,
        [("only", "only.jpg", {"物种名称": "鹅喉羚", "检测框": [{"species": "鹅喉羚"}]})],
        [("only.jpg", True)],
    )
    model_file = tmp_path / "detector.tflite"
    model_file.write_bytes(b"m")

    load_called = False

    def fail_load(*a, **kw):
        nonlocal load_called
        load_called = True
        raise AssertionError("Detector should not be loaded when all files are skipped")

    monkeypatch.setattr(svc, "_load_detector", fail_load)
    monkeypatch.setattr(svc, "job_state_path", lambda: tmp_path / "jobs.json")

    manager = svc.ProcessingJobManager()
    req = CreateJobRequest(
        input_dir=str(cam),
        options=ProcessingOptions(
            model_path=str(model_file),
            enable_detection=True,
            video_mode="skip",
            skip_manual_annotations=True,
        ),
    )
    created = manager.create_job(req)
    manager._executor.shutdown(wait=True)
    finished = manager.get_job(created.id)

    assert load_called is False
    assert finished.state == svc.JobState.COMPLETED
    assert finished.total == 1
    assert finished.processed == 1
    assert "已跳过全部 1 个已有人工标注文件" in finished.message
    assert isinstance(finished.results[0], DetectionItem)
    assert finished.results[0].validated is True


def test_job_manager_redetects_all_when_skip_disabled(tmp_path: Path, monkeypatch):
    cam = tmp_path / "cam01"
    _seed_camera(cam)
    model_file = tmp_path / "detector.tflite"
    model_file.write_bytes(b"m")

    detected_paths: list[str] = []

    def fake_detect_batch(detector, batch_paths, batch_items, request, input_path, **kwargs):
        detected_paths.extend(p.name for p in batch_paths)
        return batch_items

    monkeypatch.setattr(svc, "_load_detector", lambda *a, **kw: SimpleNamespace(names={0: "野猪"}))
    monkeypatch.setattr(svc, "configure_detector", lambda *a, **kw: None)
    monkeypatch.setattr(svc, "_detect_image_batch", fake_detect_batch)
    monkeypatch.setattr(svc, "job_state_path", lambda: tmp_path / "jobs.json")

    manager = svc.ProcessingJobManager()
    req = CreateJobRequest(
        input_dir=str(cam),
        options=ProcessingOptions(
            model_path=str(model_file),
            enable_detection=True,
            video_mode="skip",
            skip_manual_annotations=False,
        ),
    )
    created = manager.create_job(req)
    manager._executor.shutdown(wait=True)
    finished = manager.get_job(created.id)

    assert finished.state == svc.JobState.COMPLETED
    assert sorted(detected_paths) == [
        "a_validated.jpg",
        "b_legacy_manual.jpg",
        "c_img_ann.jpg",
        "d_box_fb.jpg",
        "e_unverified.jpg",
    ]


def test_preflight_caches_by_db_stamp_and_invalidates_on_change(tmp_path: Path, monkeypatch):
    import sqlite3
    from concurrent.futures import ThreadPoolExecutor
    from system.backend import manual_annotations as ma

    cam = tmp_path / "cam01"
    _seed_camera(cam)
    ma._DB_CACHE.clear()
    ma._DB_LOCKS.clear()

    real_connect = sqlite3.connect
    connect_calls = 0

    def counting_connect(*args, **kwargs):
        nonlocal connect_calls
        if args and isinstance(args[0], str) and "mode=ro" in args[0]:
            connect_calls += 1
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(ma.sqlite3, "connect", counting_connect)

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: ma.inspect_manual_annotations(str(tmp_path)), range(6)))

    assert connect_calls == 1
    assert all(r["manual_annotated_count"] == 4 for r in results)

    # Cached repeat call does not reopen SQLite
    again = ma.inspect_manual_annotations(str(tmp_path))
    assert again["manual_annotated_count"] == 4
    assert connect_calls == 1

    # Updating DB invalidates stamp and triggers fresh read
    db = get_db_path(str(cam))
    upsert_media_batch(db, [], [("e_unverified.jpg", True)])
    updated = ma.inspect_manual_annotations(str(tmp_path))
    assert updated["manual_annotated_count"] == 5
    assert updated["validated_count"] == 4
    assert connect_calls == 2


def _run_protected_job(folder, monkeypatch, *, cached=None):
    model = folder.parent / "unused.tflite"
    model.write_bytes(b"unused")
    monkeypatch.setattr(svc, "job_state_path", lambda: folder.parent / "jobs.json")
    monkeypatch.setattr(svc, "_load_detector", lambda *a, **kw: pytest.fail("unexpected detection"))
    manager = svc.ProcessingJobManager()
    if cached is not None:
        monkeypatch.setattr(manager._state_store, "load_inputs", lambda *_: (folder, cached))
    try:
        created = manager.create_job(CreateJobRequest(
            input_dir=str(folder), output_dir=str(folder.parent / "out"),
            options=ProcessingOptions(model_path=str(model), enable_detection=True,
                                      video_mode="skip", skip_manual_annotations=True),
        ))
    finally:
        manager._executor.shutdown(wait=True)
    return manager.get_job(created.id)


def test_keep_feedback_is_protected_without_confirming_the_species(tmp_path, monkeypatch):
    from PIL import Image
    from system.backend.main import app
    from system.backend.manual_annotations import ManualAnnotationConflict, manual_records
    from system.detection_db import get_detection
    from system.dinov3.observation_support import make_dinov3_observation_id

    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "feedback"))
    monkeypatch.setenv("NERI_TRAINING_STATE_DIR", str(tmp_path / "training"))
    camera = tmp_path / "camera"
    camera.mkdir()
    path = camera / "kept.jpg"
    Image.new("RGB", (80, 80), "green").save(path)
    bbox = [5, 5, 23, 23]
    oid = make_dinov3_observation_id(path, 0, bbox)
    auto = {"物种名称": "Unknown", "物种数量": "1", "最低置信度": "0.35",
            "检测框": [{"边界框": bbox, "物种": "Unknown", "置信度": 0.35,
                       "accepted": False, "observation_id": oid, "feedback_status": "unverified"}]}
    db = get_db_path(str(camera))
    upsert_media_batch(db, [(path.stem, path.name, auto)], [(path.name, False)])
    assert not inspect_manual_annotations(str(camera))["has_manual_annotations"]
    client = TestClient(app)
    response = client.post("/api/dino/feedback/box", json={
        "input_path": str(camera), "file_path": str(path),
        "observation_id": oid, "action": "keep", "feedback_operation_id": "test-keep",
    })
    assert response.status_code == 200, response.text
    kept = get_detection(db, path.stem)
    assert kept["检测框"][0]["false_positive_protected"] is True
    assert not is_whole_file_manual_record(kept, False)
    summary = client.post("/api/jobs/preflight", json={"input_dir": str(camera)}).json()
    assert summary["partial_box_manual_count"] == summary["manual_annotated_count"] == 1
    assert summary["validated_count"] == 0
    assert manual_records([path])[path] == (kept, False)
    result = _run_protected_job(camera, monkeypatch)
    assert result.state == svc.JobState.COMPLETED and result.processed == 1
    assert not result.results[0].validated
    with pytest.raises(ManualAnnotationConflict):
        svc._save_detection_data_batch([(path, auto)], camera, protect_manual=True)
    assert get_detection(db, path.stem) == kept
    # Explicit overwrite still permits redetection.
    svc._save_detection_data_batch([(path, auto)], camera, protect_manual=False)
    assert get_detection(db, path.stem) == auto


@pytest.mark.parametrize("with_canonical", [False, True])
def test_preflight_and_job_protect_legacy_database_without_double_counting(
    tmp_path, monkeypatch, with_canonical,
):
    folder = tmp_path / "camera"
    folder.mkdir()
    photo = folder / "kept.jpg"
    photo.touch()
    old = str(folder / "archive.db")
    init_db(old)
    upsert_media_batch(old, [(photo.stem, photo.name, {"物种名称": "赤狐"})], [(photo.name, True)])
    if with_canonical:
        other = get_db_path(str(folder))
        init_db(other)
        upsert_media_batch(other, [(photo.stem, photo.name, {
            "物种名称": "Unknown", "检测框": [{"feedback_status": "image_label"}],
        })], [(photo.name, False)])
    summary = inspect_manual_annotations(str(folder))
    assert summary["has_manual_annotations"]
    assert summary["validated_count"] == summary["manual_annotated_count"] == summary["camera_count"] == 1
    assert summary["partial_box_manual_count"] == 0
    finished = _run_protected_job(folder, monkeypatch)
    assert finished.state == svc.JobState.COMPLETED
    assert finished.results[0].validated is True
    assert finished.results[0].species == ["赤狐"]


@pytest.mark.parametrize("surviving", [0, 1])
def test_resume_skips_deleted_manual_files_in_counts_and_export(tmp_path, monkeypatch, surviving):
    folder = tmp_path / "camera"
    photos = list(_seed_camera(folder).values())[:2]
    for path in photos[surviving:]:
        path.unlink()
    finished = _run_protected_job(folder, monkeypatch, cached=photos)
    assert finished.state == svc.JobState.COMPLETED
    assert finished.total == finished.processed == len(finished.results) == surviving
    export_path = tmp_path / "out/neri_results.csv"
    if not surviving:
        assert not export_path.exists()
        assert "没有仍然存在" in finished.message
        return
    with export_path.open(encoding="utf-8-sig", newline="") as stream:
        assert [row["filename"] for row in csv.DictReader(stream)] == [p.name for p in photos[:surviving]]


def test_preflight_reports_unreadable_database_and_never_caches_a_false_negative(tmp_path):
    folder = tmp_path / "camera"
    folder.mkdir()
    photo = folder / "a.jpg"
    photo.touch()
    db = Path(get_db_path(str(folder)))
    db.write_bytes(b"not a database")
    client = TestClient(core.app)
    response = client.post("/api/jobs/preflight", json={"input_dir": str(folder)})
    assert response.status_code == 503
    assert "标注数据库" in response.json()["detail"]
    db.unlink()
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE validation(image_filename TEXT, is_validated INTEGER)")
        conn.execute("INSERT INTO validation VALUES ('a.jpg', 1)")
    conn.close()
    assert inspect_manual_annotations(str(folder))["validated_count"] == 1


def test_manual_discovery_matches_hidden_camera_and_ignores_generated_exports(tmp_path):
    _seed_camera(tmp_path / ".hidden")
    _seed_camera(tmp_path / "task_收藏照片")
    summary = inspect_manual_annotations(str(tmp_path))
    assert (summary["total_media_files"], summary["manual_annotated_count"]) == (5, 4)


@pytest.mark.parametrize("kind", ["flag_only", "box", "whole", "same_stem", "broken"])
def test_queued_job_does_not_overwrite_a_concurrent_edit(tmp_path, kind):
    from system.backend.manual_annotations import ManualAnnotationConflict, manual_records

    first, second = tmp_path / "a.jpg", tmp_path / "b.jpg"
    first.write_bytes(b"x")
    second.write_bytes(b"x")
    db = get_db_path(str(tmp_path))
    init_db(db)
    request = CreateJobRequest(input_dir=str(tmp_path), options=ProcessingOptions(
        enable_detection=True, model_path="probe.tflite", skip_manual_annotations=True,
    ))
    assert not inspect_manual_annotations(str(tmp_path))["has_manual_annotations"]
    assert not manual_records([first, second])
    name = "b.mp4" if kind == "same_stem" else second.name
    if kind == "flag_only":
        upsert_media_batch(db, [], [(name, True)])
    elif kind == "broken":
        with sqlite3.connect(db) as conn:
            conn.execute("INSERT INTO detections VALUES ('b', ?, 'broken', 1)", (name,))
        conn.close()
    else:
        data = ({"检测框": [{"feedback_status": "confirmed"}]} if kind == "box"
                else {"image_annotation": {"species": "赤狐"}})
        upsert_media_batch(db, [("b", name, data)], [(name, False)])

    def snapshot():
        with sqlite3.connect(db) as conn:
            records = tuple(conn.execute("SELECT * FROM detections"))
            flags = tuple(conn.execute("SELECT * FROM validation"))
        conn.close()
        return records, flags

    before = snapshot()
    with pytest.raises(ManualAnnotationConflict, match=name):
        svc._save_job_batch([(first, {}), (second, {})], tmp_path, request)
    assert snapshot() == before
    if kind == "box":
        request.options.skip_manual_annotations = False
        svc._save_job_batch([(first, {}), (second, {})], tmp_path, request)
        assert len(snapshot()[0]) == 2


def test_manual_guard_allows_sequence_finalization_and_preserves_unrelated_flags(tmp_path):
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(b"x")
    db = get_db_path(str(tmp_path))
    upsert_media_batch(db, [], [("other.jpg", True)])
    request = CreateJobRequest(input_dir=str(tmp_path), options=ProcessingOptions(
        skip_manual_annotations=True,
    ))
    for version in (1, 2):
        record = {"检测框": [{"feedback_status": "unverified"}], "version": version}
        svc._save_job_batch([(photo, record)], tmp_path, request)
    with sqlite3.connect(db) as conn:
        assert json.loads(conn.execute("SELECT detection_json FROM detections").fetchone()[0]) == record
        assert dict(conn.execute("SELECT * FROM validation")) == {"other.jpg": 1, "photo.jpg": 0}
    conn.close()
