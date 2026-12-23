"""Regression checks for the P2 backend architecture cleanup."""
from __future__ import annotations

import ast
import csv
from pathlib import Path
import sqlite3

import pytest

from system.backend import main_core, model_manifests, models, services
from system.backend import job_manager, validation_service


BACKEND = Path(__file__).resolve().parents[1] / "system" / "backend"


@pytest.mark.parametrize("damage", ["sqlite", "json"])
def test_unreadable_job_history_is_preserved_and_new_jobs_survive_restart(
    tmp_path, monkeypatch, damage,
):
    path = tmp_path / "jobs.json"
    database = path.with_suffix(".sqlite3")
    if damage == "sqlite":
        database.write_bytes(b"invalid SQLite header")
    else:
        db = sqlite3.connect(database)
        try:
            db.executescript("""
                CREATE TABLE metadata(key, value);
                INSERT INTO metadata VALUES ('initialized', '1');
                CREATE TABLE jobs(id, payload, request);
                INSERT INTO jobs VALUES ('bad', '{', NULL);
            """)
        finally:
            db.close()
    original = database.read_bytes()
    monkeypatch.setattr(job_manager, "job_state_path", lambda: path)
    camera = tmp_path / "camera"
    camera.mkdir()
    manager = job_manager.ProcessingJobManager()
    try:
        assert not manager.list_jobs()
        job = manager.create_job(models.CreateJobRequest(input_dir=str(camera)))
    finally:
        manager._executor.shutdown(wait=True)
    restarted = job_manager.ProcessingJobManager()
    try:
        assert restarted.get_job(job.id).id == job.id
        assert database.read_bytes() == original
    finally:
        restarted._executor.shutdown(wait=True)


def test_skip_confirmed_label_preserves_species_in_job_and_csv(tmp_path, monkeypatch):
    from system.detection_db import get_db_path, init_db, upsert_media_batch
    from tests.test_dinov3_detector_category_guards import legacy_data

    camera = tmp_path / "camera"
    camera.mkdir()
    (camera / "only.jpg").write_bytes(b"already validated")
    db = get_db_path(str(camera))
    init_db(db)
    upsert_media_batch(db, [("only", "only.jpg", legacy_data(two_boxes=False))],
                       [("only.jpg", True)])
    model = tmp_path / "detector.tflite"
    model.write_bytes(b"unused")
    monkeypatch.setattr(job_manager, "job_state_path", lambda: tmp_path / "jobs.json")
    manager = job_manager.ProcessingJobManager()
    try:
        job = manager.create_job(models.CreateJobRequest(
            input_dir=str(camera), output_dir=str(tmp_path / "out"),
            options=models.ProcessingOptions(enable_detection=True, video_mode="skip",
                                             skip_manual_annotations=True, model_path=str(model)),
        ))
    finally:
        manager._executor.shutdown(wait=True)
    finished = manager.get_job(job.id)
    assert finished.state == models.JobState.COMPLETED
    assert finished.results[0].validated is True
    assert finished.results[0].species == ["家羊"]
    assert finished.results[0].detection_boxes[0]["species"] == "家羊"
    with (tmp_path / "out/neri_results.csv").open(encoding="utf-8-sig", newline="") as fh:
        assert [row["species"] for row in csv.DictReader(fh)] == ["家羊"]


def test_legacy_backend_modules_are_removed():
    for name in ("main_core_legacy.py", "models_legacy.py", "services_legacy.py"):
        assert not (BACKEND / name).exists()


def test_public_service_facade_is_explicit_and_bounded():
    text = (BACKEND / "services.py").read_text(encoding="utf-8")
    assert "import *" not in text
    assert "dir(_legacy)" not in text
    assert "_legacy" not in text
    assert "export_validation_data" in services.__all__
    assert "ProcessingJobManager" in services.__all__
    assert services.export_validation_data.__module__ == "system.backend.export_service"
    assert services.mark_validation_items is validation_service.mark_validation_items
    from system.backend import preview_service

    assert services.preview_media_items is preview_service.preview_media_items


def test_job_manager_is_single_class_without_runtime_overrides():
    assert services.ProcessingJobManager is job_manager.ProcessingJobManager
    assert services.ProcessingJobManager.__mro__ == (
        job_manager.ProcessingJobManager,
        object,
    )
    ast.parse((BACKEND / "job_manager.py").read_text(encoding="utf-8"))
    tree = ast.parse((BACKEND / "services.py").read_text(encoding="utf-8"))
    assert not any(isinstance(node, ast.ImportFrom) and any(
        alias.name == "*" for alias in node.names
    ) for node in tree.body)
    assert "_persist_dino_observations" not in (
        BACKEND / "job_manager.py"
    ).read_text(encoding="utf-8")


def test_main_app_and_models_use_canonical_modules():
    from system.backend import main

    assert main.app is main_core.app
    assert models.DetectionItem.__module__ == "system.backend.models"
    assert job_manager.DetectionItem is models.DetectionItem


def test_unknown_label_semantics_are_shared():
    from system.backend import annotation_review, box_restore, dinov3_image_feedback
    from system.backend import dinov3_learning, false_positive_match, semantics

    assert annotation_review._UNKNOWN_SPECIES is semantics.UNKNOWN_SPECIES
    assert box_restore._UNKNOWN_SPECIES is semantics.UNKNOWN_SPECIES
    assert false_positive_match._UNKNOWN_SPECIES == semantics.UNKNOWN_SPECIES | {"none"}
    assert dinov3_image_feedback._UNKNOWN == semantics.UNKNOWN_SPECIES - {"空"}
    assert dinov3_learning._UNKNOWN_FOLDED is semantics.UNKNOWN_SPECIES
    assert "none" not in semantics.UNKNOWN_SPECIES
    assert "未知物种" in semantics.UNKNOWN_SPECIES


def test_manifest_loader_is_shared(monkeypatch, tmp_path):
    from system.backend import model_services

    manifest_path = tmp_path / "model.neri.json"
    manifest_path.write_text(
        '{"backend":"dinov3","schema_version":1}',
        encoding="utf-8",
    )
    calls = []

    read_text = Path.read_text

    def count_reads(path, *args, **kwargs):
        if path == manifest_path:
            calls.append(path)
        return read_text(path, *args, **kwargs)

    def validate(path, payload):
        assert path == manifest_path and payload == {"backend": "dinov3", "schema_version": 1}
        return {"backend": "dinov3"}

    import system.dinov3.runtime as runtime

    monkeypatch.setattr(Path, "read_text", count_reads)
    monkeypatch.setattr(runtime, "validate_manifest", validate)
    assert model_manifests.dino_manifest_payload(manifest_path) == {
        "backend": "dinov3",
    }
    assert model_services._read_classification_manifest(manifest_path) == {
        "backend": "dinov3",
    }
    assert calls == [manifest_path, manifest_path]


def test_validation_helpers_live_in_validation_service():
    assert "_build_validation_update" in vars(validation_service)
    assert "_persist_validation_updates" in vars(validation_service)
    assert "_build_validation_update" not in vars(job_manager)
