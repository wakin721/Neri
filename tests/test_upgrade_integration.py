from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import zipfile

from PIL import Image
import pytest

import scripts.deploy.deploy_mixed_media as deploy_mod
import scripts.deploy.deploy_validation_fixes as validation_deploy_mod


REPO_ROOT = Path(__file__).resolve().parents[1]
UPGRADE_BASES = ("0c1f0fe0", "e6d59cea")
DEPLOYMENT_KINDS = ("mixed", "validation")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_file(path: Path, content: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def _commit_available(commit: str) -> bool:
    result = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "-e", f"{commit}^{{commit}}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def _extract_system_tree(commit: str, install: Path) -> None:
    archived = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "archive", "--format=zip", commit, "system"],
        capture_output=True,
        check=False,
    )
    if archived.returncode != 0:
        pytest.fail(
            f"Cannot export deployment baseline {commit}: "
            f"{archived.stderr.decode('utf-8', errors='replace').strip()}"
        )
    with zipfile.ZipFile(io.BytesIO(archived.stdout)) as archive:
        for info in archive.infolist():
            relative = PurePosixPath(info.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe path in git archive: {info.filename!r}")
            target = install.joinpath(*relative.parts)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(info))


def _write_probe_manifest(cls_dir: Path) -> Path:
    assets = cls_dir / "upgrade-probe-assets"
    checkpoint = _write_file(assets / "head.bin", b"upgrade-probe-head")
    encoder = _write_file(assets / "encoder.tflite", b"upgrade-probe-encoder")
    calibration = _write_file(assets / "calibration.npz", b"upgrade-probe-calibration")
    manifest = _write_file(
        cls_dir / "upgrade-probe.neri.json",
        json.dumps({
            "schema_version": 1,
            "backend": "dinov3",
            "architecture": "dinov3_vitb16",
            "head_type": "ridge_within_experiment",
            "inference_recipe": "experiment_full",
            "feature_dim": 768,
            "preprocessing": "letterbox224_imagenet",
            "event_aggregation": "complete_sequence",
            "requires_detector": True,
            "supports_video_fast": True,
            "supports_video_all": False,
            "display_name": "Upgrade Probe DINOv3",
            "checkpoint": "upgrade-probe-assets/head.bin",
            "checkpoint_sha256": _sha256(checkpoint),
            "encoder_sha256": _sha256(encoder),
            "encoder_weights": "upgrade-probe-assets/encoder.tflite",
            "encoder_backend": "litert",
            "encoder_litert_sha256": _sha256(encoder),
            "calibration": "upgrade-probe-assets/calibration.npz",
            "calibration_sha256": _sha256(calibration),
        }, ensure_ascii=False, indent=2),
    )
    return manifest


def _write_jpeg(path: Path) -> None:
    Image.new("RGB", (48, 48), color=(90, 120, 150)).save(path, format="JPEG")


def _run_deployed_process(
    install: Path,
    code: str,
    *args: str | Path,
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-I",
            "-X",
            "utf8",
            "-c",
            code,
            str(install),
            *(str(arg) for arg in args),
        ],
        cwd=install,
        env={**os.environ, "NERI_DINO_STATE_DIR": str(install / "temp/learning"),
             "NERI_TRAINING_STATE_DIR": str(install / "temp/training")},
        timeout=90,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert completed.returncode == 0, (
        f"Deployed process failed with exit code {completed.returncode}\n"
        f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
    )
    return completed


FIRST_PROCESS_CODE = r"""
import json
import sqlite3
import sys
import time
from pathlib import Path

root = Path(sys.argv[1]).resolve()
input_dir = Path(sys.argv[2]).resolve()
manifest_path = Path(sys.argv[3]).resolve()
report_path = Path(sys.argv[4]).resolve()
sys.path.insert(0, str(root))

from fastapi.testclient import TestClient
from system.backend.main import app

with TestClient(app) as client:
    health = client.get("/api/health")
    assert health.status_code == 200, health.text

    from system.backend.model_manifests import read_classification_manifest
    manifest = read_classification_manifest(manifest_path, strict_read=True)
    assert manifest and manifest.get("display_name") == "Upgrade Probe DINOv3", manifest

    from system.model_sync.catalog import discover_models
    from system.model_sync.layout import get_model_layout
    discovered = [model.name for model in discover_models(get_model_layout(), "detect")]
    assert "deploy-probe.pt" in discovered, discovered

    response = client.post("/api/jobs", json={
        "input_dir": str(input_dir),
        "options": {
            "enable_detection": False,
            "video_mode": "skip",
            "skip_manual_annotations": True,
        },
    })
    assert response.status_code == 202, response.text
    job_id = response.json()["id"]
    deadline = time.monotonic() + 20
    while True:
        detail = client.get(f"/api/jobs/{job_id}")
        assert detail.status_code == 200, detail.text
        job = detail.json()
        if job["state"] in {"completed", "failed", "cancelled"}:
            break
        assert time.monotonic() < deadline, f"job did not finish: {job}"
        time.sleep(0.05)
    assert job["state"] == "completed", job

    photo_path = input_dir / "photo.jpg"
    mark = client.post("/api/validation/mark", json={
        "input_path": str(input_dir),
        "file_path": str(photo_path),
        "action": "empty",
    })
    assert mark.status_code == 200, mark.text
    assert mark.json().get("validated") is True, mark.json()

    from system.detection_db import get_db_path
    with sqlite3.connect(get_db_path(str(input_dir))) as connection:
        row = connection.execute(
            "SELECT is_validated FROM validation WHERE image_filename=?",
            (photo_path.name,),
        ).fetchone()
    assert row == (1,), row

    from system.backend import main_core as backend
    from system.backend import job_manager as job_manager_module
    from system.backend import services
    from system.backend.models import CreateJobRequest, JobState, JobSummary, ProcessingOptions

    state_path = job_manager_module.job_state_path().resolve()
    assert state_path == (root / "temp" / "job_state.json").resolve(), state_path
    manager = backend.job_manager
    now = services.utc_now()
    manager._jobs["restart-probe"] = JobSummary(
        id="restart-probe",
        state=JobState.RUNNING,
        input_dir=str(input_dir),
        created_at=now,
        updated_at=now,
    )
    manager._job_requests["restart-probe"] = CreateJobRequest(
        input_dir=str(input_dir),
        options=ProcessingOptions(video_mode="skip"),
    )
    manager._save_state_unlocked()

manager._executor.shutdown(wait=True)
report_path.write_text(json.dumps({
    "job_id": job_id,
    "photo_path": str(photo_path),
    "state_path": str(state_path),
}), encoding="utf-8")
"""


RESTART_PROCESS_CODE = r"""
import json
import sqlite3
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
report = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
sys.path.insert(0, str(root))

from system.backend import job_manager
from system.backend.job_manager import ProcessingJobManager
from system.backend.models import JobState

state_path = job_manager.job_state_path().resolve()
assert state_path == (root / "temp" / "job_state.json").resolve(), state_path
assert state_path.with_suffix(".sqlite3").is_file(), state_path

manager = ProcessingJobManager()
try:
    completed = manager.get_job(report["job_id"])
    assert completed.state == JobState.COMPLETED, completed
    assert any(item.filename == "photo.jpg" for item in completed.results), completed.results

    recovered = manager.get_job("restart-probe")
    assert recovered.state == JobState.CANCELLED, recovered
    assert "重启" in (recovered.message or ""), recovered.message
finally:
    manager._executor.shutdown(wait=True)

from system.detection_db import get_db_path
photo_path = Path(report["photo_path"])
with sqlite3.connect(get_db_path(str(photo_path.parent))) as connection:
    row = connection.execute(
        "SELECT is_validated FROM validation WHERE image_filename=?",
        (photo_path.name,),
    ).fetchone()
assert row == (1,), row
"""


@pytest.fixture(autouse=True)
def _no_real_processes(monkeypatch):
    if deploy_mod.psutil is not None:
        monkeypatch.setattr(deploy_mod.psutil, "process_iter", lambda *a, **kw: [])


@pytest.mark.parametrize("deployment_kind", DEPLOYMENT_KINDS)
@pytest.mark.parametrize("commit", UPGRADE_BASES)
def test_old_install_overlay_runtime_roundtrip_and_rollback(
    tmp_path,
    commit,
    deployment_kind,
):
    if not _commit_available(commit):
        if os.environ.get("NERI_REQUIRE_UPGRADE_FIXTURES") == "1":
            pytest.fail(f"Missing upgrade baseline {commit}, check the checkout depth")
        pytest.skip(f"Old deployment baseline commit is not available: {commit}")
    if deployment_kind == "validation":
        release = REPO_ROOT / validation_deploy_mod.RELEASE_UI_REL_DIR
        missing_ui = [
            name for name in validation_deploy_mod.REQUIRED_UI_FILES
            if not (release / name).is_file()
        ]
        if missing_ui:
            if os.environ.get("NERI_REQUIRE_UPGRADE_FIXTURES") == "1":
                pytest.fail(f"Missing Windows Release UI files: {missing_ui}")
            pytest.skip(f"Compiled Windows Release UI is unavailable: {', '.join(missing_ui)}")

    install = tmp_path / f"install-{commit}-{deployment_kind}"
    install.mkdir()
    _extract_system_tree(commit, install)

    unmanaged_code = _write_file(
        install / "system/backend/user_owned_extension.py",
        "USER_EXTENSION = 'preserve me'\n",
    )
    unmanaged_data = _write_file(
        install / "temp/user_research_data.json",
        '{"records": [1, 2, 3]}\n',
    )
    legacy_hash = _sha256(install / "system/backend/main_core_legacy.py")

    detect_dir = install / "res/model/detect/user"
    cls_dir = install / "res/model/cls/user"
    _write_file(detect_dir / "deploy-probe.pt", b"probe-detector")
    manifest_path = _write_probe_manifest(cls_dir)
    settings_path = _write_file(
        install / "temp/settings.json",
        json.dumps({
            "video_mode": "skip",
            "selected_classification_model": str(manifest_path.resolve()),
            "nested": {"keep": True},
        }, ensure_ascii=False, indent=2),
    )
    settings_hash = _sha256(settings_path)
    manifest_hash = _sha256(manifest_path)

    input_dir = tmp_path / "camera_input"
    input_dir.mkdir()
    _write_jpeg(input_dir / "photo.jpg")

    before = {
        path.relative_to(install).as_posix(): _sha256(path)
        for path in install.rglob("*")
        if path.is_file()
    }
    base_closure_before_apply = deploy_mod.collect_deployment_files(REPO_ROOT)
    apply_report_path = tmp_path / f"apply-{commit}-{deployment_kind}.json"
    if deployment_kind == "validation":
        report = validation_deploy_mod.apply_deployment(
            REPO_ROOT,
            install,
            report_path=apply_report_path,
        )
    else:
        report = deploy_mod.apply_deployment(
            REPO_ROOT,
            install,
            report_path=apply_report_path,
        )

    assert report["applied"] is True, report
    assert report["verified"] is True, report
    assert report["dependency_discovery"] == deploy_mod.DEPENDENCY_DISCOVERY
    applied_files = {
        entry["path"] for entry in report["changes"]
    } | set(report["unchanged_files"])
    assert report["files_total"] == len(applied_files)
    assert report["dependency_files_total"] > 0
    for required in (
        "system/detection_db.py",
        "system/backend/models.py",
        "system/backend/job_state_store.py",
        "system/backend/camera_records.py",
        "system/backend/cluster_recovery.py",
        "system/backend/cluster_review.py",
        "system/backend/rejection_search.py",
        "system/dinov3/runtime.py",
        "system/media_identity.py",
        "system/litert_runtime.py",
        "system/backend/main.py",
        "system/backend/main_core.py",
    ):
        assert required in applied_files
        assert _sha256(install / required) == _sha256(REPO_ROOT / required)
    if deployment_kind == "validation":
        assert report["backend_files_total"] >= len(base_closure_before_apply)
        assert report["ui_files_total"] > 0

    assert _sha256(unmanaged_code) == _sha256(install / "system/backend/user_owned_extension.py")
    assert _sha256(unmanaged_data) == _sha256(install / "temp/user_research_data.json")
    assert _sha256(install / "system/backend/main_core_legacy.py") == legacy_hash
    assert _sha256(settings_path) == settings_hash
    assert _sha256(manifest_path) == manifest_hash
    assert not (install / "cluster1_analysis_screenshot.png").exists()

    result_path = tmp_path / f"first-process-{commit}-{deployment_kind}.json"
    _run_deployed_process(
        install,
        FIRST_PROCESS_CODE,
        input_dir,
        manifest_path,
        result_path,
    )
    restart_result = _run_deployed_process(
        install,
        RESTART_PROCESS_CODE,
        result_path,
    )
    assert restart_result.returncode == 0

    rollback_report_path = tmp_path / f"rollback-{commit}-{deployment_kind}.json"
    rollback = deploy_mod.rollback_deployment(
        install,
        Path(report["backup_dir"]),
        report_path=rollback_report_path,
    )
    assert rollback["rolled_back"] is True
    for rel in sorted(applied_files):
        old_hash = before.get(rel)
        target = install / rel
        if old_hash is None:
            assert not target.exists(), f"Rollback left newly created file: {rel}"
        else:
            assert target.is_file(), f"Rollback did not restore file: {rel}"
            assert _sha256(target) == old_hash, f"Rollback hash mismatch: {rel}"

    assert _sha256(unmanaged_code) == _sha256(install / "system/backend/user_owned_extension.py")
    assert _sha256(unmanaged_data) == _sha256(install / "temp/user_research_data.json")
    assert _sha256(install / "system/backend/main_core_legacy.py") == legacy_hash
    assert _sha256(settings_path) == settings_hash
    assert _sha256(manifest_path) == manifest_hash
