"""Desktop release checks which do not require installing Neri or connecting to a server."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_installed_version_ignores_parent_checkout(tmp_path, monkeypatch):
    from system import version

    (tmp_path / ".git").mkdir()
    install = tmp_path / "downloaded-package/Neri"
    install.mkdir(parents=True)
    monkeypatch.setattr(version, "_repo_root", lambda: install)
    for name in ("NERI_BUILD_CODE", "NERI_BUILD_NUMBER", "GITHUB_RUN_NUMBER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(version.subprocess, "run", lambda *a, **kw: pytest.fail("queried parent Git"))
    assert version.get_build_code() == version.DEFAULT_BUILD_CODE
    assert version.get_build_number() == version.DEFAULT_BUILD_NUMBER
    (install / ".git").write_text("gitdir: ../.git/worktrees/neri", encoding="utf-8")
    assert version._has_git_dir(install)


def test_media_benchmark_checks_all_repeats_and_failures():
    from scripts.benchmarks.benchmark_desktop_media import compare_job_tasks

    def task(signatures, failed=0):
        return {"measured": [
            {"result_signature": signature, "failed_count": failed, "state": "completed"}
            for signature in signatures
        ]}

    baseline = task(["first", "second"])
    assert compare_job_tasks(baseline, baseline)["all_jobs_completed"]
    assert not compare_job_tasks(baseline, task(["first", "different"]))["result_signature_equal"]
    assert not compare_job_tasks(baseline, task(["first"]))["result_signature_equal"]
    assert not compare_job_tasks(baseline, task(["first", "second"], 1))["all_jobs_completed"]
    missing_file = task(["first", "second"])
    missing_file["measured"][1]["inputs_complete"] = False
    assert not compare_job_tasks(baseline, missing_file)["all_jobs_completed"]


def test_benchmark_separates_effective_batches_from_prediction_parity():
    from scripts.benchmarks.benchmark_desktop_media import compare_job_tasks, job_results_summary

    def task(batch, mode="all"):
        clip = SimpleNamespace(path="clip.mov", error=None, detection_data={
            "video_mode": mode, "tracking_batch_size": batch, "检测框": [],
        })
        result = job_results_summary(SimpleNamespace(
            results=[clip], error=None, processed=1, failed_count=0, state="completed",
        ), tracked_names={"clip.mov"})
        return {"measured": [result], "total_ms_median": 100}

    mismatched = compare_job_tasks(task(2), task(1))
    assert mismatched["result_signature_equal"]
    assert not mismatched["tracking_batches_comparable"]
    assert mismatched["actual_tracking_batches"] == [{"baseline": {"clip.mov": 2}, "current": {"clip.mov": 1}}]
    assert mismatched["timing"]["total_ratio_current_over_baseline"] is None
    assert not compare_job_tasks(task(None), task(None))["tracking_batches_comparable"]
    assert not compare_job_tasks(task(1), task(True))["tracking_batches_comparable"]
    assert not compare_job_tasks(task(None, None), task(None, None))["tracking_batches_comparable"]
    assert compare_job_tasks(task(1), task(1))["tracking_batches_comparable"]


def test_photo_benchmark_exercises_the_selected_revision_reader(tmp_path):
    from scripts.benchmarks.benchmark_sequence_speed import _decode_and_digest

    seen = []

    class Collector:
        def image_digest(self, path):
            return path.name

    def decode(path, collector):
        seen.append(path)
        return path.name

    revision = SimpleNamespace(read_image_with_digest=decode, DinoV3CropCollector=Collector)
    paths = [tmp_path / "left.jpg", tmp_path / "right.jpg"]
    images, digests = _decode_and_digest(revision, paths, paths[1:])
    assert set(seen) == set(paths)
    assert images == ["left.jpg", "right.jpg"] and digests == ["right.jpg"]


def test_packaged_review_smoke_uses_the_desktop_routes(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from PIL import Image

    from scripts.ci.verify_desktop_package import finish_review, start_review
    from system.backend.main import app

    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "dino"))
    monkeypatch.setenv("NERI_TRAINING_STATE_DIR", str(tmp_path / "training"))
    photo = tmp_path / "sample.jpg"
    Image.new("RGB", (64, 64), "green").save(photo)
    client = TestClient(app)

    def call(path, payload):
        response = client.post("/api/" + path, json=payload)
        assert response.status_code == 200, response.text
        return response.json()

    try:
        request = start_review(call, tmp_path / "复核样本", photo)
        finish_review(call, request)
    finally:
        client.close()


def test_review_benchmark_checks_last_boxes_and_undo_in_isolation(tmp_path, monkeypatch):
    from unittest.mock import patch

    from scripts.benchmarks.benchmark_desktop_limits import review_case

    unrelated = tmp_path / "unrelated"
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(unrelated))
    monkeypatch.setenv("NERI_REVIEW_BENCH_SENTINEL", "keep")
    with patch.object(os, "unsetenv", wraps=os.unsetenv) as unset:
        result = review_case(tmp_path, 12, 3, 2)
    assert "NERI_REVIEW_BENCH_SENTINEL" not in {os.fsdecode(c.args[0]) for c in unset.call_args_list}
    assert os.environ["NERI_DINO_STATE_DIR"] == str(unrelated)
    assert result["selected"] == 3 and result["exact_restore"]
    assert len(result["apply_ms"]) == 2
    assert not unrelated.exists()


def test_photo_benchmark_checks_pixels_without_retaining_decoded_arrays():
    import weakref

    from scripts.benchmarks.benchmark_sequence_speed import _photo_signature

    image = np.zeros((4, 4, 3), dtype=np.uint8)
    ref = weakref.ref(image)
    first = _photo_signature(([image], ["source"]))
    image[0, 0, 0] = 1
    assert _photo_signature(([image], ["source"])) != first
    del image
    assert ref() is None


@pytest.mark.parametrize("opt_in", [None, False, True])
def test_tracked_job_honors_optional_retry_policy(tmp_path, monkeypatch, opt_in):
    from system.backend import job_manager
    from system.backend.models import CreateJobRequest, DetectionItem, ProcessingOptions
    from system.dinov3 import tracked_video

    path = tmp_path / "track.mp4"
    path.write_bytes(b"test")
    options = {"model_path": "detector.pt", "enable_detection": True, "video_mode": "all"}
    if opt_in is not None:
        options["lazy_retry_views"] = opt_in
    request = CreateJobRequest(input_dir=str(tmp_path), options=ProcessingOptions(**options))
    request = CreateJobRequest.model_validate_json(request.model_dump_json())
    detector = SimpleNamespace(model=object(), dinov3_classifier=object())
    observed = []

    def classify(actual_detector, actual_path, settings, *, check_cancelled, lazy_retry_views):
        check_cancelled()
        observed.append((actual_detector is detector, actual_path, settings.video_mode, lazy_retry_views))
        return {"物种名称": "空", "检测框": []}

    monkeypatch.setattr(tracked_video, "classify_tracked_video", classify)
    item = DetectionItem(filename=path.name, path=str(path), file_type="mp4")
    output = job_manager._detect_video(detector, path, item, request, tmp_path)
    assert output.error is None
    assert observed == [(True, path, "all", opt_in is True)]
    assert (tmp_path / "detections.db").is_file()


def test_historical_experiment_can_load_without_untracked_modules(tmp_path):
    from scripts.experiments import evaluate_burst_support_iwildcam as experiment

    clean = tmp_path / "clean/scripts/experiments"
    clean.mkdir(parents=True)
    script = clean / Path(experiment.__file__).name
    shutil.copyfile(experiment.__file__, script)
    result = subprocess.run([sys.executable, "-I", "-B", str(script), "--help"],
                            capture_output=True, timeout=30, check=True, cwd=tmp_path)
    assert b"--snapshot" in result.stdout
    with pytest.raises(FileNotFoundError, match="TARGET_RECIPE"):
        experiment.run(tmp_path, tmp_path / "output", snapshot=tmp_path / "missing")
    assert not (tmp_path / "output").exists()


def test_historical_experiment_replays_attention_and_acceptance_statistics(tmp_path):
    from scripts.experiments import evaluate_burst_support_iwildcam as experiment

    raw = np.array([[1., 0.], [0., 1.], [-1., 0.]], dtype=np.float32)
    np.savez(tmp_path / "data.npz", raw=raw)
    source = experiment.load(tmp_path / "data.npz")["raw"]
    output = experiment.adapt(source, np.array([0, 1]), np.array([[1, -1], [-1, -1]]))
    expected = np.array([0.9, 0.1], dtype=np.float32)
    np.testing.assert_allclose(output[0], expected / np.linalg.norm(expected), atol=1e-6)
    np.testing.assert_array_equal(output[1], raw[1])
    np.testing.assert_array_equal(source, raw)
    metrics = experiment.extended_metrics(
        np.array(["a", "b", "unknown"]),
        dict(predictions=np.array(["a", "a", "a"]), accepted=np.array([True, True, False])),
        np.array(["a", "b"]),
    )
    assert metrics["accepted_images"] == 2
    assert metrics["correct_accepted_images"] == 1
    assert metrics["known_wrong_acceptance_macro"] == 0.5
    assert metrics["accepted_label_accuracy_micro"] == 0.5


@pytest.mark.skipif(os.name != "nt", reason="Windows packaging")
@pytest.mark.parametrize("fail,existing_test", [(False, True), (True, False)])
def test_prepare_windows_restores_lock_runner_and_tests_even_on_failure(tmp_path, fail, existing_test):
    shell = shutil.which("pwsh") or shutil.which("powershell")
    assert shell
    frontend = tmp_path / "frontend"
    runner = frontend / "windows/runner"
    (runner / "resources").mkdir(parents=True)
    (frontend / "test").mkdir()
    (tmp_path / "res").mkdir()
    (tmp_path / "res/ico.ico").write_bytes(b"icon")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/configure_windows_product.ps1").write_text("# local fixture\n")
    (tmp_path / "runner-temp").mkdir()
    originals = [frontend / "pubspec.lock", *(runner / name for name in
                 ("flutter_window.cpp", "flutter_window.h", "main.cpp", "win32_window.cpp", "win32_window.h"))]
    widget = frontend / "test/widget_test.dart"
    if existing_test:
        originals.append(widget)
    for path in originals:
        path.write_bytes(b"\xef\xbb\xbf" + path.name.encode() + b"\r\n")
    previous = {p: p.read_bytes() for p in originals}
    command = """
    function flutter {
        if ($args[0] -ne 'create') { throw 'local builds must not change Flutter config' }
        Set-Content -LiteralPath pubspec.lock -Value 'template'
        Set-Content -LiteralPath test/widget_test.dart -Value 'generated'
        Set-Content -LiteralPath windows/runner/main.cpp -Value 'generated'
        Set-Content -LiteralPath template-created -Value 'yes'
        $global:LASTEXITCODE = [int]$env:FIXTURE_EXIT
    }
    & $env:PREPARE_SCRIPT
    """
    environment = dict(os.environ, GITHUB_WORKSPACE=str(tmp_path), RUNNER_TEMP=str(tmp_path / "runner-temp"),
                       GITHUB_ACTIONS="false", PREPARE_SCRIPT=str(ROOT / "scripts/prepare_windows.ps1"),
                       FIXTURE_EXIT="1" if fail else "0")
    result = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", command],
                            cwd=frontend, env=environment, capture_output=True, timeout=45)
    assert (frontend / "template-created").is_file(), result.stderr
    assert (result.returncode != 0) == fail, result.stderr
    assert {p: p.read_bytes() for p in originals} == previous
    assert widget.exists() == existing_test
