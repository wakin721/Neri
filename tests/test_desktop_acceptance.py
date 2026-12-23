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
