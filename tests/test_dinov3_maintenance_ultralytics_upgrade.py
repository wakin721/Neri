"""Tests ensuring maintenance upgrades mismatched ultralytics versions."""
from __future__ import annotations

import importlib.metadata
import importlib.util
from types import SimpleNamespace

from system.backend import dinov3_maintenance as dm


def test_ensure_yolo_installs_when_missing(monkeypatch):
    calls = []
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(dm._maintenance, "_write_status", lambda payload: None)
    monkeypatch.setattr(
        dm._maintenance,
        "_run_ultralytics_install",
        lambda source, **kw: calls.append((source, kw)),
    )
    dm._ensure_yolo_python_dependencies("auto")
    assert len(calls) == 1
    assert "force_reinstall" not in calls[0][1]


def test_ensure_yolo_upgrades_when_version_mismatched(tmp_path, monkeypatch):
    init_file = tmp_path / "__init__.py"
    init_file.write_text('__version__ = "8.4.50"\n', encoding="utf-8")
    calls = []
    statuses = []
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(origin=str(init_file)),
    )
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "8.4.50")
    monkeypatch.setattr(dm._maintenance, "_write_status", statuses.append)
    monkeypatch.setattr(
        dm._maintenance,
        "_run_ultralytics_install",
        lambda source, **kw: calls.append((source, kw)),
    )
    dm._ensure_yolo_python_dependencies("auto")
    assert len(calls) == 1
    assert "force_reinstall" not in calls[0][1]
    assert "8.4.50" in statuses[0]["message"]
    assert dm._tensorrt_video._ULTRALYTICS in statuses[0]["message"]


def test_ensure_yolo_force_reinstalls_on_dual_dist_info_drift(tmp_path, monkeypatch):
    init_file = tmp_path / "__init__.py"
    init_file.write_text('__version__ = "8.4.50"\n', encoding="utf-8")
    calls = []
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(origin=str(init_file)),
    )
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: dm._tensorrt_video._ULTRALYTICS,
    )
    monkeypatch.setattr(dm._maintenance, "_write_status", lambda payload: None)
    monkeypatch.setattr(
        dm._maintenance,
        "_run_ultralytics_install",
        lambda source, **kw: calls.append((source, kw)),
    )
    dm._ensure_yolo_python_dependencies("auto")
    assert len(calls) == 1
    assert calls[0][1].get("force_reinstall") is True


def test_ensure_yolo_skips_when_exact_version_installed(tmp_path, monkeypatch):
    init_file = tmp_path / "__init__.py"
    init_file.write_text(
        f'__version__ = "{dm._tensorrt_video._ULTRALYTICS}"\n',
        encoding="utf-8",
    )
    calls = []
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(origin=str(init_file)),
    )
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: dm._tensorrt_video._ULTRALYTICS,
    )
    monkeypatch.setattr(dm._maintenance, "_write_status", lambda payload: None)
    monkeypatch.setattr(
        dm._maintenance,
        "_run_ultralytics_install",
        lambda source, **kw: calls.append((source, kw)),
    )
    dm._ensure_yolo_python_dependencies("auto")
    assert calls == []
