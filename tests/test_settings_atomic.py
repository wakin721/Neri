import json
import os
from pathlib import Path

import pytest
from fastapi import HTTPException

from system.settings_manager import SettingsManager


@pytest.mark.parametrize("kind", ["settings", "quick_mark_species", "confidence_settings"])
def test_readers_keep_previous_settings_until_replace(tmp_path, monkeypatch, kind):
    manager = SettingsManager(str(tmp_path))
    save = getattr(manager, "save_" + kind)
    load = getattr(manager, "load_" + kind)
    previous = {"赤狐": 0.75}
    new = {"雪豹": 0.85}
    assert save(previous)
    original = json.dump
    seen = []

    def observe_write(data, stream, **kwargs):
        seen.append(load())
        return original(data, stream, **kwargs)

    monkeypatch.setattr(json, "dump", observe_write)
    assert save(new)
    assert seen == [previous]
    assert load() == new


@pytest.mark.parametrize("failure", ["serialization", "fsync", "replace"])
def test_failed_settings_write_preserves_previous_json_and_removes_temp(tmp_path, monkeypatch, failure):
    manager = SettingsManager(str(tmp_path))
    assert manager.save_settings({"previous": True})
    path = Path(manager.settings_file)
    previous = path.read_bytes()
    files = set(path.parent.iterdir())

    def fail(*args):
        raise OSError("simulated disk failure")

    if failure == "serialization":
        data = {"invalid": object()}
    else:
        monkeypatch.setattr(os, failure, fail)
        data = {"new": True}
    assert manager.save_settings(data) is False
    assert path.read_bytes() == previous
    assert set(path.parent.iterdir()) == files


def test_update_settings_reports_failed_quick_mark_save(tmp_path, monkeypatch):
    from system.backend import main_core

    manager = SettingsManager(str(tmp_path))
    monkeypatch.setattr(main_core, "settings_manager", manager)
    monkeypatch.setattr(manager, "save_quick_mark_species", lambda data: False)
    request = main_core.SettingsUpdateRequest(settings={"quick_mark_list": ["赤狐"]})
    with pytest.raises(HTTPException) as exc:
        main_core.update_settings(request)
    assert exc.value.status_code == 500
