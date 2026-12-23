"""The first settings request must not initialize the inference runtime."""
from types import SimpleNamespace

from fastapi.testclient import TestClient


def test_startup_settings_skip_gpu_probe_but_full_settings_remain_compatible(monkeypatch, tmp_path):
    from system.backend import main_core as core
    from system.backend.models import ModelInfo

    monkeypatch.setattr(core, "_GPU_PROBE_CACHE", None)
    monkeypatch.setattr(core, "_LAST_COMPATIBILITY", None)
    monkeypatch.setattr(core, "_SETTINGS_CATALOG_CACHE", None)
    clock = [100.0]
    monkeypatch.setattr(core, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    models = []
    scans = []

    def discover_models():
        scans.append(True)
        return list(models)

    monkeypatch.setattr(core.settings_manager, "load_settings", lambda: {})
    monkeypatch.setattr(core.settings_manager, "load_quick_mark_species", lambda: {})
    monkeypatch.setattr(core.settings_manager, "save_settings", lambda _: True)
    monkeypatch.setattr(core.settings_manager, "save_quick_mark_species", lambda _: True)
    monkeypatch.setattr(core, "list_available_models", discover_models)
    monkeypatch.setattr(core, "list_available_classification_models", lambda: [])
    monkeypatch.setattr(core, "model_directory", lambda: tmp_path)
    monkeypatch.setattr(core, "classification_model_directory", lambda: tmp_path)
    monkeypatch.setattr(core, "load_species_types", lambda: {})
    monkeypatch.setattr(core, "missing_yolo_dependencies", lambda: [])
    calls = []

    def probe():
        calls.append(True)
        return True

    monkeypatch.setattr(core, "detect_gpu_available", probe)
    monkeypatch.setattr(core.acceleration.trt, "nvidia_available", lambda: False)
    client = TestClient(core.app)
    first = client.get("/api/settings?probe_gpu=false")
    assert first.status_code == 200
    assert first.json()["gpu_available"] is False
    assert first.json()["gpu_probe_fresh"] is False
    # Neither a first preference PUT nor a PUT during CUDA initialization
    # should claim that a GPU is absent or wait on the hardware probe.
    class UnexpectedProbeLock:
        def __enter__(self):
            raise AssertionError("preference writes must not wait for a hardware probe")

        def __exit__(self, *args):
            pass

    with monkeypatch.context() as patch:
        patch.setattr(core, "_GPU_PROBE_LOCK", UnexpectedProbeLock())
        patch.setattr(core, "_SETTINGS_CATALOG_LOCK", UnexpectedProbeLock())
        early = client.put("/api/settings", json={"settings": {"auto_sort": True}})
        assert early.status_code == 200
        assert early.json()["gpu_probe_fresh"] is False
        assert len(scans) == 1
    assert calls == []
    full = client.get("/api/settings")
    assert full.status_code == 200
    assert full.json()["gpu_available"] is True
    assert full.json()["gpu_probe_fresh"] is True
    assert calls == [True]

    models.append(ModelInfo(name="new", path=str(tmp_path / "new.pt")))
    saved = client.put("/api/settings", json={"settings": {"auto_sort": True}})
    assert saved.status_code == 200
    assert saved.json()["available_models"] == []
    assert len(scans) == 2
    refreshed = client.get("/api/settings")
    assert [model["name"] for model in refreshed.json()["available_models"]] == ["new"]
    assert calls == [True]

    for elapsed in (6, 12, 600):
        clock[0] = 100.0 + elapsed
        saved = client.put("/api/settings", json={"settings": {"quick_mark_usage_counts": {"赤狐": elapsed}}})
        assert saved.status_code == 200
        assert saved.json()["gpu_available"] is True
        assert saved.json()["gpu_probe_fresh"] is False
        assert [model["name"] for model in saved.json()["available_models"]] == ["new"]
    assert len(scans) == 3
    assert calls == [True]
    # The next explicit refresh still observes the expired hardware TTL.
    assert client.get("/api/settings").status_code == 200
    assert len(scans) == 4
    assert calls == [True, True]
    changed = client.put("/api/settings", json={"settings": {"selected_model": str(tmp_path / "new.pt")}})
    assert changed.status_code == 200
    assert changed.json()["gpu_probe_fresh"] is True
    assert len(scans) == 5
    assert calls == [True, True, True]
