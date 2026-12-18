"""The first settings request must not initialize the inference runtime."""
from fastapi.testclient import TestClient


def test_startup_settings_skip_gpu_probe_but_full_settings_remain_compatible(monkeypatch, tmp_path):
    from system.backend import main_core_legacy as core

    monkeypatch.setattr(core.settings_manager, "load_settings", lambda: {})
    monkeypatch.setattr(core.settings_manager, "load_quick_mark_species", lambda: {})
    monkeypatch.setattr(core, "list_available_models", lambda: [])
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
    client = TestClient(core.app)
    first = client.get("/api/settings?probe_gpu=false")
    assert first.status_code == 200
    assert first.json()["gpu_available"] is False
    assert calls == []
    full = client.get("/api/settings")
    assert full.status_code == 200
    assert full.json()["gpu_available"] is True
    assert calls == [True]
