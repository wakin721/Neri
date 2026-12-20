import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from system.backend.models import ModelInfo
from system.model_sync import layout as layout_module
from system.model_sync.catalog import resolve_classification_model_selection


def _classification_models(tmp_path: Path):
    component_root = tmp_path / "res" / "model" / "DINOv3"
    component_root.mkdir(parents=True)
    tgef = component_root / "Neri-TGEF-48.neri.json"
    partzoom = component_root / "Neri-PartZoom-48.neri.json"
    tgef.write_text("{}", encoding="utf-8")
    partzoom.write_text("{}", encoding="utf-8")
    (component_root / "package_inventory.json").write_text(
        json.dumps(
            {
                "name": "Neri-TGEF-48",
                "manifests": [tgef.name, partzoom.name],
            }
        ),
        encoding="utf-8",
    )

    bundled_dir = tmp_path / "res" / "model" / "cls" / "bundled"
    bundled_dir.mkdir(parents=True)
    legacy = bundled_dir / "Neri1.2preview-litert.neri.json"
    legacy.write_text("{}", encoding="utf-8")
    user = tmp_path / "res" / "model" / "cls" / "user" / "manual.neri.json"
    user.parent.mkdir(parents=True)
    user.write_text("{}", encoding="utf-8")

    models = [
        ModelInfo(
            name="Neri1.2preview·LiteRT",
            path=str(legacy),
            source="bundled",
            kind="cls",
            backend="dinov3",
            encoder_backend="litert",
        ),
        ModelInfo(
            name="Neri-PartZoom-48",
            path=str(partzoom),
            source="sync",
            kind="cls",
            backend="dinov3",
            encoder_backend="litert",
        ),
        ModelInfo(
            name="Neri-TGEF-48",
            path=str(tgef),
            source="sync",
            kind="cls",
            backend="dinov3",
            encoder_backend="litert",
        ),
        ModelInfo(
            name="manual",
            path=str(user),
            source="user",
            kind="cls",
            backend="dinov3",
            encoder_backend="litert",
        ),
    ]
    return component_root, legacy, user, partzoom, tgef, models


@pytest.mark.parametrize(
    "saved",
    [
        "legacy-path",
        "Neri1.2preview（LiteRT FP32 CPU）",
        r"D:\Application\Neri\res\model\cls\bundled\Neri1.2preview-litert.neri.json",
    ],
)
def test_legacy_bundled_default_resolves_to_installed_component(tmp_path, saved):
    component_root, legacy, _user, _partzoom, tgef, models = _classification_models(
        tmp_path
    )
    if saved == "legacy-path":
        saved = str(legacy)
    assert resolve_classification_model_selection(
        saved,
        models,
        component_root=component_root,
    ) == str(tgef)


def test_component_migration_preserves_manual_models_and_disable(tmp_path):
    component_root, legacy, user, partzoom, _tgef, models = _classification_models(
        tmp_path
    )
    assert resolve_classification_model_selection(
        str(partzoom),
        models,
        component_root=component_root,
    ) == str(partzoom)
    assert resolve_classification_model_selection(
        str(user),
        models,
        component_root=component_root,
    ) == str(user)
    assert resolve_classification_model_selection(
        "",
        models,
        component_root=component_root,
    ) is None
    assert resolve_classification_model_selection(
        None,
        models,
        component_root=component_root,
    ) is None

    installed_models = [model for model in models if model.source != "sync"]
    assert resolve_classification_model_selection(
        str(legacy),
        installed_models,
        component_root=component_root,
    ) == str(legacy)


def _stub_settings_dependencies(monkeypatch, core, models, settings):
    detector = ModelInfo(
        name="detector.tflite",
        path="/models/detect/bundled/detector.tflite",
        source="bundled",
        backend="litert",
    )
    monkeypatch.setattr(core, "list_available_models", lambda: [detector])
    monkeypatch.setattr(core, "list_available_classification_models", lambda: models)
    monkeypatch.setattr(core, "missing_yolo_dependencies", lambda: [])
    monkeypatch.setattr(core, "detect_gpu_available", lambda: False)
    monkeypatch.setattr(core, "load_species_types", lambda: {})
    monkeypatch.setattr(
        core.settings_manager,
        "load_settings",
        lambda: dict(settings),
    )
    monkeypatch.setattr(
        core.settings_manager,
        "load_quick_mark_species",
        lambda: {},
    )
    original_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object()
        if name in {"ai_edge_litert", "cv2", "numpy", "torch"}
        else original_find_spec(name),
    )


def test_settings_response_migrates_both_selection_fields(tmp_path, monkeypatch):
    from system.backend import main_core_legacy as core

    component_root, legacy, _user, _partzoom, tgef, models = _classification_models(
        tmp_path
    )
    monkeypatch.setattr(
        layout_module,
        "get_model_layout",
        lambda root=None: SimpleNamespace(dinov3_root=component_root),
    )
    _stub_settings_dependencies(
        monkeypatch,
        core,
        models,
        {"selected_classification_model": str(legacy), "video_mode": "fast"},
    )

    response = core.settings(probe_gpu=False)

    assert response.selected_classification_model == str(tgef)
    assert response.settings["selected_classification_model"] == str(tgef)


def test_settings_response_preserves_manual_choice_and_explicit_disable(
    tmp_path, monkeypatch
):
    from system.backend import main_core_legacy as core

    component_root, _legacy, user, _partzoom, _tgef, models = _classification_models(
        tmp_path
    )
    monkeypatch.setattr(
        layout_module,
        "get_model_layout",
        lambda root=None: SimpleNamespace(dinov3_root=component_root),
    )

    _stub_settings_dependencies(
        monkeypatch,
        core,
        models,
        {"selected_classification_model": str(user)},
    )
    manual = core.settings(probe_gpu=False)
    assert manual.selected_classification_model == str(user)
    assert manual.settings["selected_classification_model"] == str(user)

    _stub_settings_dependencies(
        monkeypatch,
        core,
        models,
        {"selected_classification_model": ""},
    )
    disabled = core.settings(probe_gpu=False)
    assert disabled.selected_classification_model is None
    assert disabled.settings["selected_classification_model"] == ""


def test_settings_response_uses_installed_component_when_no_choice_saved(
    tmp_path, monkeypatch
):
    from system.backend import main_core_legacy as core

    component_root, _legacy, _user, _partzoom, tgef, models = _classification_models(
        tmp_path
    )
    monkeypatch.setattr(
        layout_module,
        "get_model_layout",
        lambda root=None: SimpleNamespace(dinov3_root=component_root),
    )
    _stub_settings_dependencies(monkeypatch, core, models, {})

    response = core.settings(probe_gpu=False)

    assert response.selected_classification_model == str(tgef)


def test_explicit_preview_selection_survives_refresh_after_default_migrates(tmp_path, monkeypatch):
    from system.backend import main_core_legacy as core
    from system.backend.models import SettingsUpdateRequest

    component, preview, _, _, tgef, models = _classification_models(tmp_path)
    monkeypatch.setattr(layout_module, "get_model_layout",
                        lambda root=None: SimpleNamespace(dinov3_root=component))
    saved = {"selected_classification_model": str(preview)}
    _stub_settings_dependencies(monkeypatch, core, models, saved)
    monkeypatch.setattr(core.settings_manager, "save_settings", lambda values: saved.update(values) or True)
    monkeypatch.setattr(core.settings_manager, "save_quick_mark_species", lambda _: True)
    assert core.settings(probe_gpu=False).selected_classification_model == str(tgef)
    response = core.update_settings(SettingsUpdateRequest(settings={"selected_classification_model": str(preview)}))
    assert response.selected_classification_model == str(preview)
    assert core.settings(probe_gpu=False).settings["selected_classification_model"] == str(preview)
