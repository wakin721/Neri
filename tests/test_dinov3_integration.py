from __future__ import annotations
from system.backend import job_manager
from system.backend import validation_service

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from system.backend import model_services, services
from system.dinov3.encoder import PREPROCESSING, sha256
from system.model_sync.catalog import discover_models, resolve_saved_model_path
from system.model_sync.layout import get_model_layout


def _make_fake_dinov3_assets(target_dir: Path):
    checkpoint_file = target_dir / "checkpoint.pt"
    checkpoint_file.write_bytes(b"dummy_checkpoint_data_for_test")
    checkpoint_sha = hashlib.sha256(checkpoint_file.read_bytes()).hexdigest()

    weights_file = target_dir / "encoder_weights.pth"
    weights_file.write_bytes(b"dummy_encoder_weights_for_test")
    weights_sha = hashlib.sha256(weights_file.read_bytes()).hexdigest()

    code_dir = target_dir / "encoder_code"
    (code_dir / "dinov3" / "hub").mkdir(parents=True, exist_ok=True)
    (code_dir / "dinov3" / "hub" / "backbones.py").write_text("# mock", encoding="utf-8")

    manifest_payload = {
        "schema_version": 1,
        "backend": "dinov3",
        "display_name": "Neri1.1",
        "checkpoint": "checkpoint.pt",
        "checkpoint_sha256": checkpoint_sha,
        "encoder_weights": "encoder_weights.pth",
        "encoder_sha256": weights_sha,
        "encoder_code": "encoder_code",
        "architecture": "dinov3_vitb16",
        "head_type": "ridge_within",
        "feature_dim": 768,
        "preprocessing": PREPROCESSING,
        "event_aggregation": "complete_sequence",
        "requires_detector": True,
        "supports_video_fast": False,
        "supports_video_all": False,
    }
    manifest_file = target_dir / "joint.neri.json"
    manifest_file.write_text(json.dumps(manifest_payload), encoding="utf-8")
    return manifest_file, checkpoint_file, weights_file, manifest_payload


def test_dinov3_catalog_discovery_and_hiding_referenced_weights(tmp_path):
    layout = get_model_layout(tmp_path)
    manifest, checkpoint, weights, _ = _make_fake_dinov3_assets(layout.cls_user)

    models = discover_models(layout, "cls")
    assert len(models) == 1
    model = models[0]
    assert model.name == "Neri1.1"
    assert model.backend == "dinov3"
    assert model.architecture == "dinov3_vitb16"
    assert model.feature_dim == 768
    assert model.requires_detector is True
    assert model.supports_video_fast is True
    assert model.supports_video_all is False
    assert model.checkpoint_path == str(checkpoint.resolve())
    assert model.local_learning_mode is None
    assert model_services._to_model_info(model).local_learning_mode is None

    assert resolve_saved_model_path(str(checkpoint.resolve()), models) == str(
        manifest.resolve()
    )
    # Ensure neither checkpoint nor encoder_weights falls through as YOLO
    pt_models = [m for m in models if m.backend == "yolo"]
    assert pt_models == []


@pytest.mark.parametrize("declared", [False, True])
def test_tgef_catalog_and_full_video_validation_allow_existing_and_new_models(tmp_path, declared):
    layout = get_model_layout(tmp_path)
    manifest, _, _, payload = _make_fake_dinov3_assets(layout.cls_user)
    payload.update(inference_recipe="tgef", head_type="tgef", supports_video_all=declared)
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    model, = discover_models(layout, "cls")
    assert model.supports_video_all and model.supports_video_fast
    job_manager._validate_dino_job_options("larch.pt", str(manifest), "all")
    with pytest.raises(ValueError, match="LiteRT"):
        job_manager._validate_dino_job_options("larch.tflite", str(manifest), "all")
    with pytest.raises(ValueError, match="探测模型"):
        job_manager._validate_dino_job_options(None, str(manifest), "all")
    assert json.loads(manifest.read_text(encoding="utf-8")) == payload


def test_other_frozen_heads_do_not_inherit_tgef_video_support(tmp_path):
    layout = get_model_layout(tmp_path)
    manifest, _, _, payload = _make_fake_dinov3_assets(layout.cls_user)
    payload.update(inference_recipe="dual_evidence_c1", head_type="dual_evidence_c1")
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    model, = discover_models(layout, "cls")
    assert not model.supports_video_all
    with pytest.raises(ValueError, match="快速识别"):
        job_manager._validate_dino_job_options("larch.pt", str(manifest), "all")


def test_old_dinov3_manifest_is_hidden_from_catalog(tmp_path):
    layout = get_model_layout(tmp_path)
    old_pt = layout.cls_user / "old.pt"
    old_pt.write_bytes(b"legacy")
    old_manifest = layout.cls_user / "old.neri.json"
    old_manifest.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "backend": "dinov3",
                "checkpoint": "old.pt",
            }
        ),
        encoding="utf-8",
    )
    models = discover_models(layout, "cls")
    assert models == []


def test_catalog_propagates_local_learning_mode_for_candidate_tgef_and_partzoom(tmp_path):
    from system.backend import models as active_models
    from system.backend import models

    layout = get_model_layout(tmp_path)
    tgef_manifest, _, _, tgef_payload = _make_fake_dinov3_assets(layout.cls_user)
    tgef_payload = dict(
        tgef_payload,
        display_name="TGEF Local",
        head_type="tgef",
        inference_recipe="tgef",
        local_learning_mode="candidate_memory_v1",
    )
    tgef_manifest.write_text(json.dumps(tgef_payload), encoding="utf-8")

    partzoom_manifest, _, _, partzoom_payload = _make_fake_dinov3_assets(
        layout.cls_sync
    )
    partzoom_assets = {}
    for asset_name in ("constants", "localizer", "network1", "network2"):
        asset = layout.cls_sync / f"{asset_name}.npz"
        asset.write_bytes(asset_name.encode("utf-8"))
        partzoom_assets[asset_name] = {
            "path": asset.name,
            "sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
        }
    partzoom_payload = dict(
        partzoom_payload,
        display_name="PartZoom Local",
        head_type="partzoom_hybrid_with_history",
        inference_recipe="experiment_full",
        local_learning_mode="candidate_memory_v1",
        partzoom=partzoom_assets,
    )
    partzoom_manifest.write_text(json.dumps(partzoom_payload), encoding="utf-8")

    by_name = {model.name: model for model in discover_models(layout, "cls")}
    for name in ("TGEF Local", "PartZoom Local"):
        entry = by_name[name]
        assert entry.local_learning_mode == "candidate_memory_v1"
        info = model_services._to_model_info(entry)
        assert info.local_learning_mode == "candidate_memory_v1"
        assert info.model_dump()["local_learning_mode"] == "candidate_memory_v1"

    assert models.ModelInfo(
        name="legacy",
        path="legacy.neri.json",
        local_learning_mode="candidate_memory_v1",
    ).local_learning_mode == "candidate_memory_v1"
    assert active_models.ModelInfo(
        name="active",
        path="active.neri.json",
        local_learning_mode="candidate_memory_v1",
    ).local_learning_mode == "candidate_memory_v1"


def test_catalog_deduplicates_installed_models_by_name_and_encoder_backend(
    tmp_path, monkeypatch
):
    from system.model_sync import catalog

    layout = get_model_layout(tmp_path)
    pytorch_dir = tmp_path / "installed-pytorch"
    pytorch_dir.mkdir()
    pytorch_manifest, _, _, pytorch_payload = _make_fake_dinov3_assets(pytorch_dir)
    pytorch_payload = dict(pytorch_payload, display_name="Neri Same")
    pytorch_manifest.write_text(json.dumps(pytorch_payload), encoding="utf-8")

    duplicate_dir = tmp_path / "installed-pytorch-copy"
    duplicate_dir.mkdir()
    duplicate_manifest, _, _, duplicate_payload = _make_fake_dinov3_assets(duplicate_dir)
    duplicate_payload = dict(duplicate_payload, display_name="Neri Same")
    duplicate_manifest.write_text(json.dumps(duplicate_payload), encoding="utf-8")

    litert_dir = tmp_path / "installed-litert"
    litert_dir.mkdir()
    litert_manifest, _, _, litert_payload = _make_fake_dinov3_assets(litert_dir)
    litert_weights = litert_dir / "encoder_weights.tflite"
    litert_weights.write_bytes(b"dummy_litert_encoder_weights_for_test")
    litert_payload = dict(
        litert_payload,
        display_name="Neri Same",
        encoder_backend="litert",
        encoder_weights=litert_weights.name,
        encoder_litert_sha256=hashlib.sha256(litert_weights.read_bytes()).hexdigest(),
    )
    litert_manifest.write_text(json.dumps(litert_payload), encoding="utf-8")

    monkeypatch.setattr(
        catalog, "dinov3_component_status", lambda *, root: {"healthy": True}
    )
    monkeypatch.setattr(
        catalog,
        "installed_dinov3_manifests",
        lambda *, root: [pytorch_manifest, duplicate_manifest, litert_manifest],
    )

    models = discover_models(layout, "cls")

    assert [(model.name, model.encoder_backend) for model in models] == [
        ("Neri Same", "pytorch"),
        ("Neri Same", "litert"),
    ]


def test_model_services_exposes_fast_video_for_old_and_new_dinov3_manifests(
    tmp_path, monkeypatch
):
    layout = get_model_layout(tmp_path)
    old_manifest, _, _, old_payload = _make_fake_dinov3_assets(layout.cls_user)
    assert old_payload["supports_video_fast"] is False

    new_dir = layout.cls_sync
    new_manifest, _, _, new_payload = _make_fake_dinov3_assets(new_dir)
    new_payload = dict(new_payload, display_name="Neri1.2", supports_video_fast=True)
    new_manifest.write_text(json.dumps(new_payload), encoding="utf-8")

    monkeypatch.setattr(model_services, "get_model_layout", lambda: layout)
    models = model_services.list_available_classification_models()
    by_name = {model.name: model for model in models}
    assert set(by_name) == {"Neri1.1", "Neri1.2"}
    for model in by_name.values():
        assert model.supports_video_fast is True
        assert model.supports_video_all is False


def test_model_services_list_classes_without_loading_encoder(tmp_path, monkeypatch):
    manifest, checkpoint, _, _ = _make_fake_dinov3_assets(tmp_path)

    class MockDinoV3Model:
        classes = ["species_alpha", "species_beta", "species_gamma"]

        @classmethod
        def load(cls, path):
            assert Path(path).resolve() == checkpoint.resolve()
            return cls()

    import system.dinov3.model as dinov3_model_mod

    monkeypatch.setattr(dinov3_model_mod, "DinoV3RidgeWithinModel", MockDinoV3Model)

    classes = model_services.list_model_classes(str(manifest))
    assert [c.name for c in classes] == ["species_alpha", "species_beta", "species_gamma"]
    assert [c.id for c in classes] == [0, 1, 2]


def test_model_services_lists_c1_classes_from_the_verified_checkpoint(tmp_path):
    manifest, checkpoint, _, payload = _make_fake_dinov3_assets(tmp_path)
    checkpoint = checkpoint.with_suffix(".npz")
    bank = np.eye(2, 768, dtype=np.float32)
    np.savez(
        checkpoint, encoder_sha256=payload["encoder_sha256"],
        classes=["岩羊", "雪豹"], bank_x=bank, bank_y=[0, 1],
        bases=[0.65, 0.65], centers=bank, coef=bank, intercept=[0, 0],
        geom_scale=[[0, 0, 0], [1, 1, 1]], ml_scale=[0, 1], geo_scale=[0, 1],
        threshold=0.4, bank_sharp_median=5,
    )
    payload.update(head_type="dual_evidence_c1", inference_recipe="dual_evidence_c1",
                   checkpoint=checkpoint.name, checkpoint_sha256=sha256(checkpoint))
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    classes = model_services.list_model_classes(str(manifest))
    assert [(row.id, row.name, row.display_name) for row in classes] == [
        (0, "岩羊", "岩羊"), (1, "雪豹", "雪豹"),
    ]

    with checkpoint.open("ab") as stream:
        stream.write(b"corrupted")
    with pytest.raises(ValueError, match="classifier SHA-256 mismatch"):
        model_services.list_model_classes(str(manifest))


def test_tgef_manifest_catalog_and_frozen_learning(tmp_path):
    from system.backend.dinov3_learning import learning_status
    from system.dinov3.runtime import load_dinov3_model

    layout = get_model_layout(tmp_path)
    manifest, checkpoint, _, payload = _make_fake_dinov3_assets(layout.cls_user)
    checkpoint = checkpoint.with_suffix(".npz")
    bank = np.eye(3, 768)
    np.savez(checkpoint, encoder_sha256=payload["encoder_sha256"], classes=["甲", "乙"],
             bank_x=bank, bank_y=[0, 1, 1], coef=bank[:2], intercept=[0, 0],
             threshold=-1.25, bank_sharp_median=2.0, trust_keep=[True] * 3,
             tgef_scales=[[0, 1]] * 3)
    payload.update(head_type="tgef", inference_recipe="tgef", display_name="TGEF-test",
                   checkpoint=checkpoint.name, checkpoint_sha256=sha256(checkpoint))
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    entry = next(m for m in discover_models(layout, "cls") if m.name == "TGEF-test")
    info = model_services._to_model_info(entry)
    assert info.inference_recipe == "tgef"
    assert info.local_learning_mode is None
    status = learning_status(manifest, include_species=True)
    assert status["state"] == "blocked" and status["current_species"] == ["甲", "乙"]
    assert status["rejection"]["sequence_threshold"] == -1.25
    assert "target_unknown_recall" not in status["rejection"]
    runtime = load_dinov3_model(manifest, encoder_factory=MagicMock())
    assert runtime.classifier.uses_dual_evidence
    assert runtime.classifier.rejection_metadata["gate"] == "tgef"


def test_model_services_rejects_old_dinov3_and_reports_invalid_joint(tmp_path):
    old_manifest = tmp_path / "old.neri.json"
    old_manifest.write_text(
        json.dumps({"backend": "dinov3", "schema_version": 2}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="DINOv3联合模型无效"):
        model_services.list_model_classes(str(old_manifest))

    # New contract but missing asset
    missing_asset_manifest = tmp_path / "missing.neri.json"
    missing_asset_manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "backend": "dinov3",
                "architecture": "dinov3_vitb16",
                "head_type": "ridge_within",
                "feature_dim": 768,
                "preprocessing": PREPROCESSING,
                "event_aggregation": "complete_sequence",
                "requires_detector": True,
                "supports_video_fast": False,
                "supports_video_all": False,
                "encoder_sha256": "0" * 64,
                "checkpoint_sha256": "1" * 64,
                "checkpoint": "nonexistent.pt",
                "encoder_weights": "weights.pth",
                "encoder_code": "code",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="DINOv3联合模型无效"):
        model_services.list_model_classes(str(missing_asset_manifest))


def test_services_validate_dinov3_job_options(tmp_path):
    manifest, _, _, _ = _make_fake_dinov3_assets(tmp_path)

    # Requires detector
    with pytest.raises(ValueError, match="Neri1.1 分类模型必须同时选择探测模型。"):
        job_manager._validate_dino_job_options(None, str(manifest), "fast")

    # Rejects video_mode == 'all' with message recommending fast or skip
    with pytest.raises(ValueError, match="Neri1.1 暂不支持完整视频追踪，请使用快速识别或跳过视频。"):
        job_manager._validate_dino_job_options("detector.pt", str(manifest), "all")

    # Allows 'fast' and 'skip' during job options validation
    job_manager._validate_dino_job_options("detector.pt", str(manifest), "fast")
    job_manager._validate_dino_job_options("detector.pt", str(manifest), "skip")


def test_services_load_detector_attaches_dinov3_runtime(tmp_path, monkeypatch):
    manifest, _, _, _ = _make_fake_dinov3_assets(tmp_path)

    fake_classifier = SimpleNamespace(backend="dinov3")
    fake_runtime = SimpleNamespace(
        classifier=fake_classifier,
        registry=None,
        feedback=None,
        manifest_path=manifest,
    )

    import system.dinov3.runtime as dinov3_runtime_mod

    monkeypatch.setattr(
        dinov3_runtime_mod,
        "load_dinov3_model",
        lambda path, **kw: fake_runtime,
    )

    detect_file = tmp_path / "detect.pt"
    detect_file.write_bytes(b"weights")

    class MockImageProcessor:
        def __init__(self, model_path):
            self.model_path = model_path
            self.model = object()
            self.dino_classifier = None
            self.dino_registry = None
            self.dino_feedback = None
            self.dino_runtime = None

        def load_dino_classifier(self, classifier):
            self.dino_classifier = classifier

    import system.dino.image_processor as img_proc_mod

    monkeypatch.setattr(img_proc_mod, "ImageProcessor", MockImageProcessor)

    detector = job_manager._load_detector(str(detect_file), str(manifest))
    assert detector.dino_classifier is fake_classifier
    assert detector.dino_registry is None
    assert detector.dino_feedback is None
    assert detector.dino_runtime is fake_runtime


@pytest.mark.parametrize("legacy_fallback", [False, True])
@pytest.mark.parametrize("action", ["correct", "update"])
def test_neri_marking_saves_annotations_without_opening_v2_feedback(tmp_path, monkeypatch, action, legacy_fallback):
    from PIL import Image
    from system.backend.models import ValidationBatchMarkRequest
    from system.backend import validation_fast
    import system.training

    manifest, _, _, _ = _make_fake_dinov3_assets(tmp_path)
    photo = tmp_path / "animal.jpg"
    Image.new("RGB", (32, 24), "green").save(photo)
    validation_service._persist_validation_updates([(photo, {"物种名称": "A", "物种数量": "1", "检测框": []}, False)], tmp_path)
    enqueued = []
    monkeypatch.setattr(system.training, "get_queue", lambda: SimpleNamespace(
        enqueue=lambda path, data, **kw: enqueued.append((path, data, kw))))
    if legacy_fallback:
        monkeypatch.setattr(
            validation_service,
            "_learnable_observations_for_file",
            validation_service._learnable_observations_for_file,
        )
    request = ValidationBatchMarkRequest(input_path=str(tmp_path), file_paths=[str(photo)],
        action=action, species_name="B" if action == "update" else None,
        classification_model_path=str(manifest))
    updated = services.mark_validation_items(request)
    assert len(updated) == 1 and updated[0].validated is True
    # An explicit empty detection list overrides its stale automatic summary.
    # Only an explicit species update supplies a new human image label.
    expected = "B" if action == "update" else "空"
    assert updated[0].species == ([expected] if action == "update" else [])
    assert job_manager._load_detection_data_for_path(photo, [tmp_path])["物种名称"] == expected
    assert len(enqueued) == 1 and enqueued[0][2]["validated"] is True


def test_neri_direct_feedback_helpers_do_not_open_v2_state(tmp_path, monkeypatch):
    manifest, _, _, _ = _make_fake_dinov3_assets(tmp_path)
    assert validation_service._learnable_observations_for_file(str(manifest), tmp_path / "a.jpg") == []
