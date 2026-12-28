"""Multi-model LiteRT/PyTorch package, candidate persistence, and selection tests."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest

from system.backend import dinov3_learning as learning
from system.backend.model_services import _to_model_info
from system.dinov3.component import (
    dinov3_component_status,
    install_dinov3_component,
    installed_dinov3_manifests,
)
from system.dinov3.encoder import FEATURE_DIM, PREPROCESSING, sha256
from system.dinov3.litert_encoder import LiteRtDinoV3Encoder
from system.dinov3.runtime import CANDIDATE_MEMORY_MODE, load_dinov3_model, read_manifest
from system.model_sync.catalog import discover_models
from system.model_sync.layout import get_model_layout
from tests.test_dinov3_litert_runtime import FakeEncoderInterpreter, _make_litert_package
from tests.test_partzoom_litert import (
    _write_constants,
    _write_localizer,
    _write_network,
)


def test_patch_output_is_optional_and_batched(tmp_path):
    class PatchInterpreter(FakeEncoderInterpreter):
        def get_output_details(self):
            return super().get_output_details() + [
                dict(index=2, shape=(1, 196, 768), dtype=np.float32)
            ]

        def get_tensor(self, index):
            if index == 2:
                return np.broadcast_to(
                    self._current_input[:, :1, :1, 0],
                    (len(self._current_input), 196, 768),
                )
            return super().get_tensor(index)

    weights = tmp_path / "encoder.tflite"
    weights.touch()
    images = np.zeros((3, 224, 224, 3), np.float32)
    images[:, 0, 0, 0] = [1, 2, 3]
    encoder = LiteRtDinoV3Encoder(
        weights,
        batch_size=2,
        interpreter_factory=lambda **kwargs: PatchInterpreter(),
    )
    cls, patches = encoder.encode_with_patches(images)
    np.testing.assert_array_equal(cls, encoder.encode_nhwc(images))
    np.testing.assert_array_equal(patches[:, -1, -1], [1, 2, 3])
    legacy = LiteRtDinoV3Encoder(
        weights,
        interpreter_factory=lambda **kwargs: FakeEncoderInterpreter(),
    )
    with pytest.raises(ValueError, match="patch tokens"):
        legacy.encode_with_patches(images)


def _write_numpy_partzoom_assets(directory: Path, class_names: list[str]):
    directory.mkdir(parents=True, exist_ok=True)
    localizer = directory / "localizer.npz"
    _write_localizer(localizer)
    _write_network(directory / "network1.npz", classes=len(class_names), seed=21)
    _write_network(directory / "network2.npz", classes=len(class_names), seed=22)
    constants = directory / "constants.npz"
    _write_constants(constants, classes=len(class_names))
    with np.load(constants, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["classes"] = np.asarray(class_names)
    np.savez_compressed(constants, **arrays)
    return {
        key: {
            "path": f"partzoom-assets/{key}.npz",
            "sha256": sha256(directory / f"{key}.npz"),
        }
        for key in ("constants", "localizer", "network1", "network2")
    }


def _write_tgef_checkpoint(path: Path, encoder_sha256: str, threshold: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    bank = np.eye(3, FEATURE_DIM, dtype=np.float32)
    np.savez(
        path,
        encoder_sha256=encoder_sha256,
        classes=["A", "B"],
        bank_x=bank,
        bank_y=[0, 1, 1],
        coef=bank[:2],
        intercept=[0, 0],
        threshold=threshold,
        bank_sharp_median=2.0,
        trust_keep=[True] * 3,
        tgef_scales=[[0, 1]] * 3,
    )
    return sha256(path)


def _refresh_tgef_manifest(source: Path, threshold: float):
    manifest = source / "Neri-TGEF-48.neri.json"
    payload = json.loads(manifest.read_text("utf8"))
    checkpoint = source / payload["checkpoint"]
    payload["checkpoint_sha256"] = _write_tgef_checkpoint(
        checkpoint, payload["encoder_sha256"], threshold
    )
    manifest.write_text(json.dumps(payload, indent=2), encoding="utf8")
    return manifest, payload


def _make_cpu_bundle(tmp_path: Path, *, threshold: float = 101.0):
    base_manifest, base_payload, *_ = _make_litert_package(tmp_path)
    source = base_manifest.parent
    class_names = ["A", "B"]
    partzoom = _write_numpy_partzoom_assets(
        source / "partzoom-assets", class_names
    )
    part_payload = dict(base_payload)
    part_payload.pop("calibration", None)
    part_payload.pop("calibration_sha256", None)
    part_payload.update(
        local_learning_mode=CANDIDATE_MEMORY_MODE,
        head_type="partzoom_hybrid_with_history",
        display_name="Neri-PartZoom-48",
        partzoom=partzoom,
    )
    part_manifest = source / "Neri-PartZoom-48.neri.json"
    base_manifest.unlink()
    part_manifest.write_text(json.dumps(part_payload, indent=2), encoding="utf8")

    tgef_payload = dict(part_payload)
    tgef_payload.pop("partzoom")
    tgef_payload.update(
        inference_recipe="tgef",
        head_type="tgef",
        display_name="Neri-TGEF-48",
        checkpoint="Neri-TGEF-48/tgef.npz",
    )
    tgef_manifest = source / "Neri-TGEF-48.neri.json"
    tgef_payload["checkpoint_sha256"] = _write_tgef_checkpoint(
        source / tgef_payload["checkpoint"],
        tgef_payload["encoder_sha256"],
        threshold,
    )
    tgef_manifest.write_text(json.dumps(tgef_payload, indent=2), encoding="utf8")
    (source / "package_inventory.json").write_text(
        json.dumps(
            {
                "name": "Neri-TGEF-48",
                "runtime": "cpu",
                "manifests": [tgef_manifest.name, part_manifest.name],
            },
            indent=2,
        ),
        encoding="utf8",
    )
    return source, tgef_manifest, part_manifest, tgef_payload


def _write_pytorch_tgef_user_manifest(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    assets = directory / "user-pytorch-assets"
    assets.mkdir(parents=True, exist_ok=True)
    weights = assets / "encoder.pth"
    weights.write_bytes(b"fake-pytorch-encoder")
    encoder_sha256 = sha256(weights)
    code = assets / "encoder-code"
    (code / "dinov3" / "hub").mkdir(parents=True, exist_ok=True)
    (code / "LICENSE.md").write_text("license", encoding="utf8")
    (code / "dinov3" / "hub" / "backbones.py").write_text(
        "backbones", encoding="utf8"
    )
    checkpoint = assets / "tgef.npz"
    checkpoint_sha256 = _write_tgef_checkpoint(checkpoint, encoder_sha256, 101.0)
    payload = {
        "schema_version": 1,
        "backend": "dinov3",
        "architecture": "dinov3_vitb16",
        "head_type": "tgef",
        "inference_recipe": "tgef",
        "display_name": "Neri-TGEF-48",
        "feature_dim": FEATURE_DIM,
        "preprocessing": PREPROCESSING,
        "event_aggregation": "complete_sequence",
        "requires_detector": True,
        "supports_video_fast": True,
        "supports_video_all": True,
        "checkpoint": "user-pytorch-assets/tgef.npz",
        "checkpoint_sha256": checkpoint_sha256,
        "encoder_sha256": encoder_sha256,
        "encoder_backend": "pytorch",
        "encoder_weights": "user-pytorch-assets/encoder.pth",
        "encoder_code": "user-pytorch-assets/encoder-code",
        "local_learning_mode": CANDIDATE_MEMORY_MODE,
    }
    manifest = directory / "Neri-TGEF-48.neri.json"
    manifest.write_text(json.dumps(payload, indent=2), encoding="utf8")
    return manifest


class FakeCpuEncoder:
    def __init__(self, weights, digest=None, *, device=None, **kwargs):
        self.weights = weights
        self.device = "cpu"
        self.batch_size = 16

    @staticmethod
    def _cls(nhwc):
        means = nhwc.mean(axis=(1, 2), dtype=np.float32)
        cls = np.zeros((len(nhwc), FEATURE_DIM), np.float32)
        cls[:, :3] = means[:, :3]
        cls[:, 3] = 0.25
        return cls / np.maximum(
            np.linalg.norm(cls, axis=1, keepdims=True), 1e-8
        )

    def encode(self, crops, *, array_color="rgb"):
        cls = np.zeros((len(crops), FEATURE_DIM), np.float32)
        cls[:, 0] = 1.0
        return cls

    def encode_nhwc(self, nhwc):
        return self._cls(np.asarray(nhwc, np.float32))

    def encode_with_patches(self, nhwc):
        batch = np.asarray(nhwc, np.float32)
        patches = np.zeros((len(batch), 196, FEATURE_DIM), np.float32)
        patches[:, :, :3] = batch[:, 8:232:16, 8:232:16, :].reshape(
            len(batch), 196, 3
        )
        patches[:, :, 3] = 0.25
        patches[:, :, 4:] = 0.125
        return self._cls(batch), patches


def test_cpu_multi_model_component_installs_discovers_and_loads(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "memory"))
    source, tgef_manifest, part_manifest, _payload = _make_cpu_bundle(tmp_path)
    layout = get_model_layout(tmp_path / "res")
    status = install_dinov3_component(
        root=layout.dinov3_root,
        seed_dir=source,
        runtime_choice="cpu",
    )
    assert status["healthy"] and status["manifest"] == tgef_manifest.name
    assert status["encoder_backend"] == "litert"
    assert status["runtime_choice"] == "cpu"
    assert {
        path.name for path in installed_dinov3_manifests(root=layout.dinov3_root)
    } == {tgef_manifest.name, part_manifest.name}

    user_manifest = _write_pytorch_tgef_user_manifest(layout.cls_user)
    assert read_manifest(user_manifest)["supports_video_all"] is True
    discovered = discover_models(layout, "cls")
    same_name = [model for model in discovered if model.name == "Neri-TGEF-48"]
    assert {model.encoder_backend for model in same_name} == {"litert", "pytorch"}
    assert all(model.local_learning_mode == CANDIDATE_MEMORY_MODE for model in same_name)
    info = _to_model_info(same_name[0])
    assert info.local_learning_mode == CANDIDATE_MEMORY_MODE

    photo = tmp_path / "image.png"
    rng = np.random.default_rng(17)
    Image.fromarray(rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)).save(photo)
    tgef_runtime = load_dinov3_model(
        layout.dinov3_root / tgef_manifest.name,
        encoder_factory=FakeCpuEncoder,
    )
    part_runtime = load_dinov3_model(
        layout.dinov3_root / part_manifest.name,
        encoder_factory=FakeCpuEncoder,
    )
    assert tgef_runtime.classifier.classes == ("A", "B")
    assert part_runtime.classifier.uses_partzoom
    with Image.open(photo) as image:
        assert tgef_runtime.classifier.classify_crops([image])[0].best_known_species in {"A", "B"}
        assert part_runtime.classifier.classify_crops([image])[0].best_known_species in {"A", "B"}
    tgef_classifier = tgef_runtime.classifier
    part_classifier = part_runtime.classifier
    tgef_runtime.close()
    part_runtime.close()
    assert tgef_runtime.classifier is None
    assert part_runtime.classifier is None
    assert tgef_classifier.encoder is None
    assert tgef_classifier.local_sample_provider is None
    assert part_classifier.encoder is None
    assert part_classifier.partzoom.encoder is None


def test_component_rejects_incomplete_multi_manifest_inventory(tmp_path):
    source, tgef_manifest, _part_manifest, _payload = _make_cpu_bundle(tmp_path)
    inventory = source / "package_inventory.json"
    receipt = json.loads(inventory.read_text("utf8"))
    receipt["manifests"] = [tgef_manifest.name]
    inventory.write_text(json.dumps(receipt), encoding="utf8")
    status = dinov3_component_status(root=source)
    assert not status["healthy"]
    assert "联合模型包清单" in status["message"]


def test_default_distribution_client_enables_current_and_install_reuse(
    tmp_path, monkeypatch
):
    source, tgef_manifest, _part_manifest, _payload = _make_cpu_bundle(
        tmp_path / "source"
    )
    calls = {}

    class FakeDistributionClient:
        def __init__(self, **kwargs):
            calls.update(kwargs)

        def download_tree(self, prefix, target, **kwargs):
            shutil.copytree(source, target, dirs_exist_ok=True)

    from system.dinov3 import distribution

    monkeypatch.setattr(
        distribution, "DinoV3DistributionClient", FakeDistributionClient
    )
    root = tmp_path / "installed" / "DINOv3"
    status = install_dinov3_component(root=root, runtime_choice="cpu")
    assert status["healthy"] and status["manifest"] == tgef_manifest.name
    assert calls["current"] is True
    assert Path(calls["installed_dir"]).resolve() == root.resolve()


def _make_gpu_bundle(tmp_path: Path, torch):
    from system.dinov3.partzoom_torch import (
        PartZoom5ChimeraNet,
        SpatialPartLocalizer,
    )

    _base_manifest, _base_payload, base_model, *_ = _make_litert_package(
        tmp_path / "base"
    )
    source = tmp_path / "gpu-package"
    source.mkdir()
    weights = source / "encoder.pth"
    weights.write_bytes(b"fake-pytorch-encoder")
    encoder_sha256 = sha256(weights)
    code = source / "encoder-code"
    (code / "dinov3" / "hub").mkdir(parents=True, exist_ok=True)
    (code / "LICENSE.md").write_text("license", encoding="utf8")
    (code / "dinov3" / "hub" / "backbones.py").write_text(
        "backbones", encoding="utf8"
    )

    tgef_checkpoint = source / "tgef" / "tgef.npz"
    tgef_checkpoint_sha256 = _write_tgef_checkpoint(
        tgef_checkpoint, encoder_sha256, 101.0
    )
    tgef_payload = {
        "schema_version": 1,
        "backend": "dinov3",
        "architecture": "dinov3_vitb16",
        "head_type": "tgef",
        "inference_recipe": "tgef",
        "display_name": "Neri-TGEF-48",
        "feature_dim": FEATURE_DIM,
        "preprocessing": PREPROCESSING,
        "event_aggregation": "complete_sequence",
        "requires_detector": True,
        "supports_video_fast": True,
        "supports_video_all": True,
        "checkpoint": "tgef/tgef.npz",
        "checkpoint_sha256": tgef_checkpoint_sha256,
        "encoder_sha256": encoder_sha256,
        "encoder_backend": "pytorch",
        "encoder_precision": "float32",
        "encoder_weights": "encoder.pth",
        "encoder_code": "encoder-code",
        "local_learning_mode": CANDIDATE_MEMORY_MODE,
    }
    tgef_manifest = source / "Neri-TGEF-48.neri.json"
    tgef_manifest.write_text(json.dumps(tgef_payload, indent=2), encoding="utf8")

    part_dir = source / "partzoom"
    part_dir.mkdir()
    checkpoint = part_dir / "history.neri-model"
    base_model.metadata["encoder_sha256"] = encoder_sha256
    base_model.metadata["preprocessing"] = PREPROCESSING
    base_model.save(checkpoint)
    constants = part_dir / "constants.npz"
    _write_constants(constants, classes=2)
    with np.load(constants, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["classes"] = np.asarray(["A", "B"])
    np.savez_compressed(constants, **arrays)

    torch.manual_seed(51)
    localizer = SpatialPartLocalizer().eval()
    torch.save(localizer.state_dict(), part_dir / "localizer.pt")
    for index, seed in enumerate((52, 53), start=1):
        torch.manual_seed(seed)
        network = PartZoom5ChimeraNet(2).eval()
        torch.save(network.state_dict(), part_dir / f"network{index}.pt")

    part_payload = {
        "schema_version": 1,
        "backend": "dinov3",
        "architecture": "dinov3_vitb16",
        "head_type": "partzoom_hybrid_with_history",
        "inference_recipe": "experiment_full",
        "display_name": "Neri-PartZoom-48",
        "feature_dim": FEATURE_DIM,
        "preprocessing": PREPROCESSING,
        "event_aggregation": "complete_sequence",
        "requires_detector": True,
        "supports_video_fast": True,
        "supports_video_all": False,
        "checkpoint": "partzoom/history.neri-model",
        "checkpoint_sha256": sha256(checkpoint),
        "encoder_sha256": encoder_sha256,
        "encoder_backend": "pytorch",
        "encoder_weights": "encoder.pth",
        "encoder_code": "encoder-code",
        "local_learning_mode": CANDIDATE_MEMORY_MODE,
        "partzoom": {
            key: {
                "path": f"partzoom/{filename}",
                "sha256": sha256(part_dir / filename),
            }
            for key, filename in (
                ("constants", "constants.npz"),
                ("localizer", "localizer.pt"),
                ("network1", "network1.pt"),
                ("network2", "network2.pt"),
            )
        },
    }
    part_manifest = source / "Neri-PartZoom-48.neri.json"
    part_manifest.write_text(json.dumps(part_payload, indent=2), encoding="utf8")
    (source / "package_inventory.json").write_text(
        json.dumps(
            {
                "name": "Neri-TGEF-48",
                "runtime": "gpu",
                "manifests": [tgef_manifest.name, part_manifest.name],
            },
            indent=2,
        ),
        encoding="utf8",
    )
    return source, tgef_manifest, part_manifest


def test_pytorch_multi_model_package_validates_and_loads(tmp_path):
    torch = pytest.importorskip("torch")
    from torch.nn import functional as torch_F

    class FakeTorchBackbone:
        def forward_features(self, images):
            means = images.mean(dim=(2, 3))
            cls = torch.zeros(
                (len(images), FEATURE_DIM), dtype=torch.float32
            )
            cls[:, :3] = means
            cls[:, 3] = 0.25
            cls = torch_F.normalize(cls, dim=-1)
            patches = torch.zeros(
                (len(images), 196, FEATURE_DIM), dtype=torch.float32
            )
            patches[:, :, :3] = means[:, None, :]
            patches[:, :, 3] = 0.25
            patches[:, :, 4:] = 0.125
            return {
                "x_norm_clstoken": cls,
                "x_norm_patchtokens": patches,
            }

    class FakeTorchEncoder:
        def __init__(self, weights, code, digest, *, device=None, **kwargs):
            self.device = "cpu"
            self.batch_size = 2
            self.model = FakeTorchBackbone()

        def encode(self, crops, *, array_color="rgb"):
            cls = np.zeros((len(crops), FEATURE_DIM), np.float32)
            cls[:, 0] = 1.0
            return cls

    source, tgef_manifest, part_manifest = _make_gpu_bundle(tmp_path, torch)
    status = dinov3_component_status(root=source)
    assert status["healthy"] and status["encoder_backend"] == "pytorch"
    assert status["manifest"] == tgef_manifest.name
    assert status["display_name"] == "Neri-TGEF-48"
    installed_root = tmp_path / "installed-gpu"
    installed_status = install_dinov3_component(
        root=installed_root,
        seed_dir=source,
        runtime_choice="gpu",
    )
    assert installed_status["healthy"]
    assert installed_status["runtime_choice"] == "gpu"
    assert installed_status["manifest"] == tgef_manifest.name

    tgef_runtime = load_dinov3_model(
        installed_root / tgef_manifest.name,
        encoder_factory=FakeTorchEncoder,
    )
    part_runtime = load_dinov3_model(
        installed_root / part_manifest.name,
        encoder_factory=FakeTorchEncoder,
    )
    image = Image.fromarray(
        np.random.default_rng(29).integers(0, 256, (100, 120, 3), dtype=np.uint8)
    )
    assert tgef_runtime.classifier.classify_crops([image])[0].best_known_species in {
        "A",
        "B",
    }
    assert part_runtime.classifier.classify_crops([image])[0].best_known_species in {
        "A",
        "B",
    }
    tgef_runtime.close()
    part_runtime.close()


def test_cpu_update_preserves_candidates_and_supports_corrections(
    tmp_path, monkeypatch
):
    from system.dinov3 import litert_encoder

    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "memory"))
    monkeypatch.setattr(
        litert_encoder,
        "LiteRtDinoV3Encoder",
        lambda path, digest, **kwargs: LiteRtDinoV3Encoder(
            path,
            digest,
            interpreter_factory=lambda **opts: FakeEncoderInterpreter(),
        ),
    )
    source, tgef_manifest, part_manifest, _payload = _make_cpu_bundle(tmp_path)
    root = tmp_path / "installed"
    photo = tmp_path / "image.png"
    Image.new("RGB", (100, 80), "white").save(photo)
    box = dict(物种="local", bbox=[12, 12, 70, 60], observation_id="box")
    for version in (1, 2):
        _refresh_tgef_manifest(source, 100 + version)
        status = install_dinov3_component(
            root=root,
            seed_dir=source,
            runtime_choice="cpu",
        )
        assert status["healthy"] and status["manifest"] == tgef_manifest.name
        installed = root / tgef_manifest.name
        if version == 1:
            learning.stage_feedback(
                installed, tmp_path, photo, box, "correct", "add"
            )
            assert learning.update_model(installed)["updated_count"] == 1
    assert learning.learning_status(root / part_manifest.name)[
        "learned_species_counts"
    ] == {"local": 1}

    from system.backend import dinov3_maintenance

    settings = tmp_path / "settings.json"
    selected = str(root / part_manifest.name)
    settings.write_text(
        json.dumps({"selected_classification_model": selected}), encoding="utf8"
    )
    monkeypatch.setattr(dinov3_maintenance, "_component_root", lambda: root)
    dinov3_maintenance._migrate_selected_classification_model(
        dict(
            settings_path=settings,
            selected_component=True,
            saved_value=selected,
        ),
        status,
    )
    assert (
        json.loads(settings.read_text("utf8"))["selected_classification_model"]
        == selected
    )

    runtime = load_dinov3_model(installed)
    with Image.open(photo) as image:
        result = runtime.classifier.classify_crops([image])[0]
    assert result.threshold == 102 and not result.accepted
    assert result.candidates[0]["name"] == "local"
    runtime.close()

    learning.stage_feedback(
        installed,
        tmp_path,
        photo,
        dict(box, 物种="corrected"),
        "correct",
        "edit",
    )
    learning.update_model(installed)
    learning_result = learning.learning_status(installed, include_species=True)
    assert learning_result["learned_species_counts"] == {"corrected": 1}
    assert learning_result["original_species"] == ["A", "B"]
    assert learning_result["tgef_adaptation"]["mode"] == "auto_full"
    assert learning_result["current_species"] == ["A", "B", "corrected"]
    installed_payload = read_manifest(installed)
    checkpoint = root / installed_payload["checkpoint"]
    assert sha256(checkpoint) == installed_payload["checkpoint_sha256"]

    (source / "partzoom-assets" / "network1.npz").write_bytes(b"bad")
    with pytest.raises(RuntimeError, match="Part-Zoom network1"):
        install_dinov3_component(root=root, seed_dir=source)
    assert learning.learning_status(installed)["learned_count"] == 1


def test_candidate_memory_encodes_tgef_and_partzoom_with_inference_crop(
    tmp_path, monkeypatch
):
    from system.dinov3 import litert_encoder

    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "memory"))
    monkeypatch.setattr(
        litert_encoder,
        "LiteRtDinoV3Encoder",
        lambda path, digest, **kwargs: LiteRtDinoV3Encoder(
            path,
            digest,
            interpreter_factory=lambda **opts: FakeEncoderInterpreter(),
        ),
    )
    source, tgef_manifest, part_manifest, _payload = _make_cpu_bundle(tmp_path)
    photo = tmp_path / "candidate.png"
    Image.new("RGB", (100, 80), "white").save(photo)
    tight_calls = []
    original_load_crop = learning._load_crop

    def record_crop(data, *, tight=False):
        tight_calls.append(tight)
        return original_load_crop(data, tight=tight)

    monkeypatch.setattr(learning, "_load_crop", record_crop)
    for index, manifest in enumerate((tgef_manifest, part_manifest)):
        learning.stage_feedback(
            manifest,
            tmp_path,
            photo,
            dict(
                物种=f"local-{index}",
                bbox=[12, 12, 70, 60],
                observation_id=f"box-{index}",
            ),
            "correct",
            f"operation-{index}",
        )
        assert learning.update_model(manifest)["updated_count"] == 1
    assert tight_calls == [True, True]
