"""Detector preference is independent of the selected second-stage classifier."""
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest
from pydantic import ValidationError

from system.backend import acceleration as accel
from system.backend.models import CreateJobRequest, ModelInfo, ProcessingOptions
from system.dinov3 import tensorrt_video as trt


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    models = []
    for name, kind in [
        ("MDV6.tflite", "litert"), ("other.pt", "yolo"), ("MDV6.pt", "yolo"),
        ("md_v1000.0.0-larch.pt", "yolo"),
    ]:
        path = tmp_path / name
        path.write_bytes(name.encode())
        models.append(ModelInfo(name=name, backend=kind, path=str(path), supports_video_all=kind != "litert"))
    monkeypatch.setattr(trt, "has_profile", lambda: True)
    monkeypatch.setattr(trt, "compatible_detector", lambda models, selected: models[-1].path)
    return models


def request_for(path, mode, **kwargs):
    return CreateJobRequest(input_dir="photos", options=ProcessingOptions(
        model_path=path, classification_model_path="TGEF.neri.json",
        model_acceleration=mode, imgsz=1920, use_fp16=False, **kwargs,
    ))


@pytest.mark.parametrize("mode,old,new", [
    ("auto", 0, 3), ("auto", 1, 3), ("tensorrt_fp16", 1, 3), ("litert", 3, 0),
    ("pytorch", 0, 2), ("pytorch", 3, 3), ("pytorch", 1, 1),
])
def test_request_switches_only_detector_and_preserves_saved_preferences(catalog, mode, old, new):
    job = request_for(catalog[old].path, mode, enable_detection=True)
    effective = accel.resolve_request(job, lambda: catalog)
    assert effective.options.model_path == catalog[new].path
    assert effective.options.classification_model_path == "TGEF.neri.json"
    assert job.options.model_path == catalog[old].path
    assert job.options.imgsz == 1920 and job.options.use_fp16 is False
    accelerated = mode in ("auto", "tensorrt_fp16")
    assert effective.options.use_fp16 is accelerated
    assert effective.options.imgsz == (640 if accelerated else 1920)
    assert accel.resolve_request(effective, lambda: catalog) == effective


def test_auto_falls_back_without_a_compatible_engine_and_manual_unavailable_is_clear(catalog, monkeypatch):
    monkeypatch.setattr(trt, "compatible_detector", lambda *_: None)
    for model in catalog:
        job = request_for(model.path, "auto", enable_detection=True)
        assert accel.resolve_request(job, lambda: catalog) is job
        forced = request_for(model.path, "tensorrt_fp16", enable_detection=True)
        with pytest.raises(ValueError, match="NVIDIA"):
            accel.resolve_request(forced, lambda: catalog)
    with pytest.raises(ValueError, match="LiteRT"):
        accel.resolve_request(request_for(catalog[1].path, "litert", enable_detection=True), lambda: [])
    with pytest.raises(ValueError, match="PyTorch"):
        accel.resolve_request(request_for(catalog[0].path, "pytorch", enable_detection=True), lambda: [])
    with pytest.raises(ValueError, match="LiteRT"):
        accel.resolve_request(request_for(catalog[1].path, "litert", enable_detection=True,
                                          video_mode="all"), lambda: catalog)


def test_no_inventory_work_for_index_or_classification_only(catalog):
    for job in (request_for(catalog[0].path, "auto", enable_detection=False),
                request_for(None, "auto", enable_detection=True)):
        assert accel.resolve_request(job, lambda: pytest.fail("No detector requested")) is job
    with pytest.raises(ValidationError):
        ProcessingOptions(model_acceleration="other")


def test_settings_probe_and_persistence_use_same_resolution(catalog, monkeypatch, tmp_path):
    from system.backend import main_core as api
    from system.settings_manager import SettingsManager

    settings = SettingsManager(str(tmp_path))
    settings.save_settings(dict(selected_model=catalog[0].path, imgsz=1280, use_fp16=False))
    monkeypatch.setattr(api, "settings_manager", settings)
    monkeypatch.setattr(api, "list_available_models", lambda: catalog)
    monkeypatch.setattr(api, "list_available_classification_models", lambda: [])
    monkeypatch.setattr(api, "model_directory", lambda: tmp_path)
    monkeypatch.setattr(api, "classification_model_directory", lambda: tmp_path)
    monkeypatch.setattr(api, "load_species_types", lambda: {})
    monkeypatch.setattr(api, "missing_yolo_dependencies", lambda: [])
    monkeypatch.setattr(api, "detect_gpu_available", lambda: True)
    monkeypatch.setattr(api, "_GPU_PROBE_CACHE", None)
    monkeypatch.setattr(trt, "nvidia_available", lambda: True)
    client = TestClient(api.app)
    initial = client.get("/api/settings?probe_gpu=false").json()
    assert not initial["tensorrt_available"] and initial["tensorrt_model_path"] is None
    full = client.get("/api/settings").json()
    assert full["nvidia_gpu_available"] and full["tensorrt_available"]
    assert full["selected_model"] == full["tensorrt_model_path"] == catalog[-1].path
    assert full["settings"]["model_acceleration"] == "auto"
    assert full["settings"]["imgsz"] == 1280 and full["settings"]["use_fp16"] is False
    for mode in ("litert", "pytorch", "tensorrt_fp16", "auto"):
        r = client.put("/api/settings", json={"settings": {"model_acceleration": mode}})
        assert r.status_code == 200
        assert client.get("/api/settings").json()["settings"]["model_acceleration"] == mode
        assert settings.load_settings()["model_acceleration"] == mode
    assert client.put("/api/settings", json={"settings": {"model_acceleration": "garbage"}}).status_code == 400
    assert settings.load_settings()["model_acceleration"] == "auto"
    monkeypatch.setattr(trt, "nvidia_available", lambda: False)
    api.clear_gpu_probe_cache()
    other_gpu = client.get("/api/settings").json()
    assert other_gpu["gpu_available"] and not other_gpu["nvidia_gpu_available"]
    assert not other_gpu["tensorrt_available"]
    assert other_gpu["selected_model"] == catalog[0].path


def test_image_engine_batches_cover_each_original_and_fallback_as_a_unit():
    batches = []

    def predict(source, batch, **kw):
        assert kw["quantize"] == 16 and not kw["augment"]
        assert "half" not in kw
        batches.append(batch)
        return source

    engine = trt._Engine.__new__(trt._Engine)
    engine.yolo = SimpleNamespace(predict=predict)
    engine.predictor_class = object
    images = list(range(18))
    assert engine.predict(images, half=True, augment=True) == images
    assert batches == [8, 8, 2]
    engine.yolo.predict = lambda **kw: []
    calls = []
    detector = SimpleNamespace(
        _neri_video_engine=engine, _neri_backend="tensorrt",
        model=lambda xs, **kw: calls.append(xs) or xs,
    )
    assert trt.predict_images(detector, images) == images
    assert calls == [images]
    assert trt.backend_metadata(detector)["detector_backend"] == "pytorch"
    assert detector._neri_video_engine is None


def test_manual_pytorch_never_initializes_trt(catalog, monkeypatch):
    opts = ProcessingOptions(model_acceleration="pytorch", model_path=catalog[-1].path, imgsz=640, use_fp16=True)
    detector = SimpleNamespace(model_path=opts.model_path)
    monkeypatch.setattr(trt, "_load", lambda *_: pytest.fail("manual PyTorch must bypass TensorRT"))
    trt.configure_detector(detector, opts)
    assert trt.video_engine(detector, opts, 8) is None
    assert trt.backend_metadata(detector)["detector_backend"] == "pytorch"
