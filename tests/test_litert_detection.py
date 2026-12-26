"""LiteRT detection fallback used when PyTorch is not installed."""
from __future__ import annotations
from system.backend import job_manager

import importlib.util
import os
from pathlib import Path
import threading

import numpy as np
import pytest

from system.dino.litert_detector import LiteRtDetector, _nms, read_model_classes
from system.dino.litert_image_processor import LiteRtImageProcessor
from system.model_sync.catalog import discover_models
from system.model_sync.layout import ModelLayout


class FakeInterpreter:
    def __init__(self, output, *, input_shape=(1, 640, 640, 3)):
        self.output = np.asarray(output, dtype=np.float32)
        self.input_shape = input_shape
        self.input = None

    def allocate_tensors(self):
        return None

    def get_input_details(self):
        return [
            {
                "shape": np.asarray(self.input_shape),
                "dtype": np.float32,
                "index": 0,
                "quantization": (0.0, 0),
            }
        ]

    def get_output_details(self):
        return [
            {
                "shape": np.asarray(self.output.shape),
                "dtype": np.float32,
                "index": 1,
                "quantization": (0.0, 0),
            }
        ]

    def set_tensor(self, _index, tensor):
        self.input = tensor

    def invoke(self):
        return None

    def get_tensor(self, _index):
        return self.output


def _model_file(tmp_path: Path) -> Path:
    path = tmp_path / "detector.tflite"
    path.write_bytes(b"fake-tflite")
    (tmp_path / "detector.labels.txt").write_text(
        "animal,0\nperson,1\nvehicle,2\n", encoding="utf-8"
    )
    return path


def test_sidecar_labels_are_read_without_loading_litert(tmp_path):
    path = _model_file(tmp_path)
    assert read_model_classes(path, class_count=3) == {
        0: "animal",
        1: "person",
        2: "vehicle",
    }


@pytest.mark.skipif(os.name != "nt", reason="Windows native model path")
def test_unicode_install_prefix_keeps_file_mapping(tmp_path, monkeypatch):
    directory = tmp_path / "Neri 离线验收"
    directory.mkdir()
    model = _model_file(directory)
    monkeypatch.chdir(directory)
    calls = []

    def factory(*, model_path, num_threads):
        assert model_path.isascii() and Path(model_path).samefile(model)
        calls.append(model_path)
        return FakeInterpreter(np.zeros((1, 1, 6), dtype=np.float32))

    LiteRtDetector(model, interpreter_factory=factory)
    assert calls == [model.name]
    assert Path.cwd() == directory


def test_unicode_detector_uses_model_bytes_when_native_path_open_fails(tmp_path):
    directory = tmp_path / "Neri 离线验收"
    directory.mkdir()
    model = _model_file(directory)
    calls = []

    def factory(**kwargs):
        calls.append(kwargs)
        if "model_path" in kwargs:
            raise ValueError(f"Could not open '{kwargs['model_path']}'.The model allocation is null/empty")
        return FakeInterpreter(np.zeros((1, 1, 6), dtype=np.float32))

    detector = LiteRtDetector(model, interpreter_factory=factory)
    assert detector.names[0] == "animal"
    assert len(calls) == 2
    assert calls[1] == {"model_content": b"fake-tflite", "num_threads": calls[0]["num_threads"]}


def test_unicode_fallback_reports_the_actual_model_error(tmp_path):
    from system.litert_runtime import create_interpreter

    model = tmp_path / "损坏.tflite"
    model.write_bytes(b"bad model")

    def factory(**kwargs):
        if "model_path" in kwargs:
            raise ValueError("Could not open model")
        assert kwargs == {"model_content": b"bad model", "num_threads": 1}
        raise ValueError("Invalid FlatBuffer")

    with pytest.raises(ValueError, match="Invalid FlatBuffer"):
        create_interpreter(model, num_threads=1, interpreter_factory=factory)


@pytest.mark.parametrize("filename,error", [
    ("ascii.tflite", "Could not open 'ascii.tflite'."),
    ("损坏.tflite", "Model provided has model identifier 'bad'"),
])
def test_litert_does_not_retry_unrelated_failures(tmp_path, monkeypatch, filename, error):
    monkeypatch.chdir(tmp_path)
    model = Path(filename)
    model.write_bytes(b"invalid")
    calls = []

    def factory(**kwargs):
        calls.append(kwargs)
        raise ValueError(error)

    with pytest.raises(ValueError) as exc:
        LiteRtDetector(model, interpreter_factory=factory)
    assert str(exc.value) == error
    assert len(calls) == 1 and "model_path" in calls[0]


def test_end2end_detector_decodes_normalized_boxes(tmp_path):
    output = np.asarray(
        [
            [
                [0.25, 0.25, 0.75, 0.75, 0.9, 0],
                [0.10, 0.10, 0.20, 0.20, 0.8, 1],
            ]
        ],
        dtype=np.float32,
    )
    detector = LiteRtDetector(
        _model_file(tmp_path),
        interpreter_factory=lambda **_kwargs: FakeInterpreter(output),
    )
    rgb = np.full((100, 100, 3), 127, dtype=np.uint8)
    detections = detector.predict(rgb)

    assert [item.class_id for item in detections] == [0, 1]
    assert detections[0].confidence == pytest.approx(0.9)
    assert detections[0].x1 == pytest.approx(25.0, abs=1e-3)
    assert detections[0].y1 == pytest.approx(25.0, abs=1e-3)
    assert detections[0].x2 == pytest.approx(75.0, abs=1e-3)
    assert detections[0].y2 == pytest.approx(75.0, abs=1e-3)


@pytest.mark.parametrize(
    "input_shape, channels_first",
    [
        ((1, 3, 8, 8), True),
        ((1, 8, 8, 3), False),
    ],
)
def test_detector_accepts_square_rgb_layouts_and_prepares_input_tensor(
    tmp_path, input_shape, channels_first
):
    output = np.zeros((1, 1, 6), dtype=np.float32)
    interpreter = FakeInterpreter(output, input_shape=input_shape)
    detector = LiteRtDetector(
        _model_file(tmp_path),
        interpreter_factory=lambda **_kwargs: interpreter,
    )
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    rgb[..., 0] = 255
    rgb[..., 1] = 64

    assert detector.predict(rgb) == []

    expected = np.zeros((8, 8, 3), dtype=np.float32)
    expected[..., 0] = 1.0
    expected[..., 1] = 64 / 255
    if channels_first:
        expected = expected.transpose(2, 0, 1)[None]
    else:
        expected = expected[None]
    assert detector.channels_first is channels_first
    assert detector.input_size == 8
    assert interpreter.input.shape == input_shape
    assert interpreter.input.dtype == np.float32
    np.testing.assert_allclose(interpreter.input, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    "input_shape, error",
    [
        ((1, 3, 8, 6), "尺寸"),
        ((1, 8, 6, 3), "尺寸"),
        ((1, 3, 0, 0), "尺寸"),
        ((1, 0, 0, 3), "尺寸"),
        ((1, 3, -1, -1), "尺寸"),
        ((1, -1, -1, 3), "尺寸"),
        ((1, 4, 8, 8), "通道"),
        ((1, 8, 8, 4), "通道"),
    ],
)
def test_detector_rejects_invalid_input_size_and_channels(
    tmp_path, input_shape, error
):
    output = np.zeros((1, 1, 6), dtype=np.float32)
    interpreter = FakeInterpreter(output, input_shape=input_shape)

    with pytest.raises(ValueError, match=error):
        LiteRtDetector(
            _model_file(tmp_path),
            interpreter_factory=lambda **_kwargs: interpreter,
        )


@pytest.mark.parametrize("channels_first", [True, False])
def test_raw_detector_preserves_inclusive_thresholds_class_order_and_ties(tmp_path, channels_first):
    output = np.zeros((1, 7, 8), dtype=np.float32)
    output[0, :, :4] = [
        [16, 16, 32, 48],  # cx
        [16, 16, 16, 16],  # cy
        [32, 32, 32, 32],  # w
        [32, 32, 32, 32],  # h
        [0, 0.5, 0.5, 0.5],
        [0.9, 0, 0, 0],
        [0, 0, 0, 0],
    ]
    if not channels_first:
        output = output.transpose(0, 2, 1)
    detector = LiteRtDetector(
        _model_file(tmp_path),
        interpreter_factory=lambda **_kwargs: FakeInterpreter(output),
        max_detections=3,
    )
    rgb = np.zeros((640, 640, 3), dtype=np.uint8)

    # The first and third class-0 anchors have exactly 1/3 IoU.
    result = detector.predict(rgb, confidence=0.5, iou=1 / 3)
    assert [(box.class_id, box.x1) for box in result] == [(0, 0), (0, 16), (0, 32)]
    result = detector.predict(rgb, confidence=0.5, iou=0.3)
    assert [(box.class_id, box.x1) for box in result] == [(0, 0), (0, 32), (1, 0)]
    result = detector.predict(rgb, confidence=0.5, iou=0.3, classes=[1])
    assert [(box.class_id, box.x1) for box in result] == [(1, 0)]


def test_nms_clamps_small_union_before_thresholding():
    box = [0, 0, 0.0001, 0.0001]
    boxes = np.asarray([box, box], dtype=np.float32)
    scores = np.array([0.8, 0.8], dtype=np.float32)
    assert _nms(boxes, scores, np.zeros(2, dtype=int), 0.5, 300) == [0, 1]


def test_litert_photo_preload_respects_worker_limit_order_and_color(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from system.host_memory import PhotoMemoryGuard

    processor = LiteRtImageProcessor.__new__(LiteRtImageProcessor)
    guard = PhotoMemoryGuard()
    paths = [str(tmp_path / str(index)) for index in range(4)]
    admitted = []
    guard.ensure_decode = lambda paths: admitted.append(paths)
    guard.decode_workers = lambda paths: 2
    processor._photo_memory_guard = guard
    first_wave = threading.Barrier(2)
    passed_second = threading.Event()

    def limited_workers(*, max_workers, **kwargs):
        assert max_workers == 2
        return ThreadPoolExecutor(max_workers=max_workers, **kwargs)

    monkeypatch.setattr("system.dino.litert_image_processor.ThreadPoolExecutor", limited_workers)

    def read(path):
        index = int(Path(path).name)
        if index < 2:
            first_wave.wait(timeout=5)
        if index == 0:
            assert passed_second.wait(timeout=5)
        if index == 1:
            passed_second.set()
            return None
        return np.array([[[index, 10, 20]]], dtype=np.int32)

    processor._image_reader = read
    indices, processed, rgb = processor.preload_batch_data(paths)
    assert indices == [0, 2, 3]
    assert rgb is not processed
    for index, prepared, original in zip(indices, processed, rgb):
        assert original is prepared
        np.testing.assert_array_equal(original, np.array([[[20, 10, index]]], dtype=np.uint8))
        assert original.dtype == np.uint8
    assert admitted[0] == paths
    assert sorted(admitted[1:]) == [[path] for path in sorted(paths)]


def test_litert_photo_prefetch_cancels_before_starting_next_decode_wave(tmp_path):
    from system.backend.inference_batching import prefetched_path_batches
    from system.host_memory import MIB, PhotoMemoryGuard

    processor = LiteRtImageProcessor.__new__(LiteRtImageProcessor)
    guard = PhotoMemoryGuard(lambda: None)
    guard.estimate = lambda path: 4 * MIB
    guard.decode_workers = lambda paths: 2
    processor._photo_memory_guard = guard
    first_wave = threading.Barrier(2)
    cancelled = threading.Event()
    reads = []

    def check_cancelled():
        if cancelled.is_set():
            raise RuntimeError("stop photo preload")

    def read(path):
        reads.append(path)
        first_wave.wait(timeout=5)
        cancelled.set()
        return np.zeros((1, 1, 3), dtype=np.uint8)

    processor._image_reader = read
    paths = [str(tmp_path / str(index)) for index in range(6)]
    with pytest.raises(RuntimeError, match="stop photo preload"):
        list(prefetched_path_batches(
            paths, lambda: len(paths), processor.preload_batch_data,
            memory_guard=guard, check_cancelled=check_cancelled,
        ))
    assert sorted(reads) == paths[:2]


def test_image_processor_matches_backend_detection_contract(tmp_path):
    output = np.asarray(
        [[[0.25, 0.25, 0.75, 0.75, 0.9, 0], [0.1, 0.1, 0.2, 0.2, 0.8, 1]]],
        dtype=np.float32,
    )
    model = _model_file(tmp_path)
    image = tmp_path / "animal.png"
    import cv2

    cv2.imwrite(str(image), np.full((100, 100, 3), 127, dtype=np.uint8))
    processor = LiteRtImageProcessor(
        str(model),
        interpreter_factory=lambda **_kwargs: FakeInterpreter(output),
    )
    result = processor.detect_batch_species([str(image)], conf=0.5, iou=0.5)

    assert result[0]["物种名称"] == "动物,人"
    assert result[0]["物种数量"] == "1,1"
    detection = result[0]["detect_results"][0]
    assert len(detection.boxes) == 2
    assert detection.names[0] == "animal"
    assert detection.boxes.cls.tolist() == [0, 1]
    assert detection.boxes[0].xyxy.tolist()[0][2] == pytest.approx(75.0, abs=1e-3)


def test_catalog_exposes_tflite_detector_as_litert(tmp_path):
    detect_user = tmp_path / "detect" / "user"
    detect_sync = tmp_path / "detect" / "sync"
    cls_user = tmp_path / "cls" / "user"
    cls_sync = tmp_path / "cls" / "sync"
    for directory in (detect_user, detect_sync, cls_user, cls_sync):
        directory.mkdir(parents=True)
    (detect_sync / "camera.tflite").write_bytes(b"fake")
    layout = ModelLayout(
        resource_root=tmp_path,
        root=tmp_path / "model",
        detect_user=detect_user,
        detect_sync=detect_sync,
        cls_user=cls_user,
        cls_sync=cls_sync,
        dinov3_root=tmp_path / "DINOv3",
        tracker=tmp_path / "tracker.yaml",
        state_file=tmp_path / ".sync-state.json",
    )

    models = discover_models(layout, "detect")
    assert [model.backend for model in models] == ["litert"]
    assert models[0].supports_video_fast is True
    assert models[0].supports_video_all is False


def test_backend_loads_litert_model_and_rejects_pt_without_torch(
    tmp_path, monkeypatch
):
    from system.backend import services

    tflite = tmp_path / "detector.tflite"
    tflite.write_bytes(b"fake")
    created = []

    class FakeProcessor:
        def __init__(self, model_path):
            created.append(model_path)

    monkeypatch.setattr(
        "system.dino.litert_image_processor.LiteRtImageProcessor",
        FakeProcessor,
    )
    detector = job_manager._load_detector(str(tflite))
    assert isinstance(detector, FakeProcessor)
    assert created == [str(tflite)]

    pt = tmp_path / "detector.pt"
    pt.write_bytes(b"fake")
    original = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: None if name == "torch" else original(name),
    )
    with pytest.raises(RuntimeError, match="PyTorch"):
        job_manager._load_detector(str(pt))


def test_settings_marks_litert_detection_ready_without_torch(monkeypatch):
    from system.backend import main_core as core
    from system.backend.models import ModelInfo

    model = ModelInfo(
        name="camera.tflite",
        path="/models/camera.tflite",
        kind="detect",
        backend="litert",
        supports_video_fast=True,
        supports_video_all=False,
    )
    monkeypatch.setattr(core, "list_available_models", lambda: [model])
    monkeypatch.setattr(core, "list_available_classification_models", lambda: [])
    monkeypatch.setattr(core, "missing_yolo_dependencies", lambda: ["torch"])
    monkeypatch.setattr(core, "detect_gpu_available", lambda: False)
    monkeypatch.setattr(core.settings_manager, "load_settings", lambda: {})
    original = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: (
            None
            if name in {"torch", "torchvision", "ultralytics"}
            else object()
            if name in {"ai_edge_litert", "cv2", "numpy"}
            else original(name)
        ),
    )

    response = core.settings()
    assert response.pytorch_available is False
    assert response.litert_available is True
    assert response.detection_ready is True
    assert response.selected_model == "/models/camera.tflite"
    assert response.selected_classification_model is None
