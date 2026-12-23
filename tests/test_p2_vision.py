from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np


def test_public_processor_entries_share_one_class_without_dynamic_proxy():
    import system.image_processor as entry
    import system.dino.image_processor as canonical

    assert entry.ImageProcessor is canonical.ImageProcessor
    assert "__getattr__" not in canonical.ImageProcessor.__dict__
    assert not (Path(canonical.__file__).resolve().parents[1] / "image_processor_legacy.py").exists()
    assert callable(canonical._detached_boxes)


def test_crop_uses_tight_five_percent_and_ordinary_ten_percent():
    from system.dino.image_processor import ImageProcessor

    image = np.arange(100 * 100 * 3, dtype=np.uint8).reshape(100, 100, 3)
    box = SimpleNamespace(xyxy=np.asarray([[20, 20, 60, 60]], dtype=np.float32))

    ordinary = ImageProcessor._crop_single_box((0, 0, box, image))
    tight = ImageProcessor._crop_single_box((0, 0, box, image, True))

    assert ordinary[2].shape == (48, 48, 3)
    assert tight[2].shape == (44, 44, 3)
    np.testing.assert_array_equal(ordinary[2][0, 0], image[16, 16])
    np.testing.assert_array_equal(tight[2][0, 0], image[18, 18])

    rectangular = SimpleNamespace(
        xyxy=np.asarray([[20, 20, 60, 30]], dtype=np.float32)
    )
    padded = ImageProcessor._crop_single_box((0, 0, rectangular, image))[2]
    assert padded.shape == (48, 48, 3)
    np.testing.assert_array_equal(padded[0, 0], np.full(3, 114, dtype=np.uint8))
    np.testing.assert_array_equal(padded[15, 0], np.full(3, 114, dtype=np.uint8))


def test_shared_preprocess_is_inherited_and_keeps_uint8_contiguous():
    from system.dino.image_processor import ImageProcessor
    from system.dino.litert_image_processor import LiteRtImageProcessor

    assert LiteRtImageProcessor._preprocess_image is ImageProcessor._preprocess_image
    source = np.arange(2 * 4 * 3, dtype=np.int16).reshape(2, 4, 3)[:, ::-1]
    prepared = ImageProcessor._preprocess_image(source)
    assert prepared.dtype == np.uint8
    assert prepared.flags.c_contiguous
    np.testing.assert_array_equal(prepared, source.astype(np.uint8))
    assert ImageProcessor._preprocess_image(None) is None


def test_yolo_and_litert_share_result_assembly_and_keep_sparse_indices():
    from system.dino.image_backends import _Boxes, _Result
    from system.dino.image_processor import ImageProcessor
    from system.dino.litert_detector import LiteRtDetection

    detections = [
        LiteRtDetection(1, 2, 20, 22, 0.91, 0),
        LiteRtDetection(3, 4, 30, 34, 0.82, 1),
    ]
    frame = np.full((48, 64, 3), 127, dtype=np.uint8)

    def run(processor):
        processor.model = lambda _images, **_kwargs: [
            _Result(_Boxes(detections), {0: "animal", 1: "person"}, "")
        ]
        processor.translation_dict = {"animal": "动物", "person": "人"}
        return processor.detect_batch_species(
            ["bad.jpg", "good.jpg"],
            preloaded_data=([1], [frame], [frame]),
        )

    yolo = ImageProcessor(None)
    yolo._determine_device = lambda _use_fp16: ("cpu", False)
    yolo._sync_device = lambda _device: None
    yolo_output = run(yolo)

    lite = ImageProcessor(None)
    lite._backend = SimpleNamespace(kind="litert")
    lite_output = run(lite)

    for output in (yolo_output, lite_output):
        assert output[0]["detect_results"] is None
        assert output[1]["物种名称"] == "动物,人"
        assert output[1]["物种数量"] == "1,1"
        assert output[1]["最低置信度"] == "0.820"
        assert output[1]["confidence_priority"] == (
            "detection" if output is lite_output else "classification"
        )


def test_litert_photo_and_video_inputs_reach_model_in_rgb_order(tmp_path, monkeypatch):
    import cv2
    from system.dino import litert_image_processor
    from system.dino.image_processor import ImageProcessor

    seen = []

    class Recorder:
        def __init__(self, *_args, **_kwargs):
            self.names = {0: "animal"}

        def predict(self, rgb, **_kwargs):
            seen.append(rgb.copy())
            return []

    monkeypatch.setattr(litert_image_processor, "LiteRtDetector", Recorder)
    bgr = np.full((12, 16, 3), [9, 37, 201], dtype=np.uint8)
    path = tmp_path / "照片.png"
    ok, encoded = cv2.imencode(".png", bgr)
    assert ok
    path.write_bytes(encoded.tobytes())
    for cls in (ImageProcessor, litert_image_processor.LiteRtImageProcessor):
        detector = cls(str(tmp_path / "detector.tflite"))
        detector.detect_batch_species([str(path)])
        detector.detect_batch_species(["frame"], preloaded_data=detector.preload_frame_data([bgr]))
    assert len(seen) == 4
    for rgb in seen:
        np.testing.assert_array_equal(rgb, bgr[:, :, ::-1])


def test_litert_backend_constructs_without_torch_or_ultralytics(tmp_path):
    script = """
import importlib.abc
import pathlib
import sys
import types

sys.path.insert(0, ".")
attempts = []

class BlockOptionalRuntimes(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".")[0]
        if root in {"torch", "ultralytics"}:
            attempts.append(fullname)
            raise ModuleNotFoundError(f"No module named {root!r}", name=root)

sys.meta_path.insert(0, BlockOptionalRuntimes())

from system.dino import litert_image_processor as lite_module
from system.dino.image_processor import ImageProcessor
from system.dino.litert_image_processor import LiteRtImageProcessor
from system.image_processor import ImageProcessor as EntryImageProcessor

class FakeDetector:
    def __init__(self, *_args, **_kwargs):
        self.names = {0: "animal"}

    def predict(self, image, **_kwargs):
        assert image.shape == (8, 8, 3)
        return [types.SimpleNamespace(
            x1=1, y1=1, x2=7, y2=7, confidence=0.9, class_id=0,
        )]

lite_module.LiteRtDetector = FakeDetector
assert EntryImageProcessor is ImageProcessor
model_path = pathlib.Path(sys.argv[1]) / "detector.tflite"
processor = ImageProcessor(str(model_path))
lite = LiteRtImageProcessor(str(model_path))
assert processor._backend.kind == "litert"

import numpy as np
frame = np.zeros((8, 8, 3), dtype=np.uint8)
indices, processed, rgb = lite.preload_frame_data([frame])
assert indices == [0]
assert processed[0].shape == (8, 8, 3)
assert np.array_equal(rgb[0], frame[:, :, ::-1])

crop = processor._crop_single_box((
    0, 0, types.SimpleNamespace(xyxy=np.asarray([[1, 1, 7, 7]])), frame, True,
))
assert crop is not None and crop[2].shape == (6, 6, 3)

rgb_frame = frame[:, :, ::-1].copy()
result = processor.detect_batch_species(
    ["photo.jpg"],
    preloaded_data=([0], [rgb_frame], [rgb_frame]),
)
assert result[0]["物种名称"] == "动物"

class FakePrediction:
    species = "岩羊"
    accepted = True
    embedding = np.ones(4, dtype=np.float32)

    def as_candidate(self, detection_confidence):
        return {
            "name": self.species,
            "conf": detection_confidence,
            "raw_cls_conf": detection_confidence,
            "raw_det_conf": detection_confidence,
        }

class FakeClassifier:
    backend = "dinov3"
    uses_partzoom = False
    uses_dual_evidence = False
    encoder = types.SimpleNamespace(device="cpu", use_fp16=False)

    def classify_crops(self, crops, *, array_color):
        assert array_color == "rgb"
        assert crops[0].shape == (6, 6, 3)
        return [FakePrediction()]

processor.load_dino_classifier(FakeClassifier())
dino_result = processor.detect_batch_species(
    ["dino-photo.jpg"],
    preloaded_data=([0], [rgb_frame], [rgb_frame]),
)
assert dino_result[0]["物种名称"] == "岩羊"
assert len(processor._dinov3_collector.get_all_crops()) == 1
assert attempts == []
assert "torch" not in sys.modules
assert "ultralytics" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
