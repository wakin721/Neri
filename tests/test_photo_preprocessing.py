from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from system.dino.image_processor import ImageProcessor
from system.dino.litert_image_processor import LiteRtImageProcessor, _ModelHandle
from system.dinov3.classifier import DinoV3Prediction
from system.dinov3.processor import DinoV3CropCollector, read_image_with_digest


def _gradient_bgr(height: int = 48, width: int = 64) -> np.ndarray:
    y = np.arange(height, dtype=np.uint16)[:, None]
    x = np.arange(width, dtype=np.uint16)[None, :]
    blue = (x * 3 + y) % 256
    green = (x + y * 5 + 37) % 256
    red = (x * 7 + y * 2 + 91) % 256
    return np.stack((blue, green, red), axis=-1).astype(np.uint8)


def _write_png(path: Path, image: np.ndarray) -> None:
    assert cv2.imwrite(str(path), image)


def _prediction(count: int) -> list[DinoV3Prediction]:
    embedding = np.zeros(768, dtype=np.float32)
    embedding[0] = 1.0
    return [
        DinoV3Prediction(
            species="岩羊",
            accepted=True,
            best_known_species="岩羊",
            known_score=0.8,
            threshold=0.2,
            embedding=embedding,
            candidates=(),
            ridge_score=0.8,
            within_score=0.7,
        )
        for _ in range(count)
    ]


class _CapturingClassifier:
    backend = "dinov3"

    def __init__(self):
        self.crops: list[np.ndarray] = []

    def classify_crops(self, crops, *, array_color):
        assert array_color == "rgb"
        self.crops.extend(crops)
        return _prediction(len(crops))


class _RecordingDetector:
    def __init__(self, box):
        self.box = box
        self.inputs: list[np.ndarray] = []

    def predict(self, image, *, confidence, iou, classes):
        self.inputs.append(image)
        return [self.box] if self.box is not None else []


def test_rgb_digest_read_preserves_pixels_hash_and_review_bytes(tmp_path):
    path = tmp_path / "gradient.png"
    source_bgr = _gradient_bgr()
    _write_png(path, source_bgr)
    collector = DinoV3CropCollector()
    remembered = []
    collector.review_prebuilder = SimpleNamespace(
        remember_photo=lambda item, encoded, stamp: remembered.append(
            (Path(item), encoded, stamp)
        )
    )

    image = read_image_with_digest(path, collector, color="rgb")

    expected_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    np.testing.assert_array_equal(
        image,
        cv2.cvtColor(expected_bgr, cv2.COLOR_BGR2RGB),
    )
    encoded = path.read_bytes()
    stat = path.stat()
    stamp = (stat.st_size, stat.st_mtime_ns)
    assert collector.image_digest(path) == hashlib.sha256(encoded).hexdigest()
    assert remembered == [(path, encoded, stamp)]

    bgr_collector = DinoV3CropCollector()
    np.testing.assert_array_equal(
        read_image_with_digest(path, bgr_collector),
        expected_bgr,
    )
    assert bgr_collector.image_digest(path) == hashlib.sha256(encoded).hexdigest()


def test_rgb_digest_read_preserves_opencv_exif_orientation(tmp_path):
    path = tmp_path / "oriented.jpg"
    source_rgb = _gradient_bgr(32, 48)[:, :, ::-1].copy()
    exif = Image.Exif()
    exif[274] = 6
    Image.fromarray(source_rgb).save(
        path,
        format="JPEG",
        quality=98,
        subsampling=0,
        exif=exif,
    )
    encoded = path.read_bytes()
    reference = cv2.imdecode(
        np.frombuffer(encoded, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )

    image = read_image_with_digest(
        path,
        DinoV3CropCollector(),
        color="rgb",
    )
    processor = LiteRtImageProcessor.__new__(LiteRtImageProcessor)
    loaded = processor.preload_batch_data([str(path)])

    np.testing.assert_array_equal(
        image,
        cv2.cvtColor(reference, cv2.COLOR_BGR2RGB),
    )
    assert loaded is not None
    np.testing.assert_array_equal(
        loaded[2][0],
        cv2.cvtColor(reference, cv2.COLOR_BGR2RGB),
    )


def test_litert_static_preload_decodes_rgb_once_and_skips_bad_files(tmp_path):
    path = tmp_path / "gradient.png"
    bad_path = tmp_path / "broken.png"
    _write_png(path, _gradient_bgr())
    bad_path.write_bytes(b"not an image")
    processor = LiteRtImageProcessor.__new__(LiteRtImageProcessor)

    loaded = processor.preload_batch_data([str(bad_path), str(path)])

    assert loaded is not None
    valid_indices, processed, original_rgb = loaded
    assert valid_indices == [1]
    assert processed[0] is original_rgb[0]
    expected_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    np.testing.assert_array_equal(
        original_rgb[0],
        cv2.cvtColor(expected_bgr, cv2.COLOR_BGR2RGB),
    )
    assert processor.preload_batch_data([str(bad_path)]) is None

    fallback = LiteRtImageProcessor.__new__(LiteRtImageProcessor)
    fallback._image_reader = lambda item: cv2.imread(str(item), cv2.IMREAD_COLOR)
    loaded_from_bgr = fallback.preload_batch_data([str(path)])
    assert loaded_from_bgr is not None
    np.testing.assert_array_equal(
        loaded_from_bgr[2][0],
        cv2.cvtColor(expected_bgr, cv2.COLOR_BGR2RGB),
    )


def test_litert_model_handle_keeps_bgr_contract_and_rgb_fast_path():
    bgr = _gradient_bgr()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    detector = _RecordingDetector(box=None)
    handle = _ModelHandle({0: "animal"}, "detector.tflite", detector)

    handle([bgr])

    assert detector.inputs[-1] is not bgr
    np.testing.assert_array_equal(detector.inputs[-1], rgb)

    handle.predict_rgb_images([rgb])

    assert detector.inputs[-1] is rgb


def test_dino_photo_preload_defers_rgb_without_losing_digest(tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "photo.png"
    _write_png(path, _gradient_bgr())
    detector = ImageProcessor(None)
    detector.load_dino_classifier(_CapturingClassifier())

    loaded = detector.preload_batch_data([str(path)])

    assert loaded is not None
    valid_indices, processed, original_rgb = loaded
    assert valid_indices == [0]
    assert original_rgb == [None]
    np.testing.assert_array_equal(
        processed[0],
        cv2.imread(str(path), cv2.IMREAD_COLOR),
    )
    assert (
        detector._dinov3_collector.image_digest(path)
        == hashlib.sha256(path.read_bytes()).hexdigest()
    )

    eager_detector = ImageProcessor(None)
    eager_loaded = eager_detector.preload_batch_data([str(path)])
    assert eager_loaded is not None
    _, eager_bgr, eager_rgb = eager_loaded
    assert eager_rgb[0] is not None
    np.testing.assert_array_equal(
        eager_rgb[0],
        cv2.cvtColor(eager_bgr[0], cv2.COLOR_BGR2RGB),
    )


def _assert_video_preload_contract(processor):
    frame = _gradient_bgr(24, 32)
    processor._defer_photo_rgb = True

    valid_indices, processed, original_rgb = processor.preload_frame_data([frame])

    assert valid_indices == [0]
    np.testing.assert_array_equal(processed[0], frame)
    np.testing.assert_array_equal(
        original_rgb[0],
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
    )
    assert processed[0] is not original_rgb[0]


def test_legacy_video_preload_keeps_bgr_frames_and_eager_rgb_copies():
    pytest.importorskip("torch")
    from system.image_processor_legacy import ImageProcessor as LegacyImageProcessor

    _assert_video_preload_contract(LegacyImageProcessor(None))


def test_litert_video_preload_keeps_bgr_frames_and_eager_rgb_copies():
    _assert_video_preload_contract(LiteRtImageProcessor.__new__(LiteRtImageProcessor))


def test_dino_lazy_crop_rgb_matches_eager_full_image_conversion():
    source_bgr = _gradient_bgr(48, 64)
    source_rgb = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2RGB)
    box = SimpleNamespace(
        conf=np.asarray(0.9, dtype=np.float32),
        cls=np.asarray(0, dtype=np.int64),
        xyxy=np.asarray([[5.0, 7.0, 41.0, 29.0]], dtype=np.float32),
    )
    result = SimpleNamespace(boxes=[box], names={0: "animal"})
    expected = ImageProcessor._crop_single_box((0, 0, box, source_rgb))[2]

    eager_classifier = _CapturingClassifier()
    eager = ImageProcessor(None)
    eager.load_dino_classifier(eager_classifier)
    eager._dinov3_current_paths = ("photo.jpg",)
    eager._classify_dino_crops([result], [source_rgb])

    lazy_classifier = _CapturingClassifier()
    lazy = ImageProcessor(None)
    lazy.load_dino_classifier(lazy_classifier)
    lazy._dinov3_current_paths = ("photo.jpg",)
    lazy._classify_dino_crops(
        [result],
        [None],
        processed_imgs=[source_bgr],
    )

    assert len(eager_classifier.crops) == len(lazy_classifier.crops) == 1
    np.testing.assert_array_equal(eager_classifier.crops[0], expected)
    np.testing.assert_array_equal(lazy_classifier.crops[0], expected)
    for processor in (eager, lazy):
        assert processor._dinov3_collector.get_all_crops()[0].image_size == (64, 48)


def test_dino_detection_uses_direct_rgb_without_handle_conversion():
    bgr = _gradient_bgr()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    detection = SimpleNamespace(
        x1=4.0,
        y1=6.0,
        x2=40.0,
        y2=30.0,
        confidence=0.92,
        class_id=0,
    )
    recording_detector = _RecordingDetector(detection)
    classifier = _CapturingClassifier()
    detector = ImageProcessor(None)
    detector.load_dino_classifier(classifier)
    detector.model = _ModelHandle({0: "animal"}, "detector.tflite", recording_detector)
    detector._image_reader_color = "rgb"
    legacy = LiteRtImageProcessor.__new__(LiteRtImageProcessor)
    legacy._image_reader = lambda _path: rgb
    legacy._image_reader_color = "rgb"
    detector._legacy = legacy

    output = detector.detect_batch_species(["photo.jpg"], conf=0.25, iou=0.3)

    assert output[0]["物种名称"] == "岩羊"
    assert recording_detector.inputs[0] is rgb
    assert len(classifier.crops) == 1
    crop_box = SimpleNamespace(
        xyxy=np.asarray([[4.0, 6.0, 40.0, 30.0]], dtype=np.float32)
    )
    expected_crop = ImageProcessor._crop_single_box((0, 0, crop_box, rgb))[2]
    np.testing.assert_array_equal(classifier.crops[0], expected_crop)

    legacy_output = detector.detect_batch_species(
        ["photo.jpg"],
        conf=0.25,
        iou=0.3,
        preloaded_data=([0], [bgr], [rgb]),
    )

    assert legacy_output[0]["物种名称"] == "岩羊"
    np.testing.assert_array_equal(recording_detector.inputs[-1], rgb)
    assert recording_detector.inputs[-1] is not rgb
    assert len(classifier.crops) == 2
    np.testing.assert_array_equal(classifier.crops[1], expected_crop)
