"""Lazy detector backend adapters used by the single ImageProcessor."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

LITERT_TRANSLATIONS = {"animal": "动物", "person": "人", "vehicle": "车辆"}


class _Box:
    __slots__ = ("conf", "cls", "xyxy")

    def __init__(self, detection):
        self.conf = np.asarray(detection.confidence, dtype=np.float32)
        self.cls = np.asarray(detection.class_id, dtype=np.int64)
        self.xyxy = np.asarray(
            [[detection.x1, detection.y1, detection.x2, detection.y2]],
            dtype=np.float32,
        )


class _Boxes:
    def __init__(self, detections):
        self._items = [_Box(item) for item in detections]
        self.conf = np.asarray(
            [item.confidence for item in detections], dtype=np.float32
        ).reshape(-1)
        self.cls = np.asarray(
            [item.class_id for item in detections], dtype=np.int64
        ).reshape(-1)

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    def __getitem__(self, index):
        return self._items[index]


class _Result:
    def __init__(self, boxes, names, path: str):
        self.boxes = boxes
        self.names = dict(names)
        self.path = path
        self.candidates_data: dict[int, list] = {}
        self.selected_candidates_data: dict[int, dict] = {}
        self.classification_filtered_boxes: set[int] = set()


class _ModelHandle:
    def __init__(self, names, path: str, detector=None):
        # Unlabelled LiteRT heads may resolve on the first informative frame.
        # Keep the live map here and snapshot it only when building _Result.
        self.names = names
        self.path = path
        self.detector = detector

    def _predict(self, images, *, rgb_input: bool, conf=.25, iou=.5, classes=None):
        """YOLO-shaped CPU detections for the shared DINOv3 photo adapter."""
        results = []
        for image in images:
            rgb = image if rgb_input else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            detections = self.detector.predict(
                rgb,
                confidence=conf,
                iou=iou,
                classes=classes,
            )
            results.append(_Result(_Boxes(detections), self.names, ""))
        return results

    def __call__(self, images, *, conf=.25, iou=.5, classes=None, **_kwargs):
        return self._predict(images, rgb_input=False, conf=conf, iou=iou, classes=classes)

    def predict_rgb_images(
        self,
        images,
        *,
        conf=.25,
        iou=.5,
        classes=None,
        **_kwargs,
    ):
        return self._predict(images, rgb_input=True, conf=conf, iou=iou, classes=classes)


class YoloBackend:
    """Load Ultralytics models only when a PyTorch detector path is requested."""

    kind = "yolo"
    static_image_color = "bgr"

    @staticmethod
    def load_model(model_path: str):
        from ultralytics import YOLO

        return YOLO(model_path)


class LiteRtBackend:
    """Wrap ai-edge-litert without importing torch or Ultralytics."""

    kind = "litert"
    static_image_color = "rgb"

    def __init__(self, model_path: str, *, interpreter_factory=None):
        from . import litert_image_processor as litert_module

        detector_class = getattr(litert_module, "LiteRtDetector")
        self.model_path = str(model_path)
        self.detector = detector_class(
            Path(model_path),
            interpreter_factory=interpreter_factory,
        )
        self.names = self.detector.names
        self.model = _ModelHandle(self.names, self.model_path, self.detector)
        self.translation_dict = dict(LITERT_TRANSLATIONS)
