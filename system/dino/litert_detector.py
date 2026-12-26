"""Generic CPU LiteRT detector used when PyTorch/Ultralytics are unavailable.

Supports the two detector heads used by Neri models:

* end-to-end ``[1, N, 6]`` rows ``x1,y1,x2,y2,score,class`` (MegaDetector V6)
* raw YOLO ``[1, 4+C, N]`` or ``[1, N, 4+C]`` with host-side class-aware NMS

No torch, torchvision, ultralytics or tensorflow imports are used.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import zipfile
import zlib

from system.litert_runtime import create_interpreter

logger = logging.getLogger(__name__)

INPUT_EDGE = 640
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IOU = 0.5
DEFAULT_MAX_DETECTIONS = 300
DEFAULT_CLASS_NAMES = {0: "animal", 1: "person", 2: "vehicle"}

COCO_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)


@dataclass(frozen=True)
class LiteRtDetection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int


def _parse_label_lines(text: str) -> dict[int, str]:
    names: dict[int, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.replace("\t", ",").split(",")]
        if len(parts) < 2:
            continue
        left, right = parts[0], parts[1]
        if left.isdigit():
            names[int(left)] = right
        elif right.isdigit():
            names[int(right)] = left
    return names


def _label_map(value) -> dict[int, str]:
    if isinstance(value, list):
        return {index: str(name) for index, name in enumerate(value)}
    if isinstance(value, dict) and all(str(key).isdigit() for key in value):
        return {int(key): str(name) for key, name in value.items()}
    return {}


def _embedded_detection_info(path: Path) -> tuple[dict[int, str], str | None]:
    """Some YOLO exporters append a ZIP with detection metadata to the flatbuffer."""
    try:
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo("metadata.json")
            if info.file_size > 64 * 1024:
                return {}, None
            metadata = json.loads(archive.read(info))
    except (OSError, KeyError, ValueError, RuntimeError, zipfile.BadZipFile, EOFError, zlib.error):
        return {}, None
    if not isinstance(metadata, dict) or metadata.get("task") != "detect":
        return {}, None
    names = _label_map(metadata.get("names"))
    args = metadata.get("args")
    if metadata.get("end2end") is True or (isinstance(args, dict) and args.get("nms") is True):
        return names, "end2end"
    if metadata.get("end2end") is False:
        return names, "raw"
    return names, None


def _detection_info(path: Path) -> tuple[dict[int, str], str | None]:
    embedded_names, kind = _embedded_detection_info(path)
    names = {}
    sidecar = path.with_suffix(".labels.json")
    if sidecar.is_file():
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            payload = None
        if isinstance(payload, dict) and "output_kind" in payload:
            kind = payload["output_kind"]
            if kind not in ("raw", "end2end"):
                raise ValueError(f"{sidecar.name} 的 output_kind 必须为 raw 或 end2end")
            payload = payload.get("names")
        names = _label_map(payload)
    # Preserve the existing text label priority, independent of the head override.
    text = path.with_suffix(".labels.txt")
    if not text.is_file() and not names:
        text = path.parent / "labels.txt"
    if text.is_file():
        names = _parse_label_lines(text.read_text(encoding="utf-8-sig")) or names
    return names or embedded_names, kind


def _default_names(class_count: int | None) -> dict[int, str]:
    if class_count == len(COCO_NAMES):
        return {index: name for index, name in enumerate(COCO_NAMES)}
    if class_count in (None, 3):
        return dict(DEFAULT_CLASS_NAMES)
    return {index: f"class_{index}" for index in range(class_count or 0)}


def read_model_classes(path: Path, *, class_count: int | None = None) -> dict[int, str]:
    """Read the same labels as the detector without loading the interpreter."""
    names, _ = _detection_info(Path(path))
    return names or _default_names(class_count)


def letterbox_rgb(rgb, size: int):
    """Return model input and exact padding/resampling geometry."""
    import cv2
    import numpy as np

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("LiteRT 输入必须是 uint8 RGB 图像")
    height, width = rgb.shape[:2]
    if min(height, width) < 1:
        raise ValueError("LiteRT 输入尺寸无效")
    gain = min(size / width, size / height)
    resized_w = max(1, min(size, round(width * gain)))
    resized_h = max(1, min(size, round(height * gain)))
    left, top = (size - resized_w) // 2, (size - resized_h) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top + resized_h, left:left + resized_w] = cv2.resize(
        rgb, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR
    )
    return canvas, (left, top, resized_w / width, resized_h / height)


def _nms(boxes, scores, class_ids, iou_threshold, max_detections):
    import numpy as np

    if len(boxes) <= 1:
        return list(range(len(boxes)))[:max_detections]

    coordinates = boxes.T
    left, top, right, bottom = coordinates
    areas = (coordinates[2:] - coordinates[:2]).prod(axis=0)
    minimum_union = np.finfo(np.float32).eps
    # Class order is observable because max_detections applies across classes.
    keep: list[int] = []
    for class_id in np.unique(class_ids):
        order = np.flatnonzero(class_ids == class_id)
        order = order[np.argsort(-scores[order], kind="stable")]
        while len(order):
            best = int(order[0])
            keep.append(best)
            if len(keep) >= max_detections:
                return keep[:max_detections]
            rest = order[1:]
            if not len(rest):
                break
            rest_left, rest_top, rest_right, rest_bottom = coordinates[:, rest]
            width = np.maximum(
                0, np.minimum(right[best], rest_right) - np.maximum(left[best], rest_left)
            )
            height = np.maximum(
                0, np.minimum(bottom[best], rest_bottom) - np.maximum(top[best], rest_top)
            )
            intersection = np.multiply(width, height, dtype=areas.dtype)
            union = areas[best] + areas[rest] - intersection
            order = rest[intersection / np.maximum(union, minimum_union) <= iou_threshold]
    return keep[:max_detections]


def _six_column_rows(output):
    shape = output.shape
    if len(shape) != 3 or shape[0] != 1:
        raise ValueError("LiteRT 六列输出维度无效")
    if shape[2] == 6:
        return output[0]
    if shape[1] == 6:
        return output[0].T
    raise ValueError("LiteRT 模型输出列数无效")


def _infer_six_column_kind(output, scale: float) -> str | None:
    """Infer only from incompatible score/ID values, never the anchor count."""
    import numpy as np

    rows = _six_column_rows(output)
    # Integer class IDs can drift by half a quantization step on dequantization.
    tolerance = abs(scale) / 2 + 1e-6
    scores = rows[:, 4:]
    if not np.all((scores >= -tolerance) & (scores <= 1.0 + tolerance)):
        return "end2end"
    second = scores[:, 1]
    # A fractional second probability cannot be an end-to-end class ID.
    if np.any(
        (second > tolerance) & (second < 1.0 - tolerance)
        & (rows[:, 2] > 0) & (rows[:, 3] > 0)
    ):
        return "raw"
    return None


def _decode_end2end(output, confidence, classes):
    import numpy as np

    rows = _six_column_rows(output).astype(np.float32, copy=False)
    if not np.isfinite(rows).all():
        raise ValueError("LiteRT 输出包含非有限值")
    selected = rows[rows[:, 4] >= confidence]
    if classes is not None:
        selected = selected[np.isin(np.rint(selected[:, 5]).astype(np.int64), list(classes))]
    if not len(selected):
        return np.empty((0, 6), dtype=np.float32)
    return np.column_stack(
        (selected[:, :4], selected[:, 4], np.rint(selected[:, 5]).astype(np.int64))
    ).astype(np.float32)


def _decode_raw(output, confidence, iou, classes, max_detections):
    import numpy as np

    shape = output.shape
    if len(shape) != 3 or shape[0] != 1:
        raise ValueError("LiteRT YOLO 输出维度无效")
    # A two-class export can have fewer anchors than channels.
    channels_first = shape[2] != 6 and (shape[1] == 6 or shape[1] < shape[2])
    channels = shape[1] if channels_first else shape[2]
    anchors = shape[2] if channels_first else shape[1]
    class_count = channels - 4
    if class_count < 1:
        raise ValueError("LiteRT YOLO 输出类别数无效")
    values = output[0]
    if channels_first:
        scores = values[4:, :]
    else:
        scores = values[:, 4:].T
    if not np.isfinite(values).all():
        raise ValueError("LiteRT 输出包含非有限值")
    class_ids = scores.argmax(axis=0)
    confidences = scores[class_ids, np.arange(anchors)]
    selected = np.flatnonzero(confidences >= confidence)
    if classes is not None:
        selected = selected[np.isin(class_ids[selected], list(classes))]
    if not len(selected):
        return np.empty((0, 6), dtype=np.float32)
    if channels_first:
        xywh = values[:4, selected].T.copy()
    else:
        xywh = values[selected, :4].copy()
    xywh[:, :2] = xywh[:, :2] - xywh[:, 2:] / 2
    xywh[:, 2:] = xywh[:, :2] + xywh[:, 2:]
    keep = _nms(
        xywh,
        confidences[selected],
        class_ids[selected],
        iou,
        max_detections,
    )
    return np.column_stack(
        (
            xywh[keep],
            confidences[selected][keep],
            class_ids[selected][keep],
        )
    ).astype(np.float32)


class LiteRtDetector:
    def __init__(
        self,
        path: Path,
        *,
        confidence: float = DEFAULT_CONFIDENCE,
        iou: float = DEFAULT_IOU,
        max_detections: int = DEFAULT_MAX_DETECTIONS,
        interpreter_factory=None,
        output_kind: str | None = None,
    ):
        import numpy as np

        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.max_detections = int(max_detections)
        self.interpreter = create_interpreter(
            path,
            interpreter_factory=interpreter_factory,
            num_threads=min(4, os.cpu_count() or 1),
        )
        self.interpreter.allocate_tensors()
        inputs = self.interpreter.get_input_details()
        outputs = self.interpreter.get_output_details()
        if len(inputs) != 1 or not outputs:
            raise ValueError("LiteRT 模型输入/输出数量无效")
        input_shape = tuple(int(value) for value in inputs[0]["shape"])
        if len(input_shape) != 4 or input_shape[0] != 1:
            raise ValueError("LiteRT 模型输入维度无效")
        if input_shape[1] == 3:
            self.channels_first = True
            input_height, input_width = input_shape[2], input_shape[3]
        elif input_shape[3] == 3:
            self.channels_first = False
            input_height, input_width = input_shape[1], input_shape[2]
        else:
            raise ValueError("LiteRT 模型输入通道无效")
        if input_height < 1 or input_height != input_width:
            raise ValueError("LiteRT 模型输入尺寸无效")
        self.input_size = input_height
        self.input_dtype = inputs[0]["dtype"]
        if self.input_dtype not in (np.float32, np.uint8):
            raise ValueError("LiteRT 模型输入类型不受支持")
        self.input_index = inputs[0]["index"]
        self.output_details = outputs[0]
        self.output_index = self.output_details["index"]
        output_shape = tuple(int(value) for value in self.output_details["shape"])
        if len(output_shape) != 3 or output_shape[0] != 1:
            raise ValueError("LiteRT 模型输出维度无效")
        names, declared = _detection_info(path)
        if output_kind is None:
            output_kind = declared
        if output_kind not in (None, "raw", "end2end"):
            raise ValueError("LiteRT output_kind 必须为 raw 或 end2end")
        six_columns = 6 in output_shape[1:]
        self._auto_six = six_columns and output_kind is None
        self._hint_path = path.with_suffix(".labels.json") if self._auto_six and len(names) <= 2 else None
        if six_columns:
            self.output_kind = output_kind or "end2end"
            class_count = 2 if self.output_kind == "raw" else 3
        else:
            if output_kind == "end2end":
                raise ValueError("LiteRT end2end 模型必须有 6 个输出列")
            self.output_kind = "raw"
            class_count = min(output_shape[1], output_shape[2]) - 4
            if class_count < 1:
                raise ValueError("LiteRT 模型输出类别数无效")
        self._has_labels = bool(names)
        self.names = names or _default_names(class_count)

    def predict(self, rgb, *, confidence=None, iou=None, classes=None):
        import numpy as np

        size = int(self.input_size)
        canvas, (left, top, gain_x, gain_y) = letterbox_rgb(rgb, size)
        if self.input_dtype == np.uint8:
            tensor = canvas[None]
        else:
            tensor = canvas.astype(np.float32)[None] / np.float32(255.0)
        if self.channels_first:
            tensor = tensor.transpose(0, 3, 1, 2).copy()
        self.interpreter.set_tensor(self.input_index, tensor)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_index)
        scale = 0.0
        if output.dtype != np.float32:
            scale, zero = self.output_details.get("quantization", (0.0, 0))
            if not scale:
                raise ValueError("LiteRT 量化输出缺少 scale")
            output = (output.astype(np.float32) - zero) * scale
        conf = self.confidence if confidence is None else float(confidence)
        threshold = self.iou if iou is None else float(iou)
        # Empty frames or exact 0/1 scores are inconclusive. Preserve legacy
        # end-to-end behavior until this model provides evidence of a raw head.
        inferred = _infer_six_column_kind(output, scale) if self._auto_six else None
        if (inferred or self.output_kind) == "end2end":
            rows = _decode_end2end(output, conf, classes)
        else:
            rows = _decode_raw(
                output, conf, threshold, classes, self.max_detections
            )
        # Only commit a head change after the decoder validates the frame.
        if inferred:
            self.output_kind = inferred
            self._auto_six = False
            if inferred == "raw" and not self._has_labels:
                self.names.clear()
                self.names.update(_default_names(2))
        elif self._auto_six and self._hint_path is not None and np.any(_six_column_rows(output)[:, 4:]):
            logger.warning(
                "LiteRT 六列输出暂按 end2end 解码。若使用双类别原始 YOLO 模型，"
                "请在 %s 中设置 output_kind 为 raw。", self._hint_path,
            )
            self._hint_path = None
        if not len(rows):
            return []
        height, width = rgb.shape[:2]
        if float(np.max(np.abs(rows[:, :4]))) <= 2.0:
            rows[:, :4] *= size
        rows[:, [0, 2]] = (rows[:, [0, 2]] - left) / gain_x
        rows[:, [1, 3]] = (rows[:, [1, 3]] - top) / gain_y
        rows[:, [0, 2]] = np.clip(rows[:, [0, 2]], 0, width)
        rows[:, [1, 3]] = np.clip(rows[:, [1, 3]], 0, height)
        return [
            LiteRtDetection(
                float(row[0]),
                float(row[1]),
                float(row[2]),
                float(row[3]),
                float(row[4]),
                int(row[5]),
            )
            for row in rows
            if row[2] > row[0] and row[3] > row[1]
        ]
