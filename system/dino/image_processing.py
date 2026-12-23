"""Shared image preprocessing, crop, box materialization and result assembly."""
from __future__ import annotations

import concurrent.futures
import logging
from typing import Any, Dict, Iterable, List, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class _PlainScalar:
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value

    def __int__(self):
        return int(self.value)

    def __float__(self):
        return float(self.value)


class _PlainVector(list):
    def tolist(self):
        return list(self)


class _DetachedBox:
    __slots__ = ("xyxy", "conf", "cls")

    def __init__(self, bbox, confidence, class_id):
        self.xyxy = [_PlainVector(bbox)]
        self.conf = _PlainScalar(confidence)
        self.cls = _PlainScalar(class_id)


def _to_cpu_python(value):
    if value is None:
        return None
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    to_cpu = getattr(value, "cpu", None)
    if callable(to_cpu):
        value = to_cpu()
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    return value


def _row_scalar(value):
    if isinstance(value, (list, tuple)):
        return value[0] if len(value) == 1 else None
    return value


def _box_bbox(box):
    raw = _to_cpu_python(getattr(box, "xyxy", None))
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        raw = list(raw)
    if len(raw) == 1:
        nested = _to_cpu_python(raw[0])
        if isinstance(nested, (list, tuple)):
            raw = nested
    if len(raw) < 4:
        return None
    return tuple(raw[:4])


def _detached_boxes(result):
    """Materialize all boxes in one CPU transfer per detection result."""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    data = getattr(boxes, "data", None)
    if data is not None and data is not boxes:
        rows = _to_cpu_python(data)
        if isinstance(rows, (list, tuple)) and all(
            isinstance(row, (list, tuple)) and len(row) >= 6 for row in rows
        ):
            detached = []
            for row in rows:
                confidence_column = 5 if len(row) >= 7 else 4
                detached.append(
                    _DetachedBox(
                        tuple(float(value) for value in row[:4]),
                        float(row[confidence_column]),
                        row[confidence_column + 1],
                    )
                )
            return detached

    xyxy_rows = _to_cpu_python(getattr(boxes, "xyxy", None))
    conf_rows = _to_cpu_python(getattr(boxes, "conf", None))
    cls_rows = _to_cpu_python(getattr(boxes, "cls", None))
    if (
        isinstance(xyxy_rows, (list, tuple))
        and isinstance(conf_rows, (list, tuple))
        and isinstance(cls_rows, (list, tuple))
        and len(xyxy_rows) == len(conf_rows) == len(cls_rows)
    ):
        detached = []
        for bbox, confidence, class_id in zip(xyxy_rows, conf_rows, cls_rows):
            confidence = _row_scalar(confidence)
            class_id = _row_scalar(class_id)
            if (
                isinstance(bbox, (list, tuple))
                and len(bbox) >= 4
                and confidence is not None
            ):
                detached.append(
                    _DetachedBox(
                        tuple(float(value) for value in bbox[:4]),
                        float(confidence),
                        class_id,
                    )
                )
        if len(detached) == len(xyxy_rows):
            return detached

    detached = []
    for box in boxes:
        bbox = _box_bbox(box)
        confidence = _row_scalar(_to_cpu_python(getattr(box, "conf", None)))
        class_id = _row_scalar(_to_cpu_python(getattr(box, "cls", None)))
        if bbox is None or confidence is None:
            raise ValueError("检测框缺少 xyxy 或 conf")
        detached.append(_DetachedBox(bbox, float(confidence), class_id))
    return detached


def preprocess_image(image):
    """Keep uint8, contiguous pixel buffers for every detector backend."""
    if image is None:
        return None
    try:
        if getattr(image, "size", 0) == 0:
            return None
        if getattr(image, "dtype", None) != np.uint8:
            image = image.astype(np.uint8)
        return np.ascontiguousarray(image)
    except Exception as exc:
        logger.warning("图像格式转换失败，将使用原图: %s", exc)
        return np.ascontiguousarray(image) if image is not None else None


def crop_detection_box(args):
    """Crop one detection box with calibrated 5% or ordinary 10% expansion."""
    from system.host_memory import is_host_memory_error

    result_index, box_index, box, image, *options = args
    try:
        height, width = image.shape[:2]
        bbox = _box_bbox(box)
        if bbox is None:
            return None
        x1, y1, x2, y2 = map(int, bbox)
        expansion = 0.05 if options else 0.1
        pad_w = int((x2 - x1) * expansion)
        pad_h = int((y2 - y1) * expansion)
        left, top = max(0, x1 - pad_w), max(0, y1 - pad_h)
        right, bottom = min(width, x2 + pad_w), min(height, y2 + pad_h)
        if right <= left or bottom <= top:
            return None
        crop = image[top:bottom, left:right]
        if options:
            return result_index, box_index, crop
        crop_height, crop_width = crop.shape[:2]
        size = max(crop_height, crop_width)
        pad_top, pad_left = (size - crop_height) // 2, (size - crop_width) // 2
        if crop_height != crop_width:
            crop = cv2.copyMakeBorder(
                crop,
                pad_top,
                size - crop_height - pad_top,
                pad_left,
                size - crop_width - pad_left,
                cv2.BORDER_CONSTANT,
                value=(114, 114, 114),
            )
        return result_index, box_index, crop
    except Exception as exc:
        if is_host_memory_error(exc):
            raise
        return None


def read_static_image_rgb(path):
    """Read a static image through imdecode so non-ASCII paths work on Windows."""
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if raw.size == 0:
        return None
    rgb_flag = getattr(cv2, "IMREAD_COLOR_RGB", None)
    if rgb_flag is not None:
        return cv2.imdecode(raw, rgb_flag)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        return None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def preload_image_batch(
    processor,
    img_paths: Sequence[str],
    *,
    check_cancelled=None,
    executor_factory=None,
    max_workers: int = 8,
    thread_name_prefix: str = "neri-image-decode",
):
    """Decode a photo batch in bounded waves while preserving source order."""
    if not img_paths:
        return None
    if check_cancelled is not None:
        check_cancelled()
    from system.host_memory import is_host_memory_error

    guard = getattr(processor, "_photo_memory_guard", None)
    workers = max(1, min(int(max_workers), len(img_paths)))
    if guard is not None:
        guard.ensure_decode(list(img_paths))
        if workers > 1:
            workers = max(1, min(workers, guard.decode_workers(list(img_paths))))

    reader_override = getattr(processor, "_image_reader", None)
    reader = reader_override
    if reader is None:
        reader = getattr(processor, "_read_image", None)
    if reader is None:
        reader = cv2.imread

    model_color = getattr(
        processor,
        "_image_reader_color",
        getattr(processor, "_static_image_color", "bgr"),
    )
    if reader_override is not None:
        reader_returns_rgb = getattr(processor, "_image_reader_color", None) == "rgb"
    else:
        reader_returns_rgb = model_color == "rgb"
    defer_rgb = (
        getattr(processor, "_defer_photo_rgb", False) is True
        or getattr(processor, "dino_classifier", None) is not None
    )

    def decode(path):
        if check_cancelled is not None:
            check_cancelled()
        if guard is not None:
            guard.ensure_decode([str(path)])
        try:
            prepared = preprocess_image(reader(path))
            if prepared is None:
                return None
            if reader_returns_rgb:
                processed = prepared
            elif model_color == "rgb":
                processed = cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB)
            else:
                processed = prepared
            if defer_rgb and not (reader_returns_rgb or model_color == "rgb"):
                original_rgb = None
            elif reader_returns_rgb or model_color == "rgb":
                original_rgb = processed
            else:
                original_rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
            return processed, original_rgb
        except Exception as exc:
            if is_host_memory_error(exc):
                raise
            logger.warning("处理图片 %s 失败: %s", path, exc)
            return None

    if workers == 1:
        rows = [decode(path) for path in img_paths]
    else:
        factory = executor_factory or concurrent.futures.ThreadPoolExecutor
        rows = []
        with factory(
            max_workers=workers,
            thread_name_prefix=thread_name_prefix,
        ) as pool:
            for start in range(0, len(img_paths), workers):
                rows.extend(pool.map(decode, img_paths[start : start + workers]))

    valid_indices = [index for index, row in enumerate(rows) if row is not None]
    if not valid_indices:
        return None
    processed = [rows[index][0] for index in valid_indices]
    original_rgb = [rows[index][1] for index in valid_indices]
    return valid_indices, processed, original_rgb


def empty_detection_result(*, error: str | None = None) -> Dict[str, Any]:
    result = {
        "物种名称": "",
        "物种数量": "",
        "detect_results": None,
        "最低置信度": None,
    }
    if error is not None:
        result["error"] = error
    return result


def assemble_detection_batch(
    *,
    img_paths: Sequence[str],
    valid_indices: Sequence[int],
    det_results: Sequence[Any],
    prepared_boxes: Sequence[Sequence[Any]],
    candidate_maps: Sequence[Dict[int, List[Dict[str, Any]]]] | None,
    selected_maps: Sequence[Dict[int, Dict[str, Any] | None]] | None,
    translation_dict: Dict[str, str],
    classified: bool,
    confidence_priority: str,
    confidence_weights: Dict[str, float] | None = None,
    read_error: str | None = None,
) -> List[Dict[str, Any]]:
    """Attach classification data and build the shared per-image result rows."""
    candidate_maps = candidate_maps or [{} for _ in det_results]
    selected_maps = selected_maps or [{} for _ in det_results]
    valid_positions = {
        source_index: position for position, source_index in enumerate(valid_indices)
    }
    output: List[Dict[str, Any]] = []
    for source_index in range(len(img_paths)):
        position = valid_positions.get(source_index)
        if position is None:
            output.append(empty_detection_result(error=read_error))
            continue

        result = det_results[position]
        prepared = prepared_boxes[position]
        candidates_map = candidate_maps[position] if position < len(candidate_maps) else {}
        selected_map = selected_maps[position] if position < len(selected_maps) else {}
        detected_species_counts: Dict[str, int] = {}
        final_confidences: List[float] = []

        for box_index, box in enumerate(prepared):
            if classified:
                cleaned_candidates = candidates_map.get(box_index, [])
                if not hasattr(result, "candidates_data"):
                    result.candidates_data = {}
                result.candidates_data[box_index] = cleaned_candidates
                selected_candidate = selected_map.get(box_index)
                if selected_candidate is None:
                    if not hasattr(result, "classification_filtered_boxes"):
                        result.classification_filtered_boxes = set()
                    result.classification_filtered_boxes.add(box_index)
                    continue
                if not hasattr(result, "selected_candidates_data"):
                    result.selected_candidates_data = {}
                result.selected_candidates_data[box_index] = selected_candidate
                final_name = str(selected_candidate["name"])
                final_confidence = float(selected_candidate["conf"])
            else:
                class_id = int(box.cls)
                names = getattr(result, "names", {}) or {}
                raw_name = names.get(class_id, str(class_id))
                final_name = translation_dict.get(raw_name, raw_name)
                final_confidence = float(box.conf)
                if box_index in candidates_map:
                    if not hasattr(result, "candidates_data"):
                        result.candidates_data = {}
                    result.candidates_data[box_index] = candidates_map[box_index]

            detected_species_counts[final_name] = (
                detected_species_counts.get(final_name, 0) + 1
            )
            final_confidences.append(final_confidence)

        species_str = ",".join(detected_species_counts.keys())
        counts_str = ",".join(str(value) for value in detected_species_counts.values())
        row: Dict[str, Any] = {
            "物种名称": species_str if species_str else "空",
            "物种数量": counts_str if counts_str else "空",
            "detect_results": [result],
            "最低置信度": (
                "%.3f" % min(final_confidences) if final_confidences else None
            ),
            "confidence_priority": confidence_priority,
        }
        if confidence_weights is not None:
            row["confidence_weights"] = dict(confidence_weights)
        output.append(row)
    return output
