"""Single image/video detector processor with lazy backend implementations."""
from __future__ import annotations

import concurrent.futures
from collections import Counter, defaultdict
import gc
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from system.confidence import (
    candidate_matches_selected_species,
    combined_confidence_weights,
    normalize_selected_species,
)
from system.config import XPU_ENABLED
from system.utils import resource_path

from .image_backends import LiteRtBackend, YoloBackend
from .image_processing import (
    _DetachedBox,
    _PlainScalar,
    _PlainVector,
    _box_bbox,
    _detached_boxes,
    _row_scalar,
    _to_cpu_python,
    assemble_detection_batch,
    crop_detection_box,
    empty_detection_result,
    preload_image_batch,
    preprocess_image,
    read_static_image_rgb,
)

logger = logging.getLogger(__name__)

_READ_ERROR = "图片无法读取或解码，请检查文件是否为空或损坏。"
_REQUIRED_TRACKING_ULTRALYTICS = "8.4.244"


def _runtime_logs_dir(*parts: str) -> str:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
    path = os.path.join(root, "logs", *parts)
    os.makedirs(path, exist_ok=True)
    return path


def _torch_module():
    try:
        import torch

        return torch
    except (ImportError, ModuleNotFoundError):
        return None


class ImageProcessor:
    """处理图像、检测物种及视频追踪的核心类。"""

    def __init__(
        self,
        model_path: Optional[str],
        *,
        _backend=None,
        interpreter_factory=None,
    ):
        self.model_path = model_path or None
        self.model = None
        self.cls_model = None
        self.translation_dict: Dict[str, str] = {}
        self._image_reader_color = "bgr"
        self._last_runtime_gc = 0.0
        self._photo_memory_guard = None
        self.dino_classifier = None
        self.dinov3_classifier = None
        self._dinov3_collector = None
        self._dinov3_current_paths = ()
        self._backend = None
        self._backend_kind = "yolo"
        self._neri_video_engine = None

        suffix = Path(str(self.model_path)).suffix.lower() if self.model_path else ""
        if _backend is not None:
            self._configure_backend(_backend)
        elif suffix in {".tflite", ".litert"}:
            self._configure_backend(
                LiteRtBackend(
                    str(self.model_path),
                    interpreter_factory=interpreter_factory,
                )
            )
        else:
            self._backend = YoloBackend()
            self._backend_kind = "yolo"
            self._image_reader_color = "bgr"
            self.translation_dict = self._load_translation_file()
            if self.model_path:
                self.model = self._load_model(str(self.model_path))

    def _configure_backend(self, backend) -> None:
        self._backend = backend
        self._backend_kind = getattr(backend, "kind", "yolo")
        if self._backend_kind == "litert":
            self.model = backend.model
            self.cls_model = None
            self.translation_dict = dict(backend.translation_dict)
            self._image_reader_color = "rgb"
            self._neri_backend = "litert"
        else:
            self._image_reader_color = "bgr"

    def _backend_name(self) -> str:
        backend = getattr(self, "_backend", None)
        if backend is not None:
            return getattr(backend, "kind", "yolo")
        return getattr(self, "_backend_kind", "yolo")

    def _load_model(self, model_path: str):
        try:
            logger.info("正在加载模型: %s", model_path)
            return YoloBackend.load_model(model_path)
        except Exception as exc:
            logger.error("加载模型失败: %s", exc)
            return None

    def load_model(self, model_path: str) -> None:
        try:
            self.model = YoloBackend.load_model(model_path)
            self.model_path = model_path
            self._backend = YoloBackend()
            self._backend_kind = "yolo"
            self._neri_backend = "pytorch"
            logger.info("模型已加载: %s", model_path)
        except Exception as exc:
            logger.error("加载模型失败: %s", exc)
            raise Exception(f"加载模型失败: {exc}") from exc

    def load_cls_model(self, model_path: str) -> None:
        try:
            if not model_path:
                self.cls_model = None
                logger.info("分类模型已卸载")
                return
            from ultralytics import YOLO

            logger.info("正在加载分类模型: %s", model_path)
            self.cls_model = YOLO(model_path)
        except Exception as exc:
            logger.error("加载分类模型失败: %s", exc)
            self.cls_model = None

    def load_dino_classifier(self, classifier) -> None:
        if getattr(classifier, "backend", None) != "dinov3":
            raise ValueError("Only DINOv3 classification models are supported.")
        from system.dinov3.processor import DinoV3CropCollector

        self.dino_classifier = classifier
        self.dinov3_classifier = classifier
        self._dinov3_collector = DinoV3CropCollector()

    def _load_translation_file(self) -> Dict[str, str]:
        try:
            translate_file_path = resource_path("res/translate.json")
            if os.path.exists(translate_file_path):
                with open(translate_file_path, "r", encoding="utf-8") as handle:
                    return json.load(handle)
            logger.warning("翻译文件 res/translate.json 未找到，将使用原始英文名称。")
            return {}
        except Exception as exc:
            logger.error("加载或解析翻译文件失败: %s", exc)
            return {}

    @staticmethod
    def _sync_device(device_name: str) -> None:
        if not (
            logger.isEnabledFor(logging.DEBUG)
            or os.environ.get("NERI_CUDA_TIMING_SYNC") == "1"
        ):
            return
        torch = _torch_module()
        if torch is None:
            return
        try:
            if device_name == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()
            elif (
                XPU_ENABLED
                and device_name == "xpu"
                and hasattr(torch, "xpu")
                and torch.xpu.is_available()
            ):
                torch.xpu.synchronize()
        except Exception:
            pass

    def cleanup_runtime_cache(
        self,
        clear_cuda_cache: bool = False,
        *,
        force_gc: bool = True,
    ) -> None:
        is_litert = getattr(getattr(self, "_backend", None), "kind", None) == "litert"
        try:
            now = time.monotonic()
            last_gc = getattr(self, "_last_runtime_gc", now)
            if force_gc or clear_cuda_cache or now - last_gc >= 30.0:
                gc.collect()
                last_gc = now
            self._last_runtime_gc = last_gc
            if is_litert or not clear_cuda_cache:
                return
            torch = _torch_module()
            if torch is None:
                return
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            xpu = getattr(torch, "xpu", None) if XPU_ENABLED else None
            if (
                xpu is not None
                and xpu.is_available()
                and hasattr(xpu, "empty_cache")
            ):
                xpu.empty_cache()
        except Exception as exc:
            logger.warning("Runtime cache cleanup failed: %s", exc)

    def close(self) -> None:
        self.release_batch_images()
        engine = getattr(self, "_neri_video_engine", None)
        if engine is not None and callable(getattr(engine, "close", None)):
            try:
                engine.close()
            except Exception as exc:
                logger.warning("Video engine cleanup failed: %s", exc)
        if hasattr(self, "_neri_video_engine"):
            self._neri_video_engine = None
        runtime = getattr(self, "dino_runtime", None)
        if runtime is not None and callable(getattr(runtime, "close", None)):
            try:
                runtime.close()
            except Exception as exc:
                logger.warning("DINOv3 runtime cleanup failed: %s", exc)
        self.dino_runtime = None
        if hasattr(self, "_dinov3_collector"):
            self._dinov3_collector = None
        self.model = None
        self.cls_model = None
        backend = getattr(self, "_backend", None)
        if backend is not None and callable(getattr(backend, "close", None)):
            try:
                backend.close()
            except Exception as exc:
                logger.warning("Detector backend cleanup failed: %s", exc)
        self._backend = None

    def release_batch_images(self) -> None:
        engine = getattr(self, "_neri_video_engine", None)
        for model in (
            getattr(self, "model", None),
            getattr(self, "cls_model", None),
            getattr(engine, "yolo", None),
        ):
            predictor = getattr(model, "predictor", None)
            if predictor is not None:
                predictor.results = []
                predictor.batch = None
                predictor.dataset = None

    @staticmethod
    def _cuda_cache_pressure_high(min_free_ratio: float = 0.15) -> bool:
        torch = _torch_module()
        if torch is None or not torch.cuda.is_available():
            return False
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            if total_bytes <= 0:
                return False
            reserved_bytes = torch.cuda.memory_reserved()
            allocated_bytes = torch.cuda.memory_allocated()
            return (
                (free_bytes / total_bytes) < min_free_ratio
                and reserved_bytes > allocated_bytes
            )
        except Exception:
            return False

    def _should_clear_cuda_cache(self, cleanup_cache: bool) -> bool:
        if cleanup_cache:
            return True
        if self._backend_name() == "litert":
            return False
        return self._cuda_cache_pressure_high()

    def _determine_device(self, use_fp16: bool) -> tuple[str, bool]:
        if self._backend_name() == "litert":
            return "cpu", False
        device = "cpu"
        fp16_enabled = False
        torch = _torch_module()
        if torch is None:
            return device, fp16_enabled
        try:
            if torch.cuda.is_available():
                device = "cuda"
                fp16_enabled = use_fp16
            elif (
                XPU_ENABLED
                and hasattr(torch, "xpu")
                and torch.xpu.is_available()
            ):
                device = "xpu"
                fp16_enabled = use_fp16
        except Exception as exc:
            logger.error("设备检测失败: %s", exc)
        return device, fp16_enabled

    @staticmethod
    def _preprocess_image(image):
        return preprocess_image(image)

    def _apply_temperature_scaling(self, probs, temperature: float = 3.0):
        try:
            if temperature <= 0 or temperature == 1.0:
                return probs
            torch = _torch_module()
            if torch is None:
                return probs
            safe_probs = torch.clamp(probs, min=1e-9)
            scaled_logits = torch.log(safe_probs) / temperature
            return torch.nn.functional.softmax(scaled_logits, dim=0)
        except Exception as exc:
            logger.warning("温度缩放失败: %s", exc)
            return probs

    def _classification_probabilities(self, results):
        rows = [
            self._apply_temperature_scaling(result.probs.data, temperature=3.0)
            for result in results
        ]
        torch = _torch_module()
        if (
            rows
            and torch is not None
            and all(
                isinstance(row, torch.Tensor)
                and row.shape == rows[0].shape
                and row.device == rows[0].device
                for row in rows
            )
        ):
            return torch.stack(rows).detach().float().cpu().tolist()
        return [[float(value) for value in _to_cpu_python(row)] for row in rows]

    def _read_image(self, path):
        color = getattr(
            self,
            "_image_reader_color",
            getattr(self, "_static_image_color", "bgr"),
        )
        collector = getattr(self, "_dinov3_collector", None)
        if collector is not None:
            from system.dinov3.processor import read_image_with_digest

            return read_image_with_digest(path, collector, color=color)
        if color == "rgb":
            return read_static_image_rgb(path)
        return cv2.imread(path)

    @staticmethod
    def _read_static_image_rgb(path):
        return read_static_image_rgb(path)

    def preload_batch_data(self, img_paths: List[str], *, check_cancelled=None):
        self._defer_photo_rgb = getattr(self, "dino_classifier", None) is not None
        return preload_image_batch(
            self,
            img_paths,
            check_cancelled=check_cancelled,
            max_workers=8,
            thread_name_prefix="neri-image-decode",
        )

    def preload_frame_data(self, frames: List[Any]) -> Tuple:
        processed = [self._preprocess_image(frame) for frame in frames]
        if any(frame is None for frame in processed):
            raise ValueError("视频帧预处理失败")
        original_rgb = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in processed]
        return list(range(len(processed))), processed, original_rgb

    @staticmethod
    def _crop_single_box(args):
        return crop_detection_box(args)

    def _classify_batch_species(
        self,
        img_paths: List[str],
        *,
        use_fp16: bool,
        conf: float,
        preloaded_data: Optional[Tuple],
        classes: Optional[List[int]],
    ) -> List[Dict[str, Any]]:
        empty_result = {
            **empty_detection_result(),
            "分类候选项": [],
        }
        batch_results_info = [dict(empty_result) for _ in img_paths]
        if not getattr(self, "cls_model", None):
            return batch_results_info
        loaded_data = preloaded_data or self.preload_batch_data(img_paths)
        if not loaded_data:
            return batch_results_info
        valid_indices, processed_imgs, _original_imgs_rgb = loaded_data
        if not processed_imgs:
            return batch_results_info

        device_name, use_fp16 = self._determine_device(use_fp16)
        temp_run_project = _runtime_logs_dir("yolo")
        self._sync_device(device_name)
        classify_start = time.perf_counter()
        cls_results = self.cls_model(
            processed_imgs,
            half=use_fp16,
            device=device_name,
            save=False,
            project=temp_run_project,
            name="cls_full_image_log",
            exist_ok=True,
        )
        self._sync_device(device_name)

        allowed_class_ids = set(classes) if classes is not None else None
        translation_dict = getattr(self, "translation_dict", {}) or {}
        for source_index, cls_result in zip(valid_indices, cls_results):
            probs = getattr(cls_result, "probs", None)
            probs_data = getattr(probs, "data", None)
            if probs_data is None:
                continue
            try:
                scores = probs_data.detach().float().cpu().tolist()
            except Exception:
                scores = list(probs_data)
            ranked = sorted(
                (
                    (class_id, float(score))
                    for class_id, score in enumerate(scores)
                    if allowed_class_ids is None or class_id in allowed_class_ids
                ),
                key=lambda item: item[1],
                reverse=True,
            )
            if not ranked:
                continue
            candidates = []
            names = getattr(cls_result, "names", {}) or {}
            for class_id, score in ranked[:3]:
                raw_name = str(
                    names.get(class_id, class_id)
                    if isinstance(names, dict)
                    else names[class_id]
                )
                candidates.append(
                    {
                        "name": translation_dict.get(raw_name, raw_name),
                        "conf": score,
                        "raw_cls_conf": score,
                        "class_id": class_id,
                    }
                )
            top_candidate = candidates[0]
            accepted = float(top_candidate["conf"]) >= conf
            batch_results_info[source_index] = {
                "物种名称": top_candidate["name"] if accepted else "空",
                "物种数量": "1" if accepted else "空",
                "detect_results": None,
                "最低置信度": (
                    f"{float(top_candidate['conf']):.3f}" if accepted else None
                ),
                "分类候选项": candidates,
            }
        logger.info(
            "Full-image classification: requested=%d valid=%d elapsed=%.3fs",
            len(img_paths),
            len(processed_imgs),
            time.perf_counter() - classify_start,
        )
        return batch_results_info

    def _classify_dino_crops(
        self,
        det_results,
        original_imgs_rgb,
        *,
        source_indices=None,
        defer_sequence=False,
        processed_imgs=None,
        prepared_boxes=None,
    ):
        if self.dino_classifier is None:
            return [{} for _ in det_results], [{} for _ in det_results]
        partzoom = (
            self.dino_classifier.partzoom
            if getattr(self.dino_classifier, "uses_partzoom", False) is True
            else None
        )
        dual_evidence = getattr(self.dino_classifier, "uses_dual_evidence", False) is True
        if partzoom is not None and dual_evidence:
            raise ValueError("DINOv3 classifier cannot enable Part-Zoom and dual evidence together")
        if prepared_boxes is None:
            prepared_boxes = [_detached_boxes(result) for result in det_results]
        paths = getattr(self, "_dinov3_current_paths", ())
        collector = getattr(self, "_dinov3_collector", None)
        if paths and collector is not None:
            boxed_indices = dict.fromkeys(
                source_indices[index] if source_indices is not None else index
                for index, boxes in enumerate(prepared_boxes)
                if boxes
            )
            if boxed_indices:
                collector.prepare_photo_digests(
                    paths[index] for index in boxed_indices if 0 <= index < len(paths)
                )
        crop_tasks = []
        source_sizes = {}
        for result_index, boxes in enumerate(prepared_boxes):
            if not boxes:
                continue
            source = original_imgs_rgb[result_index]
            if source is None:
                if processed_imgs is None or result_index >= len(processed_imgs):
                    continue
                source = processed_imgs[result_index]
                if source is None:
                    continue
            source_sizes[result_index] = tuple(source.shape[1::-1])
            for box_index, box in enumerate(boxes):
                crop_tasks.append(
                    (result_index, box_index, box, source, True)
                    if partzoom is not None or dual_evidence
                    else (result_index, box_index, box, source)
                )

        crops = []
        crop_map = []
        if crop_tasks:
            def crop_worker(task):
                item = self._crop_single_box(task)
                if item is None:
                    return None
                result_index, box_index, crop = item
                if original_imgs_rgb[result_index] is None:
                    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                return result_index, box_index, crop

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                for item in executor.map(crop_worker, crop_tasks):
                    if item is None:
                        continue
                    result_index, box_index, crop = item
                    crops.append(crop)
                    crop_map.append((result_index, box_index))

        candidate_maps = [{} for _ in det_results]
        selected_maps = [{} for _ in det_results]
        if not crops:
            return candidate_maps, selected_maps

        packed = [None] * len(crops)
        sharpness = None
        if partzoom is not None:
            from system.dinov3.partzoom import pack_views

            views = partzoom.encode(crops)
            packed = [pack_views(x, v, s) for x, v, s in zip(*views)]
            embeddings = views[0][:, 0]
            predictions = (
                [None] * len(crops)
                if defer_sequence
                else self.dino_classifier.classify_features(embeddings, part_views=views)
            )
        elif dual_evidence:
            from system.dinov3.dual_evidence import crop_sharpness

            encoder = getattr(self.dino_classifier, "encoder", None)
            if encoder is None:
                raise RuntimeError("DINOv3 encoder is not loaded")
            embeddings = encoder.encode(crops, array_color="rgb")
            sharpness = np.asarray(
                [crop_sharpness(crop, array_color="rgb") for crop in crops],
                dtype=np.float32,
            )
            if sharpness.shape != (len(crops),) or not np.isfinite(sharpness).all():
                raise RuntimeError("DINOv3 crop sharpness did not match the encoded crops")
            predictions = (
                [None] * len(crops)
                if defer_sequence
                else self.dino_classifier.classify_features(
                    embeddings,
                    sharpness=sharpness,
                )
            )
        elif defer_sequence:
            embeddings = self.dino_classifier.encoder.encode(crops, array_color="rgb")
            predictions = [None] * len(embeddings)
        else:
            predictions = self.dino_classifier.classify_crops(crops, array_color="rgb")
            embeddings = [prediction.embedding for prediction in predictions]
        if len(predictions) != len(crop_map):
            raise RuntimeError(
                "DINOv3 classifier returned a different number of predictions than crops"
            )
        from system.dinov3.processor import DinoV3CropRecord

        for crop_index, (prediction, embedding, extra, (result_index, box_index)) in enumerate(
            zip(predictions, embeddings, packed, crop_map)
        ):
            box = prepared_boxes[result_index][box_index]
            from system.dinov3.detection_categories import (
                category_for_box,
                detector_category_candidate,
            )

            detector_category = category_for_box(det_results[result_index], box)
            detection_confidence = float(box.conf.item())
            bbox = tuple(float(value) for value in _box_bbox(box))
            candidate = {}
            if prediction is not None:
                candidate = prediction.as_candidate(
                    detection_confidence=detection_confidence
                )
                candidate.update({"predicted_species": prediction.species})
                candidate_maps[result_index][box_index] = [candidate]
                selected_maps[result_index][box_index] = (
                    candidate if prediction.accepted else None
                )
                if detector_category in {"person", "vehicle"}:
                    candidate = detector_category_candidate(
                        detector_category,
                        detection_confidence,
                        complete=False,
                    )
                    candidate_maps[result_index][box_index] = [candidate]
                    selected_maps[result_index][box_index] = candidate
            source_index = (
                source_indices[result_index]
                if source_indices is not None
                else result_index
            )
            path = (
                self._dinov3_current_paths[source_index]
                if source_index < len(self._dinov3_current_paths)
                else getattr(
                    det_results[result_index],
                    "path",
                    f"crop-image:{source_index}",
                )
            )
            candidate["sequence_pending"] = True
            candidate["sequence_status"] = "pending"
            self._dinov3_collector.record_crop(
                DinoV3CropRecord(
                    image_path=str(path),
                    box_index=box_index,
                    image_size=source_sizes[result_index],
                    bbox=bbox,
                    detection_confidence=detection_confidence,
                    raw_embedding=embedding.copy(),
                    partzoom_data=extra,
                    initial_prediction=prediction,
                    initial_candidate=dict(candidate),
                    detector_category=detector_category,
                    sharpness=(
                        float(sharpness[crop_index])
                        if sharpness is not None
                        else None
                    ),
                )
            )
        return candidate_maps, selected_maps

    def _predict_images(self, processed, originals, *, conf, iou, classes, **options):
        # A static LiteRT photo is already RGB. For video the processed frame
        # remains BGR and has a separate RGB copy for classification crops.
        rgb_predict = getattr(self.model, "predict_rgb_images", None)
        if callable(rgb_predict) and len(originals) == len(processed) and all(
            image is source for image, source in zip(processed, originals)
        ):
            return rgb_predict(originals, conf=conf, iou=iou, classes=classes)
        from system.dinov3.tensorrt_video import predict_images

        return predict_images(self, processed, conf=conf, iou=iou, classes=classes, **options)

    def _detect_batch_dino(self, img_paths: List[str], **kwargs) -> List[Dict[str, Any]]:
        self._dinov3_current_paths = tuple(img_paths)
        self._dinov3_collector.discard_paths(img_paths)
        if self.model is None and self.model_path:
            self.model = self._load_model(str(self.model_path))
        if self.model is None:
            raise ValueError("联合分类模型必须同时选择探测模型。")

        preloaded_data = kwargs.get("preloaded_data")
        loaded = preloaded_data or self.preload_batch_data(img_paths)
        if not loaded:
            return [empty_detection_result(error=_READ_ERROR) for _ in img_paths]
        valid_indices, processed_imgs, original_imgs_rgb = loaded
        if not processed_imgs:
            return [empty_detection_result(error=_READ_ERROR) for _ in img_paths]

        use_fp16 = bool(kwargs.get("use_fp16", False))
        encoder = getattr(self.dino_classifier, "encoder", None)
        if encoder is not None and hasattr(encoder, "use_fp16"):
            encoder.use_fp16 = bool(
                use_fp16 and getattr(encoder, "device", None) == "cuda"
            )
        device_name, use_fp16 = self._determine_device(use_fp16)
        pz = (
            self.dino_classifier.partzoom
            if getattr(self.dino_classifier, "uses_partzoom", False) is True
            else None
        )
        if pz is not None:
            pz.set_precision(use_fp16)
        precision = {"half": use_fp16}
        if self.model_path and str(self.model_path).lower().endswith(".pt"):
            from ultralytics.cfg import DEFAULT_CFG_DICT

            if "quantize" in DEFAULT_CFG_DICT:
                precision = {"quantize": 16 if use_fp16 else None}
        self._sync_device(device_name)
        detect_started = time.perf_counter()
        det_results = self._predict_images(
            processed_imgs, original_imgs_rgb,
            augment=kwargs.get("augment", True),
            agnostic_nms=kwargs.get("agnostic_nms", True),
            imgsz=kwargs.get("imgsz", 1920),
            **precision,
            device=device_name,
            iou=kwargs.get("iou", 0.3),
            conf=kwargs.get("conf", 0.25),
            classes=kwargs.get("classes"),
            save=False,
        )
        self._sync_device(device_name)
        detect_elapsed = time.perf_counter() - detect_started
        prepared_boxes = [_detached_boxes(result) for result in det_results]
        classify_started = time.perf_counter()
        candidate_maps, selected_maps = self._classify_dino_crops(
            det_results,
            original_imgs_rgb,
            source_indices=valid_indices,
            defer_sequence=bool(kwargs.get("defer_dinov3_sequence", False)),
            processed_imgs=processed_imgs,
            prepared_boxes=prepared_boxes,
        )
        logger.info(
            "DINOv3 batch timing: images=%d detect=%.3fs classify=%.3fs detector_fp16=%s classifier_fp16=%s",
            len(processed_imgs),
            detect_elapsed,
            time.perf_counter() - classify_started,
            use_fp16,
            pz.head.use_fp16 if pz is not None else getattr(encoder, "use_fp16", False),
        )
        return assemble_detection_batch(
            img_paths=img_paths,
            valid_indices=valid_indices,
            det_results=det_results,
            prepared_boxes=prepared_boxes,
            candidate_maps=candidate_maps,
            selected_maps=selected_maps,
            translation_dict=getattr(self, "translation_dict", {}) or {},
            classified=True,
            confidence_priority=kwargs.get("confidence_priority", "classification"),
            confidence_weights=None,
            read_error=_READ_ERROR,
        )

    def _detect_batch_standard(
        self,
        img_paths: List[str],
        use_fp16: bool = False,
        iou: float = 0.3,
        conf: float = 0.25,
        augment: bool = True,
        agnostic_nms: bool = True,
        timeout: float = 60.0,
        preloaded_data: Optional[Tuple] = None,
        classes: Optional[List[int]] = None,
        imgsz: int = 1920,
        confidence_priority: str = "classification",
        selected_species_names: Optional[List[str]] = None,
        cleanup_cache: bool = False,
        **_kwargs,
    ) -> List[Dict[str, Any]]:
        del timeout
        device_name, use_fp16 = self._determine_device(use_fp16)
        w_det, w_cls = combined_confidence_weights(confidence_priority)
        if not getattr(self, "model", None):
            if getattr(self, "cls_model", None):
                classification_results = self._classify_batch_species(
                    img_paths,
                    use_fp16=use_fp16,
                    conf=conf,
                    preloaded_data=preloaded_data,
                    classes=classes,
                )
                self.cleanup_runtime_cache(
                    clear_cuda_cache=self._should_clear_cuda_cache(cleanup_cache),
                    force_gc=False,
                )
                return classification_results
            return [empty_detection_result() for _ in img_paths]

        batch_total_start = time.perf_counter()
        preprocess_start = time.perf_counter()
        if preloaded_data:
            valid_indices, processed_imgs, original_imgs_rgb = preloaded_data
        else:
            loaded = self.preload_batch_data(img_paths)
            if not loaded:
                return [empty_detection_result() for _ in img_paths]
            valid_indices, processed_imgs, original_imgs_rgb = loaded
        preprocess_elapsed = time.perf_counter() - preprocess_start
        logger.info(
            "Batch preprocess: requested=%d valid=%d preloaded=%s elapsed=%.3fs",
            len(img_paths),
            len(processed_imgs),
            bool(preloaded_data),
            preprocess_elapsed,
        )
        if not processed_imgs:
            return [empty_detection_result() for _ in img_paths]

        temp_run_project = _runtime_logs_dir("yolo")
        self._sync_device(device_name)
        detect_start = time.perf_counter()
        det_results = self._predict_images(
            processed_imgs,
            original_imgs_rgb,
            augment=augment,
            agnostic_nms=agnostic_nms,
            imgsz=imgsz,
            half=use_fp16,
            device=device_name,
            iou=iou,
            conf=conf,
            classes=classes,
            project=temp_run_project,
            name="detect_log",
            save=False,
        )
        self._sync_device(device_name)
        detect_elapsed = time.perf_counter() - detect_start
        cpu_results = []
        for result in det_results:
            try:
                cpu_results.append(result.cpu() if hasattr(result, "cpu") else result)
            except Exception as exc:
                logger.debug("Failed to move detection result to CPU: %s", exc)
                cpu_results.append(result)
        det_results = cpu_results
        prepared_boxes = [_detached_boxes(result) for result in det_results]
        candidate_maps = [{} for _ in det_results]
        selected_maps = [{} for _ in det_results]
        crop_elapsed = 0.0
        classify_elapsed = 0.0
        crop_count = 0

        if getattr(self, "cls_model", None):
            crop_tasks = []
            for result_index, boxes in enumerate(prepared_boxes):
                if not boxes:
                    continue
                original = original_imgs_rgb[result_index]
                for box_index, box in enumerate(boxes):
                    crop_tasks.append((result_index, box_index, box, original))
            all_crops = []
            crop_map_info = []
            if crop_tasks:
                crop_start = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                    for item in executor.map(self._crop_single_box, crop_tasks):
                        if item is None:
                            continue
                        result_index, box_index, crop = item
                        all_crops.append(crop)
                        crop_map_info.append((result_index, box_index))
                crop_elapsed = time.perf_counter() - crop_start
                crop_count = len(all_crops)

            if all_crops:
                self._sync_device(device_name)
                classify_start = time.perf_counter()
                cls_results_list = list(
                    self.cls_model(
                        all_crops,
                        half=use_fp16,
                        device=device_name,
                        save=False,
                        project=temp_run_project,
                        name="cls_log",
                        exist_ok=True,
                    )
                )
                normalized_selected = normalize_selected_species(selected_species_names)
                probabilities = self._classification_probabilities(cls_results_list)
                translation_dict = getattr(self, "translation_dict", {}) or {}
                for crop_index, (cls_result, probs_cpu) in enumerate(
                    zip(cls_results_list, probabilities, strict=True)
                ):
                    result_index, box_index = crop_map_info[crop_index]
                    det_conf = float(prepared_boxes[result_index][box_index].conf)
                    ranked_indices = sorted(
                        range(len(probs_cpu)),
                        key=probs_cpu.__getitem__,
                        reverse=True,
                    )
                    candidates = []
                    for class_id in ranked_indices:
                        raw_name = cls_result.names[class_id]
                        translated = translation_dict.get(raw_name, raw_name)
                        if not candidate_matches_selected_species(
                            str(raw_name),
                            str(translated),
                            selected_species_names,
                            normalized_selected=normalized_selected,
                        ):
                            continue
                        class_confidence = float(probs_cpu[class_id])
                        candidates.append(
                            {
                                "name": translated,
                                "conf": det_conf * w_det + class_confidence * w_cls,
                                "raw_cls_conf": class_confidence,
                                "raw_det_conf": det_conf,
                            }
                        )
                        if len(candidates) >= 3:
                            break
                    candidates.sort(key=lambda item: item["conf"], reverse=True)
                    candidate_maps[result_index][box_index] = candidates
                    selected_maps[result_index][box_index] = next(
                        (
                            candidate
                            for candidate in candidates
                            if float(candidate["conf"]) >= conf
                        ),
                        None,
                    )
                self._sync_device(device_name)
                classify_elapsed = time.perf_counter() - classify_start

        assembly_start = time.perf_counter()
        backend_kind = self._backend_name()
        output = assemble_detection_batch(
            img_paths=img_paths,
            valid_indices=valid_indices,
            det_results=det_results,
            prepared_boxes=prepared_boxes,
            candidate_maps=candidate_maps,
            selected_maps=selected_maps,
            translation_dict=getattr(self, "translation_dict", {}) or {},
            classified=bool(getattr(self, "cls_model", None)),
            confidence_priority=confidence_priority,
            confidence_weights=(
                None
                if backend_kind == "litert"
                else {"detection": w_det, "classification": w_cls}
            ),
        )
        logger.info(
            (
                "Batch timing: requested=%d valid=%d crops=%d "
                "preprocess=%.3fs detect=%.3fs crop=%.3fs classify=%.3fs "
                "merge=%.3fs total=%.3fs"
            ),
            len(img_paths),
            len(processed_imgs),
            crop_count,
            preprocess_elapsed,
            detect_elapsed,
            crop_elapsed,
            classify_elapsed,
            time.perf_counter() - assembly_start,
            time.perf_counter() - batch_total_start,
        )
        self.cleanup_runtime_cache(
            clear_cuda_cache=self._should_clear_cuda_cache(cleanup_cache),
            force_gc=False,
        )
        return output

    def detect_batch_species(
        self,
        img_paths: List[str],
        **kwargs,
    ) -> List[Dict[str, Any]]:
        if getattr(self, "dino_classifier", None) is not None:
            return self._detect_batch_dino(img_paths, **kwargs)
        if "confidence_priority" not in kwargs:
            backend_kind = self._backend_name()
            if backend_kind == "litert":
                kwargs["confidence_priority"] = "detection"
        return self._detect_batch_standard(img_paths, **kwargs)

    @staticmethod
    def _video_processed_frame_count(source_path: str, stride: int) -> int:
        cap = cv2.VideoCapture(source_path)
        if not cap.isOpened():
            return 0
        try:
            total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        finally:
            cap.release()
        stride = max(1, int(stride))
        return (total_frames + stride - 1) // stride if total_frames else 0

    def video_track_stream(
        self,
        video_source,
        *,
        use_fp16,
        iou,
        conf,
        augment,
        agnostic_nms,
        vid_stride,
        imgsz,
        classes=None,
        require_ultralytics_tracker=False,
        batch_size=1,
        video_engine=None,
    ):
        from ultralytics import __version__ as yolo_version
        from ultralytics.cfg import DEFAULT_CFG_DICT
        from ultralytics.trackers.track import TRACKER_MAP
        from system.model_sync.layout import resolve_tracker_config

        supported = "ultralytics-tracker" in TRACKER_MAP
        if require_ultralytics_tracker:
            if yolo_version != _REQUIRED_TRACKING_ULTRALYTICS or not supported:
                raise RuntimeError(
                    f"TGEF 全部识别需要 Ultralytics {_REQUIRED_TRACKING_ULTRALYTICS}，"
                    "请在环境维护中更新 YOLO 依赖。"
                )
        tracker_config = resolve_tracker_config(
            supports_ultralytics_tracker=supported
        )
        if require_ultralytics_tracker:
            from ultralytics.utils import YAML

            if (
                not os.path.isfile(tracker_config)
                or YAML.load(tracker_config).get("tracker_type")
                != "ultralytics-tracker"
            ):
                raise RuntimeError(
                    "TGEF 全部识别需要启用 res/trackers/ultralytics-tracker.yaml。"
                )
        device_name, use_fp16 = self._determine_device(use_fp16)
        precision = (
            {"quantize": 16 if use_fp16 else None}
            if "quantize" in DEFAULT_CFG_DICT
            else {"half": use_fp16}
        )
        logger.info(
            "开始直接追踪视频: source=%s stride=%d batch=%d device=%s ultralytics=%s tracker=%s",
            video_source,
            vid_stride,
            batch_size,
            device_name,
            yolo_version,
            tracker_config,
        )
        tracker_model = self.model if video_engine is None else video_engine
        track = getattr(tracker_model, "track", None)
        if not callable(track):
            raise RuntimeError("当前探测模型不支持视频追踪。")
        results = track(
            source=video_source,
            tracker=tracker_config,
            augment=augment,
            agnostic_nms=agnostic_nms,
            imgsz=imgsz,
            **precision,
            device=device_name,
            iou=iou,
            conf=conf,
            classes=classes,
            persist=False,
            save=False,
            project=_runtime_logs_dir("yolo"),
            name="track_log",
            exist_ok=True,
            stream=True,
            vid_stride=vid_stride,
            batch=batch_size,
        )
        return results, tracker_config, yolo_version

    def detect_video_species(
        self,
        video_source: str,
        output_dir: str,
        use_fp16: bool = False,
        iou: float = 0.3,
        conf: float = 0.25,
        augment: bool = True,
        agnostic_nms: bool = True,
        status_callback: Optional[Any] = None,
        vid_stride: int = 1,
        temp_video_dir: Optional[str] = None,
        classes: Optional[List[int]] = None,
        imgsz: int = 1920,
        extra_db_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        from system.dinov3.tensorrt_video import EngineError, backend_metadata, disable_engine

        if not self.model:
            return {"error": "Model not loaded"}
        vid_stride = max(1, int(vid_stride))
        output_dir = os.path.normpath(output_dir)
        video_name = os.path.splitext(os.path.basename(video_source))[0]
        if "http" in video_source:
            video_name = "stream_result"
        try:
            processed_frame_count = self._video_processed_frame_count(
                video_source,
                vid_stride,
            )
            results, tracker_config, yolo_version = self.video_track_stream(
                video_source,
                use_fp16=use_fp16,
                iou=iou,
                conf=conf,
                augment=augment,
                agnostic_nms=agnostic_nms,
                vid_stride=vid_stride,
                classes=classes,
                imgsz=imgsz,
                video_engine=getattr(self, "_neri_video_engine", None),
            )
            tracks_data = defaultdict(list)
            current_track_frame = 0
            translation_dict = getattr(self, "translation_dict", {}) or {}
            for result in results:
                current_track_frame += 1
                original_real_frame_idx = (current_track_frame - 1) * vid_stride
                frame_boxes = getattr(result, "boxes", None)
                if (
                    frame_boxes is not None
                    and hasattr(frame_boxes, "cpu")
                    and (status_callback or frame_boxes.id is not None)
                ):
                    frame_boxes = frame_boxes.cpu()
                frame_classes = (
                    _to_cpu_python(frame_boxes.cls)
                    if frame_boxes is not None
                    and (status_callback or frame_boxes.id is not None)
                    else None
                )
                if status_callback:
                    try:
                        frame_counts = Counter()
                        if frame_boxes and frame_classes is not None:
                            for cls_id in frame_classes:
                                name = result.names[int(cls_id)]
                                frame_counts[translation_dict.get(name, name)] += 1
                        speed_ms = (
                            sum(result.speed.values())
                            if hasattr(result, "speed")
                            and isinstance(result.speed, dict)
                            else 0.0
                        )
                        height, width = (
                            result.orig_shape
                            if hasattr(result, "orig_shape")
                            else (0, 0)
                        )
                        progress_total = max(processed_frame_count, current_track_frame)
                        status_callback(
                            current_track_frame,
                            progress_total,
                            width,
                            height,
                            frame_counts,
                            speed_ms,
                        )
                    except Exception as exc:
                        if "强制停止" in str(exc):
                            raise
                        logger.error("视频状态回调出错: %s", exc)
                if frame_boxes is None or frame_boxes.id is None:
                    continue
                ids = _to_cpu_python(frame_boxes.id)
                classes_data = frame_classes
                confs = _to_cpu_python(frame_boxes.conf)
                boxes = _to_cpu_python(frame_boxes.xyxy)
                for raw_id, raw_cls, conf_val, box_val in zip(
                    ids,
                    classes_data,
                    confs,
                    boxes,
                ):
                    cls_id = int(raw_cls)
                    english_name = result.names[cls_id]
                    tracks_data[int(raw_id)].append(
                        {
                            "frame_index": original_real_frame_idx,
                            "species": translation_dict.get(
                                english_name,
                                english_name,
                            ),
                            "original_species": english_name,
                            "confidence": float(conf_val),
                            "bbox": [float(x) for x in box_val],
                        }
                    )
            target_json_dir = temp_video_dir or output_dir
            os.makedirs(target_json_dir, exist_ok=True)
            json_output_path = os.path.join(
                target_json_dir,
                f"{video_name}.json",
            )
            final_json_data = {
                **backend_metadata(self),
                "video_source": video_source,
                "total_frames_processed": current_track_frame,
                "vid_stride": vid_stride,
                "tracker_config": tracker_config,
                "ultralytics_version": yolo_version,
                "tracks": dict(tracks_data),
            }
            logger.info("视频处理完成，JSON已保存至: %s", json_output_path)
            full_video_filename = os.path.basename(video_source)
            try:
                from system.detection_db import get_db_path, init_db, upsert_detection

                db_path = get_db_path(target_json_dir)
                if not os.path.exists(db_path):
                    init_db(db_path)
                upsert_detection(
                    db_path,
                    video_name,
                    full_video_filename,
                    final_json_data,
                )
            except Exception as db_err:
                logger.warning(
                    "同步视频检测结果到软件缓存 SQLite 失败（不影响正常流程）: %s",
                    db_err,
                )
            if extra_db_dir:
                try:
                    from system.detection_db import get_db_path, init_db, upsert_detection

                    extra_db_path = get_db_path(extra_db_dir)
                    if not os.path.exists(extra_db_path):
                        init_db(extra_db_path)
                    upsert_detection(
                        extra_db_path,
                        video_name,
                        full_video_filename,
                        final_json_data,
                    )
                except Exception as db_err:
                    logger.warning(
                        "同步视频检测结果到图像文件夹 SQLite 失败: %s",
                        db_err,
                    )
            return {
                "json_path": json_output_path,
                "frame_count": current_track_frame,
                "status": "success",
            }
        except EngineError:
            if getattr(self, "_neri_video_engine", None) is None:
                raise
            disable_engine(self)
            logger.warning(
                "TensorRT 视频追踪失败，改用 PyTorch 从首帧重试",
                exc_info=True,
            )
            return self.detect_video_species(
                video_source,
                output_dir,
                use_fp16=use_fp16,
                iou=iou,
                conf=conf,
                augment=augment,
                agnostic_nms=agnostic_nms,
                status_callback=status_callback,
                vid_stride=vid_stride,
                temp_video_dir=temp_video_dir,
                classes=classes,
                imgsz=imgsz,
                extra_db_dir=extra_db_dir,
            )
        except Exception as exc:
            logger.error("视频追踪失败: %s", exc)
            return {"error": str(exc), "status": "failed"}

    def _get_first_detected_species(self, results: Any) -> str:
        try:
            for result in results:
                boxes = _detached_boxes(result)
                if boxes:
                    return result.names[int(boxes[0].cls.item())]
        except Exception as exc:
            logger.error("获取物种名称失败: %s", exc)
        return "unknown"

    def save_detection_temp(
        self,
        results: Any,
        image_name: str,
        temp_photo_dir: str,
    ) -> str:
        if not results or not temp_photo_dir:
            return ""
        try:
            os.makedirs(temp_photo_dir, exist_ok=True)
            result_file = os.path.join(temp_photo_dir, image_name)
            for result in results:
                from PIL import Image

                result_img = Image.fromarray(result.plot()[..., ::-1])
                result_img.save(result_file, "JPEG", quality=95)
                return result_file
        except Exception as exc:
            logger.error("保存临时检测结果图片失败: %s", exc)
            return ""

    def save_detection_info_json(
        self,
        results,
        image_name: str,
        species_info: dict,
        temp_photo_dir: str,
        extra_db_dir: str = None,
    ) -> str:
        if not results or not temp_photo_dir:
            return ""
        try:
            os.makedirs(temp_photo_dir, exist_ok=True)
            data_to_save = {
                "物种名称": species_info.get("物种名称", ""),
                "物种数量": species_info.get("物种数量", ""),
                "最低置信度": species_info.get("最低置信度", ""),
                "检测时间": species_info.get("检测时间", ""),
            }
            boxes_info = []
            all_confidences = []
            all_classes = []
            names_map = {}
            translation_dict = getattr(self, "translation_dict", {}) or {}
            for result in results:
                names_map = {
                    class_id: translation_dict.get(english_name, english_name)
                    for class_id, english_name in result.names.items()
                }
                if result.boxes is not None:
                    boxes = _detached_boxes(result)
                    confidences = [box.conf.item() for box in boxes]
                    classes = [box.cls.item() for box in boxes]
                    for index, box in enumerate(boxes):
                        class_id = int(classes[index])
                        species_name = result.names[class_id]
                        translated_name = translation_dict.get(
                            species_name,
                            species_name,
                        )
                        box_info = {
                            "物种": translated_name,
                            "置信度": float(confidences[index]),
                            "边界框": [
                                float(value) for value in _box_bbox(box)
                            ],
                        }
                        if (
                            hasattr(result, "candidates_data")
                            and index in result.candidates_data
                        ):
                            candidates = result.candidates_data[index]
                            box_info["候选项"] = candidates
                            if candidates:
                                box_info["物种"] = candidates[0]["name"]
                                box_info["置信度"] = candidates[0]["conf"]
                        boxes_info.append(box_info)
                    all_confidences = confidences
                    all_classes = classes
            data_to_save["检测框"] = boxes_info
            data_to_save["all_confidences"] = all_confidences
            data_to_save["all_classes"] = all_classes
            data_to_save["names_map"] = names_map
            base_name, _ = os.path.splitext(image_name)
            try:
                from system.detection_db import get_db_path, init_db, upsert_detection

                db_path = get_db_path(temp_photo_dir)
                if not os.path.exists(db_path):
                    init_db(db_path)
                upsert_detection(db_path, base_name, image_name, data_to_save)
            except Exception as db_err:
                logger.warning("写入软件缓存 SQLite 失败: %s", db_err)
            if extra_db_dir:
                try:
                    from system.detection_db import get_db_path, init_db, upsert_detection

                    extra_db_path = get_db_path(extra_db_dir)
                    if not os.path.exists(extra_db_path):
                        init_db(extra_db_path)
                    upsert_detection(
                        extra_db_path,
                        base_name,
                        image_name,
                        data_to_save,
                    )
                except Exception as db_err:
                    logger.warning(
                        "同步视频检测结果到图像文件夹 SQLite 失败: %s",
                        db_err,
                    )
            return ""
        except Exception as exc:
            logger.error("保存检测结果至数据库失败: %s", exc)
            return ""
