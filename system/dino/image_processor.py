"""DINOv3-aware image processor adapter.

The adapter can be constructed without importing Ultralytics. The generic YOLO
processor is loaded lazily only when detector work actually needs it.
"""
from __future__ import annotations

import concurrent.futures
import logging
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class ImageProcessor:
    def __init__(self, model_path: Optional[str]):
        self.model_path = model_path or None
        self.model = None
        self.cls_model = None
        self._legacy = None
        self._image_reader_color = "bgr"
        self.dino_classifier = None
        self.dinov3_classifier = None
        self._dinov3_collector = None
        self._dinov3_current_paths = ()
        self._photo_memory_guard = None

        # Preserve eager model loading when the normal YOLO runtime is present,
        # but do not make importing/constructing the DINOv3 adapter depend on it.
        if self.model_path:
            try:
                self._ensure_legacy()
            except ModuleNotFoundError as exc:
                if exc.name != "ultralytics":
                    raise

    def _ensure_legacy(self):
        legacy = self._legacy
        if legacy is not None:
            return legacy

        from pathlib import Path
        if self.model_path and Path(self.model_path).suffix.lower() in {".tflite", ".litert"}:
            from .litert_image_processor import LiteRtImageProcessor as LegacyImageProcessor
        else:
            from system.image_processor_legacy import ImageProcessor as LegacyImageProcessor

        legacy = LegacyImageProcessor(self.model_path)
        legacy._image_reader = self._read_image
        self._image_reader_color = getattr(legacy, "_static_image_color", "bgr")
        legacy._image_reader_color = self._image_reader_color
        self._legacy = legacy
        self.model = legacy.model
        self.cls_model = legacy.cls_model
        return legacy

    @staticmethod
    def _crop_single_box(args):
        """Keep the calibrated 10% expansion and square padding without torch."""
        import cv2
        from system.host_memory import is_host_memory_error
        result_index, box_index, box, image, *options = args
        try:
            height, width = image.shape[:2]
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            expansion = .05 if options else .1
            pad_w, pad_h = int((x2-x1)*expansion), int((y2-y1)*expansion)
            left, top = max(0,x1-pad_w), max(0,y1-pad_h)
            right, bottom = min(width,x2+pad_w), min(height,y2+pad_h)
            if right <= left or bottom <= top:
                return None
            crop = image[top:bottom,left:right]
            if options:
                return result_index, box_index, crop
            ch, cw = crop.shape[:2]
            size = max(ch,cw)
            pt, pl = (size-ch)//2, (size-cw)//2
            if ch != cw:
                crop = cv2.copyMakeBorder(crop,pt,size-ch-pt,pl,size-cw-pl,
                                         cv2.BORDER_CONSTANT,value=(114,114,114))
            return result_index, box_index, crop
        except Exception as exc:
            if is_host_memory_error(exc):
                raise
            return None

    def __getattr__(self, name: str):
        if name == "_legacy":
            raise AttributeError(name)
        legacy = self._ensure_legacy()
        return getattr(legacy, name)

    def load_cls_model(self, model_path: str) -> None:
        legacy = self._ensure_legacy()
        legacy.load_cls_model(model_path)
        self.cls_model = legacy.cls_model

    def load_dino_classifier(self, classifier) -> None:
        if getattr(classifier, "backend", None) != "dinov3":
            raise ValueError("Only DINOv3 classification models are supported.")
        from system.dinov3.processor import DinoV3CropCollector

        self.dino_classifier = classifier
        self.dinov3_classifier = classifier
        self._dinov3_collector = DinoV3CropCollector()

    def preload_batch_data(self, img_paths):
        legacy = self._ensure_legacy()
        legacy._photo_memory_guard = self._photo_memory_guard
        legacy._defer_photo_rgb = self.dino_classifier is not None
        return legacy.preload_batch_data(img_paths)

    def _read_image(self, path):
        if self._dinov3_collector is not None:
            from system.dinov3.processor import read_image_with_digest

            return read_image_with_digest(
                path,
                self._dinov3_collector,
                color=self._image_reader_color,
            )
        import cv2

        if self._image_reader_color == "rgb":
            return self._legacy._read_static_image_rgb(path)
        return cv2.imread(path)

    def release_batch_images(self):
        if self._legacy is not None:
            self._legacy.release_batch_images()

    def _classify_dino_crops(
        self,
        det_results,
        original_imgs_rgb,
        *,
        source_indices=None,
        defer_sequence=False,
        processed_imgs=None,
    ):
        if self.dino_classifier is None:
            return [{} for _ in det_results], [{} for _ in det_results]
        partzoom = self.dino_classifier.partzoom if getattr(self.dino_classifier, "uses_partzoom", False) is True else None
        dual_evidence = getattr(self.dino_classifier, "uses_dual_evidence", False) is True
        if partzoom is not None and dual_evidence:
            raise ValueError("DINOv3 classifier cannot enable Part-Zoom and dual evidence together")
        crop_tasks = []
        source_sizes = {}
        for result_index, result in enumerate(det_results):
            boxes = getattr(result, "boxes", None)
            if boxes is None:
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
            import cv2

            def crop_worker(task):
                item = self._crop_single_box(task)
                if item is None:
                    return None
                result_index, box_index, crop = item
                # A missing RGB copy marks a BGR photo. Crop first so only
                # detected regions need a new buffer and a channel swap.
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
        if partzoom is not None:
            from system.dinov3.partzoom import pack_views
            views = partzoom.encode(crops)
            packed = [pack_views(x,v,s) for x,v,s in zip(*views)]
            embeddings = views[0][:,0]
            predictions = ([None] * len(crops) if defer_sequence else
                           self.dino_classifier.classify_features(embeddings,part_views=views))
        elif dual_evidence:
            import numpy as np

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
            # A video is classified once all sampled frames are available.
            # Both the PyTorch and LiteRT encoders implement this contract.
            embeddings = self.dino_classifier.encoder.encode(crops, array_color="rgb")
            predictions = [None] * len(embeddings)
            sharpness = None
        else:
            predictions = self.dino_classifier.classify_crops(crops, array_color="rgb")
            embeddings = [prediction.embedding for prediction in predictions]
            sharpness = None
        if partzoom is not None:
            sharpness = None
        if len(predictions) != len(crop_map):
            raise RuntimeError(
                "DINOv3 classifier returned a different number of predictions than crops"
            )
        from system.dinov3.processor import DinoV3CropRecord

        for crop_index, (prediction, embedding, extra, (result_index, box_index)) in enumerate(
            zip(predictions, embeddings, packed, crop_map)
        ):
            box = det_results[result_index].boxes[box_index]
            from system.dinov3.detection_categories import category_for_box, detector_category_candidate
            detector_category = category_for_box(det_results[result_index], box)
            detection_confidence = float(box.conf.item())
            bbox = tuple(float(value) for value in box.xyxy.tolist()[0])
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
                    candidate = detector_category_candidate(detector_category, detection_confidence, complete=False)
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

    def detect_batch_species(
        self,
        img_paths: List[str],
        **kwargs,
    ) -> List[Dict[str, Any]]:
        if self.dino_classifier is None:
            return self._ensure_legacy().detect_batch_species(img_paths, **kwargs)
        self._dinov3_current_paths = tuple(img_paths)
        self._dinov3_collector.discard_paths(img_paths)

        if self.model is None and self.model_path:
            try:
                legacy = self._ensure_legacy()
                self.model = legacy.model
            except ModuleNotFoundError as exc:
                if exc.name != "ultralytics":
                    raise

        if self.model is None:
            raise ValueError("联合分类模型必须同时选择探测模型。")

        preloaded_data = kwargs.get("preloaded_data")
        loaded = preloaded_data or self.preload_batch_data(img_paths)
        if not loaded:
            return [
                {
                    "物种名称": "",
                    "物种数量": "",
                    "detect_results": None,
                    "最低置信度": None,
                    "error": "图片无法读取或解码，请检查文件是否为空或损坏。",
                }
                for _ in img_paths
            ]
        valid_indices, processed_imgs, original_imgs_rgb = loaded
        if not processed_imgs:
            return [
                {
                    "物种名称": "",
                    "物种数量": "",
                    "detect_results": None,
                    "最低置信度": None,
                    "error": "图片无法读取或解码，请检查文件是否为空或损坏。",
                }
                for _ in img_paths
            ]

        use_fp16 = bool(kwargs.get("use_fp16", False))
        encoder = getattr(self.dino_classifier, "encoder", None)
        if encoder is not None and hasattr(encoder, "use_fp16"):
            encoder.use_fp16 = bool(
                use_fp16 and getattr(encoder, "device", None) == "cuda"
            )
        device_name, use_fp16 = self._determine_device(use_fp16)
        pz = self.dino_classifier.partzoom if getattr(self.dino_classifier, "uses_partzoom", False) is True else None
        if pz is not None:
            pz.set_precision(use_fp16)
        precision = {"half": use_fp16}
        if self.model_path and str(self.model_path).lower().endswith(".pt"):
            from ultralytics.cfg import DEFAULT_CFG_DICT
            if "quantize" in DEFAULT_CFG_DICT:
                precision = {"quantize": 16 if use_fp16 else None}
        self._sync_device(device_name)
        detect_started = time.perf_counter()
        rgb_predict = getattr(self.model, "predict_rgb_images", None)
        direct_rgb_inputs = (
            callable(rgb_predict)
            and len(original_imgs_rgb) == len(processed_imgs)
            and all(
                processed is original
                for processed, original in zip(processed_imgs, original_imgs_rgb)
            )
        )
        if direct_rgb_inputs:
            det_results = rgb_predict(
                original_imgs_rgb,
                conf=kwargs.get("conf", 0.25),
                iou=kwargs.get("iou", 0.3),
                classes=kwargs.get("classes"),
            )
        else:
            from system.dinov3.tensorrt_video import predict_images
            det_results = predict_images(
                self,
                processed_imgs,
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
        classify_started = time.perf_counter()
        candidate_maps, selected_maps = self._classify_dino_crops(
            det_results,
            original_imgs_rgb,
            source_indices=valid_indices,
            defer_sequence=bool(kwargs.get("defer_dinov3_sequence", False)),
            processed_imgs=processed_imgs,
        )
        logger.info(
            "DINOv3 batch timing: images=%d detect=%.3fs classify=%.3fs detector_fp16=%s classifier_fp16=%s",
            len(processed_imgs),
            detect_elapsed,
            time.perf_counter() - classify_started,
            use_fp16,
            pz.head.use_fp16 if pz is not None else getattr(encoder, "use_fp16", False),
        )

        output: List[Dict[str, Any]] = []
        result_iter = iter(det_results)
        candidate_iter = iter(candidate_maps)
        selected_iter = iter(selected_maps)
        valid_set = set(valid_indices)
        for source_index in range(len(img_paths)):
            if source_index not in valid_set:
                output.append(
                    {
                        "物种名称": "",
                        "物种数量": "",
                        "detect_results": None,
                        "最低置信度": None,
                        "error": "图片无法读取或解码，请检查文件是否为空或损坏。",
                    }
                )
                continue
            result = next(result_iter)
            candidates = next(candidate_iter)
            selected = next(selected_iter)
            counts: Dict[str, int] = {}
            confidences: list[float] = []
            boxes = getattr(result, "boxes", None)
            if boxes is not None:
                for index, _box in enumerate(boxes):
                    if not hasattr(result, "candidates_data"):
                        result.candidates_data = {}
                    result.candidates_data[index] = candidates.get(index, [])
                    chosen = selected.get(index)
                    if chosen is None:
                        if not hasattr(result, "classification_filtered_boxes"):
                            result.classification_filtered_boxes = set()
                        result.classification_filtered_boxes.add(index)
                        continue
                    if not hasattr(result, "selected_candidates_data"):
                        result.selected_candidates_data = {}
                    result.selected_candidates_data[index] = chosen
                    name = str(chosen["name"])
                    counts[name] = counts.get(name, 0) + 1
                    confidences.append(float(chosen["conf"]))
            output.append(
                {
                    "物种名称": ",".join(counts.keys()) if counts else "空",
                    "物种数量": (
                        ",".join(str(counts[name]) for name in counts)
                        if counts
                        else "空"
                    ),
                    "detect_results": [result],
                    "最低置信度": (
                        f"{min(confidences):.3f}" if confidences else None
                    ),
                    "confidence_priority": kwargs.get(
                        "confidence_priority",
                        "classification",
                    ),
                }
            )
        return output
