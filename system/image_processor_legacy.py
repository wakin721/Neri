# system/image_processor.py

from __future__ import annotations

import os
import logging
import concurrent.futures
import gc
import time
from typing import TYPE_CHECKING, Dict, Any, Optional, List, Union, Tuple
from collections import Counter, defaultdict
import json
import torch
import numpy as np
from system.config import XPU_ENABLED
from system.confidence import (
    candidate_matches_selected_species,
    combined_confidence_weights,
    normalize_selected_species,
)
from system.utils import resource_path
from system.dinov3.tensorrt_video import EngineError, backend_metadata, disable_engine, predict_images
from system.host_memory import is_host_memory_error
import cv2

if TYPE_CHECKING:
    from ultralytics import YOLO

logger = logging.getLogger(__name__)


def _runtime_logs_dir(*parts: str) -> str:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    path = os.path.join(root, "logs", *parts)
    os.makedirs(path, exist_ok=True)
    return path


class ImageProcessor:
    """处理图像、检测物种及视频追踪的核心类"""

    def __init__(self, model_path: Optional[str]):
        """初始化图像处理器"""
        self.model_path = model_path or None
        self.model = self._load_model(model_path) if model_path else None
        self.translation_dict = self._load_translation_file()
        self.cls_model = None

    def _load_model(self, model_path: str) -> Optional[YOLO]:
        """加载YOLO模型"""
        try:
            from ultralytics import YOLO

            logger.info(f"正在加载模型: {model_path}")
            return YOLO(model_path)
        except Exception as e:
            logger.error(f"加载模型失败: {e}")
            return None

    def load_model(self, model_path: str) -> None:
        """加载新的模型"""
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            self.model_path = model_path
            logger.info(f"模型已加载: {model_path}")

        except Exception as e:
            logger.error(f"加载模型失败: {e}")
            raise Exception(f"加载模型失败: {e}")

    def load_cls_model(self, model_path: str) -> None:
        """加载分类模型"""
        try:
            if not model_path:
                self.cls_model = None
                logger.info("分类模型已卸载")
                return
            from ultralytics import YOLO

            logger.info(f"正在加载分类模型: {model_path}")
            self.cls_model = YOLO(model_path)
        except Exception as e:
            logger.error(f"加载分类模型失败: {e}")
            self.cls_model = None

    @staticmethod
    def _sync_device(device_name: str) -> None:
        if not (
            logger.isEnabledFor(logging.DEBUG)
            or os.environ.get("NERI_CUDA_TIMING_SYNC") == "1"
        ):
            return
        try:
            if device_name == 'cuda' and torch.cuda.is_available():
                torch.cuda.synchronize()
            elif (
                XPU_ENABLED
                and device_name == 'xpu'
                and hasattr(torch, 'xpu')
                and torch.xpu.is_available()
            ):
                torch.xpu.synchronize()
        except Exception:
            pass

    def cleanup_runtime_cache(self, clear_cuda_cache: bool = False, *, force_gc: bool = True) -> None:
        try:
            now = time.monotonic()
            last_gc = getattr(self, '_last_runtime_gc', now)
            if force_gc or clear_cuda_cache or now - last_gc >= 30.0:
                gc.collect()
                last_gc = now
            self._last_runtime_gc = last_gc
            if clear_cuda_cache and torch.cuda.is_available():
                torch.cuda.empty_cache()
            xpu = getattr(torch, 'xpu', None) if XPU_ENABLED else None
            if (
                clear_cuda_cache
                and xpu is not None
                and xpu.is_available()
                and hasattr(xpu, 'empty_cache')
            ):
                xpu.empty_cache()
        except Exception as e:
            logger.warning(f"Runtime cache cleanup failed: {e}")

    def release_batch_images(self) -> None:
        """Drop predictor-owned full images after their metadata is persisted."""
        engine = getattr(self, "_neri_video_engine", None)
        for model in (self.model, self.cls_model, getattr(engine, "yolo", None)):
            predictor = getattr(model, "predictor", None)
            if predictor is not None:
                predictor.results = []
                predictor.batch = None
                predictor.dataset = None

    @staticmethod
    def _cuda_cache_pressure_high(min_free_ratio: float = 0.15) -> bool:
        if not torch.cuda.is_available():
            return False
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            if total_bytes <= 0:
                return False
            reserved_bytes = torch.cuda.memory_reserved()
            allocated_bytes = torch.cuda.memory_allocated()
            has_releasable_cache = reserved_bytes > allocated_bytes
            return (free_bytes / total_bytes) < min_free_ratio and has_releasable_cache
        except Exception:
            return False

    def _load_translation_file(self) -> Dict[str, str]:
        """加载翻译文件"""
        try:
            translate_file_path = resource_path("res/translate.json")
            if os.path.exists(translate_file_path):
                with open(translate_file_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            else:
                logger.warning("翻译文件 res/translate.json 未找到，将使用原始英文名称。")
                return {}
        except Exception as e:
            logger.error(f"加载或解析翻译文件失败: {e}")
            return {}

    def _determine_device(self, use_fp16: bool) -> tuple[str, bool]:
        """检查 CUDA 或 XPU 可用性，并返回设备名称及是否使用 FP16"""
        device = 'cpu'
        fp16_enabled = False

        try:
            # 1. 首先检查 NVIDIA CUDA
            if torch.cuda.is_available():
                device = 'cuda'
                fp16_enabled = use_fp16
            else:
                # XPU 暂时关闭，保留逻辑以便功能重新开放。
                if XPU_ENABLED and hasattr(torch, 'xpu') and torch.xpu.is_available():
                    device = 'xpu'
                    fp16_enabled = use_fp16
        except Exception as e:
            logger.error(f"设备检测失败: {e}")

        return device, fp16_enabled

    '''def _preprocess_image(self, img: Any) -> Any:
        """
        图像预处理：LAB色彩空间增强 (L通道 CLAHE)
        适用于 BGR 彩色图像和 灰度图像
        """
        if img is None or img.size == 0:
            return None

        try:
            # 确保图像是 uint8 类型且内存连续，防止 YOLO 报错 Unsupported image type
            if img.dtype != np.uint8:
                img = img.astype(np.uint8)

            # 1. 灰度图处理 (2维数组)
            if len(img.shape) == 2:
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                enhanced = clahe.apply(img)
                return np.ascontiguousarray(enhanced)

            # 2. 彩色图处理 (3维数组 BGR)
            elif len(img.shape) == 3:
                # BGR -> LAB
                lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)

                # 只对 L 通道 (亮度) 进行 CLAHE 增强
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                l_enhanced = clahe.apply(l)

                # 合并通道并转回 BGR
                merged = cv2.merge((l_enhanced, a, b))
                bgr_enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

                # 返回连续数组
                return np.ascontiguousarray(bgr_enhanced)

        except Exception as e:
            logger.warning(f"图像预处理失败，将使用原图: {e}")
            return np.ascontiguousarray(img) if img is not None else None

        return img'''

    def _preprocess_image(self, img: Any) -> Any:
        """
        图像预处理：已关闭色彩增强
        仅保留格式安全转换，确保内存连续和 uint8 类型
        """
        if img is None or img.size == 0:
            return None

        try:
            # 确保图像是 uint8 类型且内存连续，防止 YOLO 报错 Unsupported image type
            if img.dtype != np.uint8:
                img = img.astype(np.uint8)

            # 直接返回原图的连续数组形式，跳过所有 CLAHE 增强逻辑
            return np.ascontiguousarray(img)

        except Exception as e:
            logger.warning(f"图像格式转换失败，将使用原图: {e}")
            return np.ascontiguousarray(img) if img is not None else None

    def _apply_temperature_scaling(self, probs: torch.Tensor, temperature: float = 3.0) -> torch.Tensor:
        """
        标准温度缩放 (Temperature Scaling)：
        直接利用 Softmax 的性质平滑概率分布。

        Args:
            probs: 原始概率分布 (Tensor)
            temperature: 温度系数 (T > 1 平滑分布; T < 1 锐化分布; T = 1 原样)
                         建议设置在 2.0 - 5.0 之间以解决过度自信问题。
        """
        try:
            # 如果温度系数无效或为1，直接返回
            if temperature <= 0 or temperature == 1.0:
                return probs

            # 1. 反推 Logits (添加 epsilon 防止 log(0) 得到 -inf)
            eps = 1e-9
            # 注意：如果 probs 中有 0，log 后会变成负无穷，为了数值稳定性，限制最小值为 eps
            safe_probs = torch.clamp(probs, min=eps)
            logits = torch.log(safe_probs)

            # 2. 应用温度系数缩放
            # T 越大，logits 之间的差异越小
            scaled_logits = logits / temperature

            # 3. 重新计算 Softmax
            return torch.nn.functional.softmax(scaled_logits, dim=0)

        except Exception as e:
            logger.warning(f"温度缩放失败: {e}")
            return probs

    def _process_single_image_task(self, args):
        """辅助方法：处理单张图片的线程任务"""
        idx, path = args
        try:
            # 这里的 self._preprocess_image 需要确保能被访问
            reader = getattr(self, "_image_reader", cv2.imread)
            img = reader(path)
            if img is None:
                return None
            # 预处理 (LAB增强等)
            proc_img = self._preprocess_image(img)
            # DINO 照片只在裁剪后转换 RGB，其他调用者仍接收整图副本。
            orig_rgb = (
                None
                if getattr(self, "_defer_photo_rgb", False) is True
                else cv2.cvtColor(proc_img, cv2.COLOR_BGR2RGB)
            )
            return (idx, proc_img, orig_rgb)
        except Exception as e:
            if is_host_memory_error(e):
                raise
            logger.warning(f"处理图片 {path} 失败: {e}")
            return None

    def preload_batch_data(self, img_paths: List[str]) -> Optional[Tuple]:
        """
        预加载一批图片数据，返回 (valid_indices, processed_imgs, original_imgs_rgb)
        """
        try:
            processed_imgs = []
            valid_indices = []
            original_imgs_rgb = []

            guard = getattr(self, '_photo_memory_guard', None)
            if guard is not None:
                guard.ensure_decode(img_paths)
            max_workers = guard.decode_workers(img_paths) if guard is not None else min(len(img_paths), 8)

            def decode(task):
                if guard is not None:
                    guard.ensure_decode([task[1]])
                return self._process_single_image_task(task)

            # 使用线程池并行读取和预处理
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(decode, (idx, path))
                    for idx, path in enumerate(img_paths)
                ]

                for future in futures:
                    result = future.result()
                    if result is not None:
                        idx, proc_img, orig_rgb = result
                        valid_indices.append(idx)
                        processed_imgs.append(proc_img)
                        original_imgs_rgb.append(orig_rgb)

            if not processed_imgs:
                return None

            return (valid_indices, processed_imgs, original_imgs_rgb)
        except Exception as e:
            if is_host_memory_error(e):
                raise
            logger.error(f"预加载数据失败: {e}")
            return None

    def preload_frame_data(self, frames: List[Any]) -> Tuple:
        """Prepare already decoded video frames without a JPEG round trip."""
        processed = [self._preprocess_image(frame) for frame in frames]
        if any(frame is None for frame in processed):
            raise ValueError("视频帧预处理失败")
        original_rgb = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in processed]
        return (list(range(len(processed))), processed, original_rgb)

    def _crop_single_box(self, args):
        """辅助方法：处理单个检测框的裁剪与Padding任务"""
        r_idx, b_idx, box, orig_img_rgb = args
        try:
            h, w, _ = orig_img_rgb.shape
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            # 扩展逻辑
            expand_ratio = 0.1
            box_width = x2 - x1
            box_height = y2 - y1
            pad_w = int(box_width * expand_ratio)
            pad_h = int(box_height * expand_ratio)

            x1 = max(0, x1 - pad_w)
            y1 = max(0, y1 - pad_h)
            x2 = min(w, x2 + pad_w)
            y2 = min(h, y2 + pad_h)

            if x2 > x1 and y2 > y1:
                crop = orig_img_rgb[y1:y2, x1:x2]

                # Padding Square
                ch, cw = crop.shape[:2]
                if ch != cw:
                    max_dim = max(ch, cw)
                    top = (max_dim - ch) // 2
                    bottom = max_dim - ch - top
                    left = (max_dim - cw) // 2
                    right = max_dim - cw - left
                    crop = cv2.copyMakeBorder(
                        crop, top, bottom, left, right,
                        cv2.BORDER_CONSTANT, value=[114, 114, 114]
                    )
                return (r_idx, b_idx, crop)
        except Exception as e:
            if is_host_memory_error(e):
                raise
            pass
        return None

    def _classify_batch_species(
        self,
        img_paths: List[str],
        *,
        use_fp16: bool,
        conf: float,
        preloaded_data: Optional[Tuple],
        classes: Optional[List[int]],
    ) -> List[Dict[str, Any]]:
        """在未选择探测模型时，对整张图片直接运行分类模型。"""
        empty_result = {
            '物种名称': "",
            '物种数量': "",
            'detect_results': None,
            '最低置信度': None,
            '分类候选项': [],
        }
        batch_results_info = [dict(empty_result) for _ in img_paths]
        if not self.cls_model:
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
                translated_name = self.translation_dict.get(raw_name, raw_name)
                candidates.append(
                    {
                        "name": translated_name,
                        "conf": score,
                        "raw_cls_conf": score,
                        "class_id": class_id,
                    }
                )

            top_candidate = candidates[0]
            accepted = float(top_candidate["conf"]) >= conf
            batch_results_info[source_index] = {
                '物种名称': top_candidate["name"] if accepted else "空",
                '物种数量': "1" if accepted else "空",
                'detect_results': None,
                '最低置信度': (
                    f"{float(top_candidate['conf']):.3f}" if accepted else None
                ),
                '分类候选项': candidates,
            }

        logger.info(
            "Full-image classification: requested=%d valid=%d elapsed=%.3fs",
            len(img_paths),
            len(processed_imgs),
            time.perf_counter() - classify_start,
        )
        return batch_results_info

    def detect_batch_species(self, img_paths: List[str], use_fp16: bool = False, iou: float = 0.3,
                             conf: float = 0.25, augment: bool = True,
                             agnostic_nms: bool = True, timeout: float = 60.0,
                             preloaded_data: Optional[Tuple] = None,
                             classes: Optional[List[int]] = None,
                             imgsz: int = 1920,
                             confidence_priority: str = "classification",
                             selected_species_names: Optional[List[str]] = None,
                             cleanup_cache: bool = False) -> List[Dict[str, Any]]:
        """
        批量检测图像中的物种
        :param preloaded_data: (可选) 由 preload_batch_data 返回的预处理数据 (valid_indices, processed_imgs, original_imgs_rgb)
        """
        device_name, use_fp16 = self._determine_device(use_fp16)
        w_det, w_cls = combined_confidence_weights(confidence_priority)
        batch_results_info = []
        if not self.model:
            if self.cls_model:
                classification_results = self._classify_batch_species(
                    img_paths,
                    use_fp16=use_fp16,
                    conf=conf,
                    preloaded_data=preloaded_data,
                    classes=classes,
                )
                should_clear_cuda_cache = (
                    cleanup_cache or self._cuda_cache_pressure_high()
                )
                self.cleanup_runtime_cache(
                    clear_cuda_cache=should_clear_cuda_cache, force_gc=False,
                )
                return classification_results
            for _ in img_paths:
                batch_results_info.append({
                    '物种名称': "", '物种数量': "",
                    'detect_results': None, '最低置信度': None
                })
            return batch_results_info

        def run_batch_process():
            nonlocal batch_results_info
            batch_total_start = time.perf_counter()
            preprocess_elapsed = 0.0
            detect_elapsed = 0.0
            crop_elapsed = 0.0
            classify_elapsed = 0.0
            merge_elapsed = 0.0
            crop_count = 0
            try:
                # 1. 优先使用预加载的数据，否则现场处理
                preprocess_start = time.perf_counter()
                if preloaded_data:
                    valid_indices, processed_imgs, original_imgs_rgb = preloaded_data
                else:
                    # 如果没有预加载数据，则执行原有的加载逻辑 (调用新提取的 _process_single_image_task)
                    processed_imgs = []
                    valid_indices = []
                    original_imgs_rgb = []
                    max_workers = min(len(img_paths), 8)

                    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                        futures = [
                            executor.submit(self._process_single_image_task, (idx, path))
                            for idx, path in enumerate(img_paths)
                        ]
                        for future in futures:
                            result = future.result()
                            if result is not None:
                                idx, proc_img, orig_rgb = result
                                valid_indices.append(idx)
                                processed_imgs.append(proc_img)
                                original_imgs_rgb.append(orig_rgb)

                preprocess_elapsed = time.perf_counter() - preprocess_start
                logger.info(
                    "Batch preprocess: requested=%d valid=%d preloaded=%s elapsed=%.3fs",
                    len(img_paths),
                    len(processed_imgs),
                    bool(preloaded_data),
                    preprocess_elapsed,
                )

                if not processed_imgs:
                    return

                temp_run_project = _runtime_logs_dir("yolo")

                print("\n" + "=" * 50)
                print("🚀 [ImageProcessor] 开始执行模型推理，参数如下：")
                print(f"  • 图像批次数量 : {len(processed_imgs) if isinstance(processed_imgs, list) else 1}")
                print(f"  • 输入尺寸 (imgsz) : {imgsz}")
                print(f"  • 推理设备 (device): {device_name}")
                print(f"  • 半精度 (half)    : {use_fp16}")
                print(f"  • 置信度 (conf)    : {conf}")
                print(f"  • IOU 阈值 (iou)   : {iou}")
                print(f"  • TTA增强 (augment): {augment}")
                print(f"  • 跨类NMS (agnostic_nms): {agnostic_nms}")
                print(f"  • 限制类别 (classes) : {classes}")
                print("=" * 50 + "\n")

                # 2. 批量运行检测模型
                self._sync_device(device_name)
                detect_start = time.perf_counter()
                det_results = predict_images(
                    self,
                    processed_imgs,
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
                    save=False
                )
                self._sync_device(device_name)
                detect_elapsed = time.perf_counter() - detect_start
                # 3. 准备分类裁剪 (Collection Phase)
                all_crops = []
                crop_map_info = []  # 映射: list index -> (result_index_in_batch, box_index)
                batch_candidates_maps = [{} for _ in det_results]
                batch_selected_candidate_maps = [{} for _ in det_results]

                if self.cls_model:
                    crop_tasks = []
                    # 收集所有需要裁剪的任务
                    for r_idx, r in enumerate(det_results):
                        if r.boxes is None: continue
                        orig_img_rgb = original_imgs_rgb[r_idx]
                        
                        for b_idx, box in enumerate(r.boxes):
                            crop_tasks.append((r_idx, b_idx, box, orig_img_rgb))

                    # 并行执行裁剪和Padding
                    if crop_tasks:
                        crop_start = time.perf_counter()
                        # 这里的 workers 数量不需要太多，主要是为了解耦内存操作
                        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                            results = executor.map(self._crop_single_box, crop_tasks)
                            
                            for res in results:
                                if res is not None:
                                    r_idx, b_idx, crop = res
                                    all_crops.append(crop)
                                    crop_map_info.append((r_idx, b_idx))
                        crop_elapsed = time.perf_counter() - crop_start
                        crop_count = len(all_crops)

                    # 4. 批量运行分类模型 (Batch Inference)
                    if all_crops:
                        self._sync_device(device_name)
                        classify_start = time.perf_counter()
                        cls_results_list = self.cls_model(
                            all_crops,
                            half=use_fp16,
                            device=device_name,
                            save=False,
                            project=temp_run_project,
                            name="cls_log",
                            exist_ok=True
                        )

                        # 5. 映射回原结果 (Map Back)
                        normalized_selected = normalize_selected_species(selected_species_names)
                        det_conf_cache: dict[int, list[float]] = {}
                        for i, cls_res in enumerate(cls_results_list):
                            r_idx, b_idx = crop_map_info[i]

                            # 获取原始检测置信度（每张检测结果只做一次 GPU->CPU 传输）
                            confs = det_conf_cache.get(r_idx)
                            if confs is None:
                                raw_conf = getattr(det_results[r_idx].boxes, "conf", None)
                                if raw_conf is not None and hasattr(raw_conf, "detach"):
                                    confs = raw_conf.detach().float().cpu().tolist()
                                    det_conf_cache[r_idx] = confs
                                else:
                                    confs = None
                            if confs is not None and b_idx < len(confs):
                                det_conf = float(confs[b_idx])
                            else:
                                det_conf = float(det_results[r_idx].boxes[b_idx].conf.item())

                            # 温度缩放 & TopK（一次性拷贝到 CPU，避免循环内 .item() 同步）
                            original_probs = cls_res.probs.data
                            smoothed_probs = self._apply_temperature_scaling(original_probs, temperature=3.0)
                            if hasattr(smoothed_probs, "detach"):
                                probs_cpu = smoothed_probs.detach().float().cpu().tolist()
                            else:
                                probs_cpu = [float(v) for v in smoothed_probs]
                            ranked_indices = sorted(
                                range(len(probs_cpu)),
                                key=probs_cpu.__getitem__,
                                reverse=True,
                            )

                            candidates = []
                            for c_idx in ranked_indices:
                                raw_name = cls_res.names[c_idx]
                                trans_name = self.translation_dict.get(raw_name, raw_name)
                                if not candidate_matches_selected_species(
                                    str(raw_name),
                                    str(trans_name),
                                    selected_species_names,
                                    normalized_selected=normalized_selected,
                                ):
                                    continue
                                cls_conf_val = float(probs_cpu[c_idx])

                                # 加权置信度
                                weighted_conf = (det_conf * w_det) + (cls_conf_val * w_cls)

                                candidates.append({
                                    "name": trans_name,
                                    "conf": weighted_conf,
                                    "raw_cls_conf": cls_conf_val,
                                    "raw_det_conf": det_conf
                                })
                                if len(candidates) >= 3:
                                    break

                            candidates.sort(key=lambda x: x["conf"], reverse=True)
                            batch_candidates_maps[r_idx][b_idx] = candidates
                            selected_candidate = next(
                                (
                                    candidate
                                    for candidate in candidates
                                    if float(candidate["conf"]) >= conf
                                ),
                                None,
                            )
                            batch_selected_candidate_maps[r_idx][b_idx] = selected_candidate
                        self._sync_device(device_name)
                        classify_elapsed = time.perf_counter() - classify_start

                # 6. 结果整合与统计
                # 此时 det_results 的长度等于 processed_imgs 的长度
                # 我们需要将其映射回原始 img_paths 的长度（处理读取失败的情况）

                det_iter = iter(det_results)
                cand_map_iter = iter(batch_candidates_maps)
                selected_cand_map_iter = iter(batch_selected_candidate_maps)

                merge_start = time.perf_counter()
                for idx in range(len(img_paths)):
                    if idx not in valid_indices:
                        # 读取失败的图片返回空
                        batch_results_info.append({
                            '物种名称': "", '物种数量': "",
                            'detect_results': None, '最低置信度': None
                        })
                        continue

                    r = next(det_iter)
                    try:
                        if hasattr(r, "cpu"):
                            r = r.cpu()
                    except Exception as e:
                        logger.debug(f"Failed to move detection result to CPU: {e}")
                    candidates_map = next(cand_map_iter)
                    selected_candidates_map = next(selected_cand_map_iter)

                    min_conf = None
                    detected_species_counts = {}
                    final_confidences = []

                    if r.boxes:
                        raw_confs = getattr(r.boxes, "conf", None)
                        boxes_conf = (
                            raw_confs.detach().float().cpu().tolist()
                            if raw_confs is not None and hasattr(raw_confs, "detach")
                            else None
                        )
                        raw_cls = getattr(r.boxes, "cls", None)
                        boxes_cls = (
                            raw_cls.detach().cpu().tolist()
                            if raw_cls is not None and hasattr(raw_cls, "detach")
                            else None
                        )
                        for i, box in enumerate(r.boxes):
                            final_name = ""
                            if boxes_conf is not None and i < len(boxes_conf):
                                final_confidence = float(boxes_conf[i])
                            else:
                                final_confidence = float(box.conf.item())
                            if self.cls_model is not None:
                                selected_candidate = selected_candidates_map.get(i)
                                if not hasattr(r, 'candidates_data'):
                                    r.candidates_data = {}
                                r.candidates_data[i] = candidates_map.get(i, [])
                                if selected_candidate is None:
                                    if not hasattr(r, 'classification_filtered_boxes'):
                                        r.classification_filtered_boxes = set()
                                    r.classification_filtered_boxes.add(i)
                                    continue
                                if not hasattr(r, 'selected_candidates_data'):
                                    r.selected_candidates_data = {}
                                r.selected_candidates_data[i] = selected_candidate
                                final_name = selected_candidate['name']
                                final_confidence = float(selected_candidate['conf'])
                            else:
                                if boxes_cls is not None and i < len(boxes_cls):
                                    cls_id = int(boxes_cls[i])
                                else:
                                    cls_id = int(box.cls.item())
                                raw_name = r.names[cls_id]
                                final_name = self.translation_dict.get(raw_name, raw_name)

                            detected_species_counts[final_name] = detected_species_counts.get(final_name, 0) + 1
                            final_confidences.append(final_confidence)

                            # 注入数据用于JSON保存
                            if not hasattr(r, 'candidates_data'):
                                r.candidates_data = {}
                            if i in candidates_map and i not in r.candidates_data:
                                r.candidates_data[i] = candidates_map[i]

                    if final_confidences:
                        min_conf = "%.3f" % min(final_confidences)

                    species_str = ",".join(list(detected_species_counts.keys()))
                    counts_str = ",".join(list(map(str, detected_species_counts.values())))

                    batch_results_info.append({
                        '物种名称': species_str if species_str else "空",
                        '物种数量': counts_str if counts_str else "空",
                        'detect_results': [r],  # 保持列表格式以便兼容 save_detection_info_json
                        '最低置信度': min_conf,
                        'confidence_priority': confidence_priority,
                        'confidence_weights': {
                            'detection': w_det,
                            'classification': w_cls,
                        },
                    })

                merge_elapsed = time.perf_counter() - merge_start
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
                    merge_elapsed,
                    time.perf_counter() - batch_total_start,
                )

                return True

            except Exception as e:
                logger.error(f"批量检测失败: {e}")
                # Let the backend reduce automatic batches on GPU OOM and
                # report real inference failures instead of saving empty results.
                raise

            finally:
                pass

        run_batch_process()

        should_clear_cuda_cache = cleanup_cache or self._cuda_cache_pressure_high()
        self.cleanup_runtime_cache(clear_cuda_cache=should_clear_cuda_cache, force_gc=False)

        return batch_results_info

    @staticmethod
    def _video_processed_frame_count(source_path: str, stride: int) -> int:
        """读取视频元数据，估算应用跳帧后的待处理帧数。"""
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
        self, video_source, *, use_fp16, iou, conf, augment, agnostic_nms, vid_stride,
        imgsz, classes=None, require_ultralytics_tracker=False, batch_size=1, video_engine=None,
    ):
        """Open a fresh tracking session. Callers decide how to classify and persist the results."""
        from ultralytics import __version__ as yolo_version
        from ultralytics.cfg import DEFAULT_CFG_DICT
        from ultralytics.trackers.track import TRACKER_MAP
        from system.model_sync.layout import resolve_tracker_config

        supported = "ultralytics-tracker" in TRACKER_MAP
        tracker_config = resolve_tracker_config(supports_ultralytics_tracker=supported)
        if require_ultralytics_tracker:
            if not supported:
                raise RuntimeError("TGEF 全部识别需要 Ultralytics 8.4.244，请在环境维护中更新 YOLO 依赖。")
            from ultralytics.utils import YAML
            if not os.path.isfile(tracker_config) or YAML.load(tracker_config).get("tracker_type") != "ultralytics-tracker":
                raise RuntimeError("TGEF 全部识别需要启用 res/trackers/ultralytics-tracker.yaml。")

        device_name, use_fp16 = self._determine_device(use_fp16)
        precision = (
            {"quantize": 16 if use_fp16 else None}
            if "quantize" in DEFAULT_CFG_DICT else {"half": use_fp16}
        )
        logger.info(
            "开始直接追踪视频: source=%s stride=%d batch=%d device=%s ultralytics=%s tracker=%s",
            video_source, vid_stride, batch_size, device_name, yolo_version, tracker_config,
        )
        tracker_model = self.model if video_engine is None else video_engine
        results = tracker_model.track(
            source=video_source, tracker=tracker_config, augment=augment, agnostic_nms=agnostic_nms,
            imgsz=imgsz, **precision, device=device_name, iou=iou, conf=conf, classes=classes,
            # Keep identities within one clip only, even when the detector is reused.
            persist=False, save=False, project=_runtime_logs_dir("yolo"), name="track_log",
            exist_ok=True, stream=True, vid_stride=vid_stride, batch=batch_size,
        )
        return results, tracker_config, yolo_version

    def detect_video_species(self, video_source: str, output_dir: str,
                             use_fp16: bool = False, iou: float = 0.3,
                             conf: float = 0.25, augment: bool = True,
                             agnostic_nms: bool = True,
                             status_callback: Optional[Any] = None,
                             vid_stride: int = 1,
                             temp_video_dir: Optional[str] = None,
                             classes: Optional[List[int]] = None,
                             imgsz: int = 1920,
                             extra_db_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        对视频进行物种检测和追踪。
        直接从原视频按 vid_stride 解码并追踪，避免重复转码阻塞 GPU。
        """
        if not self.model: return {'error': 'Model not loaded'}
        vid_stride = max(1, int(vid_stride))

        # 准备路径
        output_dir = os.path.normpath(output_dir)
        video_name = os.path.splitext(os.path.basename(video_source))[0]
        if "http" in video_source: video_name = "stream_result"

        try:
            # 只读取容器元数据用于进度估算，不再先解码并重新编码整段视频。
            processed_frame_count = self._video_processed_frame_count(
                video_source,
                vid_stride,
            )

            results, tracker_config, yolo_version = self.video_track_stream(
                video_source, use_fp16=use_fp16, iou=iou, conf=conf, augment=augment,
                agnostic_nms=agnostic_nms, vid_stride=vid_stride, classes=classes, imgsz=imgsz,
                video_engine=getattr(self, "_neri_video_engine", None),
            )

            tracks_data = defaultdict(list)
            current_track_frame = 0

            # === 第三步：处理结果并同步进度条 ===
            for r in results:
                current_track_frame += 1

                # 计算对应的原始视频帧索引 (用于数据记录)
                original_real_frame_idx = (current_track_frame - 1) * vid_stride

                # --- [修改核心] 状态回调更新 (用于 UI 进度条) ---
                if status_callback:
                    try:
                        # 1. 统计当前帧内的物种数量（用于实时显示）
                        frame_counts = Counter()
                        if r.boxes and r.boxes.cls is not None:
                            for cls_id in r.boxes.cls.int().tolist():
                                name = r.names[cls_id]
                                trans_name = self.translation_dict.get(name, name)
                                frame_counts[trans_name] += 1

                        # 2. 计算推理速度（用于显示 FPS 或延迟）
                        speed_ms = 0.0
                        if hasattr(r, 'speed') and isinstance(r.speed, dict):
                            speed_ms = sum(r.speed.values())

                        # 3. 获取当前帧的尺寸
                        h, w = r.orig_shape if hasattr(r, 'orig_shape') else (0, 0)

                        # 4. [关键] 调用回调函数
                        # current_track_frame: 当前处理到的帧数（分子）
                        # 某些流媒体无法提前获得总帧数，此时至少保证分母不小于分子。
                        progress_total = max(processed_frame_count, current_track_frame)
                        status_callback(current_track_frame, progress_total, w, h, frame_counts, speed_ms)

                    except Exception as e:
                        if "强制停止" in str(e): raise e
                        logger.error(f"视频状态回调出错: {e}")

                if r.boxes is None or r.boxes.id is None: continue

                ids = r.boxes.id.int().cpu().tolist()
                classes = r.boxes.cls.int().cpu().tolist()
                confs = r.boxes.conf.cpu().tolist()
                boxes = r.boxes.xyxy.cpu().tolist()

                for track_id, cls_id, conf_val, box_val in zip(ids, classes, confs, boxes):
                    english_name = r.names[cls_id]
                    translated_name = self.translation_dict.get(english_name, english_name)

                    entry = {
                        "frame_index": original_real_frame_idx,  # 记录原始视频的时间点
                        "species": translated_name,
                        "original_species": english_name,
                        "confidence": float(conf_val),
                        "bbox": [float(x) for x in box_val]
                    }
                    tracks_data[track_id].append(entry)

            # === 第四步：保存 JSON 结果 ===
            target_json_dir = output_dir  # 默认输出到选择的目录
            if temp_video_dir: target_json_dir = temp_video_dir  # 如果指定了临时目录

            os.makedirs(target_json_dir, exist_ok=True)
            json_output_path = os.path.join(target_json_dir, f"{video_name}.json")

            final_json_data = {
                **backend_metadata(self),
                "video_source": video_source,
                "total_frames_processed": current_track_frame,
                "vid_stride": vid_stride,
                "tracker_config": tracker_config,
                "ultralytics_version": yolo_version,
                "tracks": dict(tracks_data)
            }

            logger.info(f"视频处理完成，JSON已保存至: {json_output_path}")

            # 视频处理完成后，同步将结果更新到 SQLite 数据库中
            full_video_filename = os.path.basename(video_source)
            try:
                from system.detection_db import get_db_path, init_db, upsert_detection
                db_path = get_db_path(target_json_dir)
                if not os.path.exists(db_path):
                    init_db(db_path)
                upsert_detection(db_path, video_name, full_video_filename, final_json_data)
            except Exception as db_err:
                logger.warning(f"同步视频检测结果到软件缓存 SQLite 失败（不影响正常流程）: {db_err}")

            # 同时写入图像文件夹目录的 SQLite（如果启用）
            if extra_db_dir:
                try:
                    from system.detection_db import get_db_path, init_db, upsert_detection
                    extra_db_path = get_db_path(extra_db_dir)
                    if not os.path.exists(extra_db_path):
                        init_db(extra_db_path)
                    upsert_detection(extra_db_path, video_name, full_video_filename, final_json_data)
                except Exception as db_err:
                    logger.warning(f"同步视频检测结果到图像文件夹 SQLite 失败: {db_err}")

            return {"json_path": json_output_path, "frame_count": current_track_frame, "status": "success"}

        except EngineError:
            if getattr(self, "_neri_video_engine", None) is None:
                raise
            disable_engine(self)
            logger.warning("TensorRT 视频追踪失败，改用 PyTorch 从首帧重试", exc_info=True)
            return self.detect_video_species(
                video_source, output_dir, use_fp16=use_fp16, iou=iou, conf=conf, augment=augment,
                agnostic_nms=agnostic_nms, status_callback=status_callback, vid_stride=vid_stride,
                temp_video_dir=temp_video_dir, classes=classes, imgsz=imgsz, extra_db_dir=extra_db_dir,
            )
        except Exception as e:
            logger.error(f"视频追踪失败: {e}")
            return {"error": str(e), "status": "failed"}

    def _get_first_detected_species(self, results: Any) -> str:
        """从检测结果中获取第一个物种的名称"""
        try:
            for r in results:
                if r.boxes and len(r.boxes.cls) > 0:
                    return r.names[int(r.boxes.cls[0].item())]
        except Exception as e:
            logger.error(f"获取物种名称失败: {e}")
        return "unknown"

    def save_detection_temp(self, results: Any, image_name: str, temp_photo_dir: str) -> str:
        """保存探测结果图片到指定的临时目录"""
        if not results or not temp_photo_dir:
            return ""

        try:
            os.makedirs(temp_photo_dir, exist_ok=True)
            result_file = os.path.join(temp_photo_dir, image_name)
            for h in results:
                from PIL import Image
                result_img = h.plot()
                result_img = Image.fromarray(result_img[..., ::-1])
                result_img.save(result_file, "JPEG", quality=95)
                return result_file
        except Exception as e:
            logger.error(f"保存临时检测结果图片失败: {e}")
            return ""

    def save_detection_info_json(self, results, image_name: str,
                                 species_info: dict, temp_photo_dir: str,
                                 extra_db_dir: str = None) -> str:
        """保存探测结果信息到指定的临时目录，并同步写入 SQLite (已清除独立 JSON 保存)"""
        if not results or not temp_photo_dir:
            return ""

        try:
            os.makedirs(temp_photo_dir, exist_ok=True)
            data_to_save = {
                "物种名称": species_info.get('物种名称', ''),
                "物种数量": species_info.get('物种数量', ''),
                "最低置信度": species_info.get('最低置信度', ''),
                "检测时间": species_info.get('检测时间', '')
            }
            boxes_info = []
            all_confidences = []
            all_classes = []
            names_map = {}

            if results:
                for r in results:
                    original_names_map = r.names
                    translated_names_map = {
                        class_id: self.translation_dict.get(english_name, english_name)
                        for class_id, english_name in original_names_map.items()
                    }
                    names_map = translated_names_map
                    if r.boxes is not None:
                        for i, box in enumerate(r.boxes):
                            cls_id = int(box.cls.item())
                            species_name = r.names[cls_id]
                            translated_name = self.translation_dict.get(species_name, species_name)
                            confidence = float(box.conf.item())
                            bbox = [float(x) for x in box.xyxy.tolist()[0]]
                            box_info = {"物种": translated_name, "置信度": confidence, "边界框": bbox}
                            if hasattr(r, 'candidates_data') and i in r.candidates_data:
                                box_info["候选项"] = r.candidates_data[i]
                                if r.candidates_data[i]:
                                    box_info["物种"] = r.candidates_data[i][0]['name']
                                    box_info["置信度"] = r.candidates_data[i][0]['conf']
                            boxes_info.append(box_info)
                        all_confidences = r.boxes.conf.tolist()
                        all_classes = r.boxes.cls.tolist()

            data_to_save["检测框"] = boxes_info
            data_to_save["all_confidences"] = all_confidences
            data_to_save["all_classes"] = all_classes
            data_to_save["names_map"] = names_map

            base_name, _ = os.path.splitext(image_name)

            # ── 写入软件缓存位置的 SQLite ──
            try:
                from system.detection_db import get_db_path, init_db, upsert_detection
                db_path = get_db_path(temp_photo_dir)
                if not os.path.exists(db_path):
                    init_db(db_path)
                upsert_detection(db_path, base_name, image_name, data_to_save)
            except Exception as db_err:
                logger.warning(f"写入软件缓存 SQLite 失败: {db_err}")

            # ── 同时写入图像文件夹目录的 SQLite（如果启用）──
            if extra_db_dir:
                try:
                    from system.detection_db import get_db_path, init_db, upsert_detection
                    extra_db_path = get_db_path(extra_db_dir)
                    if not os.path.exists(extra_db_path):
                        init_db(extra_db_path)
                    upsert_detection(extra_db_path, base_name, image_name, data_to_save)
                except Exception as db_err:
                    logger.warning(f"写入图像文件夹 SQLite 失败: {db_err}")

            return ""
        except Exception as e:
            logger.error(f"保存检测结果至数据库失败: {e}")
            return ""
