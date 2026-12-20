"""Resolve the detector for a job without changing the classification model."""
from __future__ import annotations

from pathlib import Path
from typing import Literal, get_args

from system.dinov3 import tensorrt_video as trt

AccelerationMode = Literal["auto", "litert", "pytorch", "tensorrt_fp16"]


def mode_of(settings):
    mode = settings.get("model_acceleration", "auto")
    return mode if mode in get_args(AccelerationMode) else "auto"


def detector_for(mode, current, models, engine_path):
    """Prefer the matching Larch variant, or the same named model in the requested format."""
    if mode in ("auto", "tensorrt_fp16") and engine_path:
        return engine_path
    if mode == "auto":
        return current
    if mode == "tensorrt_fp16":
        return None
    extensions = (".tflite", ".litert") if mode == "litert" else (".pt",)
    if current and Path(current).suffix.lower() in extensions:
        return current
    choices = [m.path for m in models if Path(m.path).suffix.lower() in extensions]
    stem = Path(current).stem.casefold() if current else ""
    return next((p for p in choices if Path(p).stem.casefold() == stem), choices[0] if choices else None)


def resolve_request(request, list_models):
    """Apply the choice before dependency checks, batch sizing and cache signatures."""
    opts = request.options
    if not opts.enable_detection or not opts.model_path:
        return request
    mode = opts.model_acceleration
    current = opts.model_path
    engine = None
    models = []
    if mode in ("auto", "tensorrt_fp16") and trt.has_profile():
        models = list_models()
        engine = trt.compatible_detector(models, current)
    if mode == "auto" and not engine:
        return request
    if mode in ("litert", "pytorch") and not detector_for(mode, current, (), None):
        models = list_models()
    path = detector_for(mode, current, models, engine)
    if not path:
        messages = {
            "tensorrt_fp16": "TensorRT FP16 需要可用的 NVIDIA GPU、匹配的 Larch 权重和本机引擎。",
            "litert": "未找到 LiteRT 探测模型，请安装 .tflite 或 .litert 模型。",
            "pytorch": "未找到 PyTorch 探测模型，请安装 .pt 模型。",
        }
        raise ValueError(messages[mode])
    changes = {"model_path": path}
    if engine:
        changes.update(imgsz=640, use_fp16=True)
    elif mode == "litert":
        if opts.video_mode == "all":
            raise ValueError("LiteRT 探测暂不支持完整视频追踪，请使用快速识别或跳过视频。")
        if opts.classification_model_path and not opts.classification_model_path.lower().endswith(".neri.json"):
            raise ValueError("LiteRT 探测不支持单独的 YOLO 分类权重，请选择联合分类模型或取消分类。")
        changes.update(use_fp16=False)
    if all(getattr(opts, key) == value for key, value in changes.items()):
        return request
    return request.model_copy(update={"options": opts.model_copy(update=changes)})


def backend_summary(results):
    """Report successful inference, including any runtime fallback."""
    labels = {"litert": "LiteRT", "pytorch": "PyTorch", "tensorrt": "TensorRT FP16"}
    def summary(field):
        used = {(item.detection_data or {}).get(field) for item in results}
        return "、".join(label for key, label in labels.items() if key in used)
    detector = summary("detector_backend")
    classifier = summary("classifier_backend")
    return f"{detector}，分类特征 {classifier}" if detector and classifier else detector
