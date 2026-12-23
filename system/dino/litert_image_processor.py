"""LiteRT backend entry point for torch-free image and fast-video detection."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, List

from .image_backends import (
    LiteRtBackend,
    _Box,
    _Boxes,
    _ModelHandle,
    _Result,
)
from .image_processor import ImageProcessor
from .image_processing import preload_image_batch
from .litert_detector import LiteRtDetector, read_model_classes

__all__ = [
    "LiteRtImageProcessor",
    "LiteRtDetector",
    "_Box",
    "_Boxes",
    "_ModelHandle",
    "_Result",
    "read_model_classes",
]


class LiteRtImageProcessor(ImageProcessor):
    """Compatibility entry point backed by ``LiteRtBackend``."""

    _static_image_color = "rgb"

    def __init__(
        self,
        model_path: str,
        *,
        interpreter_factory=None,
    ):
        backend = LiteRtBackend(
            model_path,
            interpreter_factory=interpreter_factory,
        )
        super().__init__(model_path, _backend=backend)
        self.detector = backend.detector
        self.names = dict(backend.names)

    def preload_batch_data(self, img_paths: List[str], *, check_cancelled=None):
        return preload_image_batch(
            self,
            img_paths,
            check_cancelled=check_cancelled,
            executor_factory=ThreadPoolExecutor,
            max_workers=4,
            thread_name_prefix="neri-litert-decode",
        )

    def detect_batch_species(self, img_paths: List[str], **kwargs):
        if getattr(self, "model", None) is None:
            detector = getattr(self, "detector", None)
            if detector is not None:
                names = getattr(self, "names", None) or getattr(detector, "names", {})
                self.model = _ModelHandle(
                    dict(names),
                    str(getattr(self, "model_path", "")),
                    detector,
                )
                self._backend_kind = "litert"
        return super().detect_batch_species(img_paths, **kwargs)

    def detect_video_species(self, *_args, **_kwargs):
        raise ValueError(
            "LiteRT 探测暂不支持完整视频追踪，请使用快速识别或跳过视频。"
        )

    def load_cls_model(self, _model_path: str) -> None:
        raise ValueError(
            "LiteRT 探测暂不支持搭配分类模型；请取消分类模型或安装 PyTorch。"
        )

    def load_dino_classifier(self, _classifier) -> None:
        self.load_cls_model("")

    @staticmethod
    def _determine_device(_use_fp16):
        return "cpu", False

    @staticmethod
    def _sync_device(_device):
        return None

    def release_batch_images(self):
        return None

    def cleanup_runtime_cache(self, *_args, **_kwargs) -> None:
        return None
