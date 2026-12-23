"""Offline DINOv3 ViT-B/16 extraction using the official local source."""
from __future__ import annotations

from contextlib import nullcontext
from functools import lru_cache
import hashlib
import importlib
from itertools import islice
import os
from pathlib import Path
import sys
import threading
import zipfile

import numpy as np

from .vectors import cls_norms

FEATURE_DIM = 768
PREPROCESSING = "letterbox224_imagenet"
_INFERENCE_LOCK = threading.RLock()
_PIL_IMAGE_LOCK = threading.Lock()


_DIGEST_LOCKS = tuple(threading.Lock() for _ in range(16))


def _handle_version(stream):
    stat = os.fstat(stream.fileno())
    stamp = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    if not str(stream.name).lower().endswith(".npz"):
        return stamp

    # Two in-place saves can share the same handle timestamps and size.
    # NumPy rewrites the ZIP directory with the members' checksums. Use it
    # only to invalidate caches. A miss still verifies the full SHA-256.
    position = stream.tell()
    try:
        with zipfile.ZipFile(stream) as archive:
            members = tuple(
                (item.filename, item.file_size, item.compress_size, item.CRC)
                for item in archive.infolist()
            )
        return (*stamp, members)
    except zipfile.BadZipFile:
        # The digest API also accepts arbitrary files. An unreadable
        # directory must never share a cache key with a verified archive.
        return stamp
    finally:
        stream.seek(position)


def asset_version(path):
    # On Windows path stat can expose creation time in place of change time.
    # Always use handle metadata, including for higher-level model caches.
    with open(path, "rb") as stream:
        return _handle_version(stream)


@lru_cache(maxsize=64)
def _sha256_cached(resolved_path: str, version: tuple) -> str:
    with open(resolved_path, "rb") as stream:
        if _handle_version(stream) != version:
            raise OSError(f"Model asset changed before verification: {resolved_path}")
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if _handle_version(stream) != version or asset_version(resolved_path) != version:
            raise OSError(f"Model asset changed during verification: {resolved_path}")
        return digest


def sha256(path):
    resolved = os.path.normcase(str(Path(path).resolve()))
    # lru_cache alone allows simultaneous misses to hash the same large file.
    with _DIGEST_LOCKS[hash(resolved) % len(_DIGEST_LOCKS)]:
        return _sha256_cached(resolved, asset_version(resolved))


sha256.cache_clear = _sha256_cached.cache_clear
sha256.cache_info = _sha256_cached.cache_info


def _official_model(source):
    source = Path(source).resolve()
    if not (source / "dinov3/hub/backbones.py").is_file():
        raise ValueError("DINOv3 encoder_code must contain the official dinov3 package")
    existing = sys.modules.get("dinov3")
    if existing is not None:
        actual = Path(existing.__file__).resolve()
        # A running process must not silently mix two versions of encoder code.
        if actual != source / "dinov3/__init__.py":
            def inventory(package):
                return {p.relative_to(package).as_posix(): sha256(p)
                        for p in package.rglob("*.py")}
            if inventory(actual.parent) != inventory(source / "dinov3"):
                raise RuntimeError("Different DINOv3 source is already loaded; restart Neri")
    sys.path.insert(0, str(source))
    try:
        factory = importlib.import_module("dinov3.hub.backbones").dinov3_vitb16
        return factory(pretrained=False)
    finally:
        sys.path.remove(str(source))


class DinoV3Encoder:
    """Extract x_norm_clstoken with frozen weights and unit float32 output."""

    def __init__(self, weights, source, encoder_sha256, *, device=None,
                 batch_size=32, model_factory=None, cuda_bfloat16=False, **_kwargs):
        self.weights = Path(weights).resolve()
        if sha256(self.weights) != encoder_sha256:
            raise ValueError("DINOv3 encoder weight SHA-256 does not match the model")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("DINOv3 batch_size must be a positive integer")
        # LiteRT-only installations must be able to inspect manifests and
        # install optional components before PyTorch has been installed.
        import torch
        self.device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = batch_size
        self.cuda_bfloat16 = False
        if cuda_bfloat16 and torch.device(self.device).type == "cuda":
            with torch.cuda.device(self.device):
                self.cuda_bfloat16 = torch.cuda.is_bf16_supported(including_emulation=False)
        with _INFERENCE_LOCK:
            self.model = (model_factory or _official_model)(source)
            self.model.load_state_dict(torch.load(self.weights, map_location="cpu", weights_only=True), strict=True)
            self.model = self.model.float().eval().requires_grad_(False).to(self.device)

    @property
    def use_fp16(self):
        return False

    @use_fp16.setter
    def use_fp16(self, _value):
        # Detector preferences do not override the calibrated encoder protocol.
        pass

    def encode(self, crops, *, array_color="rgb"):
        from PIL import Image
        from system.dino.preprocess import preprocess_image

        if not len(crops):
            raise ValueError("At least one crop is required")

        def preprocess(crop):
            # Caller-owned PIL images can be lazily loaded by EXIF handling.
            with _PIL_IMAGE_LOCK if isinstance(crop, Image.Image) else nullcontext():
                return preprocess_image(crop, array_color=array_color)

        tensors = (preprocess(crop) for crop in crops)
        return self._encode_tensors(tensors, len(crops))

    def encode_preprocessed(self, tensors):
        """Encode tensors produced by preprocess_image, e.g. in decode workers."""
        if not len(tensors):
            raise ValueError("At least one preprocessed crop is required")
        return self._encode_tensors(iter(tensors), len(tensors))

    def _encode_tensors(self, tensors, count):
        import torch

        output = []
        with torch.inference_mode():
            for _ in range(0, count, self.batch_size):
                # Preprocessing can overlap other calls' inference, one batch at a time.
                chunk = list(islice(tensors, self.batch_size))
                with _INFERENCE_LOCK:
                    output.append(self._encode_batch(chunk))
        return np.concatenate(output).astype(np.float32, copy=False)

    @staticmethod
    def _stack_preprocessed(chunk):
        import torch

        batch = torch.stack(chunk)
        if (batch.shape[1:] != (3, 224, 224) or batch.dtype != torch.float32
                or not bool(torch.isfinite(batch).all())):
            raise ValueError("Expected finite float32 preprocessed crops [N,3,224,224]")
        return batch

    def _encode_batch(self, chunk):
        import torch

        # Restore process-wide precision flags before releasing the lock, even on OOM.
        old_matmul = torch.backends.cuda.matmul.allow_tf32
        old_cudnn = torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = True
            batch = self._stack_preprocessed(chunk).to(self.device)
            with torch.autocast(device_type=torch.device(self.device).type,
                                dtype=torch.bfloat16 if self.cuda_bfloat16 else None,
                                enabled=self.cuda_bfloat16):
                values = self.model.forward_features(batch)["x_norm_clstoken"]
            if values.shape != (len(batch), FEATURE_DIM):
                raise ValueError("DINOv3 returned invalid CLS features")
            raw = values.float().cpu().numpy()
            norms = cls_norms(raw, "DINOv3")
            return (raw / norms[:, None]).astype(np.float32, copy=False)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_matmul
            torch.backends.cudnn.allow_tf32 = old_cudnn
