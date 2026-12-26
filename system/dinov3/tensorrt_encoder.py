"""Local DINOv3 TensorRT encoder, independent of detector and classifier heads."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from system.settings_manager import read_settings_json

from .vectors import cls_norms

from .encoder import DinoV3Encoder, FEATURE_DIM, _INFERENCE_LOCK, sha256

_ROOT = Path(__file__).resolve().parents[2]
_BUNDLE = _ROOT / "toolkit" / "dinov3_trt"
_ENGINE = "dinov3-fp16.engine"
_PROFILE = "encoder-info.json"
_logger = logging.getLogger(__name__)
_failed_plan = None


def has_profile():
    return (_BUNDLE / _PROFILE).is_file() and (_BUNDLE / _ENGINE).is_file()


def profile_weights():
    """Match the model list even on the lightweight, CUDA-free startup path."""
    try:
        profile = json.loads((_BUNDLE / _PROFILE).read_bytes())
        return profile["encoder_sha256"] if has_profile() else None
    except (OSError, ValueError, TypeError, KeyError):
        return None


def saved_acceleration():
    """Learning workers run without a job. Honor the saved preference there."""
    try:
        data = read_settings_json(_ROOT / "temp" / "settings.json")
        return data.get("model_acceleration", "auto") if isinstance(data, dict) else "auto"
    except (OSError, ValueError):
        return "auto"


def matches(payload, digest):
    return bool(digest and payload.get("inference_recipe") == "tgef"
                and payload.get("encoder_backend", "pytorch") == "pytorch"
                and payload.get("encoder_sha256") == digest)


def compatible_model(model, digest):
    if not digest or model.backend != "dinov3" or model.inference_recipe != "tgef":
        return False
    from .runtime import read_manifest
    try:
        return matches(read_manifest(model.path), digest)
    except (OSError, ValueError, TypeError, KeyError):
        return False


def available_weights(device=None, *, folder=None):
    """A metadata-only probe. Do not construct a second engine to draw the UI."""
    directory = folder or _BUNDLE
    try:
        profile = json.loads((directory / _PROFILE).read_bytes())
        engine = directory / _ENGINE
        if not engine.is_file():
            return None
        if profile["engine_sha256"] == _failed_plan:
            return None
        import torch
        from .tensorrt_video import _runtime_version
        if not torch.version.cuda or not torch.cuda.is_available():
            return None
        device = torch.device(device or "cuda")
        if device.type != "cuda":
            return None
        with torch.cuda.device(device):
            check_profile(profile, digest=profile["encoder_sha256"],
                          device_name=torch.cuda.get_device_name(),
                          capability=torch.cuda.get_device_capability(),
                          cuda=torch.version.cuda, version=_runtime_version())
        if sha256(engine) == profile["engine_sha256"]:
            return profile["encoder_sha256"]
    except FileNotFoundError:
        return None
    except Exception:
        _logger.debug("DINOv3 TensorRT profile unavailable", exc_info=True)
    return None


def preferred_encoder(weights, source, digest, *, device, **kwargs):
    """Only allocate PyTorch weights if the optional plan can't run."""
    global _failed_plan

    def fallback():
        return DinoV3Encoder(weights, source, digest, device=device, **kwargs)

    if available_weights(device) != digest:
        return fallback()
    try:
        encoder = TensorRTEncoder(weights, source, digest, tensorrt_dir=_BUNDLE,
                                  device=device, **kwargs)
    except Exception:
        try:
            _failed_plan = json.loads((_BUNDLE / _PROFILE).read_bytes())["engine_sha256"]
        except (OSError, KeyError, TypeError, ValueError):
            pass
        _logger.warning("DINOv3 TensorRT initialization failed, using PyTorch", exc_info=True)
    else:
        encoder._fallback_factory = fallback
        return encoder
    return fallback()


def check_profile(profile, *, digest, device_name, capability, cuda, version):
    required = dict(schema=1, encoder_sha256=digest, gpu=device_name,
                    cc=list(capability), cuda=cuda, trt=version)
    for key, value in required.items():
        if profile.get(key) != value:
            raise ValueError(f"DINOv3 TensorRT profile mismatch: {key}")
    size = profile.get("max_batch")
    if type(size) is not int or not 1 <= size <= 128:
        raise ValueError("Invalid DINOv3 TensorRT batch size")
    return size


class TensorRTEncoder(DinoV3Encoder):
    """Same crop preprocessing and float32 unit vector contract as PyTorch."""

    def __init__(self, weights, source, encoder_sha256, *, tensorrt_dir, device=None,
                 batch_size=32, **kwargs):
        import torch
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("DINOv3 batch_size must be a positive integer")
        self.weights = Path(weights).resolve()
        if sha256(self.weights) != encoder_sha256:
            raise ValueError("DINOv3 encoder weight SHA-256 mismatch")
        self.device = str(device or 'cuda')
        if torch.device(self.device).type != 'cuda' or not torch.cuda.is_available():
            raise ValueError("DINOv3 TensorRT requires CUDA")
        from .tensorrt_video import _runtime_version
        version = _runtime_version()
        import tensorrt as trt
        folder = Path(tensorrt_dir)
        profile = json.loads((folder / _PROFILE).read_bytes())
        self._fallback_factory = None
        self._fallback = None
        with _INFERENCE_LOCK, torch.cuda.device(self.device):
            limit = check_profile(profile, digest=encoder_sha256,
                                  device_name=torch.cuda.get_device_name(),
                                  capability=torch.cuda.get_device_capability(),
                                  cuda=torch.version.cuda, version=version)
            self.batch_size = min(limit, batch_size)
            raw = (folder / _ENGINE).read_bytes()
            if hashlib.sha256(raw).hexdigest() != profile["engine_sha256"]:
                raise ValueError("DINOv3 TensorRT engine checksum mismatch")
            self.plan_hash = profile["engine_sha256"]
            self.logger = trt.Logger(trt.Logger.WARNING)
            self.runtime = trt.Runtime(self.logger)
            self.engine = engine = self.runtime.deserialize_cuda_engine(raw)
            if engine is None or engine.num_io_tensors != 2:
                raise RuntimeError("Could not load DINOv3 TensorRT engine")
            for name, mode, shape in [
                ("images", trt.TensorIOMode.INPUT, (-1, 3, 224, 224)),
                ("cls", trt.TensorIOMode.OUTPUT, (-1, FEATURE_DIM)),
            ]:
                if (engine.get_tensor_mode(name) != mode or
                        tuple(engine.get_tensor_shape(name)) != shape or
                        engine.get_tensor_dtype(name) != trt.float32):
                    raise ValueError(f"Incompatible DINOv3 engine tensor: {name}")
            minimum, _, maximum = engine.get_tensor_profile_shape("images", 0)
            if minimum[0] != 1 or maximum[0] != limit:
                raise ValueError("TensorRT engine batch profile mismatch")
            self.context = engine.create_execution_context()
            if self.context is None:
                raise RuntimeError("Could not allocate DINOv3 TensorRT context")
            self.stream = torch.cuda.Stream(device=self.device)
            self.cuda_bfloat16 = False

    @property
    def use_fp16(self):
        return self._fallback is None

    @use_fp16.setter
    def use_fp16(self, _):
        # The graph's precision is fixed at build time.
        pass

    def _encode_batch(self, chunk):
        global _failed_plan
        import torch

        with torch.cuda.device(self.device):
            if self._fallback is None:
                batch = self._stack_preprocessed(chunk)
                try:
                    return self._infer(batch)
                except Exception:
                    if self._fallback_factory is None:
                        raise
                    _logger.warning("DINOv3 TensorRT failed, retrying batch on PyTorch", exc_info=True)
                    _failed_plan = self.plan_hash
                self.context = self.engine = self.runtime = self.stream = None
                with torch.inference_mode(False):
                    self._fallback = self._fallback_factory()
            return self._fallback.encode_preprocessed(chunk)

    def _infer(self, batch):
        import torch
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            batch = batch.to(self.device).contiguous()
            values = torch.empty((len(batch), FEATURE_DIM), dtype=torch.float32, device=self.device)
            if not (self.context.set_input_shape("images", tuple(batch.shape))
                    and self.context.set_tensor_address("images", batch.data_ptr())
                    and self.context.set_tensor_address("cls", values.data_ptr())
                    and self.context.execute_async_v3(self.stream.cuda_stream)):
                raise RuntimeError("TensorRT DINOv3 inference failed")
            raw = values.cpu().numpy()
            norms = cls_norms(raw, "TensorRT", zero_is_invalid=True)
            return (raw / norms[:, None]).astype(np.float32, copy=False)
