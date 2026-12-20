"""Optional local Larch FP16 detector for photos, sampled frames and video tracks."""
from __future__ import annotations

import hashlib
from functools import lru_cache
import json
import logging
from pathlib import Path
import sys
from threading import Lock

logger = logging.getLogger(__name__)
_BUNDLE = Path(__file__).resolve().parents[2] / "toolkit" / "video_trt"
_ENGINE = "larch-fp16.engine"
ENGINE_MAX_BATCH = 8
_ULTRALYTICS = "8.4.244"
_IMPORT_LOCK = Lock()


class EngineError(RuntimeError):
    """The clip must be discarded and restarted with the original detector."""


@lru_cache(maxsize=12)
def _digest(path, size, modified_ns):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sha256(path):
    stat = path.stat()
    return _digest(path, stat.st_size, stat.st_mtime_ns)


def has_profile():
    return (_BUNDLE / "engine-info.json").is_file() and (_BUNDLE / _ENGINE).is_file()


def nvidia_available():
    try:
        import torch
        return bool(torch.version.cuda and torch.cuda.is_available())
    except Exception:
        return False


def _runtime_version():
    # Load the app-local runtime only for eligible jobs. The engine builder
    # and CUDA development tools are unnecessary on the inference path.
    folder = str(_BUNDLE / "runtime")
    with _IMPORT_LOCK:
        sys.path.insert(0, folder)
        try:
            import tensorrt
            return tensorrt.__version__
        finally:
            sys.path.remove(folder)


def _compatible_runtime(profile):
    import torch
    import ultralytics

    if not nvidia_available() or ultralytics.__version__ != _ULTRALYTICS:
        return False
    if (profile.get("ultralytics") != _ULTRALYTICS
            or profile.get("engine") != _ENGINE
            or profile.get("imgsz") != 640 or profile.get("max_batch") != ENGINE_MAX_BATCH
            or profile.get("cc") != list(torch.cuda.get_device_capability())
            or profile.get("gpu") != torch.cuda.get_device_name()
            or profile.get("cuda") != torch.version.cuda):
        return False
    if _sha256(_BUNDLE / _ENGINE) != profile["sha256"]:
        raise ValueError("TensorRT engine checksum mismatch")
    if _runtime_version() != profile["trt"]:
        raise ValueError("TensorRT version mismatch")
    return True


def compatible_detector(models, current=None):
    """Only advertise the engine when the device, runtime and Larch weights match."""
    if not has_profile() or not nvidia_available():
        return None
    try:
        profile = json.loads((_BUNDLE / "engine-info.json").read_text("utf-8-sig"))
        if profile.get("enabled") is not True or not _compatible_runtime(profile):
            return None
        candidates = [Path(m.path) for m in models if str(m.path).lower().endswith(".pt")]
        candidates.sort(key=lambda p: (p != Path(current or ""), p.parent.name != "user"))
        for path in candidates:
            if "larch" in path.stem.casefold() and path.is_file() and _sha256(path) == profile["weights"]:
                return str(path)
    except Exception:
        logger.warning("TensorRT profile unavailable; using native detector", exc_info=True)
    return None


def _load(detector, profile):
    if not _compatible_runtime(profile) or _sha256(Path(detector.model_path)) != profile["weights"]:
        return None
    return _Engine(_BUNDLE / _ENGINE, detector.model, profile["trt"])


def _owner(detector):
    # The DINO adapter and its legacy processor share one detector for the whole job.
    return vars(detector).get("_legacy") or detector


def _try_engine(detector):
    try:
        if has_profile():
            profile = json.loads((_BUNDLE / "engine-info.json").read_text("utf-8-sig"))
            if profile.get("enabled") is True:
                return _load(detector, profile)
    except Exception:
        logger.warning("Could not initialize TensorRT; using PyTorch for this job", exc_info=True)
    return None


def configure_detector(detector, options):
    if not options.model_path or not hasattr(detector, "__dict__"):
        return
    owner = _owner(detector)
    owner._neri_video_engine = None
    if (options.model_acceleration in ("auto", "tensorrt_fp16") and options.use_fp16
            and options.imgsz == 640 and str(options.model_path).lower().endswith(".pt")):
        owner._neri_video_engine = _try_engine(owner)
    owner._neri_backend = (
        "tensorrt" if owner._neri_video_engine is not None else
        "litert" if str(options.model_path).lower().endswith((".tflite", ".litert")) else "pytorch"
    )
    logger.info("探测后端：%s，模型：%s", owner._neri_backend, options.model_path)


def disable_engine(detector):
    owner = _owner(detector)
    owner._neri_video_engine = None
    owner._neri_backend = "pytorch"


def encoder_metadata(detector):
    """Report the classification encoder independently of the box detector."""
    classifier = getattr(detector, "dinov3_classifier", None)
    encoder = getattr(classifier, "encoder", None)
    if encoder is None:
        return {}
    from .encoder import DinoV3Encoder
    if isinstance(encoder, DinoV3Encoder):
        return {"classifier_backend": "tensorrt" if encoder.use_fp16 else "pytorch"}
    from .litert_encoder import LiteRtDinoV3Encoder
    if isinstance(encoder, LiteRtDinoV3Encoder):
        return {"classifier_backend": "litert"}
    return {}


def backend_metadata(detector):
    if not hasattr(detector, "__dict__"):
        return {}
    owner = _owner(detector)
    backend = vars(owner).get("_neri_backend")
    if not backend:
        return {}
    return {"detector_backend": backend, "tensorrt_version": getattr(owner._neri_video_engine, "version", None),
            **encoder_metadata(detector)}


def predict_images(detector, images, **kwargs):
    """Run an ordinary detection batch, keeping the original PyTorch model for fallback."""
    engine = vars(_owner(detector)).get("_neri_video_engine")
    if engine is not None:
        try:
            return engine.predict(images, **kwargs)
        except Exception:
            disable_engine(detector)
            logger.warning("TensorRT 探测失败，改用 PyTorch 重试整批", exc_info=True)
    return detector.model(images, **kwargs)


def video_engine(detector, options, batch):
    """Use the job's selected backend, including when its batch contains one frame."""
    if getattr(options, "model_acceleration", "auto") in ("pytorch", "litert"):
        return None
    owner = _owner(detector)
    if "_neri_backend" in vars(owner):
        return owner._neri_video_engine
    if batch <= 1 or not options.use_fp16 or options.imgsz != 640:
        return None
    if not str(getattr(detector, "model_path", "")).lower().endswith(".pt"):
        return None
    if "_neri_video_engine" not in vars(owner):
        owner._neri_video_engine = _try_engine(owner)
    return owner._neri_video_engine


class _Engine:
    """Use Ultralytics' tracker, NMS and letterboxing with two TensorRT outputs."""

    def __init__(self, path, original, version):
        import torch
        from ultralytics import YOLO
        from ultralytics.models.yolo.detect.predict import DetectionPredictor
        from ultralytics.utils.torch_utils import scale_img

        self.version = version
        self.yolo = YOLO(str(path), task="detect")
        detector = original.model
        stride = int(detector.stride.max())

        class TrackingPredictor(DetectionPredictor):
            def inference(predictor, im, *args, **kwargs):
                backend = predictor.model
                if not backend.fp16 or backend.format != "engine":
                    raise RuntimeError("Expected TensorRT FP16")
                base = backend(im)
                tracking = predictor.args.mode == "track"
                features = getattr(predictor, "_feats", None) if tracking else None
                if tracking and (predictor._embed != 1 or features is None or features.ndim != 4
                                 or features.shape[:2] != (len(im), 256)):
                    raise RuntimeError("Missing Larch detection features for ReID")
                if not self.augment:
                    return base
                # Native exported predictors disable augmentation. Reproduce
                # the three scales of the pinned Larch detector. TensorRT reuses
                # output buffers, so keep the original map for the tracker.
                primary = features.clone() if tracking else None
                size = im.shape[-2:]
                outputs = [detector._descale_pred(base, None, 1, size)]
                for ratio, flip in ((0.83, 3), (0.67, None)):
                    scaled = scale_img(im.flip(flip) if flip else im, ratio, gs=stride)
                    outputs.append(detector._descale_pred(backend(scaled), flip, ratio, size))
                predictor._feats = primary
                return torch.cat(detector._clip_augmented(outputs), -1)

        self.predictor_class = TrackingPredictor

    def predict(self, images, **kwargs):
        # The dynamic engine profile accepts at most eight images per invocation.
        self.augment = kwargs.pop("augment", True)
        kwargs.pop("half", None)
        kwargs["quantize"] = 16
        results = []
        for start in range(0, len(images), ENGINE_MAX_BATCH):
            part = images[start:start + ENGINE_MAX_BATCH]
            values = self.yolo.predict(source=part, batch=len(part), predictor=self.predictor_class,
                                       augment=False, **kwargs)
            if len(values) != len(part):
                raise EngineError("TensorRT returned an incomplete detection batch")
            results.extend(values)
        return results

    def track(self, **kwargs):
        self.augment = kwargs.pop("augment")
        try:
            yield from self.yolo.track(**kwargs, augment=False, predictor=self.predictor_class)
        except Exception as exc:
            raise EngineError(str(exc)) from exc
