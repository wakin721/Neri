"""Versioned deployment manifests for the Ridge + Within DINOv3 model."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
from threading import Lock

from .encoder import FEATURE_DIM, PREPROCESSING, asset_version, sha256
from .experiment import PRODUCTION_RECIPE, head_type
from .display import model_display_name
from .dual_evidence import FROZEN_RECIPES, TGEF_RECIPE

ARCHITECTURE = "dinov3_vitb16"
HEAD_TYPE = "ridge_within"
ENCODER_BACKENDS = ("pytorch", "litert")
CANDIDATE_MEMORY_MODE = "candidate_memory_v1"


def _validate_sha256(value, field):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"Invalid DINOv3 {field}")
    return value


def resolve_manifest_asset(manifest, raw):
    if not isinstance(raw, str) or not raw or raw != raw.strip() or "\\" in raw:
        raise ValueError("DINOv3 asset must be a relative POSIX path")
    relative = PurePosixPath(raw)
    if relative.is_absolute() or ":" in raw or any(p in {"", ".", ".."} for p in raw.split("/")):
        raise ValueError("Unsafe DINOv3 asset path")
    root = Path(manifest).resolve().parent
    candidate = root.joinpath(*relative.parts).resolve()
    candidate.relative_to(root)
    if not candidate.exists():
        raise FileNotFoundError(candidate)
    return candidate


def supports_tracked_video(payload):
    """TGEF can pool tracker observations even for releases predating full video support."""
    return (
        isinstance(payload, dict)
        and payload.get("backend") == "dinov3"
        and payload.get("inference_recipe") == TGEF_RECIPE
        and payload.get("encoder_backend", "pytorch") == "pytorch"
    )


def read_manifest(path):
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return validate_manifest(path, payload)


def validate_manifest(path: Path, payload):
    """Validate the parsed snapshot used to select the DINOv3 backend."""
    expected = dict(schema_version=1, backend="dinov3", architecture=ARCHITECTURE,
                    feature_dim=FEATURE_DIM, preprocessing=PREPROCESSING,
                    event_aggregation="complete_sequence", requires_detector=True)
    if (
        not isinstance(payload, dict)
        or any(payload.get(k) != v for k, v in expected.items())
        or not isinstance(payload.get("supports_video_fast"), bool)
        or not isinstance(payload.get("supports_video_all"), bool)
        or (payload.get("supports_video_all") and not supports_tracked_video(payload))
    ):
        raise ValueError("Unsupported DINOv3 Ridge/Within manifest contract")
    recipe = payload.get("inference_recipe", PRODUCTION_RECIPE)
    if recipe in FROZEN_RECIPES:
        expected_head = recipe
        if (
            any(
                key in payload
                for key in ("partzoom", "calibration", "calibration_sha256", "learning_family_id")
            )
            or (recipe != TGEF_RECIPE and "local_learning_mode" in payload)
        ):
            raise ValueError("Frozen models require a stand-alone calibrated checkpoint")
    else:
        expected_head = "partzoom_hybrid_with_history" if "partzoom" in payload else head_type(recipe)
    if "encoder_precision" in payload and (
        recipe not in FROZEN_RECIPES or payload["encoder_precision"] not in {"cuda_bfloat16", "float32"}
    ):
        raise ValueError("Unsupported DINOv3 encoder precision")
    if payload.get("head_type") != expected_head:
        raise ValueError("DINOv3 head type and inference recipe differ")
    if payload.get("local_learning_mode") not in (None, CANDIDATE_MEMORY_MODE):
        raise ValueError("Unsupported DINOv3 local learning mode")
    if payload.get("local_learning_mode") == CANDIDATE_MEMORY_MODE and any(
        key in payload for key in ("calibration", "calibration_sha256", "learning_family_id")
    ):
        raise ValueError("Local candidate releases require a stand-alone server inference manifest")
    encoder_backend = payload.get("encoder_backend", "pytorch")
    if not isinstance(encoder_backend, str) or encoder_backend not in ENCODER_BACKENDS:
        raise ValueError(f"Unsupported DINOv3 encoder_backend: {encoder_backend!r}")
    for field in ("encoder_sha256", "checkpoint_sha256"):
        _validate_sha256(payload.get(field), field)
    checkpoint = resolve_manifest_asset(path, payload.get("checkpoint"))
    if not checkpoint.is_file():
        raise ValueError("DINOv3 checkpoint must be a file")
    weights = resolve_manifest_asset(path, payload.get("encoder_weights"))
    if recipe in FROZEN_RECIPES and recipe != TGEF_RECIPE and encoder_backend != "pytorch":
        raise ValueError("Frozen models require the calibrated PyTorch encoder")
    if encoder_backend == "litert":
        if payload.get("encoder_precision") == "cuda_bfloat16":
            raise ValueError("LiteRT requires float32 encoder precision")
        _validate_sha256(payload.get("encoder_litert_sha256"), "encoder_litert_sha256")
        if not weights.is_file() or weights.suffix.lower() not in {".tflite", ".litert"}:
            raise ValueError("DINOv3 LiteRT encoder_weights must be a .tflite or .litert file")
    else:
        if not weights.is_file() or weights.suffix.lower() not in {".pth", ".pt"}:
            raise ValueError("DINOv3 PyTorch encoder_weights must be a .pth or .pt file")
        code = resolve_manifest_asset(path, payload.get("encoder_code"))
        if not code.is_dir():
            raise ValueError("DINOv3 encoder_code must be a directory")
    if "calibration" in payload or "calibration_sha256" in payload:
        digest = payload.get("calibration_sha256")
        _validate_sha256(digest, "calibration_sha256")
        raw = payload.get("calibration")
        if not isinstance(raw, str) or not raw or "\\" in raw or ":" in raw or any(
            part in {"", ".", ".."} for part in raw.split("/")
        ) or PurePosixPath(raw).is_absolute():
            raise ValueError("Unsafe DINOv3 calibration path")
    if "partzoom" in payload:
        assets = payload["partzoom"]
        if not isinstance(assets, dict) or set(assets) != {"constants", "localizer", "network1", "network2"}:
            raise ValueError("Unsupported Part-Zoom assets")
        for key, entry in assets.items():
            if not isinstance(entry, dict) or not resolve_manifest_asset(path, entry.get("path")).is_file():
                raise ValueError(f"Missing Part-Zoom {key}")
            _validate_sha256(entry.get("sha256"), key)
            if encoder_backend == "litert" and not entry["path"].lower().endswith(".npz"):
                raise ValueError("Part-Zoom LiteRT assets must be NumPy archives")
    return payload


def load_manifest_encoder(manifest_path, payload, device=None, *, encoder_factory=None,
                          model_acceleration=None, **kwargs):
    path = Path(manifest_path).expanduser().resolve()
    encoder_backend = payload.get("encoder_backend", "pytorch")
    if encoder_backend not in ENCODER_BACKENDS:
        raise ValueError(f"Unsupported DINOv3 encoder_backend: {encoder_backend!r}")
    weights = resolve_manifest_asset(path, payload.get("encoder_weights"))
    if encoder_backend == "litert":
        if not weights.is_file() or weights.suffix.lower() not in {".tflite", ".litert"}:
            raise ValueError("DINOv3 LiteRT encoder_weights must be a .tflite or .litert file")
        litert_sha256 = _validate_sha256(payload.get("encoder_litert_sha256"), "encoder_litert_sha256")
        if sha256(weights) != litert_sha256:
            raise ValueError("DINOv3 LiteRT encoder SHA-256 mismatch")
        if encoder_factory is None:
            from . import litert_encoder as _litert_encoder

            factory = _litert_encoder.LiteRtDinoV3Encoder
        else:
            factory = encoder_factory
        return factory(weights, litert_sha256, device="cpu", **kwargs)
    if not weights.is_file() or weights.suffix.lower() not in {".pth", ".pt"}:
        raise ValueError("DINOv3 PyTorch encoder_weights must be a .pth or .pt file")
    if sha256(weights) != payload["encoder_sha256"]:
        raise ValueError("DINOv3 encoder SHA-256 mismatch")
    code = resolve_manifest_asset(path, payload.get("encoder_code"))
    if not code.is_dir():
        raise ValueError("DINOv3 encoder_code must be a directory")
    # Local, explicitly trusted engines only. Never take a plan path from
    # a downloaded manifest. The same loader is used for reviewed crops.
    if encoder_factory is None and payload.get("inference_recipe") == TGEF_RECIPE:
        import os
        from . import tensorrt_encoder as trt
        mode = model_acceleration or trt.saved_acceleration()
        engine_dir = kwargs.get("tensorrt_dir") or os.environ.get("NERI_DINOV3_TRT_DIR")
        if (mode in ("auto", "tensorrt_fp16")
                and (device is None or str(device).split(":")[0] == "cuda")):
            if engine_dir:
                # Explicit experimental plans fail loudly for benchmark integrity.
                kwargs["tensorrt_dir"] = engine_dir
                encoder_factory = trt.TensorRTEncoder
            elif trt.has_profile():
                encoder_factory = trt.preferred_encoder
    if encoder_factory is None:
        from . import encoder as _encoder

        factory = _encoder.DinoV3Encoder
    else:
        factory = encoder_factory
    if payload.get("encoder_precision") == "cuda_bfloat16":
        kwargs["cuda_bfloat16"] = True
    return factory(weights, code, payload["encoder_sha256"], device=device, **kwargs)


@dataclass
class DinoV3Runtime:
    manifest_path: Path
    model: object
    classifier: object
    registry: object = None
    feedback: object = None

    @property
    def checkpoint(self):
        return self.model

    def close(self):
        classifier = self.classifier
        if classifier is not None:
            encoder = getattr(classifier, "encoder", None)
            if encoder is not None and callable(getattr(encoder, "close", None)):
                encoder.close()
            classifier.encoder = None
            if getattr(classifier, "uses_partzoom", False):
                partzoom = getattr(classifier, "partzoom", None)
                if partzoom is not None:
                    pz_encoder = getattr(partzoom, "encoder", None)
                    if pz_encoder is not None and callable(getattr(pz_encoder, "close", None)):
                        pz_encoder.close()
                    partzoom.encoder = None
                    if hasattr(partzoom, "model"):
                        partzoom.model = None
                    if hasattr(partzoom, "local_sample_provider"):
                        partzoom.local_sample_provider = None
            if hasattr(classifier, "model"):
                classifier.model = None
            if hasattr(classifier, "local_sample_provider"):
                classifier.local_sample_provider = None
        self.model = None
        self.classifier = None
        self.registry = None
        self.feedback = None


def load_manifest_checkpoint(manifest_path, payload):
    """Verify and load the classifier head without constructing its encoder."""
    checkpoint = resolve_manifest_asset(manifest_path, payload["checkpoint"])
    if sha256(checkpoint) != payload["checkpoint_sha256"]:
        raise ValueError("DINOv3 classifier SHA-256 mismatch")
    if payload.get("inference_recipe") == TGEF_RECIPE:
        from .tgef import TGEFModel

        return TGEFModel.load(checkpoint, payload["encoder_sha256"])
    if payload.get("inference_recipe") in FROZEN_RECIPES:
        from .dual_evidence import DualEvidenceModel

        return DualEvidenceModel.load(checkpoint, payload["encoder_sha256"])

    from .model import DinoV3RidgeWithinModel

    return DinoV3RidgeWithinModel.load(checkpoint)


@dataclass(frozen=True)
class FrozenSummary:
    classes: tuple[str, ...]
    threshold: float
    recipe: str
    screened: bool


_summaries: OrderedDict[tuple, FrozenSummary] = OrderedDict()
_summary_lock = Lock()
_load_locks = tuple(Lock() for _ in range(16))


def clear_frozen_summaries():
    with _summary_lock:
        _summaries.clear()


def verified_frozen_summary(manifest_path, payload, *, deep=False):
    """Validate a new checkpoint once. Cache no matrices or model instances.

    The full loader is the only authority for numeric and screening policy
    validity. Status, learning and class discovery can reuse its small result.
    Explicit maintenance always requests a fresh verification.
    """
    recipe = payload.get("inference_recipe")
    if recipe not in FROZEN_RECIPES:
        raise ValueError("Expected a frozen DINOv3 recipe")
    path = resolve_manifest_asset(manifest_path, payload["checkpoint"])
    with _load_locks[hash(path) % len(_load_locks)]:
        version = asset_version(path)
        key = (path, version, payload["checkpoint_sha256"], payload["encoder_sha256"], recipe)
        with _summary_lock:
            if not deep and key in _summaries:
                _summaries.move_to_end(key)
                return _summaries[key]
            _summaries.pop(key, None)
        model = load_manifest_checkpoint(manifest_path, payload)
        if asset_version(path) != version:
            raise OSError("Checkpoint changed during verification")
        summary = FrozenSummary(tuple(model.classes.tolist()), float(model.threshold),
                                model.inference_recipe, getattr(model, "screened", None) is not None)
        with _summary_lock:
            _summaries[key] = summary
            while len(_summaries) > 16:
                _summaries.popitem(last=False)
        return summary


def load_dinov3_model(model_path, *, device=None, encoder_factory=None, use_shared_learning=True, **_kwargs):
    from .classifier import DinoV3Classifier

    path = Path(model_path).expanduser().resolve()
    payload = read_manifest(path)
    if use_shared_learning and payload.get("inference_recipe") == TGEF_RECIPE:
        from system.backend.tgef_adaptation import prepare_for_load
        prepare_for_load(path, payload)
    resource_path=path
    from .shared_learning import family_descriptor
    if use_shared_learning and family_descriptor(path,payload) is not None:
        from system.backend.dinov3_learning import resolve_learning_snapshot
        path,payload=resolve_learning_snapshot(path,payload)
    model = load_manifest_checkpoint(path, payload)
    adaptation_id = ""
    if use_shared_learning and payload.get("inference_recipe") == TGEF_RECIPE:
        from system.backend.tgef_adaptation import resolve
        model, adaptation_id = resolve(model, payload)
    if payload.get("inference_recipe") not in FROZEN_RECIPES:
        if model.inference_recipe != payload.get("inference_recipe", PRODUCTION_RECIPE):
            raise ValueError("DINOv3 checkpoint and manifest inference recipes differ")
        if model.dimension != FEATURE_DIM:
            raise ValueError("DINOv3 model must use 768-dimensional CLS features")
        if model.provenance.get("encoder_sha256") != payload["encoder_sha256"]:
            raise ValueError("DINOv3 model and encoder provenance differ")
        if model.provenance.get("preprocessing") != PREPROCESSING:
            raise ValueError("DINOv3 preprocessing provenance differs")
        if model.calibration is None:
            raise ValueError("DINOv3 model requires calibration before deployment")
    encoder = load_manifest_encoder(
        path,
        payload,
        device=device,
        encoder_factory=encoder_factory,
        **_kwargs,
    )
    local_sample_provider = None
    if use_shared_learning and payload.get("local_learning_mode") == CANDIDATE_MEMORY_MODE:
        from functools import partial
        from system.backend.dinov3_learning import local_candidate_samples, register_candidate_manifest
        register_candidate_manifest(path, payload)
        if adaptation_id and model.local_gate is not None:
            local_sample_provider = model.local_gate.suggestions
        elif adaptation_id:
            local_sample_provider = lambda: model.local_suggestions
        else:
            local_sample_provider = partial(local_candidate_samples, payload)
    classifier = DinoV3Classifier(model, encoder=encoder, local_sample_provider=local_sample_provider)
    classifier.display_name = model_display_name(payload)
    if payload.get("encoder_backend", "pytorch") == "litert":
        classifier.model_fingerprint = (
            f"litert:{payload['encoder_litert_sha256']}:"
            f"{payload['encoder_sha256']}:{payload['checkpoint_sha256']}"
        )
    else:
        classifier.model_fingerprint = f"{payload['encoder_sha256']}:{payload['checkpoint_sha256']}"
    if adaptation_id:
        classifier.model_fingerprint += ":local:" + adaptation_id
    if "partzoom" in payload:
        from .partzoom import PartZoom
        assets = {}
        for key, entry in payload["partzoom"].items():
            asset = resolve_manifest_asset(path,entry["path"])
            if sha256(asset) != entry["sha256"]:
                raise ValueError(f"Part-Zoom {key} checksum mismatch")
            assets[key] = asset
        classifier.partzoom = PartZoom(encoder,assets)
        if list(classifier.partzoom.head.a["classes"]) != list(model.classes):
            raise ValueError("Part-Zoom and history classes differ")
        classifier.model_fingerprint += ":partzoom:" + ":".join(payload["partzoom"][k]["sha256"] for k in sorted(assets))
    return DinoV3Runtime(resource_path, model, classifier)
