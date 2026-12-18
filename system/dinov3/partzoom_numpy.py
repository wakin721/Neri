"""Torch-free NumPy inference for Part-Zoom localizer and five-view networks."""
from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import Path

import numpy as np


_ERF_IMPL = None


def _numpy_erf(values):
    x = np.asarray(values, dtype=np.float32)
    sign = np.sign(x)
    ax = np.abs(x)
    t = np.float32(1.0) / (np.float32(1.0) + np.float32(0.3275911) * ax)
    poly = np.float32(1.061405429)
    poly = poly * t + np.float32(-1.453152027)
    poly = poly * t + np.float32(1.421413741)
    poly = poly * t + np.float32(-0.284496736)
    poly = poly * t + np.float32(0.254829592)
    erf = np.float32(1.0) - poly * t * np.exp(-ax * ax)
    return np.where(x < 0, -erf, erf).astype(np.float32, copy=False)


def _erf(values):
    global _ERF_IMPL
    if _ERF_IMPL is None:
        try:
            from scipy.special import erf as _erf_impl
        except ImportError:
            _erf_impl = _numpy_erf
        _ERF_IMPL = _erf_impl
    return _ERF_IMPL(values)


def _gelu(values):
    x = np.asarray(values, dtype=np.float32)
    scaled = x * np.float32(1.0 / math.sqrt(2.0))
    return (
        np.float32(0.5)
        * x
        * (np.float32(1.0) + _erf(scaled).astype(np.float32))
    ).astype(np.float32, copy=False)


def _layer_norm(values, weight, bias, eps=1e-5):
    x = np.asarray(values, dtype=np.float32)
    mean = np.mean(x, axis=-1, keepdims=True, dtype=np.float32)
    centered = x - mean
    variance = np.mean(centered * centered, axis=-1, keepdims=True, dtype=np.float32)
    normalized = centered / np.sqrt(variance + np.float32(eps))
    return (normalized * weight + bias).astype(np.float32, copy=False)


def _linear(values, weight, bias):
    x = np.asarray(values, dtype=np.float32)
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    projected = (flat @ weight.T + bias).astype(np.float32, copy=False)
    return projected.reshape(shape[:-1] + (weight.shape[0],))


def _normalize(values, eps=1e-12):
    x = np.asarray(values, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(norm, np.float32(eps))).astype(np.float32, copy=False)


def _load_arrays(source, label, required):
    if isinstance(source, Mapping):
        raw = dict(source)
    else:
        with np.load(Path(source), allow_pickle=False) as data:
            raw = {key: np.asarray(data[key]) for key in data.files}
    missing = sorted(key for key in required if key not in raw)
    if missing:
        raise ValueError(f"Missing Part-Zoom {label} arrays: {', '.join(missing)}")
    return {key: np.asarray(value, dtype=np.float32) for key, value in raw.items()}


def _require(array, key, shape, label):
    if array.shape != shape:
        raise ValueError(
            f"Part-Zoom {label} array {key} must have shape {shape}, got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError(f"Part-Zoom {label} array {key} contains non-finite values")
    return np.ascontiguousarray(array, dtype=np.float32)


class NumpySpatialPartLocalizer:
    """NumPy equivalent of SpatialPartLocalizer using exact state-dict key names."""

    REQUIRED_KEYS = (
        "norm.weight",
        "norm.bias",
        "in_proj.weight",
        "in_proj.bias",
        "dw_conv.weight",
        "dw_conv.bias",
        "pw_conv.weight",
        "pw_conv.bias",
        "head.weight",
        "head.bias",
    )

    def __init__(self, weights):
        arrays = _load_arrays(weights, "localizer", self.REQUIRED_KEYS)
        if arrays["norm.weight"].ndim != 1 or not arrays["norm.weight"].shape[0]:
            raise ValueError(
                "Part-Zoom localizer array norm.weight must be one-dimensional, "
                f"got {arrays['norm.weight'].shape}"
            )
        self.norm_weight = _require(
            arrays["norm.weight"],
            "norm.weight",
            (arrays["norm.weight"].shape[0],),
            "localizer",
        )
        self.dim = int(self.norm_weight.shape[0])
        self.norm_bias = _require(
            arrays["norm.bias"], "norm.bias", (self.dim,), "localizer"
        )
        in_weight = arrays["in_proj.weight"]
        if in_weight.ndim != 4 or in_weight.shape[1:] != (self.dim, 1, 1):
            raise ValueError(
                "Part-Zoom localizer array in_proj.weight must end with "
                f"({self.dim},1,1), got {in_weight.shape}"
            )
        self.hidden = int(in_weight.shape[0])
        self.in_weight = _require(
            in_weight[:, :, 0, 0],
            "in_proj.weight",
            (self.hidden, self.dim),
            "localizer",
        )
        self.in_bias = _require(
            arrays["in_proj.bias"], "in_proj.bias", (self.hidden,), "localizer"
        )
        dw_weight = arrays["dw_conv.weight"]
        if dw_weight.ndim != 4 or dw_weight.shape[1:] != (1, 3, 3):
            raise ValueError(
                "Part-Zoom localizer array dw_conv.weight must have shape "
                f"({self.hidden},1,3,3), got {dw_weight.shape}"
            )
        self.dw_weight = np.ascontiguousarray(
            dw_weight[:, 0, :, :].transpose(1, 2, 0), dtype=np.float32
        )
        self.dw_bias = _require(
            arrays["dw_conv.bias"], "dw_conv.bias", (self.hidden,), "localizer"
        )
        pw_weight = arrays["pw_conv.weight"]
        if pw_weight.ndim != 4 or pw_weight.shape[1:] != (self.hidden, 1, 1):
            raise ValueError(
                "Part-Zoom localizer array pw_conv.weight must end with "
                f"({self.hidden},1,1), got {pw_weight.shape}"
            )
        self.pw_weight = _require(
            pw_weight[:, :, 0, 0],
            "pw_conv.weight",
            (self.hidden, self.hidden),
            "localizer",
        )
        self.pw_bias = _require(
            arrays["pw_conv.bias"], "pw_conv.bias", (self.hidden,), "localizer"
        )
        head_weight = arrays["head.weight"]
        if head_weight.ndim != 4 or head_weight.shape[1:] != (self.hidden, 1, 1):
            raise ValueError(
                "Part-Zoom localizer array head.weight must end with "
                f"({self.hidden},1,1), got {head_weight.shape}"
            )
        self.classes = int(head_weight.shape[0])
        self.head_weight = _require(
            head_weight[:, :, 0, 0],
            "head.weight",
            (self.classes, self.hidden),
            "localizer",
        )
        self.head_bias = _require(
            arrays["head.bias"], "head.bias", (self.classes,), "localizer"
        )

    def forward(self, features):
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 3 or x.shape[1:] != (196, self.dim):
            raise ValueError(
                f"Part-Zoom localizer expects [B,196,{self.dim}] features, got {x.shape}"
            )
        if not np.isfinite(x).all():
            raise ValueError("Part-Zoom localizer received non-finite features")
        batch = len(x)
        if batch == 0:
            return np.empty((0, 196, self.classes), dtype=np.float32)
        hidden = x.reshape(batch, 14, 14, self.dim)
        hidden = _gelu(
            _linear(
                _layer_norm(hidden, self.norm_weight, self.norm_bias),
                self.in_weight,
                self.in_bias,
            )
        )
        padded = np.pad(
            hidden, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant"
        )
        depthwise = np.zeros_like(hidden)
        for kernel_y in range(3):
            for kernel_x in range(3):
                depthwise += (
                    padded[:, kernel_y : kernel_y + 14, kernel_x : kernel_x + 14, :]
                    * self.dw_weight[kernel_y, kernel_x][None, None, None, :]
                )
        depthwise = _gelu(depthwise + self.dw_bias)
        pointwise = _gelu(_linear(depthwise, self.pw_weight, self.pw_bias))
        hidden = hidden + pointwise
        logits = _linear(hidden, self.head_weight, self.head_bias)
        return logits.reshape(batch, 196, self.classes)

    def predict_proba(self, features):
        logits = self.forward(features)
        if len(logits) == 0:
            return np.empty_like(logits)
        shifted = logits - logits.max(axis=-1, keepdims=True)
        exp = np.exp(shifted)
        return (
            exp / np.sum(exp, axis=-1, keepdims=True, dtype=np.float32)
        ).astype(np.float32, copy=False)


class NumpyPartZoom5ChimeraNet:
    """NumPy inference matching PartZoom5ChimeraNet.encode + score in eval mode."""

    VIEWS = 5

    def __init__(self, weights):
        required = {"scale", "stream_w"}
        required.update(f"adapts.{i}.0.weight" for i in range(self.VIEWS))
        required.update(f"adapts.{i}.0.bias" for i in range(self.VIEWS))
        required.update(f"adapts.{i}.1.weight" for i in range(self.VIEWS))
        required.update(f"adapts.{i}.1.bias" for i in range(self.VIEWS))
        required.update(f"adapts.{i}.3.weight" for i in range(self.VIEWS))
        required.update(f"adapts.{i}.3.bias" for i in range(self.VIEWS))
        required.update(f"projs.{i}.weight" for i in range(self.VIEWS))
        required.update(f"projs.{i}.bias" for i in range(self.VIEWS))
        required.update(f"heads.{i}" for i in range(self.VIEWS))
        arrays = _load_arrays(weights, "network", required)

        scale = arrays["scale"].reshape(-1)
        if scale.size != 1 or not np.isfinite(scale).all():
            raise ValueError("Part-Zoom network scale must be one finite value")
        self.scale = float(scale[0])
        self.stream_w = _require(
            arrays["stream_w"], "stream_w", (self.VIEWS,), "network"
        )

        ln_weight = arrays["adapts.0.0.weight"]
        if ln_weight.ndim != 1:
            raise ValueError(
                "Part-Zoom network array adapts.0.0.weight must be "
                f"one-dimensional, got {ln_weight.shape}"
            )
        self.dim = int(ln_weight.shape[0])
        proj_weight = arrays["projs.0.weight"]
        if proj_weight.ndim != 2 or proj_weight.shape[1] != self.dim:
            raise ValueError(
                "Part-Zoom network array projs.0.weight must have shape "
                f"[out,{self.dim}], got {proj_weight.shape}"
            )
        self.out_dim = int(proj_weight.shape[0])
        head = arrays["heads.0"]
        if head.ndim != 2 or head.shape[1] != self.out_dim:
            raise ValueError(
                "Part-Zoom network array heads.0 must have shape "
                f"[classes,{self.out_dim}], got {head.shape}"
            )
        self.classes = int(head.shape[0])
        fc1_weight = arrays["adapts.0.1.weight"]
        if fc1_weight.ndim != 2 or fc1_weight.shape[1] != self.dim:
            raise ValueError(
                "Part-Zoom network array adapts.0.1.weight must have shape "
                f"[hidden,{self.dim}], got {fc1_weight.shape}"
            )
        self.hidden = int(fc1_weight.shape[0])

        self.adapts = []
        for i in range(self.VIEWS):
            self.adapts.append(
                (
                    _require(
                        arrays[f"adapts.{i}.0.weight"],
                        f"adapts.{i}.0.weight",
                        (self.dim,),
                        "network",
                    ),
                    _require(
                        arrays[f"adapts.{i}.0.bias"],
                        f"adapts.{i}.0.bias",
                        (self.dim,),
                        "network",
                    ),
                    _require(
                        arrays[f"adapts.{i}.1.weight"],
                        f"adapts.{i}.1.weight",
                        (self.hidden, self.dim),
                        "network",
                    ),
                    _require(
                        arrays[f"adapts.{i}.1.bias"],
                        f"adapts.{i}.1.bias",
                        (self.hidden,),
                        "network",
                    ),
                    _require(
                        arrays[f"adapts.{i}.3.weight"],
                        f"adapts.{i}.3.weight",
                        (self.dim, self.hidden),
                        "network",
                    ),
                    _require(
                        arrays[f"adapts.{i}.3.bias"],
                        f"adapts.{i}.3.bias",
                        (self.dim,),
                        "network",
                    ),
                )
            )
        self.projs = []
        self.heads = []
        for i in range(self.VIEWS):
            self.projs.append(
                (
                    _require(
                        arrays[f"projs.{i}.weight"],
                        f"projs.{i}.weight",
                        (self.out_dim, self.dim),
                        "network",
                    ),
                    _require(
                        arrays[f"projs.{i}.bias"],
                        f"projs.{i}.bias",
                        (self.out_dim,),
                        "network",
                    ),
                )
            )
            self.heads.append(
                _normalize(
                    _require(
                        arrays[f"heads.{i}"],
                        f"heads.{i}",
                        (self.classes, self.out_dim),
                        "network",
                    )
                )
            )

    def infer(self, features, visibility):
        x = np.asarray(features, dtype=np.float32)
        vis = np.asarray(visibility, dtype=np.float32)
        if x.ndim != 3 or x.shape[1:] != (self.VIEWS, self.dim):
            raise ValueError(
                f"Part-Zoom network expects [B,5,{self.dim}] features, got {x.shape}"
            )
        if vis.shape != (len(x), self.VIEWS):
            raise ValueError(
                f"Part-Zoom network expects visibility [B,5], got {vis.shape}"
            )
        if not np.isfinite(x).all() or not np.isfinite(vis).all():
            raise ValueError("Part-Zoom network received non-finite inputs")
        batch = len(x)
        scale = np.float32(np.clip(self.scale, 4.0, 32.0))
        if batch == 0:
            return np.empty((0, self.classes), dtype=np.float32), scale
        softplus = np.logaddexp(np.float32(0.0), self.stream_w).astype(
            np.float32, copy=False
        )
        weights = softplus[None, :] * vis
        weights /= np.maximum(
            np.sum(weights, axis=1, keepdims=True, dtype=np.float32),
            np.float32(1e-6),
        )
        scores = np.zeros((batch, self.classes), dtype=np.float32)
        for i in range(self.VIEWS):
            view = x[:, i, :]
            (
                ln_weight,
                ln_bias,
                fc1_weight,
                fc1_bias,
                fc2_weight,
                fc2_bias,
            ) = self.adapts[i]
            adapted = _layer_norm(view, ln_weight, ln_bias)
            adapted = _gelu(_linear(adapted, fc1_weight, fc1_bias))
            adapted = _linear(adapted, fc2_weight, fc2_bias)
            anchored = _normalize(view + np.float32(0.30) * adapted)
            proj_weight, proj_bias = self.projs[i]
            embedding = _normalize(_linear(anchored, proj_weight, proj_bias))
            logits = scale * (embedding @ self.heads[i].T)
            scores += logits * weights[:, i : i + 1]
        return scores.astype(np.float32, copy=False), scale
