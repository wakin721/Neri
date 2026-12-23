"""Shared normalization kernels. Epsilon and precision are model contracts."""
from __future__ import annotations

import numpy as np


def unit(x, eps=1e-12):
    values = np.asarray(x)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.maximum(norms, eps)


def unit_float32(x):
    return unit(np.asarray(x, dtype=np.float32))


def normalize_rows(values, eps=1e-12):
    return unit(np.asarray(values, dtype=np.float32), np.float32(eps)).astype(np.float32, copy=False)


def unit_evidence(x):
    return unit(x, 1e-8)


def cls_norms(values, backend, *, zero_is_invalid=False):
    """Validate a matrix of raw CLS features before normalization or reuse."""
    if not np.isfinite(values).all():
        raise ValueError(f"{backend} returned invalid CLS features")
    norms = np.linalg.norm(values, axis=1)
    if not np.isfinite(norms).all():
        raise ValueError(f"{backend} returned invalid CLS features")
    if (norms <= 1e-12).any():
        reason = "invalid" if zero_is_invalid else "zero"
        raise ValueError(f"{backend} returned {reason} CLS features")
    return norms
