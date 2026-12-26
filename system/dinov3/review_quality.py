"""Small display-only diagnostics from crops already encoded for inference."""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np


def review_quality(features, sharpness, tracks):
    """Reduce cached embeddings to one cosine per crop, never decode media here."""
    metrics = [{} for _ in tracks]
    groups = defaultdict(list)
    for i, (identity, sharp) in enumerate(zip(tracks, sharpness, strict=True)):
        if sharp is not None and math.isfinite(sharp):
            # Some feature stores encode the night flag in the sign.
            metrics[i]["review_sharpness"] = round(abs(float(sharp)), 5)
        if identity:
            groups[identity].append(i)
    for indices in groups.values():
        if len(indices) < 2:
            continue
        rows = np.asarray(features[indices], dtype=np.float32)
        if rows.ndim != 2:
            continue
        norms = np.linalg.norm(rows, axis=1)
        valid = np.isfinite(norms) & (norms > 1e-12)
        if np.count_nonzero(valid) < 2:
            continue
        directions = rows[valid] / norms[valid, None]
        center = directions.mean(axis=0)
        length = float(np.linalg.norm(center))
        if length <= 1e-12:
            continue
        similarities = np.einsum("ij,j->i", directions, center / length)
        for offset, cosine in zip(np.flatnonzero(valid), similarities, strict=True):
            metrics[indices[offset]]["review_track_cosine"] = round(
                min(1.0, max(-1.0, float(cosine))), 6,
            )
    return metrics
