"""Frozen global DINOv3 head and causal event inference for the C1 model."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .vectors import unit_evidence as _unit

from .context import FastCausalHistoryIndex, adapt_with_history, parse_capture_time
from .encoder import FEATURE_DIM

RECIPE = "dual_evidence_c1"
TGEF_RECIPE = "tgef"
FROZEN_RECIPES = (RECIPE, TGEF_RECIPE)
GEOMETRY_WEIGHTS = np.array([0.45, 0.30, 0.12], dtype=np.float64)
GEOMETRY_WEIGHTS /= GEOMETRY_WEIGHTS.sum()


def crop_sharpness(crop, *, array_color="rgb"):
    from ..dino.preprocess import _as_rgb_image

    gray = np.asarray(_as_rgb_image(crop, array_color=array_color).resize((80, 80)).convert("L"),
                      dtype=np.float32)
    return max(float(np.abs(np.diff(gray, axis=0)).mean() +
                     np.abs(np.diff(gray, axis=1)).mean()), 1e-4)


def _standard(x, scale):
    return (x - scale[0]) / scale[1]


def _selected_frames(raw, cameras, sequences, contents, capture_times, event_ids, frame_order,
                     history_eligible, known_bounds=None, *, completeness=None,
                     qualities=None, bank_sharp_median=None):
    from .evidence import representative_rows
    tracks = defaultdict(list)
    event_times = defaultdict(list)
    times = [parse_capture_time(value) for value in capture_times]
    for i, (camera, sequence, event) in enumerate(zip(cameras, sequences, event_ids, strict=True)):
        tracks[camera, sequence].append(i)
        if times[i] is not None:
            event_times[camera, event].append(times[i])
    event_bounds = {key: (min(values), max(values)) for key, values in event_times.items()}

    if known_bounds:
        event_bounds.update({
            key: tuple(parse_capture_time(value) for value in bounds)
            for key, bounds in known_bounds.items()
        })

    def sort_key(i):
        return (times[i].timestamp() if times[i] is not None else float("-inf"),
                frame_order[i], str(contents[i]), raw[i].tobytes())

    take = []
    members = []
    history_records = []
    candidates = []
    for key in sorted(tracks):
        members.append(tracks[key])
        ordered = sorted(tracks[key], key=sort_key)
        unique = {}
        for i in ordered:
            identity = contents[i] if contents[i] is not None else i
            unique.setdefault(identity, i)
        rows = list(unique.values())
        selected = []
        for i in representative_rows(rows, completeness, qualities, bank_sharp_median):
            camera, event = cameras[i], event_ids[i]
            start, end = event_bounds.get((camera, event), (None, None))
            if times[i] is None or not history_eligible[i]:
                start = end = None
            if end is not None:
                candidates.append(len(history_records))
            selected.append(i)
            history_records.append(dict(camera_id=camera, seq_id=event, datetime=start,
                                        history_completed_at=end, image_id=contents[i]))
        take.append(selected)
    return members, take, history_records, candidates


def frozen_classes(arrays):
    """Validate the label inventory identically for status and inference."""
    classes = np.asarray(arrays["classes"])
    if (classes.ndim != 1 or classes.dtype.kind != "U" or len(classes) < 2
            or len(set(classes)) != len(classes) or any(not name.strip() for name in classes)):
        raise ValueError("Invalid class inventory")
    return classes


class FrozenEventModel:
    """Common reference bank, sequence pooling and decision for frozen heads."""

    dimension = FEATURE_DIM
    bank_dtype = np.float32

    @classmethod
    def load(cls, path, encoder_sha256):
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["encoder_sha256"].item()) != encoder_sha256:
                raise ValueError("Checkpoint and encoder provenance differ")
            return cls(archive)

    def __init__(self, arrays):
        self.classes = frozen_classes(arrays)
        count = len(self.classes)
        self.bank_x = np.ascontiguousarray(arrays["bank_x"], dtype=self.bank_dtype)
        if (self.bank_x.ndim != 2 or self.bank_x.shape[1] != self.dimension
                or not np.isfinite(self.bank_x).all() or not len(self.bank_x)):
            raise ValueError("Invalid event reference bank")
        labels = np.asarray(arrays["bank_y"])
        if labels.shape != (len(self.bank_x),) or labels.dtype.kind not in "iu":
            raise ValueError("Invalid reference class indices")
        self.indices = [np.flatnonzero(labels == i) for i in range(count)]
        if any(not len(ix) for ix in self.indices) or sum(map(len, self.indices)) != len(labels):
            raise ValueError("Reference bank must cover all classes")
        self.threshold = float(np.asarray(arrays["threshold"]).item())
        self.bank_sharp_median = float(np.asarray(arrays["bank_sharp_median"]).item())
        if not np.isfinite(self.threshold) or not 0 < self.bank_sharp_median < np.inf:
            raise ValueError("Invalid threshold or bank sharpness median")
        self.coef = np.ascontiguousarray(arrays["coef"], dtype=np.float64)
        self.intercept = np.ascontiguousarray(arrays["intercept"], dtype=np.float64)
        if (self.coef.shape != (count, self.dimension) or self.intercept.shape != (count,)
                or not np.isfinite(self.coef).all() or not np.isfinite(self.intercept).all()):
            raise ValueError("Invalid event classifier")

    def accept_events(self, events, logits, score, evidence):
        return score >= self.threshold

    def predict(self, raw, cameras, sequences, *, contents, sharpness, capture_times,
                event_ids, frame_order, history_eligible, evidence_weights=None):
        count = len(raw)
        qualities = np.asarray(sharpness, dtype=np.float32)
        if qualities.shape != (count,) or not np.isfinite(qualities).all() or np.any(qualities < 0):
            raise ValueError("Each crop requires a finite nonnegative sharpness measurement")
        inputs = [list(values) if values is not None else list(default) for values, default in (
            (cameras, ()), (sequences, ()), (contents, [None] * count),
            (capture_times, [None] * count), (event_ids, sequences),
            (frame_order, range(count) if contents is None else [""] * count), (history_eligible, [True] * count),
        )]
        if any(len(values) != count for values in inputs):
            raise ValueError("Crop metadata length does not match its features")
        cameras, sequences, contents, capture_times, event_ids, frame_order, history_eligible = inputs
        pooled, owner = pool_events(raw, qualities, self.bank_sharp_median, cameras, sequences,
                                    contents, capture_times, event_ids, frame_order, history_eligible,
                                    evidence_weights=evidence_weights)
        logits, score, evidence = self.event_scores(pooled)
        fused = logits[owner]
        accepted = self.accept_events(pooled, logits, score, evidence)[owner]
        return dict(predictions=self.classes[fused.argmax(axis=1)], accepted=accepted,
                    known_score=score[owner], threshold=self.threshold, fused_scores=fused,
                    ridge_scores=fused, within_scores=np.zeros_like(fused), gate_mode="sequence",
                    sequence_accepted=accepted, **{key: value[owner] for key, value in evidence.items()})


class DualEvidenceModel(FrozenEventModel):
    inference_recipe = RECIPE
    gate = "product"

    def __init__(self, arrays):
        super().__init__(arrays)
        count = len(self.classes)
        for name, shape, dtype in (
            ("bases", (count,), np.float32), ("centers", (count, self.dimension), np.float32),
            ("geom_scale", (2, 3), np.float32), ("ml_scale", (2,), np.float64),
            ("geo_scale", (2,), np.float64),
        ):
            value = np.ascontiguousarray(arrays[name], dtype=dtype)
            if value.shape != shape or not np.isfinite(value).all() or (name.endswith("_scale") and
                                                                       np.any(value[1] <= 0)):
                raise ValueError(f"Invalid C1 {name}")
            setattr(self, name, value)
        if not 0 <= self.threshold <= 1:
            raise ValueError("Invalid C1 threshold")

    def logits(self, events):
        return events @ self.coef.T + self.intercept

    def geometry(self, events):
        # A fixed-height block keeps the float32 accumulation path identical
        # for singleton and batched requests.
        values = []
        for start in range(0, len(events), 64):
            rows = events[start:start + 64]
            block = np.zeros((64, self.dimension), dtype=np.float32)
            block[:len(rows)] = rows
            sim = (block @ self.bank_x.T)[:len(rows)]
            near_count = min(3, sim.shape[1])
            near = np.partition(sim, -near_count, axis=1)[:, -near_count:].mean(1)
            local = []
            for ix in self.indices:
                k = min(2, len(ix))
                local.append(np.partition(sim[:, ix], -k, axis=1)[:, -k:].mean(1))
            relative = -np.log(np.maximum(1.0 - np.stack(local, axis=1), 1e-4) /
                               np.maximum(1.0 - self.bases, 1e-4))
            centers = (block @ self.centers.T)[:len(rows)].max(1)
            values.append(np.column_stack((relative.max(1), near, centers)))
        return np.concatenate(values)

    def score(self, events):
        # Each event has its own dot-products and softmax normalization.
        logits = np.einsum("nd,kd->nk", events, self.coef) + self.intercept
        top = logits.max(axis=1)
        q = 1.0 / np.exp(logits - top[:, None]).sum(axis=1)
        geo = (_standard(self.geometry(events), self.geom_scale) * GEOMETRY_WEIGHTS).sum(axis=1)
        evidence = 0.5 * (_standard(top, self.ml_scale) + _standard(geo, self.geo_scale))
        p = 1.0 / (1.0 + np.exp(-np.clip(evidence, -700.0, 700.0)))
        return logits, p, q, p * q

    def event_scores(self, pooled):
        logits, p, q, score = self.score(pooled)
        return logits, score, dict(compatibility_evidence=p, discrimination_evidence=q)


def pool_events(raw, qualities, bank_sharp_median, cameras, sequences, contents, capture_times,
                event_ids, frame_order, history_eligible, *, known_bounds=None, evidence_weights=None):
    from .evidence import validate_evidence_weights
    if evidence_weights is not None:
        evidence_weights = validate_evidence_weights(evidence_weights, len(raw))
    members, take, history_records, candidates = _selected_frames(
        raw, cameras, sequences, contents, capture_times, event_ids, frame_order, history_eligible,
        known_bounds, completeness=evidence_weights, qualities=qualities, bank_sharp_median=bank_sharp_median)
    chosen = np.concatenate(take)
    adapted = adapt_with_history(_unit(raw[chosen]), FastCausalHistoryIndex(
        history_records, candidate_indices=candidates, completion_key="history_completed_at",
    ).build())
    weights = 0.5 + 0.5 * np.clip(qualities[chosen] / bank_sharp_median, 0.25, 2.5)
    if evidence_weights is not None:
        weights = weights * evidence_weights[chosen].astype(weights.dtype)
    pooled, start = [], 0
    owner = np.empty(len(raw), dtype=np.intp)
    for event, (group, selected) in enumerate(zip(members, take)):
        end = start + len(selected)
        pooled.append(_unit((adapted[start:end] * weights[start:end, None]).sum(axis=0)))
        owner[group] = event
        start = end
    return np.stack(pooled), owner
