"""TGEF event score, with optional screened and local decision gates."""
from __future__ import annotations

import numpy as np

from .dual_evidence import FrozenEventModel, TGEF_RECIPE, _standard


def density_mask(bank, labels):
    """Keep the densest 90% per class, including ties and all small classes."""
    keep = np.ones(len(bank), dtype=bool)
    for label in np.unique(labels):
        ix = np.flatnonzero(labels == label)
        if len(ix) < 10:
            continue
        x = bank[ix]
        # Bound temporary storage even for a very common local species.
        radius = np.empty(len(ix))
        for start in range(0, len(ix), 256):
            block = slice(start, start + 256)
            distance = np.sqrt(np.maximum(2.0 - 2.0 * (x[block] @ x.T), 0.0))
            np.fill_diagonal(distance[:, start:], 0.0)
            radius[block] = np.partition(distance, 9, axis=1)[:, 9]
        keep[ix] = radius <= np.sort(radius)[int(np.ceil(0.9 * len(ix))) - 1]
    return keep


class TGEFModel(FrozenEventModel):
    inference_recipe = TGEF_RECIPE
    gate = "tgef"
    bank_dtype = np.float64

    def __init__(self, arrays):
        super().__init__(arrays)
        self.bank_y = np.asarray(arrays["bank_y"], dtype=np.int64)
        keep = np.asarray(arrays["trust_keep"])
        if keep.dtype.kind != "b" or keep.shape != (len(self.bank_x),) or len(keep) < 3:
            raise ValueError("Invalid TGEF density mask")
        self.retained = [ix[keep[ix]] for ix in self.indices]
        if any(not len(ix) for ix in self.retained):
            raise ValueError("TGEF requires retained samples for every class")
        self.scales = np.asarray(arrays["tgef_scales"], dtype=np.float64)
        if (self.scales.shape != (3, 2) or not np.isfinite(self.scales).all()
                or np.any(self.scales[:, 1] < 1e-6)):
            raise ValueError("Invalid TGEF calibration")
        self.screened_policy = self.screened = self.local_gate = None
        if "screened_version" in arrays:
            from .tgef_screened import ScreenedPolicy
            self.screened_policy = ScreenedPolicy(arrays)
            self.screened = self.screened_policy.bind(self, [])

    def accept_events(self, events, logits, score, evidence):
        # Work on pooled events, before broadcasting one decision to all frames.
        accepted = score >= self.threshold
        if self.screened is not None:
            accepted = self.screened.accept(events, logits, evidence)
            evidence["screened_accepted"] = accepted
        if self.local_gate is not None:
            local = self.local_gate.accept(events, self.classes[logits.argmax(1)],
                                           evidence["discrimination_evidence"])
            evidence["local_accepted"] = local
            accepted = accepted & local
        return accepted

    def event_scores(self, events):
        from scipy.special import logit, logsumexp

        events = np.asarray(events, dtype=np.float64)
        logits = events @ self.coef.T + self.intercept
        predicted = logits.argmax(axis=1)
        q = np.exp(logits.max(axis=1) - logsumexp(logits, axis=1))
        trust = np.empty(len(events))
        near = np.empty(len(events))
        # Bound memory independently of job length. Only TrustScore uses the
        # density-filtered bank. The three nearest neighbours use every event.
        for start in range(0, len(events), 64):
            block = slice(start, start + 64)
            similarity = events[block] @ self.bank_x.T
            near[block] = np.partition(similarity, -3, axis=1)[:, -3:].mean(axis=1)
            maxima = np.column_stack([similarity[:, ix].max(axis=1) for ix in self.retained])
            distance = np.sqrt(np.maximum(2.0 - 2.0 * maxima, 0.0))
            winner = np.arange(len(distance)), predicted[block]
            positive = distance[winner]
            distance[winner] = np.inf
            negative = distance.min(axis=1)
            trust[block] = np.where((positive <= 1e-12) & (negative <= 1e-12),
                                    1.0, negative / np.maximum(positive, 1e-12))
        score = (_standard(np.log(np.maximum(trust, 1e-12)), self.scales[0])
                 + 0.3 * _standard(near, self.scales[1])
                 + 0.2 * _standard(logit(np.clip(q, 1e-12, 1 - 1e-12)), self.scales[2]))
        if not np.isfinite(score).all():
            raise ValueError("Non-finite TGEF score")
        return logits, score, dict(trust_score=trust, top3_cosine=near, discrimination_evidence=q)
