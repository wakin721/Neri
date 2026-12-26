"""Fit and restore a TGEF head from confirmed local events without changing the release."""
from __future__ import annotations

from io import BytesIO
import warnings

import numpy as np

from .tgef import TGEFModel, density_mask


class LocalGate:
    """A local veto cannot turn a rejected event into an accepted one."""

    def __init__(self, positives, labels, negatives, profile):
        if profile not in ("standard", "strict"):
            raise ValueError("未知的本地核验模式。")
        self.profile = profile
        self.positives = positives
        self.labels = labels
        self.negatives = negatives

    def suggestions(self):
        # Only expose confirmations selected for this survey, never a veto label.
        return [(str(label), i, vector)
                for i, (label, vector) in enumerate(zip(self.labels, self.positives))]

    def accept(self, events, predicted, confidence):
        accepted = np.zeros(len(events), dtype=bool)
        strict = self.profile == "strict"
        batch = max(1, min(64, 1_000_000 // max(len(self.positives), len(self.negatives))))
        for start in range(0, len(events), batch):
            sl = slice(start, start + batch)
            x = events[sl]
            similarities = x @ self.positives.T
            best = similarities.max(axis=1)
            winner = self.labels[similarities.argmax(axis=1)]
            # A cross-species tie is not unambiguous local support.
            conflict = ((similarities == best[:, None]) & (self.labels != winner[:, None])).any(1)
            ok = (winner == predicted[sl]) & ~conflict
            if len(self.negatives):
                nearest_negative = (x @ self.negatives.T).max(axis=1)
                ok &= best - nearest_negative >= (.15 if strict else .05)
            if strict:
                ok &= confidence[sl] >= 1.0 / (1.0 + np.exp(-1.0))
            accepted[sl] = ok
        return accepted


def fit_delta(base, positives, labels, cameras, negatives):
    """Serialize only local data, the updated classifier and its density mask."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    labels = np.asarray(labels)
    if not len(labels) or len(labels) != len(positives) or len(labels) != len(cameras):
        raise ValueError("需要有效的本地正样本。")
    # Keep existing IDs stable, including when a new label sorts before the old names.
    names = np.array([*base.classes, *sorted(set(labels) - set(base.classes))])
    bank = np.vstack((base.bank_x, positives))
    target = np.concatenate((base.classes[base.bank_y], labels))
    with threadpool_limits(3), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            clf = LogisticRegression(C=5., class_weight="balanced", max_iter=1000,
                                     random_state=20261212, solver="lbfgs").fit(bank, target)
        except ConvergenceWarning as exc:
            raise ValueError("当地样本拟合未收敛，请复核样本后重试。") from exc
        coef, intercept = clf.coef_, clf.intercept_
        if len(clf.classes_) == 2:
            # sklearn represents a binary log-odds model with a single coefficient.
            coef = np.vstack((np.zeros_like(coef), coef))
            intercept = np.r_[0., intercept]
        order = np.searchsorted(clf.classes_, names)
        mask = density_mask(bank, target)
    output = BytesIO()
    np.savez(output, classes=names, coef=coef[order], intercept=intercept[order],
             trust_keep=mask, positives=positives, labels=labels,
             cameras=np.asarray(cameras), negatives=negatives)
    return output.getvalue()


def restore(base, blob, profile, *, use_local_gate=True):
    with np.load(BytesIO(blob), allow_pickle=False) as data:
        names, labels = data["classes"], data["labels"]
        x, neg = data["positives"], data["negatives"]
        if (not np.array_equal(names[:len(base.classes)], base.classes)
                or x.shape != (len(labels), base.dimension) or not len(x)
                or neg.ndim != 2 or neg.shape[1] != base.dimension or not np.isfinite(neg).all()):
            raise ValueError("本地模型与当前 TGEF 基础版本不匹配。")
        lookup = {name: i for i, name in enumerate(names)}
        arrays = dict(classes=names, coef=data["coef"], intercept=data["intercept"],
                      bank_x=np.vstack((base.bank_x, x)), trust_keep=data["trust_keep"],
                      bank_y=np.r_[base.bank_y, [lookup[name] for name in labels]],
                      threshold=base.threshold, bank_sharp_median=base.bank_sharp_median,
                      tgef_scales=base.scales)
        model = TGEFModel(arrays)
        if use_local_gate:
            model.local_gate = LocalGate(x, labels, neg, profile)
        else:
            # Keep suggestions tied to this exact fit without applying a veto.
            model.local_suggestions = [(str(label), i, vector)
                                       for i, (label, vector) in enumerate(zip(labels, x))]
        if base.screened_policy is not None:
            model.screened_policy = base.screened_policy
            model.screened = base.screened_policy.bind(model, data["cameras"].tolist())
    return model
