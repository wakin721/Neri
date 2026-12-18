"""Self-contained screened decision policy for Split-1 TGEF-60 checkpoints."""
from __future__ import annotations

import numpy as np
from scipy.special import logit


SCREENED_VERSION = "tgef-screened-v1"

_OLD_FIELDS = ("cross", "margin", "prob", "risk", "burst", "confusion")
_NEW_FIELDS = ("cross", "same", "maximum", "risk")
_CHUNK = 64
_GEOMETRY_CHUNK = 256


def _scalar(archive, name):
    if name not in archive:
        raise ValueError(f"Missing screened checkpoint array: {name}")
    value = np.asarray(archive[name])
    if value.size != 1:
        raise ValueError(f"Expected scalar screened checkpoint array: {name}")
    return value.item()


def _float_array(archive, name, shape):
    if name not in archive:
        raise ValueError(f"Missing screened checkpoint array: {name}")
    value = np.ascontiguousarray(archive[name], dtype=np.float64)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"Invalid screened checkpoint array: {name}")
    return value


def _bool_array(archive, name, shape):
    if name not in archive:
        raise ValueError(f"Missing screened checkpoint array: {name}")
    value = np.ascontiguousarray(archive[name], dtype=bool)
    if value.shape != shape:
        raise ValueError(f"Invalid screened checkpoint array: {name}")
    return value


def _index_array(archive, name, length, class_count):
    if name not in archive:
        raise ValueError(f"Missing screened checkpoint array: {name}")
    raw = np.asarray(archive[name])
    if raw.shape != (length,) or raw.dtype.kind not in "iu":
        raise ValueError(f"Invalid screened checkpoint array: {name}")
    if len(raw) and (np.any(raw < -1) or np.any(raw >= class_count)):
        raise ValueError(f"Invalid screened checkpoint array: {name}")
    value = np.ascontiguousarray(raw, dtype=np.int32)
    return value


def _top_mean(values):
    count = min(3, values.shape[1])
    return np.sort(values, axis=1)[:, -count:].mean(axis=1)


class _ClassState:
    __slots__ = ("train", "site_groups", "center", "baseline_center",
                 "baseline_spread", "count", "camcount")

    def __init__(self, train, sites):
        self.train = np.ascontiguousarray(train, dtype=np.float64)
        distinct, inverse = np.unique(sites, return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        sizes = np.bincount(inverse, minlength=len(distinct))
        ends = np.cumsum(sizes)[:-1]
        self.site_groups = tuple(np.split(order, ends)) if len(ends) else (order,)
        center = self.train.mean(axis=0)
        norm = np.linalg.norm(center)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Invalid class centroid for screened TGEF policy")
        self.center = center / norm
        if len(distinct) > 1:
            nearest = np.empty(len(self.train), dtype=np.float64)
            for start in range(0, len(self.train), _GEOMETRY_CHUNK):
                stop = min(start + _GEOMETRY_CHUNK, len(self.train))
                block = self.train[start:stop] @ self.train.T
                block[sites[start:stop, None] == sites[None, :]] = -np.inf
                nearest[start:stop] = block.max(axis=1)
            self.baseline_center = float(np.median(nearest))
            self.baseline_spread = max(
                .05, 1.4826 * float(np.median(np.abs(nearest - self.baseline_center))))
        else:
            self.baseline_center = .65
            self.baseline_spread = .1
        self.count = np.log(len(self.train))
        self.camcount = np.log(len(distinct))


class _BoundScreenedPolicy:
    __slots__ = ("_policy", "_states", "_risk", "_confusion", "_confirmed_site", "_new",
                 "_counts", "_camcounts")

    def __init__(self, policy, states):
        class_count = len(states)
        self._policy = policy
        self._states = tuple(states)
        self._risk = np.zeros(class_count, dtype=np.float64)
        self._confusion = np.zeros(class_count, dtype=np.float64)
        self._confirmed_site = np.zeros(class_count, dtype=bool)
        self._new = np.ones(class_count, dtype=bool)
        base_count = policy.class_count
        self._risk[:base_count] = policy._risk
        self._confusion[:base_count] = policy._confusion
        self._confirmed_site[:base_count] = policy._confirmed_site
        self._new[:base_count] = policy._new
        self._counts = np.array([state.count for state in states], dtype=np.float64)
        self._camcounts = np.array([state.camcount for state in states], dtype=np.float64)

    def accept(self, events, logits, evidence):
        policy = self._policy
        events = np.asarray(events, dtype=np.float64)
        logits = np.asarray(logits, dtype=np.float64)
        class_count = len(self._states)
        if events.ndim != 2 or events.shape[1] != policy.dimension:
            raise ValueError("Invalid events for screened TGEF policy")
        if logits.shape != (len(events), class_count):
            raise ValueError("Invalid logits for screened TGEF policy")
        if "trust_score" not in evidence or "discrimination_evidence" not in evidence:
            raise ValueError("Incomplete evidence for screened TGEF policy")
        trust_score = np.asarray(evidence["trust_score"], dtype=np.float64)
        confidence = np.asarray(evidence["discrimination_evidence"], dtype=np.float64)
        if trust_score.shape != (len(events),) or confidence.shape != (len(events),):
            raise ValueError("Invalid evidence for screened TGEF policy")
        if not len(events):
            return np.zeros(0, dtype=bool)

        accepted = np.empty(len(events), dtype=bool)
        base_count = policy.class_count
        for start in range(0, len(events), _CHUNK):
            stop = min(start + _CHUNK, len(events))
            block_events = events[start:stop]
            block_logits = logits[start:stop]
            size = stop - start
            winner = block_logits.argmax(axis=1)
            top = np.partition(block_logits, -2, axis=1)[:, -2:]
            margin = top[:, 1] - top[:, 0]
            maximum = top[:, 1]
            prob = logit(np.clip(confidence[start:stop], 1e-12, 1 - 1e-12))
            trust = np.log(np.maximum(trust_score[start:stop], 1e-12))
            verify_similarity = block_events @ policy._verify_x.T
            cross = np.empty(size, dtype=np.float64)
            same = np.empty(size, dtype=np.float64)
            center = np.empty(size, dtype=np.float64)
            relative = np.empty(size, dtype=np.float64)
            verifier = np.empty(size, dtype=np.float64)
            confirmed = np.empty(size, dtype=np.float64)
            distance = np.empty(size, dtype=np.float64)
            for label in np.unique(winner):
                label = int(label)
                rows = np.flatnonzero(winner == label)
                state = self._states[label]
                similarity = block_events[rows] @ state.train.T
                same[rows] = similarity.max(axis=1)
                per_site = np.column_stack(
                    [similarity[:, group].max(axis=1) for group in state.site_groups])
                cross[rows] = np.sort(per_site, axis=1)[:, -2:].mean(axis=1)
                center[rows] = block_events[rows] @ state.center
                relative[rows] = ((same[rows] - state.baseline_center)
                                  / state.baseline_spread)
                if label < base_count and policy._verify_valid[label]:
                    verifier[rows] = (block_events[rows] @ policy._verify_coef[label]
                                      + policy._verify_intercept[label])
                else:
                    verifier[rows] = 0.
                if label < base_count and len(policy._positive[label]):
                    block_verify = verify_similarity[rows]
                    positive = _top_mean(block_verify[:, policy._positive[label]])
                    rival = _top_mean(block_verify[:, policy._rival[label]])
                    distance[rows] = positive - rival
                    if len(policy._hits[label]):
                        confirmed[rows] = _top_mean(block_verify[:, policy._hits[label]])
                    else:
                        confirmed[rows] = 0.
                else:
                    distance[rows] = 0.
                    confirmed[rows] = 0.

            risk = self._risk[winner]
            confusion = self._confusion[winner]
            count = self._counts[winner]
            camcount = self._camcounts[winner]
            burst = np.maximum(count - camcount - 2, 0)
            new = self._new[winner]
            fields = {
                "cross": cross, "same": same, "center": center,
                "margin": margin, "maximum": maximum, "prob": prob,
                "risk": risk, "burst": burst, "confusion": confusion,
            }
            old_score = np.zeros(size, dtype=np.float64)
            for name, weight in zip(_OLD_FIELDS, policy._old_weights):
                old_score = old_score + weight * fields[name]
            new_score = np.zeros(size, dtype=np.float64)
            for name, weight in zip(_NEW_FIELDS, policy._new_weights):
                new_score = new_score + weight * fields[name]
            initial = np.where(
                new, new_score >= policy._new_cut, old_score >= policy._old_cut)

            verifier = np.clip(verifier, -2., 2.)
            relative = np.clip(relative, -3., 2.)
            gate_score = (cross + .03 * margin + .02 * prob
                          - .04 * risk - .05 * burst)
            strength = prob + 4 * trust + .6 * relative + .3 * verifier
            old = ~new & self._confirmed_site[winner]
            high = old & (gate_score > .70) & (risk < 1.2)
            supported = (verifier > 0) & (margin > 2.)
            corroborated = (.5 * (cross + confirmed)
                            + .02 * (prob + margin)
                            + .15 * distance
                            + .02 * verifier
                            - .06 * risk
                            - .04 * burst)
            checked = (old
                       & ((verifier > 0) | (distance > .05))
                       & (confusion <= .05)
                       & (cross > .47))
            novel_class = new & (camcount >= np.log(3.))
            multi = (~new
                     & (camcount >= np.log(6))
                     & (gate_score > .58)
                     & (verifier > .5)
                     & (margin > 1.))
            label_check = multi | (high & supported & (distance > -.05))
            agreed = checked & (((corroborated > .64) & (margin > 1.))
                                | ((corroborated > .57) & (margin > 2.)))
            branch = (novel_class
                      & ((center + .04 * prob) > .50)
                      & (margin > .5))
            safety = (confusion < .20) | (distance > 0.)
            screened = ((high & (strength > 3.1))
                        | (label_check & safety)
                        | agreed)
            novel = branch & (center > .58)
            accepted[start:stop] = initial | screened | novel
        return accepted


class ScreenedPolicy:
    """Frozen calibration arrays and bindings for the screened TGEF-60 policy."""

    def __init__(self, archive):
        if "screened_version" not in archive:
            raise ValueError("Missing screened_version checkpoint identifier")
        version = _scalar(archive, "screened_version")
        if isinstance(version, bytes):
            version = version.decode("utf-8")
        if not str(version):
            raise ValueError("Empty screened_version checkpoint identifier")
        self.version = str(version)

        classes = np.asarray(archive["classes"])
        if (classes.ndim != 1 or classes.dtype.kind != "U"
                or len(classes) < 2 or len(set(classes.tolist())) != len(classes)):
            raise ValueError("Invalid base classes for screened TGEF policy")
        self._base_classes = np.ascontiguousarray(classes)
        self.class_count = len(classes)
        bank_x = np.asarray(archive["bank_x"])
        if bank_x.ndim != 2 or bank_x.shape[1] < 1:
            raise ValueError("Invalid base bank for screened TGEF policy")
        self.dimension = bank_x.shape[1]
        base_bank_size = len(bank_x)
        if "screened_bank_cameras" not in archive:
            raise ValueError("Missing screened checkpoint array: screened_bank_cameras")
        raw_cameras = np.asarray(archive["screened_bank_cameras"])
        if raw_cameras.shape != (base_bank_size,) or raw_cameras.dtype.kind not in "iu":
            raise ValueError("Invalid screened checkpoint array: screened_bank_cameras")
        self._base_cameras = np.ascontiguousarray(raw_cameras, dtype=np.int64)
        self._new = _bool_array(archive, "screened_new", (self.class_count,))

        if "screened_verify_x" not in archive:
            raise ValueError("Missing screened checkpoint array: screened_verify_x")
        verify_x = np.ascontiguousarray(
            archive["screened_verify_x"], dtype=np.float64)
        if not np.isfinite(verify_x).all():
            raise ValueError("Invalid screened checkpoint array: screened_verify_x")
        if verify_x.ndim != 2 or verify_x.shape[0] < 1 or verify_x.shape[1] != self.dimension:
            raise ValueError("Invalid screened checkpoint array: screened_verify_x")
        self._verify_x = verify_x
        verify_size = len(verify_x)
        self._truth = _index_array(
            archive, "screened_verify_truth", verify_size, self.class_count)
        self._hit = _index_array(
            archive, "screened_verify_hit", verify_size, self.class_count)
        if np.any((self._hit >= 0) & (self._hit != self._truth)):
            raise ValueError("Invalid screened checkpoint array: screened_verify_hit")
        self._verify_coef = _float_array(
            archive, "screened_verify_coef", (self.class_count, self.dimension))
        self._verify_intercept = _float_array(
            archive, "screened_verify_intercept", (self.class_count,))
        self._verify_valid = _bool_array(
            archive, "screened_verify_valid", (self.class_count,))
        self._confirmed_site = _bool_array(
            archive, "screened_confirmed", (self.class_count,))
        self._risk = _float_array(archive, "screened_risk", (self.class_count,))
        self._confusion = _float_array(
            archive, "screened_confusion", (self.class_count,))
        self._old_weights = _float_array(
            archive, "screened_old_weights", (len(_OLD_FIELDS),))
        self._new_weights = _float_array(
            archive, "screened_new_weights", (len(_NEW_FIELDS),))
        self._old_cut = float(_scalar(archive, "screened_old_cut"))
        self._new_cut = float(_scalar(archive, "screened_new_cut"))
        if not np.isfinite([self._old_cut, self._new_cut]).all():
            raise ValueError("Invalid screened rule cutoff")

        self._positive = tuple(
            np.flatnonzero(self._truth == label) for label in range(self.class_count))
        self._rival = tuple(
            np.flatnonzero(self._truth != label) for label in range(self.class_count))
        self._hits = tuple(
            np.flatnonzero(self._hit == label) for label in range(self.class_count))

    def bind(self, model, local_cameras):
        local_cameras = list(local_cameras)
        if any(not isinstance(value, (str, np.str_)) for value in local_cameras):
            raise ValueError("Local cameras must be strings")
        bank_x = np.ascontiguousarray(model.bank_x, dtype=np.float64)
        if bank_x.ndim != 2 or bank_x.shape[1] != self.dimension:
            raise ValueError("TGEF bank differs from screened policy dimension")
        base_size = len(self._base_cameras)
        if len(bank_x) != base_size + len(local_cameras):
            raise ValueError("Local camera count does not match appended reference samples")
        classes = np.asarray(model.classes)
        if (classes.ndim != 1 or len(classes) < self.class_count
                or not np.array_equal(classes[:self.class_count], self._base_classes)):
            raise ValueError("TGEF class inventory differs from screened policy base")
        indices = []
        for rows in model.indices:
            rows = np.ascontiguousarray(rows, dtype=np.intp)
            if rows.ndim != 1 or not len(rows) or rows.min() < 0 or rows.max() >= len(bank_x):
                raise ValueError("Invalid TGEF class indices for screened policy")
            indices.append(rows)
        if len(indices) != len(classes) or sum(map(len, indices)) != len(bank_x):
            raise ValueError("TGEF class indices do not cover the reference bank")
        if np.unique(np.concatenate(indices)).size != len(bank_x):
            raise ValueError("TGEF class indices overlap")

        if local_cameras:
            base_cameras = self._base_cameras
            next_id = int(base_cameras.max()) + 1 if len(base_cameras) else 0
            local_ids = np.empty(len(local_cameras), dtype=np.int64)
            mapping = {}
            for position, value in enumerate(local_cameras):
                key = str(value)
                if key not in mapping:
                    mapping[key] = next_id
                    next_id += 1
                local_ids[position] = mapping[key]
            cameras = np.concatenate((base_cameras, local_ids))
        else:
            cameras = self._base_cameras

        states = []
        for rows in indices:
            states.append(_ClassState(bank_x[rows], cameras[rows]))
        return _BoundScreenedPolicy(self, states)
