"""Explicit per-release snapshots over shared, encoder-bound review features."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path

import numpy as np

from . import dinov3_learning as learning
from system.dinov3.dual_evidence import TGEF_RECIPE


def supported(payload):
    return learning._candidate_mode(payload) and payload.get("inference_recipe") == TGEF_RECIPE


def _key(payload):
    return learning._candidate_key(payload) + ":" + payload["checkpoint_sha256"]


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def _settings(conn, payload):
    row = conn.execute("SELECT settings, digest FROM tgef_adaptations WHERE model=?",
                       (_key(payload),)).fetchone()
    if row:
        return json.loads(row["settings"]), row["digest"]
    return {}, ""


def _revision(records, key):
    h = hashlib.sha256(key.encode())
    for sid, (name, camera, sequence, vector) in sorted(records.items()):
        h.update(json.dumps([sid, name, camera, sequence], ensure_ascii=False).encode())
        h.update(vector.tobytes())
    return h.hexdigest()


def status(conn, payload, records, by_source, include_species=False):
    saved, digest = _settings(conn, payload)
    key = _key(payload)
    source = saved.get("source", "")
    revision = _revision(records, key)
    scoped = {path: _revision(items, key) for path, items in by_source.items()}
    current = scoped.get(source) if source else revision
    revision = _digest(json.dumps([revision, scoped, digest], sort_keys=True).encode())
    result = dict(active=bool(saved), stale=bool(saved and saved['samples'] != current),
                positive_species=saved.get('positive_species', []),
                negative_species=saved.get('negative_species', []),
                positive_count=saved.get('positive_count', 0),
                negative_count=saved.get('negative_count', 0),
                profile=saved.get('profile', 'standard'),
                source=source, revision=revision)
    if include_species:
        result["sources"] = [
            dict(path=path, species_counts=dict(Counter(r[0] for r in items.values())))
            for path, items in sorted(by_source.items()) if items
        ]
    return result


def _events(records, positive, negative):
    # Group frames within a camera/event, never average across species.
    groups = defaultdict(list)
    for sid, (species, camera, sequence, vector) in sorted(records.items()):
        if species in positive or species in negative:
            groups[species, camera, sequence].append(vector.astype(float))
    missing = (positive | negative) - {g[0] for g in groups}
    if missing:
        raise ValueError("以下物种没有可用的确认样本：" + "、".join(sorted(missing)))
    pos, labels, cameras, neg = [], [], [], []
    for (name, camera, _), vectors in groups.items():
        vector = np.mean(vectors, axis=0)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm <= 1e-10:
            raise ValueError("本地样本特征异常，请检查标注。")
        if name in positive:
            pos.append(vector/norm)
            labels.append(name)
            cameras.append("local:" + _digest(camera.encode()))
        else:
            neg.append(vector/norm)
    return np.stack(pos), labels, cameras, np.asarray(neg).reshape(-1, 768)


def _read_for_apply(conn, payload, request):
    by_source = {}
    records = learning.candidate_records(conn, payload, by_source=by_source)
    if status(conn, payload, records, by_source)["revision"] != request.revision:
        raise RuntimeError("确认样本或适配设置已变更，请刷新后重新应用。")
    if request.enabled and conn.execute(
            "SELECT 1 FROM samples WHERE model=? AND applied=0 LIMIT 1",
            (learning._candidate_key(payload),)).fetchone():
        raise RuntimeError("还有确认样本待处理，请等待本地学习完成。")
    if request.enabled and request.source:
        if not by_source.get(request.source):
            raise ValueError("选择的调查目录没有可用样本。")
        return by_source[request.source]
    return records


def configure(request):
    from system.dinov3.runtime import load_manifest_checkpoint, read_manifest
    from system.dinov3.tgef_local import fit_delta, restore

    path = Path(request.classification_model_path).expanduser().resolve()
    payload = read_manifest(path)
    if not supported(payload):
        raise ValueError("此模型不支持 TGEF 本地适配。")
    learning.prepare_shared_learning(path, payload)
    if request.enabled:
        base = load_manifest_checkpoint(path, payload)
        positive = {s.strip() for s in request.positive_species}
        negative = {s.strip() for s in request.negative_species}
        if not positive or any(s.casefold() in learning._UNKNOWN_FOLDED for s in positive | negative):
            raise ValueError("请选择有效的物种名称和至少一个正例物种。")
        if positive & negative or negative.intersection(base.classes):
            raise ValueError("负例只能选择不在基础名录和正例中的物种。")
        with closing(learning._connect()) as conn:
            conn.execute("BEGIN")
            records = _read_for_apply(conn, payload, request)
        pos, labels, cameras, neg = _events(records, positive, negative)
        # Fit and verify before acquiring the publication lock. Always start from
        # the verified release so a correction/re-apply never appends twice.
        delta = fit_delta(base, pos, labels, cameras, neg)
        restore(base, delta, request.profile)
        settings = dict(profile=request.profile, source=request.source, positive_species=sorted(positive),
                        negative_species=sorted(negative), positive_count=len(pos),
                        negative_count=len(neg), samples=_revision(records, _key(payload)))
        serialized = json.dumps(settings, ensure_ascii=False, sort_keys=True)
        digest = _digest(serialized.encode()+delta)
    with learning._write_lock() as conn:
        if read_manifest(path) != payload:
            raise RuntimeError("基础模型已变更，请刷新后重新应用。")
        _read_for_apply(conn, payload, request)
        if request.enabled:
            conn.execute("INSERT OR REPLACE INTO tgef_adaptations VALUES(?,?,?,?)",
                         (_key(payload), serialized, digest, delta))
        else:
            conn.execute("DELETE FROM tgef_adaptations WHERE model=?", (_key(payload),))
    return learning.learning_status(path, include_species=True)


def snapshot_id(payload):
    if not supported(payload):
        return ""
    with closing(learning._connect()) as conn:
        return _settings(conn, payload)[1]


def resolve(base, payload):
    """A loaded job keeps its own immutable model even if settings change."""
    if not supported(payload):
        return base, ""
    with closing(learning._connect()) as conn:
        row = conn.execute("SELECT * FROM tgef_adaptations WHERE model=?", (_key(payload),)).fetchone()
    if not row:
        return base, ""
    if _digest(row["settings"].encode()+row["delta"]) != row["digest"]:
        raise ValueError("本地 TGEF 模型校验失败，请在设置中关闭或重新应用本地适配。")
    from system.dinov3.tgef_local import restore
    model = restore(base, row["delta"], json.loads(row["settings"])['profile'])
    return model, row['digest']
