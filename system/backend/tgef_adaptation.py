"""Manual and automatically refitted snapshots, scoped to one TGEF release."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import threading

import numpy as np

from . import dinov3_learning as learning
from system.dinov3.dual_evidence import TGEF_RECIPE
from system.dinov3.detection_categories import category_from_label

AUTO_FULL = "auto_full"
OFF = "off"

_FIT_LOCKS = {}
_FIT_LOCKS_GUARD = threading.Lock()
_ACTIVE_FITS = threading.local()


def is_animal_label(name) -> bool:
    return (isinstance(name, str)
            and learning.usable_sample_name(name.strip())
            and not category_from_label(name)
            and name.strip() not in {"拒识", "噪声", "需人工校验", "未检测", "错误"})


def _animal_records(records):
    return {
        sid: sample for sid, sample in records.items()
        if is_animal_label(sample[0])
    }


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


def _mode(saved):
    if not saved:
        return AUTO_FULL
    return saved.get("mode", "manual")


def _revision(records, key):
    h = hashlib.sha256(key.encode())
    for sid, (name, camera, sequence, vector) in sorted(records.items()):
        h.update(json.dumps([sid, name, camera, sequence], ensure_ascii=False).encode())
        h.update(vector.tobytes())
    return h.hexdigest()


def status(conn, payload, records, by_source, include_species=False):
    saved, digest = _settings(conn, payload)
    mode = _mode(saved)
    animals = _animal_records(records)
    key = _key(payload)
    source = saved.get("source", "")
    records_revision = _revision(records, key)
    scoped = {path: _revision(items, key) for path, items in by_source.items()}
    current = (_revision(animals, key) if mode == AUTO_FULL
               else (scoped.get(source) if source else records_revision))
    config_revision = (_digest(json.dumps({"mode": AUTO_FULL}, sort_keys=True).encode())
                       if mode == AUTO_FULL else digest)
    revision = _digest(json.dumps([records_revision, scoped, config_revision], sort_keys=True).encode())
    if not saved:
        stale = bool(animals)
    elif mode == OFF:
        stale = False
    else:
        stale = saved.get("samples") != current
    active = (bool(saved) and mode != OFF
              and (mode != AUTO_FULL or (not stale and saved.get("positive_count", 0) > 0)))
    result = dict(mode=mode, eligible_count=len(animals), active=active, stale=stale,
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


def _full_snapshot(path, payload, records):
    """B: one unit vector per distinct crop, no event pooling or local veto."""
    from system.dinov3.runtime import load_manifest_checkpoint
    from system.dinov3.tgef_local import fit_delta, restore

    samples = sorted(records.values(), key=lambda r: (r[1], r[2]))
    labels = [s[0].strip() for s in samples]
    delta = b""
    if samples:
        base = load_manifest_checkpoint(path, payload)
        vectors = np.stack([s[3] for s in samples]).astype(np.float64)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        cameras = [s[1] for s in samples]
        delta = fit_delta(base, vectors, labels, cameras, np.empty((0, base.dimension)))
        restore(base, delta, "standard", use_local_gate=False)
    settings = dict(mode=AUTO_FULL, manifest=str(path), positive_species=sorted(set(labels)),
                    positive_count=len(samples), samples=_revision(records, _key(payload)))
    serialized = json.dumps(settings, ensure_ascii=False, sort_keys=True)
    return serialized, _digest(serialized.encode() + delta), delta


def _auto_records(conn, payload):
    return _animal_records(learning.candidate_records(conn, payload))


def _pending(conn, payload):
    return conn.execute("SELECT 1 FROM samples WHERE model=? AND applied=0 LIMIT 1",
                        (learning._candidate_key(payload),)).fetchone() is not None


def automatic_enabled(conn, payload):
    if not supported(payload):
        return False
    saved, _ = _settings(conn, payload)
    return _mode(saved) == AUTO_FULL


def automatic_paths(conn, encoder_key=None):
    """Different TGEF releases can share samples but never a fitted head."""
    from system.dinov3.runtime import read_manifest
    seen = set()
    for key, raw in conn.execute("SELECT model,settings FROM tgef_adaptations"):
        if encoder_key is not None and not key.startswith(encoder_key + ":"):
            continue
        try:
            saved = json.loads(raw)
        except (ValueError, TypeError):
            continue
        if isinstance(saved, dict) and _mode(saved) == AUTO_FULL and saved.get("manifest"):
            seen.add(key)
            yield key, Path(saved["manifest"])
    for registered_encoder, raw_path in conn.execute("SELECT model,path FROM candidate_manifests"):
        if encoder_key is not None and registered_encoder != encoder_key:
            continue
        path = Path(raw_path)
        if not path.is_file():
            continue
        try:
            payload = read_manifest(path)
        except (OSError, ValueError):
            continue
        if not supported(payload):
            continue
        key = _key(payload)
        if key in seen:
            continue
        saved, _ = _settings(conn, payload)
        if _mode(saved) == AUTO_FULL:
            seen.add(key)
            yield key, path


def refresh_for_encoder(path, payload):
    from system.dinov3.runtime import read_manifest
    path = Path(path).expanduser().resolve()
    with closing(learning._connect()) as conn:
        paths = dict(automatic_paths(conn, learning._candidate_key(payload)))
        if supported(payload) and _mode(_settings(conn, payload)[0]) == AUTO_FULL:
            paths[_key(payload)] = path
    for key, target in paths.items():
        if supported(payload) and key == _key(payload):
            refresh_automatic(path, payload)
        elif target.is_file():
            try:
                other = read_manifest(target)
            except (OSError, ValueError):
                continue
            if supported(other) and _key(other) == key:
                refresh_automatic(target, other)


def _fit_lock(key):
    with _FIT_LOCKS_GUARD:
        return _FIT_LOCKS.setdefault(key, threading.RLock())


def refresh_automatic(path, payload):
    """Fit off-lock, then conditionally publish. Never resurrect a disabled snapshot."""
    from system.dinov3.runtime import read_manifest
    if not supported(payload):
        return
    path = Path(path).expanduser().resolve()
    key = _key(payload)
    active = getattr(_ACTIVE_FITS, "keys", None)
    if active is None:
        active = set()
        _ACTIVE_FITS.keys = active
    if key in active:
        return
    with _fit_lock(key):
        if key in active:
            return
        with closing(learning._connect()) as conn:
            conn.execute("BEGIN")
            saved, digest = _settings(conn, payload)
            if _mode(saved) != AUTO_FULL or _pending(conn, payload):
                return
            records = _auto_records(conn, payload)
            revision = _revision(records, key)
            if not saved and not records:
                return
            if saved and saved.get("samples") == revision:
                return
        active.add(key)
        try:
            snapshot = _full_snapshot(path, payload, records)
        finally:
            active.discard(key)
        with learning._write_lock() as conn:
            current, current_digest = _settings(conn, payload)
            if (read_manifest(path) != payload or current_digest != digest
                    or _mode(current) != AUTO_FULL):
                return
            if _pending(conn, payload) or _revision(_auto_records(conn, payload), key) != revision:
                return
            conn.execute("INSERT OR REPLACE INTO tgef_adaptations VALUES(?,?,?,?)", (key, *snapshot))


def prepare_for_load(path, payload):
    if not supported(payload):
        return
    path = Path(path).expanduser().resolve()
    learning.prepare_shared_learning(path, payload)
    refresh_automatic(path, payload)


def _usable_snapshot(conn, payload, saved):
    if not saved:
        return False
    mode = _mode(saved)
    if mode == OFF:
        return False
    if mode != AUTO_FULL:
        return True
    # A correction/withdrawal may already have committed while fitting is in
    # progress. New jobs must not use the withdrawn classifier in the interim.
    return (saved.get("positive_count", 0) > 0 and
            saved.get("samples") == _revision(_auto_records(conn, payload), _key(payload)))


def needs_refresh(conn, payload):
    if not supported(payload):
        return False
    saved, _ = _settings(conn, payload)
    if _mode(saved) != AUTO_FULL:
        return False
    records = _auto_records(conn, payload)
    if not saved:
        return bool(records)
    return saved.get("samples") != _revision(records, _key(payload))


def configure(request):
    from system.dinov3.runtime import load_manifest_checkpoint, read_manifest
    from system.dinov3.tgef_local import fit_delta, restore

    path = Path(request.classification_model_path).expanduser().resolve()
    payload = read_manifest(path)
    if not supported(payload):
        raise ValueError("此模型不支持 TGEF 本地适配。")
    learning.prepare_shared_learning(path, payload)
    if request.enabled and getattr(request, "mode", "manual") == AUTO_FULL:
        if request.source or request.positive_species or request.negative_species:
            raise ValueError("全量拟合使用全部机位的有效动物样本，不接受物种或目录筛选。")
        with closing(learning._connect()) as conn:
            conn.execute("BEGIN")
            records = _animal_records(_read_for_apply(conn, payload, request))
        serialized, digest, delta = _full_snapshot(path, payload, records)
    elif request.enabled:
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
            settings = json.dumps(dict(mode=OFF), ensure_ascii=False, sort_keys=True)
            conn.execute("INSERT OR REPLACE INTO tgef_adaptations VALUES(?,?,?,?)",
                         (_key(payload), settings, _digest(settings.encode()), b""))
    return learning.learning_status(path, include_species=True)


def snapshot_id(payload):
    if not supported(payload):
        return ""
    with closing(learning._connect()) as conn:
        conn.execute("BEGIN")
        saved, digest = _settings(conn, payload)
        return digest if _usable_snapshot(conn, payload, saved) else ""


def resolve(base, payload):
    """A loaded job keeps its own immutable model even if settings change."""
    if not supported(payload):
        return base, ""
    with closing(learning._connect()) as conn:
        conn.execute("BEGIN")
        row = conn.execute("SELECT * FROM tgef_adaptations WHERE model=?", (_key(payload),)).fetchone()
        if not row:
            return base, ""
        saved = json.loads(row["settings"])
        if not _usable_snapshot(conn, payload, saved):
            return base, ""
    if _digest(row["settings"].encode()+row["delta"]) != row["digest"]:
        raise ValueError("本地 TGEF 模型校验失败，请在设置中关闭或重新应用本地适配。")
    from system.dinov3.tgef_local import restore
    model = restore(base, row["delta"], saved.get('profile', 'standard'),
                    use_local_gate=saved.get("mode") != AUTO_FULL)
    return model, row['digest']
