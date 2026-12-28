"""Durable, automatic human-reviewed learning for DINOv3 joint models.

Annotations stage source-bound crops; a background worker coalesces confirmations,
replays calibration, and atomically publishes a new generation.
"""
from __future__ import annotations

from collections import Counter
from contextlib import closing, contextmanager, nullcontext
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
from system.dinov3.display import model_display_name
import sqlite3
import threading
import zipfile
from datetime import datetime, timezone

import numpy as np

from system.dino.state import default_state_root
from .semantics import UNKNOWN_SPECIES as _UNKNOWN_FOLDED

_LOCK = threading.RLock()
_UPDATE_LOCK = threading.Lock()
_WORKERS_LOCK = threading.Lock()
_WORKERS = {}
_CONTEXT = threading.local()
_CALIBRATION_CHECKS = set()
_NO_EXISTING_SAMPLE = object()
_UNSPECIFIED = _UNKNOWN_FOLDED | {
    '未定', '未识别', '未确定', '无法识别', '不确定', '待定', '空片', '未知动物',
    'animal', 'vehicle', 'unidentified', 'none', 'null', '动物', '其他动物',
}
_REQUIRED = {"features", "labels", "cameras", "sequences"}
_OPTIONAL = {"sites", "contents", "source_contents", "adapted_features", "datetimes"}


def usable_sample_name(name):
    return name.casefold() not in _UNSPECIFIED and not re.search(r'[,，、;；\n]', name)


def _candidate_mode(payload):
    from system.dinov3.runtime import CANDIDATE_MEMORY_MODE
    return isinstance(payload, dict) and payload.get("local_learning_mode") == CANDIDATE_MEMORY_MODE


def _candidate_key(payload):
    # Raw embeddings are independent of the classification head and its filename.
    return "candidate:" + payload["encoder_sha256"] + ":" + str(payload.get("encoder_litert_sha256") or "pytorch")


def _import_candidate_memory(conn, payload):
    from system.dinov3.shared_learning import encoder_compatible
    key = _candidate_key(payload)
    if conn.execute("SELECT 1 FROM candidate_imports WHERE model=?", (key,)).fetchone():
        return
    # A migrated legacy alias can contain an obsolete copy of a corrected label.
    # Prefer the current family row, including pending corrections or withdrawals.
    rows = conn.execute("""
        SELECT model,observation,data,operation,applied,feature FROM samples s
        WHERE model NOT LIKE 'candidate:%'
          AND NOT EXISTS (SELECT 1 FROM shared_learning_aliases a WHERE a.alias=s.model)
        UNION ALL
        SELECT model,observation,data,operation,1,feature FROM shared_learning_committed c
        WHERE model NOT LIKE 'candidate:%'
          AND NOT EXISTS (SELECT 1 FROM samples s WHERE s.model=c.model AND s.observation=c.observation)
        ORDER BY observation,model
    """)
    selected = {}
    conflicts = set()
    for row in rows:
        data = json.loads(row["data"])
        if not encoder_compatible(data, payload):
            continue
        obs = row["observation"]
        if obs in selected and json.loads(selected[obs]["data"])["species"] != data["species"]:
            conflicts.add(obs)
        elif obs not in selected or row["applied"] < selected[obs]["applied"]:
            selected[obs] = row
    for obs, row in selected.items():
        if obs in conflicts:
            continue
        values = (key, obs, row["data"], row["operation"], row["feature"])
        conn.execute("INSERT OR IGNORE INTO samples(model,observation,data,operation,feature,applied) VALUES(?,?,?,?,?,?)",
                     (*values,row["applied"]))
        if row["applied"]:
            conn.execute("INSERT OR IGNORE INTO shared_learning_committed VALUES(?,?,?,?,?)", values)
    conn.execute("INSERT INTO candidate_imports VALUES(?)", (key,))


def candidate_records(conn, payload, *, by_source=None):
    """Read one conflict-free feature per crop, preserving its event identity."""
    from system.dinov3.shared_learning import encoder_compatible
    key = _candidate_key(payload)
    rows = conn.execute("SELECT data,feature FROM samples WHERE model=? AND applied=1 "
                        "AND feature IS NOT NULL ORDER BY observation", (key,))
    unique = {}
    conflicts = set()
    for row in rows:
        data = json.loads(row["data"])
        label, sid = data.get("species"), data.get("sample_id")
        if not label or not sid or not encoder_compatible(data, payload) or len(row["feature"]) != 768 * 4:
            continue
        vec = np.frombuffer(row["feature"], np.float32)
        if not np.isfinite(vec).all() or not vec.any():
            continue
        record = (label, data.get("camera") or "", data.get("sequence") or sid, vec)
        targets = [("", unique)]
        if by_source is not None:
            source = data.get("input_path")
            if not source and data.get("file_path"):
                source = str(Path(data["file_path"]).parent)
            if source:
                targets.append((source, by_source.setdefault(source, {})))
        for scope, target in targets:
            if sid in target and target[sid][0] != label:
                conflicts.add((scope, sid))
            target[sid] = record
    for scope, sid in conflicts:
        (by_source[scope] if scope else unique).pop(sid)
    return unique


def local_candidate_samples(payload):
    key = _candidate_key(payload)
    with closing(_connect()) as conn:
        if not conn.execute("SELECT 1 FROM candidate_imports WHERE model=?", (key,)).fetchone():
            with _write_lock() as writer:
                _import_candidate_memory(writer, payload)
        records = candidate_records(conn, payload)
    return [(label, sid, vec) for sid, (label, _, _, vec) in records.items()]


def register_candidate_manifest(manifest, payload):
    from . import tgef_adaptation
    # After an update, unfinished confirmations must resume from the newly
    # installed manifest even when the old component directory was replaced.
    prepare_shared_learning(manifest, payload)
    with closing(_connect()) as conn:
        pending = conn.execute("SELECT 1 FROM samples WHERE model=? AND applied=0 LIMIT 1",
                               (_candidate_key(payload),)).fetchone()
        stale = tgef_adaptation.needs_refresh(conn, payload)
    if pending or stale:
        schedule_learning(manifest)


def _update_candidate_memory(manifest, payload):
    from system.dinov3.runtime import load_manifest_encoder
    from system.dinov3.shared_learning import encoder_compatible
    key = _candidate_key(payload)
    with _write_lock() as conn:
        _import_candidate_memory(conn, payload)
        pending = conn.execute("SELECT * FROM samples WHERE model=? AND applied=0", (key,)).fetchall()
    prepared = []
    unreadable = []
    # Keep an undo record per observation, but encode identical pixels once per update.
    pending_encode = {}
    encoded = {}
    pending_bytes = 0
    encoder = None

    def flush_pending():
        nonlocal encoder, pending_bytes
        if not pending_encode:
            return
        if encoder is None:
            encoder = load_manifest_encoder(manifest, payload)
        features = encoder.encode(list(pending_encode.values()), array_color="rgb")
        if len(features) != len(pending_encode):
            raise ValueError("本地确认样本特征无效。")
        for sample_id, raw_vector in zip(pending_encode, features):
            vector = np.asarray(raw_vector, np.float32)
            if vector.shape != (768,) or not np.isfinite(vector).all() or not vector.any():
                raise ValueError("本地确认样本特征无效。")
            encoded[sample_id] = vector.tobytes()
        pending_encode.clear()
        pending_bytes = 0

    try:
        for row in pending:
            data = json.loads(row["data"])
            blob = row["feature"]
            if data["species"] and (blob is None or not encoder_compatible(data, payload)):
                # TGEF and Part-Zoom use a tighter, unpadded crop at inference.
                try:
                    crop, data["sample_id"], _ = _load_crop(
                        data, tight="partzoom" in payload or payload.get("inference_recipe") == "tgef")
                except (OSError, ValueError, OverflowError) as exc:
                    is_video = "frame_index" in data
                    batch_photo = str(row["operation"]).startswith("cr:")
                    if not is_video and not batch_photo:
                        raise
                    unreadable.append((row, str(exc), is_video))
                    continue
                data["encoder_sha256"] = payload["encoder_sha256"]
                if payload.get("encoder_litert_sha256"):
                    data["encoder_litert_sha256"] = payload["encoder_litert_sha256"]
                else:
                    data.pop("encoder_litert_sha256", None)
                prepared.append((row, data, None))
                sample_id = data["sample_id"]
                if sample_id in pending_encode or sample_id in encoded:
                    continue
                if encoder is None:
                    encoder = load_manifest_encoder(manifest, payload)
                batch_limit = max(1, int(getattr(encoder, "batch_size", _UPDATE_ENCODE_BATCH_SIZE) or _UPDATE_ENCODE_BATCH_SIZE))
                pending_encode[sample_id] = crop
                pending_bytes += int(getattr(crop, "nbytes", 0))
                if len(pending_encode) >= batch_limit or pending_bytes >= _UPDATE_CROP_BUFFER_BYTES:
                    flush_pending()
            else:
                prepared.append((row, data, blob))
        flush_pending()
    finally:
        pending_encode.clear()
    counts = Counter()
    applied = 0
    skipped_video = []
    skipped_photo = []
    with _write_lock() as conn:
        for row, error, is_video in unreadable:
            # A missing frame must not block unrelated photos or future adaptation.
            # Keep the annotation and undo journal, never retain a stale feature.
            changed = conn.execute("DELETE FROM samples WHERE model=? AND observation=? AND operation=? "
                                   "AND data=? AND applied=0",
                                   (key,row["observation"],row["operation"],row["data"])).rowcount
            if changed:
                conn.execute("DELETE FROM shared_learning_committed WHERE model=? AND observation=?",
                             (key,row["observation"]))
                (skipped_video if is_video else skipped_photo).append(error)
        for row, data, blob in prepared:
            if blob is None and data["species"]:
                blob = encoded[data["sample_id"]]
            serialized = json.dumps(data, ensure_ascii=False)
            changed = conn.execute("UPDATE samples SET data=?,feature=?,applied=1 WHERE model=? AND observation=? "
                                   "AND operation=? AND data=? AND applied=0",
                                   (serialized,blob,key,row["observation"],row["operation"],row["data"])).rowcount
            if changed:
                conn.execute("INSERT OR REPLACE INTO shared_learning_committed VALUES(?,?,?,?,?)",
                             (key,row["observation"],serialized,row["operation"],blob))
                applied += 1
                if data["species"]:
                    counts[data["species"]] += 1
        skipped = skipped_video + skipped_photo
        if skipped_video and skipped_photo:
            detail = (f"{len(skipped)} 个检测框无法读取（视频框 {len(skipped_video)} 个、"
                      f"照片框 {len(skipped_photo)} 个）")
            message = f"校验已保存，{detail}，已跳过。可从历史样本重新导入。"
        elif skipped_photo:
            message = (f"校验已保存，{len(skipped_photo)} 个照片检测框无法读取或检测框无效，"
                       "已跳过。可从历史样本重新导入。")
        elif skipped_video:
            message = (f"校验已保存，{len(skipped_video)} 个视频检测框无法取帧，"
                       "已跳过。可从历史样本重新导入。")
        else:
            message = "本地候选样本已更新。"
        if prepared or skipped:
            conn.execute("INSERT OR REPLACE INTO learning_runs VALUES(?,?,?,?,?)",
                         (key,"ready",message,datetime.now(timezone.utc).isoformat(),skipped[0] if skipped else None))
    return dict(updated_count=applied,species_counts=dict(counts),model_path=str(manifest),
                message=message,skipped_video_count=len(skipped_video),
                skipped_photo_count=len(skipped_photo),
                video_error=skipped_video[0] if skipped_video else None,
                photo_error=skipped_photo[0] if skipped_photo else None)


class _Superseded(RuntimeError):
    pass


def _key(path) -> str:
    if isinstance(path,str) and path.startswith(('family:', 'candidate:')):
        return path
    try:
        payload = json.loads(Path(path).read_text("utf8"))
    except (ValueError, OSError):
        payload = {}
    if _candidate_mode(payload):
        return _candidate_key(payload)
    from system.dinov3.shared_learning import family_descriptor
    descriptor=family_descriptor(path)
    if descriptor:
        return descriptor['key']
    return str(Path(path).expanduser().resolve()).replace("\\", "/").casefold()


def _path_key(path):
    return str(Path(path).expanduser().resolve()).replace('\\','/').casefold()


def _state_root():
    return getattr(_CONTEXT,'root',None) or default_state_root()


def _connect():
    root = _state_root()
    root.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(root / "dinov3_learning.sqlite3"), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS samples(
          model TEXT NOT NULL, observation TEXT NOT NULL, data TEXT NOT NULL,
          operation TEXT NOT NULL, applied INTEGER NOT NULL DEFAULT 0,
          PRIMARY KEY(model, observation));
        CREATE INDEX IF NOT EXISTS idx_samples_model_file_path
          ON samples(model, json_extract(data, '$.file_path'));
        CREATE TABLE IF NOT EXISTS operations(
          model TEXT NOT NULL, observation TEXT NOT NULL, operation TEXT NOT NULL,
          previous TEXT, PRIMARY KEY(model, observation, operation));
        CREATE TABLE IF NOT EXISTS learning_runs(
          model TEXT PRIMARY KEY, state TEXT NOT NULL, message TEXT NOT NULL,
          last_update TEXT, last_error TEXT);
        CREATE TABLE IF NOT EXISTS shared_learning_aliases(
          alias TEXT PRIMARY KEY, family TEXT NOT NULL, checkpoint_sha256 TEXT NOT NULL,
          imported_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS shared_learning_committed(
          model TEXT NOT NULL, observation TEXT NOT NULL, data TEXT NOT NULL,
          operation TEXT NOT NULL, feature BLOB, PRIMARY KEY(model,observation));
        CREATE TABLE IF NOT EXISTS candidate_imports(model TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS candidate_manifests(model TEXT PRIMARY KEY, path TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS tgef_adaptations(
          model TEXT PRIMARY KEY, settings TEXT NOT NULL, digest TEXT NOT NULL, delta BLOB NOT NULL);
    """)
    if "feature" not in {row[1] for row in conn.execute("PRAGMA table_info(samples)")}:
        conn.execute("ALTER TABLE samples ADD COLUMN feature BLOB")
        conn.commit()
    return conn


def _snapshot_row(row,key):
    if row is None:
        return None
    snapshot=dict(row)
    snapshot['model']=key
    snapshot['feature']=bytes(snapshot['feature']).hex() if snapshot.get('feature') is not None else None
    return json.dumps(snapshot,ensure_ascii=False)


def _import_alias(conn,source,payload,target,current,descriptor):
    """Copy legacy rows and undo chains; originals are retained as backups."""
    from system.dinov3 import shared_learning as shared
    from system.dinov3.runtime import resolve_manifest_asset
    from system.dinov3.encoder import sha256
    alias=_path_key(source)
    key=descriptor['key']
    receipt=conn.execute('SELECT family FROM shared_learning_aliases WHERE alias=?',(alias,)).fetchone()
    if receipt:
        if receipt['family']!=key:
            raise ValueError('模型路径曾绑定另一套学习档案，未合并。')
        return current
    checkpoint=resolve_manifest_asset(source,payload['checkpoint'])
    if sha256(checkpoint)!=payload['checkpoint_sha256']:
        raise ValueError('旧模型校验失败，未迁移学习记录。')
    calibration=resolve_manifest_asset(source,payload['calibration'])
    if sha256(calibration)!=payload['calibration_sha256']:
        raise ValueError('旧模型校准包校验失败，未迁移。')
    if shared.calibration_identity(calibration)!=current['learning_base_calibration_id']:
        raise ValueError('两版模型的校准数据不同，无法自动合并；原模型及记录已保留。')
    rows=conn.execute('SELECT * FROM samples WHERE model=? ORDER BY observation',(alias,)).fetchall()
    learned=shared.checkpoint_info(source,payload).get('metadata',{}).get('human_learning_samples',{})
    recorded={json.loads(row['data']).get('sample_id') for row in rows}
    if set(learned)-recorded:
        raise ValueError('旧模型包含缺少补图记录的已学样本，无法安全合并；原模型已保留。')
    current=shared.register_encoder(source,payload,target,current)
    previous={}
    operations = conn.execute('SELECT * FROM operations WHERE model=? ORDER BY rowid', (alias,)).fetchall()
    history = {}
    for operation in operations:
        if operation['previous'] is not None:
            history.setdefault(operation['observation'], []).append(operation)
    existing_by_id = {
        item["observation"]: item
        for item in _prefetch_samples(conn, key, [r["observation"] for r in rows], by_path=False)
    }
    for row in rows:
        existing = existing_by_id.pop(row['observation'], None)
        if existing is not None:
            left,right=json.loads(existing['data']),json.loads(row['data'])
            fields=('file_path','bbox','species','size','mtime_ns')
            if any(left.get(field)!=right.get(field) for field in fields):
                raise ValueError('CPU/GPU 对同一检测框存在不同校验，未自动覆盖；请先统一标签。')
            if existing['operation']==row['operation']:
                continue
            previous[row['observation']]=_snapshot_row(existing,key)
        feature=row['feature'] if row['feature'] is not None else existing['feature'] if existing is not None else None
        conn.execute('INSERT OR REPLACE INTO samples(model,observation,data,operation,applied,feature) VALUES(?,?,?,?,0,?)',
                     (key,row['observation'],row['data'],row['operation'],feature))
        # Keep the last published support separately from a pending correction.
        # This also makes "discard pending" preserve existing learned species.
        data=json.loads(row['data'])
        committed=dict(row)
        if data.get('sample_id') in learned:
            for operation in reversed(history.get(row['observation'], ())):
                candidate=json.loads(operation['previous'])
                old_data=json.loads(candidate['data'])
                if old_data.get('sample_id') in learned and old_data.get('species')==learned[old_data['sample_id']]:
                    committed=candidate
                    committed['feature']=bytes.fromhex(candidate['feature']) if candidate.get('feature') else None
                    data=old_data
                    break
            data['species']=learned[data['sample_id']]
            conn.execute('INSERT OR REPLACE INTO shared_learning_committed VALUES(?,?,?,?,?)',
                         (key,row['observation'],json.dumps(data,ensure_ascii=False),committed['operation'],committed['feature']))
    for row in operations:
        old=row['previous']
        if old is not None:
            value=json.loads(old)
            value['model']=key
            old=json.dumps(value,ensure_ascii=False)
        elif row['observation'] in previous:
            old=previous[row['observation']]
        conn.execute('INSERT OR IGNORE INTO operations VALUES(?,?,?,?)',(key,row['observation'],row['operation'],old))
    conn.execute('INSERT INTO shared_learning_aliases VALUES(?,?,?,?)',
                 (alias,key,payload['checkpoint_sha256'],datetime.now(timezone.utc).isoformat()))
    return current


def prepare_shared_learning(model_path,payload=None,*,connection=None):
    """Return a family working manifest while preserving the selected encoder."""
    from system.dinov3 import shared_learning as shared
    from system.dinov3.runtime import read_manifest
    source=Path(model_path).expanduser().resolve()
    if payload is None and source.is_file():
        try:
            payload = json.loads(source.read_text("utf8"))
        except (OSError, ValueError):
            pass
    if _candidate_mode(payload):
        with (nullcontext(connection) if connection is not None else _write_lock()) as conn:
            _import_candidate_memory(conn, payload)
            conn.execute("INSERT OR REPLACE INTO candidate_manifests VALUES(?,?)", (_candidate_key(payload),str(source)))
        return source, payload
    descriptor=shared.family_descriptor(source,payload)
    if descriptor is None:
        return source,payload
    target=shared.family_manifest(_state_root(),descriptor['id'])
    if source==target.resolve():
        return source,payload if payload is not None else read_manifest(source)
    payload=payload if payload is not None else read_manifest(source)
    with (nullcontext(connection) if connection is not None else _write_lock()) as conn:
        candidates=[(source,payload)]
        registered=conn.execute('SELECT 1 FROM shared_learning_aliases WHERE family=? LIMIT 1',(descriptor['key'],)).fetchone()
        if not target.is_file() or registered is None:
            for peer in shared.peers(source,descriptor['id']):
                candidates.append((peer,read_manifest(peer)))
            # Upgrades may live in another folder. The durable feedback DB
            # knows the previous installation paths even when the new catalog
            # only lists the current installation's resources.
            legacy_paths={row[0] for row in conn.execute(
                'SELECT model FROM samples UNION SELECT model FROM operations UNION SELECT model FROM learning_runs')}
            known={_path_key(alias) for alias,_ in candidates}
            for legacy in sorted(legacy_paths):
                if legacy.startswith(('family:', 'candidate:')) or legacy in known:
                    continue
                candidate=Path(legacy)
                if candidate.is_file() and shared.family_id(candidate)==descriptor['id']:
                    candidates.append((candidate,read_manifest(candidate)))
                    known.add(legacy)
        primary=max(candidates,key=lambda pair:len(shared.checkpoint_info(*pair).get('metadata',{}).get('human_learning_samples',{})))
        target,current,_created=shared.initialize(*primary,descriptor,_state_root())
        # When duplicate confirmations agree, the explicitly selected legacy
        # deployment becomes the current operation and its undo restores the
        # previously imported confirmation rather than erasing both histories.
        for alias,alias_payload in [*candidates[1:],candidates[0]]:
            current=_import_alias(conn,alias,alias_payload,target,current,descriptor)
        current=shared.register_encoder(source,payload,target,current)
        if not target.is_file() or json.loads(target.read_text('utf8'))!=current:
            shared.atomic_manifest(target,current)
    return target,current


def _same_publication(left,right):
    if left.get('learning_family_id'):
        # Choosing an encoder changes no learned evidence. UI polling and a
        # CPU/GPU switch must not repeatedly supersede an otherwise valid fit.
        keys=('learning_family_id','checkpoint_sha256','calibration_sha256','learning_base_sha256')
        return all(left.get(key)==right.get(key) for key in keys)
    return left==right


def resolve_learning_snapshot(model_path,payload):
    """Finish a one-time legacy merge before inference sees the shared head."""
    manifest,current=prepare_shared_learning(model_path,payload)
    if current is None or not current.get('learning_family_id'):
        return manifest,current or payload
    with closing(_connect()) as conn:
        pending=conn.execute('SELECT 1 FROM samples WHERE model=? AND applied=0 LIMIT 1',(_key(manifest),)).fetchone()
    if pending is not None:
        update_model(model_path)
    # Another model can select a backend during a coalesced update. Reapply the
    # caller's choice; immutable generation files make this snapshot safe to use.
    return prepare_shared_learning(model_path,payload)


@contextmanager
def _write_lock(*, durable=False):
    """Serialize publication and annotation changes, also across backend processes."""
    with _LOCK, closing(_connect()) as conn:
        if durable:
            # Cross-camera review removes its recovery intent after this
            # commit. The batch marker must be durable before that deletion.
            conn.execute("PRAGMA synchronous=FULL")
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise


def _is_fixed_dual_evidence(model_path):
    from system.dinov3.dual_evidence import FROZEN_RECIPES

    try:
        payload = json.loads(Path(model_path).read_text("utf-8"))
        return (
            isinstance(payload, dict)
            and payload.get("inference_recipe") in FROZEN_RECIPES
            and not _candidate_mode(payload)
        )
    except (OSError, ValueError, TypeError):
        return False


def stage_feedback(
    model_path,
    input_path,
    file_path,
    box,
    action,
    operation_id,
    *,
    connection=None,
    video=None,
    _prepared=False,
    _existing=_NO_EXISTING_SAMPLE,
    _model=None,
):
    """Stage only an explicit per-box confirmation; repeated marks replace a row."""
    from system.dinov3.observation_support import _box_bbox, make_dinov3_observation_id
    from system.dinov3.context import camera_id_for_path

    from .video_learning import is_video, video_metadata
    if not model_path or (not _prepared and _is_fixed_dual_evidence(model_path)):
        return
    if is_video(file_path) or box.get("frame_index") is not None:
        # Older photo-only heads must not be given an entire movie as an image.
        if not (_model or _key(model_path)).startswith("candidate:"):
            return
        if action in ("update", "correct", "geometry") and video is None:
            if not is_video(file_path):
                return
            try:
                video = video_metadata(file_path, {}, box)
            except ValueError:
                return
    if not _prepared:
        prepare_shared_learning(model_path, connection=connection)
    file_path = Path(file_path).resolve()
    bbox = _box_bbox(box)
    observation = str(box.get("observation_id") or "")
    if not observation:
        raise ValueError("补图缺少检测框身份，请重新识别该照片。")
    species = str(box.get("物种") or "").strip()
    eligible = (action in {"update", "correct"} and species.casefold() not in _UNKNOWN_FOLDED
                and box.get("learning_eligible") is not False and box.get("learning_excluded") is not True)
    if eligible and (len(bbox) != 4 or not np.isfinite(bbox).all() or
                     bbox[2] <= bbox[0] or bbox[3] <= bbox[1]):
        raise ValueError("补图需要有效的目标检测框。")
    if action == "geometry" and (len(bbox) != 4 or not np.isfinite(bbox).all() or
                                 bbox[2] <= bbox[0] or bbox[3] <= bbox[1]):
        raise ValueError("几何更新需要有效的目标检测框。")
    stat = file_path.stat()
    candidates = box.get("候选项")
    primary = candidates[0] if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict) else {}
    camera = camera_id_for_path(file_path, root=input_path)
    sequence = str(box.get("event_id") or primary.get("event_id") or
                   f"single:{make_dinov3_observation_id(file_path, 0)}")
    data = dict(file_path=str(file_path), bbox=bbox, species=species,
                camera=camera, sequence=sequence, size=stat.st_size,
                mtime_ns=stat.st_mtime_ns)
    if box.get("frame_index") is not None:
        data["frame_index"] = int(box["frame_index"])
        if box.get("timestamp") is not None:
            # A valid frame index is sufficient for extraction from older video records.
            try:
                timestamp = float(box["timestamp"])
            except (TypeError, ValueError, OverflowError):
                timestamp = None
            if timestamp is not None and np.isfinite(timestamp):
                data["timestamp"] = timestamp
    if box.get("track_id") is not None:
        data["track_id"] = str(box["track_id"])
    if video is not None:
        data.update(video)
    model = _model or _key(model_path)
    if input_path and model.startswith("candidate:"):
        source = Path(input_path).resolve()
        data["input_path"] = str(source.parent if source == file_path else source)
    with (nullcontext(connection) if connection is not None else _write_lock()) as conn:
        if _existing is _NO_EXISTING_SAMPLE:
            old = conn.execute("SELECT * FROM samples WHERE model=? AND observation=?",
                               (model, observation)).fetchone()
        else:
            old = None if _existing is None else _existing
        if action == "geometry":
            if old is None:
                return
            old_data = json.loads(old["data"])
            if not str(old_data.get("species") or "").strip():
                return
            if old["applied"] and old["feature"] is None:
                raise ValueError("该检测框属于旧版学习记录，缺少可撤回特征，请重新导出模型后修改训练标签。")
            feature = old["feature"]
            data = dict(old_data)
            data.update(
                file_path=str(file_path),
                bbox=bbox,
                camera=camera,
                sequence=sequence,
                size=stat.st_size,
                mtime_ns=stat.st_mtime_ns,
            )
            if video is not None:
                data.update(video)
            if (old_data.get("bbox") != bbox
                    or old_data.get("frame_index") != data.get("frame_index")
                    or old_data.get("mtime_ns") != stat.st_mtime_ns
                    or old_data.get("size") != stat.st_size
                    or old_data.get("file_path") != str(file_path)):
                feature = None
                for key in ("sample_id", "encoder_sha256", "encoder_litert_sha256"):
                    data.pop(key, None)
            snapshot = dict(old)
            snapshot["feature"] = bytes(snapshot["feature"]).hex() if snapshot["feature"] is not None else None
            previous = json.dumps(snapshot, ensure_ascii=False)
            conn.execute("INSERT OR IGNORE INTO operations VALUES(?,?,?,?)",
                         (model, observation, operation_id, previous))
            conn.execute("INSERT OR REPLACE INTO samples(model,observation,data,operation,applied,feature) VALUES(?,?,?,?,0,?)",
                         (model, observation, json.dumps(data, ensure_ascii=False), operation_id, feature))
            return
        old_data = json.loads(old["data"]) if old is not None else None
        if old_data is not None and old_data.get("frame_index") is not None:
            # A withdrawal retains the old feature, so it must keep its frame identity.
            if not eligible:
                for key in ("frame_index", "timestamp", "track_id", "video_mode", "sequence"):
                    if key in old_data:
                        data[key] = old_data[key]
                    else:
                        data.pop(key, None)
            elif data.get("frame_index") == old_data["frame_index"] and "timestamp" in old_data:
                data.setdefault("timestamp", old_data["timestamp"])
        feature = old["feature"] if old is not None else None
        if old is not None and old["applied"]:
            # A metadata-only correction must not be swallowed by the
            # idempotent early return. The cached feature can still be reused
            # because the crop identity below is unchanged.
            if (eligible and old_data["species"] == species and old_data["mtime_ns"] == stat.st_mtime_ns
                    and old_data.get("frame_index") == data.get("frame_index")
                    and old_data.get("sequence") == data.get("sequence")
                    and old_data["bbox"] == bbox and old_data["size"] == stat.st_size
                    and all(old_data.get(key) == data.get(key)
                            for key in ("timestamp", "track_id", "video_mode"))):
                return
            if feature is None:
                raise ValueError("该检测框属于旧版学习记录，缺少可撤回特征，请重新导出模型后修改训练标签。")
        if old is not None:
            if eligible and (old_data["mtime_ns"] != stat.st_mtime_ns or old_data["bbox"] != bbox
                             or old_data.get("frame_index") != data.get("frame_index")
                             or old_data.get("size") != stat.st_size or old_data.get("file_path") != str(file_path)):
                feature = None
            if feature is not None and old_data.get("sample_id"):
                data["sample_id"] = old_data["sample_id"]
                data["encoder_sha256"] = old_data.get("encoder_sha256")
                if old_data.get('encoder_litert_sha256'):
                    data['encoder_litert_sha256']=old_data['encoder_litert_sha256']
            snapshot = dict(old)
            snapshot["feature"] = bytes(snapshot["feature"]).hex() if snapshot["feature"] is not None else None
            previous = json.dumps(snapshot, ensure_ascii=False)
        else:
            previous = None
        conn.execute("INSERT OR IGNORE INTO operations VALUES(?,?,?,?)",
                     (model, observation, operation_id, previous))
        if eligible or feature is not None:
            if not eligible:
                data["species"] = ""
            conn.execute("INSERT OR REPLACE INTO samples(model,observation,data,operation,applied,feature) VALUES(?,?,?,?,0,?)",
                         (model, observation, json.dumps(data, ensure_ascii=False), operation_id, feature))
        else:
            conn.execute("DELETE FROM samples WHERE model=? AND observation=?", (model, observation))


_SAMPLES_BY_OBSERVATION = (
    "SELECT s.* FROM json_each(?) AS wanted CROSS JOIN samples AS s "
    "ON s.model=? AND s.observation=wanted.value"
)
_SAMPLES_BY_PATH = (
    "SELECT s.* FROM json_each(?) AS wanted CROSS JOIN samples AS s "
    "ON s.model=? AND json_extract(s.data,'$.file_path')=wanted.value "
    "ORDER BY s.observation"
)


def _prefetch_samples(connection, model, keys, *, by_path):
    """Read the requested rows under the caller's existing transaction."""
    if not keys:
        return []
    query = _SAMPLES_BY_PATH if by_path else _SAMPLES_BY_OBSERVATION
    return connection.execute(query, (json.dumps(sorted(keys), ensure_ascii=False), model)).fetchall()


def stage_feedback_batch(model_path, input_path, entries, operation_id, *, connection):
    """Stage validated boxes with one model preparation and one sample prefetch."""
    if not entries or not model_path or _is_fixed_dual_evidence(model_path):
        return 0
    from .video_learning import is_video

    model = _key(model_path)
    candidate = model.startswith("candidate:")
    actionable = []
    for path, box, action, video in entries:
        if is_video(path) or box.get("frame_index") is not None:
            if not candidate:
                continue
        actionable.append((path, box, action, video))
    if not actionable:
        return 0

    prepare_shared_learning(model_path, connection=connection)
    observations = [
        str(box.get("observation_id") or "")
        for _path, box, _action, _video in actionable
    ]
    unique = {observation for observation in observations if observation}
    rows = _prefetch_samples(connection, model, unique, by_path=False)
    existing = {row["observation"]: row for row in rows}
    occurrences = Counter(observations)
    for path, box, action, video in actionable:
        observation = str(box.get("observation_id") or "")
        old = existing.get(observation) if occurrences[observation] == 1 else _NO_EXISTING_SAMPLE
        stage_feedback(
            model_path,
            input_path,
            path,
            box,
            action,
            operation_id,
            connection=connection,
            video=video,
            _prepared=True,
            _existing=old,
            _model=model,
        )
    return len(actionable)


def revert_staged_feedback(model_path, operation_id, *, connection=None):
    """Undo pending supplements alongside annotation undo; never pretend to untrain."""
    if not (isinstance(model_path, str) and model_path.startswith("candidate:")):
        prepare_shared_learning(model_path, connection=connection)
    with (nullcontext(connection) if connection is not None else _write_lock()) as conn:
        rows = conn.execute("SELECT * FROM operations WHERE model=? AND operation=?",
                            (_key(model_path), operation_id)).fetchall()
        for row in rows:
            current = conn.execute("SELECT * FROM samples WHERE model=? AND observation=?",
                                   (row["model"], row["observation"])).fetchone()
            if current is not None and current["operation"] != operation_id:
                raise ValueError("该检测框已有较新的校验，请先撤销较新的操作。")
            if row["previous"] is not None:
                old = json.loads(row["previous"])
                feature = bytes.fromhex(old["feature"]) if old.get("feature") is not None else None
                conn.execute("INSERT OR REPLACE INTO samples(model,observation,data,operation,applied,feature) VALUES(?,?,?,?,0,?)",
                             (old["model"], old["observation"], old["data"], old["operation"], feature))
            elif current is not None and current["feature"] is not None:
                data = json.loads(current["data"])
                data["species"] = ""
                conn.execute("UPDATE samples SET data=?,applied=0 WHERE model=? AND observation=?",
                             (json.dumps(data, ensure_ascii=False), row["model"], row["observation"]))
            else:
                conn.execute("DELETE FROM samples WHERE model=? AND observation=?",
                             (row["model"], row["observation"]))
        conn.execute("DELETE FROM operations WHERE model=? AND operation=?", (_key(model_path), operation_id))


def reconcile_image_samples_batch(model_path, input_path, image_observations, operation_id, *, connection):
    """Withdraw stale crops for many files using one indexed prefetch."""
    if not image_observations or not model_path or _is_fixed_dual_evidence(model_path):
        return 0
    wanted = {}
    for raw_path, observation_ids in image_observations.items():
        source = str(Path(raw_path).resolve())
        wanted.setdefault(source, set()).update(observation_ids or ())
    if not wanted:
        return 0
    prepare_shared_learning(model_path, connection=connection)
    model = _key(model_path)
    rows = _prefetch_samples(connection, model, wanted, by_path=True)
    withdrawn = 0
    for row in rows:
        old = json.loads(row["data"])
        observation_ids = wanted.get(old.get("file_path"), ())
        if row["observation"] in observation_ids or not old.get("species"):
            continue
        stage_feedback(model_path, input_path, old["file_path"],
                       {"observation_id": row["observation"], "边界框": old["bbox"], "物种": old["species"], "learning_eligible": False},
                       "unverified", operation_id, connection=connection,
                       _prepared=True, _existing=row, _model=model)
        withdrawn += 1
    return withdrawn


def reconcile_image_samples(model_path, input_path, file_path, observation_ids, operation_id, *, connection):
    """Withdraw this image's old crops if re-detection removed or replaced them."""
    return reconcile_image_samples_batch(
        model_path,
        input_path,
        {file_path: observation_ids},
        operation_id,
        connection=connection,
    )


def _load_model(path):
    from system.dinov3.runtime import read_manifest, resolve_manifest_asset
    from system.dinov3.encoder import sha256
    from system.dinov3.model import DinoV3RidgeWithinModel

    manifest = Path(path).expanduser().resolve()
    payload = read_manifest(manifest)
    if _candidate_mode(payload):
        raise ValueError("本地候选模式使用服务端模型内置门限。")
    if _is_fixed_dual_evidence(manifest):
        raise ValueError("冻结模型新增物种需离线建库、重新拟合并校准。")
    manifest,payload=prepare_shared_learning(manifest,payload)
    checkpoint = resolve_manifest_asset(manifest, payload["checkpoint"])
    if sha256(checkpoint) != payload["checkpoint_sha256"]:
        raise ValueError("模型校验失败，未更新。")
    model = DinoV3RidgeWithinModel.load(checkpoint)
    if model.inference_recipe != payload.get("inference_recipe", "production_dual"):
        raise ValueError("模型推理配方与清单不一致，未更新。")
    if model.dimension != 768 or model.provenance.get("encoder_sha256") != payload["encoder_sha256"]:
        raise ValueError("模型与编码器来源不一致，未更新。")
    return manifest, payload, model


def _read_calibration(path, digest):
    with np.load(path, allow_pickle=False) as archive:
        if not _REQUIRED <= set(archive.files):
            raise ValueError("校准数据缺少 features/labels/cameras/sequences。")
        if str(archive.get("encoder_sha256", "")) != digest:
            raise ValueError("校准数据缺少编码器 SHA-256 或与当前模型不一致，请重新导出校准数据。")
        data = {k: archive[k].copy() for k in _REQUIRED | _OPTIONAL if k in archive}
    features = data["features"]
    if features.ndim != 2 or features.shape[1] != 768 or not len(features) or not np.isfinite(features).all():
        raise ValueError("校准特征必须是非空的有限 [N,768] 数组。")
    for key, value in data.items():
        if key in {"features", "adapted_features"}:
            if value.shape != features.shape or not np.isfinite(value).all():
                raise ValueError("校准特征维度不一致。")
        elif value.shape != (len(features),) or value.dtype.kind not in "US":
            raise ValueError(f"校准字段 {key} 必须为与特征对齐的字符串数组。")
    return data


def _calibration(manifest, payload):
    from system.dinov3.runtime import resolve_manifest_asset
    from system.dinov3.encoder import sha256

    if not payload.get("calibration") or not payload.get("calibration_sha256"):
        raise ValueError("当前模型未附带完整校准数据，请先导入与该编码器匹配的校准 NPZ。")
    path = resolve_manifest_asset(manifest, payload["calibration"])
    if sha256(path) != payload["calibration_sha256"]:
        raise ValueError("校准数据 SHA-256 不匹配，未更新模型。")
    return _read_calibration(path, payload["encoder_sha256"])


def _calibration_stamp(calibration, payload):
    from system.dinov3.encoder import asset_version

    return str(calibration), asset_version(calibration), payload.get("calibration_sha256")


def _recalibrate(model, data):
    from system.dinov3.context import FastCausalHistoryIndex, adapt_with_history

    adapted = data.get("adapted_features")
    if adapted is None and "datetimes" in data:
        count = len(data["features"])
        sites = data.get("sites", data["cameras"])
        contents = data.get("contents", np.asarray([f"cal:{i}" for i in range(count)]))
        records = [dict(camera_component=str(sites[i]), seq_id=str(data["sequences"][i]),
                        datetime=str(data["datetimes"][i]), content_hash=str(contents[i])) for i in range(count)]
        adapted = adapt_with_history(data["features"], FastCausalHistoryIndex(records).build())
    model.calibrate(data["features"], data["labels"], data["cameras"], data["sequences"],
                    sites=data.get("sites"), contents=data.get("contents"), adapted_features=adapted)


@lru_cache(maxsize=16)
def _read_original_classes(path, digest, version):
    """Cache the verified class list for an immutable base checkpoint."""
    from system.dinov3.encoder import sha256

    if sha256(path) != digest:
        return None
    with zipfile.ZipFile(path) as archive:
        info = json.loads(archive.read("manifest.json"))
    if info.get("metadata", {}).get("human_learning_samples"):
        return None
    return tuple(info["classes"])


def _original_classes(manifest, payload, info):
    from system.dinov3.encoder import asset_version
    from system.dinov3.runtime import resolve_manifest_asset

    metadata = info.get("metadata", {})
    base = metadata.get("human_learning_base")
    if payload.get("learning_base"):
        base = {"checkpoint": payload["learning_base"], "sha256": payload.get("learning_base_sha256")}
    if base is None:
        return None if metadata.get("human_learning_samples") else info["classes"]
    try:
        path = resolve_manifest_asset(manifest, base["checkpoint"])
        if base["checkpoint"] == payload["checkpoint"] and base["sha256"] == payload["checkpoint_sha256"]:
            return None if metadata.get("human_learning_samples") else info["classes"]
        version = asset_version(path)
        return _read_original_classes(path, base["sha256"], version)
    except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile):
        # Older/moved deployments can retain learned counts without the original head.
        return None


def learning_status(model_path, include_species=False):
    from . import tgef_adaptation
    from system.dinov3.runtime import verified_frozen_summary
    from system.dinov3.dual_evidence import FROZEN_RECIPES, RECIPE
    from system.dinov3.runtime import read_manifest, resolve_manifest_asset

    manifest = Path(model_path).expanduser().resolve()
    payload = read_manifest(manifest)
    frozen = payload.get("inference_recipe") in FROZEN_RECIPES
    if frozen:
        summary = verified_frozen_summary(manifest, payload)
        names, threshold = summary.classes, summary.threshold
        recipe, screened = summary.recipe, summary.screened
        label = "C1" if recipe == RECIPE else "TGEF"
        classes = list(names)
        details = dict(original_species=classes, current_species=classes) if include_species else {}
        rejection = dict(box_threshold=None, sequence_threshold=threshold, gate_mode="sequence",
                         inference_recipe=recipe, direction="higher_is_known")
        if recipe == RECIPE:
            rejection["target_unknown_recall"] = 0.90
        elif screened:
            rejection["screened"] = True
        if not _candidate_mode(payload):
            return dict(pending_count=0, species_counts={}, calibration_available=False, state="blocked",
                        message=f"{label} 使用冻结模型。新增物种由建库、重新拟合和校准后发布。",
                        learned_count=0, learned_species_counts={}, class_count=len(classes), last_update=None,
                        last_error=None, rejection=rejection, **details)
        info = {"classes": classes}
    manifest,payload=prepare_shared_learning(manifest,payload)
    extra_status = {}
    should_schedule = False
    with closing(_connect()) as conn:
        conn.execute("BEGIN")
        rows = conn.execute("SELECT data FROM samples WHERE model=? AND applied=0", (_key(manifest),)).fetchall()
        run = conn.execute("SELECT * FROM learning_runs WHERE model=?", (_key(manifest),)).fetchone()
        if tgef_adaptation.supported(payload):
            by_source = {}
            records = candidate_records(conn, payload, by_source=by_source)
            adaptation = tgef_adaptation.status(conn, payload, records, by_source, include_species)
            extra_status["tgef_adaptation"] = adaptation
            should_schedule = (adaptation["mode"] == tgef_adaptation.AUTO_FULL
                               and (adaptation["stale"] or bool(rows)))
            if adaptation["active"]:
                classes = classes + sorted(set(adaptation["positive_species"]) - set(classes))
    counts = Counter(name for row in rows if (name := json.loads(row["data"])["species"]))
    learned = {}
    if not frozen:
        rejection = {}
        with zipfile.ZipFile(resolve_manifest_asset(manifest, payload["checkpoint"])) as archive:
            info = json.loads(archive.read("manifest.json"))
            learned = info.get("metadata", {}).get("human_learning_samples", {})
            classes = info.get("classes", [])
            if 'calibration.json' in archive.namelist():
                calibration_info = json.loads(archive.read('calibration.json'))
                experiment = info.get('inference_recipe') == 'experiment_full'
                rejection = dict(box_threshold=None if experiment else calibration_info.get('box_threshold', calibration_info.get('threshold')),
                                 sequence_threshold=calibration_info.get('threshold'),
                                 gate_mode='sequence' if experiment else 'box_and_sequence',
                                 inference_recipe=info.get('inference_recipe', 'production_dual'),
                                 target_unknown_recall=calibration_info.get('target'), direction='higher_is_known')
    try:
        if extra_status:
            learned = {sid: item[0] for sid, item in records.items()}
            available, message = True, "人工确认的相似样本用于本地候选提示。"
        elif _candidate_mode(payload):
            learned = {sid: label for label, sid, _ in local_candidate_samples(payload)}
            available, message = True, "人工确认的相似样本用于本地候选提示。"
        elif not payload.get("calibration"):
            raise ValueError("当前模型缺少完整校准数据，请在设置中导入后自动继续学习。")
        else:
            calibration = resolve_manifest_asset(manifest, payload.get("calibration"))
            stamp = _calibration_stamp(calibration, payload)
            if stamp not in _CALIBRATION_CHECKS:
                _calibration(manifest, payload)
                _CALIBRATION_CHECKS.add(stamp)
            available, message = True, "人工确认或修改物种后自动学习。"
    except (OSError, ValueError, KeyError) as exc:
        available, message = False, str(exc)
    state = run["state"] if run is not None else "idle"
    if rows and state in {"ready", "idle"}:
        state = "queued"
    if not available:
        state = "blocked"
    elif run is not None:
        message = run["message"]
    if extra_status and state in ("ready", "idle") and not (run and run["last_error"]):
        if adaptation["mode"] == tgef_adaptation.AUTO_FULL:
            if adaptation["stale"]:
                message = "样本已变化，等待自动重新拟合。更新完成前，新任务使用原模型。"
            elif adaptation["active"]:
                message = f"已全量拟合 {adaptation['positive_count']} 个动物样本，所有机位的新任务使用本地分类头。"
            else:
                message = "已开启自动全量拟合，尚无有效动物样本，暂用原模型。"
        elif adaptation["active"]:
            message = ("确认样本已变更，重新应用后更新本地模型。" if adaptation["stale"]
                       else "TGEF 本地适配已启用。新识别任务使用本地模型。")
    if state == "queued":
        message = "人工校验已保存，等待后台自动学习。"
    details = {}
    if include_species:
        details["original_species"] = _original_classes(manifest, payload, info)
        details["current_species"] = classes
    if should_schedule and state not in ("blocked", "failed") and not (run and run["last_error"]):
        _ensure_learning_scheduled(manifest)
    return dict(pending_count=len(rows), species_counts=dict(counts),
                calibration_available=available, message=message, state=state,
                learned_count=len(learned), learned_species_counts=dict(Counter(learned.values())),
                class_count=len(classes), last_update=run["last_update"] if run else None,
                last_error=run["last_error"] if run else None, rejection=rejection, **details, **extra_status)


def discard_pending(model_path):
    """Clear staged supports without changing ecological labels or learned data."""
    prepare_shared_learning(model_path)
    if _key(model_path).startswith(('family:', 'candidate:')):
        key=_key(model_path)
        with _write_lock() as conn:
            pending=conn.execute('SELECT * FROM samples WHERE model=? AND applied=0',(key,)).fetchall()
            for row in pending:
                saved=conn.execute('SELECT * FROM shared_learning_committed WHERE model=? AND observation=?',
                                   (key,row['observation'])).fetchone()
                if saved is None:
                    conn.execute('DELETE FROM operations WHERE model=? AND observation=?',(key,row['observation']))
                    conn.execute('DELETE FROM samples WHERE model=? AND observation=?',(key,row['observation']))
                    continue
                keep=set()
                operation_id=saved['operation']
                while operation_id and operation_id not in keep:
                    keep.add(operation_id)
                    operation=conn.execute('SELECT previous FROM operations WHERE model=? AND observation=? AND operation=?',
                                           (key,row['observation'],operation_id)).fetchone()
                    operation_id=json.loads(operation['previous'])['operation'] if operation and operation['previous'] else None
                for operation in conn.execute('SELECT operation FROM operations WHERE model=? AND observation=?',(key,row['observation'])).fetchall():
                    if operation['operation'] not in keep:
                        conn.execute('DELETE FROM operations WHERE model=? AND observation=? AND operation=?',
                                     (key,row['observation'],operation['operation']))
                conn.execute('INSERT OR IGNORE INTO operations VALUES(?,?,?,NULL)',(key,row['observation'],saved['operation']))
                conn.execute('INSERT OR REPLACE INTO samples(model,observation,data,operation,applied,feature) VALUES(?,?,?,?,1,?)',
                             (key,row['observation'],saved['data'],saved['operation'],saved['feature']))
        return learning_status(model_path)
    with _write_lock() as conn:
        key = _key(model_path)
        conn.execute("DELETE FROM operations WHERE model=? AND observation IN "
                     "(SELECT observation FROM samples WHERE model=? AND applied=0)", (key, key))
        conn.execute("DELETE FROM samples WHERE model=? AND applied=0", (key,))
    return learning_status(model_path)


def import_calibration(model_path, calibration_path):
    from system.dinov3.deployment import publish_model

    manifest, payload, model = _load_model(model_path)
    data = _read_calibration(calibration_path, payload["encoder_sha256"])
    _recalibrate(model, data)
    with _write_lock():
        if not _same_publication(json.loads(manifest.read_bytes()),payload):
            raise ValueError('校准期间学习成果已更新，请重试导入；当前模型已保留。')
        publish_model(model, manifest, existing_manifest=payload,
                      display_name=model_display_name(payload), calibration_data=data)
    schedule_learning(model_path)
    return learning_status(manifest)


def _load_crop(data, *, tight=False):
    """Mirror ImageProcessor._crop_single_box for the active classifier."""
    import cv2

    path = Path(data["file_path"])
    stat = path.stat()
    if stat.st_size != data["size"] or stat.st_mtime_ns != data["mtime_ns"]:
        raise ValueError(f"补图源文件已改变，请重新人工确认：{path.name}")
    if data.get("frame_index") is not None:
        from .video_learning import read_frame
        try:
            frame = read_frame(path, data["frame_index"])
        except cv2.error as exc:
            raise ValueError(f"无法读取视频帧：{path.name}") from exc
        after = path.stat()
        if (after.st_size,after.st_mtime_ns) != (stat.st_size,stat.st_mtime_ns):
            raise ValueError(f"视频文件已改变，请重新核对：{path.name}")
        # Frame identity is independent of the video container's encoding.
        source_digest = hashlib.sha256(memoryview(np.ascontiguousarray(frame))).hexdigest()
    else:
        image_bytes = path.read_bytes()
        try:
            frame = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        except cv2.error as exc:
            raise ValueError(f"无法读取补图照片：{path.name}") from exc
        source_digest = hashlib.sha256(image_bytes).hexdigest()
    if frame is None:
        raise ValueError(f"无法读取补图照片：{path.name}")
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = map(int, data["bbox"])
    expansion = 0.05 if tight else 0.1
    pad_w, pad_h = int((x2-x1)*expansion), int((y2-y1)*expansion)
    left, top = max(0, x1-pad_w), max(0, y1-pad_h)
    right, bottom = min(width, x2+pad_w), min(height, y2+pad_h)
    if right <= left or bottom <= top:
        raise ValueError(f"补图检测框超出照片范围：{path.name}")
    crop = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2RGB)
    if not tight:
        ch, cw = crop.shape[:2]
        size = max(ch, cw)
        pt, pl = (size-ch)//2, (size-cw)//2
        crop = cv2.copyMakeBorder(crop, pt, size-ch-pt, pl, size-cw-pl,
                                  cv2.BORDER_CONSTANT, value=(114,114,114))
    sample_id = hashlib.sha256(str(crop.shape).encode()+crop.tobytes()).hexdigest()
    return crop, sample_id, source_digest


_UPDATE_CROP_BUFFER_BYTES = 64 * 1024**2
_UPDATE_ENCODE_BATCH_SIZE = 32


def update_model(model_path):
    from system.dinov3.runtime import read_manifest

    payload = read_manifest(model_path)
    if _candidate_mode(payload):
        from . import tgef_adaptation
        with _UPDATE_LOCK:
            path = Path(model_path).expanduser().resolve()
            result = _update_candidate_memory(path, payload)
            tgef_adaptation.refresh_for_encoder(path, payload)
            return result

    from system.dinov3.deployment import publish_model
    from system.dinov3.encoder import sha256
    from system.dinov3.runtime import load_manifest_encoder, resolve_manifest_asset
    from system.dinov3.shared_learning import encoder_compatible
    from threadpoolctl import threadpool_limits

    from system.dinov3.model import DinoV3RidgeWithinModel
    requested_model_path=str(Path(model_path).expanduser().resolve())

    # Heavy encoding and calibration happen outside the annotation transaction.
    # Before publishing, compare the snapshot again so a correction can never
    # race an older training label into the active model.
    with _UPDATE_LOCK, threadpool_limits(limits=4):
        manifest, payload, current_model = _load_model(model_path)
        manifest_snapshot = manifest.read_bytes()
        if not _same_publication(json.loads(manifest_snapshot),payload):
            return dict(updated_count=0, superseded=True)
        with _write_lock() as conn:
            if payload.get('learning_family_id'):
                conn.execute('INSERT OR IGNORE INTO samples(model,observation,data,operation,applied,feature) '
                    'SELECT model,observation,data,operation,1,feature FROM shared_learning_committed WHERE model=?',(_key(manifest),))
            rows = conn.execute("SELECT * FROM samples WHERE model=? ORDER BY observation", (_key(manifest),)).fetchall()
        pending = [row for row in rows if not row["applied"]]
        if not pending:
            return dict(updated_count=0, species_counts={}, model_path=str(manifest), message="没有待补图样本。")
        previous_samples = dict(current_model.metadata.get("human_learning_samples", {}))
        cal = _calibration(manifest, payload)
        base = current_model.metadata.get("human_learning_base")
        if base is None:
            model = current_model
            base = {"checkpoint": payload["checkpoint"], "sha256": payload["checkpoint_sha256"]}
        else:
            base_path = resolve_manifest_asset(manifest, base["checkpoint"])
            if sha256(base_path) != base["sha256"]:
                raise ValueError("学习基础模型校验失败。")
            model = DinoV3RidgeWithinModel.load(base_path)
        legacy_applied = dict(model.metadata.get("human_learning_samples", {}))
        if payload.get('learning_family_id'):
            recorded={json.loads(row['data']).get('sample_id') for row in rows}
            with closing(_connect()) as conn:
                recorded.update(json.loads(row['data']).get('sample_id') for row in conn.execute(
                    'SELECT data FROM shared_learning_committed WHERE model=?',(_key(manifest),)))
            if set(previous_samples)-recorded-set(legacy_applied):
                raise ValueError('共享档案缺少已学样本记录，保留当前模型并停止更新，避免丢失学习成果。')
        unique = {}
        vectors = {}
        pending_encode = []
        pending_ids = set()
        pending_bytes = 0
        encoder = None
        calibration_contents = {str(c).split(":")[0] for key in ("contents", "source_contents") for c in cal.get(key, [])}
        prepared = {}

        def flush_pending():
            nonlocal encoder, pending_bytes
            if not pending_encode:
                return
            if encoder is None:
                encoder = load_manifest_encoder(manifest, payload)
            ids = [sid for sid, _ in pending_encode]
            crops = [crop for _, crop in pending_encode]
            features = encoder.encode(crops, array_color="rgb")
            vectors.update(zip(ids, features))
            pending_encode.clear()
            pending_ids.clear()
            pending_bytes = 0

        try:
            for row in rows:
                data = json.loads(row["data"])
                prepared[row["observation"]] = data
                if not data["species"]:
                    continue
                reused=row['feature'] is not None and encoder_compatible(data,payload)
                loaded_crop = None
                if reused:
                    sample_id = data["sample_id"]
                    feature = np.frombuffer(row["feature"], dtype=np.float32).copy()
                    if feature.shape != (768,) or not np.isfinite(feature).all():
                        raise ValueError("已保存的学习特征无效。")
                    vectors[sample_id] = feature
                else:
                    loaded_crop, sample_id, file_digest = _load_crop(data)
                    data["sample_id"] = sample_id
                    if calibration_contents & {file_digest, sample_id}:
                        raise ValueError("补图与校准集内容重叠，请使用独立的人工确认训练样本。")
                if not reused:
                    data["encoder_sha256"] = payload["encoder_sha256"]
                    if "encoder_litert_sha256" in payload:
                        data["encoder_litert_sha256"] = payload["encoder_litert_sha256"]
                    else:
                        data.pop("encoder_litert_sha256", None)
                if sample_id in legacy_applied:
                    if legacy_applied[sample_id] != data["species"]:
                        raise ValueError("旧版学习记录存在标签冲突，请重新导出模型。")
                    continue
                if sample_id in unique and unique[sample_id]["species"] != data["species"]:
                    raise ValueError("待补图中存在相同内容、不同物种的冲突，请先修正标注。")
                unique.setdefault(sample_id, data)
                if (
                    loaded_crop is not None
                    and sample_id not in vectors
                    and sample_id not in pending_ids
                ):
                    pending_encode.append((sample_id, loaded_crop))
                    pending_ids.add(sample_id)
                    pending_bytes += loaded_crop.nbytes
                    if (
                        len(pending_encode) >= _UPDATE_ENCODE_BATCH_SIZE
                        or pending_bytes >= _UPDATE_CROP_BUFFER_BYTES
                    ):
                        flush_pending()
            flush_pending()
        finally:
            pending_encode.clear()
            pending_ids.clear()
            del encoder
        if unique:
            values = list(unique.values())
            model.partial_fit(np.stack([vectors[sid] for sid in unique]), [d["species"] for d in values],
                              [d["camera"] for d in values], [d["sequence"] for d in values])
        new_samples = {**legacy_applied, **{sid: d["species"] for sid, d in unique.items()}}
        changed = new_samples != previous_samples
        if changed:
            _recalibrate(model, cal)
        model.metadata["human_learning_base"] = base
        model.metadata["human_learning_samples"] = new_samples
        model.metadata["human_learning_operations"] = sorted({row["operation"] for row in rows})
        @contextmanager
        def commit_guard():
            with _write_lock() as conn:
                latest = conn.execute("SELECT * FROM samples WHERE model=? ORDER BY observation", (_key(manifest),)).fetchall()
                if (not _same_publication(json.loads(manifest.read_bytes()),json.loads(manifest_snapshot))
                        or [tuple(r) for r in latest] != [tuple(r) for r in rows]):
                    raise _Superseded("有新的人工校验，合并后重新学习。")
                yield
                for row in rows:
                    data = prepared[row["observation"]]
                    if data["species"]:
                        feature = vectors.get(data["sample_id"])
                        encoded = feature.astype(np.float32).tobytes() if feature is not None else None
                    else:
                        encoded = row["feature"]
                    conn.execute("UPDATE samples SET applied=1,data=?,feature=? WHERE model=? AND observation=?",
                                 (json.dumps(data, ensure_ascii=False), encoded, row["model"], row["observation"]))
                    if payload.get('learning_family_id'):
                        conn.execute('INSERT OR REPLACE INTO shared_learning_committed VALUES(?,?,?,?,?)',
                                     (row['model'],row['observation'],json.dumps(data,ensure_ascii=False),row['operation'],encoded))
                conn.execute("INSERT OR REPLACE INTO learning_runs VALUES(?,?,?,?,NULL)",
                             (_key(manifest), "ready", "人工确认样本已自动学习，下次识别生效。", datetime.now(timezone.utc).isoformat()))
        try:
            if changed:
                publish_model(model, manifest, existing_manifest=payload,
                              display_name=model_display_name(payload), calibration_data=cal,
                              publication_guard=commit_guard)
            else:
                with commit_guard():
                    pass
        except _Superseded:
            return dict(updated_count=0, superseded=True, message="有新的人工校验，合并后重新学习。")
    counts = Counter(json.loads(row["data"])["species"] for row in pending if json.loads(row["data"])["species"])
    updated_count = sum(previous_samples.get(sid) != label for sid, label in new_samples.items()) + len(set(previous_samples)-set(new_samples))
    return dict(updated_count=updated_count, species_counts=dict(counts), model_path=requested_model_path,
                message="已自动学习并重新校准，下次识别生效。")


def _run_state(model, state, message, error=None):
    with _write_lock() as conn:
        conn.execute("INSERT INTO learning_runs(model,state,message,last_error) VALUES(?,?,?,?) "
                     "ON CONFLICT(model) DO UPDATE SET state=excluded.state,message=excluded.message,last_error=excluded.last_error",
                     (_key(model), state, message, error))


def _learning_worker(model, root, control):
    _CONTEXT.root = root
    while not control["stop"]:
        control["event"].wait()
        if control["stop"]:
            break
        control["event"].clear()
        # Coalesce rapid confirmations without holding up annotation writes.
        while control["event"].wait(1.0):
            control["event"].clear()
            if control["stop"]:
                return
        model=control.get('model_path',model)
        try:
            _run_state(model, "running", "正在自动学习人工确认样本…")
            result = update_model(model)
            if result.get("superseded"):
                control["event"].set()
                continue
            if result.get("skipped_video_count") or result.get("skipped_photo_count"):
                _run_state(model, "ready", result["message"],
                           result.get("video_error") or result.get("photo_error"))
            else:
                _run_state(model, "ready", "人工确认样本已自动学习，下次识别生效。")
        except Exception as exc:
            _run_state(model, "blocked" if isinstance(exc, (ValueError, FileNotFoundError)) else "failed",
                       f"自动学习未完成：{exc}", str(exc))
        if not control["event"].is_set():
            control["idle"].set()


def _schedule_learning(model_path, *, only_if_idle):
    if not model_path or _is_fixed_dual_evidence(model_path):
        return
    model = str(Path(model_path).expanduser().resolve())
    root = _state_root()
    key = (_key(model), str(root))
    with _WORKERS_LOCK:
        control = _WORKERS.get(key)
        if control is None or control["stop"] or not control["thread"].is_alive():
            control = {"event": threading.Event(), "idle": threading.Event(), "stop": False}
            thread = threading.Thread(target=_learning_worker, args=(model, root, control),
                                      name="neri-model-learning", daemon=True)
            control["thread"] = thread
            _WORKERS[key] = control
            thread.start()
        elif only_if_idle and not control["idle"].is_set():
            return
        control["idle"].clear()
        control['model_path']=model
        control["event"].set()


def schedule_learning(model_path):
    """Notify one background worker after annotation persistence has committed."""
    _schedule_learning(model_path, only_if_idle=False)


def _ensure_learning_scheduled(model_path):
    _schedule_learning(model_path, only_if_idle=True)


def resume_learning():
    """Resume committed pending confirmations after a backend restart."""
    from . import tgef_adaptation
    from system.dinov3.runtime import read_manifest
    with closing(_connect()) as conn:
        paths = [row[0] for row in conn.execute("SELECT DISTINCT model FROM samples WHERE applied=0")]
        migrated={row[0] for row in conn.execute('SELECT alias FROM shared_learning_aliases')}
        candidates = dict(conn.execute("SELECT model,path FROM candidate_manifests"))
        # A shutdown can occur between committing crop vectors and refitting.
        for key, manifest in tgef_adaptation.automatic_paths(conn):
            if not manifest.is_file():
                continue
            try:
                payload = read_manifest(manifest)
            except (OSError, ValueError):
                continue
            if not tgef_adaptation.supported(payload) or tgef_adaptation._key(payload) != key:
                continue
            encoder_key = _candidate_key(payload)
            candidates[encoder_key] = str(manifest)
            if encoder_key not in paths and tgef_adaptation.needs_refresh(conn, payload):
                paths.append(encoder_key)
    for path in paths:
        if path in migrated:
            continue
        if path.startswith("candidate:"):
            manifest = candidates.get(path)
            if manifest and Path(manifest).is_file() and _key(manifest) == path:
                schedule_learning(manifest)
            continue
        if path.startswith('family:'):
            import importlib.util
            from system.dinov3.shared_learning import family_manifest,atomic_manifest
            path=family_manifest(_state_root(),path.removeprefix('family:'))
            if path.is_file():
                with _write_lock():
                    payload=json.loads(path.read_text('utf8'))
                    if payload.get('encoder_backend')=='pytorch' and importlib.util.find_spec('torch') is None:
                        cpu=next((value for value in payload.get('learning_encoder_variants',{}).values()
                                  if value.get('encoder_backend')=='litert'),None)
                        if cpu:
                            payload.update(cpu)
                            payload.pop('encoder_code',None)
                            atomic_manifest(path,payload)
        if Path(path).is_file():
            schedule_learning(path)


def stop_learning():
    with _WORKERS_LOCK:
        for control in _WORKERS.values():
            control["stop"] = True
            control["event"].set()
