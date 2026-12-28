"""Read reviewed camera databases without migrating them. Publish only completed imports."""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
import uuid

import numpy as np

from . import batch_learning, dinov3_learning as learning, tgef_adaptation, video_learning
from .annotation_review import review_issue
from .box_restore import whole_image_state
from .semantics import BATCH_REVIEW_SOURCES
from system.dinov3.context import camera_id_for_path
from system.dinov3.observation_support import _box_bbox, make_dinov3_observation_id
from system.dinov3.runtime import load_manifest_encoder, read_manifest


log = logging.getLogger(__name__)
_PHOTOS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
_JOBS = {}
_LOCK = threading.RLock()
_COUNTERS = ('scanned', 'total', 'processed', 'imported', 'duplicates', 'skipped',
             'conflicts', 'errors', 'reused')


class _Cancelled(Exception):
    pass


@dataclass
class _Job:
    manifest: Path
    payload: dict
    state_root: Path
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    state: str = 'scanning'
    message: str = '正在查找历史校验记录'
    stats: dict = field(default_factory=lambda: dict.fromkeys(_COUNTERS, 0))
    groups: dict = field(default_factory=dict)
    cancel: threading.Event = field(default_factory=threading.Event)
    touched: float = field(default_factory=time.monotonic)

    def check(self):
        if self.cancel.is_set():
            raise _Cancelled()

    def snapshot(self):
        self.touched = time.monotonic()
        result = dict(job_id=self.id, state=self.state, message=self.message, **self.stats)
        if self.state == 'ready':
            result['groups'] = [dict(id=i, region=g[0], camera=g[1], species=g[2], count=len(items))
                                for i, (g, items) in self.groups.items()]
        return result


@dataclass(frozen=True)
class _Sample:
    path: Path
    source: Path
    stamp: tuple
    bbox: tuple
    species: str
    observation: str
    sequence: str
    region: str
    camera: str
    metadata: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def frame_index(self):
        return self.metadata.get('frame_index')

    @property
    def track_id(self):
        return self.metadata.get('track_id')

    @property
    def video_mode(self):
        return self.metadata.get('video_mode')


def _ro(path):
    return closing(sqlite3.connect(path.as_uri()+'?mode=ro', uri=True, timeout=2))


def recent_roots():
    """Read only small request/root columns, never job result or image lists."""
    from .services import job_state_path
    path = Path(job_state_path()).resolve().with_suffix('.sqlite3')
    paths = {}
    if path.is_file():
        with _ro(path) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if 'job_inputs' in tables:
                for root, in conn.execute("SELECT root FROM job_inputs ORDER BY rowid DESC LIMIT 500"):
                    if root:
                        paths.setdefault(os.path.normcase(root), root)
            if 'jobs' in tables:
                for raw, in conn.execute("SELECT request FROM jobs ORDER BY rowid DESC LIMIT 500"):
                    try:
                        root = json.loads(raw).get('input_dir')
                    except (ValueError, TypeError, AttributeError):
                        continue
                    if isinstance(root, str) and root:
                        paths.setdefault(os.path.normcase(root), root)
    return {'roots': [p for p in paths.values() if Path(p).is_absolute() and Path(p).parent != Path(p)]}


def _camera(folder):
    for path in (folder, *folder.parents):
        if path.name.casefold() in {'dcim', 'sycam'}:
            return path.parent
    if re.fullmatch(r'\d{3}(media|photo|image|canon|recon|cam)',folder.name,re.I):
        return folder.parent
    return folder


def _usable(name):
    return learning.usable_sample_name(name)


def _image_targets(path, data, validated):
    """Keep explicit box labels, or project an unambiguous manual whole-photo label."""
    boxes = data.get('检测框')
    if not isinstance(boxes, list) or not boxes:
        return []
    if (data.get('annotation_review') or {}).get('kind') in ('risk', 'conflict') or review_issue(path, data, validated):
        return None
    # Some old databases set validation=1 on unedited predictions. A flag alone
    # cannot assign a label to a box. Require an explicit manual summary.
    whole = whole_image_state(data)
    annotation = data.get('image_annotation') or {}
    if whole.is_empty:
        return []
    count = str(annotation.get('count', data.get('物种数量', ''))).strip()
    remaining = sum(isinstance(b, dict) and not (
        b.get('feedback_status') == 'confirmed' and b.get('物种') in ('空', '无')) for b in boxes)
    project = (whole.is_manual and whole.single_species and count.isdecimal()
               and int(count) == remaining and remaining > 0)
    if annotation.get('source') not in (None, 'human'):
        project = False
    result = []
    for index, box in enumerate(boxes):
        if (not isinstance(box, dict) or box.get('frame_index') is not None
                or box.get('learning_excluded') or box.get('false_positive')):
            continue
        source = box.get('label_source')
        if source in BATCH_REVIEW_SOURCES and not batch_learning.eligible(path, box):
            continue
        name = str(box.get('物种') or box.get('species') or '').strip()
        status = str(box.get('feedback_status') or '').casefold()
        if status == 'confirmed' and (source == 'box_annotation' or source in BATCH_REVIEW_SOURCES):
            if box.get('false_positive_protected') and box.get('learning_eligible') is False:
                # Restoring a mistakenly emptied box can reinstate an AI guess.
                continue
            if not _usable(name):
                continue
            if whole.single_species and whole.single_species != name:
                return None
        elif project and status in ('', 'image_label', 'confirmed'):
            if source=='image_annotation' and name and name!=whole.single_species:
                return None
            name = whole.single_species
        else:
            continue
        rect = _box_bbox(box)
        if (not _usable(name) or len(rect)!=4 or not np.isfinite(rect).all()
                or rect[2]<=rect[0] or rect[3]<=rect[1]):
            continue
        obs = str(box.get('observation_id') or make_dinov3_observation_id(path, index, rect))
        candidates = box.get('候选项') or []
        first = candidates[0] if candidates and isinstance(candidates[0], dict) else {}
        seq = str(box.get('event_id') or first.get('event_id') or data.get('event_id')
                  or data.get('sequence_id') or f'single:{make_dinov3_observation_id(path,0)}')
        result.append((tuple(rect),name,obs,seq,{}))
    return result


def _video_targets(path, data, validated):
    """Use only explicit video-box confirmations, never a whole-clip projection."""
    boxes = data.get('检测框')
    if not isinstance(boxes, list) or not boxes:
        return []
    if (data.get('annotation_review') or {}).get('kind') in ('risk', 'conflict') or review_issue(path, data, validated):
        return None
    result = []
    for index, box in video_learning.select_video_boxes(path, data, include_clusters=True):
        if not isinstance(box, dict):
            continue
        source = box.get('label_source')
        if source in BATCH_REVIEW_SOURCES and not batch_learning.eligible(path, box):
            continue
        if box.get('false_positive_protected') and box.get('learning_eligible') is False:
            continue
        name = str(box.get('物种') or box.get('species') or '').strip()
        rect = _box_bbox(box)
        if (not _usable(name) or len(rect) != 4 or not np.isfinite(rect).all()
                or rect[2] <= rect[0] or rect[3] <= rect[1]):
            continue
        metadata = dict(video_learning.video_metadata(path, data, box))
        sequence = str(metadata.get('sequence') or box.get('event_id') or
                       f'single:{make_dinov3_observation_id(path, index, rect)}')
        metadata['sequence'] = sequence
        observation = str(box.get('observation_id') or '').strip()
        obs = observation or make_dinov3_observation_id(path, index, rect)
        result.append((tuple(rect), name, obs, sequence, metadata))
    return result


def _targets(path, data, validated):
    if video_learning.is_video(path):
        return _video_targets(path, data, validated)
    return _image_targets(path, data, validated)


def _stamp(path):
    stat = path.stat()
    return stat.st_size,stat.st_mtime_ns


def _records(db,names=None):
    with _ro(db) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if 'detections' not in tables:
            return
        select = ("SELECT d.image_filename,d.detection_json,v.is_validated FROM detections d "
                  "LEFT JOIN validation v ON v.image_filename=d.image_filename"
                  if 'validation' in tables else "SELECT d.image_filename,d.detection_json,0 FROM detections d")
        if names and len(names)<=500:
            marks=','.join('?' for _ in names)
            yield from conn.execute(select+f' WHERE d.image_filename IN ({marks})',list(names))
        else:
            yield from conn.execute(select)


def _legacy(folder, files):
    validation = folder/'validation.json'
    if not validation.is_file() or validation.is_symlink():
        return
    flags = json.loads(validation.read_text(encoding='utf-8-sig'))
    for filename in files:
        if Path(filename).suffix.lower() not in _PHOTOS:
            continue
        path = (folder/filename).with_suffix('.json')
        if path != validation and path.is_file() and not path.is_symlink():
            yield filename, path.read_bytes(), flags.get(filename) is True


def _revision(raw,validated):
    payload=raw.encode('utf-8') if isinstance(raw,str) else raw
    return hashlib.sha256(payload).digest(),validated==1


def _verify_sources(job,sources):
    # A WAL checkpoint or an edit to an unrelated photo is not a label change.
    for source,expected in sources.items():
        job.check()
        if source.is_symlink():
            raise ValueError('校验库位置已变更，请重新扫描。')
        if source.suffix.lower()=='.db':
            records=_records(source,expected)
        else:
            records=_legacy(source.parent,expected)
        found={}
        for name,raw,flag in records:
            job.check()
            if name in expected:
                found[name]=_revision(raw,flag)
        if found!=expected:
            raise ValueError('选中照片或视频的校验记录已变动，本次未写入，请重新扫描。')


def _scan(job,roots):
    groups = defaultdict(list)
    seen = set()
    unreadable=[]
    def failed(exc):
        job.stats['errors']+=1
        if exc and getattr(exc,'filename',None) and len(unreadable)<3:
            unreadable.append(str(exc.filename))
    for root in roots:
        for folder, dirs, files in os.walk(root,onerror=failed):
            job.check()
            folder=Path(folder)
            dirs[:]=sorted(d for d in dirs if not (folder/d).is_symlink()
                           and not getattr(folder/d,'is_junction',lambda:False)())
            if folder in seen:
                dirs.clear()
                continue
            seen.add(folder)
            camera=_camera(folder)
            region=str(camera.parent)
            dbs=[folder/f for f in files if f.lower()=='detections.db']
            if not dbs:
                dbs=[folder/f for f in files if f.lower().endswith('.db')]
            for db in sorted(dbs) or [None]:
                local=defaultdict(list)
                try:
                    if db and db.is_symlink():
                        continue
                    rows=_records(db) if db else _legacy(folder,files)
                    for name,raw,validated in rows:
                        job.check()
                        job.stats['scanned']+=1
                        try:
                            if (not isinstance(name,str) or Path(name).name!=name or ':' in name
                                    or (Path(name).suffix.lower() not in _PHOTOS and
                                        not video_learning.is_video(folder/name))):
                                job.stats['skipped']+=1
                                continue
                            path=folder/name
                            targets=_targets(path,json.loads(raw),validated==1)
                            if not targets or path.is_symlink():
                                job.stats['conflicts' if targets is None else 'skipped']+=1
                                continue
                            source=db or path.with_suffix('.json')
                            revision=(_stamp(path),_revision(raw,validated))
                            for rect,label,obs,seq,metadata in targets:
                                local[region,camera.name,label].append(_Sample(
                                    path,source,revision,rect,label,obs,seq,region,str(camera),
                                    metadata=dict(metadata)))
                        except (OSError,ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):
                            failed(None)
                except (OSError,ValueError,sqlite3.Error,TypeError,AttributeError):
                    failed(None)
                    if len(unreadable)<3:
                        unreadable.append(str(db or folder/'validation.json'))
                    continue
                for key,items in local.items():
                    groups[key].extend(items)
    with _LOCK:
        job.check()
        job.groups={str(i):(key,groups[key]) for i,key in enumerate(sorted(groups))}
        count=sum(len(items) for items in groups.values())
        job.message=(f"扫描了 {job.stats['scanned']} 条记录，找到 {len(groups)} 个组合、{count} 个候选框。"
                     if groups else '未找到有明确人工标注和有效检测框的照片或视频。')
        if unreadable:
            job.message+=' 以下目录或文件未能读取，已跳过：'+'、'.join(unreadable)
        job.state='ready'


def _sample_key(sample_id, frame_index):
    return sample_id if frame_index is None else (sample_id, frame_index)


def _known(conn,key):
    observations={}
    crops=defaultdict(set)
    frames=defaultdict(set)
    for obs,raw in conn.execute("SELECT observation,data FROM samples WHERE model=?", (key,)):
        data=json.loads(raw)
        observations[obs]=data
        if data.get('sample_id') and data.get('species'):
            crops[data['sample_id']].add(data['species'])
            frames[_sample_key(data['sample_id'],data.get('frame_index'))].add(data['species'])
    return observations,crops,frames


def _features(conn, payload):
    """Reuse only lossless, content-addressed embeddings from the same backend."""
    from system.dinov3.shared_learning import encoder_compatible
    features = {}
    for raw, blob in conn.execute(
            "SELECT data,feature FROM samples WHERE applied=1 AND feature IS NOT NULL "
            "AND model<>? AND length(feature)=?", (learning._candidate_key(payload),768*4)):
        data = json.loads(raw)
        sid = data.get("sample_id")
        if sid and encoder_compatible(data,payload):
            vector = np.frombuffer(blob,np.float32)
            if vector.any() and np.isfinite(vector).all():
                features[sid] = blob
    return features


def _collision(sample,sid,observations,crops,frames):
    if sample.observation in observations:
        record=observations[sample.observation]
        if (record.get('species')!=sample.species or record.get('sample_id')!=sid
                or record.get('frame_index')!=sample.frame_index):
            return 'conflicts'
    if crops.get(sid) and crops[sid]!={sample.species}:
        return 'conflicts'
    key=_sample_key(sid,sample.frame_index)
    if key in frames:
        return 'duplicates' if frames[key]=={sample.species} else 'conflicts'
    return None


def _import(job,selected):
    """Encode outside the write lock. Recheck sources and labels, then commit together."""
    import cv2
    key=learning._candidate_key(job.payload)
    if read_manifest(job.manifest)!=job.payload:
        raise ValueError('模型已变化，请重新扫描。')
    learning.prepare_shared_learning(job.manifest,job.payload)
    with closing(learning._connect()) as conn:
        observations,crops,frames=_known(conn,key)
        features=_features(conn,job.payload)
    pending={}
    pending_content=defaultdict(set)
    conflicts=set()
    batch=[]
    encoder=None
    sources=defaultdict(dict)
    for sample in selected:
        sources[sample.source][sample.path.name]=sample.stamp[1]
    _verify_sources(job,sources)
    camera_ids={}
    obs_ids={}
    def encode():
        nonlocal encoder
        job.check()
        if encoder is None:
            encoder=load_manifest_encoder(job.manifest,job.payload)
        vectors=np.asarray(encoder.encode([item[1] for item in batch], array_color='rgb'),dtype=np.float32)
        if vectors.shape!=(len(batch),768) or not np.isfinite(vectors).all() or not vectors.any(axis=1).all():
            raise ValueError('编码器返回无效特征，本次未写入。')
        for (sid,_),vector in zip(batch,vectors):
            pending[sid][2]=vector.tobytes()
        batch.clear()
    for sample in selected:
        job.check()
        job.stats['processed']+=1
        saved=observations.get(sample.observation)
        if (saved and saved.get('species')==sample.species and saved.get('sample_id')
                and saved.get('file_path')==str(sample.path) and saved.get('bbox')==list(sample.bbox)
                and saved.get('frame_index')==sample.frame_index
                and (saved.get('size'),saved.get('mtime_ns'))==sample.stamp[0]):
            job.stats['duplicates']+=1
            continue
        if saved and saved.get('species')!=sample.species:
            job.stats['conflicts']+=1
            continue
        if sample.camera not in camera_ids:
            camera_ids[sample.camera]=camera_id_for_path(Path(sample.camera)/sample.path.name)
        data=dict(file_path=str(sample.path),input_path=sample.region,bbox=list(sample.bbox),
                  species=sample.species,camera=camera_ids[sample.camera],
                  sequence=sample.sequence,
                  size=sample.stamp[0][0],mtime_ns=sample.stamp[0][1],encoder_sha256=job.payload['encoder_sha256'])
        if sample.metadata:
            data.update(sample.metadata)
        if job.payload.get('encoder_litert_sha256'):
            data['encoder_litert_sha256']=job.payload['encoder_litert_sha256']
        try:
            crop,sid,_=learning._load_crop(data,tight=True)
        except (OSError,ValueError,OverflowError,cv2.error):
            job.stats['errors']+=1
            continue
        sample_key=_sample_key(sid,sample.frame_index)
        issue=_collision(sample,sid,observations,crops,frames)
        if issue:
            job.stats[issue]+=1
            continue
        prior=obs_ids.setdefault(sample.observation,sample_key)
        if prior!=sample_key:
            conflicts.update((sample_key,prior))
            pending_content[sid].discard(sample_key)
            saved_key=pending.get(prior)
            if saved_key is not None:
                pending_content[saved_key[1].get('sample_id')].discard(prior)
            job.stats['conflicts']+=1
            continue
        sharing=pending_content.get(sid)
        if sharing and any(pending[k][1]['species']!=sample.species for k in sharing):
            for other in list(sharing):
                conflicts.add(other)
                pending_content[sid].discard(other)
            conflicts.add(sample_key)
            job.stats['conflicts']+=1
            continue
        if sample_key in pending:
            if pending[sample_key][0].species!=sample.species:
                conflicts.add(sample_key)
                pending_content[sid].discard(sample_key)
                job.stats['conflicts']+=1
            else:
                job.stats['duplicates']+=1
            continue
        data.update(sample_id=sid,history_import=job.id)
        pending[sample_key]=[sample,data,features.get(sid)]
        pending_content[sid].add(sample_key)
        if sid in features:
            continue
        batch.append((sample_key,crop))
        if len(batch)>=16:
            encode()
    if batch:
        encode()
    del encoder
    for sample_key in conflicts:
        item=pending.pop(sample_key,None)
        if item:
            sid=item[1].get('sample_id')
            if sid in pending_content:
                pending_content[sid].discard(sample_key)
            job.stats['conflicts']+=1
    job.check()
    _verify_sources(job,sources)
    # Do not hold the learning DB lock while touching removable photo drives.
    for sample_key,(item,_,_) in list(pending.items()):
        job.check()
        try:
            if _stamp(item.path)==item.stamp[0]:
                continue
        except OSError:
            pass
        del pending[sample_key]
        job.stats['errors']+=1
    imported=reused=0
    with learning._write_lock() as conn:
        job.check()
        if read_manifest(job.manifest)!=job.payload:
            raise ValueError('模型已变化，本次未写入。')
        observations,crops,frames=_known(conn,key)
        for sample_key,(sample,data,blob) in pending.items():
            job.check()
            sid=data['sample_id']
            issue=_collision(sample,sid,observations,crops,frames)
            if issue:
                job.stats[issue]+=1
                continue
            values=(key,sample.observation,json.dumps(data,ensure_ascii=False),job.id,blob)
            conn.execute("INSERT INTO samples(model,observation,data,operation,feature,applied)"
                         " VALUES(?,?,?,?,?,1)",values)
            conn.execute("INSERT OR REPLACE INTO shared_learning_committed VALUES(?,?,?,?,?)",values)
            observations[sample.observation]=data
            crops[sid].add(sample.species)
            frames[sample_key].add(sample.species)
            imported+=1
            reused+=int(sid in features)
        job.check()
    if imported:
        with closing(learning._connect()) as conn:
            if (tgef_adaptation.automatic_enabled(conn, job.payload)
                    or any(tgef_adaptation.automatic_paths(conn, key))):
                learning.schedule_learning(job.manifest)
    with _LOCK:
        job.stats['imported']=imported
        job.stats['reused']=reused
        job.message=('导入完成。已开启自动全量拟合的模型将更新有效动物样本。' if imported else
                     '没有新增样本，请检查重复、冲突或读取失败的数量。')
        job.state='done'


def _worker(job,callback,args):
    learning._CONTEXT.root=job.state_root
    try:
        callback(job,args)
    except _Cancelled:
        with _LOCK:
            job.state='cancelled'
            job.message='已取消，本次未写入样本。'
    except Exception as exc:
        log.exception('History import %s failed',job.id)
        with _LOCK:
            job.state='failed'
            job.message=f'历史样本处理失败：{exc}'
    finally:
        with _LOCK:
            job.touched=time.monotonic()
            if job.state in ('done','failed','cancelled'):
                job.groups.clear()
        del learning._CONTEXT.root


def _job(identifier):
    if identifier not in _JOBS:
        raise ValueError('导入任务已过期，请重新扫描。')
    return _JOBS[identifier]


def start_scan(model_path,roots):
    manifest=Path(model_path).expanduser().resolve()
    payload=read_manifest(manifest)
    if not tgef_adaptation.supported(payload):
        raise ValueError('请选择支持本地增量的 TGEF 模型。')
    unique=[]
    for raw in roots:
        if not raw.strip() or not Path(raw).is_absolute():
            raise ValueError('请选择有效的调查目录。')
        path=Path(raw).resolve()
        if not path.is_dir() or path==path.parent:
            raise ValueError(f'无法读取调查目录：{path}')
        if not any(path.is_relative_to(parent) for parent in unique):
            unique=[p for p in unique if not p.is_relative_to(path)]+[path]
    if not unique:
        raise ValueError('请至少选择一个调查目录。')
    with _LOCK:
        for k,item in list(_JOBS.items()):
            if item.state not in ('scanning','importing') and time.monotonic()-item.touched>1800:
                del _JOBS[k]
        if any(j.state in ('scanning','importing') for j in _JOBS.values()):
            raise RuntimeError('已有历史样本任务正在运行。')
        while len(_JOBS)>=6:
            del _JOBS[min(_JOBS,key=lambda k:_JOBS[k].touched)]
        job=_Job(manifest,payload,learning._state_root())
        _JOBS[job.id]=job
        threading.Thread(target=_worker,args=(job,_scan,unique),daemon=True).start()
        return job.snapshot()


def start_import(job_id,groups):
    with _LOCK:
        job=_job(job_id)
        if job.state!='ready' or any(j.state in ('scanning','importing') for j in _JOBS.values()):
            raise RuntimeError('请先完成扫描，勿重复提交。')
        chosen=set(groups)
        if not chosen or not chosen.issubset(job.groups):
            raise ValueError('请选择有效的区域、机位和物种。')
        selected=[s for key,(_,items) in job.groups.items() if key in chosen for s in items]
        job.groups.clear()
        job.state='importing'
        job.stats['total']=len(selected)
        job.message='正在核对源文件、去重和提取特征'
        threading.Thread(target=_worker,args=(job,_import,selected),daemon=True).start()
        return job.snapshot()


def status(job_id,cancel=False):
    with _LOCK:
        job=_job(job_id)
        if cancel:
            job.cancel.set()
            if job.state=='ready':
                job.state='cancelled'
                job.message='已取消'
                job.groups.clear()
        return job.snapshot()
