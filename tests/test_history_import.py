"""Exercise a read-only history scan, selective import and candidate-memory publication."""
from contextlib import closing
import json
import sqlite3
import threading
import time

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from system.backend import history_import as history, dinov3_learning as learning, video_learning
from system.backend.dino_feedback_api import dino_feedback_router
from system.backend.semantics import BATCH_REVIEW_SOURCES
from system.dinov3.encoder import sha256
from tests.test_tgef_local_adaptation import manifest, apply, load, fixture_arrays


@pytest.fixture
def api(monkeypatch):
    app=FastAPI()
    app.include_router(dino_feedback_router())
    client=TestClient(app)
    def call(op,code=200,**kwargs):
        response=client.post('/api/dino/learning/history/'+op,json=kwargs)
        assert response.status_code==code,response.text
        return response.json()
    return call


class Encoder:
    def __init__(self):
        self.processed=0
    def encode(self,crops,*,array_color):
        assert array_color=='rgb'
        self.processed+=len(crops)
        return np.eye(768,dtype=np.float32)[[int(c.mean()) for c in crops]]


@pytest.fixture
def encoder(monkeypatch):
    e=Encoder()
    monkeypatch.setattr(history,'load_manifest_encoder',lambda *args:e)
    return e


def picture(camera,name,level):
    camera.mkdir(parents=True,exist_ok=True)
    f=camera/name
    cv2.imencode('.png',np.full((48,64,3),level,np.uint8))[1].tofile(f)
    return f


def clip(camera,name,levels):
    camera.mkdir(parents=True,exist_ok=True)
    f=camera/name
    writer=cv2.VideoWriter(str(f),cv2.VideoWriter_fourcc(*'MJPG'),10,(64,48))
    assert writer.isOpened()
    try:
        for level in levels:
            writer.write(np.full((48,64,3),level,np.uint8))
    finally:
        writer.release()
    return f


def box(name='甲',source='box_annotation',**options):
    return dict({'物种':name,'边界框':[4,3,40,35],'label_source':source,
                 'feedback_status':'confirmed'},**options)


def save(camera,f,data,validated=0):
    with closing(sqlite3.connect(camera/'detections.db')) as c:
        c.executescript('CREATE TABLE IF NOT EXISTS detections(base_name TEXT PRIMARY KEY,'
                        'image_filename TEXT,detection_json TEXT);'
                        'CREATE TABLE IF NOT EXISTS validation(image_filename TEXT PRIMARY KEY,is_validated INT);')
        c.execute('INSERT OR REPLACE INTO detections VALUES (?,?,?)',(f.stem,f.name,json.dumps(data)))
        c.execute('INSERT OR REPLACE INTO validation VALUES (?,?)',(f.name,validated))
        c.commit()
    return f


def put(camera,name,level,data,validated=0):
    return save(camera,picture(camera,name,level),data,validated)


def put_video(camera,name,levels,data,validated=0):
    return save(camera,clip(camera,name,levels),data,validated)


def wait(api,result):
    until=time.monotonic()+10
    while result['state'] in ('scanning','importing'):
        assert time.monotonic()<until
        time.sleep(.01)
        result=api('status',job_id=result['job_id'])
    return result


def scan(api,manifest,*paths):
    state=wait(api,api('scan',classification_model_path=str(manifest),roots=list(map(str,paths))))
    assert state['state']=='ready',state
    return state


def run(api,preview,groups=None):
    ids=[item['id'] for item in preview['groups']] if groups is None else groups
    return wait(api,api('import',job_id=preview['job_id'],groups=ids))


@pytest.mark.parametrize("batch_source", ["cluster_review", "similar_review"])
def test_scope_dedup_repeated_import_and_adaptation(api,manifest,tmp_path,encoder,batch_source):
    root=tmp_path/'surveys'
    cam=root/'甲区'/'01'
    put(cam,'one.png',22,{'检测框':[box('乙',batch_source,learning_eligible=False),
                                     box('未确认',feedback_status='automatic')]})
    put(cam,'duplicate.png',22,{'检测框':[box('乙')]})
    put(cam,'different.png',27,{'检测框':[box('丙')]})
    put(root/'乙区'/'01','other.png',26,{'检测框':[box('乙')]})
    put(root/'甲区'/'02'/'DCIM'/'PHOTO','third.png',28,{'检测框':[box('乙')]})
    original=sha256(cam/'detections.db')
    state=scan(api,manifest,cam,root,root)
    assert state['scanned']==5
    assert len(state['groups'])==4
    group,=[g for g in state['groups'] if g['region']==str(cam.parent) and
            g['camera']=='01' and g['species']=='乙']
    assert group['count']==2
    api('import',400,job_id=state['job_id'],groups=['not-a-group'])
    after=run(api,state,[group['id'],group['id']])
    assert after['state']=='done' and after['total']==2
    assert after['imported']==after['duplicates']==encoder.processed==1
    api('import',409,job_id=state['job_id'],groups=[group['id']])
    assert sha256(cam/'detections.db')==original
    key=(learning._key(manifest),str(learning.default_state_root()))
    assert learning._WORKERS[key]['idle'].wait(30)
    status=learning.learning_status(manifest,True)
    assert status['learned_species_counts']=={'乙':1}
    assert status['tgef_adaptation']['sources']==[dict(path=str(cam.parent),species_counts={'乙':1})]
    assert status['tgef_adaptation']['mode']=='auto_full'
    assert status['tgef_adaptation']['active']
    apply(manifest,['乙'],source=str(cam.parent))
    done=run(api,scan(api,manifest,cam))
    assert done['duplicates']==2 and done['imported']==1 and encoder.processed==2
    assert learning.learning_status(manifest)['tgef_adaptation']['stale']
    assert '丙' not in load(manifest).classifier.classes
    assert apply(manifest,['乙','丙'],source=str(cam.parent))['class_count']==3
    again=run(api,scan(api,manifest,cam))
    assert again['imported']==0 and again['duplicates']==3 and encoder.processed==2


def test_legacy_image_and_exclusions(api,manifest,tmp_path,encoder):
    cam=tmp_path/'area'/'02'
    raw={'边界框':[1,2,30,31],'物种':'自动结果'}
    put(cam,'old.png',1,{'检测框':[raw],'物种名称':'甲','物种数量':'1','最低置信度':'人工校验'},1)
    put(cam,'image.png',2,{'image_annotation':dict(source='human',species='乙',count='1'),
        '检测框':[box('乙','image_annotation',feedback_status='image_label',learning_eligible=False)]})
    put(cam,'auto.png',3,{'检测框':[raw]})
    put(cam,'ambiguous.png',4,{'检测框':[raw,raw],'物种名称':'乙','物种数量':1},1)
    put(cam,'multiple.png',5,{'检测框':[raw],'物种名称':'甲、乙','物种数量':'2'},1)
    put(cam,'empty.png',6,{'检测框':[box('空')]})
    put(cam,'zero.png',7,{'检测框':[box('甲')],'最低置信度':'人工校验','物种数量':0,'物种名称':'空'})
    put(cam,'unknown.png',8,{'检测框':[box('Unknown')]})
    put(cam,'withdrawn.png',9,{'检测框':[box(learning_excluded=True)]})
    put(cam,'partial.png',10,{'检测框':[raw,box('丙')]})
    put(cam,'bad.png',11,{'检测框':[box(边界框=[10,0,3,1])]})
    put(cam,'video.mov',12,{'检测框':[box()]})
    put(cam,'restored.png',13,{'检测框':[box(false_positive_protected=True,learning_eligible=False)]})
    put(cam,'deleted.png',14,{'检测框':[box()]}).unlink()
    old=picture(tmp_path/'area'/'03','legacy.png',15)
    old.with_suffix('.json').write_text(json.dumps({'检测框':[raw],'物种名称':'丁','物种数量':'1',
                                                     '最低置信度':'人工校验'}))
    (old.parent/'validation.json').write_text(json.dumps({old.name:True}))
    state=scan(api,manifest,tmp_path/'area')
    assert state['errors']==1
    assert {g['species'] for g in state['groups']}==set('甲乙丙丁')
    assert run(api,state)['imported']==4
    assert not (old.parent/'detections.db').exists()


def test_flag_alone_unresolved_names_and_corrupt_cameras(api,manifest,tmp_path,encoder):
    cam=tmp_path/'region'/'01'
    put(cam,'guess.png',10,{'物种名称':'野猪','物种数量':1,
                            '检测框':[{'边界框':[2,3,10,15],'物种':'野猪'}]},1)
    put(cam,'unknown.png',11,{'检测框':[box('未定')]},1)
    put(cam,'confirmed.png',12,{'检测框':[box('甲')]})
    broken=cam.parent/'02'
    broken.mkdir()
    (broken/'detections.db').write_bytes(b'broken file')
    st=scan(api,manifest,cam.parent)
    assert st['errors']==1 and str(broken) in st['message']
    assert len(st['groups'])==1 and st['groups'][0]['species']=='甲'
    assert run(api,st)['imported']==1


def test_cancel_and_failed_encoder_are_atomic(api,manifest,tmp_path,encoder,monkeypatch):
    path=tmp_path/'A'/'cam'
    put(path,'a.png',26,{'检测框':[box()]})
    started=threading.Event()
    resume=threading.Event()
    def block(*args,**kwargs):
        started.set()
        assert resume.wait(8)
        return np.ones((1,768))
    monkeypatch.setattr(encoder,'encode',block)
    st=scan(api,manifest,path)
    task=api('import',job_id=st['job_id'],groups=['0'])
    assert started.wait(5)
    api('cancel',job_id=st['job_id'])
    resume.set()
    assert wait(api,task)['state']=='cancelled'
    assert learning.learning_status(manifest)['learned_count']==0
    monkeypatch.setattr(encoder,'encode',lambda *a,**k:np.zeros((1,768)))
    assert run(api,scan(api,manifest,path))['state']=='failed'
    assert learning.learning_status(manifest)['learned_count']==0


def test_collision_and_history_changes(api,manifest,tmp_path,encoder):
    path=tmp_path/'A'/'cam'
    put(path,'a.png',26,{'检测框':[box()]})
    put(path,'b.png',26,{'检测框':[box('乙')]})
    result=run(api,scan(api,manifest,path))
    assert result['conflicts']==2 and result['imported']==0
    st=scan(api,manifest,path)
    with closing(sqlite3.connect(path/'detections.db')) as c:
        c.execute('UPDATE detections SET detection_json=? WHERE image_filename=?',
                  (json.dumps({'检测框':[box('丙')]}),'a.png'))
        c.commit()
    assert run(api,st)['state']=='failed'
    assert learning.learning_status(manifest)['learned_count']==0


def test_unrelated_camera_edits_do_not_invalidate_a_selection(api,manifest,tmp_path,encoder):
    path=tmp_path/'A'/'cam'
    put(path,'a.png',26,{'检测框':[box()]})
    st=scan(api,manifest,path)
    put(path,'b.png',27,{'检测框':[box('乙')]})
    assert run(api,st)['imported']==1
    assert learning.learning_status(manifest)['learned_species_counts']=={'甲':1}


def test_same_filename_different_cameras_and_reuse(api,manifest,tmp_path,encoder):
    cam=tmp_path/'area'/'01'
    f=put(cam,'same.png',17,{'检测框':[box('乙')]})
    put(cam.parent/'02','same.png',33,{'检测框':[box('丙')]})
    payload=history.read_manifest(manifest)
    learning.prepare_shared_learning(manifest,payload)
    _,sid,_=learning._load_crop(dict(file_path=str(f),bbox=[4,3,40,35],
        size=f.stat().st_size,mtime_ns=f.stat().st_mtime_ns),tight=True)
    cached=dict(sample_id=sid,species='乙',encoder_sha256=payload['encoder_sha256'],
                encoder_litert_sha256=payload['encoder_litert_sha256'])
    with learning._write_lock() as conn:
        conn.execute('INSERT INTO samples VALUES(?,?,?,?,1,?)',
                     ('other','prior',json.dumps(cached),'prior',np.eye(1,768,dtype='f').tobytes()))
    result=run(api,scan(api,manifest,cam.parent))
    assert result['imported']==2 and result['reused']==1 and encoder.processed==1
    assert learning.learning_status(manifest)['learned_species_counts']=={'乙':1,'丙':1}


def test_newer_label_is_protected_and_unreadable_image_skipped(api,manifest,tmp_path,encoder):
    cam=tmp_path/'area'/'01'
    put(cam,'a.png',6,{'检测框':[box('乙',observation_id='manual')]})
    broken=put(cam,'b.png',8,{'检测框':[box('甲')]})
    broken.write_bytes(b'')
    put(cam,'c.png',20,{'检测框':[box('丙')]})
    st=scan(api,manifest,cam)
    from tests.test_tgef_local_adaptation import add
    add(manifest,'manual','丁',np.eye(1,768)[0])
    result=run(api,st)
    assert result['conflicts']==1 and result['errors']==1 and result['imported']==1
    assert learning.learning_status(manifest)['learned_species_counts']=={'丁':1,'丙':1}


@pytest.mark.parametrize("batch_source", ["cluster_review", "similar_review"])
def test_video_scan_metadata_clusters_exclusions_and_modes(
        api,manifest,tmp_path,encoder,monkeypatch,batch_source):
    cam=tmp_path/'video_area'/'01'
    frames=[30,90,150,210,240]
    boxes=[
        box('甲',track_id='track-a',frame_index=0,observation_id='v:a:0'),
        box('甲',track_id='track-a',frame_index=1,observation_id='v:a:1'),
        box('甲',track_id='track-a',frame_index=2,observation_id='v:a:2'),
        box('甲',track_id='track-a',frame_index=3,observation_id='v:a:3'),
        box('甲',track_id='track-a',frame_index=4,observation_id='v:a:4'),
        box('乙',batch_source,learning_eligible=False,track_id='track-b',
            frame_index=1,observation_id='v:b:1'),
        box('丙',feedback_status='automatic',track_id='track-auto',frame_index=1),
        box('空',track_id='track-empty',frame_index=1),
        box('Unknown',track_id='track-unknown',frame_index=1),
        box('甲',learning_excluded=True,track_id='track-withdrawn',frame_index=1),
        box('甲',false_positive=True,track_id='track-false-positive',frame_index=1),
        box('甲',false_positive_protected=True,learning_eligible=False,
            track_id='track-protected',frame_index=1),
        box('丙','image_annotation',feedback_status='image_label',learning_eligible=False,
            track_id='track-projected',frame_index=1),
        box('空',batch_source,learning_eligible=False,
            track_id='track-cluster-empty',frame_index=1),
        box('甲',track_id='track-invalid',frame_index=1,边界框=[8,8,4,4]),
    ]
    tracked=put_video(cam,'tracked.avi',frames,{
        'video_mode':'all','classification_scope':'video_track',
        '物种名称':'丙','物种数量':'1','最低置信度':'人工校验','检测框':boxes})
    auto = video_learning.select_video_boxes(tracked, {'video_mode': 'all', '检测框': boxes})
    assert {b['track_id'] for _,b in auto} == {'track-a'}
    put_video(cam,'summary.avi',[70,70],{
        'video_mode':'fast','最低置信度':'人工校验','物种名称':'丁','物种数量':'1',
        '检测框':[{'物种':'丁','边界框':[4,3,40,35],'track_id':'summary',
                    'frame_index':0}]})
    put_video(cam,'risky.avi',[100,100],{
        'video_mode':'fast','annotation_review':{'kind':'risk'},
        '检测框':[box('戊',track_id='risky',frame_index=0)]})

    captured=[]
    original=history._Sample
    def capture(*args,**kwargs):
        sample=original(*args,**kwargs)
        captured.append(sample)
        return sample
    monkeypatch.setattr(history,'_Sample',capture)
    state=scan(api,manifest,cam)
    assert state['scanned']==3 and state['conflicts']==1
    assert {(g['species'],g['count']) for g in state['groups']}=={('甲',3),('乙',1)}
    assert {s.species for s in captured}=={'甲','乙'}
    tracked_samples=[s for s in captured if s.species=='甲']
    assert {s.frame_index for s in tracked_samples}=={0,2,4}
    assert all(s.track_id=='track-a' and s.video_mode=='all'
               and s.metadata['sequence']==s.sequence for s in tracked_samples)
    cluster,=[s for s in captured if s.species=='乙']
    assert cluster.frame_index==1 and cluster.track_id=='track-b'

    result=run(api,state)
    assert result['imported']==4 and result['duplicates']==0 and result['errors']==0
    assert encoder.processed==4
    payload=history.read_manifest(manifest)
    key=learning._candidate_key(payload)
    with closing(learning._connect()) as conn:
        rows={obs:json.loads(raw) for obs,raw in conn.execute(
            'SELECT observation,data FROM samples WHERE model=? AND applied=1',(key,))}
    assert set(rows)=={f'v:a:{index}' for index in (0,2,4)}|{'v:b:1'}
    expected_sequence=video_learning.video_metadata(
        tracked,{'video_mode':'all','classification_scope':'video_track'},boxes[0])['sequence']
    for index in (0,2,4):
        data=rows[f'v:a:{index}']
        assert data['frame_index']==index
        assert data['track_id']=='track-a' and data['video_mode']=='all'
        assert data['sequence']==expected_sequence and data['file_path']==str(tracked)
    cluster_data=rows['v:b:1']
    assert cluster_data['species']=='乙' and cluster_data['frame_index']==1
    assert cluster_data['track_id']=='track-b' and cluster_data['video_mode']=='all'
    assert cluster_data['sequence']!=expected_sequence


def test_video_frame_identity_dedup_and_repeat_import(api,manifest,tmp_path,encoder):
    cam=tmp_path/'video_repeat'/'01'
    boxes=[box('甲',track_id='track-a',frame_index=index) for index in range(3)]
    put_video(cam,'loop.avi',[60,60,60],{'video_mode':'fast','检测框':boxes})
    result=run(api,scan(api,manifest,cam))
    assert result['imported']==3 and result['duplicates']==0
    assert encoder.processed==3
    payload=history.read_manifest(manifest)
    key=learning._candidate_key(payload)
    with closing(learning._connect()) as conn:
        rows=[(obs,json.loads(raw)) for obs,raw in conn.execute(
            'SELECT observation,data FROM samples WHERE model=? AND applied=1',(key,))]
    assert len(rows)==3
    assert {data['frame_index'] for _,data in rows}=={0,1,2}
    assert len({obs for obs,_ in rows})==3
    assert len({data['sample_id'] for _,data in rows})==1
    assert len({data['sequence'] for _,data in rows})==1
    again=run(api,scan(api,manifest,cam))
    assert again['imported']==0 and again['duplicates']==3
    assert encoder.processed==3


def test_video_track_species_shares_one_event(api,manifest,tmp_path,encoder):
    cam=tmp_path/'video_events'/'01'
    boxes=[
        box('甲',track_id='track-a',frame_index=index) for index in (0,1,2)
    ]+[
        box('甲',track_id='track-b',frame_index=index) for index in (3,4)
    ]
    put_video(cam,'tracks.avi',[30,90,150,210,240],{'video_mode':'fast','检测框':boxes})
    result=run(api,scan(api,manifest,cam))
    assert result['imported']==5 and encoder.processed==5
    payload=history.read_manifest(manifest)
    key=learning._candidate_key(payload)
    with closing(learning._connect()) as conn:
        rows=[json.loads(raw) for raw, in conn.execute(
            'SELECT data FROM samples WHERE model=? AND applied=1',(key,))]
    first={data['sequence'] for data in rows if data['track_id']=='track-a'}
    second={data['sequence'] for data in rows if data['track_id']=='track-b'}
    assert len(first)==1 and len(second)==1 and first!=second
    status=apply(manifest,['甲'])
    assert status['tgef_adaptation']['positive_count']==2


def test_video_conflicts_are_atomic(api,manifest,tmp_path,encoder):
    cam=tmp_path/'video_conflict'/'01'
    put_video(cam,'conflict.avi',[40,40],{
        'video_mode':'fast',
        '检测框':[
            box('甲',track_id='track-a',frame_index=0,observation_id='a'),
            box('乙',track_id='track-b',frame_index=0,observation_id='b'),
        ]})
    result=run(api,scan(api,manifest,cam))
    assert result['state']=='done' and result['imported']==0 and result['conflicts']==2
    assert learning.learning_status(manifest)['learned_count']==0


def test_explicitly_disabled_default_does_not_auto_fit_import(api,manifest,tmp_path,encoder):
    apply(manifest,enabled=False)
    cam=tmp_path/'disabled'/'01'
    put(cam,'one.png',27,{'检测框':[box('丙')]})
    result=run(api,scan(api,manifest,cam))
    assert result['state']=='done' and result['imported']==1
    key=(learning._key(manifest),str(learning.default_state_root()))
    assert key not in learning._WORKERS
    status=learning.learning_status(manifest)
    assert status['tgef_adaptation']['mode']=='off'
    assert not status['tgef_adaptation']['active']
    assert load(manifest).classifier.classes==('甲','乙')


def test_import_refreshes_other_enabled_release_same_encoder(
        api,manifest,tmp_path,encoder):
    payload=history.read_manifest(manifest)
    head=tmp_path/'other.npz'
    np.savez(head, **dict(fixture_arrays(), threshold=-9., encoder_sha256=payload['encoder_sha256']))
    peer=tmp_path/'peer.neri.json'
    peer.write_text(json.dumps(dict(payload, checkpoint=head.name,
                                    checkpoint_sha256=sha256(head))))
    apply(manifest,mode='auto_full')
    apply(peer,enabled=False)
    cam=tmp_path/'shared'/'01'
    put(cam,'one.png',27,{'检测框':[box('丙')]})
    result=run(api,scan(api,peer,cam))
    assert result['state']=='done' and result['imported']==1
    key=(learning._key(peer),str(learning.default_state_root()))
    assert learning._WORKERS[key]['idle'].wait(30)
    assert learning.learning_status(peer)['tgef_adaptation']['mode']=='off'
    assert '丙' in load(manifest).classifier.classes
    assert '丙' not in load(peer).classifier.classes


@pytest.mark.parametrize("batch_source", BATCH_REVIEW_SOURCES)
def test_batch_history_import_uses_eligibility_for_images_and_video(
        api,manifest,tmp_path,encoder,batch_source):
    apply(manifest,enabled=False)
    cam=tmp_path/'batch_labels'/'01'
    put(cam,'people.png',22,{'检测框':[box('人员',batch_source,learning_eligible=False)]})
    put(cam,'legacy.png',27,{'检测框':[box('丙',batch_source,learning_eligible=False)]})
    put_video(cam,'mixed.avi',[30,60],{
        'video_mode':'fast',
        '检测框':[
            box('车辆',batch_source,learning_eligible=False,track_id='bad',
                frame_index=0,observation_id='v:bad:0'),
            box('乙',batch_source,learning_eligible=False,track_id='good',
                frame_index=1,observation_id='v:good:1'),
        ]})
    state=scan(api,manifest,cam)
    assert state['state']=='ready' and state['scanned']==3
    assert {group['species'] for group in state['groups']}=={'乙','丙'}
    result=run(api,state)
    assert result['state']=='done' and result['imported']==2 and result['conflicts']==0
    status=learning.learning_status(manifest,True)
    assert status['learned_species_counts']=={'乙':1,'丙':1}
