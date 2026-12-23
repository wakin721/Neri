"""A video label survives unavailable learning, and only reviewed frames are encoded."""
from contextlib import closing
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from system.backend import dinov3_learning as learning, services, video_learning as video
from system.backend.dino_feedback_api import dino_feedback_router
from system.backend.models import ValidationMarkRequest
from system.dinov3 import runtime
from system.dinov3.observation_support import (
    make_dinov3_observation_id, revert_dinov3_feedback_operation,
)
from tests.test_dinov3_box_explanation_and_feedback import _box, _write_detection_db
from tests.test_tgef_local_adaptation import manifest, apply


@pytest.fixture
def client(monkeypatch):
    app = FastAPI()
    app.include_router(dino_feedback_router())
    monkeypatch.setattr(learning, 'schedule_learning', lambda *_: None)

    class Encoder:
        def encode(self, crops, **kwargs):
            # Solid, distinct video frames give a deterministic test for frame identity.
            return np.eye(768, dtype=np.float32)[[int(x.mean()) for x in crops]]

    monkeypatch.setattr(runtime, 'load_manifest_encoder', lambda *_: Encoder())
    return TestClient(app)


def clip(tmp_path, mode='all', *, broken=False):
    root = tmp_path/'机位01'
    root.mkdir()
    path = root/'视频.avi'
    if broken:
        path.write_bytes(b'broken')
    else:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 5., (96, 96))
        assert writer.isOpened()
        for i in range(9):
            writer.write(np.full((96, 96, 3), 20 + i*20, dtype=np.uint8))
        writer.release()
    boxes = []
    for i in range(9):
        b = _box('甲', frame_index=i, timestamp=i/5., track_id='t', event_id='clip',
                 inference_recipe='tgef')
        b['observation_id'] = make_dinov3_observation_id(path, i, b['边界框'])
        boxes.append(b)
    _write_detection_db(root, [(path,dict(检测框=boxes, video_mode=mode, width=96, height=96,
                                           物种名称='甲',物种数量='1',sequence_completed=True))])
    return path,boxes


def feedback(client, model, path, box, operation, action='correct', **values):
    result = client.post('/api/dino/feedback/box', json=dict(
        classification_model_path=str(model) if model else None, input_path=str(path.parent),
        file_path=str(path), observation_id=box['observation_id'], action=action,
        feedback_operation_id=operation, **values))
    assert result.status_code == 200, result.text
    return result.json()


def mark(model, path, species, count, operation, action='update'):
    return services.mark_validation_item(ValidationMarkRequest(
        input_path=str(path.parent), file_path=str(path),
        classification_model_path=None if model is None else str(model),
        species_name=species, species_count=count, action=action,
        feedback_operation_id=operation,
    ))


def active(model):
    with closing(learning._connect()) as db:
        rows = db.execute("SELECT data,feature FROM samples WHERE model=? AND applied=1",
                          (learning._key(model),)).fetchall()
    result = {}
    for row in rows:
        d = json.loads(row['data'])
        if d['species']:
            result[d['frame_index']] = (d, np.frombuffer(row['feature'], np.float32))
    return result


def sample(model):
    with closing(learning._connect()) as db:
        rows = db.execute(
            "SELECT data,feature,operation,applied FROM samples WHERE model=?",
            (learning._key(model),),
        ).fetchall()
    assert len(rows) == 1
    row = rows[0]
    return json.loads(row['data']), row['feature'], row['operation'], row['applied']


def assert_video_metadata(record, path, boxes, mode, frame=0):
    expected = video.video_metadata(path, {'video_mode': mode}, boxes[frame])
    assert record['frame_index'] == frame
    assert record['timestamp'] == pytest.approx(boxes[frame]['timestamp'])
    assert record['track_id'] == 't'
    assert record['video_mode'] == mode
    assert record['sequence'] == expected['sequence']


@pytest.mark.parametrize('mode', ['fast', 'all'])
def test_whole_video_cancel_relabel_and_undo_preserve_metadata(client, manifest, tmp_path, mode):
    path, boxes = clip(tmp_path, mode)
    mark(manifest, path, '甲', '1', operation='video-mark')
    pending, feature, _, applied = sample(manifest)
    assert applied == 0 and feature is None
    assert_video_metadata(pending, path, boxes, mode)
    learning.update_model(manifest)
    record, _, _, applied = sample(manifest)
    assert applied == 1
    assert_video_metadata(record, path, boxes, mode)

    mark(manifest, path, None, None, operation='video-cancel', action='unverified')
    pending, feature, _, applied = sample(manifest)
    assert applied == 0 and feature is not None and pending['species'] == ''
    assert_video_metadata(pending, path, boxes, mode)
    learning.update_model(manifest)
    withdrawn, _, _, applied = sample(manifest)
    assert applied == 1 and withdrawn['species'] == ''
    assert_video_metadata(withdrawn, path, boxes, mode)

    mark(manifest, path, '乙', '1', operation='video-relabel')
    learning.update_model(manifest)
    relabeled, _, _, applied = sample(manifest)
    assert applied == 1 and relabeled['species'] == '乙'
    assert_video_metadata(relabeled, path, boxes, mode)

    learning.revert_staged_feedback(manifest, 'video-relabel')
    learning.update_model(manifest)
    withdrawn, _, _, applied = sample(manifest)
    assert applied == 1 and withdrawn['species'] == ''
    assert_video_metadata(withdrawn, path, boxes, mode)

    learning.revert_staged_feedback(manifest, 'video-cancel')
    learning.update_model(manifest)
    restored, _, _, applied = sample(manifest)
    assert applied == 1 and restored['species'] == '甲'
    assert_video_metadata(restored, path, boxes, mode)


def test_reapplying_same_video_label_repairs_applied_metadata(client, manifest, tmp_path):
    path, boxes = clip(tmp_path, 'fast')
    feedback(client, manifest, path, boxes[0], 'original', action='update', species_name='甲')
    learning.update_model(manifest)
    original, feature, _, applied = sample(manifest)
    assert applied == 1
    vector = active(manifest)[0][1].copy()
    sample_id = original['sample_id']

    corrupted = dict(original, video_mode='all')
    with learning._write_lock() as conn:
        conn.execute(
            "UPDATE samples SET data=? WHERE model=? AND observation=?",
            (json.dumps(corrupted, ensure_ascii=False), learning._key(manifest),
             boxes[0]['observation_id']),
        )

    feedback(client, manifest, path, boxes[0], 'repair', action='update', species_name='甲')
    pending, pending_feature, _, applied = sample(manifest)
    assert applied == 0 and pending_feature == feature
    assert_video_metadata(pending, path, boxes, 'fast')
    learning.update_model(manifest)
    repaired, repaired_feature, _, applied = sample(manifest)
    assert applied == 1 and repaired_feature == feature
    assert repaired['sample_id'] == sample_id
    assert_video_metadata(repaired, path, boxes, 'fast')
    assert np.array_equal(active(manifest)[0][1], vector)


def test_changed_video_frame_redo_then_undo_restores_original_identity(client, manifest, tmp_path):
    path, boxes = clip(tmp_path, 'fast')
    feedback(client, manifest, path, boxes[0], 'original', action='update', species_name='甲')
    learning.update_model(manifest)
    original, original_feature, _, applied = sample(manifest)
    assert applied == 1
    original_vector = active(manifest)[0][1].copy()

    moved = dict(boxes[4], observation_id=boxes[0]['observation_id'])
    learning.stage_feedback(
        manifest, path.parent, path, moved, 'update', 'moved-frame',
        video=video.video_metadata(path, {'video_mode': 'fast'}, moved),
    )
    pending, pending_feature, _, applied = sample(manifest)
    assert applied == 0 and pending_feature is None
    assert_video_metadata(pending, path, boxes, 'fast', frame=4)
    with learning._write_lock() as conn:
        operation = conn.execute(
            "SELECT previous FROM operations WHERE model=? AND observation=? AND operation=?",
            (learning._key(manifest), boxes[0]['observation_id'], 'moved-frame'),
        ).fetchone()
    snapshot = json.loads(operation['previous'])
    snapshot_data = json.loads(snapshot['data'])
    assert_video_metadata(snapshot_data, path, boxes, 'fast')
    assert snapshot_data['sample_id'] == original['sample_id']
    assert bytes.fromhex(snapshot['feature']) == original_feature

    learning.update_model(manifest)
    moved_record, moved_feature, _, applied = sample(manifest)
    assert applied == 1 and moved_feature is not None and moved_feature != original_feature
    assert_video_metadata(moved_record, path, boxes, 'fast', frame=4)
    assert moved_record['sample_id'] != original['sample_id']

    learning.revert_staged_feedback(manifest, 'moved-frame')
    restored, restored_feature, operation_name, applied = sample(manifest)
    assert applied == 0 and restored_feature == original_feature and operation_name == 'original'
    assert_video_metadata(restored, path, boxes, 'fast')
    assert restored['sample_id'] == original['sample_id']
    learning.update_model(manifest)
    assert set(active(manifest)) == {0}
    assert np.array_equal(active(manifest)[0][1], original_vector)


def test_fast_frame_zero_update_and_undo(client, manifest, tmp_path):
    path,boxes = clip(tmp_path,'fast')
    for i in [0,2,5,8]:
        feedback(client,manifest,path,boxes[i],f'fast-{i}')
    learning.update_model(manifest)
    learned = active(manifest)
    assert set(learned) == {0,2,5,8}
    for i,(record, vector) in learned.items():
        assert record['video_mode']=='fast' and record['track_id']=='t'
        assert record['timestamp'] == pytest.approx(i/5.)
        assert record['sequence'] == video.video_metadata(
            path, {'video_mode': 'fast'}, boxes[i])['sequence']
        assert abs(int(vector.argmax())-(20+i*20))<=2
    assert apply(manifest,['甲'])['tgef_adaptation']['positive_count']==1
    result=feedback(client,manifest,path,boxes[2],'change','update',species_name='乙')
    assert result['item']['detection_data']['检测框'][2]['物种']=='乙'
    learning.update_model(manifest)
    assert active(manifest)[2][0]['species']=='乙'
    revert_dinov3_feedback_operation(SimpleNamespace(
        classification_model_path=str(manifest),feedback_operation_id='change'))
    learning.update_model(manifest)
    assert active(manifest)[2][0]['species']=='甲'
    feedback(client,manifest,path,boxes[2],'remove','unverified')
    learning.update_model(manifest)
    assert set(active(manifest))=={0,5,8}


def test_full_video_resamples_only_reviewed_and_reverses(client, manifest, tmp_path):
    path,boxes = clip(tmp_path)
    for i in (0,1,4,7,8):
        feedback(client,manifest,path,boxes[i],f'all-{i}')
        learning.update_model(manifest)
        assert len(active(manifest))<=3
    assert set(active(manifest))=={0,4,8}
    feedback(client,manifest,path,boxes[8],'drop','empty')
    learning.update_model(manifest)
    assert set(active(manifest))=={0,4,7}
    revert_dinov3_feedback_operation(SimpleNamespace(
        classification_model_path=str(manifest), feedback_operation_id='drop'))
    learning.update_model(manifest)
    assert set(active(manifest))=={0,4,8}


def test_no_model_or_unsupported_model_still_saves(client, manifest, tmp_path):
    path,boxes = clip(tmp_path)
    payload=runtime.read_manifest(manifest)
    payload.pop('local_learning_mode')
    manifest.write_text(json.dumps(payload),encoding='utf8')
    for i,model in enumerate([None,manifest]):
        result=feedback(client,model,path,boxes[i],f'save-{i}','update',species_name='乙')
        assert result['item']['detection_data']['检测框'][i]['物种']=='乙'
        assert '已保存' in result['video_learning_message']
    assert learning.learning_status(manifest)['pending_count']==0


def test_unreadable_video_does_not_block_other_confirmations(client,manifest,tmp_path):
    path,boxes=clip(tmp_path,broken=True)
    result=feedback(client,manifest,path,boxes[0],'video-bad','update',species_name='乙')
    assert result['item']['detection_data']['检测框'][0]['物种']=='乙'
    from tests.test_dinov3_learning import stage,_write_image
    photo=tmp_path/'test.jpg'
    _write_image(photo,100)
    stage(manifest,photo,'甲','still-ok')
    done=learning.update_model(manifest)
    assert done['skipped_video_count']==1 and done['updated_count']==1
    state=learning.learning_status(manifest)
    assert state['pending_count']==0 and state['learned_species_counts']=={'甲':1}


def test_queue_failure_is_not_a_failed_label(client,manifest,tmp_path,monkeypatch):
    path,boxes=clip(tmp_path)
    def unavailable(*args,**kwargs):
        raise RuntimeError('unavailable')
    monkeypatch.setattr(learning,'prepare_shared_learning',unavailable)
    result=feedback(client,manifest,path,boxes[1],'unavailable','update',species_name='乙')
    assert '已保存' in result['video_learning_message']
    assert result['item']['detection_data']['检测框'][1]['物种']=='乙'


def test_selection_is_per_track_and_species_and_skips_predictions():
    def reviewed(i, name='甲', track='T', **kwargs):
        return _box(name,frame_index=i,track_id=track,feedback_status='confirmed',
                    label_source='box_annotation',**kwargs)
    data=dict(video_mode='all',检测框=[
        reviewed(0),reviewed(1),reviewed(2),reviewed(51),reviewed(100),
        reviewed(22,'乙'),reviewed(6,track='U'),reviewed(5,'空'),
        reviewed(-1),reviewed(None),reviewed(23,learning_excluded=True),
        _box('甲',frame_index=50),reviewed(7,'Unknown')])
    selected=video.select_video_boxes(Path('test.mov'),data)
    assert [i for i,_ in selected]==[0,3,4,5,6]
    assert not video.select_video_boxes(Path('test.jpg'),data)
