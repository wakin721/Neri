"""Exercise the application entry points and decisions, including rollback."""
from contextlib import closing
import json
from pathlib import Path
import threading

import numpy as np
import pytest
from fastapi import HTTPException

from system.backend import dinov3_learning as learning, model_services
from system.backend.dino_feedback_api import TgefAdaptationRequest, dino_feedback_router
from system.dinov3.encoder import sha256
from system.dinov3.runtime import load_dinov3_model, read_manifest
from system.dinov3.tgef_local import LocalGate
from tests.test_dinov3_tgef import fixture_arrays


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path/"state"))
    encoder = tmp_path/"encoder.tflite"
    encoder.write_bytes(b"dummy")
    head = tmp_path/"tgef.npz"
    np.savez(head, **dict(fixture_arrays(), threshold=-100., encoder_sha256="a"*64))
    path = tmp_path/"test.neri.json"
    path.write_text(json.dumps(dict(
        schema_version=1, backend="dinov3", architecture="dinov3_vitb16", feature_dim=768,
        preprocessing="letterbox224_imagenet", event_aggregation="complete_sequence",
        requires_detector=True, supports_video_all=False, supports_video_fast=True,
        inference_recipe="tgef", head_type="tgef", display_name="TGEF", encoder_backend="litert",
        local_learning_mode="candidate_memory_v1", encoder_sha256="a"*64,
        encoder_litert_sha256=sha256(encoder), encoder_weights=encoder.name,
        checkpoint=head.name, checkpoint_sha256=sha256(head))), encoding="utf8")
    return path


def add(path, observation, species, x, *, source="survey", event=None):
    payload = read_manifest(path)
    data = dict(sample_id=observation, species=species, camera="cam", sequence=event or observation,
                input_path=source, encoder_sha256=payload['encoder_sha256'],
                encoder_litert_sha256=payload['encoder_litert_sha256'])
    with learning._write_lock() as conn:
        conn.execute("INSERT OR REPLACE INTO samples VALUES(?,?,?,?,1,?)",
                     (learning._candidate_key(payload), observation, json.dumps(data),
                      observation, np.asarray(x, np.float32).tobytes()))


def apply(path, positive=(), negative=(), enabled=True, revision=None, **extra):
    endpoint = next(r.endpoint for r in dino_feedback_router().routes
                    if r.path == "/api/dino/learning/tgef-adaptation")
    if revision is None:
        revision = learning.learning_status(path)['tgef_adaptation']['revision']
    return endpoint(TgefAdaptationRequest(
        classification_model_path=str(path), positive_species=list(positive),
        negative_species=list(negative), enabled=enabled, revision=revision, **extra))


def load(path, **kwargs):
    return load_dinov3_model(path, encoder_factory=lambda *a,**k: None, **kwargs)


def test_end_to_end_update_reapply_and_disable(manifest):
    old = load(manifest)
    digest = sha256(manifest.parent/"tgef.npz")
    e = np.eye(6,768)
    add(manifest,"1","甲",e[0])
    add(manifest,"2","丙",e[4],event="bird")
    add(manifest,"3","丙",e[4],event="bird")
    add(manifest,"4","丁",e[5])
    add(manifest,"5","丙",e[3],source="elsewhere")
    status = apply(manifest,["甲","丙"],["丁"],source="survey")
    info = status['tgef_adaptation']
    assert info['mode']=="manual"
    assert info['active'] and not info['stale'] and info['source']=="survey"
    assert info['positive_count']==2 and info['negative_count']==1
    assert status['original_species']==['甲','乙'] and status['current_species']==['甲','乙','丙']
    assert status['class_count']==3
    assert {s['path'] for s in info['sources']}=={'survey','elsewhere'}
    assert sha256(manifest.parent/"tgef.npz")==digest
    runtime = load(manifest)
    assert runtime.classifier.model_fingerprint != old.classifier.model_fingerprint
    assert runtime.model.bank_x.shape==(6,768)
    assert runtime.classifier.classes==('甲','乙','丙')
    assert load(manifest,use_shared_learning=False).classifier.classes==old.classifier.classes
    assert [c.name for c in model_services._load_dinov3_model_classes(
        manifest,read_manifest(manifest))]==['甲','乙','丙']
    res=runtime.classifier.classify_features(e[[4,4,5]],sharpness=[1,1,1],
                camera_ids=['a']*3,sequence_ids=['one','one','two'])
    assert all(p.species=='丙' and p.accepted for p in res[:2])
    assert not res[-1].accepted
    apply(manifest,["甲","丙"],["丁"],source="survey")
    assert load(manifest).model.bank_x.shape==(6,768)
    add(manifest,"2","甲",e[4])
    assert learning.learning_status(manifest)['tgef_adaptation']['stale']
    with pytest.raises(HTTPException) as ex:
        apply(manifest,["甲"],revision=info['revision'])
    assert ex.value.status_code==409
    off=apply(manifest,enabled=False)
    assert not off['tgef_adaptation']['active'] and off['learned_count']==5
    assert load(manifest).classifier.model_fingerprint==old.classifier.model_fingerprint
    assert off['current_species']==['甲','乙']


@pytest.mark.parametrize("positive,negative", [([],[]),(["甲"],["甲"]),(["丙"],["甲"]),
                                             (["甲"],["不存在"]),(["未知物种"],[])])
def test_invalid_selection_keeps_existing_snapshot(manifest,positive,negative):
    add(manifest,'1','甲',np.eye(1,768)[0])
    add(manifest,'2','丙',np.eye(2,768)[1])
    apply(manifest,['丙'])
    old = load(manifest).classifier.model_fingerprint
    with pytest.raises(HTTPException) as ex:
        apply(manifest,positive,negative)
    assert ex.value.status_code==400
    assert load(manifest).classifier.model_fingerprint==old


def test_profile_thresholds_negative_veto_and_ties():
    x = np.eye(3,768)
    vals=np.array([.8,.7])
    query=np.stack([x[0],x[0]])
    for profile,similarity,expected in [('standard',.94,[True,True]),('strict',.94,[False,False]),
                                        ('strict',.8,[True,False])]:
        neg=np.array([similarity*x[0]+np.sqrt(1-similarity**2)*x[2]])
        gate=LocalGate(x[:2],np.array(['a','b']),neg,profile)
        assert gate.accept(query,np.array(['a','a']),vals).tolist()==expected
        assert not gate.accept(query,np.array(['b','b']),vals).any()
    tied=LocalGate(query,np.array(['a','b']),x[2:],'standard')
    assert not tied.accept(query,np.array(['a','a']),vals).any()


def test_correction_during_fit_does_not_publish(manifest,monkeypatch):
    from system.dinov3 import tgef_local
    x=np.eye(2,768)
    add(manifest,'1','甲',x[0])
    real=tgef_local.fit_delta
    def edit(*args):
        result=real(*args)
        add(manifest,'1','乙',x[0])
        return result
    monkeypatch.setattr(tgef_local,'fit_delta',edit)
    with pytest.raises(HTTPException) as ex:
        apply(manifest,['甲'])
    assert ex.value.status_code==409
    assert not learning.learning_status(manifest)['tgef_adaptation']['active']


def test_actual_photo_learning_and_revert(manifest,tmp_path,monkeypatch):
    from tests.test_dinov3_learning import stage, _write_image
    from system.dinov3 import runtime
    class Encoder:
        def encode(self, images, **kwargs):
            return np.eye(len(images),768)
    monkeypatch.setattr(runtime,'load_manifest_encoder',lambda *a,**k:Encoder())
    photo=tmp_path/'photo.jpg'
    _write_image(photo,123)
    stage(manifest,photo,'丙','test-op')
    with pytest.raises(HTTPException) as ex:
        apply(manifest,['丙'])
    assert ex.value.status_code==409
    learning.update_model(manifest)
    status=apply(manifest,['丙'],source=str(tmp_path.resolve()))
    assert status['tgef_adaptation']['positive_count']==1
    learning.revert_staged_feedback(manifest,'test-op')
    learning.update_model(manifest)
    assert learning.learning_status(manifest)['tgef_adaptation']['stale']
    assert apply(manifest,enabled=False)['learned_count']==0


def test_auto_full_trains_every_crop_and_preserves_screened_without_local_veto(manifest):
    from tests.test_tgef_screened import screened_arrays
    from system.dinov3.tgef_local import fit_delta, restore
    head = manifest.parent / 'tgef.npz'
    np.savez(head, **screened_arrays(), encoder_sha256="a"*64)
    payload = read_manifest(manifest)
    payload["checkpoint_sha256"] = sha256(head)
    manifest.write_text(json.dumps(payload), encoding="utf8")
    before = load(manifest)
    e = np.eye(7, 768)
    add(manifest, '1', '甲', e[0]*3, event='same')
    add(manifest, '2', '丙', e[4], event='same')
    add(manifest, '3', '丙', e[5], event='same')
    add(manifest, '4', '丙', e[6], source='another-camera')
    for i, name in enumerate(('人员', '车辆', '空', 'Unknown', '未定', 'animal', '拒识/Unknown', '人')):
        add(manifest, 'excluded-' + str(i), name, e[1])
    status = apply(manifest, mode='auto_full')
    info = status['tgef_adaptation']
    assert info['active'] and not info['stale'] and info['mode'] == 'auto_full'
    assert info['positive_count'] == info['eligible_count'] == 4
    assert info['negative_count'] == 0 and status['current_species'] == ['甲', '乙', '丙']
    active = load(manifest)
    assert active.model.screened is not None and active.model.local_gate is None
    assert active.model.bank_x.shape == (8, 768)
    assert len(active.classifier.local_sample_provider()) == 4
    expected = restore(before.model, fit_delta(before.model, e[[0,4,5,6]],
                       ['甲','丙','丙','丙'], ['cam']*4, np.empty((0,768))), 'standard')
    np.testing.assert_allclose(active.model.coef, expected.coef, atol=1e-8)
    assert active.classifier.model_fingerprint != before.classifier.model_fingerprint
    assert sha256(head) == payload['checkpoint_sha256']
    assert apply(manifest, enabled=False, mode='auto_full')['tgef_adaptation']['mode'] == 'off'
    assert load(manifest).classifier.model_fingerprint == before.classifier.model_fingerprint
    assert learning.learning_status(manifest)['tgef_adaptation']['eligible_count'] == 4
    learning.update_model(manifest)
    assert load(manifest).classifier.classes == ('甲', '乙')


def test_auto_full_empty_add_correct_and_undo_last_sample(manifest, tmp_path, monkeypatch):
    from tests.test_dinov3_learning import stage, _write_image
    from system.dinov3 import runtime
    calls = []
    class Encoder:
        def encode(self, images, **kwargs):
            calls.append(len(images))
            return np.eye(len(images), 768, k=4)
    monkeypatch.setattr(runtime, 'load_manifest_encoder', lambda *a, **kw: Encoder())
    first = apply(manifest, mode='auto_full')['tgef_adaptation']
    assert first['mode'] == 'auto_full' and not first['active']
    photo = tmp_path/'test.jpg'
    _write_image(photo, 42)
    stage(manifest, photo, '丙', 'initial')
    learning.update_model(manifest)
    assert load(manifest).classifier.classes == ('甲','乙','丙')
    stage(manifest, photo, '丁', 'correction')
    assert learning.learning_status(manifest)['tgef_adaptation']['stale']
    learning.update_model(manifest)
    assert load(manifest).classifier.classes == ('甲','乙','丁')
    learning.revert_staged_feedback(manifest,'correction')
    learning.update_model(manifest)
    assert load(manifest).classifier.classes == ('甲','乙','丙')
    learning.revert_staged_feedback(manifest,'initial')
    learning.update_model(manifest)
    info = learning.learning_status(manifest)['tgef_adaptation']
    assert info['mode'] == 'auto_full' and not info['active'] and not info['stale']
    assert load(manifest).classifier.classes == ('甲','乙')
    assert calls == [1]


def test_default_auto_full_never_reenables_after_rollback_during_fit(manifest, monkeypatch):
    from system.dinov3 import tgef_local
    from system.backend import tgef_adaptation
    x = np.eye(3,768)
    add(manifest, '1', '甲', x[0])
    add(manifest, '2', '丙', x[1])
    payload = read_manifest(manifest)
    assert not tgef_adaptation.snapshot_id(payload)
    real = tgef_local.fit_delta
    def rollback(*args):
        delta = real(*args)
        apply(manifest, mode='auto_full', enabled=False)
        return delta
    monkeypatch.setattr(tgef_local,'fit_delta',rollback)
    learning.update_model(manifest)
    assert learning.learning_status(manifest)['tgef_adaptation']['mode'] == 'off'
    assert not tgef_adaptation.snapshot_id(payload)


def test_auto_full_rejects_manual_filters_and_stale_configuration(manifest):
    start = learning.learning_status(manifest)['tgef_adaptation']['revision']
    add(manifest, '1', '甲', np.eye(1,768)[0])
    with pytest.raises(HTTPException) as ex:
        apply(manifest, mode='auto_full', source='survey')
    assert ex.value.status_code == 400
    with pytest.raises(HTTPException) as ex:
        apply(manifest, mode='auto_full', revision=start)
    assert ex.value.status_code == 409
    assert not learning.learning_status(manifest)['tgef_adaptation']['active']


def test_default_auto_full_background_worker_and_restart(manifest, tmp_path, monkeypatch):
    from system.dinov3 import runtime
    from tests.test_dinov3_learning import stage, _write_image
    class Encoder:
        def encode(self, images, **kwargs):
            return np.eye(len(images), 768, k=5)
    monkeypatch.setattr(runtime, 'load_manifest_encoder', lambda *args, **kwargs: Encoder())
    photo = tmp_path/'auto.jpg'
    _write_image(photo, 88)
    stage(manifest, photo, '新种', 'op-auto')
    key = (learning._key(manifest), str(learning.default_state_root()))
    learning.schedule_learning(manifest)
    assert learning._WORKERS[key]['idle'].wait(30)
    assert load(manifest).classifier.classes == ('甲', '乙', '新种')
    learning.revert_staged_feedback(manifest,'op-auto')
    learning.schedule_learning(manifest)
    assert learning._WORKERS[key]['idle'].wait(30)
    assert load(manifest).classifier.classes == ('甲', '乙')
    # Crash between admitting a feature and publishing the refit.
    add(manifest, 'extra', '丙', np.eye(1, 768, k=6)[0])
    learning.resume_learning()
    assert learning._WORKERS[key]['idle'].wait(30)
    assert learning.learning_status(manifest)['tgef_adaptation']['active']
    assert load(manifest).classifier.classes == ('甲', '乙', '丙')


def test_auto_full_is_scoped_to_release_and_refreshes_from_shared_encoder(manifest, tmp_path):
    peer = tmp_path / 'peer.neri.json'
    payload = read_manifest(manifest)
    head = tmp_path/'other.npz'
    np.savez(head, **dict(fixture_arrays(), threshold=-8., encoder_sha256="a"*64))
    peer.write_text(json.dumps(dict(payload, checkpoint=head.name, checkpoint_sha256=sha256(head))))
    add(manifest, 'a', '丙', np.eye(1,768,k=3)[0])
    apply(manifest, mode='auto_full')
    assert learning.learning_status(peer)['tgef_adaptation']['mode'] == 'auto_full'
    add(peer, 'b', '丁', np.eye(1,768,k=4)[0])
    learning.update_model(peer)
    assert set(load(peer).classifier.classes) == {'甲','乙','丙','丁'}
    assert set(load(manifest).classifier.classes) == {'甲','乙','丙','丁'}
    apply(peer, enabled=False)
    add(peer, 'c', '戊', np.eye(1,768,k=5)[0])
    learning.update_model(peer)
    assert learning.learning_status(peer)['tgef_adaptation']['mode'] == 'off'
    assert load(peer).classifier.classes == ('甲','乙')
    assert '戊' in load(manifest).classifier.classes


def test_default_auto_full_fits_existing_samples_on_load_once(manifest, monkeypatch):
    from system.dinov3 import tgef_local
    calls = []
    real = tgef_local.fit_delta
    def counted(*args):
        calls.append(1)
        return real(*args)
    monkeypatch.setattr(tgef_local, 'fit_delta', counted)
    empty = learning.learning_status(manifest)['tgef_adaptation']
    assert empty['mode'] == 'auto_full' and not empty['active'] and not empty['stale']
    add(manifest, 'existing', '丙', np.eye(1,768,k=4)[0])
    pending = learning.learning_status(manifest)['tgef_adaptation']
    assert pending['mode'] == 'auto_full' and pending['stale'] and not pending['active']
    active = load(manifest)
    assert calls == [1]
    assert active.classifier.classes == ('甲','乙','丙')
    info = learning.learning_status(manifest)['tgef_adaptation']
    assert info['mode'] == 'auto_full' and info['active'] and not info['stale']
    assert info['positive_count'] == 1
    learning.update_model(manifest)
    load(manifest)
    assert calls == [1]


def test_status_poll_schedules_default_auto_once_without_resetting_worker(manifest, monkeypatch):
    add(manifest, 'existing', '丙', np.eye(1,768,k=4)[0])
    started = threading.Event()
    release = threading.Event()
    calls = []
    real = learning.update_model
    def blocked(path):
        if str(Path(path).resolve()) != str(manifest.resolve()):
            return real(path)
        calls.append(1)
        started.set()
        assert release.wait(30)
        return real(path)
    monkeypatch.setattr(learning, 'update_model', blocked)
    key = (learning._key(manifest), str(learning.default_state_root()))
    try:
        first = learning.learning_status(manifest)['tgef_adaptation']
        assert first['mode'] == 'auto_full' and first['stale'] and not first['active']
        assert started.wait(5)
        control = learning._WORKERS[key]
        for _ in range(3):
            learning.learning_status(manifest)
        assert not control['event'].is_set()
        assert not control['idle'].is_set()
        release.set()
        assert control['idle'].wait(30)
        assert calls == [1]
        info = learning.learning_status(manifest)['tgef_adaptation']
        assert info['active'] and not info['stale']
        assert calls == [1]
    finally:
        release.set()


def test_default_auto_full_explicit_off_persists_across_restart_and_load(manifest, monkeypatch):
    from system.dinov3 import tgef_local
    calls = []
    real = tgef_local.fit_delta
    def counted(*args):
        calls.append(1)
        return real(*args)
    monkeypatch.setattr(tgef_local, 'fit_delta', counted)
    add(manifest, 'existing', '丙', np.eye(1,768,k=4)[0])
    off = apply(manifest, enabled=False)['tgef_adaptation']
    assert off['mode'] == 'off' and not off['active'] and off['eligible_count'] == 1
    learning.resume_learning()
    learning.update_model(manifest)
    assert load(manifest).classifier.classes == ('甲','乙')
    info = learning.learning_status(manifest)['tgef_adaptation']
    assert info['mode'] == 'off' and not info['active']
    assert calls == []


def test_legacy_manual_configuration_is_not_replaced_by_default_auto(manifest):
    from system.backend import tgef_adaptation
    add(manifest, 'existing', '甲', np.eye(1,768,k=0)[0])
    manual = apply(manifest, ['甲'])['tgef_adaptation']
    assert manual['mode'] == 'manual' and manual['active']
    payload = read_manifest(manifest)
    with closing(learning._connect()) as conn:
        saved, _ = tgef_adaptation._settings(conn, payload)
    assert 'mode' not in saved
    add(manifest, 'new', '丁', np.eye(1,768,k=5)[0])
    learning.update_model(manifest)
    info = learning.learning_status(manifest)['tgef_adaptation']
    assert info['mode'] == 'manual' and info['active'] and info['stale']
    assert load(manifest).classifier.classes == ('甲','乙')


def test_is_animal_label_matches_auto_full_filter():
    from system.backend.tgef_adaptation import is_animal_label
    assert is_animal_label(' 甲 ')
    assert is_animal_label('丙')
    for label in ('人员', '车辆', '空', 'Unknown', '未定', 'animal', '拒识/Unknown', '甲、乙'):
        assert not is_animal_label(label)
    assert not is_animal_label(None)


def test_batch_cr_photo_failure_is_skipped_without_blocking_valid_sample(manifest, tmp_path):
    payload = read_manifest(manifest)
    key = learning._candidate_key(payload)
    vector = np.eye(1,768,k=4)[0].astype(np.float32)
    valid = dict(sample_id='valid', species='丙', camera='cam', sequence='valid',
                 encoder_sha256=payload['encoder_sha256'],
                 encoder_litert_sha256=payload['encoder_litert_sha256'])
    missing = tmp_path/'missing.jpg'
    broken = dict(file_path=str(missing), bbox=[0,0,10,10], species='丁',
                  camera='cam', sequence='broken', size=1, mtime_ns=1,
                  encoder_sha256=payload['encoder_sha256'],
                  encoder_litert_sha256=payload['encoder_litert_sha256'])
    empty = tmp_path/'empty.jpg'
    empty.write_bytes(b'')
    corrupt = dict(broken, file_path=str(empty), sequence='corrupt',
                   size=0, mtime_ns=empty.stat().st_mtime_ns)
    with learning._write_lock() as conn:
        conn.execute("INSERT INTO samples VALUES(?,?,?,?,0,?)",
                     (key, 'broken', json.dumps(broken, ensure_ascii=False), 'cr:batch', None))
        conn.execute("INSERT INTO samples VALUES(?,?,?,?,0,?)",
                     (key, 'corrupt', json.dumps(corrupt, ensure_ascii=False), 'cr:batch', None))
        conn.execute("INSERT INTO samples VALUES(?,?,?,?,0,?)",
                     (key, 'valid', json.dumps(valid, ensure_ascii=False), 'cr:batch', vector.tobytes()))
    result = learning.update_model(manifest)
    assert result['updated_count'] == 1
    assert result['skipped_video_count'] == 0
    assert result['skipped_photo_count'] == 2
    assert result['video_error'] is None
    assert result['photo_error'] and any(
        name in result['photo_error'] for name in ('missing.jpg', 'empty.jpg'))
    assert '2 个照片检测框' in result['message']
    assert load(manifest).classifier.classes == ('甲','乙','丙')
    with closing(learning._connect()) as conn:
        rows = conn.execute("SELECT observation, applied FROM samples WHERE model=?",
                            (key,)).fetchall()
    assert [(row['observation'], row['applied']) for row in rows] == [('valid', 1)]


def test_revert_staged_feedback_accepts_resolved_candidate_key(manifest, tmp_path):
    from tests.test_dinov3_learning import stage, _write_image
    photo = tmp_path/'moved.jpg'
    _write_image(photo, 55)
    stage(manifest, photo, '丙', 'cr:revert')
    key = learning._key(manifest)
    moved = tmp_path/'moved.neri.json'
    manifest.rename(moved)
    try:
        learning.revert_staged_feedback(key, 'cr:revert')
    finally:
        moved.rename(manifest)
    with closing(learning._connect()) as conn:
        assert conn.execute("SELECT 1 FROM samples WHERE model=?", (key,)).fetchone() is None
