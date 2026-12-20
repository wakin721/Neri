"""Exercise the application entry points and decisions, including rollback."""
import json
from pathlib import Path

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
