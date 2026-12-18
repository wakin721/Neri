import hashlib

import pytest

from system.dinov3 import runtime, tensorrt_encoder


def test_profile_requires_the_same_encoder_hardware_and_runtime():
    profile = dict(schema=1, encoder_sha256='a'*64, gpu='RTX', cc=[12, 0],
                   cuda='13.2', trt='10', max_batch=32)
    args = dict(digest='a'*64, device_name='RTX', capability=(12, 0), cuda='13.2', version='10')
    assert tensorrt_encoder.check_profile(profile, **args) == 32
    for key in profile:
        with pytest.raises(ValueError):
            tensorrt_encoder.check_profile(dict(profile, **{key: None}), **args)


def test_encoder_only_uses_a_local_opt_in(tmp_path, monkeypatch):
    from system.dinov3 import encoder
    monkeypatch.setattr(tensorrt_encoder, '_ROOT', tmp_path)
    monkeypatch.setattr(tensorrt_encoder, '_BUNDLE', tmp_path/'no-engine')
    monkeypatch.delenv('NERI_DINOV3_TRT_DIR', raising=False)
    (tmp_path/'weights.pth').write_bytes(b'test')
    (tmp_path/'code').mkdir()
    path = tmp_path/'a.neri.json'
    cfg = dict(encoder_weights='weights.pth', encoder_code='code',
               encoder_sha256=hashlib.sha256(b'test').hexdigest(),
               inference_recipe='tgef', tensorrt_dir='untrusted')
    monkeypatch.setattr(encoder, 'DinoV3Encoder', lambda *a, **kw: 'torch')
    monkeypatch.setattr(tensorrt_encoder, 'TensorRTEncoder', lambda *a, **kw: kw['tensorrt_dir'])
    assert runtime.load_manifest_encoder(path, cfg) == 'torch'
    assert runtime.load_manifest_encoder(path, cfg, tensorrt_dir='local') == 'local'
    monkeypatch.setenv('NERI_DINOV3_TRT_DIR', 'explicit')
    assert runtime.load_manifest_encoder(path, cfg, device='cuda:0') == 'explicit'
    assert runtime.load_manifest_encoder(path, cfg, device='cpu') == 'torch'
    assert runtime.load_manifest_encoder(path, dict(cfg, inference_recipe='other')) == 'torch'
    with pytest.raises(ValueError, match='SHA-256'):
        runtime.load_manifest_encoder(path, dict(cfg, encoder_sha256='a'*64))


def test_auto_and_worker_preference_are_independent_of_larch(tmp_path, monkeypatch):
    from system.dinov3 import encoder
    monkeypatch.delenv('NERI_DINOV3_TRT_DIR', raising=False)
    monkeypatch.setattr(tensorrt_encoder, '_ROOT', tmp_path)
    (tmp_path/'temp').mkdir()
    (tmp_path/'weights.pth').write_bytes(b'abc')
    (tmp_path/'code').mkdir()
    payload = dict(encoder_weights='weights.pth', encoder_code='code', inference_recipe='tgef',
                   encoder_sha256=hashlib.sha256(b'abc').hexdigest())
    path = tmp_path/'test.neri.json'
    monkeypatch.setattr(encoder, 'DinoV3Encoder', lambda *a, **kw: 'native')
    monkeypatch.setattr(tensorrt_encoder, 'has_profile', lambda: True)
    monkeypatch.setattr(tensorrt_encoder, 'preferred_encoder', lambda *a, **kw: 'accelerated')
    for mode in ['auto', 'tensorrt_fp16']:
        assert runtime.load_manifest_encoder(path, payload, model_acceleration=mode) == 'accelerated'
    for mode in ['litert', 'pytorch']:
        assert runtime.load_manifest_encoder(path, payload, model_acceleration=mode) == 'native'
    assert runtime.load_manifest_encoder(path, payload, device='cpu') == 'native'
    assert runtime.load_manifest_encoder(path, payload) == 'accelerated'
    (tmp_path/'temp/settings.json').write_text('{"model_acceleration":"pytorch"}')
    assert runtime.load_manifest_encoder(path, payload) == 'native'
    assert runtime.load_manifest_encoder(path, payload, model_acceleration='auto') == 'accelerated'


def test_unsupported_or_failed_engine_keeps_pytorch_precision(monkeypatch):
    monkeypatch.setattr(tensorrt_encoder, 'available_weights', lambda device:'digest')
    def fail(*a, **kw):
        raise RuntimeError('failed to deserialize')
    monkeypatch.setattr(tensorrt_encoder, 'TensorRTEncoder', fail)
    monkeypatch.setattr(tensorrt_encoder, 'DinoV3Encoder', lambda *a, **kw: kw['cuda_bfloat16'])
    for digest in ('different','digest'):
        assert tensorrt_encoder.preferred_encoder('w', 'src', digest, device='cuda',
                                                 cuda_bfloat16=True)


def test_runtime_failure_retries_current_and_later_batches(monkeypatch):
    import torch
    import numpy as np
    from contextlib import nullcontext
    from types import SimpleNamespace
    from system.dinov3.tensorrt_video import encoder_metadata
    encoder = object.__new__(tensorrt_encoder.TensorRTEncoder)
    encoder.device = 'cpu'
    encoder.batch_size = 2
    encoder._fallback = None
    encoder.plan_hash = 'example'
    monkeypatch.setattr(tensorrt_encoder, '_failed_plan', None)
    monkeypatch.setattr(torch.cuda, 'device', lambda device: nullcontext())
    attempts = []
    def fail(batch):
        attempts.append(len(batch))
        raise RuntimeError('execution failed')
    def retry(batch):
        return np.array([[float(sample[0,0,0])] for sample in batch])
    encoder._infer = fail
    encoder._fallback_factory = lambda: SimpleNamespace(encode_preprocessed=retry)
    detector = SimpleNamespace(dinov3_classifier=SimpleNamespace(encoder=encoder))
    assert encoder_metadata(detector)['classifier_backend'] == 'tensorrt'
    data = [torch.full((3,224,224),float(i)) for i in range(3)]
    assert encoder.encode_preprocessed(data).ravel().tolist()==[0.,1.,2.]
    assert attempts == [2]
    assert encoder_metadata(detector)['classifier_backend'] == 'pytorch'
    assert tensorrt_encoder._failed_plan == 'example'


def test_maintenance_and_status_require_matching_gpu_tgef(monkeypatch):
    from types import SimpleNamespace
    from system.backend.dinov3_maintenance import _encoder_status
    from system.backend.acceleration import backend_summary
    model = SimpleNamespace(backend='dinov3', inference_recipe='tgef', path='model.neri.json')
    component = {'manifest':model.path}
    config = dict(encoder_backend='pytorch',inference_recipe='tgef',encoder_sha256='abc')
    monkeypatch.setattr(runtime,'read_manifest',lambda path: config)
    monkeypatch.setattr(tensorrt_encoder, 'available_weights', lambda:'abc')
    assert tensorrt_encoder.compatible_model(model, 'abc')
    assert not tensorrt_encoder.compatible_model(model, 'xyz')
    assert _encoder_status('gpu','auto',component)[0]=='tensorrt_fp16'
    assert _encoder_status('gpu','pytorch',component)[0]=='pytorch'
    assert _encoder_status('cpu','auto',component)[0]=='litert'
    config['encoder_backend']='litert'
    assert not tensorrt_encoder.compatible_model(model,'abc')
    assert _encoder_status('gpu','auto',component)[0]=='pytorch'
    result = SimpleNamespace(detection_data={'detector_backend':'pytorch', 'classifier_backend':'tensorrt'})
    assert backend_summary([result])=='PyTorch，分类特征 TensorRT FP16'
