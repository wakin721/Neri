"""Exercise maintenance decisions without touching a real GPU, user files or network."""
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace

import pytest

from system.backend import tensorrt_setup as setup


@pytest.mark.parametrize("cuda,cc,sm", [
    ("13.2", (12, 0), "120"), ("13.0", (8, 6), "86"), ("13.2", (8, 9), "89"),
    ("13.2", (7, 5), "75"), ("12.8", (8, 6), None), (None, (8, 9), None),
    ("13.0", (6, 1), None), ("13.0", (12, 9), None),
])
def test_builder_tracks_local_device(cuda, cc, sm):
    expected = None if not sm else f"nvinfer_builder_resource_sm{sm}_10.dll"
    assert setup.supported_arch(cuda, cc) == expected


@pytest.mark.parametrize("mode,runtime", [("auto","cpu"), ("litert","cpu"), ("pytorch","gpu")])
def test_other_runtimes_never_install_trt(mode, runtime, monkeypatch):
    monkeypatch.setattr(setup, "_prepare", lambda *a: pytest.fail("unexpected build"))
    assert setup.prepare({}, mode, runtime) == ([], [])


def test_download_checks_hash_and_preserves_existing_file(tmp_path, monkeypatch):
    payload = b"verified"
    asset = ("https://example.invalid/a.whl", sha256(payload).hexdigest())
    path = tmp_path / "a.whl"
    path.write_bytes(b"previous")
    monkeypatch.setattr(setup.urllib.request, "urlopen", lambda *a, **kw: BytesIO(b"corrupt"))
    with pytest.raises(ValueError, match="校验失败"):
        setup.fetch_checked(asset, tmp_path, print)
    assert path.read_bytes() == b"previous"
    monkeypatch.setattr(setup.urllib.request, "urlopen", lambda *a, **kw: BytesIO(payload))
    assert setup.fetch_checked(asset, tmp_path, print).read_bytes() == payload
    monkeypatch.setattr(setup.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("cache miss"))
    assert setup.fetch_checked(asset, tmp_path, print) == path


def test_range_mismatch_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "LIB_SIZE", 10)
    response = BytesIO(b"unexpected")
    response.status = 206
    response.headers = {"Content-Range": "bytes 1-10/11"}
    monkeypatch.setattr(setup.urllib.request, "urlopen", lambda *a, **kw: response)
    with pytest.raises(ValueError, match="文件范围"):
        setup._download_libraries("https://example.invalid/a", tmp_path/"download", print)


def test_failed_activation_rolls_back(tmp_path):
    target, staged = tmp_path/"live", tmp_path/"new"
    target.mkdir()
    staged.mkdir()
    (target/"old").touch()
    (staged/"candidate").touch()
    with pytest.raises(RuntimeError):
        setup.install_directory(staged, target, lambda: False)
    assert (target/"old").is_file() and (staged/"candidate").is_file()


@pytest.mark.parametrize("larch,encoder,expected", [
    (True, True, []), (False, True, ["Larch"]), (True, False, ["DINOv3"]),
    (False, False, ["Larch", "DINOv3"]),
])
def test_independent_automatic_builds(tmp_path, monkeypatch, larch, encoder, expected):
    from system.backend import maintenance, dinov3_maintenance as worker
    from system.dinov3 import tensorrt_encoder, tensorrt_video
    (tmp_path/"scripts").mkdir()
    (tmp_path/"scripts/build_dinov3_tensorrt.py").touch()
    (tmp_path/"toolkit/video_trt/runtime").mkdir(parents=True)
    monkeypatch.setattr(tensorrt_encoder, "_BUNDLE", tmp_path/"toolkit/dinov3_trt")
    monkeypatch.setattr(tensorrt_video, "_BUNDLE", tmp_path/"toolkit/video_trt")
    monkeypatch.setattr(maintenance, "project_root", lambda:tmp_path)
    monkeypatch.setattr(maintenance, "_write_status", lambda *a, **kw:None)
    monkeypatch.setattr(setup, "_hardware", lambda:"sm86")
    monkeypatch.setattr(setup, "_runtime_ready", lambda:True)
    monkeypatch.setattr(setup, "_encoder_source", lambda c:(tmp_path/"official.json", "weights"))
    monkeypatch.setattr(worker, "_inspect_existing_tensorrt", lambda:{"available":larch})
    monkeypatch.setattr(worker, "_find_larch_weights", lambda *a, **kw:tmp_path/"larch.pt")
    monkeypatch.setattr(worker, "_install_tensorrt_bundle_files", lambda *a:None)
    monkeypatch.setattr(tensorrt_encoder, "available_weights", lambda:(
        "weights" if encoder or tensorrt_encoder._BUNDLE.exists() else None))
    monkeypatch.setattr(setup.shutil, "disk_usage", lambda d:SimpleNamespace(free=8*1024**3))
    downloads = []
    def tools(*args):
        downloads.append("resources")
        return tmp_path, tmp_path
    monkeypatch.setattr(setup, "unpack_tools", tools)
    monkeypatch.setattr(setup, "compile_plan", lambda *args:args[-1].mkdir())
    built, errors = setup.prepare({}, "auto", "gpu")
    assert not errors and built == expected
    assert len(downloads) == int(bool(expected))


def test_unavailable_tools_degrade_gracefully(monkeypatch):
    def fail(*args):
        raise OSError("offline")
    monkeypatch.setattr(setup, "_prepare", fail)
    built, errors = setup.prepare({}, "auto", "gpu")
    assert not built and "offline" in errors[0]
