"""A new component generation must not break the deployed single-model clients."""
import hashlib
import io
import json
import urllib.error
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from server.model_distribution.app import create_app
from server.model_distribution.config import DistributionConfig
from system.backend import dinov3_environment
from system.backend import maintenance
from system.backend.validation_fast import _is_joint_model
from system.dinov3.distribution import DinoV3DistributionClient, DinoV3DistributionError


@pytest.mark.parametrize("head", ["tgef", "partzoom_hybrid_with_history"])
def test_release_can_collect_reviewed_local_candidates_only_when_opted_in(tmp_path, head):
    path = tmp_path / "classifier.neri.json"
    payload = dict(backend="dinov3", head_type=head)
    path.write_text(json.dumps(payload))
    assert not _is_joint_model(path)
    payload["local_learning_mode"] = "candidate_memory_v1"
    path.write_text(json.dumps(payload))
    assert _is_joint_model(path)


def test_download_progress_survives_status_being_polled_on_windows(tmp_path, monkeypatch):
    status = tmp_path / "status.json"
    monkeypatch.setattr(maintenance, "maintenance_status_path", lambda: status)
    maintenance._write_status({"state": "running", "progress": 89}, replace=True)
    replace = type(status).replace
    observed = []

    def locked_once(path, destination):
        observed.append(maintenance.read_maintenance_status()["progress"])
        if len(observed) == 1:
            raise PermissionError("sharing violation")
        return replace(path, destination)

    monkeypatch.setattr(type(status), "replace", locked_once)
    maintenance._write_status({"progress": 90})
    assert observed == [89, 89]
    assert maintenance.read_maintenance_status()["progress"] == 90


@pytest.fixture
def service(tmp_path):
    for runtime in ("cpu", "gpu"):
        for channel in ("preview", "current"):
            target = tmp_path / channel / runtime
            target.mkdir(parents=True)
            (target / "payload").write_bytes((runtime + channel).encode())
    config = DistributionConfig(
        tmp_path / "state", openlist_token="test", dinov3_current_root=tmp_path / "current",
        dinov3_root=tmp_path / "preview/gpu", dinov3_cpu_root=tmp_path / "preview/cpu",
        dinov3_gpu_drive_root="/Neri_Data/Model/gpu",
        dinov3_cpu_drive_root="/Neri_Data/Model/cpu",
    )
    with TestClient(create_app(config)) as http:
        def opener(request, timeout):
            r = http.request(request.method, request.full_url, content=request.data,
                             headers=dict(request.header_items()))
            if r.status_code >= 400:
                raise urllib.error.HTTPError(request.full_url, r.status_code, r.text,
                                             r.headers, io.BytesIO(r.content))
            stream = io.BytesIO(r.content)
            stream.status, stream.headers = r.status_code, r.headers
            return stream

        def client(**kwargs):
            return DinoV3DistributionClient("http://127.0.0.1/v1", opener=opener, **kwargs)
        yield http, client


@pytest.mark.parametrize("runtime", ["cpu", "gpu"])
def test_preview_isolation_and_reuse(tmp_path, service, runtime):
    http, make = service
    old = make(runtime=runtime).fetch_manifest()
    installed = tmp_path / "installed"
    client = make(current=True, runtime=runtime, installed_dir=installed)
    latest = client.fetch_manifest()
    assert latest.files[0].path == f"DINOv3/current/{runtime}/payload"
    assert old.files[0].sha256 == hashlib.sha256((runtime + "preview").encode()).hexdigest()
    assert old.manifest_id != latest.manifest_id
    row = latest.files[0]
    assert http.post("/v1/dinov3/direct", json={
        "manifest_id": old.manifest_id, "path": row.path, "sha256": row.sha256,
    }).status_code == 409
    client.download_tree("", installed)
    assert (installed / "payload").read_bytes() == (runtime + "current").encode()
    client._download_entry = lambda *a, **kw: pytest.fail("unchanged file downloaded again")
    client.download_tree("", tmp_path / "staged")
    assert (tmp_path / "staged/payload").read_bytes() == (installed / "payload").read_bytes()


def test_update_check_compares_bytes_without_starting_maintenance(tmp_path, service, monkeypatch):
    _, make = service
    installed = tmp_path / "installed"
    installed.mkdir()
    monkeypatch.setattr(dinov3_environment, "get_model_layout",
                        lambda: SimpleNamespace(dinov3_root=installed))
    monkeypatch.setattr(dinov3_environment, "DinoV3DistributionClient", make)
    app = FastAPI()
    app.include_router(dinov3_environment.dinov3_environment_router())
    path = "/api/environment/dinov3-update?runtime_choice=cpu"
    with TestClient(app) as http:
        assert http.get(path).json()["download_bytes"] == len(b"cpucurrent")
        assert not list(installed.iterdir())
        (installed / "payload").write_bytes(b"cpucurrent")
        assert http.get(path).json()["available"] is False
        (installed / "payload").write_bytes(b"cpubadfile")
        assert http.get(path).json()["available"] is True
        assert http.get("/api/environment/dinov3-update?runtime_choice=bad").status_code == 422

        def offline(**kwargs):
            def unavailable():
                raise DinoV3DistributionError("unavailable")
            return SimpleNamespace(fetch_manifest=unavailable)

        monkeypatch.setattr(dinov3_environment, "DinoV3DistributionClient", offline)
        assert http.get(path).status_code == 503
        assert (installed / "payload").read_bytes() == b"cpubadfile"


@pytest.mark.parametrize("path", ["DINOv3/current/gpu/model", "DINOv3/cpu/preview",
                                  "DINOv3/current/cpu/../outside"])
def test_current_manifest_rejects_other_runtime_or_unsafe_paths(monkeypatch, path):
    client = DinoV3DistributionClient(current=True, runtime="cpu")
    monkeypatch.setattr(client, "_json_request", lambda *args: {
        "schema_version": 1, "manifest_id": "a" * 64,
        "files": [{"path": path, "size": 1, "sha256": "b" * 64}],
    })
    with pytest.raises(DinoV3DistributionError):
        client.fetch_manifest()
