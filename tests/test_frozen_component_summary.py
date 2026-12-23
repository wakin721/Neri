"""Status checks must not construct inference models or unpack reference matrices."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch
import zipfile

import numpy as np
import pytest

from system.dinov3 import component, runtime
from system.dinov3.dual_evidence import RECIPE, TGEF_RECIPE
from system.dinov3.encoder import FEATURE_DIM, PREPROCESSING, sha256
from tests.test_dinov3_tgef import fixture_arrays
from tests.test_tgef_screened import screened_arrays


def _bundle(root: Path, recipe=TGEF_RECIPE, *, screened=False, compressed=False, **overrides):
    root.mkdir(exist_ok=True)
    weights = root / "encoder.pth"
    weights.write_bytes(b"frozen model test weights")
    code = root / "src"
    (code / "dinov3/hub").mkdir(parents=True, exist_ok=True)
    (code / "LICENSE.md").touch()
    (code / "dinov3/hub/backbones.py").touch()
    arrays = screened_arrays() if screened else fixture_arrays()
    if recipe == RECIPE:
        arrays.pop("trust_keep")
        arrays.pop("tgef_scales")
        arrays.update(threshold=0.4, centers=arrays["bank_x"][[0, 2]], bases=[.1, .2],
                      geom_scale=[[0, 0, 0], [1, 1, 1]], ml_scale=[0, 1], geo_scale=[0, 1])
    arrays["encoder_sha256"] = sha256(weights)
    arrays.update(overrides)
    checkpoint = root / "head.npz"
    (np.savez_compressed if compressed else np.savez)(checkpoint, **arrays)
    manifest = root / "head.neri.json"
    payload = dict(schema_version=1, backend="dinov3", architecture="dinov3_vitb16",
                   feature_dim=FEATURE_DIM, preprocessing=PREPROCESSING,
                   event_aggregation="complete_sequence", requires_detector=True,
                   supports_video_all=False, supports_video_fast=True, head_type=recipe,
                   inference_recipe=recipe, encoder_code=code.name, encoder_weights=weights.name,
                   encoder_sha256=sha256(weights), checkpoint=checkpoint.name,
                   checkpoint_sha256=sha256(checkpoint))
    manifest.write_text(json.dumps(payload), encoding="utf8")
    return checkpoint, manifest


@pytest.mark.parametrize("recipe,screened", [(TGEF_RECIPE, False), (TGEF_RECIPE, True), (RECIPE, False)])
@pytest.mark.parametrize("compressed", [True, False])
def test_status_reuses_verified_summary_without_opening_checkpoint(tmp_path, recipe, screened, compressed, monkeypatch):
    _, manifest = _bundle(tmp_path, recipe, screened=screened, compressed=compressed)
    expected = component.dinov3_component_status(root=tmp_path, deep=True)
    assert expected["healthy"], expected
    reads = Counter()
    read = zipfile.ZipExtFile.read
    manifests = []
    original = component.read_manifest

    def counted(stream, size=-1):
        data = read(stream, size)
        reads[stream.name] += len(data)
        return data

    def read_manifest(path):
        manifests.append(path)
        return original(path)

    monkeypatch.setattr(component, "read_manifest", read_manifest)
    monkeypatch.setattr(zipfile.ZipExtFile, "read", counted)
    monkeypatch.setattr(runtime, "load_manifest_checkpoint",
                        lambda *args: pytest.fail("status constructed an inference model"))
    status = component.dinov3_component_status(root=tmp_path)
    assert status == expected and status["class_count"] == 2 and status["feature_dim"] == 768
    assert manifests == [manifest]
    for matrix in ("bank_x", "coef", "centers", "screened_verify_x", "screened_verify_coef"):
        assert reads[matrix + ".npy"] < 1024
    assert not reads
    first = reads.copy()
    assert component.dinov3_component_status(root=tmp_path) == status
    assert reads == first


@pytest.mark.parametrize("overrides", [
    {"classes": ["a", "a"]}, {"classes": ["a", " "]}, {"encoder_sha256": "b" * 64},
    {"bank_x": np.eye(4, 767)}, {"bank_y": [0, 0, 0, 0]}, {"threshold": np.nan},
    {"coef": np.ones((3, 768))}, {"trust_keep": [True, True, False, False]},
    {"tgef_scales": np.zeros((3, 2))}, {"bank_sharp_median": -1},
])
def test_matching_digest_does_not_hide_invalid_metadata(tmp_path, overrides):
    _bundle(tmp_path, **overrides)
    assert not component.dinov3_component_status(root=tmp_path)["healthy"]


def test_screened_shape_and_policy_are_checked(tmp_path):
    _bundle(tmp_path, screened=True, screened_verify_x=np.eye(4, 767))
    assert not component.dinov3_component_status(root=tmp_path)["healthy"]


@pytest.mark.parametrize("overrides,healthy", [
    ({"bases": [1e300, .2]}, False),
    ({"geom_scale": [[0., 0., 0.], [1., 1., 1e-50]]}, False),
    ({"bank_x": np.eye(4, 768, dtype=bool)}, True),
])
def test_status_matches_runtime_conversion_for_c1(tmp_path, overrides, healthy):
    _bundle(tmp_path, RECIPE, **overrides)
    with np.errstate(over="ignore"):
        assert component.dinov3_component_status(root=tmp_path)["healthy"] is healthy
        assert component.dinov3_component_status(root=tmp_path, deep=True)["healthy"] is healthy


def test_cached_status_revalidates_replaced_checkpoint_and_encoder(tmp_path):
    checkpoint, manifest = _bundle(tmp_path)
    assert component.dinov3_component_status(root=tmp_path)["healthy"]
    stamp = checkpoint.stat()
    replacement = tmp_path / "replacement.npz"
    with np.load(checkpoint, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays["classes"] = np.array(["乙", "乙"])
    np.savez(replacement, **arrays)
    assert replacement.stat().st_size == stamp.st_size
    os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    replacement.replace(checkpoint)
    status = component.dinov3_component_status(root=tmp_path)
    assert not status["healthy"] and "SHA-256" in status["message"]
    payload = json.loads(manifest.read_text(encoding="utf8"))
    payload["checkpoint_sha256"] = sha256(checkpoint)
    manifest.write_text(json.dumps(payload), encoding="utf8")
    status = component.dinov3_component_status(root=tmp_path)
    assert not status["healthy"] and "inventory" in status["message"]
    _bundle(tmp_path)
    assert component.dinov3_component_status(root=tmp_path)["healthy"]
    (tmp_path / "encoder.pth").write_bytes(b"changed")
    assert not component.dinov3_component_status(root=tmp_path)["healthy"]


def test_install_and_repair_still_reject_nonfinite_bank(tmp_path, monkeypatch):
    from system.backend import dinov3_maintenance as worker
    source = tmp_path / "download"
    target = tmp_path / "installed"
    _bundle(target)
    original = (target / "head.npz").read_bytes()
    _bundle(source, bank_x=np.full((4, 768), np.nan))
    assert not component.dinov3_component_status(root=source)["healthy"]
    with pytest.raises(RuntimeError, match="reference bank"):
        component.install_dinov3_component(seed_dir=source, root=target)
    assert (target / "head.npz").read_bytes() == original
    monkeypatch.setattr(worker, "_component_root", lambda: source)
    with pytest.raises(RuntimeError, match="reference bank"):
        worker._assert_repair_only_target("gpu")


@pytest.mark.parametrize("bad_field", ["bank_x", "coef", "screened_verify_x"])
def test_changed_numeric_content_cannot_be_advertised_as_healthy(tmp_path, bad_field):
    from system.model_sync.catalog import discover_models
    from system.model_sync.layout import get_model_layout

    layout = get_model_layout(tmp_path / "res")
    root = layout.dinov3_root
    _bundle(root, screened=True)
    assert len(discover_models(layout, "cls")) == 1
    bad = screened_arrays()[bad_field].copy()
    bad[0, 0] = np.inf
    _bundle(root, screened=True, **{bad_field: bad})
    assert not component.dinov3_component_status(root=root)["healthy"]
    assert discover_models(layout, "cls") == []


@pytest.mark.parametrize("compressed", [False, True])
def test_checkpoint_rewrite_with_an_unchanged_stat_invalidates_all_caches(
    tmp_path, monkeypatch, compressed
):
    from system.dinov3 import encoder
    from system.model_sync.catalog import discover_models
    from system.model_sync.layout import get_model_layout

    layout = get_model_layout(tmp_path / "res")
    root = layout.dinov3_root
    checkpoint, manifest = _bundle(root, screened=True, compressed=compressed)
    before = checkpoint.read_bytes()
    original_manifest = manifest.read_bytes()
    before_digest = hashlib.sha256(before).hexdigest()
    assert len(discover_models(layout, "cls")) == 1

    # Some Windows volumes report identical handle timestamps for consecutive
    # writes. Make that condition deterministic, without sleeping or clearing caches.
    original_fstat = os.fstat
    with checkpoint.open("rb") as stream:
        stamp = original_fstat(stream.fileno())

    def same_tick(fd):
        current = original_fstat(fd)
        if (current.st_dev, current.st_ino) == (stamp.st_dev, stamp.st_ino):
            return stamp
        return current

    monkeypatch.setattr(os, "fstat", same_tick)
    invalid = screened_arrays()["bank_x"].copy()
    invalid[0, 0] = np.inf
    _bundle(root, screened=True, compressed=compressed, bank_x=invalid)
    changed = checkpoint.read_bytes()
    if not compressed:
        assert len(changed) == len(before)
    actual = hashlib.sha256(changed).hexdigest()
    assert actual != before_digest
    assert not component.dinov3_component_status(root=root)["healthy"]
    assert discover_models(layout, "cls") == []
    assert encoder.sha256(checkpoint) == actual
    assert json.loads(manifest.read_text(encoding="utf8"))["checkpoint_sha256"] == actual

    # The metadata key must not substitute for the manifest's full digest.
    manifest.write_bytes(original_manifest)
    stale = component.dinov3_component_status(root=root)
    assert not stale["healthy"] and "SHA-256" in stale["message"]
    checkpoint.write_bytes(before)
    with patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as digest:
        assert encoder.sha256(checkpoint) == before_digest
        assert encoder.sha256(checkpoint) == before_digest
        assert digest.call_count <= 1
    assert component.dinov3_component_status(root=root)["healthy"]


def test_discovery_learning_and_class_list_share_one_verified_snapshot(tmp_path, monkeypatch):
    from system.backend import dinov3_learning, model_services
    from system.model_sync.catalog import discover_models
    from system.model_sync.layout import get_model_layout

    layout = get_model_layout(tmp_path / "res")
    _, manifest = _bundle(layout.dinov3_root)
    manifest_reads = []
    read = Path.read_text

    def counted(path, *args, **kwargs):
        if path == manifest:
            manifest_reads.append(path)
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counted)
    with patch.object(runtime, "load_manifest_checkpoint", wraps=runtime.load_manifest_checkpoint) as load:
        assert len(discover_models(layout, "cls")) == 1
        assert manifest_reads == [manifest]
        assert dinov3_learning.learning_status(manifest)["class_count"] == 2
        classes = model_services._load_dinov3_model_classes(manifest, runtime.read_manifest(manifest))
        assert [entry.name for entry in classes] == ["甲", "乙"]
        assert load.call_count == 1
        assert component.dinov3_component_status(root=layout.dinov3_root, deep=True)["healthy"]
        assert load.call_count == 2


def test_component_honors_inventory_order_and_validates_every_head(tmp_path):
    _, first = _bundle(tmp_path)
    second = tmp_path / "z.neri.json"
    payload = json.loads(first.read_text(encoding="utf8"))
    payload["display_name"] = "Selected"
    second.write_text(json.dumps(payload), encoding="utf8")
    (tmp_path / "package_inventory.json").write_text(
        json.dumps({"manifests": [second.name, first.name]}), encoding="utf8")
    with patch.object(component, "sha256", wraps=sha256) as digest:
        status = component.dinov3_component_status(root=tmp_path)
    assert status["manifest"] == second.name and status["display_name"] == "Selected"
    assert digest.call_count == 2  # one checkpoint and one shared encoder
    payload["checkpoint_sha256"] = "0" * 64
    first.write_text(json.dumps(payload), encoding="utf8")
    assert not component.dinov3_component_status(root=tmp_path)["healthy"]
