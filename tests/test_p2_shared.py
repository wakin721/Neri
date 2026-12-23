"""Regression coverage for the boundaries shared by desktop, tools and services."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import struct
import subprocess
import sys
import zipfile

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("url,download,upload", [
    ("https://cdn.1drv.com/file", True, True),
    ("https://tenant.sharepoint.com:443/file", True, True),
    ("https://my.microsoftpersonalcontent.com/file", True, True),
    ("https://region.microsoftpersonalcontent.com/file", True, False),
    ("https://example.org/file", False, False),
    ("http://cdn.1drv.com/file", False, False),
])
def test_service_and_desktop_share_transfer_policy(url, download, upload):
    from server.model_distribution.capabilities import valid_direct_download_url
    from server.training_broker.app import valid_upload_url as broker_url
    from system.model_sync.protocol import valid_direct_url
    from system.training.transport import valid_upload_url

    assert valid_direct_url(url) is valid_direct_download_url(url) is download
    assert valid_upload_url(url) is broker_url(url) is upload


def test_shared_budget_counter_serializes_concurrent_updates_and_rolls_back(tmp_path):
    from server.model_distribution.capabilities import BudgetStore, BudgetError

    store = BudgetStore(tmp_path, secret=b"test", requests_per_minute=10,
                        daily_ip_bytes=10, daily_total_bytes=7, clock=lambda: 1234)

    def reserve(i):
        try:
            store.reserve_proxy_bytes(f"client-{i}", 1)
        except BudgetError as exc:
            assert str(exc) == "proxy_total_budget_exceeded"
            return False
        return True

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert sum(pool.map(reserve, range(20))) == 7
    with closing(sqlite3.connect(store.db_path)) as db:
        assert db.execute("SELECT SUM(byte_count) FROM proxy_ip_budgets").fetchone()[0] == 7
        assert db.execute("SELECT byte_count FROM proxy_total_budgets").fetchone()[0] == 7


def test_distribution_archive_imports_without_checkout(tmp_path):
    from scripts.distribution.package_dinov3_cloud_service import package

    archive = tmp_path / "service.zip"
    package(archive)
    with zipfile.ZipFile(archive) as bundle:
        inventory = json.loads(bundle.read("service_inventory.json"))["files"]
        assert {"server/shared.py", "system/transfer_policy.py",
                "scripts/verify/verify_dinov3_cloud.py"} <= set(inventory)
    subprocess.run([
        sys.executable, "-I", "-B", "-c",
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import server.model_distribution.app, system.model_sync.protocol; "
        "assert sys.argv[1] in server.model_distribution.app.__file__",
        str(archive),
    ], cwd=tmp_path, check=True, timeout=60)


def test_shared_normalization_preserves_model_precision_and_epsilon():
    from system.dinov3 import context, model, dual_evidence, partzoom, partzoom_numpy
    from system.dinov3.rejection_clustering import _unit

    x = np.array([[0, 0], [1e-10, 0], [3, 4]], np.float64)
    expected = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    for fn in (context.unit, _unit):
        actual = fn(x)
        assert actual.dtype == np.float64
        np.testing.assert_array_equal(actual, expected)
    for fn in (partzoom.unit, dual_evidence._unit):
        np.testing.assert_array_equal(fn(x), x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8))
    for fn in (model.unit, partzoom_numpy._normalize, partzoom._l2_normalize_rows):
        actual = fn(x)
        assert actual.dtype == np.float32
        np.testing.assert_array_equal(actual, expected.astype(np.float32))


@pytest.mark.parametrize("class_name", [
    "HierarchicalRidgeHead", "IncrementalHierarchicalRidgeHead", "SpeciesFeatureCacheRidgeHead",
])
def test_ridge_public_types_round_trip_and_keep_update_semantics(tmp_path, class_name):
    from system import dinov3

    cls = getattr(dinov3, class_name)
    x = np.asarray([[1, 0], [.8, .2], [0, 1], [.1, .9]], dtype=np.float32)
    labels = np.array(["cat", "cat", "deer", "deer"])
    cameras = np.array(["a", "b", "a", "b"])
    sequences = np.array(["1", "2", "3", "4"])
    head = cls().fit(x, labels, cameras, sequences)
    path = tmp_path / "head.npz"
    head.save(path)
    restored = cls.load(path)
    np.testing.assert_array_equal(restored.classes, head.classes)
    np.testing.assert_allclose(restored.scores(x), head.scores(x), rtol=1e-6, atol=1e-7)
    if class_name == "HierarchicalRidgeHead":
        return
    extra = (x[:1], labels[:1], cameras[:1], np.array(["5"]))
    if class_name == "IncrementalHierarchicalRidgeHead":
        with pytest.raises(ValueError):
            restored.partial_fit(*extra)
    else:
        restored.partial_fit(*extra)
        assert sum(restored.class_counts_) == 5


def test_desktop_uses_one_small_packaged_logo():
    logo = ROOT / "frontend/assets/logo.png"
    data = logo.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", data[16:24]) == (256, 256)
    assert len(data) < 100 * 1024
    assert "assets/logo.png" in (ROOT / "frontend/pubspec.yaml").read_text("utf8")
    assert not (ROOT / "res/logo.png").exists()
