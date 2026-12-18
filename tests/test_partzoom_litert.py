"""Pure LiteRT/NumPy Part-Zoom contracts, parity, and end-to-end inference."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
DIM = 768


def _unit_rows(values):
    values = np.asarray(values, np.float32)
    return values / np.maximum(
        np.linalg.norm(values, axis=-1, keepdims=True), 1e-8
    )


def _write_localizer(path, *, hidden=8, classes=6, seed=4):
    rng = np.random.default_rng(seed)
    arrays = {
        "norm.weight": np.ones(DIM, np.float32),
        "norm.bias": np.zeros(DIM, np.float32),
        "in_proj.weight": rng.normal(0, 0.03, (hidden, DIM, 1, 1)).astype(np.float32),
        "in_proj.bias": rng.normal(0, 0.01, hidden).astype(np.float32),
        "dw_conv.weight": rng.normal(0, 0.05, (hidden, 1, 3, 3)).astype(np.float32),
        "dw_conv.bias": rng.normal(0, 0.01, hidden).astype(np.float32),
        "pw_conv.weight": rng.normal(0, 0.05, (hidden, hidden, 1, 1)).astype(np.float32),
        "pw_conv.bias": rng.normal(0, 0.01, hidden).astype(np.float32),
        "head.weight": rng.normal(0, 0.08, (classes, hidden, 1, 1)).astype(np.float32),
        "head.bias": rng.normal(0, 0.01, classes).astype(np.float32),
    }
    np.savez(path, **arrays)
    return arrays


def _write_network(path, *, classes=3, hidden=8, out_dim=4, scale=12.5, seed=5):
    rng = np.random.default_rng(seed)
    arrays = {
        "scale": np.asarray(scale, np.float32),
        "stream_w": np.asarray([1.0, 0.65, 0.75, 0.45, 0.40], np.float32),
        "verifier.0.weight": np.zeros((64, 22), np.float32),
    }
    for index in range(5):
        arrays[f"adapts.{index}.0.weight"] = np.ones(DIM, np.float32)
        arrays[f"adapts.{index}.0.bias"] = np.zeros(DIM, np.float32)
        arrays[f"adapts.{index}.1.weight"] = rng.normal(
            0, 0.02, (hidden, DIM)
        ).astype(np.float32)
        arrays[f"adapts.{index}.1.bias"] = rng.normal(0, 0.01, hidden).astype(
            np.float32
        )
        arrays[f"adapts.{index}.3.weight"] = rng.normal(
            0, 0.02, (DIM, hidden)
        ).astype(np.float32)
        arrays[f"adapts.{index}.3.bias"] = rng.normal(0, 0.01, DIM).astype(np.float32)
        arrays[f"projs.{index}.weight"] = rng.normal(
            0, 0.03, (out_dim, DIM)
        ).astype(np.float32)
        arrays[f"projs.{index}.bias"] = rng.normal(0, 0.01, out_dim).astype(
            np.float32
        )
        arrays[f"heads.{index}"] = rng.normal(
            0, 0.05, (classes, out_dim)
        ).astype(np.float32)
    np.savez(path, **arrays)
    return arrays


def _write_constants(path, *, classes=3, gate_version=2, seed=6):
    rng = np.random.default_rng(seed)
    bank_x = _unit_rows(rng.normal(size=(classes * 2, 5, DIM)))
    centers = _unit_rows(rng.normal(size=(classes, 5, DIM)))
    np.savez_compressed(
        path,
        classes=np.asarray([f"C{index}" for index in range(classes)]),
        bank_x=bank_x,
        bank_v=np.ones((len(bank_x), 5), np.float32),
        bank_y=np.repeat(np.arange(classes), 2),
        bases=np.full(classes, 0.55, np.float32),
        centers=centers,
        means=np.zeros((5, DIM), np.float32),
        white=np.broadcast_to(np.eye(DIM, dtype=np.float32), (5, DIM, DIM)).copy(),
        coef=rng.normal(0, 0.01, (5, DIM, classes)).astype(np.float32),
        geometry_scale=np.asarray([[0.0] * 5, [1.0] * 5], np.float32),
        scales=np.asarray([[0.0, 1.0]] * 4, np.float32),
        threshold=np.asarray(0.0, np.float32),
        gate_version=np.asarray(gate_version, np.int64),
    )


def test_partzoom_exports_import_and_pack_views_without_torch():
    code = r"""
import importlib.abc
import sys
from types import SimpleNamespace
import numpy as np

class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("torch blocked for pure LiteRT import")

sys.meta_path.insert(0, BlockTorch())
from system.dinov3.partzoom import PartZoom, pack_views, pool_views, restore_views
assert "torch" not in sys.modules
rng = np.random.default_rng(7)
x = rng.normal(size=(2, 5, 768)).astype(np.float32)
x /= np.linalg.norm(x, axis=-1, keepdims=True)
vis = np.ones((2, 5), np.float32)
sharp = np.asarray([1.2, -0.8], np.float32)
packed = [pack_views(x[i], vis[i], sharp[i]) for i in range(len(x))]
crops = [SimpleNamespace(raw_embedding=x[i, 0], partzoom_data=packed[i]) for i in range(len(x))]
restored = restore_views(crops)
np.testing.assert_array_equal(restored[0], x)
np.testing.assert_array_equal(restored[1], vis)
np.testing.assert_array_equal(restored[2], sharp)
assert pool_views(x, vis, sharp, 1.0)[0].shape == (5, 768)
assert "torch" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr


def test_numpy_partzoom_modules_match_pytorch_state_dict(tmp_path):
    torch = pytest.importorskip("torch")
    from system.dinov3.partzoom_numpy import (
        NumpyPartZoom5ChimeraNet,
        NumpySpatialPartLocalizer,
    )
    from system.dinov3.partzoom_torch import (
        PartZoom5ChimeraNet,
        SpatialPartLocalizer,
    )

    torch.manual_seed(11)
    localizer = SpatialPartLocalizer().eval()
    localizer_arrays = {
        key: value.detach().cpu().numpy()
        for key, value in localizer.state_dict().items()
    }
    localizer_path = tmp_path / "localizer.npz"
    np.savez(localizer_path, **localizer_arrays)
    numpy_localizer = NumpySpatialPartLocalizer(localizer_path)
    rng = np.random.default_rng(12)
    patches = _unit_rows(rng.normal(size=(3, 196, DIM)))
    with torch.inference_mode():
        expected_localizer = localizer(torch.from_numpy(patches), 14).numpy()
    actual_localizer = numpy_localizer.forward(patches)
    np.testing.assert_allclose(
        actual_localizer, expected_localizer, rtol=2e-4, atol=2e-4
    )

    bad_arrays = dict(localizer_arrays)
    bad_arrays.pop("head.bias")
    bad_path = tmp_path / "bad_localizer.npz"
    np.savez(bad_path, **bad_arrays)
    with pytest.raises(ValueError, match="Missing Part-Zoom localizer arrays: head.bias"):
        NumpySpatialPartLocalizer(bad_path)

    for seed in (13, 14):
        torch.manual_seed(seed)
        network = PartZoom5ChimeraNet(6).eval()
        with torch.no_grad():
            for parameter in network.adapts.parameters():
                parameter.normal_(0, 0.02)
        network_path = tmp_path / f"network_{seed}.npz"
        np.savez(
            network_path,
            **{
                key: value.detach().cpu().numpy()
                for key, value in network.state_dict().items()
            },
        )
        numpy_network = NumpyPartZoom5ChimeraNet(network_path)
        features = _unit_rows(rng.normal(size=(6, 5, DIM)))
        visibility = np.asarray(
            [
                [1, 1, 0.9, 0.5, 0.2],
                [1, 0.8, 0.4, 1, 0.7],
                [1, 0, 0, 0, 0],
                [1, 1, 1, 1, 1],
                [1, 0.2, 0.1, 0.9, 0.8],
                [1, 0.5, 0.3, 0.7, 0.9],
            ],
            np.float32,
        )
        with torch.inference_mode():
            _, embedding, _ = network.encode(torch.from_numpy(features))
            _, scores, _ = network.score(embedding, torch.from_numpy(visibility))
            expected_scores = scores.numpy()
            expected_scale = float(network.scale.clamp(4, 32))
        actual_scores, actual_scale = numpy_network.infer(features, visibility)
        np.testing.assert_allclose(
            actual_scores, expected_scores, rtol=2e-4, atol=2e-4
        )
        np.testing.assert_allclose(
            actual_scale, expected_scale, rtol=1e-6, atol=1e-6
        )


def test_partzoom_litert_end_to_end_without_torch(tmp_path):
    assets_dir = tmp_path / "parts"
    assets_dir.mkdir()
    _write_localizer(assets_dir / "localizer.npz")
    _write_network(assets_dir / "network1.npz", seed=21)
    _write_network(assets_dir / "network2.npz", seed=22)
    _write_constants(assets_dir / "constants1.npz", gate_version=1)
    _write_constants(assets_dir / "constants2.npz", gate_version=2)
    code = r"""
import importlib.abc
import sys
from pathlib import Path
import numpy as np

class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("torch blocked for pure LiteRT inference")

sys.meta_path.insert(0, BlockTorch())
from system.dinov3.partzoom import PartZoom

root = Path(sys.argv[1])

class FakeLiteRtEncoder:
    device = "cpu"
    batch_size = 2

    def __init__(self):
        self.with_patch_batches = []
        self.cls_batches = []

    @staticmethod
    def _validate(nhwc):
        assert nhwc.ndim == 4 and nhwc.shape[1:] == (224, 224, 3)
        assert nhwc.dtype == np.float32 and nhwc.flags.c_contiguous
        assert np.isfinite(nhwc).all()

    def _cls(self, nhwc):
        self._validate(nhwc)
        means = nhwc.mean(axis=(1, 2), dtype=np.float32)
        cls = np.zeros((len(nhwc), 768), np.float32)
        cls[:, 0] = means[:, 0] + 0.2
        cls[:, 1] = means[:, 1] - 0.1
        cls[:, 2] = means[:, 2] + 0.3
        return cls / np.maximum(np.linalg.norm(cls, axis=1, keepdims=True), 1e-8)

    def encode_with_patches(self, nhwc):
        self.with_patch_batches.append(nhwc.copy())
        patches = np.zeros((len(nhwc), 196, 768), np.float32)
        grid = nhwc[:, 8:232:16, 8:232:16, :].reshape(len(nhwc), 196, 3)
        patches[:, :, :3] = grid
        patches[:, :, 3] = 0.25
        patches[:, :, 4:] = np.linspace(-0.5, 0.5, 764, dtype=np.float32)[None, None, :]
        return self._cls(nhwc), patches

    def encode_nhwc(self, nhwc):
        self.cls_batches.append(nhwc.copy())
        return self._cls(nhwc)

rng = np.random.default_rng(31)
images = [rng.integers(0, 256, (180, 240, 3), dtype=np.uint8) for _ in range(2)]
for gate in (1, 2):
    encoder = FakeLiteRtEncoder()
    partzoom = PartZoom(encoder, {
        "constants": str(root / f"constants{gate}.npz"),
        "localizer": str(root / "localizer.npz"),
        "network1": str(root / "network1.npz"),
        "network2": str(root / "network2.npz"),
    })
    views = partzoom.encode(images)
    assert views[0].shape == (2, 5, 768) and views[0].dtype == np.float32
    assert views[1].shape == (2, 5) and views[2].shape == (2,)
    assert np.isfinite(views[0]).all() and np.isfinite(views[1]).all() and np.isfinite(views[2]).all()
    np.testing.assert_allclose(np.linalg.norm(views[0], axis=-1), 1.0, atol=1e-5)
    assert [len(batch) for batch in encoder.with_patch_batches] == [2]
    assert len(encoder.cls_batches) == 1
    assert encoder.cls_batches[0].shape == (8, 224, 224, 3)
    base = {
        "fused_scores": np.zeros((2, 3), np.float32),
        "known_score": np.zeros(2, np.float32),
    }
    output = partzoom.apply(base, views, ["cam", "cam"], ["seq", "seq"])
    assert output["predictions"].shape == (2,)
    assert output["fused_scores"].shape == (2, 3)
    assert output["known_score"].shape == (2,)
    assert output["gate_mode"] == "sequence"
    partzoom.set_precision(True)
    assert partzoom.head.use_fp16 is False
assert "torch" not in sys.modules
print("partzoom litert ok")
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(assets_dir)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    assert "partzoom litert ok" in result.stdout
