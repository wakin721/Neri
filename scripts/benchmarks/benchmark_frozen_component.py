"""Compare full evaluation with metadata-only DINOv3 component polling.

Uses local synthetic checkpoints unless --root is supplied. Timings include
manifest discovery and asset verification. Full reads and first-poll costs
are reported separately from a warmed digest cache.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import statistics
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch
import zipfile

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from system.dinov3 import component, runtime
from system.dinov3.dual_evidence import RECIPE, TGEF_RECIPE
from system.dinov3.encoder import FEATURE_DIM, PREPROCESSING, sha256


def make_component(root, recipe, rows, classes, seed, compressed):
    root.mkdir()
    encoder = root / "encoder.pth"
    encoder.write_bytes(b"synthetic encoder for status only")
    code = root / "src"
    (code / "dinov3/hub").mkdir(parents=True)
    (code / "LICENSE.md").touch()
    (code / "dinov3/hub/backbones.py").touch()
    rng = np.random.default_rng(seed)
    checkpoint = root / "head.npz"
    bank = rng.standard_normal((rows, FEATURE_DIM), dtype=np.float32)
    labels = np.arange(rows, dtype=np.int32) % classes
    arrays = dict(encoder_sha256=sha256(encoder), classes=[f"species-{i}" for i in range(classes)],
                  bank_x=bank, bank_y=labels, bank_sharp_median=1., threshold=.5,
                  coef=bank[:classes], intercept=np.zeros(classes))
    if recipe == TGEF_RECIPE:
        arrays.update(trust_keep=np.ones(rows, dtype=bool), tgef_scales=[[0., 1.]] * 3)
    else:
        arrays.update(centers=bank[:classes], bases=np.full(classes, .1),
                      geom_scale=[[0., 0., 0.], [1., 1., 1.]], ml_scale=[0., 1.], geo_scale=[0., 1.])
    (np.savez_compressed if compressed else np.savez)(checkpoint, **arrays)
    manifest = dict(schema_version=1, backend="dinov3", architecture="dinov3_vitb16",
                    feature_dim=FEATURE_DIM, preprocessing=PREPROCESSING,
                    event_aggregation="complete_sequence", requires_detector=True,
                    supports_video_all=False, supports_video_fast=True, head_type=recipe,
                    inference_recipe=recipe, encoder_code=code.name, encoder_weights=encoder.name,
                    encoder_sha256=sha256(encoder), checkpoint=checkpoint.name, checkpoint_sha256=sha256(checkpoint))
    (root / "bench.neri.json").write_text(json.dumps(manifest), encoding="utf8")


def inspect_poll(root, deep):
    sizes = Counter()
    actual_read = zipfile.ZipExtFile.read

    def counted(member, n=-1):
        data = actual_read(member, n)
        sizes[member.name] += len(data)
        return data

    with patch.object(zipfile.ZipExtFile, "read", counted), patch.object(
        runtime, "load_manifest_checkpoint", wraps=runtime.load_manifest_checkpoint,
    ) as load:
        status = component.dinov3_component_status(root=root, deep=deep)
    if not status["healthy"]:
        raise RuntimeError(status["message"])
    return status, dict(model_loads=load.call_count, zip_payload_bytes=sum(sizes.values()),
                        bank_bytes=sizes["bank_x.npy"])


def run(root, repeats):
    sha256.cache_clear()
    runtime.clear_frozen_summaries()
    # First call includes cold process-level SHA checks, independent of the OS page cache.
    start = perf_counter()
    first = component.dinov3_component_status(root=root)
    first_ms = (perf_counter() - start) * 1000
    runtime.clear_frozen_summaries()
    current, initial = inspect_poll(root, False)
    expected, full = inspect_poll(root, True)
    cached, warm = inspect_poll(root, False)
    if first != expected or current != expected or cached != expected:
        raise AssertionError("component status differs from the full loader")
    if not full["model_loads"] or not initial["model_loads"] or warm["model_loads"] or warm["bank_bytes"]:
        raise AssertionError("a new frozen asset must be verified once and cached polls must reuse it")
    timings = {mode: [] for mode in ("full", "unverified", "cached")}
    for trial in range(repeats):
        modes = list(timings)
        offset = trial % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            if mode == "unverified":
                runtime.clear_frozen_summaries()
            start = perf_counter()
            status = component.dinov3_component_status(root=root, deep=mode == "full")
            elapsed = (perf_counter() - start) * 1000
            if status != expected:
                raise AssertionError("status changed during measurement")
            timings[mode].append(elapsed)
    manifests = component._component_manifests(root)
    return dict(status_equal=True, classes=expected["class_count"], dimension=expected["feature_dim"],
                manifests=[dict(recipe=item.get("inference_recipe"), sha256=item["checkpoint_sha256"],
                                bytes=(path.parent / item["checkpoint"]).stat().st_size)
                           for path, item in manifests],
                first_poll_ms=first_ms, read_counts=dict(full=full, unverified=initial, cached=warm),
                median_ms={k: statistics.median(v) for k, v in timings.items()}, samples_ms=timings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Read an existing local component directory")
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--classes", type=int, default=48)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--compressed", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or not 2 <= args.classes <= args.rows or args.rows < 3:
        parser.error("require repeats >= 1, rows >= 3 and 2 <= classes <= rows")
    report = dict(python=platform.python_version(), platform=platform.platform(),
                  numpy=np.__version__, repeats=args.repeats, threads=1, cases={})
    with threadpool_limits(limits=1), tempfile.TemporaryDirectory(prefix="neri-frozen-") as folder:
        if args.root:
            report["cases"]["local"] = run(args.root.resolve(strict=True), args.repeats)
        else:
            report.update(seed=args.seed, rows=args.rows, compressed=args.compressed)
            for recipe in (RECIPE, TGEF_RECIPE):
                root = Path(folder) / recipe
                make_component(root, recipe, args.rows, args.classes, args.seed, args.compressed)
                report["cases"][recipe] = run(root, args.repeats)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
