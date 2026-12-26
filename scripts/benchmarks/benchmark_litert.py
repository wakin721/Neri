"""Compare LiteRT tail batching, raw-output NMS and photo decoding.

Run with the project Python from a Git checkout. The tail benchmark uses the
bundled encoder with deterministic synthetic input and real XNNPACK inference.
The NMS and photo benchmarks use deterministic synthetic boxes and JPEGs. Pass
--detector-model to also compare decoding a real raw YOLO LiteRT output.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import gc
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import types

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np


def load_baseline(module_name, revision):
    path = module_name.replace(".", "/") + ".py"
    source = subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=ROOT)
    module = types.ModuleType("_benchmark_" + module_name)
    module.__file__ = str(ROOT / path)
    module.__package__ = module_name.rpartition(".")[0]
    sys.modules[module.__name__] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


def time_call(function):
    start = time.perf_counter()
    value = function()
    return (time.perf_counter() - start) * 1000, value


def benchmark_tail(args, rng):
    import ai_edge_litert

    from system.dinov3.encoder import sha256
    from system.dinov3.litert_encoder import LiteRtDinoV3Encoder

    padded = load_baseline("system.dinov3.litert_encoder", args.padding_revision)
    full = args.batch_size
    encoder = LiteRtDinoV3Encoder(args.model, batch_size=full, num_threads=args.threads)
    interpreter = encoder.interpreter
    previous = padded.LiteRtDinoV3Encoder(
        args.model, batch_size=full, num_threads=args.threads,
        interpreter_factory=lambda **kwargs: interpreter,
    )
    data = rng.random((full + max(args.tails), 224, 224, 3), dtype=np.float32)
    data *= 4
    data -= 2
    data = np.ascontiguousarray(data)
    report = []
    for tail in args.tails:
        values = data[:full + tail]
        times = {name: [] for name in ("exact", "historical_padding")}
        max_difference = 0.0
        for repeat in range(args.repeats + 1):
            strategies = [("exact", encoder), ("historical_padding", previous)]
            if repeat % 2:
                strategies.reverse()
            outputs = {}
            for name, runtime in strategies:
                # Both strategies start with an allocated full batch. Include the
                # return resize because the next regular batch needs that shape.
                runtime._allocated_batch = None
                runtime._ensure_batch(full)

                def encode_and_restore():
                    output = runtime.encode_nhwc(values)
                    runtime._ensure_batch(full)
                    return output

                elapsed, outputs[name] = time_call(encode_and_restore)
                if repeat:
                    times[name].append(elapsed)
            max_difference = max(max_difference, float(np.max(np.abs(
                outputs["exact"] - outputs["historical_padding"]
            ))))
            np.testing.assert_allclose(
                outputs["exact"], outputs["historical_padding"], rtol=1e-4, atol=1e-6,
            )
        report.append({
            "full_batch": full, "tail": tail, "max_cls_abs_difference": max_difference,
            "median_ms": {name: statistics.median(samples) for name, samples in times.items()},
            "samples_ms": times,
        })
    return {"model": str(args.model), "model_sha256": sha256(args.model),
            "litert": ai_edge_litert.__version__, "threads": args.threads, "cases": report}


def compare_timings(before, current, *, repeats, iterations=1):
    """Median milliseconds per call, alternating which implementation runs first."""
    timings = {"before": [], "current": []}
    for repeat in range(repeats + 1):
        cases = [("before", before), ("current", current)]
        if repeat % 2:
            cases.reverse()
        for name, function in cases:
            if function is None:
                continue
            started = time.perf_counter()
            for _ in range(iterations):
                function()
            if repeat:
                timings[name].append((time.perf_counter() - started) * 1000 / iterations)
    return {name: statistics.median(samples) if samples else None for name, samples in timings.items()}


def benchmark_nms(args, rng):
    from system.dino.litert_detector import LiteRtDetector, _decode_raw, _nms, _raw_channels_first

    previous = load_baseline("system.dino.litert_detector", args.baseline)
    cases = []
    for count in (1, 20, 200, 2000):
        starts = rng.uniform(0, 640, (count, 2)).astype(np.float32)
        ends = starts + rng.uniform(20, 160, (count, 2)).astype(np.float32)
        boxes = np.column_stack((starts, ends))
        scores = rng.integers(30, 100, count).astype(np.float32) / np.float32(100)
        classes = rng.integers(0, 3, count)
        values = (boxes, scores, classes, 0.5, 300)
        assert previous._nms(*values) == _nms(*values)
        cases.append({
            "candidates": count,
            "median_ms": compare_timings(
                lambda: previous._nms(*values), lambda: _nms(*values),
                repeats=args.repeats, iterations=max(8, 500 // count),
            ),
        })
    report = {"synthetic": cases}
    if args.detector_model is not None:
        detector = LiteRtDetector(args.detector_model)
        edge = detector.input_size
        image = rng.integers(0, 256, (edge, edge, 3), dtype=np.uint8)
        detector.predict(image)
        if detector.output_kind != "raw":
            raise ValueError("--detector-model requires a raw YOLO output head")
        output, _ = detector._read_output()
        scores = output[0, 4:, :] if _raw_channels_first(output.shape) else output[0, :, 4:].T
        # Older decoders treat the shorter dimension as channels. There is no
        # meaningful baseline timing when a two-class head has <6 anchors.
        comparable = not (scores.shape[0] == 2 and scores.shape[1] < 6)
        measured = []
        for confidence in (0.25, 0.01, 0.0001):
            values = (output, confidence, 0.5, None, 300)
            decoded = _decode_raw(*values)
            if comparable:
                np.testing.assert_array_equal(previous._decode_raw(*values), decoded)
            measured.append({
                "confidence": confidence, "candidates": int(np.count_nonzero(scores.max(axis=0) >= confidence)),
                "kept": len(decoded),
                "median_ms": compare_timings(
                    (lambda: previous._decode_raw(*values)) if comparable else None,
                    lambda: _decode_raw(*values),
                    repeats=args.repeats, iterations=100,
                ),
            })
        report["actual_raw_output"] = {
            "model": str(args.detector_model), "output_shape": output.shape, "cases": measured,
        }
    return report


def benchmark_photos(args, rng):
    import cv2

    from system.dino.litert_image_processor import LiteRtImageProcessor
    from system.host_memory import PhotoMemoryGuard

    old_class = load_baseline("system.dino.litert_image_processor", args.baseline).LiteRtImageProcessor
    before = old_class.__new__(old_class)
    current = LiteRtImageProcessor.__new__(LiteRtImageProcessor)
    guard = PhotoMemoryGuard()
    current._photo_memory_guard = guard
    cases = []
    width, height = 1920, 1080
    with ExitStack() as cleanup:
        folder = args.photo_scratch_dir
        if folder is None:
            folder = Path(cleanup.enter_context(tempfile.TemporaryDirectory(prefix="neri-litert-photo-bench-")))
        paths = []
        for index in range(16):
            path = folder / f"{index}.jpg"
            colors = rng.integers(0, 256, (180, 320, 3), dtype=np.uint8)
            image = cv2.resize(colors, (width, height), interpolation=cv2.INTER_LINEAR)
            success, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if not success:
                raise RuntimeError("OpenCV failed to encode a benchmark JPEG")
            with path.open("xb") as stream:
                cleanup.callback(path.unlink)
                stream.write(jpeg.tobytes())
            paths.append(str(path))

        for count in (1, 4, 16):
            batch = paths[:count]
            previous = before.preload_batch_data(batch)
            updated = current.preload_batch_data(batch)
            assert previous[0] == updated[0]
            for old, new in zip(previous[2], updated[2], strict=True):
                np.testing.assert_array_equal(old, new)
            del previous, updated, old, new
            cases.append({
                "photos": count, "workers": min(4, guard.decode_workers(batch)),
                "median_ms": compare_timings(
                    lambda: before.preload_batch_data(batch), lambda: current.preload_batch_data(batch),
                    repeats=args.repeats,
                ),
            })
    return {"opencv": cv2.__version__, "jpeg_shape": [height, width, 3], "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", choices=("all", "tail", "nms", "photos"), default="all")
    parser.add_argument("--baseline", default="d79df7e0")
    parser.add_argument("--detector-model", type=Path)
    parser.add_argument("--photo-scratch-dir", type=Path,
                        help="Use an existing writable directory for temporary benchmark JPEGs")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--model", type=Path, default=ROOT / (
        "res/model/cls/bundled/Neri1.2preview-litert-assets/encoder.tflite"
    ))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--tails", type=int, nargs="+", default=[1, 3, 7, 9, 15])
    parser.add_argument("--padding-revision", default="47377c91")
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1 or args.batch_size < 2:
        parser.error("repeats and threads must be positive and batch size must be at least 2")
    if any(not 1 <= tail < args.batch_size for tail in args.tails):
        parser.error("each tail size must be positive and smaller than the full batch")
    gc.collect()
    result = {
        "python": platform.python_version(), "platform": platform.platform(),
        "cpu": platform.processor(), "numpy": np.__version__, "seed": args.seed,
        "repeats": args.repeats, "baseline": args.baseline, "padding_revision": args.padding_revision,
    }
    for name, benchmark in (("tail", benchmark_tail), ("nms", benchmark_nms), ("photos", benchmark_photos)):
        if args.component in ("all", name):
            result[name] = benchmark(args, np.random.default_rng(args.seed))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
