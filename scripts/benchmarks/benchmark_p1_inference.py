from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from system.dino.image_processor import ImageProcessor
from system.dino.image_processing import _detached_boxes
from system.dinov3 import tracked_video
from system.dinov3.partzoom import PartZoom, PartZoomHead


class _GpuTensor:
    def __init__(self, rows):
        self.rows = rows
        self.cpu_calls = 0
        self.tolist_calls = 0

    def detach(self):
        return self

    def cpu(self):
        self.cpu_calls += 1
        return self

    def tolist(self):
        self.tolist_calls += 1
        return [list(row) for row in self.rows]


class _PerBoxTensor:
    def __init__(self, value, counter):
        self.value = value
        self.counter = counter

    def __getitem__(self, index):
        return _PerBoxTensor(self.value[index], self.counter)

    def tolist(self):
        self.counter["materializations"] += 1
        return list(self.value)

    def item(self):
        self.counter["materializations"] += 1
        return self.value


def _median_ms(function, repeat):
    function()
    samples = []
    for _ in range(repeat):
        started = time.perf_counter()
        function()
        samples.append((time.perf_counter() - started) * 1000.0)
    return {
        "median_ms": round(statistics.median(samples), 4),
        "min_ms": round(min(samples), 4),
    }


def benchmark_box_materialization(boxes_per_result, result_count, repeat):
    rows_by_result = [
        [
            [
                float(index),
                float(index + 1),
                float(index + 24),
                float(index + 30),
                float((index + 1) / (boxes_per_result + 1)),
                float(index % 3),
            ]
            for index in range(boxes_per_result)
        ]
        for _ in range(result_count)
    ]
    tensors = [_GpuTensor(rows) for rows in rows_by_result]
    results = [
        SimpleNamespace(
            boxes=SimpleNamespace(data=tensor),
        )
        for tensor in tensors
    ]
    for result, tensor in zip(results, tensors):
        detached = _detached_boxes(result)
        assert len(detached) == boxes_per_result
        tensor.cpu_calls = 0
        tensor.tolist_calls = 0

    def detached_batch():
        total = 0.0
        for result in results:
            for box in _detached_boxes(result):
                bbox = box.xyxy[0].tolist()
                total += bbox[0] + box.conf.item() + box.cls.item()
        return total

    detached_batch()
    optimized_syncs = sum(tensor.cpu_calls for tensor in tensors)
    optimized_materializations = sum(tensor.tolist_calls for tensor in tensors)
    for tensor in tensors:
        tensor.cpu_calls = 0
        tensor.tolist_calls = 0

    per_box_counter = {"materializations": 0}
    per_box_results = []
    for rows in rows_by_result:
        boxes = []
        for row in rows:
            boxes.append(
                SimpleNamespace(
                    xyxy=[_PerBoxTensor(row[:4], per_box_counter)],
                    conf=_PerBoxTensor(row[4], per_box_counter),
                    cls=_PerBoxTensor(row[5], per_box_counter),
                )
            )
        per_box_results.append(boxes)

    def legacy_per_box():
        checksum = 0.0
        for boxes in per_box_results:
            for box in boxes:
                bbox = box.xyxy[0].tolist()
                checksum += bbox[0] + box.conf.item() + box.cls.item()
        return checksum

    legacy_per_box()
    legacy_count = per_box_counter["materializations"]
    per_box_counter["materializations"] = 0
    return {
        "boxes_per_result": boxes_per_result,
        "results": result_count,
        "legacy_per_box": {
            "device_syncs": legacy_count,
            "materialization_calls": legacy_count,
            **{
                f"timing_{key}": value
                for key, value in _median_ms(legacy_per_box, repeat).items()
            },
        },
        "batched": {
            "device_syncs": optimized_syncs,
            "materialization_calls": optimized_materializations,
            **{
                f"timing_{key}": value
                for key, value in _median_ms(detached_batch, repeat).items()
            },
        },
    }


def _build_partzoom_fixture(groups, classes=4, bank_rows=96):
    rng = np.random.default_rng(20261222)
    dim = 768

    def unit(values):
        values = np.asarray(values, np.float32)
        return values / np.linalg.norm(values, axis=-1, keepdims=True)

    arrays = {
        "classes": np.asarray([f"C{index}" for index in range(classes)]),
        "bank_x": unit(rng.normal(size=(bank_rows, 5, dim))),
        "bank_v": np.ones((bank_rows, 5), np.float32),
        "bank_y": np.arange(bank_rows) % classes,
        "bases": np.full(classes, 0.55, np.float32),
        "centers": unit(rng.normal(size=(classes, 5, dim))),
        "means": np.zeros((5, dim), np.float32),
        "white": rng.normal(0, 0.02, (5, dim, classes)).astype(np.float32),
        "coef": rng.normal(0, 0.04, (5, classes, classes)).astype(np.float32),
        "geometry_scale": np.asarray([[0.0] * 5, [1.0] * 5], np.float32),
        "scales": np.asarray([[0.0, 1.0]] * 4, np.float32),
        "hybrid_weights": np.asarray([0.6, 0.4], np.float32),
        "fusion_weights": np.asarray([0.35, 0.22], np.float32),
        "threshold": np.asarray(0.0, np.float32),
        "gate_version": np.asarray(2, np.int64),
        "require_agreement": np.asarray(1, np.int64),
    }
    partzoom = PartZoom.__new__(PartZoom)
    partzoom.head = PartZoomHead(arrays, [], "cpu")
    views = (
        unit(rng.normal(size=(groups, 5, dim))),
        np.ones((groups, 5), np.float32),
        np.ones(groups, np.float32),
    )
    base = {
        "fused_scores": rng.normal(size=(groups, classes)).astype(np.float32),
        "known_score": rng.normal(size=groups).astype(np.float32),
        "ridge_scores": rng.normal(size=(groups, classes)).astype(np.float32),
        "within_scores": rng.normal(size=(groups, classes)).astype(np.float32),
    }
    cameras = ["cam"] * groups
    sequences = [f"seq-{index}" for index in range(groups)]
    return partzoom, views, base, cameras, sequences


def benchmark_partzoom(groups, repeat, device):
    import torch
    from system.dinov3.partzoom_torch import PartZoom5ChimeraNet

    partzoom, views, base, cameras, sequences = _build_partzoom_fixture(groups)
    net = PartZoom5ChimeraNet(4).eval().to(device)
    partzoom.head.device = device
    partzoom.head.nets = [net]
    optimized = net.infer_logits

    def legacy(x, visibility):
        _, embedding, _ = net.encode(x)
        return net.score(embedding, visibility)[1]

    def predict():
        return partzoom.apply(base, views, cameras, sequences)

    # The production path materializes scores on the host before returning.
    net.infer_logits = legacy
    reference = predict()
    before = _median_ms(predict, repeat)
    net.infer_logits = optimized
    actual = predict()
    after = _median_ms(predict, repeat)
    for key in ("predictions", "fused_scores", "known_score", "accepted", "sequence_accepted"):
        np.testing.assert_array_equal(reference[key], actual[key])
    return {"groups": groups, "with_auxiliary": before, "inference": after, "output_equal": True}


def benchmark_torch_boxes(boxes, count, repeat, device):
    import torch

    tensors = [torch.rand((boxes, 6), device=device) for _ in range(count)]
    results = [SimpleNamespace(boxes=SimpleNamespace(data=t)) for t in tensors]

    def legacy():
        return [(box[:4].tolist(), box[4].item(), box[5].item())
                for tensor in tensors for box in tensor]

    def current():
        return [(box.xyxy[0].tolist(), box.conf.item(), box.cls.item())
                for result in results for box in _detached_boxes(result)]

    assert legacy() == current()
    return {"per_box": _median_ms(legacy, repeat), "per_result": _median_ms(current, repeat),
            "output_equal": True}


class _Decision:
    def __init__(self, accepted):
        self.accepted = accepted
        self.best_known_species = "鹿"


def benchmark_tracked_video(track_count, repeat):
    original_capture = tracked_video.cv2.VideoCapture
    grabs = []

    class FakeCapture:
        def __init__(self, _path):
            self.position = 0
            self.released = False

        def grab(self):
            if self.position >= 10:
                return False
            self.position += 1
            grabs.append(self.position - 1)
            return True

        def retrieve(self):
            value = (self.position * 17) % 256
            return True, np.full((64, 80, 3), value, np.uint8)

        def release(self):
            self.released = True

    def run_once(lazy_retry_views, cache_mode="complete"):
        grabs.clear()
        encode_batches = []
        classification_rounds = []

        def encode(crops, *, array_color):
            assert array_color == "rgb"
            encode_batches.append(len(crops))
            return np.asarray(
                [
                    [float(crop[0, 0, 0]) + len(crops) * 0.25]
                    for crop in crops
                ],
                np.float32,
            )

        def classify(features, *, sequence_ids, **kwargs):
            round_index = len(classification_rounds)
            classification_rounds.append(features.shape[0])
            return [
                _Decision(
                    accepted=(
                        round_index > 0
                        or int(sequence_id.rsplit(":", 1)[1]) % 2 == 0
                    )
                )
                for sequence_id in sequence_ids
            ]

        tracks = {}
        confidences = [0.3, 0.9, 0.85, 0.95, 0.2]
        for track_index in range(track_count):
            key = f"track:{track_index}"
            tracks[key] = [
                tracked_video._Point(
                    frame=position * 2,
                    track=key,
                    category="animal",
                    bbox=(10.0, 8.0, 32.0, 37.0),
                    confidence=confidence,
                )
                for position, confidence in enumerate(confidences)
            ]
        cache = {}
        for track_index, points in enumerate(tracks.values()):
            for position, point in enumerate(points):
                if cache_mode == "incomplete" and track_index == 0 and position == 2:
                    continue
                value = (position * 23 + track_index * 31 + 11) % 256
                cache[point] = np.full((20, 20, 3), value, np.uint8)
        detector = SimpleNamespace(
            _crop_single_box=ImageProcessor._crop_single_box,
            dinov3_classifier=SimpleNamespace(
                encoder=SimpleNamespace(
                    device="cuda",
                    batch_size=16,
                    encode=encode,
                ),
                classify_features=classify,
            ),
        )
        decisions = tracked_video._classify_tracks(
            detector,
            "synthetic.mp4",
            "event",
            tracks,
            80,
            64,
            lambda: None,
            cache,
            lazy_retry_views=lazy_retry_views,
        )
        return {
            "encode_batches": encode_batches,
            "encoded_crops": sum(encode_batches),
            "classification_calls": len(classification_rounds),
            "decoded_frame_grabs": len(grabs),
            "accepted_tracks": sum(pred.accepted for pred in decisions.values()),
        }

    tracked_video.cv2.VideoCapture = FakeCapture
    try:
        default_counts = run_once(False, "complete")
        lazy_counts = run_once(True, "complete")
        fallback_default = run_once(False, "incomplete")
        fallback_lazy = run_once(True, "incomplete")
        return {
            "tracks": track_count,
            "default": {
                **default_counts,
                **{
                    f"timing_{key}": value
                    for key, value in _median_ms(
                        lambda: run_once(False, "complete"),
                        repeat,
                    ).items()
                },
            },
            "lazy_retry_views": {
                **lazy_counts,
                **{
                    f"timing_{key}": value
                    for key, value in _median_ms(
                        lambda: run_once(True, "complete"),
                        repeat,
                    ).items()
                },
            },
            "lazy_incomplete_cache_fallback": {
                **fallback_lazy,
                "same_encode_batches_as_default": (
                    fallback_lazy["encode_batches"]
                    == fallback_default["encode_batches"]
                ),
                "same_decoded_frame_grabs_as_default": (
                    fallback_lazy["decoded_frame_grabs"]
                    == fallback_default["decoded_frame_grabs"]
                ),
            },
            "same_accepted_tracks": (
                default_counts["accepted_tracks"]
                == lazy_counts["accepted_tracks"]
            ),
            "same_decoded_frame_grabs": (
                default_counts["decoded_frame_grabs"]
                == lazy_counts["decoded_frame_grabs"]
            ),
        }
    finally:
        tracked_video.cv2.VideoCapture = original_capture


def main():
    import torch
    parser = argparse.ArgumentParser(
        description="Reproducible synthetic benchmark for P1 visual inference paths."
    )
    parser.add_argument("--repeat", type=int, default=9)
    parser.add_argument("--boxes", type=int, default=256)
    parser.add_argument("--results", type=int, default=6)
    parser.add_argument("--groups", type=int, default=96)
    parser.add_argument("--tracks", type=int, default=6)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    for name in ("repeat", "boxes", "results", "groups", "tracks"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name} must be positive")

    torch.manual_seed(20261222)
    torch.set_num_threads(4)
    report = {
        "schema_version": 1,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        },
        "config": vars(args),
        "box_materialization": benchmark_box_materialization(
            args.boxes,
            args.results,
            args.repeat,
        ),
        "torch_boxes": benchmark_torch_boxes(args.boxes, args.results, args.repeat, args.device),
        "partzoom": benchmark_partzoom(args.groups, args.repeat, args.device),
        "tracked_video": benchmark_tracked_video(args.tracks, args.repeat),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
