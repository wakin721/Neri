"""Measure tracked TGEF on an existing local clip and model, without saving detections.

Pass --video, --detector and --classifier paths or --synthetic with --classifier.
JSON reports contain aggregate timings and differences, without media paths or labels.
The three replay modes share detections and tracked crops.
The empty-cache mode measures the application's sequential crop reread separately.
Each replay mode has a warm-up trial. No shared learning or TensorRT is used.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import logging
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from system.backend.models import ProcessingOptions
from system.dino.image_processor import ImageProcessor
from system.dinov3 import tracked_video
from system.dinov3.runtime import load_dinov3_model, read_manifest


def no_cancel():
    pass


@contextmanager
def timed_capture(seconds, calls):
    original = cv2.VideoCapture

    class Capture:
        def __init__(self, *args, **kwargs):
            self._capture = self._time("open", original, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._capture, name)

        def _time(self, name, method, *args, **kwargs):
            start = perf_counter()
            result = method(*args, **kwargs)
            seconds["decode"] += perf_counter() - start
            calls[name] += 1
            return result

        def grab(self):
            return self._time("grab", self._capture.grab)

        def retrieve(self):
            return self._time("retrieve", self._capture.retrieve)

        def read(self):
            return self._time("read", self._capture.read)

        def release(self):
            return self._time("release", self._capture.release)

    with patch.object(cv2, "VideoCapture", Capture):
        yield


def identify_tracks(detector, video, options, legacy_tracker):
    saved = {}
    classify = tracked_video._classify_tracks
    capture = cv2.VideoCapture
    seconds, decode_calls = Counter(), Counter()
    stream = detector.video_track_stream

    def save_inputs(detector, path, event, tracks, width, height, check_cancelled, cache):
        seconds["tracking"] = perf_counter() - start
        saved.update(tracks=tracks, cache=cache.copy(), width=width, height=height, event=event)
        with patch.object(cv2, "VideoCapture", capture):
            decisions = classify(detector, path, event, tracks, width, height, check_cancelled, cache)
        saved["reference"] = decisions
        return decisions

    def track(path, **kwargs):
        if legacy_tracker:
            kwargs["require_ultralytics_tracker"] = False
        return stream(path, **kwargs)

    with (timed_capture(seconds, decode_calls),
          patch.object(detector, "video_track_stream", track),
          patch.object(tracked_video, "_classify_tracks", save_inputs),
          patch.object(tracked_video, "video_engine", return_value=None)):
        start = perf_counter()
        data = tracked_video.classify_tracked_video(detector, video, options, check_cancelled=no_cancel)
    timing = dict(tracking_and_crop_cache_ms=seconds["tracking"] * 1e3,
                  tracking_decode_ms=seconds["decode"] * 1e3, tracking_decode_calls=dict(decode_calls))
    return data, saved, timing


def representative_counts(saved):
    primary, both, distinct = set(), {}, 0
    for points in saved["tracks"].values():
        if points[0].category == "animal":
            first, best = tracked_video._representatives(points, saved["width"], saved["height"])
            primary.update(first)
            both.update(dict.fromkeys(first + best))
            distinct += first != best
    # _encode_selected sorts by frame stably and takes up to 16 crops per call.
    ordered = sorted(both, key=lambda point: point.frame)
    eager_batches = [ordered[start:start + 16] for start in range(0, len(ordered), 16)]
    return dict(primary_crops=len(primary), additional_best_crops=len(both.keys() - primary),
                animal_tracks_with_different_best=distinct, cached_crops=len(saved["cache"]),
                cached_bytes=sum(crop.nbytes for crop in saved["cache"].values()),
                uncached_selected_crops=len(both.keys() - saved["cache"].keys()),
                eager_batches_without_primary=sum(primary.isdisjoint(batch) for batch in eager_batches))


def run_views(detector, video, saved, cache, mode):
    classifier = detector.dinov3_classifier
    encode, classify = classifier.encoder.encode, classifier.classify_features
    representatives = tracked_video._representatives
    seconds, decode_calls = Counter(), Counter()
    encoder_batches, head_batches, primary, primary_features = [], [], {}, {}

    def encode_timed(crops, **kwargs):
        start = perf_counter()
        value = encode(crops, **kwargs)
        seconds["encoder"] += perf_counter() - start
        encoder_batches.append(len(crops))
        return value

    def classify_timed(features, **kwargs):
        start = perf_counter()
        result = classify(features, **kwargs)
        seconds["head"] += perf_counter() - start
        if not head_batches:
            primary.update(zip(kwargs["sequence_ids"], result, strict=True))
            primary_features.update(zip(kwargs["content_ids"], features, strict=True))
        head_batches.append(len(features))
        return result

    def primary_views(points, width, height):
        first, _ = representatives(points, width, height)
        return first, first

    with (timed_capture(seconds, decode_calls),
          patch.object(classifier.encoder, "encode", encode_timed),
          patch.object(classifier, "classify_features", classify_timed),
          patch.object(tracked_video, "_representatives", primary_views if mode == "primary_only" else representatives)):
        start = perf_counter()
        decisions = tracked_video._classify_tracks(
            detector, video, saved["event"], saved["tracks"], saved["width"], saved["height"], no_cancel, cache.copy(),
            lazy_retry_views=mode == "lazy_retry",
        )
        seconds["total"] = perf_counter() - start
    return dict(ms={k: seconds[k] * 1e3 for k in ("total", "decode", "encoder", "head")},
                decode_calls=dict(decode_calls), encoder_batches=encoder_batches, head_batches=head_batches,
                decisions=decisions, primary=primary, primary_features=primary_features)


def compare_decisions(a, b):
    if a.keys() != b.keys():
        raise RuntimeError("Mismatched animal track identities")

    def display(prediction):
        return prediction.best_known_species if prediction.accepted else "Unknown"

    return dict(tracks=len(a),
                acceptance_changes=sum(a[k].accepted != b[k].accepted for k in a),
                best_species_changes=sum(a[k].best_known_species != b[k].best_known_species for k in a),
                displayed_species_changes=sum(display(a[k]) != display(b[k]) for k in a),
                candidate_changes=sum(a[k].as_candidate() != b[k].as_candidate()
                                      or a[k].candidates != b[k].candidates for k in a),
                max_abs_known_score_delta=max((abs(a[k].known_score - b[k].known_score) for k in a), default=0))


def compare_trials(dual, primary):
    a, b = dual["primary_features"], primary["primary_features"]
    if a.keys() != b.keys():
        raise RuntimeError("Mismatched primary crops")
    return dict(dual_accepted_tracks=sum(pred.accepted for pred in dual["decisions"].values()),
                primary_only_accepted_tracks=sum(pred.accepted for pred in primary["decisions"].values()),
                dual_retry_effect=compare_decisions(dual["primary"], dual["decisions"]),
                primary_batch_effect=compare_decisions(dual["primary"], primary["primary"]),
                final_difference=compare_decisions(dual["decisions"], primary["decisions"]),
                primary_embeddings_changed=sum(not np.array_equal(a[k], b[k]) for k in a),
                primary_embedding_max_abs_delta=max((float(np.max(np.abs(a[k] - b[k]))) for k in a), default=0))


def summarize(runs):
    fields = ("ms", "decode_calls", "encoder_batches", "head_batches")
    return dict(median_ms={k: median(run["ms"][k] for run in runs) for k in runs[0]["ms"]},
                runs=[{key: run[key] for key in fields} for run in runs])


def replay(args, detector, video, saved):
    mode_reports = {}
    for cache_mode in args.cache or ("tracked", "empty"):
        cache = saved["cache"] if cache_mode == "tracked" else {}
        runs = {"dual": [], "primary_only": [], "lazy_retry": []}
        for trial in range(args.repeats + 1):
            modes = tuple(runs)
            offset = trial % len(modes)
            order = modes[offset:] + modes[:offset]
            for mode in order:
                result = run_views(detector, video, saved, cache, mode)
                if trial:
                    runs[mode].append(result)
        mode_reports[cache_mode] = {mode: summarize(rows) for mode, rows in runs.items()}
        mode_reports[cache_mode]["comparisons"] = [
            compare_trials(*pair) for pair in zip(runs["dual"], runs["primary_only"], strict=True)
        ]
        mode_reports[cache_mode]["lazy_vs_dual"] = [
            compare_decisions(a["decisions"], b["decisions"])
            for a, b in zip(runs["dual"], runs["lazy_retry"], strict=True)
        ]
        if cache_mode == "tracked" and "reference" in saved:
            mode_reports[cache_mode]["dual_vs_first_tracking_pass"] = [
                compare_decisions(saved["reference"], run["decisions"]) for run in runs["dual"]
            ]
    return mode_reports


def synthetic_replay(args):
    """Use real video decoding and TGEF inference with deterministic track positions."""
    import tempfile

    manifest = read_manifest(args.classifier)
    with tempfile.TemporaryDirectory(prefix="neri-track-") as folder, threadpool_limits(limits=args.threads):
        video = Path(folder) / "generated.avi"
        width, height = 320, 240
        rng = np.random.default_rng(20261222)
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (width, height))
        if not writer.isOpened():
            raise RuntimeError("OpenCV MJPG writer required")
        try:
            for _ in range(5):
                frame = rng.integers(0, 256, (30, 40, 3), dtype=np.uint8)
                writer.write(cv2.resize(frame, (width, height)))
        finally:
            writer.release()
        detector = ImageProcessor(None)
        runtime = load_dinov3_model(args.classifier, device=args.encoder_device,
                                    model_acceleration="pytorch", use_shared_learning=False,
                                    num_threads=args.threads)
        detector.load_dino_classifier(runtime.classifier)
        tracks = {}
        cache = {}
        cap = cv2.VideoCapture(str(video))
        try:
            for frame, conf in enumerate((.3, .9, .85, .95, .2)):
                ok, pixels = cap.read()
                if not ok:
                    raise RuntimeError("OpenCV failed to read generated video")
                for i in range(2):
                    key = f"track:{i}"
                    left = 20 + i * 150
                    point = tracked_video._Point(frame=frame, track=key, category="animal",
                                                  bbox=(left, 40, left + 110, 195), confidence=conf)
                    tracks.setdefault(key, []).append(point)
                    cache[point] = tracked_video._crop_bgr(detector, point, pixels)
        finally:
            cap.release()
        saved = dict(tracks=tracks, cache=cache, width=width, height=height, event="generated")
        modes = replay(args, detector, video, saved)
        return dict(synthetic=True, seed=20261222, opencv=cv2.__version__, numpy=np.__version__,
                    classifier_sha256=manifest["checkpoint_sha256"],
                    encoder_sha256=manifest.get("encoder_litert_sha256", manifest["encoder_sha256"]),
                    encoder_device=runtime.classifier.encoder.device, threads=args.threads,
                    repeats=args.repeats, representatives=representative_counts(saved), modes=modes)


def benchmark(args):
    import torch
    import ultralytics
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import YAML

    ultralytics.utils.LOGGER.setLevel(logging.ERROR)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    legacy_tracker = "ultralytics-tracker" not in TRACKER_MAP
    if legacy_tracker and not args.allow_legacy_tracker:
        raise SystemExit("Installed Ultralytics lacks ultralytics-tracker. Use --allow-legacy-tracker to measure with the app's legacy tracker.")
    manifest = read_manifest(args.classifier)
    options = ProcessingOptions(imgsz=args.imgsz, vid_stride=args.stride, confidence=args.confidence,
                                iou=args.iou, batch_size=args.batch_size, use_fp16=args.detector_fp16,
                                use_augment=False, use_agnostic_nms=True, video_mode="all")
    with threadpool_limits(limits=args.threads):
        runtime = load_dinov3_model(args.classifier, device=args.encoder_device, model_acceleration="pytorch",
                                   use_shared_learning=False, num_threads=args.threads)
        detector = ImageProcessor(str(args.detector))
        detector.load_dino_classifier(runtime.classifier)
        detect_device = detector._determine_device
        if args.cpu_detector:
            def detect_device(_use_fp16):
                return "cpu", False
        with patch.object(detector, "_determine_device", detect_device):
            data, saved, tracking = identify_tracks(detector, args.video, options, legacy_tracker)
        if not any(points[0].category == "animal" for points in saved["tracks"].values()):
            raise SystemExit("No animal tracks; choose a clip or detector settings that exercise classification.")
        mode_reports = replay(args, detector, args.video, saved)
        encoder = runtime.classifier.encoder
        properties = {key: data[key] for key in ("width", "height", "total_frames", "total_frames_processed",
                                                 "tracking_batch_size", "ultralytics_version", "classifier_backend")}
        tracker_config = Path(data["tracker_config"])
        tracker = YAML.load(str(tracker_config))["tracker_type"] if tracker_config.is_file() else tracker_config.stem
        device, fp16 = detect_device(args.detector_fp16)
        return dict(**properties, tracker=tracker, classifier_sha256=manifest["checkpoint_sha256"],
                    encoder_sha256=manifest.get("encoder_litert_sha256", manifest["encoder_sha256"]),
                    detector_sha256=file_digest(args.detector), video_sha256=file_digest(args.video),
                    python=sys.version.split()[0], torch=torch.__version__, opencv=cv2.__version__,
                    gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                    detector_device=device, detector_fp16=fp16, encoder_device=encoder.device,
                    encoder_cuda_bfloat16=getattr(encoder, "cuda_bfloat16", False),
                    encoder_batch_size=encoder.batch_size, threads=args.threads, repeats=args.repeats,
                    detector_options={key: getattr(options, key) for key in
                                      ("imgsz", "vid_stride", "confidence", "iou", "use_augment", "use_agnostic_nms")},
                    first_tracking_pass=tracking, representatives=representative_counts(saved), modes=mode_reports)


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--synthetic", action="store_true", help="Generate a short clip and two tracks")
    parser.add_argument("--detector", type=Path, help="Local PyTorch detector weights for --video")
    parser.add_argument("--classifier", type=Path, required=True, help="Local TGEF .neri.json manifest")
    parser.add_argument("--encoder-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--detector-fp16", action="store_true")
    parser.add_argument("--cpu-detector", action="store_true", help="Use CPU FP32 for the initial YOLO tracking pass")
    parser.add_argument("--allow-legacy-tracker", action="store_true",
                        help="Allow the app's BoT-SORT fallback if the installed Ultralytics lacks its new tracker")
    parser.add_argument("--cache", choices=("tracked", "empty"), action="append", help="Default: measure both")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--iou", type=float, default=.5)
    args = parser.parse_args()
    if min(args.repeats, args.threads, args.imgsz, args.stride, args.batch_size) < 1:
        parser.error("repeats, threads, imgsz, stride and batch size must be positive")
    if args.cpu_detector and args.detector_fp16:
        parser.error("--cpu-detector and --detector-fp16 are mutually exclusive")
    if args.video and not args.detector:
        parser.error("--video requires --detector")
    print(json.dumps(synthetic_replay(args) if args.synthetic else benchmark(args), indent=2))


if __name__ == "__main__":
    main()
