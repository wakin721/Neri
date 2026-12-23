"""Benchmark real desktop media through job processing and tracked video replay.

The parent process prepares isolated copies of the supplied media and model
assets, exports the selected Git baseline, and runs each implementation in a
fresh Python process. It never writes to the supplied sample directory, the
original model directory, or the user's runtime state.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import gc
import hashlib
import inspect
import json
import logging
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
import zipfile


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DETECTOR = "res/model/detect/sync/md_v1000.0.0-larch.pt"
DEFAULT_IMAGE_CLASSIFIER = "res/model/cls/bundled/Neri1.2preview-litert.neri.json"
DEFAULT_VIDEO_CLASSIFIER = "res/model/DINOv3/Neri-TGEF-48.neri.json"
DEFAULT_PYTORCH_ENCODER = "res/model/cls/user/dinov3-experiment-local.neri.json"
REQUIRED_ULTRALYTICS = "8.4.244"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_digest(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def median(values):
    values = list(values)
    return statistics.median(values) if values else None


def supported_media(samples):
    extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp",
                  ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
    return sorted(path for path in Path(samples).iterdir()
                  if path.is_file() and path.suffix.lower() in extensions)


def copy_media(paths, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    copied = []
    for source in paths:
        target = destination / Path(source).name
        shutil.copy2(source, target)
        copied.append(target)
    return copied


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def materialize_pytorch_tgef(tgef_manifest, encoder_manifest, target_dir):
    """Build an isolated PyTorch TGEF manifest from res/model read-only assets."""
    tgef_manifest = Path(tgef_manifest).resolve()
    encoder_manifest = Path(encoder_manifest).resolve()
    target_dir = Path(target_dir).resolve()
    tgef = _read_json(tgef_manifest)
    encoder = _read_json(encoder_manifest)
    if tgef.get("inference_recipe") != "tgef":
        raise ValueError(f"Expected TGEF manifest: {tgef_manifest}")
    weights = (encoder_manifest.parent / encoder["encoder_weights"]).resolve()
    encoder_code = (encoder_manifest.parent / encoder["encoder_code"]).resolve()
    if sha256_file(weights) != encoder["encoder_sha256"]:
        raise ValueError(f"Encoder checksum mismatch: {weights}")
    if tgef.get("encoder_sha256") != encoder.get("encoder_sha256"):
        raise ValueError("TGEF head and PyTorch encoder checksums differ")
    checkpoint = (tgef_manifest.parent / tgef["checkpoint"]).resolve()
    if sha256_file(checkpoint) != tgef["checkpoint_sha256"]:
        raise ValueError(f"TGEF checkpoint checksum mismatch: {checkpoint}")

    assets = target_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    shutil.copy2(weights, assets / "encoder.pth")
    target_code = assets / "encoder-code"
    if target_code.exists():
        shutil.copytree(encoder_code, target_code, dirs_exist_ok=True)
    else:
        shutil.copytree(encoder_code, target_code)
    target_checkpoint = target_dir / tgef["checkpoint"]
    target_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint, target_checkpoint)

    payload = dict(tgef)
    for key in ("encoder_litert_sha256", "encoder_backend", "encoder_precision"):
        payload.pop(key, None)
    payload.update(
        encoder_backend="pytorch",
        encoder_precision="float32",
        encoder_weights="assets/encoder.pth",
        encoder_code="assets/encoder-code",
        display_name=f"{tgef.get('display_name', 'Neri-TGEF-48')} (PyTorch res/model assembly)",
    )
    manifest = target_dir / "Neri-TGEF-48-pytorch.neri.json"
    manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def export_baseline(repo_root, reference, destination, archive_path):
    destination = Path(destination).resolve()
    archive_path = Path(archive_path).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "archive", "--format=zip", "-o", str(archive_path), reference],
        cwd=repo_root,
        check=True,
    )
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(destination)
    return destination


def _safe_float(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _bbox(row):
    try:
        return [float(value) for value in row]
    except (TypeError, ValueError):
        return list(row)


def _candidate_records(prediction):
    candidates = getattr(prediction, "candidates", ()) or ()
    rows = []
    for candidate in list(candidates)[:4]:
        if not isinstance(candidate, dict):
            continue
        rows.append({
            "name": candidate.get("name"),
            "accepted": candidate.get("accepted"),
            "known_score": _safe_float(candidate.get("known_score")),
            "conf": _safe_float(candidate.get("conf")),
            "raw_ridge_score": _safe_float(candidate.get("raw_ridge_score")),
        })
    return rows


def decision_record(prediction):
    accepted = bool(prediction.accepted)
    return {
        "accepted": accepted,
        "best_species": str(prediction.best_known_species),
        "displayed_species": str(prediction.best_known_species) if accepted else "Unknown",
        "known_score": _safe_float(getattr(prediction, "known_score", None)),
        "threshold": _safe_float(getattr(prediction, "threshold", None)),
        "confidence": _safe_float(getattr(prediction, "confidence", None)),
        "ridge_score": _safe_float(getattr(prediction, "ridge_score", None)),
        "within_score": _safe_float(getattr(prediction, "within_score", None)),
        "candidates": _candidate_records(prediction),
    }


def _ordered_animal_tracks(tracks):
    def sort_key(item):
        points = item[1]
        return tuple((point.frame, point.category, tuple(point.bbox), float(point.confidence))
                     for point in points)

    return sorted(
        ((key, points) for key, points in tracks.items()
         if points and points[0].category == "animal"),
        key=sort_key,
    )


def tracks_box_signature(tracks):
    rows = []
    for points in tracks.values():
        for point in points:
            rows.append({
                "frame": point.frame,
                "category": point.category,
                "bbox": _bbox(point.bbox),
                "confidence": _safe_float(point.confidence),
            })
    rows.sort(key=lambda row: json.dumps(row, ensure_ascii=False, sort_keys=True))
    return json_digest(rows), len(rows)


def classify_summary(tracks, decisions):
    ordered = _ordered_animal_tracks(tracks)
    records = []
    for index, (key, _points) in enumerate(ordered):
        prediction = decisions.get(key)
        if prediction is None:
            records.append({"index": index, "missing": True})
            continue
        record = decision_record(prediction)
        record["index"] = index
        records.append(record)

    classified_rows = []
    for key, points in tracks.items():
        prediction = decisions.get(key)
        for point in points:
            row = {
                "frame": point.frame,
                "category": point.category,
                "bbox": _bbox(point.bbox),
                "confidence": _safe_float(point.confidence),
            }
            if prediction is not None:
                row.update(
                    accepted=bool(prediction.accepted),
                    displayed_species=(
                        str(prediction.best_known_species) if prediction.accepted else "Unknown"
                    ),
                    known_score=_safe_float(getattr(prediction, "known_score", None)),
                    classification_confidence=_safe_float(getattr(prediction, "confidence", None)),
                )
            classified_rows.append(row)
    classified_rows.sort(key=lambda row: json.dumps(row, ensure_ascii=False, sort_keys=True))
    box_signature, total_points = tracks_box_signature(tracks)
    accepted = sum(record.get("accepted") is True for record in records)
    species = Counter(record.get("displayed_species", "Unknown") for record in records)
    return {
        "animal_tracks": len(records),
        "accepted_tracks": accepted,
        "acceptance_rate": (accepted / len(records)) if records else None,
        "species_counts": dict(sorted(species.items())),
        "total_boxes": total_points,
        "box_signature": box_signature,
        "classified_box_signature": json_digest(classified_rows),
        "decision_records": records,
    }


def _job_file_summary(item):
    data = item.detection_data or {}
    boxes = data.get("检测框") or []
    is_video = bool(
        data.get("video_source")
        or data.get("video_mode")
        or data.get("total_frames") is not None
    )
    gated = [box for box in boxes if "accepted" in box]
    if is_video:
        by_track = {}
        for box in gated:
            key = box.get("track_id") or box.get("observation_id") or id(box)
            by_track.setdefault(key, box)
        decisions = list(by_track.values())
    else:
        decisions = gated
    accepted = sum(bool(box.get("accepted")) for box in decisions)
    species = Counter(str(box.get("物种", "")) for box in boxes)
    classified_rows = []
    box_rows = []
    for box in boxes:
        bbox = _bbox(box.get("边界框", []))
        frame = box.get("frame_index")
        row = {
            "file": Path(item.path).name,
            "frame": frame,
            "bbox": bbox,
            "species": box.get("物种"),
            "accepted": box.get("accepted"),
            "confidence": _safe_float(box.get("置信度")),
            "known_score": _safe_float(box.get("known_score")),
            "best_species": box.get("best_known_species"),
        }
        classified_rows.append(row)
        box_rows.append({
            "file": Path(item.path).name,
            "frame": frame,
            "bbox": bbox,
            "raw_det_conf": _safe_float(box.get("raw_det_conf")),
        })
    classified_rows.sort(key=lambda row: json.dumps(row, ensure_ascii=False, sort_keys=True))
    box_rows.sort(key=lambda row: json.dumps(row, ensure_ascii=False, sort_keys=True))
    return {
        "file": Path(item.path).name,
        "error": item.error,
        "total_frames": data.get("total_frames"),
        "total_frames_processed": data.get("total_frames_processed"),
        "sampled_frames": (
            len(data.get("sampled_frames"))
            if isinstance(data.get("sampled_frames"), list)
            else None
        ),
        "box_count": len(boxes),
        "gated_boxes": len(gated),
        "decision_count": len(decisions),
        "accepted_decisions": accepted,
        "acceptance_rate": (accepted / len(decisions)) if decisions else None,
        "species_counts": dict(sorted(species.items())),
        "box_signature": json_digest(box_rows),
        "result_signature": json_digest(classified_rows),
    }


def job_results_summary(job, *, tracked_names=()):
    rows = sorted((_job_file_summary(item) for item in job.results), key=lambda row: row["file"])
    state = getattr(job.state, "value", str(job.state))
    # The job may cap the requested batch based on memory or retry after OOM.
    # Keep execution metadata separate from the signature of actual predictions.
    batches = dict.fromkeys(tracked_names)
    batches.update({
        Path(item.path).name: item.detection_data.get("tracking_batch_size")
        for item in job.results if (item.detection_data or {}).get("video_mode") == "all"
    })
    return {
        "state": state,
        "error": job.error,
        "processed": job.processed,
        "failed_count": job.failed_count,
        "files": rows,
        "tracking_batches": batches,
        "result_signature": json_digest(rows),
    }


def compare_decisions(base_records, current_records):
    if len(base_records) != len(current_records):
        return {
            "track_count_equal": False,
            "baseline_tracks": len(base_records),
            "current_tracks": len(current_records),
            "acceptance_changes": None,
            "displayed_species_changes": None,
            "exact_decision_equal": False,
        }
    acceptance_changes = 0
    best_species_changes = 0
    displayed_species_changes = 0
    candidate_changes = 0
    max_score_delta = 0.0
    base_species = Counter()
    current_species = Counter()
    exact = True
    for left, right in zip(base_records, current_records, strict=True):
        if left.get("accepted") != right.get("accepted"):
            acceptance_changes += 1
        if left.get("best_species") != right.get("best_species"):
            best_species_changes += 1
        if left.get("displayed_species") != right.get("displayed_species"):
            displayed_species_changes += 1
        base_species[left.get("displayed_species")] += 1
        current_species[right.get("displayed_species")] += 1
        if left.get("candidates") != right.get("candidates"):
            candidate_changes += 1
        for field in ("known_score", "threshold", "confidence", "ridge_score", "within_score"):
            a, b = left.get(field), right.get(field)
            if a is not None and b is not None:
                max_score_delta = max(max_score_delta, abs(float(a) - float(b)))
        if left != right:
            exact = False
    return {
        "track_count_equal": True,
        "acceptance_changes": acceptance_changes,
        "best_species_changes": best_species_changes,
        "displayed_species_changes": displayed_species_changes,
        "candidate_changes": candidate_changes,
        "max_abs_score_delta": max_score_delta,
        "baseline_species": dict(sorted(base_species.items())),
        "current_species": dict(sorted(current_species.items())),
        "exact_decision_equal": exact,
    }


def compare_outcomes(baseline, current):
    return {
        "box_signature_equal": baseline.get("box_signature") == current.get("box_signature"),
        "classified_box_signature_equal": (
            baseline.get("classified_box_signature") == current.get("classified_box_signature")
        ),
        "total_boxes_equal": baseline.get("total_boxes") == current.get("total_boxes"),
        "acceptance_rate_delta": (
            None if baseline.get("acceptance_rate") is None or current.get("acceptance_rate") is None
            else float(current["acceptance_rate"]) - float(baseline["acceptance_rate"])
        ),
        "species_counts_equal": baseline.get("species_counts") == current.get("species_counts"),
        **compare_decisions(
            baseline.get("decision_records", []),
            current.get("decision_records", []),
        ),
    }


def _load_plan(args):
    samples = Path(args.samples).resolve()
    all_media = supported_media(samples)
    images = [path for path in all_media if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}]
    videos = [path for path in all_media if path.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}]
    if not images or not videos:
        raise ValueError("Sample directory must contain both photos and videos")
    return samples, all_media, images, videos


def worker_main(args):
    for key in ("NERI_DINO_STATE_DIR", "NERI_TRAINING_STATE_DIR", "YOLO_CONFIG_DIR",
                "MPLCONFIGDIR", "TORCH_HOME", "HF_HOME"):
        configured = os.environ.get(key)
        if configured:
            Path(configured).expanduser().mkdir(parents=True, exist_ok=True)
    code_root = Path(args.code_root).resolve()
    if str(code_root) != str(ROOT):
        sys.path[:] = [
            item for item in sys.path
            if item and Path(item).resolve() != ROOT.resolve()
        ]
    sys.path.insert(0, str(code_root))

    import cv2
    import numpy as np
    import torch
    import ultralytics
    from threadpoolctl import threadpool_limits

    try:
        from system.backend import job_manager as backend
    except ImportError:
        from system.backend import services as backend
    from system.backend import models as backend_models
    from system.dino import image_processor
    from system.dinov3 import tracked_video
    from system.dinov3.tensorrt_video import configure_detector
    from unittest.mock import patch

    worker_root = Path(args.work_root).resolve()
    worker_root.mkdir(parents=True, exist_ok=True)
    state_root = worker_root / "state"
    log_root = worker_root / "logs"
    for directory in (state_root, log_root):
        directory.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NERI_DINO_STATE_DIR", str(state_root / "dino"))
    os.environ.setdefault("NERI_TRAINING_STATE_DIR", str(state_root / "training"))

    def isolated_runtime_logs(*parts):
        target = log_root.joinpath(*parts)
        target.mkdir(parents=True, exist_ok=True)
        return str(target)

    image_processor._runtime_logs_dir = isolated_runtime_logs
    ultralytics.utils.LOGGER.setLevel(logging.ERROR)
    if ultralytics.__version__ != REQUIRED_ULTRALYTICS:
        raise RuntimeError(
            f"Desktop media benchmark requires Ultralytics {REQUIRED_ULTRALYTICS}, "
            f"got {ultralytics.__version__} from {Path(ultralytics.__file__).resolve()}"
        )
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)

    from ultralytics.trackers.track import TRACKER_MAP
    tracker_available = "ultralytics-tracker" in TRACKER_MAP
    if not tracker_available:
        raise RuntimeError(
            f"Ultralytics {REQUIRED_ULTRALYTICS} must register ultralytics-tracker; "
            f"imported {Path(ultralytics.__file__).resolve()}"
        )

    samples, all_media, images, videos = _load_plan(args)
    media_by_name = {path.name: path for path in all_media}
    video_names = [path.name for path in videos]
    image_names = [path.name for path in images]

    def make_options(video_mode, classifier, *, lazy_retry_views=None):
        kwargs = dict(
            enable_detection=True,
            model_path=str(Path(args.detector).resolve()),
            classification_model_path=str(Path(classifier).resolve()),
            confidence=0.25,
            iou=0.45,
            use_fp16=False,
            model_acceleration="pytorch",
            use_augment=False,
            use_agnostic_nms=True,
            batch_size=args.batch_size,
            imgsz=args.imgsz,
            vid_stride=args.vid_stride,
            video_mode=video_mode,
        )
        fields = getattr(backend_models.ProcessingOptions, "model_fields", {})
        if "lazy_retry_views" in fields:
            if lazy_retry_views is not None:
                kwargs["lazy_retry_views"] = bool(lazy_retry_views)
        elif lazy_retry_views:
            raise RuntimeError("This code tree has no ProcessingOptions.lazy_retry_views")
        return backend_models.ProcessingOptions(**kwargs)

    shared_input_root = (
        Path(args.shared_input_root).resolve()
        if getattr(args, "shared_input_root", None)
        else (worker_root / "shared-input").resolve()
    )
    shared_input_root.mkdir(parents=True, exist_ok=True)

    def prepare_shared_input(task_key, label, selected_names):
        input_dir = (shared_input_root / task_key / label).resolve()
        try:
            input_dir.relative_to(shared_input_root)
        except ValueError as exc:
            raise RuntimeError(f"Unsafe shared input path: {input_dir}") from exc
        input_dir.mkdir(parents=True, exist_ok=True)
        for filename in ("detections.db", "detections.db-wal", "detections.db-shm"):
            generated = (input_dir / filename).resolve()
            if generated.parent == input_dir and generated.is_file():
                generated.unlink()
        copy_media([media_by_name[name] for name in selected_names], input_dir)
        return input_dir

    def patch_backend_runtime(state_path, target_log_dir, load_times):
        stack = ExitStack()
        targets = []
        for target in (backend, getattr(backend, "_legacy", None)):
            if target is not None and target not in targets:
                targets.append(target)
        for target in targets:
            if hasattr(target, "job_state_path"):
                stack.enter_context(patch.object(target, "job_state_path", return_value=state_path))
            if hasattr(target, "batch_log_directory"):
                stack.enter_context(patch.object(
                    target, "batch_log_directory", return_value=target_log_dir,
                ))
            if hasattr(target, "_load_detector"):
                original = target._load_detector

                def timed_load(*load_args, _original=original, **load_kwargs):
                    started = time.perf_counter()
                    try:
                        detector = _original(*load_args, **load_kwargs)
                    finally:
                        load_times.append((time.perf_counter() - started) * 1000.0)
                    return detector

                stack.enter_context(patch.object(target, "_load_detector", timed_load))
        return stack

    def run_job_once(task_dir, label, selected_names, classifier, video_mode, *,
                     lazy_retry_views=None, shared_task_key=None):
        run_dir = task_dir / label
        input_dir = prepare_shared_input(shared_task_key or task_dir.name, label, selected_names)
        output_dir = run_dir / "out"
        state_dir = run_dir / "state"
        target_log_dir = run_dir / "logs" / "batch"
        for directory in (output_dir, state_dir, target_log_dir):
            directory.mkdir(parents=True, exist_ok=True)

        options = make_options(video_mode, classifier, lazy_retry_views=lazy_retry_views)
        request = backend_models.CreateJobRequest(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            options=options,
        )
        state_path = state_dir / "job_state.json"
        load_times = []
        with patch_backend_runtime(state_path, target_log_dir, load_times):
            manager = backend.ProcessingJobManager(max_workers=1)
            started = time.perf_counter()
            snapshot = manager.create_job(request)
            manager._executor.shutdown(wait=True)
            total_ms = (time.perf_counter() - started) * 1000.0
            job = manager.get_job(snapshot.id)
        init_ms = sum(load_times)
        tracked_names = {p.name for p in videos}.intersection(selected_names) if video_mode == "all" else ()
        summary = job_results_summary(job, tracked_names=tracked_names)
        summary["inputs_complete"] = (
            summary["processed"] == len(selected_names)
            and sorted(row["file"] for row in summary["files"]) == sorted(selected_names)
        )
        result = {
            "label": label,
            "total_ms": total_ms,
            "model_init_ms": init_ms,
            "post_init_ms": total_ms - init_ms,
            "load_calls": len(load_times),
            **summary,
        }
        del manager
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return result

    def run_job_task(task_name, selected_names, classifier, video_mode, *,
                     lazy_retry_views=None, warmup_names=None, shared_task_key=None):
        task_dir = worker_root / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        runs = []
        shared_key = shared_task_key or task_name
        if args.job_warmup:
            warmup_selection = warmup_names or selected_names[:1]
            runs.append(run_job_once(
                task_dir, "warmup", warmup_selection, classifier, video_mode,
                lazy_retry_views=lazy_retry_views, shared_task_key=shared_key,
            ))
        for index in range(args.job_repeats):
            runs.append(run_job_once(
                task_dir, f"run-{index + 1}", selected_names, classifier, video_mode,
                lazy_retry_views=lazy_retry_views, shared_task_key=shared_key,
            ))
        measured = [run for run in runs if run["label"] != "warmup"]
        return {
            "classifier": str(Path(classifier).resolve()),
            "video_mode": video_mode,
            "lazy_retry_views": lazy_retry_views,
            "warmup": next((run for run in runs if run["label"] == "warmup"), None),
            "measured": measured,
            "total_ms_median": median(run["total_ms"] for run in measured),
            "model_init_ms_median": median(run["model_init_ms"] for run in measured),
            "post_init_ms_median": median(run["post_init_ms"] for run in measured),
        }

    @contextmanager
    def timed_capture(seconds, calls):
        original = cv2.VideoCapture

        class Capture:
            def __init__(self, *capture_args, **capture_kwargs):
                started = time.perf_counter()
                self._capture = original(*capture_args, **capture_kwargs)
                seconds["decode"] += time.perf_counter() - started
                calls["open"] += 1

            def __getattr__(self, name):
                return getattr(self._capture, name)

            def _timed(self, name, method, *capture_args, **capture_kwargs):
                started = time.perf_counter()
                result = method(*capture_args, **capture_kwargs)
                seconds["decode"] += time.perf_counter() - started
                calls[name] += 1
                return result

            def grab(self):
                return self._timed("grab", self._capture.grab)

            def retrieve(self):
                return self._timed("retrieve", self._capture.retrieve)

            def read(self):
                return self._timed("read", self._capture.read)

            def release(self):
                return self._timed("release", self._capture.release)

        with patch.object(cv2, "VideoCapture", Capture):
            yield

    def run_views(detector, video_path, saved, cache, lazy_retry_views):
        classifier = detector.dinov3_classifier
        original_encode = classifier.encoder.encode
        original_classify = classifier.classify_features
        seconds = Counter()
        decode_calls = Counter()
        encoder_batches = []
        head_batches = []

        def timed_encode(crops, **kwargs):
            started = time.perf_counter()
            result = original_encode(crops, **kwargs)
            seconds["encoder"] += time.perf_counter() - started
            encoder_batches.append(len(crops))
            return result

        def timed_classify(features, **kwargs):
            started = time.perf_counter()
            result = original_classify(features, **kwargs)
            seconds["head"] += time.perf_counter() - started
            head_batches.append(len(features))
            return result

        parameters = inspect.signature(tracked_video._classify_tracks).parameters
        extra = {}
        if "lazy_retry_views" in parameters and lazy_retry_views is not None:
            extra["lazy_retry_views"] = bool(lazy_retry_views)
        with (
            timed_capture(seconds, decode_calls),
            patch.object(classifier.encoder, "encode", timed_encode),
            patch.object(classifier, "classify_features", timed_classify),
        ):
            started = time.perf_counter()
            decisions = tracked_video._classify_tracks(
                detector,
                str(video_path),
                saved["event"],
                saved["tracks"],
                saved["width"],
                saved["height"],
                lambda: None,
                cache.copy(),
                **extra,
            )
            seconds["total"] = time.perf_counter() - started
        return {
            "ms": {key: seconds[key] * 1000.0 for key in ("total", "decode", "encoder", "head")},
            "decode_calls": dict(decode_calls),
            "encoder_batches": encoder_batches,
            "head_batches": head_batches,
            "outcome": classify_summary(saved["tracks"], decisions),
            "decision_object_count": len(decisions),
        }

    def capture_tracks(detector, video_path, options):
        """Run the real tracked-video path and retain its exact confirmed tracks for replay."""
        original = tracked_video._classify_tracks
        saved = {}
        started = time.perf_counter()

        def capture(det, path, event, tracks, width, height, check_cancelled, cache, **kwargs):
            saved.update(
                tracks=tracks,
                cache=cache.copy(),
                width=width,
                height=height,
                event=event,
                tracking_ms=(time.perf_counter() - started) * 1000.0,
            )
            decisions = original(
                det, path, event, tracks, width, height, check_cancelled, cache, **kwargs,
            )
            saved["reference_decisions"] = decisions
            return decisions

        with (
            patch.object(tracked_video, "_classify_tracks", capture),
            patch.object(tracked_video, "video_engine", return_value=None),
        ):
            data = tracked_video.classify_tracked_video(
                detector, video_path, options, check_cancelled=lambda: None,
            )
        if "tracks" not in saved:
            raise RuntimeError(f"Tracking did not invoke _classify_tracks for {video_path}")
        return saved, data

    def run_tracked_task(task_name, classifier):
        task_dir = worker_root / task_name
        input_dir = prepare_shared_input(task_name, "videos", video_names)
        detector_path = str(Path(args.detector).resolve())
        classifier_path = str(Path(classifier).resolve())
        options = make_options("all", classifier)

        started = time.perf_counter()
        detector = backend._load_detector(detector_path, classifier_path, "pytorch")
        init_ms = (time.perf_counter() - started) * 1000.0
        configure_detector(detector, options)

        if args.implementation == "current":
            mode_specs = [("default", False), ("lazy_retry", True)]
        else:
            mode_specs = [("baseline", None)]

        reports = {}
        try:
            for video_name in video_names:
                video_path = input_dir / video_name
                saved, reference_data = capture_tracks(detector, video_path, options)
                views = {
                    key: tracked_video._representatives(points, saved["width"], saved["height"])
                    for key, points in saved["tracks"].items()
                    if points and points[0].category == "animal"
                }
                selected = {
                    point
                    for primary, best in views.values()
                    for point in (*primary, *best)
                }
                cached_selected = sum(point in saved["cache"] for point in selected)
                box_signature, total_boxes = tracks_box_signature(saved["tracks"])
                reference_boxes = reference_data.get("检测框") or []
                sampled_frames = reference_data.get("sampled_frames")

                measured = {mode: [] for mode, _ in mode_specs}
                warmup_ms = {}
                for trial in range(args.replay_repeats + 1):
                    offset = trial % len(mode_specs)
                    ordered_modes = mode_specs[offset:] + mode_specs[:offset]
                    for mode, lazy in ordered_modes:
                        result = run_views(
                            detector, video_path, saved, saved["cache"], lazy,
                        )
                        if trial == 0:
                            warmup_ms[mode] = result["ms"]
                        else:
                            measured[mode].append(result)

                mode_reports = {}
                for mode, _lazy in mode_specs:
                    runs = measured[mode]
                    outcomes = [run["outcome"] for run in runs]
                    first_outcome = outcomes[0] if outcomes else None
                    consistent = bool(outcomes) and all(
                        item["classified_box_signature"] == first_outcome["classified_box_signature"]
                        and item["decision_records"] == first_outcome["decision_records"]
                        for item in outcomes[1:]
                    )
                    mode_reports[mode] = {
                        "warmup_ms": warmup_ms.get(mode),
                        "median_ms": {
                            key: median(run["ms"][key] for run in runs)
                            for key in ("total", "decode", "encoder", "head")
                        },
                        "runs": [
                            {
                                "ms": run["ms"],
                                "decode_calls": run["decode_calls"],
                                "encoder_batches": run["encoder_batches"],
                                "head_batches": run["head_batches"],
                            }
                            for run in runs
                        ],
                        "outcome": first_outcome,
                        "repeat_consistent": consistent,
                    }
                reports[video_name] = {
                    "tracking_ms": saved["tracking_ms"],
                    "width": saved["width"],
                    "height": saved["height"],
                    "box_signature": box_signature,
                    "total_boxes": total_boxes,
                    "selected_views": len(selected),
                    "cached_selected_views": cached_selected,
                    "cache_complete": cached_selected == len(selected),
                    "reference": {
                        "total_frames": reference_data.get("total_frames"),
                        "total_frames_processed": reference_data.get("total_frames_processed"),
                        "sampled_frames": (
                            len(sampled_frames) if isinstance(sampled_frames, list) else None
                        ),
                        "box_count": len(reference_boxes),
                        "confirmed_box_count": total_boxes,
                        "unconfirmed_box_count": reference_data.get("tracking_unconfirmed_box_count", 0),
                        "unconfirmed_frame_count": reference_data.get("tracking_unconfirmed_frame_count", 0),
                        "sequence_completed": reference_data.get("sequence_completed"),
                        "species_name": reference_data.get("物种名称"),
                        "tracker_config": reference_data.get("tracker_config"),
                        "ultralytics_version": reference_data.get("ultralytics_version"),
                    },
                    "modes": mode_reports,
                }
        finally:
            del detector
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return {
            "classifier": classifier_path,
            "encoder_backend": (
                "litert"
                if "Neri-TGEF-48.neri.json" in Path(classifier_path).name
                else "pytorch"
            ),
            "model_init_ms": init_ms,
            "videos": reports,
        }

    tasks = {}
    with threadpool_limits(limits=args.threads):
        task_definitions = [
            ("photos_litert", lambda: run_job_task(
                "photos_litert", image_names, args.classifier, "skip",
                warmup_names=[image_names[0]],
            )),
            ("mixed_all", lambda: run_job_task(
                "mixed_all", [path.name for path in all_media],
                args.pytorch_video_classifier, "all",
                warmup_names=[image_names[0]],
            )),
            ("mixed_fast", lambda: run_job_task(
                "mixed_fast", [path.name for path in all_media],
                args.pytorch_video_classifier, "fast",
                warmup_names=[image_names[0]],
            )),
        ]
        if args.include_job_optin and args.implementation == "current":
            task_definitions.append(("mixed_all_optin", lambda: run_job_task(
                "mixed_all_optin", [path.name for path in all_media],
                args.pytorch_video_classifier, "all", lazy_retry_views=True,
                shared_task_key="mixed_all",
            )))
        task_definitions.extend([
            ("tracked_cpu_litert", lambda: run_tracked_task(
                "tracked_cpu_litert", args.video_classifier,
            )),
            ("tracked_pytorch", lambda: run_tracked_task(
                "tracked_pytorch", args.pytorch_video_classifier,
            )),
        ])
        for name, task in task_definitions:
            print(f"[worker:{args.implementation}] {name}", flush=True)
            try:
                tasks[name] = task()
            except Exception as exc:  # noqa: BLE001 - report each benchmark path
                tasks[name] = {
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": __import__("traceback").format_exc(),
                }

    report = {
        "implementation": args.implementation,
        "code_root": str(code_root),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "ultralytics": ultralytics.__version__,
        "ultralytics_file": str(Path(ultralytics.__file__).resolve()),
        "ultralytics_tracker_available": tracker_available,
        "shared_input_root": str(shared_input_root),
        "threads": args.threads,
        "settings": {
            "imgsz": args.imgsz,
            "vid_stride": args.vid_stride,
            "batch_size": args.batch_size,
            "job_warmup": args.job_warmup,
            "job_repeats": args.job_repeats,
            "replay_repeats": args.replay_repeats,
        },
        "samples": {
            "photos": image_names,
            "videos": video_names,
            "sha256": {
                path.name: sha256_file(media_by_name[path.name])
                for path in all_media
            },
        },
        "models": {
            "detector": str(Path(args.detector).resolve()),
            "image_classifier": str(Path(args.classifier).resolve()),
            "video_classifier": str(Path(args.video_classifier).resolve()),
            "pytorch_video_classifier": str(Path(args.pytorch_video_classifier).resolve()),
        },
        "tasks": tasks,
    }
    output = Path(args.worker_output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _timed_job_rows(task):
    return task.get("measured", [])


def compare_job_tasks(baseline, current):
    if baseline is None or current is None:
        return {"available": False}
    if baseline.get("error") or current.get("error"):
        return {
            "available": False,
            "baseline_error": baseline.get("error"),
            "current_error": current.get("error"),
        }
    base_rows = _timed_job_rows(baseline)
    current_rows = _timed_job_rows(current)
    if not base_rows or not current_rows:
        return {"available": False}
    base_result = base_rows[0]
    current_result = current_rows[0]
    paired = list(zip(base_rows, current_rows))
    same_count = len(base_rows) == len(current_rows)
    equal = [
        bool(left.get("result_signature")) and left["result_signature"] == right.get("result_signature")
        for left, right in paired
    ]
    batches = [
        {"baseline": a.get("tracking_batches", {}), "current": b.get("tracking_batches", {})}
        for a, b in paired
    ]
    comparable = same_count and all(
        pair["baseline"] == pair["current"] and all(
            type(value) is int and value > 0 for side in pair.values() for value in side.values()
        )
        for pair in batches
    )
    return {
        "available": True,
        "actual_tracking_batches": batches,
        "tracking_batches_comparable": comparable,
        "result_signature_equal": same_count and all(equal),
        "matching_repeats": sum(equal),
        "all_jobs_completed": same_count and all(
            row.get("state") == "completed" and row.get("failed_count") == 0 and row.get("inputs_complete", True)
            for row in [*base_rows, *current_rows]
        ),
        "state_equal": same_count and all(a.get("state") == b.get("state") for a, b in paired),
        "baseline_state": base_result.get("state"),
        "current_state": current_result.get("state"),
        "baseline_processed": base_result.get("processed"),
        "current_processed": current_result.get("processed"),
        "baseline_failed_count": base_result.get("failed_count"),
        "current_failed_count": current_result.get("failed_count"),
        "baseline_result_signature": base_result.get("result_signature"),
        "current_result_signature": current_result.get("result_signature"),
        "timing": {
            "baseline_total_ms": baseline.get("total_ms_median"),
            "current_total_ms": current.get("total_ms_median"),
            "baseline_model_init_ms": baseline.get("model_init_ms_median"),
            "current_model_init_ms": current.get("model_init_ms_median"),
            "baseline_post_init_ms": baseline.get("post_init_ms_median"),
            "current_post_init_ms": current.get("post_init_ms_median"),
            "total_ratio_current_over_baseline": (
                current.get("total_ms_median") / baseline.get("total_ms_median")
                if comparable and baseline.get("total_ms_median") else None
            ),
        },
        "files": {
            "baseline": base_result.get("files"),
            "current": current_result.get("files"),
        },
    }


def _mode_timing(mode_report):
    return mode_report.get("median_ms", {}) if mode_report else {}


def compare_tracked_tasks(baseline, current):
    if baseline is None or current is None:
        return {"available": False}
    if baseline.get("error") or current.get("error"):
        return {
            "available": False,
            "baseline_error": baseline.get("error"),
            "current_error": current.get("error"),
        }
    videos = {}
    for name, base_video in baseline.get("videos", {}).items():
        current_video = current.get("videos", {}).get(name)
        if current_video is None:
            videos[name] = {"available": False, "current_missing": True}
            continue
        base_mode = base_video.get("modes", {}).get("baseline")
        current_default = current_video.get("modes", {}).get("default")
        current_lazy = current_video.get("modes", {}).get("lazy_retry")
        comparison = {
            "available": True,
            "tracking_box_signature_equal": (
                base_video.get("box_signature") == current_video.get("box_signature")
            ),
            "tracking_ms": {
                "baseline": base_video.get("tracking_ms"),
                "current": current_video.get("tracking_ms"),
            },
            "reference_output": {
                "baseline": base_video.get("reference"),
                "current": current_video.get("reference"),
                "box_count_equal": (
                    (base_video.get("reference") or {}).get("box_count")
                    == (current_video.get("reference") or {}).get("box_count")
                ),
            },
            "cache": {
                "baseline_selected": base_video.get("selected_views"),
                "baseline_cached": base_video.get("cached_selected_views"),
                "current_selected": current_video.get("selected_views"),
                "current_cached": current_video.get("cached_selected_views"),
            },
            "baseline_vs_current_default": {
                **compare_outcomes(
                    (base_mode or {}).get("outcome") or {},
                    (current_default or {}).get("outcome") or {},
                ),
                "timing": {
                    "baseline_ms": _mode_timing(base_mode),
                    "current_default_ms": _mode_timing(current_default),
                },
                "baseline_encoder_batches": (
                    base_mode["runs"][0]["encoder_batches"]
                    if base_mode and base_mode.get("runs") else None
                ),
                "current_default_encoder_batches": (
                    current_default["runs"][0]["encoder_batches"]
                    if current_default and current_default.get("runs") else None
                ),
            },
        }
        if current_lazy is not None and current_default is not None:
            comparison["current_default_vs_lazy_retry"] = {
                **compare_outcomes(
                    current_default.get("outcome") or {},
                    current_lazy.get("outcome") or {},
                ),
                "timing": {
                    "current_default_ms": _mode_timing(current_default),
                    "current_lazy_ms": _mode_timing(current_lazy),
                },
                "current_default_encoder_batches": (
                    current_default["runs"][0]["encoder_batches"]
                    if current_default.get("runs") else None
                ),
                "current_lazy_encoder_batches": (
                    current_lazy["runs"][0]["encoder_batches"]
                    if current_lazy.get("runs") else None
                ),
            }
        videos[name] = comparison
    return {"available": True, "videos": videos}


def compare_reports(baseline, current):
    base_tasks = baseline.get("tasks", {})
    current_tasks = current.get("tasks", {})
    comparisons = {
        "photos_litert": compare_job_tasks(
            base_tasks.get("photos_litert"), current_tasks.get("photos_litert"),
        ),
        "mixed_all": compare_job_tasks(
            base_tasks.get("mixed_all"), current_tasks.get("mixed_all"),
        ),
        "mixed_fast": compare_job_tasks(
            base_tasks.get("mixed_fast"), current_tasks.get("mixed_fast"),
        ),
        "tracked_cpu_litert": compare_tracked_tasks(
            base_tasks.get("tracked_cpu_litert"), current_tasks.get("tracked_cpu_litert"),
        ),
        "tracked_pytorch": compare_tracked_tasks(
            base_tasks.get("tracked_pytorch"), current_tasks.get("tracked_pytorch"),
        ),
    }
    if "mixed_all_optin" in current_tasks:
        comparisons["current_job_default_vs_optin"] = compare_job_tasks(
            current_tasks.get("mixed_all"), current_tasks.get("mixed_all_optin"),
        )
    return comparisons


def _worker_env(work_root, implementation):
    base = work_root / "env" / implementation
    private_dirs = {
        "NERI_DINO_STATE_DIR": base / "dino",
        "NERI_TRAINING_STATE_DIR": base / "training",
    }
    default_dirs = {
        "YOLO_CONFIG_DIR": base / "ultralytics",
        "MPLCONFIGDIR": base / "matplotlib",
        "TORCH_HOME": base / "torch",
        "HF_HOME": base / "huggingface",
    }
    env = os.environ.copy()
    for key, directory in private_dirs.items():
        directory.mkdir(parents=True, exist_ok=True)
        env[key] = str(directory)
    for key, directory in default_dirs.items():
        configured = env.get(key)
        path = Path(configured).expanduser() if configured else directory
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path.resolve())
    env.setdefault("YOLO_AUTOINSTALL", "false")
    env.setdefault("YOLO_OFFLINE", "true")
    env.setdefault("WANDB_DISABLED", "true")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def run_worker(script, implementation, code_root, args, work_root, worker_output,
               shared_input_root):
    command = [
        sys.executable,
        "-B",
        str(script),
        "--worker",
        "--implementation",
        implementation,
        "--code-root",
        str(code_root),
        "--work-root",
        str(work_root),
        "--worker-output",
        str(worker_output),
        "--shared-input-root",
        str(shared_input_root),
        "--samples",
        str(args.samples),
        "--detector",
        str(args.detector),
        "--classifier",
        str(args.classifier),
        "--video-classifier",
        str(args.video_classifier),
        "--pytorch-video-classifier",
        str(args.pytorch_video_classifier),
        "--threads",
        str(args.threads),
        "--imgsz",
        str(args.imgsz),
        "--vid-stride",
        str(args.vid_stride),
        "--batch-size",
        str(args.batch_size),
        "--job-repeats",
        str(args.job_repeats),
        "--replay-repeats",
        str(args.replay_repeats),
    ]
    if not args.job_warmup:
        command.append("--no-job-warmup")
    if args.include_job_optin:
        command.append("--include-job-optin")
    log_path = work_root / "logs" / f"{implementation}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_stream:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=_worker_env(work_root, implementation),
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if completed.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        raise RuntimeError(
            f"{implementation} worker failed with exit code {completed.returncode}\n{tail}"
        )
    return _read_json(worker_output)


def parent_main(args):
    samples, all_media, images, videos = _load_plan(args)
    run_id = time.strftime("%Y%m%d-%H%M%S")
    run_root = Path(args.work_root).resolve() / run_id
    run_root.mkdir(parents=True, exist_ok=False)

    baseline_root = args.baseline_root
    if baseline_root is None:
        baseline_root = export_baseline(
            ROOT,
            args.baseline_ref,
            run_root / "baseline-head",
            run_root / "baseline-head.zip",
        )
    else:
        baseline_root = Path(baseline_root).resolve()

    pytorch_manifest = args.pytorch_video_classifier
    if pytorch_manifest is None:
        pytorch_manifest = materialize_pytorch_tgef(
            args.video_classifier,
            args.pytorch_encoder_manifest,
            run_root / "models" / "neri-tgef-48-pytorch",
        )
    else:
        pytorch_manifest = Path(pytorch_manifest).resolve()

    parameter = argparse.Namespace(**vars(args))
    parameter.samples = samples
    parameter.detector = Path(args.detector).resolve()
    parameter.classifier = Path(args.classifier).resolve()
    parameter.video_classifier = Path(args.video_classifier).resolve()
    parameter.pytorch_video_classifier = pytorch_manifest

    script = Path(__file__).resolve()
    baseline_output = run_root / "baseline.json"
    current_output = run_root / "current.json"
    baseline_work = run_root / "baseline-work"
    current_work = run_root / "current-work"
    shared_input_root = run_root / "shared-input"
    shared_input_root.mkdir(parents=True, exist_ok=True)
    order = [
        ("baseline", baseline_root, baseline_work, baseline_output),
        ("current", ROOT, current_work, current_output),
    ]
    if args.current_first:
        order.reverse()
    results = {
        label: run_worker(script, label, root, parameter, work, output, shared_input_root)
        for label, root, work, output in order
    }
    baseline, current = results["baseline"], results["current"]

    report = {
        "scope": {
            "purpose": "R14 desktop media and tracked-video validation",
            "worker_order": list(results),
            "sample_count": len(all_media),
            "photo_count": len(images),
            "video_count": len(videos),
            "note": "Small real sample set; timings and acceptance changes are descriptive and not extrapolated.",
        },
        "baseline": {
            "reference": args.baseline_ref,
            "root": str(baseline_root),
            "commit": subprocess.check_output(
                ["git", "rev-parse", args.baseline_ref], cwd=ROOT, text=True,
            ).strip(),
        },
        "current_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
        ).strip(),
        "samples": {
            "source": str(samples),
            "files": {
                path.name: {
                    "size": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
                for path in all_media
            },
        },
        "models": {
            "detector": str(parameter.detector),
            "image_classifier": str(parameter.classifier),
            "cpu_video_classifier": str(parameter.video_classifier),
            "pytorch_video_classifier": str(parameter.pytorch_video_classifier),
            "pytorch_manifest_assembled_from_res_model": args.pytorch_video_classifier is None,
        },
        "settings": {
            "imgsz": args.imgsz,
            "vid_stride": args.vid_stride,
            "batch_size": args.batch_size,
            "job_warmup": args.job_warmup,
            "job_repeats": args.job_repeats,
            "replay_repeats": args.replay_repeats,
            "include_job_optin": args.include_job_optin,
            "threads": args.threads,
        },
        "environment": {
            "python": current.get("python"),
            "torch": current.get("torch"),
            "opencv": current.get("opencv"),
            "numpy": current.get("numpy"),
            "cuda_available": current.get("cuda_available"),
            "gpu": current.get("gpu"),
            "ultralytics": current.get("ultralytics"),
            "ultralytics_file": current.get("ultralytics_file"),
            "baseline_ultralytics": baseline.get("ultralytics"),
            "current_ultralytics": current.get("ultralytics"),
            "baseline_ultralytics_file": baseline.get("ultralytics_file"),
            "ultralytics_tracker_available": current.get("ultralytics_tracker_available"),
        },
        "comparisons": compare_reports(baseline, current),
        "workers": {
            "baseline_report": str(baseline_output),
            "current_report": str(current_output),
            "logs": {
                "baseline": str(baseline_work / "logs" / "baseline.log"),
                "current": str(current_work / "logs" / "current.log"),
            },
        },
        "baseline_report": baseline,
        "current_report": current,
    }
    output = Path(args.output).resolve() if args.output else run_root / "desktop-media-benchmark.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "comparisons": report["comparisons"],
        "workers": report["workers"],
    }, ensure_ascii=False, indent=2))
    if args.require_parity:
        comparisons = report["comparisons"]
        for task in ("photos_litert", "mixed_all", "mixed_fast"):
            item = comparisons[task]
            if item.get("available") and not item.get("tracking_batches_comparable"):
                raise RuntimeError(
                    f"Different or missing effective tracking batches in {task}. "
                    f"Compare actual_tracking_batches or retry with --batch-size 1. See {output}"
                )
            if not item.get("all_jobs_completed") or not item.get("result_signature_equal"):
                raise RuntimeError(f"Default job parity failed: {task}. See {output}")
        for task in ("tracked_cpu_litert", "tracked_pytorch"):
            decisions = comparisons[task].get("videos") or {}
            if len(decisions) != len(videos) or not all(
                row.get("tracking_box_signature_equal") and
                row.get("baseline_vs_current_default", {}).get("exact_decision_equal")
                for row in decisions.values()
            ):
                raise RuntimeError(f"Default video decisions changed: {task}. See {output}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True,
                        help="Isolated directory containing the supplied photos and videos")
    parser.add_argument("--detector", type=Path, default=ROOT / DEFAULT_DETECTOR)
    parser.add_argument("--classifier", type=Path, default=ROOT / DEFAULT_IMAGE_CLASSIFIER)
    parser.add_argument("--video-classifier", type=Path, default=ROOT / DEFAULT_VIDEO_CLASSIFIER)
    parser.add_argument("--pytorch-encoder-manifest", type=Path, default=ROOT / DEFAULT_PYTORCH_ENCODER)
    parser.add_argument("--pytorch-video-classifier", type=Path,
                        help="Optional pre-materialized PyTorch TGEF manifest")
    parser.add_argument("--baseline-root", type=Path,
                        help="Existing git-archive export; otherwise export --baseline-ref")
    parser.add_argument("--baseline-ref", default="0c1f0fe0404f17124aabac5cbe384dd0edb18bd1")
    parser.add_argument("--current-first", action="store_true", help="Reverse worker order to check warmup bias")
    parser.add_argument("--require-parity", action="store_true", help="Fail if any default result differs")
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--vid-stride", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Use 1 for fixed tracking precision. Larger requests may be reduced at runtime.")
    parser.add_argument("--job-repeats", type=int, default=1)
    parser.add_argument("--replay-repeats", type=int, default=2)
    parser.add_argument("--no-job-warmup", dest="job_warmup", action="store_false")
    parser.set_defaults(job_warmup=True)
    parser.add_argument("--include-job-optin", action="store_true",
                        help="Also run the current tree's ProcessingJobManager with lazy_retry_views=True")

    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--implementation", choices=("baseline", "current"), help=argparse.SUPPRESS)
    parser.add_argument("--code-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--shared-input-root", type=Path, help=argparse.SUPPRESS)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.worker:
        if not args.implementation or not args.code_root or not args.worker_output:
            parser.error("worker mode requires implementation, code-root and worker-output")
        worker_main(args)
    else:
        if not args.work_root:
            parser.error("--work-root is required")
        parent_main(args)


if __name__ == "__main__":
    main()
