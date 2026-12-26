"""Classify full videos using the identities emitted by Ultralytics Tracker."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
import hashlib
import logging
import math
import os
from types import SimpleNamespace

import cv2
import numpy as np

from system.adaptive_batch import accelerator_memory, is_accelerator_oom
from system.host_memory import host_memory

from .detection_categories import category_from_label, detector_category_box
from .dual_evidence import TGEF_RECIPE, crop_sharpness
from system.media_identity import file_identity
from .observation_support import encode_review_feature, make_dinov3_observation_id
from .tensorrt_video import EngineError, disable_engine, encoder_metadata, video_engine

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _Point:
    frame: int
    track: str
    category: str
    bbox: tuple[float, float, float, float]
    confidence: float


@dataclass(frozen=True, slots=True)
class _UnconfirmedDetection:
    frame: int
    category: str
    bbox: tuple[float, float, float, float]
    confidence: float


def _flatten_values(value):
    if hasattr(value, "detach"):
        value = value.detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    tolist = getattr(value, "tolist", None)
    raw = tolist() if callable(tolist) else list(value)
    flat = []

    def visit(item):
        if isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        else:
            flat.append(item)

    visit(raw)
    return flat


def _valid_track_id(raw_id):
    if isinstance(raw_id, bool):
        raise RuntimeError("追踪器返回了无效的目标编号。")
    try:
        value = float(raw_id)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError("追踪器返回了无效的目标编号。") from exc
    if not math.isfinite(value) or not value.is_integer() or value <= 0:
        raise RuntimeError("追踪器返回了无效的目标编号。")
    return int(value)


def _valid_detection_row(left, top, right, bottom, confidence):
    values = (left, top, right, bottom, confidence)
    try:
        numeric = tuple(float(value) for value in values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError("追踪器返回了无效的检测框。") from exc
    if not all(math.isfinite(value) for value in numeric):
        raise RuntimeError("追踪器返回了无效的检测框。")


def _representatives(points, width, height):
    """TGEF pools up to three views. Keep a second set for uncertain edge entries."""
    def quality(point):
        left, top, right, bottom = point.bbox
        edge = min(left / width, top / height, 1 - right / width, 1 - bottom / height) < 0.015
        return point.confidence * (0.65 if edge else 1.0)

    indices = np.linspace(0, len(points) - 1, min(3, len(points))).round().astype(int)
    primary = [points[i] for i in indices]
    best = sorted(sorted(points, key=quality, reverse=True)[:3], key=lambda p: p.frame)
    return primary, best


def _crop_budget():
    """Keep a bounded per-clip cache, leaving room for the models and review worker."""
    memory = host_memory()
    if memory is None:
        return 0
    free = memory.available
    if memory.commit_available is not None:
        free = min(free, memory.commit_available)
    return min(160 * 1024**2, max(0, free - 1024**3) // 16)


def _crop_bgr(detector, point, image):
    # The frozen TGEF crop is a channel-independent slice with 5% expansion.
    box = SimpleNamespace(xyxy=np.asarray([point.bbox]))
    result = detector._crop_single_box((0, 0, box, image, True))
    return result[2] if result is not None else None


_VIEW_BATCH = 16


def _encode_selected(detector, path, selected, check_cancelled, cache):
    """Use exact tracked pixels, with one sequential fallback for uncached frames."""
    by_frame = defaultdict(list)
    for point in selected:
        by_frame[point.frame].append(point)
    encoded = {}
    pending, crops = [], []

    def flush():
        if not crops:
            return
        check_cancelled()
        features = detector.dinov3_classifier.encoder.encode(crops, array_color="rgb")
        for point, crop, feature in zip(pending, crops, features, strict=True):
            encoded[point] = (feature.copy(), crop_sharpness(crop, array_color="rgb"))
        pending.clear()
        crops.clear()

    cap = None
    try:
        next_frame = 0
        for frame in sorted(by_frame):
            check_cancelled()
            image = None
            for point in by_frame[frame]:
                crop = cache.pop(point, None)
                if crop is None:
                    if image is None:
                        if cap is None:
                            cap = cv2.VideoCapture(str(path))
                        while next_frame <= frame:
                            check_cancelled()
                            if not cap.grab():
                                raise RuntimeError(f"视频在第 {next_frame} 帧提前结束，无法完成轨迹分类。")
                            next_frame += 1
                        ok, image = cap.retrieve()
                        if not ok or image is None:
                            raise RuntimeError(f"无法解码轨迹分类所需的第 {frame} 帧。")
                    crop = _crop_bgr(detector, point, image)
                if crop is None:
                    raise RuntimeError(f"轨迹裁切失败，帧号 {frame}。")
                pending.append(point)
                crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                if len(crops) >= _VIEW_BATCH:
                    flush()
        flush()
    finally:
        if cap is not None:
            cap.release()
    return encoded


class _TrackDecisions(dict):
    """Keep per-track predictions and their local search descriptors together."""

    def __init__(self, predictions):
        super().__init__(predictions)
        self.review_features = {}
        self.review_metrics = {}


def _classify_tracks(
    detector,
    path,
    event,
    tracks,
    width,
    height,
    check_cancelled,
    cache,
    *,
    lazy_retry_views=False,
):
    views = {key: _representatives(points, width, height)
             for key, points in tracks.items() if points[0].category == "animal"}
    if not views:
        return {}
    selected = dict.fromkeys(point for pair in views.values() for group in pair for point in group)
    # GPU embeddings can vary with batch composition. Preserve the original
    # order and dimensions. Also gather all views on a cache miss so that a
    # rejection retry cannot trigger another sequential decode.
    encoded = {}
    device = str(getattr(detector.dinov3_classifier.encoder, "device", "cpu"))
    cache_complete = all(p in cache for p in selected)
    deferred = []
    if not cache_complete:
        encoded = _encode_selected(detector, path, selected, check_cancelled, cache)
    elif not device.startswith("cpu") and not lazy_retry_views:
        # Defer only whole accelerator batches. Stable frame ordering preserves
        # each tensor's neighbours and shape, even for a partial final batch.
        ordered = sorted(selected, key=lambda point: point.frame)
        primary = {point for first, _ in views.values() for point in first}
        eager = []
        for start in range(0, len(ordered), _VIEW_BATCH):
            batch = ordered[start:start + _VIEW_BATCH]
            if primary.isdisjoint(batch):
                deferred.append(batch)
            else:
                eager.extend(batch)
        encoded = _encode_selected(detector, path, eager, check_cancelled, cache)

    def predict(keys, variant):
        choices = [point for key in keys for point in views[key][variant]]
        if not choices:
            return {}
        check_cancelled()
        needed = [p for p in choices if p not in encoded]
        if needed:
            if deferred:
                wanted = set(needed)
                needed = [p for batch in deferred if not wanted.isdisjoint(batch) for p in batch]
            encoded.update(_encode_selected(detector, path, needed, check_cancelled, cache))
        predictions = detector.dinov3_classifier.classify_features(
            np.stack([encoded[p][0] for p in choices]),
            camera_ids=[event] * len(choices),
            sequence_ids=[p.track for p in choices],
            content_ids=[f"{p.track}:{p.frame}" for p in choices],
            sharpness=[encoded[p][1] for p in choices],
            frame_order=[p.frame for p in choices],
        )
        # The TGEF head pools all observations of one sequence into one decision.
        return {point.track: pred for point, pred in zip(choices, predictions, strict=True)}

    decisions = _TrackDecisions(predict(views, 0))
    uncertain = [key for key, pred in decisions.items()
                 if not pred.accepted and views[key][0] != views[key][1]]
    for key, other in predict(uncertain, 1).items():
        if other.accepted and other.best_known_species == decisions[key].best_known_species:
            decisions[key] = other
    # Reuse the views the classifier actually encoded. Never decode extra frames.
    from .review_quality import review_quality
    for key, choices in views.items():
        points = [p for p in dict.fromkeys((*choices[0], *choices[1])) if p in encoded]
        if not points:
            continue
        metrics = review_quality(
            np.stack([encoded[p][0] for p in points]),
            (encoded[p][1] for p in points), [key] * len(points),
        )
        decisions.review_metrics.update(zip(points, metrics, strict=True))
    # Only representative frames are encoded. Store one direction per rejected
    # track, so an unencoded frame can serve as a query without another pass.
    for key, decision in decisions.items():
        if decision.accepted:
            continue
        rows = np.stack([encoded[p][0] for p in views[key][0]]).astype(np.float32, copy=False)
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        pooled = (rows / np.maximum(norms, 1e-12)).mean(axis=0)
        feature = encode_review_feature(pooled)
        if feature is not None:
            decisions.review_features[f"track:{key}"] = feature
    return decisions


def _finalize(path, points, decisions, event, fps, *, unconfirmed=(), model_fingerprint=None):
    boxes = []
    tracks = defaultdict(list)
    counts, per_frame = Counter(), Counter()
    last_frame = None
    for index, point in enumerate(points):
        if point.frame != last_frame:
            per_frame.clear()
            last_frame = point.frame
        identity = dict(track_id=point.track, event_id=event,
                        observation_id=make_dinov3_observation_id(path, index, point.bbox))
        if point.category != "animal":
            box = detector_category_box(point.category, point.confidence, point.bbox, **identity)
        else:
            pred = decisions[point.track]
            name = pred.best_known_species if pred.accepted else "Unknown"
            candidate = pred.as_candidate(detection_confidence=point.confidence)
            candidate.update(getattr(decisions, "review_metrics", {}).get(point, {}))
            candidate.update(**identity, name=name, sequence_pending=False, sequence_status="complete")
            box = {**candidate, "物种": name, "置信度": pred.confidence,
                   "边界框": list(point.bbox), "候选项": [candidate, *pred.candidates]}
            if not pred.accepted and model_fingerprint:
                # A track has one representative feature shared by its boxes.
                # Standalone video never passes through photo clustering.
                box["model_fingerprint"] = model_fingerprint
        box.update(frame_index=point.frame, timestamp=point.frame / fps)
        boxes.append(box)
        name = box["物种"]
        tracks[point.track].append(dict(frame_index=point.frame, timestamp=box["timestamp"],
                                        species=name, confidence=box["置信度"], bbox=box["边界框"]))
        # An ID can fragment after occlusion. Use the same concurrent count as fast video.
        per_frame[name] += 1
        counts[name] = max(counts[name], per_frame[name])
    for unconfirmed_index, detection in enumerate(unconfirmed):
        observation_id = make_dinov3_observation_id(
            path, len(points) + unconfirmed_index, detection.bbox,
        )
        if detection.category in {"person", "vehicle"}:
            box = detector_category_box(
                detection.category,
                detection.confidence,
                detection.bbox,
                observation_id=observation_id,
                event_id=event,
                complete=False,
            )
            box["tracking_status"] = "unconfirmed"
            box["tracking_confirmed"] = False
            for candidate in box.get("候选项", ()):
                if isinstance(candidate, dict):
                    candidate["tracking_status"] = "unconfirmed"
                    candidate["tracking_confirmed"] = False
        else:
            box = {
                "物种": "Unknown",
                "置信度": None,
                "边界框": list(detection.bbox),
                "候选项": [],
                "name": "Unknown",
                "conf": None,
                "raw_det_conf": float(detection.confidence),
                "accepted": False,
                "box_accepted": False,
                "sequence_accepted": False,
                "best_known_species": "Unknown",
                "predicted_species": "Unknown",
                "source": "unconfirmed_detection",
                "classification_source": "unconfirmed_detection",
                "detector_category": detection.category,
                "gate_mode": "unconfirmed",
                "confidence_kind": "unconfirmed",
                "sequence_pending": True,
                "sequence_status": "pending",
                "tracking_status": "unconfirmed",
                "tracking_confirmed": False,
                "observation_id": observation_id,
                "event_id": event,
            }
        box.update(frame_index=detection.frame, timestamp=detection.frame / fps)
        boxes.append(box)
    if unconfirmed:
        boxes.sort(key=lambda box: box.get("frame_index", -1))
    numeric_confidences = [
        float(box["置信度"])
        for box in boxes
        if isinstance(box.get("置信度"), (int, float))
        and not isinstance(box.get("置信度"), bool)
        and math.isfinite(float(box["置信度"]))
    ]
    return {
        "物种名称": ",".join(counts) or "空",
        "物种数量": ",".join(map(str, counts.values())) or "空",
        "最低置信度": min(numeric_confidences, default=None),
        "检测时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "检测框": boxes, "tracks": dict(tracks),
    }


def _tracking_batch_size(options):
    # Explicit 1 keeps the original per-frame FP16 numerical path.
    requested = min(8, max(0, int(options.batch_size or 0)))
    if requested == 1:
        return 1
    memory = accelerator_memory()
    if memory is None:
        return 1
    # Reserve memory for the encoder and TTA, and do not scale past the
    # tested batch ceiling even on large devices.
    pixels = (math.ceil(options.imgsz / 32) * 32 / 640) ** 2
    per_frame = 256 * 1024**2 * pixels * (1.5 if options.use_augment else 1)
    budget = max(0, memory.free - 1024**3) * 0.6
    limit = max(1, min(8, int(budget / per_frame)))
    if requested:
        return min(requested, limit)
    return 1 << (limit.bit_length() - 1)


def classify_tracked_video(
    detector,
    path,
    options,
    *,
    check_cancelled,
    lazy_retry_views=False,
):
    """Retry an entire clip on accelerator OOM, never mixing partially tracked IDs.

    ``lazy_retry_views`` is an explicit opt-in strategy that encodes fallback
    views only for uncertain tracks when every selected view is already
    cached. Incomplete caches retain the original streaming path. The default
    preserves existing batch composition and accelerator numerics.
    """
    lazy_retry_views = bool(lazy_retry_views)
    if getattr(detector.dinov3_classifier.model, "inference_recipe", None) != TGEF_RECIPE:
        raise ValueError("仅 TGEF 支持联合模型的视频全部识别。")
    batch = _tracking_batch_size(options)
    batch = min(batch, getattr(detector, "_video_batch_limit", batch))
    while True:
        check_cancelled()
        engine = video_engine(detector, options, batch)
        try:
            return _track_clip(
                detector,
                path,
                options,
                check_cancelled,
                batch,
                engine,
                **({"lazy_retry_views": True} if lazy_retry_views else {}),
            )
        except EngineError:
            if engine is None:
                raise
            # Never append PyTorch observations to a partially tracked clip.
            disable_engine(detector)
            logger.warning("TensorRT 视频推理失败，改用 PyTorch 从首帧重试 %s", path, exc_info=True)
            continue
        except RuntimeError as exc:
            if batch <= 1 or not is_accelerator_oom(exc):
                raise
        batch = max(1, batch // 2)
        detector._video_batch_limit = batch
        logger.warning("视频追踪显存不足，使用批处理数 %d 从头重试 %s", batch, path)


def _track_clip(
    detector,
    path,
    options,
    check_cancelled,
    batch,
    engine,
    *,
    lazy_retry_views=False,
):
    check_cancelled()
    stride = max(1, int(options.vid_stride))
    identity = file_identity(os.stat(path))
    review = getattr(getattr(detector, "_dinov3_collector", None), "review_prebuilder", None)
    event = "video:" + hashlib.sha256(os.path.normcase(os.path.abspath(path)).encode("utf-8")).hexdigest()
    results, config, version = detector.video_track_stream(
        str(path), use_fp16=options.use_fp16, conf=options.confidence, iou=options.iou,
        augment=options.use_augment, agnostic_nms=options.use_agnostic_nms,
        vid_stride=stride, imgsz=options.imgsz, batch_size=batch, require_ultralytics_tracker=True,
        video_engine=engine,
    )
    points = []
    tracks = defaultdict(list)
    unconfirmed = []
    frames = []
    cache = {}
    remaining = _crop_budget()
    try:
        for order, result in enumerate(results):
            check_cancelled()
            if not order:
                height, width = result.orig_shape
            frame = order * stride
            frames.append(frame)
            boxes = result.boxes
            if boxes is None or not len(boxes):
                continue
            if review is not None:
                # Share the already decoded image with the bounded review cache.
                review.remember_frame(path, frame, result.orig_img)
            # Ultralytics exposes track IDs as a view of the detection tensor.
            # Move the wrapper once so validation reads both views on the CPU.
            if getattr(boxes.data, "is_cuda", False) and callable(getattr(boxes, "cpu", None)):
                boxes = boxes.cpu()
            rows = boxes.data.cpu().tolist()
            if not isinstance(rows, list) or not rows:
                raise RuntimeError("追踪器返回了无效的检测框。")
            track_ids = boxes.id
            if track_ids is None:
                for row in rows:
                    if not isinstance(row, (list, tuple)) or len(row) != 6:
                        raise RuntimeError("追踪器返回的未确认检测框格式无效。")
                    left, top, right, bottom, conf, cls = row
                    _valid_detection_row(left, top, right, bottom, conf)
                    category = category_from_label(result.names[int(cls)]) or "animal"
                    unconfirmed.append(_UnconfirmedDetection(
                        frame=frame,
                        category=category,
                        bbox=(left, top, right, bottom),
                        confidence=conf,
                    ))
                continue
            ids = _flatten_values(track_ids)
            if len(ids) != len(rows):
                raise RuntimeError("追踪器返回的目标编号数量与检测框不一致。")
            for row_index, row in enumerate(rows):
                if not isinstance(row, (list, tuple)) or len(row) not in {6, 7}:
                    raise RuntimeError("追踪器返回的检测框格式无效。")
                if len(row) == 7:
                    left, top, right, bottom, embedded_id, conf, cls = row
                    raw_id = _valid_track_id(embedded_id)
                    if _valid_track_id(ids[row_index]) != raw_id:
                        raise RuntimeError("追踪器返回的目标编号不一致。")
                else:
                    left, top, right, bottom, conf, cls = row
                    raw_id = _valid_track_id(ids[row_index])
                _valid_detection_row(left, top, right, bottom, conf)
                category = category_from_label(result.names[int(cls)]) or "animal"
                key = f"{event}:{category}:{raw_id}"
                if tracks[key] and tracks[key][-1].frame == frame:
                    raise RuntimeError(f"同帧出现重复轨迹编号 {raw_id}。")
                point = _Point(frame, key, category, (left, top, right, bottom), conf)
                tracks[key].append(point)
                points.append(point)
                if remaining and category == "animal" and getattr(result, "orig_img", None) is not None:
                    crop = _crop_bgr(detector, point, result.orig_img)
                    if crop is not None and crop.nbytes <= remaining:
                        # The crop is a view. Never pin an entire source frame in the cache.
                        cache[point] = crop.copy()
                        remaining -= crop.nbytes
    finally:
        close = getattr(results, "close", None)
        if close is not None:
            close()

    if not frames:
        raise RuntimeError("视频未返回可解码帧。")
    if unconfirmed and not points:
        raise RuntimeError("视频追踪未返回任何已确认的轨迹编号，无法按轨迹分类。")
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if not math.isfinite(fps) or fps <= 0:
        fps = 25.0
    decisions = _classify_tracks(
        detector,
        path,
        event,
        tracks,
        width,
        height,
        check_cancelled,
        cache,
        **({"lazy_retry_views": True} if lazy_retry_views else {}),
    )
    cache.clear()
    check_cancelled()
    data = {
        **_finalize(
            path, points, decisions, event, fps, unconfirmed=unconfirmed,
            model_fingerprint=getattr(detector.dinov3_classifier, "model_fingerprint", None),
        ),
        "video_source": str(path), "video_mode": "all", "classification_scope": "video_track",
        "inference_recipe": TGEF_RECIPE, "tracker_config": config, "ultralytics_version": version,
        "detector_backend": "tensorrt" if engine is not None else "pytorch",
        **encoder_metadata(detector),
        "tensorrt_version": engine.version if engine is not None else None,
        "width": width, "height": height, "total_frames": total, "total_frames_processed": len(frames),
        "sampled_frames": frames, "vid_stride": stride, "tracking_batch_size": batch, "error": None,
        "tracking_unconfirmed_frame_count": len({item.frame for item in unconfirmed}),
        "tracking_unconfirmed_box_count": len(unconfirmed),
        "sequence_completed": True, "sequence_pending": False, "sequence_status": "complete",
    }
    if getattr(decisions, "review_features", None):
        data["fp_features"] = decisions.review_features
    if file_identity(os.stat(path)) != identity:
        raise RuntimeError("视频在追踪或分类期间发生变化，请重新识别。")
    if review is not None:
        review.video(path, data, list(identity[:2]))
    return data
