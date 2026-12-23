import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from system.backend import job_manager, rejection_search, services
from system.backend.models import CreateJobRequest, ProcessingOptions
from system.data_processor import select_track_detections
from system.dino.image_processor import ImageProcessor
from system.dinov3.classifier import DinoV3Prediction
from system.dinov3.tracked_video import classify_tracked_video


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (80, 64))
    assert writer.isOpened()
    try:
        for i in range(10):
            writer.write(np.full((64, 80, 3), [10, 50, i * 20], np.uint8))
    finally:
        writer.release()
    return path


class TrackBoxes:
    def __init__(self, values):
        self.values = values
        self.id = [v[4] for v in values] if values and len(values[0]) == 7 else None
        self.data = self

    def __len__(self):
        return len(self.values)

    def cpu(self):
        return np.asarray(self.values, dtype=np.float32)


def stream(rows, *, closed=None):
    try:
        for values in rows:
            yield SimpleNamespace(orig_shape=(64, 80), boxes=TrackBoxes(values),
                                  names={0: "animal", 1: "person", 2: "vehicle"})
    finally:
        if closed is not None:
            closed.append(True)


def detector_for(rows, *, classify=None, closed=None):
    def encode(crops, *, array_color):
        assert array_color == "rgb" and 0 < len(crops) <= 16
        return np.array([[crop[0, 0, 0]] for crop in crops], dtype=np.float32)

    def open_stream(path, **kwargs):
        assert kwargs["require_ultralytics_tracker"] and kwargs["vid_stride"] == 2
        return stream(rows, closed=closed), "ultralytics-tracker.yaml", "8.4.244"

    return SimpleNamespace(
        video_track_stream=open_stream, model=object(), _crop_single_box=ImageProcessor._crop_single_box,
        dinov3_classifier=SimpleNamespace(
            model_fingerprint="a" * 64 + ":" + "b" * 64,
            model=SimpleNamespace(inference_recipe="tgef"), encoder=SimpleNamespace(encode=encode),
            classify_features=classify or (lambda *_a, **_kw: pytest.fail("Unexpected animal classification")),
        ),
    )


def prediction(name, accepted=True):
    return DinoV3Prediction(
        species=name, best_known_species=name, accepted=accepted, known_score=0.6 if accepted else -0.4,
        threshold=0.0, embedding=np.zeros(768), candidates=(), ridge_score=0.8, within_score=0,
        sequence_accepted=accepted, gate_mode="sequence", inference_recipe="tgef",
    )


def point(tid, category=0, conf=0.9):
    return [10, 8, 32, 37, tid, conf, category]


def unconfirmed_point(conf=0.8, category=0):
    return [10, 8, 32, 37, conf, category]


def run(clip, rows, fn=None):
    return classify_tracked_video(
        detector_for(rows, classify=fn), clip, ProcessingOptions(video_mode="all", vid_stride=2),
        check_cancelled=lambda: None,
    )


def test_gpu_tracking_rows_and_ids_use_a_single_host_copy(clip, monkeypatch):
    host_boxes = TrackBoxes
    copies = []

    class DeviceArray:
        is_cuda = True

        def __init__(self, values):
            self.values = values

        def cpu(self):
            copies.append(len(self.values))
            return np.asarray(self.values, dtype=np.float32)

    class DeviceBoxes:
        def __init__(self, values):
            self.data = DeviceArray(values)
            self.id = DeviceArray([row[4] for row in values])

        def __len__(self):
            return len(self.data.values)

        def cpu(self):
            return host_boxes(self.data.cpu().tolist())

    monkeypatch.setitem(stream.__globals__, "TrackBoxes", DeviceBoxes)
    result = run(clip, [[point(9, category=1), point(3, category=2)]])
    assert len(result["检测框"]) == 2
    assert copies == [2]


def test_tracker_identity_controls_classification_and_export_even_if_box_order_changes(clip):
    calls = []

    def classify(features, *, sequence_ids, frame_order, **kwargs):
        calls.append((sequence_ids, frame_order))
        assert len(set(sequence_ids)) == 2
        assert frame_order == [0, 4, 8, 0, 2]
        assert features[:3, 0] == pytest.approx([0, 80, 160], abs=4)
        return [prediction("鹿" if tid == sequence_ids[0] else "兔") for tid in sequence_ids]

    rows = [[point(7), point(8)], [point(8), point(7)], [point(7)], [point(7)], [point(7)]]
    data = run(clip, rows, classify)
    assert len(calls) == 1 and len(data["tracks"]) == 2
    assert data["sampled_frames"] == [0, 2, 4, 6, 8]
    assert data["total_frames_processed"] == 5 and data["total_frames"] == 10
    assert data["sequence_completed"] and data["video_mode"] == "all"
    boxes = data["检测框"]
    assert [b["物种"] for b in boxes[:4]] == ["鹿", "兔", "兔", "鹿"]
    assert len({b["observation_id"] for b in boxes}) == 7
    assert boxes[-1]["timestamp"] == pytest.approx(.8)
    assert boxes[0]["候选项"][0]["track_id"] == boxes[-1]["track_id"]
    assert select_track_detections(data, {"global": .99})[0] == {"鹿": 1, "兔": 1}
    assert select_track_detections(data, {}, min_frame_ratio=.5)[0] == {"鹿": 1}


def test_fragmented_tracks_do_not_double_count_and_clip_ids_are_isolated(clip):
    rows = [[point(1)], [point(2)], [point(2), point(3)]]
    classify = lambda features, **kw: [prediction("兔") for _ in features]
    data = run(clip, rows, classify)
    other = clip.with_name("next.avi")
    other.write_bytes(clip.read_bytes())
    second = run(other, rows, classify)
    assert set(data["tracks"]).isdisjoint(second["tracks"])
    assert len(data["tracks"]) == 3 and data["物种数量"] == "2"
    assert select_track_detections(data, {})[0] == {"兔": 2}


@pytest.mark.parametrize("alternative,accepted,expected", [
    ("鹿", True, "鹿"), ("兔", True, "Unknown"), ("鹿", False, "Unknown"),
])
def test_second_view_cannot_switch_species_or_bypass_rejection(clip, alternative, accepted, expected):
    calls = []

    def classify(features, **kwargs):
        calls.append(kwargs["frame_order"])
        return [prediction("鹿", False) if len(calls) == 1 else prediction(alternative, accepted)
                for _ in features]

    data = run(clip, [[point(1, conf=c)] for c in [.3, .9, .85, .95, .2]], classify)
    assert calls == [[0, 4, 8], [2, 4, 6]]
    assert {box["物种"] for box in data["检测框"]} == {expected}
    assert select_track_detections(data, {})[0] == {expected: 1}
    assert bool(data.get("fp_features")) == (expected == "Unknown")


def test_unencoded_frame_uses_only_its_own_tracks_review_feature(clip):
    calls = []

    def classify(features, **kwargs):
        calls.extend(kwargs["frame_order"])
        return [prediction("鹿", False) for _ in features]

    rows = [[point(1, conf=c)] for c in [.95, .3, .9, .2, .85]]
    data = run(clip, rows, classify)
    assert calls == [0, 4, 8]
    assert len(data["fp_features"]) == 1
    seed = data["检测框"][1]
    assert all(box["model_fingerprint"] == "a" * 64 + ":" + "b" * 64 for box in data["检测框"])
    assert seed["frame_index"] == 2
    assert rejection_search._decode_box_vector(1, dict(seed, track_id="different"), data) is None
    job_manager._save_detection_data_batch([(clip, data)], clip.parent)
    result = rejection_search.search_similar_rejections(SimpleNamespace(
        input_path=str(clip), positive_observation_ids=[seed["observation_id"]], min_similarity=-1,
    ))
    assert result["indexed_count"] == 5
    assert result["feature_space_version"] == 1
    assert result["missing_feature_count"] == 0
    assert result["items"][0]["frame_index"] == 2
    assert calls == [0, 4, 8]


def test_tracked_and_photo_rejections_share_only_the_same_encoder(clip):
    from system.dinov3.observation_support import encode_review_feature, make_dinov3_observation_id

    detector = detector_for(
        [[point(1)] for _ in range(4)],
        classify=lambda features, **kw: [prediction("鹿", False) for _ in features],
    )
    detector.dinov3_classifier.encoder.encode = (
        lambda crops, **kw: np.tile(np.arange(768, dtype=np.float32), (len(crops), 1))
    )
    video = classify_tracked_video(detector, clip, ProcessingOptions(video_mode="all", vid_stride=2),
                                   check_cancelled=lambda: None)
    photo = clip.parent / "photo.jpg"
    photo.write_bytes(b"placeholder")
    bbox = [0, 0, 24, 32]
    oid = make_dinov3_observation_id(photo, 0, bbox)
    photo_data = {
        "检测框": [{
            "物种": "Unknown", "边界框": bbox, "observation_id": oid, "accepted": False,
            "rejection_cluster": {"model_fingerprint": "a" * 64 + ":" + "c" * 64,
                                  "status": "clustered", "candidate_number": 1},
        }],
        "fp_features": {"0": encode_review_feature(np.ones(768, dtype=np.float32), bbox)},
    }
    job_manager._save_detection_data_batch([(clip, video), (photo, photo_data)], clip.parent)
    manifest = clip.parent / "encoder.neri.json"
    manifest.write_text(json.dumps({"backend": "dinov3", "encoder_sha256": "a" * 64}))
    request = SimpleNamespace(input_path=str(clip.parent), classification_model_path=str(manifest),
                              positive_observation_ids=[oid], min_similarity=-1, include_noise=False)
    result = rejection_search.search_similar_rejections(request)
    assert result["indexed_count"] == 5 and result["incompatible_feature_count"] == 0
    assert {v["observation_id"] for v in result["items"]} == {oid, *(b["observation_id"] for b in video["检测框"])}
    manifest.write_text(json.dumps({"backend": "dinov3", "encoder_sha256": "d" * 64}))
    with pytest.raises(ValueError, match="编码器"):
        rejection_search.search_similar_rejections(request)


def test_empty_frames_and_generic_categories_never_use_tgef(clip):
    empty = run(clip, [[], []])
    assert empty["物种名称"] == "空" and empty["tracks"] == {} and empty["检测框"] == []
    result = run(clip, [[point(5, 1), point(6, 2)]])
    assert result["物种名称"] == "人员,车辆"
    assert all(b["classification_source"] == "detector_category" for b in result["检测框"])


def test_unconfirmed_detection_frames_preserve_boxes_without_creating_tracks(clip):
    calls = []

    def classify(features, *, sequence_ids, frame_order, **kwargs):
        calls.append((list(sequence_ids), list(frame_order)))
        return [prediction("鹿") for _ in sequence_ids]

    rows = [
        [point(1)],
        [unconfirmed_point(.8, 0), unconfirmed_point(.7, 2)],
        [point(1)],
    ]
    data = run(clip, rows, classify)

    assert len(calls) == 1
    assert calls[0][1] == [0, 4]
    assert len(set(calls[0][0])) == 1
    assert len(data["tracks"]) == 1
    assert data["物种名称"] == "鹿" and data["物种数量"] == "1"
    assert data["tracking_unconfirmed_frame_count"] == 1
    assert data["tracking_unconfirmed_box_count"] == 2
    assert len(data["检测框"]) == 4
    unconfirmed = [box for box in data["检测框"] if box.get("frame_index") == 2]
    assert len(unconfirmed) == 2
    by_species = {box["物种"]: box for box in unconfirmed}
    animal = by_species["Unknown"]
    vehicle = by_species["车辆"]
    for box in (animal, vehicle):
        assert "track_id" not in box
        assert box["sequence_pending"] is True
        assert box["sequence_status"] == "pending"
        assert box["tracking_status"] == "unconfirmed"
        assert box["tracking_confirmed"] is False
    assert animal["置信度"] is None and animal["raw_det_conf"] == pytest.approx(.8)
    assert vehicle["置信度"] == pytest.approx(.7)
    assert select_track_detections(data, {})[0] == {"鹿": 1}
    normalized = job_manager._normalize_detection_boxes(data, file_path=clip)
    pending = [box for box in normalized if box.get("sequence_status") == "pending"]
    assert len(normalized) == 4 and len(pending) == 2
    assert all("track_id" not in box and box["sequence_pending"] is True for box in pending)


def test_all_unconfirmed_detection_frames_fail(clip):
    def classify(*_args, **_kwargs):
        pytest.fail("Unconfirmed detections must not be classified as tracks")

    rows = [[unconfirmed_point(.8)], [unconfirmed_point(.7)]]
    with pytest.raises(RuntimeError, match="未返回任何已确认的轨迹编号"):
        run(clip, rows, classify)


@pytest.mark.parametrize("raw_id", [float("nan"), float("inf"), 1.5, 0, -1])
def test_invalid_track_ids_fail(clip, raw_id):
    with pytest.raises(RuntimeError, match="无效的目标编号"):
        run(clip, [[point(raw_id)]])


@pytest.mark.parametrize("version,trackers", [
    ("8.4.50", {"ultralytics-tracker": object()}),
    ("8.4.244", {"botsort": object()}),
])
def test_tracked_video_requires_pinned_ultralytics_tracker_runtime(
    monkeypatch, version, trackers,
):
    import sys
    from system.dino import image_processor as image_processor_module

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(__version__=version))
    monkeypatch.setitem(sys.modules, "ultralytics.cfg", SimpleNamespace(
        DEFAULT_CFG_DICT={"half": False},
    ))
    monkeypatch.setitem(sys.modules, "ultralytics.trackers.track", SimpleNamespace(
        TRACKER_MAP=trackers,
    ))
    processor = image_processor_module.ImageProcessor.__new__(
        image_processor_module.ImageProcessor,
    )
    processor._determine_device = lambda _fp16: ("cpu", False)
    processor.model = SimpleNamespace(track=lambda **_kwargs: pytest.fail("Unexpected tracker call"))
    with pytest.raises(RuntimeError, match="8.4.244"):
        processor.video_track_stream(
            "clip.mp4",
            use_fp16=False,
            iou=.3,
            conf=.25,
            augment=False,
            agnostic_nms=True,
            vid_stride=3,
            imgsz=640,
            require_ultralytics_tracker=True,
        )


def test_tracked_video_reports_model_without_tracking_support(monkeypatch, tmp_path):
    import sys
    from system.dino import image_processor as image_processor_module
    from system.model_sync import layout

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(__version__="8.4.244"))
    monkeypatch.setitem(sys.modules, "ultralytics.cfg", SimpleNamespace(
        DEFAULT_CFG_DICT={"half": False},
    ))
    monkeypatch.setitem(sys.modules, "ultralytics.trackers.track", SimpleNamespace(
        TRACKER_MAP={"ultralytics-tracker": object()},
    ))
    monkeypatch.setattr(layout, "resolve_tracker_config", lambda **_kwargs: "tracker.yaml")
    monkeypatch.setattr(image_processor_module, "_runtime_logs_dir", lambda *_: str(tmp_path))
    processor = image_processor_module.ImageProcessor.__new__(
        image_processor_module.ImageProcessor,
    )
    processor._determine_device = lambda _fp16: ("cpu", False)
    processor.model = SimpleNamespace()
    with pytest.raises(RuntimeError, match="不支持视频追踪"):
        processor.video_track_stream(
            "clip.mp4",
            use_fp16=False,
            iou=.3,
            conf=.25,
            augment=False,
            agnostic_nms=True,
            vid_stride=3,
            imgsz=640,
            require_ultralytics_tracker=False,
        )


def test_cancel_or_duplicate_id_does_not_write_partial_detection(clip, monkeypatch):
    legacy = job_manager
    monkeypatch.setattr(legacy, "_save_detection_data_for_path", lambda *a: pytest.fail("partial write"))
    request = CreateJobRequest(input_dir=str(clip.parent), options=ProcessingOptions(video_mode="all", vid_stride=2))
    for rows, cancel, message in [([[point(1), point(1)]], False, "重复"), ([[], []], True, "取消")]:
        closed = []
        checks = iter([False, cancel])
        item = legacy._detect_video_track(
            detector_for(rows, closed=closed), clip, legacy._build_fast_metadata_item(clip),
            request, clip.parent, cancelled=lambda: next(checks, cancel),
        )
        assert message in item.error
        if not cancel:
            assert closed == [True]


def _with_tracked_pixels(detector, clip):
    open_stream = detector.video_track_stream

    def tracking(path, **kwargs):
        results, config, version = open_stream(path, **kwargs)
        cap = cv2.VideoCapture(str(clip))
        try:
            items = list(results)
            for result in items:
                ok, result.orig_img = cap.read()
                assert ok
                cap.grab()
        finally:
            cap.release()
        return iter(items), config, version

    detector.video_track_stream = tracking
    return detector


@pytest.mark.parametrize("budget", [0, 2048, 1024 * 1024])
def test_cached_and_fallback_views_match_and_only_uncertain_tracks_need_a_retry(clip, monkeypatch, budget):
    from system.dinov3 import tracked_video

    rows = [[point(1, conf=c), point(2, conf=c)] for c in [.3, .9, .85, .95, .2]]
    calls = []

    def classify(features, *, frame_order, sequence_ids, **kwargs):
        calls.append((frame_order, features[:, 0].tolist()))
        return [prediction("鹿", accepted=not key.endswith(":2") or len(calls) == 2)
                for key in sequence_ids]

    detector = _with_tracked_pixels(detector_for(rows, classify=classify), clip)
    monkeypatch.setattr(tracked_video, "_crop_budget", lambda: budget)
    real_cap = cv2.VideoCapture
    grabs = []

    class Capture:
        def __init__(self, *args):
            self.cap = real_cap(*args)

        def __getattr__(self, name):
            return getattr(self.cap, name)

        def grab(self):
            grabs.append(True)
            return self.cap.grab()

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    counts = []
    encode = detector.dinov3_classifier.encoder.encode

    def counted(crops, **kwargs):
        counts.append(len(crops))
        return encode(crops, **kwargs)

    detector.dinov3_classifier.encoder.encode = counted
    data = classify_tracked_video(detector, clip, ProcessingOptions(video_mode="all", vid_stride=2),
                                  check_cancelled=lambda: None)
    assert data["物种数量"] == "2"
    assert calls[0][0] == [0, 4, 8] * 2 and calls[1][0] == [2, 4, 6]
    assert calls[0][1] == pytest.approx([0, 80, 160] * 2, abs=4)
    assert calls[1][1] == pytest.approx([40, 80, 120], abs=4)
    # Five grabs belong to the simulated tracking stream. Only fallback may reread.
    assert len(grabs) == (5 if budget >= 1024 * 1024 else 14)
    assert sum(counts) == (8 if budget >= 1024 * 1024 else 10)


@pytest.mark.parametrize("free_gib,requested,side,expected", [
    (None, 0, 640, 1), (None, 8, 640, 1), (1, 0, 640, 1),
    (4, 0, 640, 4), (12, 0, 640, 8), (12, 0, 1920, 1),
    (12, 1, 640, 1), (12, 3, 640, 3), (12, 32, 640, 8),
])
def test_auto_video_batch_uses_available_memory_and_respects_single_frame(
        monkeypatch, free_gib, requested, side, expected):
    from system.dinov3 import tracked_video

    memory = SimpleNamespace(free=free_gib * 1024**3) if free_gib is not None else None
    monkeypatch.setattr(tracked_video, "accelerator_memory", lambda: memory)
    options = ProcessingOptions(video_mode="all", batch_size=requested, imgsz=side, use_augment=True)
    assert tracked_video._tracking_batch_size(options) == expected


def test_video_oom_restarts_from_frame_zero_and_remembers_limit(clip, monkeypatch):
    from system.dinov3 import tracked_video

    monkeypatch.setattr(tracked_video, "_tracking_batch_size", lambda _: 8)
    detector = detector_for([])
    attempts = []

    def failing_stream(path, **kwargs):
        attempts.append(kwargs["batch_size"])
        if kwargs["batch_size"] > 2:
            yield from stream([[point(77, 1)]])
            raise RuntimeError("CUDA out of memory")
        yield from stream([[point(5, 2)], []])

    detector.video_track_stream = lambda path, **kwargs: (failing_stream(path, **kwargs), "cfg", "8.4.244")
    for _ in range(2):
        result = classify_tracked_video(detector, clip, ProcessingOptions(video_mode="all", vid_stride=2),
                                        check_cancelled=lambda: None)
        assert result["tracking_batch_size"] == 2
        assert result["sampled_frames"] == [0, 2]
        assert [b["物种"] for b in result["检测框"]] == ["车辆"]
    assert attempts == [8, 4, 2, 2]


def test_tensorrt_failure_discards_partial_ids_and_disables_engine_for_job(clip, monkeypatch):
    from system.dinov3 import tracked_video, tensorrt_video

    detector = detector_for([])
    detector.model_path = "larch.pt"
    engine = SimpleNamespace(version="10.16.1.11")
    detector._neri_video_engine = engine
    attempts = []
    monkeypatch.setattr(tracked_video, "_tracking_batch_size", lambda _: 8)

    def frames(**kwargs):
        active = kwargs["video_engine"]
        attempts.append(active)
        if active is not None:
            yield from stream([[point(91, 1)]])
            raise tensorrt_video.EngineError("invalid input shape")
        yield from stream([[point(2, 2)], []])

    detector.video_track_stream = lambda path, **kwargs: (frames(**kwargs), "cfg", "8.4.244")
    options = ProcessingOptions(video_mode="all", vid_stride=2, imgsz=640, use_fp16=True)
    for _ in range(2):
        data = classify_tracked_video(detector, clip, options, check_cancelled=lambda: None)
        assert data["detector_backend"] == "pytorch" and data["tensorrt_version"] is None
        assert data["sampled_frames"] == [0, 2] and data["物种名称"] == "车辆"
        assert len(data["tracks"]) == 1
    assert attempts == [engine, None, None]


@pytest.mark.parametrize("size,half,batch,weights,expected", [
    (640, True, 8, "larch.pt", True),
    (640, True, 1, "larch.pt", False),
    (640, False, 8, "larch.pt", False),
    (1280, True, 8, "larch.pt", False),
    (640, True, 8, "larch.tflite", False),
])
def test_only_eligible_fp16_video_jobs_use_the_cached_engine(size, half, batch, weights, expected):
    from system.dinov3.tensorrt_video import video_engine
    detector = SimpleNamespace(model_path=weights, _neri_video_engine=object())
    options = ProcessingOptions(video_mode="all", imgsz=size, use_fp16=half)
    assert (video_engine(detector, options, batch) is not None) == expected


def test_missing_disabled_or_invalid_engine_never_replaces_pytorch(monkeypatch, tmp_path):
    from system.dinov3 import tensorrt_video
    monkeypatch.setattr(tensorrt_video, "_BUNDLE", tmp_path)
    options = ProcessingOptions(video_mode="all", imgsz=640, use_fp16=True)
    profile = tmp_path / "engine-info.json"
    for contents in (None, '{"enabled":false}', '{', '{"enabled":true}'):
        if contents:
            profile.write_text(contents, encoding="utf8")
        detector = SimpleNamespace(model_path="larch.pt")
        assert tensorrt_video.video_engine(detector, options, 8) is None


def test_tensor_engine_verifies_detector_and_engine_before_loading(tmp_path, monkeypatch):
    import sys
    from system.dinov3 import tensorrt_video as trt

    monkeypatch.setattr(trt, "_BUNDLE", tmp_path)
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(__version__="8.4.244"))
    cuda = SimpleNamespace(is_available=lambda: True, get_device_name=lambda: "test",
                           get_device_capability=lambda: (12, 0))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="13.2")))
    weights = tmp_path / "larch.pt"
    engine = tmp_path / "larch-fp16.engine"
    weights.write_bytes(b"weights")
    engine.write_bytes(b"engine")
    detector = SimpleNamespace(model_path=str(weights), model=object())
    profile = dict(ultralytics="8.4.244", engine=engine.name, imgsz=640, max_batch=8,
                   cc=[12, 0], gpu="test", cuda="13.2", trt="10.16.1.11",
                   weights=trt._sha256(weights), sha256=trt._sha256(engine))
    monkeypatch.setattr(trt, "_runtime_version", lambda: "10.16.1.11")
    monkeypatch.setattr(trt, "_Engine", lambda path, model, version: (path, model, version))
    assert trt._load(detector, profile) == (engine, detector.model, profile["trt"])
    assert trt._load(detector, dict(profile, gpu="different")) is None
    assert trt._load(detector, dict(profile, weights="different")) is None
    engine.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        trt._load(detector, profile)
