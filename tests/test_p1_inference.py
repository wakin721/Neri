from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from system.dino.image_processor import ImageProcessor
from system.dinov3.partzoom import PartZoom, PartZoomHead


class _CountingGpuTensor:
    def __init__(self, rows):
        self.rows = rows
        self.cpu_calls = 0
        self.tolist_calls = 0
        self.item_calls = 0
        self._on_cpu = False

    def detach(self):
        return self

    def cpu(self):
        self.cpu_calls += 1
        self._on_cpu = True
        return self

    def tolist(self):
        self.tolist_calls += 1
        assert self._on_cpu
        return [list(row) for row in self.rows]

    def item(self):
        self.item_calls += 1
        assert self._on_cpu, "per-box GPU item() sync"
        return self.rows


class _BatchOnlyBoxes:
    def __init__(self, rows):
        self.data = _CountingGpuTensor(rows)
        self._length = len(rows)

    def __len__(self):
        return self._length

    def __iter__(self):
        raise AssertionError("box iteration would trigger per-box GPU sync")


class _Prediction:
    def __init__(self, index=0, *, accepted=True, species="鹿"):
        self.embedding = np.full(768, index, dtype=np.float32)
        self.accepted = accepted
        self.species = species

    def as_candidate(self, detection_confidence):
        return {
            "name": self.species,
            "conf": float(detection_confidence),
            "raw_cls_conf": float(detection_confidence),
            "raw_det_conf": float(detection_confidence),
        }


def test_dino_crop_collection_materializes_boxes_once_and_preserves_records():
    from system.dinov3.processor import DinoV3CropCollector

    rows = [
        [index, index + 1, index + 20, index + 25, 0.25 + index / 1000, 0.0]
        for index in range(128)
    ]
    result = SimpleNamespace(
        boxes=_BatchOnlyBoxes(rows),
        names={0: "animal"},
    )
    source = np.zeros((256, 256, 3), dtype=np.uint8)
    collector = DinoV3CropCollector()
    detector = ImageProcessor(None)
    detector._dinov3_collector = collector
    detector._dinov3_current_paths = ("batch.jpg",)
    detector.dino_classifier = SimpleNamespace(
        backend="dinov3",
        uses_partzoom=False,
        uses_dual_evidence=False,
        classify_crops=lambda crops, array_color="rgb": [
            _Prediction(index) for index in range(len(crops))
        ],
    )

    candidates, selected = detector._classify_dino_crops(
        [result],
        [source],
        processed_imgs=[source],
    )

    records = collector.get_crops_for_path("batch.jpg")
    assert len(records) == len(rows)
    assert [record.box_index for record in records] == list(range(len(rows)))
    np.testing.assert_allclose(
        [record.bbox for record in records],
        [row[:4] for row in rows],
    )
    np.testing.assert_allclose(
        [record.detection_confidence for record in records],
        [row[4] for row in rows],
    )
    assert all(record.detector_category == "animal" for record in records)
    assert len(candidates[0]) == len(rows)
    assert len(selected[0]) == len(rows)
    assert result.boxes.data.cpu_calls == 1
    assert result.boxes.data.tolist_calls == 1
    assert result.boxes.data.item_calls == 0


def test_legacy_classification_transfers_batch_once_without_changing_probabilities(monkeypatch):
    torch = pytest.importorskip("torch")

    processor = ImageProcessor.__new__(ImageProcessor)
    rows = torch.tensor([[0.0, .25, .75], [.5, .5, 0.0], [.1, .2, .7]])
    expected = [processor._apply_temperature_scaling(row).tolist() for row in rows]
    results = [SimpleNamespace(probs=SimpleNamespace(data=row)) for row in rows]
    transfers = []
    cpu = torch.Tensor.cpu

    def count(tensor, *args, **kwargs):
        transfers.append(tuple(tensor.shape))
        return cpu(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", count)
    assert processor._classification_probabilities(results) == expected
    assert processor._classification_probabilities([]) == []
    assert transfers == [(3, 3)]


def test_legacy_json_export_materializes_boxes_once(tmp_path, monkeypatch):
    import system.detection_db as detection_db

    rows = [
        [index, index + 1, index + 20, index + 25, 0.5 + index / 1000, 0.0]
        for index in range(64)
    ]
    result = SimpleNamespace(
        boxes=_BatchOnlyBoxes(rows),
        names={0: "animal"},
        candidates_data={},
    )
    processor = ImageProcessor.__new__(ImageProcessor)
    processor.translation_dict = {}
    captured = {}
    monkeypatch.setattr(detection_db, "get_db_path", lambda _root: str(tmp_path / "db.sqlite"))
    monkeypatch.setattr(detection_db, "init_db", lambda _path: None)

    def capture_upsert(_db_path, _base_name, _image_name, data):
        captured["data"] = data

    monkeypatch.setattr(detection_db, "upsert_detection", capture_upsert)
    processor.save_detection_info_json(
        [result],
        "image.jpg",
        {"物种名称": "鹿", "物种数量": "64", "最低置信度": "0.500"},
        str(tmp_path),
    )

    data = captured["data"]
    assert len(data["检测框"]) == len(rows)
    np.testing.assert_allclose(
        [box["边界框"] for box in data["检测框"]],
        [row[:4] for row in rows],
    )
    np.testing.assert_allclose(
        [box["置信度"] for box in data["检测框"]],
        [row[4] for row in rows],
    )
    np.testing.assert_allclose(data["all_confidences"], [row[4] for row in rows])
    assert data["all_classes"] == [row[5] for row in rows]
    assert result.boxes.data.cpu_calls == 1
    assert result.boxes.data.tolist_calls == 1
    assert result.boxes.data.item_calls == 0


def _partzoom_fixture(gate_version=2):
    rng = np.random.default_rng(20261222)
    dim, classes, bank_rows, rows = 768, 3, 6, 6

    def unit(values):
        values = np.asarray(values, np.float32)
        return values / np.linalg.norm(values, axis=-1, keepdims=True)

    arrays = {
        "classes": np.asarray([f"C{index}" for index in range(classes)]),
        "bank_x": unit(rng.normal(size=(bank_rows, 5, dim))),
        "bank_v": np.ones((bank_rows, 5), np.float32),
        "bank_y": np.repeat(np.arange(classes), bank_rows // classes),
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
        "gate_version": np.asarray(gate_version, np.int64),
        "require_agreement": np.asarray(1, np.int64),
    }
    partzoom = PartZoom.__new__(PartZoom)
    partzoom.head = PartZoomHead(arrays, [], "cpu")
    x = unit(rng.normal(size=(rows, 5, dim)))
    vis = np.ones((rows, 5), np.float32)
    sharp = np.ones(rows, np.float32)
    base = {
        "fused_scores": rng.normal(size=(rows, classes)).astype(np.float32),
        "known_score": rng.normal(size=rows).astype(np.float32),
        "ridge_scores": rng.normal(size=(rows, classes)).astype(np.float32),
        "within_scores": rng.normal(size=(rows, classes)).astype(np.float32),
    }
    cameras = ["cam"] * rows
    sequences = [f"seq-{index}" for index in range(rows)]
    return partzoom, (x, vis, sharp), base, cameras, sequences


@pytest.mark.parametrize("gate_version", [1, 2])
def test_partzoom_torch_skips_only_unused_outputs(monkeypatch, gate_version):
    torch = pytest.importorskip("torch")
    from system.dinov3.partzoom_torch import PartZoom5ChimeraNet

    partzoom, views, base, cameras, sequences = _partzoom_fixture(gate_version)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(27)
        net = PartZoom5ChimeraNet(3, hidden=16, out_dim=16).eval()
    partzoom.head.nets = [net]
    calls = []
    handle = net.verifier.register_forward_hook(lambda *_: calls.append(1))

    def all_outputs(x, visibility):
        _, embedding, anchor = net.encode(x)
        _, scores, verification = net.score(embedding, visibility)
        assert anchor.ndim == 0 and verification.shape == (len(x),)
        return scores

    try:
        with monkeypatch.context() as patch:
            patch.setattr(net, "infer_logits", all_outputs)
            reference = partzoom.apply(base, views, cameras, sequences)
        assert calls == [1]
        calls.clear()
        actual = partzoom.apply(base, views, cameras, sequences)
        assert calls == []
        for key in ("predictions", "fused_scores", "known_score", "accepted",
                    "sequence_known_score", "sequence_accepted", "threshold"):
            np.testing.assert_array_equal(reference[key], actual[key])
    finally:
        handle.remove()


class _TrackedDecision:
    def __init__(self, accepted):
        self.accepted = accepted
        self.best_known_species = "鹿"

    def __eq__(self, other):
        return (
            isinstance(other, _TrackedDecision)
            and self.accepted == other.accepted
            and self.best_known_species == other.best_known_species
        )


def _tracked_fixture(*, device, batch_sensitive, track_count=2):
    from system.dinov3 import tracked_video

    encode_batches = []
    classification_inputs = []

    def encode(crops, *, array_color):
        assert array_color == "rgb"
        encode_batches.append(list(crops))
        rows = []
        for crop in crops:
            value = float(crop[0, 0, 0])
            if batch_sensitive:
                value += len(crops) * 0.25
            rows.append([value])
        return np.asarray(rows, np.float32)

    def classify(features, *, sequence_ids, frame_order, **kwargs):
        round_index = len(classification_inputs)
        classification_inputs.append(
            (list(sequence_ids), list(frame_order), np.asarray(features).copy())
        )
        return [
            _TrackedDecision(
                accepted=round_index > 0 or sequence_id.endswith(":0")
            )
            for sequence_id in sequence_ids
        ]

    detector = SimpleNamespace(
        _crop_single_box=ImageProcessor._crop_single_box,
        dinov3_classifier=SimpleNamespace(
            encoder=SimpleNamespace(
                device=device,
                batch_size=16,
                encode=encode,
            ),
            classify_features=classify,
        ),
    )
    tracks = {}
    confidences = [0.3, 0.9, 0.85, 0.95, 0.2]
    for track_index in range(track_count):
        key = f"track:{track_index}"
        points = [
            tracked_video._Point(
                frame=position * 2,
                track=key,
                category="animal",
                bbox=(10.0, 8.0, 32.0, 37.0),
                confidence=confidence,
            )
            for position, confidence in enumerate(confidences)
        ]
        tracks[key] = points
    return tracked_video, detector, tracks, encode_batches, classification_inputs


@pytest.mark.parametrize("retry", [False, True])
def test_default_accelerator_defers_only_entire_cached_best_batches(retry):
    video, detector, tracks, batches, inputs = _tracked_fixture(
        device="cuda", batch_sensitive=True, track_count=16,
    )
    # Each frame contributes exactly one batch. Frames 2 and 6 are best-only.
    cache = {point: np.full((12, 12, 3), point.frame, np.uint8)
             for points in tracks.values() for point in points}
    original = detector.dinov3_classifier.classify_features

    def classify(features, **kwargs):
        original(features, **kwargs)
        return [_TrackedDecision(not retry or len(inputs) > 1 or key != "track:0")
                for key in kwargs["sequence_ids"]]

    detector.dinov3_classifier.classify_features = classify
    decisions = video._classify_tracks(
        detector, "unused.mp4", "clip", tracks, 100, 100, lambda: None, cache,
    )
    assert all(d.accepted for d in decisions.values())
    frames = [0, 4, 8] + ([2, 6] if retry else [])
    assert [[int(crop[0, 0, 0]) for crop in batch] for batch in batches] == [
        [frame] * 16 for frame in frames
    ]
    for _, frame_order, features in inputs:
        # The test encoder adds 0.25 times the batch size to each feature.
        np.testing.assert_array_equal(features[:, 0], np.array(frame_order) + 4)


@pytest.mark.parametrize("retry", [False, True])
def test_default_accelerator_keeps_mixed_primary_and_best_batch_members(retry):
    video, detector, _unused, batches, _inputs = _tracked_fixture(
        device="cuda", batch_sensitive=True, track_count=16,
    )
    tracks = {}
    for track_index in range(16):
        key = f"track:{track_index}"
        if track_index == 0:
            points = [
                (0, 0.3), (2, 0.95), (4, 0.4), (6, 0.9), (8, 0.85), (10, 0.35),
            ]
        else:
            points = [(0, 0.3), (2, 0.9), (4, 0.85), (6, 0.95), (8, 0.2)]
        tracks[key] = [
            video._Point(
                frame=frame,
                track=key,
                category="animal",
                bbox=(10.0, 8.0, 32.0, 37.0),
                confidence=confidence,
            )
            for frame, confidence in points
        ]
    cache = {
        point: np.full((12, 12, 3), point.frame, np.uint8)
        for points in tracks.values()
        for point in points
    }
    round_index = 0

    def classify(features, *, sequence_ids, **kwargs):
        nonlocal round_index
        decisions = [
            _TrackedDecision(not retry or round_index > 0 or key != "track:0")
            for key in sequence_ids
        ]
        round_index += 1
        return decisions

    detector.dinov3_classifier.classify_features = classify
    decisions = video._classify_tracks(
        detector, "unused.mp4", "clip", tracks, 100, 100, lambda: None, cache,
    )
    assert all(decision.accepted for decision in decisions.values())
    observed = [
        [[int(crop[0, 0, 0]) for crop in batch], len(batch)]
        for batch in batches
    ]
    eager_batches = [
        [[0] * 16, 16],
        [[4] * 16, 16],
        [[8] * 16, 16],
        [[10], 1],
    ]
    assert observed[:4] == eager_batches
    if retry:
        assert observed[4:] == [[[2] * 16, 16], [[6] * 16, 16]]
    else:
        assert observed == eager_batches


def _run_tracked(
    monkeypatch,
    *,
    device,
    batch_sensitive,
    track_count=2,
    lazy_retry_views=None,
    cache=None,
):
    tracked_video, detector, tracks, batches, inputs = _tracked_fixture(
        device=device,
        batch_sensitive=batch_sensitive,
        track_count=track_count,
    )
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

    monkeypatch.setattr(tracked_video.cv2, "VideoCapture", FakeCapture)
    kwargs = {}
    if lazy_retry_views is not None:
        kwargs["lazy_retry_views"] = lazy_retry_views
    decisions = tracked_video._classify_tracks(
        detector,
        "synthetic.mp4",
        "event",
        tracks,
        80,
        64,
        lambda: None,
        {} if cache is None else cache,
        **kwargs,
    )
    return decisions, batches, inputs, grabs


def test_tracked_video_default_preserves_batches_and_lazy_skips_unused_retry_encoding(
    monkeypatch,
):
    _tracked_video, _detector, tracks, _batches, _inputs = _tracked_fixture(
        device="cuda",
        batch_sensitive=True,
    )
    complete_cache = {
        point: np.full((20, 20, 3), (index * 23 + 11) % 256, np.uint8)
        for points in tracks.values()
        for index, point in enumerate(points)
    }
    default_decisions, default_batches, default_inputs, default_grabs = _run_tracked(
        monkeypatch,
        device="cuda",
        batch_sensitive=True,
        cache=dict(complete_cache),
    )
    explicit_default, explicit_batches, explicit_inputs, explicit_grabs = _run_tracked(
        monkeypatch,
        device="cuda",
        batch_sensitive=True,
        lazy_retry_views=False,
        cache=dict(complete_cache),
    )
    lazy_decisions, lazy_batches, lazy_inputs, lazy_grabs = _run_tracked(
        monkeypatch,
        device="cuda",
        batch_sensitive=True,
        lazy_retry_views=True,
        cache=dict(complete_cache),
    )

    assert [len(batch) for batch in default_batches] == [10]
    assert [len(batch) for batch in explicit_batches] == [10]
    assert [len(batch) for batch in lazy_batches] == [6, 2]
    assert default_grabs == explicit_grabs == lazy_grabs == []
    assert default_decisions == explicit_default
    assert all(decision.accepted for decision in default_decisions.values())
    assert all(decision.accepted for decision in lazy_decisions.values())
    np.testing.assert_array_equal(
        default_inputs[0][2],
        explicit_inputs[0][2],
    )
    assert not np.array_equal(default_inputs[0][2], lazy_inputs[0][2])
    assert len(lazy_inputs) == 2
    assert set(lazy_inputs[1][0]) == {"track:1"}


def test_tracked_video_lazy_falls_back_to_streaming_when_cache_is_incomplete(
    monkeypatch,
):
    _tracked_video, _detector, tracks, _batches, _inputs = _tracked_fixture(
        device="cuda",
        batch_sensitive=True,
    )
    incomplete_cache = {
        point: np.full((20, 20, 3), (index * 23 + 11) % 256, np.uint8)
        for points in tracks.values()
        for index, point in enumerate(points)
    }
    missing_point = next(iter(incomplete_cache))
    incomplete_cache.pop(missing_point)

    default_decisions, default_batches, default_inputs, default_grabs = _run_tracked(
        monkeypatch,
        device="cuda",
        batch_sensitive=True,
        cache=dict(incomplete_cache),
    )
    lazy_decisions, lazy_batches, lazy_inputs, lazy_grabs = _run_tracked(
        monkeypatch,
        device="cuda",
        batch_sensitive=True,
        lazy_retry_views=True,
        cache=dict(incomplete_cache),
    )

    assert [len(batch) for batch in default_batches] == [10]
    assert [len(batch) for batch in lazy_batches] == [10]
    assert len(default_grabs) == len(lazy_grabs) > 0
    assert default_decisions == lazy_decisions
    assert len(default_inputs) == len(lazy_inputs) == 2
    for default_call, lazy_call in zip(default_inputs, lazy_inputs):
        assert default_call[0] == lazy_call[0]
        assert default_call[1] == lazy_call[1]
        np.testing.assert_array_equal(default_call[2], lazy_call[2])


def test_tracked_video_lazy_incomplete_multi_track_cache_uses_bounded_streaming_batches(
    monkeypatch,
):
    default_decisions, default_batches, default_inputs, default_grabs = _run_tracked(
        monkeypatch,
        device="cuda",
        batch_sensitive=True,
        track_count=8,
    )
    lazy_decisions, lazy_batches, lazy_inputs, lazy_grabs = _run_tracked(
        monkeypatch,
        device="cuda",
        batch_sensitive=True,
        track_count=8,
        lazy_retry_views=True,
    )

    assert [len(batch) for batch in default_batches] == [16, 16, 8]
    assert [len(batch) for batch in lazy_batches] == [16, 16, 8]
    assert max(len(batch) for batch in lazy_batches) <= 16
    assert default_grabs == lazy_grabs
    assert default_decisions == lazy_decisions
    for default_call, lazy_call in zip(default_inputs, lazy_inputs):
        assert default_call[0] == lazy_call[0]
        assert default_call[1] == lazy_call[1]
        np.testing.assert_array_equal(default_call[2], lazy_call[2])


def test_tracked_video_lazy_matches_default_when_batch_composition_is_identical(
    monkeypatch,
):
    tracked_video, _detector, tracks, _batches, _inputs = _tracked_fixture(
        device="cpu",
        batch_sensitive=True,
    )
    cache = {}
    for points in tracks.values():
        for index, point in enumerate(points):
            value = (index * 23 + 11) % 256
            cache[point] = np.full((20, 20, 3), value, np.uint8)

    default_decisions, default_batches, default_inputs, default_grabs = _run_tracked(
        monkeypatch,
        device="cpu",
        batch_sensitive=True,
        cache=dict(cache),
    )
    lazy_decisions, lazy_batches, lazy_inputs, lazy_grabs = _run_tracked(
        monkeypatch,
        device="cpu",
        batch_sensitive=True,
        lazy_retry_views=True,
        cache=dict(cache),
    )

    assert [len(batch) for batch in default_batches] == [6, 2]
    assert [len(batch) for batch in lazy_batches] == [6, 2]
    assert default_grabs == lazy_grabs == []
    assert default_decisions == lazy_decisions
    assert len(default_inputs) == len(lazy_inputs) == 2
    for default_call, lazy_call in zip(default_inputs, lazy_inputs):
        assert default_call[0] == lazy_call[0]
        assert default_call[1] == lazy_call[1]
        np.testing.assert_array_equal(default_call[2], lazy_call[2])
