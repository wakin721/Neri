"""Regression tests for verified hotspots and P0 bug fixes."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sqlite3
import struct
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest
import torch

from system.backend import dinov3_learning as learning
from system.backend import duplicate_recommender
from system.backend import false_positive_review
from system.backend import media_time
from system.confidence import candidate_matches_selected_species, normalize_selected_species
from system.dinov3 import encoder as dinov3_encoder
from system.dinov3.encoder import FEATURE_DIM, DinoV3Encoder, sha256
from system.dinov3.litert_encoder import LiteRtDinoV3Encoder
from system.dinov3 import tracked_video
from system.host_memory import PhotoMemoryGuard
from system.image_processor_legacy import ImageProcessor
from system import version
from tests.test_dinov3_box_explanation_and_feedback import _box, _write_detection_db, _write_image
from tests.test_dinov3_litert_runtime import FakeEncoderInterpreter
from tests.test_dinov3_deployment import deployed
from tests.test_dinov3_learning import ready, stage


def _mp4_box(box_type: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(payload), box_type) + payload


def _mp4_mvhd_v0(dt: datetime) -> bytes:
    epoch = datetime(1904, 1, 1, tzinfo=timezone.utc)
    seconds = int((dt.astimezone(timezone.utc) - epoch).total_seconds())
    return _mp4_box(b"mvhd", struct.pack(">IIII", 0, seconds, seconds, 1000) + b"\x00" * 84)


def test_learning_status_uses_frozen_summary_cache_without_reloading(tmp_path, monkeypatch):
    manifest = tmp_path / "frozen.neri.json"
    checkpoint = tmp_path / "head.npz"
    weights = tmp_path / "encoder.pth"
    code = tmp_path / "src"
    (code / "dinov3" / "hub").mkdir(parents=True)
    (code / "dinov3" / "hub" / "backbones.py").write_text("", encoding="utf-8")
    checkpoint.write_bytes(b"ckpt")
    weights.write_bytes(b"weights")
    payload = {
        "schema_version": 1,
        "backend": "dinov3",
        "architecture": "dinov3_vitb16",
        "head_type": "tgef",
        "inference_recipe": "tgef",
        "feature_dim": 768,
        "preprocessing": "letterbox224_imagenet",
        "event_aggregation": "complete_sequence",
        "requires_detector": True,
        "supports_video_fast": True,
        "supports_video_all": True,
        "encoder_backend": "pytorch",
        "encoder_weights": weights.name,
        "encoder_code": code.name,
        "encoder_sha256": sha256(weights),
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": sha256(checkpoint),
    }
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    learning._frozen_summary.cache_clear()
    load_calls = 0

    class FakeModel:
        classes = np.asarray(["赤狐", "中亚兔"])
        threshold = 0.25
        inference_recipe = "tgef"
        screened = object()

    def fake_load(_manifest, _payload):
        nonlocal load_calls
        load_calls += 1
        return FakeModel()

    import system.dinov3.runtime as runtime_mod

    monkeypatch.setattr(runtime_mod, "load_manifest_checkpoint", fake_load)
    first = learning.learning_status(manifest, include_species=True)
    second = learning.learning_status(manifest, include_species=True)
    assert load_calls == 1
    assert first["class_count"] == 2
    assert second["current_species"] == ["赤狐", "中亚兔"]
    assert second["rejection"]["screened"] is True


def test_load_crop_reads_once_and_handles_none_frame_index(tmp_path, monkeypatch):
    photo = tmp_path / "photo.jpg"
    _write_image(photo, 120)
    stat = photo.stat()
    read_calls = 0
    real_read_bytes = Path.read_bytes

    def counting_read_bytes(self):
        nonlocal read_calls
        if self == photo:
            read_calls += 1
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", counting_read_bytes)
    crop, sample_id, digest = learning._load_crop({
        "file_path": str(photo),
        "bbox": [10, 10, 120, 90],
        "frame_index": None,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    })
    assert read_calls == 1
    assert crop.size > 0 and sample_id and digest

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"placeholder")
    vstat = video.stat()
    frame_calls = []

    def fake_read_frame(path, frame_index):
        frame_calls.append((Path(path), frame_index))
        return np.full((64, 64, 3), 160, dtype=np.uint8)

    import system.backend.video_learning as video_learning

    monkeypatch.setattr(video_learning, "read_frame", fake_read_frame)
    vcrop, vsid, vdigest = learning._load_crop({
        "file_path": str(video),
        "bbox": [4, 4, 40, 40],
        "frame_index": 3,
        "size": vstat.st_size,
        "mtime_ns": vstat.st_mtime_ns,
    })
    assert frame_calls == [(video, 3)]
    assert vcrop.size > 0 and vsid and vdigest


def test_stage_feedback_preserves_video_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    manifest = tmp_path / "candidate.neri.json"
    manifest.write_text(json.dumps({
        "backend": "dinov3",
        "local_learning_mode": "candidate_memory_v1",
        "encoder_sha256": "a" * 64,
        "checkpoint_sha256": "b" * 64,
    }), encoding="utf-8")
    clip = tmp_path / "cam1" / "clip.mp4"
    clip.parent.mkdir()
    clip.write_bytes(b"video-bytes")
    box = {
        "物种": "赤狐",
        "边界框": [10, 10, 60, 60],
        "observation_id": "dinov3:obs1",
        "frame_index": 12,
        "timestamp": 0.48,
        "track_id": "vid:animal:7",
    }
    monkeypatch.setattr(learning, "prepare_shared_learning", lambda *a, **kw: None)
    learning.stage_feedback(manifest, clip.parent, clip, box, "update", "op-video")
    with closing(learning._connect()) as conn:
        row = conn.execute("SELECT data FROM samples").fetchone()
    assert row is not None
    stored = json.loads(row["data"])
    assert stored["frame_index"] == 12
    assert stored["timestamp"] == pytest.approx(0.48)
    assert stored["track_id"] == "vid:animal:7"
    assert stored["video_mode"] == "all"
    assert stored["sequence"].startswith("video:")


def test_update_model_loads_each_new_crop_once(ready, tmp_path, monkeypatch):
    manifest, _model, _cal, _encoder = ready
    photo = tmp_path / "once.jpg"
    _write_image(photo, 130)
    stage(manifest, photo, "C", "once")
    calls = 0
    real_load_crop = learning._load_crop

    def counting_load_crop(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_load_crop(*args, **kwargs)

    monkeypatch.setattr(learning, "_load_crop", counting_load_crop)
    result = learning.update_model(manifest)
    assert result["updated_count"] == 1
    assert calls == 1


def test_sha256_caches_unchanged_file_and_invalidates_on_change(tmp_path, monkeypatch):
    target = tmp_path / "weights.bin"
    target.write_bytes(b"first-content")
    sha256.cache_clear()
    digest_calls = 0
    real_file_digest = dinov3_encoder.hashlib.file_digest

    def counting_digest(stream, algo):
        nonlocal digest_calls
        digest_calls += 1
        return real_file_digest(stream, algo)

    monkeypatch.setattr(dinov3_encoder.hashlib, "file_digest", counting_digest)
    d1 = sha256(target)
    d2 = sha256(target)
    assert d1 == d2
    assert digest_calls == 1

    target.write_bytes(b"second-content-longer")
    d3 = sha256(target)
    assert d3 != d1
    assert digest_calls == 2


def test_dinov3_encoder_single_transfer_rejects_nan_and_zero(tmp_path):
    class BadBackbone(torch.nn.Module):
        def __init__(self, fill_value: float):
            super().__init__()
            self.fill_value = fill_value

        def forward_features(self, batch):
            return {
                "x_norm_clstoken": torch.full(
                    (len(batch), FEATURE_DIM), self.fill_value, dtype=torch.float32
                )
            }

    weights = tmp_path / "enc.pth"
    torch.save(BadBackbone(1.0).state_dict(), weights)
    nan_enc = DinoV3Encoder(
        weights, tmp_path, sha256(weights), device="cpu",
        model_factory=lambda _: BadBackbone(float("nan")),
    )
    with pytest.raises(ValueError, match="invalid CLS"):
        nan_enc.encode([np.zeros((16, 16, 3), np.uint8)])

    zero_enc = DinoV3Encoder(
        weights, tmp_path, sha256(weights), device="cpu",
        model_factory=lambda _: BadBackbone(0.0),
    )
    with pytest.raises(ValueError, match="zero CLS"):
        zero_enc.encode([np.zeros((16, 16, 3), np.uint8)])


def test_sync_device_gated_by_debug_or_env(monkeypatch):
    sync_calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: sync_calls.append(True))
    monkeypatch.delenv("NERI_CUDA_TIMING_SYNC", raising=False)

    legacy_logger = logging.getLogger("system.image_processor_legacy")
    monkeypatch.setattr(legacy_logger, "isEnabledFor", lambda _level: False)
    ImageProcessor._sync_device("cuda")
    assert sync_calls == []

    monkeypatch.setenv("NERI_CUDA_TIMING_SYNC", "1")
    ImageProcessor._sync_device("cuda")
    assert sync_calls == [True]


def test_normalize_selected_species_compatibility():
    norm = normalize_selected_species(["Red Fox", "赤狐"])
    assert candidate_matches_selected_species("Red Fox", "赤狐", None, normalized_selected=norm)
    assert candidate_matches_selected_species("Other", "其他", None, normalized_selected=norm) is False
    assert candidate_matches_selected_species("Other", "其他", ["Red Fox"]) is False


def test_tracked_video_oversized_crop_does_not_zero_remaining(tmp_path, monkeypatch):
    import cv2

    clip = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 10, (120, 100))
    assert writer.isOpened()
    try:
        for i in range(2):
            writer.write(np.full((100, 120, 3), 40 + i * 50, np.uint8))
    finally:
        writer.release()

    # Frame 0 has one huge box (exceeds remaining), frame 1 has one tiny box (fits).
    rows = [
        [[0, 0, 120, 100, 1, 0.9, 0]],
        [[10, 10, 20, 20, 2, 0.9, 0]],
    ]

    class Boxes:
        def __init__(self, vals):
            self.values = vals
            self.id = [v[4] for v in vals]
            self.data = self

        def __len__(self):
            return len(self.values)

        def cpu(self):
            return np.asarray(self.values, dtype=np.float32)

    def fake_stream(_path, **_kwargs):
        frames = [
            SimpleNamespace(
                orig_shape=(100, 120),
                orig_img=np.full((100, 120, 3), 40 + idx * 50, np.uint8),
                boxes=Boxes(vals),
                names={0: "animal"},
            )
            for idx, vals in enumerate(rows)
        ]
        return iter(frames), "cfg", "8.4.244"

    from system.dino.image_processor import ImageProcessor as DinoProcessor
    from system.dinov3.classifier import DinoV3Prediction
    from system.backend.models import ProcessingOptions

    encoded_calls = []

    def fake_encode(crops, *, array_color):
        encoded_calls.append(len(crops))
        return np.ones((len(crops), FEATURE_DIM), dtype=np.float32)

    def fake_classify(features, *, sequence_ids, **_kwargs):
        return [
            DinoV3Prediction(
                species="鹿", best_known_species="鹿", accepted=True, known_score=0.9,
                threshold=0.0, embedding=np.zeros(FEATURE_DIM), candidates=(),
                ridge_score=0.9, within_score=0, sequence_accepted=True,
                gate_mode="sequence", inference_recipe="tgef",
            )
            for _ in sequence_ids
        ]

    detector = SimpleNamespace(
        video_track_stream=fake_stream,
        model=object(),
        _crop_single_box=DinoProcessor._crop_single_box,
        dinov3_classifier=SimpleNamespace(
            model=SimpleNamespace(inference_recipe="tgef"),
            encoder=SimpleNamespace(encode=fake_encode, device="cpu"),
            classify_features=fake_classify,
        ),
    )

    # Budget fits the tiny 10x10 crop (~12x12x3=432 bytes) but not the 120x100 crop (36000 bytes).
    monkeypatch.setattr(tracked_video, "_crop_budget", lambda: 4000)
    monkeypatch.setattr(tracked_video, "_classify_tracks", lambda _d, _p, _e, _t, _w, _h, _c, cache: (
        {key: fake_classify(None, sequence_ids=[key])[0] for key in _t}, cache
    )[0])

    # Wrap _classify_tracks to inspect the populated cache directly.
    seen_tracks = {}

    def spy_classify(_d, _p, _e, tracks, _w, _h, _c, cache):
        seen_tracks.update({pt.track: pt in cache for pt in [p for pts in tracks.values() for p in pts]})
        return {key: fake_classify(None, sequence_ids=[key])[0] for key in tracks}

    monkeypatch.setattr(tracked_video, "_classify_tracks", spy_classify)
    tracked_video.classify_tracked_video(
        detector, clip, ProcessingOptions(video_mode="all", vid_stride=1), check_cancelled=lambda: None,
    )
    large_key = [k for k in seen_tracks if k.endswith(":1")][0]
    small_key = [k for k in seen_tracks if k.endswith(":2")][0]
    assert seen_tracks[large_key] is False
    assert seen_tracks[small_key] is True


def test_litert_encoder_reuses_batch_bucket_and_slices_cls_and_patches(tmp_path):
    class FakePatchInterpreter(FakeEncoderInterpreter):
        def __init__(self):
            super().__init__()
            self._current_patches = None

        def get_output_details(self):
            return [
                {"index": 1, "shape": np.asarray(self.output_shape, dtype=np.int32), "dtype": np.float32},
                {"index": 2, "shape": np.asarray([self.output_shape[0], 196, FEATURE_DIM], dtype=np.int32), "dtype": np.float32},
            ]

        def invoke(self):
            super().invoke()
            b = len(self._current_input)
            self._current_patches = np.broadcast_to(
                self._current_input[:, 0:1, 0:1, 0], (b, 196, FEATURE_DIM)
            ).astype(np.float32).copy()

        def get_tensor(self, index):
            if index == 2:
                return self._current_patches
            return super().get_tensor(index)

    tflite = tmp_path / "enc.tflite"
    tflite.write_bytes(b"weights")
    fake = FakePatchInterpreter()
    enc = LiteRtDinoV3Encoder(
        tflite, sha256(tflite), batch_size=8, num_threads=2,
        interpreter_factory=lambda **_kw: fake,
    )
    batch = np.stack([
        np.full((224, 224, 3), float(i + 1), dtype=np.float32) for i in range(6)
    ])
    cls, patches = enc.encode_with_patches(batch)
    assert cls.shape == (6, FEATURE_DIM)
    assert patches.shape == (6, 196, FEATURE_DIM)
    assert fake.resized_batches == [1, 8]
    # Tail batch of 3 reuses 8? No, 8 > 3 * 2, so it picks bucket 4.
    cls3, patches3 = enc.encode_with_patches(batch[:3])
    assert cls3.shape == (3, FEATURE_DIM)
    assert patches3.shape == (3, 196, FEATURE_DIM)
    np.testing.assert_array_equal(cls3, cls[:3])
    np.testing.assert_array_equal(patches3, patches[:3])
    assert fake.resized_batches == [1, 8, 4]


def test_duplicate_recommender_preserves_transaction_and_fits_once(tmp_path, monkeypatch):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE sentinel(x TEXT)")
    conn.execute("BEGIN IMMEDIATE")
    conn.execute("INSERT INTO sentinel VALUES('keep-rollback')")
    duplicate_recommender._ensure_tables(conn)
    conn.rollback()
    assert conn.execute("SELECT COUNT(*) FROM sentinel").fetchone()[0] == 0
    conn.close()

    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr("system.training.get_queue", lambda: Mock())
    monkeypatch.setattr(learning, "schedule_learning", lambda *_: None)
    directory = tmp_path / "cam"
    directory.mkdir()
    rows = []
    for i in range(2):
        img = directory / f"img{i}.jpg"
        _write_image(img, 90)
        b0 = _box("赤狐", bbox=[10, 10, 80, 80], observation_id=f"local:cam:{i}:0")
        b1 = _box("赤狐", bbox=[12, 12, 95, 95], observation_id=f"local:cam:{i}:1")
        rows.append((img, {"检测框": [b0, b1], "物种名称": "赤狐", "物种数量": "2"}))
    db_path = _write_detection_db(directory, rows)

    fit_calls = 0

    def counting_fit(read_conn):
        nonlocal fit_calls
        fit_calls += 1
        return ("fake-model", 4, (4, 4))

    saved = []
    monkeypatch.setattr(duplicate_recommender, "fit_model_from_connection", counting_fit)
    monkeypatch.setattr(
        duplicate_recommender,
        "save_fitted_model",
        lambda _c, m, n, *, expected_version=None: saved.append((m, n, expected_version)) or True,
    )

    review_id = "rev-1"
    entries = {}
    with closing(sqlite3.connect(db_path)) as conn:
        for img, data in rows:
            raw, flag = conn.execute(
                "SELECT d.detection_json, v.is_validated FROM detections d "
                "LEFT JOIN validation v ON v.image_filename=d.image_filename "
                "WHERE d.image_filename=?",
                (img.name,),
            ).fetchone()
            rev = false_positive_review._fingerprint(img, raw, flag)
            obs = data["检测框"][0]["observation_id"]
            entries[obs] = (img, 0, rev)
    with false_positive_review._lock:
        false_positive_review._proposals[review_id] = false_positive_review.Proposal(
            created=time.monotonic(), camera=directory, root=directory, model="", burst_id="",
            entries=entries, frames=None,
        )
    request = SimpleNamespace(
        review_id=review_id,
        observation_ids=list(entries.keys()),
        keep_size="larger",
        recommendation_scores={obs: 0.9 for obs in entries},
    )
    res = false_positive_review.apply_review(request)
    assert res["learning_feedback_count"] == 4
    assert fit_calls == 1
    assert saved == [("fake-model", 4, (4, 4))]


def test_media_time_prefers_builtin_container_over_ffprobe(tmp_path, monkeypatch):
    mp4 = tmp_path / "builtin.mp4"
    dt = datetime(2026, 11, 16, 6, 15, 0, tzinfo=timezone.utc)
    mp4.write_bytes(_mp4_box(b"ftyp", b"isom\x00\x00\x02\x00isom") + _mp4_box(b"moov", _mp4_mvhd_v0(dt)))
    monkeypatch.setattr(media_time.shutil, "which", lambda _name: "ffprobe")
    monkeypatch.setattr(
        media_time.subprocess, "run",
        lambda *_a, **_kw: pytest.fail("ffprobe should not run when builtin parser succeeds"),
    )
    result = media_time.video_capture_time(mp4)
    assert result["timestamp_source"] == "mp4:mvhd"
    assert result["date_taken"] == "2026-11-16T06:15:00+00:00"


def test_version_skips_git_subprocess_without_git_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(version, "_repo_root", lambda: tmp_path)
    real_exists = Path.exists

    def fake_exists(self):
        if self.name == ".git":
            return False
        return real_exists(self)

    monkeypatch.setattr(Path, "exists", fake_exists)
    monkeypatch.setattr(
        version.subprocess, "run",
        lambda *_a, **_kw: pytest.fail("git should not be invoked when .git is absent"),
    )
    assert version._git_build_code() is None
    assert version._git_build_number() is None


def test_duplicate_recommender_rejects_stale_version_and_retries(tmp_path, monkeypatch):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    duplicate_recommender._ensure_tables(conn)
    conn.execute(
        "INSERT INTO duplicate_i_feedback(features,label,keep_size,created_at) VALUES('[0]',1,'larger',datetime('now'))"
    )
    v1 = duplicate_recommender._feedback_version(conn)
    assert duplicate_recommender.save_fitted_model(conn, "model-v1", 1, expected_version=v1) is True
    conn.execute(
        "INSERT INTO duplicate_i_feedback(features,label,keep_size,created_at) VALUES('[1]',0,'larger',datetime('now'))"
    )
    # Stale v1 snapshot must NOT overwrite model-v1.
    assert duplicate_recommender.save_fitted_model(conn, "stale-v1", 1, expected_version=v1) is False
    row = conn.execute("SELECT model_text, sample_count FROM duplicate_i_models").fetchone()
    assert tuple(row) == ("model-v1", 1)
    v2 = duplicate_recommender._feedback_version(conn)
    assert duplicate_recommender.save_fitted_model(conn, "model-v2", 2, expected_version=v2) is True
    row = conn.execute("SELECT model_text, sample_count FROM duplicate_i_models").fetchone()
    assert tuple(row) == ("model-v2", 2)
    conn.close()

    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr("system.training.get_queue", lambda: Mock())
    monkeypatch.setattr(learning, "schedule_learning", lambda *_: None)
    directory = tmp_path / "cam_retry"
    directory.mkdir()
    img = directory / "img0.jpg"
    _write_image(img, 90)
    b0 = _box("赤狐", bbox=[10, 10, 80, 80], observation_id="local:cam_retry:0:0")
    b1 = _box("赤狐", bbox=[12, 12, 95, 95], observation_id="local:cam_retry:0:1")
    data = {"检测框": [b0, b1], "物种名称": "赤狐", "物种数量": "2"}
    db_path = _write_detection_db(directory, [(img, data)])
    with closing(sqlite3.connect(db_path)) as db_conn:
        raw, flag = db_conn.execute(
            "SELECT d.detection_json, v.is_validated FROM detections d "
            "LEFT JOIN validation v ON v.image_filename=d.image_filename "
            "WHERE d.image_filename=?",
            (img.name,),
        ).fetchone()
    rev = false_positive_review._fingerprint(img, raw, flag)
    review_id = "rev-retry"
    with false_positive_review._lock:
        false_positive_review._proposals[review_id] = false_positive_review.Proposal(
            created=time.monotonic(), camera=directory, root=directory, model="", burst_id="",
            entries={"local:cam_retry:0:0": (img, 0, rev)}, frames=None,
        )
    attempts = []

    def fake_fit(_conn):
        idx = len(attempts) + 1
        attempts.append(idx)
        return (f"model-{idx}", idx * 2, (idx * 2, idx * 2))

    save_results = iter([False, True])
    saved_models = []

    def fake_save(_conn, model_text, count, *, expected_version=None):
        ok = next(save_results)
        if ok:
            saved_models.append((model_text, count, expected_version))
        return ok

    monkeypatch.setattr(duplicate_recommender, "fit_model_from_connection", fake_fit)
    monkeypatch.setattr(duplicate_recommender, "save_fitted_model", fake_save)
    res = false_positive_review.apply_review(SimpleNamespace(
        review_id=review_id,
        observation_ids=["local:cam_retry:0:0"],
        keep_size="larger",
        recommendation_scores={"local:cam_retry:0:0": 0.9},
    ))
    assert res["learning_feedback_count"] == 2
    assert attempts == [1, 2]
    assert saved_models == [("model-2", 4, (4, 4))]


def test_update_model_streams_large_batches_without_rereading_crops(ready, tmp_path, monkeypatch):
    manifest, _model, _cal, _encoder = ready
    for i in range(4):
        photo = tmp_path / f"stream_{i}.jpg"
        _write_image(photo, 100 + i * 25)
        stage(manifest, photo, "C", f"stream-{i}")

    monkeypatch.setattr(learning, "_UPDATE_CROP_BUFFER_BYTES", 1024)
    calls = 0
    real_load_crop = learning._load_crop

    def counting_load_crop(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_load_crop(*args, **kwargs)

    monkeypatch.setattr(learning, "_load_crop", counting_load_crop)
    result = learning.update_model(manifest)
    assert result["updated_count"] == 4
    assert calls == 4


def test_photo_memory_guard_observe_decode_thread_safe_and_bounded(tmp_path):
    files = []
    for i in range(16):
        p = tmp_path / f"obs_{i}.png"
        Image.new("RGB", (32 + i, 24 + i)).save(p)
        files.append(p)
    guard = PhotoMemoryGuard()
    dummy = np.zeros((16, 16, 3), dtype=np.uint8)

    def worker(i):
        p = files[i % len(files)]
        guard.estimate(p)
        guard.observe_decode([p], ([0], [dummy], [dummy]))
        return guard.estimate(p)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(64)))
    assert all(val > 0 for val in results)
    assert len(guard._sizes) <= 512


def test_load_species_types_cached_by_stamp(tmp_path, monkeypatch):
    from system.backend import services_legacy

    db_path = tmp_path / "species.db"
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("CREATE TABLE species(中文名 TEXT, 物种类型 TEXT)")
        conn.execute("INSERT INTO species VALUES('赤狐', '兽类')")
        conn.commit()
    monkeypatch.setattr(services_legacy, "resource_path", lambda _p: str(db_path))
    services_legacy.load_species_types.cache_clear()
    first = services_legacy.load_species_types()
    second = services_legacy.load_species_types()
    assert first == {"赤狐": "兽类"}
    assert second == {"赤狐": "兽类"}
    assert first is not second
    # Ensure caller mutation does not corrupt the cache.
    first["伪造"] = "鸟类"
    assert "伪造" not in services_legacy.load_species_types()


def test_update_settings_reuses_gpu_probe_for_quick_mark_only(monkeypatch):
    from system.backend import main_core_legacy

    main_core_legacy.clear_gpu_probe_cache()
    probe_calls = 0

    def fake_detect_gpu():
        nonlocal probe_calls
        probe_calls += 1
        return True

    stored = {"model_acceleration": "auto"}
    monkeypatch.setattr(main_core_legacy, "detect_gpu_available", fake_detect_gpu)
    monkeypatch.setattr(main_core_legacy.acceleration.trt, "nvidia_available", lambda: False)
    monkeypatch.setattr(main_core_legacy.settings_manager, "load_settings", lambda: dict(stored))
    monkeypatch.setattr(main_core_legacy.settings_manager, "save_settings", lambda s: stored.update(s) or True)
    monkeypatch.setattr(main_core_legacy.settings_manager, "load_quick_mark_species", lambda: {})
    monkeypatch.setattr(main_core_legacy.settings_manager, "save_quick_mark_species", lambda _s: True)
    monkeypatch.setattr(main_core_legacy, "list_available_models", lambda: [])
    monkeypatch.setattr(main_core_legacy, "list_available_classification_models", lambda: [])
    monkeypatch.setattr(main_core_legacy, "load_species_types", lambda: {})

    main_core_legacy.settings(probe_gpu=True)
    assert probe_calls == 1

    # Preference-only update reuses cached GPU probe.
    main_core_legacy.update_settings(SimpleNamespace(settings={"quick_mark_usage_counts": {"赤狐": 2}}))
    assert probe_calls == 1

    # Non-preference update clears cache and re-probes.
    main_core_legacy.update_settings(SimpleNamespace(settings={"model_acceleration": "pytorch"}))
    assert probe_calls == 2


def test_photo_memory_guard_estimate_thread_safe(tmp_path):
    files = []
    for i in range(12):
        p = tmp_path / f"img_{i}.png"
        Image.new("RGB", (64 + i, 48 + i)).save(p)
        files.append(p)
    guard = PhotoMemoryGuard()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(guard.estimate, files * 4))
    assert len(results) == len(files) * 4
    assert all(val > 0 for val in results)
