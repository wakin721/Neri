"""Regression tests for verified hotspots and P0 bug fixes."""
from __future__ import annotations
from system.backend import job_manager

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
from system.dino.image_processor import ImageProcessor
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

    from system.dinov3 import runtime as runtime_mod
    runtime_mod.clear_frozen_summaries()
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

    legacy_logger = logging.getLogger("system.dino.image_processor")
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


def test_litert_encoder_sizes_tail_batch_natively_without_padding(tmp_path):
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
    assert fake.resized_batches == [1, 6]
    # Tail batch of 3 resizes directly to 3 (avoiding wasted ViT FLOPs on dummy padded frames).
    cls3, patches3 = enc.encode_with_patches(batch[:3])
    assert cls3.shape == (3, FEATURE_DIM)
    assert patches3.shape == (3, 196, FEATURE_DIM)
    np.testing.assert_array_equal(cls3, cls[:3])
    np.testing.assert_array_equal(patches3, patches[:3])
    assert fake.resized_batches == [1, 6, 3]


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
    from system.backend import job_manager

    db_path = tmp_path / "species.db"
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("CREATE TABLE species(中文名 TEXT, 物种类型 TEXT)")
        conn.execute("INSERT INTO species VALUES('赤狐', '兽类')")
        conn.commit()
    monkeypatch.setattr(job_manager, "resource_path", lambda _p: str(db_path))
    job_manager.load_species_types.cache_clear()
    first = job_manager.load_species_types()
    second = job_manager.load_species_types()
    assert first == {"赤狐": "兽类"}
    assert second == {"赤狐": "兽类"}
    assert first is not second
    # Ensure caller mutation does not corrupt the cache.
    first["伪造"] = "鸟类"
    assert "伪造" not in job_manager.load_species_types()


def test_update_settings_reuses_gpu_probe_for_quick_mark_only(monkeypatch):
    from system.backend import main_core

    main_core.clear_gpu_probe_cache()
    probe_calls = 0

    def fake_detect_gpu():
        nonlocal probe_calls
        probe_calls += 1
        return True

    stored = {"model_acceleration": "auto"}
    monkeypatch.setattr(main_core, "detect_gpu_available", fake_detect_gpu)
    monkeypatch.setattr(main_core.acceleration.trt, "nvidia_available", lambda: False)
    monkeypatch.setattr(main_core.settings_manager, "load_settings", lambda: dict(stored))
    monkeypatch.setattr(main_core.settings_manager, "save_settings", lambda s: stored.update(s) or True)
    monkeypatch.setattr(main_core.settings_manager, "load_quick_mark_species", lambda: {})
    monkeypatch.setattr(main_core.settings_manager, "save_quick_mark_species", lambda _s: True)
    monkeypatch.setattr(main_core, "list_available_models", lambda: [])
    monkeypatch.setattr(main_core, "list_available_classification_models", lambda: [])
    monkeypatch.setattr(main_core, "load_species_types", lambda: {})

    main_core.settings(probe_gpu=True)
    assert probe_calls == 1

    # Preference-only update reuses cached GPU probe.
    main_core.update_settings(SimpleNamespace(settings={"quick_mark_usage_counts": {"赤狐": 2}}))
    assert probe_calls == 1

    # Non-preference update clears cache and re-probes.
    main_core.update_settings(SimpleNamespace(settings={"model_acceleration": "pytorch"}))
    assert probe_calls == 2


def test_job_cache_wal_and_batched_restore(tmp_path):
    from system.backend.models import DetectionItem
    from system.dinov3.job_cache import DinoV3JobCache, file_stamp
    from system.dinov3.processor import DinoV3CropCollector

    state_path = tmp_path / "state.json"
    cache = DinoV3JobCache(state_path, "job-wal-1", {"model": "test"})
    with closing(cache._connect()) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "wal"

    files = []
    items = []
    for i in range(5):
        img = tmp_path / f"p{i}.jpg"
        _write_image(img, 80 + i * 10)
        files.append(img)
        items.append(
            DetectionItem(
                path=str(img),
                filename=img.name,
                file_type="image",
                species=[],
                counts=[],
                detection_data={
                    "物种名称": "空",
                    "物种数量": "空",
                    "检测框": [],
                    "detection_completed": True,
                    "detection_box_count": 0,
                    "detection_box_indices": [],
                },
            )
        )
    collector = DinoV3CropCollector()
    stamps = {str(img): file_stamp(img) for img in files}
    cache.save_batch(items, collector, stamps)
    restored_collector = DinoV3CropCollector()
    restored = cache.restore(files, restored_collector)
    assert [Path(item.path) for item in restored] == files
    assert file_stamp(files[0])


def test_video_cache_batched_restore(tmp_path):
    from system.backend.models import DetectionItem
    from system.dinov3.media_cache import DinoV3VideoCache
    from system.dinov3.job_cache import file_stamp

    state_path = tmp_path / "state.json"
    cache = DinoV3VideoCache(state_path, "vid-wal-1", {"model": "test"})

    videos = []
    for i in range(3):
        vid = tmp_path / f"v{i}.mp4"
        vid.write_bytes(f"video-{i}".encode())
        videos.append(vid)
        item = DetectionItem(
            path=str(vid),
            filename=vid.name,
            file_type="video",
            species=[],
            counts=[],
            detection_data={"物种名称": "空", "物种数量": "空", "检测框": []},
        )
        info = {"frame_points": [0], "total_frames": 10, "fps": 10.0}
        frames = [(0, 0, {"检测框": [], "detection_completed": True, "detection_box_count": 0, "detection_box_indices": []}, [])]
        assert cache.save(item, frames, info, file_stamp(vid)) is True
    restored = cache.restore(videos)
    assert set(restored.keys()) == {str(v) for v in videos}


def test_learning_connect_wal_and_file_path_index(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "learning_state"))
    with closing(learning._connect()) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode.lower() == "wal"
        plan = conn.execute(
            "EXPLAIN QUERY PLAN SELECT observation,data FROM samples "
            "WHERE model=? AND json_extract(data,'$.file_path')=?",
            ("m1", "a.jpg"),
        ).fetchall()
    plan_text = " ".join(str(row[-1]) for row in plan)
    assert "idx_samples_model_file_path" in plan_text


def test_cluster_images_cache_hit_and_invalidation(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from system.backend import cluster_images
    from system.detection_db import init_db, upsert_detections_bulk
    from system.dinov3.observation_support import make_dinov3_observation_id

    cluster_images.clear_review_image_cache()
    media = tmp_path / "frame.jpg"
    media.write_bytes(b"img-v1")
    oid = make_dinov3_observation_id(media, 0, [0.1, 0.1, 0.6, 0.6])
    db = tmp_path / "detections.db"
    init_db(str(db))
    upsert_detections_bulk(
        str(db),
        [(media.stem, media.name, {"检测框": [{"物种": "赤狐", "边界框": [0.1, 0.1, 0.6, 0.6], "observation_id": oid}]})],
    )
    calls = 0

    def fake_read(_event):
        nonlocal calls
        calls += 1
        return np.full((120, 160, 3), 200, dtype=np.uint8)

    monkeypatch.setattr("system.backend.media_examples._read_media_frame", fake_read)
    app = FastAPI()
    app.include_router(cluster_images.router)
    with TestClient(app) as client:
        r1 = client.get(f"/api/dino/feedback/observations/{oid}/review-image")
        r2 = client.get(f"/api/dino/feedback/observations/{oid}/review-image")
        assert r1.status_code == 200 and r2.status_code == 200
        assert r1.content == r2.content
        assert calls == 1
        # Updating media bytes invalidates cached preview.
        media.write_bytes(b"img-v2-longer")
        r3 = client.get(f"/api/dino/feedback/observations/{oid}/review-image")
        assert r3.status_code == 200
        assert calls == 2


def test_media_examples_reads_chinese_path(tmp_path, monkeypatch):
    import cv2
    from system.backend.media_examples import _read_media_frame

    real_imwrite = cv2.imwrite

    def windows_imwrite(filename, *args, **kwargs):
        if not str(filename).isascii():
            return False
        return real_imwrite(filename, *args, **kwargs)

    monkeypatch.setattr(cv2, "imwrite", windows_imwrite)

    folder = tmp_path / "测试中文路径"
    folder.mkdir()
    photo = folder / "赤狐样本.jpg"
    _write_image(photo, 140)
    frame = _read_media_frame({"source_path": str(photo)})
    assert frame is not None and frame.shape[2] == 3


def test_within_reference_updater_bank_cache_and_score_cpu_parity():
    from system.dinov3.model import WithinReferenceUpdater, score_cpu, unit

    rng = np.random.default_rng(123)
    dim = 16
    updater = WithinReferenceUpdater(np.zeros(dim), np.eye(dim))
    feats = rng.normal(size=(12, dim)).astype(np.float32)
    labels = ["A"] * 6 + ["B"] * 6
    cams = [f"c{i % 5}" for i in range(12)]
    seqs = [f"s{i}" for i in range(12)]
    updater.append(feats[:6], labels[:6], cams[:6], seqs[:6])
    b1 = updater.bank()
    b2 = updater.bank()
    assert b1[0] is b2[0]
    updater.append(feats[6:], labels[6:], cams[6:], seqs[6:])
    b3 = updater.bank()
    assert b3[0] is not b1[0]
    assert b3[0].shape[0] == 12

    query = unit(rng.normal(size=(5, dim)).astype(np.float32))
    actual = score_cpu(query, b3[0], b3[1], b3[2], ["A", "B"])
    # Compare with explicit sort reference.
    expected_cols = []
    for label in ["A", "B"]:
        mask = b3[1] == label
        b = b3[0][mask]
        cam = b3[2][mask]
        sim = query @ b.T
        pooled = np.column_stack([sim[:, cam == c].max(axis=1) for c in np.unique(cam)])
        k = min(3, pooled.shape[1])
        local = np.sort(pooled, axis=1)[:, -k:].mean(axis=1)
        center = unit(b.mean(axis=0, keepdims=True))[0]
        expected_cols.append(0.5 * local + 0.5 * (query @ center))
    np.testing.assert_allclose(actual, np.column_stack(expected_cols), atol=1e-12)


def test_fast_causal_history_index_matches_full_scan():
    from bisect import bisect_left
    from heapq import heapify, heappop
    from system.dinov3.context import HistoryConfig, FastCausalHistoryIndex

    rng = np.random.default_rng(77)
    base = 1_700_000_000.0
    records = []
    for seq_idx in range(150):
        t = base + seq_idx * 86400.0 + float(rng.integers(0, 3600))
        for offset in (0.0, 5.0):
            records.append({
                "camera_id": "cam1",
                "sequence": f"seq-{seq_idx}",
                "captured_at": datetime.fromtimestamp(t + offset, tz=timezone.utc).isoformat(),
                "content_id": f"cid-{seq_idx}-{int(offset)}",
            })
    cfg = HistoryConfig(days=7.0, max_history=16, short_term=4, seed=42)
    index = FastCausalHistoryIndex(records, config=cfg)
    actual = index.build().indices
    assert int((actual >= 0).sum()) > 1000

    # Brute-force reference matching original _select logic.
    expected_rows = []
    for q in range(len(records)):
        if index.times[q] is None:
            expected_rows.append([])
            continue
        cam, qseq, qtime = index.cameras[q], index.sequences[q], index.times[q]
        earliest = qtime - cfg.days * 86400
        seqs = index._camera_sequences[cam]
        seen = set(index.identities[q])
        selected = []
        short_limit = min(cfg.short_term, cfg.max_history)
        ss = seqs.get(qseq)
        if short_limit and ss is not None:
            s = bisect_left(ss.times, earliest)
            e = bisect_left(ss.times, qtime)
            for p in range(e - 1, s - 1, -1):
                idx = ss.rows[p]
                if seen.isdisjoint(index.identities[idx]):
                    selected.append(idx)
                    seen.update(index.identities[idx])
                    if len(selected) == short_limit:
                        break
        if len(selected) < cfg.max_history:
            ordered = []
            for seq, sequence in seqs.items():
                if seq == qseq:
                    continue
                s = bisect_left(sequence.times, earliest)
                e = bisect_left(sequence.times, qtime)
                if s == e:
                    continue
                first = s
                while first < e and not index.identities[q].isdisjoint(index.identities[sequence.rows[first]]):
                    first += 1
                if first < e:
                    row = sequence.rows[first]
                    ordered.append((index._sequence_ranks[cam, seq], index.history_times[row], row, seq, s, e))
            heapify(ordered)
            while ordered and len(selected) < cfg.max_history:
                _, _, _, seq, s, e = heappop(ordered)
                idx = seqs[seq].best(s, e, seen)
                if idx is not None:
                    selected.append(idx)
                    seen.update(index.identities[idx])
        expected_rows.append(selected)
    expected = np.full_like(actual, -1)
    for r, vals in enumerate(expected_rows):
        if vals:
            expected[r, :len(vals)] = vals
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("w,h", [
    (224, 224), (100, 100), (400, 400),
    (640, 480), (480, 640), (1920, 1080), (1080, 1920),
    (300, 50), (50, 300), (1000, 7), (7, 1000),
    (123, 77), (77, 123), (333, 221), (221, 333),
    (17, 19), (19, 17), (1, 1), (5, 224), (224, 5),
])
def test_partzoom_analytical_valid_mask_matches_pil_pad(w, h):
    from PIL import ImageOps
    from system.dinov3.partzoom import SIDE, _analytical_valid_mask

    pil_mask = (
        np.asarray(
            ImageOps.pad(
                Image.new("L", (w, h), 255),
                (SIDE, SIDE),
                method=Image.Resampling.NEAREST,
                color=0,
            )
        )
        .reshape(14, 16, 14, 16)
        .mean((1, 3))
        >= 127.5
    )
    fast_mask = _analytical_valid_mask(w, h)
    np.testing.assert_array_equal(fast_mask, pil_mask)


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


def test_dinov3_package_lazy_exports():
    import subprocess
    import sys

    code = (
        "import sys, system.dinov3 as d; "
        "assert 'system.dinov3.model' not in sys.modules; "
        "assert 'DinoV3RidgeWithinModel' in dir(d); "
        "assert 'DinoV3RidgeWithinModel' in d.__all__; "
        "cls = d.WithinReferenceUpdater; "
        "assert 'system.dinov3.model' in sys.modules; "
        "assert cls is d.WithinReferenceUpdater"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_update_candidate_memory_batches_encoder_calls(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    payload = {
        "manifest_id": "m-batch",
        "encoder_sha256": "enc-sha-1",
    }
    key = learning._candidate_key(payload)
    photos = []
    for i in range(5):
        photo = tmp_path / f"cand_{i}.jpg"
        _write_image(photo, 60 + i * 20)
        photos.append(photo)
    with closing(learning._connect()) as conn:
        for i, photo in enumerate(photos):
            stat = photo.stat()
            data = {
                "species": "赤狐",
                "file_path": str(photo),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "bbox": [2, 2, 24, 24],
                "sample_id": f"sid-{i}",
            }
            conn.execute(
                "INSERT INTO samples(model,observation,operation,data,feature,applied) VALUES(?,?,?,?,?,0)",
                (key, f"obs-{i}", "confirm", json.dumps(data, ensure_ascii=False), None),
            )
        conn.commit()

    encode_sizes = []

    class FakeEncoder:
        batch_size = 4

        def encode(self, crops, array_color="rgb"):
            assert array_color == "rgb"
            encode_sizes.append(len(crops))
            arr = np.ones((len(crops), 768), dtype=np.float32) * 0.1
            return arr

    monkeypatch.setattr(
        "system.dinov3.runtime.load_manifest_encoder",
        lambda *_a, **_kw: FakeEncoder(),
    )
    res = learning._update_candidate_memory(manifest, payload)
    assert res["updated_count"] == 5
    # 5 samples with batch_size=4 -> exactly 2 calls (4 + 1), not 5 calls.
    assert encode_sizes == [4, 1]


def test_litert_image_processor_unicode_path_and_sparse_indices(tmp_path):
    from system.dino.litert_image_processor import LiteRtImageProcessor

    folder = tmp_path / "测试中文目录"
    folder.mkdir()
    photo = folder / "样本图.jpg"
    _write_image(photo, 120)
    rgb = LiteRtImageProcessor._read_static_image_rgb(photo)
    assert rgb is not None and rgb.ndim == 3 and rgb.shape[2] == 3

    class FakeDetector:
        def predict(self, image, confidence=0.25, iou=0.5, classes=None):
            return []

    proc = LiteRtImageProcessor.__new__(LiteRtImageProcessor)
    proc.detector = FakeDetector()
    proc.names = {0: "animal"}
    proc.translation_dict = {"animal": "动物"}
    results = proc.detect_batch_species(
        ["missing.jpg", str(photo), "missing2.jpg"],
        preloaded_data=([1], [rgb], [rgb]),
    )
    assert results[0]["物种名称"] == ""
    assert results[1]["物种名称"] == "空"
    assert results[2]["物种名称"] == ""


def test_detection_db_schema_cache(tmp_path):
    from system import detection_db

    db_path = str(tmp_path / "detections.db")
    detection_db.init_db(db_path)
    db_id = detection_db._db_identity(db_path)
    assert db_id is not None
    assert db_id in detection_db._SCHEMA_INITIALIZED_DBS

    class FailExecConn:
        def execute(self, _sql):
            raise AssertionError("Schema DDL should not re-run for initialized DB")

    detection_db._init_schema(FailExecConn(), db_path)


def test_species_name_resolver_caches_by_db_stamp(tmp_path, monkeypatch):
    from system.training import species as species_mod

    db_path = tmp_path / "species.db"
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("CREATE TABLE species(中文名 TEXT, 学名 TEXT)")
        conn.execute("INSERT INTO species VALUES('赤狐', 'Vulpes vulpes')")
        conn.commit()

    species_mod._load_scientific_name_map.cache_clear()
    connect_calls = 0
    real_connect = sqlite3.connect

    def counting_connect(*args, **kwargs):
        nonlocal connect_calls
        connect_calls += 1
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(species_mod.sqlite3, "connect", counting_connect)
    resolver = species_mod.SpeciesNameResolver(db_path)
    assert resolver.resolve("赤狐") == "Vulpes_vulpes"
    assert resolver.resolve("赤狐") == "Vulpes_vulpes"
    assert connect_calls == 1


def test_capability_store_consume_prunes_expired(tmp_path):
    from server.model_distribution.capabilities import CapabilityError, CapabilityStore
    from server.model_distribution.manifest import ManifestEntry

    now = [1000.0]
    store = CapabilityStore(tmp_path, ttl_seconds=10, clock=lambda: now[0])
    entry = ManifestEntry(path="DINOv3/a.bin", sha256="a" * 64, size=12)
    expired_tok, _ = store.issue(entry)
    now[0] = 1020.0
    valid_tok, _ = store.issue(entry)
    bound = store.consume(valid_tok)
    assert bound.path == "DINOv3/a.bin"
    with closing(sqlite3.connect(store.db_path)) as conn:
        remaining = conn.execute("SELECT COUNT(*) FROM capabilities").fetchone()[0]
    assert remaining == 1
    with pytest.raises(CapabilityError):
        store.consume(expired_tok)


def test_training_broker_deduplicates_mkdir(tmp_path):
    from server.training_broker.app import Broker, BrokerConfig, Submission

    class FakeDrive:
        def __init__(self):
            self.mkdir_calls = []

        def mkdir(self, path):
            self.mkdir_calls.append(path)

        def create_session(self, path, size):
            return {"upload_url": "https://example.1drv.com/upload/" + path.replace("/", "_")}

    cfg = BrokerConfig(
        state_dir=tmp_path / "broker",
        public_url="https://broker.example",
        root_path="/training",
        requests_per_minute=100,
        daily_ip_bytes=10_000_000,
        daily_total_bytes=10_000_000,
    )
    drive = FakeDrive()
    broker = Broker(cfg, drive=drive)
    secret = "s" * 32
    device_secret = "d" * 32
    import hashlib
    device_id = hashlib.sha256(device_secret.encode()).hexdigest()[:32]
    req = Submission(
        sample_id="a" * 32,
        secret=secret,
        revision=1,
        device_id=device_id,
        device_secret=device_secret,
        species=["vulpes_vulpes"],
        image_bytes=1024,
        annotation_bytes={"vulpes_vulpes": 16},
        classes_bytes={"vulpes_vulpes": 16},
    )
    res = broker.create(req, "127.0.0.1")
    assert len(res["targets"]) == 3
    # 1 device folder + 1 species folder (not 1 + 3).
    assert drive.mkdir_calls == [
        f"/training/{device_id}",
        f"/training/{device_id}/vulpes_vulpes",
    ]


def test_metadata_extractor_uses_public_getexif(tmp_path):
    from system.metadata_extractor import ImageMetadataExtractor

    photo = tmp_path / "exif.jpg"
    img = Image.new("RGB", (32, 32), (10, 20, 30))
    exif = img.getexif()
    exif_ifd = exif.get_ifd(0x8769)
    exif_ifd[36867] = "2026:05:12 08:30:45"
    img.save(photo, exif=exif)

    info, loaded = ImageMetadataExtractor.extract_metadata(str(photo), "exif.jpg")
    try:
        assert info["拍摄日期"] == "2026-05-12"
        assert info["拍摄时间"] == "08:30:45"
        assert loaded is not None
    finally:
        if loaded is not None:
            loaded.close()


def test_cluster_images_invalidates_on_uncheckpointed_wal_update(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from system.backend import cluster_images
    from system.detection_db import init_db, upsert_detections_bulk
    from system.dinov3.observation_support import make_dinov3_observation_id

    cluster_images.clear_review_image_cache()
    media = tmp_path / "wal_frame.jpg"
    media.write_bytes(b"img-v1")
    oid = make_dinov3_observation_id(media, 0, [0.1, 0.1, 0.6, 0.6])
    db = tmp_path / "detections.db"
    init_db(str(db))
    upsert_detections_bulk(
        str(db),
        [(media.stem, media.name, {"检测框": [{"物种": "赤狐", "边界框": [0.1, 0.1, 0.6, 0.6], "observation_id": oid}]})],
    )
    # Force a clean baseline checkpoint so subsequent WAL writes stay in -wal only.
    with closing(sqlite3.connect(str(db))) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    stat_before = (db.stat().st_mtime_ns, db.stat().st_size)

    calls = 0

    def fake_read(_event):
        nonlocal calls
        calls += 1
        return np.full((120, 160, 3), 200, dtype=np.uint8)

    monkeypatch.setattr("system.backend.media_examples._read_media_frame", fake_read)
    app = FastAPI()
    app.include_router(cluster_images.router)
    with TestClient(app) as client:
        r1 = client.get(f"/api/dino/feedback/observations/{oid}/review-image")
        r2 = client.get(f"/api/dino/feedback/observations/{oid}/review-image")
        assert r1.status_code == 200 and r2.status_code == 200
        assert calls == 1

        # Update detection_json in WAL without checkpointing the main DB file.
        updated_payload = json.dumps(
            {"检测框": [{"物种": "赤狐", "边界框": [0.2, 0.2, 0.9, 0.9], "observation_id": oid}]},
            ensure_ascii=False,
        )
        wal_conn = sqlite3.connect(str(db))
        try:
            wal_conn.execute("PRAGMA wal_autocheckpoint=0")
            wal_conn.execute(
                "UPDATE detections SET detection_json=? WHERE base_name=? AND image_filename=?",
                (updated_payload, media.stem, media.name),
            )
            wal_conn.commit()
            assert (tmp_path / "detections.db-wal").is_file()
            assert (db.stat().st_mtime_ns, db.stat().st_size) == stat_before

            r3 = client.get(f"/api/dino/feedback/observations/{oid}/review-image")
            assert r3.status_code == 200
            assert calls == 2
        finally:
            wal_conn.close()


def test_update_settings_full_dict_preference_diff_reuses_gpu_probe_and_serializes(monkeypatch):
    import threading
    import time
    from system.backend import main_core

    main_core.clear_gpu_probe_cache()
    probe_calls = 0

    def fake_detect_gpu():
        nonlocal probe_calls
        probe_calls += 1
        return True

    state_lock = threading.Lock()
    stored = {
        "model_acceleration": "auto",
        "confidence": 0.25,
        "quick_mark_usage_counts": {"赤狐": 1},
        "favorite_photo_paths": [],
    }

    def slow_load():
        with state_lock:
            return dict(stored)

    def slow_save(data):
        time.sleep(0.02)
        with state_lock:
            stored.clear()
            stored.update(data)
        return True

    monkeypatch.setattr(main_core, "detect_gpu_available", fake_detect_gpu)
    monkeypatch.setattr(main_core.acceleration.trt, "nvidia_available", lambda: False)
    monkeypatch.setattr(main_core.settings_manager, "load_settings", slow_load)
    monkeypatch.setattr(main_core.settings_manager, "save_settings", slow_save)
    monkeypatch.setattr(main_core.settings_manager, "load_quick_mark_species", lambda: {})
    monkeypatch.setattr(main_core.settings_manager, "save_quick_mark_species", lambda _s: True)
    monkeypatch.setattr(main_core, "list_available_models", lambda: [])
    monkeypatch.setattr(main_core, "list_available_classification_models", lambda: [])
    monkeypatch.setattr(main_core, "load_species_types", lambda: {})

    main_core.settings(probe_gpu=True)
    assert probe_calls == 1

    # Sending a full settings dict where only preference keys changed still hits GPU probe cache.
    full_dict = dict(stored)
    full_dict["quick_mark_usage_counts"] = {"赤狐": 2}
    main_core.update_settings(SimpleNamespace(settings=full_dict))
    assert probe_calls == 1

    # Concurrent partial updates modifying disjoint keys must both be preserved.
    def write_a():
        main_core.update_settings(SimpleNamespace(settings={"quick_mark_recent_history": ["赤狐"]}))

    def write_b():
        main_core.update_settings(SimpleNamespace(settings={"favorite_photo_paths": ["a.jpg"]}))

    t1 = threading.Thread(target=write_a)
    t2 = threading.Thread(target=write_b)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert stored["quick_mark_recent_history"] == ["赤狐"]
    assert stored["favorite_photo_paths"] == ["a.jpg"]
    assert probe_calls == 1


def test_list_jobs_normalizes_outside_manager_lock(tmp_path, monkeypatch):
    import threading
    from system.backend import job_manager
    from system.backend.models import DetectionItem, JobState, JobSummary

    monkeypatch.setattr(job_manager, "job_state_path", lambda: tmp_path / "jobs.json")
    manager = job_manager.ProcessingJobManager(max_workers=1)
    now = datetime.now(timezone.utc).isoformat()
    item = DetectionItem(
        path=str(tmp_path / "a.jpg"),
        filename="a.jpg",
        file_type="image",
        species=["赤狐"],
        counts=[1],
        detection_data={"物种名称": "赤狐", "检测框": [{"物种": "赤狐"}]},
    )
    manager._jobs["j1"] = JobSummary(
        id="j1",
        input_dir=str(tmp_path),
        state=JobState.COMPLETED,
        message="ok",
        created_at=now,
        updated_at=now,
        total=1,
        processed=1,
        results=[item],
    )
    lock_was_free = []

    def fake_normalize(data, human_confirmed=False):
        acquired = manager._lock.acquire(blocking=False)
        lock_was_free.append(acquired)
        if acquired:
            manager._lock.release()
        return data

    monkeypatch.setattr(
        "system.dinov3.detection_categories.normalize_detector_categories",
        fake_normalize,
    )
    listed = manager.list_jobs(include_results=True)
    assert len(listed) == 1
    assert lock_was_free and all(lock_was_free)


def test_preview_fast_load_media_indexes_opens_db_once(tmp_path, monkeypatch):
    from system.backend import preview_fast
    from system.detection_db import init_db, upsert_detections_bulk

    cam = tmp_path / "cam"
    cam.mkdir()
    db_path = cam / "detections.db"
    init_db(str(db_path))
    p = cam / "a.jpg"
    upsert_detections_bulk(str(db_path), [(p.stem, p.name, {"物种名称": "赤狐"})])
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("INSERT INTO validation(image_filename, is_validated) VALUES(?, 1)", (p.name,))
        conn.commit()

    connect_calls = 0
    real_connect = sqlite3.connect

    def counting_connect(*args, **kwargs):
        nonlocal connect_calls
        connect_calls += 1
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(preview_fast.sqlite3, "connect", counting_connect)
    det, val = preview_fast.load_media_indexes([p], lambda _roots, **_kw: [db_path])
    assert str(p) in det and val[str(p)] is True
    assert connect_calls == 1


def test_training_broker_does_not_hold_sqlite_tx_during_remote_drive_call(tmp_path):
    import hashlib
    import threading
    import time
    from server.training_broker.app import Broker, BrokerConfig, Submission

    entered_drive = threading.Event()
    release_drive = threading.Event()

    class SlowDrive:
        def mkdir(self, _path):
            return

        def create_session(self, path, _size):
            entered_drive.set()
            release_drive.wait(timeout=5)
            return {"upload_url": "https://example.1drv.com/upload/" + path.replace("/", "_")}

    cfg = BrokerConfig(
        state_dir=tmp_path / "broker",
        public_url="https://broker.example",
        root_path="/training",
        requests_per_minute=100,
        daily_ip_bytes=10_000_000,
        daily_total_bytes=10_000_000,
    )
    broker = Broker(cfg, drive=SlowDrive(), clock=lambda: 1000.0)
    device_secret = "d" * 32
    device_id = hashlib.sha256(device_secret.encode()).hexdigest()[:32]
    req = Submission(
        sample_id="a" * 32,
        secret="s" * 32,
        revision=1,
        device_id=device_id,
        device_secret=device_secret,
        species=["vulpes_vulpes"],
        image_bytes=1024,
        annotation_bytes={"vulpes_vulpes": 16},
        classes_bytes={"vulpes_vulpes": 16},
    )

    errors = []

    def do_create():
        try:
            broker.create(req, "client1")
        except Exception as exc:
            errors.append(exc)

    t = threading.Thread(target=do_create)
    t.start()
    assert entered_drive.wait(timeout=2)
    try:
        t0 = time.perf_counter()
        broker.budget("client2", 10)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 500.0
    finally:
        release_drive.set()
        t.join(timeout=5)
    assert not errors
    assert broker._last_budget_prune_minute == int(1000.0 // 60)


def test_duplicate_recommender_lazy_lightgbm_import():
    import subprocess
    import sys

    code = (
        "import sys, system.backend.duplicate_recommender as dr; "
        "assert 'lightgbm' not in sys.modules; "
        "assert dr._LGB_UNSET is dr.lgb"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_version_caches_git_subprocess_per_root(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(version, "_repo_root", lambda: tmp_path)
    version._git_build_code_for_root.cache_clear()
    calls = 0

    def fake_run(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return SimpleNamespace(returncode=0, stdout="abcdef\n")

    monkeypatch.setattr(version.subprocess, "run", fake_run)
    assert version._git_build_code() == "abcdef"
    assert version._git_build_code() == "abcdef"
    assert calls == 1
