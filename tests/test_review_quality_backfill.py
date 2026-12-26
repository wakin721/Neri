from pathlib import Path
import json

import numpy as np
from PIL import Image
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from system.backend import review_quality_backfill as quality
from system.backend.dino_feedback_api import dino_feedback_router
from system.detection_db import get_db_path
from tests.test_track_suggestions import _basis, _box, _feature, _write_camera


@pytest.fixture
def directory(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    return tmp_path / "camera"


def _photo_track(directory, *, saved=False, sharp=False):
    rows = []
    for i in range(3):
        extra = {"fp_features": {"0": _feature(_basis(offset=int(i == 2)))}} if saved else {}
        box = _box(track_id="t1", event_id="e", raw_det_conf=.88)
        if sharp:
            box["sharpness"] = 13 + i
        rows.append((f"{i}.png", [box], extra))
    ids = _write_camera(directory, rows)
    for i in range(3):
        pixels = np.random.default_rng(i).integers(0, 255, (140, 160, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(directory / f"{i}.png")
    return [ids[f"{i}.png"][0] for i in range(3)]


def test_saved_features_and_sharpness_need_no_media_decode(directory, monkeypatch):
    ids = _photo_track(directory, saved=True, sharp=True)
    monkeypatch.setattr(quality, "_read_missing", lambda *_: pytest.fail("unexpected decode"))
    result = quality.backfill(directory, [ids])
    assert result[ids[0]]["review_sharpness"] == 13
    assert result[ids[0]]["review_track_cosine"] > result[ids[-1]]["review_track_cosine"]
    assert result[ids[0]]["raw_det_conf"] == .88


@pytest.mark.parametrize("fixed_cache", [False, True])
def test_warm_camera_features_are_reused_read_only(directory, monkeypatch, fixed_cache):
    ids = _photo_track(directory, sharp=True)
    records = {path: json.loads(quality.review_json(path)) for path in directory.glob("*.png")}
    with quality.storage.camera_index(directory) as index:
        assert index is not None
        index.stamps = quality.storage.media_stamps(directory, lambda: None)
        book = quality.fixed._GeometryBook(records, None)
        images = quality.fixed._ImageStore(None)
        for path, record in records.items():
            box = record["检测框"][0]
            vector = _basis(dim=328, offset=int(path.stem == "2"))
            if fixed_cache:
                index.fixed_ready = True
                ref = quality.fixed._Ref(path, 0, box, record, quality.fixed._norm_path(path))
                key = quality.fixed._sample_cache_key(
                    index, ref, book.geometry(ref), book.frame_geometries(ref), images.key_for(ref),
                )
                index.fixed_feature_put(ref, key, quality.fixed._FIXED_FEATURE_VERSION,
                                        vector, np.ones(256), vector, .4, .2)
            else:
                ref = quality.match._BoxRef(path, 0, box, record)
                index.put(ref, index.feature_key(book.context, ref), vector, vector)
    cache = quality.storage.index_path(directory)
    before = cache.read_bytes()
    monkeypatch.setattr(quality, "_read_missing", lambda *_: pytest.fail("cache ignored"))
    result = quality.backfill(directory, [ids])
    assert result[ids[0]]["review_track_cosine"] > result[ids[2]]["review_track_cosine"]
    assert cache.read_bytes() == before


def test_camera_batch_is_read_only_warm_and_invalidates_replaced_photo(directory, monkeypatch):
    ids = _photo_track(directory)
    sources = [Path(get_db_path(str(directory))), *directory.glob("*.png")]
    original = [p.read_bytes() for p in sources]
    reads = []
    loader = quality._read_missing

    def observe(path, *args):
        reads.append(path)
        loader(path, *args)

    monkeypatch.setattr(quality, "_read_missing", observe)
    app = FastAPI()
    app.include_router(dino_feedback_router())
    with TestClient(app) as client:
        body = {"input_path": str(directory), "tracks": [ids]}
        url = "/api/dino/feedback/review-quality"
        result = client.post(url, json=body).json()["metrics"]
        assert set(result) == set(ids)
        assert all(v["review_sharpness"] > 0 and -1 <= v["review_track_cosine"] <= 1
                   for v in result.values())
        assert all(v["width"] == 160 and v["height"] == 140 for v in result.values())
        assert len(reads) == 3
        reads.clear()
        again = client.post(url, json=body).json()["metrics"]
        assert reads == []
        for key, row in again.items():
            assert row["review_track_cosine"] == pytest.approx(result[key]["review_track_cosine"], abs=2e-6)
        assert [p.read_bytes() for p in sources] == original
        changed = directory / "0.png"
        Image.new("RGB", (160, 140), "gray").save(changed)
        updated = client.post(url, json=body).json()["metrics"]
        assert reads == [changed]
        assert updated[ids[0]]["review_sharpness"] < result[ids[0]]["review_sharpness"]
        assert client.post(url, json={**body, "tracks": [ids, ids]}).status_code == 422
        assert quality._worker.acquire(blocking=False)
        try:
            assert client.post(url, json=body).json() == {"busy": True}
        finally:
            quality._worker.release()


def test_video_reads_only_annotated_frames_and_ignores_shared_track_vector(directory, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    ids = _write_camera(directory, [
        ("clip.avi", [_box(track_id="7", frame_index=i) for i in (1, 3, 7)],
         {"classification_scope": "video_track", "fp_features": {"track:7": _feature(_basis())}}),
    ])["clip.avi"]
    path = directory / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (160, 140))
    assert writer.isOpened()
    try:
        for i in range(8):
            writer.write(np.random.default_rng(i).integers(0, 255, (140, 160, 3), dtype=np.uint8)
                         if i == 3 else np.full((140, 160, 3), 48, np.uint8))
    finally:
        writer.release()
    result = quality.backfill(directory, [ids])
    assert [result[k]["frame_index"] for k in ids] == [1, 3, 7]
    assert result[ids[1]]["review_sharpness"] > result[ids[0]]["review_sharpness"]
    assert result[ids[1]]["review_track_cosine"] < result[ids[0]]["review_track_cosine"]
    monkeypatch.setattr(quality, "_read_missing", lambda *_: pytest.fail("unexpected decode"))
    assert len(quality.backfill(directory, [ids])) == 3


def test_unavailable_sources_and_cancel_do_not_block_review(directory):
    ids = _photo_track(directory)
    assert not quality.backfill(directory / "elsewhere", [ids])
    (directory / "0.png").unlink()
    assert set(quality.backfill(directory, [ids])) == set(ids[1:])
    with pytest.raises(InterruptedError):
        quality.backfill(directory, [ids], lambda: True)
