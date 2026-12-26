"""End-to-end prebuild on temporary media, without real model weights."""
from system.backend import job_manager
from contextlib import closing
from io import BytesIO
from threading import Event

import numpy as np
from PIL import Image
import pytest

from system.backend import false_positive_index as storage
from system.backend import false_positive_match as match
from system.backend import false_positive_review as review
from system.backend import services
from system.backend.false_positive_prebuild import ReviewPrebuilder
from system.backend.models import CreateJobRequest, JobState, JobSummary, ProcessingOptions
from system.dinov3 import processor
from tests.test_dinov3_mixed_pipeline import write_pair
from tests.test_dinov3_video_fast import Classifier, make_detector
from tests.test_dinov3_video_job import _setup_dinov3_job_env
from tests.test_false_positive_index import collect, update_record
from tests.test_false_positive_workflow import camera, snapshot


def _job(monkeypatch, root, paths, *, boxes=1):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(root / "state"))
    save = job_manager._save_detection_data_batch
    metadata = job_manager._build_metadata_item
    legacy, _, model, manifest, _ = _setup_dinov3_job_env(monkeypatch, root, paths)
    monkeypatch.setattr(legacy, "_save_detection_data_batch", save)
    monkeypatch.setattr(legacy, "_build_metadata_item", metadata)
    classifier = Classifier()
    classifier.classify_crops = lambda crops, **kw: classifier.classify_features(
        classifier.encoder.encode(crops, **kw)
    )
    detector = make_detector(classifier, boxes=boxes)
    # The detector now drops the collector on close. Inspect the prebuilder
    # at the cleanup boundary instead of dereferencing a released collector.
    closed = []
    original_close = detector.close
    def close_detector():
        closed.append(detector._dinov3_collector.review_prebuilder)
        original_close()
    monkeypatch.setattr(detector, "close", close_detector)
    detector.release_batch_images = lambda: None
    detector.preload_batch_data = lambda files: detector.preload_frame_data(
        [detector._read_image(p) for p in files]
    )
    monkeypatch.setattr(legacy, "_load_detector", lambda *args: detector)
    request = CreateJobRequest(input_dir=str(root), options=ProcessingOptions(
        enable_detection=True, model_path=str(model), classification_model_path=str(manifest),
        batch_size=2, imgsz=640, vid_stride=3, use_augment=False,
    ))
    manager = services.ProcessingJobManager()
    try:
        now = services.utc_now()
        manager._jobs["job"] = JobSummary(id="job", state=JobState.QUEUED, input_dir=str(root),
                                          created_at=now, updated_at=now)
        manager._job_requests["job"] = request
        manager._run_job("job", request, [])
        job = manager.get_job("job")
        assert job.state == JobState.COMPLETED, job.error
        assert job.failed_count == 0 and len(job.results) == len(paths)
        assert closed == [None]
        assert detector._dinov3_collector is None
        return job
    finally:
        manager._executor.shutdown()


@pytest.mark.parametrize("mixed", [False, True])
def test_recognition_prebuilds_exact_features_without_reopening(monkeypatch, tmp_path, mixed):
    photo, video = write_pair(tmp_path)
    paths = [photo, video] if mixed else [photo]
    reduce_photo = match._reduce_photo
    sources = []
    frame_reads = []
    read_frame = match._MatchContext._read_frame_image

    def trace_photo(source):
        sources.append(isinstance(source, BytesIO))
        return reduce_photo(source)

    def trace_frame(*args):
        frame_reads.append(args[-1])
        return read_frame(*args)

    with monkeypatch.context() as patch:
        patch.setattr(match, "_reduce_photo", trace_photo)
        patch.setattr(match._MatchContext, "_read_frame_image", trace_frame)
        _job(patch, tmp_path, paths)
    assert sources == [True]
    assert not frame_reads
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    records, _, _ = review._read_camera(tmp_path, None)
    assert set(records) == set(paths)
    match._visuals.clear()
    with storage.camera_index(tmp_path) as index:
        index.stamps = storage.media_stamps(tmp_path, lambda: None)
        assert index.load(index.signature(review._camera_db(tmp_path)))
        assert index.sizes[photo] == (96, 64)
        assert index.conn.execute("SELECT count(*) FROM bounds").fetchone()[0] == (4 if mixed else 1)
        context = match._MatchContext(records)
        index.configure(context)
        direct = match._MatchContext(records)
        for path, data in records.items():
            for i, box in context.boxes(path, data):
                ref = match._BoxRef(path, i, box, data)
                saved = index.get(ref, index.feature_key(context, ref))
                assert saved is not None
                for actual, expected in zip(saved, direct._ensure_visual(ref)):
                    np.testing.assert_array_equal(actual, expected)


def test_empty_photo_job_completes_without_hashing_or_review_decode(monkeypatch, tmp_path):
    photo = tmp_path / "empty.jpg"
    Image.new("RGB", (96, 64), "green").save(photo)

    def unexpected_digest(*args, **kwargs):
        pytest.fail("Empty photos must never need a content digest")

    monkeypatch.setattr(processor, "hashlib", None)
    monkeypatch.setattr(processor.DinoV3CropCollector, "image_digest", unexpected_digest)
    monkeypatch.setattr(match, "_reduce_photo", unexpected_digest)

    job = _job(monkeypatch, tmp_path, [photo], boxes=0)

    data = job.results[0].detection_data
    assert data["detection_completed"] and data["sequence_completed"]
    assert data["检测框"] == []


def test_first_review_reuses_index_and_matches_uncached_search(camera, monkeypatch):
    _, directory, _, rows, db = camera
    before = snapshot(db)
    with closing(ReviewPrebuilder(lambda: False)) as builder:
        builder.finish(p for p, _ in rows)
    match._visuals.clear()
    with monkeypatch.context() as patch:
        patch.setattr(storage.CameraIndex, "build", lambda *_: pytest.fail("unexpected rebuild"))
        patch.setattr(match._MatchContext, "reduced_image", lambda *_: pytest.fail("unexpected decode"))
        candidates = collect(camera)
    assert len(candidates) == 6
    match._visuals.clear()
    monkeypatch.setattr(storage, "default_state_root", lambda: db)
    assert collect(camera) == candidates
    assert snapshot(db) == before
    assert not (directory / "false_positive_index").exists()


def test_rerun_recomputes_only_changed_media_and_masks(camera, monkeypatch):
    _, _, _, rows, db = camera
    files = [p for p, _ in rows]
    with closing(ReviewPrebuilder(lambda: False)) as builder:
        builder.finish(files)
    update_record(db, "img1.jpg", lambda d: d["检测框"][1].update(边界框=[10, 20, 30, 40]))
    Image.new("RGB", (320, 240), "orange").save(files[3])
    match._visuals.clear()
    opened = []
    reduce_photo = match._reduce_photo

    def trace(path):
        opened.append(path)
        return reduce_photo(path)

    monkeypatch.setattr(match, "_reduce_photo", trace)
    with closing(ReviewPrebuilder(lambda: False)) as builder:
        builder.finish(files)
    assert sorted(opened) == [files[1], files[3]]
    opened.clear()
    match._visuals.clear()
    with closing(ReviewPrebuilder(lambda: False)) as builder:
        builder.finish(files)
    assert not opened


def test_incremental_prebuild_updates_only_changed_file_without_rebuild(camera, monkeypatch):
    _, directory, _, rows, db = camera
    files = [path for path, _ in rows]
    with closing(ReviewPrebuilder(lambda: False)) as builder:
        builder.finish(files)
    with storage.camera_index(directory) as index:
        before = list(index.conn.execute("SELECT id,name,idx FROM bounds ORDER BY id"))
    update_record(db, "img1.jpg", lambda data: data["检测框"][0].update(边界框=[8, 3, 18, 15]))
    match._visuals.clear()
    opened = []
    reduce_photo = match._reduce_photo

    def trace(path):
        opened.append(path)
        return reduce_photo(path)

    with monkeypatch.context() as patch:
        patch.setattr(storage.CameraIndex, "build", lambda *args, **kwargs: pytest.fail("full rebuild"))
        patch.setattr(match, "_reduce_photo", trace)
        with closing(ReviewPrebuilder(lambda: False)) as builder:
            builder.finish(files)
    assert opened == [files[1]]
    with storage.camera_index(directory) as index:
        after = list(index.conn.execute("SELECT id,name,idx FROM bounds ORDER BY id"))
        index.stamps = storage.media_stamps(directory, lambda: None)
        assert index.load(index.signature(review._camera_db(directory)))
        assert index.conn.execute("SELECT version,complete FROM index_state WHERE id=1").fetchone() == (
            storage._VERSION, 1,
        )
    assert [row for row in after if row[1] != "img1.jpg"] == [
        row for row in before if row[1] != "img1.jpg"
    ]
    assert len([row for row in after if row[1] == "img1.jpg"]) == 2


def test_cancel_does_not_publish_partial_index_and_can_resume(camera, monkeypatch):
    _, directory, _, rows, db = camera
    files = [p for p, _ in rows]
    before = snapshot(db)
    stop = Event()
    original = match._reduce_photo

    def cancel(source):
        stop.set()
        return original(source)

    with monkeypatch.context() as patch, closing(ReviewPrebuilder(stop.is_set)) as builder:
        patch.setattr(match, "_reduce_photo", cancel)
        builder.finish(files)
    assert stop.is_set()
    with storage.camera_index(directory) as index:
        assert not index.conn.execute("SELECT * FROM metadata").fetchall()
    with closing(ReviewPrebuilder(lambda: False)) as builder:
        builder.finish(files)
    assert len(collect(camera)) == 6
    assert snapshot(db) == before


def test_second_recognition_reuses_photo_features(monkeypatch, tmp_path):
    photo, _ = write_pair(tmp_path)
    with monkeypatch.context() as patch:
        _job(patch, tmp_path, [photo])
    match._visuals.clear()
    monkeypatch.setattr(match, "_reduce_photo", lambda *_: pytest.fail("repeat decode"))
    _job(monkeypatch, tmp_path, [photo])


def test_manual_boxes_keep_their_mask_but_are_not_candidates(camera):
    _, directory, _, rows, db = camera
    update_record(db, "img1.jpg", lambda d: d["检测框"][1].update(feedback_status="confirmed"))
    before = snapshot(db)
    with closing(ReviewPrebuilder(lambda: False)) as builder:
        builder.finish(path for path, _ in rows)
    with storage.camera_index(directory) as index:
        index.stamps = storage.media_stamps(directory, lambda: None)
        assert index.load(index.signature(db))
        assert index.conn.execute("SELECT idx FROM bounds WHERE name='img1.jpg'").fetchall() == [(0,)]
        data = review._read_camera(directory, {rows[1][0]})[0][rows[1][0]]
        context = match._MatchContext({rows[1][0]: data})
        index.configure(context)
        ref = context.ref(rows[1][0], data, 0)
        assert index.get(ref, index.feature_key(context, ref)) is not None
    assert snapshot(db) == before


def test_cache_failure_does_not_fail_recognition(monkeypatch, tmp_path):
    photo, _ = write_pair(tmp_path)

    def fail(*args):
        raise OSError("cache volume unavailable")

    monkeypatch.setattr("system.backend.false_positive_prebuild.camera_index", fail)
    _job(monkeypatch, tmp_path, [photo])
    assert photo in review._read_camera(tmp_path, None)[0]
