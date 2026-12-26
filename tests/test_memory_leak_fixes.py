from __future__ import annotations

import gc
import importlib.util
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from system.backend import (
    false_positive_jobs,
    job_manager as jm,
    preview_fast,
    preview_row_cache,
    rejection_search,
)
from system.backend.job_state_store import JobStateStore
from system.backend.models import (
    CreateJobRequest,
    DetectionItem,
    JobState,
    JobSummary,
    ProcessingOptions,
)
from system.dinov3 import observation_support


def test_normalize_detection_boxes_preserves_compaction_fields():
    data = {
        "检测框": [
            {
                "边界框": [1, 2, 30, 40],
                "物种": "Unknown",
                "置信度": 0.4,
                "false_positive_protected": True,
                "label_source": "image_annotation",
                "sequence_pending": True,
                "accepted": False,
                "source": "dinov3_ridge_within",
            }
        ]
    }
    boxes = jm._normalize_detection_boxes(data, file_path="cam/a.jpg")
    assert len(boxes) == 1
    box = boxes[0]
    assert box["false_positive_protected"] is True
    assert box["label_source"] == "image_annotation"
    assert box["sequence_pending"] is True
    assert box["accepted"] is False
    assert box["source"] == "dinov3_ridge_within"


def test_preview_compaction_strips_duplicate_boxes_and_keeps_needed_keys(tmp_path, monkeypatch):
    photo = tmp_path / "a.jpg"
    photo.write_bytes(b"img")
    empty_photo = tmp_path / "b.jpg"
    empty_photo.write_bytes(b"img")

    raw_by_path = {
        str(photo.resolve()): {
            "检测框": [{"边界框": [1, 2, 3, 4], "物种": "fox", "置信度": 0.9}],
            "tracks": {"1": []},
            "detect_results": [],
            "objects": [],
            "names_map": {"0": "fox"},
            "video_reference": {"fps": 25},
            "all_classes": ["fox"],
            "all_confidences": [0.9],
            "物种名称": "fox",
            "拍摄时间": "10:00:00",
        },
        str(empty_photo.resolve()): {
            "检测框": [],
            "all_classes": ["empty"],
            "all_confidences": [0.1],
            "物种名称": "空",
        },
    }

    def fake_load_media_indexes(files, candidate_fn, **kwargs):
        return dict(raw_by_path), {}

    monkeypatch.setattr(preview_fast, "load_media_indexes", fake_load_media_indexes)
    from system.backend import annotation_review, false_positive

    monkeypatch.setattr(annotation_review, "review_snapshot", lambda: {})
    monkeypatch.setattr(
        false_positive,
        "annotate_records",
        lambda records, validated, review_history=None, **kw: records,
    )

    services = SimpleNamespace(
        _resolve_supported_inputs=lambda root, **kw: [photo.resolve(), empty_photo.resolve()],
        _candidate_detection_dbs_for_roots=lambda roots: [],
        _build_fast_metadata_item=lambda path: DetectionItem(
            filename=path.name,
            path=str(path),
            file_type="jpg",
        ),
        _apply_validation_state=lambda item, path_key, validation_index: item,
        _apply_detection_data=lambda item, data, review_history=None: item.model_copy(
            update={
                "detection_boxes": jm._normalize_detection_boxes(data, file_path=item.path),
                "detection_data": dict(data),
            }
        ),
    )

    fn = preview_fast.make_preview_media_items(services)
    assert getattr(fn, "_neri_compact_preview_supported", False) is True

    # Default stays uncompacted for direct callers.
    full_items = fn(str(tmp_path))
    assert "检测框" in full_items[0].detection_data
    assert "tracks" in full_items[0].detection_data

    # Compacted bulk preview strips duplicate payloads while preserving required keys.
    compact_items = fn(str(tmp_path), compact_detection_data=True)
    with_boxes, without_boxes = compact_items
    for removed in (
        "检测框",
        "tracks",
        "detect_results",
        "objects",
        "names_map",
        "video_reference",
        "all_classes",
        "all_confidences",
    ):
        assert removed not in with_boxes.detection_data
    assert with_boxes.detection_data["物种名称"] == "fox"
    assert with_boxes.detection_data["拍摄时间"] == "10:00:00"
    assert len(with_boxes.detection_boxes) == 1

    # sampledWithoutTarget keeps non-empty all_classes/all_confidences when boxes are empty.
    assert "检测框" not in without_boxes.detection_data
    assert without_boxes.detection_data["all_classes"] == ["empty"]
    assert without_boxes.detection_data["all_confidences"] == [0.1]


def test_job_manager_dehydrates_and_rehydrates_inactive_jobs(tmp_path, monkeypatch):
    state_json = tmp_path / "job_state.json"
    monkeypatch.setattr(jm, "job_state_path", lambda: state_json)
    manager = jm.ProcessingJobManager(max_workers=1)
    try:
        j1_results = [DetectionItem(filename="a.jpg", path="cam/a.jpg", file_type="jpg")]
        j2_results = [DetectionItem(filename="b.jpg", path="cam/b.jpg", file_type="jpg")]
        now = jm.utc_now()
        j1 = JobSummary(
            id="job1",
            state=JobState.COMPLETED,
            input_dir=str(tmp_path),
            created_at=now,
            updated_at=now,
            total=1,
            processed=1,
            results=j1_results,
        )
        j2 = JobSummary(
            id="job2",
            state=JobState.COMPLETED,
            input_dir=str(tmp_path),
            created_at=now,
            updated_at=now,
            total=1,
            processed=1,
            results=j2_results,
        )
        req = CreateJobRequest(input_dir=str(tmp_path), options=ProcessingOptions())
        with manager._lock:
            manager._jobs = {"job1": j1, "job2": j2}
            manager._job_requests = {"job1": req, "job2": req}
            manager._save_state_unlocked()
        with manager._lock:
            manager._touch_hydrated_unlocked("job1")
            manager._touch_hydrated_unlocked("job2")
            assert "job1" in manager._unloaded_job_ids
            assert manager._jobs["job1"].results == []
            assert "job2" not in manager._unloaded_job_ids
            assert manager._state_store._saved["job1"].results is None

        # Rehydrating job1 reloads its rows from SQLite and dehydrates job2.
        reloaded = manager.get_job("job1")
        assert [item.filename for item in reloaded.results] == ["a.jpg"]
        with manager._lock:
            assert "job1" not in manager._unloaded_job_ids
            assert "job2" in manager._unloaded_job_ids
            assert manager._jobs["job2"].results == []

        # Force idle expiry and verify pruning dehydrates job1 too.
        with manager._lock:
            manager._hydrated_order["job1"] = time.monotonic() - 1.0
        manager._prune_hydrated_jobs()
        with manager._lock:
            assert "job1" in manager._unloaded_job_ids
            assert manager._jobs["job1"].results == []
    finally:
        with manager._lock:
            manager._cancel_dehydrate_timer_unlocked()
        manager._executor.shutdown(wait=True)


def _persist_unloaded_terminal_jobs(state_json: Path, tmp_path: Path) -> None:
    now = jm.utc_now()
    jobs = {}
    for job_id, filename in (("job1", "a.jpg"), ("job2", "b.jpg")):
        item = DetectionItem(filename=filename, path=f"cam/{filename}", file_type="jpg")
        jobs[job_id] = JobSummary(
            id=job_id,
            state=JobState.COMPLETED,
            input_dir=str(tmp_path),
            created_at=now,
            updated_at=now,
            total=1,
            processed=1,
            results=[item],
        )
    JobStateStore(state_json).save(jobs, {})


def test_list_jobs_returns_all_unloaded_terminal_results_with_bounded_cache(
    tmp_path,
    monkeypatch,
):
    state_json = tmp_path / "job_state.json"
    monkeypatch.setattr(jm, "job_state_path", lambda: state_json)
    _persist_unloaded_terminal_jobs(state_json, tmp_path)
    manager = jm.ProcessingJobManager(max_workers=1)
    try:
        assert manager._unloaded_job_ids == {"job1", "job2"}
        listed = manager.list_jobs(include_results=True)
        by_id = {job.id: job for job in listed}
        assert [item.filename for item in by_id["job1"].results] == ["a.jpg"]
        assert [item.filename for item in by_id["job2"].results] == ["b.jpg"]
        with manager._lock:
            assert manager._MAX_HYDRATED_INACTIVE_JOBS == 1
            assert len(manager._hydrated_order) <= 1
            assert len(manager._unloaded_job_ids) >= 1
            unloaded_before_summary = set(manager._unloaded_job_ids)

        summaries = manager.list_jobs(include_results=False)
        assert all(summary.results == [] for summary in summaries)
        with manager._lock:
            assert manager._unloaded_job_ids == unloaded_before_summary
            assert len(manager._hydrated_order) <= 1
    finally:
        with manager._lock:
            manager._cancel_dehydrate_timer_unlocked()
        manager._executor.shutdown(wait=True)


def test_get_job_survives_eviction_during_snapshot_normalization(
    tmp_path,
    monkeypatch,
):
    state_json = tmp_path / "job_state.json"
    monkeypatch.setattr(jm, "job_state_path", lambda: state_json)
    _persist_unloaded_terminal_jobs(state_json, tmp_path)
    manager = jm.ProcessingJobManager(max_workers=1)
    original_finalize = manager._finalize_job_snapshot
    hydrated_first = threading.Event()
    release_first = threading.Event()
    first_result = {}
    second_result = {}
    thread_errors = []

    def racing_finalize(job, *args, **kwargs):
        if job.id == "job1":
            hydrated_first.set()
            if not release_first.wait(timeout=5):
                raise TimeoutError("Timed out waiting for competing get_job")
        return original_finalize(job, *args, **kwargs)

    def read_first_job():
        try:
            first_result["job"] = manager.get_job("job1")
        except BaseException as exc:
            thread_errors.append(exc)

    monkeypatch.setattr(manager, "_finalize_job_snapshot", racing_finalize)
    reader = threading.Thread(target=read_first_job, daemon=True)
    try:
        reader.start()
        try:
            assert hydrated_first.wait(timeout=5)
            second_result["job"] = manager.get_job("job2")
            assert "job1" in manager._unloaded_job_ids
        finally:
            release_first.set()
            reader.join(timeout=5)
        assert not reader.is_alive()
        assert not thread_errors
        assert [item.filename for item in first_result["job"].results] == ["a.jpg"]
        assert [item.filename for item in second_result["job"].results] == ["b.jpg"]
        with manager._lock:
            assert len(manager._hydrated_order) <= manager._MAX_HYDRATED_INACTIVE_JOBS
    finally:
        with manager._lock:
            manager._cancel_dehydrate_timer_unlocked()
        manager._executor.shutdown(wait=True)


def test_job_state_store_forget_results_clears_saved_and_hydrated(tmp_path):
    store = JobStateStore(tmp_path / "jobs.json")
    items = [DetectionItem(filename="a.jpg", path="a.jpg", file_type="jpg")]
    job = JobSummary(
        id="j1",
        state=JobState.COMPLETED,
        input_dir=str(tmp_path),
        created_at="now",
        updated_at="now",
        results=items,
    )
    store.remember({"j1": job}, {})
    store.remember_results("j1", items)
    store.forget_results("j1")
    assert "j1" not in store._hydrated
    assert store._saved["j1"].results is None


def test_tensorrt_video_engine_breaks_reference_cycle(monkeypatch):
    from system.dinov3 import tensorrt_video

    fake_torch = SimpleNamespace(cat=lambda outs, dim: outs[0])

    class FakeYOLO:
        def __init__(self, path, task="detect"):
            self.predictor = SimpleNamespace(results=[1], batch=2, dataset=3, model=object())

    class FakePredictor:
        pass

    class FakeUltralytics:
        YOLO = FakeYOLO

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "ultralytics", FakeUltralytics)
    monkeypatch.setitem(
        sys.modules,
        "ultralytics.models.yolo.detect.predict",
        SimpleNamespace(DetectionPredictor=FakePredictor),
    )
    monkeypatch.setitem(
        sys.modules,
        "ultralytics.utils.torch_utils",
        SimpleNamespace(scale_img=lambda im, ratio, gs=32: im),
    )

    original = SimpleNamespace(model=SimpleNamespace(stride=np.array([32])))
    engine = tensorrt_video._Engine("dummy.engine", original, "v1")
    engine_ref = weakref.ref(engine)
    predictor_ref = weakref.ref(engine.predictor_class)
    assert engine._original_model is original.model
    engine.close()
    assert engine._original_model is None
    assert engine.yolo is None
    assert engine.predictor_class is None
    del engine
    gc.collect()
    assert engine_ref() is None
    assert predictor_ref() is None


def test_preview_row_cache_prunes_records_after_separate_ttl(tmp_path):
    db = tmp_path / "preview.db"
    reader = preview_row_cache._Reader(
        conn=None,
        identity=(1, 2),
        records={"a.jpg": (b"d", b"p")},
        size=128,
        expires=time.monotonic() - 10,
        records_expires=time.monotonic() + 60,
    )
    preview_row_cache.clear()
    with preview_row_cache._lock:
        preview_row_cache._idle[db] = reader
    preview_row_cache._prune()
    with preview_row_cache._lock:
        assert db in preview_row_cache._idle
        assert reader.records

        reader.records_expires = time.monotonic() - 1
    preview_row_cache._prune()
    with preview_row_cache._lock:
        assert db not in preview_row_cache._idle
        assert reader.records == {}
        assert reader.size == 0
    preview_row_cache.clear()


def test_rejection_search_cache_bytes_close_and_idle_ttl(tmp_path):
    mm_path = tmp_path / "vecs.bin"
    mm = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(4, 8))
    mm[:] = 1.0
    mm.flush()
    del mm
    raw = np.memmap(mm_path, dtype=np.float32, mode="r", shape=(4, 8))
    meta = [
        {"bbox": [0.0, 0.0, 1.0, 1.0], "_legacy_id": f"obs-{i}"}
        for i in range(4)
    ]
    obs_ids = [f"dinov3:{i}" for i in range(4)]
    space = rejection_search._FeatureSpaceIndex(1, "id", 8, obs_ids, raw, meta)
    index = rejection_search._SearchIndex({(1, "id", 8): space}, 0)

    assert index.cache_bytes >= space.cache_bytes + 4 * 160
    assert index.mapped_bytes == 4 * 8 * 4

    rejection_search.clear_search_cache()
    with rejection_search._CACHE_LOCK:
        rejection_search._INDEX_CACHE["root"] = ((), index)
        rejection_search._INDEX_EXPIRES["root"] = time.monotonic() - 1.0
    rejection_search._prune_search_cache()
    with rejection_search._CACHE_LOCK:
        assert "root" not in rejection_search._INDEX_CACHE
        assert "root" not in rejection_search._INDEX_EXPIRES
    assert space.e_raw is None
    assert index.obs_to_location == {}
    assert index.obs_to_idx == {}
    assert index.legacy_ids == {}
    assert raw._mmap.closed


def test_observation_support_model_cache_is_lru_bounded(tmp_path, monkeypatch):
    from system.dinov3 import encoder as encoder_mod
    from system.dinov3 import model as model_mod

    paths = [tmp_path / f"m{i}.pt" for i in range(3)]
    for path in paths:
        path.write_bytes(b"weights")

    monkeypatch.setattr(encoder_mod, "asset_version", lambda path: (1, 1))
    monkeypatch.setattr(
        model_mod.DinoV3RidgeWithinModel,
        "load",
        classmethod(lambda cls, path: SimpleNamespace(name=path.name)),
    )
    monkeypatch.setattr(observation_support, "_build_centroids", lambda model: {})

    with observation_support._MODEL_CACHE_LOCK:
        observation_support._MODEL_CACHE.clear()
    try:
        observation_support._model_and_centroids(paths[0])
        observation_support._model_and_centroids(paths[1])
        # Touch m0 so m1 becomes LRU.
        observation_support._model_and_centroids(paths[0])
        observation_support._model_and_centroids(paths[2])
        with observation_support._MODEL_CACHE_LOCK:
            names = [Path(k[0]).name for k in observation_support._MODEL_CACHE]
        assert names == ["m0.pt", "m2.pt"]
    finally:
        with observation_support._MODEL_CACHE_LOCK:
            observation_support._MODEL_CACHE.clear()


def test_false_positive_jobs_timer_prunes_expired_terminal_jobs(monkeypatch):
    from system.backend import false_positive_review

    now = [100.0]
    manager = false_positive_jobs.FalsePositiveSearchJobs(
        terminal_ttl=0.05,
        clock=lambda: now[0],
    )
    try:
        monkeypatch.setattr(
            false_positive_review,
            "preview_review",
            lambda req, **kw: {"review_id": "r1"},
        )
        monkeypatch.setattr(
            false_positive_review,
            "discard_review",
            lambda review_id: None,
        )
        started = manager.start(SimpleNamespace(input_path="cam"))
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if manager.get(started["job_id"])["state"] == "done":
                break
            time.sleep(0.01)
        now[0] += 1.0
        # Wait for the scheduled timer itself to prune without calling get/start.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with manager._lock:
                if started["job_id"] not in manager._jobs:
                    break
            time.sleep(0.01)
        with manager._lock:
            assert started["job_id"] not in manager._jobs
    finally:
        manager.close()
