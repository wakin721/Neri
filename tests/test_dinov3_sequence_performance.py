"""Equivalence and persistence guarantees for sequence aggregation optimizations."""
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import os
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from system import detection_db
from system.backend.job_state_store import JobStateStore
from system.backend.models import DetectionItem, JobState, JobSummary
from system.dinov3 import context
from system.dinov3 import processor
from system.dinov3.classifier import DinoV3Prediction
from system.dinov3.job_cache import DinoV3JobCache, file_stamp
from system.dinov3.processor import (
    DinoV3CropCollector, DinoV3CropRecord, _rejection_event_groups, read_image_with_digest,
)


def _scan_history(index, query):
    """Original exhaustive protocol, kept independent of the range index."""
    config = index.config
    when = index.times[query]
    if when is None or config.max_history == 0:
        return []
    camera, sequence = index.cameras[query], index.sequences[query]
    visible = [i for i in index._by_camera.get(camera, [])
               if when - config.days * 86400 <= index.times[i] < when]
    seen = set(index.identities[query])
    selected = []
    short_limit = min(config.short_term, config.max_history)
    if short_limit:
        for i in reversed(visible):
            if index.sequences[i] == sequence and seen.isdisjoint(index.identities[i]):
                selected.append(i)
                seen.update(index.identities[i])
                if len(selected) == short_limit:
                    break
    groups = {}
    for i in visible:
        if index.sequences[i] != sequence and index.identities[query].isdisjoint(index.identities[i]):
            groups.setdefault(index.sequences[i], []).append(i)
    ordered = sorted(groups, key=lambda seq: index._sequence_ranks[camera, seq])
    for seq in ordered:
        if len(selected) == config.max_history:
            break
        candidates = [i for i in groups[seq] if seen.isdisjoint(index.identities[i])]
        if candidates:
            row = min(candidates, key=lambda i: (index._ranks[i], i))
            selected.append(row)
            seen.update(index.identities[row])
    return selected


@pytest.mark.parametrize("short,max_history", [(0, 0), (0, 8), (3, 8), (9, 5)])
@pytest.mark.parametrize("rank_ties", [False, True])
@pytest.mark.parametrize("days", [0.1, 7.0])
def test_index_matches_exhaustive_history(monkeypatch, short, max_history, rank_ties, days):
    rng = np.random.default_rng(15112026)
    records = [dict(camera_id=f"camera-{rng.integers(3)}", seq_id=f"event-{rng.integers(7)}",
                    datetime=None if i % 17 == 0 else 1700000000 + int(rng.integers(20)) * 86400,
                    content_hash=f"hash-{rng.integers(20)}", path=f"path-{rng.integers(30)}")
               for i in range(150)]
    if rank_ties:
        monkeypatch.setattr(context.FastCausalHistoryIndex, "_rank", lambda *args: b"tie")
    config = context.HistoryConfig(days=days, max_history=max_history, short_term=short)
    # Duplicated candidate indices, missing times and queries outside the
    # candidate pool must retain the same behavior as exhaustive selection.
    index = context.FastCausalHistoryIndex(records, config, candidate_indices=list(range(0, 150, 2)) * 2)
    expected = np.full((150, max_history), -1, dtype=np.int64)
    for query in range(150):
        rows = _scan_history(index, query)
        expected[query, :len(rows)] = rows
    np.testing.assert_array_equal(index.build().indices, expected)
    queries = [149, 2, 50, 2]
    np.testing.assert_array_equal(index.build(queries).indices, expected[queries])


def test_history_adaptation_preserves_raw_vector_pooling():
    rng = np.random.default_rng(15)
    raw = rng.normal(size=(18, 24)).astype(np.float32) * np.arange(1, 19, dtype=np.float32)[:, None]
    raw[3] = 0
    queries = [15, 8, 12, 1]
    history = np.array([[0, 1, 3, -1], [5, 6, -1, -1], [-1, -1, -1, -1], [0, 3, 9, 10]])
    expected = raw[queries].copy()
    for row, query in enumerate(queries):
        candidates = history[row][history[row] >= 0]
        if not len(candidates):
            continue
        h = raw[candidates]
        logits = context.unit(h) @ context.unit(raw[query]) / 0.1
        weights = np.exp(logits - logits.max())
        weights /= weights.sum()
        expected[row] = context.unit(0.9 * raw[query] + 0.1 * (weights @ h))
    actual = context.adapt_with_history(raw, history, queries, chunk_size=2)
    np.testing.assert_allclose(actual, expected, atol=2e-7)


def test_grouping_never_formats_feature_arrays_and_does_not_mutate_inputs(monkeypatch):
    class Feature(np.ndarray):
        def __str__(self):
            raise AssertionError("a feature vector is not a text field")

    feature = np.ones(768, dtype=np.float32).view(Feature)
    records = [dict(camera_id="camera", path=f"{i}.jpg", raw_embedding=feature,
                    date_taken=1700000000 + i) for i in range(4)]
    original_extract = context._extract_unit_embedding
    calls = []

    def extract(record):
        calls.append(record["path"])
        return original_extract(record)

    monkeypatch.setattr(context, "_extract_unit_embedding", extract)
    grouped = context.group_job_events(records)
    assert len({r["track_id"] for r in grouped}) == 1
    assert len(calls) == len(records)
    assert all("datetime" not in record and "track_id" not in record for record in records)


@pytest.mark.parametrize("nested", [False, True])
def test_rejection_group_reuse_matches_directory_regrouping(tmp_path, nested):
    records = []
    for i in range(8):
        folder = tmp_path / "site" / (f"camera-{i % 2}" if nested else "camera")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{i}.jpg"
        records.append(dict(path=str(path), camera_id=context.camera_id_for_path(path, tmp_path),
                            date_taken=None if i == 7 else 1700000000 + i * 900,
                            box_index=0, raw_embedding=np.ones(16, dtype=np.float32)))
    original = context.group_job_events(records)
    expected = context.group_job_events([{**r, "camera_id": context.camera_id_for_path(r["path"])} for r in records])
    actual = _rejection_event_groups(original)
    fields = ("camera_id", "path", "event_id", "track_id", "sequence_id", "datetime")
    key = lambda rows: sorted(tuple(row[f] for f in fields) for row in rows)
    assert key(actual) == key(expected)


def test_decode_digest_survives_checkpoint_and_invalidates_on_change(monkeypatch, tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "image.png"
    pixels = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
    path.write_bytes(cv2.imencode(".png", pixels)[1].tobytes())
    collector = DinoV3CropCollector()
    np.testing.assert_array_equal(read_image_with_digest(path, collector), cv2.imread(str(path)))
    encoded = path.read_bytes()
    digest = hashlib.sha256(encoded).hexdigest()
    collector.record_crop(DinoV3CropRecord(str(path), 0, (1, 2, 10, 12), .9, np.ones(16, np.float32)))
    item = DetectionItem(filename=path.name, path=str(path), file_type="image",
                         detection_data={"detection_completed": True, "detection_box_indices": [0]})
    cache = DinoV3JobCache(tmp_path / "state.json", "job", {})
    hashed = []

    def record_hash(source):
        hashed.append(source)
        return hashlib.sha256(source)

    def no_reread(*args):
        raise AssertionError("cached source bytes must not be read again")

    with monkeypatch.context() as patch:
        patch.setattr(processor, "hashlib", SimpleNamespace(sha256=record_hash))
        patch.setattr(processor, "_hash_image_file", no_reread)
        patch.setattr(processor, "_image_file_digest", no_reread)
        cache.save_batch([item], collector, {str(path): file_stamp(path)})
        assert collector.image_digest(path) == digest
        assert hashed == [encoded]
        assert collector.pop_photo_source(path)[0] is hashed[0]
        restored = DinoV3CropCollector()
        assert len(cache.restore([path], restored)) == 1
        assert restored.image_digest(path) == digest
        predictions = [DinoV3Prediction("deer", True, "deer", 1.0, .1, np.ones(16), (), .8, .7)]
        classifier = SimpleNamespace(backend="dinov3", display_name="Neri1.2preview",
                                     classify_features=lambda *a, **kw: predictions)
        detector = SimpleNamespace(dinov3_classifier=classifier, _dinov3_collector=restored)
        finished = processor.finalize_photo_job(detector, [item], tmp_path)
        assert finished[0].detection_data["sequence_completed"] is True
        assert hashed == [encoded]

    cache.restore([path], restored)
    # Crop retries must not discard fingerprints obtained by preloading.
    restored.discard_paths([path])
    assert restored.image_digest(path) == digest
    path.write_bytes(b"changed source file")
    assert restored.image_digest(path) is None
    restored.clear()
    assert not restored._image_digests


def test_checkpoint_hashes_only_selected_sources_in_parallel_once(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Lock, get_ident

    collector = DinoV3CropCollector()
    cache = DinoV3JobCache(tmp_path / "state.json", "parallel", {})
    paths = [tmp_path / f"frame-{i}.jpg" for i in range(5)]
    items = []
    for idx, path in enumerate(paths):
        encoded = bytes([idx + 1]) * (256 * 1024)
        path.write_bytes(encoded)
        collector.record_photo_source(path, encoded, processor._photo_file_version(path.stat()))
        if idx < 4:
            collector.record_crop(DinoV3CropRecord(
                str(path), 0, (0, 0, 9, 12), .9, np.ones(16, np.float32),
            ))
        items.append(DetectionItem(
            path=str(path), filename=path.name, file_type="image",
            detection_data={"detection_completed": True, "detection_box_indices": [0] if idx < 4 else []},
        ))
    calls = []
    gate = Barrier(2, timeout=5)
    lock = Lock()

    def hash_once(raw):
        with lock:
            calls.append((raw[0], get_ident()))
            wait = len(calls) <= 2
        if wait:
            gate.wait()
        return hashlib.sha256(raw)

    with ThreadPoolExecutor(max_workers=2) as pool:
        monkeypatch.setattr(processor, "_PHOTO_HASH_POOL", pool)
        monkeypatch.setattr(processor, "hashlib", SimpleNamespace(sha256=hash_once))
        stamps = {str(p): file_stamp(p) for p in paths}
        cache.save_batch(items, collector, stamps)
        cache.save_batch(items, collector, stamps)
        assert sorted(code for code, _ in calls) == [1, 2, 3, 4]
        assert len({tid for _, tid in calls}) == 2
        for p in paths[:4]:
            assert collector.image_digest(p) == hashlib.sha256(p.read_bytes()).hexdigest()
    assert len(calls) == 4


def test_parallel_digest_does_not_certify_a_new_source(tmp_path, monkeypatch):
    from threading import Event

    collector = DinoV3CropCollector()
    changed_source = Event()
    paths = [tmp_path / f"{i}.jpg" for i in range(2)]
    for i, path in enumerate(paths):
        data = bytes([i + 1]) * (256 * 1024)
        path.write_bytes(data)
        collector.record_photo_source(path, data, processor._photo_file_version(path.stat()))

    def replace_during_hash(raw):
        if raw[0] == 1:
            path = paths[0]
            changed = b"new image"
            path.write_bytes(changed)
            collector.record_photo_source(path, changed, processor._photo_file_version(path.stat()))
            changed_source.set()
        return hashlib.sha256(raw)

    monkeypatch.setattr(processor, "hashlib", SimpleNamespace(sha256=replace_during_hash))
    collector.prepare_photo_digests(paths + paths)
    assert changed_source.wait(5)
    assert collector.image_digest(paths[0]) == hashlib.sha256(b"new image").hexdigest()
    assert collector.image_digest(paths[1]) == hashlib.sha256(paths[1].read_bytes()).hexdigest()


def test_selected_hashes_start_before_persistence_and_are_discarded_on_clear(tmp_path, monkeypatch):
    from threading import Event

    path = tmp_path / "large.jpg"
    payload = b"z" * 128_000
    path.write_bytes(payload)
    collector = DinoV3CropCollector()
    collector.record_photo_source(path, payload, processor._photo_file_version(path.stat()))
    started, release, finished = Event(), Event(), Event()

    def delayed_hash(raw):
        started.set()
        try:
            assert release.wait(5)
            return hashlib.sha256(raw)
        finally:
            finished.set()

    monkeypatch.setattr(processor, "_compressed_digest", delayed_hash)
    try:
        collector.prepare_photo_digests([path])
        assert started.wait(5) and not finished.is_set()
        collector.clear()
    finally:
        release.set()
    assert finished.wait(5)
    assert not collector.has_photo_identity(path)
    assert collector.image_digest(path) is None


def test_prepare_photo_digests_submits_small_sources_once(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "small.jpg"
    payload = b"s" * 20_000
    path.write_bytes(payload)
    collector = DinoV3CropCollector()
    collector.record_photo_source(path, payload, processor._photo_file_version(path.stat()))
    calls = []

    def digest(source):
        calls.append(source)
        return hashlib.sha256(source).hexdigest()

    monkeypatch.setattr(processor, "_compressed_digest", digest)
    with ThreadPoolExecutor(max_workers=1) as pool:
        monkeypatch.setattr(processor, "_PHOTO_HASH_POOL", pool)
        collector.prepare_photo_digests([path, str(path), path])
        assert collector.image_digest(path) == hashlib.sha256(payload).hexdigest()
    assert calls == [payload]
    assert collector._photo_source_bytes == len(payload)


def test_inflight_digest_bytes_stay_budgeted_until_tasks_release(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    monkeypatch.setattr(processor, "_PHOTO_SOURCE_BYTES_LIMIT", 200_000)
    collector = DinoV3CropCollector()
    paths = [tmp_path / f"inflight-{index}.jpg" for index in range(3)]
    payloads = [bytes([index + 1]) * 40_000 for index in range(3)]
    for path, payload in zip(paths, payloads):
        path.write_bytes(payload)
        collector.record_photo_source(path, payload, processor._photo_file_version(path.stat()))

    started, release = Event(), Event()

    def delayed_hash(source):
        if source == payloads[0]:
            started.set()
            assert release.wait(5)
        return hashlib.sha256(source).hexdigest()

    monkeypatch.setattr(processor, "_compressed_digest", delayed_hash)
    with ThreadPoolExecutor(max_workers=1) as pool:
        monkeypatch.setattr(processor, "_PHOTO_HASH_POOL", pool)
        collector.prepare_photo_digests(paths)
        assert started.wait(5)
        assert collector._photo_source_bytes == sum(map(len, payloads))
        assert not collector._photo_sources

        collector.release_photo_sources()
        assert collector._photo_source_bytes == len(payloads[0])
        assert not collector._photo_sources
        release.set()
    assert collector._photo_source_bytes == 0


def test_clear_keeps_running_digest_bytes_in_the_budget(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    monkeypatch.setattr(processor, "_PHOTO_SOURCE_BYTES_LIMIT", 200_000)
    collector = DinoV3CropCollector()
    paths = [tmp_path / f"clear-{index}.jpg" for index in range(3)]
    payloads = [bytes([index + 11]) * 40_000 for index in range(3)]
    for path, payload in zip(paths, payloads):
        path.write_bytes(payload)
        collector.record_photo_source(path, payload, processor._photo_file_version(path.stat()))

    started, release = Event(), Event()

    def delayed_hash(source):
        if source == payloads[0]:
            started.set()
            assert release.wait(5)
        return hashlib.sha256(source).hexdigest()

    monkeypatch.setattr(processor, "_compressed_digest", delayed_hash)
    with ThreadPoolExecutor(max_workers=1) as pool:
        monkeypatch.setattr(processor, "_PHOTO_HASH_POOL", pool)
        collector.prepare_photo_digests(paths)
        assert started.wait(5)
        collector.clear()
        assert collector._pending_digests == {}
        assert not collector.has_photo_identity(paths[0])
        assert collector._photo_source_bytes == len(payloads[0])

        monkeypatch.setattr(processor, "_PHOTO_SOURCE_BYTES_LIMIT", 100_000)
        overflow_path = tmp_path / "after-clear.jpg"
        overflow = b"o" * 80_000
        overflow_path.write_bytes(overflow)
        collector.record_photo_source(
            overflow_path, overflow, processor._photo_file_version(overflow_path.stat())
        )
        assert collector._photo_source_bytes == len(payloads[0])
        assert collector.image_digest(overflow_path) == hashlib.sha256(overflow).hexdigest()
        release.set()
    assert collector._photo_source_bytes == 0


def test_dino_crops_schedule_digests_before_encoding_only_for_boxed_images(monkeypatch):
    from system.dino.image_processor import ImageProcessor

    events = []
    collector = DinoV3CropCollector()
    monkeypatch.setattr(
        collector,
        "prepare_photo_digests",
        lambda paths: events.append(("prepare", tuple(paths))),
    )
    box = SimpleNamespace(conf=np.asarray(.9), xyxy=np.asarray([[1., 2., 10., 20.]]))
    encoder = SimpleNamespace(
        encode=lambda crops, **kwargs: (
            events.append(("encode",)),
            np.zeros((len(crops), 4), dtype=np.float32),
        )[1]
    )
    classifier = SimpleNamespace(
        backend="dinov3",
        uses_partzoom=False,
        uses_dual_evidence=False,
        encoder=encoder,
    )
    detector = ImageProcessor(None)
    detector.load_dino_classifier(classifier)
    detector._dinov3_collector = collector
    detector._dinov3_current_paths = ("boxed.jpg", "empty.jpg")
    detector._crop_single_box = lambda task: (task[0], task[1], task[3])
    detector._classify_dino_crops(
        [SimpleNamespace(boxes=[box]), SimpleNamespace(boxes=[])],
        [np.zeros((25, 25, 3), np.uint8), np.zeros((25, 25, 3), np.uint8)],
        defer_sequence=True,
    )
    assert events == [("prepare", ("boxed.jpg",)), ("encode",)]


def test_prefetch_keeps_inflight_bytes_and_hashes_overflow_without_reopening(monkeypatch, tmp_path):
    cv2 = pytest.importorskip("cv2")
    encoded = cv2.imencode(".png", np.zeros((16, 16, 3), dtype=np.uint8))[1].tobytes()
    first, second = (tmp_path / name for name in ("first.png", "second.png"))
    first.write_bytes(encoded)
    second.write_bytes(encoded)
    monkeypatch.setattr(processor, "_PHOTO_SOURCE_BYTES_LIMIT", len(encoded))
    streamed = []
    hash_file = processor._hash_image_file

    def trace_read(source):
        streamed.append(source.name)
        return hash_file(source)

    monkeypatch.setattr(processor, "_hash_image_file", trace_read)
    collector = DinoV3CropCollector()
    assert read_image_with_digest(first, collector) is not None
    assert read_image_with_digest(second, collector) is not None
    assert collector.pop_photo_source(second) is None
    assert collector._photo_source_bytes == len(encoded)
    assert streamed == []

    digest = hashlib.sha256(encoded).hexdigest()
    assert collector.image_digest(second) == digest
    assert collector.image_digest(first) == digest
    assert collector.image_digest(first) == digest
    assert streamed == []
    assert collector.pop_photo_source(first)[0] == encoded
    assert collector._photo_source_bytes == 0


def test_oversize_photo_digest_uses_original_buffer_and_checks_replacement(monkeypatch, tmp_path):
    cv2 = pytest.importorskip("cv2")
    photo = tmp_path / "oversize.png"
    encoded = cv2.imencode(".png", np.zeros((16, 16, 3), dtype=np.uint8))[1].tobytes()
    photo.write_bytes(encoded)
    monkeypatch.setattr(processor, "_PHOTO_SOURCE_BYTES_LIMIT", len(encoded) - 1)
    collector = DinoV3CropCollector()
    assert read_image_with_digest(photo, collector) is not None
    assert collector._photo_source_bytes == 0
    monkeypatch.setattr(processor, "_hash_image_file", lambda *_: pytest.fail("unexpected source reread"))
    assert collector.image_digest(photo) == hashlib.sha256(encoded).hexdigest()
    photo.write_bytes(b"changed")
    assert collector.image_digest(photo) is None


def test_replaced_photo_cannot_checkpoint_or_use_new_content_for_old_crops(monkeypatch, tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "photo.png"
    encoded = cv2.imencode(".png", np.zeros((16, 16, 3), dtype=np.uint8))[1].tobytes()
    path.write_bytes(encoded)
    collector = DinoV3CropCollector()
    # Exercise the reread path by making the original source too big to retain.
    monkeypatch.setattr(processor, "_PHOTO_SOURCE_BYTES_LIMIT", 1)
    assert read_image_with_digest(path, collector) is not None
    collector.record_crop(DinoV3CropRecord(str(path), 0, (1, 2, 10, 12), .9, np.ones(16, np.float32)))
    item = DetectionItem(filename=path.name, path=str(path), file_type="image",
                         detection_data={"detection_completed": True, "detection_box_indices": [0]})

    stamp = file_stamp(path)
    replacement = tmp_path / "replacement.png"
    replacement.write_bytes(b"x" + encoded[1:])
    os.utime(replacement, ns=(path.stat().st_atime_ns, stamp[1]))
    replacement.replace(path)
    assert file_stamp(path) == stamp
    assert collector.image_digest(path) is None

    cache = DinoV3JobCache(tmp_path / "state.json", "job", {})
    cache.save_batch([item], collector, {str(path): stamp})
    assert cache.restore([path], DinoV3CropCollector()) == []
    classifier = SimpleNamespace(backend="dinov3")
    detector = SimpleNamespace(dinov3_classifier=classifier, _dinov3_collector=collector)
    with pytest.raises(processor.DinoV3SequenceFinalizationError, match="无法验证照片源内容"):
        processor.finalize_photo_job(detector, [item], tmp_path)


def test_old_feature_cache_migrates_without_discarding_features(tmp_path):
    path = tmp_path / "image.jpg"
    path.write_bytes(b"fixture")
    collector = DinoV3CropCollector()
    collector.record_crop(DinoV3CropRecord(str(path), 0, (1, 2, 10, 12), .9, np.ones(16, np.float32)))
    item = DetectionItem(filename=path.name, path=str(path), file_type="image",
                         detection_data={"detection_completed": True, "detection_box_indices": [0]})
    cache = DinoV3JobCache(tmp_path / "state.json", "job", {})
    cache.save_batch([item], collector, {str(path): file_stamp(path)})
    with closing(sqlite3.connect(cache.path)) as conn, conn:
        conn.execute("ALTER TABLE photos DROP COLUMN content_digest")
    reopened = DinoV3JobCache(tmp_path / "state.json", "job", {})
    restored = DinoV3CropCollector()
    assert len(reopened.restore([path], restored)) == 1
    assert len(restored.get_crops_for_path(path)) == 1
    assert restored.image_digest(path) is None


def test_media_batch_uses_one_connection_and_rolls_back_both_tables(monkeypatch, tmp_path):
    database = str(tmp_path / "detections.db")
    detection_db.upsert_media_batch(database, [("a", "a.jpg", {"value": "old"})], [("a.jpg", True)])
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.execute("CREATE TRIGGER reject_validation BEFORE UPDATE ON validation "
                     "BEGIN SELECT RAISE(ABORT, 'simulated failure'); END")
    original_connect = sqlite3.connect
    connections = []

    def connect(*args, **kwargs):
        connections.append(args[0])
        return original_connect(*args, **kwargs)

    monkeypatch.setattr(detection_db.sqlite3, "connect", connect)
    with pytest.raises(sqlite3.IntegrityError, match="simulated failure"):
        detection_db.upsert_media_batch(database, [("a", "a.jpg", {"value": "new"})], [("a.jpg", False)])
    assert connections == [database]
    assert detection_db.get_detection(database, "a") == {"value": "old"}
    assert detection_db.get_all_validation(database) == {"a.jpg": True}


def test_job_corrections_update_only_changed_rows_and_trim_tail(tmp_path):
    now = datetime.now(timezone.utc).isoformat()
    store = JobStateStore(tmp_path / "state.json")
    items = [DetectionItem(filename=f"{i}.jpg", path=f"{i}.jpg", file_type="image") for i in range(3)]
    job = JobSummary(id="job", state=JobState.RUNNING, input_dir=str(tmp_path),
                     created_at=now, updated_at=now, results=items)
    store.save({"job": job}, {})
    with closing(sqlite3.connect(store.path)) as conn, conn:
        conn.execute("CREATE TABLE writes(kind TEXT, position INTEGER)")
        conn.execute("CREATE TRIGGER track_updates AFTER UPDATE ON results "
                     "BEGIN INSERT INTO writes VALUES('update', new.position); END")
        conn.execute("CREATE TRIGGER track_deletes AFTER DELETE ON results "
                     "BEGIN INSERT INTO writes VALUES('delete', old.position); END")
    replaced = [item.model_copy() for item in items]
    replaced[0] = replaced[0].model_copy(update={"species": ["corrected"]})
    job = job.model_copy(update={"results": replaced})
    store.save({"job": job}, {})
    with closing(sqlite3.connect(store.path)) as conn:
        assert conn.execute("SELECT * FROM writes").fetchall() == [("update", 0)]
    job = job.model_copy(update={"results": replaced[:1]})
    store.save({"job": job}, {})
    results = store.load()["jobs"]["job"]["results"]
    assert len(results) == 1 and results[0]["species"] == ["corrected"]
