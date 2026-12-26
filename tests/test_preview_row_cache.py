import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event

import pytest

from system.backend import preview_fast, preview_row_cache as cache
from system.backend import preview_disk_cache as disk


@pytest.fixture
def camera(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_PREVIEW_INDEX_DIR", str(tmp_path / "index"))
    cache.clear()
    db = tmp_path / "detections.db"
    files = [tmp_path / f"{i:03}.jpg" for i in range(130)]
    with closing(sqlite3.connect(db)) as writer:
        writer.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA wal_autocheckpoint=0;
            CREATE TABLE detections(base_name TEXT PRIMARY KEY, image_filename TEXT,
                                    detection_json TEXT, updated_at INTEGER DEFAULT 1);
            CREATE INDEX idx_det_imgfile ON detections(image_filename);
            CREATE TABLE validation(image_filename TEXT PRIMARY KEY, is_validated INTEGER);
        """)
        writer.executemany("INSERT INTO detections VALUES(?,?,?,1)", [
            (p.stem, p.name, json.dumps({"boxes": [{"id": i}]}))
            for i, p in enumerate(files)
        ])
        writer.execute("INSERT INTO validation VALUES('000.jpg',1)")
        writer.commit()
        writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        try:
            yield db, writer, files
        finally:
            cache.clear()


def test_preview_tracks_real_manual_edits_and_undo(camera, monkeypatch):
    from system.backend import preview_service
    from system.backend.annotation_review import REVIEW_COMPLETE, REVIEW_PENDING
    from system.detection_db import upsert_media_batch

    db, _, files = camera
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(db.parent / "state"))
    for file in files:
        file.touch()
    photo = files[0]

    def preview():
        items = preview_service.preview_media_items(str(db.parent), defer_false_positives=True)
        return next(item for item in items if item.path == str(photo))

    assert preview().review_status == REVIEW_PENDING
    assert db in cache._idle
    manual = {"检测框": [{"物种": "fox", "置信度": .97, "边界框": [1, 1, 10, 10],
                       "feedback_status": "confirmed"}]}
    upsert_media_batch(str(db), [(photo.stem, photo.name, manual)], [(photo.name, True)])
    assert preview().review_status == REVIEW_COMPLETE
    hit = preview()
    assert hit.review_status == REVIEW_COMPLETE and hit.validated is True
    assert hit.detection_boxes[0]["species"] == "fox"
    upsert_media_batch(str(db), [(photo.stem, photo.name, {"检测框": []})], [],
                       validation_deletes=[photo.name])
    restored = preview()
    assert restored.review_status == REVIEW_PENDING and restored.validated is not True
    assert not restored.detection_boxes
    assert preview().detection_data == restored.detection_data


def test_clear_storage_and_disabled_cache_release_readers(camera, monkeypatch):
    from system.backend import debug_info

    db, _, files = camera
    monkeypatch.setattr(debug_info, "project_root", lambda: db.parent)
    monkeypatch.setattr(cache, "_limit_bytes", cache._limit_bytes)
    monkeypatch.setattr(cache, "_disk_limit", cache._disk_limit)
    _read(db, files)
    assert db in cache._idle
    debug_info.clear_debug_storage(clear_logs=False, clear_software_cache=True)
    assert not cache._idle and db.exists()
    _read(db, files)
    cache.configure({"preview_cache_max_mb": "0"})
    assert not cache._idle and not cache.enabled()
    assert len(_read(db, files)[0]) == len(files)
    assert not cache._idle


def _read(db, files, **options):
    return preview_fast.load_media_indexes(
        files, lambda *args, **kwargs: [db], reuse_detections=True, **options,
    )


@pytest.fixture
def indexed(camera, monkeypatch):
    if os.name != "nt":
        pytest.skip("Windows sequential preview index")
    db, writer, files = camera
    monkeypatch.setattr(disk, "_MIN_DB", 1)
    expected = _read(db, files)
    cache.clear()
    index, = (db.parent / "index").glob("*.nvi")
    return db, writer, files, index, expected


def test_disk_index_survives_restart_but_flags_remain_live(indexed, monkeypatch):
    db, writer, files, index, expected = indexed
    original = cache._checkout
    queries = []

    def trace(path):
        epoch, reader = original(path)
        reader.conn.set_trace_callback(queries.append)
        return epoch, reader

    monkeypatch.setattr(cache, "_checkout", trace)
    assert _read(db, files) == expected
    assert any("FROM validation" in sql for sql in queries)
    assert not any("detection_json" in sql for sql in queries)
    assert index.is_file()
    cache.clear()
    with writer:
        writer.execute("UPDATE validation SET is_validated=0")
        writer.execute("DELETE FROM detections WHERE image_filename='001.jpg'")
    records, flags = _read(db, files)
    assert flags[str(files[0])] is False and str(files[1]) not in records


def test_disk_index_checkpoint_scope_and_corruption(indexed):
    db, writer, files, index, expected = indexed
    for damaged in (b"", index.read_bytes()[:-1], index.read_bytes()[:-2] + b"xx"):
        index.write_bytes(damaged)
        assert _read(db, files) == expected
        cache.clear()
    assert str(files[0]) not in _read(db, files[1:])[0]
    cache.clear()
    assert _read(db, files) == expected
    cache.clear()
    old = db.stat()
    with writer:
        writer.execute("UPDATE detections SET detection_json=replace(detection_json, '0', '9') "
                       "WHERE image_filename='000.jpg'")
    writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    os.utime(db, ns=(old.st_atime_ns, old.st_mtime_ns))
    assert _read(db, files)[0][str(files[0])]["boxes"][0]["id"] == 9


def test_disk_hit_discarded_on_concurrent_commit(indexed):
    db, writer, files, _, _ = indexed
    events = []

    def change(done, total):
        events.append(done)
        if done == 64:
            with writer:
                writer.execute("""UPDATE detections SET detection_json='{"fresh":true}'""")

    assert all(v == {"fresh": True} for v in _read(db, files, progress=change)[0].values())
    assert events == [0, 64, 128, 130]
    assert db not in cache._idle


def test_disk_index_not_published_when_cancelled_cleared_or_over_budget(indexed, monkeypatch):
    db, _, files, index, expected = indexed
    index.unlink()
    events = []
    with pytest.raises(RuntimeError, match="superseded"):
        _read(db, files, progress=lambda n, _: events.append(n), cancelled=lambda: 64 in events)
    assert not index.exists()
    assert _read(db, files, progress=lambda n, _: cache.clear() if n else None) == expected
    assert not index.exists()
    monkeypatch.setattr(cache, "_disk_limit", 100)
    assert _read(db, files) == expected
    assert not index.exists()


def test_index_worker_and_storage_failures_leave_live_results_intact(indexed, monkeypatch):
    db, _, files, index, expected = indexed
    index.unlink()

    def unavailable(*args, **kwargs):
        raise OSError("read-only cache")

    for module, attr in ((disk, "ThreadPoolExecutor"), (disk.tempfile, "NamedTemporaryFile")):
        with monkeypatch.context() as patch:
            patch.setattr(module, attr, unavailable)
            assert _read(db, files) == expected
        cache.clear()
        assert not index.exists()


def test_disabling_persistence_trims_only_owned_indexes(indexed, monkeypatch):
    _, _, _, index, _ = indexed
    monkeypatch.setattr(cache, "_limit_bytes", cache._limit_bytes)
    monkeypatch.setattr(cache, "_disk_limit", cache._disk_limit)
    other = index.with_name("unrelated.nvi")
    other.write_bytes(b"data")
    cache.configure({"preview_cache_max_mb": 0})
    assert not index.exists() and other.read_bytes() == b"data"


def test_concurrent_reader_budget_keeps_results_complete(camera, monkeypatch):
    db, _, files = camera
    expected = _read(db, files)
    monkeypatch.setattr(cache, "_limit_bytes", cache._idle[db].size)
    paused, resume = Event(), Event()

    def pause(done, total):
        if done == 64:
            paused.set()
            assert resume.wait(10)

    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(_read, db, files, progress=pause)
        try:
            assert paused.wait(10)
            assert _read(db, files) == expected
            assert db not in cache._idle
        finally:
            resume.set()
        assert first.result(timeout=10) == expected
    assert not cache._active
    assert _read(db, files) == expected


def test_large_json_decoder_matches_legacy_and_falls_back(monkeypatch):
    data = {"物种": "赤狐", "scores": [0.15277123456789, 0.0, 1e-8] * 300}
    raw = json.dumps(data, ensure_ascii=False)
    assert cache._decode(raw, None)[0] == data
    assert cache._decode(raw[:-1], None) == (None, None)
    monkeypatch.setattr(cache, "_fast_json", None)
    assert cache._decode(raw, None)[0] == data


def test_reuse_reads_flags_live_loads_only_new_names_and_isolates_edits(camera):
    db, _, files = camera
    first = str(files[0])
    records, flags = _read(db, files[:-1])
    assert flags == {first: True}
    records[first]["boxes"][0]["id"] = -1
    statements = []
    cache._idle[db].conn.set_trace_callback(statements.append)
    records, flags = _read(db, files[:-1])
    assert records[first]["boxes"][0]["id"] == 0
    assert any("FROM validation" in sql for sql in statements)
    assert not any("FROM detections" in sql for sql in statements)
    records, _ = _read(db, files)
    assert len(records) == 130
    query, = [sql for sql in statements if "FROM detections" in sql]
    assert files[-1].name in query and files[0].name not in query


def test_external_wal_commit_undo_delete_and_negative_cache(camera):
    db, writer, files = camera
    key = str(files[0])
    _read(db, files)
    before = db.stat()
    with writer:
        writer.execute("""UPDATE detections SET detection_json='{"boxes":[{"id":9}]}'
                          WHERE image_filename='000.jpg'""")
        writer.execute("UPDATE validation SET is_validated=0")
    assert db.stat().st_mtime_ns == before.st_mtime_ns
    records, flags = _read(db, files)
    assert records[key]["boxes"][0]["id"] == 9 and flags[key] is False
    with writer:
        writer.execute("DELETE FROM validation")
    assert not _read(db, files)[1]
    with writer:
        writer.execute("DELETE FROM detections WHERE image_filename='000.jpg'")
    assert key not in _read(db, files)[0]
    with writer:
        writer.execute("""INSERT INTO detections VALUES('000','000.jpg','{"new":true}',1)""")
    assert _read(db, files)[0][key] == {"new": True}


def test_changed_sqlite_version_decodes_only_rows_with_new_content(camera, monkeypatch):
    db, writer, files = camera
    _read(db, files)
    decoded = []
    loads = json.loads

    def trace(raw):
        decoded.append(raw)
        return loads(raw)

    monkeypatch.setattr(cache.json, "loads", trace)
    with writer:
        writer.execute("UPDATE validation SET is_validated=0")
    assert _read(db, files)[1][str(files[0])] is False
    assert not decoded
    with writer:
        writer.execute("""UPDATE detections SET detection_json='{"edited":true}'
                          WHERE image_filename='000.jpg'""")
    assert _read(db, files)[0][str(files[0])] == {"edited": True}
    assert decoded == ['{"edited":true}']


def test_concurrent_scan_and_clear_do_not_republish_old_reader(camera):
    db, writer, files = camera
    _read(db, files)
    paused, resume = Event(), Event()

    def pause(done, total):
        if done == 64:
            paused.set()
            assert resume.wait(10)

    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(_read, db, files, progress=pause)
        try:
            assert paused.wait(10)
            with writer:
                writer.execute("UPDATE validation SET is_validated=0")
            fresh = _read(db, files)
            assert fresh[1][str(files[0])] is False
            cache.clear()
        finally:
            resume.set()
        assert first.result(timeout=10) == fresh
    assert not cache._idle


def test_commit_while_decoding_discards_old_snapshot_and_progress_is_monotonic(camera):
    db, writer, files = camera
    events = []

    def progress(done, total):
        events.append(done)
        if done == 64:
            with writer:
                writer.execute("""UPDATE detections SET detection_json='{"edited":true}'""")
                writer.execute("UPDATE validation SET is_validated=0")

    records, flags = _read(db, files, progress=progress)
    assert events == [0, 64, 128, 130]
    assert all(record == {"edited": True} for record in records.values())
    assert flags == {str(files[0]): False}
    assert db not in cache._idle


def test_cancel_during_decode_does_not_publish_partial_or_revive_cleared_reader(camera):
    db, _, files = camera
    events = []
    with pytest.raises(RuntimeError, match="superseded"):
        _read(db, files, progress=lambda n, _: events.append(n),
              cancelled=lambda: 64 in events)
    assert events == [0, 64] and db not in cache._idle
    _read(db, files, progress=lambda n, _: cache.clear() if n else None)
    assert db not in cache._idle


def test_expiry_identity_change_and_memory_bound(camera, monkeypatch):
    db, _, files = camera
    _read(db, files)
    previous = cache._idle[db]
    previous.identity = (0, 0)
    _read(db, files)
    assert cache._idle[db] is not previous
    previous = cache._idle[db]
    previous.expires = 0
    _read(db, files)
    assert cache._idle[db] is not previous
    monkeypatch.setattr(cache, "_limit_bytes", 100)
    assert len(_read(db, files)[0]) == len(files)
    assert db not in cache._idle


def test_expired_connection_rechecks_source_before_reusing_content(camera, monkeypatch):
    db, writer, files = camera
    _read(db, files)
    reader = cache._idle[db]
    reader.close()
    with writer:
        writer.execute("""UPDATE detections SET detection_json='{"different":1}'
                          WHERE image_filename='000.jpg'""")
        writer.execute("UPDATE validation SET is_validated=0")
    original = json.loads
    decoded = []

    def loads(raw):
        decoded.append(raw)
        return original(raw)

    monkeypatch.setattr(cache.json, "loads", loads)
    records, flags = _read(db, files)
    assert decoded == ['{"different":1}']
    assert records[str(files[0])] == {"different": 1}
    assert flags[str(files[0])] is False


def test_multi_db_priority_and_incomplete_schema_use_original_path(camera):
    db, writer, files = camera
    _read(db, files)
    with writer:
        writer.execute("DROP TABLE validation")
    records, flags = _read(db, files)
    assert len(records) == len(files) and flags == {} and db not in cache._idle
    second = db.with_name("other.db")
    with closing(sqlite3.connect(second)) as other:
        other.executescript("""
            CREATE TABLE validation(image_filename TEXT PRIMARY KEY, is_validated INTEGER);
            INSERT INTO validation VALUES('000.jpg', 0);
        """)
    records, flags = preview_fast.load_media_indexes(
        files, lambda *args, **kwargs: [db, second], reuse_detections=True,
    )
    assert len(records) == len(files) and flags == {str(files[0]): False}
    assert not cache._idle
