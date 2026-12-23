from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing, contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from system.backend import job_manager
from system.detection_db import init_db, upsert_media_batch
from system.training import events as training_events
from system.training.events import TriggerEventResolver
from system.training.policy import contribution_payload


def save_camera_photo(path: Path, taken: datetime, *, mtime_ns: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    exif[36867] = taken.strftime("%Y:%m:%d %H:%M:%S")
    Image.new("RGB", (64, 48), "green").save(path, exif=exif)
    if mtime_ns is not None:
        os.utime(path, ns=(mtime_ns, mtime_ns))


def capture_payload(
    path: Path,
    taken: datetime,
    *,
    reliable: bool = True,
    date_taken: str | None = None,
    stamp: tuple[int, int] | None = None,
    identity: tuple[int, int, int, int, int] | list[int] | None = None,
) -> dict:
    info = path.stat()
    source_stamp = stamp if stamp is not None else (info.st_size, info.st_mtime_ns)
    source_identity = (
        list(identity)
        if identity is not None
        else list(training_events._file_identity(info))
    )
    return {
        "date_taken": date_taken if date_taken is not None else taken.isoformat(),
        "timestamp_source": "image:exif",
        "timestamp_reliable": reliable,
        "source_stamp": list(source_stamp),
        "source_identity": source_identity,
    }


def write_detection_rows(db_path: Path, rows: list[tuple[Path, dict | str]]) -> None:
    init_db(str(db_path))
    payloads = []
    raw_rows = []
    for path, data in rows:
        if isinstance(data, str):
            raw_rows.append((path.stem, path.name, data))
        else:
            payloads.append((path.stem, path.name, data))
    if payloads:
        upsert_media_batch(str(db_path), payloads, [])
    if raw_rows:
        with closing(sqlite3.connect(db_path)) as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO detections"
                "(base_name, image_filename, detection_json) VALUES (?, ?, ?)",
                raw_rows,
            )
            conn.commit()


@contextmanager
def trace_training_sql():
    real_connect = sqlite3.connect
    connections = []
    statements = []

    def traced_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        connections.append(conn)
        return conn

    with patch.object(training_events.sqlite3, "connect", traced_connect):
        yield connections, statements


def select_statements(statements: list[str]) -> list[str]:
    return [statement for statement in statements
            if statement.lstrip().upper().startswith(("SELECT", "WITH"))]


def event_keys(resolver: TriggerEventResolver, paths: list[Path]) -> list[str]:
    return [resolver.event_key(path, folder_key="camera-1") for path in paths]


class ExifOnlyResolver(TriggerEventResolver):
    def _detection_db_signature(self, db_path: Path):
        return None


def test_directory_db_reuse_matches_exif_events_with_one_select_and_no_exif(tmp_path):
    folder = tmp_path / "camera"
    start = datetime(2026, 9, 7, 12, 0, 0)
    offsets = (0, 8, 17, 30, 40, 55)
    photos = [folder / f"{index:03d}.jpg" for index in range(len(offsets))]
    for index, (path, offset) in enumerate(zip(photos, offsets)):
        save_camera_photo(
            path,
            start + timedelta(seconds=offset),
            mtime_ns=1_700_000_000_000_000_000 + index,
        )

    expected = event_keys(TriggerEventResolver(), photos)
    rows = []
    for index, (path, offset) in enumerate(zip(photos, offsets)):
        payload = {"capture_time": capture_payload(path, start + timedelta(seconds=offset))}
        if index == 0:
            payload["capture_time"]["date_taken"] = (
                start + timedelta(seconds=offset)
            ).isoformat() + "+08:00"
        rows.append((path, payload))
    write_detection_rows(folder / "detections.db", rows)

    resolver = TriggerEventResolver()
    with patch.object(
        TriggerEventResolver,
        "_capture_time",
        side_effect=AssertionError("trusted detection_db time should bypass EXIF"),
    ):
        with trace_training_sql() as (connections, statements):
            actual = event_keys(resolver, photos)
            repeated = event_keys(resolver, photos)

    assert actual == expected
    assert repeated == expected
    assert len(connections) == 1
    assert len(select_statements(statements)) == 1


def test_normal_desktop_image_batch_write_persists_time_and_hits_reuse(tmp_path):
    folder = tmp_path / "camera"
    start = datetime(2026, 9, 7, 12, 0, 0)
    photos = [folder / "001.jpg", folder / "002.jpg"]
    save_camera_photo(photos[0], start)
    save_camera_photo(photos[1], start + timedelta(seconds=5))
    expected = event_keys(TriggerEventResolver(), photos)

    class FakeBatcher:
        def detect(self, detector, paths, **kwargs):
            yield SimpleNamespace(
                start=0,
                end=len(paths),
                detections=[{} for _ in paths],
            )

    detector = SimpleNamespace(dinov3_classifier=None)
    request = SimpleNamespace(options=SimpleNamespace(
        selected_species_names=[],
        confidence=0.25,
        iou=0.5,
        use_fp16=False,
        use_augment=False,
        use_agnostic_nms=False,
        imgsz=640,
        confidence_priority="balanced",
    ))
    items = [job_manager._build_metadata_item(path) for path in photos]
    with patch.object(
        job_manager,
        "_apply_detection_data",
        lambda item, data: item.model_copy(update={"detection_data": data}),
    ):
        job_manager._detect_image_batch(
            detector,
            photos,
            items,
            request,
            folder,
            inference_batcher=FakeBatcher(),
        )

    db_path = folder / "detections.db"
    assert db_path.is_file()
    with closing(sqlite3.connect(db_path)) as conn:
        stored = {
            filename: json.loads(raw)
            for filename, raw in conn.execute(
                "SELECT image_filename, detection_json FROM detections"
            )
        }
    assert set(stored) == {"001.jpg", "002.jpg"}
    for path in photos:
        metadata = stored[path.name]["capture_time"]
        info = path.stat()
        assert metadata["timestamp_reliable"] is True
        assert metadata["timestamp_source"] == "image:exif"
        assert metadata["source_stamp"] == [info.st_size, info.st_mtime_ns]
        assert metadata["source_identity"] == list(
            training_events._file_identity(info)
        )

    with patch.object(
        TriggerEventResolver,
        "_capture_time",
        side_effect=AssertionError("desktop write should make DB reuse a real hit"),
    ):
        assert event_keys(TriggerEventResolver(), photos) == expected


def test_replaced_photo_cannot_inherit_metadata_from_before_inference(tmp_path):
    path = tmp_path / "frame.jpg"
    save_camera_photo(path, datetime(2026, 9, 7, 12), mtime_ns=1_700_000_000_000_000_000)
    old = job_manager._build_metadata_item(path)
    assert job_manager._trusted_image_capture_time(path, old) is not None
    save_camera_photo(path, datetime(2026, 9, 8, 12), mtime_ns=1_700_000_002_000_000_000)
    assert job_manager._trusted_image_capture_time(path, old) is None


def test_display_only_exif_dates_do_not_override_the_training_clock(tmp_path):
    for name, tags, expected in [
        ("nested", {0x8769: {36867: "2026:09:07 12:00:00"}}, None),
        ("other", {306: "2026:09:08 13:00:00", 0x8769: {36867: "2026:09:07 12:00:00"}},
         datetime(2026, 9, 8, 13)),
        ("day-first", {36867: "2026:22:09 12:00:00"}, None),
    ]:
        path = tmp_path / f"{name}.jpg"
        exif = Image.Exif()
        exif.update(tags)
        Image.new("RGB", (16, 16)).save(path, exif=exif)
        item = job_manager._build_metadata_item(path)
        assert item.date_taken
        assert TriggerEventResolver._capture_time(path) == expected
        assert job_manager._trusted_image_capture_time(path, item) is None
        assert "_event_source_stamp" not in item.model_dump()


def test_unstamped_record_with_same_second_update_falls_back(tmp_path):
    photo = tmp_path / "image.jpg"
    save_camera_photo(photo, datetime(2026, 9, 7, 12), mtime_ns=1_700_000_000_900_000_000)
    expected = event_keys(TriggerEventResolver(), [photo])
    db = tmp_path / "detections.db"
    write_detection_rows(db, [(photo, {"capture_time": {
        "timestamp_reliable": True, "date_taken": "2026-09-08T12:00:00",
    }})])
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE detections SET updated_at=1700000000")
    assert event_keys(TriggerEventResolver(), [photo]) == expected


def test_invalid_and_stale_db_rows_fall_back_to_exif(tmp_path):
    folder = tmp_path / "camera"
    start = datetime(2026, 9, 7, 12, 0, 0)
    photos = [folder / f"{index:03d}.jpg" for index in range(8)]
    for index, path in enumerate(photos):
        save_camera_photo(
            path,
            start + timedelta(seconds=index * 3),
            mtime_ns=1_700_000_000_000_000_000 + index,
        )
    expected = event_keys(TriggerEventResolver(), photos)

    valid = capture_payload(photos[0], start)
    unreliable = capture_payload(
        photos[1],
        start + timedelta(hours=1),
        reliable=False,
    )
    invalid_date = capture_payload(
        photos[2],
        start + timedelta(hours=1),
        date_taken="1900-01-01T00:00:00",
    )
    info = photos[3].stat()
    stale_identity = list(training_events._file_identity(info))
    stale_identity[1] -= 1
    stale_stamp = capture_payload(
        photos[3],
        start + timedelta(hours=1),
        identity=stale_identity,
    )
    no_stamp_stale_updated_at = {
        "date_taken": (start + timedelta(hours=2)).isoformat(),
        "timestamp_reliable": True,
    }
    no_stamp_fresh = {
        "date_taken": (start + timedelta(seconds=18)).isoformat(),
        "timestamp_reliable": True,
    }
    legacy_stamp_fresh = {
        "date_taken": (start + timedelta(hours=3)).isoformat(),
        "timestamp_reliable": True,
        "source_stamp": [photos[7].stat().st_size, photos[7].stat().st_mtime_ns],
    }
    write_detection_rows(
        folder / "detections.db",
        [
            (photos[0], {"capture_time": valid}),
            (photos[1], {"capture_time": unreliable}),
            (photos[2], {"capture_time": invalid_date}),
            (photos[3], {"capture_time": stale_stamp}),
            (photos[4], {"capture_time": no_stamp_stale_updated_at}),
            (photos[5], "{not-json"),
            (photos[6], {"capture_time": no_stamp_fresh}),
            (photos[7], {"capture_time": legacy_stamp_fresh}),
        ],
    )
    with closing(sqlite3.connect(folder / "detections.db")) as conn:
        conn.execute(
            "UPDATE detections SET updated_at=1 WHERE image_filename=?",
            (photos[4].name,),
        )
        conn.commit()

    resolver = TriggerEventResolver()
    with patch.object(
        TriggerEventResolver,
        "_capture_time",
        wraps=TriggerEventResolver._capture_time,
    ) as exif_spy:
        with trace_training_sql() as (connections, statements):
            actual = event_keys(resolver, photos)

    assert actual == expected
    # Only the complete matching identity hits the DB. Stale identity, legacy
    # size/time-only rows and invalid rows all fall back to EXIF.
    assert exif_spy.call_count == 7
    assert len(connections) == 1
    assert len(select_statements(statements)) == 1


def test_database_change_invalidates_directory_and_db_caches(tmp_path):
    folder = tmp_path / "camera"
    start = datetime(2026, 9, 7, 12, 0, 0)
    photos = [folder / "001.jpg", folder / "002.jpg"]
    for index, path in enumerate(photos):
        save_camera_photo(
            path,
            start + timedelta(seconds=index * 4),
            mtime_ns=1_700_000_000_000_000_000 + index,
        )
    db_path = folder / "detections.db"
    write_detection_rows(
        db_path,
        [
            (path, {"capture_time": capture_payload(path, start)})
            for path in photos
        ],
    )

    resolver = TriggerEventResolver()
    with trace_training_sql() as (connections, statements):
        first_keys = event_keys(resolver, photos)
        assert len(first_keys) == 2 and first_keys[0] == first_keys[1]
        assert len(connections) == 1
        assert len(select_statements(statements)) == 1

    write_detection_rows(
        db_path,
        [(
            photos[1],
            {"capture_time": capture_payload(
                photos[1],
                start + timedelta(seconds=30),
            )},
        )],
    )
    db_stat = db_path.stat()
    os.utime(db_path, ns=(db_stat.st_atime_ns, db_stat.st_mtime_ns + 1_000_000))
    with trace_training_sql() as (connections, statements):
        second_keys = event_keys(resolver, photos)

    assert second_keys[0] == first_keys[0]
    assert second_keys[1] != first_keys[1]
    assert len(connections) == 1
    assert len(select_statements(statements)) == 1


def test_source_file_change_invalidates_stale_db_time_and_cache(tmp_path):
    folder = tmp_path / "camera"
    path = folder / "001.jpg"
    start = datetime(2026, 9, 7, 12, 0, 0)
    old_mtime_ns = 1_700_000_000_000_000_000
    save_camera_photo(path, start, mtime_ns=old_mtime_ns)
    write_detection_rows(
        folder / "detections.db",
        [(path, {"capture_time": capture_payload(path, start)})],
    )

    resolver = TriggerEventResolver()
    with patch.object(
        TriggerEventResolver,
        "_capture_time",
        side_effect=AssertionError("initial DB record should hit"),
    ):
        initial_key = resolver.event_key(path, folder_key="camera-1")

    save_camera_photo(
        path,
        start + timedelta(seconds=30),
        mtime_ns=old_mtime_ns + 1_000_000_000,
    )
    with patch.object(
        TriggerEventResolver,
        "_capture_time",
        wraps=TriggerEventResolver._capture_time,
    ) as exif_spy:
        updated_key = resolver.event_key(path, folder_key="camera-1")

    assert updated_key != initial_key
    assert exif_spy.call_count == 1


def test_missing_detection_db_is_not_created_or_opened(tmp_path):
    folder = tmp_path / "camera"
    path = folder / "001.jpg"
    save_camera_photo(path, datetime(2026, 9, 7, 12, 0, 0))
    resolver = TriggerEventResolver()

    with patch.object(
        training_events.sqlite3,
        "connect",
        side_effect=AssertionError("missing detections.db must not be opened"),
    ):
        assert resolver.event_key(path, folder_key="camera-1")
    assert not (folder / "detections.db").exists()


def test_wal_shm_activity_does_not_break_warm_directory_cache(tmp_path):
    folder = tmp_path / "camera"
    start = datetime(2026, 9, 7, 12, 0, 0)
    photos = [folder / "001.jpg", folder / "002.jpg"]
    for index, path in enumerate(photos):
        save_camera_photo(path, start + timedelta(seconds=index * 4))

    db_path = folder / "detections.db"
    raw_connect = sqlite3.connect
    writer = raw_connect(db_path)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute(
            "CREATE TABLE detections ("
            "base_name TEXT PRIMARY KEY, "
            "image_filename TEXT NOT NULL, "
            "detection_json TEXT NOT NULL, "
            "updated_at INTEGER DEFAULT (strftime('%s','now')))"
        )
        for path in photos:
            info = path.stat()
            payload = {
                "capture_time": capture_payload(path, start),
            }
            payload["capture_time"]["source_stamp"] = [info.st_size, info.st_mtime_ns]
            writer.execute(
                "INSERT INTO detections(base_name, image_filename, detection_json) "
                "VALUES (?, ?, ?)",
                (path.stem, path.name, json.dumps(payload)),
            )
        writer.commit()

        resolver = TriggerEventResolver()
        with trace_training_sql() as (connections, statements):
            cold = event_keys(resolver, photos)
            assert len(cold) == 2 and cold[0] == cold[1]
            assert len(connections) == 1
            assert len(select_statements(statements)) == 1

            # A separate read connection and SHM timestamp change must not
            # invalidate the warm directory cache.
            with closing(raw_connect(f"{db_path.as_uri()}?mode=ro", uri=True)) as reader:
                assert reader.execute("SELECT COUNT(*) FROM detections").fetchone()[0] == 2
            shm_path = Path(f"{db_path}-shm")
            if shm_path.exists():
                shm_stat = shm_path.stat()
                os.utime(
                    shm_path,
                    ns=(shm_stat.st_atime_ns, shm_stat.st_mtime_ns + 1_000_000),
                )
            warm = event_keys(resolver, photos)
            assert warm == cold
            assert len(connections) == 1
            assert len(select_statements(statements)) == 1
    finally:
        writer.close()


def test_upload_payload_does_not_include_capture_metadata():
    payload = contribution_payload(
        {
            "物种名称": "棕脸鹟莺",
            "物种数量": "1",
            "检测框": [{
                "物种": "棕脸鹟莺",
                "边界框": [10, 5, 60, 30],
                "置信度": 0.9,
            }],
            "capture_time": {
                "date_taken": "2026-09-07T12:00:00",
                "timestamp_reliable": True,
                "source_stamp": [123, 456],
                "source_identity": [123, 456, 0, 7, 8],
            },
            "source_path": "C:/private/camera/001.jpg",
        }
    )
    encoded = json.dumps(payload, ensure_ascii=False)
    assert payload["species"] == ["棕脸鹟莺"]
    assert "capture_time" not in encoded
    assert "date_taken" not in encoded
    assert "source_stamp" not in encoded
    assert "source_identity" not in encoded
    assert "private" not in encoded


def test_file_identity_matches_photo_processor_version(tmp_path):
    from system.dinov3.processor import _photo_file_version

    photo = tmp_path / "photo.jpg"
    save_camera_photo(photo, datetime(2026, 9, 7, 12))
    info = photo.stat()
    assert training_events._file_identity(info) == _photo_file_version(info)


def test_same_stamp_atomic_replacement_falls_back_and_separates_events(tmp_path):
    folder = tmp_path / "camera"
    start = datetime(2026, 9, 7, 12, 0, 0)
    first, second = folder / "001.jpg", folder / "002.jpg"
    mtime_ns = 1_700_000_000_000_000_000
    save_camera_photo(first, start, mtime_ns=mtime_ns)
    save_camera_photo(second, start + timedelta(seconds=3), mtime_ns=mtime_ns)
    write_detection_rows(
        folder / "detections.db",
        [
            (first, {"capture_time": capture_payload(first, start)}),
            (
                second,
                {
                    "capture_time": capture_payload(
                        second,
                        start + timedelta(seconds=3),
                    )
                },
            ),
        ],
    )

    expected_old = event_keys(ExifOnlyResolver(), [first, second])
    resolver = TriggerEventResolver()
    with patch.object(
        TriggerEventResolver,
        "_capture_time",
        side_effect=AssertionError("initial DB identity should hit"),
    ):
        old_keys = event_keys(resolver, [first, second])
    assert old_keys == expected_old
    assert len(set(old_keys)) == 1

    old_stat = second.stat()
    replacement = folder / "replacement.jpg"
    save_camera_photo(
        replacement,
        start + timedelta(seconds=120),
        mtime_ns=old_stat.st_mtime_ns,
    )
    new_stat = replacement.stat()
    assert (new_stat.st_size, new_stat.st_mtime_ns) == (
        old_stat.st_size,
        old_stat.st_mtime_ns,
    )
    assert training_events._file_identity(new_stat) != training_events._file_identity(old_stat)
    replacement.replace(second)

    expected_new = event_keys(ExifOnlyResolver(), [first, second])
    assert len(set(expected_new)) == 2
    for candidate in (resolver, TriggerEventResolver()):
        with patch.object(
            TriggerEventResolver,
            "_capture_time",
            wraps=TriggerEventResolver._capture_time,
        ) as exif_spy:
            actual = event_keys(candidate, [first, second])
        assert actual == expected_new
        # The unchanged first photo still reuses its identity-matched DB time.
        assert exif_spy.call_count == 1


def test_cross_process_reopen_sees_identity_change_after_replacement(tmp_path):
    folder = tmp_path / "camera"
    start = datetime(2026, 9, 7, 12, 0, 0)
    first, second = folder / "001.jpg", folder / "002.jpg"
    mtime_ns = 1_700_000_000_000_000_000
    save_camera_photo(first, start, mtime_ns=mtime_ns)
    save_camera_photo(second, start + timedelta(seconds=3), mtime_ns=mtime_ns)
    write_detection_rows(
        folder / "detections.db",
        [
            (first, {"capture_time": capture_payload(first, start)}),
            (
                second,
                {
                    "capture_time": capture_payload(
                        second,
                        start + timedelta(seconds=3),
                    )
                },
            ),
        ],
    )
    root = Path(__file__).resolve().parents[1]
    code = (
        "import json,sys\n"
        "from pathlib import Path\n"
        "from system.training.events import TriggerEventResolver\n"
        "resolver = TriggerEventResolver()\n"
        "print(json.dumps([\n"
        "    resolver.event_key(Path(path), folder_key='camera-1')\n"
        "    for path in sys.argv[1:]\n"
        "]))\n"
    )

    def keys_in_fresh_process() -> list[str]:
        completed = subprocess.run(
            [sys.executable, "-B", "-c", code, str(first), str(second)],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(completed.stdout)

    assert len(set(keys_in_fresh_process())) == 1

    old_stat = second.stat()
    replacement = folder / "replacement.jpg"
    save_camera_photo(
        replacement,
        start + timedelta(minutes=2),
        mtime_ns=old_stat.st_mtime_ns,
    )
    replacement.replace(second)
    assert keys_in_fresh_process() == event_keys(ExifOnlyResolver(), [first, second])
    assert len(set(keys_in_fresh_process())) == 2


def test_incomplete_identity_records_always_fallback_to_exif(tmp_path):
    folder = tmp_path / "camera"
    start = datetime(2026, 9, 7, 12, 0, 0)
    photos = [folder / f"{index:03d}.jpg" for index in range(5)]
    for index, path in enumerate(photos):
        save_camera_photo(
            path,
            start + timedelta(seconds=index * 20),
            mtime_ns=1_700_000_000_000_000_000 + index,
        )
    expected = event_keys(ExifOnlyResolver(), photos)
    rows = []
    for index, path in enumerate(photos):
        info = path.stat()
        current = list(training_events._file_identity(info))
        future = (start + timedelta(hours=1, seconds=index)).isoformat()
        variants = [
            {
                "date_taken": future,
                "timestamp_reliable": True,
                "source_stamp": [info.st_size, info.st_mtime_ns],
            },
            {
                "date_taken": future,
                "timestamp_reliable": True,
                "source_identity": [current[0], current[1], current[2], current[3], 0],
            },
            {
                "date_taken": future,
                "timestamp_reliable": True,
                "source_identity": current[:4],
            },
            {
                "date_taken": future,
                "timestamp_reliable": True,
                "source_identity": [*current[:4], True],
            },
            {
                "date_taken": future,
                "timestamp_reliable": True,
                "source_identity": [current[0], current[1] - 1, *current[2:]],
            },
        ]
        rows.append((path, {"capture_time": variants[index]}))
    write_detection_rows(folder / "detections.db", rows)

    resolver = TriggerEventResolver()
    with patch.object(
        TriggerEventResolver,
        "_capture_time",
        wraps=TriggerEventResolver._capture_time,
    ) as exif_spy:
        actual = event_keys(resolver, photos)
    assert actual == expected
    assert exif_spy.call_count == len(photos)


def test_scandir_zero_inode_stat_still_uses_path_identity(tmp_path):
    folder = tmp_path / "camera"
    start = datetime(2026, 9, 7, 12, 0, 0)
    photos = [folder / "001.jpg", folder / "002.jpg"]
    for index, path in enumerate(photos):
        save_camera_photo(
            path,
            start + timedelta(seconds=index * 3),
            mtime_ns=1_700_000_000_000_000_000 + index,
        )
    write_detection_rows(
        folder / "detections.db",
        [
            (
                path,
                {
                    "capture_time": capture_payload(
                        path,
                        start + timedelta(seconds=index * 3),
                    )
                },
            )
            for index, path in enumerate(photos)
        ],
    )
    expected = event_keys(ExifOnlyResolver(), photos)
    real_scandir = os.scandir

    class ZeroInodeEntry:
        def __init__(self, entry):
            self._entry = entry
            self.name = entry.name
            self.path = entry.path

        def is_file(self):
            return self._entry.is_file()

        def is_symlink(self):
            return self._entry.is_symlink()

        def stat(self):
            info = self._entry.stat()
            return SimpleNamespace(
                st_mode=info.st_mode,
                st_size=info.st_size,
                st_mtime_ns=info.st_mtime_ns,
                st_ctime_ns=info.st_ctime_ns,
                st_dev=0,
                st_ino=0,
            )

    @contextmanager
    def zero_inode_scandir(path):
        with real_scandir(path) as entries:
            yield iter([ZeroInodeEntry(entry) for entry in entries])

    with (
        patch.object(training_events.os, "scandir", zero_inode_scandir),
        patch.object(
            TriggerEventResolver,
            "_capture_time",
            side_effect=AssertionError("path identity should recover from scandir"),
        ),
    ):
        assert event_keys(TriggerEventResolver(), photos) == expected


def test_batch_shares_probes_and_observes_wal_updates(tmp_path):
    folder = tmp_path / "camera"
    start = datetime(2026, 9, 7, 12, 0, 0)
    offsets = (0, 5, 30, 35)
    photos = [folder / f"{index:03d}.jpg" for index in range(len(offsets))]
    for index, (path, offset) in enumerate(zip(photos, offsets)):
        save_camera_photo(
            path,
            start + timedelta(seconds=offset),
            mtime_ns=1_700_000_000_000_000_000 + index,
        )
    db_path = folder / "detections.db"
    raw_connect = sqlite3.connect
    writer = raw_connect(db_path)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute(
            "CREATE TABLE detections ("
            "base_name TEXT PRIMARY KEY, "
            "image_filename TEXT NOT NULL, "
            "detection_json TEXT NOT NULL, "
            "updated_at INTEGER DEFAULT (strftime('%s','now')))"
        )
        for path, offset in zip(photos, offsets):
            payload = {
                "capture_time": capture_payload(
                    path,
                    start + timedelta(seconds=offset),
                )
            }
            writer.execute(
                "INSERT INTO detections(base_name, image_filename, detection_json) "
                "VALUES (?, ?, ?)",
                (path.stem, path.name, json.dumps(payload)),
            )
        writer.commit()

        class CountingResolver(TriggerEventResolver):
            def __init__(self) -> None:
                super().__init__()
                self.db_probes = 0

            def _detection_db_signature(self, db_path: Path):
                self.db_probes += 1
                return super()._detection_db_signature(db_path)

        resolver = CountingResolver()
        real_path_stat = Path.stat
        dir_stats = 0

        def counted_stat(self, *args, **kwargs):
            nonlocal dir_stats
            if self == folder:
                dir_stats += 1
            return real_path_stat(self, *args, **kwargs)

        with (
            patch.object(Path, "stat", counted_stat),
            trace_training_sql() as (connections, statements),
        ):
            with resolver.batch():
                first = event_keys(resolver, photos)
            assert len(set(first)) == 2
            assert resolver.db_probes == 1
            assert dir_stats == 1
            assert len(connections) == 1
            assert len(select_statements(statements)) == 1

            with resolver.batch():
                warm = event_keys(resolver, photos)
            assert warm == first
            assert resolver.db_probes == 2
            assert dir_stats == 2
            assert len(connections) == 1
            assert len(select_statements(statements)) == 1

            writer.execute(
                "UPDATE detections SET detection_json=? WHERE image_filename=?",
                (
                    json.dumps(
                        {
                            "capture_time": capture_payload(
                                photos[2],
                                start + timedelta(seconds=240),
                            )
                        }
                    ),
                    photos[2].name,
                ),
            )
            writer.commit()
            assert Path(f"{db_path}-wal").exists()

            # The very next batch observes the external WAL update without TTL.
            with resolver.batch():
                updated = event_keys(resolver, photos)
            assert resolver.db_probes == 3
            assert dir_stats == 3
            assert len(connections) == 2
            assert len(select_statements(statements)) == 2
            assert updated[0] == updated[1] == first[0]
            assert updated[2] != first[2]
            assert updated[3] != updated[2]

            resolver.invalidate()
            with resolver.batch():
                after_invalidate = event_keys(resolver, photos)
            assert after_invalidate == updated
            assert resolver.db_probes == 4
            assert dir_stats == 4
            assert len(connections) == 3
            assert len(select_statements(statements)) == 3
    finally:
        writer.close()
