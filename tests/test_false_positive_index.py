"""Camera search, cache invalidation and preview context on temporary media only."""
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import sqlite3
from threading import Barrier, Event

from PIL import Image
import pytest

from system.backend import false_positive_match as match
from system.backend import false_positive_review as review
from system.backend import false_positive_index as storage
from system.backend.dino_feedback_api import FalsePositiveReviewRequest
from system.backend.false_positive_jobs import SearchCancelled
from tests.test_false_positive_workflow import BASE, FP, camera, seed, select, snapshot, post
from tests.test_false_positive_jobs import wait_terminal, make_manager


def query(camera):
    return FalsePositiveReviewRequest(**seed(camera), scope="camera")


def collect(camera, **kwargs):
    response = review.preview_review(query(camera), **kwargs)
    review.discard_review(response["review_id"])
    return response["candidates"]


def update_record(db, name, edit):
    with closing(sqlite3.connect(db)) as conn, conn:
        (raw,) = conn.execute("SELECT detection_json FROM detections WHERE image_filename=?", (name,)).fetchone()
        data = json.loads(raw)
        edit(data)
        conn.execute("UPDATE detections SET detection_json=? WHERE image_filename=?", (json.dumps(data), name))


def delete_record(db, name):
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DELETE FROM detections WHERE image_filename=?", (name,))


def index_snapshot(directory):
    with storage.camera_index(directory) as index:
        metadata = index.conn.execute("SELECT * FROM metadata WHERE id=1").fetchall()
        state = index.conn.execute("SELECT * FROM index_state WHERE id=1").fetchall()
        bounds = index.conn.execute(
            "SELECT id,name,idx,x1,x2,y1,y2 FROM bounds ORDER BY id"
        ).fetchall()
        features = index.conn.execute(
            "SELECT name,idx,stamp FROM features ORDER BY name,idx"
        ).fetchall()
        files = index.conn.execute("SELECT * FROM files ORDER BY name").fetchall()
        return metadata, state, bounds, features, files


def capture_source(db, directory):
    return (
        storage.read_db_rows(db),
        storage.media_stamps(directory, lambda: None),
        storage.database_stamp(db),
    )


def test_read_db_rows_chunks_large_filename_sets_in_one_snapshot(tmp_path, monkeypatch):
    db = tmp_path / "detections.db"
    names = [f"{i:05}.jpg" for i in range(32767)]
    with closing(sqlite3.connect(db)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.executescript("""
            CREATE TABLE detections(image_filename TEXT PRIMARY KEY, detection_json TEXT);
            CREATE TABLE validation(image_filename TEXT PRIMARY KEY, is_validated INTEGER);
        """)
        writer.executemany("INSERT INTO detections VALUES(?, '{}')",
                           [(names[0],), (names[-1],), ("unrelated.jpg",)])
        writer.execute("INSERT INTO validation VALUES(?, 1)", (names[-1],))
        writer.commit()
        expected = storage.read_db_rows(db)
        expected.pop("unrelated.jpg")
        assert storage.read_db_rows(db, []) == {}

        original_hash = storage.record_hash

        def change_between_batches(raw, validated):
            if validated is None:
                writer.execute("UPDATE validation SET is_validated=0")
                writer.commit()
            return original_hash(raw, validated)

        monkeypatch.setattr(storage, "record_hash", change_between_batches)
        assert storage.read_db_rows(db, [*names, names[0]]) == expected
        assert writer.execute("SELECT is_validated FROM validation").fetchone() == (0,)


def test_cold_warm_and_direct_same_results_without_decoding_twice(camera, monkeypatch):
    _, directory, _, _, db = camera
    before = snapshot(db)
    progress = []
    cold = collect(camera, progress=lambda *args: progress.append(args))
    assert len(cold) == 6
    assert cold[0]["other_boxes"] == [dict(bbox=[215,95,295,175], species="中亚兔", auto_excluded=False)]
    assert not cold[0]["only_box"]
    assert next(row for row in cold if row["path"].endswith("img3.jpg"))["only_box"]
    assert [p[3] for p in progress] == sorted(p[3] for p in progress)
    assert "建立空间索引" in {p[0] for p in progress}
    assert not (directory / "false_positive_index").exists()
    match._visuals.clear()
    with monkeypatch.context() as patch:
        patch.setattr(match._MatchContext, "reduced_image", lambda *_: pytest.fail("unexpected decode"))
        patch.setattr(storage.CameraIndex, "build", lambda *_: pytest.fail("index rebuilt"))
        assert collect(camera) == cold
    monkeypatch.setattr(storage, "default_state_root", lambda: db)
    assert collect(camera) == cold
    assert snapshot(db) == before


def test_camera_refresh_after_annotation_geometry_and_file_changes(camera, monkeypatch):
    _, directory, _, rows, db = camera
    assert len(collect(camera)) == 6
    update_record(db, "img1.jpg", lambda d: d["检测框"][0].update(边界框=[8, 3, 18, 15]))
    assert all(not row["path"].endswith("img1.jpg") for row in collect(camera))
    update_record(db, "img2.jpg", lambda d: d["检测框"][0].update(feedback_status="confirmed"))
    assert all(not row["path"].endswith("img2.jpg") for row in collect(camera))
    # Do not serve a descriptor from the original image for an overwritten file.
    Image.new("RGB", (640, 480), "red").save(rows[3][0])
    assert all(not row["path"].endswith("img3.jpg") for row in collect(camera))
    rows[4][0].rename(directory / "renamed.jpg")
    assert {Path(row["path"]).name for row in collect(camera)} == {"img0.jpg", "img5.jpg"}


def test_camera_inventory_and_progress_on_cold_warm_and_direct_search(camera, monkeypatch):
    _, directory, _, _, db = camera
    (directory / "unindexed.JPG").touch()
    (directory / "video.MOV").touch()
    (directory / "notes.txt").touch()
    (directory / "nested").mkdir()
    (directory / "nested" / "not-this-camera.jpg").touch()
    monkeypatch.setattr(storage, "_BATCH", 2)
    for mode in ("cold", "warm", "direct"):
        if mode == "direct":
            monkeypatch.setattr(storage, "default_state_root", lambda: db)
        events, counts = [], []
        assert len(collect(camera, progress=lambda *args: events.append(args),
                           inventory=lambda photos, videos: counts.append((photos, videos)))) == 6
        assert counts == [(7, 1)]
        assert [e[3] for e in events] == sorted(e[3] for e in events)
        files = [(e[1], e[2]) for e in events if e[0] == "检查机位文件"]
        assert files[0] == (0, 8) and files[-1] == (8, 8)
        assert (4, 8) in files
        phase = "读取候选文件" if mode == "warm" else "读取机位标注"
        rows = [(e[1], e[2]) for e in events if e[0] == phase]
        assert rows[0] == (0, 6) and (2, 6) in rows and rows[-1] == (6, 6)


def test_index_cancellation_does_not_publish_partial_geometry(camera):
    _, _, _, _, db = camera
    before = snapshot(db)
    stop = Event()
    def progress(phase, *args):
        if phase == "读取机位标注":
            stop.set()
    with pytest.raises(SearchCancelled):
        collect(camera, progress=progress, cancelled=stop.is_set)
    assert snapshot(db) == before
    assert len(collect(camera)) == 6


def test_camera_prefilter_is_a_superset_at_float32_and_match_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "default_state_root", lambda: tmp_path)
    rng = random.Random(717)
    boxes = [
        match._Geometry(0, 0, .5, .5),
        match._Geometry(.3, 0, .8, .5),  # IoU exactly .25 before RTree rounding
        match._Geometry(0, 0, 1 / 6, .5),  # area ratio 1/3
        match._Geometry(.49, .49, .5, .5),
        match._Geometry(.90000001, .90000001, .90000301, .90000301),
    ]
    for _ in range(800):
        x, y = rng.random(), rng.random()
        boxes.append(match._Geometry(x, y, x + (1-x)*rng.random(), y + (1-y)*rng.random()))
    with storage.camera_index(tmp_path) as index:
        index.conn.executemany("INSERT INTO bounds VALUES(NULL,?,?,?,?,?,?)", [
            (g.x1, g.x2, g.y1, g.y2, "frame.jpg", i) for i, g in enumerate(boxes)
        ])
        assert index.camera_candidates(None, lambda: None) == {}
        for seed_geom in boxes[:25]:
            hits = index.camera_candidates(seed_geom, lambda: None)[tmp_path.resolve() / "frame.jpg"]
            exact = {i for i, g in enumerate(boxes)
                     if match._cross_position_ok(match._position_metrics(seed_geom, g))}
            assert exact <= hits
        first = index.camera_candidates(boxes[0], lambda: None)[tmp_path.resolve() / "frame.jpg"]
        assert {0, 1, 2} <= first
        assert 3 not in first
        assert 3 in index.overlapping(boxes[0])[tmp_path.resolve() / "frame.jpg"]


def test_camera_prefilter_skips_impossible_files_but_expands_linked_members(camera, monkeypatch):
    _, _, _, rows, db = camera
    seed_box = rows[0][1]["检测框"][0]
    # The tiny nested box cannot match visually but still belongs to the
    # seed's track. Its primary candidate carries the track id.
    def edit(data):
        box = data["检测框"][0]
        box.update(边界框=[80, 80, 82, 82], event_id=seed_box["event_id"])
        box.pop("track_id")
        box["候选项"][0]["track_id"] = seed_box["track_id"]

    update_record(db, "img1.jpg", edit)
    update_record(db, "img3.jpg", lambda d: d["检测框"][0].update(边界框=[129, 60, 199, 135]))
    request = FalsePositiveReviewRequest(**seed(camera), scope="camera", track_review=True)
    reads = []
    original = review._read_camera

    def tracked_read(directory, allowed, **kwargs):
        reads.append((kwargs.get("phase"), {p.name for p in allowed}))
        return original(directory, allowed, **kwargs)

    def run():
        response = review.preview_review(request)
        proposal = review._proposals[response["review_id"]]
        review.discard_review(response.pop("review_id"))
        return response, proposal.linked, proposal.entries

    monkeypatch.setattr(review, "_read_camera", tracked_read)
    result = run()
    assert result[0]["candidates"][0]["linked_count"] == 2
    assert not {"img1.jpg", "img3.jpg"} & next(names for phase, names in reads if phase == "读取候选文件")
    assert ("补读轨迹文件", {"img1.jpg"}) in reads
    monkeypatch.setattr(storage.CameraIndex, "camera_candidates", lambda self, g, check: self.overlapping(g))
    assert run() == result
    monkeypatch.setattr(storage, "default_state_root", lambda: db)
    assert run() == result


def test_index_reuses_sizes_and_skips_distant_boxes(camera, monkeypatch):
    _, directory, _, _, db = camera
    update_record(db, "img0.jpg", lambda d: (d.pop("width"), d.pop("height")))
    update_record(db, "img1.jpg", lambda d: d["检测框"][0].update(边界框=[5, 5, 10, 10]))
    cold = collect(camera)
    (directory / "export.csv").write_text("unrelated export")
    match._photo_dimensions.cache_clear()
    monkeypatch.setattr(match, "_photo_dimensions", lambda *_: pytest.fail("reopened image header"))
    seen = []
    read = review._read_camera
    def record_reads(directory, allowed, **kwargs):
        assert allowed
        seen.extend(path.name for path in allowed)
        return read(directory, allowed, **kwargs)
    monkeypatch.setattr(review, "_read_camera", record_reads)
    assert collect(camera) == cold
    assert "img1.jpg" not in seen


def test_photos_first_and_unrelated_video_skip_frame_decode(camera, monkeypatch):
    _, directory, _, rows, db = camera
    from tests.test_dinov3_box_explanation_and_feedback import _write_detection_db
    movie = directory / "video.mov"
    movie.write_bytes(b"no video decoding expected")
    data = {**rows[1][1], "检测框": [{**rows[1][1]["检测框"][0], "frame_index": 0}]}
    _write_detection_db(directory, [(movie, data)])
    monkeypatch.setattr(match._MatchContext, "_read_frame_image", lambda *_: pytest.fail("decoded unrelated video"))
    baseline = collect(camera)
    assert len(baseline) == 6
    update_record(db, movie.name, lambda d: d.update(capture_time=rows[0][1]["capture_time"]))
    ready = Event()
    def progress(phase, done, total, fraction, photos_ready=False, photo_count=0):
        if photos_ready:
            assert photo_count == 5
            ready.set()
    assert collect(camera, progress=progress, photos_only=ready.is_set) == baseline
    assert ready.is_set()


def test_persistent_video_features_are_frame_specific(camera, monkeypatch):
    _, directory, _, rows, db = camera
    from tests.test_dinov3_box_explanation_and_feedback import _write_detection_db
    import numpy as np
    movie = directory / "video.mov"
    movie.write_bytes(b"mock media")
    data = {**rows[0][1], "检测框": [
        {**rows[1][1]["检测框"][0], "frame_index": n, "observation_id": f"v-{n}"}
        for n in [0, 2]
    ]}
    _write_detection_db(directory, [(movie, data)])
    frames = []
    def decode(self, path, number):
        frames.append(number)
        return np.full((120,160,3), 40 + number, dtype=np.uint8)
    monkeypatch.setattr(match._MatchContext, "_read_frame_image", decode)
    first = collect(camera)
    assert frames == [0, 2]
    frames.clear()
    assert collect(camera) == first
    assert not frames
    update_record(db, movie.name, lambda d: d["检测框"][1].update(frame_index=4))
    collect(camera)
    assert frames == [4]


def test_frame_companions_ignore_other_frames_empty_and_automatically_excluded_boxes():
    def box(name, frame, **extras):
        return {"物种": name, "边界框":[.1,.2,.5,.8], "frame_index": frame, **extras}
    record = {"检测框":[box("seed",1),box("other",2),box("空",1),
                       box("fox",1),box("auto",1,false_positive={"exclude":True})]}
    others = review._companion_boxes(record, 0)
    assert [(b["species"], b["auto_excluded"]) for b in others] == [("fox",False),("auto",True)]
    assert review._companion_boxes(record, 1) == []


def test_real_http_worker_progress_and_cancellation(camera, make_manager, monkeypatch):
    client, _, _, _, db = camera
    make_manager()
    before = snapshot(db)
    url = FP + "search"
    body = dict(seed(camera),scope="camera")
    done = wait_terminal(client, post(client,url,body)["job_id"])
    assert done["state"] == "done" and len(done["result"]["candidates"]) == 6
    assert (done["camera_photo_total"], done["camera_video_total"]) == (6, 0)
    client.delete(url+"/"+done["job_id"])
    assert done["result"]["review_id"] not in review._proposals
    entered, proceed = Event(), Event()
    original = review.find_candidates
    def gate(*args, **kwargs):
        entered.set()
        proceed.wait(5)
        return original(*args, **kwargs)
    monkeypatch.setattr(review,"find_candidates",gate)
    job = post(client,url,body)["job_id"]
    try:
        assert entered.wait(5)
        current = client.get(url+"/"+job).json()
        assert current["state"] == "running" and current["progress"] > 0
        assert (current["camera_photo_total"], current["camera_video_total"]) == (6, 0)
        assert client.delete(url+"/"+job).json()["state"] == "cancelled"
    finally:
        proceed.set()
    assert snapshot(db) == before


def test_incremental_annotation_update_preserves_untouched_files(camera, monkeypatch):
    _, directory, _, _, db = camera
    assert len(collect(camera)) == 6
    _, _, before_bounds, before_features, _ = index_snapshot(directory)
    update_record(db, "img1.jpg", lambda data: data["检测框"][0].update(边界框=[8, 3, 18, 15]))
    match._visuals.clear()
    with monkeypatch.context() as patch:
        patch.setattr(storage.CameraIndex, "build", lambda *args, **kwargs: pytest.fail("full rebuild"))
        results = collect(camera)
    assert len(results) == 5
    assert all(not row["path"].endswith("img1.jpg") for row in results)

    metadata, state, after_bounds, after_features, files = index_snapshot(directory)
    assert metadata and state == [(1, storage._VERSION, 1, len(after_bounds), len(files))]
    before_other = [row for row in before_bounds if row[1] != "img1.jpg"]
    after_other = [row for row in after_bounds if row[1] != "img1.jpg"]
    assert after_other == before_other
    assert len([row for row in after_bounds if row[1] == "img1.jpg"]) == 2
    assert [row for row in before_features if row[0] != "img1.jpg"] == [
        row for row in after_features if row[0] != "img1.jpg"
    ]
    assert not [row for row in after_features if row[0] == "img1.jpg"]


def test_preloaded_refresh_builds_missing_index_and_respects_generation(camera, monkeypatch):
    _, directory, _, rows, db = camera
    review.refresh_camera_index(directory, set())
    assert not storage.index_path(directory).exists()

    source_rows, stamps, db_stamp = capture_source(db, directory)
    review.refresh_camera_index(
        directory, set(), rows=source_rows, stamps=stamps, db_stamp=db_stamp,
    )
    assert storage.index_path(directory).is_file()
    metadata, state, bounds, _, files = index_snapshot(directory)
    assert metadata and state == [(1, storage._VERSION, 1, len(bounds), len(files))]
    assert len(bounds) == 10 and len(files) == 6
    with monkeypatch.context() as patch:
        patch.setattr(storage.CameraIndex, "build", lambda *args, **kwargs: pytest.fail("full rebuild"))
        assert len(collect(camera)) == 6

    _, _, before_bounds, _, _ = index_snapshot(directory)
    update_record(db, "img1.jpg", lambda data: data["检测框"][0].update(边界框=[8, 3, 18, 15]))
    source_rows, stamps, db_stamp = capture_source(db, directory)
    with monkeypatch.context() as patch:
        patch.setattr(storage.CameraIndex, "build", lambda *args, **kwargs: pytest.fail("full rebuild"))
        review.refresh_camera_index(
            directory, {rows[1][0]}, rows=source_rows, stamps=stamps, db_stamp=db_stamp,
        )
    with monkeypatch.context() as patch:
        patch.setattr(storage.CameraIndex, "update", lambda *args, **kwargs: pytest.fail("unchanged rewrite"))
        review.refresh_camera_index(
            directory, {rows[1][0]}, rows=source_rows, stamps=stamps, db_stamp=db_stamp,
        )
    _, _, after_bounds, _, _ = index_snapshot(directory)
    assert [row for row in after_bounds if row[1] != "img1.jpg"] == [
        row for row in before_bounds if row[1] != "img1.jpg"
    ]
    assert all(not row["path"].endswith("img1.jpg") for row in collect(camera))

    update_record(db, "img2.jpg", lambda data: data["检测框"][0].update(边界框=[8, 3, 18, 15]))
    with storage.camera_index(directory) as index:
        stale_signature = index.signature(db, stamps, db_stamp)
    review.refresh_camera_index(
        directory, {rows[2][0]}, rows=source_rows, stamps=stamps, db_stamp=db_stamp,
    )
    with storage.camera_index(directory) as index:
        assert index.conn.execute("SELECT signature FROM metadata WHERE id=1").fetchone()[0] == stale_signature
    assert all(not row["path"].endswith("img2.jpg") for row in collect(camera))


def test_external_edits_additions_deletions_and_media_changes_are_reconciled(camera, monkeypatch):
    _, directory, _, rows, db = camera
    assert len(collect(camera)) == 6
    update_record(db, "img2.jpg", lambda data: data["检测框"][0].update(边界框=[8, 3, 18, 15]))
    Image.new("RGB", (640, 480), "red").save(rows[4][0])
    rows[5][0].unlink()
    delete_record(db, "img3.jpg")

    with monkeypatch.context() as patch:
        patch.setattr(storage.CameraIndex, "build", lambda *args, **kwargs: pytest.fail("full rebuild"))
        review.refresh_camera_index(directory, set())
    results = collect(camera)
    assert {Path(row["path"]).name for row in results} == {"img0.jpg", "img1.jpg"}
    with storage.camera_index(directory) as index:
        names = {row[0] for row in index.conn.execute("SELECT DISTINCT name FROM bounds")}
        feature_names = {row[0] for row in index.conn.execute("SELECT DISTINCT name FROM features")}
    assert names == {"img0.jpg", "img1.jpg", "img2.jpg", "img4.jpg"}
    assert not ({"img3.jpg", "img5.jpg"} & feature_names)


def test_incremental_addition_and_photo_dimension_change_update_index(camera, monkeypatch):
    _, directory, _, rows, db = camera
    assert len(collect(camera)) == 6
    from tests.test_dinov3_box_explanation_and_feedback import _write_detection_db

    added = directory / "added.jpg"
    added.write_bytes(rows[2][0].read_bytes())
    added_data = json.loads(json.dumps(rows[2][1]))
    for box in added_data["检测框"]:
        box.pop("observation_id", None)
    _write_detection_db(directory, [(added, added_data)])
    Image.new("RGB", (640, 480), "green").save(rows[1][0])
    update_record(db, "img1.jpg", lambda data: (data.pop("width"), data.pop("height")))
    match._visuals.clear()
    with monkeypatch.context() as patch:
        patch.setattr(storage.CameraIndex, "build", lambda *args, **kwargs: pytest.fail("full rebuild"))
        results = collect(camera)
    assert results
    with storage.camera_index(directory) as index:
        bounds = index.conn.execute(
            "SELECT idx FROM bounds WHERE name='added.jpg' ORDER BY idx"
        ).fetchall()
        assert bounds == [(0,), (1,)]
        stat = rows[1][0].stat()
        dimensions = index.conn.execute(
            "SELECT size,mtime,width,height FROM dimensions WHERE name='img1.jpg'"
        ).fetchone()
        assert dimensions == (stat.st_size, stat.st_mtime_ns, 640, 480)


def test_corrupt_index_file_is_rebuilt_without_missing_candidates(camera, monkeypatch):
    _, directory, _, _, _ = camera
    assert len(collect(camera)) == 6
    path = storage.index_path(directory)
    for side in (path, path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")):
        side.unlink(missing_ok=True)
    path.write_bytes(b"not a sqlite database")
    assert len(collect(camera)) == 6
    match._visuals.clear()
    with monkeypatch.context() as patch:
        patch.setattr(storage.CameraIndex, "build", lambda *args, **kwargs: pytest.fail("second rebuild"))
        patch.setattr(match._MatchContext, "reduced_image", lambda *args: pytest.fail("unexpected decode"))
        assert len(collect(camera)) == 6


def test_cancelled_incremental_update_keeps_previous_generation(camera, monkeypatch):
    _, directory, _, _, db = camera
    assert len(collect(camera)) == 6
    before = index_snapshot(directory)
    update_record(db, "img1.jpg", lambda data: data["检测框"][0].update(边界框=[8, 3, 18, 15]))
    stop = Event()
    original = storage.project_database_rows

    def cancel_after_project(*args, **kwargs):
        result = original(*args, **kwargs)
        stop.set()
        return result

    with monkeypatch.context() as patch:
        patch.setattr(storage, "project_database_rows", cancel_after_project)
        with pytest.raises(SearchCancelled):
            collect(camera, cancelled=stop.is_set)
    assert index_snapshot(directory) == before
    assert all(not row["path"].endswith("img1.jpg") for row in collect(camera))


def test_extent_and_schema_changes_safely_fall_back_to_rebuild(camera, monkeypatch):
    _, directory, _, _, db = camera
    assert len(collect(camera)) == 6
    update_record(db, "img1.jpg", lambda data: data["检测框"][0].update(边界框=[0, 0, 2000, 1500]))
    with monkeypatch.context() as patch:
        patch.setattr(storage.CameraIndex, "update", lambda *args, **kwargs: pytest.fail("stale incremental"))
        collect(camera)
    with storage.camera_index(directory) as index:
        assert index.conn.execute("SELECT width,height FROM metadata WHERE id=1").fetchone() == (2000.0, 1500.0)
    with monkeypatch.context() as patch:
        patch.setattr(storage.CameraIndex, "build", lambda *args, **kwargs: pytest.fail("full rebuild"))
        collect(camera)

    with storage.camera_index(directory) as index, index.conn:
        index.conn.execute("DELETE FROM index_state")
    with monkeypatch.context() as patch:
        patch.setattr(storage.CameraIndex, "update", lambda *args, **kwargs: pytest.fail("stale incremental"))
        collect(camera)
    with storage.camera_index(directory) as index:
        assert index.conn.execute("SELECT version,complete FROM index_state").fetchone() == (
            storage._VERSION, 1,
        )

    next_version = storage._VERSION + 1
    with monkeypatch.context() as patch:
        patch.setattr(storage, "_VERSION", next_version)
        collect(camera)
        assert storage.index_path(directory).is_file()
        with storage.camera_index(directory) as index:
            assert index.conn.execute("SELECT version,complete FROM index_state").fetchone() == (next_version, 1)


def test_concurrent_search_and_preloaded_refresh_keep_index_complete(camera):
    _, directory, _, rows, db = camera
    assert len(collect(camera)) == 6
    update_record(db, "img1.jpg", lambda data: data["检测框"][0].update(边界框=[8, 3, 18, 15]))
    source_rows, stamps, db_stamp = capture_source(db, directory)
    barrier = Barrier(4)

    def search():
        barrier.wait(10)
        return collect(camera)

    def refresh():
        barrier.wait(10)
        review.refresh_camera_index(
            directory, {rows[1][0]}, rows=source_rows, stamps=stamps, db_stamp=db_stamp,
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(search), pool.submit(search), pool.submit(refresh)]
        barrier.wait(10)
        results = [future.result(timeout=20) for future in futures]
    for result in results[:2]:
        assert len(result) == 5
        assert all(not row["path"].endswith("img1.jpg") for row in result)
    with storage.camera_index(directory) as index:
        index.stamps = stamps
        assert index.load(index.signature(db, stamps, db_stamp))
        assert index.conn.execute("SELECT version,complete FROM index_state").fetchone() == (storage._VERSION, 1)
        names = {row[0] for row in index.conn.execute("SELECT DISTINCT name FROM bounds")}
    assert "img1.jpg" in names


def test_external_index_table_tampering_triggers_rebuild(camera, monkeypatch):
    _, directory, _, _, _ = camera
    assert len(collect(camera)) == 6
    with storage.camera_index(directory) as index, index.conn:
        index.conn.execute("DELETE FROM bounds")
    with monkeypatch.context() as patch:
        patch.setattr(storage.CameraIndex, "update", lambda *args, **kwargs: pytest.fail("stale incremental"))
        assert len(collect(camera)) == 6
    with storage.camera_index(directory) as index:
        state = index.conn.execute(
            "SELECT version,complete,bounds_count,file_count FROM index_state WHERE id=1"
        ).fetchone()
        assert state == (storage._VERSION, 1, 10, 6)


def test_batch_review_revert_returns_changed_paths(camera):
    client, _, model, _, db = camera
    before = snapshot(db)
    selection = select(camera)
    applied = post(client, FP + "apply", selection)
    undo = post(
        client, BASE + "revert",
        dict(classification_model_path=model, feedback_operation_id=applied["operation_id"]),
    )
    assert undo["restored_count"] == 2
    assert len(undo["paths"]) == 2
    assert set(undo["paths"]) == set(applied["paths"])
    assert snapshot(db) == before
