from __future__ import annotations

from contextlib import closing
import os
from pathlib import Path
import sqlite3

import numpy as np
import pytest

from system.backend import false_positive_index as storage
from system.backend import false_positive_match as match
from system.backend import false_positive_review as review
from system.backend import fixed_background, fixed_review
from system.backend.dino_feedback_api import FalsePositiveReviewRequest, FixedReviewRequest
from system.dinov3.observation_support import make_dinov3_observation_id
from tests.test_dinov3_box_explanation_and_feedback import _write_detection_db
from tests.test_fixed_background import _box, _record, _save, _scene


@pytest.fixture(autouse=True)
def _state(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    match._visuals.clear()
    yield


def _row(path, image, boxes, **extra):
    data = _record(image.shape[1], image.shape[0], boxes, **extra)
    for index, box in enumerate(data["检测框"]):
        box.setdefault(
            "observation_id",
            make_dinov3_observation_id(path, index, box["边界框"]),
        )
    return path, data


def _camera(tmp_path, entries):
    directory = tmp_path / "camera"
    directory.mkdir()
    rows = []
    for name, image, boxes, extra in entries:
        path = _save(directory / name, image)
        rows.append(_row(path, image, boxes, **extra))
    db = _write_detection_db(directory, rows)
    return directory, rows, db


def _request(directory, rows, *, seed_position=0, box_index=0):
    _, data = rows[seed_position]
    box = data["检测框"][box_index]
    seed = {
        "observation_id": box["observation_id"],
        "bbox": list(box["边界框"]),
        "species": box["物种"],
    }
    if box.get("track_id"):
        seed["track_id"] = box["track_id"]
    return FixedReviewRequest(input_path=str(directory), scope="fixed", seeds=[seed])


def _preview(directory, rows, **kwargs):
    request = _request(directory, rows, **kwargs)
    result = fixed_review.preview_fixed(
        request, lambda: None, lambda *_: None, None, None,
    )
    review.discard_review(result["review_id"])
    return result


def _capture_matcher(monkeypatch):
    calls = []
    real = fixed_background.find_fixed_candidates

    def spy(records, seeds, **kwargs):
        result = real(records, seeds, **kwargs)
        calls.append((result, kwargs))
        return result

    monkeypatch.setattr(fixed_review, "find_fixed_candidates", spy)
    return real, calls


def _feature_keys(directory):
    with closing(sqlite3.connect(storage.index_path(directory))) as conn:
        return {
            (name, int(index)): bytes(key)
            for name, index, key in conn.execute(
                "SELECT name,idx,cache_key FROM fixed_features"
            )
        }


def test_cold_hot_and_direct_match_exactly_with_feature_cache_invalidation(tmp_path, monkeypatch):
    scene = _scene()
    changed = _scene(target_style=1, seed=23)
    bounds = [20, 110, 44, 134]
    directory, rows, _ = _camera(tmp_path, [
        ("seed.png", scene, [_box(bounds)], {}),
        ("candidate.png", scene, [_box(bounds)], {}),
        ("protected.png", scene, [_box(bounds, false_positive_protected=True)], {}),
        ("far.png", changed, [_box([300, 10, 324, 34])], {}),
    ])
    seed, candidate, protected, far = (path for path, _ in rows)
    records = {path: data for path, data in rows}
    seeds = [[(seed, 0)]]
    real, calls = _capture_matcher(monkeypatch)
    direct = real(records, seeds, validated=set(), check=lambda: None)
    assert [(item["path"], item["index"]) for item in direct] == [(candidate, 0)]

    _preview(directory, rows)
    cold_matches, cold_kwargs = calls[-1]
    assert cold_matches == direct
    assert cold_kwargs["feature_store"] is not None
    assert protected not in cold_kwargs["validated"]
    keys_before = _feature_keys(directory)
    assert (seed.name, 0) in keys_before
    assert (candidate.name, 0) in keys_before

    with monkeypatch.context() as patch:
        patch.setattr(
            fixed_background,
            "_make_sample",
            lambda *args, **kwargs: pytest.fail("fixed feature cache miss"),
        )
        _preview(directory, rows)
    hot_matches, hot_kwargs = calls[-1]
    assert hot_matches == direct
    assert hot_kwargs["feature_store"] is not None

    original_make_sample = fixed_background._make_sample
    rebuilt = []

    def counting_make_sample(*args, **kwargs):
        rebuilt.append(Path(args[0].path))
        return original_make_sample(*args, **kwargs)

    monkeypatch.setattr(fixed_background, "_make_sample", counting_make_sample)
    _save(candidate, changed)
    stat = candidate.stat()
    os.utime(candidate, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    _preview(directory, rows)
    changed_matches, changed_kwargs = calls[-1]
    updated_direct = real(records, seeds, validated=set(), check=lambda: None)
    assert changed_matches == updated_direct
    assert changed_kwargs["feature_store"] is not None
    assert candidate in rebuilt
    assert all(item["path"] != candidate for item in changed_matches)
    keys_after = _feature_keys(directory)
    assert keys_after[(candidate.name, 0)] != keys_before[(candidate.name, 0)]


def test_fixed_projection_rechecks_source_and_never_caches_legacy_exclusions(tmp_path, monkeypatch):
    cache = fixed_review._ProjectionCache()
    monkeypatch.setattr(fixed_review, "_projections", cache)
    scene = _scene()
    bounds = [20, 110, 44, 134]
    directory, rows, db = _camera(tmp_path, [
        ("seed.png", scene, [_box(bounds)], {}),
        ("other.png", scene, [_box(bounds)], {}),
    ])
    other, data = rows[1]
    before = _preview(directory, rows)["candidates"]
    assert len(before) == 2
    assert rows[0][0] not in cache.entries
    rev = cache.entries[other][0]
    copy, _ = cache.get(other, rev)
    copy["检测框"].clear()
    with monkeypatch.context() as patch:
        patch.setattr(fixed_review, "_compact", lambda *_: pytest.fail("cache miss"))
        assert _preview(directory, rows)["candidates"] == before
    # Still spatially eligible, but the matcher must see this metadata change.
    data["检测框"][0]["moving"] = True
    _write_detection_db(directory, [(other, data)])
    assert len(_preview(directory, rows)["candidates"]) == 1
    assert cache.get(other, rev) is None
    cache.put(other, "legacy", {"检测框": [{"feedback_status": "confirmed", "物种": "空"}]}, False)
    assert cache.get(other, "legacy") is None
    limited = fixed_review._ProjectionCache(limit=cache.size)
    for path in (other, directory / "next.png"):
        limited.put(path, rev, data, False)
    assert limited.size <= limited.limit
    assert list(limited.entries) == [directory / "next.png"]


def test_moving_seed_remains_reviewable_without_loading_camera(tmp_path, monkeypatch):
    scene = _scene()
    track = dict(track_id="shared-track", event_id="event")
    directory, rows, db = _camera(tmp_path, [
        ("start.png", scene, [_box([20, 110, 44, 134], **track)], {}),
        ("end.png", scene, [_box([180, 110, 204, 134], **track)], {}),
        ("near.png", scene, [_box([20, 110, 44, 134])], {}),
    ])
    request = FixedReviewRequest(input_path=str(directory), scope="fixed",
                                 seeds=[_request(directory, rows, seed_position=i).seeds[0] for i in (0, 1)])
    def run():
        result = review.preview_review(request)
        review.discard_review(result.pop("review_id"))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(fixed_review, "_compact", lambda *_: pytest.fail("read an unrelated candidate"))
        indexed = run()
    assert len(indexed["candidates"]) == 1
    assert indexed["candidates"][0]["linked_count"] == 2
    monkeypatch.setattr(storage, "default_state_root", lambda: db)
    assert run() == indexed


def test_existing_camera_cache_survives_track_extension_upgrade(tmp_path, monkeypatch):
    scene = _scene()
    bounds = [20, 110, 44, 134]
    directory, rows, _ = _camera(tmp_path, [
        ("seed.png", scene, [_box(bounds)], {}),
        ("candidate.png", scene, [_box(bounds)], {}),
    ])
    path, record = rows[0]
    request = FalsePositiveReviewRequest(
        scope="camera", input_path=str(directory), file_path=str(path),
        observation_id=record["检测框"][0]["observation_id"], bbox=bounds,
    )
    result = review.preview_review(request)
    review.discard_review(result["review_id"])
    cache = storage.index_path(directory)
    assert cache.name.endswith("-v2.sqlite3")
    with closing(sqlite3.connect(cache)) as conn, conn:
        existing = conn.execute("SELECT * FROM features ORDER BY name,idx").fetchall()
        assert len(existing) == 2
        # Simulate a camera that was last opened before track support.
        conn.execute("DROP TABLE fixed_boxes")
        conn.execute("DROP TABLE fixed_features")
        conn.execute("DROP TABLE fixed_index_state")

    targets = []
    original = fixed_background._make_sample

    def capture(*args, **kwargs):
        targets.append(kwargs.get("target_override"))
        return original(*args, **kwargs)

    monkeypatch.setattr(fixed_background, "_make_sample", capture)
    _preview(directory, rows)
    assert len(targets) == 2 and all(target is not None for target in targets)
    with closing(sqlite3.connect(cache)) as conn, conn:
        assert conn.execute("SELECT * FROM features ORDER BY name,idx").fetchall() == existing
        conn.execute("UPDATE fixed_index_state SET signature='stale'")
    with storage.camera_index(directory) as index:
        signature = index.conn.execute("SELECT signature FROM metadata").fetchone()[0]
        assert not index.load(signature)
        assert not index.fixed_ready


def test_index_revision_rebuild_and_error_fallback_preserve_direct_results(tmp_path, monkeypatch):
    scene = _scene()
    bounds = [20, 110, 44, 134]
    directory, rows, _ = _camera(tmp_path, [
        ("seed.png", scene, [_box(bounds)], {}),
        ("candidate.png", scene, [_box(bounds)], {}),
    ])
    seed = rows[0][0]
    records = {path: data for path, data in rows}
    seeds = [[(seed, 0)]]
    real, calls = _capture_matcher(monkeypatch)
    direct = real(records, seeds, validated=set(), check=lambda: None)

    _preview(directory, rows)
    assert calls[-1][0] == direct
    assert calls[-1][1]["feature_store"] is not None

    with closing(sqlite3.connect(storage.index_path(directory))) as conn, conn:
        conn.execute("DELETE FROM fixed_index_state")
    _preview(directory, rows)
    assert calls[-1][0] == direct
    assert calls[-1][1]["feature_store"] is not None

    with monkeypatch.context() as patch:
        def unavailable(*args, **kwargs):
            raise storage.IndexConflict("fixed index unavailable")

        patch.setattr(fixed_review.review, "_sync_camera_index", unavailable)
        _preview(directory, rows)
    assert calls[-1][0] == direct
    assert calls[-1][1].get("feature_store") is None


def test_compatible_target_reuse_and_feature_keys_cover_actual_video_source(tmp_path):
    directory = tmp_path / "camera"
    directory.mkdir()
    path = directory / "photo.jpg"
    box = _box([0.1, 0.2, 0.3, 0.4])
    record = _record(320, 240, [box])
    with storage.camera_index(directory) as index:
        index.extent = (320, 240)
        index.sizes = {}
        index.stamps = {path: (1234, 5678)}
        context = match._MatchContext({path: record})
        index.configure(context)
        ref = match._BoxRef(path, 0, box, record)
        key = index.feature_key(context, ref)
        assert key is not None
        target = np.array([0.25, 0.75], dtype="<f8")
        background = np.array([0.9, 0.1], dtype="<f8")
        index.conn.execute(
            "INSERT INTO features VALUES(?,?,?,?,?)",
            (path.name, 0, key, target.tobytes(), background.tobytes()),
        )
        index.conn.commit()
        compatible = index.fixed_compatible_target(context, ref)
        np.testing.assert_array_equal(compatible, target)
        index.stamps[path] = (1234, 5679)
        assert index.fixed_compatible_target(context, ref) is None

        proxy = directory / "clip.mp4.neri-frame-000000000002"
        source = directory / "clip.mp4"
        video_box = {
            "物种": "Unknown",
            "边界框": [0.1, 0.2, 0.3, 0.4],
            "frame_index": 2,
        }
        video_record = _record(320, 240, [video_box], media_type="video")
        index.stamps = {proxy: (7, 8)}
        video_ref = fixed_background._Ref(
            proxy, 0, video_box, video_record, fixed_background._norm_path(proxy),
        )
        geometry = match._Geometry(0.1, 0.2, 0.3, 0.4)
        image_key = ("v", fixed_background._norm_path(source), 2)
        assert index.fixed_feature_key(
            video_ref, geometry, (geometry,), image_key,
            fixed_background._FIXED_FEATURE_VERSION,
        ) is None
        index.stamps = {proxy: (7, 8), source: (999, 111)}
        first_key = index.fixed_feature_key(
            video_ref, geometry, (geometry,), image_key,
            fixed_background._FIXED_FEATURE_VERSION,
        )
        assert first_key is not None
        index.stamps[source] = (999, 112)
        second_key = index.fixed_feature_key(
            video_ref, geometry, (geometry,), image_key,
            fixed_background._FIXED_FEATURE_VERSION,
        )
        assert second_key is not None
        assert second_key != first_key


def test_video_neighbour_does_not_evict_the_representative(tmp_path, monkeypatch):
    scene = _scene()
    path = tmp_path / "clip.mov"
    box = _box([20, 110, 44, 134], frame_index=2)
    record = _record(360, 240, [box], media_type="video")
    ref = fixed_background._Ref(path, 0, box, record, fixed_background._norm_path(path))
    geometry = fixed_background._GeometryBook({path: record}, None)
    images = fixed_background._ImageStore(None)
    monkeypatch.setattr(images, "get_key", lambda _: scene)
    with storage.camera_index(tmp_path) as index:
        index.fixed_ready = True
        index.stamps = {path: (1234, 5678)}
        def sample(frame):
            return fixed_background._sample_for_image_key(
                ref, images.key_for(ref, frame), images, geometry, index, None,
            )
        assert sample(2) is not None
        assert sample(3) is not None
        index.flush()
        monkeypatch.setattr(images, "get_key", lambda _: pytest.fail("lost main-frame cache"))
        assert sample(2) is not None


def test_existing_rtree_retains_near_non_overlap_and_deduplicates_many_seeds(tmp_path):
    scene = _scene()
    seed_box = [20, 110, 44, 134]
    near_box = [45, 110, 69, 134]
    far_box = [300, 110, 324, 134]
    directory, rows, db = _camera(tmp_path, [
        ("seed.png", scene, [_box(seed_box)], {}),
        ("near.png", scene, [_box(near_box)], {}),
        ("far.png", _scene(target_style=1), [_box(far_box)], {}),
    ])
    seed, near, far = (path for path, _ in rows)
    seed_geometry = match._Geometry(
        seed_box[0] / 360, seed_box[1] / 240, seed_box[2] / 360, seed_box[3] / 240,
    )
    near_geometry = match._Geometry(
        near_box[0] / 360, near_box[1] / 240, near_box[2] / 360, near_box[3] / 240,
    )
    assert near_geometry.x1 > seed_geometry.x2

    with storage.camera_index(directory) as index:
        _, _ = review._sync_camera_index(index, directory, db, check=lambda: None)
        assert index.fixed_ready
        records = {seed: rows[0][1]}
        names = fixed_background.indexed_candidate_files(
            index, records, [[(seed, 0)]], check=lambda: None,
        )
        assert near.name in names
        assert far.name not in names

        rectangles = fixed_background._index_rectangles([seed_geometry] * 796)
        assert len(rectangles) == 1
        low_x, low_y, high_x, high_y = next(iter(rectangles))
        margin_x = fixed_background._index_axis_margin(seed_geometry.x2 - seed_geometry.x1)
        margin_y = fixed_background._index_axis_margin(seed_geometry.y2 - seed_geometry.y1)
        assert low_x <= seed_geometry.x1 - margin_x
        assert low_y <= seed_geometry.y1 - margin_y
        assert high_x >= seed_geometry.x2 + margin_x
        assert high_y >= seed_geometry.y2 + margin_y

        statements = []
        index.conn.set_trace_callback(statements.append)
        try:
            selected = index.fixed_group_candidates(
                sorted(rectangles)
            )
        finally:
            index.conn.set_trace_callback(None)
        assert selected == names
        assert len([sql for sql in statements if "FROM bounds" in sql]) == 1


def test_selected_file_completes_every_group_and_rejects_moving_track(tmp_path):
    scene = _scene()
    seed_box = [20, 110, 44, 134]
    far_box = [150, 110, 174, 134]
    track = {
        "track_id": "moving-group",
        "event_id": "event-moving",
    }
    directory, rows, db = _camera(tmp_path, [
        ("seed.png", scene, [_box(seed_box)], {}),
        ("multi.png", scene, [
            _box(seed_box),
            _box(seed_box, **track),
        ], {}),
        ("other.png", scene, [_box(far_box, **track)], {}),
    ])
    seed, multi, other = (path for path, _ in rows)
    records = {path: data for path, data in rows}

    with storage.camera_index(directory) as index:
        review._sync_camera_index(index, directory, db, check=lambda: None)
        names = fixed_background.indexed_candidate_files(
            index, {seed: records[seed]}, [[(seed, 0)]], check=lambda: None,
        )
    assert multi.name in names
    assert other.name in names

    without_other = fixed_background.find_fixed_candidates(
        {seed: records[seed], multi: records[multi]},
        [[(seed, 0)]],
        validated=set(),
        check=lambda: None,
    )
    assert any(item["path"] == multi and item["index"] == 1 for item in without_other)

    with_other = fixed_background.find_fixed_candidates(
        {seed: records[seed], multi: records[multi], other: records[other]},
        [[(seed, 0)]],
        validated=set(),
        check=lambda: None,
    )
    assert all(
        (multi, 1) not in item["members"] and (other, 0) not in item["members"]
        for item in with_other
    )


def test_missing_geometry_group_member_and_video_cross_media_probes_are_retained(tmp_path):
    scene = _scene()
    seed_box = [20, 110, 44, 134]
    track = {"track_id": "invalid-member", "event_id": "event-invalid"}
    directory, rows, db = _camera(tmp_path, [
        ("seed.png", scene, [_box(seed_box)], {}),
        ("multi.png", scene, [
            _box(seed_box),
            _box(seed_box, **track),
        ], {}),
        ("invalid.png", scene, [_box([0.2, 0.2, 0.2, 0.2], **track)], {}),
    ])
    seed, multi, invalid = (path for path, _ in rows)
    records = {path: data for path, data in rows}

    with storage.camera_index(directory) as index:
        review._sync_camera_index(index, directory, db, check=lambda: None)
        assert index.conn.execute(
            "SELECT count(*) FROM fixed_boxes WHERE name=?", (invalid.name,),
        ).fetchone()[0] == 1
        assert index.conn.execute(
            "SELECT count(*) FROM bounds WHERE name=?", (invalid.name,),
        ).fetchone()[0] == 0
        names = fixed_background.indexed_candidate_files(
            index, {seed: records[seed]}, [[(seed, 0)]], check=lambda: None,
        )
    assert multi.name in names
    assert invalid.name in names

    far_photo = _save(directory / "far-photo.png", _scene(target_style=1, seed=31))
    video_a = directory / "probe-a.mp4"
    video_b = directory / "probe-b.mp4"
    video_a.write_bytes(b"video-a")
    video_b.write_bytes(b"video-b")
    photo_data = _record(360, 240, [_box([300, 200, 324, 224])])
    video_data = _record(360, 240, [
        _box([300, 200, 324, 224], frame_index=0),
        _box([300, 200, 324, 224], frame_index=1),
    ], media_type="video")
    _write_detection_db(directory, [
        (seed, records[seed]),
        (multi, records[multi]),
        (invalid, records[invalid]),
        (far_photo, photo_data),
        (video_a, video_data),
        (video_b, video_data),
    ])
    with storage.camera_index(directory) as index:
        review._sync_camera_index(index, directory, db, check=lambda: None)
        photo_names = fixed_background.indexed_candidate_files(
            index, {seed: records[seed]}, [[(seed, 0)]], check=lambda: None,
        )
        assert video_a.name in photo_names
        assert video_b.name in photo_names
        assert far_photo.name not in photo_names
        video_names = fixed_background.indexed_candidate_files(
            index, {video_a: video_data}, [[(video_a, 0)]], check=lambda: None,
        )
        assert {far_photo.name, video_a.name, video_b.name}.issubset(video_names)


def test_many_unique_seed_regions_fall_back_to_all_candidate_files():
    class FullIndex:
        fixed_ready = True

        def __init__(self):
            self.calls = []

        def configure(self, context):
            self.calls.append("configure")

        def fixed_all_names(self):
            self.calls.append("all")
            return {"all.jpg"}

        def fixed_video_names(self):
            self.calls.append("video")
            return {"video.jpg"}

        def fixed_group_candidates(self, rectangles):
            self.calls.append("groups")
            return set()

    records = {}
    groups = []
    for index in range(257):
        column = index % 20
        row = index // 20
        x = column * 0.04
        y = row * 0.04
        path = Path(f"seed-{index}.jpg")
        records[path] = {
            "width": 100,
            "height": 100,
            "检测框": [{
                "物种": "Unknown",
                "边界框": [x, y, x + 0.01, y + 0.01],
            }],
        }
        groups.append([(path, 0)])
    index = FullIndex()
    names = fixed_background.indexed_candidate_files(
        index, records, groups, check=lambda: None,
    )
    assert names == {"all.jpg"}
    assert index.calls == ["configure", "all"]


def test_empty_camera_index_and_dirty_fixed_rows_rebuild_cleanly(tmp_path):
    directory = tmp_path / "camera"
    directory.mkdir()
    db = _write_detection_db(directory, [])
    with storage.camera_index(directory) as index:
        review._sync_camera_index(index, directory, db, check=lambda: None)
        assert index.fixed_ready
        assert index.fixed_all_names() == set()
        assert index.conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        index.conn.execute(
            "INSERT INTO fixed_boxes VALUES(?,?,?,?,?)",
            ("ghost.jpg", 0, 0, '["single","ghost.jpg",0]', 1),
        )
        index.conn.commit()
    with storage.camera_index(directory) as index:
        review._sync_camera_index(index, directory, db, check=lambda: None)
        assert index.fixed_ready
        assert index.conn.execute("SELECT count(*) FROM fixed_boxes").fetchone()[0] == 0
        assert index.conn.execute(
            "SELECT box_count,file_count FROM fixed_index_state"
        ).fetchone() == (0, 0)
