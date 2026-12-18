"""Long-video coverage for optional review index prebuilding."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from threading import Event

import cv2
import numpy as np
import pytest

from system.backend import false_positive_index as storage
from system.backend import false_positive_match as match
from system.backend.false_positive_prebuild import ReviewPrebuilder


def test_reused_geometry_preserves_existing_index_keys_and_is_scoped_to_the_record(tmp_path, monkeypatch):
    path = tmp_path / "sequence.mov"
    index = storage.CameraIndex(tmp_path, None)
    stamp = (9, 123)
    index.stamps[path] = stamp
    keys = []
    for right in (0.3, 0.6):
        boxes = [{"边界框": [0.1, 0.2, right, 0.7], "frame_index": i} for i in (0, 3, 9)]
        data = {"检测框": boxes, "video_mode": "all"}
        context = match._MatchContext({path: data})
        index.configure(context)
        geometries = context.all_geometries(path, data)
        mask = tuple((g.x1, g.y1, g.x2, g.y2) for g in geometries)
        calls = []

        def counted(*_args):
            calls.append(True)
            return geometries

        monkeypatch.setattr(context, "all_geometries", counted)
        for i, box in enumerate(boxes):
            ref = match._BoxRef(path, i, box, data)
            expected = (stamp, box["frame_index"], mask, context.geometry(ref))
            key = index.feature_key(context, ref)
            assert key == hashlib.sha256(repr(expected).encode()).digest()
            keys.append(key)
        assert len(calls) == 1
    assert len(set(keys)) == 6


def _write_video(path, frame_count):
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48),
    )
    assert writer.isOpened()
    try:
        for index in range(frame_count):
            frame = np.empty((48, 64, 3), dtype=np.uint8)
            frame[:, :, 0] = (index * 7) % 256
            frame[:, :, 1] = (index * 3) % 256
            frame[:, :, 2] = (index * 5) % 256
            left = 4 + index % 24
            top = 4 + index % 16
            cv2.rectangle(frame, (left, top), (left + 16, top + 12), (10, 200, 250), -1)
            writer.write(frame)
    finally:
        writer.release()


def _video_case(monkeypatch, directory, *, target_count, stride):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(directory / "state"))
    frame_count = (target_count - 1) * stride + 1
    video = directory / "clip.avi"
    _write_video(video, frame_count)
    target_frames = list(range(0, frame_count, stride))
    boxes = []
    for index, frame_index in enumerate(target_frames):
        x1 = round(0.05 + 0.5 * ((index % 17) / 17), 6)
        y1 = round(0.06 + 0.4 * ((index % 11) / 11), 6)
        boxes.append({
            "物种": "Unknown",
            "边界框": [x1, y1, round(x1 + 0.2, 6), round(y1 + 0.22, 6)],
            "frame_index": frame_index,
        })
    data = {
        "检测框": boxes,
        "is_video": True,
        "width": 64,
        "height": 48,
        "total_frames": frame_count,
        "sampled_frames": target_frames,
    }
    db = directory / "detections.db"
    with closing(sqlite3.connect(str(db))) as conn, conn:
        conn.execute(
            "CREATE TABLE detections ("
            "base_name TEXT PRIMARY KEY, image_filename TEXT NOT NULL, "
            "detection_json TEXT NOT NULL, updated_at INTEGER)"
        )
        conn.execute(
            "CREATE TABLE validation ("
            "image_filename TEXT PRIMARY KEY, is_validated INTEGER NOT NULL)"
        )
        conn.execute(
            "INSERT INTO detections(base_name,image_filename,detection_json) VALUES(?,?,?)",
            (video.stem, video.name, json.dumps(data, ensure_ascii=False)),
        )
    return video, data, db


def _remember_decoded_frames(builder, video, target_frames):
    targets = set(target_frames)
    capture = cv2.VideoCapture(str(video))
    try:
        assert capture.isOpened()
        for frame_index in range(max(targets) + 1):
            ok, frame = capture.read()
            assert ok
            if frame_index in targets:
                builder.remember_frame(video, frame_index, frame)
    finally:
        capture.release()


def _assert_indexed_features(directory, video, data, db, boxes):
    with storage.camera_index(directory) as index:
        index.stamps = storage.media_stamps(directory, lambda: None)
        assert index.load(index.signature(db))
        assert index.conn.execute("SELECT count(*) FROM bounds").fetchone()[0] == len(boxes)
        context = match._MatchContext({video: data})
        index.configure(context)
        direct = match._MatchContext({video: data})
        for index_value, box in context.boxes(video, data):
            ref = match._BoxRef(video, index_value, box, data)
            saved = index.get(ref, index.feature_key(context, ref))
            assert saved is not None
            expected = direct._ensure_visual(ref)
            for actual, wanted in zip(saved, expected):
                np.testing.assert_array_equal(actual, wanted)


@pytest.mark.parametrize("stride", [1, 3])
def test_long_tracked_video_streams_tail_once_and_preserves_features(
        monkeypatch, tmp_path, stride):
    target_count = 140
    video, data, db = _video_case(
        monkeypatch, tmp_path, target_count=target_count, stride=stride,
    )
    stamp = (video.stat().st_size, video.stat().st_mtime_ns)
    target_frames = data["sampled_frames"]
    boxes = data["检测框"]
    reduced = []
    opened = []
    original_reduce = match._reduce_frame
    original_capture = cv2.VideoCapture

    def trace_reduce(frame):
        reduced.append(frame.shape)
        return original_reduce(frame)

    def trace_capture(*args, **kwargs):
        opened.append(args)
        return original_capture(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(match, "_reduce_frame", trace_reduce)
        with closing(ReviewPrebuilder(lambda: False)) as builder:
            _remember_decoded_frames(builder, video, target_frames)
            assert len(builder._frames) == 128
            assert len(reduced) == 128
            reduced.clear()
            patch.setattr(cv2, "VideoCapture", trace_capture)
            patch.setattr(
                match._MatchContext, "_read_frame_image",
                lambda *args, **kwargs: pytest.fail("unexpected random frame read"),
            )
            builder.video(video, data, stamp)
            builder.finish([video])
            assert len(reduced) == target_count - 128
            assert len(opened) == 1
            assert not builder._frames
    _assert_indexed_features(tmp_path, video, data, db, boxes)

    with monkeypatch.context() as patch:
        patch.setattr(match, "_reduce_frame", lambda *args: pytest.fail("repeated reduction"))
        patch.setattr(cv2, "VideoCapture", lambda *args, **kwargs: pytest.fail("reopened video"))
        patch.setattr(
            match._MatchContext, "_read_frame_image",
            lambda *args, **kwargs: pytest.fail("repeated frame read"),
        )
        with closing(ReviewPrebuilder(lambda: False)) as builder:
            builder.finish([video])


def test_cancel_while_streaming_releases_capture_and_resumes(monkeypatch, tmp_path):
    target_count = 132
    video, data, db = _video_case(
        monkeypatch, tmp_path, target_count=target_count, stride=1,
    )
    stop = Event()
    reduced = []
    released = []
    original_reduce = match._reduce_frame
    original_capture = cv2.VideoCapture

    def cancel_after(frame):
        image = original_reduce(frame)
        reduced.append(frame.shape)
        if len(reduced) >= 3:
            stop.set()
        return image

    class TrackedCapture:
        def __init__(self, capture):
            self._capture = capture

        def __getattr__(self, name):
            return getattr(self._capture, name)

        def release(self):
            released.append(True)
            return self._capture.release()

    with monkeypatch.context() as patch:
        patch.setattr(match, "_reduce_frame", cancel_after)
        patch.setattr(
            cv2, "VideoCapture",
            lambda *args, **kwargs: TrackedCapture(original_capture(*args, **kwargs)),
        )
        with closing(ReviewPrebuilder(stop.is_set)) as builder:
            builder.finish([video])
    assert len(reduced) == 3
    assert released
    with storage.camera_index(tmp_path) as index:
        assert index.conn.execute("SELECT count(*) FROM metadata").fetchone()[0] == 0

    with closing(ReviewPrebuilder(lambda: False)) as builder:
        builder.finish([video])
    with storage.camera_index(tmp_path) as index:
        index.stamps = storage.media_stamps(tmp_path, lambda: None)
        assert index.load(index.signature(db))
        assert index.conn.execute("SELECT count(*) FROM bounds").fetchone()[0] == target_count
        assert index.conn.execute("SELECT count(*) FROM features").fetchone()[0] == target_count
