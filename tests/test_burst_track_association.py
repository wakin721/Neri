from datetime import datetime, timedelta, timezone
import math

import numpy as np
import pytest

from system.dinov3.context import group_job_events
from system.dinov3.track_association import (
    associate_photo_tracks,
    should_use_photo_track_association,
)


def _direction(angle: float) -> np.ndarray:
    return np.array([math.cos(angle), math.sin(angle), 0.0, 0.0], dtype=np.float32)


def _record(
    path: str,
    when: datetime,
    bbox: list[float],
    *,
    width: int = 1000,
    height: int = 1000,
    embedding: np.ndarray | None = None,
    box_index: int = 0,
    **extra,
) -> dict:
    record = {
        "camera_id": "21",
        "path": path,
        "box_index": box_index,
        "bbox": bbox,
        "width": width,
        "height": height,
        "raw_embedding": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        if embedding is None
        else embedding,
        "datetime": when,
        "content_id": f"{path}:{box_index}",
    }
    record.update(extra)
    return record


def test_edge_truncation_burst_chains_without_linking_40_minutes_earlier():
    t0 = datetime(2026, 4, 11, 22, 40, 19, tzinfo=timezone.utc)
    emb_1273 = _direction(0.0)
    emb_1274 = _direction(1.116)
    emb_1275 = _direction(0.423)
    records = [
        _record(
            "21/IMAG1237.JPG",
            t0 - timedelta(minutes=40),
            [4334.4, 374.4, 4608.0, 1339.2],
            width=4608,
            height=2592,
            embedding=emb_1273,
        ),
        _record(
            "21/IMAG1269.JPG",
            t0 - timedelta(minutes=20),
            [1200.0, 900.0, 1700.0, 1500.0],
            width=4608,
            height=2592,
            embedding=np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        ),
        _record(
            "21/IMAG1273.JPG",
            t0,
            [4262.4, 494.1, 4608.0, 1403.1],
            width=4608,
            height=2592,
            embedding=emb_1273,
        ),
        _record(
            "21/IMAG1274.JPG",
            t0 + timedelta(seconds=1),
            [3736.8, 438.3, 4608.0, 1435.5],
            width=4608,
            height=2592,
            embedding=emb_1274,
        ),
        _record(
            "21/IMAG1275.JPG",
            t0 + timedelta(seconds=2),
            [3313.8, 208.8, 4608.0, 1427.4],
            width=4608,
            height=2592,
            embedding=emb_1275,
        ),
    ]

    grouped = group_job_events(records, gap_seconds=1800)
    by_name = {row["path"]: row for row in grouped}
    current = [by_name[f"21/IMAG127{i}.JPG"] for i in (3, 4, 5)]

    assert len({row["event_id"] for row in grouped}) == 1
    assert len({row["track_id"] for row in current}) == 1
    assert current[0]["track_id"] != by_name["21/IMAG1237.JPG"]["track_id"]
    assert current[0]["track_id"] != by_name["21/IMAG1269.JPG"]["track_id"]
    assert len({row["path"] for row in current}) == 3


def test_pixel_bbox_dimensions_take_priority_and_relative_copy_is_supported():
    t0 = datetime(2026, 4, 11, 22, 0, 0, tzinfo=timezone.utc)
    records = [
        _record(
            "a.jpg",
            t0,
            [100.0, 200.0, 500.0, 600.0],
            width=1000,
            height=1000,
            normalized_box=[900.0, 900.0, 1000.0, 1000.0],
        ),
        _record(
            "b.jpg",
            t0 + timedelta(seconds=1),
            [200.0, 400.0, 1000.0, 1200.0],
            width=2000,
            height=2000,
            normalized_box=[0.9, 0.9, 1.0, 1.0],
        ),
    ]
    grouped = group_job_events(records)
    assert len({row["track_id"] for row in grouped}) == 1

    relative = [
        {
            "path": "unit-a.jpg",
            "box_index": 0,
            "normalized_box": [0.1, 0.2, 0.3, 0.4],
            "raw_embedding": _direction(0.0),
            "datetime": t0.isoformat(),
        },
        {
            "path": "thousand-b.jpg",
            "box_index": 0,
            "normalized_box": [100.0, 200.0, 300.0, 400.0],
            "raw_embedding": _direction(0.0),
            "datetime": (t0 + timedelta(seconds=1)).isoformat(),
        },
    ]
    associate_photo_tracks(relative, "event:normalized")
    assert relative[0]["track_id"] == relative[1]["track_id"]


@pytest.mark.parametrize(("gap_seconds", "same_track"), [(30.0, True), (30.1, False)])
def test_cross_burst_link_is_capped_at_30_seconds(gap_seconds, same_track):
    t0 = datetime(2026, 4, 11, 22, 0, 0, tzinfo=timezone.utc)
    records = [
        _record("a.jpg", t0, [100.0, 200.0, 300.0, 400.0]),
        _record("b.jpg", t0 + timedelta(seconds=gap_seconds), [100.0, 200.0, 300.0, 400.0]),
    ]
    associate_photo_tracks(records, "event:gap")
    assert (records[0]["track_id"] == records[1]["track_id"]) is same_track
    assert records[0]["event_id"] == records[1]["event_id"] == "event:gap"


def test_explicit_burst_id_overrides_automatic_burst_partition():
    t0 = datetime(2026, 4, 11, 22, 0, 0, tzinfo=timezone.utc)
    records = [
        _record("a.jpg", t0, [100.0, 200.0, 300.0, 400.0], burst_id="capture-1"),
        _record(
            "b.jpg",
            t0 + timedelta(seconds=40),
            [100.0, 200.0, 300.0, 400.0],
            burst_id="capture-1",
        ),
    ]
    grouped = group_job_events(records)
    assert grouped[0]["track_id"] == grouped[1]["track_id"]
    assert grouped[0]["burst_id"] == grouped[1]["burst_id"] == "capture-1"


def test_event_partition_remains_30_minutes_while_track_gap_is_stricter():
    t0 = datetime(2026, 4, 11, 22, 0, 0, tzinfo=timezone.utc)
    times = [
        t0,
        t0 + timedelta(minutes=25),
        t0 + timedelta(minutes=50),
        t0 + timedelta(minutes=80),
    ]
    records = [
        _record(f"{index}.jpg", when, [100.0, 200.0, 300.0, 400.0])
        for index, when in enumerate(times)
    ]
    grouped = group_job_events(records, gap_seconds=1800)

    assert len({row["event_id"] for row in grouped[:3]}) == 1
    assert grouped[3]["event_id"] != grouped[0]["event_id"]
    assert len({row["track_id"] for row in grouped[:3]}) == 3


def test_same_frame_boxes_never_share_track_and_multi_targets_stay_distinct():
    t0 = datetime(2026, 4, 11, 22, 0, 0, tzinfo=timezone.utc)
    left_boxes = [
        [100.0, 200.0, 300.0, 500.0],
        [130.0, 210.0, 330.0, 510.0],
        [160.0, 220.0, 360.0, 520.0],
    ]
    right_boxes = [
        [700.0, 600.0, 900.0, 900.0],
        [670.0, 590.0, 870.0, 890.0],
        [640.0, 580.0, 840.0, 880.0],
    ]
    records = []
    for frame, (left, right) in enumerate(zip(left_boxes, right_boxes)):
        when = t0 + timedelta(seconds=frame)
        records.append(_record(f"frame-{frame}.jpg", when, left, box_index=0))
        records.append(_record(f"frame-{frame}.jpg", when, right, box_index=1))

    associate_photo_tracks(records, "event:multi")
    left_ids = {records[index]["track_id"] for index in range(0, 6, 2)}
    right_ids = {records[index]["track_id"] for index in range(1, 6, 2)}
    assert len(left_ids) == 1
    assert len(right_ids) == 1
    assert left_ids.isdisjoint(right_ids)
    assert len({row["track_id"] for row in records}) == 2


def test_cross_burst_matching_uses_direction_to_keep_crossing_targets():
    t0 = datetime(2026, 4, 11, 22, 0, 0, tzinfo=timezone.utc)
    a_boxes = [
        [150.0, 400.0, 250.0, 600.0],
        [200.0, 400.0, 300.0, 600.0],
        [500.0, 400.0, 600.0, 600.0],
        [550.0, 400.0, 650.0, 600.0],
    ]
    b_boxes = [
        [750.0, 400.0, 850.0, 600.0],
        [700.0, 400.0, 800.0, 600.0],
        [400.0, 400.0, 500.0, 600.0],
        [350.0, 400.0, 450.0, 600.0],
    ]
    times = [t0, t0 + timedelta(seconds=1), t0 + timedelta(seconds=7), t0 + timedelta(seconds=8)]
    records = []
    for index, (when, a_box, b_box) in enumerate(zip(times, a_boxes, b_boxes)):
        records.append(_record(f"{index}.jpg", when, a_box, box_index=0))
        records.append(_record(f"{index}.jpg", when, b_box, box_index=1))

    associate_photo_tracks(records, "event:direction")
    a_ids = {records[index]["track_id"] for index in range(0, 8, 2)}
    b_ids = {records[index]["track_id"] for index in range(1, 8, 2)}
    assert len(a_ids) == 1
    assert len(b_ids) == 1
    assert a_ids.isdisjoint(b_ids)


def test_video_relative_sequences_never_switch_to_photo_tracker():
    records = [
        {
            "path": "clip.avi.neri-frame-000000000000",
            "frame_seconds": 0.0,
            "width": 1920,
            "height": 1080,
            "bbox": [100, 100, 300, 300],
        }
    ]
    assert should_use_photo_track_association(records) is False
    assert (
        should_use_photo_track_association(
            [{"path": "photo.jpg", "width": 1920, "height": 1080}]
        )
        is True
    )
