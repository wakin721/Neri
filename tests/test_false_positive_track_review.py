"""Regression tests for reliable-track expansion in ordinary false-positive review."""
from __future__ import annotations

from contextlib import closing, nullcontext
import json
from pathlib import Path
import sqlite3

import pytest

from system.backend import false_positive_review as review
from system.backend.dino_feedback_api import FalsePositiveReviewRequest
from system.dinov3.observation_support import make_dinov3_observation_id
from tests.test_dinov3_box_explanation_and_feedback import _box, _write_detection_db
from tests.test_false_positive_workflow import BASE, FP, camera, post, seed, snapshot


def _save(camera, position):
    file_path, data = camera[3][position]
    with closing(sqlite3.connect(camera[4])) as connection, connection:
        connection.execute(
            "UPDATE detections SET detection_json=? WHERE image_filename=?",
            (json.dumps(data, ensure_ascii=False), file_path.name),
        )


def _edit_box(camera, position, box_index, *, bbox=None, **updates):
    file_path, data = camera[3][position]
    box = data["检测框"][box_index]
    if bbox is not None:
        box["边界框"] = list(bbox)
        box["observation_id"] = make_dinov3_observation_id(file_path, box_index, bbox)
    box.update(updates)
    _save(camera, position)
    return box


def _review_body(camera, *, track_review, scope, burst_positions=()):
    body = dict(seed(camera), scope=scope, track_review=track_review)
    if scope == "burst":
        body["burst_paths"] = [
            str(camera[3][position][0]) for position in burst_positions
        ]
    return body


def test_request_track_review_defaults_false(camera):
    request = FalsePositiveReviewRequest(**seed(camera), scope="camera")
    assert request.track_review is False


def test_camera_track_review_expands_whole_track_and_reverts(camera, monkeypatch):
    client, _, _, rows, database = camera
    original_read_camera = review._read_camera
    allowed_reads = []

    def tracked_read_camera(directory, allowed, **kwargs):
        allowed_reads.append(None if allowed is None else frozenset(allowed))
        return original_read_camera(directory, allowed, **kwargs)

    monkeypatch.setattr(review, "_read_camera", tracked_read_camera)
    rows[0][1]["检测框"][0].update(track_id="shared-track", event_id="event-a")
    _save(camera, 0)
    rows[1][1]["检测框"][0].update(track_id="shared-track", event_id="event-a")
    _save(camera, 1)
    _edit_box(
        camera,
        2,
        1,
        bbox=[8, 8, 48, 48],
        物种="赤狐",
        track_id="shared-track",
        event_id="event-a",
    )
    rows[3][1]["检测框"][0].update(track_id="shared-track", event_id="event-a")
    _save(camera, 3)
    rows[4][1]["检测框"][0].update(
        track_id="shared-track",
        event_id="event-a",
        false_positive_protected=True,
    )
    _save(camera, 4)
    rows[5][1]["检测框"][0].update(track_id="shared-track", event_id="event-b")
    _save(camera, 5)
    prepared = snapshot(database)

    result = post(
        client,
        FP + "review",
        _review_body(camera, track_review=True, scope="camera"),
    )
    assert result["track_review"] is True
    candidates = result["candidates"]
    seed_candidate = next(candidate for candidate in candidates if candidate["seed"])
    expected_paths = {rows[position][0].resolve() for position in (0, 1, 2, 3)}
    assert seed_candidate["linked_count"] == 4
    assert seed_candidate["linked_file_count"] == 4
    assert {Path(path) for path in seed_candidate["linked_paths"]} == expected_paths
    assert seed_candidate["track_id"] == "shared-track"
    assert seed_candidate["only_box"] is True
    assert frozenset() not in allowed_reads

    representative_ids = {candidate["observation_id"] for candidate in candidates}
    non_representatives = {
        rows[1][1]["检测框"][0]["observation_id"],
        rows[2][1]["检测框"][1]["observation_id"],
        rows[3][1]["检测框"][0]["observation_id"],
    }
    assert representative_ids.isdisjoint(non_representatives)

    forged = client.post(
        FP + "apply",
        json={
            "review_id": result["review_id"],
            "observation_ids": [rows[2][1]["检测框"][1]["observation_id"]],
        },
    )
    assert forged.status_code == 400
    sized = client.post(
        FP + "apply",
        json={
            "review_id": result["review_id"],
            "observation_ids": [seed_candidate["observation_id"]],
            "keep_size": "larger",
        },
    )
    assert sized.status_code == 400

    applied = post(
        client,
        FP + "apply",
        {
            "review_id": result["review_id"],
            "observation_ids": [seed_candidate["observation_id"]],
        },
    )
    assert applied["count"] == 4
    assert {Path(path) for path in applied["paths"]} == expected_paths
    expected_ids = {
        rows[0][1]["检测框"][0]["observation_id"],
        rows[1][1]["检测框"][0]["observation_id"],
        rows[2][1]["检测框"][1]["observation_id"],
        rows[3][1]["检测框"][0]["observation_id"],
    }
    assert set(applied["applied_observation_ids"]) == expected_ids

    after = snapshot(database)
    for position, box_index in ((0, 0), (1, 0), (2, 1), (3, 0)):
        box = json.loads(after[rows[position][0].name])["检测框"][box_index]
        assert box["物种"] == "空"
        assert box["feedback_status"] == "confirmed"
        assert "fixed_background_seed" not in box
    assert after[rows[4][0].name] == prepared[rows[4][0].name]
    assert after[rows[5][0].name] == prepared[rows[5][0].name]
    assert (
        json.loads(after[rows[2][0].name])["检测框"][0]
        == json.loads(prepared[rows[2][0].name])["检测框"][0]
    )

    repeated = client.post(
        FP + "apply",
        json={
            "review_id": result["review_id"],
            "observation_ids": [seed_candidate["observation_id"]],
        },
    )
    assert repeated.status_code == 400
    post(
        client,
        BASE + "revert",
        {"feedback_operation_id": applied["operation_id"]},
    )
    assert snapshot(database) == prepared


def test_mixed_tracks_keep_single_seed_and_other_single_candidates(camera):
    client, _, _, rows, _ = camera
    rows[0][1]["检测框"][0].pop("track_id", None)
    _save(camera, 0)
    for position in (1, 2, 3):
        rows[position][1]["检测框"][0].update(
            track_id="shared-track",
            event_id="event-a",
        )
        _save(camera, position)

    result = post(
        client,
        FP + "review",
        _review_body(camera, track_review=True, scope="camera"),
    )
    assert result["track_review"] is True
    candidates = result["candidates"]
    seed_candidate = next(candidate for candidate in candidates if candidate["seed"])
    assert seed_candidate["path"] == str(rows[0][0].resolve())
    assert seed_candidate["linked_count"] == 1
    assert seed_candidate["linked_paths"] == [str(rows[0][0].resolve())]

    grouped = next(candidate for candidate in candidates if candidate["linked_count"] == 3)
    assert grouped["track_id"] == "shared-track"
    offered_paths = {Path(candidate["path"]) for candidate in candidates}
    assert rows[4][0].resolve() in offered_paths
    assert rows[5][0].resolve() in offered_paths
    assert rows[2][0].resolve() not in offered_paths
    assert rows[3][0].resolve() not in offered_paths

    applied = post(
        client,
        FP + "apply",
        {
            "review_id": result["review_id"],
            "observation_ids": [seed_candidate["observation_id"]],
        },
    )
    assert applied["count"] == 1
    assert set(applied["applied_observation_ids"]) == {
        rows[0][1]["检测框"][0]["observation_id"]
    }
    box = json.loads(snapshot(camera[4])[rows[0][0].name])["检测框"][0]
    assert box["物种"] == "空"
    assert "fixed_background_seed" not in box


@pytest.mark.parametrize(
    "mode",
    ["missing", "unconfirmed", "numeric_without_event"],
)
def test_unreliable_tracks_stay_single_and_keep_size_is_preserved(camera, mode):
    client, _, _, rows, database = camera
    for position in (0, 1):
        box = rows[position][1]["检测框"][0]
        if mode == "missing":
            box.pop("track_id", None)
        elif mode == "unconfirmed":
            box.update(
                track_id="shared",
                event_id="event-a",
                tracking_confirmed=False,
            )
        else:
            box.update(track_id="17")
            box.pop("event_id", None)
        _save(camera, position)

    result = post(
        client,
        FP + "review",
        _review_body(camera, track_review=True, scope="camera"),
    )
    assert not result.get("track_review")
    candidates = result["candidates"]
    offered = {candidate["observation_id"] for candidate in candidates}
    assert rows[0][1]["检测框"][0]["observation_id"] in offered
    assert rows[1][1]["检测框"][0]["observation_id"] in offered
    assert all("linked_count" not in candidate for candidate in candidates)

    seed_id = rows[0][1]["检测框"][0]["observation_id"]
    applied = post(
        client,
        FP + "apply",
        {
            "review_id": result["review_id"],
            "observation_ids": [seed_id],
            "keep_size": "larger",
            "recommendation_scores": {seed_id: 0.92},
        },
    )
    assert applied["count"] == 1
    assert "applied_observation_ids" not in applied
    box = json.loads(snapshot(database)[rows[0][0].name])["检测框"][0]
    assert box["物种"] == "空"
    assert "fixed_background_seed" not in box


def test_burst_track_review_stays_inside_burst_scope(camera):
    client, _, _, rows, database = camera
    rows[0][1]["检测框"][0].update(track_id="burst-track", event_id="burst-event")
    _save(camera, 0)
    rows[1][1]["检测框"][0].update(track_id="burst-track", event_id="burst-event")
    _save(camera, 1)
    _edit_box(
        camera,
        2,
        1,
        bbox=[8, 8, 48, 48],
        物种="赤狐",
        track_id="burst-track",
        event_id="burst-event",
    )
    rows[3][1]["检测框"][0].update(track_id="burst-track", event_id="burst-event")
    _save(camera, 3)
    prepared = snapshot(database)

    result = post(
        client,
        FP + "review",
        _review_body(
            camera,
            track_review=True,
            scope="burst",
            burst_positions=(0, 1, 2),
        ),
    )
    assert result["track_review"] is True
    seed_candidate = next(
        candidate for candidate in result["candidates"] if candidate["seed"]
    )
    burst_paths = {rows[position][0].resolve() for position in (0, 1, 2)}
    assert seed_candidate["linked_count"] == 3
    assert {Path(path) for path in seed_candidate["linked_paths"]} == burst_paths

    applied = post(
        client,
        FP + "apply",
        {
            "review_id": result["review_id"],
            "observation_ids": [seed_candidate["observation_id"]],
        },
    )
    assert applied["count"] == 3
    assert {Path(path) for path in applied["paths"]} == burst_paths
    after = snapshot(database)
    burst_ids = set()
    for position, box_index in ((0, 0), (1, 0), (2, 1)):
        box = json.loads(after[rows[position][0].name])["检测框"][box_index]
        assert box["物种"] == "空"
        assert "fixed_background_seed" not in box
        burst_ids.add(box["empty_burst_id"])
    assert len(burst_ids) == 1
    assert after[rows[3][0].name] == prepared[rows[3][0].name]
    assert (
        json.loads(after[rows[2][0].name])["检测框"][0]
        == json.loads(prepared[rows[2][0].name])["检测框"][0]
    )
    post(
        client,
        BASE + "revert",
        {"feedback_operation_id": applied["operation_id"]},
    )
    assert snapshot(database) == prepared


def test_track_review_does_not_merge_different_video_sources(camera, monkeypatch):
    _, directory, _, rows, _ = camera
    bbox = [60, 60, 130, 135]
    video_rows = []
    for name in ("clip-a.mp4", "clip-b.mp4"):
        path = directory / name
        path.write_bytes(b"")
        boxes = [
            _box(
                "赤狐",
                bbox=bbox,
                best="赤狐",
                inference_recipe="tgef",
                observation_id=make_dinov3_observation_id(path, index, bbox),
                frame_index=index,
                track_id="shared-video-track",
                event_id="same-event",
            )
            for index in (0, 1)
        ]
        video_rows.append(
            (
                path,
                {
                    "检测框": boxes,
                    "sequence_completed": True,
                    "width": 320,
                    "height": 240,
                },
            )
        )
    _write_detection_db(directory, list(rows) + video_rows)

    monkeypatch.setattr(review, "camera_index", lambda *_: nullcontext(None))
    monkeypatch.setattr(
        review,
        "_video_preview",
        lambda *args, **kwargs: str(directory / "preview.jpg"),
    )

    def fake_find(records, seed_ref, **kwargs):
        by_name = {path.name: path for path in records}
        return [
            {
                "path": str(seed_ref[0]),
                "index": seed_ref[1],
                "score": 1.0,
                "reason": "种子框",
            },
            {
                "path": str(by_name[video_rows[0][0].name]),
                "index": 0,
                "score": 0.91,
                "reason": "视频一",
            },
            {
                "path": str(by_name[video_rows[1][0].name]),
                "index": 0,
                "score": 0.90,
                "reason": "视频二",
            },
        ]

    monkeypatch.setattr(review, "find_candidates", fake_find)
    result = post(
        camera[0],
        FP + "review",
        _review_body(camera, track_review=True, scope="camera"),
    )
    assert result["track_review"] is True
    video_candidates = [
        candidate
        for candidate in result["candidates"]
        if candidate["path"].endswith(".mp4")
    ]
    assert len(video_candidates) == 2
    linked_paths = [
        {Path(path) for path in candidate["linked_paths"]}
        for candidate in video_candidates
    ]
    assert all(candidate["linked_count"] == 2 for candidate in video_candidates)
    assert all(candidate["linked_file_count"] == 1 for candidate in video_candidates)
    assert linked_paths[0] == {video_rows[0][0].resolve()}
    assert linked_paths[1] == {video_rows[1][0].resolve()}
    assert linked_paths[0].isdisjoint(linked_paths[1])
