"""Regression tests for reliable-track expansion in ordinary false-positive review."""
from __future__ import annotations

from contextlib import closing, nullcontext
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
import time

import pytest

from system.backend import false_positive_review as review
from system.backend.dino_feedback_api import FalsePositiveReviewRequest
from system.dinov3.observation_support import make_dinov3_observation_id
from tests.test_dinov3_box_explanation_and_feedback import _box, _write_detection_db
from tests.test_false_positive_workflow import BASE, FP, camera, post, seed, snapshot, wait_search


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


def _track_seed(camera_state, position, number=0):
    _, data = camera_state[3][position]
    box = data["检测框"][number]
    return dict(
        observation_id=box["observation_id"],
        species=box["物种"],
        track_id=box["track_id"],
        bbox=box["边界框"],
    )


def _mark_track(camera, positions, track_id, event_id):
    for position in positions:
        camera[3][position][1]["检测框"][0].update(
            track_id=track_id,
            event_id=event_id,
        )
        _save(camera, position)


def test_request_track_review_defaults_false(camera):
    request = FalsePositiveReviewRequest(**seed(camera), scope="camera")
    assert request.track_review is False


def test_frame_only_review_never_expands_a_track(camera):
    client, _, _, rows, database = camera
    for pos in (0, 1):
        rows[pos][1]["检测框"][0].update(track_id="shared-track", event_id="event-a")
        _save(camera, pos)
    prepared = snapshot(database)
    result = post(client, FP + "review", _review_body(camera, track_review=True, scope="camera"))
    first, second = [rows[i][1]["检测框"][0]["observation_id"] for i in (0, 1)]
    assert next(c for c in result["candidates"] if c["seed"])["linked_count"] >= 2
    body = {"review_id": result["review_id"], "frame_only": True}
    for bad in [[first, second], ["unknown-id"]]:
        assert client.post(FP + "apply", json={**body, "observation_ids": bad}).status_code == 400
        assert snapshot(database) == prepared
    applied = post(client, FP + "apply", {**body, "observation_ids": [second]})
    assert applied["count"] == 1
    assert applied["applied_observation_ids"] == [second]
    assert snapshot(database)[rows[0][0].name] == prepared[rows[0][0].name]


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


def test_camera_track_review_links_only_explicit_seeds_and_reverts(camera, monkeypatch):
    client, _, _, rows, database = camera
    for position in range(4):
        rows[position][1]["检测框"][0].update(
            track_id="clicked-track",
            event_id="clicked-event",
        )
        _save(camera, position)
    rows[3][1]["检测框"][0]["false_positive_protected"] = True
    _save(camera, 3)
    prepared = snapshot(database)

    clicked = seed(camera, 0)
    selected_positions = (0, 2)
    body = dict(
        clicked,
        scope="camera",
        track_review=True,
        seeds=[_track_seed(camera, position) for position in selected_positions],
    )

    from system.backend import fixed_review
    from system.backend.false_positive_index import CameraIndex

    calls = {"camera_matches": 0, "camera_spatial": 0}
    original_spatial = CameraIndex.camera_candidates

    def record_spatial(index, geometry, check):
        calls["camera_spatial"] += 1
        return original_spatial(index, geometry, check)

    original_find = review.find_candidates

    def record_find(*args, **kwargs):
        calls["camera_matches"] += 1
        return original_find(*args, **kwargs)

    def reject_fixed(*args, **kwargs):
        pytest.fail("同机位轨迹复核不应调用固定背景检索")

    monkeypatch.setattr(CameraIndex, "camera_candidates", record_spatial)
    monkeypatch.setattr(review, "find_candidates", record_find)
    monkeypatch.setattr(fixed_review, "preview_fixed", reject_fixed, raising=False)
    monkeypatch.setattr(
        fixed_review, "find_fixed_candidates", reject_fixed, raising=False
    )

    job = wait_search(client, post(client, FP + "search", body), timeout=10)
    assert job["state"] == "done", job.get("error", job)
    assert calls["camera_spatial"] >= 1
    assert calls["camera_matches"] >= 1
    result = job["result"]
    assert result["track_review"] is True

    candidates = result["candidates"]
    seed_candidates = [candidate for candidate in candidates if candidate["seed"]]
    assert len(seed_candidates) == 1
    representative = seed_candidates[0]
    expected_ids = {
        _track_seed(camera, position)["observation_id"]
        for position in selected_positions
    }
    expected_paths = {
        rows[position][0].resolve() for position in selected_positions
    }
    assert representative["observation_id"] == clicked["observation_id"]
    assert Path(representative["path"]) == rows[0][0].resolve()
    assert representative["track_id"] == "clicked-track"
    assert representative["linked_count"] == 2
    assert representative["linked_file_count"] == 2
    assert {Path(path) for path in representative["linked_paths"]} == expected_paths
    assert {
        view["observation_id"] for view in representative["linked_views"]
    } == expected_ids

    offered_paths = {Path(candidate["path"]) for candidate in candidates}
    assert {rows[4][0].resolve(), rows[5][0].resolve()} <= offered_paths
    assert not offered_paths.intersection({rows[1][0].resolve(), rows[3][0].resolve()})

    applied = post(
        client,
        FP + "apply",
        {
            "review_id": result["review_id"],
            "observation_ids": [representative["observation_id"]],
        },
    )
    assert applied["count"] == 2
    assert set(applied["applied_observation_ids"]) == expected_ids
    assert {Path(path).resolve() for path in applied["paths"]} == expected_paths
    after = snapshot(database)
    for position in selected_positions:
        box = json.loads(after[rows[position][0].name])["检测框"][0]
        assert box["物种"] == "空"
        assert box["feedback_status"] == "confirmed"
        assert "fixed_background_seed" not in box
    for position in (1, 3, 4, 5):
        assert after[rows[position][0].name] == prepared[rows[position][0].name]

    post(client, BASE + "revert", {"feedback_operation_id": applied["operation_id"]})
    assert snapshot(database) == prepared


@pytest.mark.parametrize(
    "mode", ["stale", "cross_camera", "representative_not_seed", "protected", "file_protected"]
)
def test_camera_track_review_rejects_invalid_explicit_seeds(camera, mode):
    client, directory, _, rows, database = camera
    for position in (0, 2):
        rows[position][1]["检测框"][0].update(
            track_id="clicked-track",
            event_id="clicked-event",
        )
        _save(camera, position)
    clicked = seed(camera, 0)
    selected = [_track_seed(camera, 0), _track_seed(camera, 2)]
    payload = dict(clicked, scope="camera", track_review=True, seeds=selected)
    if mode == "stale":
        _edit_box(camera, 2, 0, 物种="家羊")
    elif mode == "cross_camera":
        foreign = directory.parent / "other-camera" / "other.jpg"
        payload["seeds"][1]["observation_id"] = make_dinov3_observation_id(
            foreign, 0, payload["seeds"][1]["bbox"]
        )
    elif mode == "representative_not_seed":
        payload["seeds"] = [selected[1]]
    elif mode == "file_protected":
        rows[2][1]["false_positive_protected"] = True
        _save(camera, 2)
    else:
        _edit_box(camera, 2, 0, false_positive_protected=True)

    prepared = snapshot(database)
    response = client.post(FP + "review", json=payload)
    assert response.status_code == 400, response.text[:400]
    assert snapshot(database) == prepared


def _progressive_body(camera, positions=(0, 2)):
    return dict(seed(camera, 0), scope="camera", track_review=True, progressive=True,
                seeds=[_track_seed(camera, position) for position in positions])


def _wait_done(client, body):
    job = wait_search(client, post(client, FP + "search", body), timeout=10)
    assert job["state"] == "done", job.get("error", job)
    return job


def test_progressive_box_menu_runs_both_matchers_without_modifying_labels(camera):
    client, _, _, _, database = camera
    before = snapshot(database)
    body = dict(seed(camera), scope="camera", track_review=True, progressive=True)
    fast = _wait_done(client, body)["result"]
    assert fast["can_refine"] is True
    other_ids = {c["observation_id"] for c in fast["candidates"] if not c["seed"]}
    combined = _wait_done(client, {"scope": "refine", "review_id": fast["review_id"]})["result"]
    assert combined["matched_ids"] and set(combined["matched_ids"]) <= other_ids
    assert not {c["observation_id"] for c in combined["candidates"]}.intersection(other_ids)
    assert all(not c["seed"] for c in combined["candidates"])
    for result in (fast, combined):
        review.discard_review(result["review_id"])
    assert snapshot(database) == before


def _fast_matches(seed_ref, rows, positions=()):
    return [{"path": str(seed_ref[0]), "index": seed_ref[1], "score": 1.0, "reason": "种子框"}] + [
        {"path": str(rows[p][0]), "index": 0, "score": 0.92, "reason": "快速候选"} for p in positions
    ]


def _fixed_match(rows, positions, *, representative=None, score=.9, seed_indices=(0,)):
    return {"path": rows[positions[0] if representative is None else representative][0], "index": 0,
            "score": score, "reason": "深度候选", "seed_indices": list(seed_indices),
            "members": [(rows[p][0], 0) for p in positions]}


def _box0_ids(rows, positions):
    return {rows[p][1]["检测框"][0]["observation_id"] for p in positions}


def _box0_paths(rows, positions):
    return {rows[p][0].resolve() for p in positions}


def test_progressive_track_review_merges_new_deep_candidates_and_dedupes(camera, monkeypatch):
    from system.backend import fixed_review
    client, directory, _, rows, database = camera
    for p in (0, 1, 2, 3):
        rows[p][1]["检测框"][0].update(track_id="clicked-track", event_id="clicked-event")
    for p in (4, 5):
        rows[p][1]["检测框"][0].update(track_id="fast-other-track", event_id="fast-other-event")
    for p in (6, 7):
        path, bbox = directory / f"img{p}.jpg", [60, 60, 130, 135]
        path.write_bytes(rows[0][0].read_bytes())
        rows.append((path, {"检测框": [
            _box("赤狐", best="赤狐", bbox=bbox, inference_recipe="tgef", event_id="deep-event",
                 track_id="deep-track", observation_id=make_dinov3_observation_id(path, 0, bbox))],
            "sequence_completed": True, "width": 320, "height": 240}))
    _write_detection_db(directory, rows)
    prepared = snapshot(database)
    monkeypatch.setattr(review, "find_candidates",
                        lambda records, seed_ref, **_: _fast_matches(seed_ref, rows, (4, 5)))
    monkeypatch.setattr(fixed_review, "find_fixed_candidates", lambda *_, **__: [
        _fixed_match(rows, (1, 0, 2, 3), representative=1, score=.95),
        _fixed_match(rows, (5, 4), representative=5, score=.94, seed_indices=(1,)),
        _fixed_match(rows, (6, 7), representative=6, score=.93, seed_indices=(0, 1)),
    ])

    fast = _wait_done(client, _progressive_body(camera))["result"]
    assert fast["can_refine"] is True and fast["track_review"] is True
    reps = {Path(c["path"]).resolve(): c for c in fast["candidates"]}
    seed_rep, other_rep = reps[rows[0][0].resolve()], reps[rows[4][0].resolve()]
    assert seed_rep["seed"] is True and other_rep["seed"] is False

    refined = _wait_done(client, {"scope": "refine", "review_id": fast["review_id"]})["result"]
    assert refined["review_id"] != fast["review_id"] and refined["track_review"] is True
    assert len(refined["candidates"]) == 1
    added_rep = refined["candidates"][0]
    assert not added_rep.get("seed") and Path(added_rep["path"]).resolve() == rows[6][0].resolve()
    assert {Path(p).resolve() for p in added_rep["linked_paths"]} == _box0_paths(rows, (6, 7))
    assert set(refined["matched_ids"]) == {other_rep["observation_id"]}
    assert seed_rep["observation_id"] not in refined["matched_ids"]

    payload = {"review_id": refined["review_id"], "observation_ids": [
        seed_rep["observation_id"], other_rep["observation_id"], added_rep["observation_id"]]}
    applied = post(client, FP + "apply", payload)
    selected = (0, 2, 4, 5, 6, 7)
    assert applied["count"] == 6
    assert set(applied["applied_observation_ids"]) == _box0_ids(rows, selected)
    assert {Path(p).resolve() for p in applied["paths"]} == _box0_paths(rows, selected)
    after = snapshot(database)
    for p in (0, 2, 4, 5):
        box = json.loads(after[rows[p][0].name])["检测框"][0]
        assert (box["物种"], box["feedback_status"]) == ("空", "confirmed")
        assert "fixed_background_seed" not in box
    for p in (6, 7):
        box = json.loads(after[rows[p][0].name])["检测框"][0]
        assert (box["物种"], box["feedback_status"]) == ("空", "confirmed")
        assert box["fixed_background_seed"] is True
    for p in (1, 3):
        assert after[rows[p][0].name] == prepared[rows[p][0].name]
    post(client, BASE + "revert", {"feedback_operation_id": applied["operation_id"]})
    assert snapshot(database) == prepared
    review.discard_review(fast["review_id"])


def test_progressive_refine_close_keeps_original_review_usable(camera, monkeypatch):
    from system.backend import fixed_review
    client, _, _, rows, database = camera
    _mark_track(camera, (0, 2), "clicked-track", "clicked-event")
    _mark_track(camera, (4, 5), "deep-track", "deep-event")
    prepared = snapshot(database)
    monkeypatch.setattr(review, "find_candidates",
                        lambda records, seed_ref, **_: _fast_matches(seed_ref, rows))
    monkeypatch.setattr(fixed_review, "find_fixed_candidates",
                        lambda *_, **__: [_fixed_match(rows, (4, 5))])
    fast = _wait_done(client, _progressive_body(camera))["result"]
    assert fast["can_refine"] is True
    original = next(c for c in fast["candidates"] if c["seed"])
    refine_job = _wait_done(client, {"scope": "refine", "review_id": fast["review_id"]})
    refined = refine_job["result"]
    assert refined["review_id"] != fast["review_id"]
    cancelled = client.delete(FP + "search/" + refine_job["job_id"])
    assert cancelled.status_code == 200 and cancelled.json()["state"] == "cancelled"
    assert client.delete(FP + "review/" + refined["review_id"]).status_code == 200
    applied = post(client, FP + "apply", {"review_id": fast["review_id"],
                                          "observation_ids": [original["observation_id"]]})
    assert applied["count"] == 2
    assert {Path(p).resolve() for p in applied["paths"]} == _box0_paths(rows, (0, 2))
    after = snapshot(database)
    for p in (0, 2):
        box = json.loads(after[rows[p][0].name])["检测框"][0]
        assert box["物种"] == "空" and "fixed_background_seed" not in box
    for p in (1, 3, 4, 5):
        assert after[rows[p][0].name] == prepared[rows[p][0].name]
    post(client, BASE + "revert", {"feedback_operation_id": applied["operation_id"]})
    assert snapshot(database) == prepared


@pytest.mark.parametrize("state", ["discarded", "expired"])
def test_progressive_refine_rejects_unavailable_fast_review(camera, monkeypatch, state):
    from system.backend import fixed_review
    client, _, _, rows, _ = camera
    _mark_track(camera, (0, 2), "clicked-track", "clicked-event")
    _mark_track(camera, (4, 5), "deep-track", "deep-event")
    monkeypatch.setattr(review, "find_candidates",
                        lambda records, seed_ref, **_: _fast_matches(seed_ref, rows))
    monkeypatch.setattr(fixed_review, "find_fixed_candidates",
                        lambda *_, **__: [_fixed_match(rows, (4, 5))])
    review_id = _wait_done(client, _progressive_body(camera))["result"]["review_id"]
    try:
        if state == "discarded":
            assert client.delete(FP + "review/" + review_id).status_code == 200
        else:
            review._proposals[review_id] = replace(review._proposals[review_id],
                                                    created=time.monotonic() - 1801)
        response = client.post(FP + "search", json={"scope": "refine", "review_id": review_id})
        if response.status_code == 200:
            assert wait_search(client, response.json(), timeout=10)["state"] == "error"
        else:
            assert response.status_code in {400, 404}, response.text[:400]
    finally:
        review.discard_review(review_id)
