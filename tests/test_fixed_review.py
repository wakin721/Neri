"""Fixed-background search commits only the camera-local, reviewed tracks."""
from contextlib import closing
import json
import sqlite3

import pytest

from system.backend import false_positive_review as review
from system.dinov3.observation_support import make_dinov3_observation_id
from tests.test_false_positive_workflow import BASE, FP, camera, post, snapshot, wait_search


def _seed(cam, pos, number=0):
    path, data = cam[3][pos]
    box = data["检测框"][number]
    return dict(observation_id=box["observation_id"], species=box["物种"],
                track_id=box["track_id"], bbox=box["边界框"])


def _search(cam, *positions):
    return dict(input_path=str(cam[1]), scope="fixed", seeds=[_seed(cam, i) for i in positions])


def _save(cam, pos):
    file, data = cam[3][pos]
    with closing(sqlite3.connect(cam[-1])) as conn, conn:
        conn.execute("UPDATE detections SET detection_json=? WHERE image_filename=?",
                     (json.dumps(data, ensure_ascii=False), file.name))


def _merge_photos(cam, *positions):
    for pos in positions:
        box = cam[3][pos][1]["检测框"][0]
        box.update(track_id="event:camera:first:track_11", event_id="event:camera:first")
        _save(cam, pos)


def test_fixed_job_compacts_tracks_commits_only_checked_and_reverts(camera, monkeypatch):
    from system.backend import fixed_review
    client, directory, _, rows, db = camera
    _merge_photos(camera, 0, 1)
    before = snapshot(db)

    def matches(records, seeds, **kwargs):
        assert len(seeds) == 2
        assert sorted(map(len, seeds)) == [1, 2]
        assert set(records) == {p for p, _ in rows}
        return [
            dict(path=rows[i][0], index=0, members=[(rows[i][0], 0)],
                 score=.94, reason="同位置相似背景", seed_indices=[0, 1])
            for i in (3, 4)
        ]

    monkeypatch.setattr(fixed_review, "find_fixed_candidates", matches)
    job = wait_search(client, post(client, FP+"search", _search(camera, 0, 1, 2)), timeout=10)
    assert job["state"] == "done", job
    result = job["result"]
    assert snapshot(db) == before
    candidates = result["candidates"]
    assert len(candidates) == 4
    assert sum(c["seed"] for c in candidates) == 2
    group = next(c for c in candidates if c["linked_count"] == 2)
    assert group["linked_file_count"] == 2
    assert set(group["linked_paths"]) == {str(rows[0][0]), str(rows[1][0])}
    assert group["seed"]
    assert next(c for c in candidates if c["path"] == str(rows[3][0]))["only_box"]
    chosen = [c["observation_id"] for c in candidates
              if c["seed"] or c["path"] == str(rows[4][0])]
    payload = dict(review_id=result["review_id"], observation_ids=chosen)
    # Injecting an unoffered ID is forbidden even if it exists in the same database.
    bad = dict(payload, observation_ids=[_seed(camera, 4, 1)["observation_id"]])
    assert client.post(FP+"apply", json=bad).status_code == 400
    assert snapshot(db) == before
    applied = post(client, FP+"apply", payload)
    assert applied["count"] == 4
    assert set(applied["applied_observation_ids"]) == {
        _seed(camera, i)["observation_id"] for i in (0, 1, 2, 4)
    }
    assert len(applied["paths"]) == 4
    after = snapshot(db)
    for pos, (file, _) in enumerate(rows):
        if pos not in {0, 1, 2, 4}:
            assert after[file.name] == before[file.name]
            continue
        boxes = json.loads(after[file.name])["检测框"]
        assert boxes[0]["物种"] == "空"
        assert boxes[0]["fixed_background_seed"] is True
        assert boxes[1] == json.loads(before[file.name])["检测框"][1]
    assert client.post(FP+"apply", json=payload).status_code == 400
    post(client, BASE+"revert", {"feedback_operation_id": applied["operation_id"]})
    assert snapshot(db) == before


@pytest.mark.parametrize("mode", ["bbox", "track_id", "species", "foreign", "duplicate",
                                  "manual", "empty", "person", "vehicle", "protected", "pending"])
def test_no_unreviewed_cross_camera_or_protected_seed(camera, mode):
    client, directory, _, rows, db = camera
    box = rows[1][1]["检测框"][0]
    if mode in ("manual", "empty"):
        box.update(feedback_status="confirmed", 物种="空" if mode == "empty" else "赤狐")
    if mode in ("person", "vehicle"):
        box.update(物种="人员" if mode == "person" else "车辆", detector_category=mode)
    if mode == "protected":
        box["false_positive_protected"] = True
    if mode == "pending":
        rows[1][1]["sequence_pending"] = True
    _save(camera, 1)
    payload = _search(camera, 0, 1)
    seed = payload["seeds"][1]
    if mode == "bbox":
        seed["bbox"] = [1, 2, 3, 4]
    if mode == "track_id":
        seed["track_id"] = "changed"
    if mode == "species":
        seed["species"] = "家羊"
    if mode == "duplicate":
        payload["seeds"].append(dict(seed))
    if mode == "foreign":
        payload["input_path"] = str(directory.parent)
        seed["observation_id"] = make_dinov3_observation_id(
            directory.parent / "other" / "other.jpg", 0, seed["bbox"])
    before = snapshot(db)
    assert client.post(FP+"review", json=payload).status_code == 400
    assert snapshot(db) == before


def test_stale_linked_photo_rolls_back_entire_review(camera, monkeypatch):
    from system.backend import fixed_review
    monkeypatch.setattr(fixed_review, "find_fixed_candidates", lambda *a, **kw: [])
    client, _, _, rows, db = camera
    _merge_photos(camera, 0, 1)
    result = post(client, FP+"review", _search(camera, 2, 0, 1))
    assert len(result["candidates"]) == 2
    rows[1][1]["检测框"][0]["feedback_status"] = "confirmed"
    _save(camera, 1)
    before = snapshot(db)
    response = client.post(FP+"apply", json={
        "review_id": result["review_id"],
        "observation_ids": [c["observation_id"] for c in result["candidates"]],
    })
    assert response.status_code == 400
    assert snapshot(db) == before
    assert client.delete(FP+"review/"+result["review_id"]).status_code == 200


def test_fixed_cancelled_before_search_does_not_register_proposal(camera):
    from system.backend.dino_feedback_api import FixedReviewRequest
    from system.backend.false_positive_jobs import SearchCancelled
    before = set(review._proposals)
    with pytest.raises(SearchCancelled):
        review.preview_review(FixedReviewRequest(**_search(camera, 0)), cancelled=lambda: True)
    assert set(review._proposals) == before


def test_fixed_history_marks_new_media_only_as_suspect_and_undo_removes_hint(camera):
    from system.backend.false_positive import annotate_records
    from tests.test_dinov3_box_explanation_and_feedback import _write_detection_db
    client, directory, _, rows, db = camera
    # The photos are deliberately taken on different days, without embeddings.
    result = post(client, FP+"review", _search(camera, 0, 1))
    hits = result["candidates"]
    assert len([h for h in hits if h["seed"]]) == 2
    assert any(not h["seed"] for h in hits)
    saved = post(client, FP+"apply", {
        "review_id": result["review_id"],
        "observation_ids": [h["observation_id"] for h in hits if h["seed"]],
    })
    assert saved["count"] == 2
    future = directory / "future.jpg"
    future.write_bytes(rows[3][0].read_bytes())
    data = json.loads(json.dumps(rows[3][1]))
    data["检测时间"] = "2099-01-01 01:00:00"
    box = data["检测框"][0]
    box.update(track_id="event:future:track_1", event_id="future",
               observation_id=make_dinov3_observation_id(future, 0, box["边界框"]))
    _write_detection_db(directory, [(future, data)])

    def markers():
        records = {directory/name: json.loads(raw) for name, raw in snapshot(db).items()}
        projected = annotate_records(records, set())
        return projected[future]["检测框"][0].get("false_positive")

    before_projection = snapshot(db)
    # A job with only the new file must still find evidence saved on the card.
    from system.backend.job_manager import _fixed_review_results
    from system.backend.models import DetectionItem
    new_item = DetectionItem(
        filename=future.name, path=str(future), file_type="jpg", detection_data=data
    )
    rendered = _fixed_review_results([new_item], cancelled=lambda: False, progress=lambda *_: None)
    assert rendered[0].detection_boxes[0]["false_positive"]["events"] == 2
    assert not rendered[0].detection_boxes[0]["false_positive"]["exclude"]
    assert "false_positive" not in new_item.detection_data["检测框"][0]
    hint = markers()
    assert hint and hint["level"] == "suspect" and not hint["exclude"]
    assert hint["number"] > 0
    assert rendered[0].detection_boxes[0]["false_positive"]["number"] == hint["number"]
    assert hint["events"] == 2
    assert snapshot(db) == before_projection
    post(client, BASE+"revert", {"feedback_operation_id": saved["operation_id"]})
    assert not markers()
    assert _fixed_review_results([new_item], cancelled=lambda: False,
                                 progress=lambda *_: None)[0] is new_item
    assert snapshot(db)["future.jpg"] == before_projection["future.jpg"]
