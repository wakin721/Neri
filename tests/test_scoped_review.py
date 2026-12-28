"""API regression tests for scoped, atomic, reversible box review."""
from __future__ import annotations

from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import sys
from types import ModuleType

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from system.backend import cluster_review as review
from system.backend import dinov3_learning as learning
from system.backend.dino_feedback_api import dino_feedback_router
from system.detection_db import init_db, upsert_detections_bulk
from system.dinov3.observation_support import make_dinov3_observation_id


APPLY = "/api/dino/feedback/scoped-review"
REVERT = "/api/dino/feedback/revert"
TRACK_SUGGESTIONS = "/api/dino/feedback/track-suggestions"
SCORE_KEYS = (
    "置信度",
    "候选项",
    "known_score",
    "threshold",
    "sequence_known_score",
    "model_fingerprint",
    "accepted",
)
REJECTED_SPECIES = {"", "Unknown", "unknown", "拒识/Unknown", "拒识/unknown"}
APPLY_KEYS = {"operation_id", "paths", "count", "items", "affected_species"}
REVERT_KEYS = {
    "operation_id",
    "paths",
    "items",
    "restored_count",
    "affected_species",
}


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))

    def forbidden(*_args, **_kwargs):
        raise AssertionError("scoped review must not stage or schedule learning")

    monkeypatch.setattr(learning, "stage_feedback", forbidden)
    monkeypatch.setattr(learning, "schedule_learning", forbidden)
    monkeypatch.setattr(learning, "update_model", forbidden)
    app = FastAPI()
    app.include_router(dino_feedback_router())
    with TestClient(app) as client:
        yield client


def _save_media(path: Path, *, video: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if video:
        path.write_bytes(b"fake video payload")
    else:
        Image.new("RGB", (80, 80), (70, 90, 110)).save(path)


def _db_path(directory: Path) -> Path:
    return directory / "detections.db"


def _write_db(directory: Path, rows: list[tuple[Path, dict]]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    db_path = _db_path(directory)
    init_db(str(db_path))
    upsert_detections_bulk(
        str(db_path),
        [(path.stem, path.name, data) for path, data in rows],
    )
    return db_path


def _snapshot(*dbs: Path) -> dict[str, dict[str, tuple[str, int | None]]]:
    result: dict[str, dict[str, tuple[str, int | None]]] = {}
    for db_path in dbs:
        with closing(sqlite3.connect(db_path)) as conn:
            rows = conn.execute(
                "SELECT d.image_filename, d.detection_json, v.is_validated "
                "FROM detections AS d "
                "LEFT JOIN validation AS v ON v.image_filename = d.image_filename"
            ).fetchall()
        result[str(db_path)] = {
            filename: (raw, None if validated is None else int(validated))
            for filename, raw, validated in rows
        }
    return result


def _read_data(db_path: Path, filename: str) -> dict:
    with closing(sqlite3.connect(db_path)) as conn:
        raw = conn.execute(
            "SELECT detection_json FROM detections WHERE image_filename = ?",
            (filename,),
        ).fetchone()[0]
    return json.loads(raw)


def _set_validated(db_path: Path, filename: str, value: int) -> None:
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "INSERT OR REPLACE INTO validation(image_filename, is_validated) "
            "VALUES(?, ?)",
            (filename, value),
        )


def _boxes_by_id(data: dict) -> dict[str, dict]:
    return {
        str(box.get("observation_id") or ""): box
        for box in data.get("检测框", [])
        if isinstance(box, dict)
    }


def _score_projection(box: dict) -> dict:
    return {key: deepcopy(box.get(key)) for key in SCORE_KEYS if key in box}


def _summary_counts(data: dict) -> dict[str, int]:
    names = str(data.get("物种名称") or "").strip()
    counts = str(data.get("物种数量") or "").strip()
    if not names or names == "空":
        return {}
    return {
        name.strip(): int(count.strip())
        for name, count in zip(
            names.split(","),
            counts.split(","),
            strict=True,
        )
        if name.strip()
    }


def _box(
    path: Path,
    index: int,
    bbox: list[float],
    *,
    species: str = "Unknown",
    accepted: bool | None = None,
    confidence: float = 0.314159,
    track_id: str | None = None,
    frame_index: int | None = None,
    detector_category: str | None = None,
    with_cluster: bool = True,
    extra: dict | None = None,
) -> tuple[str, dict]:
    observation_id = make_dinov3_observation_id(path, index, bbox)
    if accepted is None:
        accepted = species not in REJECTED_SPECIES
    candidate = {
        "name": species,
        "conf": confidence,
        "within_score": 0.271828,
        "ridge_score": -0.161803,
        "accepted": accepted,
        "observation_id": observation_id,
    }
    candidates = [candidate]
    if detector_category:
        candidate.update(
            source="detector_category",
            classification_source="detector_category",
            detector_category=detector_category,
            confidence_kind="detector_confidence",
            gate_mode="detector",
        )
    else:
        candidate.update(source="dinov3_ridge_within", gate_mode="sequence")
    if species in REJECTED_SPECIES:
        candidates.append(
            {
                "name": "家羊",
                "conf": 0.223606,
                "within_score": 0.173205,
                "ridge_score": -0.141421,
                "accepted": False,
            }
        )
    box = {
        "物种": species,
        "置信度": confidence,
        "边界框": list(bbox),
        "候选项": candidates,
        "observation_id": observation_id,
        "accepted": accepted,
        "predicted_species": "Unknown" if species in REJECTED_SPECIES else species,
        "known_score": 0.123456,
        "threshold": -0.234567,
        "sequence_known_score": 0.345678,
        "model_fingerprint": "fp-scoped",
    }
    if track_id is not None:
        box["track_id"] = str(track_id)
    if frame_index is not None:
        box["frame_index"] = int(frame_index)
    if detector_category:
        box.update(
            source="detector_category",
            classification_source="detector_category",
            detector_category=detector_category,
            predicted_species=species,
            best_known_species=species,
        )
    if with_cluster and species in REJECTED_SPECIES and not detector_category:
        box["rejection_cluster"] = {
            "cluster_id": "run-86:1",
            "candidate_number": 1,
            "model_fingerprint": "fp-scoped",
            "event_count": 5,
            "min_cluster_events": 3,
            "density_verified": True,
            "is_noise": False,
            "status": "clustered",
            "run_id": "run-86",
        }
    if extra:
        box.update(extra)
    return observation_id, box


def _payload(
    root: Path,
    *,
    scope: str,
    species: str,
    operation_id: str,
    selected: list[tuple[Path, dict]],
) -> dict:
    identifiers = [str(box["observation_id"]) for _path, box in selected]
    return {
        "input_path": str(root),
        "feedback_operation_id": operation_id,
        "species_name": species,
        "scope": scope,
        "observation_ids": identifiers,
        "previous_boxes": {
            str(box["observation_id"]): list(box["边界框"])
            for _path, box in selected
        },
        "previous_species": {
            str(box["observation_id"]): str(box.get("物种") or "")
            for _path, box in selected
        },
        "previous_tracks": {
            str(box["observation_id"]): str(box["track_id"]).strip()
            for _path, box in selected
            if str(box.get("track_id") or "").strip()
        },
    }


def _assert_apply_response(
    response,
    *,
    operation_id: str,
    paths: list[Path],
    count: int,
) -> dict:
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == APPLY_KEYS
    assert body["operation_id"] == operation_id
    assert body["count"] == count
    assert set(body["paths"]) == {str(path.resolve()) for path in paths}
    assert len(body["items"]) == len(paths)
    assert body["affected_species"] == []
    return body


def _assert_revert_response(
    response,
    *,
    operation_id: str,
    paths: list[Path],
    count: int,
) -> dict:
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == REVERT_KEYS
    assert body["operation_id"] == operation_id
    assert body["restored_count"] == count
    assert set(body["paths"]) == {str(path.resolve()) for path in paths}
    assert len(body["items"]) == len(paths)
    assert body["affected_species"] == []
    return body


def test_group_86_complete_preserves_known_species_and_people_dedupes_video_and_undoes_group(
    api,
    tmp_path,
):
    root = tmp_path / "group-86"
    photo_one = root / "cam-1" / "one.jpg"
    photo_two = root / "cam-2" / "two.jpg"
    photo_three = root / "cam-3" / "three.jpg"
    video = root / "cam-4" / "clip.mp4"
    for path in (photo_one, photo_two, photo_three):
        _save_media(path)
    _save_media(video, video=True)

    _, p1_person = _box(
        photo_one, 0, [4, 4, 24, 24], species="人员", detector_category="person"
    )
    _, p1_sheep = _box(photo_one, 1, [30, 4, 50, 24], species="家羊", accepted=True)
    p1_sheep["rejection_cluster"] = {"is_noise": True, "status": "noise"}
    _, p1_rejected = _box(photo_one, 2, [56, 4, 76, 24])
    _, p1_unsent = _box(photo_one, 3, [4, 50, 24, 70], species="家羊",
                         extra={"feedback_status": "confirmed"})
    db_one = _write_db(
        photo_one.parent,
        [
            (
                photo_one,
                {
                    "检测框": [p1_person, p1_sheep, p1_rejected, p1_unsent],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )

    _, p2_vehicle = _box(
        photo_two, 0, [4, 4, 34, 24], species="车辆", detector_category="vehicle"
    )
    _, p2_rejected = _box(photo_two, 1, [40, 4, 70, 24])
    db_two = _write_db(
        photo_two.parent,
        [
            (
                photo_two,
                {
                    "检测框": [p2_vehicle, p2_rejected],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )

    _, p3_sheep = _box(photo_three, 0, [4, 4, 30, 24], species="家羊", accepted=True)
    _, p3_rejected = _box(photo_three, 1, [36, 4, 66, 24])
    db_three = _write_db(
        photo_three.parent,
        [
            (
                photo_three,
                {
                    "检测框": [p3_sheep, p3_rejected],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )

    _, v_person = _box(
        video,
        0,
        [5, 5, 25, 25],
        species="人员",
        detector_category="person",
        track_id="person-1",
        frame_index=0,
    )
    _, v_sheep = _box(
        video,
        1,
        [35, 5, 55, 25],
        species="家羊",
        accepted=True,
        track_id="sheep-1",
        frame_index=0,
    )
    _, v_reject_0 = _box(
        video, 2, [60, 5, 80, 25], track_id="track-7", frame_index=0
    )
    _, v_reject_1 = _box(
        video, 3, [61, 6, 81, 26], track_id="track-7", frame_index=10
    )
    _, v_reject_2 = _box(
        video, 4, [62, 7, 82, 27], track_id="track-7", frame_index=20
    )
    _, v_unsent = _box(
        video,
        5,
        [10, 50, 30, 70],
        species="家羊",
        accepted=True,
        frame_index=30,
        track_id="sheep-1",
        extra={"feedback_status": "confirmed"},
    )
    db_video = _write_db(
        video.parent,
        [
            (
                video,
                {
                    "检测框": [
                        v_person,
                        v_sheep,
                        v_reject_0,
                        v_reject_1,
                        v_reject_2,
                        v_unsent,
                    ],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    dbs = [db_one, db_two, db_three, db_video]
    before = _snapshot(*dbs)

    selected = [
        (photo_one, p1_person),
        (photo_one, p1_sheep),
        (photo_one, p1_rejected),
        (photo_two, p2_vehicle),
        (photo_two, p2_rejected),
        (photo_three, p3_sheep),
        (photo_three, p3_rejected),
        (video, v_person),
        (video, v_sheep),
        (video, v_reject_0),
        (video, v_reject_1),
        (video, v_reject_2),
    ]
    root_payload = _payload(
        root,
        scope="complete",
        species="岩羊",
        operation_id="cr:group-86",
        selected=selected,
    )
    # A stale preview missing an unreviewed frame must not complete a file.
    incomplete = _payload(root, scope="complete", species="岩羊",
                          operation_id="cr:incomplete-86", selected=selected[:-1])
    assert api.post(APPLY, json=incomplete).status_code == 400
    assert _snapshot(*dbs) == before
    applied = api.post(APPLY, json=root_payload)
    _assert_apply_response(
        applied,
        operation_id="cr:group-86",
        paths=[photo_one, photo_two, photo_three, video],
        count=len(selected),
    )

    by_file = {
        photo_one: _boxes_by_id(_read_data(db_one, photo_one.name)),
        photo_two: _boxes_by_id(_read_data(db_two, photo_two.name)),
        photo_three: _boxes_by_id(_read_data(db_three, photo_three.name)),
        video: _boxes_by_id(_read_data(db_video, video.name)),
    }
    for path, before_box in selected:
        after_box = by_file[path][before_box["observation_id"]]
        if before_box["物种"] in REJECTED_SPECIES:
            assert after_box["物种"] == "岩羊", (path.name, before_box["observation_id"])
        else:
            assert after_box["物种"] == before_box["物种"]
        assert after_box["feedback_status"] == "confirmed"
        assert after_box["label_source"] == "scoped_review"
        assert _score_projection(after_box) == _score_projection(before_box)

    assert by_file[photo_one][p1_unsent["observation_id"]] == p1_unsent
    assert by_file[video][v_unsent["observation_id"]] == v_unsent
    assert _summary_counts(_read_data(db_video, video.name)) == {
        "人员": 1,
        "家羊": 1,
        "岩羊": 1,
    }
    assert _summary_counts(_read_data(db_two, photo_two.name)) == {
        "车辆": 1,
        "岩羊": 1,
    }

    reverted = api.post(REVERT, json={"feedback_operation_id": "cr:group-86"})
    _assert_revert_response(
        reverted,
        operation_id="cr:group-86",
        paths=[photo_one, photo_two, photo_three, video],
        count=len(selected),
    )
    assert _snapshot(*dbs) == before


def test_rejected_scope_only_changes_selected_rejected_animals(api, tmp_path):
    root = tmp_path / "rejected"
    valid_photo = root / "cam-a" / "valid.jpg"
    known_photo = root / "cam-b" / "known.jpg"
    _save_media(valid_photo)
    _save_media(known_photo)

    _, rejected = _box(valid_photo, 0, [10, 10, 30, 30])
    _, known = _box(valid_photo, 1, [40, 10, 60, 30], species="家羊", accepted=True)
    _, unsent = _box(valid_photo, 2, [70, 10, 90, 30])
    db_valid = _write_db(
        valid_photo.parent,
        [
            (
                valid_photo,
                {
                    "检测框": [rejected, known, unsent],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )

    _, known_only = _box(
        known_photo, 0, [10, 10, 30, 30], species="家羊", accepted=True
    )
    db_known = _write_db(
        known_photo.parent,
        [
            (
                known_photo,
                {
                    "检测框": [known_only],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    before_known = _snapshot(db_known)

    body = _payload(
        root,
        scope="rejected",
        species="岩羊",
        operation_id="cr:rejected-only",
        selected=[(valid_photo, rejected)],
    )
    applied = api.post(APPLY, json=body)
    _assert_apply_response(
        applied,
        operation_id="cr:rejected-only",
        paths=[valid_photo],
        count=1,
    )
    after = _read_data(db_valid, valid_photo.name)
    by_id = _boxes_by_id(after)
    assert by_id[rejected["observation_id"]]["物种"] == "岩羊"
    assert by_id[rejected["observation_id"]]["feedback_status"] == "confirmed"
    assert _score_projection(by_id[rejected["observation_id"]]) == _score_projection(
        rejected
    )
    assert by_id[known["observation_id"]] == known
    assert by_id[unsent["observation_id"]] == unsent

    invalid_body = _payload(
        root,
        scope="rejected",
        species="岩羊",
        operation_id="cr:rejected-known",
        selected=[(known_photo, known_only)],
    )
    failed = api.post(APPLY, json=invalid_body)
    assert failed.status_code == 400, failed.text
    assert _snapshot(db_known) == before_known


def test_mixed_overlap_cannot_commit_across_video_frames(api, tmp_path):
    root = tmp_path / "clip"
    video = root / "cam" / "night.mov"
    _save_media(video, video=True)
    _, first = _box(video, 0, [10, 10, 90, 90], frame_index=3)
    _, later = _box(video, 1, [20, 20, 40, 40], frame_index=4)
    db = _write_db(video.parent, [(video, {"检测框": [first, later], "sequence_completed": True})])
    before = _snapshot(db)
    body = _payload(root, scope="rejected", species="岩羊", operation_id="cr:cross-frame",
                    selected=[(video, first), (video, later)])
    body["empty_observation_ids"] = [later["observation_id"]]
    result = api.post(APPLY, json=body)
    assert result.status_code == 400 and "同一帧" in result.text
    assert _snapshot(db) == before


def test_cluster_overlap_writes_only_the_two_chosen_boxes(api, tmp_path):
    root = tmp_path / "cluster"
    photo = root / "cam" / "three.jpg"
    _save_media(photo)
    _, big = _box(photo, 0, [10, 10, 90, 90])
    _, small = _box(photo, 1, [35, 20, 55, 40])
    _, extra = _box(photo, 2, [72, 1, 85, 14])
    db = _write_db(photo.parent, [(photo, {"检测框": [big, small, extra], "sequence_completed": True})])
    before = _snapshot(db)
    body = _payload(root, scope="rejected", species="岩羊", operation_id="cr:cluster-two",
                    selected=[(photo, big), (photo, small)])
    body["cluster_id"] = "run-86:1"
    body["empty_observation_ids"] = [small["observation_id"]]
    for key in ("scope", "previous_species", "previous_tracks"):
        del body[key]
    response = api.post("/api/dino/feedback/cluster-review", json=body)
    _assert_apply_response(response, operation_id="cr:cluster-two", paths=[photo], count=2)
    boxes = _boxes_by_id(_read_data(db, photo.name))
    assert boxes[big["observation_id"]]["物种"] == "岩羊"
    assert boxes[small["observation_id"]]["物种"] == "空"
    assert boxes[extra["observation_id"]] == extra
    _assert_revert_response(api.post(REVERT, json={"feedback_operation_id": "cr:cluster-two"}),
                            operation_id="cr:cluster-two", paths=[photo], count=2)
    assert _snapshot(db) == before


def test_overlap_mixed_write_is_atomic_idempotent_and_reversible(api, tmp_path):
    root = tmp_path / "overlap"
    photo = root / "cam" / "same.jpg"
    _save_media(photo)
    _, animal = _box(photo, 0, [10, 10, 90, 90])
    _, fragment = _box(photo, 1, [35, 20, 55, 40])
    _, nearby = _box(photo, 2, [70, 5, 79, 15])
    db = _write_db(photo.parent, [(photo, {"检测框": [animal, fragment, nearby],
                                           "sequence_completed": True})])
    before = _snapshot(db)
    body = _payload(root, scope="animals", species="岩羊", operation_id="cr:overlap",
                    selected=[(photo, animal), (photo, fragment)])
    for invalid in ([nearby["observation_id"]], body["observation_ids"]):
        bad = api.post(APPLY, json={**body, "empty_observation_ids": invalid})
        assert bad.status_code == 400
        assert _snapshot(db) == before
    body["empty_observation_ids"] = [fragment["observation_id"]]
    for _ in range(2):
        _assert_apply_response(api.post(APPLY, json=body), operation_id="cr:overlap",
                               paths=[photo], count=2)
    different = api.post(APPLY, json={**body, "empty_observation_ids": [animal["observation_id"]]})
    assert different.status_code == 400
    boxes = _boxes_by_id(_read_data(db, photo.name))
    assert boxes[animal["observation_id"]]["物种"] == "岩羊"
    assert boxes[fragment["observation_id"]]["物种"] == "空"
    assert boxes[nearby["observation_id"]] == nearby
    _assert_revert_response(api.post(REVERT, json={"feedback_operation_id": "cr:overlap"}),
                            operation_id="cr:overlap", paths=[photo], count=2)
    assert _snapshot(db) == before


def test_animals_scope_only_relabels_selected_animals(api, tmp_path):
    root = tmp_path / "animals"
    photo = root / "cam" / "animals.jpg"
    _save_media(photo)

    _, rejected = _box(photo, 0, [10, 10, 30, 30])
    _, known = _box(photo, 1, [40, 10, 60, 30], species="家羊", accepted=True)
    _, person = _box(
        photo, 2, [70, 10, 90, 30], species="人员", detector_category="person"
    )
    _, vehicle = _box(
        photo, 3, [10, 50, 30, 70], species="车辆", detector_category="vehicle"
    )
    _, unsent = _box(photo, 4, [40, 50, 60, 70])
    db_path = _write_db(
        photo.parent,
        [
            (
                photo,
                {
                    "检测框": [rejected, known, person, vehicle, unsent],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )

    body = _payload(
        root,
        scope="animals",
        species="岩羊",
        operation_id="cr:animals",
        selected=[(photo, rejected), (photo, known)],
    )
    applied = api.post(APPLY, json=body)
    _assert_apply_response(
        applied,
        operation_id="cr:animals",
        paths=[photo],
        count=2,
    )
    after = _read_data(db_path, photo.name)
    by_id = _boxes_by_id(after)
    for original in (rejected, known):
        updated = by_id[original["observation_id"]]
        assert updated["物种"] == "岩羊"
        assert updated["feedback_status"] == "confirmed"
        assert _score_projection(updated) == _score_projection(original)
    assert by_id[person["observation_id"]] == person
    assert by_id[vehicle["observation_id"]] == vehicle
    assert by_id[unsent["observation_id"]] == unsent


def test_track_scope_requires_one_video_and_one_nonempty_track(api, tmp_path):
    root = tmp_path / "track"
    clip = root / "cam-video" / "clip.mp4"
    other_clip = root / "cam-other" / "other.mp4"
    photo = root / "cam-photo" / "photo.jpg"
    _save_media(clip, video=True)
    _save_media(other_clip, video=True)
    _save_media(photo)

    _, track_0 = _box(clip, 0, [10, 10, 30, 30], track_id="track-a", frame_index=0)
    _, track_1 = _box(clip, 1, [11, 10, 31, 30], track_id="track-a", frame_index=10)
    _, other_track = _box(
        clip, 2, [50, 10, 70, 30], track_id="track-b", frame_index=20
    )
    _, no_track = _box(
        clip,
        3,
        [10, 50, 30, 70],
        species="家羊",
        accepted=True,
        frame_index=30,
    )
    db_clip = _write_db(
        clip.parent,
        [
            (
                clip,
                {
                    "检测框": [track_0, track_1, other_track, no_track],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    _, other_video_box = _box(
        other_clip, 0, [10, 10, 30, 30], track_id="track-a", frame_index=0
    )
    db_other = _write_db(
        other_clip.parent,
        [
            (
                other_clip,
                {
                    "检测框": [other_video_box],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    _, photo_tracked = _box(
        photo, 0, [10, 10, 30, 30], track_id="track-a", frame_index=0
    )
    db_photo = _write_db(
        photo.parent,
        [
            (
                photo,
                {
                    "检测框": [photo_tracked],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    dbs = [db_clip, db_other, db_photo]
    before = _snapshot(*dbs)

    body = _payload(
        root,
        scope="track",
        species="岩羊",
        operation_id="cr:track",
        selected=[(clip, track_0), (clip, track_1)],
    )
    applied = api.post(APPLY, json=body)
    _assert_apply_response(
        applied,
        operation_id="cr:track",
        paths=[clip],
        count=2,
    )
    by_id = _boxes_by_id(_read_data(db_clip, clip.name))
    for original in (track_0, track_1):
        updated = by_id[original["observation_id"]]
        assert updated["物种"] == "岩羊"
        assert updated["feedback_status"] == "confirmed"
        assert _score_projection(updated) == _score_projection(original)
    assert by_id[other_track["observation_id"]] == other_track
    assert by_id[no_track["observation_id"]] == no_track
    reverted = api.post(REVERT, json={"feedback_operation_id": "cr:track"})
    _assert_revert_response(
        reverted,
        operation_id="cr:track",
        paths=[clip],
        count=2,
    )
    assert _snapshot(*dbs) == before

    invalid_selections = [
        (
            "cross-video",
            "cr:track-cross-video",
            [(clip, track_0), (other_clip, other_video_box)],
        ),
        (
            "different-tracks",
            "cr:track-different",
            [(clip, track_0), (clip, other_track)],
        ),
        (
            "photo",
            "cr:track-photo",
            [(photo, photo_tracked)],
        ),
        (
            "empty-track",
            "cr:track-empty",
            [(clip, no_track)],
        ),
    ]
    for _name, operation_id, selected in invalid_selections:
        invalid_body = _payload(
            root,
            scope="track",
            species="岩羊",
            operation_id=operation_id,
            selected=selected,
        )
        failed = api.post(APPLY, json=invalid_body)
        assert failed.status_code == 400, (operation_id, failed.text)
        assert _snapshot(*dbs) == before


@pytest.mark.parametrize("scope", ["rejected", "animals", "track"])
def test_empty_species_only_marks_selected_boxes_for_first_three_scopes(
    api,
    tmp_path,
    scope,
):
    root = tmp_path / f"empty-{scope}"
    if scope == "track":
        media = root / "cam" / "clip.mp4"
        _save_media(media, video=True)
        _, selected_0 = _box(media, 0, [10, 10, 30, 30], track_id="t-1", frame_index=0)
        _, selected_1 = _box(media, 1, [12, 10, 32, 30], track_id="t-1", frame_index=10)
        _, unselected = _box(
            media, 2, [50, 10, 70, 30], track_id="t-2", frame_index=20
        )
        selected = [(media, selected_0), (media, selected_1)]
        unselected_boxes = [unselected]
    elif scope == "animals":
        media = root / "cam" / "photo.jpg"
        _save_media(media)
        _, selected_0 = _box(media, 0, [10, 10, 30, 30])
        _, selected_1 = _box(
            media, 1, [40, 10, 60, 30], species="家羊", accepted=True
        )
        _, unselected = _box(
            media, 2, [70, 10, 90, 30], species="人员", detector_category="person"
        )
        selected = [(media, selected_0), (media, selected_1)]
        unselected_boxes = [unselected]
    else:
        media = root / "cam" / "photo.jpg"
        _save_media(media)
        _, selected_0 = _box(media, 0, [10, 10, 30, 30])
        _, unselected = _box(media, 1, [40, 10, 60, 30])
        selected = [(media, selected_0)]
        unselected_boxes = [unselected]

    data = {
        "检测框": [box for _path, box in selected] + unselected_boxes,
        "sequence_completed": True,
        "sequence_pending": False,
    }
    db_path = _write_db(media.parent, [(media, data)])
    before = _snapshot(db_path)
    operation_id = f"cr:empty-{scope}"
    body = _payload(
        root,
        scope=scope,
        species="空",
        operation_id=operation_id,
        selected=selected,
    )
    applied = api.post(APPLY, json=body)
    _assert_apply_response(
        applied,
        operation_id=operation_id,
        paths=[media],
        count=len(selected),
    )
    by_id = _boxes_by_id(_read_data(db_path, media.name))
    for _path, original in selected:
        updated = by_id[original["observation_id"]]
        assert updated["物种"] == "空"
        assert updated["feedback_status"] == "confirmed"
        assert _score_projection(updated) == _score_projection(original)
    for original in unselected_boxes:
        assert by_id[original["observation_id"]] == original
    reverted = api.post(REVERT, json={"feedback_operation_id": operation_id})
    _assert_revert_response(
        reverted,
        operation_id=operation_id,
        paths=[media],
        count=len(selected),
    )
    assert _snapshot(db_path) == before


def test_complete_rejects_empty_species_atomically(api, tmp_path):
    root = tmp_path / "complete-empty"
    photo = root / "cam" / "photo.jpg"
    _save_media(photo)
    _, rejected = _box(photo, 0, [10, 10, 30, 30])
    _, known = _box(photo, 1, [40, 10, 60, 30], species="家羊", accepted=True)
    _, person = _box(
        photo, 2, [70, 10, 90, 30], species="人员", detector_category="person"
    )
    db_path = _write_db(
        photo.parent,
        [
            (
                photo,
                {
                    "检测框": [rejected, known, person],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    before = _snapshot(db_path)
    body = _payload(
        root,
        scope="complete",
        species="空",
        operation_id="cr:complete-empty",
        selected=[(photo, rejected), (photo, known), (photo, person)],
    )
    failed = api.post(APPLY, json=body)
    assert failed.status_code == 400, failed.text
    assert _snapshot(db_path) == before


@pytest.mark.parametrize(
    "scope",
    ["rejected", "animals", "track", "complete"],
)
@pytest.mark.parametrize(
    "protection",
    [
        "confirmed",
        "manual_empty",
        "auto_excluded",
        "false_positive_protected",
        "whole_image",
        "validated",
    ],
)
def test_all_scopes_protect_manual_labels_auto_exclusion_and_validated_files(
    api,
    tmp_path,
    scope,
    protection,
):
    root = tmp_path / f"protect-{scope}-{protection}"
    video = root / "cam" / "clip.mp4"
    _save_media(video, video=True)
    _, valid_box = _box(video, 0, [10, 10, 30, 30], track_id="shared", frame_index=0)
    if protection == "confirmed":
        _, protected_box = _box(
            video,
            1,
            [40, 10, 60, 30],
            species="赤狐",
            accepted=True,
            track_id="shared",
            frame_index=10,
            extra={
                "feedback_status": "confirmed",
                "label_source": "box_annotation",
            },
        )
    elif protection == "manual_empty":
        _, protected_box = _box(
            video,
            1,
            [40, 10, 60, 30],
            species="空",
            accepted=False,
            track_id="shared",
            frame_index=10,
            extra={
                "feedback_status": "confirmed",
                "label_source": "box_annotation",
            },
        )
    elif protection == "auto_excluded":
        _, protected_box = _box(
            video,
            1,
            [40, 10, 60, 30],
            track_id="shared",
            frame_index=10,
            extra={"false_positive": {"level": "high", "exclude": True}},
        )
    elif protection == "false_positive_protected":
        _, protected_box = _box(
            video,
            1,
            [40, 10, 60, 30],
            track_id="shared",
            frame_index=10,
            extra={"false_positive_protected": True},
        )
    else:
        _, protected_box = _box(
            video,
            1,
            [40, 10, 60, 30],
            track_id="shared",
            frame_index=10,
        )
    data = {
        "检测框": [valid_box, protected_box],
        "sequence_completed": True,
        "sequence_pending": False,
    }
    if protection == "whole_image":
        data["image_annotation"] = {
            "source": "human",
            "species": "赤狐",
            "count": "1",
        }
    db_path = _write_db(video.parent, [(video, data)])
    if protection == "validated":
        _set_validated(db_path, video.name, 1)
    before = _snapshot(db_path)
    operation_id = f"cr:protect-{scope}-{protection}"
    body = _payload(
        root,
        scope=scope,
        species="岩羊",
        operation_id=operation_id,
        selected=[(video, valid_box), (video, protected_box)],
    )
    failed = api.post(APPLY, json=body)
    assert failed.status_code == 400, (scope, protection, failed.text)
    assert _snapshot(db_path) == before


@pytest.mark.parametrize("scope", ["rejected", "animals", "track"])
def test_selection_scopes_protect_person_and_vehicle(api, tmp_path, scope):
    root = tmp_path / f"category-{scope}"
    video = root / "cam" / "clip.mp4"
    _save_media(video, video=True)
    _, animal = _box(video, 0, [10, 10, 30, 30], track_id="shared", frame_index=0)
    _, person = _box(
        video,
        1,
        [40, 10, 60, 30],
        species="人员",
        detector_category="person",
        track_id="shared",
        frame_index=10,
    )
    _, vehicle = _box(
        video,
        2,
        [70, 10, 100, 30],
        species="车辆",
        detector_category="vehicle",
        track_id="shared",
        frame_index=20,
    )
    db_path = _write_db(
        video.parent,
        [
            (
                video,
                {
                    "检测框": [animal, person, vehicle],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    before = _snapshot(db_path)
    operation_id = f"cr:category-{scope}"
    body = _payload(
        root,
        scope=scope,
        species="岩羊",
        operation_id=operation_id,
        selected=[(video, animal), (video, person), (video, vehicle)],
    )
    failed = api.post(APPLY, json=body)
    assert failed.status_code == 400, (scope, failed.text)
    assert _snapshot(db_path) == before


def test_scoped_review_needs_no_features_or_model_and_preserves_model_scores(
    api,
    tmp_path,
    monkeypatch,
):
    def forbidden_model_load(*_args, **_kwargs):
        raise AssertionError("scoped review without a model path must not load one")

    monkeypatch.setattr(review, "_load_model", forbidden_model_load)
    root = tmp_path / "featureless"
    photo = root / "cam" / "plain.jpg"
    _save_media(photo)
    _, box = _box(photo, 0, [12, 14, 44, 48], with_cluster=False)
    box.pop("model_fingerprint", None)
    box.pop("predicted_species", None)
    db_path = _write_db(
        photo.parent,
        [
            (
                photo,
                {
                    "检测框": [box],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    body = _payload(
        root,
        scope="complete",
        species="岩羊",
        operation_id="cr:featureless",
        selected=[(photo, box)],
    )
    assert "classification_model_path" not in body
    applied = api.post(APPLY, json=body)
    _assert_apply_response(
        applied,
        operation_id="cr:featureless",
        paths=[photo],
        count=1,
    )
    after_data = _read_data(db_path, photo.name)
    after_box = after_data["检测框"][0]
    assert after_box["物种"] == "岩羊"
    assert after_box["feedback_status"] == "confirmed"
    assert _score_projection(after_box) == _score_projection(box)
    assert "fp_features" not in after_data


def test_stale_selection_is_rejected_atomically_across_files(api, tmp_path):
    root = tmp_path / "stale"
    photo_one = root / "cam-a" / "one.jpg"
    photo_two = root / "cam-b" / "two.jpg"
    _save_media(photo_one)
    _save_media(photo_two)
    _, box_one = _box(photo_one, 0, [10, 10, 30, 30])
    _, box_two = _box(photo_two, 0, [40, 40, 60, 60])
    db_one = _write_db(
        photo_one.parent,
        [
            (
                photo_one,
                {
                    "检测框": [box_one],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    db_two = _write_db(
        photo_two.parent,
        [
            (
                photo_two,
                {
                    "检测框": [box_two],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    before = _snapshot(db_one, db_two)
    selected = [(photo_one, box_one), (photo_two, box_two)]

    stale_box = _payload(
        root,
        scope="animals",
        species="岩羊",
        operation_id="cr:stale-box",
        selected=selected,
    )
    stale_box["previous_boxes"][box_two["observation_id"]] = [1.0, 2.0, 3.0, 4.0]
    failed = api.post(APPLY, json=stale_box)
    assert failed.status_code == 400, failed.text
    assert _snapshot(db_one, db_two) == before

    stale_species = _payload(
        root,
        scope="animals",
        species="岩羊",
        operation_id="cr:stale-species",
        selected=selected,
    )
    stale_species["previous_species"][box_two["observation_id"]] = "过期物种"
    failed = api.post(APPLY, json=stale_species)
    assert failed.status_code == 400, failed.text
    assert _snapshot(db_one, db_two) == before

    stale_id = make_dinov3_observation_id(photo_two, 0, [1.0, 1.0, 2.0, 2.0])
    stale_identifier = _payload(
        root,
        scope="animals",
        species="岩羊",
        operation_id="cr:stale-id",
        selected=selected,
    )
    old_id = box_two["observation_id"]
    stale_identifier["observation_ids"] = [box_one["observation_id"], stale_id]
    stale_identifier["previous_boxes"][stale_id] = stale_identifier[
        "previous_boxes"
    ].pop(old_id)
    stale_identifier["previous_species"][stale_id] = stale_identifier[
        "previous_species"
    ].pop(old_id)
    failed = api.post(APPLY, json=stale_identifier)
    assert failed.status_code == 400, failed.text
    assert _snapshot(db_one, db_two) == before


def test_track_scope_rejects_stale_track_identity_atomically(api, tmp_path):
    root = tmp_path / "stale-track"
    video = root / "cam" / "clip.mp4"
    _save_media(video, video=True)
    _, box_zero = _box(video, 0, [10, 10, 30, 30], track_id="track-a", frame_index=0)
    _, box_one = _box(video, 1, [12, 10, 32, 30], track_id="track-a", frame_index=10)
    db_path = _write_db(
        video.parent,
        [
            (
                video,
                {
                    "检测框": [box_zero, box_one],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    before = _snapshot(db_path)
    body = _payload(
        root,
        scope="track",
        species="岩羊",
        operation_id="cr:stale-track",
        selected=[(video, box_zero), (video, box_one)],
    )
    body["previous_tracks"][box_one["observation_id"]] = "track-old"
    failed = api.post(APPLY, json=body)
    assert failed.status_code == 400, failed.text
    assert _snapshot(db_path) == before


def test_invalid_box_rejects_whole_selection_atomically(api, tmp_path):
    root = tmp_path / "invalid-box"
    photo = root / "cam" / "photo.jpg"
    _save_media(photo)
    _, valid_box = _box(photo, 0, [10, 10, 30, 30])
    _, invalid_box = _box(photo, 1, [40, 40, 40, 60])
    db_path = _write_db(
        photo.parent,
        [
            (
                photo,
                {
                    "检测框": [valid_box, invalid_box],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    before = _snapshot(db_path)
    body = _payload(
        root,
        scope="complete",
        species="岩羊",
        operation_id="cr:invalid-box",
        selected=[(photo, valid_box), (photo, invalid_box)],
    )
    failed = api.post(APPLY, json=body)
    assert failed.status_code == 400, failed.text
    assert _snapshot(db_path) == before


def test_write_failure_rolls_back_all_files_and_allows_retry(
    api,
    tmp_path,
    monkeypatch,
):
    root = tmp_path / "retry"
    photo_one = root / "cam-a" / "one.jpg"
    photo_two = root / "cam-b" / "two.jpg"
    _save_media(photo_one)
    _save_media(photo_two)
    _, box_one = _box(photo_one, 0, [10, 10, 30, 30])
    _, box_two = _box(photo_two, 0, [40, 40, 60, 60])
    db_one = _write_db(
        photo_one.parent,
        [
            (
                photo_one,
                {
                    "检测框": [box_one],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    db_two = _write_db(
        photo_two.parent,
        [
            (
                photo_two,
                {
                    "检测框": [box_two],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    before = _snapshot(db_one, db_two)
    body = _payload(
        root,
        scope="complete",
        species="岩羊",
        operation_id="cr:partial-retry",
        selected=[(photo_one, box_one), (photo_two, box_two)],
    )
    original_replace = review._replace_detection
    written: list[Path] = []

    def interrupted(*args, **kwargs):
        original_replace(*args, **kwargs)
        path = kwargs.get("path")
        if path is None and len(args) >= 2:
            path = args[1]
        written.append(Path(path))
        if len(written) == 2:
            raise sqlite3.OperationalError("simulated interruption")

    with monkeypatch.context() as patch:
        patch.setattr(review, "_replace_detection", interrupted)
        failed = api.post(APPLY, json=body)
    assert failed.status_code == 409, failed.text
    assert len(written) == 2
    assert _snapshot(db_one, db_two) == before

    retried = api.post(APPLY, json=body)
    _assert_apply_response(
        retried,
        operation_id="cr:partial-retry",
        paths=[photo_one, photo_two],
        count=2,
    )
    reverted = api.post(REVERT, json={"feedback_operation_id": "cr:partial-retry"})
    _assert_revert_response(
        reverted,
        operation_id="cr:partial-retry",
        paths=[photo_one, photo_two],
        count=2,
    )
    assert _snapshot(db_one, db_two) == before


def test_keep_scope_preserves_original_species_without_learning(api, tmp_path):
    root = tmp_path / "keep"
    photo_one = root / "cam-a" / "sheep.jpg"
    photo_two = root / "cam-b" / "fox.jpg"
    _save_media(photo_one)
    _save_media(photo_two)
    _, sheep = _box(
        photo_one,
        0,
        [10, 10, 30, 30],
        species="家羊",
        accepted=True,
    )
    _, fox = _box(
        photo_two,
        0,
        [40, 10, 60, 30],
        species="赤狐",
        accepted=True,
    )
    db_one = _write_db(
        photo_one.parent,
        [
            (
                photo_one,
                {
                    "检测框": [sheep],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    db_two = _write_db(
        photo_two.parent,
        [
            (
                photo_two,
                {
                    "检测框": [fox],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    selected = [(photo_one, sheep), (photo_two, fox)]
    body = _payload(
        root,
        scope="keep",
        species="保留原识别",
        operation_id="cr:keep-original",
        selected=selected,
    )
    applied = api.post(APPLY, json=body)
    _assert_apply_response(
        applied,
        operation_id="cr:keep-original",
        paths=[photo_one, photo_two],
        count=2,
    )

    after = {
        photo_one: _boxes_by_id(_read_data(db_one, photo_one.name)),
        photo_two: _boxes_by_id(_read_data(db_two, photo_two.name)),
    }
    for path, original in selected:
        updated = after[path][original["observation_id"]]
        assert updated["物种"] == original["物种"]
        assert updated["物种"] != "保留原识别"
        assert updated["feedback_status"] == "confirmed"
        assert updated["label_source"] == "scoped_review"
        assert updated["cluster_review_operation"] == "cr:keep-original"
        assert updated["learning_eligible"] is False
        assert updated["accepted"] is True
        assert _score_projection(updated) == _score_projection(original)
    assert _summary_counts(_read_data(db_one, photo_one.name)) == {"家羊": 1}
    assert _summary_counts(_read_data(db_two, photo_two.name)) == {"赤狐": 1}


def test_keep_scope_requires_sentinel_and_blocks_literal_species_elsewhere(
    api,
    tmp_path,
):
    root = tmp_path / "keep-label"
    photo = root / "cam" / "photo.jpg"
    _save_media(photo)
    _, animal = _box(photo, 0, [10, 10, 30, 30], species="家羊", accepted=True)
    db_path = _write_db(
        photo.parent,
        [
            (
                photo,
                {
                    "检测框": [animal],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    before = _snapshot(db_path)

    wrong_keep_label = _payload(
        root,
        scope="keep",
        species="岩羊",
        operation_id="cr:keep-wrong-label",
        selected=[(photo, animal)],
    )
    assert api.post(APPLY, json=wrong_keep_label).status_code == 400
    assert _snapshot(db_path) == before

    literal_species = _payload(
        root,
        scope="animals",
        species="保留原识别",
        operation_id="cr:literal-keep-label",
        selected=[(photo, animal)],
    )
    assert api.post(APPLY, json=literal_species).status_code == 400
    assert _snapshot(db_path) == before


@pytest.mark.parametrize(
    "invalid_kind",
    [
        "not_accepted",
        "rejected",
        "person",
        "vehicle",
        "confirmed",
        "auto_excluded",
        "false_positive_protected",
    ],
)
def test_keep_scope_rejects_whole_batch_when_any_target_is_not_editable(
    api,
    tmp_path,
    invalid_kind,
):
    root = tmp_path / f"keep-invalid-{invalid_kind}"
    valid_photo = root / "cam-a" / "valid.jpg"
    invalid_photo = root / "cam-b" / "invalid.jpg"
    _save_media(valid_photo)
    _save_media(invalid_photo)
    _, valid = _box(
        valid_photo,
        0,
        [10, 10, 30, 30],
        species="家羊",
        accepted=True,
    )
    if invalid_kind == "not_accepted":
        _, invalid = _box(
            invalid_photo,
            0,
            [40, 10, 60, 30],
            species="家羊",
            accepted=False,
        )
    elif invalid_kind == "rejected":
        _, invalid = _box(
            invalid_photo,
            0,
            [40, 10, 60, 30],
            species="Unknown",
            accepted=False,
        )
    elif invalid_kind == "person":
        _, invalid = _box(
            invalid_photo,
            0,
            [40, 10, 60, 30],
            species="人员",
            detector_category="person",
        )
    elif invalid_kind == "vehicle":
        _, invalid = _box(
            invalid_photo,
            0,
            [40, 10, 60, 30],
            species="车辆",
            detector_category="vehicle",
        )
    elif invalid_kind == "confirmed":
        _, invalid = _box(
            invalid_photo,
            0,
            [40, 10, 60, 30],
            species="赤狐",
            accepted=True,
            extra={
                "feedback_status": "confirmed",
                "label_source": "box_annotation",
            },
        )
    elif invalid_kind == "auto_excluded":
        _, invalid = _box(
            invalid_photo,
            0,
            [40, 10, 60, 30],
            species="赤狐",
            accepted=True,
            extra={"false_positive": {"level": "high", "exclude": True}},
        )
    else:
        _, invalid = _box(
            invalid_photo,
            0,
            [40, 10, 60, 30],
            species="赤狐",
            accepted=True,
            extra={"false_positive_protected": True},
        )
    db_valid = _write_db(
        valid_photo.parent,
        [
            (
                valid_photo,
                {
                    "检测框": [valid],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    db_invalid = _write_db(
        invalid_photo.parent,
        [
            (
                invalid_photo,
                {
                    "检测框": [invalid],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    before = _snapshot(db_valid, db_invalid)
    body = _payload(
        root,
        scope="keep",
        species="保留原识别",
        operation_id=f"cr:keep-invalid-{invalid_kind}",
        selected=[(valid_photo, valid), (invalid_photo, invalid)],
    )
    failed = api.post(APPLY, json=body)
    assert failed.status_code == 400, failed.text
    assert _snapshot(db_valid, db_invalid) == before


def test_keep_receipts_are_idempotent_and_batch_revert_is_atomic(api, tmp_path):
    root = tmp_path / "keep-batch"
    photo_one = root / "cam-a" / "one.jpg"
    photo_two = root / "cam-b" / "two.jpg"
    _save_media(photo_one)
    _save_media(photo_two)
    _, box_one = _box(
        photo_one,
        0,
        [10, 10, 30, 30],
        species="家羊",
        accepted=True,
    )
    _, box_two = _box(
        photo_two,
        0,
        [40, 10, 60, 30],
        species="赤狐",
        accepted=True,
    )
    db_one = _write_db(
        photo_one.parent,
        [
            (
                photo_one,
                {
                    "检测框": [box_one],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    db_two = _write_db(
        photo_two.parent,
        [
            (
                photo_two,
                {
                    "检测框": [box_two],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    before = _snapshot(db_one, db_two)
    body = _payload(
        root,
        scope="keep",
        species="保留原识别",
        operation_id="cr:keep-idempotent",
        selected=[(photo_one, box_one), (photo_two, box_two)],
    )
    first = api.post(APPLY, json=body)
    _assert_apply_response(
        first,
        operation_id="cr:keep-idempotent",
        paths=[photo_one, photo_two],
        count=2,
    )
    after_apply = _snapshot(db_one, db_two)
    retried = api.post(APPLY, json=body)
    _assert_apply_response(
        retried,
        operation_id="cr:keep-idempotent",
        paths=[photo_one, photo_two],
        count=2,
    )
    assert retried.json() == first.json()
    assert _snapshot(db_one, db_two) == after_apply

    conflict = _payload(
        root,
        scope="animals",
        species="野猪",
        operation_id="cr:keep-idempotent",
        selected=[(photo_one, box_one), (photo_two, box_two)],
    )
    failed_conflict = api.post(APPLY, json=conflict)
    assert failed_conflict.status_code == 400, failed_conflict.text
    assert "操作号已使用" in failed_conflict.json()["detail"]
    assert _snapshot(db_one, db_two) == after_apply

    reverted = api.post(
        REVERT,
        json={"feedback_operation_id": "cr:keep-idempotent"},
    )
    _assert_revert_response(
        reverted,
        operation_id="cr:keep-idempotent",
        paths=[photo_one, photo_two],
        count=2,
    )
    assert _snapshot(db_one, db_two) == before
    reverted_again = api.post(
        REVERT,
        json={"feedback_operation_id": "cr:keep-idempotent"},
    )
    _assert_revert_response(
        reverted_again,
        operation_id="cr:keep-idempotent",
        paths=[photo_one, photo_two],
        count=2,
    )
    assert reverted_again.json() == reverted.json()
    assert _snapshot(db_one, db_two) == before

    after_revert = api.post(APPLY, json=body)
    assert after_revert.status_code == 400, after_revert.text
    assert "已撤销" in after_revert.json()["detail"]
    assert _snapshot(db_one, db_two) == before


@pytest.mark.parametrize(
    "guard",
    ["coordinates", "species", "track", "missing_track"],
)
def test_keep_scope_rejects_stale_snapshot_guards_atomically(
    api,
    tmp_path,
    guard,
):
    root = tmp_path / f"keep-guard-{guard}"
    clip_one = root / "cam-a" / "one.mp4"
    clip_two = root / "cam-b" / "two.mp4"
    _save_media(clip_one, video=True)
    _save_media(clip_two, video=True)
    _, box_one = _box(
        clip_one,
        0,
        [10, 10, 30, 30],
        species="家羊",
        accepted=True,
        track_id="track-a",
        frame_index=0,
    )
    _, box_two = _box(
        clip_two,
        0,
        [40, 10, 60, 30],
        species="赤狐",
        accepted=True,
        track_id="track-b",
        frame_index=0,
    )
    db_one = _write_db(
        clip_one.parent,
        [
            (
                clip_one,
                {
                    "检测框": [box_one],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    db_two = _write_db(
        clip_two.parent,
        [
            (
                clip_two,
                {
                    "检测框": [box_two],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    before = _snapshot(db_one, db_two)
    body = _payload(
        root,
        scope="keep",
        species="保留原识别",
        operation_id=f"cr:keep-guard-{guard}",
        selected=[(clip_one, box_one), (clip_two, box_two)],
    )
    identifier = box_two["observation_id"]
    if guard == "coordinates":
        body["previous_boxes"][identifier] = [1.0, 2.0, 3.0, 4.0]
    elif guard == "species":
        body["previous_species"][identifier] = "过期物种"
    elif guard == "track":
        body["previous_tracks"][identifier] = "track-old"
    else:
        body["previous_tracks"].pop(identifier)
    failed = api.post(APPLY, json=body)
    assert failed.status_code == 400, failed.text
    assert _snapshot(db_one, db_two) == before


def test_track_suggestions_route_delegates_lazy_implementation(
    api,
    monkeypatch,
):
    calls = []

    def suggest_tracks(request):
        calls.append(request)
        return {
            "suggestions": {
                "target-observation": {
                    "species": "家羊",
                    "similarity": 0.875,
                }
            }
        }

    module = ModuleType("system.backend.track_suggestions")
    module.suggest_tracks = suggest_tracks
    monkeypatch.setitem(sys.modules, module.__name__, module)
    payload = {
        "input_path": "E:/dataset",
        "queries": [
            {
                "observation_id": "target-observation",
                "references": {
                    "家羊": ["ref-1"],
                    "赤狐": ["ref-2", "ref-3", "ref-4"],
                },
            }
        ],
    }
    response = api.post(TRACK_SUGGESTIONS, json=payload)
    assert response.status_code == 200, response.text
    assert response.json() == {
        "suggestions": {
            "target-observation": {
                "species": "家羊",
                "similarity": 0.875,
            }
        }
    }
    assert len(calls) == 1
    request = calls[0]
    assert request.input_path == "E:/dataset"
    assert request.queries[0].observation_id == "target-observation"
    assert request.queries[0].references == {
        "家羊": ["ref-1"],
        "赤狐": ["ref-2", "ref-3", "ref-4"],
    }


@pytest.mark.parametrize(
    "queries",
    [
        [],
        [{"observation_id": "target", "references": {}}],
        [
            {
                "observation_id": "target",
                "references": {
                    "家羊": ["ref-1"],
                    "赤狐": ["ref-2"],
                    "岩羊": ["ref-3"],
                },
            }
        ],
        [{"observation_id": "target", "references": {"家羊": []}}],
        [
            {
                "observation_id": "target",
                "references": {
                    "家羊": ["ref-1", "ref-2", "ref-3", "ref-4"],
                },
            }
        ],
        [{"observation_id": " ", "references": {"家羊": ["ref-1"]}}],
        [{"observation_id": "target", "references": {" ": ["ref-1"]}}],
        [{"observation_id": "target", "references": {"家羊": [" "]}}],
    ],
)
def test_track_suggestions_validates_query_limits(api, queries):
    response = api.post(
        TRACK_SUGGESTIONS,
        json={"input_path": "E:/dataset", "queries": queries},
    )
    assert response.status_code == 422, response.text


def test_track_suggestions_rejects_more_than_one_hundred_queries(api):
    query = {
        "observation_id": "target",
        "references": {"家羊": ["ref-1"]},
    }
    response = api.post(
        TRACK_SUGGESTIONS,
        json={"input_path": "E:/dataset", "queries": [query] * 101},
    )
    assert response.status_code == 422, response.text
