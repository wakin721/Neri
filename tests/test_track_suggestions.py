"""Tests for conservative persisted-feature track suggestions."""
from __future__ import annotations

import base64
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from system.backend import track_suggestions
from system.detection_db import get_db_path
from system.dinov3.observation_support import make_dinov3_observation_id


FINGERPRINT_A = "a" * 64 + ":" + "1" * 64
FINGERPRINT_B = "b" * 64 + ":" + "2" * 64
BBOX = [10.0, 20.0, 110.0, 120.0]
DIM = 32


def test_suggestion_route_scores_saved_vectors_without_changing_records(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from system.backend.dino_feedback_api import dino_feedback_router

    camera = tmp_path / "camera"
    ids = _write_camera(camera, [
        ("target.jpg", [_box()], {"fp_features": {"0": _feature(_basis())}}),
        ("fox.jpg", [_box(species="赤狐", accepted=True)],
         {"fp_features": {"0": _feature(_vector(.96))}}),
        ("horse.jpg", [_box(species="家马", accepted=True)],
         {"fp_features": {"0": _feature(_vector(.55))}}),
    ])
    target = ids["target.jpg"][0]
    payload = {
        "input_path": str(camera),
        "queries": [{
            "observation_id": target,
            "references": {"赤狐": ids["fox.jpg"], "家马": ids["horse.jpg"]},
        }],
    }
    db = Path(get_db_path(str(camera)))
    before = db.read_bytes()
    app = FastAPI()
    app.include_router(dino_feedback_router())
    with TestClient(app) as client:
        response = client.post("/api/dino/feedback/track-suggestions", json=payload)
    assert response.status_code == 200, response.text
    suggestion = response.json()["suggestions"][target]
    assert suggestion["species"] == "赤狐"
    assert suggestion["similarity"] == pytest.approx(.96, abs=.01)
    assert db.read_bytes() == before


def _vector(cosine: float, *, dim: int = DIM, offset: int = 0) -> np.ndarray:
    values = np.zeros(dim, dtype=np.float32)
    values[offset] = cosine
    values[offset + 1] = math.sqrt(max(0.0, 1.0 - cosine * cosine))
    return values


def _basis(*, dim: int = DIM, offset: int = 0) -> np.ndarray:
    values = np.zeros(dim, dtype=np.float32)
    values[offset] = 1.0
    return values


def _encode_int8(vector: np.ndarray) -> str:
    values = np.asarray(vector, dtype=np.float32).reshape(-1)
    scale = float(np.max(np.abs(values)))
    codes = np.rint(values / max(scale, 1e-12) * 127.0).astype(np.int8)
    return base64.b64encode(codes.tobytes()).decode("ascii")


def _feature(vector: np.ndarray, bbox: list[float] = BBOX) -> dict:
    return {"bbox": list(bbox), "int8": _encode_int8(vector)}


def _box(
    *,
    bbox: list[float] = BBOX,
    species: str = "Unknown",
    fingerprint: str | None = FINGERPRINT_A,
    **extra,
) -> dict:
    value = {
        "物种": species,
        "置信度": 0.5,
        "边界框": list(bbox),
        "accepted": False,
        "sequence_pending": False,
    }
    if fingerprint is not None:
        value["model_fingerprint"] = fingerprint
    value.update(extra)
    return value


def _write_camera(
    folder: Path,
    items: list[tuple[str, list[dict], dict | None]],
) -> dict[str, list[str]]:
    folder.mkdir(parents=True, exist_ok=True)
    db_path = Path(get_db_path(str(folder)))
    observation_ids: dict[str, list[str]] = {}
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS detections("
            "base_name TEXT PRIMARY KEY, image_filename TEXT, "
            "detection_json TEXT, updated_at TEXT)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS validation("
            "image_filename TEXT PRIMARY KEY, is_validated INTEGER, validated_at TEXT)"
        )
        for filename, boxes, extra in items:
            media_path = folder / filename
            media_path.write_bytes(b"fake-media")
            for box_index, box in enumerate(boxes):
                box["observation_id"] = make_dinov3_observation_id(
                    media_path,
                    box_index,
                    box["边界框"],
                )
            observation_ids[filename] = [
                box["observation_id"] for box in boxes
            ]
            payload = {
                "物种名称": "Unknown",
                "物种数量": str(len(boxes)),
                "最低置信度": "0.400",
                "检测框": boxes,
                "sequence_pending": False,
                "sequence_completed": True,
                "sequence_status": "complete",
            }
            if extra:
                payload.update(extra)
            conn.execute(
                "INSERT OR REPLACE INTO detections("
                "base_name, image_filename, detection_json, updated_at) "
                "VALUES(?,?,?,?)",
                (
                    media_path.stem,
                    media_path.name,
                    json.dumps(payload, ensure_ascii=False),
                    "2026-12-23T00:00:00Z",
                ),
            )
            conn.execute(
                "INSERT OR REPLACE INTO validation("
                "image_filename, is_validated, validated_at) VALUES(?,?,?)",
                (media_path.name, 0, None),
            )
    return observation_ids


def _request(root: Path, queries: list[SimpleNamespace]) -> SimpleNamespace:
    return SimpleNamespace(input_path=str(root), queries=queries)


def _query(
    observation_id: str,
    references: dict[str, list[str]],
) -> SimpleNamespace:
    return SimpleNamespace(
        observation_id=observation_id,
        references=references,
    )


def _read_detection(db_path: Path, filename: str) -> dict:
    with closing(sqlite3.connect(db_path)) as conn:
        row = conn.execute(
            "SELECT detection_json FROM detections WHERE image_filename=?",
            (filename,),
        ).fetchone()
    assert row is not None
    return json.loads(row[0])


def _write_detection(db_path: Path, filename: str, payload: dict) -> None:
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "UPDATE detections SET detection_json=? WHERE image_filename=?",
            (json.dumps(payload, ensure_ascii=False), filename),
        )


def test_strong_same_space_suggestion_reads_each_file_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    root = tmp_path / "survey"
    camera = root / "camera-a"
    ids = _write_camera(
        camera,
        [
            (
                "group.jpg",
                [
                    _box(fingerprint=FINGERPRINT_A),
                    _box(species="岩羊", fingerprint=FINGERPRINT_A),
                    _box(species="岩羊", fingerprint=FINGERPRINT_A),
                ],
                {
                    "fp_features": {
                        "0": _feature(_basis()),
                        "1": _feature(_basis()),
                        "2": _feature(_basis()),
                    }
                },
            )
        ],
    )
    read_paths: list[Path] = []
    original_review_json = track_suggestions.review_json

    def counting_review_json(path: Path) -> str:
        read_paths.append(path)
        return original_review_json(path)

    monkeypatch.setattr(track_suggestions, "review_json", counting_review_json)
    target, reference_one, reference_two = ids["group.jpg"]
    result = track_suggestions.suggest_tracks(
        _request(
            root,
            [
                _query(
                    target,
                    {"岩羊": [reference_one, reference_two]},
                )
            ],
        )
    )
    assert read_paths == [camera / "group.jpg"]
    assert set(result) == {"suggestions"}
    assert result["suggestions"] == {
        target: {"species": "岩羊", "similarity": pytest.approx(1.0)}
    }


def test_weak_ambiguous_and_inconsistent_references_are_omitted(tmp_path: Path):
    root = tmp_path / "survey"
    camera = root / "camera-a"
    boxes = [
        _box(fingerprint=FINGERPRINT_A),
        _box(species="岩羊", fingerprint=FINGERPRINT_A),
        _box(fingerprint=FINGERPRINT_A),
        _box(species="岩羊", fingerprint=FINGERPRINT_A),
        _box(species="鹅喉羚", fingerprint=FINGERPRINT_A),
        _box(fingerprint=FINGERPRINT_A),
        _box(species="岩羊", fingerprint=FINGERPRINT_A),
        _box(species="岩羊", fingerprint=FINGERPRINT_A),
        _box(fingerprint=FINGERPRINT_A),
        _box(species="岩羊", fingerprint=FINGERPRINT_A),
        _box(species="鹅喉羚", fingerprint=FINGERPRINT_A),
    ]
    vectors = [
        _basis(),
        _vector(0.60),
        _basis(),
        _vector(0.86),
        _vector(0.82),
        _basis(),
        _basis(),
        _vector(0.20),
        _basis(),
        _basis(),
        _vector(0.80),
    ]
    ids = _write_camera(
        camera,
        [
            (
                "thresholds.jpg",
                boxes,
                {
                    "fp_features": {
                        str(index): _feature(vector)
                        for index, vector in enumerate(vectors)
                    }
                },
            )
        ],
    )["thresholds.jpg"]
    weak_target = ids[0]
    close_target = ids[2]
    multi_target = ids[5]
    clear_target = ids[8]
    result = track_suggestions.suggest_tracks(
        _request(
            root,
            [
                _query(weak_target, {"岩羊": [ids[1]]}),
                _query(close_target, {"岩羊": [ids[3]], "鹅喉羚": [ids[4]]}),
                _query(multi_target, {"岩羊": [ids[6], ids[7]]}),
                _query(
                    clear_target,
                    {"岩羊": [ids[9]], "鹅喉羚": [ids[10]]},
                ),
            ],
        )
    )
    assert set(result["suggestions"]) == {clear_target}
    suggestion = result["suggestions"][clear_target]
    assert suggestion["species"] == "岩羊"
    assert suggestion["similarity"] == pytest.approx(1.0, abs=0.01)


def test_model_dimension_and_unknown_source_mismatches_are_not_mixed(
    tmp_path: Path,
):
    root = tmp_path / "survey"
    camera = root / "camera-a"
    ids = _write_camera(
        camera,
        [
            (
                "spaces.jpg",
                [
                    _box(fingerprint=FINGERPRINT_A),
                    _box(species="岩羊", fingerprint=FINGERPRINT_A),
                    _box(fingerprint=FINGERPRINT_A),
                    _box(species="岩羊", fingerprint=FINGERPRINT_A),
                    _box(species="鹅喉羚", fingerprint=FINGERPRINT_B),
                    _box(fingerprint=FINGERPRINT_A),
                    _box(species="岩羊", fingerprint=FINGERPRINT_A),
                    _box(fingerprint=FINGERPRINT_A),
                    _box(species="岩羊", fingerprint=FINGERPRINT_A),
                ],
                {
                    "fp_features": {
                        "0": _feature(_basis()),
                        "1": _feature(_basis()),
                        "2": _feature(_basis()),
                        "3": _feature(_basis()),
                        "4": _feature(_basis()),
                        "5": _feature(_basis()),
                        "6": _feature(_basis(dim=64)),
                        "7": _feature(_basis()),
                        "8": _feature(_basis()),
                    }
                },
            ),
            (
                "unknown-target.jpg",
                [_box(fingerprint="unknown")],
                {"fp_features": {"0": _feature(_basis())}},
            ),
            (
                "unknown-reference.jpg",
                [_box(species="岩羊", fingerprint="unknown")],
                {"fp_features": {"0": _feature(_basis())}},
            ),
        ],
    )
    main = ids["spaces.jpg"]
    unknown_target = ids["unknown-target.jpg"][0]
    unknown_reference = ids["unknown-reference.jpg"][0]
    result = track_suggestions.suggest_tracks(
        _request(
            root,
            [
                _query(main[0], {"岩羊": [main[1]]}),
                _query(main[2], {"岩羊": [main[3]], "鹅喉羚": [main[4]]}),
                _query(main[5], {"岩羊": [main[6]]}),
                _query(unknown_target, {"岩羊": [unknown_reference]}),
            ],
        )
    )
    assert set(result["suggestions"]) == {main[0]}


def test_self_and_same_track_representative_are_not_compared(tmp_path: Path):
    root = tmp_path / "survey"
    camera = root / "camera-a"
    ids = _write_camera(
        camera,
        [
            (
                "self.jpg",
                [_box(species="岩羊", fingerprint=FINGERPRINT_A)],
                {"fp_features": {"0": _feature(_basis())}},
            ),
            (
                "clip.mp4",
                [
                    _box(species="岩羊", fingerprint=FINGERPRINT_A, track_id="track-1"),
                    _box(species="岩羊", fingerprint=FINGERPRINT_A, track_id="track-1"),
                ],
                {
                    "classification_scope": "video_track",
                    "fp_features": {
                        "track:track-1": _feature(_basis()),
                    },
                },
            ),
        ],
    )
    self_id = ids["self.jpg"][0]
    first_track, second_track = ids["clip.mp4"]
    result = track_suggestions.suggest_tracks(
        _request(
            root,
            [
                _query(self_id, {"岩羊": [self_id]}),
                _query(first_track, {"岩羊": [second_track]}),
            ],
        )
    )
    assert result == {"suggestions": {}}


def test_unidentified_and_legacy_spaces_are_not_compared_even_in_same_file(
    tmp_path: Path,
):
    root = tmp_path / "survey"
    camera = root / "camera-a"
    ids = _write_camera(
        camera,
        [
            (
                "unidentified.jpg",
                [
                    _box(fingerprint=None),
                    _box(species="岩羊", fingerprint=None),
                ],
                {"fp_features": {"0": _feature(_basis()), "1": _feature(_basis())}},
            ),
            (
                "legacy.jpg",
                [
                    _box(fingerprint="opaque-legacy-model"),
                    _box(species="岩羊", fingerprint="opaque-legacy-model"),
                ],
                {"fp_features": {"0": _feature(_basis()), "1": _feature(_basis())}},
            ),
        ],
    )
    result = track_suggestions.suggest_tracks(
        _request(
            root,
            [
                _query(
                    ids["unidentified.jpg"][0],
                    {"岩羊": [ids["unidentified.jpg"][1]]},
                ),
                _query(
                    ids["legacy.jpg"][0],
                    {"岩羊": [ids["legacy.jpg"][1]]},
                ),
            ],
        )
    )
    assert result == {"suggestions": {}}


def test_reference_label_must_match_the_database_species(tmp_path: Path):
    root = tmp_path / "survey"
    camera = root / "camera-a"
    ids = _write_camera(
        camera,
        [
            (
                "labels.jpg",
                [
                    _box(fingerprint=FINGERPRINT_A),
                    _box(species="岩羊", fingerprint=FINGERPRINT_A),
                    _box(species="鹅喉羚", fingerprint=FINGERPRINT_A),
                    _box(fingerprint=FINGERPRINT_A),
                ],
                {
                    "fp_features": {
                        "0": _feature(_basis()),
                        "1": _feature(_basis()),
                        "2": _feature(_basis()),
                        "3": _feature(_basis()),
                    }
                },
            )
        ],
    )["labels.jpg"]
    wrong_label_only = track_suggestions.suggest_tracks(
        _request(root, [_query(ids[0], {"岩羊": [ids[2]]})])
    )
    mixed_labels = track_suggestions.suggest_tracks(
        _request(root, [_query(ids[3], {"岩羊": [ids[1], ids[2]]})])
    )
    assert wrong_label_only == {"suggestions": {}}
    assert mixed_labels == {"suggestions": {}}


def test_same_photo_track_is_not_self_compared(tmp_path: Path):
    root = tmp_path / "survey"
    camera = root / "camera-a"
    ids = _write_camera(
        camera,
        [
            (
                "photo-1.jpg",
                [
                    _box(
                        species="岩羊",
                        fingerprint=FINGERPRINT_A,
                        track_id="track-1",
                    )
                ],
                {"fp_features": {"0": _feature(_basis())}},
            ),
            (
                "photo-2.jpg",
                [
                    _box(
                        species="岩羊",
                        fingerprint=FINGERPRINT_A,
                        track_id="track-1",
                    )
                ],
                {"fp_features": {"0": _feature(_basis())}},
            ),
            (
                "photo-3.jpg",
                [
                    _box(
                        species="岩羊",
                        fingerprint=FINGERPRINT_A,
                        track_id="track-2",
                    )
                ],
                {"fp_features": {"0": _feature(_basis())}},
            ),
        ],
    )
    target = ids["photo-1.jpg"][0]
    same_track = track_suggestions.suggest_tracks(
        _request(root, [_query(target, {"岩羊": [ids["photo-2.jpg"][0]]})])
    )
    other_track = track_suggestions.suggest_tracks(
        _request(root, [_query(target, {"岩羊": [ids["photo-3.jpg"][0]]})])
    )
    assert same_track == {"suggestions": {}}
    assert other_track["suggestions"][target]["species"] == "岩羊"


def test_video_track_representative_feature_can_match_photo_reference(
    tmp_path: Path,
):
    root = tmp_path / "survey"
    camera = root / "camera-a"
    ids = _write_camera(
        camera,
        [
            (
                "clip.mp4",
                [
                    _box(fingerprint=FINGERPRINT_A, track_id="track-1"),
                    _box(fingerprint=FINGERPRINT_A, track_id="track-1"),
                ],
                {
                    "classification_scope": "video_track",
                    "fp_features": {
                        "track:track-1": _feature(_basis()),
                    },
                },
            ),
            (
                "reference.jpg",
                [_box(species="岩羊", fingerprint=FINGERPRINT_A)],
                {"fp_features": {"0": _feature(_basis())}},
            ),
        ],
    )
    target = ids["clip.mp4"][0]
    reference = ids["reference.jpg"][0]
    result = track_suggestions.suggest_tracks(
        _request(root, [_query(target, {"岩羊": [reference]})])
    )
    assert result["suggestions"][target]["species"] == "岩羊"
    assert result["suggestions"][target]["similarity"] == pytest.approx(1.0)


def test_different_camera_and_outside_root_paths_are_not_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    root = tmp_path / "survey"
    target_ids = _write_camera(
        root / "camera-a",
        [
            (
                "target.jpg",
                [_box(fingerprint=FINGERPRINT_A)],
                {"fp_features": {"0": _feature(_basis())}},
            )
        ],
    )
    other_camera_ids = _write_camera(
        root / "camera-b",
        [
            (
                "other.jpg",
                [_box(species="岩羊", fingerprint=FINGERPRINT_A)],
                {"fp_features": {"0": _feature(_basis())}},
            )
        ],
    )
    outside_ids = _write_camera(
        tmp_path / "outside",
        [
            (
                "outside.jpg",
                [_box(species="岩羊", fingerprint=FINGERPRINT_A)],
                {"fp_features": {"0": _feature(_basis())}},
            )
        ],
    )
    read_paths: list[Path] = []
    original_review_json = track_suggestions.review_json

    def recording_review_json(path: Path) -> str:
        read_paths.append(path)
        return original_review_json(path)

    monkeypatch.setattr(track_suggestions, "review_json", recording_review_json)
    target = target_ids["target.jpg"][0]
    other_camera_result = track_suggestions.suggest_tracks(
        _request(
            root,
            [_query(target, {"岩羊": [other_camera_ids["other.jpg"][0]]})],
        )
    )
    outside_result = track_suggestions.suggest_tracks(
        _request(
            root,
            [_query(target, {"岩羊": [outside_ids["outside.jpg"][0]]})],
        )
    )
    assert other_camera_result == {"suggestions": {}}
    assert outside_result == {"suggestions": {}}
    assert outside_ids["outside.jpg"][0] not in {
        make_dinov3_observation_id(path, 0, BBOX) for path in read_paths
    }
    assert all(path.is_relative_to(root.resolve()) for path in read_paths)


def test_deleted_edited_and_missing_references_are_stale(tmp_path: Path):
    root = tmp_path / "survey"
    camera, target_id, reference_id = _write_stale_case(root / "deleted")
    (camera / "reference.jpg").unlink()
    assert _suggest_one(root, target_id, reference_id) == {"suggestions": {}}

    camera, target_id, reference_id = _write_stale_case(root / "edited")
    db_path = Path(get_db_path(str(camera)))
    payload = _read_detection(db_path, "reference.jpg")
    payload["检测框"][0]["边界框"] = [20.0, 30.0, 120.0, 130.0]
    _write_detection(db_path, "reference.jpg", payload)
    assert _suggest_one(root, target_id, reference_id) == {"suggestions": {}}

    camera, target_id, reference_id = _write_stale_case(root / "removed-row")
    db_path = Path(get_db_path(str(camera)))
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "DELETE FROM detections WHERE image_filename=?",
            ("reference.jpg",),
        )
    assert _suggest_one(root, target_id, reference_id) == {"suggestions": {}}


def _write_stale_case(camera: Path) -> tuple[Path, str, str]:
    ids = _write_camera(
        camera,
        [
            (
                "target.jpg",
                [_box(fingerprint=FINGERPRINT_A)],
                {"fp_features": {"0": _feature(_basis())}},
            ),
            (
                "reference.jpg",
                [_box(species="岩羊", fingerprint=FINGERPRINT_A)],
                {"fp_features": {"0": _feature(_basis())}},
            ),
        ],
    )
    return camera, ids["target.jpg"][0], ids["reference.jpg"][0]


def _suggest_one(root: Path, target_id: str, reference_id: str) -> dict:
    return track_suggestions.suggest_tracks(
        _request(
            root,
            [_query(target_id, {"岩羊": [reference_id]})],
        )
    )


def test_missing_features_return_empty_result(tmp_path: Path):
    root = tmp_path / "survey"
    camera = root / "camera-a"
    ids = _write_camera(
        camera,
        [
            (
                "no-features.jpg",
                [
                    _box(fingerprint=FINGERPRINT_A),
                    _box(species="岩羊", fingerprint=FINGERPRINT_A),
                ],
                {},
            )
        ],
    )
    target, reference = ids["no-features.jpg"]
    result = track_suggestions.suggest_tracks(
        _request(root, [_query(target, {"岩羊": [reference]})])
    )
    assert result == {"suggestions": {}}


def test_partial_competitor_feature_blocks_conservative_recommendation(
    tmp_path: Path,
):
    root = tmp_path / "survey"
    camera = root / "camera-a"
    ids = _write_camera(
        camera,
        [
            (
                "partial.jpg",
                [
                    _box(fingerprint=FINGERPRINT_A),
                    _box(species="岩羊", fingerprint=FINGERPRINT_A),
                    _box(species="鹅喉羚", fingerprint=FINGERPRINT_B),
                ],
                {"fp_features": {"0": _feature(_basis()), "1": _feature(_basis())}},
            )
        ],
    )
    target, valid_reference, incompatible_reference = ids["partial.jpg"]
    result = track_suggestions.suggest_tracks(
        _request(
            root,
            [
                _query(
                    target,
                    {
                        "岩羊": [valid_reference],
                        "鹅喉羚": [incompatible_reference],
                    },
                )
            ],
        )
    )
    assert result == {"suggestions": {}}
