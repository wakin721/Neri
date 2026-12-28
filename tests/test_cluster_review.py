"""Isolated API tests for atomic, reversible rejected-cluster labeling."""
from __future__ import annotations

from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from system.backend import cluster_review as review
from system.backend import dinov3_learning as learning
from system.backend.dino_feedback_api import dino_feedback_router
from system.detection_db import init_db, upsert_detections_bulk
from system.dinov3.observation_support import make_dinov3_observation_id


APPLY = "/api/dino/feedback/cluster-review"
REVERT = "/api/dino/feedback/revert"
TGEF_FINGERPRINT = "a" * 64 + ":" + "b" * 64


@pytest.fixture
def review_client(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    app = FastAPI()
    app.include_router(dino_feedback_router())
    with TestClient(app) as client:
        yield client


@pytest.fixture
def api(review_client, monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("review without a compatible model must not start learning")

    monkeypatch.setattr(learning, "stage_feedback", forbidden)
    monkeypatch.setattr(learning, "schedule_learning", forbidden)
    monkeypatch.setattr(learning, "update_model", forbidden)
    return review_client


def _write_model(
    path: Path, *, checkpoint: str = "b" * 64, partzoom: bool = False, local_tgef: bool = False,
) -> str:
    payload: dict[str, object] = {
        "backend": "dinov3",
        "encoder_sha256": "a" * 64,
        "checkpoint_sha256": checkpoint,
    }
    if partzoom:
        assets = {
            "constants": "1" * 64,
            "localizer": "2" * 64,
            "network1": "3" * 64,
            "network2": "4" * 64,
        }
        payload.update(
            inference_recipe="experiment_full",
            head_type="partzoom_hybrid_with_history",
            partzoom={key: {"sha256": digest} for key, digest in assets.items()},
        )
        fingerprint = (
            f"{payload['encoder_sha256']}:{checkpoint}:partzoom:"
            + ":".join(assets[key] for key in sorted(assets))
        )
    else:
        payload.update(inference_recipe="tgef", head_type="tgef")
        if local_tgef:
            payload["local_learning_mode"] = "candidate_memory_v1"
        fingerprint = f"{payload['encoder_sha256']}:{checkpoint}"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return fingerprint


def _cluster(
    cluster_id: str,
    fingerprint: str,
    *,
    run_id: str | None = None,
    number: int = 1,
    density_verified: bool = True,
    review_unit: str | None = None,
    algorithm: dict | None = None,
) -> dict:
    run_id = run_id if run_id is not None else cluster_id.split(":", 1)[0]
    metadata = {
        "cluster_id": cluster_id,
        "candidate_number": number,
        "model_fingerprint": fingerprint,
        "event_count": 8,
        "min_cluster_events": 5,
        "density_verified": density_verified,
        "is_noise": False,
        "status": "clustered",
        "run_id": run_id,
        "membership_strength": 0.93,
        "independent_target_count": 8,
        "algorithm": algorithm or {"version": 1, "algorithm": "HDBSCAN"},
    }
    if review_unit is not None:
        metadata["review_unit"] = review_unit
        metadata["representative_rank"] = 1
    return metadata


def _reject_box(
    observation_id: str,
    bbox: list[float],
    cluster: dict,
    **extra,
) -> dict:
    box = {
        "物种": "Unknown",
        "置信度": 0.22,
        "边界框": list(bbox),
        "候选项": [
            {
                "name": "Unknown",
                "within_score": 0.2,
                "ridge_score": 0.11,
                "accepted": False,
                "observation_id": observation_id,
            },
            {"name": "赤狐", "within_score": 0.16, "ridge_score": 0.09},
        ],
        "observation_id": observation_id,
        "accepted": False,
        "rejection_cluster": deepcopy(cluster),
    }
    box.update(extra)
    return box


def _known_box(observation_id: str, bbox: list[float], species: str = "赤狐") -> dict:
    return {
        "物种": species,
        "置信度": 0.91,
        "边界框": list(bbox),
        "候选项": [{"name": species, "within_score": 0.85, "ridge_score": 0.77}],
        "observation_id": observation_id,
        "accepted": True,
    }


def _save_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (80, 80), (70, 90, 110)).save(path)


def _write_db(directory: Path, rows: list[tuple[Path, dict]]) -> Path:
    db_path = directory / "detections.db"
    init_db(str(db_path))
    upsert_detections_bulk(
        str(db_path),
        [(path.stem, path.name, data) for path, data in rows],
    )
    return db_path


def _snapshot(*dbs: Path) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for db_path in dbs:
        with closing(sqlite3.connect(db_path)) as conn:
            result[str(db_path)] = dict(
                conn.execute(
                    "SELECT image_filename, detection_json FROM detections"
                ).fetchall()
            )
    return result


def _read_data(db_path: Path, filename: str) -> dict:
    with closing(sqlite3.connect(db_path)) as conn:
        raw = conn.execute(
            "SELECT detection_json FROM detections WHERE image_filename=?",
            (filename,),
        ).fetchone()[0]
    return json.loads(raw)


def _write_data(db_path: Path, filename: str, data: dict) -> None:
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "UPDATE detections SET detection_json=? WHERE image_filename=?",
            (json.dumps(data, ensure_ascii=False), filename),
        )


def _set_validated(db_path: Path, filename: str, value: int) -> None:
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "INSERT OR REPLACE INTO validation(image_filename, is_validated) "
            "VALUES(?, ?)",
            (filename, value),
        )


def _batch_table_count() -> int:
    with closing(learning._connect()) as conn:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='cluster_review_batches'"
        ).fetchone()
        if not exists:
            return 0
        return conn.execute(
            "SELECT count(*) FROM cluster_review_batches"
        ).fetchone()[0]


def _batch_journal(operation_id: str) -> tuple[str, str]:
    with closing(learning._connect()) as conn:
        row = conn.execute(
            "SELECT model, model_fingerprint FROM cluster_review_batches "
            "WHERE operation_id = ?",
            (operation_id,),
        ).fetchone()
    assert row is not None
    return row[0], row[1]


def test_tgef_mixed_cameras_subset_candidates_and_revert(api, tmp_path):
    model = tmp_path / "tgef.neri.json"
    fingerprint = _write_model(model)
    root = tmp_path / "gallery"
    camera_a = root / "camera-a"
    camera_b = root / "camera-b"
    camera_a.mkdir(parents=True)
    camera_b.mkdir(parents=True)
    path_a = camera_a / "same.jpg"
    path_b = camera_b / "same.jpg"
    _save_image(path_a)
    _save_image(path_b)

    oid_a0 = make_dinov3_observation_id(path_a, 0, [5, 5, 25, 25])
    oid_a1 = make_dinov3_observation_id(path_a, 1, [30, 5, 50, 25])
    oid_a2 = make_dinov3_observation_id(path_a, 2, [55, 5, 75, 25])
    oid_a3 = make_dinov3_observation_id(path_a, 3, [5, 45, 25, 65])
    oid_b0 = make_dinov3_observation_id(path_b, 0, [10, 10, 30, 30])
    oid_b1 = make_dinov3_observation_id(path_b, 1, [45, 10, 65, 30])
    cluster_one = _cluster("run-tgef:1", fingerprint, run_id="run-tgef", number=1)
    cluster_two = _cluster("run-tgef:2", fingerprint, run_id="run-tgef", number=2)

    data_a = {
        "检测框": [
            _reject_box(oid_a0, [5, 5, 25, 25], cluster_one),
            _reject_box(oid_a1, [30, 5, 50, 25], cluster_one),
            _reject_box(oid_a2, [55, 5, 75, 25], cluster_two),
            _known_box(oid_a3, [5, 45, 25, 65]),
        ],
        "sequence_completed": True,
        "sequence_pending": False,
        "物种名称": "Unknown,赤狐",
        "物种数量": "1",
    }
    data_b = {
        "检测框": [
            _reject_box(oid_b0, [10, 10, 30, 30], cluster_one),
            _known_box(oid_b1, [45, 10, 65, 30], "岩羊"),
        ],
        "sequence_completed": True,
        "sequence_pending": False,
        "物种名称": "Unknown,岩羊",
        "物种数量": "1",
    }
    db_a = _write_db(camera_a, [(path_a, data_a)])
    db_b = _write_db(camera_b, [(path_b, data_b)])
    before = _snapshot(db_a, db_b)
    original_candidates = [
        deepcopy(data_a["检测框"][index]["候选项"])
        for index in (0, 1)
    ]
    original_box_b0 = deepcopy(data_b["检测框"][0])

    response = api.post(
        APPLY,
        json={
            "input_path": str(root),
            "classification_model_path": str(model),
            "cluster_id": "run-tgef:1",
            "observation_ids": [oid_a0, oid_a1, oid_b0],
            "species_name": "岩羊",
            "feedback_operation_id": "cr:tgef-batch",
        },
    )
    assert response.status_code == 200, response.text
    applied = response.json()
    assert applied["operation_id"] == "cr:tgef-batch"
    assert applied["count"] == 3
    assert set(applied["paths"]) == {str(path_a), str(path_b)}
    assert len(applied["items"]) == 2
    assert applied["affected_species"] == []
    assert {item["path"] for item in applied["items"]} == set(applied["paths"])
    items_by_path = {item["path"]: item for item in applied["items"]}
    assert items_by_path[str(path_a)]["detection_boxes"][0]["species"] == "岩羊"
    assert items_by_path[str(path_a)]["detection_boxes"][1]["species"] == "岩羊"
    assert items_by_path[str(path_a)]["detection_boxes"][2]["species"] == "Unknown"
    assert items_by_path[str(path_b)]["detection_boxes"][0]["species"] == "岩羊"

    after_a = _read_data(db_a, path_a.name)
    after_b = _read_data(db_b, path_b.name)
    for index in (0, 1):
        box = after_a["检测框"][index]
        assert box["物种"] == "岩羊"
        assert box["feedback_status"] == "confirmed"
        assert box["label_source"] == "cluster_review"
        assert box["cluster_review_operation"] == "cr:tgef-batch"
        assert box["learning_eligible"] is False
        assert box["候选项"] == original_candidates[index]
        assert box["rejection_cluster"] == data_a["检测框"][index]["rejection_cluster"]
    assert after_a["检测框"][0]["边界框"] == [5, 5, 25, 25]
    assert after_a["检测框"][2] == data_a["检测框"][2]
    assert after_a["检测框"][3] == data_a["检测框"][3]
    assert "岩羊" in after_a["物种名称"] and "赤狐" in after_a["物种名称"]
    assert after_b["检测框"][1] == data_b["检测框"][1]
    assert after_b["检测框"][0]["物种"] == "岩羊"
    assert after_b["检测框"][0]["候选项"] == original_box_b0["候选项"]

    after_apply = _snapshot(db_a, db_b)
    apply_body = {
        "input_path": str(root),
        "classification_model_path": str(model),
        "cluster_id": "run-tgef:1",
        "observation_ids": [oid_a0, oid_a1, oid_b0],
        "species_name": "岩羊",
        "feedback_operation_id": "cr:tgef-batch",
    }
    retried = api.post(APPLY, json=apply_body)
    assert retried.status_code == 200, retried.text
    assert retried.json()["operation_id"] == "cr:tgef-batch"
    assert retried.json()["count"] == 3
    assert len(retried.json()["items"]) == 2
    assert _snapshot(db_a, db_b) == after_apply

    other_cluster = api.post(APPLY, json={**apply_body, "cluster_id": "run-tgef:2"})
    assert other_cluster.status_code == 400
    assert "操作号" in other_cluster.json()["detail"]
    reused = api.post(
        APPLY,
        json={**apply_body, "species_name": "赤狐"},
    )
    assert reused.status_code == 400
    assert "操作号" in reused.json()["detail"]
    assert _snapshot(db_a, db_b) == after_apply

    wrong_model = tmp_path / "other.neri.json"
    _write_model(wrong_model, checkpoint="c" * 64)
    wrong_revert = api.post(
        REVERT,
        json={
            "classification_model_path": str(wrong_model),
            "feedback_operation_id": applied["operation_id"],
        },
    )
    assert wrong_revert.status_code == 400
    assert _snapshot(db_a, db_b) == after_apply

    revert_body = {
        "classification_model_path": str(model),
        "feedback_operation_id": applied["operation_id"],
    }
    reverted = api.post(REVERT, json=revert_body)
    assert reverted.status_code == 200, reverted.text
    undo = reverted.json()
    assert undo["operation_id"] == "cr:tgef-batch"
    assert set(undo["paths"]) == {str(path_a), str(path_b)}
    assert len(undo["items"]) == 2
    assert undo["restored_count"] == 3
    assert undo["affected_species"] == []
    assert _snapshot(db_a, db_b) == before
    assert _batch_table_count() == 0

    again = api.post(REVERT, json=revert_body)
    assert again.status_code == 200, again.text
    assert again.json()["operation_id"] == "cr:tgef-batch"
    assert again.json()["restored_count"] == 3
    assert _snapshot(db_a, db_b) == before

    reused_revert = api.post(
        REVERT,
        json={**revert_body, "classification_model_path": str(wrong_model)},
    )
    assert reused_revert.status_code == 400
    assert "操作号" in reused_revert.json()["detail"]
    assert _snapshot(db_a, db_b) == before

    with closing(learning._connect()) as conn:
        assert conn.execute("SELECT count(*) FROM samples").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM operations").fetchone()[0] == 0


def test_partzoom_review_unit_empty_label_and_unprefixed_operation(api, tmp_path):
    model = tmp_path / "partzoom.neri.json"
    fingerprint = _write_model(model, checkpoint="e" * 64, partzoom=True)
    root = tmp_path / "gallery"
    camera = root / "camera"
    camera.mkdir(parents=True)
    image = camera / "frame.jpg"
    _save_image(image)
    oid = make_dinov3_observation_id(image, 0, [10, 10, 35, 35])
    known_oid = make_dinov3_observation_id(image, 1, [45, 10, 70, 35])
    cluster = _cluster(
        "pz-run:3",
        fingerprint,
        run_id="pz-run",
        number=3,
        review_unit=oid,
        algorithm={"version": 2, "distance": "partzoom_co_support"},
    )
    reject = _reject_box(oid, [10, 10, 35, 35], cluster)
    reject["候选项"][0]["inference_recipe"] = "partzoom_hybrid_with_history"
    original_candidates = deepcopy(reject["候选项"])
    known = _known_box(known_oid, [45, 10, 70, 35], "赤狐")
    db_path = _write_db(
        camera,
        [
            (
                image,
                {
                    "检测框": [reject, known],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    before = _snapshot(db_path)
    response = api.post(
        APPLY,
        json={
            "input_path": str(root),
            "classification_model_path": str(model),
            "cluster_id": "pz-run:3",
            "observation_ids": [oid],
            "species_name": "空",
            "feedback_operation_id": "partzoom-empty",
        },
    )
    assert response.status_code == 200, response.text
    applied = response.json()
    assert applied["operation_id"] == "cr:partzoom-empty"
    assert applied["count"] == 1
    saved = _read_data(db_path, image.name)
    box = saved["检测框"][0]
    assert box["物种"] == "空"
    assert box["feedback_status"] == "confirmed"
    assert box["label_source"] == "cluster_review"
    assert box["learning_eligible"] is False
    assert box["候选项"] == original_candidates
    assert box["empty_review_version"] == 2
    assert box["empty_feedback_original"]["species"] == "Unknown"
    assert (
        box["empty_feedback_original"]["box"]["候选项"]
        == original_candidates
    )
    assert box["empty_feedback_original"]["operation_id"] == "cr:partzoom-empty"
    assert "false_positive_protected" not in box
    assert saved["检测框"][1] == known
    assert saved["物种名称"] == "赤狐"
    assert saved["物种数量"] == "1"
    assert not (tmp_path / "state" / "fixed_false_positives.sqlite3").exists()

    reverted = api.post(
        REVERT,
        json={
            "classification_model_path": str(model),
            "feedback_operation_id": applied["operation_id"],
        },
    )
    assert reverted.status_code == 200, reverted.text
    assert reverted.json()["restored_count"] == 1
    assert _snapshot(db_path) == before


def test_reject_wrong_cluster_model_and_stale_box(api, tmp_path):
    model = tmp_path / "tgef.neri.json"
    fingerprint = _write_model(model)
    other_model = tmp_path / "other.neri.json"
    _write_model(other_model, checkpoint="f" * 64)
    root = tmp_path / "gallery"
    camera = root / "camera"
    camera.mkdir(parents=True)
    image = camera / "photo.jpg"
    _save_image(image)
    oid = make_dinov3_observation_id(image, 0, [10, 10, 30, 30])
    cluster = _cluster("run:1", fingerprint, run_id="run", number=1)
    box = _reject_box(oid, [10, 10, 30, 30], cluster)
    db_path = _write_db(
        camera,
        [
            (
                image,
                {
                    "检测框": [box],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    before = _snapshot(db_path)
    base_body = {
        "input_path": str(root),
        "classification_model_path": str(model),
        "cluster_id": "run:1",
        "observation_ids": [oid],
        "species_name": "岩羊",
        "feedback_operation_id": "cr:reject-1",
    }

    for overrides in (
        {"cluster_id": "1"},
        {"classification_model_path": str(other_model)},
        {"species_name": "Unknown"},
        {"observation_ids": [oid, oid]},
        {"observation_ids": ["dinov3:not-valid"]},
    ):
        result = api.post(APPLY, json={**base_body, **overrides})
        assert result.status_code == 400, result.text
        assert _snapshot(db_path) == before

    bad_metadata = _cluster("run:1", fingerprint, run_id="run", number=1)
    bad_metadata["model_fingerprint"] = "g" * 64 + ":" + "h" * 64
    _write_db(
        camera,
        [
            (
                image,
                {
                    "检测框": [_reject_box(oid, [10, 10, 30, 30], bad_metadata)],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    before = _snapshot(db_path)
    assert api.post(APPLY, json=base_body).status_code == 400
    assert _snapshot(db_path) == before

    noise_metadata = _cluster(
        "run:noise",
        fingerprint,
        run_id="run",
        number=0,
        density_verified=False,
    )
    noise_metadata.update(is_noise=True, status="noise")
    _write_db(
        camera,
        [
            (
                image,
                {
                    "检测框": [_reject_box(oid, [10, 10, 30, 30], noise_metadata)],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    before = _snapshot(db_path)
    assert api.post(APPLY, json={**base_body, "cluster_id": "run:noise"}).status_code == 400
    assert _snapshot(db_path) == before

    stale_oid = make_dinov3_observation_id(image, 0, [1, 1, 12, 12])
    stale_box = _reject_box(stale_oid, [10, 10, 30, 30], cluster)
    _write_db(
        camera,
        [
            (
                image,
                {
                    "检测框": [stale_box],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    before = _snapshot(db_path)
    assert api.post(
        APPLY,
        json={**base_body, "observation_ids": [stale_oid]},
    ).status_code == 400
    assert _snapshot(db_path) == before


def test_reject_manual_whole_image_and_false_positive_protection(api, tmp_path):
    model = tmp_path / "tgef.neri.json"
    fingerprint = _write_model(model)
    root = tmp_path / "gallery"
    camera = root / "camera"
    camera.mkdir(parents=True)
    image = camera / "photo.jpg"
    _save_image(image)
    oid = make_dinov3_observation_id(image, 0, [10, 10, 30, 30])
    cluster = _cluster("run:1", fingerprint, run_id="run", number=1)
    body = {
        "input_path": str(root),
        "classification_model_path": str(model),
        "cluster_id": "run:1",
        "observation_ids": [oid],
        "species_name": "岩羊",
        "feedback_operation_id": "cr:protected",
    }

    def reset(box_extra: dict | None = None, data_extra: dict | None = None) -> Path:
        box = _reject_box(oid, [10, 10, 30, 30], cluster, **(box_extra or {}))
        data = {
            "检测框": [box],
            "sequence_completed": True,
            "sequence_pending": False,
            **(data_extra or {}),
        }
        return _write_db(camera, [(image, data)])

    for extra in (
        {"feedback_status": "confirmed"},
        {"feedback_status": "image_label"},
        {"false_positive_protected": True},
        {"false_positive": {"level": "high", "exclude": True}},
        {"accepted": True},
        {"物种": "赤狐"},
    ):
        db_path = reset(box_extra=extra)
        before = _snapshot(db_path)
        response = api.post(APPLY, json=body)
        assert response.status_code == 400, (extra, response.text)
        assert _snapshot(db_path) == before

    db_path = reset(data_extra={"image_annotation": {"species": "赤狐", "count": "1"}})
    before = _snapshot(db_path)
    assert api.post(APPLY, json=body).status_code == 400
    assert _snapshot(db_path) == before

    db_path = reset(data_extra={"最低置信度": "人工校验"})
    before = _snapshot(db_path)
    assert api.post(APPLY, json=body).status_code == 400
    assert _snapshot(db_path) == before

    db_path = reset(data_extra={"sequence_pending": True})
    before = _snapshot(db_path)
    assert api.post(APPLY, json=body).status_code == 400
    assert _snapshot(db_path) == before

    db_path = reset()
    _set_validated(db_path, image.name, 1)
    before = _snapshot(db_path)
    assert api.post(APPLY, json=body).status_code == 400
    assert _snapshot(db_path) == before


def test_foreign_directory_and_duplicate_ids_are_rejected(api, tmp_path):
    model = tmp_path / "tgef.neri.json"
    fingerprint = _write_model(model)
    root = tmp_path / "gallery"
    outside = tmp_path / "outside"
    camera = root / "camera"
    camera.mkdir(parents=True)
    outside.mkdir()
    local = camera / "photo.jpg"
    external = outside / "photo.jpg"
    _save_image(local)
    _save_image(external)
    cluster = _cluster("run:1", fingerprint, run_id="run", number=1)
    local_oid = make_dinov3_observation_id(local, 0, [10, 10, 30, 30])
    external_oid = make_dinov3_observation_id(external, 0, [10, 10, 30, 30])
    _write_db(
        camera,
        [
            (
                local,
                {
                    "检测框": [_reject_box(local_oid, [10, 10, 30, 30], cluster)],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    _write_db(
        outside,
        [
            (
                external,
                {
                    "检测框": [_reject_box(external_oid, [10, 10, 30, 30], cluster)],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    body = {
        "input_path": str(root),
        "classification_model_path": str(model),
        "cluster_id": "run:1",
        "observation_ids": [external_oid],
        "species_name": "岩羊",
        "feedback_operation_id": "cr:outside",
    }
    response = api.post(APPLY, json=body)
    assert response.status_code == 400
    assert _read_data(outside / "detections.db", external.name)["检测框"][0]["物种"] == "Unknown"


def test_previous_boxes_supports_dragged_box_without_changing_candidates(api, tmp_path):
    model = tmp_path / "tgef.neri.json"
    fingerprint = _write_model(model)
    root = tmp_path / "gallery"
    camera = root / "camera"
    camera.mkdir(parents=True)
    image = camera / "dragged.jpg"
    _save_image(image)
    old_bbox = [10, 10, 30, 30]
    current_bbox = [14, 16, 38, 42]
    oid = make_dinov3_observation_id(image, 0, old_bbox)
    cluster = _cluster("run:1", fingerprint, run_id="run", number=1)
    box = _reject_box(oid, current_bbox, cluster)
    original_candidates = deepcopy(box["候选项"])
    db_path = _write_db(
        camera,
        [
            (
                image,
                {
                    "检测框": [box],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    before = _snapshot(db_path)
    body = {
        "input_path": str(root),
        "classification_model_path": str(model),
        "cluster_id": "run:1",
        "observation_ids": [oid],
        "species_name": "岩羊",
        "feedback_operation_id": "cr:dragged",
    }

    without_previous = api.post(APPLY, json=body)
    assert without_previous.status_code == 400
    assert _snapshot(db_path) == before

    stale_previous = api.post(
        APPLY,
        json={**body, "previous_boxes": {oid: [1, 1, 2, 2]}},
    )
    assert stale_previous.status_code == 400
    assert _snapshot(db_path) == before

    invalid_previous = api.post(
        APPLY,
        json={**body, "previous_boxes": {oid: [1, 2, 3]}},
    )
    assert invalid_previous.status_code == 400
    assert _snapshot(db_path) == before

    applied = api.post(
        APPLY,
        json={**body, "previous_boxes": {oid: current_bbox}},
    )
    assert applied.status_code == 200, applied.text
    saved_box = _read_data(db_path, image.name)["检测框"][0]
    assert saved_box["物种"] == "岩羊"
    assert saved_box["边界框"] == current_bbox
    assert saved_box["候选项"] == original_candidates

    reverted = api.post(
        REVERT,
        json={
            "classification_model_path": str(model),
            "feedback_operation_id": applied.json()["operation_id"],
        },
    )
    assert reverted.status_code == 200, reverted.text
    assert _snapshot(db_path) == before


def test_dynamic_review_issue_blocks_legacy_batch_risk(api, tmp_path):
    model = tmp_path / "tgef.neri.json"
    fingerprint = _write_model(model)
    root = tmp_path / "gallery"
    camera = root / "camera"
    camera.mkdir(parents=True)
    image = camera / "risky.jpg"
    _save_image(image)
    oid = make_dinov3_observation_id(image, 0, [10, 10, 30, 30])
    cluster = _cluster("run:1", fingerprint, run_id="run", number=1)
    target = _reject_box(oid, [10, 10, 30, 30], cluster)
    legacy_oid = "legacy-empty-box"
    legacy_empty = {
        "物种": "空",
        "label_source": "box_annotation",
        "feedback_status": "confirmed",
        "边界框": [60, 60, 72, 72],
        "observation_id": legacy_oid,
    }
    db_path = _write_db(
        camera,
        [
            (
                image,
                {
                    "检测框": [target, legacy_empty],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    original = {
        "检测框": [
            {
                "物种": "赤狐",
                "边界框": [60, 60, 72, 72],
                "observation_id": legacy_oid,
            }
        ]
    }
    with learning._write_lock() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS false_positive_batches("
            "operation TEXT PRIMARY KEY, camera TEXT NOT NULL, "
            "model TEXT NOT NULL, changes TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO false_positive_batches VALUES(?,?,?,?)",
            (
                "legacy-op",
                str(camera),
                str(model),
                json.dumps([[image.name, json.dumps(original), "rev"]]),
            ),
        )

    before = _snapshot(db_path)
    response = api.post(
        APPLY,
        json={
            "input_path": str(root),
            "classification_model_path": str(model),
            "cluster_id": "run:1",
            "observation_ids": [oid],
            "species_name": "空",
            "feedback_operation_id": "cr:risk-blocked",
        },
    )
    assert response.status_code == 400
    assert "标注冲突或风险" in response.text
    assert "没有重叠" in response.text
    assert _snapshot(db_path) == before


def test_more_than_ten_mixed_cameras_apply_and_revert_together(api, tmp_path):
    model = tmp_path / "tgef.neri.json"
    fingerprint = _write_model(model)
    root = tmp_path / "gallery"
    cluster = _cluster("run:1", fingerprint, run_id="run", number=1)
    dbs: list[Path] = []
    ids: list[str] = []
    for index in range(10):
        camera = root / f"camera-{index:02d}"
        camera.mkdir(parents=True)
        image = camera / "same.jpg"
        _save_image(image)
        oid = make_dinov3_observation_id(image, 0, [10, 10, 30, 30])
        ids.append(oid)
        dbs.append(
            _write_db(
                camera,
                [
                    (
                        image,
                        {
                            "检测框": [_reject_box(oid, [10, 10, 30, 30], cluster)],
                            "sequence_completed": True,
                            "sequence_pending": False,
                        },
                    )
                ],
            )
        )
    before = _snapshot(*dbs)
    applied = api.post(
        APPLY,
        json={
            "input_path": str(root),
            "classification_model_path": str(model),
            "cluster_id": "run:1",
            "observation_ids": ids,
            "species_name": "岩羊",
            "feedback_operation_id": "cr:ten-cameras",
        },
    )
    assert applied.status_code == 200, applied.text
    assert applied.json()["count"] == 10
    assert len(applied.json()["paths"]) == 10
    for db_path in dbs:
        assert _read_data(db_path, "same.jpg")["检测框"][0]["物种"] == "岩羊"

    reverted = api.post(
        REVERT,
        json={
            "classification_model_path": str(model),
            "feedback_operation_id": "cr:ten-cameras",
        },
    )
    assert reverted.status_code == 200, reverted.text
    assert reverted.json()["restored_count"] == 10
    assert _snapshot(*dbs) == before


def test_failed_write_rolls_back_and_allows_same_operation_retry(api, tmp_path, monkeypatch):
    model = tmp_path / "tgef.neri.json"
    fingerprint = _write_model(model)
    root = tmp_path / "gallery"
    cluster = _cluster("run:1", fingerprint, run_id="run", number=1)
    dbs, ids = [], []
    for index in range(2):
        camera = root / f"camera-{index}"
        camera.mkdir(parents=True)
        image = camera / "same.jpg"
        _save_image(image)
        oid = make_dinov3_observation_id(image, 0, [10, 10, 30, 30])
        ids.append(oid)
        dbs.append(
            _write_db(
                camera,
                [
                    (
                        image,
                        {
                            "检测框": [_reject_box(oid, [10, 10, 30, 30], cluster)],
                            "sequence_completed": True,
                            "sequence_pending": False,
                        },
                    )
                ],
            )
        )
    before = _snapshot(*dbs)
    body = {
        "input_path": str(root),
        "classification_model_path": str(model),
        "cluster_id": "run:1",
        "observation_ids": ids,
        "species_name": "岩羊",
        "feedback_operation_id": "cr:retry",
    }
    original = review._replace_detection
    written: list[Path] = []

    def interrupted(handle, path, raw, expected_raw=None):
        original(handle, path, raw, expected_raw)
        written.append(path)
        if len(written) == 2:
            raise sqlite3.OperationalError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(review, "_replace_detection", interrupted)
        failed = api.post(APPLY, json=body)
    assert failed.status_code == 409, failed.text
    assert _snapshot(*dbs) == before
    assert _batch_table_count() == 0

    retried = api.post(APPLY, json=body)
    assert retried.status_code == 200, retried.text
    assert retried.json()["operation_id"] == "cr:retry"
    undo = api.post(
        REVERT,
        json={
            "classification_model_path": str(model),
            "feedback_operation_id": "cr:retry",
        },
    )
    assert undo.status_code == 200, undo.text
    assert _snapshot(*dbs) == before


def test_revert_rejects_partial_overwrite_when_one_file_changed(api, tmp_path):
    model = tmp_path / "tgef.neri.json"
    fingerprint = _write_model(model)
    root = tmp_path / "gallery"
    cluster = _cluster("run:1", fingerprint, run_id="run", number=1)
    dbs, ids = [], []
    for index in range(2):
        camera = root / f"camera-{index}"
        camera.mkdir(parents=True)
        image = camera / "same.jpg"
        _save_image(image)
        oid = make_dinov3_observation_id(image, 0, [10, 10, 30, 30])
        ids.append(oid)
        dbs.append(
            _write_db(
                camera,
                [
                    (
                        image,
                        {
                            "检测框": [_reject_box(oid, [10, 10, 30, 30], cluster)],
                            "sequence_completed": True,
                            "sequence_pending": False,
                        },
                    )
                ],
            )
        )
    applied = api.post(
        APPLY,
        json={
            "input_path": str(root),
            "classification_model_path": str(model),
            "cluster_id": "run:1",
            "observation_ids": ids,
            "species_name": "岩羊",
            "feedback_operation_id": "cr:overwrite",
        },
    )
    assert applied.status_code == 200, applied.text
    op = applied.json()["operation_id"]
    with closing(sqlite3.connect(dbs[1])) as conn, conn:
        conn.execute(
            "UPDATE detections SET detection_json = detection_json || ' ' "
            "WHERE image_filename = 'same.jpg'"
        )
    changed = _snapshot(*dbs)
    response = api.post(
        REVERT,
        json={
            "classification_model_path": str(model),
            "feedback_operation_id": op,
        },
    )
    assert response.status_code == 400
    assert _snapshot(*dbs) == changed


def test_same_file_batches_require_last_in_first_out_undo(api, tmp_path):
    model = tmp_path / "tgef.neri.json"
    fingerprint = _write_model(model)
    root = tmp_path / "gallery"
    camera = root / "camera"
    camera.mkdir(parents=True)
    image = camera / "photo.jpg"
    _save_image(image)
    oid_one = make_dinov3_observation_id(image, 0, [5, 5, 25, 25])
    oid_two = make_dinov3_observation_id(image, 1, [35, 5, 55, 25])
    cluster_one = _cluster("run:1", fingerprint, run_id="run", number=1)
    cluster_two = _cluster("run:2", fingerprint, run_id="run", number=2)
    db_path = _write_db(
        camera,
        [
            (
                image,
                {
                    "检测框": [
                        _reject_box(oid_one, [5, 5, 25, 25], cluster_one),
                        _reject_box(oid_two, [35, 5, 55, 25], cluster_two),
                    ],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    before = _snapshot(db_path)
    base = {
        "input_path": str(root),
        "classification_model_path": str(model),
        "species_name": "岩羊",
    }
    first = api.post(
        APPLY,
        json={
            **base,
            "cluster_id": "run:1",
            "observation_ids": [oid_one],
            "feedback_operation_id": "cr:first",
        },
    )
    assert first.status_code == 200, first.text
    second = api.post(
        APPLY,
        json={
            **base,
            "cluster_id": "run:2",
            "observation_ids": [oid_two],
            "feedback_operation_id": "cr:second",
        },
    )
    assert second.status_code == 200, second.text
    after_both = _snapshot(db_path)

    early = api.post(
        REVERT,
        json={
            "classification_model_path": str(model),
            "feedback_operation_id": "cr:first",
        },
    )
    assert early.status_code == 400
    assert _snapshot(db_path) == after_both

    second_undo = api.post(
        REVERT,
        json={
            "classification_model_path": str(model),
            "feedback_operation_id": "cr:second",
        },
    )
    assert second_undo.status_code == 200, second_undo.text
    after_second_undo = _snapshot(db_path)
    assert _read_data(db_path, image.name)["检测框"][1]["物种"] == "Unknown"
    assert _read_data(db_path, image.name)["检测框"][0]["物种"] == "岩羊"
    assert after_second_undo != before

    first_undo = api.post(
        REVERT,
        json={
            "classification_model_path": str(model),
            "feedback_operation_id": "cr:first",
        },
    )
    assert first_undo.status_code == 200, first_undo.text
    assert _snapshot(db_path) == before


def test_model_less_cluster_review_labels_empties_and_reverts(
    api,
    tmp_path,
    monkeypatch,
):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("model-less cluster review must not load a model")

    monkeypatch.setattr(review, "_load_model", forbidden)
    model = tmp_path / "unused.neri.json"
    _write_model(model)
    root = tmp_path / "gallery"
    camera_a = root / "camera-a"
    camera_b = root / "camera-b"
    camera_a.mkdir(parents=True)
    camera_b.mkdir(parents=True)
    image_a = camera_a / "same.jpg"
    image_b = camera_b / "same.jpg"
    _save_image(image_a)
    _save_image(image_b)
    oid_a = make_dinov3_observation_id(image_a, 0, [5, 5, 25, 25])
    oid_b = make_dinov3_observation_id(image_b, 0, [10, 10, 30, 30])
    cluster = _cluster(
        "run-free:1",
        TGEF_FINGERPRINT,
        run_id="run-free",
        number=1,
    )
    db_a = _write_db(
        camera_a,
        [
            (
                image_a,
                {
                    "检测框": [_reject_box(oid_a, [5, 5, 25, 25], cluster)],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    db_b = _write_db(
        camera_b,
        [
            (
                image_b,
                {
                    "检测框": [_reject_box(oid_b, [10, 10, 30, 30], cluster)],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    before = _snapshot(db_a, db_b)

    applied = review.apply_cluster_review(
        SimpleNamespace(
            input_path=str(root),
            cluster_id="run-free:1",
            observation_ids=[oid_a, oid_b],
            species_name="岩羊",
            feedback_operation_id="cr:model-less-label",
        )
    )
    assert applied["operation_id"] == "cr:model-less-label"
    assert applied["count"] == 2
    assert _batch_journal("cr:model-less-label") == ("", TGEF_FINGERPRINT)
    for db_path, filename in ((db_a, image_a.name), (db_b, image_b.name)):
        box = _read_data(db_path, filename)["检测框"][0]
        assert box["物种"] == "岩羊"
        assert box["label_source"] == "cluster_review"
        assert box["learning_eligible"] is False

    after_label = _snapshot(db_a, db_b)
    with pytest.raises(ValueError, match="分类模型与本次簇标注不匹配"):
        review.revert_cluster_review(
            SimpleNamespace(
                classification_model_path=str(model),
                feedback_operation_id="cr:model-less-label",
            )
        )
    assert _snapshot(db_a, db_b) == after_label

    label_undo = review.revert_cluster_review(
        SimpleNamespace(
            classification_model_path="",
            feedback_operation_id="cr:model-less-label",
        )
    )
    assert label_undo["restored_count"] == 2
    assert _snapshot(db_a, db_b) == before
    assert _batch_table_count() == 0

    emptied = review.apply_cluster_review(
        SimpleNamespace(
            input_path=str(root),
            classification_model_path="",
            cluster_id="run-free:1",
            observation_ids=[oid_a],
            species_name="空",
            feedback_operation_id="cr:model-less-empty",
        )
    )
    assert emptied["count"] == 1
    empty_box = _read_data(db_a, image_a.name)["检测框"][0]
    assert empty_box["物种"] == "空"
    assert empty_box["empty_feedback_original"]["species"] == "Unknown"
    assert _read_data(db_b, image_b.name)["检测框"][0]["物种"] == "Unknown"

    empty_undo = review.revert_cluster_review(
        SimpleNamespace(feedback_operation_id="cr:model-less-empty")
    )
    assert empty_undo["restored_count"] == 1
    assert _snapshot(db_a, db_b) == before
    with closing(learning._connect()) as conn:
        assert conn.execute("SELECT count(*) FROM samples").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM operations").fetchone()[0] == 0


def test_model_less_cluster_review_keeps_cluster_and_annotation_guards(
    api,
    tmp_path,
    monkeypatch,
):
    loaded_models: list[str] = []
    original_load_model = review._load_model

    def record_model_load(path):
        loaded_models.append(str(path))
        return original_load_model(path)

    monkeypatch.setattr(review, "_load_model", record_model_load)
    root = tmp_path / "gallery"
    camera = root / "camera"
    camera.mkdir(parents=True)
    image = camera / "photo.jpg"
    _save_image(image)
    oid = make_dinov3_observation_id(image, 0, [10, 10, 30, 30])
    other_oid = make_dinov3_observation_id(image, 1, [40, 10, 60, 30])

    def apply_without_model(**overrides):
        body = {
            "input_path": str(root),
            "cluster_id": "run:1",
            "observation_ids": [oid],
            "species_name": "岩羊",
            "feedback_operation_id": "cr:model-less-guard",
            **overrides,
        }
        return review.apply_cluster_review(SimpleNamespace(**body))

    def write_boxes(*boxes, data_extra=None):
        return _write_db(
            camera,
            [
                (
                    image,
                    {
                        "检测框": list(boxes),
                        "sequence_completed": True,
                        "sequence_pending": False,
                        **(data_extra or {}),
                    },
                )
            ],
        )

    cluster_one = _cluster(
        "run:1",
        TGEF_FINGERPRINT,
        run_id="run",
        number=1,
    )
    db_path = write_boxes(_reject_box(oid, [10, 10, 30, 30], cluster_one))
    before = _snapshot(db_path)
    with pytest.raises(ValueError, match="不属于当前拒识簇"):
        apply_without_model(cluster_id="1")
    assert _snapshot(db_path) == before

    missing_fingerprint = _cluster("run:1", "", run_id="run", number=1)
    db_path = write_boxes(
        _reject_box(oid, [10, 10, 30, 30], missing_fingerprint)
    )
    before = _snapshot(db_path)
    with pytest.raises(ValueError, match="缺少模型标识"):
        apply_without_model()
    assert _snapshot(db_path) == before

    wrong_run = _cluster("run:1", TGEF_FINGERPRINT, run_id="other", number=1)
    db_path = write_boxes(_reject_box(oid, [10, 10, 30, 30], wrong_run))
    before = _snapshot(db_path)
    with pytest.raises(ValueError, match="完整的聚类标识"):
        apply_without_model()
    assert _snapshot(db_path) == before

    other_fingerprint = "c" * 64 + ":" + "d" * 64
    cluster_two = _cluster(
        "run:1",
        other_fingerprint,
        run_id="run",
        number=1,
    )
    db_path = write_boxes(
        _reject_box(oid, [10, 10, 30, 30], cluster_one),
        _reject_box(other_oid, [40, 10, 60, 30], cluster_two),
    )
    before = _snapshot(db_path)
    with pytest.raises(ValueError, match="同一聚类运行"):
        apply_without_model(observation_ids=[oid, other_oid])
    assert _snapshot(db_path) == before

    stale_oid = make_dinov3_observation_id(image, 0, [1, 1, 12, 12])
    db_path = write_boxes(
        _reject_box(stale_oid, [10, 10, 30, 30], cluster_one)
    )
    before = _snapshot(db_path)
    with pytest.raises(ValueError):
        apply_without_model(observation_ids=[stale_oid])
    assert _snapshot(db_path) == before

    for extra in (
        {"feedback_status": "confirmed"},
        {"false_positive_protected": True},
        {"false_positive": {"level": "high", "exclude": True}},
        {"accepted": True},
        {"物种": "赤狐"},
    ):
        db_path = write_boxes(
            _reject_box(oid, [10, 10, 30, 30], cluster_one, **extra)
        )
        before = _snapshot(db_path)
        with pytest.raises(ValueError):
            apply_without_model()
        assert _snapshot(db_path) == before

    db_path = write_boxes(
        _reject_box(oid, [10, 10, 30, 30], cluster_one),
        data_extra={"image_annotation": {"species": "赤狐", "count": "1"}},
    )
    before = _snapshot(db_path)
    with pytest.raises(ValueError):
        apply_without_model()
    assert _snapshot(db_path) == before

    db_path = write_boxes(_reject_box(oid, [10, 10, 30, 30], cluster_one))
    _set_validated(db_path, image.name, 1)
    before = _snapshot(db_path)
    with pytest.raises(ValueError):
        apply_without_model()
    assert _snapshot(db_path) == before
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "DELETE FROM validation WHERE image_filename = ?",
            (image.name,),
        )

    wrong_model = tmp_path / "other.neri.json"
    _write_model(wrong_model, checkpoint="f" * 64)
    db_path = write_boxes(_reject_box(oid, [10, 10, 30, 30], cluster_one))
    before = _snapshot(db_path)
    with pytest.raises(ValueError, match="不属于所选分类模型"):
        apply_without_model(classification_model_path=str(wrong_model))
    assert _snapshot(db_path) == before
    assert loaded_models == [str(wrong_model)]

    # Different snapshots can be reviewed individually, never as one cluster.
    local_model = tmp_path / "local.neri.json"
    base = _write_model(local_model, local_tgef=True)
    db_path = write_boxes(
        _reject_box(oid, [10, 10, 30, 30], cluster_one),
        _reject_box(other_oid, [40, 10, 60, 30], _cluster("run:1", base + ":local:" + "e" * 64)),
    )
    before = _snapshot(db_path)
    with pytest.raises(ValueError, match="同一聚类运行"):
        apply_without_model(
            classification_model_path=str(local_model), observation_ids=[oid, other_oid],
        )
    assert _snapshot(db_path) == before


def test_local_snapshot_requires_matching_tgef_base_and_valid_digest(tmp_path):
    path = tmp_path / "model.neri.json"
    base = _write_model(path, local_tgef=True)
    model = review._load_model(path)
    suffix = ":local:" + "c" * 64
    for invalid in (
        "d" * 64 + ":" + "b" * 64 + suffix,
        "a" * 64 + ":" + "d" * 64 + suffix,
        base + ":local:" + "z" * 64,
        base + suffix[:-1],
        base + suffix + suffix,
    ):
        with pytest.raises(ValueError, match="不属于所选分类模型"):
            review._model_matches_cluster(model, {"model_fingerprint": invalid}, {})

    for partzoom in (False, True):
        base = _write_model(path, partzoom=partzoom)
        with pytest.raises(ValueError, match="不属于所选分类模型"):
            review._model_matches_cluster(
                review._load_model(path), {"model_fingerprint": base + suffix}, {},
            )


@pytest.mark.parametrize(
    ("saved_digest", "active_digest"),
    [("", ""), ("", "c" * 64), ("d" * 64, "c" * 64), ("d" * 64, "")],
    ids=["base", "enabled", "refitted", "disabled"],
)
def test_model_less_revert_restores_model_bound_batch(
    review_client, tmp_path, saved_digest, active_digest, monkeypatch,
):
    from system.backend import tgef_adaptation

    scheduled = []
    monkeypatch.setattr(learning, "schedule_learning", lambda path: scheduled.append(Path(path)))
    model = tmp_path / "tgef.neri.json"
    fingerprint = _write_model(model, local_tgef=True)
    if active_digest:
        payload = json.loads(model.read_text(encoding="utf-8"))
        with closing(learning._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO tgef_adaptations VALUES(?,?,?,?)",
                (tgef_adaptation._key(payload), '{"mode":"manual"}', active_digest, b""),
            )
    if saved_digest:
        fingerprint += ":local:" + saved_digest
    root = tmp_path / "gallery"
    camera = root / "camera"
    camera.mkdir(parents=True)
    image = camera / "photo.jpg"
    _save_image(image)
    oid = make_dinov3_observation_id(image, 0, [10, 10, 30, 30])
    cluster = _cluster("run:1", fingerprint, run_id="run", number=1)
    db_path = _write_db(
        camera,
        [
            (
                image,
                {
                    "检测框": [_reject_box(oid, [10, 10, 30, 30], cluster)],
                    "sequence_completed": True,
                    "sequence_pending": False,
                },
            )
        ],
    )
    before = _snapshot(db_path)
    applied = review_client.post(
        APPLY,
        json={
            "input_path": str(root),
            "classification_model_path": str(model),
            "cluster_id": "run:1",
            "observation_ids": [oid],
            "species_name": "岩羊",
            "feedback_operation_id": "cr:model-bound",
        },
    )
    assert applied.status_code == 200, applied.text
    stored_model, stored_fingerprint = _batch_journal("cr:model-bound")
    assert stored_model
    assert stored_fingerprint == fingerprint
    assert scheduled == [model]
    with closing(learning._connect()) as conn:
        assert conn.execute("SELECT observation FROM samples").fetchone()[0] == oid

    reverted = review.revert_cluster_review(
        SimpleNamespace(
            classification_model_path=None,
            feedback_operation_id="cr:model-bound",
        )
    )
    assert reverted["restored_count"] == 1
    assert _snapshot(db_path) == before
    assert scheduled == [model, model]
    with closing(learning._connect()) as conn:
        assert not conn.execute("SELECT 1 FROM samples").fetchone()
