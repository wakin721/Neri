from __future__ import annotations

from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
import pytest

from system.backend import cluster_review as review
from system.backend import dinov3_learning as learning
from system.backend import rejection_search
from system.backend.cluster_recovery import ClusterRecoveryJournal
from system.detection_db import init_db, upsert_detections_bulk
from system.dinov3.observation_support import make_dinov3_observation_id


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("NERI_TRAINING_STATE_DIR", str(tmp_path / "training"))


def _make_dataset(root: Path, box_counts: list[int]):
    root.mkdir(parents=True)
    cameras = []
    observation_ids = []
    for camera_index, box_count in enumerate(box_counts):
        camera = root / f"camera-{camera_index:02d}"
        camera.mkdir()
        image_path = camera / "photo.jpg"
        Image.new("RGB", (80, 80), (40, 60, 80)).save(image_path, format="JPEG")
        boxes = []
        for box_index in range(box_count):
            column, row = box_index % 3, box_index // 3
            bbox = [
                5 + column * 25,
                5 + row * 25,
                23 + column * 25,
                23 + row * 25,
            ]
            observation_id = make_dinov3_observation_id(
                image_path,
                box_index,
                bbox,
            )
            observation_ids.append(observation_id)
            boxes.append(
                {
                    "物种": "Unknown",
                    "置信度": 0.22,
                    "边界框": bbox,
                    "observation_id": observation_id,
                    # Cross-camera review requires a shared, identifiable encoder.
                    "model_fingerprint": "a" * 64 + ":" + "b" * 64,
                    "accepted": False,
                    "sequence_pending": False,
                }
            )
        data = {
            "物种名称": "Unknown",
            "物种数量": str(box_count),
            "最低置信度": "0.220",
            "检测框": boxes,
            "sequence_completed": True,
            "sequence_pending": False,
        }
        db_path = camera / "detections.db"
        init_db(str(db_path))
        upsert_detections_bulk(
            str(db_path),
            [(image_path.stem, image_path.name, data)],
        )
        cameras.append((db_path, image_path))
    return cameras, observation_ids


def _request(root: Path, observation_ids: list[str], operation_id: str):
    return SimpleNamespace(
        input_path=str(root),
        classification_model_path=None,
        observation_ids=observation_ids,
        previous_boxes=None,
        species_name="岩羊",
        feedback_operation_id=operation_id,
    )


def _snapshot(cameras) -> dict[Path, str]:
    result = {}
    for db_path, _image in cameras:
        with closing(sqlite3.connect(db_path)) as conn:
            result[db_path] = conn.execute(
                "SELECT detection_json FROM detections"
            ).fetchone()[0]
    return result


def _species(cameras) -> list[str]:
    result = []
    for db_path, _image in cameras:
        with closing(sqlite3.connect(db_path)) as conn:
            raw = conn.execute("SELECT detection_json FROM detections").fetchone()[0]
        result.extend(box["物种"] for box in json.loads(raw)["检测框"])
    return result


def _batch_count() -> int:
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


def _batch_record(operation_id: str) -> dict | None:
    with closing(learning._connect()) as conn:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='cluster_review_batches'"
        ).fetchone()
        if not exists:
            return None
        row = conn.execute(
            "SELECT model, model_fingerprint, input_path, changes, created_at "
            "FROM cluster_review_batches WHERE operation_id=?",
            (operation_id,),
        ).fetchone()
    if row is None:
        return None
    return {
        "model": row[0],
        "model_fingerprint": row[1],
        "input_path": row[2],
        "changes": json.loads(row[3]),
        "created_at": row[4],
    }


def _delete_batch(operation_id: str) -> None:
    with closing(learning._connect()) as conn, conn:
        conn.execute(
            "DELETE FROM cluster_review_batches WHERE operation_id=?",
            (operation_id,),
        )


def _delete_receipt(operation_id: str) -> None:
    with closing(learning._connect()) as conn, conn:
        conn.execute(
            "DELETE FROM cluster_review_receipts WHERE operation_id=?",
            (operation_id,),
        )


def _pending():
    journal = ClusterRecoveryJournal(
        learning._state_root() / "cluster_review_recovery.sqlite3"
    )
    return journal.pending()


def _rewrite_first_box(db_path: Path, species: str) -> None:
    with closing(sqlite3.connect(db_path)) as conn, conn:
        raw = conn.execute("SELECT detection_json FROM detections").fetchone()[0]
        data = json.loads(raw)
        data["检测框"][0]["物种"] = species
        data["检测框"][0]["feedback_status"] = "confirmed"
        data["检测框"][0]["label_source"] = "box_annotation"
        conn.execute(
            "UPDATE detections SET detection_json=?",
            (json.dumps(data, ensure_ascii=False),),
        )


def _write_raw(db_path: Path, raw: str) -> None:
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "UPDATE detections SET detection_json=?",
            (raw,),
        )


def _file_stamps(cameras) -> list[tuple[int, int]]:
    return [
        (image_path.stat().st_size, image_path.stat().st_mtime_ns)
        for _db_path, image_path in cameras
    ]


def _put_apply_journal(
    operation_id: str,
    cameras,
    originals: dict[Path, str],
    applied: dict[Path, str],
    stamps: list[tuple[int, int]],
) -> None:
    changes = []
    for (db_path, image_path), stamp in zip(cameras, stamps):
        changes.append(
            {
                "path": str(image_path.resolve()),
                "directory": str(image_path.parent.resolve()),
                "base_name": image_path.stem,
                "name": image_path.name,
                "original": originals[db_path],
                "new": applied[db_path],
                "file_stamp": list(stamp),
                "validated": None,
                "box_count": 1,
            }
        )
    ClusterRecoveryJournal(review._journal_path()).put(
        operation_id,
        "apply",
        {
            "model": "",
            "model_fingerprint": "",
            "input_path": str(cameras[0][1].parents[1]),
            "created_at": "2026-12-23T00:00:00+00:00",
            "changes": changes,
        },
    )


def _put_revert_journal(
    operation_id: str,
    cameras,
    originals: dict[Path, str],
    applied: dict[Path, str],
    stamps: list[tuple[int, int]],
    metadata: dict | None,
) -> None:
    changes = []
    for (db_path, image_path), stamp in zip(cameras, stamps):
        changes.append(
            {
                "path": str(image_path.resolve()),
                "directory": str(image_path.parent.resolve()),
                "base_name": image_path.stem,
                "name": image_path.name,
                "original": originals[db_path],
                "applied": applied[db_path],
                "file_stamp": list(stamp),
                "validated": None,
                "box_count": 1,
            }
        )
    payload = {
        key: (metadata or {}).get(key, "")
        for key in ("model", "model_fingerprint", "input_path")
    }
    payload["created_at"] = (metadata or {}).get(
        "created_at",
        "2026-12-23T00:00:00+00:00",
    )
    payload["changes"] = changes
    ClusterRecoveryJournal(review._journal_path()).put(
        operation_id,
        "revert",
        payload,
    )


def test_review_writes_back_to_existing_camera_name_despite_case_difference(tmp_path, monkeypatch):
    from system.backend import camera_records

    monkeypatch.setattr(camera_records, "_case_insensitive_paths", lambda: True)
    monkeypatch.setattr(camera_records, "_filename_key", str.lower)
    root = tmp_path / "gallery"
    cameras, ids = _make_dataset(root, [1])
    database, photo = cameras[0]
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("UPDATE detections SET base_name='PHOTO', image_filename='PHOTO.JPG'")
    original = _snapshot(cameras)
    request = _request(root, ids, "cr:legacy-case")
    result = review.apply_similar_review(request)
    assert result["count"] == 1 and len(result["paths"]) == 1
    assert _species(cameras) == ["岩羊"]
    assert review.revert_cluster_review(request)["restored_count"] == 1
    assert _snapshot(cameras) == original
    with closing(sqlite3.connect(database)) as db, db:
        assert db.execute("SELECT image_filename FROM detections").fetchall() == [("PHOTO.JPG",)]
        db.execute("INSERT OR REPLACE INTO validation VALUES (?, 1)", (photo.name,))
    with pytest.raises(ValueError, match="校验"):
        review.apply_similar_review(_request(root, ids, "cr:protected-case"))
    assert _snapshot(cameras) == original


def test_case_variant_validation_blocks_a_stale_submit_and_undo(tmp_path, monkeypatch):
    from system.backend import camera_records

    monkeypatch.setattr(camera_records, "_case_insensitive_paths", lambda: True)
    monkeypatch.setattr(camera_records, "_filename_key", str.lower)
    root = tmp_path / "gallery"
    cameras, ids = _make_dataset(root, [1])
    database, _ = cameras[0]

    def mark(enabled):
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("DELETE FROM validation")
            if enabled:
                db.execute("INSERT INTO validation VALUES('PHOTO.JPG', 1)")

    request = _request(root, ids, "cr:case-validation")
    mark(True)
    with pytest.raises(ValueError, match="校验"):
        review.apply_similar_review(request)
    assert _species(cameras) == ["Unknown"]
    mark(False)
    review.apply_similar_review(request)
    mark(True)
    with pytest.raises(ValueError, match="已有新的标注"):
        review.revert_cluster_review(request)
    assert _species(cameras) == ["岩羊"]


def test_many_targets_share_one_lookup_and_one_media_path(tmp_path, monkeypatch):
    from system.dinov3 import observation_support

    root = tmp_path / "gallery"
    cameras, ids = _make_dataset(root, [200])
    path = cameras[0][1]
    selected = list(reversed(ids[-100:]))
    original = _snapshot(cameras)
    resolve = Path.resolve
    media_resolutions = []

    def count_resolves(self, *args, **kwargs):
        if self == path:
            media_resolutions.append(self)
        return resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", count_resolves)
    with patch.object(
        observation_support, "_box_observation_ids", wraps=observation_support._box_observation_ids
    ) as lookups:
        result = review.apply_similar_review(_request(root, selected, "cr:large-clip"))
    assert result["count"] == len(selected)
    assert lookups.call_count <= len(ids) + len(selected)
    assert len(media_resolutions) < 20
    raw = json.loads(_snapshot(cameras)[cameras[0][0]])
    assert [box["物种"] for box in raw["检测框"]] == ["Unknown"] * 100 + ["岩羊"] * 100
    assert review.revert_cluster_review("cr:large-clip")["restored_count"] == 100
    assert _snapshot(cameras) == original


def test_64_boxes_across_11_cameras_commit_and_revert(tmp_path):
    root = tmp_path / "gallery"
    cameras, observation_ids = _make_dataset(
        root,
        [6] * 10 + [4],
    )
    assert len(observation_ids) == 64
    baseline = _snapshot(cameras)

    applied = review.apply_similar_review(
        _request(root, observation_ids, "cr:recovery-64")
    )

    assert applied["count"] == 64
    assert len(applied["paths"]) == 11
    assert len(applied["items"]) == 11
    assert _species(cameras) == ["岩羊"] * 64
    assert _batch_count() == 1
    assert _pending() == []

    reverted = review.revert_cluster_review("cr:recovery-64")

    assert reverted["restored_count"] == 64
    assert len(reverted["paths"]) == 11
    assert _species(cameras) == ["Unknown"] * 64
    assert _snapshot(cameras) == baseline
    assert _batch_count() == 0
    assert _pending() == []


def test_similar_selection_validation_receives_request_order_before_mutation(
    tmp_path,
    monkeypatch,
):
    root = tmp_path / "gallery"
    _cameras, observation_ids = _make_dataset(root, [2, 2])
    requested = [
        observation_ids[3],
        observation_ids[0],
        observation_ids[2],
        observation_ids[1],
    ]
    captured = []

    def capture(_request, boxes, *, records):
        assert set(records) == set(requested)
        captured.append(
            (
                [box["observation_id"] for box in boxes],
                [box["物种"] for box in boxes],
            )
        )

    monkeypatch.setattr(
        rejection_search,
        "validate_similar_selection",
        capture,
        raising=False,
    )

    review.apply_similar_review(
        _request(root, requested, "cr:validation-order")
    )

    assert captured == [(requested, ["Unknown"] * len(requested))]


def test_main_database_pre_commit_failure_recovers_after_restart(tmp_path):
    root = tmp_path / "gallery"
    cameras, observation_ids = _make_dataset(root, [1] * 10)
    request = _request(root, observation_ids, "cr:pre-main-failure")

    with patch.object(
        review,
        "_saved_items",
        side_effect=RuntimeError("injected before main commit"),
    ):
        with pytest.raises(RuntimeError, match="injected before main commit"):
            review.apply_similar_review(request)

    assert _species(cameras) == ["岩羊"] * 10
    assert _batch_count() == 0
    assert [item["kind"] for item in _pending()] == ["apply"]

    recovered = review.recover_pending_reviews()

    assert recovered["recovered"] == [
        {
            "operation_id": "cr:pre-main-failure",
            "kind": "apply",
            "warning": "",
        }
    ]
    assert _species(cameras) == ["岩羊"] * 10
    assert _batch_count() == 1
    assert _pending() == []
    retried = review.apply_similar_review(request)
    assert retried["operation_id"] == "cr:pre-main-failure"
    assert retried["count"] == 10
    assert _species(cameras) == ["岩羊"] * 10
    assert review.revert_cluster_review("cr:pre-main-failure")["restored_count"] == 10
    assert _species(cameras) == ["Unknown"] * 10


def test_process_exit_after_first_camera_commit_recovers_remaining(tmp_path, monkeypatch):
    root = tmp_path / "gallery"
    cameras, observation_ids = _make_dataset(root, [1] * 10)
    env = os.environ.copy()
    env["NERI_DINO_STATE_DIR"] = str(learning._state_root())
    env["NERI_TEST_ROOT"] = str(root)
    env["NERI_TEST_IDS"] = json.dumps(observation_ids)
    script = r"""
import json
import os
from types import SimpleNamespace
from system.backend import cluster_review as review

def crash_after_first_commit(handles, compensations, message):
    first = sorted(handles)[0]
    handles[first].connection.commit()
    os._exit(37)

review._commit_standalone = crash_after_first_commit
request = SimpleNamespace(
    input_path=os.environ["NERI_TEST_ROOT"],
    classification_model_path=None,
    observation_ids=json.loads(os.environ["NERI_TEST_IDS"]),
    previous_boxes=None,
    species_name="岩羊",
    feedback_operation_id="cr:process-exit",
)
review.apply_similar_review(request)
os._exit(0)
"""
    completed = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert completed.returncode == 37, completed.stderr
    assert _species(cameras).count("岩羊") == 1
    assert _batch_count() == 0
    assert [item["kind"] for item in _pending()] == ["apply"]

    from fastapi.testclient import TestClient
    from system.backend import main_core
    monkeypatch.setattr(main_core, "get_queue", lambda: SimpleNamespace(start=lambda: None, stop=lambda: None))
    with TestClient(main_core.app) as client:
        assert client.get("/api/health").status_code == 200
    assert _species(cameras) == ["岩羊"] * 10
    assert _batch_count() == 1
    assert _pending() == []
    assert review.recover_pending_reviews() == {"recovered": []}


def test_clean_startup_does_not_create_or_lock_review_state(monkeypatch):
    monkeypatch.setattr(
        learning,
        "_write_lock",
        lambda **_kwargs: pytest.fail("unexpected startup write"),
    )
    assert review.recover_pending_reviews() == {"recovered": []}
    assert not review._journal_path().exists()


@pytest.mark.parametrize(
    "batch_present,states,expected_species,expected_batches",
    [
        pytest.param(
            True,
            ("applied", "original"),
            ["岩羊", "岩羊"],
            1,
            id="main-present-camera-partial",
        ),
        pytest.param(
            True,
            ("original", "original"),
            ["岩羊", "岩羊"],
            1,
            id="main-present-cameras-pending",
        ),
        pytest.param(
            False,
            ("applied", "original"),
            ["岩羊", "岩羊"],
            1,
            id="main-missing-camera-partial",
        ),
        pytest.param(
            False,
            ("applied", "applied"),
            ["岩羊", "岩羊"],
            1,
            id="main-missing-cameras-applied",
        ),
        pytest.param(
            False,
            ("original", "original"),
            ["Unknown", "Unknown"],
            0,
            id="main-missing-cameras-pending",
        ),
    ],
)
def test_attached_apply_recovery_reconciles_all_camera_states(
    tmp_path,
    batch_present,
    states,
    expected_species,
    expected_batches,
):
    root = tmp_path / "gallery"
    cameras, observation_ids = _make_dataset(root, [1, 1])
    originals = _snapshot(cameras)
    stamps = _file_stamps(cameras)
    review.apply_similar_review(
        _request(root, observation_ids, "cr:attached-apply")
    )
    applied = _snapshot(cameras)
    if not batch_present:
        _delete_batch("cr:attached-apply")
    for (db_path, _image_path), state in zip(cameras, states):
        _write_raw(
            db_path,
            applied[db_path] if state == "applied" else originals[db_path],
        )
    _put_apply_journal(
        "cr:attached-apply",
        cameras,
        originals,
        applied,
        stamps,
    )

    recovered = review.recover_pending_reviews()

    assert recovered["recovered"][0]["warning"] == ""
    assert _species(cameras) == expected_species
    assert _batch_count() == expected_batches
    assert _pending() == []


@pytest.mark.parametrize(
    "batch_present,states",
    [
        pytest.param(True, ("original", "applied"), id="main-present-camera-partial"),
        pytest.param(False, ("original", "applied"), id="main-missing-camera-partial"),
        pytest.param(False, ("applied", "applied"), id="main-missing-cameras-applied"),
        pytest.param(True, ("original", "original"), id="main-present-cameras-reverted"),
        pytest.param(False, ("original", "original"), id="main-missing-cameras-reverted"),
    ],
)
def test_attached_revert_recovery_reconciles_all_camera_states(
    tmp_path,
    batch_present,
    states,
):
    root = tmp_path / "gallery"
    cameras, observation_ids = _make_dataset(root, [1, 1])
    originals = _snapshot(cameras)
    stamps = _file_stamps(cameras)
    review.apply_similar_review(
        _request(root, observation_ids, "cr:attached-revert")
    )
    applied = _snapshot(cameras)
    metadata = _batch_record("cr:attached-revert")
    if not batch_present:
        _delete_batch("cr:attached-revert")
    for (db_path, _image_path), state in zip(cameras, states):
        _write_raw(
            db_path,
            applied[db_path] if state == "applied" else originals[db_path],
        )
    _put_revert_journal(
        "cr:attached-revert",
        cameras,
        originals,
        applied,
        stamps,
        metadata,
    )

    recovered = review.recover_pending_reviews()

    assert recovered["recovered"][0]["warning"] == ""
    assert _species(cameras) == ["Unknown", "Unknown"]
    assert _batch_count() == 0
    assert _pending() == []


def test_review_writes_request_durable_lock_and_full_standalone_cameras(
    tmp_path,
    monkeypatch,
):
    root = tmp_path / "gallery"
    cameras, observation_ids = _make_dataset(root, [1, 1])
    calls = []
    attached_sync = []
    original_lock = learning._write_lock
    original_replace = review._replace_detection

    @contextmanager
    def recording_lock(*, durable=False):
        calls.append(durable)
        with original_lock(durable=durable) as conn:
            yield conn

    def recording_replace(handle, *args, **kwargs):
        if not handle.standalone:
            alias = handle.prefix.rstrip(".")
            attached_sync.append(
                handle.connection.execute(
                    f"PRAGMA {alias}.synchronous"
                ).fetchone()[0]
            )
        return original_replace(handle, *args, **kwargs)

    monkeypatch.setattr(learning, "_write_lock", recording_lock)
    monkeypatch.setattr(review, "_replace_detection", recording_replace)
    review.apply_similar_review(
        _request(root, observation_ids, "cr:durable")
    )
    review.revert_cluster_review("cr:durable")

    assert calls == [True, True]
    assert attached_sync and all(level == 2 for level in attached_sync)
    with review._open_camera_handles(
        None,
        [image_path.parent for _db_path, image_path in cameras],
        force_standalone=True,
    ) as (handles, attached):
        assert attached is False
        for handle in handles.values():
            assert handle.connection.execute("PRAGMA synchronous").fetchone()[0] == 2


def test_startup_probe_recovers_hot_review_journal(tmp_path):
    journal_path = review._journal_path()
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["NERI_TEST_DB"] = str(journal_path)
    script = r"""
import os
import sqlite3

conn = sqlite3.connect(os.environ["NERI_TEST_DB"])
conn.execute("PRAGMA synchronous=FULL")
conn.execute("BEGIN IMMEDIATE")
conn.execute("CREATE TABLE intents(x)")
os._exit(37)
"""
    completed = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert completed.returncode == 37, completed.stderr
    sidecar = journal_path.with_name(journal_path.name + "-journal")
    assert journal_path.is_file()
    assert sidecar.is_file()
    assert ClusterRecoveryJournal.has_pending(journal_path) is False
    assert not sidecar.exists()
    assert review.recover_pending_reviews() == {"recovered": []}
    assert ClusterRecoveryJournal(journal_path).pending() == []


def test_apply_recovery_preserves_third_party_edit(tmp_path):
    root = tmp_path / "gallery"
    cameras, observation_ids = _make_dataset(root, [1] * 10)
    with patch.object(review, "_saved_items", side_effect=RuntimeError("stop")):
        with pytest.raises(RuntimeError, match="stop"):
            review.apply_similar_review(
                _request(root, observation_ids, "cr:apply-conflict")
            )
    _rewrite_first_box(cameras[4][0], "赤狐")

    recovered = review.recover_pending_reviews()

    assert "其他修改" in recovered["recovered"][0]["warning"]
    species = _species(cameras)
    assert species[4] == "赤狐"
    assert species[:4] + species[5:] == ["Unknown"] * 9
    assert _batch_count() == 0
    assert _pending() == []


def test_apply_recovery_with_main_marker_aborts_and_clears_batch_on_conflict(
    tmp_path,
):
    root = tmp_path / "gallery"
    cameras, observation_ids = _make_dataset(root, [1, 1])
    originals = _snapshot(cameras)
    stamps = _file_stamps(cameras)
    review.apply_similar_review(
        _request(root, observation_ids, "cr:apply-main-conflict")
    )
    applied = _snapshot(cameras)
    for db_path, _image_path in cameras:
        _write_raw(db_path, originals[db_path])
    _rewrite_first_box(cameras[0][0], "赤狐")
    _put_apply_journal(
        "cr:apply-main-conflict",
        cameras,
        originals,
        applied,
        stamps,
    )

    recovered = review.recover_pending_reviews()

    assert "其他修改" in recovered["recovered"][0]["warning"]
    assert _species(cameras) == ["赤狐", "Unknown"]
    assert _batch_count() == 0
    assert _pending() == []
    with closing(learning._connect()) as conn:
        assert review._receipt_row(conn, "cr:apply-main-conflict") is None


def test_partial_revert_failure_preserves_third_party_edit(tmp_path):
    root = tmp_path / "gallery"
    cameras, observation_ids = _make_dataset(root, [1] * 10)
    review.apply_similar_review(_request(root, observation_ids, "cr:revert-conflict"))
    applied = _snapshot(cameras)

    def commit_first_then_fail(handles, compensations, message):
        first = sorted(handles)[0]
        handles[first].connection.commit()
        raise RuntimeError("injected after first revert commit")

    with patch.object(review, "_commit_standalone", side_effect=commit_first_then_fail):
        with pytest.raises(RuntimeError, match="injected after first revert commit"):
            review.revert_cluster_review("cr:revert-conflict")

    assert _species(cameras)[0] == "Unknown"
    assert _species(cameras)[1:] == ["岩羊"] * 9
    assert _batch_count() == 1
    assert [item["kind"] for item in _pending()] == ["revert"]
    _rewrite_first_box(cameras[1][0], "赤狐")

    recovered = review.recover_pending_reviews()

    assert "其他修改" in recovered["recovered"][0]["warning"]
    species = _species(cameras)
    assert species[0] == "Unknown"
    assert species[1] == "赤狐"
    assert species[2:] == ["Unknown"] * 8
    assert _batch_count() == 1
    retained = _batch_record("cr:revert-conflict")
    assert retained is not None
    assert len(retained["changes"]) == 1
    assert Path(retained["changes"][0]["path"]) == cameras[1][1].resolve()
    assert retained["changes"][0]["conflict"] == "detection_changed"

    with pytest.raises(ValueError, match="已有新的标注"):
        review.revert_cluster_review("cr:revert-conflict")
    assert _species(cameras)[1] == "赤狐"
    assert _batch_count() == 1

    _write_raw(cameras[1][0], applied[cameras[1][0]])
    reverted = review.revert_cluster_review("cr:revert-conflict")

    assert reverted["restored_count"] == 1
    assert _species(cameras) == ["Unknown"] * 10
    assert _batch_count() == 0
    assert _pending() == []


def test_revert_recovery_recreates_conflict_batch_without_main_marker(tmp_path):
    root = tmp_path / "gallery"
    cameras, observation_ids = _make_dataset(root, [1, 1])
    originals = _snapshot(cameras)
    stamps = _file_stamps(cameras)
    review.apply_similar_review(
        _request(root, observation_ids, "cr:revert-no-marker-conflict")
    )
    applied = _snapshot(cameras)
    metadata = _batch_record("cr:revert-no-marker-conflict")
    assert metadata is not None
    _delete_batch("cr:revert-no-marker-conflict")
    _write_raw(cameras[0][0], originals[cameras[0][0]])
    _rewrite_first_box(cameras[1][0], "赤狐")
    _put_revert_journal(
        "cr:revert-no-marker-conflict",
        cameras,
        originals,
        applied,
        stamps,
        metadata,
    )

    recovered = review.recover_pending_reviews()

    assert "其他修改" in recovered["recovered"][0]["warning"]
    assert _species(cameras) == ["Unknown", "赤狐"]
    assert _pending() == []
    retained = _batch_record("cr:revert-no-marker-conflict")
    assert retained is not None
    assert retained["model"] == metadata["model"]
    assert retained["model_fingerprint"] == metadata["model_fingerprint"]
    assert retained["input_path"] == metadata["input_path"]
    assert retained["created_at"] == metadata["created_at"]
    assert len(retained["changes"]) == 1
    assert Path(retained["changes"][0]["path"]) == cameras[1][1].resolve()
    assert retained["changes"][0]["conflict"] == "detection_changed"


def test_revert_recovery_retains_changed_file_with_usable_revision(tmp_path):
    root = tmp_path / "gallery"
    cameras, observation_ids = _make_dataset(root, [1, 1])
    originals = _snapshot(cameras)
    stamps = _file_stamps(cameras)
    review.apply_similar_review(
        _request(root, observation_ids, "cr:stamp-conflict")
    )
    applied = _snapshot(cameras)
    metadata = _batch_record("cr:stamp-conflict")
    _write_raw(cameras[0][0], originals[cameras[0][0]])
    image_path = cameras[1][1]
    stat = image_path.stat()
    os.utime(
        image_path,
        ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000),
    )
    _put_revert_journal(
        "cr:stamp-conflict",
        cameras,
        originals,
        applied,
        stamps,
        metadata,
    )

    recovered = review.recover_pending_reviews()

    assert "其他修改" in recovered["recovered"][0]["warning"]
    assert _species(cameras) == ["Unknown", "岩羊"]
    retained = _batch_record("cr:stamp-conflict")
    assert retained is not None
    assert len(retained["changes"]) == 1
    assert Path(retained["changes"][0]["path"]) == image_path.resolve()
    assert retained["changes"][0]["conflict"] == "file_changed"
    assert _pending() == []

    reverted = review.revert_cluster_review("cr:stamp-conflict")

    assert reverted["restored_count"] == 1
    assert _species(cameras) == ["Unknown", "Unknown"]
    assert _batch_count() == 0


def test_apply_and_revert_cleanup_failures_are_idempotent(tmp_path):
    root = tmp_path / "gallery"
    cameras, observation_ids = _make_dataset(root, [1, 1])
    request = _request(root, observation_ids, "cr:cleanup-receipt")
    original_delete = ClusterRecoveryJournal.delete
    fail_next = {"value": True}

    def fail_once(journal, *args, **kwargs):
        if fail_next["value"]:
            fail_next["value"] = False
            raise sqlite3.OperationalError("database is locked")
        return original_delete(journal, *args, **kwargs)

    with patch.object(ClusterRecoveryJournal, "delete", fail_once):
        applied = review.apply_similar_review(request)

    assert applied["count"] == 2
    assert _species(cameras) == ["岩羊"] * 2
    assert _batch_count() == 1
    assert [item["kind"] for item in _pending()] == ["apply"]

    changed = _request(root, observation_ids, "cr:cleanup-receipt")
    changed.species_name = "赤狐"
    with pytest.raises(ValueError, match="操作号"):
        review.apply_similar_review(changed)
    assert _species(cameras) == ["岩羊"] * 2
    assert _batch_count() == 1

    retried = review.apply_similar_review(request)
    assert retried["operation_id"] == "cr:cleanup-receipt"
    assert retried["count"] == 2
    assert retried["paths"] == applied["paths"]
    assert _species(cameras) == ["岩羊"] * 2
    assert _batch_count() == 1
    assert _pending() == []

    fail_next["value"] = True
    with patch.object(ClusterRecoveryJournal, "delete", fail_once):
        reverted = review.revert_cluster_review(request)

    assert reverted["restored_count"] == 2
    assert _species(cameras) == ["Unknown"] * 2
    assert _batch_count() == 0
    assert [item["kind"] for item in _pending()] == ["revert"]

    reverted_again = review.revert_cluster_review(request)
    assert reverted_again["operation_id"] == "cr:cleanup-receipt"
    assert reverted_again["restored_count"] == 2
    assert reverted_again["paths"] == reverted["paths"]
    with pytest.raises(ValueError, match="已撤销"):
        review.apply_similar_review(request)
    assert _species(cameras) == ["Unknown"] * 2
    assert _batch_count() == 0
    assert _pending() == []

    different_revert = SimpleNamespace(
        feedback_operation_id="cr:cleanup-receipt",
        classification_model_path=str(tmp_path / "other.neri.json"),
    )
    with pytest.raises(ValueError, match="操作号"):
        review.revert_cluster_review(different_revert)


@pytest.mark.parametrize("undo", [False, True])
def test_cleanup_failure_then_later_edit_never_replays_committed_rows(tmp_path, undo):
    root = tmp_path / "gallery"
    cameras, observation_ids = _make_dataset(root, [1, 1])
    request = _request(root, observation_ids, "cr:after-cleanup")
    original = _snapshot(cameras)
    if undo:
        review.apply_similar_review(request)
        original = _snapshot(cameras)

    with patch.object(ClusterRecoveryJournal, "delete", side_effect=OSError("locked")):
        if undo:
            review.revert_cluster_review(request)
        else:
            review.apply_similar_review(request)

    # A later editor may change a row or put it back exactly as it was.
    _rewrite_first_box(cameras[0][0], "赤狐")
    _write_raw(cameras[1][0], original[cameras[1][0]])
    current = _snapshot(cameras)
    review.recover_pending_reviews()
    assert _snapshot(cameras) == current
    assert _batch_count() == (0 if undo else 1)
    assert _pending() == []
    retry = (review.revert_cluster_review if undo else review.apply_similar_review)(request)
    assert len(retry["items"]) == 2
    assert "赤狐" in retry["items"][0].model_dump_json()
    assert _snapshot(cameras) == current
    with closing(learning._connect()) as conn:
        row = conn.execute(
            "SELECT apply_result, revert_result FROM cluster_review_receipts "
            "WHERE operation_id=?", ("cr:after-cleanup",)
        ).fetchone()
    assert all("items" not in json.loads(value) for value in row if value)


def test_revert_recovery_retry_returns_receipt(tmp_path):
    root = tmp_path / "gallery"
    cameras, observation_ids = _make_dataset(root, [1] * 10)
    request = _request(root, observation_ids, "cr:revert-recovery-receipt")
    review.apply_similar_review(request)

    def interrupt_after_first_commit(handles, compensations, message):
        first = sorted(handles)[0]
        handles[first].connection.commit()
        raise RuntimeError("interrupted revert")

    with patch.object(
        review,
        "_commit_standalone",
        side_effect=interrupt_after_first_commit,
    ):
        with pytest.raises(RuntimeError, match="interrupted revert"):
            review.revert_cluster_review(request)
    assert _species(cameras).count("Unknown") == 1
    assert [item["kind"] for item in _pending()] == ["revert"]

    recovered = review.recover_pending_reviews()
    assert recovered["recovered"][0]["operation_id"] == (
        "cr:revert-recovery-receipt"
    )
    assert _species(cameras) == ["Unknown"] * 10
    assert _batch_count() == 0
    assert _pending() == []

    retried = review.revert_cluster_review(request)
    assert retried["operation_id"] == "cr:revert-recovery-receipt"
    assert retried["restored_count"] == 10
    assert _species(cameras) == ["Unknown"] * 10
    assert _batch_count() == 0
    assert _pending() == []


def test_legacy_batch_without_receipt_still_rejects_duplicate_apply(tmp_path):
    root = tmp_path / "gallery"
    cameras, observation_ids = _make_dataset(root, [1, 1])
    request = _request(root, observation_ids, "cr:legacy-batch")
    review.apply_similar_review(request)
    _delete_receipt("cr:legacy-batch")

    with pytest.raises(ValueError, match="重复"):
        review.apply_similar_review(request)
    assert _species(cameras) == ["岩羊"] * 2
    assert _batch_count() == 1
    assert review.revert_cluster_review(request)["restored_count"] == 2


def test_journal_token_delete_is_safe_across_threads(tmp_path):
    journal_path = learning._state_root() / "cluster_review_recovery.sqlite3"
    first = ClusterRecoveryJournal(journal_path)
    second = ClusterRecoveryJournal(journal_path)
    apply_ready = threading.Event()
    revert_written = threading.Event()
    cleanup_done = threading.Event()
    errors: list[BaseException] = []
    observed: list[list[str]] = []

    def old_writer():
        try:
            token = first.put("cr:threaded", "apply", {"changes": []})
            apply_ready.set()
            assert revert_written.wait(timeout=10)
            first.delete("cr:threaded", token)
            cleanup_done.set()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def new_writer():
        try:
            assert apply_ready.wait(timeout=10)
            second.put("cr:threaded", "revert", {"changes": []})
            revert_written.set()
            assert cleanup_done.wait(timeout=10)
            observed.append([item["kind"] for item in second.pending()])
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=old_writer),
        threading.Thread(target=new_writer),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)
    assert not errors, errors
    assert observed == [["revert"]]
    assert [item["kind"] for item in second.pending()] == ["revert"]


def test_journal_token_delete_is_safe_across_processes(tmp_path):
    journal_path = tmp_path / "journal.sqlite3"
    ready = tmp_path / "apply-ready"
    placed = tmp_path / "revert-placed"
    cleaned = tmp_path / "cleanup-done"
    script = r"""
import os
from pathlib import Path
import time
from system.backend.cluster_recovery import ClusterRecoveryJournal

journal = ClusterRecoveryJournal(Path(os.environ["NERI_TEST_JOURNAL"]))
ready = Path(os.environ["NERI_TEST_READY"])
placed = Path(os.environ["NERI_TEST_PLACED"])
cleaned = Path(os.environ["NERI_TEST_CLEANED"])
deadline = time.monotonic() + 20
while not ready.exists():
    if time.monotonic() > deadline:
        raise TimeoutError("apply intent not written")
    time.sleep(0.02)
journal.put("cr:process-token", "revert", {"changes": []})
placed.write_text("1", encoding="utf-8")
while not cleaned.exists():
    if time.monotonic() > deadline:
        raise TimeoutError("stale cleanup not finished")
    time.sleep(0.02)
print(",".join(item["kind"] for item in journal.pending()))
"""
    env = os.environ.copy()
    env.update(
        {
            "NERI_TEST_JOURNAL": str(journal_path),
            "NERI_TEST_READY": str(ready),
            "NERI_TEST_PLACED": str(placed),
            "NERI_TEST_CLEANED": str(cleaned),
        }
    )
    process = subprocess.Popen(
        [sys.executable, "-B", "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    journal = ClusterRecoveryJournal(journal_path)
    token = journal.put("cr:process-token", "apply", {"changes": []})
    ready.write_text("1", encoding="utf-8")
    deadline = time.monotonic() + 20
    while not placed.exists():
        if time.monotonic() > deadline:
            process.kill()
            raise TimeoutError("revert intent not written by child")
        time.sleep(0.02)
    journal.delete("cr:process-token", token)
    cleaned.write_text("1", encoding="utf-8")
    stdout, stderr = process.communicate(timeout=30)
    assert process.returncode == 0, stderr
    assert stdout.strip() == "revert"
    assert [item["kind"] for item in journal.pending()] == ["revert"]


def test_apply_cleanup_cannot_delete_concurrent_revert_intent(tmp_path):
    root = tmp_path / "gallery"
    cameras, observation_ids = _make_dataset(root, [1] * 10)
    request = _request(root, observation_ids, "cr:thread-overlap")
    cleanup_waiting = threading.Event()
    revert_durable = threading.Event()
    cleanup_done = threading.Event()
    errors: list[BaseException] = []
    applied: list[dict] = []
    original_delete = ClusterRecoveryJournal.delete
    original_put = ClusterRecoveryJournal.put
    original_commit = review._commit_standalone

    def coordinated_delete(journal, *args, **kwargs):
        if threading.current_thread().name == "first-apply":
            cleanup_waiting.set()
            assert revert_durable.wait(timeout=20)
            result = original_delete(journal, *args, **kwargs)
            cleanup_done.set()
            return result
        return original_delete(journal, *args, **kwargs)

    def coordinated_put(journal, operation_id, kind, payload):
        token = original_put(journal, operation_id, kind, payload)
        if kind == "revert" and threading.current_thread().name == "revert":
            assert [item["kind"] for item in journal.pending()] == ["revert"]
            revert_durable.set()
            assert cleanup_done.wait(timeout=20)
        return token

    def apply_thread():
        try:
            applied.append(review.apply_similar_review(request))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def revert_thread():
        def interrupted(handles, compensations, message):
            if not revert_durable.is_set():
                return original_commit(handles, compensations, message)
            first = sorted(handles)[0]
            handles[first].connection.commit()
            raise RuntimeError("interrupted revert")

        with patch.object(review, "_commit_standalone", interrupted):
            try:
                review.revert_cluster_review(request)
            except RuntimeError as exc:
                if "interrupted revert" not in str(exc):
                    errors.append(exc)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

    with (
        patch.object(ClusterRecoveryJournal, "delete", coordinated_delete),
        patch.object(ClusterRecoveryJournal, "put", coordinated_put),
    ):
        apply_worker = threading.Thread(target=apply_thread, name="first-apply")
        apply_worker.start()
        assert cleanup_waiting.wait(timeout=20)
        revert_worker = threading.Thread(target=revert_thread, name="revert")
        revert_worker.start()
        apply_worker.join(timeout=30)
        revert_worker.join(timeout=30)

    assert not apply_worker.is_alive()
    assert not revert_worker.is_alive()
    assert not errors, errors
    assert applied and applied[0]["count"] == 10
    assert [item["kind"] for item in _pending()] == ["revert"]
    assert _species(cameras).count("Unknown") == 1
    assert _species(cameras).count("岩羊") == 9
    assert _batch_count() == 1

    recovered = review.recover_pending_reviews()
    assert recovered["recovered"][0]["operation_id"] == "cr:thread-overlap"
    assert _pending() == []
    assert _species(cameras) == ["Unknown"] * 10
    assert _batch_count() == 0


def test_offline_pending_batch_is_isolated_and_blocks_same_camera(tmp_path):
    root = tmp_path / "gallery"
    cameras, observation_ids = _make_dataset(root, [1] * 10)
    other = tmp_path / "other"
    _other_cameras, other_ids = _make_dataset(other, [1])
    with patch.object(review, "_saved_items", side_effect=RuntimeError("stop")):
        with pytest.raises(RuntimeError, match="stop"):
            review.apply_similar_review(
                _request(root, observation_ids, "cr:offline-batch")
            )
    assert _batch_count() == 0
    assert [item["kind"] for item in _pending()] == ["apply"]
    assert _species(cameras) == ["岩羊"] * 10

    disconnected = cameras[1][1].parent
    renamed = root / "disconnected"
    disconnected.rename(renamed)
    try:
        recovered = review.recover_pending_reviews()
        assert recovered["recovered"] == []
        assert recovered["deferred"][0]["operation_id"] == "cr:offline-batch"
        assert [item["kind"] for item in _pending()] == ["apply"]

        unrelated = review.apply_similar_review(
            _request(other, other_ids, "cr:unrelated-online")
        )
        assert unrelated["count"] == 1
        assert [item["kind"] for item in _pending()] == ["apply"]

        same_camera = _request(root, [observation_ids[0]], "cr:same-camera")
        same_camera.species_name = "赤狐"
        with pytest.raises(ValueError, match="恢复|失联|尚未"):
            review.apply_similar_review(same_camera)
        assert _species([cameras[0]]) == ["岩羊"]
        assert [item["kind"] for item in _pending()] == ["apply"]
    finally:
        renamed.rename(disconnected)

    recovered = review.recover_pending_reviews()
    assert recovered["recovered"][0]["operation_id"] == "cr:offline-batch"
    assert _pending() == []
    assert _species(cameras) == ["岩羊"] * 10
    assert _batch_record("cr:offline-batch") is not None


def test_offline_batch_does_not_block_other_pending_recovery(tmp_path):
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    first_cameras, first_ids = _make_dataset(first_root, [1] * 10)
    second_cameras, second_ids = _make_dataset(second_root, [1] * 10)
    with patch.object(review, "_saved_items", side_effect=RuntimeError("first")):
        with pytest.raises(RuntimeError, match="first"):
            review.apply_similar_review(
                _request(first_root, first_ids, "cr:offline-first")
            )

    disconnected = first_cameras[1][1].parent
    renamed = first_root / "disconnected"
    disconnected.rename(renamed)
    try:
        with patch.object(review, "_saved_items", side_effect=RuntimeError("second")):
            with pytest.raises(RuntimeError, match="second"):
                review.apply_similar_review(
                    _request(second_root, second_ids, "cr:online-second")
                )

        recovered = review.recover_pending_reviews()
        assert [item["operation_id"] for item in recovered["recovered"]] == [
            "cr:online-second"
        ]
        assert [item["operation_id"] for item in recovered["deferred"]] == [
            "cr:offline-first"
        ]
        assert _species(second_cameras) == ["岩羊"] * 10
        assert [item["operation_id"] for item in _pending()] == [
            "cr:offline-first"
        ]
    finally:
        renamed.rename(disconnected)

    recovered = review.recover_pending_reviews()
    assert [item["operation_id"] for item in recovered["recovered"]] == [
        "cr:offline-first"
    ]
    assert _pending() == []
    assert _species(first_cameras) == ["岩羊"] * 10
