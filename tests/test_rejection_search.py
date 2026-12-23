"""Tests for centered-cosine similar rejection search and atomic multi-cluster/noise review."""
from __future__ import annotations

import base64
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
import os
import threading
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pytest

from system.backend import cluster_review, dinov3_learning, rejection_search
from system.backend.dino_feedback_api import dino_feedback_router
from system.detection_db import get_db_path
from system.dinov3.observation_support import make_dinov3_observation_id
from system.dinov3.rejection_clustering import failed_rejections


def _encode_int8(vec: np.ndarray) -> str:
    scale = float(np.max(np.abs(vec)))
    codes = np.rint(vec / max(scale, 1e-12) * 127.0).astype(np.int8)
    return base64.b64encode(codes.tobytes()).decode("ascii")


def _write_camera_db(folder: Path, items: list[tuple[str, list[dict], dict[str, dict]]]) -> list[str]:
    folder.mkdir(parents=True, exist_ok=True)
    db_path = Path(get_db_path(str(folder)))
    obs_ids: list[str] = []
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS detections("
            "base_name TEXT PRIMARY KEY, image_filename TEXT, detection_json TEXT, updated_at TEXT)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS validation("
            "image_filename TEXT PRIMARY KEY, is_validated INTEGER, validated_at TEXT)"
        )
        for filename, boxes, fp_features in items:
            img_path = folder / filename
            img_path.write_bytes(b"fake-jpg")
            for idx, box in enumerate(boxes):
                oid = make_dinov3_observation_id(img_path, idx, box["边界框"])
                box["observation_id"] = oid
                obs_ids.append(oid)
            payload = {
                "物种名称": "Unknown",
                "物种数量": str(len(boxes)),
                "最低置信度": "0.400",
                "检测框": boxes,
                "fp_features": fp_features,
                "sequence_completed": True,
                "sequence_pending": False,
                "sequence_status": "complete",
            }
            conn.execute(
                "INSERT INTO detections(base_name, image_filename, detection_json, updated_at) VALUES(?,?,?,?)",
                (img_path.stem, img_path.name, json.dumps(payload, ensure_ascii=False), "2026-12-21T00:00:00Z"),
            )
            conn.execute(
                "INSERT INTO validation(image_filename, is_validated, validated_at) VALUES(?,?,?)",
                (img_path.name, 0, None),
            )
    conn.close()
    return obs_ids


def _make_box(
    bbox: list[float],
    cluster_num: int,
    *,
    is_noise: bool = False,
    pred: str = "鹅喉羚",
    model_fingerprint: str = "fp-test",
) -> dict:
    return {
        "物种": "Unknown",
        "置信度": 0.42,
        "accepted": False,
        "best_known_species": pred,
        "边界框": bbox,
        "sequence_pending": False,
        "rejection_cluster": {
            "cluster_id": f"run1:{'noise' if is_noise else cluster_num}",
            "candidate_number": 0 if is_noise else cluster_num,
            "is_noise": is_noise,
            "status": "noise" if is_noise else "clustered",
            "density_verified": not is_noise,
            "model_fingerprint": model_fingerprint,
            "run_id": "run1",
        },
    }


def _make_unclustered_box(bbox: list[float]) -> dict:
    return {
        "物种": "Unknown",
        "置信度": 0.42,
        "accepted": False,
        "边界框": bbox,
        "sequence_pending": False,
    }


def _camera_row(name: str):
    bbox = [10.0, 12.0, 62.0, 68.0]
    return name, [_make_box(bbox, 1)], {"0": {"bbox": bbox, "int8": _encode_int8(np.ones(32))}}


def _lookup(root: Path, seed: str):
    return rejection_search.search_similar_rejections(SimpleNamespace(
        input_path=str(root), positive_observation_ids=[seed], min_similarity=-1.0,
    ))


def test_full_search_hidden_camera_and_legacy_database_preview_review_undo(tmp_path, monkeypatch):
    from PIL import Image
    from system.backend import cluster_images

    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    root = tmp_path / "library"
    camera = root / ".camera"
    standard = camera / "detections.db"
    archive = camera / "archive.db"
    old, untouched = _write_camera_db(camera, [_camera_row("old.jpg"), _camera_row("unused.jpg")])
    standard.rename(archive)
    (recent,) = _write_camera_db(camera, [_camera_row("recent.jpg")])
    (seed,) = _write_camera_db(root / "ordinary", [_camera_row("seed.jpg")])
    _write_camera_db(root / "previous_收藏媒体", [_camera_row("exported.jpg")])
    Image.new("RGB", (90, 90), "green").save(camera / "old.jpg")
    original = archive.read_bytes()
    before = standard.read_bytes()
    found = _lookup(root, seed)
    assert {item["observation_id"] for item in found["items"]} == {seed, old, untouched, recent}
    assert _lookup(camera / "old.jpg", old)["indexed_count"] == 1
    assert cluster_images._render(old, False).startswith(b"\xff\xd8")
    assert archive.read_bytes() == original and standard.read_bytes() == before
    applied = cluster_review.apply_similar_review(SimpleNamespace(
        input_path=str(root), observation_ids=[old, recent], species_name="赤狐",
        feedback_operation_id="cr:legacy-two-rows",
    ))
    assert applied["count"] == 2
    assert archive.read_bytes() == original
    assert {item["observation_id"] for item in _lookup(root, seed)["items"]} == {seed, untouched}
    with closing(sqlite3.connect(standard)) as db:
        names = {row[0] for row in db.execute("SELECT image_filename FROM detections")}
        assert names == {"old.jpg", "recent.jpg"}
    assert cluster_review.revert_cluster_review("cr:legacy-two-rows")["restored_count"] == 2
    assert {item["observation_id"] for item in _lookup(root, seed)["items"]} == {seed, old, untouched, recent}
    assert archive.read_bytes() == original


def test_old_camera_without_validation_and_timestamp_is_read_only_until_review(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    root = tmp_path / "old"
    (seed,) = _write_camera_db(root, [_camera_row("old.jpg")])
    path = root / "detections.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TABLE validation")
        db.execute("ALTER TABLE detections DROP COLUMN updated_at")
    before = path.read_bytes()
    assert _lookup(root, seed)["indexed_count"] == 1
    assert path.read_bytes() == before
    assert cluster_review.apply_similar_review(SimpleNamespace(
        input_path=str(root), observation_ids=[seed], species_name="赤狐",
        feedback_operation_id="cr:old-schema",
    ))["count"] == 1
    assert cluster_review.revert_cluster_review("cr:old-schema")["restored_count"] == 1
    assert _lookup(root, seed)["indexed_count"] == 1


def test_corrupt_camera_warns_and_is_retried_without_hiding_good_cameras(tmp_path):
    root = tmp_path / "survey"
    (seed,) = _write_camera_db(root / "good", [_camera_row("photo.jpg")])
    bad = root / "damaged"
    bad.mkdir()
    path = bad / "detections.db"
    path.write_bytes(b"not a database")
    with closing(sqlite3.connect(root / "unrelated.db")) as db, db:
        db.execute("CREATE TABLE other(data)")
    for _ in range(2):
        result = _lookup(root, seed)
        assert result["indexed_count"] == 1 and result["skipped_database_count"] == 1
        assert not result["cache_hit"]
    with pytest.raises(ValueError, match="无法读取"):
        _lookup(bad, seed)
    path.unlink()
    _write_camera_db(bad, [_camera_row("new.jpg")])
    result = _lookup(root, seed)
    assert result["skipped_database_count"] == 0 and result["indexed_count"] == 2
    assert _lookup(root, seed)["cache_hit"]


def test_legacy_search_does_not_resurrect_overwritten_or_validated_rows(tmp_path):
    root = tmp_path / "camera"
    seed, stale, flagged = _write_camera_db(root, [
        _camera_row("seed.jpg"), _camera_row("stale.jpg"), _camera_row("flagged.jpg"),
    ])
    standard = root / "detections.db"
    standard.rename(root / "a-archive.db")
    _write_camera_db(root, [_camera_row("stale.jpg")])
    with closing(sqlite3.connect(standard)) as db, db:
        db.execute("UPDATE detections SET detection_json = '{}'")
        db.execute("INSERT INTO validation(image_filename, is_validated) VALUES ('flagged.jpg', 1)")
    result = _lookup(root, seed)
    assert [item["observation_id"] for item in result["items"]] == [seed]
    assert all(item["observation_id"] not in (stale, flagged) for item in result["items"])


def test_explicit_reopen_in_current_camera_supersedes_archived_validation(tmp_path):
    root = tmp_path / "camera"
    standard = root / "detections.db"
    archive = root / "archive.db"
    _write_camera_db(root, [_camera_row("reopened.jpg"), _camera_row("protected.jpg")])
    standard.rename(archive)
    seed, reopened, protected = _write_camera_db(root, [
        _camera_row("seed.jpg"), _camera_row("reopened.jpg"), _camera_row("protected.jpg"),
    ])
    with closing(sqlite3.connect(archive)) as db, db:
        db.executemany("INSERT OR REPLACE INTO validation(image_filename, is_validated) VALUES (?, 1)",
                       [("reopened.jpg",), ("protected.jpg",)])
    with closing(sqlite3.connect(standard)) as db, db:
        db.execute("INSERT OR REPLACE INTO validation(image_filename, is_validated) VALUES ('reopened.jpg', 0)")
        db.execute("DELETE FROM validation WHERE image_filename='protected.jpg'")
    result = _lookup(root, seed)
    assert {item["observation_id"] for item in result["items"]} == {seed, reopened}
    assert all(item["observation_id"] != protected for item in result["items"])


def test_invalid_archive_review_does_not_promote_row(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    root = tmp_path / "camera"
    standard = root / "detections.db"
    archive = root / "archive.db"
    (old,) = _write_camera_db(root, [_camera_row("old.jpg")])
    standard.rename(archive)
    _write_camera_db(root, [_camera_row("other.jpg")])
    original = archive.read_bytes()
    with pytest.raises(ValueError, match="簇|聚类"):
        cluster_review.apply_cluster_review(SimpleNamespace(
            input_path=str(root), observation_ids=[old], species_name="赤狐",
            cluster_id="wrong-cluster", feedback_operation_id="cr:wrong-archive",
        ))
    assert archive.read_bytes() == original
    with closing(sqlite3.connect(standard)) as db:
        assert db.execute("SELECT image_filename FROM detections").fetchall() == [("other.jpg",)]


def test_unrelated_writes_do_not_evict_search_cache_and_new_camera_is_detected(tmp_path):
    root = tmp_path / "survey"
    (seed,) = _write_camera_db(root / "camera", [_camera_row("seed.jpg")])
    extra = root / "other.db"
    with closing(sqlite3.connect(extra)) as db, db:
        db.execute("CREATE TABLE other(x)")
    assert not _lookup(root, seed)["cache_hit"]
    with closing(sqlite3.connect(extra)) as db, db:
        db.execute("INSERT INTO other VALUES(1)")
    assert _lookup(root, seed)["cache_hit"]
    with closing(sqlite3.connect(extra)) as db, db:
        db.execute("CREATE TABLE detections(id INTEGER, payload TEXT)")
    for expected_hit in (False, True):
        partial = _lookup(root, seed)
        assert partial["skipped_database_count"] == 1
        assert partial["cache_hit"] is expected_hit
    extra.unlink()
    _write_camera_db(root, [_camera_row("extra.jpg")])
    (root / "detections.db").rename(extra)
    assert _lookup(root, seed)["indexed_count"] == 2


@pytest.mark.skipif(
    os.path.normcase("Aa") != os.path.normcase("aa"),
    reason="Windows case-insensitive path behavior",
)
def test_windows_case_duplicate_keeps_canonical_row_and_disk_case(tmp_path, monkeypatch):
    from system.backend import camera_records

    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    root = tmp_path / "library"
    camera = root / "camera"
    (seed,) = _write_camera_db(root / "seed", [_camera_row("seed.jpg")])
    (old_photo,) = _write_camera_db(camera, [_camera_row("photo.jpg")])
    archive = camera / "archive.db"
    (camera / "detections.db").rename(archive)
    (camera / "photo.jpg").unlink()
    with closing(sqlite3.connect(archive)) as db, db:
        raw = json.loads(db.execute(
            "SELECT detection_json FROM detections WHERE image_filename='photo.jpg'"
        ).fetchone()[0])
        raw["物种名称"] = "旧归档"
        db.execute(
            "UPDATE detections SET detection_json=? WHERE image_filename='photo.jpg'",
            (json.dumps(raw, ensure_ascii=False),),
        )
        db.execute("UPDATE validation SET is_validated=1 WHERE image_filename='photo.jpg'")
    (canonical,) = _write_camera_db(camera, [_camera_row("Photo.JPG")])
    with closing(sqlite3.connect(camera / "detections.db")) as db, db:
        db.execute(
            "UPDATE detections SET image_filename='PHOTO.JPG' "
            "WHERE image_filename='Photo.JPG'"
        )
        db.execute(
            "UPDATE validation SET image_filename='PHOTO.JPG' "
            "WHERE image_filename='Photo.JPG'"
        )
        canonical_raw = db.execute(
            "SELECT detection_json FROM detections WHERE image_filename='PHOTO.JPG'"
        ).fetchone()[0]

    result = _lookup(root, seed)
    indexed = [item for item in result["items"] if item["observation_id"] != seed]
    assert result["indexed_count"] == 2
    assert len(indexed) == 1
    assert indexed[0]["observation_id"] == canonical
    assert indexed[0]["filename"] == "Photo.JPG"
    assert Path(indexed[0]["file_path"]).name == "Photo.JPG"
    assert canonical != old_photo
    assert camera_records.review_json(camera / "Photo.JPG") == canonical_raw


@pytest.mark.skipif(
    os.path.normcase("Aa") != os.path.normcase("aa"),
    reason="Windows case-insensitive path behavior",
)
def test_windows_single_file_and_thumbnail_find_case_variant_rows(tmp_path, monkeypatch):
    from PIL import Image
    from system.backend import camera_records, cluster_images

    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    camera = tmp_path / "camera"
    (old_id,) = _write_camera_db(camera, [_camera_row("lone.jpg")])
    (camera / "detections.db").rename(camera / "archive.db")
    (camera / "lone.jpg").unlink()
    image_path = camera / "Lone.JPG"
    Image.new("RGB", (90, 90), "green").save(image_path)

    result = _lookup(image_path, old_id)
    assert result["indexed_count"] == 1
    assert result["items"][0]["filename"] == "Lone.JPG"
    assert camera_records.review_json(image_path)
    assert cluster_images._render(old_id, False).startswith(b"\xff\xd8")


@pytest.mark.skipif(
    os.path.normcase("Aa") == os.path.normcase("aa"),
    reason="case-sensitive filesystem required",
)
def test_case_variant_files_remain_distinct_on_case_sensitive_paths(tmp_path):
    root = tmp_path / "camera"
    first, second = _write_camera_db(root, [
        _camera_row("Photo.JPG"),
        _camera_row("photo.jpg"),
    ])
    result = _lookup(root, first)
    assert result["indexed_count"] == 2
    assert {item["observation_id"] for item in result["items"]} == {first, second}
    single = _lookup(root / "photo.jpg", second)
    assert single["indexed_count"] == 1
    assert single["items"][0]["observation_id"] == second


def test_unreadable_subdirectory_is_skipped_reported_and_refreshed(tmp_path, monkeypatch):
    from system.backend import camera_records
    from system.backend.models import SimilarRejectionSearchResponse

    assert SimilarRejectionSearchResponse().skipped_directory_count == 0
    root = tmp_path / "survey"
    (seed,) = _write_camera_db(root / "good", [_camera_row("seed.jpg")])
    blocked = root / "blocked"
    blocked.mkdir()
    _write_camera_db(blocked, [_camera_row("blocked.jpg")])
    real_walk = os.walk

    def flaky_walk(top, onerror=None, followlinks=False):
        for dirname, subdirs, filenames in real_walk(
            top, onerror=onerror, followlinks=followlinks,
        ):
            if Path(dirname) == root.resolve() and "blocked" in subdirs:
                subdirs.remove("blocked")
                if onerror is not None:
                    onerror(OSError(13, "Access denied", str(blocked)))
            yield dirname, subdirs, filenames

    monkeypatch.setattr(camera_records.os, "walk", flaky_walk)
    for _ in range(2):
        partial = _lookup(root, seed)
        assert partial["indexed_count"] == 1
        assert partial["skipped_directory_count"] == 1
        assert not partial["cache_hit"]

    monkeypatch.setattr(camera_records.os, "walk", real_walk)
    refreshed = _lookup(root, seed)
    assert refreshed["indexed_count"] == 2
    assert refreshed["skipped_directory_count"] == 0
    assert not refreshed["cache_hit"]
    assert _lookup(root, seed)["cache_hit"]


def test_unreadable_root_fails_instead_of_returning_partial(tmp_path, monkeypatch):
    from system.backend import camera_records

    root = tmp_path / "survey"
    root.mkdir()

    def failed_walk(top, onerror=None, followlinks=False):
        if onerror is not None:
            onerror(OSError(13, "Access denied", str(top)))
        return iter(())

    monkeypatch.setattr(camera_records.os, "walk", failed_walk)
    with pytest.raises(OSError, match="无法扫描相似检索目录"):
        camera_records.discover_databases(root)
    with pytest.raises(OSError, match="无法扫描相似检索目录"):
        _lookup(root, "unused-seed")


def test_single_file_search_filters_validation_prefetch(tmp_path, monkeypatch):
    from system.backend import camera_records

    camera = tmp_path / "camera"
    target_id, _other_id = _write_camera_db(camera, [
        _camera_row("target.jpg"),
        _camera_row("other.jpg"),
    ])
    (camera / "detections.db").rename(camera / "archive.db")
    _write_camera_db(camera, [_camera_row("current.jpg")])
    original = camera_records._validation_rows
    called_names = []

    def observe(conn, names=None):
        called_names.append(None if names is None else set(names))
        return original(conn, names)

    monkeypatch.setattr(camera_records, "_validation_rows", observe)
    result = _lookup(camera / "target.jpg", target_id)
    assert result["indexed_count"] == 1
    assert result["items"][0]["observation_id"] == target_id
    assert None not in called_names
    assert called_names and all(names == {"target.jpg"} for names in called_names)


def test_prepare_review_rows_checks_json_without_relocating_boxes(tmp_path, monkeypatch):
    from system.backend import camera_records
    from system.dinov3 import observation_support

    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    camera = tmp_path / "camera"
    target_id, _other_id = _write_camera_db(camera, [
        _camera_row("legacy.jpg"),
        _camera_row("other.jpg"),
    ])
    (camera / "detections.db").rename(camera / "archive.db")
    _write_camera_db(camera, [_camera_row("current.jpg")])
    path = camera / "legacy.jpg"
    decoded = (path, 0, [10.0, 12.0, 62.0, 68.0])
    monkeypatch.setattr(
        observation_support,
        "_locate_raw_box",
        lambda *args, **kwargs: pytest.fail("unexpected box relocation"),
    )

    copies = camera_records.prepare_review_rows({path: [(target_id, decoded)]})
    assert path in copies
    with closing(sqlite3.connect(camera / "archive.db")) as db, db:
        db.execute(
            "UPDATE detections SET detection_json='{}' WHERE image_filename='legacy.jpg'"
        )
    with pytest.raises(ValueError, match="检测记录无效"):
        camera_records.prepare_review_rows({path: [(target_id, decoded)]})


@pytest.mark.skipif(
    os.path.normcase("Aa") != os.path.normcase("aa"),
    reason="Windows case-insensitive path behavior",
)
def test_mixed_exact_and_case_variant_batch_lookup(tmp_path):
    from system.backend import camera_records

    db = tmp_path / "mixed.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            "CREATE TABLE detections("
            "base_name TEXT, image_filename TEXT, detection_json TEXT)"
        )
        conn.execute(
            "CREATE TABLE validation(image_filename TEXT, is_validated INTEGER)"
        )
        conn.executemany(
            "INSERT INTO detections VALUES(?,?,?)",
            [
                ("exact", "exact.jpg", "{}"),
                ("photo", "photo.jpg", "{}"),
            ],
        )
        conn.executemany(
            "INSERT INTO validation VALUES(?,?)",
            [
                ("exact.jpg", 1),
                ("PHOTO.JPG", 0),
            ],
        )
    with closing(camera_records._reader(db)) as conn:
        rows = list(camera_records._read_rows(conn, {"exact.jpg", "Photo.JPG"}))
        assert {name: flag for name, _raw, flag in rows} == {
            "exact.jpg": 1,
            "photo.jpg": 0,
        }
        validation = camera_records._validation_rows(
            conn, {"exact.jpg", "Photo.JPG"},
        )
        assert {name: flag for name, flag in validation} == {
            "exact.jpg": 1,
            "PHOTO.JPG": 0,
        }


@pytest.mark.skipif(
    os.path.normcase("Aa") != os.path.normcase("aa"),
    reason="Windows case-insensitive path behavior",
)
def test_full_search_matches_case_variant_validation_in_single_database(tmp_path):
    camera = tmp_path / "camera"
    target_id, other_id = _write_camera_db(camera, [
        _camera_row("target.jpg"),
        _camera_row("other.jpg"),
    ])
    with closing(sqlite3.connect(camera / "detections.db")) as db, db:
        db.execute(
            "UPDATE detections SET image_filename='TARGET.JPG' "
            "WHERE image_filename='target.jpg'"
        )
        db.execute(
            "UPDATE validation SET is_validated=1 WHERE image_filename='target.jpg'"
        )
    result = _lookup(camera, other_id)
    assert result["indexed_count"] == 1
    assert {item["observation_id"] for item in result["items"]} == {other_id}

    with closing(sqlite3.connect(camera / "detections.db")) as db, db:
        db.execute(
            "UPDATE validation SET is_validated=0 WHERE image_filename='target.jpg'"
        )
    rejection_search.clear_search_cache()
    result = _lookup(camera, other_id)
    assert result["indexed_count"] == 2
    assert {item["observation_id"] for item in result["items"]} == {target_id, other_id}


@pytest.mark.skipif(
    os.path.normcase("Aa") != os.path.normcase("aa"),
    reason="Windows case-insensitive path behavior",
)
def test_prepare_review_rows_handles_mixed_exact_and_case_variant_targets(
    tmp_path, monkeypatch,
):
    from system.backend import camera_records
    from system.dinov3 import observation_support

    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    camera = tmp_path / "camera"
    _write_camera_db(camera, [
        _camera_row(name)
        for name in ("photo.jpg", "legacy.jpg", "Mixed.JPG", "A.jpg", "current.jpg")
    ])
    archive = camera / "archive.db"
    (camera / "detections.db").rename(archive)
    for old, new in (("photo.jpg", "Photo.JPG"), ("legacy.jpg", "Legacy.JPG")):
        (camera / old).unlink()
        (camera / new).write_bytes(b"fake-jpg")
    with closing(sqlite3.connect(archive)) as db, db:
        raw = json.loads(db.execute(
            "SELECT detection_json FROM detections WHERE image_filename='legacy.jpg'"
        ).fetchone()[0])
        raw["物种名称"] = "archive-legacy"
        db.execute(
            "UPDATE detections SET detection_json=? WHERE image_filename='legacy.jpg'",
            (json.dumps(raw, ensure_ascii=False),),
        )
        db.execute("UPDATE validation SET is_validated=1 WHERE image_filename='photo.jpg'")
    _write_camera_db(camera, [
        _camera_row("A.jpg"),
        _camera_row("photo.jpg"),
        _camera_row("current.jpg"),
    ])
    archive_before = archive.read_bytes()
    monkeypatch.setattr(
        observation_support,
        "_locate_raw_box",
        lambda *args, **kwargs: pytest.fail("unexpected box relocation"),
    )
    targets = {
        camera / name: [(f"id-{name}", (camera / name, 0, [10.0, 12.0, 62.0, 68.0]))]
        for name in ("A.jpg", "Photo.JPG", "Legacy.JPG", "Mixed.JPG")
    }

    copies = camera_records.prepare_review_rows(targets)
    assert {path.name for path in copies} == {"Legacy.JPG", "Mixed.JPG"}
    assert json.loads(copies[camera / "Legacy.JPG"])["物种名称"] == "archive-legacy"
    assert archive.read_bytes() == archive_before
    with closing(sqlite3.connect(camera / "detections.db")) as db:
        names = {row[0] for row in db.execute("SELECT image_filename FROM detections")}
    assert names == {"A.jpg", "photo.jpg", "current.jpg"}


def test_validate_similar_selection_shares_resolved_path_cache(tmp_path, monkeypatch):
    from system.backend import rejection_search

    path = tmp_path / "clip.avi"
    path.write_bytes(b"x")
    boxes = []
    ids = []
    for index in range(50):
        bbox = [10.0, 12.0, 62.0, 68.0]
        box = _make_box(bbox, 1)
        observation_id = make_dinov3_observation_id(path, index, bbox)
        box["observation_id"] = observation_id
        boxes.append(box)
        ids.append(observation_id)
    resolve = Path.resolve
    resolutions = []

    def count_resolves(self, *args, **kwargs):
        if self == path:
            resolutions.append(self)
        return resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", count_resolves)
    rejection_search.validate_similar_selection(
        SimpleNamespace(observation_ids=ids, classification_model_path=None),
        boxes,
    )
    assert resolutions == [path]


def _write_model_manifest(
    folder: Path,
    filename: str,
    *,
    encoder_sha256: str,
    checkpoint_sha256: str,
    encoder_backend: str = "pytorch",
    encoder_litert_sha256: str | None = None,
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        "backend": "dinov3",
        "encoder_backend": encoder_backend,
        "encoder_sha256": encoder_sha256,
        "checkpoint_sha256": checkpoint_sha256,
    }
    if encoder_litert_sha256:
        payload["encoder_litert_sha256"] = encoder_litert_sha256
    path = folder / filename
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture()
def multi_cam_fixture(tmp_path: Path, monkeypatch):
    rejection_search.clear_search_cache()
    monkeypatch.setattr(dinov3_learning, "_state_root", lambda: tmp_path / "state")
    root = tmp_path / "survey"
    rng = np.random.default_rng(20261221)
    dim = 32
    common = np.zeros(dim, dtype=np.float32)
    common[0] = 0.8
    dir_a = np.zeros(dim, dtype=np.float32)
    dir_a[1] = 1.0
    dir_b = np.zeros(dim, dtype=np.float32)
    dir_b[2] = 1.0

    def vec(direction: np.ndarray, noise: float = 0.05) -> np.ndarray:
        return common + direction + noise * rng.standard_normal(dim).astype(np.float32)

    va_seed = vec(dir_a, 0.01)
    va_c2 = vec(dir_a, 0.02)
    va_noise = vec(dir_a, 0.03)
    vb_1 = vec(dir_b, 0.02)
    vb_2 = vec(dir_b, 0.03)
    bb = [10.0, 20.0, 110.0, 120.0]

    cam1_ids = _write_camera_db(
        root / "cam01",
        [
            ("IMG_0001.JPG", [_make_box(bb, 1, pred="鹅喉羚")], {"0": {"bbox": bb, "int8": _encode_int8(va_seed)}}),
            ("IMG_0002.JPG", [_make_box(bb, 2, pred="鹅喉羚")], {"0": {"bbox": bb, "int8": _encode_int8(va_c2)}}),
            ("IMG_0003.JPG", [_make_box(bb, 3, pred="灰尾兔")], {"0": {"bbox": bb, "int8": _encode_int8(vb_1)}}),
        ],
    )
    cam2_ids = _write_camera_db(
        root / "cam02",
        [
            ("IMG_0004.JPG", [_make_box(bb, 0, is_noise=True, pred="鹅喉羚")], {"0": {"bbox": bb, "int8": _encode_int8(va_noise)}}),
            ("IMG_0005.JPG", [_make_box(bb, 3, pred="灰尾兔")], {"0": {"bbox": bb, "int8": _encode_int8(vb_2)}}),
            # Missing fp_features box
            ("IMG_0006.JPG", [_make_box(bb, 4, pred="岩羊")], {}),
        ],
    )
    return root, cam1_ids, cam2_ids, bb


def test_centered_cosine_search_across_clusters_and_noise(multi_cam_fixture):
    root, cam1_ids, cam2_ids, _ = multi_cam_fixture
    seed, c2_hit, b1 = cam1_ids
    noise_hit, b2, missing_id = cam2_ids

    res = rejection_search.search_similar_rejections(
        SimpleNamespace(
            input_path=str(root),
            positive_observation_ids=[seed],
            negative_observation_ids=[],
            limit=20,
            min_similarity=-1.0,
            include_noise=True,
        )
    )
    assert res["indexed_count"] == 5
    assert res["missing_feature_count"] == 1
    ranked = [item["observation_id"] for item in res["items"]]
    assert ranked[0] == seed
    assert set(ranked[1:3]) == {c2_hit, noise_hit}
    assert set(ranked[3:5]) == {b1, b2}
    assert missing_id not in ranked

    # Rocchio negative suppresses the wrong-species pair further
    res_neg = rejection_search.search_similar_rejections(
        SimpleNamespace(
            input_path=str(root),
            positive_observation_ids=[seed],
            negative_observation_ids=[b1],
            limit=20,
            min_similarity=-1.0,
            include_noise=True,
        )
    )
    neg_ranked = [item["observation_id"] for item in res_neg["items"]]
    assert b1 not in neg_ranked
    assert set(neg_ranked[1:3]) == {c2_hit, noise_hit}

    # Missing seed feature raises clear user-facing ValueError
    with pytest.raises(ValueError, match="缺少已保存的视觉特征"):
        rejection_search.search_similar_rejections(
            SimpleNamespace(
                input_path=str(root),
                positive_observation_ids=[missing_id],
                negative_observation_ids=[],
            )
        )


@pytest.mark.parametrize("missing_is_negative", [False, True])
def test_rerank_does_not_silently_ignore_an_unavailable_example(multi_cam_fixture, missing_is_negative):
    root, (seed, *_), (_, _, missing_id), _ = multi_cam_fixture
    with pytest.raises(ValueError, match="正例或负例已失效"):
        rejection_search.search_similar_rejections(SimpleNamespace(
            input_path=str(root),
            positive_observation_ids=[seed] if missing_is_negative else [seed, missing_id],
            negative_observation_ids=[missing_id] if missing_is_negative else [],
        ))


def test_apply_similar_review_and_undo_across_cameras(multi_cam_fixture):
    root, cam1_ids, cam2_ids, bb = multi_cam_fixture
    seed, c2_hit, _ = cam1_ids
    noise_hit, _, _ = cam2_ids

    req = SimpleNamespace(
        input_path=str(root),
        classification_model_path=None,
        observation_ids=[seed, c2_hit, noise_hit],
        previous_boxes={seed: bb, c2_hit: bb, noise_hit: bb},
        species_name="鹅喉羚",
        feedback_operation_id="cr:sr-op-1",
    )
    applied = cluster_review.apply_similar_review(req)
    assert applied["count"] == 3
    assert len(applied["paths"]) == 3

    reverted = cluster_review.revert_cluster_review("cr:sr-op-1")
    assert reverted["restored_count"] == 3
    # Verify all 3 boxes returned to Unknown unverified state
    for db_name, fn in [("cam01", "IMG_0001.JPG"), ("cam01", "IMG_0002.JPG"), ("cam02", "IMG_0004.JPG")]:
        with sqlite3.connect(root / db_name / "detections.db") as conn:
            raw = conn.execute("SELECT detection_json FROM detections WHERE image_filename=?", (fn,)).fetchone()[0]
        box = json.loads(raw)["检测框"][0]
        assert box["物种"] == "Unknown"
        assert box.get("feedback_status") in (None, "", "unverified")


def test_similar_search_and_review_http_routes(multi_cam_fixture):
    root, cam1_ids, cam2_ids, bb = multi_cam_fixture
    seed, c2_hit, _ = cam1_ids
    noise_hit, _, _ = cam2_ids
    app = FastAPI()
    app.include_router(dino_feedback_router())
    client = TestClient(app)

    r1 = client.post(
        "/api/dino/feedback/similar-search",
        json={"input_path": str(root), "positive_observation_ids": [seed], "min_similarity": -1.0},
    )
    assert r1.status_code == 200, r1.text
    body = r1.json()
    assert body["indexed_count"] == 5
    assert body["items"][0]["observation_id"] == seed
    assert body["build_ms"] >= 0

    r_cached = client.post(
        "/api/dino/feedback/similar-search",
        json={"input_path": str(root), "positive_observation_ids": [seed], "min_similarity": -1.0},
    )
    assert r_cached.status_code == 200, r_cached.text
    assert r_cached.json()["cache_hit"] is True
    assert r_cached.json()["build_ms"] == 0

    model = _write_model_manifest(
        root.parent / "models",
        "a.neri.json",
        encoder_sha256="a" * 64,
        checkpoint_sha256="1" * 64,
    )
    r_model = client.post(
        "/api/dino/feedback/similar-search",
        json={
            "input_path": str(root),
            "classification_model_path": str(model),
            "positive_observation_ids": [seed],
            "min_similarity": -1.0,
        },
    )
    assert r_model.status_code == 200, r_model.text
    assert r_model.json()["feature_space_version"] == 0

    r2 = client.post(
        "/api/dino/feedback/similar-review",
        json={
            "input_path": str(root),
            "observation_ids": [seed, c2_hit, noise_hit],
            "previous_boxes": {seed: bb, c2_hit: bb, noise_hit: bb},
            "species_name": "鹅喉羚",
            "feedback_operation_id": "cr:sr-http-1",
        },
    )
    assert r2.status_code == 200, r2.text
    assert r2.json()["count"] == 3


def test_spilled_index_scores_match_memory_and_timings_cover_index(multi_cam_fixture, monkeypatch):
    root, ids, _, _ = multi_cam_fixture
    request = SimpleNamespace(input_path=str(root), positive_observation_ids=ids[:1],
                              negative_observation_ids=ids[2:], min_similarity=-1)
    memory = rejection_search.search_similar_rejections(request)
    rejection_search.clear_search_cache()
    monkeypatch.setattr(rejection_search, "_VECTOR_BUFFER_BYTES", 1)
    monkeypatch.setattr(rejection_search, "_BLOCK_ROWS", 2)
    spilled = rejection_search.search_similar_rejections(request)
    assert not spilled["cache_hit"]
    assert spilled["mapped_bytes"] == 5 * 32 * 4
    assert spilled["query_ms"] >= spilled["index_ms"] >= spilled["scan_ms"] >= 0
    assert spilled["build_ms"] >= 0
    assert abs(spilled["query_ms"] - sum(spilled[key] for key in ("index_ms", "score_ms", "rank_ms"))) < .003
    assert spilled["query_ms"] + .003 >= sum(
        spilled[key] for key in ("scan_ms", "build_ms", "score_ms", "rank_ms")
    )
    for field in ("observation_id", "role"):
        assert [r[field] for r in spilled["items"]] == [r[field] for r in memory["items"]]
    for field in ("similarity", "raw_similarity"):
        np.testing.assert_allclose([r[field] for r in spilled["items"]],
                                   [r[field] for r in memory["items"]], atol=1e-6)
    cached = rejection_search.search_similar_rejections(request)
    assert cached["cache_hit"]
    assert cached["build_ms"] == 0
    assert cached["query_ms"] + .003 >= sum(
        cached[key] for key in ("scan_ms", "build_ms", "score_ms", "rank_ms")
    )
    rejection_search.clear_search_cache()


def test_similar_search_isolates_encoders_but_shares_same_encoder_across_heads(
    tmp_path: Path,
):
    rejection_search.clear_search_cache()
    root = tmp_path / "survey"
    encoder_a = "a" * 64
    encoder_b = "b" * 64
    head_one = "1" * 64
    head_two = "2" * 64
    head_b = "3" * 64
    litert_a = "4" * 64
    bb = [10.0, 20.0, 110.0, 120.0]

    boxes = [
        _make_box(bb, 1, model_fingerprint=f"{encoder_a}:{head_one}"),
        _make_box(bb, 2, model_fingerprint=f"{encoder_a}:{head_two}"),
        _make_box(bb, 3, model_fingerprint=f"{encoder_b}:{head_b}"),
        _make_box(
            bb,
            4,
            model_fingerprint=f"litert:{litert_a}:{encoder_a}:{head_one}",
        ),
    ]
    vector = np.array([1.0, *([0.0] * 31)], dtype=np.float32)
    features = {"0": {"bbox": bb, "int8": _encode_int8(vector)}}
    ids = _write_camera_db(
        root / "cam01",
        [
            ("same-a-1.jpg", [boxes[0]], features),
            ("same-a-2.jpg", [boxes[1]], features),
            ("other-b.jpg", [boxes[2]], features),
            ("lite-a.jpg", [boxes[3]], features),
        ],
    )
    model_a = _write_model_manifest(
        tmp_path / "models",
        "head-two.neri.json",
        encoder_sha256=encoder_a,
        checkpoint_sha256=head_two,
    )

    result = rejection_search.search_similar_rejections(SimpleNamespace(
        input_path=str(root),
        classification_model_path=str(model_a),
        positive_observation_ids=[ids[0]],
        negative_observation_ids=[],
        limit=20,
        min_similarity=-1.0,
        include_noise=True,
    ))
    assert result["feature_space_version"] == 1
    assert result["indexed_count"] == 2
    assert result["incompatible_feature_count"] == 2
    assert {item["observation_id"] for item in result["items"]} == {
        ids[0],
        ids[1],
    }

    with pytest.raises(ValueError, match="编码器特征空间"):
        rejection_search.search_similar_rejections(SimpleNamespace(
            input_path=str(root),
            classification_model_path=str(model_a),
            positive_observation_ids=[ids[2]],
            negative_observation_ids=[],
            min_similarity=-1.0,
        ))
    with pytest.raises(ValueError, match="不同的模型/编码器特征空间"):
        rejection_search.search_similar_rejections(SimpleNamespace(
            input_path=str(root),
            positive_observation_ids=[ids[0]],
            negative_observation_ids=[ids[2]],
        ))

    review_request = SimpleNamespace(
        classification_model_path=str(model_a),
        observation_ids=[ids[0], ids[1]],
    )
    rejection_search.validate_similar_selection(review_request, [boxes[0], boxes[1]])
    with pytest.raises(ValueError, match="编码器特征空间"):
        rejection_search.validate_similar_selection(
            SimpleNamespace(
                classification_model_path=str(model_a),
                observation_ids=[ids[0], ids[2]],
            ),
            [boxes[0], boxes[2]],
        )
    with pytest.raises(ValueError, match="混合了不同"):
        rejection_search.validate_similar_selection(
            SimpleNamespace(classification_model_path=None),
            [boxes[0], boxes[2]],
        )


def test_legacy_opaque_groups_remain_searchable_without_mixing(
    tmp_path: Path, monkeypatch,
):
    rejection_search.clear_search_cache()
    monkeypatch.setattr(dinov3_learning, "_state_root", lambda: tmp_path / "state")
    bb = [10.0, 20.0, 110.0, 120.0]
    vector = np.array([1.0, *([0.0] * 31)], dtype=np.float32)
    features = {"0": {"bbox": bb, "int8": _encode_int8(vector)}}
    encoder_a = "a" * 64
    model_a = _write_model_manifest(
        tmp_path / "models",
        "a.neri.json",
        encoder_sha256=encoder_a,
        checkpoint_sha256="1" * 64,
    )

    legacy_root = tmp_path / "legacy"
    legacy_ids = _write_camera_db(
        legacy_root / "cam01",
        [
            ("legacy-1.jpg", [_make_box(bb, 1)], features),
            ("legacy-2.jpg", [_make_box(bb, 2)], features),
        ],
    )
    legacy = rejection_search.search_similar_rejections(SimpleNamespace(
        input_path=str(legacy_root),
        classification_model_path=str(model_a),
        positive_observation_ids=[legacy_ids[0]],
        min_similarity=-1.0,
    ))
    assert legacy["feature_space_version"] == 0
    assert legacy["feature_space"].startswith("legacy-fingerprint-v0:")
    assert legacy["indexed_count"] == 2

    mixed_root = tmp_path / "mixed"
    mixed_ids = _write_camera_db(
        mixed_root / "cam01",
        [
            ("legacy.jpg", [_make_box(bb, 1)], features),
            (
                "versioned.jpg",
                [_make_box(
                    bb,
                    2,
                    model_fingerprint=f"{encoder_a}:{'2' * 64}",
                )],
                features,
            ),
        ],
    )
    legacy_only = rejection_search.search_similar_rejections(SimpleNamespace(
        input_path=str(mixed_root),
        positive_observation_ids=[mixed_ids[0]],
        min_similarity=-1.0,
    ))
    assert [item["observation_id"] for item in legacy_only["items"]] == [mixed_ids[0]]
    with pytest.raises(ValueError, match="旧标注缺少"):
        rejection_search.search_similar_rejections(SimpleNamespace(
            input_path=str(mixed_root),
            classification_model_path=str(model_a),
            positive_observation_ids=[mixed_ids[0]],
            min_similarity=-1.0,
        ))


def test_explicit_noise_and_failed_clusters_are_distinguished(tmp_path: Path):
    rejection_search.clear_search_cache()
    root = tmp_path / "noise"
    bb = [10.0, 20.0, 110.0, 120.0]
    encoder = "a" * 64
    fingerprint = f"{encoder}:{'1' * 64}"
    vector = np.array([1.0, *([0.0] * 31)], dtype=np.float32)
    features = {"0": {"bbox": bb, "int8": _encode_int8(vector)}}

    seed = _make_box(bb, 1, model_fingerprint=fingerprint)
    noise = _make_box(bb, 0, is_noise=True, model_fingerprint=fingerprint)
    failed = _make_box(bb, 0, is_noise=False, model_fingerprint=fingerprint)
    failed_ids = failed_rejections(
        ["failed-observation"],
        model_fingerprint=fingerprint,
    )
    failed["rejection_cluster"] = failed_ids["failed-observation"]
    old_false = _make_box(bb, 0, is_noise=False, model_fingerprint=fingerprint)
    old_false["rejection_cluster"].update(
        cluster_id="legacy:zero",
        status="",
        density_verified=False,
    )

    ids = _write_camera_db(
        root / "cam01",
        [
            ("seed.jpg", [seed], features),
            ("noise.jpg", [noise], features),
            ("failed.jpg", [failed], features),
            ("old-false.jpg", [old_false], features),
        ],
    )

    def request(include_noise):
        return SimpleNamespace(
            input_path=str(root),
            positive_observation_ids=[ids[0]],
            negative_observation_ids=[],
            limit=20,
            min_similarity=-1.0,
            include_noise=include_noise,
        )

    all_items = {
        item["observation_id"]: item
        for item in rejection_search.search_similar_rejections(request(True))["items"]
    }
    assert all_items[ids[1]]["is_noise"] is True
    assert all_items[ids[2]]["is_noise"] is False
    assert all_items[ids[2]]["cluster_number"] == 0
    assert all_items[ids[2]]["cluster_id"].endswith(":failed")
    assert all_items[ids[3]]["is_noise"] is False
    assert all_items[ids[3]]["cluster_number"] == 0

    filtered = rejection_search.search_similar_rejections(request(False))
    filtered_ids = {item["observation_id"] for item in filtered["items"]}
    assert ids[1] not in filtered_ids
    assert filtered_ids == {ids[0], ids[2], ids[3]}
    rejection_search.clear_search_cache()


def test_unidentified_boxes_are_source_scoped_and_rejected_with_model(tmp_path: Path):
    rejection_search.clear_search_cache()
    root = tmp_path / "unidentified"
    bb_a = [10.0, 20.0, 110.0, 120.0]
    bb_b = [30.0, 40.0, 130.0, 140.0]
    vector_a = np.array([1.0, *([0.0] * 31)], dtype=np.float32)
    vector_b = np.array([0.0, 1.0, *([0.0] * 30)], dtype=np.float32)
    features = {
        "0": {"bbox": bb_a, "int8": _encode_int8(vector_a)},
        "1": {"bbox": bb_b, "int8": _encode_int8(vector_b)},
    }
    clip_boxes = [
        _make_unclustered_box(bb_a),
        _make_unclustered_box(bb_b),
    ]
    other_box = _make_unclustered_box(bb_a)
    ids = _write_camera_db(
        root / "cam01",
        [
            ("clip-a.avi", clip_boxes, features),
            ("clip-b.avi", [other_box], {"0": features["0"]}),
        ],
    )

    result = rejection_search.search_similar_rejections(SimpleNamespace(
        input_path=str(root),
        positive_observation_ids=[ids[0]],
        negative_observation_ids=[],
        limit=20,
        min_similarity=-1.0,
        include_noise=False,
    ))
    assert result["feature_space_version"] == 0
    assert result["feature_space"].startswith("unidentified-source-v0:")
    assert result["indexed_count"] == 2
    assert result["incompatible_feature_count"] == 1
    assert {item["observation_id"] for item in result["items"]} == {
        ids[0],
        ids[1],
    }
    assert all(item["is_noise"] is False for item in result["items"])
    assert all(item["cluster_number"] == 0 for item in result["items"])

    model = _write_model_manifest(
        tmp_path / "models",
        "unidentified.neri.json",
        encoder_sha256="a" * 64,
        checkpoint_sha256="2" * 64,
    )
    with pytest.raises(ValueError, match="缺少可校验的模型身份"):
        rejection_search.search_similar_rejections(SimpleNamespace(
            input_path=str(root),
            classification_model_path=str(model),
            positive_observation_ids=[ids[0]],
            negative_observation_ids=[],
            min_similarity=-1.0,
        ))

    rejection_search.validate_similar_selection(
        SimpleNamespace(
            classification_model_path=None,
            observation_ids=[ids[0], ids[1]],
        ),
        [clip_boxes[0], clip_boxes[1]],
    )
    with pytest.raises(ValueError, match="缺少可校验的模型身份"):
        rejection_search.validate_similar_selection(
            SimpleNamespace(
                classification_model_path=str(model),
                observation_ids=[ids[0]],
            ),
            [clip_boxes[0]],
        )
    without_ids = [
        {key: value for key, value in box.items() if key != "observation_id"}
        for box in clip_boxes
    ]
    with pytest.raises(ValueError, match="无法确认来自同一来源"):
        rejection_search.validate_similar_selection(
            SimpleNamespace(classification_model_path=None),
            without_ids,
        )
    with pytest.raises(ValueError, match="不同的模型/编码器特征空间"):
        rejection_search.validate_similar_selection(
            SimpleNamespace(
                classification_model_path=None,
                observation_ids=[ids[0], ids[2]],
            ),
            [clip_boxes[0], other_box],
        )
    rejection_search.clear_search_cache()


def test_same_root_replacement_and_byte_budget(multi_cam_fixture, monkeypatch):
    root, ids, _, _ = multi_cam_fixture
    first = rejection_search._get_index(root)
    assert len(first.obs_ids) == 5
    db = Path(get_db_path(str(root / "cam01")))
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE validation SET is_validated=1 WHERE image_filename='IMG_0001.JPG'")
    conn.close()
    updated = rejection_search._get_index(root)
    assert ids[0] not in updated.obs_to_idx and len(updated.obs_ids) == 4
    assert len(rejection_search._INDEX_CACHE) == 1
    rejection_search.clear_search_cache()
    monkeypatch.setattr(rejection_search, "_MAX_CACHE_BYTES", 1)
    assert len(rejection_search._get_index(root).obs_ids) == 4
    assert not rejection_search._INDEX_CACHE


def test_overlapping_builds_share_work_and_failed_build_can_retry(multi_cam_fixture, monkeypatch):
    root, *_ = multi_cam_fixture
    original = rejection_search._build_index
    started = threading.Event()
    release = threading.Event()
    calls = []

    def delayed(*args):
        calls.append(1)
        started.set()
        assert release.wait(timeout=10)
        return original(*args)

    monkeypatch.setattr(rejection_search, "_build_index", delayed)
    with ThreadPoolExecutor(max_workers=6) as workers:
        futures = [workers.submit(rejection_search._get_index, root) for _ in range(6)]
        assert started.wait(timeout=10)
        release.set()
        results = [future.result(timeout=10) for future in futures]
    assert len(calls) == 1
    assert all(index is results[0] for index in results)
    rejection_search.clear_search_cache()

    def failed(*args):
        raise OSError("unavailable")

    monkeypatch.setattr(rejection_search, "_build_index", failed)
    with pytest.raises(OSError, match="unavailable"):
        rejection_search._get_index(root)
    assert not rejection_search._BUILDING
    monkeypatch.setattr(rejection_search, "_build_index", original)
    assert rejection_search._get_index(root).obs_ids == results[0].obs_ids
