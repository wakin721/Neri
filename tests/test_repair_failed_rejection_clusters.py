"""Synthetic job snapshots exercise the same guarded repair as an installed camera."""
from contextlib import closing
import hashlib
import io
import json
import shutil
import sqlite3

import numpy as np
import pytest

from scripts.repair_failed_rejection_clusters import repair, write_camera
from system.dinov3.observation_support import make_dinov3_observation_id
from system.dinov3.rejection_clustering import failed_rejections


def fixture(tmp_path):
    root = tmp_path / "survey"
    camera = root / "01"
    camera.mkdir(parents=True)
    photo = camera / "f.jpg"
    photo.write_bytes(b"fixture")
    model = {"encoder_sha256": "a" * 64, "checkpoint_sha256": "b" * 64,
             "inference_recipe": "tgef"}
    fingerprint = model["encoder_sha256"] + ":" + model["checkpoint_sha256"]
    crops = [{"box_index": i, "bbox": [i, 1, i + 10, 20]} for i in range(2)]
    ids = [make_dinov3_observation_id(photo, i, crop["bbox"]) for i, crop in enumerate(crops)]
    failed = failed_rejections(ids, model_fingerprint=fingerprint, scope_id="job")
    data = {"物种名称": "Unknown", "检测框": [
        {"物种": "Unknown", "accepted": False, "observation_id": oid,
         "边界框": crops[i]["bbox"], "track_id": f"track_{i}", "best_known_species": "家羊",
         "rejection_cluster": failed[oid]} for i, oid in enumerate(ids)
    ]}
    state = tmp_path / "job_state.sqlite3"
    with closing(sqlite3.connect(state)) as conn, conn:
        conn.execute("CREATE TABLE jobs(id,payload)")
        conn.execute("CREATE TABLE results(job_id,payload)")
        conn.execute("INSERT INTO jobs VALUES ('job',?)", (json.dumps({
            "state": "cancelled", "input_dir": str(root)}),))
        conn.execute("INSERT INTO results VALUES ('job',?)", (json.dumps({
            "path": str(photo), "detection_data": data}),))
    cache = tmp_path / "dinov3_features" / (hashlib.sha256(b"job").hexdigest() + ".sqlite3")
    cache.parent.mkdir()
    buf = io.BytesIO()
    np.save(buf, np.eye(2, 768, dtype=np.float32), allow_pickle=False)
    with closing(sqlite3.connect(cache)) as conn, conn:
        conn.execute("CREATE TABLE metadata(signature)")
        conn.execute("INSERT INTO metadata VALUES (?)", (json.dumps({"manifest": model}),))
        conn.execute("CREATE TABLE photos(path,stamp,crops,features,content_digest)")
        stat = photo.stat()
        conn.execute("INSERT INTO photos VALUES (?,?,?,?,?)", (
            str(photo), json.dumps([stat.st_size, stat.st_mtime_ns]), json.dumps(crops),
            buf.getvalue(), hashlib.sha256(photo.read_bytes()).hexdigest()))
    data["检测框"][1].update(物种="空", feedback_status="confirmed")
    db = camera / "detections.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE detections(image_filename,detection_json,updated_at)")
        conn.execute("CREATE TABLE validation(image_filename,is_validated)")
        conn.execute("INSERT INTO detections VALUES (?,?,0)", (photo.name, json.dumps(data)))
        conn.execute("INSERT INTO validation VALUES (?,0)", (photo.name,))
    backup = tmp_path / "backup"
    (backup / camera.name).mkdir(parents=True)
    shutil.copyfile(db, backup / camera.name / db.name)
    return state, cache, backup, db, data


def test_repair_preserves_manual_boxes_and_all_non_cluster_fields(tmp_path):
    state, _, backup, db, original = fixture(tmp_path)
    before = db.read_bytes()
    repair(state, "job", backup, False)
    assert db.read_bytes() == before
    repair(state, "job", backup, True)
    with closing(sqlite3.connect(db)) as conn:
        saved = json.loads(conn.execute("SELECT detection_json FROM detections").fetchone()[0])
        assert conn.execute("SELECT is_validated FROM validation").fetchone() == (0,)
    assert saved["检测框"][0].pop("rejection_cluster")["status"] == "noise"
    original["检测框"][0].pop("rejection_cluster")
    assert saved == original
    assert (backup / "01" / db.name).read_bytes() == before


def test_incomplete_feature_checkpoint_stops_before_camera_writes(tmp_path):
    state, cache, backup, db, _ = fixture(tmp_path)
    before = db.read_bytes()
    with closing(sqlite3.connect(cache)) as conn, conn:
        conn.execute("DELETE FROM photos")
    with pytest.raises(ValueError, match="every original vector"):
        repair(state, "job", backup, True)
    assert db.read_bytes() == before


def test_concurrent_validation_rolls_back_whole_camera(tmp_path):
    _, _, _, db, _ = fixture(tmp_path)
    with closing(sqlite3.connect(db)) as conn, conn:
        original = conn.execute("SELECT detection_json FROM detections").fetchone()[0]
        conn.execute("INSERT INTO detections VALUES ('g.jpg','old',0)")
        conn.execute("INSERT INTO validation VALUES ('g.jpg',1)")
    with pytest.raises(ValueError, match="Concurrent change"):
        write_camera(db, [(1, "f.jpg", original, "new"), (2, "g.jpg", "old", "new")])
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT detection_json FROM detections ORDER BY rowid").fetchall() == [
            (original,), ("old",)]
