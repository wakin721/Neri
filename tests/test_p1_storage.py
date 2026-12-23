from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import zipfile

import pytest

from system import detection_db
from system.backend import dinov3_learning as learning
from system.backend import preview_fast
from system.backend import validation_service


def _seed_preview_db(db_path: Path, count: int) -> None:
    with closing(sqlite3.connect(db_path)) as conn:
        conn.executescript(
            """
            CREATE TABLE detections (
                base_name TEXT PRIMARY KEY,
                image_filename TEXT NOT NULL,
                detection_json TEXT NOT NULL
            );
            CREATE INDEX idx_det_imgfile ON detections(image_filename);
            CREATE TABLE validation (
                image_filename TEXT PRIMARY KEY,
                is_validated INTEGER NOT NULL
            );
            """
        )
        conn.executemany(
            "INSERT INTO detections(base_name,image_filename,detection_json) VALUES(?,?,?)",
            [
                (
                    f"image{index}",
                    f"image{index}.jpg",
                    json.dumps({"物种名称": f"species-{index % 7}"}),
                )
                for index in range(count)
            ],
        )
        conn.executemany(
            "INSERT INTO validation(image_filename,is_validated) VALUES(?,?)",
            [(f"image{index}.jpg", index % 2) for index in range(count)],
        )
        conn.commit()


def _trace_sqlite(monkeypatch, statements):
    real_connect = sqlite3.connect

    def traced_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", traced_connect)


def _select_count(statements) -> int:
    return sum(
        statement.lstrip().upper().startswith("SELECT")
        for statement in statements
    )


@pytest.mark.parametrize("count", [1000, 10000])
def test_preview_indexes_use_bounded_queries_at_scale(
    tmp_path, monkeypatch, count,
):
    db_path = tmp_path / "detections.db"
    _seed_preview_db(db_path, count)
    filenames = {f"image{index}.jpg" for index in range(count)}
    statements = []
    _trace_sqlite(monkeypatch, statements)

    detections = preview_fast.load_detection_index_for_filenames([db_path], filenames)
    assert len(detections) == count
    assert _select_count(statements) == 1

    statements.clear()
    validations = preview_fast.load_validation_index_for_filenames([db_path], filenames)
    assert len(validations) == count
    assert _select_count(statements) == 1

    statements.clear()
    combined_detections, combined_validations = preview_fast.load_preview_indexes(
        [db_path], filenames,
    )
    assert combined_detections == detections
    assert combined_validations == validations
    assert _select_count(statements) == 1

    camera = tmp_path / "camera"
    files = [camera / f"image{index}.jpg" for index in range(count)]
    statements.clear()
    bulk_detections, bulk_validations = preview_fast.load_media_indexes(
        files, lambda _roots, recursive: [db_path],
    )
    assert len(bulk_detections) == count
    assert len(bulk_validations) == count
    assert bulk_detections[str(files[0])] == detections["image0"]
    assert bulk_validations[str(files[0])] == validations["image0.jpg"]
    assert _select_count(statements) == 1


def test_single_source_media_state_uses_one_query(tmp_path, monkeypatch):
    db_path = tmp_path / "detections.db"
    _seed_preview_db(db_path, 3)
    photo = tmp_path / "image1.jpg"
    statements = []
    _trace_sqlite(monkeypatch, statements)

    data, validated = preview_fast.load_source_media_state(photo, [db_path])

    assert data == {"物种名称": "species-1"}
    assert validated is True
    assert _select_count(statements) == 1


@pytest.mark.parametrize("missing", ["is_validated", "detection_json"])
def test_incomplete_preview_schema_keeps_other_table(tmp_path, missing):
    db_path = tmp_path / "detections.db"
    _seed_preview_db(db_path, 2)
    photo = tmp_path / "image1.jpg"
    with closing(sqlite3.connect(db_path)) as conn, conn:
        if missing == "is_validated":
            conn.execute("ALTER TABLE validation DROP COLUMN is_validated")
        else:
            conn.execute("ALTER TABLE detections DROP COLUMN detection_json")

    expected = {"物种名称": "species-1"} if missing == "is_validated" else {}
    flag = True if missing == "detection_json" else None
    assert preview_fast.load_source_media_state(photo, [db_path]) == (expected, flag)
    assert preview_fast.load_preview_indexes([db_path], {photo.name}) == (
        {photo.stem: expected} if expected else {}, {photo.name: flag} if flag else {},
    )
    assert preview_fast.load_media_indexes([photo], lambda *a, **kw: [db_path]) == (
        {str(photo): expected} if expected else {}, {str(photo): flag} if flag else {},
    )


@pytest.mark.parametrize("recipe", ["dual_evidence_c1", "tgef"])
def test_frozen_reconcile_never_withdraws_or_prepares_samples(tmp_path, monkeypatch, recipe):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    manifest = tmp_path / "fixed.neri.json"
    manifest.write_text(json.dumps({"backend": "dinov3", "inference_recipe": recipe}), encoding="utf-8")
    source = tmp_path / "photo.jpg"
    source.write_bytes(b"sample")
    raw = json.dumps({"file_path": str(source.resolve()), "species": "岩羊", "bbox": [0, 0, 8, 8]})
    model = learning._key(manifest)
    with learning._write_lock() as conn:
        conn.execute("INSERT INTO samples(model, observation, data, operation, applied) VALUES(?,?,?,?,?)",
                     (model, "old", raw, "original", 1))
        snapshot = tuple(conn.execute("SELECT * FROM samples").fetchone())
        before = conn.total_changes
        monkeypatch.setattr(learning, "prepare_shared_learning",
                            lambda *a, **kw: pytest.fail("preparing a frozen recipe"))
        assert learning.reconcile_image_samples_batch(
            manifest, tmp_path, {source: []}, "batch", connection=conn,
        ) == 0
        assert learning.reconcile_image_samples(
            manifest, tmp_path, source, [], "single", connection=conn,
        ) == 0
        assert conn.total_changes == before
        assert tuple(conn.execute("SELECT * FROM samples").fetchone()) == snapshot
        assert conn.execute("SELECT COUNT(*) FROM operations").fetchone()[0] == 0


def test_durable_review_does_not_change_other_learning_connections(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    with learning._write_lock(durable=True) as conn:
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2
    with learning._write_lock() as conn:
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1


def test_reconcile_batch_is_indexed_and_preserves_video_withdrawal(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    input_path = tmp_path / "input"
    input_path.mkdir()
    keep = input_path / "keep.jpg"
    drop = input_path / "drop.jpg"
    clip = input_path / "clip.mp4"
    keep.write_bytes(b"keep")
    drop.write_bytes(b"drop")
    clip.write_bytes(b"clip")
    model_path = input_path / "model.neri.json"
    model_path.write_text(
        json.dumps(
            {
                "backend": "dinov3",
                "local_learning_mode": "candidate_memory_v1",
                "encoder_sha256": "a" * 64,
                "checkpoint_sha256": "b" * 64,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(learning, "prepare_shared_learning", lambda *args, **kwargs: None)

    def item_data(path: Path, video: bool = False):
        info = path.stat()
        data = {
            "file_path": str(path.resolve()),
            "bbox": [1.0, 1.0, 5.0, 5.0],
            "species": "赤狐",
            "camera": "camera-a",
            "sequence": "image-seq",
            "size": info.st_size,
            "mtime_ns": info.st_mtime_ns,
        }
        if video:
            data.update(
                frame_index=12,
                timestamp=0.48,
                track_id="vid:animal:7",
                video_mode="all",
                sequence="video:clip:7",
            )
        return data

    feature = b"\x00" * 3072
    with closing(learning._connect()) as conn:
        rows = [
            ("obs-keep", item_data(keep), "old", 1, feature),
            ("obs-drop", item_data(drop), "old", 1, feature),
            ("obs-clip", item_data(clip, video=True), "old", 1, feature),
        ]
        conn.executemany(
            "INSERT INTO samples(model,observation,data,operation,applied,feature) "
            "VALUES(?,?,?,?,?,?)",
            [
                (
                    learning._key(model_path),
                    observation,
                    json.dumps(data, ensure_ascii=False),
                    operation,
                    applied,
                    payload,
                )
                for observation, data, operation, applied, payload in rows
            ],
        )
        conn.commit()
        plan = " ".join(
            str(row[-1])
            for row in conn.execute(
                "EXPLAIN QUERY PLAN " + learning._SAMPLES_BY_PATH,
                (json.dumps([str(keep.resolve())]), learning._key(model_path)),
            )
        )
        assert "idx_samples_model_file_path" in plan

        statements = []
        conn.set_trace_callback(statements.append)
        conn.execute("BEGIN IMMEDIATE")
        withdrawn = learning.reconcile_image_samples_batch(
            model_path,
            input_path,
            {keep: {"obs-keep"}, drop: set(), clip: set()},
            "withdraw-video",
            connection=conn,
        )
        conn.commit()
        conn.set_trace_callback(None)

        assert withdrawn == 2
        assert _select_count(statements) == 1
        stored = {
            row["observation"]: (
                json.loads(row["data"]),
                bytes(row["feature"]),
                row["applied"],
            )
            for row in conn.execute("SELECT * FROM samples")
        }

    assert stored["obs-keep"][0]["species"] == "赤狐"
    assert stored["obs-drop"][0]["species"] == ""
    assert stored["obs-drop"][1] == feature
    assert stored["obs-drop"][2] == 0
    video_data, video_feature, applied = stored["obs-clip"]
    assert applied == 0
    assert video_feature == feature
    assert video_data["species"] == ""
    assert video_data["frame_index"] == 12
    assert video_data["timestamp"] == pytest.approx(0.48)
    assert video_data["track_id"] == "vid:animal:7"
    assert video_data["video_mode"] == "all"
    assert video_data["sequence"] == "video:clip:7"


def test_stage_feedback_batch_prefetches_once(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    input_path = tmp_path / "input"
    input_path.mkdir()
    model_path = input_path / "model.neri.json"
    entries = []
    for index in range(50):
        photo = input_path / f"photo-{index}.jpg"
        photo.write_bytes(b"photo")
        entries.append(
            (
                photo,
                {
                    "observation_id": f"obs-{index}",
                    "物种": "赤狐",
                    "边界框": [1.0, 1.0, 8.0, 8.0],
                },
                "update",
                None,
            )
        )

    with closing(learning._connect()) as conn:
        statements = []
        conn.set_trace_callback(statements.append)
        conn.execute("BEGIN IMMEDIATE")
        staged = learning.stage_feedback_batch(
            model_path, input_path, entries, "batch-operation", connection=conn,
        )
        conn.commit()
        conn.set_trace_callback(None)

        assert staged == len(entries)
        assert _select_count(statements) == 1
        assert conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0] == len(entries)


def test_validation_persistence_batches_one_directory_write(tmp_path, monkeypatch):
    root = tmp_path / "camera"
    root.mkdir()
    updates = [
        (root / f"photo-{index}.jpg", {"物种名称": "赤狐", "index": index}, True)
        for index in range(1000)
    ]
    calls = []
    original = detection_db.upsert_media_batch
    resolve = Path.resolve
    parent_probes = []

    def count_parent_probes(path, *args, **kwargs):
        if path == root:
            parent_probes.append(path)
        return resolve(path, *args, **kwargs)

    def counted(db_path, payloads, validations, **kwargs):
        calls.append(db_path)
        return original(db_path, payloads, validations, **kwargs)

    monkeypatch.setattr(detection_db, "upsert_media_batch", counted)
    monkeypatch.setattr(Path, "resolve", count_parent_probes)
    validation_service._persist_validation_updates(updates, root)

    assert len(calls) == 1
    assert parent_probes == [root]
    rows = detection_db.get_all_detections_with_validation(calls[0])
    assert len(rows) == 1000
    assert sum(row["is_validated"] for row in rows) == 1000


def test_original_classes_cache_key_changes_after_atomic_replace(tmp_path, monkeypatch):
    from system.dinov3.encoder import asset_version, sha256

    checkpoint = tmp_path / "checkpoint.zip"
    manifest = json.dumps({"classes": ["甲"], "metadata": {}}).encode()
    with zipfile.ZipFile(checkpoint, "w") as archive:
        archive.writestr("manifest.json", manifest)
    original = checkpoint.read_bytes()
    digest = sha256(checkpoint)
    first_version = asset_version(checkpoint)
    original_stat = checkpoint.stat()

    real_zip_file = zipfile.ZipFile
    zip_calls = 0

    def counted_zip_file(*args, **kwargs):
        nonlocal zip_calls
        zip_calls += 1
        return real_zip_file(*args, **kwargs)

    monkeypatch.setattr(learning.zipfile, "ZipFile", counted_zip_file)
    learning._read_original_classes.cache_clear()
    try:
        assert learning._read_original_classes(
            checkpoint, digest, first_version,
        ) == ("甲",)
        assert learning._read_original_classes(
            checkpoint, digest, first_version,
        ) == ("甲",)
        assert zip_calls == 1

        replacement = tmp_path / "replacement.zip"
        replacement.write_bytes(original)
        os.utime(
            replacement,
            ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
        )
        os.replace(replacement, checkpoint)
        assert checkpoint.stat().st_size == original_stat.st_size
        assert checkpoint.stat().st_mtime_ns == original_stat.st_mtime_ns
        second_version = asset_version(checkpoint)
        assert second_version != first_version

        assert learning._read_original_classes(
            checkpoint, digest, second_version,
        ) == ("甲",)
        assert zip_calls == 2
    finally:
        learning._read_original_classes.cache_clear()


def test_frozen_summary_cache_invalidates_after_same_size_replace(
    tmp_path, monkeypatch,
):
    from system.dinov3.encoder import asset_version
    import system.dinov3.runtime as runtime_mod

    checkpoint = tmp_path / "head.bin"
    checkpoint.write_bytes(b"aaaa")
    weights = tmp_path / "weights.pth"
    weights.write_bytes(b"weights")
    code = tmp_path / "source"
    (code / "dinov3" / "hub").mkdir(parents=True)
    (code / "dinov3" / "hub" / "backbones.py").write_text("", encoding="utf-8")
    manifest = tmp_path / "frozen.neri.json"
    payload = {
        "schema_version": 1,
        "backend": "dinov3",
        "architecture": "dinov3_vitb16",
        "head_type": "tgef",
        "inference_recipe": "tgef",
        "feature_dim": 768,
        "preprocessing": "letterbox224_imagenet",
        "event_aggregation": "complete_sequence",
        "requires_detector": True,
        "supports_video_fast": True,
        "supports_video_all": True,
        "encoder_backend": "pytorch",
        "encoder_weights": weights.name,
        "encoder_code": "source",
        "encoder_sha256": "0" * 64,
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": "1" * 64,
    }
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    load_calls = 0

    class FakeModel:
        threshold = 0.25
        inference_recipe = "tgef"
        screened = None

        def __init__(self, classes):
            self.classes = classes

    def fake_load(_manifest, _payload):
        nonlocal load_calls
        load_calls += 1
        import numpy as np

        classes = np.asarray(["甲"] if checkpoint.read_bytes() == b"aaaa" else ["乙"])
        return FakeModel(classes)

    monkeypatch.setattr(runtime_mod, "load_manifest_checkpoint", fake_load)
    runtime_mod.clear_frozen_summaries()
    try:
        original_stat = checkpoint.stat()
        first_version = asset_version(checkpoint)
        first = learning.learning_status(manifest, include_species=True)
        second = learning.learning_status(manifest, include_species=True)
        assert first["current_species"] == second["current_species"] == ["甲"]
        assert load_calls == 1

        replacement = tmp_path / "head-replacement.bin"
        replacement.write_bytes(b"bbbb")
        os.utime(
            replacement,
            ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
        )
        os.replace(replacement, checkpoint)
        assert checkpoint.stat().st_size == original_stat.st_size
        assert checkpoint.stat().st_mtime_ns == original_stat.st_mtime_ns
        assert asset_version(checkpoint) != first_version

        third = learning.learning_status(manifest, include_species=True)
        assert third["current_species"] == ["乙"]
        assert load_calls == 2
    finally:
        runtime_mod.clear_frozen_summaries()


def test_calibration_stamp_changes_after_same_size_replace(tmp_path):
    from system.dinov3.encoder import asset_version

    calibration = tmp_path / "calibration.npz"
    calibration.write_bytes(b"aaaa")
    original_stat = calibration.stat()
    first_version = asset_version(calibration)
    first = learning._calibration_stamp(calibration, {"calibration_sha256": "a" * 64})

    replacement = tmp_path / "calibration-replacement.npz"
    replacement.write_bytes(b"bbbb")
    os.utime(
        replacement,
        ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
    )
    os.replace(replacement, calibration)
    assert calibration.stat().st_size == original_stat.st_size
    assert calibration.stat().st_mtime_ns == original_stat.st_mtime_ns
    assert asset_version(calibration) != first_version

    second = learning._calibration_stamp(calibration, {"calibration_sha256": "a" * 64})
    assert second != first
