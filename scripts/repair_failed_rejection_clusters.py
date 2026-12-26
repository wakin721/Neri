"""Recover a failed TGEF photo clustering run using its original job checkpoint.

Run with the installed interpreter. Reading the cache directly avoids the job
resume code, which may reset a checkpoint made by an earlier release.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import sys

import numpy as np


def read_only(path):
    return closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=10))


def job_inputs(state, job_id):
    from system.dinov3.rejection_clustering import failed_rejections

    records = defaultdict(dict)
    ids, runs, fingerprints = set(), set(), set()
    with read_only(state) as db:
        job = db.execute("SELECT payload FROM jobs WHERE id=?", (job_id,)).fetchone()
        if not job:
            raise ValueError("Unknown job")
        summary = json.loads(job[0])
        if summary["state"] not in ("completed", "failed", "cancelled"):
            raise ValueError("Stop the job before repairing it")
        root = Path(summary["input_dir"]).resolve(strict=True)
        for raw, in db.execute("SELECT payload FROM results WHERE job_id=?", (job_id,)):
            if '"failed"' not in raw:
                continue
            item = json.loads(raw)
            path = Path(item["path"])
            if not path.is_relative_to(root) or ".." in path.parts:
                raise ValueError(f"Unexpected source outside job: {path}")
            for box in (item.get("detection_data") or {}).get("检测框", []):
                rc = box.get("rejection_cluster") or {}
                if rc.get("status") != "failed":
                    continue
                oid = box["observation_id"]
                if not oid or oid in ids or box.get("frame_index") is not None:
                    raise ValueError("Expected a unique photo observation")
                ids.add(oid)
                runs.add(rc["run_id"])
                fingerprints.add(rc["model_fingerprint"])
                records[path][oid] = (box["边界框"], box["track_id"], box["best_known_species"])
    if len(runs) != 1 or len(fingerprints) != 1:
        raise ValueError("A single complete failed run from one model is required")
    run, fingerprint = runs.pop(), fingerprints.pop()
    expected = failed_rejections(sorted(ids), model_fingerprint=fingerprint, scope_id=job_id)
    if next(iter(expected.values()))["run_id"] != run:
        raise ValueError("Incomplete job snapshot: failed run membership differs")
    return root, run, fingerprint, records


def build_plan(state, job_id):
    from system.dinov3.context import camera_id_for_path
    from system.dinov3.observation_support import make_dinov3_observation_id
    from system.dinov3.rejection_clustering import cluster_rejections

    root, failed, fingerprint, records = job_inputs(state, job_id)
    cache = state.parent / "dinov3_features" / (hashlib.sha256(job_id.encode()).hexdigest() + ".sqlite3")
    vectors, ids, cameras, tracks, contents, predictions = [], [], [], [], [], []
    camera_names, stamps = {}, {}
    original_paths = {path: path for path in records}
    with read_only(cache) as db:
        db.execute("BEGIN")
        manifest = json.loads(db.execute("SELECT signature FROM metadata").fetchone()[0])["manifest"]
        if (manifest["inference_recipe"] != "tgef" or manifest.get("partzoom")
                or fingerprint != manifest["encoder_sha256"] + ":" + manifest["checkpoint_sha256"]):
            raise ValueError("Model or recipe does not match the original TGEF checkpoint")
        for key, stamp, crops, data, digest in db.execute(
            "SELECT path,stamp,crops,features,content_digest FROM photos"
        ):
            path = Path(key)
            if path not in records:
                continue
            crops = json.loads(crops)
            features = np.load(io.BytesIO(data), allow_pickle=False)
            if not digest or features.ndim != 2 or len(features) != len(crops):
                raise ValueError(f"Incomplete checkpoint for {path}")
            if path.parent not in camera_names:
                camera_names[path.parent] = camera_id_for_path(path)
            camera = camera_names[path.parent]
            stamps[path] = json.loads(stamp)
            for crop, vector in zip(crops, features):
                bbox = crop["bbox"]
                # Preserve the original case of the path encoded in the saved ID.
                source = records[path]
                oid = make_dinov3_observation_id(original_paths[path], crop["box_index"], bbox)
                if oid not in source:
                    continue
                bounds, track, predicted = source[oid]
                if not np.allclose(bounds, bbox, rtol=0, atol=0.005) or not track:
                    raise ValueError(f"Changed geometry or missing trajectory for {path}")
                ids.append(oid)
                vectors.append(vector)
                cameras.append(camera)
                tracks.append(track)
                contents.append(f"{digest}:{tuple(float(v) for v in bbox)}")
                predictions.append(predicted)
    if len(ids) != sum(map(len, records.values())) or len(set(ids)) != len(ids):
        raise ValueError(f"Cannot recover every original vector: found {len(ids)}")
    print(f"Validated {len(ids)} original vectors across {len(records)} photos", flush=True)
    labels = cluster_rejections(
        np.stack(vectors), ids, cameras, tracks, contents,
        predicted_species=predictions, model_fingerprint=fingerprint, scope_id=job_id,
    )
    print("Reclustered", dict(Counter(v["status"] for v in labels.values())),
          "clusters", len({v["cluster_id"] for v in labels.values() if v["status"] == "clustered"}), flush=True)
    return root, failed, fingerprint, records, stamps, labels


def plan_camera(backup, folder, failed, fingerprint, records, stamps, labels, stats):
    """Build guarded row updates against a verified snapshot, not the live library."""
    with os.scandir(folder) as files:
        live = {os.path.normcase(entry.name): entry.stat() for entry in files
                if entry.is_file(follow_symlinks=False)}
    rows = []
    with read_only(backup) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError(f"Invalid backup: {backup}")
        for rowid, name, raw, validated in db.execute(
            "SELECT d.rowid, d.image_filename, d.detection_json, v.is_validated "
            "FROM detections d LEFT JOIN validation v USING(image_filename) "
            "WHERE instr(d.detection_json,?)>0", (failed,)
        ):
            path = folder / name
            stat = live.get(os.path.normcase(name))
            if (path not in records or stat is None or path.name != name
                    or [stat.st_size, stat.st_mtime_ns] != stamps[path]):
                raise ValueError(f"Source or metadata changed: {path}")
            data = json.loads(raw)
            changed = 0
            for box in data["检测框"]:
                cluster = box.get("rejection_cluster") or {}
                if cluster.get("status") != "failed" or cluster.get("run_id") != failed:
                    continue
                oid = box.get("observation_id")
                if oid not in records[path] or cluster.get("model_fingerprint") != fingerprint:
                    raise ValueError(f"Unexpected observation or model: {path}")
                stats["matched"] += 1
                if (validated or data.get("最低置信度") == "人工校验" or data.get("image_annotation")
                        or box.get("feedback_status") not in (None, "", "unverified")
                        or box.get("label_source") or box.get("物种") not in ("Unknown", "拒识/Unknown")
                        or box.get("accepted") is not False or box.get("false_positive")):
                    stats["protected"] += 1
                    continue
                if (box["边界框"], box["track_id"], box["best_known_species"]) != records[path][oid]:
                    raise ValueError(f"Source detection has changed: {path}")
                box["rejection_cluster"] = labels[oid]
                stats[labels[oid]["status"]] += 1
                changed += 1
            if changed:
                new = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                rows.append((rowid, name, raw, new))
    return rows


def write_camera(path, rows):
    """Compare original JSON and validation flag before updating only this camera."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Not a local camera database: {path}")
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=15)) as db, db:
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        for rowid, name, raw, new in rows:
            result = db.execute(
                "UPDATE detections SET detection_json=?, updated_at=strftime('%s','now') "
                "WHERE rowid=? AND image_filename=? AND detection_json=? "
                "AND NOT EXISTS (SELECT 1 FROM validation WHERE image_filename=? AND is_validated!=0)",
                (new, rowid, name, raw, name),
            )
            if result.rowcount != 1:
                raise ValueError(f"Concurrent change, rolling back camera: {path.parent / name}")
        for rowid, name, _, new in rows:
            saved = db.execute("SELECT detection_json FROM detections WHERE rowid=?", (rowid,)).fetchone()
            if not saved or saved[0] != new:
                raise ValueError(f"Failed verification: {name}")


def repair(state, job_id, backup_dir, apply):
    root, failed, fingerprint, records, stamps, labels = build_plan(state, job_id)
    folders = sorted({path.parent for path in records})
    if any(folder.parent != root or folder.is_symlink() or folder.is_junction() for folder in folders):
        raise ValueError("Expected one camera subdirectory per source folder")
    # Existing clusters may belong to other jobs in the same camera list.
    # Reserve their displayed numbers; batch review also checks the ID suffix.
    offset = 0
    for folder in folders:
        saved = backup_dir / folder.name / "detections.db"
        if saved.samefile(folder / "detections.db"):
            raise ValueError("The backup must be a separate database")
        with read_only(saved) as conn:
            for raw, in conn.execute("SELECT detection_json FROM detections WHERE instr(detection_json,'rejection_cluster')>0"):
                for box in json.loads(raw).get("检测框", []):
                    cluster = box.get("rejection_cluster") or {}
                    offset = max(offset, int(cluster.get("candidate_number") or 0))
    for label in labels.values():
        if label["status"] == "clustered":
            label["candidate_number"] += offset
            label["cluster_id"] = f"{label['run_id']}:{label['candidate_number']}"
    stats = Counter()
    updates = {}
    for folder in folders:
        camera = folder / "detections.db"
        rows = plan_camera(backup_dir / folder.name / camera.name, folder, failed, fingerprint,
                           records, stamps, labels, stats)
        updates[camera] = rows
    if stats["matched"] != len(labels):
        raise ValueError("Backup does not cover the original failed run")
    print("Ready", stats, "number offset", offset, "rows", sum(map(len, updates.values())), flush=True)
    if not apply:
        return
    for camera, rows in updates.items():
        if rows:
            write_camera(camera, rows)
            print("Committed and verified", camera.parent.name, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--backup-dir", type=Path, required=True,
                        help="Verified pre-repair snapshots: <camera>/detections.db")
    parser.add_argument("--apply", action="store_true", help="Commit verified changes, one transaction per camera")
    args = parser.parse_args()
    app = args.app.resolve(strict=True)
    sys.path.insert(0, str(app))
    repair(app / "temp" / "job_state.sqlite3", args.job_id, args.backup_dir.resolve(strict=True), args.apply)
