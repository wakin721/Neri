"""Measure compressed-photo retention, preflight and full-library rejection search."""
from __future__ import annotations

import argparse
import base64
from contextlib import closing, contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import statistics
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

try:
    import psutil
except ImportError:
    psutil = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from system.backend import manual_annotations, rejection_search
from system.dinov3 import processor


def photo_pressure(directory: Path, count: int) -> dict:
    collector = processor.DinoV3CropCollector()
    size = 4 * 1024**2
    files = []
    for i in range(count):
        path = directory / f"p{i}.bin"
        payload = bytes([i % 256]) * size
        path.write_bytes(payload)
        files.append((path, hashlib.sha256(payload).hexdigest()))
    retained = []
    missed = 0
    start = time.perf_counter()
    for path, _ in files:
        collector.record_photo_source(path, path.read_bytes(), processor._photo_file_version(path.stat()))
        retained.append(collector._photo_source_bytes)
        collector.prepare_photo_digests([path])
        retained.append(collector._photo_source_bytes)
    with patch.object(processor, "_hash_image_file", wraps=processor._hash_image_file) as reread:
        for path, expected in files:
            digest = collector.image_digest(path)
            missed += int(digest is None)
            if digest != expected:
                raise AssertionError("Missing or stale source digest")
        if reread.call_count:
            raise AssertionError("Digest lookup reread the source file")
    elapsed = (time.perf_counter() - start) * 1000
    if max(retained) > processor._PHOTO_SOURCE_BYTES_LIMIT:
        raise AssertionError("Exceeded source budget")
    collector.release_photo_sources()
    return dict(input_bytes=count * size, peak_retained_bytes=max(retained), digest_misses=missed,
                digest_file_rereads=reread.call_count, digest_equal=True, elapsed_ms=round(elapsed, 3))


def seed(root: Path, count: int, dimension: int, per_file: int):
    rng = np.random.default_rng(20261223)
    root.mkdir()
    bounds = [0, 0, 80, 80]
    with sqlite3.connect(root / "detections.db") as db:
        db.execute("CREATE TABLE detections(base_name TEXT PRIMARY KEY, image_filename TEXT, detection_json TEXT)")
        db.execute("CREATE TABLE validation(image_filename TEXT PRIMARY KEY, is_validated INTEGER)")
        db.execute("CREATE INDEX idx_det_imgfile ON detections(image_filename)")
        for offset in range(0, count, per_file):
            path = root / f"cam_{offset:07}.jpg"
            path.touch()
            boxes, features = [], {}
            for i in range(min(per_file, count - offset)):
                boxes.append({
                    "物种": "Unknown", "边界框": bounds, "accepted": False,
                    "observation_id": f"bench-{offset+i}",
                    "rejection_cluster": {"model_fingerprint": "bench", "candidate_number": 1},
                })
                vector = rng.integers(-127, 128, dimension, dtype=np.int8)
                features[str(i)] = {"bbox": bounds, "int8": base64.b64encode(vector).decode("ascii")}
            data = json.dumps({"检测框": boxes, "fp_features": features}, ensure_ascii=False)
            db.execute("INSERT INTO detections VALUES (?,?,?)", (path.stem, path.name, data))
    db.close()


@contextmanager
def _review_state(folder: Path):
    # Restoring the entire process environment can remove inherited empty
    # variables on Windows. Limit the override to these two state roots.
    roots = {"NERI_DINO_STATE_DIR": str(folder / "state"),
             "NERI_TRAINING_STATE_DIR": str(folder / "training")}
    previous = {key: os.environ.get(key) for key in roots}
    try:
        os.environ.update(roots)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def review_case(folder: Path, boxes: int, selected: int, repeats: int) -> dict:
    """Time the real review transaction, excluding fixture creation and verification."""
    from system.backend import cluster_review
    from system.detection_db import init_db, upsert_detections_bulk
    from system.dinov3.observation_support import make_dinov3_observation_id

    if not 0 < selected <= boxes or repeats <= 0:
        raise ValueError("choose a positive number of boxes and repetitions")
    root = folder / f"camera-{boxes}-{selected}"
    root.mkdir()
    media = root / "video.mp4"
    media.write_bytes(b"synthetic metadata only")
    rows = []
    for index in range(boxes):
        bounds = [10, 12, 46, 67]
        rows.append({
            "物种": "Unknown", "置信度": 0.3, "边界框": bounds, "frame_index": index,
            "accepted": False, "model_fingerprint": "scale-test",
            "observation_id": make_dinov3_observation_id(media, index, bounds),
        })
    db = root / "detections.db"
    init_db(str(db))
    upsert_detections_bulk(str(db), [(media.stem, media.name, {
        "物种名称": "Unknown", "物种数量": str(boxes), "最低置信度": "0.300",
        "检测框": rows, "sequence_completed": True,
    })])

    def read():
        with closing(sqlite3.connect(db)) as conn:
            return conn.execute("SELECT detection_json FROM detections").fetchone()[0]

    original = read()
    targets = [box["observation_id"] for box in rows[-selected:]]
    times = []
    with _review_state(folder):
        for iteration in range(repeats + 1):
            request = SimpleNamespace(
                input_path=str(root), observation_ids=targets, species_name="岩羊",
                feedback_operation_id=f"cr:scale-{boxes}-{selected}-{iteration}",
            )
            start = time.perf_counter()
            result = cluster_review.apply_similar_review(request)
            elapsed = (time.perf_counter() - start) * 1000
            if iteration:
                times.append(round(elapsed, 3))
            saved = json.loads(read())["检测框"]
            labelled = [box["observation_id"] for box in saved if box["物种"] == "岩羊"]
            if labelled != targets or result["count"] != selected:
                raise AssertionError("review changed the wrong boxes")
            undo = cluster_review.revert_cluster_review(request)
            if undo["restored_count"] != selected or read() != original:
                raise AssertionError("review did not restore the original record")
    return dict(boxes=boxes, selected=selected, apply_ms=times,
                median_ms=statistics.median(times), exact_restore=True)


def review_benchmark(repeats: int):
    with tempfile.TemporaryDirectory(prefix="neri-review-") as tmp:
        return [review_case(Path(tmp), count, selected, repeats)
                for count, selected in ((250, 250), (500, 500), (1000, 1000),
                                        (2000, 2000), (5000, 500))]


def benchmark(boxes: int, dimension: int, per_file: int, repeats: int, photos: int):
    with tempfile.TemporaryDirectory(prefix="neri-limits-") as tmp:
        directory = Path(tmp)
        pressure = photo_pressure(directory, photos)
        root = directory / "camera"
        seed(root, boxes, dimension, per_file)
        preflight_ms = []
        for _ in range(2):
            started = time.perf_counter()
            pre = manual_annotations.inspect_manual_annotations(str(root))
            preflight_ms.append(round((time.perf_counter() - started) * 1000, 3))
            if pre["manual_annotated_count"] or pre["total_media_files"] != (boxes + per_file - 1) // per_file:
                raise AssertionError("Preflight returned incorrect media counts")
        request = SimpleNamespace(input_path=str(root), positive_observation_ids=["bench-0"],
                                  min_similarity=-1, limit=64)
        rejection_search.clear_search_cache()
        gc.collect()
        process = psutil.Process() if psutil else None
        before = process.memory_info() if process else None
        runs = []
        with threadpool_limits(limits=1):
            for _ in range(repeats + 1):
                data = rejection_search.search_similar_rejections(request)
                if data["indexed_count"] != boxes or data["missing_feature_count"]:
                    raise AssertionError("Incomplete index")
                items = data.pop("items")
                if not runs:
                    original = items
                elif original != items:
                    raise AssertionError("Index reuse changed ranking or scores")
                data["rss_bytes"] = process.memory_info().rss if process else None
                runs.append(data)
        after = process.memory_info() if process else None
        rejection_search.clear_search_cache()
        return dict(
            boxes=boxes, dimension=dimension, boxes_per_file=per_file, seed=20261223,
            photos=pressure, preflight_cold_warm_ms=preflight_ms, rss_before=getattr(before, "rss", None),
            # The high water mark includes interpreter imports, setup and mapped pages.
            process_peak_working_set_bytes=getattr(after, "peak_wset", None),
            result_equal=True, cold=runs[0], repeat_median_ms=statistics.median(
                row["query_ms"] for row in runs[1:]),
            repeated_hits=sum(row["cache_hit"] for row in runs[1:]), repeats=repeats,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boxes", type=int, default=100_000)
    parser.add_argument("--dimension", type=int, default=768)
    parser.add_argument("--per-file", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--photos", type=int, default=20)
    parser.add_argument("--review-only", action="store_true",
                        help="Review and undo synthetic video boxes, including the last 500 of 5000")
    args = parser.parse_args()
    review_only = vars(args).pop("review_only")
    if min(vars(args).values()) <= 0:
        parser.error("All arguments must be positive")
    report = review_benchmark(args.repeats) if review_only else benchmark(**vars(args))
    print(json.dumps(report, indent=2))
