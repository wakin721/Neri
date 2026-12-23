"""Reproducible synthetic benchmarks for backend SQLite P1 storage paths."""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
import math
import platform
from pathlib import Path
import sqlite3
import statistics
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from system import detection_db
from system.backend import dinov3_learning as learning
from system.backend import preview_fast
from system.backend import validation_service


CHUNK = 400


def _chunks(values, size=CHUNK):
    for begin in range(0, len(values), size):
        yield values[begin:begin + size]


def _digest(value) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _selects(statements) -> int:
    return sum(
        statement.lstrip().upper().startswith("SELECT")
        for statement in statements
    )


def _measure(function, repeats: int):
    elapsed = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = function()
        elapsed.append(time.perf_counter() - started)
    return result, statistics.median(elapsed)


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


def _legacy_targeted(paths, filenames):
    ordered = sorted(filenames)
    detections = {}
    validations = {}
    for db_path in paths:
        with closing(sqlite3.connect(db_path)) as conn:
            for chunk in _chunks(ordered):
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    "SELECT base_name,image_filename,detection_json FROM detections "
                    f"WHERE image_filename IN ({placeholders})",
                    chunk,
                )
                for base_name, _filename, payload in rows:
                    if str(base_name) not in detections:
                        detections[str(base_name)] = json.loads(payload)
    for db_path in paths:
        with closing(sqlite3.connect(db_path)) as conn:
            for chunk in _chunks(ordered):
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    "SELECT image_filename,is_validated FROM validation "
                    f"WHERE image_filename IN ({placeholders})",
                    chunk,
                )
                for filename, flag in rows:
                    validations.setdefault(str(filename), bool(flag))
    return detections, validations


def _optimized_targeted_with_queries(paths, filenames):
    statements = []
    real_connect = sqlite3.connect

    def traced_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    with patch.object(sqlite3, "connect", traced_connect):
        result = preview_fast.load_preview_indexes(paths, set(filenames))
    return result, _selects(statements)


def _benchmark_preview(root: Path, count: int, repeats: int):
    root.mkdir(parents=True, exist_ok=True)
    db_path = root / "preview.db"
    _seed_preview_db(db_path, count)
    filenames = {f"image{index}.jpg" for index in range(count)}
    paths = [db_path]
    legacy_result, legacy_time = _measure(
        lambda: _legacy_targeted(paths, filenames), repeats,
    )
    optimized_result, optimized_time = _measure(
        lambda: preview_fast.load_preview_indexes(paths, filenames), repeats,
    )
    optimized_traced, optimized_queries = _optimized_targeted_with_queries(
        paths, filenames,
    )
    targeted = {
        "baseline_selects": math.ceil(count / CHUNK) * 2,
        "optimized_selects": optimized_queries,
        "baseline_ms": round(legacy_time * 1000, 3),
        "optimized_ms": round(optimized_time * 1000, 3),
        "output_equal": _digest(legacy_result) == _digest(optimized_result) == _digest(optimized_traced),
    }
    return {"preview_targeted": targeted}


def _seed_learning_db(db_path: Path, count: int, *, prefix: str):
    with closing(sqlite3.connect(db_path)) as conn:
        conn.executescript(
            """
            CREATE TABLE samples(
                model TEXT NOT NULL,
                observation TEXT NOT NULL,
                data TEXT NOT NULL,
                operation TEXT NOT NULL,
                applied INTEGER NOT NULL DEFAULT 0,
                feature BLOB,
                PRIMARY KEY(model, observation)
            );
            CREATE INDEX idx_samples_model_file_path
                ON samples(model, json_extract(data, '$.file_path'));
            """
        )
        conn.executemany(
            "INSERT INTO samples(model,observation,data,operation,applied,feature) "
            "VALUES(?,?,?,?,?,?)",
            [
                (
                    "model-key",
                    f"obs-{index}",
                    json.dumps(
                        {
                            "file_path": f"{prefix}-{index}.jpg",
                            "species": "赤狐",
                            "bbox": [1, 1, 5, 5],
                        },
                        ensure_ascii=False,
                    ),
                    "old",
                    1,
                    None,
                )
                for index in range(count)
            ],
        )
        conn.commit()


def _benchmark_prefetch(root, count, repeats, *, by_path):
    """Time the actual service prefetch inside the same transaction as the baseline."""
    db_path = root / ("learning-reconcile.db" if by_path else "learning-feedback.db")
    prefix = str(root / "image")
    _seed_learning_db(db_path, count, prefix=prefix)
    keys = [f"{prefix}-{i}.jpg" if by_path else f"obs-{i}" for i in range(count)]
    sql = ("SELECT * FROM samples WHERE model=? AND json_extract(data,'$.file_path')=?"
           if by_path else "SELECT * FROM samples WHERE model=? AND observation=?")

    def fetch(conn, optimized):
        if optimized:
            return learning._prefetch_samples(conn, "model-key", keys, by_path=by_path)
        return [row for value in keys for row in conn.execute(sql, ("model-key", value))]

    with closing(sqlite3.connect(db_path)) as conn:
        mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
        if mode != "wal":
            raise RuntimeError("WAL is required for the production comparison")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.row_factory = sqlite3.Row
        timings = [[], []]
        outputs = []
        counts = []
        for trial in range(repeats + 1):
            for side in ([0, 1] if trial % 2 == 0 else [1, 0]):
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    statements = []
                    if not trial:
                        conn.set_trace_callback(statements.append)
                    start = time.perf_counter()
                    rows = fetch(conn, side)
                    elapsed = (time.perf_counter() - start) * 1000
                    if not trial:
                        conn.set_trace_callback(None)
                        counts.append(_selects(statements))
                        outputs.append(_digest(sorted(tuple(row) for row in rows)))
                    else:
                        timings[side].append(elapsed)
                    del rows
        report = dict(
            journal_mode=mode, transaction="BEGIN IMMEDIATE", warmups=1,
            baseline_selects=counts[0], optimized_selects=counts[1],
            baseline_ms=round(statistics.median(timings[0]), 3),
            optimized_ms=round(statistics.median(timings[1]), 3),
            output_equal=outputs[0] == outputs[1],
        )
        if by_path:
            plan = " ".join(str(row[-1]) for row in conn.execute(
                "EXPLAIN QUERY PLAN " + learning._SAMPLES_BY_PATH,
                (json.dumps(keys, ensure_ascii=False), "model-key"),
            ))
            report["uses_file_path_index"] = "idx_samples_model_file_path" in plan
            if not report["uses_file_path_index"]:
                raise AssertionError(plan)
        if counts != [count, 1]:
            raise AssertionError(counts)
        return report


def _benchmark_learning_reconcile(root: Path, count: int, repeats: int):
    return _benchmark_prefetch(root, count, repeats, by_path=True)


def _benchmark_feedback_prefetch(root: Path, count: int, repeats: int):
    return _benchmark_prefetch(root, count, repeats, by_path=False)


def _fingerprint(db_path: Path) -> str:
    with closing(sqlite3.connect(db_path)) as conn:
        detections = conn.execute(
            "SELECT base_name,image_filename,detection_json "
            "FROM detections ORDER BY base_name"
        ).fetchall()
        validations = conn.execute(
            "SELECT image_filename,is_validated FROM validation ORDER BY image_filename"
        ).fetchall()
    return hashlib.sha256(repr((detections, validations)).encode("utf-8")).hexdigest()


def _count_connections(function):
    real_connect = sqlite3.connect
    count = 0

    def counted(*args, **kwargs):
        nonlocal count
        count += 1
        return real_connect(*args, **kwargs)

    started = time.perf_counter()
    with patch.object(sqlite3, "connect", counted):
        function()
    return count, time.perf_counter() - started


def _benchmark_validation_writes(root: Path, count: int):
    updates = [
        (
            root / f"photo-{index}.jpg",
            {"物种名称": "赤狐", "index": index},
            True,
        )
        for index in range(count)
    ]
    batch_root = root / "batch"
    legacy_root = root / "legacy"
    batch_root.mkdir()
    legacy_root.mkdir()
    batch_db = Path(detection_db.get_db_path(str(batch_root)))
    legacy_db = Path(detection_db.get_db_path(str(legacy_root)))
    detection_db.init_db(str(batch_db))
    detection_db.init_db(str(legacy_db))

    batch_updates = [
        (batch_root / path.name, data, validated)
        for path, data, validated in updates
    ]
    batch_connections, batch_time = _count_connections(
        lambda: validation_service._persist_validation_updates(batch_updates, batch_root)
    )

    # The previous application already used bulk SQL per directory. Reproduce
    # its per-file directory checks and separate bulk writes, not 2*N commits.
    def legacy_write():
        payloads, flags = [], []
        for path, data, validated in updates:
            legacy_path = legacy_root / path.name
            parent = legacy_path.parent.resolve()
            if not parent.exists() or not parent.is_dir():
                continue
            payloads.append((legacy_path.stem, legacy_path.name, data))
            flags.append((legacy_path.name, validated))
        detection_db.init_db(str(legacy_db))
        detection_db.upsert_detections_bulk(str(legacy_db), payloads)
        detection_db.upsert_validation_bulk(str(legacy_db), flags)

    legacy_connections, legacy_time = _count_connections(legacy_write)
    return {
        "baseline_connections": legacy_connections,
        "optimized_connections": batch_connections,
        "baseline_ms": round(legacy_time * 1000, 3),
        "optimized_ms": round(batch_time * 1000, 3),
        "output_equal": _fingerprint(batch_db) == _fingerprint(legacy_db),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=[1000, 10000])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(*args.sizes, args.repeats) < 1:
        parser.error("sizes and repeats must be positive")
    reports = []
    for count in args.sizes:
        with tempfile.TemporaryDirectory(prefix="neri-p1-bench-") as temp_dir:
            root = Path(temp_dir)
            preview = _benchmark_preview(root / "preview", count, args.repeats)
            learning_root = root / "learning"
            learning_root.mkdir()
            reconcile = _benchmark_learning_reconcile(
                learning_root, count, args.repeats,
            )
            feedback = _benchmark_feedback_prefetch(
                learning_root, count, args.repeats,
            )
            trials = []
            for trial in range(args.repeats):
                writes_root = root / f"writes-{trial}"
                writes_root.mkdir()
                trials.append(_benchmark_validation_writes(writes_root, count))
            writes = trials[0].copy()
            for key in ("baseline_ms", "optimized_ms"):
                writes[key] = statistics.median(t[key] for t in trials)
            writes["output_equal"] = all(t["output_equal"] for t in trials)
            report = {
                "rows": count,
                "preview_targeted": preview["preview_targeted"],
                "learning_reconcile_prefetch": reconcile,
                "learning_feedback_prefetch": feedback,
                "validation_writes": writes,
            }
            if not all(step["output_equal"] for step in report.values() if isinstance(step, dict)):
                raise AssertionError(report)
            reports.append(report)
    print(json.dumps(dict(python=platform.python_version(), sqlite=sqlite3.sqlite_version,
                          repeats=args.repeats, cases=reports), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
