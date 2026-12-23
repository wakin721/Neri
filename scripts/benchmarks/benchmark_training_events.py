"""Reproducible synthetic benchmark for training trigger-event time reuse."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
import types
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from PIL import Image, __version__ as pillow_version

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from system.backend import job_manager
from system.detection_db import upsert_media_batch
from system.training.events import TriggerEventResolver


def save_camera_photo(path: Path, taken: datetime, *, mtime_ns: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    exif[36867] = taken.strftime("%Y:%m:%d %H:%M:%S")
    Image.new("RGB", (64, 48), "green").save(path, exif=exif)
    os.utime(path, ns=(mtime_ns, mtime_ns))


def build_photos(directory: Path, count: int) -> list[Path]:
    start = datetime(2026, 9, 7, 12, 0, 0)
    paths: list[Path] = []
    for index in range(count):
        event_index, within_event = divmod(index, 4)
        taken = start + timedelta(seconds=event_index * 30 + within_event * 5)
        path = directory / f"{index:05d}.jpg"
        save_camera_photo(
            path,
            taken,
            mtime_ns=1_700_000_000_000_000_000 + index,
        )
        paths.append(path)
    return paths


def populate_desktop_detection_db(directory: Path, paths: list[Path]) -> None:
    payloads = []
    for path in paths:
        item = job_manager._build_metadata_item(path)
        metadata = job_manager._trusted_image_capture_time(path, item)
        if metadata is None:
            raise RuntimeError(f"desktop metadata write did not persist {path.name}")
        metadata = dict(metadata)
        if "source_identity" not in metadata:
            raise RuntimeError(
                f"desktop metadata write did not persist source_identity for {path.name}"
            )
        payloads.append((path.stem, path.name, {"capture_time": metadata}))
    upsert_media_batch(str(directory / "detections.db"), payloads, [])


BASELINE_REVISION = "0c1f0fe0404f17124aabac5cbe384dd0edb18bd1"


def load_head_resolver_class():
    source_name = f"{BASELINE_REVISION}:system/training/events.py"
    try:
        source = subprocess.check_output(
            ["git", "show", source_name],
            cwd=ROOT,
            encoding="utf-8",
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"复测需要含基线提交的 Git 历史，无法读取 {source_name}") from exc
    module = types.ModuleType("system.training._head_events")
    module.__package__ = "system.training"
    exec(compile(source, source_name, "exec"), module.__dict__)
    return module.TriggerEventResolver


def make_head_counting_class(head_resolver):
    class HeadCountingResolver(head_resolver):
        def __init__(self) -> None:
            super().__init__()
            self.exif_calls = 0
            self.db_signature_probes = 0

        def _capture_time(self, path: Path):
            self.exif_calls += 1
            return head_resolver._capture_time(path)

    return HeadCountingResolver


def make_current_counting_class():
    class CurrentCountingResolver(TriggerEventResolver):
        def __init__(self) -> None:
            super().__init__()
            self.exif_calls = 0
            self.db_signature_probes = 0

        def _capture_time(self, path: Path):
            self.exif_calls += 1
            return TriggerEventResolver._capture_time(path)

        def _detection_db_signature(self, db_path: Path):
            self.db_signature_probes += 1
            return super()._detection_db_signature(db_path)

    return CurrentCountingResolver


def key_digest(paths: list[Path], keys: list[str]) -> str:
    payload = json.dumps(
        [(path.name, key) for path, key in zip(paths, keys)],
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def run_trial(
    paths: list[Path],
    resolver_class,
    *,
    folder_key: str,
    batch_mode: bool,
) -> tuple[list[str], dict[str, float | int]]:
    resolver = resolver_class()
    real_connect = sqlite3.connect
    connections = 0
    selects = 0

    def traced_connect(*args, **kwargs):
        nonlocal connections
        connections += 1
        conn = real_connect(*args, **kwargs)

        def trace(statement: str):
            nonlocal selects
            if statement.lstrip().upper().startswith(("SELECT", "WITH")):
                selects += 1

        conn.set_trace_callback(trace)
        return conn

    def resolve_keys() -> list[str]:
        if batch_mode:
            with resolver.batch():
                return [
                    resolver.event_key(path, folder_key=folder_key)
                    for path in paths
                ]
        return [
            resolver.event_key(path, folder_key=folder_key)
            for path in paths
        ]

    with patch.object(sqlite3, "connect", traced_connect):
        started = time.perf_counter()
        keys = resolve_keys()
        cold_ms = (time.perf_counter() - started) * 1000
        cold_exif = resolver.exif_calls
        cold_connections = connections
        cold_selects = selects
        cold_db_probes = resolver.db_signature_probes

        started = time.perf_counter()
        warm_keys = resolve_keys()
        warm_ms = (time.perf_counter() - started) * 1000
        warm_exif = resolver.exif_calls - cold_exif
        warm_connections = connections - cold_connections
        warm_selects = selects - cold_selects
        warm_db_probes = resolver.db_signature_probes - cold_db_probes

    if warm_keys != keys:
        raise RuntimeError("warm trigger-event keys differ from cold keys")
    return keys, {
        "cold_ms": cold_ms,
        "warm_ms": warm_ms,
        "cold_exif_calls": cold_exif,
        "warm_exif_calls": warm_exif,
        "cold_sqlite_connections": cold_connections,
        "warm_sqlite_connections": warm_connections,
        "cold_sqlite_selects": cold_selects,
        "warm_sqlite_selects": warm_selects,
        "cold_db_signature_probes": cold_db_probes,
        "warm_db_signature_probes": warm_db_probes,
    }


def _count_summary(trials: list[dict[str, float | int]], key: str):
    values = [int(trial[key]) for trial in trials]
    return values[0] if len(set(values)) == 1 else values


def summarize_trials(trials: list[dict[str, float | int]]) -> dict:
    return {
        "cold_ms_median": round(statistics.median(t["cold_ms"] for t in trials), 3),
        "warm_ms_median": round(statistics.median(t["warm_ms"] for t in trials), 3),
        "cold": {
            "exif_calls": _count_summary(trials, "cold_exif_calls"),
            "sqlite_connections": _count_summary(trials, "cold_sqlite_connections"),
            "sqlite_selects": _count_summary(trials, "cold_sqlite_selects"),
            "db_signature_probes": _count_summary(trials, "cold_db_signature_probes"),
        },
        "warm": {
            "exif_calls": _count_summary(trials, "warm_exif_calls"),
            "sqlite_connections": _count_summary(trials, "warm_sqlite_connections"),
            "sqlite_selects": _count_summary(trials, "warm_sqlite_selects"),
            "db_signature_probes": _count_summary(trials, "warm_db_signature_probes"),
        },
    }


def _speedup(head_ms: float, other_ms: float) -> float | None:
    return round(head_ms / other_ms, 3) if other_ms else None


def benchmark(count: int, repeats: int, warmup: int = 1) -> dict:
    if count < 1 or repeats < 1 or warmup < 0:
        raise ValueError("images must be positive; repeats must be positive; warmup non-negative")
    folder_key = "synthetic-camera"
    with tempfile.TemporaryDirectory(prefix="neri-training-events-bench-") as tmp:
        folder = Path(tmp) / "camera"
        paths = build_photos(folder, count)
        populate_desktop_detection_db(folder, paths)
        head_resolver = load_head_resolver_class()
        head_counting = make_head_counting_class(head_resolver)
        current_counting = make_current_counting_class()
        implementations = [
            ("head", head_counting, False),
            ("current_batch", current_counting, True),
            ("current_single_call", current_counting, False),
        ]
        trials: dict[str, list[dict[str, float | int]]] = {
            name: [] for name, _, _ in implementations
        }
        truth: list[str] | None = None
        for round_index in range(warmup + repeats):
            order = (
                implementations
                if round_index % 2 == 0
                else list(reversed(implementations))
            )
            for name, resolver_class, batch_mode in order:
                keys, metrics = run_trial(
                    paths,
                    resolver_class,
                    folder_key=folder_key,
                    batch_mode=batch_mode,
                )
                if truth is None:
                    truth = keys
                elif keys != truth:
                    raise AssertionError(f"event keys differ for {name}")
                if round_index >= warmup:
                    trials[name].append(metrics)

        if truth is None:
            raise RuntimeError("benchmark produced no results")
        expected_events = (count + 3) // 4
        if len(set(truth)) != expected_events:
            raise AssertionError(
                f"expected {expected_events} events, got {len(set(truth))}"
            )
        digest = key_digest(paths, truth)
        results = {
            name: {
                **summarize_trials(trials[name]),
                "key_digest": digest,
            }
            for name, _, _ in implementations
        }
        head = results["head"]
        batch = results["current_batch"]
        single = results["current_single_call"]
        return {
            "runtime": {
                "python": platform.python_version(),
                "sqlite": sqlite3.sqlite_version,
                "pillow": pillow_version,
            },
            "baseline": {
                "source": f"{BASELINE_REVISION}:system/training/events.py",
                "loader": f"git show {BASELINE_REVISION}:system/training/events.py",
            },
            "synthetic": {
                "images": count,
                "events": expected_events,
                "repeats": repeats,
                "warmup_rounds": warmup,
                "same_directory_same_data": True,
                "alternating_order": True,
                "images_per_event": 4,
                "within_event_gap_seconds": 5,
                "between_event_gap_seconds": 15,
            },
            "results": results,
            "ratios": {
                "current_batch_cold_vs_head": _speedup(
                    head["cold_ms_median"], batch["cold_ms_median"]
                ),
                "current_batch_warm_vs_head": _speedup(
                    head["warm_ms_median"], batch["warm_ms_median"]
                ),
                "current_single_call_warm_vs_head": _speedup(
                    head["warm_ms_median"], single["warm_ms_median"]
                ),
            },
            "instrumentation": {
                "timing": "excludes setup, patches, and result validation",
                "current_batch_mode": "TriggerEventResolver.batch() around each pass",
                "exif_counter": "lightweight resolver subclass",
                "sql_counter": "sqlite trace callback counting SELECT and WITH",
                "db_probe_counter": "current resolver _detection_db_signature calls",
                "performance_thresholds": None,
            },
            "consistent": True,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.images, args.repeats, args.warmup), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
