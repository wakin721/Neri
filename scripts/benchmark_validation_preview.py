"""Compare a read-only camera preview with caching disabled and enabled.

Each mode starts with a separate empty state directory. The OS page cache
is intentionally left alone. Timings include response encoding, not Flutter.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CACHE_LIMITS_MB = {"baseline": 0, "optimized": 512}


class Progress:
    def __init__(self) -> None:
        self.stages: dict[str, dict[str, Any]] = {}
        self.active: str | None = None
        self.since = 0.0

    def __call__(self, stage: str, done: Any, total: Any) -> None:
        now = time.perf_counter()
        if stage not in self.stages:
            self.stages[stage] = {"seconds": 0.0, "done": 0, "total": 0}
        if self.active is None:
            self.active, self.since = stage, now
        elif stage != self.active:
            self.stages[self.active]["seconds"] += now - self.since
            self.active, self.since = stage, now
        self.stages[stage]["done"] = int(done)
        self.stages[stage]["total"] = int(total)

    def finish(self, ended_at: float) -> dict[str, dict[str, Any]]:
        if self.active is not None:
            self.stages[self.active]["seconds"] += ended_at - self.since
        for record in self.stages.values():
            record["seconds"] = round(record["seconds"], 6)
        return self.stages


def _storage(state_dir: Path, index_dir: Path) -> dict[str, int]:
    indexes = list(index_dir.glob("*.nvi"))
    return {
        "preview_index_files": len(indexes),
        "preview_index_bytes": sum(p.stat().st_size for p in indexes),
        "state_files": sum(len(names) for _, _, names in os.walk(state_dir)),
    }


def _force_read_only_sqlite(input_root: Path) -> None:
    import sqlite3

    original_connect = sqlite3.connect

    def connect(database: Any, *args: Any, **kwargs: Any) -> Any:
        raw = os.fspath(database) if isinstance(database, (str, os.PathLike)) else ""
        if not kwargs.get("uri") and raw and not raw.startswith("file:"):
            candidate = Path(raw).expanduser().resolve()
            if candidate.is_relative_to(input_root) and candidate != input_root:
                database = candidate.as_uri() + "?mode=ro"
                kwargs["uri"] = True
        return original_connect(database, *args, **kwargs)

    sqlite3.connect = connect


def _same(first: dict[str, Any], other: dict[str, Any]) -> bool:
    keys = ("sha256", "response_bytes", "content")
    return all(first[key] == other[key] for key in keys)


def _run_once(builder: Any, input_dir: Path, adapter: Any) -> dict[str, Any]:
    progress = Progress()
    started = time.perf_counter()
    items = builder(str(input_dir), include_cached=True, defer_false_positives=True,
                    compact_detection_data=True, progress=progress)
    built = time.perf_counter()
    stages = progress.finish(built)
    serialize_started = time.perf_counter()
    payload = adapter.dump_json(items)
    serialized = time.perf_counter()
    response_sha256 = hashlib.sha256(payload).hexdigest()
    response_bytes = len(payload)
    del payload
    content = {
        "items": len(items),
        "boxes": sum(len(item.detection_boxes) for item in items),
        "validated": sum(item.validated is True for item in items),
    }
    del items
    gc.collect()
    return {
        "build_seconds": round(built - started, 6),
        "serialize_seconds": round(serialized - serialize_started, 6),
        "total_seconds": round(serialized - started, 6),
        "response_bytes": response_bytes, "sha256": response_sha256, "content": content,
        "stages": stages,
    }


def _run_mode(mode: str, input_dir: Path, dirs: tuple[Path, Path, Path],
              original_cwd: Path, adapter: Any, builder: Any, cache: Any) -> dict[str, Any]:
    state_dir, index_dir, working_dir = dirs
    os.environ["NERI_DINO_STATE_DIR"] = str(state_dir)
    os.environ["NERI_PREVIEW_INDEX_DIR"] = str(index_dir)
    os.chdir(working_dir)
    requested_mb = CACHE_LIMITS_MB[mode]
    try:
        cache.configure({"preview_cache_max_mb": requested_mb})
        cache.clear()
        runs: dict[str, dict[str, Any]] = {}
        for label in ("first", "in_process_repeat"):
            runs[label] = _run_once(builder, input_dir, adapter)
            runs[label]["storage"] = _storage(state_dir, index_dir)
        cache.clear()
        after_clear = _storage(state_dir, index_dir)
        runs["after_memory_clear"] = _run_once(builder, input_dir, adapter)
        runs["after_memory_clear"]["storage"] = _storage(state_dir, index_dir)
    finally:
        cache.clear()
        os.chdir(original_cwd)
        gc.collect()
    return {
        "cache_enabled": bool(cache.enabled()),
        "memory_limit_mb": round(getattr(cache, "_limit_bytes", 0) / 1024**2, 3),
        "disk_limit_mb": round(getattr(cache, "_disk_limit", 0) / 1024**2, 3),
        "storage_after_memory_clear": after_clear,
        "runs": runs,
        "consistent": {
            "in_process_repeat": _same(runs["first"], runs["in_process_repeat"]),
            "after_memory_clear": _same(runs["first"], runs["after_memory_clear"]),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--optimized-only", action="store_true")
    args = parser.parse_args(argv)
    if args.baseline_only and args.optimized_only:
        parser.error("--baseline-only and --optimized-only cannot be combined")
    input_dir = args.input_dir.expanduser().resolve()
    if not input_dir.is_dir():
        parser.error(f"input_dir is not a directory: {input_dir}")
    modes = ("baseline",) if args.baseline_only else (
        ("optimized",) if args.optimized_only else ("baseline", "optimized")
    )
    original_cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="neri-preview-benchmark-") as temp_root:
        workspace = Path(temp_root).resolve()
        if workspace.is_relative_to(input_dir):
            parser.error("Choose a temporary directory outside the camera")
        mode_dirs = {}
        for mode in modes:
            dirs = tuple(workspace / mode / name for name in ("state", "preview_index", "cwd"))
            for directory in dirs:
                directory.mkdir(parents=True, exist_ok=True)
            mode_dirs[mode] = dirs
        os.environ["NERI_DINO_STATE_DIR"] = str(mode_dirs[modes[0]][0])
        os.environ["NERI_PREVIEW_INDEX_DIR"] = str(mode_dirs[modes[0]][1])
        from pydantic import TypeAdapter

        from system.backend import job_manager, preview_row_cache
        from system.backend.models import DetectionItem
        from system.backend.preview_fast import make_preview_media_items

        _force_read_only_sqlite(input_dir)
        adapter = TypeAdapter(list[DetectionItem])
        builder = make_preview_media_items(job_manager)
        results = {
            mode: _run_mode(mode, input_dir, mode_dirs[mode], original_cwd,
                            adapter, builder, preview_row_cache)
            for mode in modes
        }
    all_runs = [run for result in results.values() for run in result["runs"].values()]
    report = {
        "input_directory": str(input_dir),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "isolation": {
            "temporary_environment": ["NERI_DINO_STATE_DIR", "NERI_PREVIEW_INDEX_DIR"],
            "temporary_working_directory": True,
            "input_sqlite_mode": "ro",
        },
        "scan": {
            "factory": "make_preview_media_items(job_manager)",
            "include_cached": True, "defer_false_positives": True,
            "compact_detection_data": True,
            "response_serializer": "pydantic.TypeAdapter(list[DetectionItem]).dump_json",
            "cache_limits_mb": CACHE_LIMITS_MB,
        },
        "modes": results,
        "comparison": {"all_runs_equal": all(_same(all_runs[0], run) for run in all_runs[1:])},
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["comparison"]["all_runs_equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
