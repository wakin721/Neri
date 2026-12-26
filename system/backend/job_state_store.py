"""Transactional job checkpoints that append only newly completed results."""
from __future__ import annotations

import json
import logging
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3
import threading
import time

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _SavedJob:
    job: object
    request: object
    results: list | tuple | None
    result_count: int


class JobStateStore:
    def __init__(self, legacy_path: Path):
        self.path = legacy_path.with_suffix(".sqlite3")
        self._saved: dict[str, _SavedJob] = {}
        self._hydrated: dict[str, tuple[list, int]] = {}
        self._hydrated_lock = threading.Lock()

    def load(self, *, include_results: bool = True):
        if not self.path.exists():
            return None
        with closing(sqlite3.connect(self.path)) as conn:
            conn.execute("BEGIN")
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
            if "metadata" not in tables or not conn.execute(
                "SELECT 1 FROM metadata WHERE key='initialized' AND value='1'"
            ).fetchone():
                return None
            jobs = {}
            requests = {}
            for job_id, payload, request in conn.execute("SELECT id,payload,request FROM jobs"):
                jobs[job_id] = json.loads(payload)
                jobs[job_id]["results"] = []
                if request is not None:
                    requests[job_id] = json.loads(request)
            if include_results:
                for job_id, payload in conn.execute(
                    "SELECT job_id,payload FROM results ORDER BY job_id,position"
                ):
                    jobs[job_id]["results"].append(json.loads(payload))
        return {"jobs": jobs, "requests": requests}

    def load_results(self, job_id: str):
        """Read only the selected task, using the existing primary-key index."""
        with closing(sqlite3.connect(self.path)) as conn:
            return [json.loads(row[0]) for row in conn.execute(
                "SELECT payload FROM results WHERE job_id=? ORDER BY position", (job_id,)
            )]

    def remember_results(self, job_id, results):
        # Loading result rows establishes a baseline for those rows only.
        with self._hydrated_lock:
            self._hydrated[job_id] = results, len(results)

    def can_dehydrate_results(self, job_id: str, results: list) -> bool:
        with self._hydrated_lock:
            hydrated = self._hydrated.get(job_id)
            if hydrated is not None and hydrated[0] is results:
                return True
            saved = self._saved.get(job_id)
            return bool(
                saved is not None
                and saved.results is results
                and saved.result_count == len(results)
            )

    def forget_results(self, job_id: str) -> None:
        with self._hydrated_lock:
            self._hydrated.pop(job_id, None)
            saved = self._saved.get(job_id)
            if saved is not None and saved.results is not None:
                self._saved[job_id] = _SavedJob(saved.job, saved.request, None, 0)

    @staticmethod
    def capture(jobs, requests, *, unloaded_job_ids=frozenset(), append_only_result_lists=False):
        saved = {}
        for key, job in jobs.items():
            results = None
            if key not in unloaded_job_ids:
                # The manager owns the list, appends under its lock, and replaces
                # it for corrections. Store the prefix length at capture time.
                results = job.results if append_only_result_lists else tuple(job.results)
            saved[key] = _SavedJob(job, requests.get(key), results, len(results) if results is not None else 0)
        return saved

    def remember(self, jobs, requests, *, unloaded_job_ids=frozenset()):
        self._saved = self.capture(jobs, requests, unloaded_job_ids=unloaded_job_ids)

    def load_inputs(self, job_id: str, input_key: str):
        """Load a completed discovery snapshot without traversing source media."""
        if not self.path.exists():
            return None
        with closing(sqlite3.connect(self.path)) as conn:
            if not conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='job_inputs'"
            ).fetchone():
                return None
            row = conn.execute(
                "SELECT root,paths FROM job_inputs WHERE job_id=? AND input_key=?",
                (job_id, input_key),
            ).fetchone()
        if row is None:
            return None
        paths = json.loads(row[1])
        if not isinstance(row[0], str) or not row[0] or not isinstance(paths, list) or not paths or not all(
            isinstance(path, str) and path for path in paths
        ):
            raise ValueError("Invalid cached job input snapshot")
        return Path(row[0]), [Path(path) for path in paths]

    def save_inputs(self, job_id: str, input_key: str, root: Path, paths: list[Path]):
        with closing(sqlite3.connect(self.path)) as conn:
            conn.execute("PRAGMA foreign_keys=ON")
            with conn:
                conn.execute(
                    "INSERT INTO job_inputs(job_id,input_key,root,paths) VALUES(?,?,?,?) "
                    "ON CONFLICT(job_id) DO UPDATE SET "
                    "input_key=excluded.input_key,root=excluded.root,paths=excluded.paths",
                    (job_id, input_key, str(root), json.dumps([str(path) for path in paths], ensure_ascii=False)),
                )

    @staticmethod
    def _initialize_schema(conn):
        if conn.execute("PRAGMA user_version").fetchone()[0] >= 1:
            return
        conn.execute("PRAGMA journal_mode=WAL").fetchone()
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("PRAGMA user_version").fetchone()[0] >= 1:
                return
            conn.execute("CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT)")
            conn.execute("CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY,payload TEXT NOT NULL,request TEXT)")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS results("
                "job_id TEXT REFERENCES jobs(id) ON DELETE CASCADE,position INTEGER,payload TEXT NOT NULL,"
                "PRIMARY KEY(job_id,position))"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS job_inputs("
                "job_id TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,"
                "input_key TEXT NOT NULL,root TEXT NOT NULL,paths TEXT NOT NULL)"
            )
            conn.execute("PRAGMA user_version=1")

    def save(self, jobs, requests, *, unloaded_job_ids=frozenset(), append_only_result_lists=False):
        self.save_snapshot(self.capture(
            jobs, requests, unloaded_job_ids=unloaded_job_ids,
            append_only_result_lists=append_only_result_lists,
        ))

    def save_snapshot(self, snapshot):
        started = time.perf_counter()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=5)
        try:
            conn.execute("PRAGMA foreign_keys=ON")
            self._initialize_schema(conn)
            with self._hydrated_lock:
                hydrated = self._hydrated.copy()
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                # Also remove persisted rows after a clear/restart, when _saved can be empty.
                persisted_ids = {row[0] for row in conn.execute("SELECT id FROM jobs")}
                for key in persisted_ids - snapshot.keys():
                    conn.execute("DELETE FROM jobs WHERE id=?", (key,))
                for key, current in snapshot.items():
                    previous = self._saved.get(key) if key in persisted_ids else None
                    if previous is None or previous.job is not current.job or previous.request is not current.request:
                        payload = current.job.model_dump(mode="json", exclude={"results", "active"})
                        payload["active"] = False
                        request = current.request
                        conn.execute(
                            "INSERT INTO jobs VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET "
                            "payload=excluded.payload,request=excluded.request",
                            (key, json.dumps(payload, ensure_ascii=False),
                             json.dumps(request.model_dump(mode="json"), ensure_ascii=False) if request else None),
                        )
                    # A summary's empty results are a placeholder, never a
                    # request to delete the task's persisted result rows.
                    results = current.results
                    if results is None:
                        continue
                    if previous is not None and previous.results is not None:
                        old_results, old_count = previous.results, previous.result_count
                    else:
                        old_results, old_count = hydrated.get(key, ((), 0)) if key in persisted_ids else ((), 0)
                    start = old_count if old_results is results else 0
                    if old_results is results and old_count == current.result_count:
                        continue
                    # Corrections replace only their own positions. Finalization
                    # may replace every object, but must not delete/rebuild the
                    # task's result tree or rewrite byte-identical payloads.
                    conn.executemany(
                        "INSERT INTO results VALUES(?,?,?) "
                        "ON CONFLICT(job_id,position) DO UPDATE SET payload=excluded.payload "
                        "WHERE results.payload<>excluded.payload",
                        ((key, index, results[index].model_dump_json())
                         for index in range(start, current.result_count)
                         if index >= old_count or old_results[index] is not results[index]),
                    )
                    if previous is None or current.result_count < old_count:
                        conn.execute("DELETE FROM results WHERE job_id=? AND position>=?", (key, current.result_count))
                conn.execute("INSERT OR REPLACE INTO metadata VALUES('initialized','1')")
            # Advance the in-memory baseline only after a successful commit.
            with self._hydrated_lock:
                self._saved = snapshot
                for key in hydrated:
                    if key not in snapshot or snapshot[key].results is not None:
                        self._hydrated.pop(key, None)
        finally:
            conn.close()
            logger.info("Job state checkpoint timing: elapsed=%.3fs", time.perf_counter() - started)
