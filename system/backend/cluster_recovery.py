"""Durable recovery intents for cluster review writes spanning camera databases."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import secrets
import sqlite3
import time
from typing import Any, Mapping


@dataclass(frozen=True)
class RecoveryIntentRef:
    operation_id: str
    token: str


class ClusterRecoveryJournal:
    @staticmethod
    def has_pending(path: Path) -> bool:
        """Avoid creating state or opening the learning write lock on clean startup."""
        if not path.is_file():
            return False
        # Open read-write without creating so SQLite can roll back a hot journal
        # left by a crash during schema creation or an earlier intent commit.
        with closing(
            sqlite3.connect(
                path.resolve().as_uri() + "?mode=rw",
                uri=True,
                timeout=30,
            )
        ) as db:
            try:
                return (
                    db.execute("SELECT 1 FROM intents LIMIT 1").fetchone()
                    is not None
                )
            except sqlite3.OperationalError as exc:
                if "no such table" in str(exc).casefold():
                    return False
                raise

    def __init__(self, path: Path):
        self.path = Path(path)
        self._last_token: tuple[str, str] | None = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS intents(
                    operation_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    token TEXT NOT NULL,
                    created REAL NOT NULL
                )
                """
            )
            columns = {
                str(row[1]) for row in db.execute("PRAGMA table_info(intents)")
            }
            if "token" not in columns:
                db.execute("ALTER TABLE intents ADD COLUMN token TEXT")
            db.execute(
                "UPDATE intents SET token=lower(hex(randomblob(16))) "
                "WHERE token IS NULL OR token=''"
            )
            db.commit()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("PRAGMA synchronous=FULL")
        db.row_factory = sqlite3.Row
        return db

    def put(self, operation_id: str, kind: str, payload: Mapping[str, Any]) -> str:
        token = secrets.token_hex(16)
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO intents("
                "operation_id,kind,payload,token,created"
                ") VALUES(?,?,?,?,?)",
                (
                    operation_id,
                    kind,
                    json.dumps(dict(payload), ensure_ascii=False),
                    token,
                    time.time(),
                ),
            )
        self._last_token = (operation_id, token)
        return token

    def last_token(self, operation_id: str) -> str:
        if self._last_token is None or self._last_token[0] != operation_id:
            raise ValueError("批量标注恢复记录缺少版本标识")
        return self._last_token[1]

    def pending(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT operation_id,kind,payload,token FROM intents "
                "ORDER BY created,operation_id"
            ).fetchall()
        result = []
        for row in rows:
            payload = json.loads(row["payload"])
            if not isinstance(payload, dict):
                raise ValueError("批量标注恢复记录损坏")
            result.append(
                {
                    "operation_id": str(row["operation_id"]),
                    "kind": str(row["kind"]),
                    "payload": payload,
                    "token": str(row["token"]),
                }
            )
        return result

    def delete(
        self,
        intent: str | RecoveryIntentRef,
        token: str | None = None,
    ) -> None:
        if isinstance(intent, RecoveryIntentRef):
            operation_id = intent.operation_id
            expected_token = intent.token
        else:
            operation_id = intent
            expected_token = token
        if not expected_token:
            raise ValueError("删除批量标注恢复记录必须提供版本标识")
        with closing(self._connect()) as db, db:
            db.execute(
                "DELETE FROM intents WHERE operation_id=? AND token=?",
                (operation_id, expected_token),
            )
