"""Transport and SQLite accounting shared by the standalone Neri services."""
from __future__ import annotations

from contextlib import closing, contextmanager
import json
import sqlite3
import urllib.request


class OpenListError(RuntimeError):
    pass


def openlist_call(config, endpoint, body, *, headers=None, missing_ok=False, opener=None):
    request = urllib.request.Request(
        config.openlist_url.rstrip("/") + "/api/fs/" + endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": config.openlist_token,
                 "Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    open_request = opener.open if opener is not None else urllib.request.urlopen
    limit = 1024 * 1024
    try:
        with open_request(request, timeout=30) as response:
            raw = response.read(limit + 1)
    except OSError as exc:
        raise OpenListError("drive_unavailable") from exc
    if len(raw) > limit:
        raise OpenListError("drive_response_too_large")
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise OpenListError("invalid_drive_response") from exc
    if not isinstance(payload, dict):
        raise OpenListError("invalid_drive_response")
    if payload.get("code") != 200:
        message = str(payload.get("message", "")).lower()
        if missing_ok and ("not found" in message or "不存在" in message):
            return None
        raise OpenListError("drive_operation_failed")
    return payload.get("data")


@contextmanager
def write_transaction(path, *, timeout=5):
    with closing(sqlite3.connect(path, timeout=timeout)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN IMMEDIATE")
        yield db


class BudgetCounter:
    """Static schema adapter. Related reservations share one write transaction."""

    def __init__(self, table, keys, value):
        columns = ", ".join((*keys, value))
        slots = ", ".join("?" for _ in (*keys, value))
        self.statement = (
            f"INSERT INTO {table} ({columns}) VALUES ({slots}) "
            f"ON CONFLICT({', '.join(keys)}) DO UPDATE SET {value}={value}+excluded.{value} "
            f"WHERE {value} <= ?"
        )

    def reserve(self, db, keys, amount, limit, error):
        if amount < 0 or amount > limit:
            raise error
        changed = db.execute(self.statement, (*keys, amount, limit - amount))
        if changed.rowcount != 1:
            raise error
