from __future__ import annotations

import hashlib
import json
import sqlite3
import unicodedata
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .storage import RemoteEntry

ROOT = "/Neri_Data/Model"
DINO_ROOT = ROOT + "/DINOv3"


class ManifestError(RuntimeError):
    pass


@dataclass(frozen=True)
class ManifestEntry:
    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class ManifestSnapshot:
    manifest_id: str
    files: tuple[ManifestEntry, ...]


def _allowed(folder: str, name: str) -> bool:
    suffix = Path(name).suffix.lower()
    if folder == "detect":
        lowered = name.lower()
        return suffix in {".pt", ".tflite", ".litert"} or lowered.endswith(
            (".labels.txt", ".labels.json")
        )
    if folder == "cls":
        return suffix in {".pt", ".onnx", ".engine"}
    return False


def _snapshot(files: tuple[ManifestEntry, ...]) -> ManifestSnapshot:
    payload = json.dumps(
        [[item.path, item.size, item.sha256] for item in files],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return ManifestSnapshot(hashlib.sha256(payload).hexdigest(), files)


class ManifestBuilder:
    def __init__(self, state_dir: Path, store):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.store = store
        self.db_path = self.state_dir / "model_distribution.sqlite3"
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS hash_cache(
                    path TEXT PRIMARY KEY,
                    size INTEGER NOT NULL,
                    modified TEXT,
                    sha256 TEXT NOT NULL
                )"""
            )

    def _hash_remote(self, logical: str, remote: str, entry: RemoteEntry) -> str:
        if entry.modified:
            with closing(sqlite3.connect(self.db_path)) as db:
                row = db.execute(
                    "SELECT size,modified,sha256 FROM hash_cache WHERE path=?",
                    (logical,),
                ).fetchone()
            if row and row[0] == entry.size and row[1] == entry.modified:
                return row[2]
        digest = hashlib.sha256()
        link = self.store.resolve_link(remote)
        received = 0
        for chunk in self.store.iter_bytes(link):
            received += len(chunk)
            if received > entry.size:
                raise ManifestError("drive_stream_size_mismatch")
            digest.update(chunk)
        if received != entry.size:
            raise ManifestError("drive_stream_size_mismatch")
        value = digest.hexdigest()
        if entry.modified:
            with closing(sqlite3.connect(self.db_path)) as db, db:
                db.execute(
                    "INSERT INTO hash_cache(path,size,modified,sha256) VALUES(?,?,?,?) "
                    "ON CONFLICT(path) DO UPDATE SET size=excluded.size,modified=excluded.modified,sha256=excluded.sha256",
                    (logical, entry.size, entry.modified, value),
                )
        return value

    @staticmethod
    def _deduplicate(candidates):
        seen: set[str] = set()
        normalized = []
        for logical, remote, entry in candidates:
            key = unicodedata.normalize("NFC", logical).casefold()
            if key in seen:
                raise ManifestError("duplicate_model_path")
            seen.add(key)
            normalized.append((logical, remote, entry))
        return normalized

    def build(self) -> ManifestSnapshot:
        candidates = []
        for folder in ("detect", "cls"):
            remote_dir = f"{ROOT}/{folder}"
            for entry in self.store.list_dir(remote_dir):
                if entry.is_dir or not _allowed(folder, entry.name):
                    continue
                candidates.append(
                    (f"{folder}/{entry.name}", f"{remote_dir}/{entry.name}", entry)
                )
        tracker = self.store.stat(f"{ROOT}/tracker.yaml")
        if tracker is not None and not tracker.is_dir:
            candidates.append(("tracker.yaml", f"{ROOT}/tracker.yaml", tracker))
        normalized = self._deduplicate(candidates)
        files = tuple(
            ManifestEntry(
                logical,
                entry.size,
                self._hash_remote(logical, remote, entry),
            )
            for logical, remote, entry in sorted(normalized, key=lambda item: item[0])
        )
        return _snapshot(files)


class DinoV3ManifestBuilder(ManifestBuilder):
    """Build a byte-exact recursive manifest for /Neri_Data/Model/DINOv3."""

    component = "DINOv3"

    @staticmethod
    def _safe_name(name: str) -> bool:
        return (
            isinstance(name, str)
            and bool(name)
            and name not in {".", ".."}
            and "/" not in name
            and "\\" not in name
            and "\x00" not in name
        )

    def _walk(self, remote_dir: str, logical_dir: str, candidates) -> None:
        for entry in self.store.list_dir(remote_dir):
            if not self._safe_name(entry.name):
                raise ManifestError(f"invalid_{self.component.lower()}_path")
            if self.component == 'DINOv3' and logical_dir == 'DINOv3' and entry.name in {'cpu', 'current'}:
                continue
            remote = f"{remote_dir}/{entry.name}"
            logical = f"{logical_dir}/{entry.name}"
            if entry.is_dir:
                self._walk(remote, logical, candidates)
            else:
                candidates.append((logical, remote, entry))

    def build(self) -> ManifestSnapshot:
        candidates = []
        self._walk(f"{ROOT}/{self.component}", self.component, candidates)
        normalized = self._deduplicate(candidates)
        files = tuple(
            ManifestEntry(
                logical,
                entry.size,
                self._hash_remote(logical, remote, entry),
            )
            for logical, remote, entry in sorted(normalized, key=lambda item: item[0])
        )
        return _snapshot(files)


class DinoV2ManifestBuilder(DinoV3ManifestBuilder):
    """The legacy component retains its separate directory and identity."""

    component = "DINOv2"


class DinoV3CpuManifestBuilder(DinoV3ManifestBuilder):
    component = "DINOv3/cpu"


class CurrentClassifierManifestBuilder(DinoV3ManifestBuilder):
    def __init__(self, state_dir, store, runtime):
        if runtime not in ("cpu", "gpu"):
            raise ManifestError("invalid_runtime")
        super().__init__(state_dir, store)
        self.component = f"DINOv3/current/{runtime}"
