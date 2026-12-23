from __future__ import annotations

import hashlib
import os
import threading
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Mapping

from .client import DownloadedFile, StaleManifestError
from .layout import ModelLayout
from .protocol import ModelManifestEntry
from .state import SyncState, VerifiedFileState, load_state, save_state

SyncPhase = Literal['idle', 'checking', 'downloading', 'completed', 'failed']
MAX_MANIFEST_REFRESHES = 2


@dataclass(frozen=True)
class ModelSyncStatus:
    state: SyncPhase = 'idle'
    run_id: str | None = None
    current_file: str | None = None
    total_files: int = 0
    completed_files: int = 0
    received_bytes: int = 0
    total_bytes: int | None = None
    last_successful_sync: str | None = None
    manifest_id: str | None = None
    error: str | None = None
    cloud_detect_count: int | None = None
    cloud_cls_count: int | None = None


class ModelSyncManager:
    def __init__(self, layout: ModelLayout, client):
        self.layout = layout
        self.client = client
        self._lock = threading.RLock()
        previous = load_state(layout.state_file)
        self._status = ModelSyncStatus(
            last_successful_sync=previous.last_successful_sync,
            manifest_id=previous.manifest_id,
        )
        self._worker: threading.Thread | None = None

    def status(self) -> ModelSyncStatus:
        with self._lock:
            return self._status

    def start(self) -> ModelSyncStatus:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return self._status
            run_id = uuid.uuid4().hex
            self._status = replace(self._status, state='checking', run_id=run_id, error=None)
            self._worker = threading.Thread(target=self._run_guarded, name='neri-model-sync', daemon=True)
            self._worker.start()
            return self._status

    def _run_guarded(self):
        try:
            self._sync_once()
        except Exception as exc:
            with self._lock:
                self._status = replace(self._status, state='failed', error=str(exc)[:300])

    def sync_once_for_test(self) -> ModelSyncStatus:
        with self._lock:
            self._status = replace(self._status, state='checking', run_id=uuid.uuid4().hex, error=None)
        self._run_guarded()
        return self.status()

    def _target(self, entry: ModelManifestEntry) -> Path:
        if entry.path == 'tracker.yaml':
            target = self.layout.tracker
            parent = self.layout.root
        elif entry.path.startswith('detect/'):
            target = self.layout.detect_sync / entry.path.split('/', 1)[1]
            parent = self.layout.detect_sync
        elif entry.path.startswith('cls/'):
            target = self.layout.cls_sync / entry.path.split('/', 1)[1]
            parent = self.layout.cls_sync
        else:
            raise ValueError('invalid_model_path')
        resolved_parent = parent.resolve()
        resolved_target = target.resolve()
        if resolved_target != resolved_parent and resolved_parent not in resolved_target.parents:
            raise ValueError('model_path_escape')
        return target

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with open(path, 'rb') as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _snapshot(target: Path, entry: ModelManifestEntry) -> VerifiedFileState:
        # Keep path- and handle-based ctime semantics consistent on Windows.
        with target.open('rb') as handle:
            return VerifiedFileState.from_stat(os.fstat(handle.fileno()), entry.sha256)

    def _verified_target(
        self, target: Path, entry: ModelManifestEntry, cached: VerifiedFileState | None,
    ) -> VerifiedFileState | None:
        try:
            current = self._snapshot(target, entry)
        except FileNotFoundError:
            return None
        if current.size != entry.size:
            return None
        # Old records and filesystems without stable IDs need a fresh digest.
        if current.file_id and cached == current:
            return current
        if self._sha256(target) != entry.sha256:
            return None
        if current != self._snapshot(target, entry):
            raise ValueError('model_changed_during_verification')
        return current

    def _progress(self, logical: str, received: int, total: int | None):
        with self._lock:
            self._status = replace(
                self._status,
                state='downloading',
                current_file=logical,
                received_bytes=received,
                total_bytes=total,
            )

    def _download_candidate(
        self, url: str, headers: Mapping[str, str], part: Path, entry: ModelManifestEntry,
    ) -> VerifiedFileState:
        downloaded = self.client.download_to(
            url, headers, part,
            lambda got, total: self._progress(entry.path, got, total),
        )
        # Match download_to's handle-based timestamps. On Windows a path
        # stat can report a different ctime for the same unchanged file.
        with open(part, 'rb') as handle:
            stat = os.fstat(handle.fileno())
        if stat.st_size != entry.size:
            raise ValueError('download_integrity_mismatch')
        if isinstance(downloaded, DownloadedFile):
            if downloaded.size != entry.size or downloaded.sha256 != entry.sha256:
                raise ValueError('download_integrity_mismatch')
            written = downloaded.stat
            if (os.path.samestat(stat, written)
                    and stat.st_size == written.st_size
                    and stat.st_mtime_ns == written.st_mtime_ns
                    and stat.st_ctime_ns == written.st_ctime_ns):
                return VerifiedFileState.from_stat(stat, entry.sha256)
        # Verify the on-disk candidate if the stream digest cannot be tied to it.
        verified = VerifiedFileState.from_stat(stat, entry.sha256)
        if self._sha256(part) != entry.sha256 or self._snapshot(part, entry) != verified:
            raise ValueError('download_integrity_mismatch')
        return verified

    def _download_entry(self, manifest_id: str, entry: ModelManifestEntry, target: Path) -> VerifiedFileState:
        capability = self.client.request_download(manifest_id, entry)
        part = Path(str(target) + '.part')
        part.parent.mkdir(parents=True, exist_ok=True)
        try:
            part.unlink(missing_ok=True)
            direct_error = None
            if capability.direct_url:
                try:
                    candidate = self._download_candidate(
                        capability.direct_url, capability.direct_headers, part, entry,
                    )
                except Exception as exc:
                    direct_error = exc
                    part.unlink(missing_ok=True)
            else:
                direct_error = RuntimeError('direct_unavailable')

            if direct_error is not None:
                proxy_url = self.client.proxy_url(capability.proxy_token)
                candidate = self._download_candidate(proxy_url, {}, part, entry)

            if self._snapshot(part, entry) != candidate:
                raise ValueError('download_candidate_changed')
            os.replace(part, target)
            installed = self._snapshot(target, entry)
            # A rename can update ctime. Only carry a verified digest across
            # the rename if the file itself and its content stamp survived.
            if replace(candidate, change_ns=installed.change_ns) != installed:
                raise ValueError('download_target_changed')
            if not candidate.file_id and self._verified_target(target, entry, None) != installed:
                raise ValueError('download_integrity_mismatch')
            return installed
        finally:
            part.unlink(missing_ok=True)

    def _cleanup_parts(self):
        for directory in (self.layout.detect_sync, self.layout.cls_sync, self.layout.root):
            if not directory.is_dir():
                continue
            for path in directory.glob('*.part'):
                try:
                    path.unlink()
                except OSError:
                    pass

    def _delete_stale(self, wanted: set[str]):
        for prefix, directory in (('detect/', self.layout.detect_sync), ('cls/', self.layout.cls_sync)):
            if not directory.is_dir():
                continue
            for path in directory.iterdir():
                if path.name == '.gitkeep' or path.name.endswith('.part') or not path.is_file():
                    continue
                logical = prefix + path.name
                if logical not in wanted:
                    path.unlink()

    def _sync_once(self):
        self._cleanup_parts()
        manifest = self.client.fetch_manifest()
        refreshes = 0
        while True:
            detect_count = sum(1 for entry in manifest.files if entry.path.startswith('detect/'))
            cls_count = sum(1 for entry in manifest.files if entry.path.startswith('cls/'))
            previous = load_state(self.layout.state_file)
            cached_files = previous.normalized_files()
            required: list[tuple[ModelManifestEntry, Path]] = []
            verified: dict[str, VerifiedFileState] = {}
            for entry in manifest.files:
                target = self._target(entry)
                current = self._verified_target(
                    target, entry, cached_files.get(entry.path)
                )
                if current is None:
                    required.append((entry, target))
                else:
                    verified[entry.path] = current

            with self._lock:
                self._status = replace(
                    self._status,
                    state='checking' if not required else 'downloading',
                    total_files=len(required),
                    completed_files=0,
                    current_file=None,
                    received_bytes=0,
                    total_bytes=None,
                    cloud_detect_count=detect_count,
                    cloud_cls_count=cls_count,
                    manifest_id=manifest.manifest_id,
                )

            failures: list[str] = []
            stale_manifest = False
            integrity_failure: str | None = None
            for entry, target in required:
                try:
                    verified[entry.path] = self._download_entry(
                        manifest.manifest_id, entry, target
                    )
                    with self._lock:
                        self._status = replace(
                            self._status,
                            completed_files=self._status.completed_files + 1,
                        )
                except StaleManifestError:
                    stale_manifest = True
                    break
                except ValueError as exc:
                    if str(exc) != 'download_integrity_mismatch':
                        failures.append(entry.path)
                        continue
                    if refreshes >= MAX_MANIFEST_REFRESHES:
                        failures.append(entry.path)
                        continue
                    integrity_failure = entry.path
                    break
                except Exception:
                    failures.append(entry.path)

            if stale_manifest:
                if refreshes >= MAX_MANIFEST_REFRESHES:
                    raise StaleManifestError('stale_manifest')
                refreshes += 1
                manifest = self.client.fetch_manifest()
                continue
            if integrity_failure is not None:
                refreshed = self.client.fetch_manifest()
                if refreshed.manifest_id == manifest.manifest_id:
                    failures.append(integrity_failure)
                else:
                    refreshes += 1
                    manifest = refreshed
                    continue

            if failures:
                with self._lock:
                    self._status = replace(
                        self._status,
                        state='failed',
                        error='同步失败: ' + ', '.join(failures),
                        current_file=None,
                    )
                return

            # Never bind an earlier digest to a later replacement or prune the
            # previous installation if a file changed while other downloads ran.
            for entry in manifest.files:
                if self._snapshot(self._target(entry), entry) != verified[entry.path]:
                    raise ValueError('model_changed_during_sync')
            self._delete_stale(set(verified))
            now = datetime.now(timezone.utc).isoformat()
            save_state(
                self.layout.state_file,
                SyncState(now, manifest.manifest_id, verified),
            )
            with self._lock:
                self._status = replace(
                    self._status,
                    state='completed',
                    current_file=None,
                    received_bytes=0,
                    total_bytes=None,
                    last_successful_sync=now,
                    manifest_id=manifest.manifest_id,
                    error=None,
                )
            return
