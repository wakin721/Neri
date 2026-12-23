from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
from threading import Lock
import time

from .capabilities import CapabilityStore, safe_direct_headers, valid_direct_download_url
from .manifest import (
    CurrentClassifierManifestBuilder,
    DinoV2ManifestBuilder,
    DinoV3CpuManifestBuilder,
    DinoV3ManifestBuilder,
    ManifestBuilder,
    ManifestEntry,
    ManifestSnapshot,
)


class DistributionError(RuntimeError):
    pass


class _ManifestSource:
    """Share overlapping builds and retain the latest published snapshot."""

    def __init__(self, builder: ManifestBuilder, *, ttl_seconds: float = 60, clock=None):
        self._builder = builder
        self._ttl_seconds = max(0.0, float(ttl_seconds))
        self._clock = clock or time.monotonic
        self._lock = Lock()
        self._snapshot: ManifestSnapshot | None = None
        self._expires_at = 0.0
        self._refresh: Future[ManifestSnapshot] | None = None

    def get(self, *, refresh: bool = False) -> ManifestSnapshot:
        with self._lock:
            if (
                not refresh
                and self._snapshot is not None
                and self._clock() < self._expires_at
            ):
                return self._snapshot
            start_refresh = self._refresh is None
            pending = self._refresh
            if pending is None:
                pending = self._refresh = Future()

        if not start_refresh:
            return pending.result()

        try:
            snapshot = self._builder.build()
        except BaseException as exc:
            with self._lock:
                self._refresh = None
                pending.set_exception(exc)
            raise

        with self._lock:
            self._snapshot = snapshot
            self._expires_at = self._clock() + self._ttl_seconds
            self._refresh = None
            pending.set_result(snapshot)
        return snapshot

    def published(self) -> ManifestSnapshot:
        """Return the most recently published snapshot without rebuilding it."""
        with self._lock:
            snapshot = self._snapshot
        if snapshot is None:
            raise DistributionError("stale_manifest")
        return snapshot


class DistributionService:
    def __init__(
        self,
        state_dir: Path,
        store,
        *,
        ttl_seconds: int = 600,
        manifest_ttl_seconds: int = 60,
        current_classifiers=False,
        clock=None,
    ):
        self.store = store
        state_dir = Path(state_dir)
        manifest_clock = clock or time.monotonic
        capability_clock = clock or time.time
        self._models = _ManifestSource(
            ManifestBuilder(state_dir, store),
            ttl_seconds=manifest_ttl_seconds,
            clock=manifest_clock,
        )
        self._dinov3 = {
            "gpu": _ManifestSource(
                DinoV3ManifestBuilder(state_dir, store),
                ttl_seconds=manifest_ttl_seconds,
                clock=manifest_clock,
            ),
            "cpu": _ManifestSource(
                DinoV3CpuManifestBuilder(state_dir, store),
                ttl_seconds=manifest_ttl_seconds,
                clock=manifest_clock,
            ),
        }
        self._classifiers = {
            runtime: _ManifestSource(
                CurrentClassifierManifestBuilder(state_dir, store, runtime),
                ttl_seconds=manifest_ttl_seconds,
                clock=manifest_clock,
            )
            for runtime in ("cpu", "gpu")
        } if current_classifiers else {}
        self._dinov2 = _ManifestSource(
            DinoV2ManifestBuilder(state_dir, store),
            ttl_seconds=manifest_ttl_seconds,
            clock=manifest_clock,
        )
        self.capabilities = CapabilityStore(
            state_dir,
            ttl_seconds=ttl_seconds,
            clock=capability_clock,
        )

    def manifest(self, *, refresh: bool = False) -> ManifestSnapshot:
        return self._models.get(refresh=refresh)

    def dinov3_manifest(self, runtime: str = "gpu", *, refresh: bool = False) -> ManifestSnapshot:
        if runtime not in self._dinov3:
            raise DistributionError("invalid_runtime")
        return self._dinov3[runtime].get(refresh=refresh)

    def dinov2_manifest(self, *, refresh: bool = False) -> ManifestSnapshot:
        return self._dinov2.get(refresh=refresh)

    def _classifier_source(self, runtime: str) -> _ManifestSource:
        if runtime not in self._classifiers:
            raise DistributionError("classifier_release_unavailable")
        return self._classifiers[runtime]

    def classifier_manifest(self, runtime: str, *, refresh: bool = False) -> ManifestSnapshot:
        return self._classifier_source(runtime).get(refresh=refresh)

    @staticmethod
    def _entry_from_snapshot(
        snapshot: ManifestSnapshot,
        manifest_id: str,
        path: str,
        sha256: str,
    ) -> ManifestEntry:
        if snapshot.manifest_id != manifest_id:
            raise DistributionError("stale_manifest")
        for entry in snapshot.files:
            if entry.path == path:
                if entry.sha256 != sha256:
                    raise DistributionError("checksum_mismatch")
                return entry
        raise DistributionError("model_not_in_manifest")

    def _current_entry(self, manifest_id: str, path: str, sha256: str) -> ManifestEntry:
        return self._entry_from_snapshot(
            self._models.published(), manifest_id, path, sha256
        )

    def _current_dinov3_entry(
        self,
        manifest_id: str,
        path: str,
        sha256: str,
    ) -> ManifestEntry:
        if path.startswith("DINOv3/current/"):
            runtime = path.split("/", 3)[2]
            source = self._classifier_source(runtime)
        else:
            runtime = "cpu" if path.startswith("DINOv3/cpu/") else "gpu"
            source = self._dinov3[runtime]
        return self._entry_from_snapshot(
            source.published(), manifest_id, path, sha256
        )

    def _published_entry(self, path: str) -> ManifestEntry:
        if path.startswith("DINOv3/current/"):
            runtime = path.split("/", 3)[2]
            source = self._classifier_source(runtime)
        elif path.startswith("DINOv3/cpu/"):
            source = self._dinov3["cpu"]
        elif path.startswith("DINOv3/"):
            source = self._dinov3["gpu"]
        elif path.startswith("DINOv2/"):
            source = self._dinov2
        else:
            source = self._models
        snapshot = source.published()
        for entry in snapshot.files:
            if entry.path == path:
                return entry
        raise DistributionError("stale_manifest")

    @staticmethod
    def _remote_path(logical: str) -> str:
        return "/Neri_Data/Model/" + logical

    def _direct_for_entry(self, entry: ManifestEntry) -> dict:
        proxy_token, expires_at = self.capabilities.issue(entry)
        direct_url = None
        direct_headers: dict[str, str] = {}
        try:
            resolver = getattr(self.store, 'resolve_direct_link', self.store.resolve_link)
            link = resolver(self._remote_path(entry.path))
            if valid_direct_download_url(link.url):
                direct_url = link.url
                direct_headers = safe_direct_headers(link.headers)
        except Exception:
            direct_url = None
            direct_headers = {}
        return {
            "path": entry.path,
            "size": entry.size,
            "sha256": entry.sha256,
            "direct_url": direct_url,
            "direct_headers": direct_headers,
            "proxy_token": proxy_token,
            "expires_at": expires_at,
        }

    def direct(self, manifest_id: str, path: str, sha256: str) -> dict:
        return self._direct_for_entry(
            self._current_entry(manifest_id, path, sha256)
        )

    def dinov3_direct(self, manifest_id: str, path: str, sha256: str) -> dict:
        return self._direct_for_entry(
            self._current_dinov3_entry(manifest_id, path, sha256)
        )

    def consume_proxy(self, token: str):
        bound = self.capabilities.consume(token)
        entry = self._published_entry(bound.path)
        if entry.size != bound.size or entry.sha256 != bound.sha256:
            raise DistributionError("stale_manifest")
        return bound

    def dinov2_direct(self, manifest_id: str, path: str, sha256: str) -> dict:
        return self._direct_for_entry(self._entry_from_snapshot(
            self._dinov2.published(), manifest_id, path, sha256,
        ))
