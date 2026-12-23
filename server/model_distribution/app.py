from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from threading import Lock
from typing import Literal
from urllib.parse import parse_qs, quote

import anyio
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .capabilities import BudgetError, BudgetStore
from .config import DistributionConfig
from .service import DistributionError, DistributionService
from .storage import OpenListModelStore, StorageError
from .local_component import LocalComponentOverlay
from .component_mirrors import ComponentMirrorStore

_RANGE_RE = re.compile(r"^bytes=\d+-\d*$")
_STREAM_END = object()


def bounded_proxy_stream(chunks, expected_size: int):
    received = 0
    for chunk in chunks:
        received += len(chunk)
        if received > expected_size:
            raise StorageError("drive_stream_size_mismatch")
        yield chunk
    if received != expected_size:
        raise StorageError("drive_stream_size_mismatch")


def _next_stream_item(iterator):
    try:
        return next(iterator)
    except StopIteration:
        return _STREAM_END


def _close_streams(*streams):
    for stream in streams:
        close = getattr(stream, "close", None)
        if close is not None:
            try:
                close()
            except Exception:
                pass


async def _bounded_proxy_stream_async(chunks, expected_size: int, executor):
    loop = asyncio.get_running_loop()
    source = iter(chunks)
    stream = bounded_proxy_stream(source, expected_size)
    pending = None
    wrapped = None
    try:
        while True:
            pending = executor.submit(_next_stream_item, stream)
            wrapped = asyncio.wrap_future(pending, loop=loop)
            chunk = await asyncio.shield(wrapped)
            pending = None
            wrapped = None
            if chunk is _STREAM_END:
                break
            yield chunk
    finally:
        if pending is not None and not pending.done():
            with anyio.CancelScope(shield=True):
                try:
                    await asyncio.shield(wrapped)
                except BaseException:
                    pass
        with anyio.CancelScope(shield=True):
            close_future = asyncio.wrap_future(
                executor.submit(_close_streams, stream, source),
                loop=loop,
            )
            try:
                await asyncio.shield(close_future)
            except BaseException:
                pass


class _ProxyStreamingResponse(StreamingResponse):
    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            close = getattr(self.body_iterator, "aclose", None)
            if close is not None:
                with anyio.CancelScope(shield=True):
                    try:
                        await close()
                    except Exception:
                        pass


class _ProxyExecutorPool:
    """Recreate the streaming executor after each application lifespan."""

    def __init__(self):
        self._lock = Lock()
        self._executor: ThreadPoolExecutor | None = None

    def get(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=8,
                    thread_name_prefix="neri-model-proxy",
                )
            return self._executor

    def shutdown(self) -> None:
        with self._lock:
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)


def valid_range_header(value: str | None) -> bool:
    return value is None or bool(_RANGE_RE.fullmatch(value))


def proxy_reserved_bytes(file_size: int, range_header: str | None) -> int:
    size = int(file_size)
    if size < 0:
        raise ValueError("invalid_file_size")
    if range_header is None:
        return size
    if not valid_range_header(range_header):
        raise ValueError("invalid_range")
    start_text, end_text = range_header[6:].split("-", 1)
    start = int(start_text)
    if start >= size:
        raise ValueError("range_not_satisfiable")
    if not end_text:
        return size - start
    end = int(end_text)
    if end < start:
        raise ValueError("range_not_satisfiable")
    return min(end, size - 1) - start + 1


def request_client_ip(request: Request) -> str:
    peer = request.client.host if request.client is not None else "unknown"
    try:
        normalized_peer = str(ipaddress.ip_address(peer))
    except ValueError:
        normalized_peer = peer or "unknown"
    if normalized_peer not in {"127.0.0.1", "::1"}:
        return normalized_peer
    forwarded = request.headers.get("x-real-ip", "").strip()
    if not forwarded:
        return normalized_peer
    try:
        return str(ipaddress.ip_address(forwarded))
    except ValueError:
        return normalized_peer


class DirectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    manifest_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    path: str = Field(min_length=1, max_length=260)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class DinoV3DirectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    manifest_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    path: str = Field(min_length=8, max_length=2048, pattern=r"^DINOv3/.+")
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class DinoV2DirectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    manifest_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    path: str = Field(min_length=8, max_length=2048, pattern=r"^DINOv2/.+")
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


def _budget_secret(config: DistributionConfig) -> bytes:
    return hashlib.sha256(
        b"neri-model-budget-v1\0" + config.openlist_token.encode("utf-8")
    ).digest()


def _refresh_requested(request: Request, refresh: bool) -> bool:
    if refresh:
        return True
    query = request.scope.get("query_string")
    if not query:
        return False
    if isinstance(query, bytes):
        query = query.decode("latin-1")
    values = parse_qs(query).get("refresh", ())
    return any(value.lower() in {"1", "true", "yes", "on"} for value in values)


def create_app(
    config: DistributionConfig | None = None,
    service: DistributionService | None = None,
    budget: BudgetStore | None = None,
) -> FastAPI:
    config = config or DistributionConfig.from_env()
    if service is None:
        store = OpenListModelStore(config)
        drive = store
        if config.dinov3_root:
            store = LocalComponentOverlay(store, config.dinov3_root)
        if config.dinov3_cpu_root:
            store = LocalComponentOverlay(store, config.dinov3_cpu_root,
                                          prefix='/Neri_Data/Model/DINOv3/cpu')
        if config.dinov3_current_root:
            store = LocalComponentOverlay(store, config.dinov3_current_root,
                                          prefix='/Neri_Data/Model/DINOv3/current')
        if config.dinov3_gpu_drive_root or config.dinov3_cpu_drive_root:
            store = ComponentMirrorStore(store, drive,
                gpu_root=config.dinov3_gpu_drive_root, cpu_root=config.dinov3_cpu_drive_root)
        service = DistributionService(config.state_dir, store,
                                      ttl_seconds=config.capability_ttl_seconds,
                                      manifest_ttl_seconds=config.manifest_ttl_seconds,
                                      current_classifiers=bool(config.dinov3_current_root))
    budget = budget or BudgetStore(
        config.state_dir,
        secret=_budget_secret(config),
        requests_per_minute=config.requests_per_minute,
        daily_ip_bytes=config.daily_proxy_ip_bytes,
        daily_total_bytes=config.daily_proxy_total_bytes,
    )
    proxy_executors = _ProxyExecutorPool()

    @asynccontextmanager
    async def lifespan(_app):
        proxy_executors.get()
        try:
            yield
        finally:
            proxy_executors.shutdown()

    app = FastAPI(title="Neri Model Distribution", version="1", lifespan=lifespan)

    @app.exception_handler(DistributionError)
    async def handle_distribution_error(_request: Request, exc: DistributionError):
        code = str(exc)
        status = 409 if code == "stale_manifest" else 422
        return JSONResponse(status_code=status, content={"detail": code})

    @app.exception_handler(BudgetError)
    async def handle_budget_error(_request: Request, exc: BudgetError):
        return JSONResponse(status_code=429, content={"detail": str(exc)})

    def consume_request_budget(request: Request) -> str:
        client_ip = request_client_ip(request)
        budget.check_request(client_ip)
        return client_ip

    def snapshot_payload(snapshot):
        return {
            "schema_version": 1,
            "manifest_id": snapshot.manifest_id,
            "files": [
                {"path": item.path, "size": item.size, "sha256": item.sha256}
                for item in snapshot.files
            ],
        }

    @app.get("/health")
    def health():
        return {"status": "ok", "schema_version": 1}

    @app.get("/v1/manifest")
    def manifest(request: Request, refresh: bool = False):
        consume_request_budget(request)
        snapshot = (
            service.manifest(refresh=True)
            if _refresh_requested(request, refresh)
            else service.manifest()
        )
        return snapshot_payload(snapshot)

    @app.post("/v1/direct")
    def direct(payload: DirectRequest, request: Request):
        consume_request_budget(request)
        return service.direct(payload.manifest_id, payload.path, payload.sha256)

    @app.get("/v1/dinov3/manifest")
    def dinov3_manifest(
        request: Request,
        runtime: Literal['cpu', 'gpu'] = 'gpu',
        refresh: bool = False,
    ):
        consume_request_budget(request)
        snapshot = (
            service.dinov3_manifest(runtime, refresh=True)
            if _refresh_requested(request, refresh)
            else service.dinov3_manifest(runtime)
        )
        return snapshot_payload(snapshot)

    @app.post("/v1/dinov3/direct")
    def dinov3_direct(payload: DinoV3DirectRequest, request: Request):
        consume_request_budget(request)
        return service.dinov3_direct(
            payload.manifest_id,
            payload.path,
            payload.sha256,
        )

    @app.get("/v1/dinov3/current/manifest")
    def classifier_manifest(
        request: Request,
        runtime: Literal["cpu", "gpu"],
        refresh: bool = False,
    ):
        consume_request_budget(request)
        snapshot = (
            service.classifier_manifest(runtime, refresh=True)
            if _refresh_requested(request, refresh)
            else service.classifier_manifest(runtime)
        )
        return snapshot_payload(snapshot)

    # Preserve the live service's old protocol for clients which still use it.
    @app.get("/v1/dinov2/manifest")
    def dinov2_manifest(request: Request, refresh: bool = False):
        consume_request_budget(request)
        snapshot = (
            service.dinov2_manifest(refresh=True)
            if _refresh_requested(request, refresh)
            else service.dinov2_manifest()
        )
        return snapshot_payload(snapshot)

    @app.post("/v1/dinov2/direct")
    def dinov2_direct(payload: DinoV2DirectRequest, request: Request):
        consume_request_budget(request)
        return service.dinov2_direct(payload.manifest_id, payload.path, payload.sha256)

    @app.get("/v1/proxy/{token}")
    def proxy(token: str, request: Request):
        client_ip = consume_request_budget(request)
        range_header = request.headers.get("range")
        if not valid_range_header(range_header):
            raise HTTPException(status_code=416, detail="invalid_range")
        bound = service.consume_proxy(token)
        try:
            reserved_bytes = proxy_reserved_bytes(bound.size, range_header)
        except ValueError as exc:
            raise HTTPException(status_code=416, detail="invalid_range") from exc
        budget.reserve_proxy_bytes(client_ip, reserved_bytes)
        remote = "/Neri_Data/Model/" + bound.path
        link = service.store.resolve_link(remote)
        headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(reserved_bytes),
            "Content-Disposition": "attachment; filename*=UTF-8''"
            + quote(bound.path.rsplit("/", 1)[-1], safe=""),
        }
        if range_header:
            start = int(range_header[6:].split("-", 1)[0])
            headers["Content-Range"] = (
                f"bytes {start}-{start + reserved_bytes - 1}/{bound.size}"
            )
        return _ProxyStreamingResponse(
            _bounded_proxy_stream_async(
                service.store.iter_bytes(link, range_header=range_header),
                reserved_bytes,
                proxy_executors.get(),
            ),
            media_type="application/octet-stream",
            status_code=206 if range_header else 200,
            headers=headers,
        )

    return app
