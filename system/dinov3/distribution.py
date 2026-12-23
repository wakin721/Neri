"""Anonymous DINOv3 component downloads through Neri model distribution."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import email.parser
from email.utils import parsedate_to_datetime
import hashlib
import http.client
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile
import time
import unicodedata
import urllib.parse
import urllib.error
import urllib.request
from typing import Any, Callable

from system.model_sync.protocol import valid_direct_url
from .download_cache import (checkpoint_partial, discard_partial, partial_paths,
                             restore_partial)
from .download_diagnostics import SERVER_DETAILS, exception_details, redact
from .runtime_selection import validate_resolved_runtime

DINO_DISTRIBUTION_URL_ENV = "NERI_DINOV3_DISTRIBUTION_URL"
DINO_DEFAULT_DISTRIBUTION_URL = "https://myneri.top/api/models/v1"
_HEX64_RE = re.compile(r"^[a-f0-9]{64}$")
_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{20,128}$")
PROXY_SEGMENT_BYTES = 1024 * 1024
PROXY_SEGMENT_THRESHOLD = 8 * 1024 * 1024
CHECKPOINT_INTERVAL_BYTES = 8 * 1024 * 1024
CHECKPOINT_INTERVAL_SECONDS = 5.0
PROXY_SEGMENT_ATTEMPTS = 5
DIRECT_DOWNLOAD_ATTEMPTS = 3
JSON_REQUEST_ATTEMPTS = 5
MANIFEST_RECOVERY_ATTEMPTS = 2
JSON_REQUEST_TIMEOUT_SECONDS = 30
MANIFEST_REQUEST_TIMEOUT_SECONDS = 900
_JSON_LIMIT = 16 * 1024 * 1024
_DIRECT_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+)$", re.IGNORECASE)


class DinoV3DistributionError(RuntimeError):
    def __init__(self, message, *, details=None):
        super().__init__(message)
        self.details = details or {}


class _SafeDirectRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow redirects only while the direct URL stays on the OneDrive whitelist."""

    def redirect_request(self, request, fp, code, msg, headers, newurl):
        if not valid_direct_url(newurl):
            raise DinoV3DistributionError("unsafe_direct_redirect")
        return super().redirect_request(request, fp, code, msg, headers, newurl)


def _header_get(headers: Any, name: str) -> str | None:
    if not headers:
        return None
    value = headers.get(name)
    if value is not None:
        return str(value)
    target = name.lower()
    for key in headers:
        if str(key).lower() == target:
            return str(headers[key])
    return None


def _retry_after_seconds(headers: Any) -> float | None:
    retry_after = _header_get(headers, "Retry-After")
    if not retry_after:
        return None
    try:
        wait = (
            float(retry_after)
            if retry_after.strip().isdigit()
            else (
                parsedate_to_datetime(retry_after) - datetime.now(timezone.utc)
            ).total_seconds()
        )
        return max(0.0, wait)
    except (ValueError, TypeError, OverflowError):
        return None


def _response_server_detail(raw: bytes) -> str | None:
    try:
        body = json.loads(raw)
    except (TypeError, ValueError):
        return None
    detail = body.get("detail") if isinstance(body, dict) else None
    return detail if isinstance(detail, str) and detail in SERVER_DETAILS else None


def _http_error_server_detail(exc: urllib.error.HTTPError) -> str | None:
    try:
        raw = exc.read(4096)
    except Exception:
        raw = b""
    finally:
        try:
            exc.close()
        except Exception:
            pass
    return _response_server_detail(raw)


def _wait_curl_exit(proc: subprocess.Popen, timeout: float) -> int:
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired as timeout_exc:
        raise OSError("Windows download process timed out") from timeout_exc


class _NativeStreamResponse:
    """Stream wrapper over a Windows curl.exe subprocess with exit-code checking."""

    def __init__(
        self,
        proc: subprocess.Popen,
        status: int,
        headers: Any,
        stderr_handle: Any,
        stderr_path: Path,
        scratch: tempfile.TemporaryDirectory,
    ):
        self._proc = proc
        self.status = status
        self.headers = headers
        self._stderr_handle = stderr_handle
        self._stderr_path = stderr_path
        self._scratch = scratch
        self._closed = False

    def read(self, size: int = -1) -> bytes:
        if self._proc.stdout is None:
            return b""
        return self._proc.stdout.read(size)

    def _cleanup(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.stdout is not None:
                self._proc.stdout.close()
        except OSError:
            pass
        try:
            self._stderr_handle.close()
        except OSError:
            pass
        self._scratch.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
            self._cleanup()
            return False
        try:
            try:
                returncode = self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired as timeout_exc:
                self._proc.kill()
                self._proc.wait(timeout=5)
                raise OSError("Windows download process timed out") from timeout_exc
            if returncode != 0:
                self._stderr_handle.flush()
                err_text = self._stderr_path.read_text("utf-8", errors="replace")
                raise OSError(
                    f"Windows download failed ({returncode}): {redact(err_text).strip()[:200]}"
                )
        finally:
            self._cleanup()
        return False


@dataclass(frozen=True)
class DinoV3DistributionEntry:
    path: str
    relative_path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class DinoV3DistributionManifest:
    manifest_id: str
    files: tuple[DinoV3DistributionEntry, ...]


@dataclass(frozen=True)
class DinoV3DownloadCapability:
    path: str
    size: int
    sha256: str
    direct_url: str | None
    direct_headers: dict[str, str]
    proxy_token: str


def _relative_component_path(path: Any, *, runtime: str = "gpu", current: bool = False) -> str:
    resolved_runtime = validate_resolved_runtime(runtime)
    expected_prefix = "DINOv3/cpu/" if resolved_runtime == "cpu" else "DINOv3/"
    if current:
        expected_prefix = f"DINOv3/current/{resolved_runtime}/"
    if not isinstance(path, str) or not path.startswith(expected_prefix):
        raise DinoV3DistributionError("invalid_dinov3_distribution_path")
    relative = path[len(expected_prefix) :]
    if (not relative or "\\" in relative or "\x00" in relative or ':' in relative
            or any(part in {'', '.', '..'} for part in relative.split('/'))):
        raise DinoV3DistributionError("invalid_dinov3_distribution_path")
    pure = PurePosixPath(relative)
    if pure.is_absolute() or any(
        part in {"", ".", ".."} for part in pure.parts
    ):
        raise DinoV3DistributionError("invalid_dinov3_distribution_path")
    return pure.as_posix()


class DinoV3DistributionClient:
    def __init__(self, origin: str | None = None, *, opener=None,
                 cache_dir: Path | None = None, on_event=None, runtime: str | None = None,
                 current: bool = False, installed_dir: Path | None = None):
        configured = (
            origin
            or os.environ.get(DINO_DISTRIBUTION_URL_ENV)
            or DINO_DEFAULT_DISTRIBUTION_URL
        ).strip()
        parsed = urllib.parse.urlsplit(configured)
        if parsed.scheme not in {"https", "http"} or not parsed.hostname:
            raise ValueError("DINOv3 模型分发地址无效。")
        if (
            parsed.scheme != "https"
            and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
        ):
            raise ValueError("DINOv3 模型分发地址必须使用 HTTPS。")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("DINOv3 模型分发地址无效。")
        self.origin = urllib.parse.urlunsplit(
            (parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", "")
        )
        self._default_opener = urllib.request.urlopen
        self.opener = opener or self._default_opener
        self._direct_opener = None
        self._native_fallback = opener is None and os.name == "nt"
        self._json_native = False
        self.cache_dir = Path(cache_dir).resolve() if cache_dir is not None else None
        self.on_event = on_event
        self.runtime = validate_resolved_runtime(runtime) if runtime is not None else None
        self.current = current
        self.installed_dir = Path(installed_dir).resolve() if installed_dir is not None else None

    def _open_direct_url(self, request: urllib.request.Request, timeout: int):
        if self.opener is not self._default_opener:
            return self.opener(request, timeout=timeout)
        if self._direct_opener is None:
            self._direct_opener = urllib.request.build_opener(
                _SafeDirectRedirectHandler()
            ).open
        return self._direct_opener(request, timeout=timeout)

    def _event(self, **event):
        if self.on_event is not None:
            try:
                self.on_event(event)
            except Exception:
                # Diagnostic output must not turn a good transfer into failure.
                pass

    def _native_json_response(self, request):
        executable = shutil.which('curl.exe')
        if executable is None:
            raise OSError('Windows curl is unavailable')
        timeout = (
            MANIFEST_REQUEST_TIMEOUT_SECONDS
            if urllib.parse.urlsplit(request.full_url).path.endswith('/manifest')
            else JSON_REQUEST_TIMEOUT_SECONDS
        )
        with tempfile.TemporaryDirectory(prefix='neri-api-') as scratch:
            root = Path(scratch)
            response_file, header_file = root/'response', root/'headers'
            command = [executable, '--disable', '--silent', '--show-error',
                       '--connect-timeout', '15', '--max-time', str(timeout),
                       '--max-filesize', str(_JSON_LIMIT + 1),
                       '--request', request.get_method(),
                       '--header', 'Accept: application/json',
                       '--dump-header', str(header_file),
                       '--output', str(response_file), '--write-out', '%{http_code}']
            if request.data is not None:
                body = root/'request'
                body.write_bytes(request.data)
                command += ['--header', 'Content-Type: application/json',
                            '--data-binary', '@'+str(body)]
            command.append(request.full_url)
            try:
                result = subprocess.run(command, stdin=subprocess.DEVNULL,
                    capture_output=True, timeout=timeout + 10,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError('Windows metadata request timed out') from exc
            if result.returncode:
                raise OSError(f'Windows metadata request failed ({result.returncode}): '
                              + redact(result.stderr.decode('utf-8', errors='replace'))[:200])
            raw = response_file.read_bytes()
            status = int(result.stdout.strip())
            if status >= 300:
                import io
                import email.parser
                blocks = header_file.read_text('iso-8859-1').split('\n\n')
                final_headers = next(block for block in reversed(blocks)
                                     if block.startswith('HTTP/'))
                headers = email.parser.Parser().parsestr(final_headers.split('\n', 1)[-1])
                raise urllib.error.HTTPError(request.full_url, status,
                    'metadata request failed', headers, io.BytesIO(raw))
            return raw

    def _json_request(
        self,
        method: str,
        endpoint: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {
            "Accept": "application/json",
            "User-Agent": "Neri DINOv3 installer",
        }
        if data is not None:
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self.origin + endpoint,
            data=data,
            headers=headers,
            method=method,
        )
        phase = 'capability' if endpoint.endswith('/direct') else 'manifest'
        request_timeout = (
            JSON_REQUEST_TIMEOUT_SECONDS
            if phase == 'capability'
            else MANIFEST_REQUEST_TIMEOUT_SECONDS
        )
        file = payload.get('path') if payload else None
        for attempt in range(JSON_REQUEST_ATTEMPTS):
            started = time.monotonic()
            self._event(phase=phase, endpoint=endpoint, file=file,
                        attempt=attempt + 1, state='requesting',
                        transport='windows_curl' if self._json_native else 'urllib')
            try:
                if self._json_native:
                    raw = self._native_json_response(request)
                else:
                    with self.opener(request, timeout=request_timeout) as response:
                        raw = response.read(_JSON_LIMIT + 1)
                break
            except Exception as exc:
                detail = exception_details(exc)
                status = detail.get('http_status')
                retryable = isinstance(exc, (OSError, http.client.HTTPException))
                delay = min(8, 2 ** attempt)
                if isinstance(exc, urllib.error.HTTPError):
                    retryable = exc.code in {408, 425, 429, 500, 502, 503, 504}
                    code = _http_error_server_detail(exc)
                    if code is not None:
                        detail['server_detail'] = code
                    wait = _retry_after_seconds(exc.headers)
                    if wait is not None:
                        detail['retry_after_seconds'] = wait
                        if wait > 60:
                            retryable = False
                        else:
                            delay = max(delay, wait)
                elif retryable and self._native_fallback and shutil.which('curl.exe'):
                    self._json_native = True
                detail.update(phase=phase, endpoint=endpoint, file=file,
                              attempt=attempt + 1, max_attempts=JSON_REQUEST_ATTEMPTS,
                              elapsed_seconds=round(time.monotonic() - started, 3))
                retrying = retryable and attempt + 1 < JSON_REQUEST_ATTEMPTS
                self._event(**detail, state='retrying' if retrying else 'failed',
                            retry_delay_seconds=delay if retrying else 0)
                if not retrying:
                    suffix = f'HTTP {status}' if status else detail['exception_type']
                    if detail.get('server_detail'):
                        suffix += ': ' + detail['server_detail']
                    raise DinoV3DistributionError(
                        f'DINOv3 模型分发请求失败: {endpoint}'
                        f'（文件: {file or "清单"}；{suffix}；尝试 {attempt + 1} 次）',
                        details=detail) from exc
                time.sleep(delay)
        if len(raw) > _JSON_LIMIT:
            raise DinoV3DistributionError("DINOv3 模型分发响应过大。")
        try:
            value = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DinoV3DistributionError(
                "DINOv3 模型分发返回了无效 JSON。"
            ) from exc
        if not isinstance(value, dict):
            raise DinoV3DistributionError("DINOv3 模型分发响应格式无效。")
        return value

    def fetch_manifest(self, runtime: str | None = None) -> DinoV3DistributionManifest:
        selected_runtime = (
            self.runtime if runtime is None else validate_resolved_runtime(runtime)
        )
        effective_runtime = selected_runtime or "gpu"
        endpoint = (
            "/dinov3/manifest?runtime=cpu" if effective_runtime == "cpu" else "/dinov3/manifest"
        )
        if self.current:
            endpoint = f"/dinov3/current/manifest?runtime={effective_runtime}"
        value = self._json_request("GET", endpoint)
        if value.get("schema_version") != 1:
            raise DinoV3DistributionError(
                "unsupported_dinov3_distribution_manifest"
            )
        manifest_id = value.get("manifest_id")
        if not isinstance(manifest_id, str) or not _HEX64_RE.fullmatch(manifest_id):
            raise DinoV3DistributionError("invalid_dinov3_distribution_manifest_id")
        raw_files = value.get("files")
        if not isinstance(raw_files, list) or not raw_files:
            raise DinoV3DistributionError("invalid_dinov3_distribution_files")
        files: list[DinoV3DistributionEntry] = []
        seen: set[str] = set()
        for item in raw_files:
            if not isinstance(item, dict):
                raise DinoV3DistributionError("invalid_dinov3_distribution_entry")
            path = item.get("path")
            relative = _relative_component_path(path, runtime=effective_runtime, current=self.current)
            size = item.get("size")
            sha256 = item.get("sha256")
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise DinoV3DistributionError("invalid_dinov3_distribution_size")
            if not isinstance(sha256, str) or not _HEX64_RE.fullmatch(sha256):
                raise DinoV3DistributionError("invalid_dinov3_distribution_sha256")
            key = unicodedata.normalize("NFC", relative).casefold()
            if key in seen:
                raise DinoV3DistributionError("duplicate_dinov3_distribution_path")
            seen.add(key)
            files.append(DinoV3DistributionEntry(path, relative, size, sha256))
        return DinoV3DistributionManifest(manifest_id, tuple(files))

    def _fetch_selected_manifest(
        self, runtime: str | None,
    ) -> DinoV3DistributionManifest:
        if runtime is None:
            return self.fetch_manifest()
        return self.fetch_manifest(runtime=runtime)

    def installed_file(self, entry: DinoV3DistributionEntry) -> Path | None:
        """Only reuse bytes covered by the new server manifest."""
        if self.installed_dir is None:
            return None
        path = self.installed_dir.joinpath(*PurePosixPath(entry.relative_path).parts)
        try:
            path.resolve(strict=True).relative_to(self.installed_dir)
            if path.is_file() and path.stat().st_size == entry.size:
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() == entry.sha256:
                        return path
        except (OSError, ValueError):
            pass
        return None

    def _capability(
        self,
        manifest: DinoV3DistributionManifest,
        entry: DinoV3DistributionEntry,
    ) -> DinoV3DownloadCapability:
        value = self._json_request(
            "POST",
            "/dinov3/direct",
            {
                "manifest_id": manifest.manifest_id,
                "path": entry.path,
                "sha256": entry.sha256,
            },
        )
        if (
            value.get("path") != entry.path
            or value.get("size") != entry.size
            or value.get("sha256") != entry.sha256
        ):
            raise DinoV3DistributionError("dinov3_capability_identity_mismatch")
        token = value.get("proxy_token")
        if not isinstance(token, str) or not _TOKEN_RE.fullmatch(token):
            raise DinoV3DistributionError("invalid_dinov3_proxy_token")
        direct_url = value.get("direct_url")
        direct_headers = value.get("direct_headers")
        if direct_url is not None and valid_direct_url(direct_url):
            if not isinstance(direct_headers, dict):
                direct_headers = {}
            safe_headers = {
                str(key): str(item)
                for key, item in direct_headers.items()
                if str(key).lower() in {"accept", "referer", "user-agent"}
            }
        else:
            direct_url = None
            safe_headers = {}
        return DinoV3DownloadCapability(
            entry.path,
            entry.size,
            entry.sha256,
            direct_url,
            safe_headers,
            token,
        )

    def _stream_to_file(
        self,
        url: str,
        target: Path,
        *,
        expected_size: int,
        expected_sha256: str,
        headers: dict[str, str] | None = None,
        on_progress: Callable[[int, int | None], None] | None = None,
    ) -> None:
        request_headers = {"User-Agent": "Neri DINOv3 installer"}
        request_headers.update(headers or {})
        request = urllib.request.Request(url, headers=request_headers, method="GET")
        temp = target.with_name(target.name + ".download")
        temp.unlink(missing_ok=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        use_native = False
        for attempt in range(2):
            digest = hashlib.sha256()
            received = 0
            try:
                stream_ctx = (
                    self._open_native_stream(
                        url,
                        headers=headers,
                        allow_direct_redirects=False,
                        scratch_dir=target.parent,
                    )
                    if use_native
                    else self.opener(request, timeout=90)
                )
                with stream_ctx as response, temp.open("wb") as output:
                    status = getattr(response, "status", None)
                    if status == 409:
                        raw = response.read(4096)
                        if _response_server_detail(raw) == "stale_manifest":
                            raise DinoV3DistributionError(
                                "stale_manifest",
                                details={
                                    "phase": "download",
                                    "file": target.name,
                                    "http_status": 409,
                                    "server_detail": "stale_manifest",
                                },
                            )
                        raise DinoV3DistributionError(
                            "dinov3_download_status_mismatch",
                            details={"phase": "download", "http_status": 409},
                        )
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        received += len(chunk)
                        if received > expected_size:
                            raise DinoV3DistributionError("dinov3_download_size_mismatch")
                        digest.update(chunk)
                        output.write(chunk)
                        if on_progress is not None:
                            on_progress(received, expected_size)
                if received != expected_size:
                    raise DinoV3DistributionError("dinov3_download_size_mismatch")
                if digest.hexdigest() != expected_sha256:
                    raise DinoV3DistributionError("dinov3_download_sha256_mismatch")
                temp.replace(target)
                return
            except (OSError, http.client.HTTPException) as exc:
                temp.unlink(missing_ok=True)
                if isinstance(exc, urllib.error.HTTPError) and exc.code == 409:
                    server_detail = _http_error_server_detail(exc)
                    if server_detail == "stale_manifest":
                        details = exception_details(exc)
                        details.update(
                            phase="download",
                            file=target.name,
                            server_detail=server_detail,
                        )
                        raise DinoV3DistributionError(
                            "stale_manifest", details=details
                        ) from exc
                if (
                    attempt == 0
                    and not use_native
                    and self._native_fallback
                    and shutil.which("curl.exe")
                ):
                    use_native = True
                    continue
                raise
            except Exception:
                temp.unlink(missing_ok=True)
                raise

    def _open_native_stream(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        range_header: str | None = None,
        allow_direct_redirects: bool = False,
        scratch_dir: Path | None = None,
    ) -> _NativeStreamResponse:
        executable = shutil.which("curl.exe")
        if executable is None:
            raise OSError("Windows curl is unavailable")
        current_url = url
        for _hop in range(6):
            scratch = tempfile.TemporaryDirectory(prefix=".neri-stream-", dir=scratch_dir)
            stderr_path = Path(scratch.name) / "stderr"
            stderr_handle = stderr_path.open("w+", encoding="utf-8", errors="replace")
            proc: subprocess.Popen | None = None
            try:
                command = [
                    executable, "--disable", "--silent", "--show-error", "--no-buffer",
                    "--connect-timeout", "30", "--speed-time", "60", "--speed-limit", "1",
                    "--include", "--request", "GET",
                ]
                if not any(str(key).lower() == "user-agent" for key in (headers or {})):
                    command.extend(["--header", "User-Agent: Neri DINOv3 installer"])
                for key, value in (headers or {}).items():
                    key_str, value_str = str(key), str(value)
                    if "\r" in key_str or "\n" in key_str or "\r" in value_str or "\n" in value_str:
                        raise DinoV3DistributionError("invalid_direct_header")
                    command.extend(["--header", f"{key_str}: {value_str}"])
                if range_header is not None:
                    if "\r" in range_header or "\n" in range_header:
                        raise DinoV3DistributionError("invalid_direct_header")
                    command.extend(["--header", f"Range: {range_header}"])
                command.append(current_url)
                proc = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=stderr_handle,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                assert proc.stdout is not None
                while True:
                    status_line = proc.stdout.readline(65536)
                    if not status_line:
                        returncode = _wait_curl_exit(proc, 10)
                        stderr_handle.flush()
                        err_text = stderr_path.read_text("utf-8", errors="replace")
                        raise OSError(
                            f"Windows download failed ({returncode}): {redact(err_text).strip()[:200]}"
                        )
                    line_text = status_line.decode("iso-8859-1").rstrip("\r\n")
                    if not line_text:
                        continue
                    parts = line_text.split(None, 2)
                    if len(parts) < 2 or not parts[0].startswith("HTTP/") or not parts[1].isdigit():
                        raise OSError("Malformed HTTP response from Windows curl")
                    status = int(parts[1])
                    reason = parts[2] if len(parts) > 2 else ""
                    raw_headers: list[str] = []
                    header_bytes = len(status_line)
                    while True:
                        hline = proc.stdout.readline(65536)
                        if not hline:
                            raise OSError("Truncated HTTP headers from Windows curl")
                        header_bytes += len(hline)
                        if header_bytes > 256 * 1024:
                            raise OSError("HTTP headers too large from Windows curl")
                        if hline in (b"\r\n", b"\n"):
                            break
                        raw_headers.append(hline.decode("iso-8859-1"))
                    resp_headers = email.parser.Parser().parsestr("".join(raw_headers))
                    if 100 <= status < 200 or (
                        status == 200 and reason.lower().startswith("connection established")
                    ):
                        continue
                    break
                if allow_direct_redirects and status in _DIRECT_REDIRECT_STATUSES:
                    location = _header_get(resp_headers, "Location")
                    next_url = urllib.parse.urljoin(current_url, location) if location else ""
                    if proc.poll() is None:
                        proc.terminate()
                        _wait_curl_exit(proc, 5)
                    proc.stdout.close()
                    stderr_handle.close()
                    scratch.cleanup()
                    if not next_url or not valid_direct_url(next_url):
                        raise DinoV3DistributionError("unsafe_direct_redirect")
                    current_url = next_url
                    continue
                if status >= 300:
                    err_body = proc.stdout.read(4096)
                    if proc.poll() is None:
                        proc.terminate()
                        _wait_curl_exit(proc, 5)
                    proc.stdout.close()
                    stderr_handle.close()
                    scratch.cleanup()
                    raise urllib.error.HTTPError(
                        redact(current_url),
                        status,
                        reason or "HTTP error",
                        resp_headers,
                        io.BytesIO(err_body),
                    )
                return _NativeStreamResponse(
                    proc, status, resp_headers, stderr_handle, stderr_path, scratch
                )
            except Exception:
                try:
                    if proc is not None:
                        if proc.poll() is None:
                            proc.terminate()
                            try:
                                proc.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                try:
                                    proc.wait(timeout=5)
                                except subprocess.TimeoutExpired:
                                    pass
                        if proc.stdout is not None:
                            try:
                                proc.stdout.close()
                            except OSError:
                                pass
                finally:
                    try:
                        stderr_handle.close()
                    except OSError:
                        pass
                    scratch.cleanup()
                raise
        raise DinoV3DistributionError("too_many_direct_redirects")

    def _native_proxy_segment(self, url, start, end, size, directory):
        """Use Windows' TLS transport after Python's TLS stream fails."""
        executable = shutil.which("curl.exe")
        if executable is None:
            raise OSError("Windows curl is unavailable")
        with tempfile.TemporaryDirectory(prefix=".neri-range-", dir=directory) as scratch:
            body, headers = Path(scratch) / "body", Path(scratch) / "headers"
            try:
                result = subprocess.run([
                    executable, "--disable", "--fail", "--silent", "--show-error",
                    "--connect-timeout", "30", "--max-time", "90",
                    "--max-filesize", str(end - start + 1),
                    "--range", f"{start}-{end}", "--dump-header", str(headers),
                    "--output", str(body), "--write-out", "%{http_code}", url,
                ], stdin=subprocess.DEVNULL, capture_output=True, timeout=100,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except subprocess.TimeoutExpired as exc:
                raise OSError("Windows range download timed out") from exc
            if result.returncode:
                detail = result.stderr.decode("utf-8", errors="replace").replace(url, "[download URL]").strip()
                raise OSError(f"Windows range download failed ({result.returncode}): {detail[:200]}")
            ranges = [line.split(":", 1)[1].strip() for line in
                      headers.read_text("iso-8859-1").splitlines()
                      if line.lower().startswith("content-range:")]
            if result.stdout.strip() != b"206" or ranges != [f"bytes {start}-{end}/{size}"]:
                raise DinoV3DistributionError("dinov3_download_range_mismatch")
            data = body.read_bytes()
            if len(data) != end - start + 1:
                raise DinoV3DistributionError("dinov3_download_size_mismatch")
            return data

    def _stream_proxy_segments(
        self,
        manifest: DinoV3DistributionManifest,
        entry: DinoV3DistributionEntry,
        target: Path,
        capability: DinoV3DownloadCapability,
        on_progress=None,
    ) -> None:
        """Bound each TLS stream and retry a segment before committing its bytes."""
        target.parent.mkdir(parents=True, exist_ok=True)
        persistent = self.cache_dir is not None
        if persistent:
            completed, temp, metadata, offset, digest = self._restore_partial_state(
                target, entry, on_progress
            )
            if completed:
                return
        else:
            temp, metadata = partial_paths(target)
            discard_partial(target)
            offset, digest = 0, hashlib.sha256()
        self._event(phase='download', file=entry.relative_path,
                    state='resuming' if offset else 'downloading', offset=offset, total=entry.size)
        if on_progress is not None and offset:
            on_progress(offset, entry.size)
        capability_uses = 0
        use_native = False
        try:
            with temp.open('r+b' if offset else 'wb') as output:
                output.seek(offset)
                last_checkpoint = offset
                last_written = offset
                last_checkpoint_time = time.monotonic()

                def flush_checkpoint() -> None:
                    nonlocal last_checkpoint, last_checkpoint_time
                    if not persistent or last_written <= last_checkpoint:
                        return
                    output.flush()
                    os.fsync(output.fileno())
                    checkpoint_partial(
                        metadata,
                        size=entry.size,
                        sha256=entry.sha256,
                        segment_size=PROXY_SEGMENT_BYTES,
                        offset=last_written,
                        digest=digest,
                    )
                    last_checkpoint = last_written
                    last_checkpoint_time = time.monotonic()

                # Keep the existing resume granularity and reduce round trips for
                # the larger multi-model packages served from local storage.
                request_size = PROXY_SEGMENT_BYTES * (8 if self.current else 1)
                try:
                    for start in range(offset, entry.size, request_size):
                        end = min(start + request_size, entry.size) - 1
                        length = end - start + 1
                        for attempt in range(PROXY_SEGMENT_ATTEMPTS):
                            # Capabilities have a small, bounded use count and TTL.
                            # Renew within the use count, and on every retry.
                            try:
                                if capability_uses >= 3 or attempt:
                                    capability = self._capability(manifest, entry)
                                    capability_uses = 0
                                capability_uses += 1
                                request = urllib.request.Request(
                                    self.origin + "/proxy/" + capability.proxy_token,
                                    headers={"User-Agent": "Neri DINOv3 installer",
                                             "Range": f"bytes={start}-{end}"}, method="GET",
                                )
                                if use_native:
                                    data = self._native_proxy_segment(
                                        request.full_url, start, end, entry.size, target.parent)
                                else:
                                    with self.opener(request, timeout=90) as response:
                                        if response.status == 409:
                                            raw = response.read(4096)
                                            if _response_server_detail(raw) == "stale_manifest":
                                                raise DinoV3DistributionError(
                                                    "stale_manifest",
                                                    details={
                                                        "phase": "segment",
                                                        "file": entry.relative_path,
                                                        "offset": start,
                                                        "http_status": 409,
                                                        "server_detail": "stale_manifest",
                                                    },
                                                )
                                        if (response.status != 206 or response.headers.get("Content-Range")
                                                != f"bytes {start}-{end}/{entry.size}"):
                                            raise DinoV3DistributionError("dinov3_download_range_mismatch")
                                        data = response.read(length + 1)
                                        if len(data) != length:
                                            raise DinoV3DistributionError("dinov3_download_size_mismatch")
                                break
                            except (OSError, http.client.HTTPException) as exc:
                                if isinstance(exc, urllib.error.HTTPError) and exc.code == 409:
                                    server_detail = _http_error_server_detail(exc)
                                    if server_detail == "stale_manifest":
                                        details = exception_details(exc)
                                        details.update(
                                            phase="segment",
                                            file=entry.relative_path,
                                            offset=start,
                                            server_detail=server_detail,
                                        )
                                        raise DinoV3DistributionError(
                                            "stale_manifest", details=details
                                        ) from exc
                                self._event(**exception_details(exc), phase='segment',
                                    file=entry.relative_path, offset=start,
                                    attempt=attempt + 1, state='retrying')
                                if self._native_fallback and shutil.which("curl.exe"):
                                    use_native = True
                                if attempt + 1 == PROXY_SEGMENT_ATTEMPTS:
                                    raise
                                time.sleep(min(8, 2 ** attempt))
                            except DinoV3DistributionError as exc:
                                # JSON requests already exhausted their own retry
                                # budget, or received a permanent HTTP error.
                                if (
                                    exc.details.get('phase') == 'capability'
                                    or exc.details.get('server_detail') == 'stale_manifest'
                                ):
                                    raise
                                self._event(**exception_details(exc), phase='segment',
                                    file=entry.relative_path, offset=start,
                                    attempt=attempt + 1, state='retrying')
                                if attempt + 1 == PROXY_SEGMENT_ATTEMPTS:
                                    raise
                        output.write(data)
                        digest.update(data)
                        last_written = end + 1
                        if persistent and (
                            last_written >= entry.size
                            or (last_written - last_checkpoint) >= CHECKPOINT_INTERVAL_BYTES
                            or (time.monotonic() - last_checkpoint_time) >= CHECKPOINT_INTERVAL_SECONDS
                        ):
                            flush_checkpoint()
                        if on_progress is not None:
                            on_progress(end + 1, entry.size)
                except Exception:
                    flush_checkpoint()
                    raise
            if temp.stat().st_size != entry.size:
                raise DinoV3DistributionError("dinov3_download_size_mismatch")
            if digest.hexdigest() != entry.sha256:
                discard_partial(target)
                raise DinoV3DistributionError("dinov3_download_sha256_mismatch")
            temp.replace(target)
            metadata.unlink(missing_ok=True)
        except Exception:
            if not persistent:
                discard_partial(target)
            raise

    def _restore_partial_state(
        self,
        target: Path,
        entry: DinoV3DistributionEntry,
        on_progress: Callable[[int, int | None], None] | None = None,
    ) -> tuple[bool, Path, Path, int, Any]:
        temp, metadata, offset, digest = restore_partial(
            target, entry.size, entry.sha256, PROXY_SEGMENT_BYTES
        )
        if offset == entry.size and temp.is_file() and metadata.is_file():
            if digest.hexdigest() == entry.sha256:
                temp.replace(target)
                metadata.unlink(missing_ok=True)
                if on_progress is not None:
                    on_progress(entry.size, entry.size)
                return True, temp, metadata, offset, digest
            discard_partial(target)
            return False, temp, metadata, 0, hashlib.sha256()
        return False, temp, metadata, offset, digest

    def _download_direct(
        self,
        manifest: DinoV3DistributionManifest,
        entry: DinoV3DistributionEntry,
        target: Path,
        capability: DinoV3DownloadCapability,
        *,
        persistent: bool,
        on_progress: Callable[[int, int | None], None] | None = None,
    ) -> tuple[bool, DinoV3DownloadCapability]:
        use_native = False
        just_switched_to_native = False
        last_exc: Exception | None = None
        last_direct_url: str | None = None
        for attempt in range(DIRECT_DOWNLOAD_ATTEMPTS):
            if persistent:
                completed, temp, metadata, offset, digest = self._restore_partial_state(
                    target, entry, on_progress
                )
                if completed:
                    return True, capability
            else:
                temp, metadata = partial_paths(target)
                discard_partial(target)
                offset, digest = 0, hashlib.sha256()

            if attempt > 0 and not just_switched_to_native:
                capability = self._capability(manifest, entry)
                if capability.direct_url is None:
                    return False, capability
                if (
                    isinstance(last_exc, urllib.error.HTTPError)
                    and last_exc.code in {401, 403}
                    and capability.direct_url == last_direct_url
                ):
                    return False, capability
            just_switched_to_native = False
            assert capability.direct_url is not None
            last_direct_url = capability.direct_url
            range_header = f"bytes={offset}-{entry.size - 1}" if offset > 0 else None
            self._event(
                phase="direct",
                file=entry.relative_path,
                attempt=attempt + 1,
                state="resuming" if offset else "downloading",
                offset=offset,
                total=entry.size,
                transport="windows_curl" if use_native else "urllib",
            )
            if on_progress is not None and offset:
                on_progress(offset, entry.size)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                if use_native:
                    stream_ctx = self._open_native_stream(
                        capability.direct_url,
                        headers=capability.direct_headers,
                        range_header=range_header,
                        allow_direct_redirects=True,
                        scratch_dir=target.parent,
                    )
                else:
                    request_headers = {"User-Agent": "Neri DINOv3 installer"}
                    request_headers.update(capability.direct_headers)
                    if range_header is not None:
                        request_headers["Range"] = range_header
                    request = urllib.request.Request(
                        capability.direct_url, headers=request_headers, method="GET"
                    )
                    stream_ctx = self._open_direct_url(request, timeout=90)

                with stream_ctx as response:
                    status = getattr(response, "status", None)
                    headers = getattr(response, "headers", None) or {}
                    if offset > 0:
                        content_range = _header_get(headers, "Content-Range") or ""
                        match = _CONTENT_RANGE_RE.fullmatch(content_range.strip())
                        if (
                            status != 206
                            or match is None
                            or int(match.group(1)) != offset
                            or int(match.group(2)) != entry.size - 1
                            or int(match.group(3)) != entry.size
                        ):
                            raise DinoV3DistributionError("dinov3_download_range_mismatch")
                    elif status not in (None, 200):
                        raise DinoV3DistributionError("dinov3_download_status_mismatch")
                    content_length = _header_get(headers, "Content-Length")
                    if content_length is not None and content_length.strip().isdigit():
                        if int(content_length.strip()) != entry.size - offset:
                            raise DinoV3DistributionError("dinov3_download_size_mismatch")

                    received = offset
                    last_checkpoint = offset
                    with temp.open("r+b" if offset else "wb") as output:
                        output.seek(offset)
                        while True:
                            if received >= entry.size:
                                if response.read(1):
                                    raise DinoV3DistributionError("dinov3_download_size_mismatch")
                                break
                            segment_room = PROXY_SEGMENT_BYTES - (received % PROXY_SEGMENT_BYTES)
                            to_read = min(segment_room, entry.size - received, 256 * 1024)
                            chunk = response.read(to_read)
                            if not chunk:
                                break
                            if received + len(chunk) > entry.size:
                                raise DinoV3DistributionError("dinov3_download_size_mismatch")
                            received += len(chunk)
                            digest.update(chunk)
                            output.write(chunk)
                            if on_progress is not None:
                                on_progress(received, entry.size)
                            if (
                                persistent
                                and (received - last_checkpoint) == PROXY_SEGMENT_BYTES
                            ):
                                output.flush()
                                os.fsync(output.fileno())
                                checkpoint_partial(
                                    metadata,
                                    size=entry.size,
                                    sha256=entry.sha256,
                                    segment_size=PROXY_SEGMENT_BYTES,
                                    offset=received,
                                    digest=digest,
                                )
                                last_checkpoint = received
                if received != entry.size:
                    raise OSError(f"Incomplete direct stream ({received}/{entry.size})")
                if temp.stat().st_size != entry.size:
                    raise DinoV3DistributionError("dinov3_download_size_mismatch")
                if digest.hexdigest() != entry.sha256:
                    discard_partial(target)
                    raise DinoV3DistributionError("dinov3_download_sha256_mismatch")
                temp.replace(target)
                metadata.unlink(missing_ok=True)
                return True, capability
            except Exception as exc:
                if not persistent:
                    discard_partial(target)
                last_exc = exc
                if isinstance(exc, DinoV3DistributionError):
                    if exc.details.get("phase") == "capability":
                        raise
                    self._event(
                        **exception_details(exc),
                        phase="direct",
                        file=entry.relative_path,
                        offset=offset,
                        state="fallback",
                    )
                    return False, capability
                retryable = False
                delay = min(4, 2 ** attempt)
                if isinstance(exc, urllib.error.HTTPError):
                    retryable = exc.code in {401, 403, 408, 425, 429, 500, 502, 503, 504}
                    wait = _retry_after_seconds(exc.headers)
                    if wait is not None:
                        if wait > 60:
                            retryable = False
                        else:
                            delay = max(delay, wait)
                    try:
                        exc.close()
                    except Exception:
                        pass
                elif isinstance(exc, (OSError, http.client.HTTPException)):
                    retryable = True
                    if (
                        not use_native
                        and self._native_fallback
                        and shutil.which("curl.exe")
                    ):
                        use_native = True
                        just_switched_to_native = True
                        delay = 0
                retrying = retryable and attempt + 1 < DIRECT_DOWNLOAD_ATTEMPTS
                self._event(
                    **exception_details(exc),
                    phase="direct",
                    file=entry.relative_path,
                    offset=offset,
                    attempt=attempt + 1,
                    max_attempts=DIRECT_DOWNLOAD_ATTEMPTS,
                    state="retrying" if retrying else "fallback",
                )
                if not retrying:
                    return False, capability
                if delay:
                    time.sleep(delay)
        return False, capability

    def _download_entry(
        self,
        manifest: DinoV3DistributionManifest,
        entry: DinoV3DistributionEntry,
        target: Path,
        on_progress=None,
    ) -> None:
        persistent = self.cache_dir is not None
        if persistent and partial_paths(target)[1].exists():
            completed, _, _, _, _ = self._restore_partial_state(
                target, entry, on_progress
            )
            if completed:
                return
        capability = self._capability(manifest, entry)
        if capability.direct_url is not None:
            done, capability = self._download_direct(
                manifest,
                entry,
                target,
                capability,
                persistent=persistent,
                on_progress=on_progress,
            )
            if done:
                return
        has_partial = False
        if persistent and partial_paths(target)[1].exists():
            completed, _, _, offset, _ = self._restore_partial_state(
                target, entry, on_progress
            )
            if completed:
                return
            has_partial = offset > 0
        if entry.size >= PROXY_SEGMENT_THRESHOLD or has_partial:
            self._stream_proxy_segments(manifest, entry, target, capability, on_progress)
            return
        self._stream_to_file(
            self.origin + "/proxy/" + capability.proxy_token,
            target,
            expected_size=entry.size,
            expected_sha256=entry.sha256,
            on_progress=on_progress,
        )

    def download_tree(
        self,
        relative_path: str,
        target: Path,
        on_progress=None,
        *,
        runtime: str | None = None,
    ) -> None:
        raw = str(relative_path or "").replace("\\", "/").strip("/")
        if raw:
            pure = PurePosixPath(raw)
            if pure.is_absolute() or any(
                part in {"", ".", ".."} for part in pure.parts
            ):
                raise ValueError("DINOv3 分发路径无效。")
            prefix = pure.as_posix().rstrip("/") + "/"
        else:
            prefix = ""
        selected_runtime = (
            self.runtime if runtime is None else validate_resolved_runtime(runtime)
        )
        target = Path(target)
        target.mkdir(parents=True, exist_ok=True)
        base_parts = len(PurePosixPath(raw).parts) if raw else 0
        reported_percent = 0
        superseded_paths: set[Path] = set()
        manifest = self._fetch_selected_manifest(selected_runtime)
        for recovery in range(MANIFEST_RECOVERY_ATTEMPTS + 1):
            selected = [
                entry
                for entry in manifest.files
                if not prefix
                or entry.relative_path == raw
                or entry.relative_path.startswith(prefix)
            ]
            if not selected:
                raise DinoV3DistributionError("DINOv3 分发清单中没有目标文件。")
            total_bytes = sum(entry.size for entry in selected)
            completed_bytes = 0
            attempt_paths: set[Path] = set()
            try:
                for entry in selected:
                    parts = PurePosixPath(entry.relative_path).parts
                    local_parts = parts[base_parts:] if raw else parts
                    if local_parts:
                        def report_bytes(received, _file_size):
                            nonlocal reported_percent
                            if on_progress is None:
                                return
                            percent = (
                                min(99, (completed_bytes + received) * 100 // total_bytes)
                                if total_bytes
                                else 0
                            )
                            reported_percent = max(reported_percent, percent)
                            on_progress(
                                reported_percent,
                                f"正在下载联合模型组件: {entry.relative_path}",
                            )

                        destination = target.joinpath(*local_parts)
                        installed = self.installed_file(entry)
                        if installed is not None:
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(installed, destination)
                            with destination.open("rb") as stream:
                                if hashlib.file_digest(stream, "sha256").hexdigest() != entry.sha256:
                                    raise DinoV3DistributionError("dinov3_download_sha256_mismatch")
                            self._event(phase='cache', file=entry.relative_path, state='verified')
                            report_bytes(entry.size, entry.size)
                            attempt_paths.add(destination)
                        elif self.cache_dir is None:
                            self._download_entry(
                                manifest, entry, destination, on_progress=report_bytes
                            )
                            attempt_paths.add(destination)
                        else:
                            cache_root = self.cache_dir / manifest.manifest_id
                            cached = cache_root.joinpath(
                                *PurePosixPath(entry.relative_path).parts
                            )
                            cached.resolve().relative_to(cache_root.resolve())
                            valid = cached.is_file() and cached.stat().st_size == entry.size
                            if valid:
                                with cached.open('rb') as stream:
                                    valid = (
                                        hashlib.file_digest(stream, 'sha256').hexdigest()
                                        == entry.sha256
                                    )
                            if valid:
                                self._event(
                                    phase='cache', file=entry.relative_path, state='verified'
                                )
                                report_bytes(entry.size, entry.size)
                            else:
                                if cached.exists():
                                    self._event(
                                        phase='cache',
                                        file=entry.relative_path,
                                        state='invalid',
                                    )
                                cached.unlink(missing_ok=True)
                                self._download_entry(
                                    manifest, entry, cached, on_progress=report_bytes
                                )
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(cached, destination)
                            attempt_paths.add(destination)
                        completed_bytes += entry.size
                for stale_destination in superseded_paths - attempt_paths:
                    stale_destination.unlink(missing_ok=True)
                if on_progress is not None:
                    on_progress(100, "联合模型组件下载完成，正在校验组件。")
                return
            except DinoV3DistributionError as exc:
                recoverable = (
                    exc.details.get("server_detail") == "stale_manifest"
                    or str(exc) in {
                        "dinov3_download_sha256_mismatch",
                        "dinov3_download_size_mismatch",
                    }
                )
                if (
                    not recoverable
                    or recovery >= MANIFEST_RECOVERY_ATTEMPTS
                ):
                    raise
                refreshed = self._fetch_selected_manifest(selected_runtime)
                if refreshed.manifest_id == manifest.manifest_id:
                    raise
                superseded_paths.update(attempt_paths)
                manifest = refreshed
