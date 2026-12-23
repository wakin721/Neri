import asyncio
import contextlib
import hashlib
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from starlette.requests import Request

import server.training_broker.app as training_app
from server.model_distribution.app import create_app
from server.model_distribution.capabilities import BoundCapability
from server.model_distribution.config import DistributionConfig
from server.model_distribution.service import DistributionService
from server.model_distribution.storage import RemoteEntry, UpstreamLink


class _MemoryDrive:
    def __init__(self):
        self.files = {}
        self.sessions = {}
        self.cancelled = []
        self.folders = set()

    def mkdir(self, path):
        self.folders.add(path)

    def create_session(self, path, size):
        url = 'https://my.microsoftpersonalcontent.com/upload/' + str(len(self.sessions) + 1)
        self.sessions[url] = (path, size)
        return {'upload_url': url, 'chunk_size': 5242880}

    def stat(self, path):
        return {'size': self.files[path], 'is_dir': False} if path in self.files else None

    def delete(self, path):
        self.files.pop(path, None)

    def cancel(self, url):
        self.cancelled.append(url)


class _CountingStore:
    def __init__(self):
        self.files = {
            '/Neri_Data/Model/detect/a.pt': {
                'data': b'aaa',
                'modified': '1',
            },
        }
        self.detect_lists = 0
        self.read_count = 0

    def list_dir(self, path):
        if path.endswith('/detect'):
            self.detect_lists += 1
        prefix = path.rstrip('/') + '/'
        rows = []
        for full, meta in self.files.items():
            if not full.startswith(prefix):
                continue
            rest = full[len(prefix):]
            if '/' not in rest:
                rows.append(RemoteEntry(rest, len(meta['data']), meta.get('modified'), False))
        return rows

    def stat(self, path):
        meta = self.files.get(path)
        if meta is None:
            return None
        return RemoteEntry(Path(path).name, len(meta['data']), meta.get('modified'), False)

    def resolve_link(self, path):
        return UpstreamLink('https://example.invalid/' + Path(path).name, {})

    def iter_bytes(self, link, range_header=None):
        self.read_count += 1
        name = Path(link.url).name
        for full, meta in self.files.items():
            if Path(full).name == name:
                yield meta['data']
                return
        raise KeyError(name)


class _RecordingBudget:
    def __init__(self):
        self.requests = []
        self.proxy_reservations = []

    def check_request(self, client_ip):
        self.requests.append(client_ip)

    def reserve_proxy_bytes(self, client_ip, byte_count):
        self.proxy_reservations.append((client_ip, byte_count))


class _TrackingStore:
    def __init__(self):
        self.waiting = threading.Event()
        self.release = threading.Event()
        self.closed = threading.Event()
        self.read_threads = []
        self.close_threads = []

    def resolve_link(self, path):
        return UpstreamLink('https://example.invalid/model.bin', {})

    def iter_bytes(self, link, range_header=None):
        self.read_threads.append(threading.current_thread().name)
        try:
            yield b'a'
            self.waiting.set()
            if not self.release.wait(5):
                raise RuntimeError('test_stream_release_timeout')
            yield b'b'
        finally:
            self.close_threads.append(threading.current_thread().name)
            self.closed.set()


class _ProxyService:
    def __init__(self, store):
        self.store = store

    def consume_proxy(self, token):
        return BoundCapability('detect/model.bin', 'a' * 64, 2, 999999.0)


class ServicePerformanceTests(unittest.TestCase):
    def test_manifest_ttl_cache_avoids_repeated_builds(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = _CountingStore()
            service = DistributionService(
                Path(temp_dir),
                store,
                manifest_ttl_seconds=60,
                clock=lambda: 100.0,
            )
            snapshots = [service.manifest() for _ in range(100)]
            self.assertTrue(all(item is snapshots[0] for item in snapshots))
            self.assertEqual(store.detect_lists, 1)
            self.assertEqual(store.read_count, 1)

            service.manifest(refresh=True)
            self.assertEqual(store.detect_lists, 2)
            self.assertEqual(store.read_count, 1)

    def test_same_app_instance_rebuilds_proxy_executor_after_lifespan_shutdown(self):
        from fastapi.testclient import TestClient

        class ReusableStore:
            def resolve_link(self, path):
                return UpstreamLink('https://example.invalid/model.bin', {})

            def iter_bytes(self, link, range_header=None):
                yield b'xx'

        with tempfile.TemporaryDirectory() as temp_dir:
            app = create_app(
                DistributionConfig(Path(temp_dir), openlist_token='test'),
                service=_ProxyService(ReusableStore()),
                budget=_RecordingBudget(),
            )
            responses = []
            for _ in range(2):
                with TestClient(app) as client:
                    response = client.get('/v1/proxy/token-value-for-test-123456')
                    responses.append((response.status_code, response.content))

            self.assertEqual(responses, [(200, b'xx'), (200, b'xx')])

    def _create_transactions(self, species_count):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = training_app.BrokerConfig(
                state_dir=Path(temp_dir),
                requests_per_minute=1000,
                daily_ip_bytes=10**9,
                daily_total_bytes=10**9,
            )
            broker = training_app.Broker(config, _MemoryDrive(), clock=lambda: 1000.0)
            species = [f'species-{index}' for index in range(species_count)]
            device_secret = 'd' * 43
            data = training_app.Submission(
                device_secret=device_secret,
                device_id=hashlib.sha256(device_secret.encode()).hexdigest()[:32],
                sample_id='a' * 32,
                revision=1,
                secret='s' * 43,
                species=species,
                image_bytes=1,
                annotation_bytes={name: 24 for name in species},
                classes_bytes={name: 16 for name in species},
            )
            original = training_app.write_transaction
            transactions = [0]
            statements = []

            @contextlib.contextmanager
            def counted(path, *, timeout=5):
                transactions[0] += 1
                with original(path, timeout=timeout) as db:
                    db.set_trace_callback(statements.append)
                    yield db

            with patch.object(training_app, 'write_transaction', counted):
                response = broker.create(data, 'client1')
            updates = sum(
                statement.lstrip().upper().startswith('UPDATE REVISIONS')
                for statement in statements
            )
            return len(response['targets']), transactions[0], updates

    def test_upload_target_persistence_is_batched_across_species(self):
        small = self._create_transactions(1)
        large = self._create_transactions(8)
        self.assertEqual(small[0], 3)
        self.assertEqual(large[0], 24)
        self.assertEqual(small[1], large[1])
        self.assertEqual(small[2], 1)
        self.assertEqual(large[2], 1)

    def test_proxy_stream_uses_dedicated_executor_and_closes_on_disconnect(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = _TrackingStore()
            budget = _RecordingBudget()
            app = create_app(
                DistributionConfig(Path(temp_dir), openlist_token='test'),
                service=_ProxyService(store),
                budget=budget,
            )
            routes = {getattr(route, 'path', None): route for route in app.routes}
            request = Request({
                'type': 'http',
                'method': 'GET',
                'path': '/v1/proxy/token',
                'raw_path': b'/v1/proxy/token',
                'query_string': b'',
                'headers': [],
                'client': ('203.0.113.10', 12345),
                'server': ('testserver', 80),
                'scheme': 'http',
            })
            response = routes['/v1/proxy/{token}'].endpoint(
                'token-value-for-test-123456',
                request,
            )
            scope = {
                'type': 'http',
                'asgi': {'version': '3.0', 'spec_version': '2.3'},
                'http_version': '1.1',
                'method': 'GET',
                'scheme': 'http',
                'path': '/v1/proxy/token',
                'raw_path': b'/v1/proxy/token',
                'root_path': '',
                'query_string': b'',
                'headers': [],
                'client': ('203.0.113.10', 12345),
                'server': ('testserver', 80),
            }

            async def exercise():
                messages = []
                first_body_sent = asyncio.Event()

                async def send(message):
                    messages.append(message)
                    if message['type'] == 'http.response.body' and message.get('body'):
                        first_body_sent.set()

                async def receive():
                    await first_body_sent.wait()
                    while not store.waiting.is_set():
                        await asyncio.sleep(0)
                    return {'type': 'http.disconnect'}

                async def release_when_waiting():
                    while not store.waiting.is_set():
                        await asyncio.sleep(0)
                    store.release.set()

                async with app.router.lifespan_context(app):
                    releaser = asyncio.create_task(release_when_waiting())
                    try:
                        await asyncio.wait_for(response(scope, receive, send), timeout=5)
                    finally:
                        store.release.set()
                        releaser.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await releaser
                return messages

            messages = asyncio.run(exercise())

            self.assertTrue(store.closed.is_set())
            self.assertTrue(store.read_threads)
            self.assertTrue(store.close_threads)
            self.assertTrue(all(name.startswith('neri-model-proxy') for name in store.read_threads))
            self.assertTrue(all(name.startswith('neri-model-proxy') for name in store.close_threads))
            self.assertEqual(messages[0]['status'], 200)
            self.assertIn(
                b'a',
                [
                    message.get('body')
                    for message in messages
                    if message['type'] == 'http.response.body'
                ],
            )
            self.assertEqual(budget.proxy_reservations, [('203.0.113.10', 2)])


if __name__ == '__main__':
    unittest.main()
