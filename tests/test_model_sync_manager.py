import hashlib
import io
import os
import tempfile
import unittest
import urllib.error
from urllib.parse import urlsplit
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from system.model_sync.layout import get_model_layout
from system.model_sync.protocol import DownloadCapability, ModelManifest, ModelManifestEntry


class FakeClient:
    def __init__(self, manifest, direct_bytes=None, proxy_bytes=None, fail_direct=False, fail_proxy=False):
        self.manifest = manifest
        self.direct_bytes = direct_bytes or {}
        self.proxy_bytes = proxy_bytes or {}
        self.fail_direct = fail_direct
        self.fail_proxy = fail_proxy
        self.direct_attempts = 0
        self.proxy_attempts = 0

    def fetch_manifest(self):
        return self.manifest

    def request_download(self, manifest_id, entry):
        return DownloadCapability(
            entry.path, entry.size, entry.sha256,
            'https://foo.1drv.com/' + entry.path.replace('/', '_'), {},
            'A' * 43, 9999999999.0,
        )

    def proxy_url(self, token):
        return 'https://myneri.top/api/models/v1/proxy/' + token

    def download_to(self, url, headers, target, on_progress=None):
        is_proxy = '/proxy/' in url
        if is_proxy:
            self.proxy_attempts += 1
            if self.fail_proxy:
                raise RuntimeError('proxy fail')
            data = next(iter(self.proxy_bytes.values())) if self.proxy_bytes else b''
        else:
            self.direct_attempts += 1
            if self.fail_direct:
                raise RuntimeError('direct fail')
            data = next(iter(self.direct_bytes.values())) if self.direct_bytes else b''
        Path(target).write_bytes(data)
        if on_progress:
            on_progress(len(data), len(data))


def entry(path, data):
    return ModelManifestEntry(path, len(data), hashlib.sha256(data).hexdigest())


class ManagerTests(unittest.TestCase):
    def test_sync_revalidates_same_size_same_time_replacement_after_restart(self):
        from system.model_sync.manager import ModelSyncManager
        from system.model_sync.state import load_state
        data = b'fresh'
        manifest = ModelManifest('a' * 64, (entry('detect/a.pt', data),))
        with tempfile.TemporaryDirectory() as td:
            layout = get_model_layout(Path(td) / 'res')
            client = FakeClient(manifest, direct_bytes={'detect/a.pt': data})
            target = layout.detect_sync / 'a.pt'
            target.write_bytes(data)
            first = ModelSyncManager(layout, client)
            self.assertEqual(first.sync_once_for_test().state, 'completed')
            stamp = load_state(layout.state_file).files['detect/a.pt']
            warm = ModelSyncManager(layout, client)
            with patch.object(warm, '_sha256', wraps=warm._sha256) as reread:
                self.assertEqual(warm.sync_once_for_test().state, 'completed')
                if stamp.file_id:
                    reread.assert_not_called()
            replacement = layout.detect_sync / 'tmp'
            replacement.write_bytes(b'wrong')
            os.utime(replacement, ns=(stamp.mtime_ns, stamp.mtime_ns))
            os.replace(replacement, target)
            self.assertEqual(target.stat().st_mtime_ns, stamp.mtime_ns)
            self.assertEqual(ModelSyncManager(layout, client).sync_once_for_test().state, 'completed')
            self.assertEqual(target.read_bytes(), data)
            self.assertEqual(client.direct_attempts, 1)

    def test_sync_promotes_legacy_file_stamp_only_after_hashing(self):
        from system.model_sync.manager import ModelSyncManager
        from system.model_sync.state import SyncState, VerifiedFileState, load_state, save_state
        data = b'fresh'
        model = entry('detect/a.pt', data)
        with tempfile.TemporaryDirectory() as td:
            layout = get_model_layout(Path(td) / 'res')
            client = FakeClient(ModelManifest('a' * 64, (model,)))
            target = layout.detect_sync / 'a.pt'
            target.write_bytes(data)
            old = VerifiedFileState(len(data), target.stat().st_mtime_ns, model.sha256)
            save_state(layout.state_file, SyncState(files={model.path: old}))
            manager = ModelSyncManager(layout, client)
            with patch.object(manager, '_sha256', wraps=manager._sha256) as reread:
                self.assertEqual(manager.sync_once_for_test().state, 'completed')
                reread.assert_called_once_with(target)
            self.assertEqual(client.direct_attempts, 0)
            self.assertIsNotNone(load_state(layout.state_file).files[model.path].file_id)

    def test_sync_does_not_attest_late_replacement_or_prune_stale_files(self):
        from system.model_sync.manager import ModelSyncManager
        data = b'fresh'
        manifest = ModelManifest('a' * 64, (entry('detect/a.pt', data), entry('detect/b.pt', data)))
        with tempfile.TemporaryDirectory() as td:
            layout = get_model_layout(Path(td) / 'res')
            client = FakeClient(manifest, direct_bytes={'detect/b.pt': data})
            target = layout.detect_sync / 'a.pt'
            stale = layout.detect_sync / 'stale.pt'
            target.write_bytes(data)
            stale.write_bytes(b'keep')
            download = client.download_to

            def during_download(*args, **kwargs):
                stamp = target.stat().st_mtime_ns
                replacement = target.with_suffix('.new')
                replacement.write_bytes(b'wrong')
                os.utime(replacement, ns=(stamp, stamp))
                os.replace(replacement, target)
                return download(*args, **kwargs)

            client.download_to = during_download
            status = ModelSyncManager(layout, client).sync_once_for_test()
            self.assertEqual(status.state, 'failed')
            self.assertIn('model_changed_during_sync', status.error)
            self.assertFalse(layout.state_file.exists())
            self.assertEqual(stale.read_bytes(), b'keep')

    def test_streaming_integrity_checks_both_attempts_without_rereading_valid_download(self):
        from system.model_sync.client import ModelDistributionClient
        from system.model_sync.manager import ModelSyncManager
        from tests.test_model_sync_client import _FakeResponse

        wanted = b'new'
        manifest = ModelManifest('a' * 64, (entry('detect/a.pt', wanted),))
        for proxy_data in (wanted, b'bad'):
            with self.subTest(proxy_data=proxy_data), tempfile.TemporaryDirectory() as td:
                urls = []

                def opener(request, timeout):
                    urls.append(request.full_url)
                    data = proxy_data if '/proxy/' in request.full_url else b'bad'
                    return _FakeResponse(chunks=[data[:1], data[1:], b''])

                layout = get_model_layout(Path(td) / 'res')
                target = layout.detect_sync / 'a.pt'
                target.write_bytes(b'old model')
                client = FakeClient(manifest)
                client.download_to = ModelDistributionClient(opener=opener).download_to
                manager = ModelSyncManager(layout, client)
                with patch.object(manager, '_sha256', wraps=manager._sha256) as reread:
                    status = manager.sync_once_for_test()
                    reread.assert_not_called()
                self.assertEqual(len(urls), 2)
                self.assertIn('/proxy/', urls[1])
                self.assertFalse(Path(str(target) + '.part').exists())
                if proxy_data == wanted:
                    self.assertEqual(status.state, 'completed')
                    self.assertEqual(target.read_bytes(), wanted)
                else:
                    self.assertEqual(status.state, 'failed')
                    self.assertEqual(target.read_bytes(), b'old model')

    def test_candidate_integrity_uses_fstat_for_path_stat_ctime_mismatch(self):
        from system.model_sync.client import DownloadedFile
        from system.model_sync.manager import ModelSyncManager

        data = b'new'
        manifest = ModelManifest('a' * 64, (entry('detect/a.pt', data),))
        with tempfile.TemporaryDirectory() as td:
            part = Path(td) / 'a.pt.part'
            client = FakeClient(manifest)
            written = None

            def download(url, headers, target, on_progress=None):
                nonlocal written
                Path(target).write_bytes(data)
                with open(target, 'rb') as handle:
                    written = os.fstat(handle.fileno())
                return DownloadedFile(len(data), hashlib.sha256(data).hexdigest(), written)

            client.download_to = download
            manager = ModelSyncManager(get_model_layout(Path(td) / 'res'), client)
            real_path_stat = Path.stat

            def shifted_path_stat(path, *args, **kwargs):
                result = real_path_stat(path, *args, **kwargs)
                if path != part:
                    return result
                return SimpleNamespace(
                    st_dev=result.st_dev,
                    st_ino=result.st_ino,
                    st_size=result.st_size,
                    st_mtime_ns=result.st_mtime_ns,
                    st_ctime_ns=written.st_ctime_ns + 1,
                )

            with patch.object(Path, 'stat', shifted_path_stat), patch.object(manager, '_sha256') as reread:
                manager._download_candidate('https://foo.1drv.com/a', {}, part, manifest.files[0])
                reread.assert_not_called()

    def test_candidate_integrity_rejects_replaced_candidate_after_download(self):
        from system.model_sync.client import DownloadedFile
        from system.model_sync.manager import ModelSyncManager

        wanted = b'new'
        manifest = ModelManifest('a' * 64, (entry('detect/a.pt', wanted),))
        with tempfile.TemporaryDirectory() as td:
            part = Path(td) / 'a.pt.part'
            replacement = Path(td) / 'replacement'
            client = FakeClient(manifest)

            def download(url, headers, target, on_progress=None):
                Path(target).write_bytes(wanted)
                with open(target, 'rb') as handle:
                    written = os.fstat(handle.fileno())
                replacement.write_bytes(b'bad')
                os.replace(replacement, target)
                return DownloadedFile(len(wanted), hashlib.sha256(wanted).hexdigest(), written)

            client.download_to = download
            manager = ModelSyncManager(get_model_layout(Path(td) / 'res'), client)
            with patch.object(manager, '_sha256', wraps=manager._sha256) as reread:
                with self.assertRaisesRegex(ValueError, 'download_integrity_mismatch'):
                    manager._download_candidate('https://foo.1drv.com/a', {}, part, manifest.files[0])
                reread.assert_called_once_with(part)

    def test_candidate_integrity_rechecks_ctime_change_before_accepting_stream_digest(self):
        from system.model_sync.client import DownloadedFile
        from system.model_sync.manager import ModelSyncManager

        wanted = b'new'
        manifest = ModelManifest('a' * 64, (entry('detect/a.pt', wanted),))
        with tempfile.TemporaryDirectory() as td:
            part = Path(td) / 'a.pt.part'
            client = FakeClient(manifest)
            written = None
            real_fstat = os.fstat

            def download(url, headers, target, on_progress=None):
                nonlocal written
                Path(target).write_bytes(wanted)
                with open(target, 'rb') as handle:
                    written = real_fstat(handle.fileno())
                Path(target).write_bytes(b'bad')
                return DownloadedFile(len(wanted), hashlib.sha256(wanted).hexdigest(), written)

            client.download_to = download
            manager = ModelSyncManager(get_model_layout(Path(td) / 'res'), client)

            def changed_fstat(fd):
                current = real_fstat(fd)
                return SimpleNamespace(
                    st_dev=current.st_dev,
                    st_ino=current.st_ino,
                    st_size=current.st_size,
                    st_mtime_ns=written.st_mtime_ns,
                    st_ctime_ns=written.st_ctime_ns + 1,
                )

            with patch.object(os, 'fstat', changed_fstat), patch.object(manager, '_sha256', wraps=manager._sha256) as reread:
                with self.assertRaisesRegex(ValueError, 'download_integrity_mismatch'):
                    manager._download_candidate('https://foo.1drv.com/a', {}, part, manifest.files[0])
                reread.assert_called_once_with(part)

    def test_direct_success_atomically_replaces_target(self):
        from system.model_sync.manager import ModelSyncManager
        data = b'new-model'
        manifest = ModelManifest('a' * 64, (entry('detect/a.pt', data),))
        with tempfile.TemporaryDirectory() as td:
            layout = get_model_layout(Path(td) / 'res')
            target = layout.detect_sync / 'a.pt'
            target.write_bytes(b'old')
            manager = ModelSyncManager(layout, FakeClient(manifest, direct_bytes={'detect/a.pt': data}))
            status = manager.sync_once_for_test()
            self.assertEqual(target.read_bytes(), data)
            self.assertEqual(status.state, 'completed')
            self.assertFalse(Path(str(target) + '.part').exists())

    def test_direct_failure_falls_back_to_proxy(self):
        from system.model_sync.manager import ModelSyncManager
        data = b'proxy-model'
        manifest = ModelManifest('b' * 64, (entry('detect/a.pt', data),))
        client = FakeClient(manifest, proxy_bytes={'detect/a.pt': data}, fail_direct=True)
        with tempfile.TemporaryDirectory() as td:
            layout = get_model_layout(Path(td) / 'res')
            status = ModelSyncManager(layout, client).sync_once_for_test()
            self.assertEqual((layout.detect_sync / 'a.pt').read_bytes(), data)
            self.assertEqual(client.direct_attempts, 1)
            self.assertEqual(client.proxy_attempts, 1)
            self.assertEqual(status.state, 'completed')

    def test_dual_failure_preserves_old_and_skips_all_stale_deletion(self):
        from system.model_sync.manager import ModelSyncManager
        wanted = b'new'
        manifest = ModelManifest('c' * 64, (entry('detect/a.pt', wanted),))
        client = FakeClient(manifest, fail_direct=True, fail_proxy=True)
        with tempfile.TemporaryDirectory() as td:
            layout = get_model_layout(Path(td) / 'res')
            target = layout.detect_sync / 'a.pt'; target.write_bytes(b'old')
            stale = layout.cls_sync / 'stale.pt'; stale.write_bytes(b'stale')
            user = layout.detect_user / 'mine.pt'; user.write_bytes(b'user')
            status = ModelSyncManager(layout, client).sync_once_for_test()
            self.assertEqual(target.read_bytes(), b'old')
            self.assertTrue(stale.exists())
            self.assertTrue(user.exists())
            self.assertEqual(status.state, 'failed')

    def test_success_removes_only_stale_sync_and_retains_missing_tracker(self):
        from system.model_sync.manager import ModelSyncManager
        manifest = ModelManifest('d' * 64, ())
        with tempfile.TemporaryDirectory() as td:
            layout = get_model_layout(Path(td) / 'res')
            stale = layout.detect_sync / 'stale.pt'; stale.write_bytes(b'stale')
            user = layout.detect_user / 'mine.pt'; user.write_bytes(b'user')
            placeholders = [layout.detect_sync / '.gitkeep', layout.cls_sync / '.gitkeep']
            for placeholder in placeholders:
                placeholder.touch()
            layout.tracker.write_text('old tracker')
            status = ModelSyncManager(layout, FakeClient(manifest)).sync_once_for_test()
            self.assertFalse(stale.exists())
            self.assertTrue(user.exists())
            self.assertTrue(all(placeholder.is_file() for placeholder in placeholders))
            self.assertEqual(layout.tracker.read_text(), 'old tracker')
            self.assertEqual(status.state, 'completed')

    def test_stale_manifest_refreshes_and_reconciles_before_pruning(self):
        from system.model_sync.client import StaleManifestError
        from system.model_sync.manager import ModelSyncManager
        from system.model_sync.state import load_state

        old = b'old1'
        new = b'new1'
        added = b'plus'
        first = ModelManifest('1' * 64, (
            entry('detect/a.pt', old),
            entry('detect/b.pt', b'gone'),
        ))
        second = ModelManifest('2' * 64, (
            entry('detect/a.pt', new),
            entry('detect/c.pt', added),
        ))
        payloads = {
            (first.manifest_id, 'detect/a.pt'): old,
            (second.manifest_id, 'detect/a.pt'): new,
            (second.manifest_id, 'detect/c.pt'): added,
        }

        class RecoveringClient:
            def __init__(self):
                self.fetch_calls = 0
                self.downloads = []

            def fetch_manifest(self):
                self.fetch_calls += 1
                return first if self.fetch_calls == 1 else second

            def request_download(self, manifest_id, model):
                if manifest_id == first.manifest_id and model.path == 'detect/b.pt':
                    raise StaleManifestError('stale_manifest')
                return DownloadCapability(
                    model.path,
                    model.size,
                    model.sha256,
                    f'https://foo.1drv.com/{manifest_id}/{model.path}',
                    {},
                    'A' * 43,
                    9999999999.0,
                )

            def proxy_url(self, token):
                raise AssertionError('proxy should not be used')

            def download_to(self, url, headers, target, on_progress=None):
                manifest_id, logical = urlsplit(url).path.lstrip('/').split('/', 1)
                self.downloads.append((manifest_id, logical))
                data = payloads[(manifest_id, logical)]
                Path(target).write_bytes(data)
                if on_progress:
                    on_progress(len(data), len(data))

        with tempfile.TemporaryDirectory() as td:
            layout = get_model_layout(Path(td) / 'res')
            removed = layout.detect_sync / 'removed.pt'
            removed.write_bytes(b'remove after successful refresh')
            client = RecoveringClient()
            status = ModelSyncManager(layout, client).sync_once_for_test()

            self.assertEqual(status.state, 'completed')
            self.assertEqual(client.fetch_calls, 2)
            self.assertEqual(status.manifest_id, second.manifest_id)
            self.assertEqual((layout.detect_sync / 'a.pt').read_bytes(), new)
            self.assertEqual((layout.detect_sync / 'c.pt').read_bytes(), added)
            self.assertFalse(removed.exists())
            self.assertEqual(client.downloads, [
                (first.manifest_id, 'detect/a.pt'),
                (second.manifest_id, 'detect/a.pt'),
                (second.manifest_id, 'detect/c.pt'),
            ])
            saved = load_state(layout.state_file)
            self.assertEqual(saved.manifest_id, second.manifest_id)
            self.assertEqual(set(saved.files), {'detect/a.pt', 'detect/c.pt'})

    def test_stale_manifest_refresh_is_bounded_and_preserves_local_files(self):
        from system.model_sync.client import StaleManifestError
        from system.model_sync.manager import ModelSyncManager

        class AlwaysStaleClient:
            def __init__(self):
                self.fetch_calls = 0

            def fetch_manifest(self):
                self.fetch_calls += 1
                model = entry('detect/a.pt', b'wanted')
                return ModelManifest(f'{self.fetch_calls:064x}', (model,))

            def request_download(self, manifest_id, model):
                raise StaleManifestError('stale_manifest')

            def proxy_url(self, token):
                raise AssertionError('proxy should not be used')

            def download_to(self, url, headers, target, on_progress=None):
                raise AssertionError('download should not be used')

        with tempfile.TemporaryDirectory() as td:
            layout = get_model_layout(Path(td) / 'res')
            existing = layout.detect_sync / 'a.pt'
            existing.write_bytes(b'keep')
            stale = layout.detect_sync / 'stale.pt'
            stale.write_bytes(b'do not prune')
            client = AlwaysStaleClient()
            status = ModelSyncManager(layout, client).sync_once_for_test()

            self.assertEqual(status.state, 'failed')
            self.assertIn('stale_manifest', status.error)
            self.assertLessEqual(client.fetch_calls, 4)
            self.assertGreaterEqual(client.fetch_calls, 2)
            self.assertEqual(existing.read_bytes(), b'keep')
            self.assertEqual(stale.read_bytes(), b'do not prune')

    def test_non_stale_download_error_does_not_refresh_manifest(self):
        from system.model_sync.client import ModelDistributionError
        from system.model_sync.manager import ModelSyncManager

        class MismatchClient:
            def __init__(self):
                self.fetch_calls = 0

            def fetch_manifest(self):
                self.fetch_calls += 1
                return ModelManifest(f'{self.fetch_calls:064x}', (
                    entry('detect/a.pt', b'keep'),
                ))

            def request_download(self, manifest_id, model):
                raise ModelDistributionError('checksum_mismatch')

            def proxy_url(self, token):
                raise AssertionError('proxy should not be used')

            def download_to(self, url, headers, target, on_progress=None):
                raise AssertionError('download should not be used')

        with tempfile.TemporaryDirectory() as td:
            layout = get_model_layout(Path(td) / 'res')
            stale = layout.detect_sync / 'stale.pt'
            stale.write_bytes(b'do not prune')
            client = MismatchClient()
            status = ModelSyncManager(layout, client).sync_once_for_test()

            self.assertEqual(status.state, 'failed')
            self.assertEqual(client.fetch_calls, 1)
            self.assertEqual(stale.read_bytes(), b'do not prune')
            self.assertIn('detect/a.pt', status.error)

    def test_proxy_refresh_race_reloads_changed_manifest(self):
        from system.model_sync.client import ModelDistributionClient
        from system.model_sync.manager import ModelSyncManager
        from tests.test_model_sync_client import _FakeResponse

        old = b'old'
        cases = (
            ('same-size-content-race', b'new', False),
            ('different-size-content-race', b'newer', False),
            ('proxy-409-stale', b'new', True),
        )
        for label, new, stale_proxy in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as td:
                first = ModelManifest('1' * 64, (entry('detect/a.pt', old),))
                second = ModelManifest('2' * 64, (entry('detect/a.pt', new),))

                class RacingClient:
                    def __init__(self):
                        self.fetch_calls = 0
                        self.proxy_tokens = []
                        self.downloader = ModelDistributionClient(
                            'https://example.invalid/api/models/v1',
                            opener=self._opener,
                        )

                    def fetch_manifest(self):
                        self.fetch_calls += 1
                        return first if self.fetch_calls == 1 else second

                    def request_download(self, manifest_id, model):
                        token = 'A' * 43 if manifest_id == first.manifest_id else 'B' * 43
                        return DownloadCapability(
                            model.path,
                            model.size,
                            model.sha256,
                            'https://foo.1drv.com/' + model.path.replace('/', '_'),
                            {},
                            token,
                            9999999999.0,
                        )

                    def proxy_url(self, token):
                        return 'https://example.invalid/api/models/v1/proxy/' + token

                    def _opener(self, request, timeout):
                        path = urlsplit(request.full_url).path
                        if path.startswith('/api/models/v1/proxy/'):
                            token = path.rsplit('/', 1)[-1]
                            self.proxy_tokens.append(token)
                            if stale_proxy and token == 'A' * 43:
                                raise urllib.error.HTTPError(
                                    request.full_url,
                                    409,
                                    'Conflict',
                                    {'Content-Type': 'application/json'},
                                    io.BytesIO(b'{"detail":"stale_manifest"}'),
                                )
                            return _FakeResponse(new)
                        raise OSError('simulated direct transfer failure')

                    def download_to(self, url, headers, target, on_progress=None):
                        return self.downloader.download_to(
                            url, headers, target, on_progress
                        )

                layout = get_model_layout(Path(td) / 'res')
                target = layout.detect_sync / 'a.pt'
                target.write_bytes(b'keep')
                client = RacingClient()
                status = ModelSyncManager(layout, client).sync_once_for_test()

                self.assertEqual(status.state, 'completed', status.error)
                self.assertEqual(client.fetch_calls, 2)
                self.assertEqual(client.proxy_tokens, ['A' * 43, 'B' * 43])
                self.assertEqual(target.read_bytes(), new)
                self.assertFalse(Path(str(target) + '.part').exists())

    def test_unchanged_manifest_integrity_failure_is_not_retried(self):
        from system.model_sync.client import ModelDistributionClient
        from system.model_sync.manager import ModelSyncManager
        from tests.test_model_sync_client import _FakeResponse

        wanted = b'good'
        corrupt = b'evil'
        manifest = ModelManifest('a' * 64, (entry('detect/a.pt', wanted),))

        class CorruptClient:
            def __init__(self):
                self.fetch_calls = 0
                self.proxy_attempts = 0
                self.downloader = ModelDistributionClient(
                    'https://example.invalid/api/models/v1',
                    opener=self._opener,
                )

            def fetch_manifest(self):
                self.fetch_calls += 1
                return manifest

            def request_download(self, manifest_id, model):
                return DownloadCapability(
                    model.path,
                    model.size,
                    model.sha256,
                    'https://foo.1drv.com/' + model.path.replace('/', '_'),
                    {},
                    'A' * 43,
                    9999999999.0,
                )

            def proxy_url(self, token):
                return 'https://example.invalid/api/models/v1/proxy/' + token

            def _opener(self, request, timeout):
                path = urlsplit(request.full_url).path
                if path.startswith('/api/models/v1/proxy/'):
                    self.proxy_attempts += 1
                    return _FakeResponse(corrupt)
                raise OSError('simulated direct transfer failure')

            def download_to(self, url, headers, target, on_progress=None):
                return self.downloader.download_to(
                    url, headers, target, on_progress
                )

        with tempfile.TemporaryDirectory() as td:
            layout = get_model_layout(Path(td) / 'res')
            target = layout.detect_sync / 'a.pt'
            target.write_bytes(b'keep')
            client = CorruptClient()
            status = ModelSyncManager(layout, client).sync_once_for_test()

            self.assertEqual(status.state, 'failed')
            self.assertIn('detect/a.pt', status.error)
            self.assertEqual(client.fetch_calls, 2)
            self.assertEqual(client.proxy_attempts, 1)
            self.assertEqual(target.read_bytes(), b'keep')
            self.assertFalse(Path(str(target) + '.part').exists())

    def test_long_sync_past_manifest_ttl_reuses_published_snapshot(self):
        from fastapi.testclient import TestClient
        from server.model_distribution.app import create_app
        from server.model_distribution.config import DistributionConfig
        from server.model_distribution.service import DistributionService
        from server.model_distribution.storage import RemoteEntry, StorageError, UpstreamLink
        from system.model_sync.client import ModelDistributionClient
        from system.model_sync.manager import ModelSyncManager

        class LongSyncStore:
            def __init__(self):
                self.files = {
                    '/Neri_Data/Model/detect/a.pt': {'data': b'a' * 4096, 'modified': None},
                    '/Neri_Data/Model/detect/b.pt': {'data': b'b' * 4096, 'modified': None},
                }
                self.list_calls = 0
                self.read_count = 0
                self.unavailable = False

            def list_dir(self, path):
                self.list_calls += 1
                if self.unavailable:
                    raise StorageError('simulated listing unavailable')
                if not path.endswith('/detect'):
                    return []
                return [
                    RemoteEntry(Path(full).name, len(meta['data']), meta['modified'], False)
                    for full, meta in sorted(self.files.items())
                ]

            def stat(self, path):
                return None

            def resolve_link(self, path):
                return UpstreamLink('https://files.invalid/' + path, {})

            def iter_bytes(self, link, range_header=None):
                self.read_count += 1
                name = Path(link.url).name
                for full, meta in self.files.items():
                    if Path(full).name == name:
                        yield meta['data']
                        return
                raise KeyError(name)

        for failure_mode in ('unrelated-file', 'directory-outage'):
            with self.subTest(failure_mode=failure_mode), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                state_dir = root / 'distribution'
                state_dir.mkdir()
                store = LongSyncStore()
                now = [1000.0]
                service = DistributionService(
                    state_dir,
                    store,
                    manifest_ttl_seconds=60,
                    clock=lambda: now[0],
                )
                config = DistributionConfig(
                    state_dir=state_dir,
                    openlist_token='fixture',
                    requests_per_minute=100,
                    daily_proxy_ip_bytes=999999,
                    daily_proxy_total_bytes=999999,
                )
                app = create_app(config=config, service=service)
                calls = []
                proxied = 0
                with TestClient(app, raise_server_exceptions=False) as api:
                    def opener(request, timeout):
                        nonlocal proxied
                        path = urlsplit(request.full_url).path
                        response = api.request(
                            request.method,
                            path,
                            content=request.data,
                            headers=dict(request.header_items()),
                        )
                        kind = 'proxy' if '/proxy/' in path else path.rsplit('/', 1)[-1]
                        calls.append((kind, response.status_code, timeout))
                        if response.status_code >= 400:
                            raise urllib.error.HTTPError(
                                request.full_url,
                                response.status_code,
                                response.text,
                                response.headers,
                                io.BytesIO(response.content),
                            )
                        if kind == 'proxy':
                            proxied += 1
                            now[0] += 61
                            if failure_mode == 'unrelated-file':
                                store.files['/Neri_Data/Model/detect/extra.pt'] = {
                                    'data': b'extra',
                                    'modified': None,
                                }
                            else:
                                store.unavailable = True
                        stream = io.BytesIO(response.content)
                        stream.status = response.status_code
                        stream.headers = response.headers
                        return stream

                    client = ModelDistributionClient(
                        'http://testserver/v1',
                        opener=opener,
                    )
                    layout = get_model_layout(root / 'res')
                    status = ModelSyncManager(layout, client).sync_once_for_test()

                self.assertEqual(status.state, 'completed')
                self.assertEqual(
                    sorted(path.name for path in layout.detect_sync.glob('*.pt')),
                    ['a.pt', 'b.pt'],
                )
                self.assertEqual(store.list_calls, 2)
                self.assertEqual(store.read_count - proxied, 2)
                self.assertEqual(
                    [status_code for kind, status_code, _ in calls if kind == 'direct'],
                    [200, 200],
                )
                self.assertNotIn(409, [status_code for _, status_code, _ in calls])
                self.assertNotIn(500, [status_code for _, status_code, _ in calls])

    def test_long_sync_recovers_after_real_manifest_refresh(self):
        from fastapi.testclient import TestClient
        from server.model_distribution.app import create_app
        from server.model_distribution.config import DistributionConfig
        from server.model_distribution.service import DistributionService
        from server.model_distribution.storage import RemoteEntry, UpstreamLink
        from system.model_sync.client import ModelDistributionClient
        from system.model_sync.manager import ModelSyncManager

        class RefreshStore:
            def __init__(self):
                self.files = {
                    '/Neri_Data/Model/detect/a.pt': {'data': b'a' * 4096, 'modified': 'v1'},
                    '/Neri_Data/Model/detect/b.pt': {'data': b'b' * 4096, 'modified': 'v1'},
                }
                self.list_calls = 0
                self.read_count = 0

            def list_dir(self, path):
                self.list_calls += 1
                if not path.endswith('/detect'):
                    return []
                return [
                    RemoteEntry(Path(full).name, len(meta['data']), meta['modified'], False)
                    for full, meta in sorted(self.files.items())
                ]

            def stat(self, path):
                return None

            def resolve_link(self, path):
                return UpstreamLink('https://files.invalid/' + path, {})

            def iter_bytes(self, link, range_header=None):
                self.read_count += 1
                name = Path(link.url).name
                for full, meta in self.files.items():
                    if Path(full).name == name:
                        yield meta['data']
                        return
                raise KeyError(name)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            state_dir = root / 'distribution'
            state_dir.mkdir()
            store = RefreshStore()
            now = [1000.0]
            service = DistributionService(
                state_dir,
                store,
                manifest_ttl_seconds=60,
                clock=lambda: now[0],
            )
            config = DistributionConfig(
                state_dir=state_dir,
                openlist_token='fixture',
                requests_per_minute=100,
                daily_proxy_ip_bytes=999999,
                daily_proxy_total_bytes=999999,
            )
            app = create_app(config=config, service=service)
            calls = []
            proxied = 0
            with TestClient(app, raise_server_exceptions=False) as api:
                def opener(request, timeout):
                    nonlocal proxied
                    path = urlsplit(request.full_url).path
                    response = api.request(
                        request.method,
                        path,
                        content=request.data,
                        headers=dict(request.header_items()),
                    )
                    kind = 'proxy' if '/proxy/' in path else path.rsplit('/', 1)[-1]
                    calls.append((kind, response.status_code, timeout))
                    if response.status_code >= 400:
                        raise urllib.error.HTTPError(
                            request.full_url,
                            response.status_code,
                            response.text,
                            response.headers,
                            io.BytesIO(response.content),
                        )
                    if kind == 'proxy':
                        proxied += 1
                        if proxied == 1:
                            now[0] += 61
                            store.files['/Neri_Data/Model/detect/c.pt'] = {
                                'data': b'c' * 4096,
                                'modified': 'v1',
                            }
                            refreshed = api.get('/v1/manifest?refresh=1')
                            self.assertEqual(refreshed.status_code, 200)
                    stream = io.BytesIO(response.content)
                    stream.status = response.status_code
                    stream.headers = response.headers
                    return stream

                client = ModelDistributionClient('http://testserver/v1', opener=opener)
                layout = get_model_layout(root / 'res')
                status = ModelSyncManager(layout, client).sync_once_for_test()

            self.assertEqual(status.state, 'completed')
            self.assertEqual(
                sorted(path.name for path in layout.detect_sync.glob('*.pt')),
                ['a.pt', 'b.pt', 'c.pt'],
            )
            self.assertEqual(store.list_calls, 4)
            self.assertEqual(store.read_count - proxied, 3)
            self.assertEqual(
                [status_code for kind, status_code, _ in calls if kind == 'direct'],
                [200, 409, 200, 200],
            )
            self.assertIn(('manifest', 200, 900), calls)


if __name__ == '__main__':
    unittest.main()
