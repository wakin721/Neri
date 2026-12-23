import hashlib
import os
import tempfile
import unittest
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


if __name__ == '__main__':
    unittest.main()
