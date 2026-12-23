from system.backend import job_manager
from system.backend import validation_service
import asyncio
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi import FastAPI
from PIL import Image

from system.backend import services
from system.backend.models import ValidationBatchMarkRequest
from system.training.api import privacy_router
from system.training.policy import AGREEMENT_VERSION
from system.training.privacy import MODEL_NAME
from system.training.queue import TrainingQueue


async def asgi_request(app, method, path, body=None, origin=None):
    payload = json.dumps(body).encode() if body is not None else b''
    headers = [(b'content-type', b'application/json'), (b'host', b'localhost')]
    if origin:
        headers.append((b'origin', origin.encode()))
    messages = []
    async def receive():
        return {'type': 'http.request', 'body': payload, 'more_body': False}
    async def send(message):
        messages.append(message)
    await app({'type': 'http', 'asgi': {'version': '3.0'}, 'http_version': '1.1',
               'method': method, 'scheme': 'http', 'path': path, 'raw_path': path.encode(),
               'query_string': b'', 'root_path': '', 'headers': headers,
               'client': ('127.0.0.1', 5555), 'server': ('127.0.0.1', 721)}, receive, send)
    status = next(m['status'] for m in messages if m['type'] == 'http.response.start')
    content = b''.join(m.get('body', b'') for m in messages if m['type'] == 'http.response.body')
    return status, json.loads(content) if content else None


class PrivacyApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.queue = TrainingQueue(Path(self.temp.name) / 'state')
        self.app = FastAPI()
        self.app.include_router(privacy_router(lambda: self.queue))

    def tearDown(self):
        self.queue.stop()
        self.temp.cleanup()

    def request(self, method, body=None, origin=None):
        return asyncio.run(asgi_request(self.app, method, '/api/privacy', body, origin))

    def test_first_use_and_declining_participation(self):
        code, status = self.request('GET')
        self.assertEqual(code, 200)
        self.assertFalse(status['agreement_accepted'])
        code, status = self.request('PUT', {'agreement_version': AGREEMENT_VERSION, 'training_enabled': False})
        self.assertEqual(code, 200)
        self.assertTrue(status['participation_decided'])
        self.assertFalse(status['training_enabled'])

    def test_anonymous_id_is_public_stable_and_never_includes_upload_credentials(self):
        code, first = self.request('GET')
        self.assertEqual(code, 200)
        self.assertRegex(first['device_id'], r'^[a-f0-9]{32}$')
        _, declined = self.request('PUT', {'agreement_version': AGREEMENT_VERSION, 'training_enabled': False})
        self.assertEqual(declined['device_id'], first['device_id'])
        _, details = asyncio.run(asgi_request(self.app, 'GET', '/api/debug/training-upload'))
        self.assertEqual(details['status']['device_id'], first['device_id'])
        self.assertNotIn(self.queue._device_secret, json.dumps(details))
        self.assertNotIn('device_secret', json.dumps(details))

    def test_upload_diagnostics_read_current_settings_without_exposing_addresses(self):
        self.queue.debounce_seconds = 17
        self.queue.transport.timeout = 91
        self.queue.transport.base_url = 'https://private.example/secret-destination'
        self.queue.set_consent(AGREEMENT_VERSION, True)
        photo = Path(self.temp.name) / 'private-photo.jpg'
        Image.new('RGB', (40, 30), 'green').save(photo)
        self.queue.enqueue(photo, {'物种名称': '赤狐', '物种数量': 1})
        before = self.queue.status()
        with patch.object(self.queue.transport, '_request', side_effect=AssertionError('network called')), \
                patch('system.training.queue.prepare_sample', side_effect=AssertionError('image decoded')):
            code, details = asyncio.run(asgi_request(self.app, 'GET', '/api/debug/training-upload'))
        self.assertEqual(code, 200)
        self.assertEqual(details['status'], before)
        self.assertEqual(details['debounce_seconds'], 17)
        self.assertEqual(details['request_timeout_seconds'], 91)
        self.assertEqual(details['max_image_edge'], 2048)
        self.assertEqual(details['jpeg_quality'], 82)
        self.assertTrue(details['privacy_blurring']['required'])
        self.assertEqual(details['privacy_blurring']['model'], MODEL_NAME)
        self.assertEqual(details['privacy_blurring']['runtime'], 'LiteRT')
        self.assertFalse(details['privacy_blurring']['requires_pytorch'])
        self.assertFalse(details['worker_running'])
        serialized = json.dumps(details)
        for private_value in ('private.example', 'secret-destination', str(photo), 'secret', 'url', 'source_path'):
            self.assertNotIn(private_value, serialized)
        self.assertEqual(self.queue.status(), before)
        self.queue.set_consent(AGREEMENT_VERSION, False)
        _, updated = asyncio.run(asgi_request(self.app, 'GET', '/api/debug/training-upload'))
        self.assertFalse(updated['status']['training_enabled'])
        self.assertEqual(updated['status']['stats']['pending'], 0)

    def test_cannot_grant_consent_from_a_website_or_ambiguous_value(self):
        code, _ = self.request('PUT', {'agreement_version': AGREEMENT_VERSION, 'training_enabled': True}, 'https://untrusted.example')
        self.assertEqual(code, 403)
        code, _ = self.request('PUT', {'agreement_version': AGREEMENT_VERSION, 'training_enabled': 'false'})
        self.assertEqual(code, 422)
        self.assertFalse(self.queue.status()['training_enabled'])

    def test_stale_version_rejected_and_disable_persists(self):
        code, _ = self.request('PUT', {'agreement_version': 'old', 'training_enabled': True})
        self.assertEqual(code, 400)
        self.request('PUT', {'agreement_version': AGREEMENT_VERSION, 'training_enabled': True})
        code, status = self.request('PUT', {'agreement_version': AGREEMENT_VERSION, 'training_enabled': False})
        self.assertEqual(code, 200)
        self.assertFalse(status['training_enabled'])

    def test_batch_confirmation_preserves_each_photos_detection_data(self):
        self.queue.set_consent(AGREEMENT_VERSION, True)
        root = Path(self.temp.name)
        originals = []
        for name, species in [('a.jpg', '赤狐'), ('b.jpg', '野猪')]:
            photo = root / name
            Image.new('RGB', (40, 30), 'green').save(photo)
            data = {'物种名称': species, '物种数量': 1,
                    '检测框': [{'species': species, 'confidence': 0.9,
                                'bbox': [1, 2, 20, 25]}]}
            originals.append((photo, data, False))
        validation_service._persist_validation_updates(originals, root)
        request = ValidationBatchMarkRequest(
            input_path=str(root), file_paths=[str(p) for p, _, _ in originals],
            action='correct')
        with patch('system.training.get_queue', return_value=self.queue):
            results = services.mark_validation_items(request)
        self.assertTrue(all(item.validated for item in results))
        for photo, original, _ in originals:
            saved = job_manager._load_detection_data_for_path(photo, [root])
            self.assertEqual(saved['物种名称'], original['物种名称'])
            self.assertEqual(saved['检测框'], original['检测框'])
        self.assertEqual(self.queue.status()['stats']['pending'], 2)

    def test_saved_annotation_is_enqueued_and_failed_local_save_is_not(self):
        self.queue.set_consent(AGREEMENT_VERSION, True)
        photo = Path(self.temp.name) / 'animal.jpg'
        Image.new('RGB', (40, 30), 'green').save(photo)
        request = ValidationBatchMarkRequest(input_path=self.temp.name, file_paths=[str(photo)], species_name='赤狐')
        with patch('system.training.get_queue', return_value=self.queue):
            results = services.mark_validation_items(request)
        self.assertTrue(results[0].validated)
        self.assertEqual(self.queue.status()['stats']['pending'], 1)
        self.queue.clear_pending()
        with patch('system.training.get_queue', return_value=self.queue), patch.object(validation_service, '_persist_validation_updates', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                services.mark_validation_items(request)
        self.assertEqual(self.queue.status()['stats']['pending'], 0)


if __name__ == '__main__':
    unittest.main()
