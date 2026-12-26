import io
import json
import hashlib
import unittest

from system.training.transport import HttpTransport, UploadError, UploadCancelled


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.transport = HttpTransport()
        self.job = {
            'device_secret': 'd' * 43,
            'device_id': hashlib.sha256(('d' * 43).encode()).hexdigest()[:32],
            'sample_id': 'a' * 32,
            'revision': 1,
            'secret': 's' * 43,
            'payload': {'species': ['赤狐']},
        }
        self.response = {'sample_id': self.job['sample_id'], 'revision': 1,
                         'device_id': self.job['device_id']}
        self.configure_species(self.job['payload']['species'])
        self.calls = []

        def request(url, method, body=None, headers=None):
            self.calls.append((url, method, body, headers))
            return self.response if url.endswith('/v1/submissions') else {'status': 'complete'}

        self.transport._request = request

    @staticmethod
    def package(label='0 0.5 0.5 1.0 1.0\n', class_name='Vulpes_vulpes\n', species=('赤狐',)):
        return json.dumps({
            'yolo_labels': {name: label for name in species},
            'yolo_classes': {name: class_name for name in species},
        }, ensure_ascii=False).encode()

    def configure_species(self, species):
        self.job['payload']['species'] = list(species)
        self.targets = [
            {
                'kind': kind,
                'species': name,
                'chunk_size': 5242880,
                'upload_url': 'https://my.microsoftpersonalcontent.com/upload/' + token,
                'cancel_url': self.transport.base_url + '/v1/uploads/' + token,
            }
            for index, name in enumerate(species)
            for kind, prefix in [('image', 'i'), ('annotation', 'a'), ('classes', 'c')]
            for token in [f'{prefix}{index}'.ljust(43, prefix)]
        ]
        self.response['targets'] = self.targets

    def test_committed_retry_receipt_finishes_without_resending(self):
        self.response.update(already_complete=True, targets=[])
        self.transport.upload(self.job, b'photo', self.package(), lambda: True)
        self.assertEqual(len(self.calls), 1)

    def test_receipt_must_match_sample_and_revision(self):
        self.response.update(already_complete=True, targets=[], revision=2)
        with self.assertRaises(UploadError):
            self.transport.upload(self.job, b'photo', self.package(), lambda: True)

    def test_receipt_must_confirm_device_folder_and_secret_only_goes_to_broker(self):
        self.transport.upload(self.job, b'photo', self.package(), lambda: True)
        authorization = json.loads(self.calls[0][2])
        self.assertEqual(authorization['device_id'], self.job['device_id'])
        self.assertEqual(authorization['device_secret'], self.job['device_secret'])
        for url, method, body, headers in self.calls[1:]:
            self.assertNotIn(self.job['device_secret'].encode(), body or b'')
        self.calls.clear()
        self.response.pop('device_id')
        with self.assertRaisesRegex(UploadError, 'invalid_submission_receipt'):
            self.transport.upload(self.job, b'photo', self.package(), lambda: True)
        self.assertFalse(any(call[1] == 'PUT' for call in self.calls))

    def test_only_microsoft_receives_photo_and_yolo_bytes_in_bounded_chunks(self):
        photo = b'x' * (5242880 + 7)
        label = '0 0.5 0.5 1.0 1.0\n'
        classes = 'Vulpes_vulpes\n'
        self.transport.upload(self.job, photo, self.package(label, classes), lambda: True)
        puts = [call for call in self.calls if call[1] == 'PUT']
        self.assertEqual(
            [len(call[2]) for call in puts],
            [5242880, 7, len(label.encode()), len(classes.encode())],
        )
        self.assertEqual(puts[1][3]['Content-Range'], 'bytes 5242880-5242886/5242887')
        self.assertTrue(all('Authorization' not in call[3] for call in puts))
        self.assertTrue(all(call[0].startswith('https://my.microsoftpersonalcontent.com/') for call in puts))
        self.assertFalse(any(call[1] == 'DELETE' for call in self.calls))
        self.targets[0]['upload_url'] = 'https://myneri.top/api/training/upload-photos'
        with self.assertRaises(UploadError):
            self.transport.upload(self.job, photo, self.package(), lambda: True)

    def test_cancellation_sends_one_delete_for_multi_species_revision(self):
        species = ('赤狐', '狼', '兔')
        self.configure_species(species)
        checks = iter([True, False])
        with self.assertRaises(UploadCancelled):
            self.transport.upload(
                self.job, b'photo', self.package(species=species), lambda: next(checks)
            )
        deletes = [call for call in self.calls if call[1] == 'DELETE']
        self.assertEqual(deletes, [(self.targets[0]['cancel_url'], 'DELETE', None, None)])
        self.assertFalse(any(call[1] == 'PUT' for call in self.calls))

    def test_cleanup_failure_preserves_original_exception(self):
        species = ('赤狐', '狼')
        self.configure_species(species)
        for upload_error in (False, True):
            with self.subTest(upload_error=upload_error):
                def request(url, method, body=None, headers=None):
                    self.calls.append((url, method, body, headers))
                    if method == 'POST' and url.endswith('/v1/submissions'):
                        return self.response
                    if method == 'PUT':
                        raise UploadError('upload_failed')
                    if method == 'DELETE':
                        raise UploadError('cleanup_failed')
                    raise AssertionError('unexpected transport call')

                self.transport._request = request
                self.calls.clear()
                checks = iter([True, False])
                current = (lambda: True) if upload_error else (lambda: next(checks))
                expected = UploadError if upload_error else UploadCancelled
                with self.assertRaises(expected) as raised:
                    self.transport.upload(
                        self.job, b'photo', self.package(species=species), current
                    )
                if upload_error:
                    self.assertEqual(str(raised.exception), 'upload_failed')
                deletes = [call for call in self.calls if call[1] == 'DELETE']
                self.assertEqual(
                    deletes, [(self.targets[0]['cancel_url'], 'DELETE', None, None)]
                )

    def test_invalid_cancel_url_skips_upload_and_cleanup(self):
        species = ('赤狐', '狼')
        self.configure_species(species)
        self.targets[-1]['cancel_url'] = self.transport.base_url + '/v1/uploads/short'
        with self.assertRaisesRegex(UploadError, 'invalid_upload_host'):
            self.transport.upload(
                self.job, b'photo', self.package(species=species), lambda: True
            )
        self.assertFalse(any(call[1] in ('PUT', 'DELETE') for call in self.calls))

    def test_cancel_delete_uses_short_timeout_and_keeps_normal_timeout(self):
        self.transport = HttpTransport(timeout=180)
        timeouts = []

        class Opener:
            def open(self, request, timeout):
                timeouts.append((request.get_method(), timeout))
                return io.BytesIO(b'')

        self.transport.opener = Opener()
        cancel_url = self.targets[0]['cancel_url']
        self.transport._request(cancel_url, 'DELETE')
        self.transport._request(self.transport.base_url + '/v1/submissions', 'POST', b'{}')
        self.transport._request(self.transport.base_url + '/v1/submissions/' + 'a' * 32, 'DELETE')
        self.transport.timeout = None
        self.transport._request(cancel_url, 'DELETE')
        self.transport.timeout = 3
        self.transport._request(cancel_url, 'DELETE')
        self.assertEqual(
            timeouts,
            [('DELETE', 10), ('POST', 180), ('DELETE', 180), ('DELETE', 10), ('DELETE', 3)],
        )


if __name__ == '__main__':
    unittest.main()
