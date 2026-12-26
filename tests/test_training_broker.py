import io
import hashlib
import json
import multiprocessing
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from PIL import Image

from server.training_broker.app import Broker, BrokerConfig, BrokerError, OpenListDrive, Submission


class MemoryDrive:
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

    def upload_all(self, response):
        for target in response['targets']:
            path, size = self.sessions[target['upload_url']]
            self.files[path] = size


def hold_sample_lock(config, sample_id, ready, release):
    broker = Broker(config, MemoryDrive())
    with broker._sample_lock(sample_id):
        ready.set()
        release.wait(20)


class BrokerTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.drive = MemoryDrive()
        self.now = 1000.0
        self.config = BrokerConfig(
            state_dir=Path(self.temp.name),
            root_path='/Neri_Data/Training',
            requests_per_minute=100,
            daily_ip_bytes=1000000,
            daily_total_bytes=2000000,
        )
        self.broker = Broker(self.config, self.drive, clock=lambda: self.now)
        self.secret = 's' * 43
        stream = io.BytesIO()
        Image.new('RGB', (12, 8), 'green').save(stream, format='JPEG')
        self.photo = stream.getvalue()

    def tearDown(self):
        self.temp.cleanup()

    def submission(self, **kwargs):
        values = dict(
            device_secret='d' * 43,
            device_id=hashlib.sha256(('d' * 43).encode()).hexdigest()[:32],
            sample_id='a' * 32,
            revision=1,
            secret=self.secret,
            species=['赤狐'],
            image_bytes=len(self.photo),
        )
        values.update(kwargs)
        species = values['species']
        values.setdefault('annotation_bytes', {name: 24 for name in species})
        values.setdefault('classes_bytes', {name: 16 for name in species})
        return Submission(**values)

    def test_three_yolo_files_per_species_and_no_arbitrary_paths(self):
        response = self.broker.create(self.submission(species=['赤狐', '狼']), 'client1')
        self.assertEqual(len(response['targets']), 6)
        self.drive.upload_all(response)
        paths = list(self.drive.files)
        device_id = self.submission().device_id
        self.assertTrue(all(path.startswith(f'/Neri_Data/Training/{device_id}/') for path in paths))
        self.assertIn(f'/Neri_Data/Training/{device_id}', self.drive.folders)
        self.assertEqual(response['device_id'], device_id)
        self.assertTrue(any('/赤狐/' in path for path in paths))
        self.assertTrue(any('/狼/' in path for path in paths))
        self.assertTrue(any(path.endswith('.txt') for path in paths))
        self.assertTrue(any(path.endswith('.classes.txt') for path in paths))
        for bad in ['../private', '/root', '..', 'a\\b', '赤狐%2fsecret', 'name.', '空照片/../']:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.submission(species=[bad])
        with self.assertRaises(ValueError):
            self.submission(species=['Fox', 'fox'])

    def test_different_installations_have_separate_folders(self):
        first = self.submission()
        other_secret = 'e' * 43
        other_id = hashlib.sha256(other_secret.encode()).hexdigest()[:32]
        second = self.submission(sample_id='b' * 32, device_secret=other_secret, device_id=other_id)
        self.drive.upload_all(self.broker.create(first, 'client1'))
        self.drive.upload_all(self.broker.create(second, 'client2'))
        self.assertEqual({path.split('/')[3] for path in self.drive.files}, {first.device_id, other_id})
        with self.broker.db() as db:
            self.assertEqual({row['device_id'] for row in db.execute('SELECT device_id FROM samples')},
                             {first.device_id, other_id})

    def test_queue_status_id_matches_actual_transport_and_broker_destinations(self):
        from system.training.policy import AGREEMENT_VERSION
        from system.training.queue import TrainingQueue
        from system.training.transport import HttpTransport

        transport = HttpTransport()
        def request(url, method, body=None, headers=None):
            if method == 'POST' and url.endswith('/v1/submissions'):
                return self.broker.create(Submission(**json.loads(body)), 'client1')
            if method == 'POST' and url.endswith('/complete'):
                data = json.loads(body)
                return self.broker.complete(url.split('/')[-2], data['revision'], data['secret'], 'client1')
            if method == 'PUT' and url in self.drive.sessions:
                self.assertGreater(len(body), 0, 'OneDrive rejects zero-byte resumable uploads')
                path, _ = self.drive.sessions[url]
                self.drive.files[path] = self.drive.files.get(path, 0) + len(body)
                return {}
            raise AssertionError('unexpected transport call')
        transport._request = request
        root = Path(self.temp.name)
        path = root / 'photo.jpg'
        path.write_bytes(self.photo)
        queue = TrainingQueue(root / 'client-state', transport=transport, debounce_seconds=0,
                              privacy_blurrer=lambda image: (image, 0))
        try:
            device_id = queue.status()['device_id']
            queue.set_consent(AGREEMENT_VERSION, True)
            self.assertTrue(queue.enqueue(path, {'物种名称': '赤狐'}))
            self.assertTrue(queue.process_once())
            self.assertEqual(queue.status()['stats']['uploaded'], 1)
            self.assertEqual(len(self.drive.files), 3)
            self.assertTrue(all(path.startswith(f'/Neri_Data/Training/{device_id}/赤狐/')
                                for path in self.drive.files))
        finally:
            queue.stop()

    def test_public_device_id_cannot_be_spoofed_or_used_as_a_path(self):
        with self.assertRaises(BrokerError) as error:
            self.broker.create(self.submission(device_secret='e' * 43), 'client2')
        self.assertEqual(error.exception.status, 403)
        self.assertFalse(self.drive.sessions)
        for invalid in ('../private', '/root', 'a' * 31, 'A' * 32, 'a' * 33):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.submission(device_id=invalid)

    def test_owned_sample_cannot_be_reassigned_to_another_device(self):
        self.broker.create(self.submission(), 'client1')
        other_secret = 'e' * 43
        other_id = hashlib.sha256(other_secret.encode()).hexdigest()[:32]
        with self.assertRaises(BrokerError) as error:
            self.broker.create(self.submission(revision=2, device_secret=other_secret, device_id=other_id), 'client1')
        self.assertEqual(error.exception.status, 403)

    def test_legacy_journal_migrates_and_old_remote_paths_remain_deletable(self):
        with TemporaryDirectory() as directory:
            config = BrokerConfig(state_dir=Path(directory))
            # A journal created by the old release, with no device column.
            old_path = '/Neri_Data/Training/赤狐/legacy.jpg'
            with closing(sqlite3.connect(Path(directory) / 'broker.sqlite3')) as db, db:
                db.executescript('''CREATE TABLE samples(id TEXT PRIMARY KEY,owner TEXT NOT NULL,
                    latest INTEGER NOT NULL,completed INTEGER NOT NULL DEFAULT 0,
                    created REAL NOT NULL,updated REAL NOT NULL,deleted INTEGER NOT NULL DEFAULT 0);
                    CREATE TABLE revisions(id TEXT NOT NULL,rev INTEGER NOT NULL,
                    signature TEXT NOT NULL,targets TEXT NOT NULL,complete INTEGER NOT NULL DEFAULT 0,
                    created REAL NOT NULL,PRIMARY KEY(id,rev));''')
                db.execute('INSERT INTO samples VALUES (?,?,1,1,0,0,0)',
                           ('a' * 32, Broker.owner(self.secret)))
                db.execute('INSERT INTO revisions VALUES (?,1,?,?,1,0)',
                           ('a' * 32, 'legacy', json.dumps([{'path': old_path, 'size': 3}])))
            broker = Broker(config, self.drive, clock=lambda: self.now)
            self.drive.files[old_path] = 3
            with broker.db() as db:
                self.assertEqual(db.execute('SELECT device_id FROM samples').fetchone()[0], '')
            broker.delete('a' * 32, self.secret, 'client1')
            self.assertNotIn(old_path, self.drive.files)

    def test_size_maps_must_match_species(self):
        with self.assertRaises(BrokerError) as error:
            self.broker.create(
                self.submission(species=['赤狐', '狼'], annotation_bytes={'赤狐': 1}),
                'client1',
            )
        self.assertEqual(error.exception.status, 422)

    def test_cannot_complete_partial_or_wrong_sized_triplet(self):
        response = self.broker.create(self.submission(), 'client1')
        first = response['targets'][0]
        path, size = self.drive.sessions[first['upload_url']]
        self.drive.files[path] = size
        with self.assertRaises(BrokerError) as error:
            self.broker.complete('a' * 32, 1, self.secret, 'client1')
        self.assertEqual(error.exception.status, 409)
        self.drive.upload_all({**response, 'targets': response['targets'][1:]})
        self.assertEqual(self.broker.complete('a' * 32, 1, self.secret, 'client1')['status'], 'complete')

    def test_ownership_is_required_for_reuse_completion_and_delete(self):
        response = self.broker.create(self.submission(), 'client1')
        self.drive.upload_all(response)
        actions = [
            lambda: self.broker.create(self.submission(secret='x' * 43), 'client2'),
            lambda: self.broker.complete('a' * 32, 1, 'x' * 43, 'client2'),
            lambda: self.broker.delete('a' * 32, 'x' * 43, 'client2'),
        ]
        for action in actions:
            with self.assertRaises(BrokerError) as error:
                action()
            self.assertEqual(error.exception.status, 403)
        self.assertEqual(len(self.drive.files), 3)

    def test_new_revision_keeps_previous_until_complete_and_removes_old_category(self):
        response = self.broker.create(self.submission(), 'client1')
        self.drive.upload_all(response)
        self.broker.complete('a' * 32, 1, self.secret, 'client1')
        new = self.broker.create(self.submission(revision=2, species=['狼']), 'client1')
        self.assertTrue(any('/赤狐/' in p for p in self.drive.files))
        with self.assertRaises(BrokerError):
            self.broker.complete('a' * 32, 1, self.secret, 'client1')
        self.drive.upload_all(new)
        self.broker.complete('a' * 32, 2, self.secret, 'client1')
        self.assertEqual(len(self.drive.files), 3)
        self.assertTrue(all('/狼/' in p for p in self.drive.files))

    def test_retry_completed_upload_retires_old_files_after_drive_failure(self):
        first = self.submission()
        old = self.broker.create(first, 'client1')
        self.drive.upload_all(old)
        self.broker.complete(first.sample_id, first.revision, self.secret, 'client1')
        old_paths = set(self.drive.files)

        replacement = self.submission(revision=2, species=['狼'])
        new = self.broker.create(replacement, 'client1')
        self.drive.upload_all(new)
        new_paths = self.drive.files.keys() - old_paths
        with patch.object(self.drive, 'delete', side_effect=BrokerError(502, 'drive_unavailable')):
            with self.assertRaises(BrokerError) as error:
                self.broker.complete(first.sample_id, replacement.revision, self.secret, 'client1')
        self.assertEqual(error.exception.status, 502)
        self.assertEqual(set(self.drive.files), old_paths | new_paths)

        self.broker = Broker(self.config, self.drive, clock=lambda: self.now)
        self.assertTrue(self.broker.create(replacement, 'client1')['already_complete'])
        self.assertEqual(set(self.drive.files), new_paths)

    def test_retry_completed_revision_is_idempotent_and_survives_restart(self):
        response = self.broker.create(self.submission(), 'client1')
        self.drive.upload_all(response)
        self.broker.complete('a' * 32, 1, self.secret, 'client1')
        self.broker = Broker(self.config, self.drive, clock=lambda: self.now)
        again = self.broker.create(self.submission(), 'client1')
        self.assertTrue(again['already_complete'])
        self.assertFalse(again['targets'])
        self.assertEqual(len(self.drive.files), 3)

    def test_retries_cancel_old_capabilities_and_different_payload_same_revision_rejected(self):
        first = self.broker.create(self.submission(), 'client1')
        self.broker.create(self.submission(), 'client1')
        self.assertEqual(set(self.drive.cancelled), {t['upload_url'] for t in first['targets']})
        with self.assertRaises(BrokerError) as error:
            self.broker.create(self.submission(species=['狼']), 'client1')
        self.assertEqual(error.exception.status, 409)

    def test_delete_only_removes_owned_files_and_retains_other_submissions(self):
        own = self.broker.create(self.submission(), 'client1')
        other = self.broker.create(self.submission(sample_id='b' * 32, secret='x' * 43), 'client2')
        self.drive.upload_all(own)
        self.drive.upload_all(other)
        self.broker.delete('a' * 32, self.secret, 'client1')
        self.assertEqual(len(self.drive.files), 3)
        self.assertTrue(all('b' * 32 in p for p in self.drive.files))
        self.broker.delete('a' * 32, self.secret, 'client1')

    def test_delete_retries_partly_removed_upload_after_restart(self):
        submission = self.submission()
        response = self.broker.create(submission, 'client1')
        self.drive.upload_all(response)
        self.broker.complete(submission.sample_id, submission.revision, self.secret, 'client1')
        paths = list(self.drive.files)

        delete_file = self.drive.delete

        def fail_after_first_file(path):
            if path == paths[1]:
                raise BrokerError(502, 'drive_unavailable')
            delete_file(path)

        with patch.object(self.drive, 'delete', side_effect=fail_after_first_file):
            with self.assertRaises(BrokerError) as error:
                self.broker.delete(submission.sample_id, self.secret, 'client1')
        self.assertEqual(error.exception.status, 502)
        self.assertEqual(set(self.drive.files), set(paths[1:]))

        self.broker = Broker(self.config, self.drive, clock=lambda: self.now)
        with self.assertRaises(BrokerError) as error:
            self.broker.complete(submission.sample_id, submission.revision, self.secret, 'client1')
        self.assertEqual(error.exception.status, 409)
        self.assertEqual(self.broker.delete(submission.sample_id, self.secret, 'client1')['status'], 'deleted')
        self.assertFalse(self.drive.files)

    def test_cleanup_retries_deleted_upload_without_another_request(self):
        submission = self.submission()
        self.drive.upload_all(self.broker.create(submission, 'client1'))
        with patch.object(self.drive, 'cancel', side_effect=BrokerError(502, 'cancel_failed')):
            with self.assertRaises(BrokerError):
                self.broker.delete(submission.sample_id, self.secret, 'client1')
            self.broker.cleanup()
        self.assertEqual(len(self.drive.files), 3)

        self.broker.cleanup()
        self.assertFalse(self.drive.files)

    def test_unrelated_sample_finishes_while_drive_session_is_blocked(self):
        first = self.submission()
        second = self.submission(sample_id='b' * 32)
        entered = threading.Event()
        release = threading.Event()
        create_session = self.drive.create_session

        def delayed(path, size):
            if first.sample_id in path:
                entered.set()
                if not release.wait(10):
                    raise TimeoutError('first drive session was not released')
            return create_session(path, size)

        peer = Broker(self.config, self.drive, clock=lambda: self.now)
        with patch.object(self.drive, 'create_session', side_effect=delayed), ThreadPoolExecutor(2) as executor:
            one = executor.submit(self.broker.create, first, 'client1')
            try:
                self.assertTrue(entered.wait(5))
                two = executor.submit(peer.create, second, 'client2')
                self.assertEqual(two.result(timeout=5)['sample_id'], second.sample_id)
                self.assertFalse(one.done())
            finally:
                release.set()
            self.assertEqual(len(one.result(timeout=5)['targets']), 3)

    def test_cleanup_skips_sample_locked_by_another_process(self):
        busy = self.submission()
        idle = self.submission(sample_id='b' * 32)
        self.drive.upload_all(self.broker.create(busy, 'client1'))
        self.drive.upload_all(self.broker.create(idle, 'client1'))
        self.now += 1201

        context = multiprocessing.get_context('spawn')
        ready, release = context.Event(), context.Event()
        worker = context.Process(target=hold_sample_lock, args=(self.config, busy.sample_id, ready, release))
        worker.start()
        try:
            self.assertTrue(ready.wait(10))
            with self.assertRaises(BlockingIOError):
                with self.broker._sample_lock(busy.sample_id, blocking=False):
                    self.fail('the other process still holds this lock')
            self.broker.cleanup()
            self.assertEqual(len(self.drive.files), 3)
            self.assertTrue(all(busy.sample_id in path for path in self.drive.files))
        finally:
            release.set()
            worker.join(10)
            if worker.is_alive():
                worker.terminate()
                worker.join()
        self.assertEqual(worker.exitcode, 0)
        self.broker.cleanup()
        self.assertFalse(self.drive.files)

    def test_drive_mkdir_accepts_directory_created_concurrently(self):
        drive = OpenListDrive(self.config)
        failure = BrokerError(502, 'drive_operation_failed')
        with patch.object(drive, '_call', side_effect=failure):
            with patch.object(drive, 'stat', side_effect=[None, {'is_dir': True}]):
                drive.mkdir('/root/species')
            with patch.object(drive, 'stat', side_effect=[None, {'is_dir': False}]):
                with self.assertRaises(BrokerError):
                    drive.mkdir('/root/species')

    def test_daily_byte_budget_and_per_minute_limit_persist(self):
        one_submission = len(self.photo) + 24 + 16
        self.config.daily_ip_bytes = one_submission + 10
        self.broker = Broker(self.config, self.drive, clock=lambda: self.now)
        self.broker.create(self.submission(), 'client1')
        with self.assertRaises(BrokerError) as error:
            self.broker.create(self.submission(sample_id='b' * 32), 'client1')
        self.assertEqual(error.exception.status, 429)
        self.config.requests_per_minute = 1
        self.broker = Broker(self.config, self.drive, clock=lambda: self.now)
        self.broker.create(self.submission(sample_id='c' * 32), 'client2')
        with self.assertRaises(BrokerError) as error:
            self.broker.create(self.submission(sample_id='d' * 32), 'client2')
        self.assertEqual(error.exception.status, 429)

    def test_expired_data_removed_without_touching_recent_submission(self):
        old = self.broker.create(self.submission(), 'client1')
        self.drive.upload_all(old)
        self.broker.complete('a' * 32, 1, self.secret, 'client1')
        self.now += 366 * 86400
        recent = self.broker.create(self.submission(sample_id='b' * 32), 'client2')
        self.drive.upload_all(recent)
        self.broker.complete('b' * 32, 1, self.secret, 'client2')
        self.broker.cleanup()
        self.assertEqual(len(self.drive.files), 3)
        self.assertTrue(all('b' * 32 in p for p in self.drive.files))

    def test_completion_rejects_and_removes_mismatched_actual_size(self):
        response = self.broker.create(self.submission(image_bytes=1), 'client1')
        self.drive.upload_all(response)
        path, _ = self.drive.sessions[response['targets'][0]['upload_url']]
        self.drive.files[path] = 500
        with self.assertRaises(BrokerError) as error:
            self.broker.complete('a' * 32, 1, self.secret, 'client1')
        self.assertEqual(error.exception.status, 413)
        self.assertFalse(self.drive.files)

    def test_cancel_removes_finished_partial_files_but_not_committed_sample(self):
        response = self.broker.create(self.submission(), 'client1')
        self.drive.upload_all(response)
        token = response['targets'][0]['cancel_url'].rsplit('/', 1)[1]
        self.broker.cancel_upload(token, 'client1')
        self.assertFalse(self.drive.files)
        second = self.broker.create(self.submission(), 'client1')
        self.drive.upload_all(second)
        self.broker.complete('a' * 32, 1, self.secret, 'client1')
        with self.assertRaises(BrokerError):
            self.broker.cancel_upload(second['targets'][0]['cancel_url'].rsplit('/', 1)[1], 'client1')
        self.assertEqual(len(self.drive.files), 3)

    def test_one_cancel_token_removes_all_multi_species_targets(self):
        response = self.broker.create(self.submission(species=['赤狐', '狼']), 'client1')
        self.assertEqual(len(response['targets']), 6)
        self.drive.upload_all(response)
        token = response['targets'][-1]['cancel_url'].rsplit('/', 1)[1]
        self.assertEqual(self.broker.cancel_upload(token, 'client1'), {'status': 'cancelled'})
        self.assertFalse(self.drive.files)
        self.assertEqual(
            set(self.drive.cancelled),
            {target['upload_url'] for target in response['targets']},
        )
        with self.broker.db() as db:
            self.assertIsNone(db.execute('SELECT 1 FROM revisions').fetchone())

    def test_retry_partial_upload_removes_owned_files_and_uses_new_names(self):
        first = self.broker.create(self.submission(), 'client1')
        path, size = self.drive.sessions[first['targets'][0]['upload_url']]
        self.drive.files[path] = size
        old_paths = set(self.drive.files)
        second = self.broker.create(self.submission(), 'client1')
        self.assertFalse(self.drive.files)
        self.drive.upload_all(second)
        self.broker.complete('a' * 32, 1, self.secret, 'client1')
        self.assertFalse(old_paths & set(self.drive.files))
        self.broker.delete('a' * 32, self.secret, 'client1')
        self.assertFalse(self.drive.files)

    def test_partial_session_failure_persists_urls_for_cancel_after_restart(self):
        submission = self.submission(species=[f'物种{index}' for index in range(8)])
        create_session = self.drive.create_session
        created_urls = []

        def fail_after_three(path, size):
            if len(created_urls) == 3:
                raise BrokerError(502, 'drive_unavailable')
            result = create_session(path, size)
            created_urls.append(result['upload_url'])
            return result

        with patch.object(self.drive, 'create_session', side_effect=fail_after_three):
            with self.assertRaises(BrokerError) as error:
                self.broker.create(submission, 'client1')
        self.assertEqual(error.exception.status, 502)
        self.assertEqual(len(created_urls), 3)

        with self.broker.db() as db:
            row = db.execute(
                'SELECT targets FROM revisions WHERE id=? AND rev=?',
                (submission.sample_id, submission.revision),
            ).fetchone()
        targets = json.loads(row['targets'])
        persisted = {target['remote_url'] for target in targets if target.get('remote_url')}
        self.assertEqual(persisted, set(created_urls))

        token = targets[0]['token']
        self.broker = Broker(self.config, self.drive, clock=lambda: self.now)
        self.assertEqual(self.broker.cancel_upload(token, 'client1')['status'], 'cancelled')
        self.assertEqual(set(self.drive.cancelled), set(created_urls))
        with self.broker.db() as db:
            self.assertIsNone(db.execute(
                'SELECT 1 FROM revisions WHERE id=? AND rev=?',
                (submission.sample_id, submission.revision),
            ).fetchone())

    def test_replacement_retries_cleanup_of_unfinished_upload(self):
        submission = self.submission()
        original = self.broker.create(submission, 'client1')
        self.drive.upload_all(original)
        old_paths = set(self.drive.files)
        with patch.object(self.drive, 'delete', side_effect=BrokerError(502, 'drive_unavailable')):
            with self.assertRaises(BrokerError) as error:
                self.broker.create(submission, 'client1')
        self.assertEqual(error.exception.status, 502)
        self.assertEqual(set(self.drive.files), old_paths)
        self.assertEqual(len(self.drive.sessions), 3)

        replacement = self.broker.create(submission, 'client1')
        self.assertFalse(self.drive.files)
        self.drive.upload_all(replacement)
        self.assertEqual(len(self.drive.files), 3)
        self.assertFalse(old_paths & self.drive.files.keys())


if __name__ == '__main__':
    unittest.main()
