from __future__ import annotations

import json
import os
import sqlite3
import time
import unittest
from contextlib import closing, contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from system.training import events as training_events
from system.training.events import EVENT_GAP_SECONDS, TriggerEventResolver
from system.training.media import prepare_sample
from system.training.policy import AGREEMENT_VERSION
from system.training.queue import TrainingQueue
from system.training.species import SpeciesNameResolver
from system.training.transport import UploadCancelled


def no_private_objects(image: Image.Image) -> tuple[Image.Image, int]:
    """Deterministic privacy processor for label/event unit tests."""
    return image, 0


def save_camera_photo(path: Path, taken: datetime) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    exif[36867] = taken.strftime('%Y:%m:%d %H:%M:%S')
    Image.new('RGB', (100, 50), 'green').save(path, exif=exif)


def write_event_metadata(folder: Path, entries: list[tuple[Path, datetime]]) -> None:
    with closing(sqlite3.connect(folder / 'detections.db')) as db:
        db.execute(
            'CREATE TABLE IF NOT EXISTS detections ('
            'base_name TEXT PRIMARY KEY, image_filename TEXT NOT NULL, '
            'detection_json TEXT NOT NULL, updated_at INTEGER)'
        )
        for path, taken in entries:
            info = path.stat()
            payload = {
                'capture_time': {
                    'date_taken': taken.isoformat(),
                    'timestamp_source': 'image:exif',
                    'timestamp_reliable': True,
                    'source_stamp': [info.st_size, info.st_mtime_ns],
                    'source_identity': list(training_events._file_identity(info)),
                }
            }
            db.execute(
                'INSERT OR REPLACE INTO detections'
                '(base_name,image_filename,detection_json,updated_at) '
                'VALUES (?,?,?,strftime(\'%s\',\'now\'))',
                (path.stem, path.name, json.dumps(payload)),
            )
        db.commit()


def create_species_db(path: Path) -> None:
    with closing(sqlite3.connect(path)) as db:
        db.execute('CREATE TABLE species (中文名 TEXT PRIMARY KEY, 学名 TEXT, 物种类型 TEXT)')
        db.execute(
            'INSERT INTO species(中文名, 学名, 物种类型) VALUES (?,?,?)',
            ('棕脸鹟莺', 'Abroscopus albogularis', '鸟类'),
        )
        db.commit()


class MemoryCloud:
    def __init__(self) -> None:
        self.files: dict[str, dict] = {}

    def upload(self, job, photo, annotation, is_current):
        if not is_current():
            raise UploadCancelled()
        self.files[job['sample_id']] = json.loads(annotation)

    def delete(self, job, is_current):
        if not is_current():
            raise UploadCancelled()
        self.files.pop(job['sample_id'], None)


class SpeciesNameResolverTests(unittest.TestCase):
    def test_database_scientific_name_is_normalized_for_yolo_metadata(self):
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / 'species.db'
            create_species_db(db_path)
            resolver = SpeciesNameResolver(db_path)
            self.assertEqual(
                resolver.resolve('棕脸鹟莺'),
                'Abroscopus_albogularis',
            )

    def test_missing_species_falls_back_to_underscore_pinyin(self):
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / 'species.db'
            create_species_db(db_path)
            resolver = SpeciesNameResolver(db_path)
            self.assertEqual(resolver.resolve('测试鸟'), 'ce_shi_niao')


class TriggerEventResolverTests(unittest.TestCase):
    def test_adjacent_photos_within_gap_form_one_transitive_trigger_event(self):
        self.assertEqual(EVENT_GAP_SECONDS, 10)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'camera'
            start = datetime(2026, 9, 7, 12, 0, 0)
            first = folder / '001.jpg'
            second = folder / '002.jpg'
            third = folder / '003.jpg'
            separate = folder / '004.jpg'
            save_camera_photo(first, start)
            save_camera_photo(second, start + timedelta(seconds=8))
            save_camera_photo(third, start + timedelta(seconds=17))
            save_camera_photo(separate, start + timedelta(seconds=30))

            resolver = TriggerEventResolver()
            keys = [
                resolver.event_key(path, folder_key='physical-camera')
                for path in (first, second, third, separate)
            ]
            self.assertEqual(keys[0], keys[1])
            self.assertEqual(keys[1], keys[2])
            self.assertNotEqual(keys[2], keys[3])

    def test_event_key_caches_directory_scans_across_images(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'camera'
            start = datetime(2026, 9, 7, 12, 0, 0)
            photos = [folder / f'{i:03d}.jpg' for i in range(4)]
            for idx, path in enumerate(photos):
                save_camera_photo(path, start + timedelta(seconds=idx * 5))

            resolver = TriggerEventResolver()
            with patch.object(
                TriggerEventResolver,
                '_capture_time',
                wraps=TriggerEventResolver._capture_time,
            ) as capture_spy:
                keys = [
                    resolver.event_key(path, folder_key='physical-camera')
                    for path in photos
                ]
                self.assertEqual(capture_spy.call_count, len(photos))
                again = [
                    resolver.event_key(path, folder_key='physical-camera')
                    for path in photos
                ]
                self.assertEqual(capture_spy.call_count, len(photos))
            self.assertEqual(keys, again)


class TrainingYoloMediaTests(unittest.TestCase):
    def test_yolo_label_uses_zero_class_and_scientific_name_sidecar(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'camera.jpg'
            save_camera_photo(path, datetime(2026, 9, 7, 12, 0, 0))
            photo, package = prepare_sample(
                path,
                {
                    'sample_id': 'a' * 32,
                    'revision': 1,
                    'payload': {
                        'species': ['棕脸鹟莺'],
                        'training_names': {'棕脸鹟莺': 'Abroscopus_albogularis'},
                        'model_boxes': [
                            {
                                'species': '棕脸鹟莺',
                                'bbox': [10, 5, 60, 30],
                                'confidence': 0.9,
                            }
                        ],
                    },
                },
                privacy_blurrer=no_private_objects,
            )
            self.assertTrue(photo.startswith(b'\xff\xd8'))
            data = json.loads(package)
            self.assertEqual(data['upload_species'], ['棕脸鹟莺'])
            self.assertEqual(
                data['yolo_labels']['棕脸鹟莺'],
                '0 0.350000 0.350000 0.500000 0.500000\n',
            )
            self.assertEqual(
                data['yolo_classes']['棕脸鹟莺'],
                'Abroscopus_albogularis\n',
            )

    def test_confirmed_empty_photo_has_empty_yolo_label(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'empty.jpg'
            save_camera_photo(path, datetime(2026, 9, 7, 12, 0, 0))
            _, package = prepare_sample(
                path,
                {
                    'sample_id': 'b' * 32,
                    'revision': 1,
                    'payload': {
                        'species': ['空照片'],
                        'training_names': {'空照片': 'background'},
                        'empty': True,
                        'model_boxes': [],
                    },
                },
                privacy_blurrer=no_private_objects,
            )
            data = json.loads(package)
            self.assertEqual(data['upload_species'], ['空照片'])
            label = data['yolo_labels']['空照片']
            self.assertEqual(label.strip(), '')
            self.assertGreater(len(label.encode('utf-8')), 0)
            self.assertEqual(data['yolo_classes']['空照片'], 'background\n')


class TrainingEventQueueTests(unittest.TestCase):
    def test_only_first_valid_photo_from_one_trigger_event_is_enqueued(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / 'species.db'
            create_species_db(db_path)
            cloud = MemoryCloud()
            queue = TrainingQueue(
                root / 'state',
                transport=cloud,
                clock=lambda: 1000.0,
                debounce_seconds=0,
                species_db_path=db_path,
                privacy_blurrer=no_private_objects,
            )
            try:
                queue.set_consent(AGREEMENT_VERSION, True)
                start = datetime(2026, 9, 7, 12, 0, 0)
                photos = [root / 'camera' / f'{i}.jpg' for i in range(3)]
                for path, seconds in zip(photos, (0, 4, 9)):
                    save_camera_photo(path, start + timedelta(seconds=seconds))
                mark = {
                    '物种名称': '棕脸鹟莺',
                    '检测框': [
                        {'物种': '棕脸鹟莺', '边界框': [10, 5, 60, 30], '置信度': 0.9}
                    ],
                }
                self.assertTrue(queue.enqueue(photos[0], mark))
                self.assertFalse(queue.enqueue(photos[1], mark))
                self.assertFalse(queue.enqueue(photos[2], mark))
                while queue.process_once():
                    pass
                self.assertEqual(len(cloud.files), 1)
                uploaded = next(iter(cloud.files.values()))
                self.assertEqual(
                    uploaded['yolo_classes']['棕脸鹟莺'],
                    'Abroscopus_albogularis\n',
                )
            finally:
                queue.stop()

    def test_enqueue_many_async_offloads_to_running_worker_thread(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / 'species.db'
            create_species_db(db_path)
            cloud = MemoryCloud()
            queue = TrainingQueue(
                root / 'state',
                transport=cloud,
                clock=lambda: 1000.0,
                debounce_seconds=0,
                species_db_path=db_path,
                privacy_blurrer=no_private_objects,
            )
            try:
                queue.set_consent(AGREEMENT_VERSION, True)
                start = datetime(2026, 9, 7, 12, 0, 0)
                photos = [root / 'camera' / f'{i}.jpg' for i in range(3)]
                for path, seconds in zip(photos, (0, 4, 9)):
                    save_camera_photo(path, start + timedelta(seconds=seconds))
                mark = {
                    '物种名称': '棕脸鹟莺',
                    '检测框': [
                        {'物种': '棕脸鹟莺', '边界框': [10, 5, 60, 30], '置信度': 0.9}
                    ],
                }
                queue.start()
                accepted = queue.enqueue_many_async(
                    [(path, mark, True) for path in photos]
                )
                self.assertTrue(accepted)
                deadline = time.monotonic() + 5.0
                while len(cloud.files) < 1 and time.monotonic() < deadline:
                    time.sleep(0.02)
                time.sleep(0.05)
                self.assertEqual(len(cloud.files), 1)
            finally:
                queue.stop()

    def test_event_dedup_survives_reopen_and_sees_atomic_replacement(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / 'species.db'
            create_species_db(db_path)
            cloud = MemoryCloud()
            state_dir = root / 'state'

            def make_queue():
                queue = TrainingQueue(
                    state_dir,
                    transport=cloud,
                    clock=lambda: 1000.0,
                    debounce_seconds=0,
                    species_db_path=db_path,
                    privacy_blurrer=no_private_objects,
                )
                queue.set_consent(AGREEMENT_VERSION, True)
                return queue

            queue = make_queue()
            try:
                start = datetime(2026, 9, 7, 12, 0, 0)
                folder = root / 'camera'
                first, second = folder / '001.jpg', folder / '002.jpg'
                mtime_ns = 1_700_000_000_000_000_000
                save_camera_photo(first, start)
                save_camera_photo(second, start + timedelta(seconds=4))
                os.utime(first, ns=(mtime_ns, mtime_ns))
                os.utime(second, ns=(mtime_ns, mtime_ns))
                write_event_metadata(
                    folder,
                    [
                        (first, start),
                        (second, start + timedelta(seconds=4)),
                    ],
                )
                mark = {
                    '物种名称': '棕脸鹟莺',
                    '检测框': [
                        {'物种': '棕脸鹟莺', '边界框': [10, 5, 60, 30], '置信度': 0.9}
                    ],
                }
                with patch.object(
                    TriggerEventResolver,
                    '_capture_time',
                    side_effect=AssertionError('matching identity should hit DB'),
                ):
                    self.assertTrue(queue.enqueue(first, mark))
                    self.assertFalse(queue.enqueue(second, mark))

                old_stat = second.stat()
                queue.stop()
                queue = make_queue()

                replacement = folder / 'replacement.jpg'
                save_camera_photo(
                    replacement,
                    start + timedelta(minutes=2),
                )
                os.utime(
                    replacement,
                    ns=(old_stat.st_mtime_ns, old_stat.st_mtime_ns),
                )
                new_stat = replacement.stat()
                self.assertEqual(
                    (new_stat.st_size, new_stat.st_mtime_ns),
                    (old_stat.st_size, old_stat.st_mtime_ns),
                )
                self.assertNotEqual(
                    training_events._file_identity(new_stat),
                    training_events._file_identity(old_stat),
                )
                replacement.replace(second)

                self.assertTrue(queue.enqueue(second, mark))
                while queue.process_once():
                    pass
                self.assertEqual(len(cloud.files), 2)
            finally:
                queue.stop()

    def test_event_extraction_failure_does_not_block_enqueue_or_leak_metadata(self):
        class FailingResolver:
            def event_key(self, path, *, folder_key):
                raise RuntimeError('metadata extraction unavailable')

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / 'species.db'
            create_species_db(db_path)
            cloud = MemoryCloud()
            queue = TrainingQueue(
                root / 'state',
                transport=cloud,
                clock=lambda: 1000.0,
                debounce_seconds=0,
                species_db_path=db_path,
                event_resolver=FailingResolver(),
                privacy_blurrer=no_private_objects,
            )
            try:
                queue.set_consent(AGREEMENT_VERSION, True)
                start = datetime(2026, 9, 7, 12, 0, 0)
                photos = [root / 'camera' / f'{i}.jpg' for i in range(2)]
                for index, path in enumerate(photos):
                    save_camera_photo(path, start + timedelta(seconds=index * 4))
                data = {
                    '物种名称': '棕脸鹟莺',
                    '检测框': [
                        {'物种': '棕脸鹟莺', '边界框': [10, 5, 60, 30], '置信度': 0.9}
                    ],
                    'capture_time': {
                        'date_taken': start.isoformat(),
                        'timestamp_reliable': True,
                        'source_identity': [1, 2, 3, 4, 5],
                    },
                    'source_path': 'C:/private/camera/001.jpg',
                    '备注': 'private camera site',
                }
                self.assertTrue(queue.enqueue(photos[0], data))
                self.assertTrue(queue.enqueue(photos[1], data))
                while queue.process_once():
                    pass
                self.assertEqual(len(cloud.files), 2)
                encoded = json.dumps(cloud.files, ensure_ascii=False)
                for forbidden in (
                    'capture_time',
                    'source_identity',
                    'source_stamp',
                    'private',
                    'C:/private',
                ):
                    self.assertNotIn(forbidden, encoded)
                with queue._connect(readonly=True) as db:
                    rows = db.execute('SELECT event_key FROM jobs').fetchall()
                self.assertEqual([row['event_key'] for row in rows], ['', ''])
            finally:
                queue.stop()

    def test_enqueue_many_resolves_event_times_in_one_batch(self):
        class CountingBatchResolver(TriggerEventResolver):
            def __init__(self) -> None:
                super().__init__()
                self.batches = 0

            @contextmanager
            def batch(self):
                self.batches += 1
                with super().batch() as batch:
                    yield batch

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / 'species.db'
            create_species_db(db_path)
            cloud = MemoryCloud()
            resolver = CountingBatchResolver()
            queue = TrainingQueue(
                root / 'state',
                transport=cloud,
                clock=lambda: 1000.0,
                debounce_seconds=0,
                species_db_path=db_path,
                event_resolver=resolver,
                privacy_blurrer=no_private_objects,
            )
            try:
                queue.set_consent(AGREEMENT_VERSION, True)
                start = datetime(2026, 9, 7, 12, 0, 0)
                photos = [root / 'camera' / f'{i}.jpg' for i in range(4)]
                for path, seconds in zip(photos, (0, 4, 30, 34)):
                    save_camera_photo(path, start + timedelta(seconds=seconds))
                mark = {
                    '物种名称': '棕脸鹟莺',
                    '检测框': [
                        {'物种': '棕脸鹟莺', '边界框': [10, 5, 60, 30], '置信度': 0.9}
                    ],
                }
                self.assertTrue(
                    queue.enqueue_many_async([(path, mark, True) for path in photos])
                )
                self.assertEqual(resolver.batches, 1)
                with queue._connect(readonly=True) as db:
                    self.assertEqual(
                        db.execute('SELECT COUNT(*) FROM jobs').fetchone()[0],
                        2,
                    )
            finally:
                queue.stop()


if __name__ == '__main__':
    unittest.main()
