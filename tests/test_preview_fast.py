import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pytest

from system.backend.preview_fast import (
    load_detection_index_for_filenames,
    load_media_indexes,
    load_preview_indexes,
    load_validation_index_for_filenames,
)


def _make_db(path: Path):
    conn = sqlite3.connect(path)
    conn.executescript('''
        CREATE TABLE detections (
            base_name TEXT PRIMARY KEY,
            image_filename TEXT NOT NULL,
            detection_json TEXT NOT NULL
        );
        CREATE INDEX idx_det_imgfile ON detections(image_filename);
        CREATE TABLE validation (
            image_filename TEXT PRIMARY KEY,
            is_validated INTEGER NOT NULL
        );
    ''')
    return conn


def test_preview_index_queries_only_requested_filenames(tmp_path, monkeypatch):
    db_path = tmp_path / 'detections.db'
    conn = _make_db(db_path)
    conn.executemany(
        'INSERT INTO detections(base_name, image_filename, detection_json) VALUES(?,?,?)',
        [
            ('wanted1', 'wanted1.jpg', json.dumps({'物种名称': '豹猫'})),
            ('wanted2', 'wanted2.jpg', json.dumps({'物种名称': '拒识/Unknown'})),
            *[
                (f'noise{i}', f'noise{i}.jpg', json.dumps({'物种名称': '噪声'}))
                for i in range(200)
            ],
        ],
    )
    conn.executemany(
        'INSERT INTO validation(image_filename, is_validated) VALUES(?,?)',
        [
            ('wanted1.jpg', 1),
            ('wanted2.jpg', 0),
            *[(f'noise{i}.jpg', 0) for i in range(200)],
        ],
    )
    conn.commit()
    conn.close()

    statements = []
    real_connect = sqlite3.connect

    def traced_connect(*args, **kwargs):
        traced = real_connect(*args, **kwargs)
        traced.set_trace_callback(statements.append)
        return traced

    import system.backend.preview_fast as preview_fast

    monkeypatch.setattr(preview_fast.sqlite3, 'connect', traced_connect)

    detections, validations = load_preview_indexes(
        [db_path],
        {'wanted1.jpg', 'wanted2.jpg'},
    )

    assert set(detections) == {'wanted1', 'wanted2'}
    assert validations == {'wanted1.jpg': True, 'wanted2.jpg': False}
    select_statements = [
        statement
        for statement in statements
        if statement.lstrip().upper().startswith('SELECT')
    ]
    assert select_statements
    assert all(
        'WHERE IMAGE_FILENAME IN' in statement.upper()
        for statement in select_statements
    )


def test_targeted_helpers_preserve_first_database_wins(tmp_path):
    first_db = tmp_path / 'first.db'
    second_db = tmp_path / 'second.db'
    first = _make_db(first_db)
    second = _make_db(second_db)
    first.execute(
        'INSERT INTO detections(base_name,image_filename,detection_json) VALUES(?,?,?)',
        ('same', 'same.jpg', json.dumps({'物种名称': 'first'})),
    )
    first.execute(
        'INSERT INTO validation(image_filename,is_validated) VALUES(?,?)',
        ('same.jpg', 1),
    )
    second.executemany(
        'INSERT INTO detections(base_name,image_filename,detection_json) VALUES(?,?,?)',
        [
            ('same', 'same.jpg', json.dumps({'物种名称': 'second'})),
            ('other', 'other.jpg', json.dumps({'物种名称': 'other'})),
        ],
    )
    second.executemany(
        'INSERT INTO validation(image_filename,is_validated) VALUES(?,?)',
        [('same.jpg', 0), ('other.jpg', 1)],
    )
    first.commit()
    second.commit()
    first.close()
    second.close()

    detections = load_detection_index_for_filenames(
        [first_db, second_db],
        {'same.jpg', 'other.jpg'},
    )
    validations = load_validation_index_for_filenames(
        [first_db, second_db],
        {'same.jpg', 'other.jpg'},
    )

    assert detections['same']['物种名称'] == 'first'
    assert detections['other']['物种名称'] == 'other'
    assert validations == {'same.jpg': True, 'other.jpg': True}


def test_targeted_helpers_chunk_large_filename_sets(tmp_path):
    db_path = tmp_path / 'detections.db'
    conn = _make_db(db_path)
    rows = [
        (f'image{i}', f'image{i}.jpg', json.dumps({'物种名称': '豹猫'}))
        for i in range(1200)
    ]
    conn.executemany(
        'INSERT INTO detections(base_name, image_filename, detection_json) VALUES(?,?,?)',
        rows,
    )
    conn.executemany(
        'INSERT INTO validation(image_filename, is_validated) VALUES(?,?)',
        [(f'image{i}.jpg', i % 2) for i in range(1200)],
    )
    conn.commit()
    conn.close()

    filenames = {f'image{i}.jpg' for i in range(1200)}
    detections = load_detection_index_for_filenames([db_path], filenames)
    validations = load_validation_index_for_filenames([db_path], filenames)

    assert len(detections) == 1200
    assert len(validations) == 1200


class _FakeItem:
    def __init__(self, path, data=None, validated=None):
        self.path = str(path)
        self.data = data
        self.validated = validated


class _FakeServices:
    def __init__(self, files, db_path):
        self.files = files
        self.db_path = db_path
        self.detection_calls = 0
        self.validation_calls = 0
        self.built_paths = []

    def _resolve_supported_inputs(self, input_path, *, cancelled=None):
        return iter(self.files)

    def _preview_detection_db_roots(self, input_path, output_dir, files):
        return [input_path]

    def _candidate_detection_dbs_for_roots(self, roots, recursive=False):
        assert recursive is False
        return [self.db_path]

    def _build_fast_metadata_item(self, path):
        self.built_paths.append(path)
        return _FakeItem(path)

    def _apply_detection_data(self, item, data, *, review_history=None):
        self.detection_calls += 1
        return _FakeItem(item.path, data=data, validated=item.validated)

    def _apply_validation_state(self, item, filename, validation_index):
        self.validation_calls += 1
        return _FakeItem(
            item.path,
            data=item.data,
            validated=validation_index.get(filename),
        )


def test_fast_preview_uses_filtered_indexes_and_keeps_legacy_item_pipeline(tmp_path):
    from system.backend.preview_fast import make_preview_media_items

    input_dir = tmp_path / 'input'
    input_dir.mkdir()
    files = [input_dir / 'a.jpg', input_dir / 'b.jpg']
    for path in files:
        path.write_bytes(b'x')

    db_path = input_dir / 'detections.db'
    conn = _make_db(db_path)
    conn.execute(
        'INSERT INTO detections(base_name, image_filename, detection_json) VALUES(?,?,?)',
        ('a', 'a.jpg', json.dumps({'物种名称': '拒识/Unknown'})),
    )
    conn.execute(
        'INSERT INTO validation(image_filename, is_validated) VALUES(?,?)',
        ('a.jpg', 1),
    )
    conn.commit()
    conn.close()

    services = _FakeServices(files, db_path)
    preview = make_preview_media_items(services)
    items = preview(str(input_dir), include_cached=True)

    assert [Path(item.path).name for item in items] == ['a.jpg', 'b.jpg']
    assert items[0].data == {'物种名称': '拒识/Unknown'}
    assert items[0].validated is True
    assert items[1].data is None
    assert items[1].validated is None
    assert services.detection_calls == 1
    assert services.validation_calls == 2


def test_deferred_false_positives_use_strip_markers_and_keep_validation(
    tmp_path,
    monkeypatch,
):
    from system.backend import false_positive
    from system.backend.preview_fast import make_preview_media_items

    input_dir = tmp_path / 'input'
    input_dir.mkdir()
    files = [input_dir / 'a.jpg', input_dir / 'b.jpg']
    for path in files:
        path.write_bytes(b'x')

    stored_data = {
        '物种名称': '豹猫',
        '检测框': [
            {
                '类别': '豹猫',
                'false_positive': {'rule_id': 'auto'},
                '人工复核': '保留',
            },
        ],
        'annotation_review': {'kind': 'reviewed', 'note': 'keep'},
    }
    db_path = input_dir / 'detections.db'
    conn = _make_db(db_path)
    conn.execute(
        'INSERT INTO detections(base_name, image_filename, detection_json) VALUES(?,?,?)',
        ('a', 'a.jpg', json.dumps(stored_data)),
    )
    conn.execute(
        'INSERT INTO validation(image_filename, is_validated) VALUES(?,?)',
        ('a.jpg', 1),
    )
    conn.commit()
    conn.close()

    def fail_annotate(*args, **kwargs):
        raise AssertionError('annotate_records must not run when deferred')

    stripped_inputs = []

    def strip_false_positive_markers(data):
        stripped_inputs.append(data)
        stripped_boxes = [
            {key: value for key, value in box.items() if key != 'false_positive'}
            for box in data.get('检测框', [])
        ]
        return {**data, '检测框': stripped_boxes}

    monkeypatch.setattr(false_positive, 'annotate_records', fail_annotate)
    monkeypatch.setattr(
        false_positive,
        'strip_false_positive_markers',
        strip_false_positive_markers,
        raising=False,
    )

    services = _FakeServices(files, db_path)
    preview = make_preview_media_items(services)
    items = preview(
        str(input_dir),
        include_cached=True,
        defer_false_positives=True,
    )

    assert stripped_inputs == [stored_data]
    assert [Path(item.path).name for item in items] == ['a.jpg', 'b.jpg']
    assert items[0].data['检测框'] == [
        {'类别': '豹猫', '人工复核': '保留'},
    ]
    assert items[0].data['annotation_review'] == {
        'kind': 'reviewed',
        'note': 'keep',
    }
    assert items[0].validated is True
    assert items[1].data is None
    assert services.detection_calls == 1
    assert services.validation_calls == 2


def test_default_preview_still_annotates_records(tmp_path, monkeypatch):
    from system.backend import false_positive
    from system.backend.preview_fast import make_preview_media_items

    input_dir = tmp_path / 'input'
    input_dir.mkdir()
    files = [input_dir / 'a.jpg']
    files[0].write_bytes(b'x')

    db_path = input_dir / 'detections.db'
    conn = _make_db(db_path)
    conn.execute(
        'INSERT INTO detections(base_name, image_filename, detection_json) VALUES(?,?,?)',
        ('a', 'a.jpg', json.dumps({'物种名称': '豹猫'})),
    )
    conn.execute(
        'INSERT INTO validation(image_filename, is_validated) VALUES(?,?)',
        ('a.jpg', 1),
    )
    conn.commit()
    conn.close()

    annotation_calls = []

    def annotate_records(records, validated, *, review_history=None):
        annotation_calls.append((records, validated))
        return {
            path: {**data, 'automatic': True}
            for path, data in records.items()
        }

    def fail_strip(*args, **kwargs):
        raise AssertionError(
            'strip_false_positive_markers must not run by default'
        )

    monkeypatch.setattr(false_positive, 'annotate_records', annotate_records)
    monkeypatch.setattr(
        false_positive,
        'strip_false_positive_markers',
        fail_strip,
        raising=False,
    )

    services = _FakeServices(files, db_path)
    items = make_preview_media_items(services)(str(input_dir), include_cached=True)

    assert len(annotation_calls) == 1
    records, validated = annotation_calls[0]
    assert set(records) == {files[0]}
    assert validated == {files[0]}
    assert items[0].data['automatic'] is True


def test_preview_reads_size_and_modified_time_with_one_stat(tmp_path, monkeypatch):
    from system.backend import preview_service, services

    existing = tmp_path / 'a.jpg'
    missing = tmp_path / 'b.jpg'
    existing.write_bytes(b'photo')
    modified_at = datetime.fromtimestamp(existing.stat().st_mtime).isoformat()
    calls = []
    path_stat = Path.stat

    def record_stat(path, *args, **kwargs):
        if path in {existing, missing}:
            calls.append(path)
        return path_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'stat', record_stat)
    monkeypatch.setattr(preview_service, '_resolve_supported_inputs', lambda *args, **kwargs: iter([existing, missing]))

    items = services.preview_media_items(str(tmp_path), include_cached=False)

    assert calls == [existing, missing]
    assert [(item.size_bytes, item.modified_at) for item in items] == [(5, modified_at), (None, None)]


@pytest.mark.parametrize('defer_false_positives', [False, True])
def test_preview_reads_legacy_review_history_once(tmp_path, monkeypatch, defer_false_positives):
    from system.backend import annotation_review, services

    files = [tmp_path / name for name in ('a.jpg', 'b.jpg')]
    rect = [10, 10, 40, 40]
    box = {'物种': '空', '边界框': rect, 'feedback_status': 'confirmed', 'label_source': 'box_annotation'}
    conn = _make_db(tmp_path / 'detections.db')
    for path in files:
        path.write_bytes(b'photo')
        conn.execute(
            'INSERT INTO detections(base_name, image_filename, detection_json) VALUES(?,?,?)',
            (path.stem, path.name, json.dumps({'检测框': [box]})),
        )
    conn.commit()
    conn.close()

    calls = []

    def read_history():
        calls.append(True)
        return {path: [('', tuple(rect), None)] for path in files}

    monkeypatch.setattr(annotation_review, '_legacy_index', read_history)
    items = services.preview_media_items(str(tmp_path), defer_false_positives=defer_false_positives)

    assert len(calls) == 1
    assert [item.detection_data['annotation_review']['kind'] for item in items] == ['risk', 'risk']


def test_preview_reports_listing_indexing_and_preparing_progress(tmp_path):
    from system.backend.preview_fast import make_preview_media_items

    input_dir = tmp_path / 'input'
    input_dir.mkdir()
    files = [input_dir / f'{name}.jpg' for name in ('a', 'b', 'c')]
    for path in files:
        path.write_bytes(b'x')

    db_path = input_dir / 'detections.db'
    conn = _make_db(db_path)
    conn.execute(
        'INSERT INTO validation(image_filename, is_validated) VALUES(?,?)',
        ('a.jpg', 1),
    )
    conn.commit()
    conn.close()

    events = []
    services = _FakeServices(files, db_path)
    items = make_preview_media_items(services)(
        str(input_dir),
        include_cached=True,
        progress=lambda stage, done, total: events.append((stage, done, total)),
    )

    assert len(items) == 3
    stages = [stage for stage, _, _ in events]
    listing = [event for event in events if event[0] == 'listing']
    indexing = [event for event in events if event[0] == 'indexing']
    preparing = [event for event in events if event[0] == 'preparing']

    assert events[0] == ('listing', 0, 0)
    assert listing[-1] == ('listing', 3, 0)
    assert all(total == 0 for _, _, total in listing)
    assert indexing[0] == ('indexing', 0, 3)
    assert indexing[-1] == ('indexing', 3, 3)
    assert all(total == 3 for _, _, total in indexing)
    assert [done for _, done, _ in indexing] == sorted(
        done for _, done, _ in indexing
    )
    assert preparing[0] == ('preparing', 0, 3)
    assert preparing[-1] == ('preparing', 3, 3)
    assert [done for _, done, _ in preparing] == [0, 1, 2, 3]

    indexed_at = stages.index('indexing')
    prepared_at = stages.index('preparing')
    assert set(stages[:indexed_at]) == {'listing'}
    assert set(stages[indexed_at:prepared_at]) == {'indexing'}
    assert set(stages[prepared_at:]) == {'preparing'}


@pytest.mark.parametrize('missing_table', ['detections', 'validation'])
def test_load_media_indexes_reads_available_table(missing_table, monkeypatch):
    db_path = Path('camera') / 'detections.db'
    image = db_path.with_name('a.jpg')
    data = {'物种名称': '豹猫'}
    conn = _make_db(Path(':memory:'))
    conn.execute(
        'INSERT INTO detections(base_name, image_filename, detection_json) VALUES(?,?,?)',
        (image.stem, image.name, json.dumps(data)),
    )
    conn.execute(
        'INSERT INTO validation(image_filename, is_validated) VALUES(?,?)',
        (image.name, 1),
    )
    conn.execute(f'DROP TABLE {missing_table}')
    conn.commit()

    connections = []

    def connect(path):
        connections.append(path)
        return conn

    monkeypatch.setattr(sqlite3, 'connect', connect)
    detections, validations = load_media_indexes(
        [image],
        lambda roots, recursive: [db_path],
    )

    assert connections == [str(db_path)]
    assert detections == ({} if missing_table == 'detections' else {str(image): data})
    assert validations == ({} if missing_table == 'validation' else {str(image): True})


def test_load_media_indexes_reports_batch_progress_and_honours_cancellation(
    tmp_path,
):
    db_path = tmp_path / 'detections.db'
    conn = _make_db(db_path)
    conn.commit()
    conn.close()
    parent = tmp_path / 'camera'
    parent.mkdir()
    files = [parent / f'image{i}.jpg' for i in range(450)]

    def candidate_dbs(roots, recursive=False):
        assert roots == [parent]
        assert recursive is False
        return [db_path]

    events = []
    detections, validations = load_media_indexes(
        files,
        candidate_dbs,
        progress=lambda done, total: events.append((done, total)),
    )

    assert detections == {}
    assert validations == {}
    assert events[0] == (0, 450)
    assert events[-1] == (450, 450)
    assert all(total == 450 for _, total in events)
    assert [done for done, _ in events] == sorted(
        done for done, _ in events
    )
    assert any(0 < done < 450 for done, _ in events)

    state = {'cancel': False}
    cancel_events = []

    def cancel_after_first_batch(done, total):
        cancel_events.append((done, total))
        if done > 0:
            state['cancel'] = True

    with pytest.raises(RuntimeError, match='Preview scan superseded'):
        load_media_indexes(
            files,
            candidate_dbs,
            cancelled=lambda: state['cancel'],
            progress=cancel_after_first_batch,
        )

    assert any(0 < done < 450 for done, _ in cancel_events)
    assert cancel_events[-1][0] < 450


@pytest.mark.parametrize('cancel_stage', ['listing', 'preparing'])
def test_preview_cancellation_stops_each_stage(tmp_path, cancel_stage):
    from system.backend.preview_fast import make_preview_media_items

    input_dir = tmp_path / 'input'
    input_dir.mkdir()
    files = [input_dir / f'{name}.jpg' for name in ('a', 'b', 'c')]
    for path in files:
        path.write_bytes(b'x')

    db_path = input_dir / 'detections.db'
    conn = _make_db(db_path)
    conn.commit()
    conn.close()

    state = {'cancel': False}

    def progress(stage, done, total):
        if stage == cancel_stage and done == 1:
            state['cancel'] = True

    services = _FakeServices(files, db_path)
    with pytest.raises(RuntimeError, match='Preview scan superseded'):
        make_preview_media_items(services)(
            str(input_dir),
            include_cached=True,
            cancelled=lambda: state['cancel'],
            progress=progress,
        )

    if cancel_stage == 'listing':
        assert services.built_paths == []
        assert services.validation_calls == 0
    else:
        assert services.built_paths == [files[0]]
        assert services.detection_calls == 0


def test_preview_normalizes_service_cancellation_error(tmp_path):
    from system.backend.preview_fast import make_preview_media_items

    input_dir = tmp_path / 'input'
    input_dir.mkdir()
    file_path = input_dir / 'a.jpg'
    file_path.write_bytes(b'x')

    class _CancellingServices(_FakeServices):
        def _resolve_supported_inputs(self, input_path, *, cancelled=None):
            if cancelled is not None and cancelled():
                raise RuntimeError('用户取消任务')
            yield file_path

    state = {'checks': 0}

    def cancelled():
        state['checks'] += 1
        return state['checks'] >= 2

    services = _CancellingServices([file_path], tmp_path / 'detections.db')
    with pytest.raises(RuntimeError, match='Preview scan superseded'):
        make_preview_media_items(services)(str(input_dir), cancelled=cancelled)
