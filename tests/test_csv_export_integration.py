"""Exercise real annotation persistence, reload and CSV serialization together."""
import csv
from datetime import datetime
import os
from copy import deepcopy
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

from PIL import Image
import pytest

from system import data_processor
from system.backend import services
from system.backend import validation_service as legacy
from system.backend.models import (
    ValidationBatchMarkRequest, ValidationExportRequest, ValidationMarkRequest,
)


@pytest.fixture
def media(tmp_path, monkeypatch):
    catalogue = tmp_path / 'species.db'
    with closing(sqlite3.connect(catalogue)) as connection:
        connection.execute(
            'CREATE TABLE species (中文名, 学名, 纲, 目中文名, 目拉丁名, '
            '科中文名, 科拉丁名, 属中文名, 属拉丁名, 物种类型)'
        )
        connection.executemany(
            'INSERT INTO species (中文名, 物种类型) VALUES (?, ?)',
            [('fox', '兽'), ('cat', '兽'), ('bird', '鸟')],
        )
        connection.commit()
    monkeypatch.setattr(data_processor, 'resource_path', lambda _: str(catalogue))
    monkeypatch.setattr(legacy, 'resource_path', lambda _: str(catalogue))
    # These tests exercise annotation/CSV integration, not legacy config loading.
    monkeypatch.setattr(data_processor, '_resolve_confidence_settings', lambda values: dict(values or {}))
    monkeypatch.setenv('NERI_DINO_STATE_DIR', str(tmp_path / 'state'))
    import system.training
    monkeypatch.setattr(system.training, 'get_queue', lambda: SimpleNamespace(
        enqueue_many_async=lambda values: None,
        enqueue_async=lambda *args, **kwargs: None,
    ))

    def create(relative, payload=None):
        path = tmp_path / 'media' / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == '.mp4':
            path.write_bytes(b'test-video')
        else:
            exif = Image.Exif()
            exif[36867] = '2026:11:13 12:00:00'
            with Image.new('RGB', (20, 20)) as image:
                image.save(path, exif=exif)
        if payload is not None:
            legacy._persist_validation_updates([(path, payload, None)], path.parent)
        return path

    return tmp_path / 'media', create


def export_rows(root, **kwargs):
    response = services.export_validation_data(ValidationExportRequest(
        input_path=str(root), file_format='csv', **kwargs,
    ))
    rows = []
    for output in response.output_paths:
        with Path(output).open(encoding='utf-8-sig', newline='') as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def box(species, confidence, **kwargs):
    return {'物种': species, '置信度': confidence, '边界框': [0, 0, 8, 8], **kwargs}


@pytest.mark.parametrize('name,count', [('fox,Unknown', '1,1'), ('Unknown，fox', '1，3')])
def test_legacy_empty_box_is_not_an_extra_species_on_reload_or_export(media, name, count):
    root, create = media
    payload = {
        '物种名称': name, '物种数量': count, '最低置信度': '人工校验',
        '检测框': [
            box('fox', .97),
            box('空', .4, feedback_status='confirmed', label_source='box_annotation'),
        ],
    }
    path = create('old.jpg', payload)
    item = services.preview_media_item(str(path), str(root))
    expected = '3' if count.endswith('3') else '1'
    assert item.detection_data['物种名称'] == 'fox'
    assert item.detection_data['物种数量'] == expected
    assert item.detection_data['检测框'][1]['物种'] == '空'
    row = export_rows(root)[0]
    assert (row['物种名称'], str(row['物种数量'])) == ('fox', expected)
    with closing(sqlite3.connect(root / 'detections.db')) as connection:
        original = json.loads(connection.execute(
            'SELECT detection_json FROM detections WHERE image_filename=?', (path.name,),
        ).fetchone()[0])
    assert original['物种名称'] == name
    assert original['物种数量'] == count


def test_keep_real_unknown_and_explicit_whole_image_counts(tmp_path):
    from system.backend.dino_feedback_service import _recompute_detection_summary
    from system.backend.dinov3_image_feedback import restore_frozen_image_labels

    record = {
        '最低置信度': '人工校验', '物种名称': 'fox,Unknown', '物种数量': '1,1',
        '检测框': [box('fox', .97), box('空', .3, feedback_status='confirmed'), box('Unknown', .2)],
    }
    assert restore_frozen_image_labels(record, tmp_path / 'a.jpg') == record
    _recompute_detection_summary(record)
    assert (record['物种名称'], record['物种数量']) == ('fox,Unknown', '1,1')
    record['检测框'].pop()
    record['image_annotation'] = {'source': 'human', 'species': 'fox,Unknown', 'count': '3,1'}
    _recompute_detection_summary(record)
    reviewed = restore_frozen_image_labels(record, tmp_path / 'a.jpg')
    assert (reviewed['物种名称'], reviewed['物种数量']) == ('fox,Unknown', '3,1')


@pytest.mark.parametrize('batch', [False, True])
def test_confirm_filters_reach_persisted_csv_for_single_and_batch(media, batch):
    root, create = media
    paths = []
    for count in (1, 2):
        paths.append(create(f'{count}.jpg', {
            '物种名称': 'fox,cat', '物种数量': f'{count},1',
            '检测框': [box('fox', 0.9) for _ in range(count)] + [box('cat', 0.3)],
        }))
    options = dict(input_path=str(root), action='correct',
                   confidence_settings={'global': 0.8}, min_frame_ratio=0.2)
    if batch:
        services.mark_validation_items(ValidationBatchMarkRequest(
            file_paths=list(map(str, paths)), **options,
        ))
    else:
        for path in paths:
            services.mark_validation_item(ValidationMarkRequest(file_path=str(path), **options))
    for path, count in zip(paths, (1, 2)):
        reloaded = services.preview_media_item(str(path), str(root))
        assert reloaded.detection_data['物种名称'] == 'fox'
        assert reloaded.detection_data['物种数量'] == str(count)
    rows = export_rows(root, confidence_settings={'global': 0.99})
    assert [(row['物种名称'], row['物种数量']) for row in rows] == [('fox', '1'), ('fox', '2')]
    assert all(row['最低置信度'] == '人工校验' for row in rows)


def test_video_confirmation_uses_filtered_tracks_then_preserves_human_count(media):
    root, create = media
    path = create('clip.mp4', {
        'total_frames_processed': 10,
        'tracks': {
            'fox': [{'species': 'fox', 'confidence': 0.9, 'bbox': [0, 0, 8, 8],
                     'frame_index': i} for i in range(5)],
            'bird': [{'species': 'bird', 'confidence': 0.9, 'bbox': [0, 0, 8, 8],
                      'frame_index': 0}],
        },
    })
    services.mark_validation_item(ValidationMarkRequest(
        input_path=str(root), file_path=str(path), action='correct',
        confidence_settings={'global': 0.8}, min_frame_ratio=0.2,
    ))
    row = export_rows(root)[0]
    assert (row['物种名称'], row['物种数量'], row['格式']) == ('fox', '1', 'MP4')
    services.mark_validation_item(ValidationMarkRequest(
        input_path=str(root), file_path=str(path), action='update',
        species_name='fox', species_count='4',
    ))
    services.mark_validation_item(ValidationMarkRequest(
        input_path=str(root), file_path=str(path), action='correct',
        confidence_settings={'global': 0.99}, min_frame_ratio=1.0,
    ))
    assert export_rows(root)[0]['物种数量'] == '4'


def test_species_change_invalidates_old_manual_type_across_reload(media):
    root, create = media
    path = create('photo.jpg', {
        '物种名称': 'bird', '物种数量': '1', '物种类型': '鸟', '最低置信度': '人工校验',
    })
    services.mark_validation_item(ValidationMarkRequest(
        input_path=str(root), file_path=str(path), action='update',
        species_name='fox', species_count='1',
    ))
    row = export_rows(root)[0]
    assert (row['物种名称'], row['物种类型']) == ('fox', '兽')


def test_combined_export_retains_camera_identity_status_and_tie_order(media):
    root, create = media
    for name in ('cam-a/IMG_10.JPG', 'cam-a/IMG_2.JPG', 'cam-b/IMG_2.JPG'):
        create(name, {'检测框': [box('fox', 0.9)]})
    create('cam-b/new.JPG')
    create('cam-b/empty.JPG', {'检测框': []})
    rows = export_rows(root)
    indexed = {row['相对路径'].replace('\\', '/'): row for row in rows}
    assert len(indexed) == 5
    assert indexed['cam-a/IMG_2.JPG']['独立探测首只'] == '1'
    assert indexed['cam-a/IMG_10.JPG']['独立探测首只'] == ''
    assert indexed['cam-b/IMG_2.JPG']['独立探测首只'] == '1'
    assert indexed['cam-b/new.JPG']['检测状态'] == '未检测'
    assert indexed['cam-b/new.JPG']['物种名称'] == ''
    assert indexed['cam-b/empty.JPG']['检测状态'] == '已检测'
    assert indexed['cam-b/empty.JPG']['物种名称'] == '空'
    assert {row['格式'] for row in rows} == {'JPG'}


def test_export_mixes_exif_offsets_and_video_on_one_camera_clock(media):
    root, create = media
    # UTC conversion would reorder these captures and move them to different days.
    for name, timestamp, offset in [
        ('late.JPG', '2026:11:14 00:40:00', '+08:00'),
        ('first.JPG', '2026:11:13 23:50:00', '-05:00'),
        ('next.JPG', '2026:11:14 00:05:00', None),
    ]:
        path = create(name, {'检测框': [box('fox', 0.9)]})
        exif = Image.Exif()
        exif[36867] = timestamp
        if offset:
            exif[36881] = offset
        with Image.new('RGB', (20, 20)) as image:
            image.save(path, exif=exif)
    video = create('video.mp4')
    stamp = datetime(2026, 11, 14, 0, 1).timestamp()
    os.utime(video, (stamp, stamp))

    rows = {row['文件名']: row for row in export_rows(root)}
    assert rows['first.JPG']['拍摄时间'] == '23:50:00'
    assert rows['first.JPG']['工作天数'] == '1'
    assert rows['video.mp4']['工作天数'] == '2'
    assert rows['next.JPG']['工作天数'] == '2'
    assert rows['late.JPG']['工作天数'] == '2'
    assert [rows[name]['独立探测首只'] for name in ('first.JPG', 'next.JPG', 'late.JPG')] == ['1', '', '1']


def test_export_uses_current_source_identity_instead_of_stale_payload(media):
    root, create = media
    create('cam/photo.JPG', {
        '文件名': 'old-name.mp4', '格式': 'mp4', '相对路径': 'old-camera/old-name.mp4',
        '_source_path': 'old-source', '检测框': [],
    })
    row = export_rows(root)[0]
    assert row['文件名'] == 'photo.JPG'
    assert row['格式'] == 'JPG'
    assert row['相对路径'].replace('\\', '/') == 'cam/photo.JPG'


@pytest.mark.parametrize('other_automatic_box', [False, True])
def test_real_dinov3_box_feedback_keeps_raw_score_out_of_csv(
    media, monkeypatch, other_automatic_box,
):
    from system.backend import dinov3_learning as learning
    from system.dinov3.observation_support import apply_dinov3_box_feedback, make_dinov3_observation_id

    root, create = media
    boxes = [box('Unknown', 0.01, accepted=False, within_score=-3)]
    if other_automatic_box:
        boxes.append(box('cat', 0.85, accepted=True, within_score=0.9))
    path = create('feedback.jpg', {'检测框': boxes, 'sequence_completed': True})
    # Crop learning is an independent subsystem; retain real annotation/journal/DB writes.
    monkeypatch.setattr(learning, 'stage_feedback', lambda *args, **kwargs: None)
    monkeypatch.setattr(learning, 'schedule_learning', lambda *args: None)
    apply_dinov3_box_feedback(SimpleNamespace(
        input_path=str(root), file_path=str(path), classification_model_path=str(root / 'model.neri.json'),
        observation_id=make_dinov3_observation_id(path, 0, boxes[0]['边界框']),
        action='update', species_name='fox', feedback_operation_id='csv-feedback',
    ))
    saved = services.preview_media_item(str(path), str(root)).detection_data
    assert saved['检测框'][0]['置信度'] == 0.01
    row = export_rows(root)[0]
    assert 'fox' in row['物种名称']
    if other_automatic_box:
        assert float(row['最低置信度']) == pytest.approx(0.85)
    else:
        assert row['最低置信度'] == '人工校验'


@pytest.mark.parametrize('recipe', ['tgef', 'dual_evidence_c1'])
@pytest.mark.parametrize('summary_only', [True, False])
def test_final_human_image_label_exports_final_boxes_statistics_and_evidence(
    media, monkeypatch, recipe, summary_only,
):
    root, create = media
    first_box = box(
        '赤狐', 0.9, best_known_species='赤狐', accepted=True, known_score=-0.911,
        threshold=-1.018, within_score=0.8, ridge_score=0.65,
        inference_recipe=recipe,
        候选项=[{'name': '赤狐', 'within_score': 0.8, 'ridge_score': 0.65}],
    )
    empty_box = box(
        '空', 0.9, best_known_species='中亚兔', accepted=True, known_score=-0.5,
        threshold=-1.018, within_score=0.8, ridge_score=0.65,
        inference_recipe=recipe, feedback_status='confirmed',
        label_source='box_annotation', learning_eligible=False,
        候选项=[{'name': '中亚兔', 'within_score': 0.8, 'ridge_score': 0.65}],
    )
    payload = {
        '物种名称': '中亚兔', '物种数量': '1', '最低置信度': '人工校验',
        '检测框': [first_box, empty_box],
    }
    if not summary_only:
        corrected = deepcopy(first_box)
        corrected.update(
            物种='中亚兔', feedback_status='image_label',
            label_source='image_annotation', learning_eligible=False,
            image_annotation_original=deepcopy(first_box),
        )
        payload = {
            **payload,
            '检测框': [corrected, deepcopy(empty_box)],
            'image_annotation': {
                'species': '中亚兔', 'count': '1', 'source': 'human',
                'operation_id': 'bulk',
            },
        }
    path = create('frozen.jpg', payload)
    legacy._persist_validation_updates([(path, payload, True)], root)

    captured = []
    original_export = data_processor.DataProcessor.export_to_excel

    def capture(rows, *args, **kwargs):
        captured.append(deepcopy(rows))
        return original_export(rows, *args, **kwargs)

    monkeypatch.setattr(data_processor.DataProcessor, 'export_to_excel', capture)
    row = export_rows(root)[0]

    assert (row['物种名称'], str(row['物种数量']), row['最低置信度'],
            row['检测状态'], row['独立探测首只']) == (
        '中亚兔', '1', '人工校验', '人工校验', '1',
    )
    exported = captured[0][0]
    corrected, excluded = exported['检测框']
    assert (corrected['物种'], corrected['feedback_status'],
            corrected['label_source'], corrected['learning_eligible']) == (
        '中亚兔', 'image_label', 'image_annotation', False,
    )
    assert corrected['image_annotation_original']['物种'] == '赤狐'
    assert corrected['候选项'][0]['name'] == '赤狐'
    assert corrected['known_score'] == pytest.approx(-0.911)
    assert (excluded['物种'], excluded['feedback_status'],
            excluded['label_source'], excluded['learning_eligible']) == (
        '空', 'confirmed', 'box_annotation', False,
    )
    annotation = exported['image_annotation']
    assert (annotation['species'], annotation['count'], annotation['source']) == (
        '中亚兔', '1', 'human',
    )
    assert annotation['operation_id'] == ('' if summary_only else 'bulk')
    with closing(sqlite3.connect(root / 'detections.db')) as connection:
        stored = json.loads(connection.execute(
            'SELECT detection_json FROM detections WHERE image_filename=?',
            (path.name,),
        ).fetchone()[0])
    assert stored == payload
