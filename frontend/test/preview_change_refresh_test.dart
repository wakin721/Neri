import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:neri_flutter/src/api_client.dart';
import 'package:neri_flutter/src/models/job.dart';
import 'package:neri_flutter/src/utils/preview_change_refresh.dart';

void main() {
  final root = Directory('preview-change-test-root').absolute.path;
  String path(String relative) =>
      '$root${Platform.pathSeparator}'
      '${relative.split('/').join(Platform.pathSeparator)}';

  DetectionItem item(
    String relative, {
    bool marked = false,
    String species = '豹猫',
    List<double> bbox = const [0.1, 0.2, 0.6, 0.7],
  }) {
    return DetectionItem(
      filename: relative.split('/').last,
      path: path(relative),
      fileType: 'jpg',
      modifiedAt: '2026-10-10T12:00:00',
      species: [species],
      confidence: 0.9,
      detectionBoxes: [
        DetectionBox(
          species: species,
          confidence: 0.9,
          bbox: bbox,
          falsePositive: marked
              ? const {
                  'number': 1,
                  'level': 'high',
                  'exclude': true,
                  'rule_id': 'rule-1',
                }
              : const {},
        ),
      ],
    );
  }

  test('saved annotations stay compact in preview without changing detail', () {
    final previous = item('01/photo.jpg');
    final detail = DetectionItem(
      filename: previous.filename,
      path: previous.path,
      fileType: previous.fileType,
      detectionBoxes: previous.detectionBoxes,
      reviewStatus: 'partial',
      detectionData: const {
        '检测框': [
          {'物种': '豹猫'},
        ],
        'all_classes': [1],
        'all_confidences': [0.9],
        'names_map': {'1': '豹猫'},
        'tracks': [1],
        'video_reference': {'fps': 30},
        'objects': [1],
        'detect_results': [1],
        'image_annotation': {'species': '豹猫'},
        'annotation_review': {'kind': 'risk'},
      },
    );
    final merged = previous.mergeValidationUpdate(detail);
    expect(merged.detectionData.keys, unorderedEquals(['image_annotation', 'annotation_review']));
    expect(merged.detectionBoxes, same(previous.detectionBoxes));
    expect(merged.reviewStatus, 'partial');
    expect(detail.detectionData['检测框'], isNotEmpty);
    expect(mergePreviewChangeItem(previous, merged).detectionData, same(merged.detectionData));
  });

  test('preview keeps legacy raw-only boxes and sampling evidence', () {
    final previous = item('01/clip.mov');
    const raw = {
      '检测框': [
        {'物种': '豹猫', 'feedback_status': 'confirmed'},
      ],
    };
    final legacy = DetectionItem(
      filename: previous.filename,
      path: previous.path,
      fileType: 'mov',
      detectionData: raw,
    );
    expect(previous.mergeValidationUpdate(legacy).detectionData, raw);
    final sampled = DetectionItem(
      filename: previous.filename,
      path: previous.path,
      fileType: 'mov',
      reviewStatus: 'pending',
      detectionData: const {
        '检测框': [],
        'tracks': [],
        'all_classes': ['empty'],
        'all_confidences': [0.1],
      },
    );
    expect(previous.mergeValidationUpdate(sampled).detectionData, {
      'all_classes': ['empty'],
      'all_confidences': [0.1],
    });
  });

  test('marked paths stay in the exact changed camera directory', () {
    final changed = path('camera-a/photo.jpg');
    final cameraMarked = item('camera-a/same.jpg', marked: true);
    final siblingMarked = item('camera-b/same.jpg', marked: true);
    final sameNamedCameraMarked = item(
      'nested/camera-a/same.jpg',
      marked: true,
    );
    final clean = item('camera-a/clean.jpg');

    expect(
      previewMarkedPathsForChangedFiles(
        [cameraMarked, siblingMarked, sameNamedCameraMarked, clean],
        [changed],
      ),
      [cameraMarked.path],
    );

    final nestedMarked = item('camera-a/sub/same.jpg', marked: true);
    final directMarked = item('camera-a/direct.jpg', marked: true);
    expect(
      previewMarkedPathsForChangedFiles(
        [directMarked, nestedMarked, sameNamedCameraMarked],
        [path('camera-a/sub/photo.jpg')],
      ),
      [nestedMarked.path],
    );
  });

  test('newer operations supersede older snapshots by path and camera', () {
    final tracker = PreviewChangeVersionTracker();
    final firstPath = path('camera-a/first.jpg');
    final otherPath = path('camera-a/other.jpg');
    final first = item('camera-a/first.jpg');
    final sibling = item('camera-b/same.jpg');

    tracker.recordChangedPaths([firstPath]);
    final firstSnapshot = tracker.snapshotForChangedPaths([firstPath]);
    expect(tracker.canApply(firstSnapshot, first), isTrue);
    expect(tracker.canApply(firstSnapshot, sibling), isFalse);

    tracker.recordChangedPaths([otherPath]);
    expect(tracker.canApply(firstSnapshot, first), isFalse);

    tracker.recordChangedPaths([firstPath]);
    final replacementSnapshot = tracker.snapshotForChangedPaths([firstPath]);
    expect(tracker.canApply(replacementSnapshot, first), isTrue);

    tracker.recordItemUpdate(first);
    expect(tracker.canApply(replacementSnapshot, first), isFalse);
    expect(
      tracker.canApply(replacementSnapshot, item('camera-a/other.jpg')),
      isTrue,
    );
  });

  test(
    'superseded snapshots report every changed path in the affected camera',
    () {
      final tracker = PreviewChangeVersionTracker();
      final firstPath = path('camera-a/first.jpg');
      final secondPath = path('camera-a/second.jpg');
      final siblingPath = path('camera-b/same.jpg');
      tracker.recordChangedPaths([firstPath, secondPath, siblingPath]);
      final batchSnapshot = tracker.snapshotForChangedPaths([
        firstPath,
        secondPath,
        siblingPath,
      ]);

      tracker.recordChangedPaths([path('camera-a/newer.jpg')]);

      expect(
        tracker.supersededChangedPaths(batchSnapshot, [
          firstPath,
          secondPath,
          siblingPath,
        ]),
        [firstPath, secondPath],
      );
    },
  );

  test('content comparison detects false-positive and geometry changes', () {
    final base = item('camera-a/photo.jpg');
    final same = item('camera-a/photo.jpg');
    final marked = item('camera-a/photo.jpg', marked: true);
    final resized = item(
      'camera-a/photo.jpg',
      bbox: const [0.2, 0.2, 0.7, 0.8],
    );

    expect(sameDetectionItemContent(base, same), isTrue);
    expect(sameDetectionItemContent(base, marked), isFalse);
    expect(sameDetectionItemContent(base, resized), isFalse);
  });

  test(
    'preview changes post changed and marked paths and decode items',
    () async {
      Map<String, dynamic>? requestBody;
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          expect(request.method, 'POST');
          expect(request.url.path, '/api/preview/changes');
          requestBody = jsonDecode(request.body) as Map<String, dynamic>;
          return http.Response(
            jsonEncode({
              'items': [
                {
                  'filename': 'photo.jpg',
                  'path': path('camera-a/photo.jpg'),
                  'file_type': 'jpg',
                  'species': ['豹猫'],
                  'detection_boxes': [
                    {
                      'species': '豹猫',
                      'bbox': [0.1, 0.2, 0.6, 0.7],
                      'false_positive': {
                        'number': 1,
                        'level': 'high',
                        'exclude': true,
                      },
                    },
                  ],
                },
              ],
            }),
            200,
            headers: const {'content-type': 'application/json; charset=utf-8'},
          );
        }),
      );
      addTearDown(api.close);

      final items = await api.fetchPreviewChanges(
        inputPath: root,
        paths: [path('camera-a/photo.jpg')],
        markedPaths: [path('camera-a/same.jpg')],
      );

      expect(requestBody, {
        'input_path': root,
        'paths': [path('camera-a/photo.jpg')],
        'marked_paths': [path('camera-a/same.jpg')],
      });
      expect(items, hasLength(1));
      expect(items.single.path, path('camera-a/photo.jpg'));
      expect(items.single.detectionBoxes.single.falsePositive['number'], 1);
    },
  );

  test('preview memory merges markers without overwriting manual fields', () {
    const firstMarker = <String, dynamic>{
      'number': 1,
      'level': 'high',
      'exclude': true,
      'show': true,
    };
    const secondMarker = <String, dynamic>{
      'number': 2,
      'level': 'suspect',
      'exclude': false,
      'show': false,
    };
    const firstBbox = <double>[0.1, 0.2, 0.3, 0.4];
    const secondBbox = <double>[0.5, 0.2, 0.8, 0.6];
    final firstBox = DetectionBox(
      species: '豹猫',
      bbox: firstBbox,
      confidence: 0.91,
      observationId: 'obs-1',
      predictedSpecies: '豹猫',
      feedbackStatus: 'confirmed',
      photoBoxNumber: 1,
      falsePositive: firstMarker,
      rejectionCluster: const {'id': 'cluster-1'},
      candidates: const [
        {'name': '豹猫', 'observation_id': 'obs-1'},
      ],
    );
    final secondBox = DetectionBox(
      species: '赤狐',
      bbox: secondBbox,
      confidence: 0.72,
      observationId: 'obs-2',
      photoBoxNumber: 2,
      rejectionCluster: const {'id': 'cluster-2'},
      candidates: const [
        {'name': '赤狐', 'observation_id': 'obs-2'},
      ],
    );
    final species = <String>['豹猫', '赤狐'];
    final MediaGroupingTime groupingTime = (
      dateTaken: '2026-10-10',
      timeTaken: null,
      modifiedAt: '2026-10-10T12:00:00',
    );
    final current = DetectionItem(
      filename: 'photo.jpg',
      path: path('camera-a/photo.jpg'),
      fileType: 'jpg',
      dateTaken: '2026-10-10',
      modifiedAt: '2026-10-10T12:00:00',
      width: 1920,
      height: 1080,
      sizeBytes: 1234,
      species: species,
      confidence: 0.72,
      detectionBoxes: [firstBox, secondBox],
      detectionData: {
        '检测框': [
          {
            '物种': '豹猫',
            '边界框': firstBbox,
            'observation_id': 'obs-1',
            'feedback_status': 'confirmed',
            'false_positive': firstMarker,
            'false_positive_protected': true,
            'custom': 'keep-1',
          },
          {
            '物种': '赤狐',
            '边界框': secondBbox,
            'observation_id': 'obs-2',
            'custom': 'keep-2',
          },
        ],
        '最低置信度': '人工校验',
        'image_annotation': const {'kind': 'manual', 'species': '豹猫'},
        'unrelated': 7,
      },
      validated: true,
      reviewStatus: 'review',
      previewGroupingTime: groupingTime,
    );
    final projection = DetectionItem(
      filename: 'photo.jpg',
      path: path('camera-a/photo.jpg'),
      fileType: 'jpg',
      detectionBoxes: [
        const DetectionBox(
          species: '服务端标签',
          bbox: firstBbox,
          confidence: 0.01,
          observationId: 'obs-1',
          feedbackStatus: 'image_label',
          rejectionCluster: {'id': 'server-cluster'},
        ),
        const DetectionBox(
          species: '服务端标签',
          bbox: secondBbox,
          confidence: 0.02,
          observationId: 'obs-2',
          falsePositive: secondMarker,
        ),
      ],
      detectionData: const {
        '检测框': [
          {'物种': '服务端忽略', '边界框': firstBbox, 'observation_id': 'obs-1'},
          {
            '物种': '服务端忽略',
            '边界框': secondBbox,
            'observation_id': 'obs-2',
            'false_positive': secondMarker,
          },
        ],
        '最低置信度': '服务端忽略',
        'new_server_field': 99,
      },
    );

    final merged = mergePreviewMemory(current, projection);

    expect(identical(merged, current), isFalse);
    expect(merged.detectionBoxes[0].falsePositive, isEmpty);
    expect(merged.detectionBoxes[1].falsePositive, secondMarker);
    expect(merged.detectionBoxes[0].species, '豹猫');
    expect(merged.detectionBoxes[0].confidence, 0.91);
    expect(merged.detectionBoxes[0].predictedSpecies, '豹猫');
    expect(merged.detectionBoxes[0].feedbackStatus, 'confirmed');
    expect(merged.detectionBoxes[0].rejectionCluster, {'id': 'cluster-1'});
    expect(
      identical(merged.detectionBoxes[0].bbox, current.detectionBoxes[0].bbox),
      isTrue,
    );
    expect(merged.detectionBoxes[1].species, '赤狐');
    expect(merged.detectionBoxes[1].feedbackStatus, isNull);
    expect(merged.detectionBoxes[1].rejectionCluster, {'id': 'cluster-2'});

    final rawBoxes = merged.detectionData['检测框'] as List;
    final firstRaw = rawBoxes[0] as Map;
    final secondRaw = rawBoxes[1] as Map;
    expect(firstRaw.containsKey('false_positive'), isFalse);
    expect(firstRaw['false_positive_protected'], isTrue);
    expect(firstRaw['feedback_status'], 'confirmed');
    expect(firstRaw['custom'], 'keep-1');
    expect(secondRaw['false_positive'], secondMarker);
    expect(secondRaw['物种'], '赤狐');
    expect(secondRaw['custom'], 'keep-2');
    expect(merged.detectionData['最低置信度'], '人工校验');
    expect(merged.detectionData['image_annotation'], {
      'kind': 'manual',
      'species': '豹猫',
    });
    expect(merged.detectionData['unrelated'], 7);
    expect(merged.detectionData.containsKey('new_server_field'), isFalse);
    expect(identical(merged.species, species), isTrue);
    expect(merged.validated, isTrue);
    expect(merged.reviewStatus, 'review');
    expect(merged.previewGroupingTime, groupingTime);
  });

  test('preview memory maps projection boxes onto raw boxes when detectionData '
      'is omitted', () {
    const marker = <String, dynamic>{
      'number': 3,
      'level': 'high',
      'exclude': true,
    };
    final invalidRaw = <String, dynamic>{
      '物种': '无效框',
      '边界框': <double>[],
      'observation_id': 'obs-invalid',
      'custom': 'invalid',
    };
    final current = DetectionItem(
      filename: 'photo.jpg',
      path: path('camera-a/photo.jpg'),
      fileType: 'jpg',
      detectionBoxes: const [
        DetectionBox(
          species: '岩松鼠',
          bbox: [0.2, 0.2, 0.6, 0.6],
          observationId: 'obs-2',
        ),
      ],
      detectionData: {
        '检测框': [
          invalidRaw,
          'not-a-box',
          {
            '物种': '岩松鼠',
            '边界框': [0.2, 0.2, 0.6, 0.6],
            'observation_id': 'obs-2',
            'box_known_score': 0.444,
          },
        ],
        '拍摄时间': '2026-10-10 12:00:00',
      },
    );
    final markedProjection = DetectionItem(
      filename: 'photo.jpg',
      path: path('camera-a/photo.jpg'),
      fileType: 'jpg',
      detectionBoxes: const [
        DetectionBox(
          species: '服务端',
          bbox: [0.2, 0.2, 0.6, 0.6],
          observationId: 'obs-2',
          falsePositive: marker,
        ),
      ],
    );
    final clearedProjection = DetectionItem(
      filename: 'photo.jpg',
      path: path('camera-a/photo.jpg'),
      fileType: 'jpg',
      detectionBoxes: const [
        DetectionBox(
          species: '服务端',
          bbox: [0.2, 0.2, 0.6, 0.6],
          observationId: 'obs-2',
        ),
      ],
    );

    final marked = mergePreviewMemory(current, markedProjection);

    expect(marked.detectionBoxes.single.falsePositive, marker);
    expect(marked.detectionBoxes.single.species, '岩松鼠');
    final markedRaw = marked.detectionData['检测框'] as List;
    expect(identical(markedRaw[0], invalidRaw), isTrue);
    expect(markedRaw[1], 'not-a-box');
    final validRaw = markedRaw[2] as Map;
    expect(validRaw['false_positive'], marker);
    expect(validRaw['box_known_score'], 0.444);
    expect(validRaw['物种'], '岩松鼠');
    expect(marked.detectionData['拍摄时间'], '2026-10-10 12:00:00');

    final cleared = mergePreviewMemory(marked, clearedProjection);
    expect(cleared.detectionBoxes.single.falsePositive, isEmpty);
    final clearedRaw = cleared.detectionData['检测框'] as List;
    expect(identical(clearedRaw[0], invalidRaw), isTrue);
    expect((clearedRaw[2] as Map).containsKey('false_positive'), isFalse);
    expect(
      identical(mergePreviewMemory(cleared, clearedProjection), cleared),
      isTrue,
    );
  });

  test('preview memory null projection clears old markers idempotently', () {
    const oldMarker = <String, dynamic>{
      'number': 4,
      'level': 'high',
      'exclude': true,
    };
    const bbox = <double>[0.15, 0.25, 0.55, 0.75];
    final current = DetectionItem(
      filename: 'photo.jpg',
      path: path('camera-a/photo.jpg'),
      fileType: 'jpg',
      detectionBoxes: const [
        DetectionBox(
          species: '豹猫',
          bbox: bbox,
          observationId: 'obs-1',
          feedbackStatus: 'confirmed',
          falsePositive: oldMarker,
        ),
      ],
      detectionData: const {
        '检测框': [
          {
            '物种': '豹猫',
            '边界框': bbox,
            'observation_id': 'obs-1',
            'false_positive': oldMarker,
            'false_positive_protected': true,
            'custom': 'keep',
          },
        ],
        'remark': 'keep',
      },
    );

    final cleared = mergePreviewMemory(current, null);

    expect(identical(cleared, current), isFalse);
    expect(cleared.detectionBoxes.single.falsePositive, isEmpty);
    expect(cleared.detectionBoxes.single.feedbackStatus, 'confirmed');
    expect(cleared.detectionBoxes.single.species, '豹猫');
    expect(identical(cleared.detectionBoxes.single.bbox, bbox), isTrue);
    final raw = (cleared.detectionData['检测框'] as List).single as Map;
    expect(raw.containsKey('false_positive'), isFalse);
    expect(raw['false_positive_protected'], isTrue);
    expect(raw['custom'], 'keep');
    expect(cleared.detectionData['remark'], 'keep');
    expect(identical(mergePreviewMemory(cleared, null), cleared), isTrue);

    final unmarked = item('camera-a/unmarked.jpg');
    expect(identical(mergePreviewMemory(unmarked, null), unmarked), isTrue);
  });

  test('preview memory returns identical when markers already match or path '
      'differs', () {
    const marker = <String, dynamic>{
      'number': 5,
      'level': 'suspect',
      'exclude': false,
    };
    final current = DetectionItem(
      filename: 'photo.jpg',
      path: path('camera-a/photo.jpg'),
      fileType: 'jpg',
      detectionBoxes: const [
        DetectionBox(
          species: '豹猫',
          bbox: [0.1, 0.2, 0.6, 0.7],
          observationId: 'obs-1',
          falsePositive: marker,
        ),
      ],
      detectionData: const {
        '检测框': [
          {
            '物种': '豹猫',
            '边界框': [0.1, 0.2, 0.6, 0.7],
            'observation_id': 'obs-1',
            'false_positive': marker,
            'custom': 'keep',
          },
        ],
      },
    );
    final matchingProjection = DetectionItem(
      filename: 'photo.jpg',
      path: path('camera-a/photo.jpg'),
      fileType: 'jpg',
      detectionBoxes: const [
        DetectionBox(
          species: '不同标签',
          bbox: [0.1, 0.2, 0.6, 0.7],
          confidence: 0.01,
          observationId: 'obs-1',
          falsePositive: marker,
        ),
      ],
    );
    final otherPathProjection = DetectionItem(
      filename: 'photo.jpg',
      path: path('camera-b/photo.jpg'),
      fileType: 'jpg',
      detectionBoxes: const [
        DetectionBox(
          species: '豹猫',
          bbox: [0.1, 0.2, 0.6, 0.7],
          observationId: 'obs-1',
        ),
      ],
    );

    expect(
      identical(mergePreviewMemory(current, matchingProjection), current),
      isTrue,
    );
    expect(
      identical(mergePreviewMemory(current, otherPathProjection), current),
      isTrue,
    );

    final clean = item('camera-a/clean.jpg');
    final cleanProjection = DetectionItem(
      filename: 'clean.jpg',
      path: clean.path,
      fileType: 'jpg',
      detectionBoxes: const [
        DetectionBox(
          species: '不同标签',
          bbox: [0.1, 0.2, 0.6, 0.7],
          observationId: 'obs-clean',
        ),
      ],
    );
    expect(
      identical(mergePreviewMemory(clean, cleanProjection), clean),
      isTrue,
    );
  });

  test('preview memory rejects changed geometry, frame, and box identity', () {
    const appliedMarker = <String, dynamic>{
      'number': 6,
      'level': 'high',
      'exclude': true,
    };
    const oldMarker = <String, dynamic>{
      'number': 1,
      'level': 'suspect',
      'exclude': false,
    };
    const bboxA = <double>[0.1, 0.1, 0.3, 0.3];
    const bboxAChanged = <double>[0.15, 0.15, 0.35, 0.35];
    const bboxB = <double>[0.4, 0.4, 0.6, 0.6];
    const bboxC = <double>[0.7, 0.7, 0.9, 0.9];
    final current = DetectionItem(
      filename: 'video.mp4',
      path: path('camera-a/video.mp4'),
      fileType: 'mp4',
      detectionBoxes: const [
        DetectionBox(species: '豹猫', bbox: bboxA, observationId: 'same-obs'),
        DetectionBox(
          species: '赤狐',
          bbox: bboxB,
          frameIndex: 0,
          observationId: 'obs-b',
          falsePositive: oldMarker,
        ),
        DetectionBox(species: '岩松鼠', bbox: bboxC, observationId: 'obs-c'),
      ],
      detectionData: const {
        '检测框': [
          {'物种': '豹猫', '边界框': bboxA, 'observation_id': 'same-obs'},
          {
            '物种': '赤狐',
            '边界框': bboxB,
            'frame_index': 0,
            'observation_id': 'obs-b',
            'false_positive': oldMarker,
          },
          {'物种': '岩松鼠', '边界框': bboxC, 'observation_id': 'obs-c'},
        ],
      },
    );
    final projection = DetectionItem(
      filename: 'video.mp4',
      path: path('camera-a/video.mp4'),
      fileType: 'mp4',
      detectionBoxes: const [
        DetectionBox(
          species: '豹猫',
          bbox: bboxAChanged,
          observationId: 'same-obs',
          falsePositive: appliedMarker,
        ),
        DetectionBox(
          species: '赤狐',
          bbox: bboxB,
          frameIndex: 1,
          observationId: 'obs-b',
          falsePositive: appliedMarker,
        ),
        DetectionBox(
          species: '岩松鼠',
          bbox: bboxC,
          observationId: 'obs-other',
          falsePositive: appliedMarker,
        ),
      ],
    );

    final merged = mergePreviewMemory(current, projection);

    expect(identical(merged, current), isFalse);
    expect(
      merged.detectionBoxes.every((box) => box.falsePositive.isEmpty),
      isTrue,
    );
    final raw = merged.detectionData['检测框'] as List;
    expect(
      raw.whereType<Map>().every((box) => !box.containsKey('false_positive')),
      isTrue,
    );
    expect(merged.detectionBoxes[0].bbox, bboxA);
    expect(merged.detectionBoxes[1].frameIndex, 0);
    expect(merged.detectionBoxes[2].observationId, 'obs-c');
    expect(merged.detectionData['检测框'], hasLength(3));
  });

  test(
    'preview memory matches reordered raw and normalized boxes by identity',
    () {
      const newMarker = <String, dynamic>{
        'number': 7,
        'level': 'high',
        'exclude': true,
      };
      const oldMarker = <String, dynamic>{
        'number': 2,
        'level': 'suspect',
        'exclude': false,
      };
      const bboxA = <double>[0.1, 0.1, 0.3, 0.3];
      const bboxB = <double>[0.4, 0.4, 0.6, 0.6];
      final current = DetectionItem(
        filename: 'photo.jpg',
        path: path('camera-a/photo.jpg'),
        fileType: 'jpg',
        detectionBoxes: const [
          DetectionBox(species: '豹猫', bbox: bboxA, observationId: 'obs-a'),
          DetectionBox(
            species: '赤狐',
            bbox: bboxB,
            observationId: 'obs-b',
            falsePositive: oldMarker,
          ),
        ],
        detectionData: const {
          '检测框': [
            {'物种': '豹猫', '边界框': bboxA, 'observation_id': 'obs-a'},
            {
              '物种': '赤狐',
              '边界框': bboxB,
              'observation_id': 'obs-b',
              'false_positive': oldMarker,
            },
          ],
        },
      );
      final projection = DetectionItem(
        filename: 'photo.jpg',
        path: path('camera-a/photo.jpg'),
        fileType: 'jpg',
        detectionBoxes: const [
          DetectionBox(
            species: '赤狐',
            bbox: bboxB,
            observationId: 'obs-b',
            falsePositive: newMarker,
          ),
          DetectionBox(species: '豹猫', bbox: bboxA, observationId: 'obs-a'),
        ],
      );

      final merged = mergePreviewMemory(current, projection);

      expect(merged.detectionBoxes[0].falsePositive, isEmpty);
      expect(merged.detectionBoxes[1].falsePositive, newMarker);
      final raw = merged.detectionData['检测框'] as List;
      expect((raw[0] as Map).containsKey('false_positive'), isFalse);
      expect((raw[1] as Map)['false_positive'], newMarker);
    },
  );
}
