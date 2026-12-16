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
}
