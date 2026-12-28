import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart' show LogicalKeyboardKey;
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:neri_flutter/src/api_client.dart';
import 'package:neri_flutter/src/models/job.dart';
import 'package:neri_flutter/src/models/review_frame.dart';
import 'package:neri_flutter/src/screens/species_validation_screen.dart';
import 'package:neri_flutter/src/widgets/cluster_batch_review_dialog.dart';
import 'package:neri_flutter/src/widgets/detection_media_viewer.dart';
import 'package:neri_flutter/src/widgets/retained_tab.dart';
import 'package:neri_flutter/src/widgets/validation_group_menu.dart';

import 'support/review_frame_helper.dart';

const _pngBase64 =
    'iVBORw0KGgoAAAANSUhEUgAAAAoAAAAKCAIAAAACUFjqAAAAFUlEQVR4nGP8//8/A27AhEduBEsDAKXjAxF9kqZqAAAAAElFTkSuQmCC';

late Directory _tempDirectory;

void _setScreen(WidgetTester tester, Size size) {
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1;
  addTearDown(tester.view.resetPhysicalSize);
  addTearDown(tester.view.resetDevicePixelRatio);
}

Map<String, dynamic> _cluster(int number, {String run = 'run'}) => {
  'cluster_id': '$run:$number',
  'candidate_number': number,
  'run_id': run,
  'model_fingerprint': 'encoder:checkpoint',
  'event_count': 5,
  'min_cluster_events': 5,
  'density_verified': true,
  'is_noise': false,
  'status': 'clustered',
};

DetectionBox _box(
  String? id, {
  int cluster = 1,
  List<double> bbox = const [0.2, 0.2, 0.8, 0.8],
  String species = 'Unknown',
  String? feedbackStatus,
  double? centerSimilarity,
  double? membershipStrength,
  String? trackId,
  bool rejectedCandidate = true,
  bool? accepted,
  Map<String, dynamic>? rejectionCluster,
  List<Map<String, dynamic>>? candidates,
}) => DetectionBox(
  species: species,
  bbox: bbox,
  confidence: 0.3,
  trackId: trackId,
  observationId: id,
  feedbackStatus: feedbackStatus,
  accepted: accepted,
  rejectionCluster:
      rejectionCluster ??
      {
        ..._cluster(cluster),
        if (centerSimilarity != null) 'center_similarity': centerSimilarity,
        if (membershipStrength != null)
          'membership_strength': membershipStrength,
      },
  candidates:
      candidates ??
      [
        {
          'name': 'Unknown',
          'accepted': !rejectedCandidate,
          'source': 'dinov3_ridge_within',
        },
      ],
);

DetectionItem _item(
  String name,
  List<DetectionBox> boxes, {
  Map<String, dynamic> detectionData = const {},
  bool validated = false,
}) => DetectionItem(
  filename: '$name.png',
  path: 'C:/synthetic/$name.png',
  fileType: 'png',
  species: const ['Unknown'],
  validated: validated,
  detectionBoxes: boxes,
  detectionData: {
    '物种名称': 'Unknown',
    'sequence_completed': true,
    ...detectionData,
  },
);

ClusterReviewTarget _target(
  String observationId, {
  int cluster = 1,
  String filename = 'frame.png',
  double? centerSimilarity,
  double? membershipStrength,
  String burstKey = 'burst-1',
  String trackId = '',
  String eventId = '',
  String reviewUnit = '',
  int representativeRank = 0,
  String? protectionReason,
  bool? accepted,
  Set<String> issues = const <String>{},
}) {
  final item = _item(filename.replaceAll('.png', ''), [
    _box(observationId, cluster: cluster, accepted: accepted),
  ]);
  return ClusterReviewTarget(
    observationId: observationId,
    clusterId: 'run:$cluster',
    clusterNumber: cluster,
    item: item,
    box: item.detectionBoxes.single,
    reviewUnit: reviewUnit,
    eventId: eventId,
    burstKey: burstKey,
    trackId: trackId,
    representativeRank: representativeRank,
    centerSimilarity: centerSimilarity,
    membershipStrength: membershipStrength,
    protectionReason: protectionReason,
    issues: issues,
  );
}

ClusterReviewTarget _rejectedTarget(
  String id, {
  int cluster = 1,
  String track = 't1',
  String burst = 'b1',
  int rank = 0,
  String? locked,
}) => _target(
  id,
  filename: '$id.png',
  cluster: cluster,
  trackId: track,
  burstKey: burst,
  representativeRank: rank,
  protectionReason: locked,
  accepted: false,
  issues: const {'拒识'},
);

Future<Uint8List> _pngImage(String _) async => base64Decode(_pngBase64);

Future<void> _tapKey(WidgetTester tester, String key) async {
  await tester.tap(find.byKey(ValueKey(key)));
  await tester.pumpAndSettle();
}

Future<void> _tapText(WidgetTester tester, String text) async {
  await tester.tap(find.text(text));
  await tester.pumpAndSettle();
}

Future<void> _rightClickKey(WidgetTester tester, String key) async {
  await tester.tap(
    find.byKey(ValueKey(key)),
    kind: PointerDeviceKind.mouse,
    buttons: kSecondaryMouseButton,
  );
  await tester.pumpAndSettle();
}

Future<void> _openDialog(
  WidgetTester tester, {
  required List<ClusterReviewTarget> targets,
  Future<Uint8List> Function(String observationId) loadThumbnail = _pngImage,
  Future<Uint8List> Function(String observationId) loadContext = _pngImage,
  ReviewFrameLoader? loadFrame,
  List<String> existingSpecies = const <String>[],
  bool enableCameraLink = false,
  Future<Set<String>> Function(List<String>)? onMarkTrackEmpty,
  Future<Set<String>> Function(List<String>)? onCameraLink,
  Future<Map<String, String>> Function(List<List<String>>, Future<void>)?
  loadEmptyPriority,
  ValueChanged<ClusterBatchReviewSelection?>? onResult,
}) async {
  await tester.pumpWidget(
    MaterialApp(
      home: Builder(
        builder: (context) => Scaffold(
          body: TextButton(
            onPressed: () {
              unawaited(
                showDialog<ClusterBatchReviewSelection>(
                  context: context,
                  barrierDismissible: false,
                  builder: (_) => ClusterBatchReviewDialog(
                    clusterId: 'run:1',
                    clusterNumber: 1,
                    targets: targets,
                    existingSpecies: existingSpecies,
                    loadThumbnail: loadThumbnail,
                    loadContext: loadContext,
                    loadFrame: loadFrame,
                    enableCameraLink: enableCameraLink,
                    onMarkTrackEmpty: onMarkTrackEmpty,
                    onCameraLink: onCameraLink,
                    loadEmptyPriority: loadEmptyPriority,
                  ),
                ).then((value) => onResult?.call(value)),
              );
            },
            child: const Text('打开按簇复核'),
          ),
        ),
      ),
    ),
  );
  await tester.tap(find.text('打开按簇复核'));
  await tester.pumpAndSettle();
}

ClusterReviewTarget _anomalyTarget(
  String observationId, {
  required String directory,
  List<ClusterReviewTarget> linkedTargets = const <ClusterReviewTarget>[],
  String? protectionReason,
  Set<String> issues = const <String>{'物种不一致'},
}) {
  final item = DetectionItem(
    filename: '$observationId.png',
    path: '$directory/$observationId.png',
    fileType: 'png',
    species: const ['Unknown'],
    validated: false,
    detectionBoxes: [_box(observationId)],
    detectionData: const {'物种名称': 'Unknown', 'sequence_completed': true},
  );
  return ClusterReviewTarget(
    observationId: observationId,
    clusterId: '',
    clusterNumber: 0,
    item: item,
    box: item.detectionBoxes.single,
    trackId: 'track-$observationId',
    linkedTargets: linkedTargets,
    issues: issues,
    protectionReason: protectionReason,
  );
}

Future<void> _openAnomalyDialog(
  WidgetTester tester, {
  required List<ClusterReviewTarget> targets,
  required bool anomalyReview,
  required bool enableCameraLink,
  required ValueChanged<ClusterBatchReviewSelection?> onResult,
  Future<Set<String>> Function(ClusterBatchReviewSelection)? onBatchSubmit,
  Size size = const Size(1280, 860),
}) async {
  _setScreen(tester, size);
  await tester.pumpWidget(
    MaterialApp(
      home: Builder(
        builder: (context) => Scaffold(
          body: TextButton(
            onPressed: () async {
              final selection = await showDialog<ClusterBatchReviewSelection>(
                context: context,
                barrierDismissible: false,
                builder: (_) => ClusterBatchReviewDialog(
                  clusterId: '',
                  clusterNumber: 0,
                  targets: targets,
                  anomalyReview: anomalyReview,
                  enableCameraLink: enableCameraLink,
                  onBatchSubmit: onBatchSubmit,
                  loadThumbnail: (_) async => base64Decode(_pngBase64),
                  loadContext: (_) async => base64Decode(_pngBase64),
                ),
              );
              onResult(selection);
            },
            child: const Text('打开异常审核'),
          ),
        ),
      ),
    ),
  );
  await tester.tap(find.text('打开异常审核'));
  await tester.pumpAndSettle();
}

Map<String, dynamic> _itemJson(DetectionItem item) => {
  'filename': item.filename,
  'path': item.path,
  'file_type': item.fileType,
  'width': item.width,
  'height': item.height,
  'date_taken': item.dateTaken,
  'modified_at': item.modifiedAt,
  'size_bytes': item.sizeBytes,
  'species': item.species,
  'confidence': item.confidence,
  'detection_boxes': [
    for (final box in item.detectionBoxes)
      {
        'species': box.species,
        'bbox': box.bbox,
        'confidence': box.confidence,
        'frame_index': box.frameIndex,
        'timestamp': box.timestamp,
        'track_id': box.trackId,
        'observation_id': box.observationId,
        'predicted_species': box.predictedSpecies,
        'feedback_status': box.feedbackStatus,
        'candidates': box.candidates,
        'rejection_cluster': box.rejectionCluster,
      },
  ],
  'detection_data': item.detectionData,
  'validated': item.validated,
};

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUp(() {
    _tempDirectory = Directory.systemTemp.createTempSync(
      'neri_cluster_review_',
    );
  });

  tearDown(() async {
    imageCache.clear();
    imageCache.clearLiveImages();
    if (_tempDirectory.existsSync()) {
      await _tempDirectory.delete(recursive: true);
    }
  });

  for (final size in const [Size(1280, 860), Size(800, 700), Size(450, 670)]) {
    testWidgets(
      'cluster preview keeps details and selection accessible at $size',
      (tester) async {
        _setScreen(tester, size);
        final target = _target(
          'preview',
          filename: 'IMAG1892.png',
          cluster: 1,
          centerSimilarity: .91,
          trackId: '11',
        );
        Future<Uint8List> image(String _) async => base64Decode(_pngBase64);
        await _openDialog(
          tester,
          targets: [target],
          loadThumbnail: image,
          loadContext: image,
        );
        final pane = find.byKey(const ValueKey('cr-preview-pane'));
        final info = find.byKey(const ValueKey('cr-file-info'));
        final photo = find.byKey(const ValueKey('cr-context-preview'));
        final crop = find.byKey(const ValueKey('cr-crop-preview'));
        expect(tester.takeException(), isNull);
        expect(
          find.descendant(of: pane, matching: find.text('IMAG1892.png')),
          findsOneWidget,
        );
        expect(tester.getSize(crop).height, greaterThanOrEqualTo(64));
        expect(tester.getSize(photo).width, greaterThan(100));
        if (size.width >= 1200) {
          final bounds = tester.getRect(pane);
          expect(tester.getSize(photo).height, greaterThan(160));
          expect(
            tester.getBottomLeft(photo).dy,
            lessThan(tester.getTopLeft(crop).dy),
          );
          expect(bounds.contains(tester.getRect(crop).bottomRight), isTrue);
        }
        await tester.ensureVisible(info);
        await tester.pumpAndSettle();
        await tester.tap(info);
        await tester.pumpAndSettle();
        final details = tester
            .widget<SelectableText>(find.byType(SelectableText))
            .data!;
        expect(details, contains(target.item.path));
        expect(details, contains('轨迹 11'));
        await tester.tap(find.widgetWithText(TextButton, '关闭'));
        await tester.pumpAndSettle();
        expect(
          tester
              .widget<Checkbox>(
                find.byKey(const ValueKey('cr-checkbox-preview')),
              )
              .value,
          isTrue,
        );
        expect(tester.takeException(), isNull);
      },
    );
  }

  testWidgets(
    'dialog sorts by center similarity or membership, supports view modes, protection, exclusion and size',
    (tester) async {
      _setScreen(tester, const Size(1280, 900));
      final thumbLoads = <String>[];
      final contextLoads = <String>[];
      Future<Uint8List> thumb(String id) async {
        thumbLoads.add(id);
        return base64Decode(_pngBase64);
      }

      Future<Uint8List> contextImage(String id) async {
        contextLoads.add(id);
        return base64Decode(_pngBase64);
      }

      final fullLoads = <String>[];
      final targets = <ClusterReviewTarget>[
        _target(
          't2',
          filename: 'b.png',
          membershipStrength: 0.88,
          burstKey: 'burst-1',
          reviewUnit: 'review-u2',
        ),
        _target(
          't1',
          filename: 'a.png',
          centerSimilarity: 0.95,
          membershipStrength: 0.4,
          burstKey: 'burst-1',
          trackId: 'tr-1',
          reviewUnit: 'review-u1',
          representativeRank: 1,
        ),
        _target(
          't3',
          filename: 'c.png',
          centerSimilarity: 0.7,
          burstKey: 'burst-2',
          trackId: 'tr-2',
          reviewUnit: 'review-u3',
          protectionReason: '已人工标注',
        ),
        _target(
          't4',
          filename: 'd.png',
          centerSimilarity: 0.6,
          burstKey: 'burst-2',
          reviewUnit: 'review-u4',
        ),
      ];
      await _openDialog(
        tester,
        targets: targets,
        loadThumbnail: thumb,
        loadContext: contextImage,
        loadFrame: (id) async {
          fullLoads.add(id);
          return ReviewFrame(
            base64Decode(_pngBase64),
            boxes: const [Rect.fromLTRB(.2, .2, .5, .5)],
          );
        },
      );

      expect(tester.takeException(), isNull);
      expect(find.text('排序：优先中心相似度，缺失项按聚类归属度'), findsOneWidget);
      expect(find.textContaining('membership_strength'), findsNothing);
      expect(find.textContaining('center_similarity'), findsNothing);
      expect(find.text('中心相似度 0.950'), findsWidgets);
      expect(find.text('聚类归属度 0.880'), findsWidgets);
      expect(find.text('已人工标注'), findsOneWidget);
      expect(contextLoads, ['t1']);
      expect(thumbLoads, containsAll(<String>['t1', 't2', 't3', 't4']));

      Checkbox checkbox(String id) =>
          tester.widget<Checkbox>(find.byKey(ValueKey('cr-checkbox-$id')));
      expect(checkbox('t1').value, isTrue);
      expect(checkbox('t2').value, isTrue);
      expect(checkbox('t4').value, isTrue);
      expect(find.byKey(const ValueKey('cr-checkbox-t3')), findsNothing);
      expect(find.text('已选 3 框'), findsOneWidget);

      final positions = [
        for (final id in ['t1', 't2', 't3', 't4'])
          tester.getTopLeft(find.byKey(ValueKey('cr-target-$id'))),
      ];
      for (var index = 0; index < positions.length - 1; index++) {
        final current = positions[index];
        final next = positions[index + 1];
        expect(
          current.dy < next.dy ||
              (current.dy == next.dy && current.dx < next.dx),
          isTrue,
        );
      }

      final sort = find.byKey(const ValueKey('cr-sort-direction'));
      await tester.tap(sort);
      await tester.pumpAndSettle();
      expect(find.text('从低到高'), findsOneWidget);
      expect(
        tester.getTopLeft(find.byKey(const ValueKey('cr-target-t4'))),
        positions.first,
      );
      expect(checkbox('t1').value, isTrue);
      await tester.tap(sort);
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('cr-invert-selection')));
      await tester.pump();
      expect(find.text('已选 0 框'), findsOneWidget);
      await tester.tap(find.byKey(const ValueKey('cr-select-all')));
      await tester.pump();
      expect(find.text('已选 3 框'), findsOneWidget);
      await tester.tap(find.byKey(const ValueKey('cr-exclude-t4')));
      await tester.pump();
      expect(find.text('已选 2 框'), findsOneWidget);
      expect(find.text('已筛除异类'), findsWidgets);
      expect(find.text('筛除异类 1 框'), findsOneWidget);
      await tester.tap(find.byKey(const ValueKey('cr-invert-selection')));
      await tester.pump();
      expect(find.text('已选 0 框'), findsOneWidget);
      await tester.tap(find.byKey(const ValueKey('cr-clear-selection')));
      await tester.pump();
      await tester.tap(find.byKey(const ValueKey('cr-select-all')));
      await tester.pump();
      expect(checkbox('t1').value, isTrue);
      expect(checkbox('t2').value, isTrue);
      expect(find.byKey(const ValueKey('cr-checkbox-t4')), findsWidgets);
      expect(checkbox('t4').value, isFalse);

      final widthBefore = tester
          .getSize(find.byKey(const ValueKey('cr-target-t1')))
          .width;
      final slider = tester.widget<Slider>(
        find.byKey(const ValueKey('cr-thumbnail-size')),
      );
      slider.onChanged!(200);
      await tester.pumpAndSettle();
      final widthAfter = tester
          .getSize(find.byKey(const ValueKey('cr-target-t1')))
          .width;
      expect(widthAfter, greaterThan(widthBefore));
      expect(find.text('200px'), findsOneWidget);

      await tester.tap(find.text('按连拍'));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('cr-group-burst-burst:burst-1')),
        findsOneWidget,
      );
      expect(
        find.byKey(const ValueKey('cr-group-burst-burst:burst-2')),
        findsOneWidget,
      );
      expect(
        find.byKey(const ValueKey('cr-group-thumb-burst-burst:burst-1')),
        findsOneWidget,
      );
      expect(
        find.byKey(const ValueKey('cr-group-burst-unit:review-u1')),
        findsNothing,
      );
      expect(
        find.byKey(const ValueKey('cr-group-burst-unit:review-u2')),
        findsNothing,
      );
      expect(find.byKey(const ValueKey('cr-target-t4')), findsNothing);
      await tester.tap(
        find.byKey(const ValueKey('cr-group-toggle-burst-burst:burst-2')),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const ValueKey('cr-target-t4')), findsOneWidget);
      expect(find.byKey(const ValueKey('cr-checkbox-t3')), findsNothing);

      await tester.tap(find.text('按轨迹'));
      await tester.pumpAndSettle();
      expect(find.text('轨迹 tr-1'), findsWidgets);
      expect(find.byKey(const ValueKey('cr-linked-t1')), findsOneWidget);
      expect(find.byKey(const ValueKey('cr-linked-t2')), findsOneWidget);
      expect(find.text('单框'), findsWidgets);

      expect(fullLoads, isEmpty);
      await tester.tap(find.byKey(const ValueKey('cr-expand-preview')));
      await pumpReviewFrame(tester);
      expect(fullLoads, hasLength(1));
      expect(find.byKey(const ValueKey('review-toggle-boxes')), findsOneWidget);
      expect(
        find.byKey(const ValueKey('cr-expanded-preview-dialog')),
        findsOneWidget,
      );
      await tester.tap(find.byTooltip('关闭代表图'));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('cr-cancel')));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('cluster-batch-review-dialog')),
        findsNothing,
      );
    },
  );

  for (final empty in [false, true]) {
    testWidgets(
      'one cluster representative applies to its eligible track only (empty=$empty)',
      (tester) async {
        _setScreen(tester, const Size(1300, 950));
        final loaded = <String>{};
        Future<Uint8List> image(String id) async {
          loaded.add(id);
          return base64Decode(_pngBase64);
        }

        ClusterBatchReviewSelection? result;
        await _openDialog(
          tester,
          targets: [
            _target(
              'best',
              filename: '01/a.png',
              trackId: '1',
              eventId: 'e',
              representativeRank: 1,
            ),
            _target(
              'linked',
              filename: '01/b.png',
              trackId: '1',
              eventId: 'e',
              burstKey: 'another',
            ),
            _target(
              'locked',
              filename: '01/c.png',
              trackId: '1',
              eventId: 'e',
              protectionReason: '已人工标注',
            ),
            _target('camera', filename: '02/d.png', trackId: '1', eventId: 'e'),
            _target(
              'event',
              filename: '01/e.png',
              trackId: '1',
              eventId: 'next',
            ),
            _target('burst-a', filename: '01/f.png', trackId: '1'),
            _target(
              'burst-b',
              filename: '01/g.png',
              trackId: '1',
              burstKey: 'burst-2',
            ),
            _target('no-id-a', filename: '01/h.png', reviewUnit: 'same'),
            _target('no-id-b', filename: '01/h.png', reviewUnit: 'same'),
          ],
          loadThumbnail: image,
          loadContext: image,
          onResult: (value) => result = value,
        );
        Finder key(String name) => find.byKey(ValueKey('cr-$name'));
        Future<void> tap(String name) async {
          await tester.tap(key(name));
          await tester.pumpAndSettle();
        }

        expect(key('target-best'), findsOneWidget);
        expect(key('target-linked'), findsNothing);
        expect(loaded, isNot(contains('linked')));
        expect(find.text('关联 3 框 · 可标 2 框'), findsOneWidget);
        expect(find.text('已选 7 条轨迹 · 8 框 · 7 文件'), findsOneWidget);
        await tap('exclude-best');
        expect(find.text('已选 6 框'), findsOneWidget);
        await tap('exclude-best');
        await tester.tap(find.text('取消选择'));
        await tester.pumpAndSettle();
        await tap('checkbox-best');
        expect(find.text('已选 1 条轨迹 · 2 框 · 2 文件'), findsOneWidget);
        await tester.tap(find.text('全部目标'));
        await tester.pumpAndSettle();
        expect(tester.widget<Checkbox>(key('checkbox-linked')).value, isTrue);
        expect(key('checkbox-locked'), findsNothing);
        await tap('checkbox-linked');
        await tester.tap(find.text('按轨迹'));
        await tester.pumpAndSettle();
        expect(tester.widget<Checkbox>(key('checkbox-best')).value, isNull);
        await tap('checkbox-best');
        if (!empty) {
          await tester.enterText(key('species-input'), '岩羊');
          await tester.pumpAndSettle();
        }
        await tap(empty ? 'mark-empty-button' : 'assign-species-button');
        expect(find.textContaining('1 条轨迹的 2 个框'), findsOneWidget);
        await tap('confirm-submit');
        expect(result!.observationIds, unorderedEquals(['best', 'linked']));
        expect(result!.speciesName, empty ? '空' : '岩羊');
      },
    );
  }

  testWidgets(
    'video track numbers stay local and per-frame exclusions survive track toggles',
    (tester) async {
      _setScreen(tester, const Size(1250, 900));
      Future<Uint8List> image(String _) async => base64Decode(_pngBase64);
      ClusterReviewTarget frame(String file, int number) {
        final id = '$file-$number';
        final box = DetectionBox(
          species: 'Unknown',
          bbox: const [.1, .2, .4, .6],
          frameIndex: number,
          observationId: id,
          trackId: '1',
        );
        return ClusterReviewTarget(
          observationId: id,
          clusterId: 'run:1',
          clusterNumber: 1,
          item: DetectionItem(
            filename: file,
            path: 'cam/$file',
            fileType: 'mov',
            detectionBoxes: [box],
          ),
          box: box,
          trackId: '1',
          burstKey: 'same',
          representativeRank: number,
        );
      }

      await _openDialog(
        tester,
        targets: [
          for (final file in ['a.mov', 'b.mov']) ...[
            frame(file, 1),
            frame(file, 2),
          ],
        ],
        loadThumbnail: image,
        loadContext: image,
      );
      expect(find.text('已选 2 条轨迹 · 4 框 · 2 文件'), findsOneWidget);
      await tester.tap(find.text('全部目标'));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('cr-exclude-a.mov-2')));
      await tester.pumpAndSettle();
      await tester.tap(find.text('按轨迹'));
      await tester.pumpAndSettle();
      final checkbox = find.byKey(const ValueKey('cr-checkbox-a.mov-1'));
      expect(tester.widget<Checkbox>(checkbox).value, isTrue);
      await tester.tap(checkbox);
      await tester.pumpAndSettle();
      expect(find.text('已选 1 条轨迹 · 2 框 · 1 文件'), findsOneWidget);
      await tester.tap(checkbox);
      await tester.pumpAndSettle();
      expect(find.text('已选 2 条轨迹 · 3 框 · 2 文件'), findsOneWidget);
      await tester.tap(find.byKey(const ValueKey('cr-cancel')));
      await tester.pumpAndSettle();
    },
  );

  testWidgets('preview, selection and exclusion stay separate when resized', (
    tester,
  ) async {
    _setScreen(tester, const Size(1216, 776));
    Future<Uint8List> image(String _) async => base64Decode(_pngBase64);
    await _openDialog(
      tester,
      targets: [
        for (var i = 0; i < 11; i++)
          _target(
            'f$i',
            filename: 'frame-$i.png',
            membershipStrength: 1 - i / 20,
          ),
      ],
      loadThumbnail: image,
      loadContext: image,
    );
    Finder control(String name) => find.byKey(ValueKey('cr-$name'));
    expect(find.text('当前框'), findsOneWidget);
    expect(find.text('同帧其他框'), findsOneWidget);
    final slider = tester.widget<Slider>(control('thumbnail-size'));
    expect(slider.value, 180);
    for (final name in ['target-f1', 'context-f0']) {
      await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
      await tester.tap(control(name));
      await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
      await pumpReviewFrame(tester);
      await tester.tap(find.byTooltip('关闭代表图'));
      await tester.pumpAndSettle();
      expect(control('context-f0'), findsOneWidget);
      expect(find.text('已选 11 框'), findsOneWidget);
    }
    // The compact setting still fits all eleven targets in the viewport.
    slider.onChanged!(100);
    await tester.pumpAndSettle();
    final check = tester.getRect(control('checkbox-f1'));
    final exclude = tester.getRect(control('exclude-f1'));
    for (final rect in [check, exclude]) {
      expect(rect.shortestSide, greaterThanOrEqualTo(48));
    }
    expect(check.overlaps(exclude), isFalse);
    expect(
      tester.getTopLeft(control('target-f0')).dy,
      tester.getTopLeft(control('target-f4')).dy,
    );
    expect(
      tester.getBottomRight(control('target-f10')).dy,
      lessThanOrEqualTo(tester.getBottomRight(control('grid-scroll')).dy),
    );
    await tester.tap(control('target-f1'));
    await tester.pumpAndSettle();
    expect(control('context-f1'), findsOneWidget);
    expect(find.text('已选 11 框'), findsOneWidget);
    await tester.tap(control('checkbox-f2'));
    await tester.pumpAndSettle();
    expect(control('context-f1'), findsOneWidget);
    expect(find.text('已选 10 框'), findsOneWidget);
    await tester.tap(control('exclude-f3'));
    await tester.pumpAndSettle();
    expect(tester.widget<Checkbox>(control('checkbox-f3')).onChanged, isNull);
    expect(find.text('已选 9 框'), findsOneWidget);

    addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
    for (final (size, scale) in [
      (const Size(960, 720), 1.0),
      (const Size(760, 780), 1.0),
      (const Size(640, 480), 1.3),
      (const Size(390, 760), 1.0),
      (const Size(360, 640), 1.0),
      (const Size(1100, 720), 1.6),
    ]) {
      tester.view.physicalSize = size;
      tester.platformDispatcher.textScaleFactorTestValue = scale;
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull, reason: '$size at $scale');
      expect(control('context-f1'), findsOneWidget);
      await tester.ensureVisible(control('mark-empty-button'));
      await tester.pumpAndSettle();
      expect(control('mark-empty-button').hitTestable(), findsOneWidget);
      expect(find.text('已选 9 框'), findsOneWidget);
    }
  });

  testWidgets('thumbnail grid loads lazily and reuses cached requests', (
    tester,
  ) async {
    _setScreen(tester, const Size(1280, 900));
    var thumbnailRequests = 0;
    Future<Uint8List> loadThumbnail(String observationId) async {
      thumbnailRequests += 1;
      return base64Decode(_pngBase64);
    }

    Future<Uint8List> loadContext(String observationId) async =>
        base64Decode(_pngBase64);
    final targets = <ClusterReviewTarget>[
      for (var index = 0; index < 500; index++)
        _target(
          'obs-$index',
          filename: 'frame-$index.png',
          centerSimilarity: 1 - index / 100,
          burstKey: 'burst-${index ~/ 4}',
          trackId: 'track-${index ~/ 4}',
        ),
    ];
    await _openDialog(
      tester,
      targets: targets,
      loadThumbnail: loadThumbnail,
      loadContext: loadContext,
    );

    final initialRequests = thumbnailRequests;
    expect(initialRequests, greaterThan(0));
    expect(initialRequests, lessThan(80));
    await tester.drag(
      find.byKey(const ValueKey('cr-grid-scroll')),
      const Offset(0, -2400),
    );
    await tester.pumpAndSettle();
    expect(thumbnailRequests, greaterThan(initialRequests));
    expect(thumbnailRequests, lessThanOrEqualTo(500));
    final beforeGrouping = thumbnailRequests;
    await tester.tap(find.text('按连拍'));
    await tester.pumpAndSettle();
    expect(thumbnailRequests - beforeGrouping, lessThan(60));
    await tester.tap(find.text('按轨迹'));
    await tester.pumpAndSettle();
    expect(thumbnailRequests - beforeGrouping, lessThan(80));
    expect(tester.takeException(), isNull);
    await tester.tap(find.byKey(const ValueKey('cr-cancel')));
    await tester.pumpAndSettle();
  });

  testWidgets('cluster species suggestions stay anchored above the field', (
    tester,
  ) async {
    _setScreen(tester, const Size(1172, 1106));
    Future<Uint8List> image(String _) async => base64Decode(_pngBase64);
    await _openDialog(
      tester,
      targets: [_target('a')],
      existingSpecies: const ['褐耳鹰', '苍鹰', '日本松雀鹰', '雀鹰', '赤腹鹰', '凤头鹰', '中亚兔'],
      loadThumbnail: image,
      loadContext: image,
    );
    final field = find.byKey(const ValueKey('cr-species-input'));
    Future<void> checkPosition(String query, String option) async {
      await tester.enterText(field, query);
      await tester.pumpAndSettle();
      final list = find
          .ancestor(of: find.text(option), matching: find.byType(ListView))
          .first;
      final popup = tester.getRect(list);
      final input = tester.getRect(field);
      expect(popup.bottom, closeTo(input.top, 1));
      expect(popup.left, closeTo(input.left, 1));
      expect(popup.top, greaterThanOrEqualTo(0));
    }

    await checkPosition('鹰', '苍鹰');
    tester.view.physicalSize = const Size(960, 720);
    await tester.pumpAndSettle();
    await checkPosition('zyt', '中亚兔');
    await tester.tap(find.byKey(const ValueKey('cr-species-clear')));
    await tester.pumpAndSettle();
    expect(find.text('中亚兔'), findsNothing);
    expect(tester.widget<TextField>(field).focusNode!.hasFocus, isTrue);
    await checkPosition('zhongya', '中亚兔');
    await tester.testTextInput.receiveAction(TextInputAction.done);
    await tester.pumpAndSettle();
    expect(tester.widget<TextField>(field).controller!.text, '中亚兔');
    expect(find.byType(ClusterBatchReviewDialog), findsOneWidget);
  });

  testWidgets(
    'species search, custom species, outlier exclusion and confirmation counts determine payload',
    (tester) async {
      _setScreen(tester, const Size(1280, 900));
      Future<Uint8List> image(String _) async => base64Decode(_pngBase64);
      ClusterBatchReviewSelection? result;
      await tester.pumpWidget(
        MaterialApp(
          home: Builder(
            builder: (context) => Scaffold(
              body: TextButton(
                onPressed: () async {
                  result = await showDialog<ClusterBatchReviewSelection>(
                    context: context,
                    barrierDismissible: false,
                    builder: (_) => ClusterBatchReviewDialog(
                      clusterId: 'run:1',
                      clusterNumber: 1,
                      existingSpecies: const ['赤狐', '豹猫'],
                      targets: [
                        _target('a', filename: 'a.png', centerSimilarity: 0.9),
                        _target('b', filename: 'b.png', centerSimilarity: 0.8),
                      ],
                      loadThumbnail: image,
                      loadContext: image,
                    ),
                  );
                },
                child: const Text('打开'),
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.text('打开'));
      await tester.pumpAndSettle();

      await tester.enterText(
        find.byKey(const ValueKey('cr-species-input')),
        'baom',
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const ValueKey('species-option-豹猫')), findsOneWidget);
      await tester.tap(find.byKey(const ValueKey('species-option-豹猫')));
      await tester.pumpAndSettle();
      expect(
        tester
            .widget<TextField>(find.byKey(const ValueKey('cr-species-input')))
            .controller!
            .text,
        '豹猫',
      );

      await tester.enterText(
        find.byKey(const ValueKey('cr-species-input')),
        '岩羊',
      );
      await tester.pump();
      await tester.tap(find.byKey(const ValueKey('cr-exclude-b')));
      await tester.pump();
      expect(find.text('批量赋标（1 框）'), findsOneWidget);
      await tester.tap(find.byKey(const ValueKey('cr-assign-species-button')));
      await tester.pumpAndSettle();
      expect(find.text('将把 1 个框标记为“岩羊”，涉及 1 个文件。'), findsOneWidget);
      expect(find.text('物种类型：待补全'), findsOneWidget);
      expect(find.textContaining('已筛除异类 1 框'), findsOneWidget);
      expect(find.textContaining('本次操作不会训练模型'), findsNothing);
      expect(find.textContaining('支持本地学习的 TGEF 会收录有效动物框。'), findsOneWidget);
      await tester.tap(find.byKey(const ValueKey('cr-confirm-submit')));
      await tester.pumpAndSettle();

      expect(result, isNotNull);
      expect(result!.markEmpty, isFalse);
      expect(result!.speciesName, '岩羊');
      expect(result!.observationIds, ['a']);
    },
  );

  testWidgets('empty action requires explicit confirmation and submits 空', (
    tester,
  ) async {
    _setScreen(tester, const Size(1280, 900));
    Future<Uint8List> image(String _) async => base64Decode(_pngBase64);
    ClusterBatchReviewSelection? result;
    await tester.pumpWidget(
      MaterialApp(
        home: Builder(
          builder: (context) => Scaffold(
            body: TextButton(
              onPressed: () async {
                result = await showDialog<ClusterBatchReviewSelection>(
                  context: context,
                  barrierDismissible: false,
                  builder: (_) => ClusterBatchReviewDialog(
                    clusterId: 'run:1',
                    clusterNumber: 1,
                    targets: [
                      _target('a', filename: 'a.png', centerSimilarity: 0.9),
                      _target('b', filename: 'b.png', centerSimilarity: 0.8),
                    ],
                    loadThumbnail: image,
                    loadContext: image,
                  ),
                );
              },
              child: const Text('打开'),
            ),
          ),
        ),
      ),
    );
    await tester.tap(find.text('打开'));
    await tester.pumpAndSettle();

    await tester.enterText(find.byKey(const ValueKey('cr-species-input')), '空');
    await tester.pump();
    expect(
      tester
          .widget<FilledButton>(
            find.byKey(const ValueKey('cr-assign-species-button')),
          )
          .onPressed,
      isNull,
    );
    await tester.tap(find.byKey(const ValueKey('cr-mark-empty-button')));
    await tester.pumpAndSettle();
    expect(find.text('将把 2 个框标记为空，涉及 2 个文件。'), findsOneWidget);
    expect(find.textContaining('支持本地学习的 TGEF'), findsNothing);
    await tester.tap(find.byKey(const ValueKey('cr-confirm-submit')));
    await tester.pumpAndSettle();
    expect(result, isNotNull);
    expect(result!.markEmpty, isTrue);
    expect(result!.speciesName, '空');
    expect(result!.observationIds, ['a', 'b']);
  });

  test(
    'API contracts use cluster-review, review-image without model path, and revert restored_count',
    () async {
      final requests = <http.Request>[];
      final updatedItem = _item('updated', [
        _box('dinov3:a', species: '岩羊', feedbackStatus: 'confirmed'),
      ]);
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          requests.add(request);
          if (request.url.path.endsWith('/review-image')) {
            return http.Response.bytes(base64Decode(_pngBase64), 200);
          }
          if (request.url.path.endsWith('/cluster-review')) {
            return http.Response(
              jsonEncode({
                'operation_id': 'cr:backend-operation',
                'paths': ['C:/synthetic/updated.png'],
                'count': 2,
                'items': [_itemJson(updatedItem)],
                'affected_species': <String>[],
              }),
              200,
              headers: {'content-type': 'application/json'},
            );
          }
          if (request.url.path.endsWith('/revert')) {
            return http.Response(
              jsonEncode({
                'operation_id': 'cr:backend-operation',
                'paths': ['C:/synthetic/updated.png'],
                'items': [_itemJson(updatedItem)],
                'restored_count': 2,
                'affected_species': <String>[],
              }),
              200,
              headers: {'content-type': 'application/json'},
            );
          }
          return http.Response('{}', 200);
        }),
      );
      addTearDown(api.close);

      final result = await api.reviewDinoCluster(
        inputPath: 'C:/synthetic',
        classificationModelPath: 'model.neri.json',
        clusterId: 'run:1',
        observationIds: const ['dinov3:a', 'dinov3:b'],
        previousBoxes: const {
          'dinov3:a': [0.2, 0.2, 0.8, 0.8],
          'dinov3:b': [0.1, 0.1, 0.5, 0.6],
        },
        speciesName: '岩羊',
        feedbackOperationId: 'cr:client-operation',
      );
      expect(result.operationId, 'cr:backend-operation');
      expect(result.count, 2);
      expect(result.paths, ['C:/synthetic/updated.png']);
      expect(result.items.single.detectionBoxes.single.species, '岩羊');
      final post = requests.firstWhere(
        (request) => request.url.path.endsWith('/cluster-review'),
      );
      final body = jsonDecode(post.body) as Map<String, dynamic>;
      expect(body['classification_model_path'], 'model.neri.json');
      expect(body['cluster_id'], 'run:1');
      expect(body['feedback_operation_id'], 'cr:client-operation');
      expect(body['species_name'], '岩羊');
      expect(body['observation_ids'], ['dinov3:a', 'dinov3:b']);
      expect(body['previous_boxes'], {
        'dinov3:a': [0.2, 0.2, 0.8, 0.8],
        'dinov3:b': [0.1, 0.1, 0.5, 0.6],
      });

      await api.reviewDinoCluster(
        inputPath: 'C:/synthetic',
        clusterId: 'run:1',
        observationIds: const ['dinov3:a'],
        previousBoxes: const {
          'dinov3:a': [0.2, 0.2, 0.8, 0.8],
        },
        speciesName: '岩羊',
        feedbackOperationId: 'cr:no-model',
      );
      final noModelBody =
          jsonDecode(requests.last.body) as Map<String, dynamic>;
      expect(noModelBody.containsKey('classification_model_path'), isFalse);

      await api.fetchDinoObservationReviewImage('dinov3:a/b?c', context: false);
      await api.fetchDinoObservationReviewImage('dinov3:a/b?c', context: true);
      final reviewImages = requests
          .where((request) => request.url.path.endsWith('/review-image'))
          .toList();
      expect(reviewImages, hasLength(2));
      expect(reviewImages[0].url.queryParameters['context'], 'false');
      expect(reviewImages[1].url.queryParameters['context'], 'true');
      expect(
        reviewImages[0].url.queryParameters.containsKey(
          'classification_model_path',
        ),
        isFalse,
      );
      expect(reviewImages[0].url.toString(), contains('dinov3%3Aa%2Fb%3Fc'));

      final revert = await api.revertDinoFeedback(
        classificationModelPath: 'model.neri.json',
        feedbackOperationId: 'cr:backend-operation',
      );
      expect(revert.restoredCount, 2);
      expect(revert.items, hasLength(1));
      expect(revert.paths, ['C:/synthetic/updated.png']);
    },
  );

  test(
    'scoped review forwards an optional trimmed model path and keeps model-less payloads valid',
    () async {
      final bodies = <Map<String, dynamic>>[];
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          final body = jsonDecode(request.body) as Map<String, dynamic>;
          bodies.add(body);
          return http.Response(
            jsonEncode({
              'operation_id': body['feedback_operation_id'],
              'paths': const <String>[],
              'count': (body['observation_ids'] as List).length,
              'items': const <Object>[],
              'affected_species': const <String>[],
            }),
            200,
            headers: const {'content-type': 'application/json'},
          );
        }),
      );
      addTearDown(api.close);

      Future<void> submit(String operationId, String? model) =>
          api.reviewScopedBoxes(
            inputPath: 'C:/synthetic',
            scope: 'complete',
            speciesName: '岩羊',
            boxes: {'dinov3:a': _box('dinov3:a')},
            feedbackOperationId: operationId,
            classificationModelPath: model,
          );

      await submit('cr:scope-model', '  model.neri.json  ');
      await submit('cr:scope-blank', '   ');
      await submit('cr:scope-none', null);

      expect(bodies, hasLength(3));
      expect(bodies[0]['classification_model_path'], 'model.neri.json');
      expect(bodies[1].containsKey('classification_model_path'), isFalse);
      expect(bodies[2].containsKey('classification_model_path'), isFalse);
    },
  );

  test(
    'similar APIs forward expected feature metadata and preserve legacy payloads',
    () async {
      final requests = <http.Request>[];
      final updatedItem = _item('updated', [
        _box('dinov3:a', species: '岩羊', feedbackStatus: 'confirmed'),
      ]);
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          requests.add(request);
          if (request.url.path.endsWith('/similar-search')) {
            final body = jsonDecode(request.body) as Map<String, dynamic>;
            final hasMetadata = body['expected_feature_dimension'] == 384;
            return http.Response(
              jsonEncode({
                'indexed_count': 0,
                'positive_count': 1,
                'negative_count': 0,
                'missing_feature_count': 0,
                'items': <Object>[],
                if (hasMetadata) 'feature_space': 'encoder-v1:pytorch:enc:enc',
                if (hasMetadata) 'feature_dimension': 384,
              }),
              200,
              headers: const {'content-type': 'application/json'},
            );
          }
          if (request.url.path.endsWith('/similar-review')) {
            return http.Response(
              jsonEncode({
                'operation_id': 'cr:similar-operation',
                'paths': ['C:/synthetic/updated.png'],
                'count': 1,
                'items': [_itemJson(updatedItem)],
                'affected_species': <String>[],
              }),
              200,
              headers: const {'content-type': 'application/json'},
            );
          }
          return http.Response('{}', 200);
        }),
      );
      addTearDown(api.close);

      final parsed = await api.searchSimilarRejections(
        inputPath: 'C:/synthetic',
        classificationModelPath: 'model.neri.json',
        positiveObservationIds: const ['dinov3:a'],
        expectedFeatureSpace: ' encoder-v1:pytorch:enc:enc ',
        expectedFeatureDimension: 384,
      );
      expect(parsed.featureSpace, 'encoder-v1:pytorch:enc:enc');
      expect(parsed.featureDimension, 384);
      var body = jsonDecode(requests.last.body) as Map<String, dynamic>;
      expect(body['expected_feature_space'], 'encoder-v1:pytorch:enc:enc');
      expect(body['expected_feature_dimension'], 384);

      await api.reviewSimilarRejections(
        inputPath: 'C:/synthetic',
        classificationModelPath: 'model.neri.json',
        observationIds: const ['dinov3:a'],
        previousBoxes: const {
          'dinov3:a': [0.2, 0.2, 0.8, 0.8],
        },
        speciesName: '空',
        feedbackOperationId: 'cr:client-operation',
        expectedFeatureSpace: ' encoder-v1:pytorch:enc:enc ',
        expectedFeatureDimension: 384,
      );
      body = jsonDecode(requests.last.body) as Map<String, dynamic>;
      expect(body['classification_model_path'], 'model.neri.json');
      expect(body['expected_feature_space'], 'encoder-v1:pytorch:enc:enc');
      expect(body['expected_feature_dimension'], 384);

      final legacy = await api.searchSimilarRejections(
        inputPath: 'C:/synthetic',
        positiveObservationIds: const ['dinov3:a'],
      );
      expect(legacy.featureSpace, isNull);
      expect(legacy.featureDimension, isNull);
      body = jsonDecode(requests.last.body) as Map<String, dynamic>;
      expect(body.containsKey('expected_feature_space'), isFalse);
      expect(body.containsKey('expected_feature_dimension'), isFalse);

      await api.reviewSimilarRejections(
        inputPath: 'C:/synthetic',
        observationIds: const ['dinov3:a'],
        previousBoxes: const {
          'dinov3:a': [0.2, 0.2, 0.8, 0.8],
        },
        speciesName: '空',
        feedbackOperationId: 'cr:legacy-operation',
      );
      body = jsonDecode(requests.last.body) as Map<String, dynamic>;
      expect(body.containsKey('classification_model_path'), isFalse);
      expect(body.containsKey('expected_feature_space'), isFalse);
      expect(body.containsKey('expected_feature_dimension'), isFalse);
    },
  );

  for (final model in <String?>['model.neri.json', null]) {
    testWidgets(
      'validation screen opens cluster review from audit button and box menu, collects widget.items, refreshes locally and undoes with cr: ($model)',
      (tester) async {
        _setScreen(tester, const Size(1500, 1050));
        final requests = <http.Request>[];
        final updatedBatches = <List<DetectionItem>>[];
        final refreshedPaths = <String>{};
        final fileA = File('${_tempDirectory.path}/a.png');
        final fileB = File('${_tempDirectory.path}/b.png');
        final fileC = File('${_tempDirectory.path}/c.png');
        fileA.writeAsBytesSync(base64Decode(_pngBase64));
        fileB.writeAsBytesSync(base64Decode(_pngBase64));
        fileC.writeAsBytesSync(base64Decode(_pngBase64));

        final aBox = _box('dinov3:a');
        final protectedBox = _box(
          'dinov3:protected',
          bbox: const [0.02, 0.02, 0.14, 0.14],
          species: '豹猫',
          feedbackStatus: 'confirmed',
        );
        final a = DetectionItem(
          filename: 'a.png',
          path: fileA.path,
          fileType: 'png',
          width: 10,
          height: 10,
          dateTaken: '2026-11-14T12:00:00Z',
          species: const ['Unknown'],
          validated: false,
          detectionBoxes: [aBox, protectedBox],
          detectionData: const {'物种名称': 'Unknown', 'sequence_completed': true},
        );
        final bBox = _box(
          null,
          rejectionCluster: const {},
          candidates: const [
            {
              'name': 'Unknown',
              'accepted': false,
              'source': 'dinov3_ridge_within',
              'observation_id': 'dinov3:from-candidate',
            },
          ],
        );
        final b = DetectionItem(
          filename: 'b.png',
          path: fileB.path,
          fileType: 'png',
          width: 10,
          height: 10,
          dateTaken: '2026-11-14T12:01:00Z',
          species: const ['Unknown'],
          validated: false,
          detectionBoxes: [bBox],
          detectionData: {
            '物种名称': 'Unknown',
            'sequence_completed': true,
            '检测框': [
              {
                'species': 'Unknown',
                'bbox': const [0.2, 0.2, 0.8, 0.8],
                'rejection_cluster': {
                  ..._cluster(1),
                  'review_unit': 'review-track-b',
                },
              },
            ],
          },
        );
        final c = DetectionItem(
          filename: 'c.png',
          path: fileC.path,
          fileType: 'png',
          width: 10,
          height: 10,
          dateTaken: '2026-11-14T12:02:00Z',
          species: const ['Unknown'],
          validated: true,
          detectionBoxes: [_box('dinov3:c')],
          detectionData: const {'物种名称': 'Unknown', 'sequence_completed': true},
        );
        final updatedA = DetectionItem(
          filename: 'a.png',
          path: fileA.path,
          fileType: 'png',
          width: 10,
          height: 10,
          species: const ['岩羊'],
          validated: false,
          detectionBoxes: [
            _box(
              'dinov3:a',
              species: '岩羊',
              feedbackStatus: 'confirmed',
              rejectionCluster: _cluster(1),
            ),
            protectedBox,
          ],
          detectionData: const {'物种名称': '岩羊', 'sequence_completed': true},
        );
        final updatedB = DetectionItem(
          filename: 'b.png',
          path: fileB.path,
          fileType: 'png',
          width: 10,
          height: 10,
          dateTaken: '2026-11-14T12:01:00Z',
          species: const ['岩羊'],
          validated: false,
          detectionBoxes: [
            _box(
              'dinov3:from-candidate',
              species: '岩羊',
              feedbackStatus: 'confirmed',
              rejectionCluster: _cluster(1),
            ),
          ],
          detectionData: const {'物种名称': '岩羊', 'sequence_completed': true},
        );

        final api = NeriApiClient(
          httpClient: MockClient((request) async {
            requests.add(request);
            if (request.url.path.endsWith('/review-image')) {
              return http.Response.bytes(base64Decode(_pngBase64), 200);
            }
            if (request.url.path.endsWith('/similar-search')) {
              return http.Response(
                jsonEncode({
                  'indexed_count': 1,
                  'positive_count': 1,
                  'items': [
                    {
                      'observation_id': 'dinov3:a',
                      'file_path': fileA.path,
                      'filename': a.filename,
                      'bbox': aBox.bbox,
                      'role': 'positive',
                      'similarity': 1.0,
                    },
                  ],
                }),
                200,
                headers: {'content-type': 'application/json'},
              );
            }
            if (request.url.path.endsWith('/cluster-review')) {
              return http.Response(
                jsonEncode({
                  'operation_id': 'cr:backend-op',
                  'paths': [fileA.path, fileB.path],
                  'count': 2,
                  'items': [_itemJson(updatedA), _itemJson(updatedB)],
                  'affected_species': <String>[],
                }),
                200,
                headers: {'content-type': 'application/json'},
              );
            }
            if (request.url.path.endsWith('/revert')) {
              return http.Response(
                jsonEncode({
                  'operation_id': 'cr:backend-op',
                  'paths': [fileA.path, fileB.path],
                  'items': [_itemJson(a), _itemJson(b)],
                  'restored_count': 2,
                  'affected_species': <String>[],
                }),
                200,
                headers: {'content-type': 'application/json'},
              );
            }
            return http.Response('{}', 200);
          }),
        );
        addTearDown(api.close);

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SpeciesValidationScreen(
                groupView: (
                  status: GroupValidationStatus.all,
                  order: SpeciesGroupOrder.standard,
                  targets: const ValidationTargets(),
                ),
                apiClient: api,
                classificationModelPath: model,
                videoMode: 'fast',
                inputPath: _tempDirectory.path,
                rootInputPath: _tempDirectory.path,
                rootItems: [a, b, c],
                exportFormatMode: 'ask',
                items: [a, b, c],
                loading: false,
                refreshVersion: 0,
                speciesTypes: const {'豹猫': '兽类', '岩鸽': '鸟类', '岩羊': '兽类'},
                useCombinedConfidence: false,
                minFrameRatio: 0,
                autoGroup: true,
                collapseGroups: false,
                autoGroupDetectBurst: false,
                autoGroupBurstSize: 4,
                autoGroupGapSeconds: 30,
                autoSortQuickMarks: false,
                undoSteps: 20,
                quickMarkSpecies: const [],
                quickMarkRecentHistory: const [],
                quickMarkUsageCounts: const {'岩羊': 20},
                quantityButtons: const ['1'],
                exportColumns: const [],
                favoritePhotoPaths: const [],
                favoritePhotoExportMode: favoritePhotoExportAsk,
                emptyPhotoDeleteMode: emptyPhotoDeleteAsk,
                onRefresh: () async {},
                onLoadMetadata: (_) async {},
                onOpenExternal: (_) {},
                onMarkItem:
                    (
                      item,
                      action, {
                      speciesName,
                      speciesCount,
                      speciesType,
                      remark,
                    }) async => item,
                onMarkItems:
                    (
                      items,
                      action, {
                      speciesName,
                      speciesCount,
                      speciesType,
                      remark,
                    }) async => items,
                onItemsUpdated: updatedBatches.add,
                onRefreshChangedPaths: (paths) async {
                  refreshedPaths.addAll(paths);
                },
                onQuickMarkUsed: (_) async {},
                onQuickMarkReverted: (_) async {},
                onRedetectItems: (_, {required confidence}) async {},
                onFavoritePhotoPathsChanged: (_) async {},
                onFavoritePhotoExportModeChanged: (_) async {},
                onExportFormatModeChanged: (_) async {},
                onEmptyPhotoDeleteModeChanged: (_) async {},
                onAutoGroupInferredBurstSizeChanged: (_) {},
              ),
            ),
          ),
        );
        for (var i = 0; i < 20; i++) {
          await tester.runAsync(
            () => Future<void>.delayed(const Duration(milliseconds: 10)),
          );
          await tester.pump(const Duration(milliseconds: 20));
        }

        final speciesList = find.byKey(
          const ValueKey('validation-species-list'),
        );
        final clusterRow = find
            .descendant(of: speciesList, matching: find.text('拒识（簇1）'))
            .first;
        await tester.tapAt(
          tester.getCenter(clusterRow),
          kind: PointerDeviceKind.mouse,
          buttons: kSecondaryMouseButton,
        );
        await tester.pumpAndSettle();
        expect(find.text('按簇批量标注（簇1）'), findsOneWidget);
        await tester.tap(find.text('按簇批量标注（簇1）'));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const ValueKey('cluster-batch-review-dialog')),
          findsOneWidget,
        );
        await tester.tap(find.byKey(const ValueKey('cr-cancel')));
        await tester.pumpAndSettle();

        final clusterTile = find.text('拒识（簇1）').first;
        await tester.tap(clusterTile);
        await tester.pump();
        for (var i = 0; i < 8; i++) {
          await tester.runAsync(
            () => Future<void>.delayed(const Duration(milliseconds: 10)),
          );
          await tester.pump(const Duration(milliseconds: 20));
        }
        expect(find.byTooltip('按簇批量标注'), findsOneWidget);
        await tester.tap(find.byTooltip('按簇批量标注'));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const ValueKey('cluster-batch-review-dialog')),
          findsOneWidget,
        );
        final firstDialog = tester.widget<ClusterBatchReviewDialog>(
          find.byType(ClusterBatchReviewDialog),
        );
        final targetA = firstDialog.targets.firstWhere(
          (target) => target.observationId == 'dinov3:a',
        );
        final targetB = firstDialog.targets.firstWhere(
          (target) => target.observationId == 'dinov3:from-candidate',
        );
        final targetC = firstDialog.targets.firstWhere(
          (target) => target.observationId == 'dinov3:c',
        );
        expect(targetA.burstKey, startsWith('group:'));
        expect(targetB.burstKey, startsWith('group:'));
        expect(targetA.burstKey, isNot(targetB.burstKey));
        expect(targetB.reviewUnit, 'review-track-b');
        expect(targetB.burstKey, isNot(contains('review-track-b')));
        expect(targetC.protectionReason, '文件已人工校验');
        expect(find.text('已选 2 框'), findsOneWidget);
        expect(find.text('已人工标注'), findsOneWidget);
        expect(find.text('文件已人工校验'), findsOneWidget);
        await tester.tap(find.byKey(const ValueKey('cr-cancel')));
        await tester.pumpAndSettle();

        await tester.tapAt(
          tester.getCenter(find.byType(DetectionMediaViewer)),
          kind: PointerDeviceKind.mouse,
          buttons: kSecondaryMouseButton,
        );
        await tester.pumpAndSettle();
        expect(find.text('按簇批量标注（簇1）'), findsOneWidget);
        await tester.tap(
          find.byKey(const ValueKey('similar-rejection-search-box-menu')),
        );
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(const ValueKey('similar-include-noise-chip')),
        );
        await tester.pumpAndSettle();
        final similarSearches = requests
            .where((request) => request.url.path.endsWith('/similar-search'))
            .toList();
        expect(similarSearches, hasLength(2));
        final legacyRerunBody =
            jsonDecode(similarSearches.last.body) as Map<String, dynamic>;
        expect(legacyRerunBody.containsKey('expected_feature_space'), isFalse);
        expect(
          legacyRerunBody.containsKey('expected_feature_dimension'),
          isFalse,
        );
        await tester.tap(
          find.byKey(const ValueKey('similar-mark-empty-button')),
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const ValueKey('similar-cancel-submit')));
        await tester.pumpAndSettle();
        await tester.tap(find.byTooltip('关闭相似拒识框检索'));
        await tester.pumpAndSettle();
        expect(
          requests.where(
            (request) => request.url.path.endsWith('/similar-review'),
          ),
          isEmpty,
        );
        await tester.tapAt(
          tester.getCenter(find.byType(DetectionMediaViewer)),
          kind: PointerDeviceKind.mouse,
          buttons: kSecondaryMouseButton,
        );
        await tester.pumpAndSettle();
        await tester.tap(find.text('按簇批量标注（簇1）'));
        await tester.pumpAndSettle();
        expect(find.text('已选 2 框'), findsOneWidget);

        await tester.enterText(
          find.byKey(const ValueKey('cr-species-input')),
          '岩',
        );
        await tester.pumpAndSettle();
        final frequent = find.byKey(const ValueKey('species-option-岩羊'));
        final other = find.byKey(const ValueKey('species-option-岩鸽'));
        expect(
          tester.getCenter(frequent).dy,
          greaterThan(tester.getCenter(other).dy),
        );
        expect(
          find.descendant(of: frequent, matching: find.text('兽类')),
          findsOneWidget,
        );
        await tester.tap(frequent);
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(const ValueKey('cr-assign-species-button')),
        );
        await tester.pumpAndSettle();
        expect(find.text('将把 2 个框标记为“岩羊”，涉及 2 个文件。'), findsOneWidget);
        expect(find.text('物种类型：兽类'), findsOneWidget);
        await tester.tap(find.byKey(const ValueKey('cr-confirm-submit')));
        await tester.pumpAndSettle();

        final reviewRequest = requests.firstWhere(
          (request) => request.url.path.endsWith('/cluster-review'),
        );
        final reviewBody =
            jsonDecode(reviewRequest.body) as Map<String, dynamic>;
        expect(reviewBody['input_path'], _tempDirectory.path);
        if (model == null) {
          expect(reviewBody.containsKey('classification_model_path'), isFalse);
        } else {
          expect(reviewBody['classification_model_path'], model);
        }
        expect(reviewBody['cluster_id'], 'run:1');
        expect(reviewBody['species_name'], '岩羊');
        expect(
          reviewBody['feedback_operation_id'] as String,
          startsWith('cr:'),
        );
        expect(reviewBody['observation_ids'], [
          'dinov3:a',
          'dinov3:from-candidate',
        ]);
        expect(reviewBody['previous_boxes'], {
          'dinov3:a': [0.2, 0.2, 0.8, 0.8],
          'dinov3:from-candidate': [0.2, 0.2, 0.8, 0.8],
        });
        expect(updatedBatches, isNotEmpty);
        expect(
          updatedBatches.last.map((item) => item.path),
          containsAll([fileA.path, fileB.path]),
        );
        expect(refreshedPaths, containsAll([fileA.path, fileB.path]));
        expect(
          requests.where((request) => request.url.path.endsWith('/example')),
          isEmpty,
        );
        expect(
          requests
              .where((request) => request.url.path.endsWith('/review-image'))
              .every(
                (request) =>
                    request.url.queryParameters.containsKey('context') &&
                    !request.url.queryParameters.containsKey(
                      'classification_model_path',
                    ),
              ),
          isTrue,
        );

        expect(find.byType(ClusterBatchReviewDialog), findsOneWidget);
        await tester.tap(find.byKey(const ValueKey('cr-cancel')));
        await tester.pumpAndSettle();
        await tester.tap(find.byTooltip('撤回上一步校验'));
        await tester.pumpAndSettle();
        final revertRequest = requests.firstWhere(
          (request) => request.url.path.endsWith('/revert'),
        );
        final revertBody =
            jsonDecode(revertRequest.body) as Map<String, dynamic>;
        expect(revertBody['feedback_operation_id'], 'cr:backend-op');
        if (model == null) {
          expect(revertBody.containsKey('classification_model_path'), isFalse);
        } else {
          expect(revertBody['classification_model_path'], model);
        }
        expect(updatedBatches.length, greaterThanOrEqualTo(2));
        expect(find.textContaining('已撤销按簇批量标注'), findsOneWidget);
      },
    );
  }

  testWidgets(
    'full-library similar search uses rootInputPath without crossing directories',
    (tester) async {
      _setScreen(tester, const Size(1500, 1050));
      final root = Directory('${_tempDirectory.path}/library')
        ..createSync(recursive: true);
      final currentDirectory = Directory('${root.path}/camA')
        ..createSync(recursive: true);
      final siblingDirectory = Directory('${root.path}/camB')
        ..createSync(recursive: true);
      final fileA = File('${currentDirectory.path}/shared.png')
        ..writeAsBytesSync(base64Decode(_pngBase64));
      final fileB = File('${siblingDirectory.path}/shared.png')
        ..writeAsBytesSync(base64Decode(_pngBase64));

      final current = DetectionItem(
        filename: 'shared.png',
        path: fileA.path,
        fileType: 'png',
        width: 10,
        height: 10,
        dateTaken: '2026-11-14T12:00:00Z',
        species: const ['Unknown'],
        validated: false,
        detectionBoxes: [_box('dinov3:seed', cluster: 1)],
        detectionData: const {'物种名称': 'Unknown', 'sequence_completed': true},
      );
      final sibling = DetectionItem(
        filename: 'shared.png',
        path: fileB.path,
        fileType: 'png',
        width: 10,
        height: 10,
        dateTaken: '2026-11-14T12:01:00Z',
        species: const ['Unknown'],
        validated: false,
        detectionBoxes: [_box('dinov3:sibling', cluster: 1)],
        detectionData: const {'物种名称': 'Unknown', 'sequence_completed': true},
      );
      final updatedSibling = DetectionItem(
        filename: 'shared.png',
        path: fileB.path,
        fileType: 'png',
        width: 10,
        height: 10,
        dateTaken: '2026-11-14T12:01:00Z',
        species: const ['空'],
        validated: false,
        detectionBoxes: [
          _box(
            'dinov3:sibling',
            cluster: 1,
            species: '空',
            feedbackStatus: 'confirmed',
          ),
        ],
        detectionData: const {'物种名称': '空', 'sequence_completed': true},
      );

      final requests = <http.Request>[];
      final updatedBatches = <List<DetectionItem>>[];
      final refreshedPaths = <String>[];
      var similarSearchCount = 0;
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          requests.add(request);
          if (request.url.path.endsWith('/review-image')) {
            return http.Response.bytes(base64Decode(_pngBase64), 200);
          }
          if (request.url.path.endsWith('/similar-search')) {
            final searchIndex = similarSearchCount++;
            return http.Response(
              jsonEncode({
                'indexed_count': 2,
                'positive_count': 1,
                'negative_count': 0,
                'missing_feature_count': 0,
                'query_ms': 1.2,
                'feature_space': searchIndex == 2
                    ? 'encoder-v2:pytorch:enc:enc'
                    : 'encoder-v1:pytorch:enc:enc',
                'feature_dimension': searchIndex == 3 ? 512 : 384,
                'items': [
                  {
                    'observation_id': 'dinov3:seed',
                    'file_path': fileA.path,
                    'filename': 'shared.png',
                    'camera': 'camA',
                    'bbox': const [0.2, 0.2, 0.8, 0.8],
                    'role': 'positive',
                    'similarity': 1.0,
                    'raw_similarity': 1.0,
                    'cluster_number': 1,
                    'is_noise': false,
                  },
                  {
                    'observation_id': 'dinov3:sibling',
                    'file_path': fileB.path,
                    'filename': 'shared.png',
                    'camera': 'camB',
                    'bbox': const [0.2, 0.2, 0.8, 0.8],
                    'role': 'candidate',
                    'similarity': 0.95,
                    'raw_similarity': 0.95,
                    'cluster_number': 1,
                    'is_noise': false,
                  },
                ],
              }),
              200,
              headers: const {'content-type': 'application/json'},
            );
          }
          if (request.url.path.endsWith('/similar-review')) {
            return http.Response(
              jsonEncode({
                'operation_id': 'cr:similar-root-op',
                'paths': [fileB.path],
                'count': 1,
                'items': [_itemJson(updatedSibling)],
                'affected_species': const <String>[],
              }),
              200,
              headers: const {'content-type': 'application/json'},
            );
          }
          if (request.url.path.endsWith('/revert')) {
            return http.Response(
              jsonEncode({
                'operation_id': 'cr:similar-root-op',
                'paths': [fileB.path],
                'count': 1,
                'restored_count': 1,
                'items': [_itemJson(sibling)],
                'affected_species': const <String>[],
              }),
              200,
              headers: const {'content-type': 'application/json'},
            );
          }
          return http.Response('{}', 200);
        }),
      );
      addTearDown(api.close);

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SpeciesValidationScreen(
              groupView: (
                status: GroupValidationStatus.all,
                order: SpeciesGroupOrder.standard,
                targets: const ValidationTargets(),
              ),
              apiClient: api,
              classificationModelPath: 'model.neri.json',
              videoMode: 'fast',
              inputPath: currentDirectory.path,
              rootInputPath: root.path,
              rootItems: [current, sibling],
              exportFormatMode: 'ask',
              items: [current],
              loading: false,
              refreshVersion: 0,
              speciesTypes: const {},
              useCombinedConfidence: false,
              minFrameRatio: 0,
              autoGroup: true,
              collapseGroups: false,
              autoGroupDetectBurst: false,
              autoGroupBurstSize: 4,
              autoGroupGapSeconds: 30,
              autoSortQuickMarks: false,
              undoSteps: 20,
              quickMarkSpecies: const [],
              quickMarkRecentHistory: const [],
              quickMarkUsageCounts: const {},
              quantityButtons: const ['1'],
              exportColumns: const [],
              favoritePhotoPaths: const [],
              favoritePhotoExportMode: favoritePhotoExportAsk,
              emptyPhotoDeleteMode: emptyPhotoDeleteAsk,
              onRefresh: () async {},
              onLoadMetadata: (_) async {},
              onOpenExternal: (_) {},
              onMarkItem:
                  (
                    item,
                    action, {
                    speciesName,
                    speciesCount,
                    speciesType,
                    remark,
                  }) async => item,
              onMarkItems:
                  (
                    items,
                    action, {
                    speciesName,
                    speciesCount,
                    speciesType,
                    remark,
                  }) async => items,
              onItemsUpdated: updatedBatches.add,
              onRefreshChangedPaths: (paths) async {
                refreshedPaths.addAll(paths);
              },
              onQuickMarkUsed: (_) async {},
              onQuickMarkReverted: (_) async {},
              onRedetectItems: (_, {required confidence}) async {},
              onFavoritePhotoPathsChanged: (_) async {},
              onFavoritePhotoExportModeChanged: (_) async {},
              onExportFormatModeChanged: (_) async {},
              onEmptyPhotoDeleteModeChanged: (_) async {},
              onAutoGroupInferredBurstSizeChanged: (_) {},
            ),
          ),
        ),
      );
      for (var i = 0; i < 20; i++) {
        await tester.runAsync(
          () => Future<void>.delayed(const Duration(milliseconds: 10)),
        );
        await tester.pump(const Duration(milliseconds: 20));
      }

      final clusterTile = find.text('拒识（簇1）').first;
      await tester.tap(clusterTile);
      await tester.pump();
      for (var i = 0; i < 8; i++) {
        await tester.runAsync(
          () => Future<void>.delayed(const Duration(milliseconds: 10)),
        );
        await tester.pump(const Duration(milliseconds: 20));
      }
      await tester.tapAt(
        tester.getCenter(find.byType(DetectionMediaViewer)),
        kind: PointerDeviceKind.mouse,
        buttons: kSecondaryMouseButton,
      );
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('similar-rejection-search-box-menu')),
        findsOneWidget,
      );
      await tester.tap(
        find.byKey(const ValueKey('similar-rejection-search-box-menu')),
      );
      await tester.pumpAndSettle();

      final searchRequest = requests.firstWhere(
        (request) => request.url.path.endsWith('/similar-search'),
      );
      final initialSearchBody =
          jsonDecode(searchRequest.body) as Map<String, dynamic>;
      expect(initialSearchBody['input_path'], root.path);
      expect(initialSearchBody['classification_model_path'], 'model.neri.json');
      expect(initialSearchBody.containsKey('expected_feature_space'), isFalse);
      expect(
        initialSearchBody.containsKey('expected_feature_dimension'),
        isFalse,
      );
      expect(find.textContaining('当前浏览子目录 camA'), findsOneWidget);

      ButtonStyleButton markEmptyButton() => tester.widget<ButtonStyleButton>(
        find.byKey(const ValueKey('similar-mark-empty-button')),
      );
      Future<void> rerunSearch() async {
        await tester.tap(
          find.byKey(const ValueKey('similar-include-noise-chip')),
        );
        await tester.pump(const Duration(milliseconds: 300));
        await tester.pumpAndSettle();
      }

      await rerunSearch();
      var similarSearches = requests
          .where((request) => request.url.path.endsWith('/similar-search'))
          .toList();
      expect(similarSearches, hasLength(2));
      var rerunBody =
          jsonDecode(similarSearches.last.body) as Map<String, dynamic>;
      expect(rerunBody['expected_feature_space'], 'encoder-v1:pytorch:enc:enc');
      expect(rerunBody['expected_feature_dimension'], 384);
      expect(markEmptyButton().onPressed, isNotNull);

      await rerunSearch();
      similarSearches = requests
          .where((request) => request.url.path.endsWith('/similar-search'))
          .toList();
      expect(similarSearches, hasLength(3));
      expect(find.textContaining('相似检索特征空间已变更'), findsOneWidget);
      expect(markEmptyButton().onPressed, isNull);
      expect(
        requests.where(
          (request) => request.url.path.endsWith('/similar-review'),
        ),
        isEmpty,
      );

      await rerunSearch();
      similarSearches = requests
          .where((request) => request.url.path.endsWith('/similar-search'))
          .toList();
      expect(similarSearches, hasLength(4));
      expect(find.textContaining('相似检索特征空间已变更'), findsOneWidget);
      expect(markEmptyButton().onPressed, isNull);

      await rerunSearch();
      similarSearches = requests
          .where((request) => request.url.path.endsWith('/similar-search'))
          .toList();
      expect(similarSearches, hasLength(5));
      expect(find.textContaining('相似检索特征空间已变更'), findsNothing);
      expect(markEmptyButton().onPressed, isNotNull);

      final seedCard = find.byKey(const ValueKey('similar-hit-dinov3:seed'));
      await tester.tap(
        find.descendant(of: seedCard, matching: find.byType(Checkbox)).first,
      );
      await tester.pump(const Duration(milliseconds: 300));
      await tester.pump();
      expect(
        requests.where(
          (request) => request.url.path.endsWith('/similar-search'),
        ),
        hasLength(5),
      );
      expect(markEmptyButton().onPressed, isNotNull);

      await tester.tap(find.byKey(const ValueKey('similar-clear-selection')));
      await tester.pump();
      expect(markEmptyButton().onPressed, isNull);
      expect(
        requests.where(
          (request) => request.url.path.endsWith('/similar-search'),
        ),
        hasLength(5),
      );

      final siblingCard = find.byKey(
        const ValueKey('similar-hit-dinov3:sibling'),
      );
      await tester.tap(
        find.descendant(of: siblingCard, matching: find.byType(Checkbox)).first,
      );
      await tester.pump(const Duration(milliseconds: 300));
      await tester.pumpAndSettle();

      similarSearches = requests
          .where((request) => request.url.path.endsWith('/similar-search'))
          .toList();
      expect(similarSearches, hasLength(6));
      final manualRerunBody =
          jsonDecode(similarSearches.last.body) as Map<String, dynamic>;
      expect(manualRerunBody['positive_observation_ids'], [
        'dinov3:seed',
        'dinov3:sibling',
      ]);
      expect(manualRerunBody['negative_observation_ids'], isEmpty);
      expect(markEmptyButton().onPressed, isNotNull);

      await tester.tap(find.byKey(const ValueKey('similar-mark-empty-button')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('similar-confirm-submit')));
      await tester.pumpAndSettle();

      final reviewRequest = requests.singleWhere(
        (request) => request.url.path.endsWith('/similar-review'),
      );
      final reviewBody = jsonDecode(reviewRequest.body) as Map<String, dynamic>;
      expect(reviewBody['input_path'], root.path);
      expect(reviewBody['classification_model_path'], 'model.neri.json');
      expect(reviewBody['observation_ids'], ['dinov3:sibling']);
      expect(
        reviewBody['expected_feature_space'],
        'encoder-v1:pytorch:enc:enc',
      );
      expect(reviewBody['expected_feature_dimension'], 384);
      expect(
        updatedBatches.singleWhere((batch) => batch.isNotEmpty).single.path,
        fileB.path,
      );
      expect(refreshedPaths, contains(fileB.path));
      expect(refreshedPaths, isNot(contains(fileA.path)));

      expect(
        find.byKey(const ValueKey('similar-rejection-search-dialog')),
        findsOneWidget,
      );
      await tester.tap(find.byKey(const ValueKey('similar-cancel')));
      await tester.pumpAndSettle();
      await tester.tap(find.byTooltip('撤回上一步校验'));
      await tester.pumpAndSettle();

      final revertRequest = requests.singleWhere(
        (request) => request.url.path.endsWith('/revert'),
      );
      final revertBody = jsonDecode(revertRequest.body) as Map<String, dynamic>;
      expect(revertBody['feedback_operation_id'], 'cr:similar-root-op');
      expect(revertBody['classification_model_path'], 'model.neri.json');
      expect(updatedBatches.last.single.path, fileB.path);
      expect(
        updatedBatches.expand((batch) => batch).map((item) => item.path),
        everyElement(fileB.path),
      );
      expect(find.text('shared.png'), findsOneWidget);
    },
  );

  testWidgets(
    'delayed similar search response is discarded after page switch',
    (tester) async {
      _setScreen(tester, const Size(1500, 1050));
      final root = Directory('${_tempDirectory.path}/library')
        ..createSync(recursive: true);
      final currentDirectory = Directory('${root.path}/camA')
        ..createSync(recursive: true);
      final siblingDirectory = Directory('${root.path}/camB')
        ..createSync(recursive: true);
      final fileA = File('${currentDirectory.path}/shared.png')
        ..writeAsBytesSync(base64Decode(_pngBase64));
      final fileB = File('${siblingDirectory.path}/shared.png')
        ..writeAsBytesSync(base64Decode(_pngBase64));

      final current = DetectionItem(
        filename: 'shared.png',
        path: fileA.path,
        fileType: 'png',
        width: 10,
        height: 10,
        dateTaken: '2026-11-14T12:00:00Z',
        species: const ['Unknown'],
        validated: false,
        detectionBoxes: [_box('dinov3:seed', cluster: 1)],
        detectionData: const {'物种名称': 'Unknown', 'sequence_completed': true},
      );
      final sibling = DetectionItem(
        filename: 'shared.png',
        path: fileB.path,
        fileType: 'png',
        width: 10,
        height: 10,
        dateTaken: '2026-11-14T12:01:00Z',
        species: const ['Unknown'],
        validated: false,
        detectionBoxes: [_box('dinov3:sibling', cluster: 1)],
        detectionData: const {'物种名称': 'Unknown', 'sequence_completed': true},
      );

      var completeSearch = Completer<void>();
      final selectedTab = ValueNotifier<int>(0);
      final requests = <http.Request>[];
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          requests.add(request);
          if (request.url.path.endsWith('/review-image')) {
            return http.Response.bytes(base64Decode(_pngBase64), 200);
          }
          if (request.url.path.contains('/similar-search/')) {
            return http.Response(
              jsonEncode({
                'phase': '建立特征索引',
                'total': 200,
                'completed': 64,
                'progress': 0.32,
                'unit': '个文件',
              }),
              200,
              headers: const {
                'content-type': 'application/json; charset=utf-8',
              },
            );
          }
          if (request.url.path.endsWith('/similar-search')) {
            await completeSearch.future;
            return http.Response(
              jsonEncode({
                'indexed_count': 2,
                'positive_count': 1,
                'negative_count': 0,
                'missing_feature_count': 0,
                'query_ms': 1.2,
                'items': [
                  {
                    'observation_id': 'dinov3:seed',
                    'file_path': fileA.path,
                    'filename': 'shared.png',
                    'camera': 'camA',
                    'bbox': const [0.2, 0.2, 0.8, 0.8],
                    'role': 'positive',
                    'similarity': 1.0,
                    'raw_similarity': 1.0,
                    'cluster_number': 1,
                    'is_noise': false,
                  },
                  {
                    'observation_id': 'dinov3:sibling',
                    'file_path': fileB.path,
                    'filename': 'shared.png',
                    'camera': 'camB',
                    'bbox': const [0.2, 0.2, 0.8, 0.8],
                    'role': 'candidate',
                    'similarity': 0.95,
                    'raw_similarity': 0.95,
                    'cluster_number': 1,
                    'is_noise': false,
                  },
                ],
              }),
              200,
              headers: const {'content-type': 'application/json'},
            );
          }
          return http.Response('{}', 200);
        }),
      );
      addTearDown(api.close);

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ValueListenableBuilder<int>(
              valueListenable: selectedTab,
              builder: (context, index, child) => IndexedStack(
                index: index,
                children: [
                  RetainedTab(
                    active: index == 0,
                    builder: (_) => SpeciesValidationScreen(
                      groupView: (
                        status: GroupValidationStatus.all,
                        order: SpeciesGroupOrder.standard,
                        targets: const ValidationTargets(),
                      ),
                      apiClient: api,
                      classificationModelPath: 'model.neri.json',
                      videoMode: 'fast',
                      inputPath: currentDirectory.path,
                      rootInputPath: root.path,
                      rootItems: [current, sibling],
                      exportFormatMode: 'ask',
                      items: [current],
                      loading: false,
                      refreshVersion: 0,
                      speciesTypes: const {},
                      useCombinedConfidence: false,
                      minFrameRatio: 0,
                      autoGroup: true,
                      collapseGroups: false,
                      autoGroupDetectBurst: false,
                      autoGroupBurstSize: 4,
                      autoGroupGapSeconds: 30,
                      autoSortQuickMarks: false,
                      undoSteps: 20,
                      quickMarkSpecies: const [],
                      quickMarkRecentHistory: const [],
                      quickMarkUsageCounts: const {},
                      quantityButtons: const ['1'],
                      exportColumns: const [],
                      favoritePhotoPaths: const [],
                      favoritePhotoExportMode: favoritePhotoExportAsk,
                      emptyPhotoDeleteMode: emptyPhotoDeleteAsk,
                      onRefresh: () async {},
                      onLoadMetadata: (_) async {},
                      onOpenExternal: (_) {},
                      onMarkItem:
                          (
                            item,
                            action, {
                            speciesName,
                            speciesCount,
                            speciesType,
                            remark,
                          }) async => item,
                      onMarkItems:
                          (
                            items,
                            action, {
                            speciesName,
                            speciesCount,
                            speciesType,
                            remark,
                          }) async => items,
                      onQuickMarkUsed: (_) async {},
                      onQuickMarkReverted: (_) async {},
                      onRedetectItems: (_, {required confidence}) async {},
                      onFavoritePhotoPathsChanged: (_) async {},
                      onFavoritePhotoExportModeChanged: (_) async {},
                      onExportFormatModeChanged: (_) async {},
                      onEmptyPhotoDeleteModeChanged: (_) async {},
                      onAutoGroupInferredBurstSizeChanged: (_) {},
                    ),
                  ),
                  const Center(child: Text('Dashboard for audit')),
                ],
              ),
            ),
          ),
        ),
      );
      for (var i = 0; i < 20; i++) {
        await tester.runAsync(
          () => Future<void>.delayed(const Duration(milliseconds: 10)),
        );
        await tester.pump(const Duration(milliseconds: 20));
      }

      final clusterTile = find.text('拒识（簇1）').first;
      await tester.tap(clusterTile);
      await tester.pump();
      for (var i = 0; i < 8; i++) {
        await tester.runAsync(
          () => Future<void>.delayed(const Duration(milliseconds: 10)),
        );
        await tester.pump(const Duration(milliseconds: 20));
      }
      await tester.tapAt(
        tester.getCenter(find.byType(DetectionMediaViewer)),
        kind: PointerDeviceKind.mouse,
        buttons: kSecondaryMouseButton,
      );
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('similar-rejection-search-box-menu')),
        findsOneWidget,
      );
      await tester.tap(
        find.byKey(const ValueKey('similar-rejection-search-box-menu')),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 100));
      expect(
        find.byKey(const ValueKey('similar-search-progress')),
        findsOneWidget,
      );
      await tester.pump(const Duration(milliseconds: 350));
      await tester.pump();
      expect(find.text('建立特征索引 · 64/200 个文件'), findsOneWidget);
      expect(find.text('32%'), findsOneWidget);
      final post = requests.singleWhere(
        (r) => r.url.path.endsWith('/similar-search'),
      );
      final searchId = jsonDecode(post.body)['search_id'] as String;
      expect(
        requests.any((r) => r.url.path.endsWith('/similar-search/$searchId')),
        isTrue,
      );
      await tester.tap(find.byKey(const ValueKey('similar-search-cancel')));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('similar-search-progress')),
        findsNothing,
      );
      expect(
        requests.any(
          (r) =>
              r.method == 'DELETE' &&
              r.url.path.endsWith('/similar-search/$searchId'),
        ),
        isTrue,
      );
      completeSearch.complete();
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('similar-rejection-search-dialog')),
        findsNothing,
      );

      completeSearch = Completer<void>();
      await tester.tapAt(
        tester.getCenter(find.byType(DetectionMediaViewer)),
        kind: PointerDeviceKind.mouse,
        buttons: kSecondaryMouseButton,
      );
      await tester.pumpAndSettle();
      await tester.tap(
        find.byKey(const ValueKey('similar-rejection-search-box-menu')),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 100));

      // Completing the response before the frame that applies the tab switch
      // used to open the dialog on the page the user had already left.
      selectedTab.value = 1;
      completeSearch.complete();
      await tester.pumpAndSettle();
      expect(find.text('Dashboard for audit'), findsOneWidget);
      expect(
        find.byKey(
          const ValueKey('similar-rejection-search-dialog'),
          skipOffstage: false,
        ),
        findsNothing,
      );

      // A response that arrives after switching away and back belongs to the
      // previous activation epoch and must also be discarded.
      completeSearch = Completer<void>();
      selectedTab.value = 0;
      await tester.pumpAndSettle();
      await tester.tapAt(
        tester.getCenter(find.byType(DetectionMediaViewer)),
        kind: PointerDeviceKind.mouse,
        buttons: kSecondaryMouseButton,
      );
      await tester.pumpAndSettle();
      await tester.tap(
        find.byKey(const ValueKey('similar-rejection-search-box-menu')),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 100));
      expect(
        find.byKey(const ValueKey('similar-search-progress')),
        findsOneWidget,
      );
      expect(
        requests.where((r) => r.url.path.endsWith('/similar-search')).length,
        3,
      );
      selectedTab.value = 1;
      await tester.pumpAndSettle();
      selectedTab.value = 0;
      await tester.pumpAndSettle();
      completeSearch.complete();
      await tester.pumpAndSettle();
      expect(
        find.byKey(
          const ValueKey('similar-rejection-search-dialog'),
          skipOffstage: false,
        ),
        findsNothing,
      );
      expect(
        find.byKey(const ValueKey('similar-hit-dinov3:seed')),
        findsNothing,
      );
    },
  );

  testWidgets(
    'batch empty confirms visible tracks and skips protected, excluded and hidden boxes',
    (tester) async {
      ClusterReviewTarget sample(
        String id, {
        String issue = '拒识',
        bool locked = false,
        List<ClusterReviewTarget> linked = const [],
      }) => _anomalyTarget(
        id,
        directory: 'C:/library/camA',
        issues: {issue},
        protectionReason: locked ? '已人工标注' : null,
        linkedTargets: linked,
      );
      ClusterBatchReviewSelection? result;
      await _openAnomalyDialog(
        tester,
        targets: [
          sample(
            'a',
            linked: [sample('other'), sample('protected', locked: true)],
          ),
          sample('b'),
          sample('excluded'),
          sample('hidden', issue: '低置信度'),
        ],
        anomalyReview: true,
        enableCameraLink: true,
        onResult: (selection) => result = selection,
      );
      Future<void> tap(String key) async {
        await tester.tap(find.byKey(ValueKey(key)));
        await tester.pumpAndSettle();
      }

      await tap('cr-clear-selection');
      final empty = find.byKey(const ValueKey('cr-mark-empty-button'));
      expect(tester.widget<FilledButton>(empty).onPressed, isNull);
      await tap('cr-select-all');
      await tap('cr-exclude-excluded');
      await tap('anomaly-filter-拒识');
      expect(find.text('批量标空（3 框）'), findsOneWidget);
      await tap('cr-mark-empty-button');
      expect(find.text('将已选 2 条轨迹的 3 个框标为空，涉及 3 个文件。'), findsOneWidget);
      await tester.tap(find.text('返回核对'));
      await tester.pumpAndSettle();
      expect(result, isNull);
      await tap('cr-mark-empty-button');
      await tap('cr-confirm-submit');
      expect(result!.markEmpty, isTrue);
      expect(result!.speciesName, '空');
      expect(result!.observationIds, unorderedEquals(['a', 'other', 'b']));
    },
  );

  testWidgets(
    'batch empty replaces keep original independently of the camera link menu',
    (tester) async {
      final linked = _anomalyTarget(
        'single-linked',
        directory: 'C:/library/camA',
      );
      final target = _anomalyTarget(
        'single',
        directory: 'C:/library/camA',
        linkedTargets: [linked],
      );
      await _openAnomalyDialog(
        tester,
        targets: [target],
        anomalyReview: true,
        enableCameraLink: true,
        onResult: (_) {},
      );
      expect(
        find.byKey(const ValueKey('cr-mark-empty-button')),
        findsOneWidget,
      );
      for (final id in const [
        'anomaly-link-empty',
        'anomaly-link-empty-hint',
        'anomaly-keep',
        'anomaly-keep-hint',
      ]) {
        expect(find.byKey(ValueKey(id)), findsNothing);
      }
      await tester.tap(
        find.byKey(const ValueKey('cr-target-single')),
        kind: PointerDeviceKind.mouse,
        buttons: kSecondaryMouseButton,
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const ValueKey('anomaly-link-single')), findsOneWidget);
      await tester.tap(find.byKey(const ValueKey('anomaly-link-single')));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('cr-link-camera-confirm-dialog')),
        findsOneWidget,
      );
      expect(find.textContaining('仅使用右击的这条轨迹'), findsOneWidget);
      expect(find.textContaining('2 个未保护框，涉及 2 个文件'), findsOneWidget);
      await tester.tap(find.byKey(const ValueKey('cr-link-camera-cancel')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('cr-cancel')));
      await tester.pumpAndSettle();

      await _openAnomalyDialog(
        tester,
        targets: [target],
        anomalyReview: true,
        enableCameraLink: false,
        onResult: (_) {},
      );
      expect(
        find.byKey(const ValueKey('cr-mark-empty-button')),
        findsOneWidget,
      );
      for (final id in const [
        'anomaly-link-empty',
        'anomaly-link-empty-hint',
        'anomaly-keep',
        'anomaly-keep-hint',
      ]) {
        expect(find.byKey(ValueKey(id)), findsNothing);
      }
      await tester.tap(
        find.byKey(const ValueKey('cr-target-single')),
        kind: PointerDeviceKind.mouse,
        buttons: kSecondaryMouseButton,
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const ValueKey('anomaly-link-single')), findsNothing);
      await tester.tap(find.byKey(const ValueKey('cr-cancel')));
      await tester.pumpAndSettle();

      await _openAnomalyDialog(
        tester,
        targets: [target],
        anomalyReview: false,
        enableCameraLink: true,
        onResult: (_) {},
      );
      expect(find.byKey(const ValueKey('anomaly-link-empty')), findsNothing);
      expect(
        find.byKey(const ValueKey('anomaly-link-empty-hint')),
        findsNothing,
      );
      await tester.tap(
        find.byKey(const ValueKey('cr-target-single')),
        kind: PointerDeviceKind.mouse,
        buttons: kSecondaryMouseButton,
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const ValueKey('anomaly-link-single')), findsNothing);
      await tester.tap(find.byKey(const ValueKey('cr-cancel')));
      await tester.pumpAndSettle();
    },
  );

  testWidgets(
    'batch review preserves visible rows, preview and choices across saves',
    (tester) async {
      final submissions = <ClusterBatchReviewSelection>[];
      var closed = false;
      String id(int index) => 't${index.toString().padLeft(3, '0')}';
      Finder key(String value) => find.byKey(ValueKey(value));
      Future<void> tap(String value) async {
        await tester.tap(key(value));
        await tester.pumpAndSettle();
      }

      await _openAnomalyDialog(
        tester,
        targets: [
          for (var i = 0; i < 100; i++)
            _anomalyTarget(id(i), directory: 'camera', issues: const {'拒识'}),
        ],
        anomalyReview: true,
        enableCameraLink: true,
        onResult: (_) => closed = true,
        onBatchSubmit: (batch) async {
          submissions.add(batch);
          return submissions.length == 1
              ? <String>{}
              : batch.observationIds.toSet();
        },
      );
      final grid = key('cr-grid-scroll');
      final scrollable = find
          .descendant(of: grid, matching: find.byType(Scrollable))
          .first;
      final position = tester.state<ScrollableState>(scrollable).position;
      final delegate =
          tester
                  .widget<SliverGrid>(
                    find.descendant(
                      of: grid,
                      matching: find.byType(SliverGrid),
                    ),
                  )
                  .gridDelegate
              as SliverGridDelegateWithFixedCrossAxisCount;
      final columns = delegate.crossAxisCount;
      final stride = delegate.mainAxisExtent! + delegate.mainAxisSpacing;
      await tap('cr-clear-selection');
      // Deliberately remove a partial row above the viewport as well.
      for (var i = 0; i < columns + 1; i++) {
        await tap('cr-checkbox-${id(i)}');
      }
      position.jumpTo(stride * 5 + 15);
      await tester.pumpAndSettle();
      final active = id(columns * 6);
      final next = id(columns * 6 + 1);
      await tap('cr-target-$active');
      await tap('cr-checkbox-$active');
      final top = tester.getTopLeft(key('cr-target-$next')).dy;
      final before = position.pixels;
      await tap('cr-mark-empty-button');
      await tap('cr-confirm-submit');
      expect(position.pixels, before);
      expect(tester.widget<Checkbox>(key('cr-checkbox-$active')).value, isTrue);
      expect(submissions.single.observationIds, hasLength(columns + 2));
      await tap('cr-mark-empty-button');
      await tap('cr-confirm-submit');
      expect(closed, isFalse);
      expect(
        tester.state<ScrollableState>(scrollable).position,
        same(position),
      );
      expect(position.pixels, closeTo(before - 2 * stride, .01));
      expect(tester.getTopLeft(key('cr-target-$next')).dy, closeTo(top, .01));
      expect(key('cr-target-$active'), findsNothing);
      expect(key('cr-context-$next'), findsOneWidget);
      await tap('cr-checkbox-$next');
      await tester.enterText(key('cr-species-input'), '家羊');
      await tester.pumpAndSettle();
      await tap('cr-assign-species-button');
      await tap('cr-confirm-submit');
      expect(submissions.last.observationIds, [next]);
      expect(submissions.last.speciesName, '家羊');
      expect(key('cr-target-$next'), findsNothing);
      expect(position.pixels, closeTo(before - 2 * stride, .01));
      expect(closed, isFalse);
      position.jumpTo(position.maxScrollExtent);
      await tester.pumpAndSettle();
      await tap('cr-checkbox-${id(99)}');
      await tap('cr-mark-empty-button');
      await tap('cr-confirm-submit');
      expect(key('cr-target-${id(99)}'), findsNothing);
      expect(position.pixels, closeTo(position.maxScrollExtent, .01));
      expect(position.pixels, greaterThan(0));
      expect(closed, isFalse);
      await tap('cr-cancel');
      expect(closed, isTrue);
    },
  );

  testWidgets(
    'batch review removes only tracks with every editable member saved',
    (tester) async {
      ClusterReviewTarget target(
        String id, {
        List<ClusterReviewTarget> linked = const [],
      }) => _anomalyTarget(
        id,
        directory: 'camera',
        linkedTargets: linked,
        issues: const {'拒识'},
      );
      await _openAnomalyDialog(
        tester,
        targets: [
          target('first', linked: [target('related')]),
          target('second'),
        ],
        anomalyReview: true,
        enableCameraLink: true,
        onResult: (_) => fail('Review unexpectedly closed'),
        onBatchSubmit: (batch) async {
          expect(
            batch.observationIds,
            unorderedEquals(['first', 'related', 'second']),
          );
          return {'first', 'second'};
        },
      );
      for (final key in [
        'cr-select-all',
        'cr-mark-empty-button',
        'cr-confirm-submit',
      ]) {
        await tester.tap(find.byKey(ValueKey(key)));
        await tester.pumpAndSettle();
      }
      expect(find.byKey(const ValueKey('cr-target-second')), findsNothing);
      expect(
        tester
            .widget<Checkbox>(find.byKey(const ValueKey('cr-checkbox-first')))
            .value,
        isTrue,
      );
    },
  );

  testWidgets('right-click anomaly camera link ignores other checked cameras', (
    tester,
  ) async {
    final a1 = _anomalyTarget('a1', directory: 'C:/library/camA');
    final a2 = _anomalyTarget('a2', directory: 'C:/library/camA');
    final repA = _anomalyTarget(
      'a',
      directory: 'C:/library/camA',
      linkedTargets: [a1, a2],
    );
    final b1 = _anomalyTarget('b1', directory: 'C:/library/camB');
    final repB = _anomalyTarget(
      'b',
      directory: 'C:/library/camB',
      linkedTargets: [b1],
    );
    final c1 = _anomalyTarget('c1', directory: 'C:/library/camA');
    final repC = _anomalyTarget(
      'c',
      directory: 'C:/library/camA',
      linkedTargets: [c1],
    );
    ClusterBatchReviewSelection? result;

    await _openAnomalyDialog(
      tester,
      targets: [repA, repB, repC],
      anomalyReview: true,
      enableCameraLink: true,
      onResult: (selection) => result = selection,
    );
    for (final id in const ['a', 'b', 'c']) {
      await tester.tap(find.byKey(ValueKey('cr-checkbox-$id')));
      await tester.pump();
    }
    expect(find.byKey(const ValueKey('anomaly-link-empty')), findsNothing);
    await tester.tap(
      find.byKey(const ValueKey('cr-target-a')),
      kind: PointerDeviceKind.mouse,
      buttons: kSecondaryMouseButton,
    );
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const ValueKey('anomaly-link-single')));
    await tester.pumpAndSettle();
    expect(
      find.byKey(const ValueKey('cr-link-camera-confirm-dialog')),
      findsOneWidget,
    );
    expect(result, isNull);
    expect(find.textContaining('仅使用右击的这条轨迹'), findsOneWidget);
    expect(find.textContaining('3 个未保护框，涉及 3 个文件'), findsOneWidget);
    expect(find.textContaining('现在不会直接修改标注'), findsOneWidget);

    await tester.tap(find.byKey(const ValueKey('cr-link-camera-confirm')));
    await tester.pumpAndSettle();
    expect(result, isNotNull);
    expect(result!.action, ClusterBatchReviewAction.linkCameraEmpty);
    expect(result!.linkCameraEmpty, isTrue);
    expect(result!.markEmpty, isFalse);
    expect(result!.speciesName, '空');
    expect(result!.observationIds, unorderedEquals(['a', 'a1', 'a2']));
    expect(
      find.byKey(const ValueKey('cluster-batch-review-dialog')),
      findsNothing,
    );
  });

  testWidgets(
    'right-click anomaly camera link rejects cross-camera tracks and protected boxes',
    (tester) async {
      final crossA = _anomalyTarget('cross-a', directory: 'C:/library/camA');
      final crossB = _anomalyTarget('cross-b', directory: 'C:/library/camB');
      final cross = _anomalyTarget(
        'cross',
        directory: 'C:/library/camA',
        linkedTargets: [crossA, crossB],
      );
      final protected = _anomalyTarget(
        'protected',
        directory: 'C:/library/camA',
        protectionReason: '已人工确认',
      );
      final editable = _anomalyTarget('editable', directory: 'C:/library/camA');
      final locked = _anomalyTarget(
        'locked',
        directory: 'C:/library/camA',
        protectionReason: '已人工确认',
      );
      final safe = _anomalyTarget(
        'safe',
        directory: 'C:/library/camA',
        linkedTargets: [editable, locked],
      );
      ClusterBatchReviewSelection? result;

      await _openAnomalyDialog(
        tester,
        targets: [cross, protected, safe],
        anomalyReview: true,
        enableCameraLink: true,
        onResult: (selection) => result = selection,
      );
      await tester.tap(
        find.byKey(const ValueKey('cr-target-cross')),
        kind: PointerDeviceKind.mouse,
        buttons: kSecondaryMouseButton,
      );
      await tester.pumpAndSettle();
      final crossItem = find.byKey(const ValueKey('anomaly-link-single'));
      expect(crossItem, findsOneWidget);
      expect(tester.widget<PopupMenuItem>(crossItem).enabled, isFalse);
      expect(find.byKey(const ValueKey('anomaly-empty-single')), findsNothing);
      expect(find.textContaining('跨机位'), findsOneWidget);
      expect(
        find.byKey(const ValueKey('cr-link-camera-confirm-dialog')),
        findsNothing,
      );
      await tester.tapAt(const Offset(1, 1));
      await tester.pumpAndSettle();
      expect(crossItem, findsNothing);

      await tester.tap(
        find.byKey(const ValueKey('cr-target-protected')),
        kind: PointerDeviceKind.mouse,
        buttons: kSecondaryMouseButton,
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const ValueKey('anomaly-link-single')), findsNothing);
      expect(result, isNull);

      await tester.tap(
        find.byKey(const ValueKey('cr-target-safe')),
        kind: PointerDeviceKind.mouse,
        buttons: kSecondaryMouseButton,
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('anomaly-link-single')));
      await tester.pumpAndSettle();
      expect(find.textContaining('仅使用右击的这条轨迹'), findsOneWidget);
      expect(find.textContaining('2 个未保护框，涉及 2 个文件'), findsOneWidget);
      await tester.tap(find.byKey(const ValueKey('cr-link-camera-confirm')));
      await tester.pumpAndSettle();
      expect(result, isNotNull);
      expect(result!.action, ClusterBatchReviewAction.linkCameraEmpty);
      expect(result!.observationIds, unorderedEquals(['safe', 'editable']));
      expect(result!.observationIds, isNot(contains('locked')));
      expect(result!.observationIds, isNot(contains('cross')));
    },
  );

  testWidgets(
    'anomaly right-click camera link stays overflow-free on compact and wide screens',
    (tester) async {
      final linked = _anomalyTarget('member', directory: 'C:/library/camA');
      final representative = _anomalyTarget(
        'representative',
        directory: 'C:/library/camA',
        linkedTargets: [linked],
      );
      for (final size in const <Size>[Size(450, 670), Size(1280, 860)]) {
        await _openAnomalyDialog(
          tester,
          targets: [representative],
          anomalyReview: true,
          enableCameraLink: true,
          size: size,
          onResult: (_) {},
        );
        expect(
          find.byKey(const ValueKey('cr-mark-empty-button')),
          findsOneWidget,
        );
        for (final id in const [
          'anomaly-link-empty',
          'anomaly-link-empty-hint',
          'anomaly-keep',
          'anomaly-keep-hint',
        ]) {
          expect(find.byKey(ValueKey(id)), findsNothing);
        }
        final tile = find.byKey(const ValueKey('cr-target-representative'));
        await tester.tapAt(
          tester.getTopLeft(tile) + const Offset(58, 40),
          kind: PointerDeviceKind.mouse,
          buttons: kSecondaryMouseButton,
        );
        await tester.pumpAndSettle();
        expect(
          find.byKey(const ValueKey('anomaly-link-single')),
          findsOneWidget,
        );
        expect(tester.takeException(), isNull);
        await tester.tapAt(const Offset(1, 1));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const ValueKey('cr-cancel')));
        await tester.pumpAndSettle();
      }
    },
  );

  testWidgets(
    'ordinary single actions scope to one editable track and preserve choices',
    (tester) async {
      _setScreen(tester, const Size(1280, 900));
      final emptyIds = <List<String>>[];
      final linkIds = <List<String>>[];
      Finder key(String id) => find.byKey(ValueKey(id));
      await _openDialog(
        tester,
        targets: [
          _rejectedTarget('a1', rank: 1),
          _rejectedTarget('a2'),
          _rejectedTarget('locked', locked: '已人工标注'),
          _rejectedTarget('excluded'),
          _rejectedTarget('b1', track: 't2', burst: 'b2', rank: 1),
          _rejectedTarget('b2', track: 't2', burst: 'b2'),
          _rejectedTarget('c1', track: 't3', burst: 'b3', rank: 1),
          _rejectedTarget('c2', track: 't3', burst: 'b3'),
          _rejectedTarget('keep', track: 't4', burst: 'b4'),
          _rejectedTarget('foreign', cluster: 2),
        ],
        enableCameraLink: true,
        onMarkTrackEmpty: (ids) async {
          emptyIds.add(ids);
          return {...ids};
        },
        onCameraLink: (ids) async {
          linkIds.add(ids);
          return {'c1'};
        },
      );
      await _tapText(tester, '全部目标');
      await _tapKey(tester, 'cr-exclude-excluded');
      expect(tester.widget<Checkbox>(key('cr-checkbox-keep')).value, isTrue);
      for (final view in const ['全部目标', '按连拍', '按轨迹']) {
        await _tapText(tester, view);
        await _rightClickKey(tester, 'cr-target-a1');
        expect(key('anomaly-empty-single'), findsOneWidget);
        expect(key('anomaly-link-single'), findsOneWidget);
        await _tapKey(tester, 'anomaly-empty-single');
        expect(find.textContaining('2 个框标为空'), findsOneWidget);
        await _tapText(tester, '返回核对');
        await _rightClickKey(tester, 'cr-context-a1');
        expect(key('anomaly-empty-single'), findsOneWidget);
        expect(key('anomaly-link-single'), findsOneWidget);
        await tester.tapAt(const Offset(1, 1));
        await tester.pumpAndSettle();
      }
      await _tapKey(tester, 'cr-clear-selection');
      await _tapKey(tester, 'cr-checkbox-c1');
      await _tapKey(tester, 'cr-checkbox-keep');
      await _rightClickKey(tester, 'cr-target-b1');
      await _tapKey(tester, 'anomaly-empty-single');
      await _tapKey(tester, 'cr-confirm-submit');
      expect(emptyIds.single, unorderedEquals(['b1', 'b2']));
      expect(key('cluster-batch-review-dialog'), findsOneWidget);
      expect(key('cr-target-b1'), findsNothing);
      expect(tester.widget<Checkbox>(key('cr-checkbox-c1')).value, isTrue);
      await _rightClickKey(tester, 'cr-target-c1');
      await _tapKey(tester, 'anomaly-link-single');
      await _tapKey(tester, 'cr-link-camera-confirm');
      expect(linkIds.single, unorderedEquals(['c1', 'c2']));
      expect(key('cluster-batch-review-dialog'), findsOneWidget);
      expect(key('cr-target-c1'), findsNothing);
      expect(key('cr-target-c2'), findsOneWidget);
      expect(tester.widget<Checkbox>(key('cr-checkbox-c2')).value, isTrue);
      expect(tester.widget<Checkbox>(key('cr-checkbox-keep')).value, isTrue);
      await _rightClickKey(tester, 'cr-target-a1');
      await _tapKey(tester, 'anomaly-empty-single');
      await _tapKey(tester, 'cr-confirm-submit');
      expect(key('cluster-batch-review-dialog'), findsOneWidget);
      expect(emptyIds.last, unorderedEquals(['a1', 'a2']));
      expect(tester.widget<Checkbox>(key('cr-checkbox-c2')).value, isTrue);
      expect(tester.widget<Checkbox>(key('cr-checkbox-keep')).value, isTrue);
    },
  );

  testWidgets(
    'ordinary suspected-empty filter ranks tracks and exits cleanly',
    (tester) async {
      _setScreen(tester, const Size(1280, 900));
      final requests = <List<List<String>>>[];
      Finder key(String id) => find.byKey(ValueKey(id));
      await _openDialog(
        tester,
        targets: [
          _rejectedTarget('a1', rank: 1),
          _rejectedTarget('a2'),
          _rejectedTarget('b1', track: 't2', burst: 'b2'),
          _rejectedTarget('locked', track: 't3', burst: 'b3', locked: '已人工标注'),
        ],
        enableCameraLink: true,
        onMarkTrackEmpty: (ids) async => {...ids},
        onCameraLink: (ids) async => {...ids},
        loadEmptyPriority: (tracks, _) async {
          requests.add(tracks);
          return {'b1': '位置重复', 'a1': '外观相似'};
        },
      );
      expect(requests.single, [
        ['a1', 'a2'],
        ['b1'],
      ]);
      expect(find.text('疑似空片 2'), findsOneWidget);
      await _tapText(tester, '全部目标');
      final filter = key('anomaly-filter-疑似空片');
      bool picked(String id) =>
          tester.widget<Checkbox>(key('cr-checkbox-$id')).value ?? false;
      bool filtering() => tester.widget<ChoiceChip>(filter).selected;
      await _tapKey(tester, 'anomaly-filter-疑似空片');
      expect(key('cr-target-a1'), findsOneWidget);
      expect(key('cr-target-a2'), findsNothing);
      expect(key('cr-target-b1'), findsOneWidget);
      expect(key('cr-target-locked'), findsNothing);
      expect(picked('a1'), isFalse);
      expect(picked('b1'), isFalse);
      await _tapKey(tester, 'cr-checkbox-b1');
      expect(picked('b1'), isTrue);
      expect(picked('a1'), isFalse);
      await _tapKey(tester, 'anomaly-filter-疑似空片');
      expect(filtering(), isFalse);
      expect(key('cr-target-a2'), findsOneWidget);
      expect(picked('a1'), isTrue);
      await _tapKey(tester, 'anomaly-filter-疑似空片');
      await _tapText(tester, '按轨迹');
      expect(filtering(), isFalse);
      await _tapKey(tester, 'anomaly-filter-疑似空片');
      await _tapText(tester, '全部目标');
      expect(filtering(), isFalse);
      expect(key('cr-target-a2'), findsOneWidget);
    },
  );
}
