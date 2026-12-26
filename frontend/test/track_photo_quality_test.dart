import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart' show LogicalKeyboardKey;
import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/models/false_positive.dart';
import 'package:neri_flutter/src/models/job.dart';
import 'package:neri_flutter/src/models/review_frame.dart';
import 'package:neri_flutter/src/utils/review_quality.dart';
import 'package:neri_flutter/src/widgets/cluster_batch_review_dialog.dart';
import 'package:neri_flutter/src/widgets/false_positive_dialogs.dart';

import 'support/review_frame_helper.dart';

final _png = base64Decode(
  'iVBORw0KGgoAAAANSUhEUgAAAAoAAAAKCAIAAAACUFjqAAAAFUlEQVR4nGP8//8/A27AhEduBEsDAKXjAxF9kqZqAAAAAElFTkSuQmCC',
);

ClusterReviewTarget _target(
  String id,
  double detail, {
  List<ClusterReviewTarget> linked = const [],
}) {
  final box = DetectionBox(
    species: 'Unknown',
    observationId: id,
    bbox: const [.1, .1, .8, .8],
    candidates: [
      {
        'raw_det_conf': .8,
        'review_sharpness': detail,
        'review_track_cosine': .92,
      },
    ],
  );
  return ClusterReviewTarget(
    observationId: id,
    clusterId: 'c',
    clusterNumber: 1,
    item: DetectionItem(
      filename: '$id.png',
      path: 'cam/$id.png',
      fileType: 'png',
      detectionBoxes: [box],
    ),
    box: box,
    trackId: 'event:track-1',
    linkedTargets: linked,
    issues: const {'拒识'},
  );
}

void main() {
  test(
    'all five dimensions contribute, invalid or missing cached data is neutral',
    () {
      const best = ReviewQuality(
        confidence: .9,
        area: .3,
        sharpness: 16,
        cosine: .9,
      );
      for (final other in [
        const ReviewQuality(
          confidence: .7,
          area: .3,
          sharpness: 16,
          cosine: .9,
        ),
        const ReviewQuality(confidence: .9, area: .3, sharpness: 8, cosine: .9),
        const ReviewQuality(
          confidence: .9,
          area: .1,
          sharpness: 16,
          cosine: .9,
        ),
        const ReviewQuality(
          confidence: .9,
          area: .3,
          sharpness: 16,
          cosine: .9,
          clipped: true,
        ),
        const ReviewQuality(
          confidence: .9,
          area: .3,
          sharpness: 16,
          cosine: .1,
        ),
        ReviewQuality.fromMetrics(
          [0, 0, double.nan, .4],
          200,
          100,
          sharpness: double.nan,
        ),
      ]) {
        expect(reviewRepresentative([other, best], (v) => v), same(best));
      }
      final legacy = ReviewQuality.fromMetrics([10, 20, 50, 60], 100, 100);
      expect(legacy.area, closeTo(.16, 1e-6));
      expect(legacy.clipped, isFalse);
      expect(legacy.sharpness, isNull);
    },
  );

  Finder key(String name) => find.byKey(ValueKey(name));
  void desktop(WidgetTester tester) {
    tester.view.physicalSize = const Size(1200, 900);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
  }

  Future<void> tap(WidgetTester tester, String name) async {
    await tester.tap(key(name));
    await tester.pumpAndSettle();
  }

  testWidgets(
    'Ctrl click expands the clicked target or current track photo without changing the review',
    (tester) async {
      desktop(tester);
      final loads = <String>[];
      final members = [_target('a', 2), _target('b', 20), _target('c', 4)];
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ClusterBatchReviewDialog(
              clusterId: '',
              clusterNumber: 0,
              anomalyReview: true,
              enableCameraLink: true,
              targets: [
                _target('b', 20, linked: members),
                _target('d', 10),
              ],
              loadContext: (_) async => _png,
              loadThumbnail: (_) async => _png,
              loadFrame: (id) async {
                loads.add(id);
                return ReviewFrame(
                  _png,
                  boxes: const [
                    Rect.fromLTRB(.64, .36, .68, .40),
                    Rect.fromLTRB(.10, .10, .90, .90),
                  ],
                );
              },
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      final tile = key('cr-target-b');
      final photo = find.descendant(of: tile, matching: find.byType(Image));
      expect(tester.getSize(photo).height, greaterThan(140));
      expect(
        find.descendant(of: tile, matching: find.text('代表图')),
        findsNothing,
      );
      expect(tester.widget<Text>(key('cr-linked-b')).data, '3张');
      await tester.tap(photo);
      await tester.pumpAndSettle();
      await tap(tester, 'cr-checkbox-d');
      await tap(tester, 'track-next');
      expect(key('cr-context-c'), findsOneWidget);
      expect(loads, isEmpty);
      for (final pair in [('cr-target-d', 'd'), ('cr-context-c', 'c')]) {
        await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
        await tester.tap(key(pair.$1));
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
        await pumpReviewFrame(tester);
        expect(loads.last, pair.$2);
        final view = tester.getRect(key('review-zoom-viewport'));
        final image = tester.getRect(key('review-frame-surface'));
        expect(image.height, greaterThan(view.height * 3));
        expect(
          (image.topLeft +
                  Offset(image.width * .66, image.height * .38) -
                  view.center)
              .distance,
          lessThan(1),
        );
        expect(tester.getSize(key('review-zoom-viewport')).width, 1160);
        expect(
          tester.widget<Dialog>(key('cr-expanded-preview-dialog')).shape,
          isNull,
        );
        await tap(tester, 'review-fit');
        expect(find.text('100%'), findsOneWidget);
        await tester.tap(find.byTooltip('关闭代表图'));
        await tester.pumpAndSettle();
        expect(key('cr-context-c'), findsOneWidget);
        expect(tester.widget<Checkbox>(key('cr-checkbox-d')).value, isFalse);
        expect(tester.widget<Checkbox>(key('cr-checkbox-b')).value, isTrue);
      }
      expect(loads, ['d', 'c']);
    },
  );

  for (final anomaly in [true, false]) {
    testWidgets(
      'track photo navigation keeps selection and reuses context (anomaly=$anomaly)',
      (tester) async {
        desktop(tester);
        final calls = <String>[];
        final fullSize = <String>[];
        final members = [_target('a', 2), _target('b', 20), _target('c', 4)];
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: ClusterBatchReviewDialog(
                clusterId: 'c',
                clusterNumber: 1,
                anomalyReview: anomaly,
                targets: anomaly
                    ? [_target('b', 20, linked: members)]
                    : members,
                loadThumbnail: (_) async => _png,
                loadFrame: (id) async {
                  fullSize.add(id);
                  return ReviewFrame(_png);
                },
                loadContext: (id) async {
                  calls.add(id);
                  return _png;
                },
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(calls, ['b']);
        expect(key('cr-target-b'), findsOneWidget);
        await tap(tester, 'track-next');
        expect(calls, ['b', 'c']);
        expect(key('cr-context-c'), findsOneWidget);
        expect(fullSize, isEmpty);
        await tester.tap(key('cr-expand-preview'));
        await pumpReviewFrame(tester);
        expect(fullSize, ['c']);
        await tester.tap(find.byTooltip('关闭代表图'));
        await tester.pumpAndSettle();
        await tap(tester, 'track-previous');
        expect(key('cr-context-b'), findsOneWidget);
        await tap(tester, 'track-next');
        await tap(tester, 'track-representative');
        expect(calls, ['b', 'c']);
        expect(tester.widget<Checkbox>(key('cr-checkbox-b')).value, isTrue);
        expect(find.text('批量赋标（3 框）'), findsOneWidget);
        expect(find.text('批量标空（3 框）'), findsOneWidget);
      },
    );
  }

  testWidgets(
    'linked empty review displays sharpest crop but submits the original proposal ID',
    (tester) async {
      desktop(tester);
      final calls = <String>[];
      final fullSize = <String>[];
      final candidate = FalsePositiveCandidate(
        path: 'cam/a.png',
        observationId: 'dinov3:a',
        seed: true,
        score: 1,
        bbox: const [.1, .1, .8, .8],
        previewBytes: _png,
        linkedCount: 3,
        linkedViews: [
          for (final id in ['a', 'b', 'c'])
            {
              'observation_id': 'dinov3:$id',
              'path': 'cam/$id.png',
              'bbox': [.1, .1, .8, .8],
              'review_sharpness': id == 'b' ? 20 : 3,
              'raw_det_conf': .8,
            },
        ],
      );
      List<FalsePositiveCandidate>? result;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Builder(
              builder: (context) => TextButton(
                onPressed: () async {
                  result = await showFalsePositiveReview(
                    context,
                    candidates: [candidate],
                    burst: true,
                    trackReview: true,
                    loadFrame: (id) async {
                      fullSize.add(id);
                      return ReviewFrame(_png);
                    },
                    loadThumbnail: (_) async => _png,
                    loadContext: (id) async {
                      calls.add(id);
                      return Uint8List.fromList(_png);
                    },
                  );
                },
                child: const Text('open'),
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.text('open'));
      await tester.pumpAndSettle();
      expect(calls, ['dinov3:b']);
      await tap(tester, 'track-next');
      expect(calls, ['dinov3:b', 'dinov3:c']);
      expect(fullSize, isEmpty);
      await tester.tap(key('fp-expand-preview'));
      await pumpReviewFrame(tester);
      expect(fullSize, ['dinov3:c']);
      await tester.tap(find.byTooltip('关闭代表图'));
      await tester.pumpAndSettle();
      await tap(tester, 'fp-batch-submit');
      await tap(tester, 'fp-confirm-batch');
      expect(result!.single.observationId, 'dinov3:a');
      expect(result!.single.linkedCount, 3);
    },
  );
}
