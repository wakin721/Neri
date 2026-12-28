import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/models/review_frame.dart';
import 'package:neri_flutter/src/models/job.dart';
import 'package:neri_flutter/src/widgets/partzoom_review_dialog.dart';

import 'support/review_frame_helper.dart';

final _cropBytes = base64Decode(
  'iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAAEklEQVR4nGNkaGCAAyYEEx8HABoEAIgBCl8RAAAAAElFTkSuQmCC',
);
final _contextBytes = base64Decode(
  'iVBORw0KGgoAAAANSUhEUgAAAAoAAAAKCAIAAAACUFjqAAAAFUlEQVR4nGP8//8/A27AhEduBEsDAKXjAxF9kqZqAAAAAElFTkSuQmCC',
);

Widget _host(Widget dialog, {ValueChanged<ClusterReviewSelection?>? onResult}) {
  return MaterialApp(
    home: Builder(
      builder: (context) => Scaffold(
        body: TextButton(
          onPressed: () async {
            final result = await showDialog<ClusterReviewSelection>(
              context: context,
              builder: (_) => dialog,
            );
            onResult?.call(result);
          },
          child: const Text('打开'),
        ),
      ),
    ),
  );
}

Future<void> _openReview(
  WidgetTester tester,
  Widget dialog, {
  ValueChanged<ClusterReviewSelection?>? onResult,
}) async {
  tester.view.physicalSize = const Size(1200, 900);
  tester.view.devicePixelRatio = 1;
  addTearDown(tester.view.resetPhysicalSize);
  addTearDown(tester.view.resetDevicePixelRatio);
  await tester.pumpWidget(_host(dialog, onResult: onResult));
  await tester.tap(find.text('打开'));
  await tester.pumpAndSettle();
}

Future<void> _tapVisible(WidgetTester tester, Finder finder) async {
  await tester.ensureVisible(finder);
  await tester.pumpAndSettle();
  await tester.tap(finder);
  await tester.pumpAndSettle();
}

void main() {
  testWidgets(
    'burst grouping handles overlapping frames within the same unit',
    (tester) async {
      ClusterReviewSelection? result;
      await _openReview(
        tester,
        PartZoomReviewDialog(
          frames: const [
            ClusterReviewFrame(
              'a',
              'two.mov',
              'same',
              1,
              path: 'cam/two.mov',
              box: DetectionBox(
                species: 'Unknown',
                frameIndex: 7,
                bbox: [1, 1, 80, 80],
              ),
            ),
            ClusterReviewFrame(
              'b',
              'two.mov',
              'same',
              1,
              path: 'cam/two.mov',
              box: DetectionBox(
                species: 'Unknown',
                frameIndex: 7,
                bbox: [3, 3, 40, 40],
              ),
            ),
            ClusterReviewFrame(
              'c',
              'two.mov',
              'same',
              1,
              path: 'cam/two.mov',
              box: DetectionBox(
                species: 'Unknown',
                frameIndex: 23,
                bbox: [3, 3, 40, 40],
              ),
            ),
          ],
          loadImage: (_) async => _cropBytes,
        ),
        onResult: (value) => result = value,
      );
      expect(find.text('重叠 ×2'), findsOneWidget);
      for (final key in ['overlap-small', 'overlap-apply', 'overlap-confirm']) {
        await _tapVisible(tester, find.byKey(ValueKey(key)));
      }
      expect(result!.frameOnly, isTrue);
      expect(result!.ids, ['a']);
      expect(result!.species, '空');
    },
  );

  testWidgets('the shared review layout keeps the active burst on resize', (
    tester,
  ) async {
    await _openReview(
      tester,
      PartZoomReviewDialog(
        frames: const [
          ClusterReviewFrame('a', '獐.jpg', 'u1', 1),
          ClusterReviewFrame('b', '獐2.jpg', 'u2', 2),
        ],
        loadImage: (_) async => _cropBytes,
        loadContext: (_) async => _contextBytes,
      ),
    );
    await _tapVisible(tester, find.byKey(const ValueKey('partzoom-tile-u2')));
    for (final size in const [
      Size(840, 710),
      Size(420, 720),
      Size(1180, 840),
    ]) {
      tester.view.physicalSize = size;
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull, reason: '$size');
      expect(find.byKey(const ValueKey('partzoom-context-b')), findsOneWidget);
      expect(
        find.byKey(const ValueKey('partzoom-thumbnail-size')),
        findsOneWidget,
      );
    }
  });

  testWidgets('confirmation, exclusions, and Ctrl expansion determine result', (
    tester,
  ) async {
    ClusterReviewSelection? selection;
    final fullRequests = <String>[];
    await _openReview(
      tester,
      PartZoomReviewDialog(
        frames: const [
          ClusterReviewFrame('a', '獐.jpg', 'u1', 1),
          ClusterReviewFrame('b', '异类.jpg', 'u2', 2),
        ],
        loadImage: (_) async => _cropBytes,
        loadFrame: (id) async {
          fullRequests.add(id);
          return ReviewFrame(
            _contextBytes,
            boxes: const [Rect.fromLTRB(.1, .2, .4, .7)],
          );
        },
      ),
      onResult: (value) => selection = value,
    );

    await tester.enterText(find.byType(TextField), '獐');
    await tester.pump();
    final submit = find.byKey(const ValueKey('partzoom-submit'));
    expect(tester.widget<FilledButton>(submit).onPressed, isNull);

    await tester.tap(find.byKey(const ValueKey('partzoom-keep-u2')));
    await tester.pumpAndSettle();
    expect(fullRequests, isEmpty);

    await tester.tap(find.byKey(const ValueKey('partzoom-expand-a')));
    await pumpReviewFrame(tester);
    expect(fullRequests, ['a']);
    await tester.tap(find.byTooltip('关闭代表图'));
    await tester.pumpAndSettle();

    final thumbnail = find.byKey(const ValueKey('partzoom-thumb-a'));
    await tester.tap(thumbnail);
    await tester.pumpAndSettle();
    expect(fullRequests, ['a']);
    await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
    try {
      await tester.tap(thumbnail);
      await pumpReviewFrame(tester);
    } finally {
      await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
    }
    expect(fullRequests, ['a', 'a']);
    expect(find.text('100%'), findsNothing);
    await tester.tap(find.byKey(const ValueKey('review-fit')));
    await tester.pumpAndSettle();
    expect(find.text('100%'), findsOneWidget);
    await tester.tap(find.byTooltip('关闭代表图'));
    await tester.pumpAndSettle();

    await tester.tap(find.text('确认代表连拍'));
    await tester.pumpAndSettle();
    await tester.tap(submit);
    await tester.pumpAndSettle();
    expect(selection!.ids, ['a']);
    expect(selection!.confirmed, ['a']);
    expect(selection!.species, '獐');
  });

  testWidgets('loadContext previews are cached, retried, and Ctrl-expandable', (
    tester,
  ) async {
    final contextRequests = <String>[];
    final thumbnailRequests = <String>[];
    var failFirstContext = true;
    await _openReview(
      tester,
      PartZoomReviewDialog(
        frames: const [
          ClusterReviewFrame('a', '獐.jpg', 'u1', 1),
          ClusterReviewFrame('b', '鹿.jpg', 'u2', 2),
        ],
        loadImage: (id) async {
          thumbnailRequests.add(id);
          return _cropBytes;
        },
        loadContext: (id) async {
          contextRequests.add(id);
          if (id == 'a' && failFirstContext) {
            failFirstContext = false;
            throw StateError('context failed');
          }
          return _contextBytes;
        },
      ),
    );

    expect(contextRequests, ['a']);
    expect(
      find.byKey(const ValueKey('partzoom-context-retry-a')),
      findsOneWidget,
    );
    await tester.tap(find.byKey(const ValueKey('partzoom-context-retry-a')));
    await tester.pumpAndSettle();
    expect(contextRequests, ['a', 'a']);
    expect(
      find.byKey(const ValueKey('partzoom-context-retry-a')),
      findsNothing,
    );

    await _tapVisible(tester, find.byKey(const ValueKey('partzoom-thumb-b')));
    expect(contextRequests, ['a', 'a', 'b']);
    await _tapVisible(tester, find.byKey(const ValueKey('partzoom-thumb-a')));
    expect(contextRequests, ['a', 'a', 'b']);
    expect(thumbnailRequests.where((id) => id == 'a').length, 1);
    expect(thumbnailRequests.where((id) => id == 'b').length, 1);

    await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
    try {
      await tester.tap(find.byKey(const ValueKey('partzoom-context-a')));
      await pumpReviewFrame(tester);
    } finally {
      await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
    }
    expect(contextRequests, ['a', 'a', 'b', 'a']);
    await tester.tap(find.byTooltip('关闭代表图'));
    await tester.pumpAndSettle();
  });

  testWidgets(
    'bulk controls only change group retention and first three require confirmation',
    (tester) async {
      ClusterReviewSelection? selection;
      await _openReview(
        tester,
        PartZoomReviewDialog(
          frames: const [
            ClusterReviewFrame('a1', '獐1.jpg', 'u1', 1),
            ClusterReviewFrame('a2', '獐2.jpg', 'u1', 1),
            ClusterReviewFrame('b1', '鹿.jpg', 'u2', 2),
            ClusterReviewFrame('c1', '麂.jpg', 'u3', 3),
            ClusterReviewFrame('d1', '其他.jpg', 'u4', 4),
          ],
          loadImage: (_) async => _cropBytes,
        ),
        onResult: (value) => selection = value,
      );

      expect(find.text('代表连拍'), findsNWidgets(3));
      await tester.tap(find.byKey(const ValueKey('partzoom-next-u1')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('partzoom-frame-toggle-a2')));
      await tester.pumpAndSettle();
      expect(find.text('保留此框'), findsOneWidget);

      await tester.tap(find.byKey(const ValueKey('partzoom-invert-selection')));
      await tester.pumpAndSettle();
      expect(find.textContaining('保留 0 段连拍'), findsOneWidget);

      await tester.tap(find.byKey(const ValueKey('partzoom-select-all')));
      await tester.pumpAndSettle();
      expect(find.textContaining('保留 4 段连拍'), findsOneWidget);
      expect(find.text('保留此框'), findsOneWidget);

      await _tapVisible(
        tester,
        find.byKey(const ValueKey('partzoom-thumb-d1')),
      );
      expect(find.byKey(const ValueKey('partzoom-confirm-u4')), findsNothing);

      await tester.enterText(find.byType(TextField), '獐');
      await tester.pump();
      await _tapVisible(tester, find.byKey(const ValueKey('partzoom-tile-u1')));
      await tester.tap(find.byKey(const ValueKey('partzoom-prev-u1')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('partzoom-confirm-u1')));
      await tester.pumpAndSettle();

      await _tapVisible(
        tester,
        find.byKey(const ValueKey('partzoom-thumb-b1')),
      );
      await tester.tap(find.byKey(const ValueKey('partzoom-confirm-u2')));
      await tester.pumpAndSettle();
      await _tapVisible(
        tester,
        find.byKey(const ValueKey('partzoom-thumb-c1')),
      );
      await tester.tap(find.byKey(const ValueKey('partzoom-confirm-u3')));
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const ValueKey('partzoom-submit')));
      await tester.pumpAndSettle();
      expect(selection!.ids, ['a1', 'b1', 'c1', 'd1']);
      expect(selection!.confirmed, ['a1', 'b1', 'c1']);
      expect(selection!.species, '獐');
    },
  );

  testWidgets('missing loadContext reuses loadImage with cache retry', (
    tester,
  ) async {
    var attempts = 0;
    await _openReview(
      tester,
      PartZoomReviewDialog(
        frames: const [ClusterReviewFrame('a', '獐.jpg', 'u1', 1)],
        loadImage: (_) async {
          attempts += 1;
          if (attempts == 1) throw StateError('image failed');
          return _cropBytes;
        },
      ),
    );

    expect(
      find.byKey(const ValueKey('partzoom-thumb-retry-a')),
      findsOneWidget,
    );
    await tester.tap(find.byKey(const ValueKey('partzoom-thumb-retry-a')));
    await tester.pumpAndSettle();
    expect(attempts, 2);
    expect(find.byKey(const ValueKey('partzoom-thumb-retry-a')), findsNothing);

    await tester.tap(find.byKey(const ValueKey('partzoom-expand-a')));
    await pumpReviewFrame(tester);
    expect(attempts, 3);
    expect(
      find.byKey(const ValueKey('cr-expanded-preview-dialog')),
      findsOneWidget,
    );
    await tester.tap(find.byTooltip('关闭代表图'));
    await tester.pumpAndSettle();
  });

  testWidgets(
    'batch submit waits for callback, keeps remaining items, and shows empty state',
    (tester) async {
      ClusterReviewSelection? result;
      var resultCalls = 0;
      final calls = <ClusterReviewSelection>[];
      final pending = <Completer<bool>>[];
      await _openReview(
        tester,
        PartZoomReviewDialog(
          frames: const [
            ClusterReviewFrame('a', 'a.jpg', 'u1', 1),
            ClusterReviewFrame('b', 'b.jpg', 'u2', 2),
            ClusterReviewFrame('c', 'c.jpg', 'u3', 3),
          ],
          loadImage: (_) async => _cropBytes,
          onBatchSubmit: (selection) {
            calls.add(selection);
            final completer = Completer<bool>();
            pending.add(completer);
            return completer.future;
          },
        ),
        onResult: (value) {
          resultCalls += 1;
          result = value;
        },
      );

      await _tapVisible(tester, find.byKey(const ValueKey('partzoom-keep-u3')));
      await tester.enterText(find.byType(TextField), '獐');
      await tester.pumpAndSettle();
      await _tapVisible(
        tester,
        find.byKey(const ValueKey('partzoom-confirm-u1')),
      );
      await _tapVisible(tester, find.byKey(const ValueKey('partzoom-thumb-b')));
      await _tapVisible(
        tester,
        find.byKey(const ValueKey('partzoom-confirm-u2')),
      );

      final submit = find.byKey(const ValueKey('partzoom-submit'));
      await tester.tap(submit);
      await tester.pump();
      expect(pending, hasLength(1));
      expect(calls.single.ids, ['a', 'b']);
      expect(calls.single.confirmed, ['a', 'b']);
      expect(calls.single.species, '獐');
      expect(find.byKey(const ValueKey('partzoom-tile-u1')), findsOneWidget);
      expect(find.byKey(const ValueKey('partzoom-tile-u2')), findsOneWidget);
      expect(resultCalls, 0);

      pending.single.complete(true);
      await tester.pumpAndSettle();
      expect(find.byKey(const ValueKey('partzoom-tile-u1')), findsNothing);
      expect(find.byKey(const ValueKey('partzoom-tile-u2')), findsNothing);
      expect(find.byKey(const ValueKey('partzoom-tile-u3')), findsOneWidget);
      expect(resultCalls, 0);

      await _tapVisible(tester, find.byKey(const ValueKey('partzoom-keep-u3')));
      await _tapVisible(
        tester,
        find.byKey(const ValueKey('partzoom-confirm-u3')),
      );
      await tester.tap(submit);
      await tester.pump();
      expect(pending, hasLength(2));
      expect(calls.last.ids, ['c']);
      pending.last.complete(true);
      await tester.pumpAndSettle();

      expect(find.text('没有可审核的目标框。'), findsOneWidget);
      expect(resultCalls, 0);
      await tester.tap(find.byTooltip('关闭按簇审核'));
      await tester.pumpAndSettle();
      expect(resultCalls, 1);
      expect(result, isNull);
    },
  );

  testWidgets(
    'overlap failure keeps state and success removes only the submitted frame',
    (tester) async {
      final calls = <ClusterReviewSelection>[];
      var attempts = 0;
      await _openReview(
        tester,
        PartZoomReviewDialog(
          frames: const [
            ClusterReviewFrame(
              'a',
              'one.mov',
              'same',
              1,
              path: 'cam/one.mov',
              box: DetectionBox(
                species: 'Unknown',
                frameIndex: 7,
                bbox: [1, 1, 80, 80],
              ),
            ),
            ClusterReviewFrame(
              'b',
              'one.mov',
              'same',
              1,
              path: 'cam/one.mov',
              box: DetectionBox(
                species: 'Unknown',
                frameIndex: 7,
                bbox: [3, 3, 40, 40],
              ),
            ),
            ClusterReviewFrame(
              'c',
              'one.mov',
              'same',
              1,
              path: 'cam/one.mov',
              box: DetectionBox(
                species: 'Unknown',
                frameIndex: 23,
                bbox: [3, 3, 40, 40],
              ),
            ),
            ClusterReviewFrame('d', 'other.jpg', 'u2', 2),
          ],
          loadImage: (_) async => _cropBytes,
          onBatchSubmit: (selection) async {
            calls.add(selection);
            attempts += 1;
            return attempts > 1;
          },
        ),
      );

      await tester.enterText(find.byType(TextField), '獐');
      await tester.pumpAndSettle();
      await _tapVisible(
        tester,
        find.byKey(const ValueKey('partzoom-confirm-same')),
      );
      await _tapVisible(tester, find.byKey(const ValueKey('partzoom-thumb-d')));
      await _tapVisible(
        tester,
        find.byKey(const ValueKey('partzoom-confirm-u2')),
      );
      expect(find.text('保留 2 段连拍，已核对 2/2 段代表连拍'), findsOneWidget);

      await _tapVisible(tester, find.byKey(const ValueKey('partzoom-thumb-a')));
      await _tapVisible(tester, find.byKey(const ValueKey('overlap-small')));
      await _tapVisible(tester, find.byKey(const ValueKey('overlap-apply')));
      await _tapVisible(tester, find.byKey(const ValueKey('overlap-confirm')));

      expect(attempts, 1);
      expect(calls.single.ids, ['a']);
      expect(calls.single.species, '空');
      expect(calls.single.frameOnly, isTrue);
      expect(find.text('保留 2 段连拍，已核对 2/2 段代表连拍'), findsOneWidget);
      expect(find.byKey(const ValueKey('partzoom-tile-same')), findsOneWidget);

      await _tapVisible(tester, find.byKey(const ValueKey('overlap-apply')));
      await _tapVisible(tester, find.byKey(const ValueKey('overlap-confirm')));

      expect(attempts, 2);
      expect(find.text('保留 2 段连拍，已核对 1/2 段代表连拍'), findsOneWidget);
      expect(find.byKey(const ValueKey('partzoom-tile-same')), findsOneWidget);
      expect(find.byKey(const ValueKey('partzoom-tile-u2')), findsOneWidget);
      expect(find.byKey(const ValueKey('partzoom-thumb-a')), findsNothing);
      expect(find.byKey(const ValueKey('partzoom-thumb-b')), findsOneWidget);
    },
  );
}
