import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart' show LogicalKeyboardKey;
import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/models/rejection_cluster.dart';
import 'package:neri_flutter/src/models/review_frame.dart';
import 'package:neri_flutter/src/widgets/review_preview_pane.dart';
import 'package:neri_flutter/src/widgets/similar_rejection_search_dialog.dart';

import 'support/review_frame_helper.dart';

final _transparentPng = base64Decode(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=',
);
const _rerankDebounce = Duration(milliseconds: 300);

typedef _SearchCallback =
    Future<SimilarRejectionSearchResult> Function(
      List<String> positiveIds,
      List<String> negativeIds,
      bool includeNoise,
    );

typedef _SearchCall = ({
  List<String> positives,
  List<String> negatives,
  bool includeNoise,
});

class _DialogHarness {
  SimilarRejectionReviewSelection? outcome;
}

SimilarRejectionHit _hit(
  String id,
  String filename, {
  required double similarity,
  int clusterNumber = 1,
  bool isNoise = false,
  String role = 'candidate',
  String camera = 'cam01',
  String? filePath,
  String? clusterId,
  int? frameIndex,
  String bestKnownSpecies = '',
}) => SimilarRejectionHit(
  observationId: id,
  filePath: filePath ?? '$camera/$filename',
  filename: filename,
  camera: camera,
  bbox: id == 'obs:2' ? const [120, 20, 180, 120] : const [10, 20, 100, 120],
  frameIndex: frameIndex,
  clusterId: clusterId ?? (isNoise ? 'run:noise' : 'run:$clusterNumber'),
  clusterNumber: isNoise ? 0 : clusterNumber,
  isNoise: isNoise,
  bestKnownSpecies: bestKnownSpecies,
  similarity: similarity,
  rawSimilarity: similarity,
  role: role,
);

SimilarRejectionSearchResult _result(
  Iterable<SimilarRejectionHit> items, {
  int? indexedCount,
  int missingFeatureCount = 0,
  int skippedDatabaseCount = 0,
  int skippedDirectoryCount = 0,
  double queryMs = 0.3,
  double buildMs = 0.0,
  String? featureSpace,
  int? featureDimension,
  int featureSpaceVersion = 0,
  int incompatibleFeatureCount = 0,
}) {
  final list = items.toList(growable: false);
  return SimilarRejectionSearchResult(
    items: list,
    indexedCount: indexedCount ?? list.length,
    missingFeatureCount: missingFeatureCount,
    positiveCount: list.where((hit) => hit.isPositive).length,
    negativeCount: 0,
    queryMs: queryMs,
    buildMs: buildMs,
    featureSpace: featureSpace,
    featureDimension: featureDimension,
    featureSpaceVersion: featureSpaceVersion,
    incompatibleFeatureCount: incompatibleFeatureCount,
    skippedDatabaseCount: skippedDatabaseCount,
    skippedDirectoryCount: skippedDirectoryCount,
  );
}

SimilarRejectionHit _asRole(SimilarRejectionHit hit, String role) =>
    SimilarRejectionHit(
      observationId: hit.observationId,
      filePath: hit.filePath,
      filename: hit.filename,
      camera: hit.camera,
      bbox: hit.bbox,
      frameIndex: hit.frameIndex,
      timestamp: hit.timestamp,
      clusterId: hit.clusterId,
      clusterNumber: hit.clusterNumber,
      isNoise: hit.isNoise,
      trackId: hit.trackId,
      bestKnownSpecies: hit.bestKnownSpecies,
      confidence: hit.confidence,
      similarity: hit.similarity,
      rawSimilarity: hit.rawSimilarity,
      role: role,
    );

SimilarRejectionSearchResult _rerankResponse(
  Iterable<SimilarRejectionHit> hits, {
  required List<String> positiveIds,
  required List<String> negativeIds,
  int? indexedCount,
}) => _result([
  for (final hit in hits)
    if (!negativeIds.contains(hit.observationId))
      _asRole(
        hit,
        positiveIds.contains(hit.observationId) ? 'positive' : 'candidate',
      ),
], indexedCount: indexedCount);

List<SimilarRejectionHit> _summaryHits() => [
  _hit('obs:1', 'shared.jpg', similarity: 1.0, role: 'positive'),
  _hit('obs:2', 'shared.jpg', similarity: 0.88, clusterNumber: 2),
  _hit(
    'obs:3',
    'noise-a.jpg',
    similarity: 0.42,
    isNoise: true,
    camera: 'cam02',
  ),
  _hit(
    'obs:4',
    'other.jpg',
    similarity: 0.67,
    clusterNumber: 3,
    camera: 'cam02',
  ),
  _hit(
    'obs:5',
    'noise-b.jpg',
    similarity: 0.55,
    isNoise: true,
    camera: 'cam02',
  ),
];

Future<_DialogHarness> _openDialog(
  WidgetTester tester, {
  required SimilarRejectionSearchResult initial,
  required _SearchCallback onSearch,
  Future<bool> Function(SimilarRejectionReviewSelection)? onBatchSubmit,
  ReviewFrameLoader? loadFrame,
  String initialPositiveId = 'obs:1',
  List<String> existingSpecies = const <String>[],
  String rootInputPath = '',
  String currentInputPath = '',
  Size size = const Size(1400, 920),
}) async {
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.resetPhysicalSize);
  addTearDown(tester.view.resetDevicePixelRatio);

  final harness = _DialogHarness();
  await tester.pumpWidget(
    MaterialApp(
      home: Builder(
        builder: (context) => Scaffold(
          body: Center(
            child: ElevatedButton(
              onPressed: () async {
                harness.outcome =
                    await showDialog<SimilarRejectionReviewSelection>(
                      context: context,
                      builder: (_) => SimilarRejectionSearchDialog(
                        initialResult: initial,
                        initialPositiveId: initialPositiveId,
                        existingSpecies: existingSpecies,
                        rootInputPath: rootInputPath,
                        currentInputPath: currentInputPath,
                        onSearch: onSearch,
                        onBatchSubmit: onBatchSubmit,
                        loadFrame: loadFrame,
                        loadThumbnail: (_) async =>
                            Uint8List.fromList(_transparentPng),
                        loadContext: (_) async =>
                            Uint8List.fromList(_transparentPng),
                      ),
                    );
              },
              child: const Text('open'),
            ),
          ),
        ),
      ),
    ),
  );

  await tester.tap(find.text('open'));
  await tester.pumpAndSettle();
  expect(
    find.byKey(const ValueKey('similar-rejection-search-dialog')),
    findsOneWidget,
  );
  return harness;
}

Finder get _checkedBox =>
    find.byWidgetPredicate((w) => w is Checkbox && w.value == true);

bool _buttonEnabled(WidgetTester tester, String key) =>
    tester.widget<ButtonStyleButton>(find.byKey(ValueKey(key))).onPressed !=
    null;

Future<void> _scrollToCard(
  WidgetTester tester,
  String id, {
  double delta = 180,
}) async {
  final card = find.byKey(ValueKey('similar-hit-$id'));
  if (card.evaluate().isEmpty) {
    final gridScroll = find.descendant(
      of: find.byType(GridView),
      matching: find.byType(Scrollable),
    );
    expect(gridScroll, findsOneWidget);
    await tester.scrollUntilVisible(
      card,
      delta,
      scrollable: gridScroll,
      maxScrolls: 120,
    );
  }
  if (card.evaluate().isNotEmpty) {
    await tester.ensureVisible(card);
    await tester.pump();
  }
}

Future<void> _toggleSelection(
  WidgetTester tester,
  String id, {
  double delta = 180,
}) async {
  await _scrollToCard(tester, id, delta: delta);
  final card = find.byKey(ValueKey('similar-hit-$id'));
  expect(card, findsOneWidget);
  final toggle = find.descendant(of: card, matching: find.byType(Checkbox));
  expect(toggle, findsOneWidget);
  await tester.tap(toggle);
  await tester.pump();
}

Future<void> _waitForRerank(WidgetTester tester) async {
  await tester.pump(_rerankDebounce);
  await tester.pumpAndSettle();
}

Future<void> _enterSpecies(WidgetTester tester, String value) async {
  await tester.enterText(
    find.byKey(const ValueKey('similar-species-input')),
    value,
  );
  await tester.pumpAndSettle();
}

Future<void> _pressEnter(WidgetTester tester) async {
  final field = find.byKey(const ValueKey('similar-species-input'));
  await tester.tap(field);
  await tester.pump();
  await tester.testTextInput.receiveAction(TextInputAction.done);
  await tester.pumpAndSettle();
}

void _expectConfirmationSummary(
  WidgetTester tester, {
  required String species,
  required int boxCount,
  required int fileCount,
  required int cameraCount,
  required int noiseCount,
  required double minSimilarity,
  bool markEmpty = false,
}) {
  expect(find.byKey(const ValueKey('similar-confirm-dialog')), findsOneWidget);
  expect(find.text('物种：$species'), findsOneWidget);
  expect(find.text('框数：$boxCount'), findsOneWidget);
  expect(find.text('文件数：$fileCount'), findsOneWidget);
  expect(find.text('机位数：$cameraCount'), findsOneWidget);
  expect(find.text('噪声数：$noiseCount'), findsOneWidget);
  expect(
    find.text('最低相似度：${minSimilarity.toStringAsFixed(3)}'),
    findsOneWidget,
  );
  expect(find.textContaining('本次操作不会训练模型'), findsNothing);
  if (markEmpty) {
    expect(find.textContaining('支持本地学习的 TGEF'), findsNothing);
  } else {
    expect(find.textContaining('支持本地学习的 TGEF 会收录有效动物框。'), findsOneWidget);
  }
}

void main() {
  testWidgets(
    'similar results share frame grouping and leave unrelated hits untouched',
    (tester) async {
      final hits = _result([
        _hit('obs:1', 'two.jpg', similarity: 1, role: 'positive'),
        _hit('obs:8', 'two.jpg', similarity: .9),
        _hit('obs:9', 'separate.jpg', similarity: .75),
      ]);
      final harness = await _openDialog(
        tester,
        initial: hits,
        onSearch: (_, _, _) async => hits,
      );
      expect(find.text('重叠 ×2'), findsOneWidget);
      for (final key in ['overlap-empty', 'overlap-apply', 'overlap-confirm']) {
        await tester.tap(find.byKey(ValueKey(key)));
        await tester.pumpAndSettle();
      }
      expect(harness.outcome!.markEmpty, isTrue);
      expect(
        harness.outcome!.hits.map((h) => h.observationId),
        unorderedEquals(['obs:1', 'obs:8']),
      );
    },
  );

  testWidgets(
    'hosted submissions await callback, retain failed selection, then leave an empty state',
    (tester) async {
      final pending = Completer<bool>();
      final submissions = <SimilarRejectionReviewSelection>[];
      final hits = [
        _hit('obs:1', 'seed.jpg', similarity: 1.0, role: 'positive'),
        _hit('obs:2', 'candidate.jpg', similarity: 0.86),
      ];
      final harness = await _openDialog(
        tester,
        initial: _result(hits),
        onSearch: (_, _, _) async => _result(hits),
        onBatchSubmit: (selection) {
          submissions.add(selection);
          return submissions.length == 1 ? pending.future : Future.value(true);
        },
      );
      await _enterSpecies(tester, '新物种甲');

      await tester.tap(find.byKey(const ValueKey('similar-mark-empty-button')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('similar-confirm-submit')));
      await tester.pumpAndSettle();

      expect(submissions, hasLength(1));
      expect(submissions.single.markEmpty, isTrue);
      expect(
        submissions.single.hits.map((hit) => hit.observationId),
        unorderedEquals(['obs:1', 'obs:2']),
      );
      expect(
        find.byKey(const ValueKey('similar-rejection-search-dialog')),
        findsOneWidget,
      );
      expect(harness.outcome, isNull);
      expect(find.text('已选 2 框'), findsOneWidget);

      pending.complete(false);
      await tester.pumpAndSettle();
      for (final id in ['obs:1', 'obs:2']) {
        expect(find.byKey(ValueKey('similar-hit-$id')), findsOneWidget);
        expect(
          find.descendant(
            of: find.byKey(ValueKey('similar-hit-$id')),
            matching: _checkedBox,
          ),
          findsOneWidget,
        );
      }
      expect(find.text('已选 2 框'), findsOneWidget);

      await tester.tap(
        find.byKey(const ValueKey('similar-assign-species-button')),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('similar-confirm-submit')));
      await tester.pumpAndSettle();

      expect(submissions, hasLength(2));
      expect(submissions.last.markEmpty, isFalse);
      expect(submissions.last.speciesName, '新物种甲');
      expect(find.text('未找到符合条件的拒识框'), findsOneWidget);
      expect(find.byKey(const ValueKey('similar-hit-obs:1')), findsNothing);
      expect(find.byKey(const ValueKey('similar-hit-obs:2')), findsNothing);
      expect(harness.outcome, isNull);

      await tester.tap(find.byTooltip('关闭相似拒识框检索'));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('similar-rejection-search-dialog')),
        findsNothing,
      );
    },
  );

  testWidgets(
    'overlap submission removes only its group and keeps pending selection and filters',
    (tester) async {
      final pending = Completer<bool>();
      final calls = <_SearchCall>[];
      final submissions = <SimilarRejectionReviewSelection>[];
      final hits = [
        _hit('obs:1', 'seed.jpg', similarity: 1.0, role: 'positive'),
        _hit('obs:3', 'group.jpg', similarity: 0.84),
        _hit('obs:8', 'group.jpg', similarity: 0.78),
        _hit('obs:4', 'pending.jpg', similarity: 0.88),
      ];
      final harness = await _openDialog(
        tester,
        initial: _result(hits),
        onSearch: (positiveIds, negativeIds, includeNoise) async {
          calls.add((
            positives: List<String>.of(positiveIds),
            negatives: List<String>.of(negativeIds),
            includeNoise: includeNoise,
          ));
          return _result(hits);
        },
        onBatchSubmit: (selection) {
          submissions.add(selection);
          return pending.future;
        },
      );
      const noiseChip = ValueKey('similar-include-noise-chip');

      await tester.tap(find.byKey(noiseChip));
      await _waitForRerank(tester);
      expect(calls, hasLength(1));
      expect(calls.single.includeNoise, isFalse);
      await tester.tap(find.byKey(const ValueKey('similar-hit-obs:3')));
      await tester.pumpAndSettle();
      expect(find.text('重叠 ×2'), findsOneWidget);
      for (final key in ['overlap-empty', 'overlap-apply', 'overlap-confirm']) {
        await tester.tap(find.byKey(ValueKey(key)));
        await tester.pumpAndSettle();
      }

      expect(submissions, hasLength(1));
      expect(submissions.single.markEmpty, isTrue);
      expect(
        submissions.single.hits.map((hit) => hit.observationId),
        unorderedEquals(['obs:3', 'obs:8']),
      );
      expect(harness.outcome, isNull);
      expect(find.byKey(const ValueKey('similar-hit-obs:3')), findsOneWidget);
      // Both hits are represented by one group tile until the save completes.
      expect(find.text('重叠 ×2'), findsOneWidget);

      pending.complete(true);
      await tester.pumpAndSettle();

      expect(harness.outcome, isNull);
      expect(find.byKey(const ValueKey('similar-hit-obs:3')), findsNothing);
      expect(find.byKey(const ValueKey('similar-hit-obs:8')), findsNothing);
      expect(find.text('重叠 ×2'), findsNothing);
      expect(find.byKey(const ValueKey('similar-hit-obs:1')), findsOneWidget);
      expect(find.byKey(const ValueKey('similar-hit-obs:4')), findsOneWidget);
      expect(find.text('已选 2 框'), findsOneWidget);
      for (final id in ['obs:1', 'obs:4']) {
        expect(
          find.descendant(
            of: find.byKey(ValueKey('similar-hit-$id')),
            matching: _checkedBox,
          ),
          findsOneWidget,
        );
      }
      expect(
        tester.widget<FilterChip>(find.byKey(noiseChip)).selected,
        isFalse,
      );

      await tester.tap(find.byKey(noiseChip));
      await _waitForRerank(tester);
      expect(calls, hasLength(2));
      expect(calls.last.includeNoise, isTrue);
      expect(find.byKey(const ValueKey('similar-hit-obs:3')), findsNothing);
      expect(find.byKey(const ValueKey('similar-hit-obs:8')), findsNothing);
      expect(find.byKey(const ValueKey('similar-hit-obs:1')), findsOneWidget);
      expect(find.byKey(const ValueKey('similar-hit-obs:4')), findsOneWidget);
      expect(find.text('已选 2 框'), findsOneWidget);
    },
  );

  testWidgets(
    'expanded similar preview requests the active full frame lazily',
    (tester) async {
      final loads = <String>[];
      await _openDialog(
        tester,
        initial: _result(_summaryHits()),
        onSearch: (_, _, _) async => _result(_summaryHits()),
        loadFrame: (id) async {
          loads.add(id);
          return ReviewFrame(
            Uint8List.fromList(_transparentPng),
            boxes: const [Rect.fromLTRB(.1, .2, .4, .7)],
          );
        },
      );
      expect(loads, isEmpty);
      await tester.tap(find.byKey(const ValueKey('similar-expand-preview')));
      await pumpReviewFrame(tester);
      expect(loads, ['obs:1']);
      expect(find.byKey(const ValueKey('review-toggle-boxes')), findsOneWidget);
      expect(find.text('100%'), findsNothing);
      await tester.tap(find.byKey(const ValueKey('review-fit')));
      await tester.pumpAndSettle();
      expect(find.text('100%'), findsOneWidget);
      await tester.tap(find.byTooltip('关闭代表图'));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('similar-rejection-search-dialog')),
        findsOneWidget,
      );
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );
  testWidgets(
    'Ctrl+click opens a focused frame from a hit card or the right preview',
    (tester) async {
      final loads = <String>[];
      final hits = [
        _hit('obs:1', 'seed.jpg', similarity: 1.0, role: 'positive'),
        _hit('obs:2', 'candidate.jpg', similarity: 0.88),
      ];
      await _openDialog(
        tester,
        initial: _result(hits),
        onSearch: (_, _, _) async => _result(hits),
        loadFrame: (id) async {
          loads.add(id);
          return ReviewFrame(
            Uint8List.fromList(_transparentPng),
            boxes: const [Rect.fromLTRB(.1, .2, .4, .7)],
          );
        },
      );

      expect(loads, isEmpty);
      await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
      try {
        await tester.tap(find.byKey(const ValueKey('similar-hit-obs:2')));
        await pumpReviewFrame(tester);
      } finally {
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
      }
      expect(loads, ['obs:2']);
      expect(
        find.byKey(const ValueKey('cr-expanded-preview-dialog')),
        findsOneWidget,
      );
      expect(find.text('100%'), findsNothing);
      final pane = find.byKey(const ValueKey('similar-preview-pane'));
      expect(
        find.descendant(of: pane, matching: find.text('seed.jpg')),
        findsOneWidget,
      );
      await tester.tap(find.byTooltip('关闭代表图'));
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const ValueKey('similar-hit-obs:2')));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('cr-expanded-preview-dialog')),
        findsNothing,
      );
      expect(
        find.descendant(of: pane, matching: find.text('candidate.jpg')),
        findsOneWidget,
      );
      final previewPhoto = find.byKey(
        const ValueKey('similar-preview-photo-obs:2'),
      );
      await tester.tap(previewPhoto);
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('cr-expanded-preview-dialog')),
        findsNothing,
      );
      await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
      try {
        await tester.tap(previewPhoto);
        await pumpReviewFrame(tester);
      } finally {
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
      }
      expect(loads, ['obs:2', 'obs:2']);
      expect(
        find.byKey(const ValueKey('cr-expanded-preview-dialog')),
        findsOneWidget,
      );
      await tester.tap(find.byTooltip('关闭代表图'));
      await tester.pumpAndSettle();
    },
  );
  testWidgets(
    'shared preview keeps hit context concise and exposes full file details',
    (tester) async {
      final root = '${Directory.systemTemp.path}/neri-similar-preview';
      final seed = _hit(
        'obs:1',
        'seed.jpg',
        similarity: 1.0,
        role: 'positive',
        camera: 'cam01',
        filePath: '$root/camA/seed.jpg',
      );
      final target = _hit(
        'obs:2',
        'same.jpg',
        similarity: 0.876,
        clusterNumber: 2,
        camera: 'cam02',
        filePath: '$root/camB/nested/same.jpg',
        frameIndex: 37,
        bestKnownSpecies: '岩羊',
      );
      final sameLocation = _hit(
        'obs:3',
        'nested.jpg',
        similarity: 0.75,
        camera: 'camB',
        filePath: '$root/camB/nested.jpg',
      );
      final hits = [seed, target, sameLocation];
      await _openDialog(
        tester,
        initial: _result(hits, indexedCount: 3),
        rootInputPath: root,
        currentInputPath: '$root/camA',
        onSearch: (positiveIds, negativeIds, _) async => _rerankResponse(
          hits,
          positiveIds: positiveIds,
          negativeIds: negativeIds,
          indexedCount: 3,
        ),
      );

      await tester.tap(find.byKey(const ValueKey('similar-hit-obs:2')));
      await tester.pump();
      final pane = find.byKey(const ValueKey('similar-preview-pane'));
      expect(pane, findsOneWidget);
      expect(find.byType(ReviewPreviewPane), findsOneWidget);
      expect(find.byType(ReviewPreviewDetail), findsOneWidget);
      final preview = tester.widget<ReviewPreviewPane>(
        find.byType(ReviewPreviewPane),
      );
      expect(preview.infoKey, const ValueKey('similar-file-info'));
      expect(preview.expandKey, const ValueKey('similar-expand-preview'));
      expect(preview.subtitle, '中心化相似度 0.876');
      expect(preview.legendNote, '簇2');

      expect(
        find.descendant(of: pane, matching: find.byType(Chip)),
        findsNothing,
      );
      expect(
        find.descendant(of: pane, matching: find.text('same.jpg')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: pane, matching: find.text('中心化相似度 0.876')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: pane, matching: find.text('当前框')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: pane, matching: find.text('同帧其他框')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: pane, matching: find.text('簇2')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: pane, matching: find.text('目录 camB/nested')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: pane, matching: find.text('机位 cam02 · 候选 岩羊')),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: pane,
          matching: find.byIcon(Icons.videocam_outlined),
        ),
        findsOneWidget,
      );
      final directoryTitle = find.byKey(
        const ValueKey('similar-preview-directory'),
      );
      expect(directoryTitle, findsOneWidget);
      expect(tester.widget<Text>(directoryTitle).data, '目录 camB/nested');
      expect(
        find.descendant(
          of: pane,
          matching: find.byKey(const ValueKey('similar-expand-preview')),
        ),
        findsOneWidget,
      );
      expect(find.byTooltip('$root/camB/nested/same.jpg'), findsNothing);

      await tester.tap(find.byKey(const ValueKey('similar-file-info')));
      await tester.pumpAndSettle();
      final details = tester.widget<SelectableText>(
        find.byType(SelectableText),
      );
      expect(details.data, contains('完整路径：$root/camB/nested/same.jpg'));
      expect(details.data, contains('\n机位：cam02'));
      expect(details.data, contains('\n目录：camB/nested'));
      expect(details.data, contains('\n帧：37'));
      expect(details.data, contains('状态：候选目标'));
      expect(details.data, contains('聚类：簇2'));
      expect(details.data, contains('候选：岩羊'));
      expect(details.data, contains('中心化相似度：0.876'));
      expect(details.data, isNot(contains('obs:2')));
      expect(details.data, isNot(contains('观测 ID')));
      await tester.tap(find.text('关闭'));
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const ValueKey('similar-hit-obs:3')));
      await tester.pump();
      expect(
        tester
            .widget<Text>(
              find.byKey(const ValueKey('similar-preview-directory')),
            )
            .data,
        '目录 camB',
      );
      expect(
        find.descendant(of: pane, matching: find.textContaining('机位 camB')),
        findsNothing,
      );
      final compactPreview = tester.widget<ReviewPreviewPane>(
        find.byType(ReviewPreviewPane),
      );
      expect(compactPreview.fileDetails, contains('机位：camB'));
      expect(compactPreview.fileDetails, isNot(contains('目录：camB')));
      expect(compactPreview.fileDetails, isNot(contains('obs:3')));

      await tester.tap(find.byKey(const ValueKey('similar-hit-obs:2')));
      await tester.pump();
      await _toggleSelection(tester, 'obs:2');
      await _waitForRerank(tester);
      expect(
        find.descendant(of: pane, matching: find.text('已排除 · 中心化相似度 0.876')),
        findsOneWidget,
      );

      for (final size in const [
        Size(760, 780),
        Size(420, 760),
        Size(1400, 920),
      ]) {
        tester.view.physicalSize = size;
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull, reason: '$size');
        expect(find.byType(ReviewPreviewPane), findsOneWidget);
        expect(
          find.byKey(const ValueKey('similar-file-info')).hitTestable(),
          findsOneWidget,
        );
        expect(
          find.byKey(const ValueKey('similar-expand-preview')).hitTestable(),
          findsOneWidget,
        );
      }
    },
  );
  testWidgets(
    'preview crop shares thumbnail cache, retries once, and opens cached context',
    (tester) async {
      tester.view.physicalSize = const Size(1280, 820);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      final pendingThumb = Completer<Uint8List>();
      var thumbnailCalls = 0;
      var contextCalls = 0;
      final initial = _result([
        _hit('obs:0', 'only.jpg', similarity: 0.9, role: 'positive'),
      ], indexedCount: 1);
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SimilarRejectionSearchDialog(
              initialResult: initial,
              initialPositiveId: 'obs:0',
              onSearch: (_, _, _) async => initial,
              loadThumbnail: (_) {
                thumbnailCalls++;
                return thumbnailCalls == 1
                    ? pendingThumb.future
                    : Future.value(_transparentPng);
              },
              loadContext: (_) {
                contextCalls++;
                return Future.value(_transparentPng);
              },
            ),
          ),
        ),
      );
      await tester.pump();

      expect(thumbnailCalls, 1);
      expect(contextCalls, 1);
      pendingThumb.completeError(StateError('thumbnail unavailable'));
      await tester.pump();
      final retry = find.byKey(
        const ValueKey('similar-preview-thumb-retry-obs:0'),
      );
      expect(retry, findsOneWidget);
      expect(contextCalls, 1);

      await tester.tap(retry);
      await tester.pumpAndSettle();
      expect(thumbnailCalls, 2);
      expect(retry, findsNothing);
      expect(contextCalls, 1);

      final detail = find.byType(ReviewPreviewDetail);
      final thumbnailTap = find.descendant(
        of: detail,
        matching: find.byType(InkWell),
      );
      expect(thumbnailTap, findsOneWidget);
      await tester.tap(thumbnailTap);
      await pumpReviewFrame(tester);
      expect(contextCalls, 1);
      expect(
        find.byKey(const ValueKey('cr-expanded-preview-dialog')),
        findsOneWidget,
      );

      await tester.tap(find.byTooltip('关闭代表图'));
      await tester.pumpAndSettle();
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );
  testWidgets(
    'per-box checks drive rerank and keep custom species confirmation',
    (tester) async {
      final calls = <_SearchCall>[];
      final hits = [
        ..._summaryHits(),
        _hit('obs:6', 'low.jpg', similarity: 0.18, clusterNumber: 3),
      ];
      final harness = await _openDialog(
        tester,
        initial: _result(hits, indexedCount: 12, missingFeatureCount: 2),
        existingSpecies: const ['空', 'Unknown', '未知物种', '鹅喉羚'],
        onSearch: (positiveIds, negativeIds, includeNoise) async {
          calls.add((
            positives: List<String>.of(positiveIds),
            negatives: List<String>.of(negativeIds),
            includeNoise: includeNoise,
          ));
          return _rerankResponse(
            hits,
            positiveIds: positiveIds,
            negativeIds: negativeIds,
            indexedCount: 12,
          );
        },
      );

      expect(find.byKey(const ValueKey('similar-add-pos-obs:2')), findsNothing);
      expect(find.byKey(const ValueKey('similar-add-neg-obs:2')), findsNothing);
      expect(find.byType(InputChip), findsNothing);
      expect(find.textContaining('正例'), findsNothing);
      expect(find.textContaining('负例'), findsNothing);

      await _toggleSelection(tester, 'obs:3');
      await _waitForRerank(tester);
      expect(calls, hasLength(1));
      expect(calls.first.positives, ['obs:1']);
      expect(calls.first.negatives, ['obs:3']);
      expect(calls.first.includeNoise, isTrue);
      expect(find.byKey(const ValueKey('similar-hit-obs:3')), findsOneWidget);
      expect(
        find.byKey(const ValueKey('similar-hit-state-obs:3')),
        findsOneWidget,
      );
      expect(find.text('已排除 · 点击恢复'), findsOneWidget);

      await _toggleSelection(tester, 'obs:6');
      await _waitForRerank(tester);
      expect(calls, hasLength(2));
      expect(calls.last.positives, ['obs:1', 'obs:6']);
      expect(calls.last.negatives, ['obs:3']);

      await _enterSpecies(tester, 'Unk');
      expect(
        find.byKey(const ValueKey('species-option-Unknown')),
        findsNothing,
      );
      await _enterSpecies(tester, '未');
      expect(find.byKey(const ValueKey('species-option-未知物种')), findsNothing);

      for (final reserved in ['空', 'Unknown', ' UNKNOWN ']) {
        await _enterSpecies(tester, reserved);
        expect(
          _buttonEnabled(tester, 'similar-assign-species-button'),
          isFalse,
        );
        expect(_buttonEnabled(tester, 'similar-mark-empty-button'), isTrue);
        await _pressEnter(tester);
        expect(
          find.byKey(const ValueKey('similar-confirm-submit')),
          findsNothing,
        );
        expect(harness.outcome, isNull);
      }

      await _enterSpecies(tester, '新物种甲');
      expect(_buttonEnabled(tester, 'similar-assign-species-button'), isTrue);

      await _pressEnter(tester);
      expect(find.text('物种类型：待补全'), findsOneWidget);
      expect(
        find.byKey(const ValueKey('similar-confirm-submit')),
        findsOneWidget,
      );
      expect(
        find.byKey(const ValueKey('similar-cancel-submit')),
        findsOneWidget,
      );
      expect(harness.outcome, isNull);
      _expectConfirmationSummary(
        tester,
        species: '新物种甲',
        boxCount: 5,
        fileCount: 4,
        cameraCount: 2,
        noiseCount: 1,
        minSimilarity: 0.18,
      );

      await tester.tap(find.byKey(const ValueKey('similar-cancel-submit')));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('similar-confirm-submit')),
        findsNothing,
      );
      expect(
        find.byKey(const ValueKey('similar-rejection-search-dialog')),
        findsOneWidget,
      );
      expect(harness.outcome, isNull);

      await tester.tap(
        find.byKey(const ValueKey('similar-assign-species-button')),
      );
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('similar-confirm-submit')),
        findsOneWidget,
      );
      await tester.tap(find.byKey(const ValueKey('similar-confirm-submit')));
      await tester.pumpAndSettle();

      expect(harness.outcome, isNotNull);
      expect(harness.outcome!.markEmpty, isFalse);
      expect(harness.outcome!.speciesName, '新物种甲');
      expect(
        harness.outcome!.hits.map((hit) => hit.observationId),
        unorderedEquals(['obs:1', 'obs:2', 'obs:4', 'obs:5', 'obs:6']),
      );
    },
  );

  testWidgets(
    'marking empty requires confirmation and cancel keeps the search open',
    (tester) async {
      final harness = await _openDialog(
        tester,
        initial: _result(_summaryHits(), indexedCount: 12),
        onSearch: (_, _, _) async => _result(_summaryHits()),
      );

      await tester.tap(find.byKey(const ValueKey('similar-mark-empty-button')));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('similar-confirm-submit')),
        findsOneWidget,
      );
      expect(
        find.byKey(const ValueKey('similar-cancel-submit')),
        findsOneWidget,
      );
      expect(harness.outcome, isNull);
      _expectConfirmationSummary(
        tester,
        species: '空',
        boxCount: 5,
        fileCount: 4,
        cameraCount: 2,
        noiseCount: 2,
        minSimilarity: 0.42,
        markEmpty: true,
      );

      await tester.tap(find.byKey(const ValueKey('similar-cancel-submit')));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('similar-confirm-submit')),
        findsNothing,
      );
      expect(
        find.byKey(const ValueKey('similar-rejection-search-dialog')),
        findsOneWidget,
      );
      expect(harness.outcome, isNull);

      await tester.tap(find.byKey(const ValueKey('similar-mark-empty-button')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('similar-confirm-submit')));
      await tester.pumpAndSettle();

      expect(harness.outcome, isNotNull);
      expect(harness.outcome!.markEmpty, isTrue);
      expect(harness.outcome!.speciesName, '空');
      expect(
        harness.outcome!.hits.map((hit) => hit.observationId),
        unorderedEquals(['obs:1', 'obs:2', 'obs:3', 'obs:4', 'obs:5']),
      );
    },
  );

  testWidgets(
    'failed rerank disables submit and Enter until search retry succeeds',
    (tester) async {
      final calls = <_SearchCall>[];
      final initialHits = [
        _hit('obs:1', 'seed.jpg', similarity: 1.0, role: 'positive'),
        _hit('obs:2', 'hare.jpg', similarity: 0.86),
        _hit('obs:3', 'fox.jpg', similarity: 0.72),
      ];
      final harness = await _openDialog(
        tester,
        initial: _result(initialHits),
        onSearch: (positiveIds, negativeIds, includeNoise) async {
          calls.add((
            positives: List<String>.of(positiveIds),
            negatives: List<String>.of(negativeIds),
            includeNoise: includeNoise,
          ));
          if (calls.length == 1) {
            throw StateError('rerank unavailable');
          }
          return _result([
            initialHits[0],
            if (!negativeIds.contains('obs:2')) initialHits[1],
          ]);
        },
      );

      await _enterSpecies(tester, '新物种甲');
      await _toggleSelection(tester, 'obs:3');
      await _waitForRerank(tester);

      expect(calls, hasLength(1));
      expect(
        find.byKey(const ValueKey('similar-retry-search')),
        findsOneWidget,
      );
      expect(_buttonEnabled(tester, 'similar-assign-species-button'), isFalse);
      expect(_buttonEnabled(tester, 'similar-mark-empty-button'), isFalse);
      await _pressEnter(tester);
      expect(
        find.byKey(const ValueKey('similar-confirm-submit')),
        findsNothing,
      );
      expect(harness.outcome, isNull);

      await tester.tap(find.byKey(const ValueKey('similar-retry-search')));
      await tester.pump();
      await tester.pumpAndSettle();

      expect(calls, hasLength(2));
      expect(calls.last.positives, ['obs:1']);
      expect(calls.last.negatives, ['obs:3']);
      expect(calls.last.includeNoise, isTrue);
      expect(find.byKey(const ValueKey('similar-retry-search')), findsNothing);
      expect(_buttonEnabled(tester, 'similar-assign-species-button'), isTrue);
      expect(_buttonEnabled(tester, 'similar-mark-empty-button'), isTrue);

      await _pressEnter(tester);
      expect(
        find.byKey(const ValueKey('similar-confirm-submit')),
        findsOneWidget,
      );
      await tester.tap(find.byKey(const ValueKey('similar-confirm-submit')));
      await tester.pumpAndSettle();

      expect(harness.outcome, isNotNull);
      expect(harness.outcome!.markEmpty, isFalse);
      expect(harness.outcome!.speciesName, '新物种甲');
      expect(
        harness.outcome!.hits.map((hit) => hit.observationId),
        unorderedEquals(['obs:1', 'obs:2']),
      );
    },
  );

  testWidgets(
    'rerank preserves explicit checks and exclusions without expanding selection',
    (tester) async {
      final calls = <_SearchCall>[];
      final seed = _hit('obs:1', 'seed.jpg', similarity: 1.0, role: 'positive');
      final excluded = _hit('obs:2', 'excluded.jpg', similarity: 0.88);
      final excludedTwo = _hit('obs:3', 'negative.jpg', similarity: 0.75);
      final manual = _hit('obs:4', 'manual.jpg', similarity: 0.18);
      final added = _hit('obs:5', 'added.jpg', similarity: 0.95);
      final autoBelow = _hit('obs:6', 'automatic.jpg', similarity: 0.12);
      final harness = await _openDialog(
        tester,
        initial: _result([
          seed,
          excluded,
          excludedTwo,
          manual,
          _hit('obs:6', 'automatic.jpg', similarity: 0.82),
        ]),
        onSearch: (positiveIds, negativeIds, includeNoise) async {
          calls.add((
            positives: List<String>.of(positiveIds),
            negatives: List<String>.of(negativeIds),
            includeNoise: includeNoise,
          ));
          if (calls.length == 1) {
            return _result([seed]);
          }
          return _result([manual, excluded, seed, added, autoBelow]);
        },
      );

      await _toggleSelection(tester, 'obs:2');
      await _toggleSelection(tester, 'obs:4');
      await _toggleSelection(tester, 'obs:3');
      expect(calls, isEmpty);
      await _waitForRerank(tester);

      expect(calls, hasLength(1));
      expect(calls.first.positives, ['obs:1', 'obs:4']);
      expect(calls.first.negatives, ['obs:2', 'obs:3']);
      expect(find.byKey(const ValueKey('similar-hit-obs:2')), findsOneWidget);
      expect(find.byKey(const ValueKey('similar-hit-obs:3')), findsOneWidget);
      expect(find.byKey(const ValueKey('similar-hit-obs:4')), findsOneWidget);
      expect(find.byKey(const ValueKey('similar-hit-obs:6')), findsNothing);
      expect(
        tester
            .widget<Text>(find.byKey(const ValueKey('similar-hit-state-obs:2')))
            .data,
        '已排除 · 点击恢复',
      );
      expect(
        tester
            .widget<Text>(find.byKey(const ValueKey('similar-hit-state-obs:4')))
            .data,
        '检索样例',
      );

      await tester.tap(
        find.byKey(const ValueKey('similar-include-noise-chip')),
      );
      await _waitForRerank(tester);

      expect(calls, hasLength(2));
      expect(calls.last.positives, ['obs:1', 'obs:4']);
      expect(calls.last.negatives, ['obs:2', 'obs:3']);
      expect(calls.last.includeNoise, isFalse);
      expect(find.byKey(const ValueKey('similar-hit-obs:2')), findsOneWidget);
      expect(find.byKey(const ValueKey('similar-hit-obs:4')), findsOneWidget);
      expect(find.byKey(const ValueKey('similar-hit-obs:5')), findsOneWidget);
      expect(find.byKey(const ValueKey('similar-hit-obs:6')), findsOneWidget);
      expect(find.text('已选 2 框'), findsOneWidget);

      await _enterSpecies(tester, '新物种甲');
      await tester.tap(
        find.byKey(const ValueKey('similar-assign-species-button')),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('similar-confirm-submit')));
      await tester.pumpAndSettle();

      expect(harness.outcome, isNotNull);
      expect(
        harness.outcome!.hits.map((hit) => hit.observationId),
        unorderedEquals(['obs:1', 'obs:4']),
      );
    },
  );

  testWidgets(
    'excluded items stay visible and recover as explicit sample choices',
    (tester) async {
      final calls = <_SearchCall>[];
      final seed = _hit('obs:1', 'seed.jpg', similarity: 1.0, role: 'positive');
      final candidate = _hit('obs:2', 'candidate.jpg', similarity: 0.82);
      final manual = _hit('obs:4', 'manual.jpg', similarity: 0.18);
      final hits = [seed, candidate, manual];
      final harness = await _openDialog(
        tester,
        initial: _result(hits),
        onSearch: (positiveIds, negativeIds, includeNoise) async {
          calls.add((
            positives: List<String>.of(positiveIds),
            negatives: List<String>.of(negativeIds),
            includeNoise: includeNoise,
          ));
          return _rerankResponse(
            hits,
            positiveIds: positiveIds,
            negativeIds: negativeIds,
          );
        },
      );

      await _toggleSelection(tester, 'obs:4');
      await _waitForRerank(tester);
      expect(calls, hasLength(1));
      expect(calls.first.positives, ['obs:1', 'obs:4']);
      expect(calls.first.negatives, isEmpty);

      await _toggleSelection(tester, 'obs:4');
      await _waitForRerank(tester);
      expect(calls, hasLength(2));
      expect(calls.last.positives, ['obs:1']);
      expect(calls.last.negatives, ['obs:4']);
      expect(find.byKey(const ValueKey('similar-hit-obs:4')), findsOneWidget);
      expect(
        tester
            .widget<Text>(find.byKey(const ValueKey('similar-hit-state-obs:4')))
            .data,
        '已排除 · 点击恢复',
      );
      expect(_buttonEnabled(tester, 'similar-mark-empty-button'), isTrue);

      await _toggleSelection(tester, 'obs:4');
      await _waitForRerank(tester);
      expect(calls, hasLength(3));
      expect(calls.last.positives, ['obs:1', 'obs:4']);
      expect(calls.last.negatives, isEmpty);
      expect(find.byKey(const ValueKey('similar-hit-obs:4')), findsOneWidget);
      expect(
        tester
            .widget<Text>(find.byKey(const ValueKey('similar-hit-state-obs:4')))
            .data,
        '检索样例',
      );

      await _enterSpecies(tester, '新物种甲');
      await tester.tap(
        find.byKey(const ValueKey('similar-assign-species-button')),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('similar-confirm-submit')));
      await tester.pumpAndSettle();

      expect(harness.outcome, isNotNull);
      expect(
        harness.outcome!.hits.map((hit) => hit.observationId),
        unorderedEquals(['obs:1', 'obs:2', 'obs:4']),
      );
    },
  );

  testWidgets(
    'bulk selection controls never become feedback or re-expand after rerank',
    (tester) async {
      final calls = <_SearchCall>[];
      final first = _hit(
        'obs:1',
        'first.jpg',
        similarity: 1.0,
        role: 'positive',
      );
      final second = _hit('obs:2', 'second.jpg', similarity: 0.86);
      final low = _hit('obs:3', 'low.jpg', similarity: 0.10);
      final fresh = _hit('obs:5', 'fresh.jpg', similarity: 0.95);
      final hits = [first, second, low];
      final harness = await _openDialog(
        tester,
        initial: _result(hits),
        onSearch: (positiveIds, negativeIds, includeNoise) async {
          calls.add((
            positives: List<String>.of(positiveIds),
            negatives: List<String>.of(negativeIds),
            includeNoise: includeNoise,
          ));
          if (calls.length == 3) {
            return _result([fresh, first, _asRole(low, 'positive')]);
          }
          return _rerankResponse(
            hits,
            positiveIds: positiveIds,
            negativeIds: negativeIds,
          );
        },
      );

      await _toggleSelection(tester, 'obs:3');
      await _waitForRerank(tester);
      expect(calls, hasLength(1));
      expect(calls.first.positives, ['obs:1', 'obs:3']);
      expect(calls.first.negatives, isEmpty);

      await _toggleSelection(tester, 'obs:2');
      await _waitForRerank(tester);
      expect(calls, hasLength(2));
      expect(calls.last.positives, ['obs:1', 'obs:3']);
      expect(calls.last.negatives, ['obs:2']);

      await tester.tap(
        find.byKey(const ValueKey('similar-select-by-threshold')),
      );
      await tester.pump();
      expect(calls, hasLength(2));

      await tester.tap(find.byKey(const ValueKey('similar-clear-selection')));
      await tester.pump();
      expect(calls, hasLength(2));
      expect(_buttonEnabled(tester, 'similar-mark-empty-button'), isFalse);
      expect(_buttonEnabled(tester, 'similar-assign-species-button'), isFalse);

      await tester.tap(find.byKey(const ValueKey('similar-select-all')));
      await tester.pump();
      expect(calls, hasLength(2));
      expect(_buttonEnabled(tester, 'similar-mark-empty-button'), isTrue);
      final excludedCard = find.byKey(const ValueKey('similar-hit-obs:2'));
      expect(
        find.descendant(of: excludedCard, matching: _checkedBox),
        findsNothing,
      );

      await tester.tap(find.byKey(const ValueKey('similar-clear-selection')));
      await tester.pump();
      expect(calls, hasLength(2));
      expect(_buttonEnabled(tester, 'similar-mark-empty-button'), isFalse);

      await tester.tap(
        find.byKey(const ValueKey('similar-include-noise-chip')),
      );
      await _waitForRerank(tester);

      expect(calls, hasLength(3));
      expect(calls.last.includeNoise, isFalse);
      expect(calls.last.positives, ['obs:1', 'obs:3']);
      expect(calls.last.negatives, ['obs:2']);
      expect(find.byKey(const ValueKey('similar-hit-obs:5')), findsOneWidget);
      expect(
        find.descendant(
          of: find.byKey(const ValueKey('similar-hit-obs:5')),
          matching: _checkedBox,
        ),
        findsNothing,
      );
      expect(_buttonEnabled(tester, 'similar-mark-empty-button'), isFalse);
      expect(_buttonEnabled(tester, 'similar-assign-species-button'), isFalse);
      expect(find.text('已选 0 框'), findsOneWidget);
      expect(_buttonEnabled(tester, 'similar-reset-samples'), isTrue);

      await tester.tap(find.byKey(const ValueKey('similar-reset-samples')));
      await _waitForRerank(tester);

      expect(calls, hasLength(4));
      expect(calls.last.positives, ['obs:1']);
      expect(calls.last.negatives, isEmpty);
      expect(find.text('检索样例 1 项'), findsOneWidget);
      expect(find.text('已排除 0 项'), findsOneWidget);
      expect(find.text('已选 0 框'), findsOneWidget);
      expect(_buttonEnabled(tester, 'similar-mark-empty-button'), isFalse);
      expect(_buttonEnabled(tester, 'similar-reset-samples'), isFalse);
      expect(
        tester
            .widget<Text>(find.byKey(const ValueKey('similar-hit-state-obs:3')))
            .data,
        '相似度 0.100',
      );

      await _enterSpecies(tester, '新物种甲');
      expect(_buttonEnabled(tester, 'similar-assign-species-button'), isFalse);
      await _pressEnter(tester);
      expect(
        find.byKey(const ValueKey('similar-confirm-submit')),
        findsNothing,
      );
      expect(harness.outcome, isNull);
    },
  );

  testWidgets(
    'rapid per-box toggles debounce into one rerank and block submit while waiting',
    (tester) async {
      final calls = <_SearchCall>[];
      final seed = _hit('obs:1', 'seed.jpg', similarity: 1.0, role: 'positive');
      final selectedA = _hit('obs:2', 'selected-a.jpg', similarity: 0.91);
      final selectedB = _hit('obs:3', 'selected-b.jpg', similarity: 0.84);
      final low = _hit('obs:4', 'low.jpg', similarity: 0.12);
      final hits = [seed, selectedA, selectedB, low];
      await _openDialog(
        tester,
        initial: _result(hits),
        onSearch: (positiveIds, negativeIds, includeNoise) async {
          calls.add((
            positives: List<String>.of(positiveIds),
            negatives: List<String>.of(negativeIds),
            includeNoise: includeNoise,
          ));
          return _rerankResponse(
            hits,
            positiveIds: positiveIds,
            negativeIds: negativeIds,
          );
        },
      );

      await _toggleSelection(tester, 'obs:2');
      expect(_buttonEnabled(tester, 'similar-mark-empty-button'), isFalse);
      await tester.pump(const Duration(milliseconds: 100));
      await _toggleSelection(tester, 'obs:4');
      await tester.pump(const Duration(milliseconds: 100));
      await _toggleSelection(tester, 'obs:3');

      expect(calls, isEmpty);
      expect(_buttonEnabled(tester, 'similar-mark-empty-button'), isFalse);
      await _waitForRerank(tester);

      expect(calls, hasLength(1));
      expect(calls.single.positives, ['obs:1', 'obs:4']);
      expect(calls.single.negatives, ['obs:2', 'obs:3']);
      expect(find.text('已选 2 框'), findsOneWidget);
      expect(_buttonEnabled(tester, 'similar-mark-empty-button'), isTrue);
    },
  );

  testWidgets(
    'stale rerank response cannot replace newer feedback or expand selection',
    (tester) async {
      final calls = <_SearchCall>[];
      final firstResponse = Completer<SimilarRejectionSearchResult>();
      final secondResponse = Completer<SimilarRejectionSearchResult>();
      final seed = _hit('obs:1', 'seed.jpg', similarity: 1.0, role: 'positive');
      final selectedA = _hit('obs:2', 'selected-a.jpg', similarity: 0.90);
      final selectedB = _hit('obs:3', 'selected-b.jpg', similarity: 0.80);
      final low = _hit('obs:4', 'low.jpg', similarity: 0.10);
      await _openDialog(
        tester,
        initial: _result([seed, selectedA, selectedB, low]),
        onSearch: (positiveIds, negativeIds, includeNoise) {
          calls.add((
            positives: List<String>.of(positiveIds),
            negatives: List<String>.of(negativeIds),
            includeNoise: includeNoise,
          ));
          return calls.length == 1
              ? firstResponse.future
              : secondResponse.future;
        },
      );

      await _toggleSelection(tester, 'obs:2');
      await tester.pump(_rerankDebounce);
      await tester.pump();
      expect(calls, hasLength(1));

      await _toggleSelection(tester, 'obs:4');
      await _toggleSelection(tester, 'obs:3');
      await tester.pump(_rerankDebounce);
      await tester.pump();
      expect(calls, hasLength(2));
      expect(calls.last.positives, ['obs:1', 'obs:4']);
      expect(calls.last.negatives, ['obs:2', 'obs:3']);

      secondResponse.complete(
        _result(
          [
            seed,
            _asRole(low, 'positive'),
            _hit('obs:5', 'new-rank.jpg', similarity: 0.97),
          ],
          indexedCount: 77,
          queryMs: 12.3,
        ),
      );
      await tester.pump();
      await tester.pumpAndSettle();
      expect(find.textContaining('已检索 77 个兼容拒识框'), findsOneWidget);
      expect(find.text('已选 2 框'), findsOneWidget);

      firstResponse.complete(
        _result(
          [_hit('obs:6', 'stale-rank.jpg', similarity: 0.99), selectedB, seed],
          indexedCount: 99,
          queryMs: 99.9,
        ),
      );
      await tester.pumpAndSettle();

      expect(find.textContaining('已检索 77 个兼容拒识框'), findsOneWidget);
      expect(find.textContaining('已检索 99 个兼容拒识框'), findsNothing);
      expect(find.byKey(const ValueKey('similar-hit-obs:6')), findsNothing);
      expect(find.text('已选 2 框'), findsOneWidget);
      expect(
        find.descendant(
          of: find.byKey(const ValueKey('similar-hit-obs:5')),
          matching: _checkedBox,
        ),
        findsNothing,
      );
      expect(
        tester
            .widget<Text>(find.byKey(const ValueKey('similar-hit-state-obs:3')))
            .data,
        '已排除 · 点击恢复',
      );
    },
  );

  testWidgets('context loads stay deduplicated during eviction and can retry', (
    tester,
  ) async {
    tester.view.physicalSize = const Size(1280, 820);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    final pendingFirst = Completer<Uint8List>();
    final calls = <String, int>{};
    final initial = SimilarRejectionSearchResult(
      items: [
        for (var index = 0; index < 18; index++)
          _hit('obs:$index', 'photo-$index.jpg', similarity: 0.8),
      ],
      indexedCount: 18,
      missingFeatureCount: 0,
      positiveCount: 1,
      negativeCount: 0,
      queryMs: 1,
    );
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: SimilarRejectionSearchDialog(
            initialResult: initial,
            initialPositiveId: 'obs:0',
            onSearch: (_, _, _) async => initial,
            loadThumbnail: (_) async => _transparentPng,
            loadContext: (id) {
              final count = calls.update(id, (n) => n + 1, ifAbsent: () => 1);
              return id == 'obs:0' && count == 1
                  ? pendingFirst.future
                  : Future.value(_transparentPng);
            },
          ),
        ),
      ),
    );
    await tester.pump();

    final gridScroll = find.descendant(
      of: find.byType(GridView),
      matching: find.byType(Scrollable),
    );
    Future<void> select(int index, double scrollDelta) async {
      final card = find.byKey(ValueKey('similar-hit-obs:$index'));
      await tester.scrollUntilVisible(
        card,
        scrollDelta,
        scrollable: gridScroll,
      );
      // Lay out the grid at the new scroll offset before hit testing the card.
      await tester.pump();
      await tester.tap(card);
      await tester.pump();
    }

    for (var index = 1; index < 18; index++) {
      await select(index, 160);
    }
    expect(calls, hasLength(18));
    await select(0, -160);
    expect(calls['obs:0'], 1);
    expect(
      find.descendant(
        of: find.byKey(const ValueKey('similar-preview-photo-obs:0')),
        matching: find.byType(CircularProgressIndicator),
      ),
      findsOneWidget,
    );

    pendingFirst.completeError(StateError('context unavailable'));
    await tester.pump();
    final retry = find.text('重试上下文预览');
    expect(retry, findsOneWidget);
    await tester.tap(retry);
    await tester.pumpAndSettle();
    expect(calls['obs:0'], 2);
    expect(retry, findsNothing);

    await select(1, 160);
    expect(calls['obs:1'], 2);
  });

  testWidgets(
    'full-library hits expose subdirectory context in cards and confirmation',
    (tester) async {
      final root = '${Directory.systemTemp.path}/neri-similar-library';
      final currentDirectory = '$root/camA/nested';
      final seed = _hit(
        'obs:seed',
        'seed.jpg',
        similarity: 1.0,
        role: 'positive',
        camera: 'nested',
        filePath: '$currentDirectory/seed.jpg',
      );
      final sameDirectory = _hit(
        'obs:same',
        'same.jpg',
        similarity: 0.86,
        camera: 'nested',
        filePath: '$currentDirectory/same.jpg',
      );
      final siblingDirectory = _hit(
        'obs:sibling',
        'sibling.jpg',
        similarity: 0.91,
        camera: 'camB',
        filePath: '$root/camB/sibling.jpg',
      );
      final hits = [seed, sameDirectory, siblingDirectory];
      await _openDialog(
        tester,
        initial: _result(hits),
        initialPositiveId: seed.observationId,
        rootInputPath: root,
        currentInputPath: currentDirectory,
        onSearch: (_, _, _) async => _result(hits),
      );

      expect(find.textContaining('当前浏览子目录 camA/nested'), findsOneWidget);
      expect(
        tester
            .widget<Text>(
              find.byKey(const ValueKey('similar-hit-dir-obs:same')),
            )
            .data,
        'camA/nested',
      );
      expect(
        tester
            .widget<Text>(
              find.byKey(const ValueKey('similar-hit-dir-obs:sibling')),
            )
            .data,
        'camB',
      );

      await tester.tap(find.byKey(const ValueKey('similar-hit-obs:sibling')));
      await tester.pump();
      expect(find.text('目录 camB'), findsOneWidget);

      await tester.tap(find.byKey(const ValueKey('similar-mark-empty-button')));
      await tester.pumpAndSettle();
      expect(find.text('目录上下文：2 个'), findsOneWidget);
      await tester.tap(find.byKey(const ValueKey('similar-cancel-submit')));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('similar-rejection-search-dialog')),
        findsOneWidget,
      );
    },
  );

  testWidgets(
    'keeps every manual check while capping rerank input to seed plus latest 63',
    (tester) async {
      final calls = <_SearchCall>[];
      final hits = [
        _hit('obs:0', 'seed.jpg', similarity: 1.0, role: 'positive'),
        for (var index = 1; index <= 70; index++)
          _hit('obs:$index', 'candidate-$index.jpg', similarity: 0.10),
      ];
      await _openDialog(
        tester,
        size: const Size(1400, 4000),
        initial: _result(hits),
        initialPositiveId: 'obs:0',
        onSearch: (positiveIds, negativeIds, includeNoise) async {
          calls.add((
            positives: List<String>.of(positiveIds),
            negatives: List<String>.of(negativeIds),
            includeNoise: includeNoise,
          ));
          return _rerankResponse(
            hits,
            positiveIds: positiveIds,
            negativeIds: negativeIds,
          );
        },
      );

      for (var index = 1; index <= 70; index++) {
        await _toggleSelection(tester, 'obs:$index');
      }
      expect(calls, isEmpty);
      await _waitForRerank(tester);

      expect(calls, hasLength(1));
      expect(calls.single.positives, [
        'obs:0',
        for (var index = 8; index <= 70; index++) 'obs:$index',
      ]);
      expect(calls.single.positives, hasLength(64));
      expect(calls.single.positives, isNot(contains('obs:1')));
      expect(calls.single.negatives, isEmpty);
      expect(find.text('已选 71 框'), findsOneWidget);
      expect(find.text('检索样例 71 项'), findsOneWidget);
      expect(find.textContaining('正例'), findsNothing);
      expect(find.textContaining('负例'), findsNothing);
      await _scrollToCard(tester, 'obs:1', delta: -260);
      expect(
        find.descendant(
          of: find.byKey(const ValueKey('similar-hit-obs:1')),
          matching: _checkedBox,
        ),
        findsOneWidget,
      );

      await tester.tap(find.byKey(const ValueKey('similar-clear-selection')));
      await tester.pump();
      expect(find.text('已选 0 框'), findsOneWidget);

      await tester.tap(
        find.byKey(const ValueKey('similar-include-noise-chip')),
      );
      await _waitForRerank(tester);

      expect(calls, hasLength(2));
      expect(calls.last.positives, calls.first.positives);
      expect(find.text('已选 0 框'), findsOneWidget);
      expect(_buttonEnabled(tester, 'similar-mark-empty-button'), isFalse);
      await _scrollToCard(tester, 'obs:8');
      expect(
        find.descendant(
          of: find.byKey(const ValueKey('similar-hit-obs:8')),
          matching: _checkedBox,
        ),
        findsNothing,
      );
    },
  );

  testWidgets(
    'keeps every exclusion locally and sends only the latest 64 to rerank',
    (tester) async {
      final calls = <_SearchCall>[];
      final hits = [
        _hit('obs:0', 'seed.jpg', similarity: 1.0, role: 'positive'),
        for (var index = 1; index <= 70; index++)
          _hit('obs:$index', 'candidate-$index.jpg', similarity: 0.8),
      ];
      await _openDialog(
        tester,
        size: const Size(1400, 4000),
        initial: _result(hits),
        initialPositiveId: 'obs:0',
        onSearch: (positiveIds, negativeIds, includeNoise) async {
          calls.add((
            positives: List<String>.of(positiveIds),
            negatives: List<String>.of(negativeIds),
            includeNoise: includeNoise,
          ));
          return _rerankResponse(
            hits,
            positiveIds: positiveIds,
            negativeIds: negativeIds,
          );
        },
      );

      for (var index = 1; index <= 70; index++) {
        await _toggleSelection(tester, 'obs:$index');
      }
      expect(calls, isEmpty);
      await _waitForRerank(tester);

      expect(calls, hasLength(1));
      expect(calls.single.positives, ['obs:0']);
      expect(calls.single.negatives, [
        for (var index = 7; index <= 70; index++) 'obs:$index',
      ]);
      expect(calls.single.negatives, hasLength(64));
      expect(calls.single.negatives, isNot(contains('obs:1')));
      expect(find.text('已选 1 框'), findsOneWidget);
      expect(find.text('检索样例 1 项'), findsOneWidget);
      expect(find.text('已排除 70 项'), findsOneWidget);
      for (final id in ['obs:70', 'obs:1']) {
        await _scrollToCard(tester, id, delta: id == 'obs:1' ? -260 : 180);
        expect(
          tester
              .widget<Text>(find.byKey(ValueKey('similar-hit-state-$id')))
              .data,
          '已排除 · 点击恢复',
        );
        expect(
          find.descendant(
            of: find.byKey(ValueKey('similar-hit-$id')),
            matching: _checkedBox,
          ),
          findsNothing,
        );
      }
    },
  );

  testWidgets('shows index build time and feature-space filtering summary', (
    tester,
  ) async {
    final hits = _summaryHits();
    await _openDialog(
      tester,
      initial: _result(
        hits,
        queryMs: 12.5,
        buildMs: 9.0,
        featureSpace: 'encoder-v1:pytorch:enc:enc',
        featureSpaceVersion: 1,
        incompatibleFeatureCount: 7,
      ),
      onSearch: (_, _, _) async => _result(hits),
    );

    expect(find.textContaining('12.5 ms（建索引 9.0 ms）'), findsOneWidget);
    expect(find.textContaining('已隔离其他特征空间 7 框'), findsOneWidget);
  });

  test('decodes build timing and feature-space metadata', () {
    final result = SimilarRejectionSearchResult.fromJson({
      'items': const <Object>[],
      'indexed_count': 3,
      'missing_feature_count': 1,
      'incompatible_feature_count': 4,
      'feature_space': 'encoder-v1:pytorch:enc:enc',
      'feature_dimension': 384,
      'feature_space_version': 1,
      'query_ms': 8.5,
      'build_ms': 0.0,
      'positive_count': 1,
      'negative_count': 0,
    });

    expect(result.featureSpaceVersion, 1);
    expect(result.featureSpace, 'encoder-v1:pytorch:enc:enc');
    expect(result.featureDimension, 384);
    expect(result.incompatibleFeatureCount, 4);
    expect(result.buildMs, 0.0);
  });

  test(
    'decodes optional skipped database and directory counts with zero default',
    () {
      final withSkipped = SimilarRejectionSearchResult.fromJson(const {
        'items': <Object>[],
        'skipped_database_count': 2,
        'skipped_directory_count': 3,
      });
      expect(withSkipped.skippedDatabaseCount, 2);
      expect(withSkipped.skippedDirectoryCount, 3);

      final withoutSkipped = SimilarRejectionSearchResult.fromJson(const {
        'items': <Object>[],
      });
      expect(withoutSkipped.skippedDatabaseCount, 0);
      expect(withoutSkipped.skippedDirectoryCount, 0);
      expect(withoutSkipped.featureSpace, isNull);
      expect(withoutSkipped.featureDimension, isNull);
    },
  );

  testWidgets(
    'shows skipped database and directory warnings in one banner only when nonzero',
    (tester) async {
      final hits = _summaryHits();
      var searches = 0;
      await _openDialog(
        tester,
        initial: _result(hits, skippedDatabaseCount: 2),
        onSearch: (_, _, _) async {
          searches++;
          return searches == 1
              ? _result(hits, skippedDirectoryCount: 3)
              : _result(hits);
        },
      );

      expect(find.text('有 2 个数据库无法读取，结果可能不完整'), findsOneWidget);
      final warning = find.byKey(const ValueKey('similar-skipped-warning'));
      expect(warning, findsOneWidget);
      expect(
        find.descendant(
          of: warning,
          matching: find.byIcon(Icons.warning_amber_rounded),
        ),
        findsOneWidget,
      );

      await tester.tap(
        find.byKey(const ValueKey('similar-include-noise-chip')),
      );
      await _waitForRerank(tester);
      expect(find.text('有 3 个子目录因占用或权限被跳过，结果可能不完整'), findsOneWidget);
      expect(warning, findsOneWidget);

      await tester.tap(
        find.byKey(const ValueKey('similar-include-noise-chip')),
      );
      await _waitForRerank(tester);
      expect(find.textContaining('结果可能不完整'), findsNothing);
      expect(warning, findsNothing);
    },
  );

  testWidgets('shows both skipped counts together without duplicate banners', (
    tester,
  ) async {
    final hits = _summaryHits();
    await _openDialog(
      tester,
      initial: _result(hits, skippedDatabaseCount: 2, skippedDirectoryCount: 3),
      onSearch: (_, _, _) async => _result(hits),
    );

    expect(
      find.text('有 2 个数据库无法读取，另有 3 个子目录因占用或权限被跳过，结果可能不完整'),
      findsOneWidget,
    );
    expect(
      find.byKey(const ValueKey('similar-skipped-warning')),
      findsOneWidget,
    );
  });

  test(
    'distinguishes explicit noise, failed clusters, and unclustered hits',
    () {
      expect(
        _hit(
          'obs:noise',
          'noise.jpg',
          similarity: 0.4,
          isNoise: true,
        ).badgeLabel,
        '噪声',
      );
      expect(
        _hit(
          'obs:failed',
          'failed.jpg',
          similarity: 0.4,
          clusterNumber: 0,
          clusterId: 'run:failed',
        ).badgeLabel,
        '聚类失败',
      );
      expect(
        _hit(
          'obs:unclustered',
          'unclustered.jpg',
          similarity: 0.4,
          clusterNumber: 0,
          clusterId: '',
        ).badgeLabel,
        '未聚类',
      );
      expect(
        _hit(
          'obs:cluster',
          'cluster.jpg',
          similarity: 0.4,
          clusterNumber: 2,
        ).badgeLabel,
        '簇2',
      );
      expect(
        SimilarRejectionHit.fromJson(const {
          'cluster_number': 0,
          'cluster_id': '',
        }).isNoise,
        isFalse,
      );
    },
  );

  testWidgets(
    'failed and unclustered hits stay outside noise count and show scope wording',
    (tester) async {
      final hits = [
        _hit('obs:1', 'seed.jpg', similarity: 1.0, role: 'positive'),
        _hit(
          'obs:2',
          'failed.jpg',
          similarity: 0.9,
          clusterNumber: 0,
          clusterId: 'run:failed',
        ),
        _hit(
          'obs:3',
          'unclustered.jpg',
          similarity: 0.8,
          clusterNumber: 0,
          clusterId: '',
        ),
        _hit('obs:4', 'noise.jpg', similarity: 0.7, isNoise: true),
      ];
      await _openDialog(
        tester,
        initial: _result(
          hits,
          indexedCount: 4,
          featureSpace: 'unidentified-source-v0:abc',
          featureSpaceVersion: 0,
          incompatibleFeatureCount: 1,
        ),
        onSearch: (_, _, _) async => _result(hits),
      );

      expect(find.text('聚类失败'), findsWidgets);
      expect(find.text('未聚类'), findsWidgets);
      expect(find.text('噪声'), findsWidgets);
      expect(find.textContaining('已隔离其他特征空间 1 框'), findsOneWidget);
      expect(find.textContaining('未保存模型指纹，仅按当前来源隔离'), findsOneWidget);

      await tester.tap(find.byKey(const ValueKey('similar-mark-empty-button')));
      await tester.pumpAndSettle();
      _expectConfirmationSummary(
        tester,
        species: '空',
        boxCount: 4,
        fileCount: 4,
        cameraCount: 1,
        noiseCount: 1,
        minSimilarity: 0.7,
        markEmpty: true,
      );
    },
  );

  testWidgets(
    'shows stored fingerprint isolation wording for explicit legacy',
    (tester) async {
      final hits = _summaryHits();
      await _openDialog(
        tester,
        initial: _result(
          hits,
          featureSpace: 'legacy-fingerprint-v0:fp-test',
          featureSpaceVersion: 0,
        ),
        onSearch: (_, _, _) async => _result(hits),
      );

      expect(find.textContaining('旧版按已存模型指纹隔离'), findsOneWidget);
    },
  );
}
