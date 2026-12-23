import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/models/rejection_cluster.dart';
import 'package:neri_flutter/src/widgets/similar_rejection_search_dialog.dart';

final _transparentPng = base64Decode(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=',
);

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
}) => SimilarRejectionHit(
  observationId: id,
  filePath: filePath ?? '$camera/$filename',
  filename: filename,
  camera: camera,
  bbox: const [10, 20, 100, 120],
  clusterId: clusterId ?? (isNoise ? 'run:noise' : 'run:$clusterNumber'),
  clusterNumber: isNoise ? 0 : clusterNumber,
  isNoise: isNoise,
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
    featureSpaceVersion: featureSpaceVersion,
    incompatibleFeatureCount: incompatibleFeatureCount,
    skippedDatabaseCount: skippedDatabaseCount,
    skippedDirectoryCount: skippedDirectoryCount,
  );
}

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

bool _buttonEnabled(WidgetTester tester, String key) =>
    tester.widget<ButtonStyleButton>(find.byKey(ValueKey(key))).onPressed !=
    null;

Future<void> _toggleSelection(WidgetTester tester, String id) async {
  final card = find.byKey(ValueKey('similar-hit-$id'));
  expect(card, findsOneWidget);
  final toggle = find.descendant(of: card, matching: find.byType(CircleAvatar));
  expect(toggle, findsOneWidget);
  await tester.tap(toggle);
  await tester.pump();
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
}

void main() {
  testWidgets(
    'rerank keeps custom species assign confirmation and cancel behavior',
    (tester) async {
      final calls = <_SearchCall>[];
      final hits = _summaryHits();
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
          return _result([
            for (final hit in hits)
              if (!negativeIds.contains(hit.observationId))
                SimilarRejectionHit(
                  observationId: hit.observationId,
                  filePath: hit.filePath,
                  filename: hit.filename,
                  camera: hit.camera,
                  bbox: hit.bbox,
                  clusterId: hit.clusterId,
                  clusterNumber: hit.clusterNumber,
                  isNoise: hit.isNoise,
                  similarity: hit.similarity,
                  rawSimilarity: hit.rawSimilarity,
                  role: positiveIds.contains(hit.observationId)
                      ? 'positive'
                      : hit.role,
                ),
          ]);
        },
      );

      await tester.tap(find.byKey(const ValueKey('similar-add-neg-obs:3')));
      await tester.pumpAndSettle();
      expect(calls, hasLength(1));
      expect(calls.first.positives, ['obs:1']);
      expect(calls.first.negatives, ['obs:3']);
      expect(calls.first.includeNoise, isTrue);
      expect(find.byKey(const ValueKey('similar-hit-obs:3')), findsNothing);

      await tester.tap(find.byKey(const ValueKey('similar-add-pos-obs:2')));
      await tester.pumpAndSettle();
      expect(calls, hasLength(2));
      expect(calls.last.positives, ['obs:1', 'obs:2']);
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
        boxCount: 4,
        fileCount: 3,
        cameraCount: 2,
        noiseCount: 1,
        minSimilarity: 0.55,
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
        unorderedEquals(['obs:1', 'obs:2', 'obs:4', 'obs:5']),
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
      await tester.tap(find.byKey(const ValueKey('similar-add-neg-obs:3')));
      await tester.pumpAndSettle();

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
    'successful rerank preserves manual deselect and select across missing items',
    (tester) async {
      final calls = <_SearchCall>[];
      final seed = _hit('obs:1', 'seed.jpg', similarity: 1.0, role: 'positive');
      final excluded = _hit('obs:2', 'excluded.jpg', similarity: 0.88);
      final negative = _hit('obs:3', 'negative.jpg', similarity: 0.75);
      final manual = _hit('obs:4', 'manual.jpg', similarity: 0.18);
      final harness = await _openDialog(
        tester,
        initial: _result([
          seed,
          excluded,
          negative,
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
          return _result([
            manual,
            excluded,
            seed,
            _hit('obs:5', 'added.jpg', similarity: 0.95),
            _hit('obs:6', 'automatic.jpg', similarity: 0.12),
          ]);
        },
      );

      await _toggleSelection(tester, 'obs:2');
      await _toggleSelection(tester, 'obs:4');
      await tester.tap(find.byKey(const ValueKey('similar-add-neg-obs:3')));
      await tester.pumpAndSettle();

      expect(calls, hasLength(1));
      expect(calls.first.positives, ['obs:1']);
      expect(calls.first.negatives, ['obs:3']);
      expect(find.byKey(const ValueKey('similar-hit-obs:2')), findsNothing);
      expect(find.byKey(const ValueKey('similar-hit-obs:4')), findsNothing);

      await tester.tap(
        find.byKey(const ValueKey('similar-include-noise-chip')),
      );
      await tester.pumpAndSettle();

      expect(calls, hasLength(2));
      expect(calls.last.positives, ['obs:1']);
      expect(calls.last.negatives, ['obs:3']);
      expect(calls.last.includeNoise, isFalse);
      expect(find.byKey(const ValueKey('similar-hit-obs:2')), findsOneWidget);
      expect(find.byKey(const ValueKey('similar-hit-obs:4')), findsOneWidget);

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
    'negative example change clears stale manual selection when it returns',
    (tester) async {
      final calls = <_SearchCall>[];
      final seed = _hit('obs:1', 'seed.jpg', similarity: 1.0, role: 'positive');
      final candidate = _hit('obs:2', 'candidate.jpg', similarity: 0.82);
      final manual = _hit('obs:4', 'manual.jpg', similarity: 0.18);
      final harness = await _openDialog(
        tester,
        initial: _result([seed, candidate, manual]),
        onSearch: (positiveIds, negativeIds, includeNoise) async {
          calls.add((
            positives: List<String>.of(positiveIds),
            negatives: List<String>.of(negativeIds),
            includeNoise: includeNoise,
          ));
          return _result([
            seed,
            candidate,
            if (!negativeIds.contains('obs:4')) manual,
          ]);
        },
      );

      await _toggleSelection(tester, 'obs:4');
      await tester.tap(find.byKey(const ValueKey('similar-add-neg-obs:4')));
      await tester.pumpAndSettle();
      expect(calls, hasLength(1));
      expect(calls.first.negatives, ['obs:4']);
      expect(find.byKey(const ValueKey('similar-hit-obs:4')), findsNothing);

      final removableChips = tester
          .widgetList<InputChip>(find.byType(InputChip))
          .where((chip) => chip.onDeleted != null)
          .toList(growable: false);
      expect(removableChips, hasLength(1));
      removableChips.single.onDeleted!();
      await tester.pumpAndSettle();
      expect(calls, hasLength(2));
      expect(calls.last.negatives, isEmpty);
      expect(find.byKey(const ValueKey('similar-hit-obs:4')), findsOneWidget);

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
        unorderedEquals(['obs:1', 'obs:2']),
      );
    },
  );

  testWidgets(
    'clearing every manual selection survives a subsequent successful rerank',
    (tester) async {
      final calls = <_SearchCall>[];
      final first = _hit(
        'obs:1',
        'first.jpg',
        similarity: 1.0,
        role: 'positive',
      );
      final second = _hit('obs:2', 'second.jpg', similarity: 0.86);
      final third = _hit('obs:3', 'third.jpg', similarity: 0.74);
      final harness = await _openDialog(
        tester,
        initial: _result([first, second, third]),
        onSearch: (positiveIds, negativeIds, includeNoise) async {
          calls.add((
            positives: List<String>.of(positiveIds),
            negatives: List<String>.of(negativeIds),
            includeNoise: includeNoise,
          ));
          return _result([third, second, first]);
        },
      );

      await _toggleSelection(tester, 'obs:1');
      await _toggleSelection(tester, 'obs:2');
      await _toggleSelection(tester, 'obs:3');
      expect(_buttonEnabled(tester, 'similar-mark-empty-button'), isFalse);
      expect(_buttonEnabled(tester, 'similar-assign-species-button'), isFalse);

      await tester.tap(
        find.byKey(const ValueKey('similar-include-noise-chip')),
      );
      await tester.pumpAndSettle();

      expect(calls, hasLength(1));
      expect(calls.single.includeNoise, isFalse);
      expect(_buttonEnabled(tester, 'similar-mark-empty-button'), isFalse);
      expect(_buttonEnabled(tester, 'similar-assign-species-button'), isFalse);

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
    expect(find.byType(CircularProgressIndicator), findsOneWidget);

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
    'blocks the 65th positive example before reranking and shows a prompt',
    (tester) async {
      var searchCalls = 0;
      final hits = [
        _hit('obs:0', 'seed.jpg', similarity: 1.0, role: 'positive'),
        for (var index = 1; index <= 64; index++)
          _hit('obs:$index', 'candidate-$index.jpg', similarity: 0.8),
      ];
      await _openDialog(
        tester,
        size: const Size(1400, 3000),
        initial: _result(hits),
        initialPositiveId: 'obs:0',
        onSearch: (_, _, _) async {
          searchCalls++;
          return _result(hits);
        },
      );
      final gridScroll = find.descendant(
        of: find.byType(GridView),
        matching: find.byType(Scrollable),
      );

      for (var index = 1; index <= 63; index++) {
        final button = find.byKey(ValueKey('similar-add-pos-obs:$index'));
        await tester.scrollUntilVisible(button, 160, scrollable: gridScroll);
        await tester.pump();
        await tester.tap(button);
        await tester.pumpAndSettle();
      }
      expect(searchCalls, 63);
      expect(
        find.byKey(const ValueKey('similar-example-limit-message')),
        findsNothing,
      );

      final overflowButton = find.byKey(
        const ValueKey('similar-add-pos-obs:64'),
      );
      await tester.scrollUntilVisible(
        overflowButton,
        160,
        scrollable: gridScroll,
      );
      await tester.pump();
      await tester.tap(overflowButton);
      await tester.pump();

      expect(searchCalls, 63);
      expect(
        find.byKey(const ValueKey('similar-example-limit-message')),
        findsOneWidget,
      );
      expect(find.textContaining('正例最多 64 个'), findsOneWidget);
      expect(find.text('正例 64/64'), findsOneWidget);
    },
  );

  testWidgets(
    'blocks the 65th negative example before reranking and shows a prompt',
    (tester) async {
      var searchCalls = 0;
      final hits = [
        _hit('obs:0', 'seed.jpg', similarity: 1.0, role: 'positive'),
        for (var index = 1; index <= 65; index++)
          _hit('obs:$index', 'candidate-$index.jpg', similarity: 0.8),
      ];
      await _openDialog(
        tester,
        size: const Size(1400, 3000),
        initial: _result(hits),
        initialPositiveId: 'obs:0',
        onSearch: (_, negativeIds, _) async {
          searchCalls++;
          return _result([
            hits.first,
            for (final hit in hits.skip(1))
              if (!negativeIds.contains(hit.observationId)) hit,
          ]);
        },
      );

      for (var index = 1; index <= 64; index++) {
        await tester.tap(find.byKey(ValueKey('similar-add-neg-obs:$index')));
        await tester.pumpAndSettle();
      }
      expect(searchCalls, 64);
      expect(
        find.byKey(const ValueKey('similar-example-limit-message')),
        findsNothing,
      );

      await tester.tap(find.byKey(const ValueKey('similar-add-neg-obs:65')));
      await tester.pump();

      expect(searchCalls, 64);
      expect(
        find.byKey(const ValueKey('similar-example-limit-message')),
        findsOneWidget,
      );
      expect(find.textContaining('负例最多 64 个'), findsOneWidget);
      expect(find.text('负例 64/64'), findsOneWidget);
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
      'feature_space_version': 1,
      'query_ms': 8.5,
      'build_ms': 0.0,
      'positive_count': 1,
      'negative_count': 0,
    });

    expect(result.featureSpaceVersion, 1);
    expect(result.featureSpace, 'encoder-v1:pytorch:enc:enc');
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
      await tester.pumpAndSettle();
      expect(find.text('有 3 个子目录因占用或权限被跳过，结果可能不完整'), findsOneWidget);
      expect(warning, findsOneWidget);

      await tester.tap(
        find.byKey(const ValueKey('similar-include-noise-chip')),
      );
      await tester.pumpAndSettle();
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
