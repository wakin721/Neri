import 'package:neri_flutter/src/widgets/partzoom_review_dialog.dart';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:neri_flutter/src/api_client.dart';
import 'package:neri_flutter/src/models/job.dart';
import 'package:neri_flutter/src/models/rejection_cluster.dart';
import 'package:neri_flutter/src/screens/species_validation_screen.dart';
import 'package:neri_flutter/src/utils/dino_rejection.dart';
import 'package:neri_flutter/src/utils/detection_box_label.dart';
import 'package:neri_flutter/src/widgets/detection_media_viewer.dart';
import 'package:neri_flutter/src/widgets/selectable_list_card.dart';
import 'package:neri_flutter/src/widgets/validation_group_menu.dart';

Map<String, dynamic> cluster(int number, {String status = 'clustered'}) => {
  'cluster_id': 'run:$number',
  'candidate_number': number,
  'run_id': 'run',
  'model_fingerprint': 'encoder:checkpoint',
  'event_count': 5,
  'min_cluster_events': 5,
  'density_verified': status == 'clustered',
  'is_noise': status == 'noise',
  'status': status,
};

DetectionBox box(String id, int number, {String status = 'clustered'}) =>
    DetectionBox.fromJson({
      'species': 'Unknown',
      'bbox': [0.1, 0.1, 0.7, 0.7],
      'confidence': .3,
      'observation_id': 'dinov3:$id',
      'rejection_cluster': number < 0
          ? <String, dynamic>{}
          : cluster(number, status: status),
      'candidates': [
        {'name': 'Unknown', 'accepted': false, 'source': 'dinov3_ridge_within'},
      ],
    });

void main() {
  test(
    'cluster overlay names and colors are stable and preserve manual labels',
    () {
      final first = box('first', 1);
      final second = box('second', 2);
      final sameCluster = box('another-folder', 1);
      expect(detectionBoxLabel(first, 0), '#1 簇1 0.30');
      expect(detectionBoxLabel(second, 1), '#2 簇2 0.30');
      expect(detectionBoxColor(first), isNot(detectionBoxColor(second)));
      expect(detectionBoxColor(first), detectionBoxColor(sameCluster));
      expect(first.species, 'Unknown');
      final human = DetectionBox(
        species: '豹猫',
        bbox: first.bbox,
        feedbackStatus: 'confirmed',
        candidates: first.candidates,
        rejectionCluster: first.rejectionCluster,
      );
      expect(detectionBoxDisplayName(human), '豹猫');
      final accepted = DetectionBox(
        species: '岩羊',
        bbox: first.bbox,
        candidates: const [
          {'source': 'dinov3_ridge_within', 'accepted': true},
        ],
        rejectionCluster: first.rejectionCluster,
      );
      expect(detectionBoxDisplayName(accepted), '岩羊');
      for (final status in ['noise', 'failed']) {
        expect(
          detectionBoxDisplayName(box(status, 0, status: status)),
          'Unknown',
        );
      }
    },
  );

  test(
    'overlay hydrates saved raw metadata and drops stale pending clusters',
    () {
      final original = box('raw', -1);
      final item = DetectionItem(
        filename: 'a.jpg',
        path: 'a.jpg',
        fileType: 'jpg',
        detectionBoxes: [original],
        detectionData: {
          'sequence_completed': true,
          '检测框': [
            {
              'observation_id': original.observationId,
              'rejection_cluster': cluster(2),
            },
          ],
        },
      );
      final hydrated = detectionBoxWithDisplayMetadata(item, original, 0);
      expect(detectionBoxDisplayName(hydrated), '簇2');
      expect(original.rejectionCluster, isEmpty);
      final pending = DetectionItem(
        filename: 'a.jpg',
        path: 'a.jpg',
        fileType: 'jpg',
        detectionBoxes: [hydrated],
        detectionData: const {'sequence_pending': true},
      );
      expect(
        detectionBoxDisplayName(
          detectionBoxWithDisplayMetadata(pending, hydrated, 0),
        ),
        'Unknown',
      );
    },
  );

  test(
    'persisted metadata survives parsing and final-label reconstruction',
    () {
      final saved = cluster(2);
      final parsed = DetectionBox.fromJson({
        'species': '豹猫',
        'bbox': [0, 0, 1, 1],
        'rejection_cluster': saved,
        'candidates': [
          {'accepted': false, 'source': 'dinov3_ridge_within'},
        ],
      });
      expect(dinoFinalBox(parsed).species, 'Unknown');
      expect(dinoFinalBox(parsed).rejectionCluster, saved);
      expect(
        RejectionCluster.fromJson(cluster(0, status: 'failed')).isFailed,
        isTrue,
      );
      expect(
        RejectionCluster.fromJson(cluster(0, status: 'failed')).isNoise,
        isFalse,
      );
      expect(
        RejectionCluster.fromJson(cluster(0, status: 'noise')).isNoise,
        isTrue,
      );
    },
  );

  late Directory directory;
  late NeriApiClient api;
  late List<String> requests;
  setUp(() async {
    directory = await Directory.systemTemp.createTemp('neri_cluster_test_');
    requests = [];
    api = NeriApiClient(
      httpClient: MockClient((request) async {
        requests.add(request.url.path);
        return http.Response(
          '{}',
          200,
          headers: {'content-type': 'application/json'},
        );
      }),
    );
  });
  tearDown(() async {
    api.close();
    await directory.delete(recursive: true);
  });

  Future<DetectionItem> photo(
    String name,
    List<DetectionBox> boxes, {
    bool pending = false,
    String species = 'Unknown',
    bool validated = false,
  }) async {
    final file = File('${directory.path}/$name.png');
    file.writeAsBytesSync(
      base64Decode(
        'iVBORw0KGgoAAAANSUhEUgAAAAoAAAAKCAIAAAACUFjqAAAAFUlEQVR4nGP8//8/A27AhEduBEsDAKXjAxF9kqZqAAAAAElFTkSuQmCC',
      ),
    );
    return DetectionItem(
      filename: '$name.png',
      path: file.path,
      fileType: 'png',
      width: 10,
      height: 10,
      dateTaken: '2026-11-14T12:00:00Z',
      species: [species],
      validated: validated,
      detectionBoxes: boxes,
      detectionData: {
        '物种名称': species,
        'sequence_completed': !pending,
        'sequence_pending': pending,
      },
    );
  }

  Future<void> show(
    WidgetTester tester,
    List<DetectionItem> items, {
    ValidationTargets targets = const ValidationTargets(),
    bool autoGroup = false,
    int refresh = 0,
    String videoMode = 'fast',
    Size size = const Size(1600, 1200),
  }) async {
    tester.view.physicalSize = size;
    tester.view.devicePixelRatio = 1;
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: SpeciesValidationScreen(
            groupView: (
              status: GroupValidationStatus.all,
              order: SpeciesGroupOrder.standard,
              targets: targets,
            ),
            apiClient: api,
            classificationModelPath: 'model.neri.json',
            videoMode: videoMode,
            inputPath: directory.path,
            rootInputPath: directory.path,
            rootItems: items,
            exportFormatMode: 'ask',
            items: items,
            loading: false,
            refreshVersion: refresh,
            speciesTypes: const {},
            useCombinedConfidence: false,
            minFrameRatio: 0,
            autoGroup: autoGroup,
            collapseGroups: autoGroup,
            autoGroupDetectBurst: false,
            autoGroupBurstSize: 4,
            autoGroupGapSeconds: 1800,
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
      ),
    );
    for (var i = 0; i < 5; i++) {
      await tester.pump(const Duration(milliseconds: 50));
    }
  }

  for (final autoGroup in [false, true]) {
    testWidgets(
      'Part-Zoom combines labels and reviews a single cluster (autoGroup=$autoGroup)',
      (tester) async {
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);
        api = NeriApiClient(
          httpClient: MockClient((request) async {
            if (request.url.path.endsWith('/example')) {
              return http.Response.bytes(
                base64Decode(
                  'iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAAEklEQVR4nGNkaGCAAyYEEx8HABoEAIgBCl8RAAAAAElFTkSuQmCC',
                ),
                200,
              );
            }
            return http.Response('{}', 200);
          }),
        );
        final a = await photo('sample', [
          box('a', 1).withRejectionCluster({
            ...cluster(1),
            'review_unit': 'u1',
            'representative_rank': 1,
          }),
          box('b', 2).withRejectionCluster({
            ...cluster(2),
            'review_unit': 'u2',
            'representative_rank': 1,
          }),
        ]);
        await show(tester, [a], autoGroup: autoGroup);
        final tiles = find.descendant(
          of: find.byKey(const ValueKey('validation-species-list')),
          matching: find.byType(ListTile),
        );
        expect(
          tester
              .widgetList<ListTile>(tiles)
              .map((t) => (t.title! as Text).data),
          ['拒识（簇1）、拒识（簇2）'],
        );
        const second = ValidationTargets(clusters: {2});
        await show(tester, [a], autoGroup: autoGroup, targets: second);
        await tester.tap(find.text('拒识（簇2）').first);
        await tester.pump();
        await tester.tap(find.byTooltip('按簇审核'));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 350));
        expect(
          tester
              .widget<PartZoomReviewDialog>(find.byType(PartZoomReviewDialog))
              .frames
              .map((f) => f.unit),
          ['u2'],
        );
        await tester.tap(find.text('取消'));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 350));
        final corrected = await photo('sample', [
          DetectionBox(
            species: '豹猫',
            bbox: a.detectionBoxes.first.bbox,
            observationId: a.detectionBoxes.first.observationId,
            feedbackStatus: 'confirmed',
            candidates: a.detectionBoxes.first.candidates,
            rejectionCluster: a.detectionBoxes.first.rejectionCluster,
          ),
          a.detectionBoxes.last,
        ]);
        await show(tester, [corrected], autoGroup: autoGroup);
        expect(
          tester
              .widgetList<ListTile>(tiles)
              .map((t) => (t.title! as Text).data),
          ['豹猫（需人工校验）'],
        );
        await show(tester, [corrected], autoGroup: autoGroup, targets: second);
        await tester.tap(find.text('拒识（簇2）').first);
        await tester.pump();
        await tester.tap(find.byTooltip('按簇审核'));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 350));
        expect(
          tester
              .widget<PartZoomReviewDialog>(find.byType(PartZoomReviewDialog))
              .frames
              .map((f) => f.unit),
          ['u2'],
        );
        await tester.pumpWidget(const SizedBox.shrink());
      },
    );
  }

  testWidgets(
    'a multi-cluster photo has one category and is found by either cluster',
    (tester) async {
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      final a = await photo('a', [box('a1', 1)]);
      final b = await photo('b', [box('b2', 2)]);
      final c = await photo('c', [box('c1', 1), box('c2', 2)]);
      await show(tester, [a, b, c]);
      expect(find.text('拒识（簇1）'), findsOneWidget);
      expect(find.text('拒识（簇2）'), findsOneWidget);
      expect(find.byTooltip('确认簇物种并学习'), findsNothing);
      await tester.tap(find.text('拒识（簇1）'));
      await tester.pump();
      expect(find.text('b.png'), findsNothing);
      expect(find.text('a.png'), findsWidgets);
      expect(find.text('c.png'), findsNothing);
      expect(find.text('拒识（簇1）、拒识（簇2）'), findsOneWidget);
      await show(tester, [
        a,
        b,
        c,
      ], targets: const ValidationTargets(clusters: {1}));
      await tester.tap(find.text('拒识（簇1）'));
      await tester.pump();
      expect(find.text('c.png'), findsWidgets);
      await tester.tap(find.text('c.png').first);
      await tester.pump();
      final listCards = find.byWidgetPredicate(
        (widget) => widget is SelectableListCard,
      );
      final cardsBeforeTick = tester.widgetList(listCards).toList();
      expect(cardsBeforeTick, hasLength(2));
      final speciesList = find.byKey(const ValueKey('validation-species-list'));
      final heightBeforeTick = tester.getSize(speciesList).height;
      await tester.pump(const Duration(milliseconds: 80));
      expect(tester.getSize(speciesList).height, lessThan(heightBeforeTick));
      expect(tester.widgetList(listCards), orderedEquals(cardsBeforeTick));
      var viewer = tester.widget<DetectionMediaViewer>(
        find.byType(DetectionMediaViewer),
      );
      expect(viewer.item.path, c.path);
      expect(viewer.selectedObservationId, 'dinov3:c1');
      await show(tester, [
        a,
        b,
        c,
      ], targets: const ValidationTargets(clusters: {2}));
      await tester.tap(find.text('拒识（簇2）'));
      await tester.pump();
      expect(find.text('a.png'), findsNothing);
      await tester.tap(find.text('c.png').first);
      await tester.pump();
      viewer = tester.widget<DetectionMediaViewer>(
        find.byType(DetectionMediaViewer),
      );
      expect(viewer.selectedObservationId, 'dinov3:c2');
      expect(
        requests.where(
          (path) =>
              path.contains('rejection-clusters') ||
              path.endsWith('/feedback/cluster'),
        ),
        isEmpty,
      );
      expect(tester.takeException(), isNull);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'combined filters intersect species and cluster membership after corrections',
    (tester) async {
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      const fox = DetectionBox(
        species: '赤狐',
        bbox: [.05, .05, .25, .25],
        confidence: .9,
      );
      final mixed = await photo('mixed', [fox, box('mixed1', 1)]);
      final alone = await photo('alone', [box('only1', 1)]);
      final other = await photo('other', [fox, box('other10', 10)]);
      const targets = ValidationTargets(species: {'赤狐'}, clusters: {1});
      await show(tester, [mixed, alone, other], targets: targets);
      expect(find.text('拒识（簇1）'), findsOneWidget);
      expect(find.text('mixed.png'), findsWidgets);
      expect(find.text('alone.png'), findsNothing);
      expect(find.text('other.png'), findsNothing);
      final corrected = await photo('mixed', [fox]);
      await show(tester, [corrected, alone, other], targets: targets);
      expect(find.text('没有符合当前筛选条件的物种分组'), findsOneWidget);
      expect(find.byType(DetectionMediaViewer), findsNothing);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets('correcting one target removes only its old cluster membership', (
    tester,
  ) async {
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    final a = await photo('a', [box('a', 1)]);
    final c = await photo('c', [box('c1', 1), box('c2', 2)]);
    await show(tester, [a, c]);
    final corrected = await photo('c', [
      DetectionBox(
        species: '豹猫',
        bbox: c.detectionBoxes.first.bbox,
        observationId: 'dinov3:c1',
        feedbackStatus: 'confirmed',
        rejectionCluster: c.detectionBoxes.first.rejectionCluster,
        candidates: c.detectionBoxes.first.candidates,
      ),
      c.detectionBoxes.last,
    ]);
    await show(tester, [a, corrected]);
    await tester.tap(find.text('拒识（簇1）'));
    await tester.pump();
    expect(find.text('c.png'), findsNothing);
    expect(find.text('豹猫（需人工校验）'), findsOneWidget);
    await show(tester, [
      a,
      corrected,
    ], targets: const ValidationTargets(clusters: {2}));
    await tester.tap(find.text('拒识（簇2）'));
    await tester.pump();
    expect(find.text('c.png'), findsWidgets);
    expect(
      tester
          .widget<DetectionMediaViewer>(find.byType(DetectionMediaViewer))
          .selectedObservationId,
      'dinov3:c2',
    );
    expect(corrected.detectionBoxes.first.species, '豹猫');
    expect(tester.takeException(), isNull);
    await tester.pumpWidget(const SizedBox.shrink());
  });

  testWidgets(
    'automatic grouping keeps entire bursts in one combined cluster bucket',
    (tester) async {
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      final a = await photo('a', [box('a10', 10)]);
      final b = await photo('b', [box('b2', 2)]);
      final c = await photo('c', [box('c10', 10), box('c2', 2), box('c2b', 2)]);
      await show(tester, [a, b, c], autoGroup: true);
      final list = find.byKey(const ValueKey('validation-species-list'));
      final titles = tester
          .widgetList<ListTile>(
            find.descendant(of: list, matching: find.byType(ListTile)),
          )
          .map((tile) => (tile.title! as Text).data)
          .toList();
      expect(titles, ['拒识（簇2）、拒识（簇10）']);
      expect(find.text('1 组 / 3 个文件'), findsOneWidget);
      expect(find.byTooltip('确认簇物种并学习'), findsNothing);
      await tester.tap(find.byTooltip('展开分组'));
      await tester.pump();
      for (final name in ['a.png', 'b.png', 'c.png']) {
        expect(find.text(name), findsWidgets);
      }
      await tester.tap(find.text('c.png').first);
      await tester.pump();
      final viewer = tester.widget<DetectionMediaViewer>(
        find.byType(DetectionMediaViewer),
      );
      expect(viewer.visibleBoxes.length, 3);
      expect(viewer.visibleBoxes.map(detectionBoxDisplayName).toList(), [
        '簇10',
        '簇2',
        '簇2',
      ]);
      expect(
        viewer.visibleBoxes.every((box) => box.species == 'Unknown'),
        isTrue,
      );
      expect(
        requests.where(
          (path) =>
              path.contains('rejection-clusters') ||
              path.endsWith('/feedback/cluster'),
        ),
        isEmpty,
      );
      expect(tester.takeException(), isNull);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'large automatic grouping keeps combined buckets during preparation',
    (tester) async {
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      final items = <DetectionItem>[];
      for (var i = 0; i < 520; i++) {
        items.add(
          await photo('frame${i.toString().padLeft(4, '0')}', [
            box('frame$i', i % 2 + 1),
          ]),
        );
      }
      await show(tester, items, autoGroup: true);
      final list = find.byKey(const ValueKey('validation-species-list'));
      for (var i = 0; i < 100; i++) {
        if (find
            .descendant(of: list, matching: find.text('拒识（簇1）、拒识（簇2）'))
            .evaluate()
            .isNotEmpty) {
          break;
        }
        await tester.runAsync(
          () => Future<void>.delayed(const Duration(milliseconds: 10)),
        );
        await tester.pump(const Duration(milliseconds: 20));
      }
      final tiles = tester
          .widgetList<ListTile>(
            find.descendant(of: list, matching: find.byType(ListTile)),
          )
          .toList();
      expect(tiles.map((tile) => (tile.title! as Text).data), [
        '拒识（簇1）、拒识（簇2）',
      ]);
      expect((tiles.single.subtitle! as Text).data, '130 组 / 520 个文件');
      expect(tester.takeException(), isNull);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets('combined groups update when one target is manually corrected', (
    tester,
  ) async {
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    final a = await photo('a', [box('a', 1)]);
    final c = await photo('c', [box('c1', 1), box('c2', 2)]);
    await show(tester, [a, c], autoGroup: true);
    expect(find.text('拒识（簇1）、拒识（簇2）'), findsWidgets);
    final corrected = await photo('c', [
      DetectionBox(
        species: '豹猫',
        bbox: c.detectionBoxes.first.bbox,
        observationId: 'dinov3:c1',
        feedbackStatus: 'confirmed',
        candidates: c.detectionBoxes.first.candidates,
        rejectionCluster: c.detectionBoxes.first.rejectionCluster,
      ),
      c.detectionBoxes.last,
    ]);
    await show(tester, [a, corrected], autoGroup: true);
    final list = find.byKey(const ValueKey('validation-species-list'));
    final tiles = tester
        .widgetList<ListTile>(
          find.descendant(of: list, matching: find.byType(ListTile)),
        )
        .toList();
    expect(tiles.map((tile) => (tile.title! as Text).data), ['豹猫（需人工校验）']);
    expect(find.text('1 组 / 2 个文件'), findsOneWidget);
    expect(tester.takeException(), isNull);
    await tester.pumpWidget(const SizedBox.shrink());
  });

  testWidgets(
    'noise, failure, pending and historical unclustered states stay distinct',
    (tester) async {
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      await show(tester, [
        await photo('noise', [box('noise', 0, status: 'noise')]),
        await photo('failure', [box('failure', 0, status: 'failed')]),
        await photo('pending', [box('pending', -1)], pending: true),
        await photo('old', [box('old', -1)]),
      ]);
      for (final label in ['噪声', '拒识（聚类失败）', '拒识（待聚类）', '拒识（未聚类）']) {
        expect(find.text(label), findsOneWidget);
      }
      expect(tester.takeException(), isNull);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'skipped video does not add an undetected label to noise groups',
    (tester) async {
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      final noise = await photo('noise-group', [
        box('noise-group', 0, status: 'noise'),
      ]);
      final video = DetectionItem(
        filename: 'skipped.mp4',
        path: '${directory.path}/skipped.mp4',
        fileType: 'mp4',
        dateTaken: '2026-11-14T12:00:01Z',
      );
      await show(tester, [noise, video], autoGroup: true, videoMode: 'skip');
      final list = find.byKey(const ValueKey('validation-species-list'));
      expect(
        find.descendant(of: list, matching: find.text('噪声')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: list, matching: find.textContaining('未检测')),
        findsNothing,
      );
      expect(find.text('1 组 / 2 个文件'), findsOneWidget);
      expect(video.species, isEmpty);
      expect(video.detectionData, isEmpty);
      expect(tester.takeException(), isNull);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'metadata-only refresh updates membership and sorts cluster numbers numerically',
    (tester) async {
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      final a = await photo('a', [box('a', 10)]);
      final b = await photo('b', [box('b', 2)]);
      final noise = await photo('noise', [box('noise', 0, status: 'noise')]);
      final empty = await photo('empty', [], species: '空');
      final confirmed = await photo(
        'confirmed',
        [],
        species: '豹猫',
        validated: true,
      );
      await show(tester, [confirmed, noise, empty, a, b]);
      expect(
        tester.getTopLeft(find.text('拒识（簇2）')).dy,
        lessThan(tester.getTopLeft(find.text('拒识（簇10）')).dy),
      );
      final speciesList = find.byKey(const ValueKey('validation-species-list'));
      expect(
        tester
            .widgetList<ListTile>(
              find.descendant(of: speciesList, matching: find.byType(ListTile)),
            )
            .map((tile) => (tile.title! as Text).data)
            .toList(),
        ['拒识（簇2）', '拒识（簇10）', '噪声', '空', '豹猫'],
      );
      await show(tester, [
        await photo('a', [box('a', 3)]),
        b,
        noise,
        empty,
        confirmed,
      ]);
      expect(find.text('拒识（簇10）'), findsNothing);
      expect(find.text('拒识（簇3）'), findsOneWidget);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'different cluster combinations share one species category and filter by cluster',
    (tester) async {
      tester.view.physicalSize = const Size(1400, 1200);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      DetectionBox known(String name) => DetectionBox(
        species: name,
        bbox: const [10, 10, 40, 40],
        candidates: [
          {'name': name, 'confidence': 0.9, 'inference_recipe': 'standard'},
        ],
      );
      Future<DetectionItem> burst(
        String name,
        String time,
        List<DetectionBox> boxes,
      ) async {
        final base = await photo(name, boxes);
        return DetectionItem(
          filename: base.filename,
          path: base.path,
          fileType: base.fileType,
          species: base.species,
          confidence: base.confidence,
          detectionBoxes: base.detectionBoxes,
          validated: base.validated,
          modifiedAt: time,
          dateTaken: time,
          detectionData: base.detectionData,
        );
      }

      final b1 = await burst('b1', '2026-12-21T10:00:00', [
        known('中亚兔'),
        known('家羊'),
        box('b1a', 2),
        box('b1b', 111),
      ]);
      final b2 = await burst('b2', '2026-12-21T11:00:00', [
        known('中亚兔'),
        known('家羊'),
        box('b2a', 2),
        box('b2b', 116),
      ]);
      final b3 = await burst('b3', '2026-12-21T12:00:00', [
        known('中亚兔'),
        known('家羊'),
        box('b3a', 115),
        box('b3b', 122),
      ]);
      await show(
        tester,
        [b1, b2, b3],
        autoGroup: true,
        size: const Size(1600, 2000),
      );
      final list = find.byKey(const ValueKey('validation-species-list'));
      final titles = tester
          .widgetList<ListTile>(
            find.descendant(of: list, matching: find.byType(ListTile)),
          )
          .map((tile) => (tile.title! as Text).data ?? '')
          .toList();
      expect(titles, ['中亚兔、家羊（需人工校验）']);
      expect(find.text('3 组 / 3 个文件'), findsOneWidget);
      await show(
        tester,
        [b1, b2, b3],
        autoGroup: true,
        targets: const ValidationTargets(clusters: {2, 111, 115}),
      );
      expect(find.text('拒识（簇2）、拒识（簇111）'), findsOneWidget);
      expect(find.text('拒识（簇2）'), findsOneWidget);
      expect(find.text('拒识（簇115）'), findsOneWidget);
      expect(find.text('1 组 / 1 个文件'), findsNWidgets(3));
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );
}
