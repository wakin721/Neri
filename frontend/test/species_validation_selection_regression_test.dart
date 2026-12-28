import 'dart:async';
import 'dart:io';

import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:neri_flutter/src/api_client.dart';
import 'package:neri_flutter/src/models/job.dart';
import 'package:neri_flutter/src/screens/species_validation_screen.dart';
import 'package:neri_flutter/src/widgets/dino_feature_scatter.dart';
import 'package:neri_flutter/src/widgets/detection_media_viewer.dart';
import 'package:neri_flutter/src/widgets/selectable_list_card.dart';
import 'package:neri_flutter/src/widgets/validation_group_menu.dart';

import 'support/fake_validation_video_backend.dart';

void main() {
  late Directory tempDir;
  late NeriApiClient apiClient;

  setUp(() async {
    installFakeValidationVideoBackend();
    tempDir = await Directory.systemTemp.createTemp(
      'neri_selection_regression_',
    );
    apiClient = NeriApiClient(
      httpClient: MockClient(
        (_) async => http.Response(
          '{}',
          200,
          headers: const {'content-type': 'application/json; charset=utf-8'},
        ),
      ),
    );
  });

  tearDown(() async {
    apiClient.close();
    if (await tempDir.exists()) {
      await tempDir.delete(recursive: true);
    }
  });

  DetectionItem createPhoto(
    String name, {
    Directory? dir,
    String? dateTaken = '2026-11-10T12:00:00Z',
    String? modifiedAt = '2026-11-10T12:00:00Z',
    String species = '豹猫',
    List<DetectionBox> boxes = const [],
    bool? validated,
  }) {
    final targetDir = dir ?? tempDir;
    final file = File('${targetDir.path}/$name');
    final speciesList = species
        .split(',')
        .map((s) => s.trim())
        .where((s) => s.isNotEmpty)
        .toList();
    return DetectionItem(
      filename: name,
      path: file.path,
      fileType: name.toLowerCase().endsWith('.mov') ? 'mov' : 'jpg',
      dateTaken: dateTaken,
      modifiedAt: modifiedAt,
      width: 10,
      height: 10,
      species: speciesList,
      confidence: 0.95,
      detectionBoxes: boxes,
      detectionData: {'物种名称': species, if (validated == true) '最低置信度': '人工校验'},
      validated: validated,
    );
  }

  DetectionBox clusterBox(
    String id,
    int clusterNumber, {
    String species = '拒识/Unknown',
    bool confirmed = false,
  }) {
    return DetectionBox(
      species: species,
      bbox: const [0.1, 0.1, 0.4, 0.4],
      observationId: 'dinov3:$id',
      feedbackStatus: confirmed ? 'confirmed' : null,
      rejectionCluster: {
        'cluster_id': 'fp:$clusterNumber',
        'candidate_number': clusterNumber,
        'model_fingerprint': 'fp',
        'event_count': 8,
        'min_cluster_events': 5,
        'is_noise': false,
        'density_verified': true,
      },
      candidates: const [
        {'name': '豹猫', 'conf': 0.2},
      ],
    );
  }

  DetectionBox dinoKnownBox(String id, {bool confirmed = true}) {
    return DetectionBox(
      species: '中亚兔',
      bbox: const [0.1, 0.1, 0.4, 0.4],
      confidence: 0.9,
      observationId: 'dinov3:$id-known',
      feedbackStatus: confirmed ? 'confirmed' : null,
    );
  }

  DetectionBox dinoNoiseBox(String id, {bool confirmed = false}) {
    return DetectionBox(
      species: '拒识/Unknown',
      bbox: const [0.5, 0.5, 0.9, 0.9],
      confidence: 0.3,
      observationId: 'dinov3:$id-noise',
      feedbackStatus: confirmed ? 'confirmed' : null,
      rejectionCluster: const {
        'cluster_id': 'fp:noise',
        'candidate_number': 0,
        'model_fingerprint': 'fp',
        'event_count': 3,
        'min_cluster_events': 5,
        'is_noise': true,
        'status': 'noise',
      },
    );
  }

  DetectionItem dinoMixedPhoto(
    String name, {
    required String dateTaken,
    bool confirmKnown = true,
    bool confirmNoise = false,
  }) {
    return createPhoto(
      name,
      dateTaken: dateTaken,
      species: '中亚兔,拒识/Unknown',
      boxes: [
        dinoKnownBox(name, confirmed: confirmKnown),
        dinoNoiseBox(name, confirmed: confirmNoise),
      ],
    );
  }

  List<DetectionItem> screenshotMixedSpeciesItems() {
    const dogBox = DetectionBox(
      species: '家犬',
      bbox: [0.1, 0.1, 0.3, 0.3],
      confidence: 0.9,
    );
    const sheepBox = DetectionBox(
      species: '家羊',
      bbox: [0.2, 0.2, 0.4, 0.4],
      confidence: 0.9,
    );
    const unknownBox = DetectionBox(
      species: 'Unknown',
      bbox: [0.3, 0.3, 0.5, 0.5],
      confidence: 0.9,
    );
    return [
      createPhoto(
        'screenshot-1.jpg',
        species: '家犬,Unknown',
        boxes: const [dogBox, unknownBox],
      ),
      createPhoto(
        'screenshot-2.jpg',
        species: '家羊,家犬',
        boxes: const [sheepBox, dogBox],
      ),
      createPhoto(
        'screenshot-3.jpg',
        species: 'Unknown,家羊',
        boxes: const [unknownBox, sheepBox],
      ),
    ];
  }

  void configureView(WidgetTester tester) {
    tester.view.physicalSize = const Size(1600, 1400);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    addTearDown(() async {
      await tester.pumpWidget(const SizedBox.shrink());
      await tester.pump();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 10)),
      );
    });
  }

  Future<void> settleFrames(WidgetTester tester) async {
    await tester.pump();
    await tester.runAsync(
      () => Future<void>.delayed(const Duration(milliseconds: 10)),
    );
    await tester.pump(const Duration(milliseconds: 200));
  }

  Future<void> waitUntilPrepared(WidgetTester tester) async {
    for (var attempt = 0; attempt < 500; attempt++) {
      final blocked = find.byWidgetPredicate(
        (widget) =>
            widget is AbsorbPointer &&
            widget.key == const ValueKey('validation-directory-content') &&
            widget.absorbing,
      );
      if (blocked.evaluate().isEmpty) break;
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 10)),
      );
      await tester.pump(const Duration(milliseconds: 16));
    }
  }

  ListTile selectedBucketTile(WidgetTester tester) {
    final speciesList = find.byKey(const ValueKey('validation-species-list'));
    final tiles = tester.widgetList<ListTile>(
      find.descendant(of: speciesList, matching: find.byType(ListTile)),
    );
    return tiles.firstWhere((tile) => tile.selected);
  }

  String selectedBucketTitle(WidgetTester tester) =>
      (selectedBucketTile(tester).title! as Text).data!;

  List<String> bucketTitles(WidgetTester tester) {
    final speciesList = find.byKey(const ValueKey('validation-species-list'));
    return tester
        .widgetList<ListTile>(
          find.descendant(of: speciesList, matching: find.byType(ListTile)),
        )
        .map((tile) => (tile.title! as Text).data!)
        .toList();
  }

  bool isSelectedBucketValidated(WidgetTester tester) {
    final tile = selectedBucketTile(tester);
    final tooltip = tile.leading! as Tooltip;
    final icon = tooltip.child! as Icon;
    return icon.icon == Icons.check_circle_rounded;
  }

  String activeViewerPath(WidgetTester tester) => tester
      .widget<DetectionMediaViewer>(find.byType(DetectionMediaViewer))
      .item
      .path;

  Future<void> tapBucket(WidgetTester tester, String title) async {
    final speciesList = find.byKey(const ValueKey('validation-species-list'));
    await tester.tap(
      find.descendant(of: speciesList, matching: find.text(title)).first,
    );
    await settleFrames(tester);
  }

  List<String> selectedBucketTitles(WidgetTester tester) {
    final speciesList = find.byKey(const ValueKey('validation-species-list'));
    return tester
        .widgetList<ListTile>(
          find.descendant(of: speciesList, matching: find.byType(ListTile)),
        )
        .where((tile) => tile.selected)
        .map((tile) => (tile.title! as Text).data!)
        .toList();
  }

  Future<void> tapBucketWithModifier(
    WidgetTester tester,
    String title,
    LogicalKeyboardKey modifier,
  ) async {
    await tester.sendKeyDownEvent(modifier);
    try {
      await tapBucket(tester, title);
    } finally {
      await tester.sendKeyUpEvent(modifier);
    }
  }

  Future<void> rightClickBucket(WidgetTester tester, String title) async {
    final speciesList = find.byKey(const ValueKey('validation-species-list'));
    await tester.tap(
      find.descendant(of: speciesList, matching: find.text(title)).first,
      kind: PointerDeviceKind.mouse,
      buttons: kSecondaryMouseButton,
    );
    await tester.pumpAndSettle();
  }

  List<DetectionItem> independentSpeciesItems() {
    return [
      createPhoto(
        'cat-1.jpg',
        species: '豹猫',
        dateTaken: '2026-11-10T12:00:00Z',
      ),
      createPhoto(
        'cat-2.jpg',
        species: '豹猫',
        dateTaken: '2026-11-10T12:00:01Z',
      ),
      createPhoto(
        'boar-1.jpg',
        species: '野猪',
        dateTaken: '2026-11-10T12:00:02Z',
      ),
      createPhoto(
        'fox-1.jpg',
        species: '赤狐',
        dateTaken: '2026-11-10T12:00:03Z',
      ),
      createPhoto(
        'deer-1.jpg',
        species: '马鹿',
        dateTaken: '2026-11-10T12:00:04Z',
      ),
    ];
  }

  Future<List<String>> pumpIndependentSpeciesBuckets(
    WidgetTester tester, {
    GlobalKey<_RegressionHarnessState>? harnessKey,
  }) async {
    await tester.pumpWidget(
      _RegressionHarness(
        key: harnessKey,
        apiClient: apiClient,
        initialInputPath: tempDir.path,
        autoGroup: false,
        initialItems: independentSpeciesItems(),
      ),
    );
    await settleFrames(tester);
    final titles = bucketTitles(tester);
    expect(titles, hasLength(4));
    expect(titles.toSet(), {'豹猫', '野猪', '赤狐', '马鹿'});
    return titles;
  }

  testWidgets(
    'species buckets support Ctrl and Cmd multi-select, toggle cancellation, and plain single-select',
    (tester) async {
      configureView(tester);
      final titles = await pumpIndependentSpeciesBuckets(tester);
      expect(selectedBucketTitles(tester), [titles[0]]);

      await tapBucketWithModifier(
        tester,
        titles[1],
        LogicalKeyboardKey.controlLeft,
      );
      expect(selectedBucketTitles(tester).toSet(), {titles[0], titles[1]});
      expect(find.byKey(const ValueKey('species-batch-menu')), findsNothing);
      expect(find.textContaining('批量操作（'), findsNothing);

      await tapBucketWithModifier(
        tester,
        titles[2],
        LogicalKeyboardKey.controlLeft,
      );
      expect(selectedBucketTitles(tester).toSet(), {
        titles[0],
        titles[1],
        titles[2],
      });

      await tapBucketWithModifier(
        tester,
        titles[1],
        LogicalKeyboardKey.controlLeft,
      );
      expect(selectedBucketTitles(tester).toSet(), {titles[0], titles[2]});

      await tapBucketWithModifier(
        tester,
        titles[2],
        LogicalKeyboardKey.controlLeft,
      );
      expect(selectedBucketTitles(tester), [titles[0]]);

      await tapBucketWithModifier(
        tester,
        titles[3],
        LogicalKeyboardKey.metaLeft,
      );
      expect(selectedBucketTitles(tester).toSet(), {titles[0], titles[3]});

      await tapBucket(tester, titles[1]);
      expect(selectedBucketTitles(tester), [titles[1]]);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'species buckets Shift click selects the visible range and plain click restores single-select',
    (tester) async {
      configureView(tester);
      final titles = await pumpIndependentSpeciesBuckets(tester);

      await tapBucket(tester, titles[0]);
      await tapBucketWithModifier(
        tester,
        titles[2],
        LogicalKeyboardKey.shiftLeft,
      );
      expect(selectedBucketTitles(tester), titles.sublist(0, 3));

      await tapBucket(tester, titles[3]);
      expect(selectedBucketTitles(tester), [titles[3]]);

      await tapBucketWithModifier(
        tester,
        titles[1],
        LogicalKeyboardKey.shiftLeft,
      );
      expect(selectedBucketTitles(tester), titles.sublist(1));
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'select all species and Escape affect only the visible bucket selection',
    (tester) async {
      final titles = await pumpIndependentSpeciesBuckets(tester);
      await tapBucket(tester, titles[1]);
      await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
      try {
        await tester.sendKeyEvent(LogicalKeyboardKey.keyA);
      } finally {
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
      }
      await settleFrames(tester);
      expect(selectedBucketTitles(tester), titles);
      await tester.sendKeyEvent(LogicalKeyboardKey.escape);
      await settleFrames(tester);
      expect(selectedBucketTitles(tester), [titles[1]]);
      expect(find.byKey(const ValueKey('species-batch-menu')), findsNothing);
    },
  );

  testWidgets(
    'species batch menu marks only files from selected buckets through onMarkItems',
    (tester) async {
      configureView(tester);
      final harnessKey = GlobalKey<_RegressionHarnessState>();
      await pumpIndependentSpeciesBuckets(tester, harnessKey: harnessKey);

      await tapBucket(tester, '豹猫');
      await tapBucketWithModifier(tester, '赤狐', LogicalKeyboardKey.controlLeft);
      expect(selectedBucketTitles(tester).toSet(), {'豹猫', '赤狐'});

      await rightClickBucket(tester, '赤狐');
      expect(find.textContaining('合并审核（2 项 · 3 个文件）'), findsOneWidget);
      final markCorrect = find.text('批量标记为正确');
      expect(markCorrect, findsOneWidget);
      await tester.tap(markCorrect);
      await settleFrames(tester);

      expect(harnessKey.currentState!.marks, [('correct', null, null, 3)]);
      expect(
        {
          for (final item in harnessKey.currentState!._items)
            if (item.validated == true) item.filename,
        },
        {'cat-1.jpg', 'cat-2.jpg', 'fox-1.jpg'},
      );
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'species context menu clears multi-select without changing the active bucket',
    (tester) async {
      configureView(tester);
      final titles = await pumpIndependentSpeciesBuckets(tester);
      await tapBucket(tester, titles[0]);
      await tapBucketWithModifier(
        tester,
        titles[1],
        LogicalKeyboardKey.controlLeft,
      );
      await rightClickBucket(tester, titles[0]);
      await tester.tap(find.text('取消多选'));
      await tester.pumpAndSettle();
      expect(selectedBucketTitles(tester), [titles[1]]);
      expect(
        find.byKey(const ValueKey('species-combined-review')),
        findsNothing,
      );
    },
  );

  testWidgets(
    'bulk correct includes resolved partial files without allowing whole-file replacement',
    (tester) async {
      configureView(tester);
      final harnessKey = GlobalKey<_RegressionHarnessState>();
      await tester.pumpWidget(
        _RegressionHarness(
          key: harnessKey,
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          autoGroup: false,
          initialItems: [
            for (final species in ['家羊', '赤狐'])
              createPhoto(
                '$species.jpg',
                species: '$species,人员',
                boxes: [
                  DetectionBox(
                    species: species,
                    bbox: const [.1, .1, .4, .4],
                    feedbackStatus: 'confirmed',
                    accepted: false,
                    labelSource: 'scoped_review',
                  ),
                  const DetectionBox(
                    species: '人员',
                    bbox: [.6, .1, .9, .4],
                    accepted: true,
                    source: 'detector_category',
                  ),
                ],
              ),
          ],
        ),
      );
      await settleFrames(tester);
      final titles = bucketTitles(tester);
      expect(titles, hasLength(2));
      await tapBucket(tester, titles[0]);
      await tapBucketWithModifier(
        tester,
        titles[1],
        LogicalKeyboardKey.controlLeft,
      );
      await rightClickBucket(tester, titles[0]);
      expect(find.textContaining('2 个部分校验文件'), findsOneWidget);
      expect(find.text('批量标记为空'), findsNothing);
      await tester.tap(find.text('批量标记为正确'));
      await settleFrames(tester);
      expect(harnessKey.currentState!.marks, [('correct', null, null, 2)]);
    },
  );

  testWidgets(
    'a touch long press on an already selected species opens its batch menu',
    (tester) async {
      configureView(tester);
      final titles = await pumpIndependentSpeciesBuckets(tester);
      await tapBucket(tester, titles[0]);
      final row = find.descendant(
        of: find.byKey(const ValueKey('validation-species-list')),
        matching: find.text(titles[1]),
      );
      await tester.longPress(row);
      await settleFrames(tester);
      expect(selectedBucketTitles(tester), titles.take(2).toList());
      await tester.longPress(row);
      await settleFrames(tester);
      expect(
        find.byKey(const ValueKey('species-combined-review')),
        findsOneWidget,
      );
      expect(selectedBucketTitles(tester), titles.take(2).toList());
      await tester.tap(find.text('取消多选'));
      await settleFrames(tester);
      expect(selectedBucketTitles(tester), [titles[1]]);
    },
  );

  testWidgets(
    'right-clicking a selected species bucket opens the shared batch action for the selection',
    (tester) async {
      configureView(tester);
      final harnessKey = GlobalKey<_RegressionHarnessState>();
      await pumpIndependentSpeciesBuckets(tester, harnessKey: harnessKey);

      await tapBucket(tester, '野猪');
      await tapBucketWithModifier(tester, '马鹿', LogicalKeyboardKey.controlLeft);
      expect(selectedBucketTitles(tester).toSet(), {'野猪', '马鹿'});

      await rightClickBucket(tester, '野猪');
      expect(selectedBucketTitles(tester).toSet(), {'野猪', '马鹿'});
      final markCorrect = find.text('批量标记为正确');
      expect(markCorrect, findsOneWidget);
      await tester.tap(markCorrect);
      await settleFrames(tester);

      expect(harnessKey.currentState!.marks, [('correct', null, null, 2)]);
      expect(
        {
          for (final item in harnessKey.currentState!._items)
            if (item.validated == true) item.filename,
        },
        {'boar-1.jpg', 'deer-1.jpg'},
      );
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'pending filter keeps bursts intact and advances after completing a species',
    (tester) async {
      configureView(tester);
      final items = [
        createPhoto('a.jpg', validated: true),
        createPhoto('b.jpg'),
        createPhoto('c.jpg', species: '野猪'),
        createPhoto('d.jpg', species: '野猪'),
        createPhoto('e.jpg', species: '赤狐', validated: true),
      ];
      await tester.pumpWidget(
        _RegressionHarness(
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: items,
          burstSize: 2,
          groupView: (
            status: GroupValidationStatus.pending,
            order: SpeciesGroupOrder.nameAscending,
            targets: const ValidationTargets(),
          ),
        ),
      );
      await settleFrames(tester);
      await tapBucket(tester, '豹猫');
      expect(selectedBucketTitle(tester), '豹猫');
      expect(find.text('豹猫 · 2 个文件'), findsOneWidget);
      await tester.tap(find.text('正确').first);
      await settleFrames(tester);
      expect(selectedBucketTitle(tester), '野猪');
      expect(activeViewerPath(tester), items[2].path);
      await tester.tap(find.text('正确').first);
      await settleFrames(tester);
      expect(find.text('没有符合「未校验」的物种分组'), findsOneWidget);
      expect(find.byType(DetectionMediaViewer), findsNothing);
      expect(find.byIcon(Icons.undo_rounded), findsOneWidget);
    },
  );

  testWidgets(
    'auto group completes from confirmed valid boxes despite empty media',
    (tester) async {
      configureView(tester);
      final key = GlobalKey<_RegressionHarnessState>();
      final photo = createPhoto(
        'valid.jpg',
        dateTaken: '2026-11-10T12:00:00Z',
        species: '中亚兔',
        boxes: const [
          DetectionBox(
            species: '中亚兔',
            bbox: [0.1, 0.1, 0.4, 0.4],
            confidence: 0.9,
            observationId: 'group-valid-box',
          ),
        ],
      );
      final emptyPhoto = createPhoto(
        'empty.jpg',
        dateTaken: '2026-11-10T12:00:01Z',
        species: '空',
      );
      final allFramesVideo = DetectionItem(
        filename: 'all.mov',
        path: '${tempDir.path}/all.mov',
        fileType: 'mov',
        dateTaken: '2026-11-10T12:00:02Z',
        width: 10,
        height: 10,
        species: const ['空'],
        detectionData: const {
          '物种名称': '空',
          'video_mode': 'all',
          'sequence_completed': true,
        },
      );
      final sampledVideo = DetectionItem(
        filename: 'sampled.mov',
        path: '${tempDir.path}/sampled.mov',
        fileType: 'mov',
        dateTaken: '2026-11-10T12:00:03Z',
        width: 10,
        height: 10,
        species: const ['空'],
        detectionData: const {
          '物种名称': '空',
          'video_mode': 'fast',
          'sequence_completed': true,
          'sequence_status': 'complete',
          'total_frames': 3,
          'total_frames_processed': 3,
          'sampled_frames': [0, 1, 2],
          '检测框': <dynamic>[],
        },
      );
      await tester.pumpWidget(
        _RegressionHarness(
          key: key,
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [photo, emptyPhoto, allFramesVideo, sampledVideo],
          burstSize: 4,
        ),
      );
      await settleFrames(tester);

      expect(bucketTitles(tester), ['中亚兔']);
      expect(isSelectedBucketValidated(tester), isFalse);
      expect(find.text('中亚兔 · 4 个文件'), findsOneWidget);

      final confirmedPhoto = createPhoto(
        'valid.jpg',
        dateTaken: '2026-11-10T12:00:00Z',
        species: '中亚兔',
        boxes: const [
          DetectionBox(
            species: '中亚兔',
            bbox: [0.1, 0.1, 0.4, 0.4],
            confidence: 0.9,
            observationId: 'group-valid-box',
            feedbackStatus: 'confirmed',
          ),
        ],
      );
      key.currentState!.updateItems([
        confirmedPhoto,
        emptyPhoto,
        allFramesVideo,
        sampledVideo,
      ]);
      await settleFrames(tester);

      expect(bucketTitles(tester), ['中亚兔']);
      expect(isSelectedBucketValidated(tester), isTrue);
      expect(key.currentState!._items[1], same(emptyPhoto));
      expect(key.currentState!._items[2], same(allFramesVideo));
      expect(key.currentState!._items[3], same(sampledVideo));
    },
  );

  testWidgets(
    'all-boxless auto group waits for whole-group manual empty confirmation',
    (tester) async {
      configureView(tester);
      final key = GlobalKey<_RegressionHarnessState>();
      final emptyPhoto = createPhoto(
        'empty-2.jpg',
        dateTaken: '2026-11-10T12:01:00Z',
        species: '空',
      );
      final emptyVideo = DetectionItem(
        filename: 'empty-2.mov',
        path: '${tempDir.path}/empty-2.mov',
        fileType: 'mov',
        dateTaken: '2026-11-10T12:01:01Z',
        width: 10,
        height: 10,
        species: const ['空'],
        detectionData: const {
          '物种名称': '空',
          'video_mode': 'all',
          'sequence_completed': true,
        },
      );
      await tester.pumpWidget(
        _RegressionHarness(
          key: key,
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [emptyPhoto, emptyVideo],
          burstSize: 2,
        ),
      );
      await settleFrames(tester);

      expect(bucketTitles(tester), ['空']);
      expect(isSelectedBucketValidated(tester), isFalse);

      final confirmedPhoto = createPhoto(
        'empty-2.jpg',
        dateTaken: '2026-11-10T12:01:00Z',
        species: '空',
        validated: true,
      );
      key.currentState!.updateItems([confirmedPhoto, emptyVideo]);
      await settleFrames(tester);
      expect(isSelectedBucketValidated(tester), isFalse);

      final confirmedVideo = DetectionItem(
        filename: 'empty-2.mov',
        path: '${tempDir.path}/empty-2.mov',
        fileType: 'mov',
        dateTaken: '2026-11-10T12:01:01Z',
        width: 10,
        height: 10,
        species: const ['空'],
        detectionData: const {
          '物种名称': '空',
          'video_mode': 'all',
          'sequence_completed': true,
          '最低置信度': '人工校验',
        },
        validated: true,
      );
      key.currentState!.updateItems([confirmedPhoto, confirmedVideo]);
      await settleFrames(tester);

      expect(bucketTitles(tester), ['空']);
      expect(isSelectedBucketValidated(tester), isTrue);
    },
  );

  testWidgets(
    'partial boxes, review flags and errors keep the group incomplete',
    (tester) async {
      configureView(tester);
      final key = GlobalKey<_RegressionHarnessState>();
      const confirmedBox = DetectionBox(
        species: '豹猫',
        bbox: [0.1, 0.1, 0.4, 0.4],
        confidence: 0.9,
        observationId: 'partial-confirmed',
        feedbackStatus: 'confirmed',
      );
      const pendingBox = DetectionBox(
        species: '豹猫',
        bbox: [0.5, 0.5, 0.9, 0.9],
        confidence: 0.8,
        observationId: 'partial-pending',
      );
      const resolvedPendingBox = DetectionBox(
        species: '豹猫',
        bbox: [0.5, 0.5, 0.9, 0.9],
        confidence: 0.8,
        observationId: 'partial-pending',
        feedbackStatus: 'confirmed',
      );
      final emptyPhoto = createPhoto(
        'partial-empty.jpg',
        dateTaken: '2026-11-10T12:02:01Z',
        species: '空',
      );
      DetectionItem photo({
        required List<DetectionBox> boxes,
        Map<String, dynamic> extraData = const {},
        String? error,
      }) {
        final base = createPhoto(
          'partial.jpg',
          dateTaken: '2026-11-10T12:02:00Z',
          species: '豹猫',
          boxes: boxes,
        );
        return DetectionItem(
          filename: base.filename,
          path: base.path,
          fileType: base.fileType,
          dateTaken: base.dateTaken,
          modifiedAt: base.modifiedAt,
          width: base.width,
          height: base.height,
          species: base.species,
          confidence: base.confidence,
          detectionBoxes: base.detectionBoxes,
          detectionData: {...base.detectionData, ...extraData},
          error: error,
          validated: base.validated,
        );
      }

      await tester.pumpWidget(
        _RegressionHarness(
          key: key,
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [
            photo(boxes: const [confirmedBox, pendingBox]),
            emptyPhoto,
          ],
          burstSize: 2,
        ),
      );
      await settleFrames(tester);
      expect(bucketTitles(tester), ['豹猫']);
      expect(isSelectedBucketValidated(tester), isFalse);

      // The current display threshold hides this second species, but its
      // target still needs a decision before the burst can be complete.
      key.currentState!.updateItems([
        photo(
          boxes: const [
            confirmedBox,
            DetectionBox(
              species: '赤狐',
              bbox: [0.5, 0.5, 0.9, 0.9],
              confidence: 0.01,
              observationId: 'hidden-pending',
            ),
          ],
        ),
        emptyPhoto,
      ]);
      await settleFrames(tester);
      expect(isSelectedBucketValidated(tester), isFalse);

      key.currentState!.updateItems([
        photo(boxes: const [confirmedBox, resolvedPendingBox]),
        emptyPhoto,
      ]);
      await settleFrames(tester);
      expect(isSelectedBucketValidated(tester), isTrue);

      for (final kind in const ['risk', 'conflict']) {
        key.currentState!.updateItems([
          photo(
            boxes: const [confirmedBox, resolvedPendingBox],
            extraData: {
              'annotation_review': {'kind': kind, 'reason': '需要复核'},
            },
          ),
          emptyPhoto,
        ]);
        await settleFrames(tester);
        expect(isSelectedBucketValidated(tester), isFalse, reason: kind);
      }

      key.currentState!.updateItems([
        photo(
          boxes: const [confirmedBox, resolvedPendingBox],
          error: 'decode failed',
        ),
        emptyPhoto,
      ]);
      await settleFrames(tester);
      expect(isSelectedBucketValidated(tester), isFalse);
    },
  );

  testWidgets(
    'historical whole-image, per-box and empty-box confirmations stay complete',
    (tester) async {
      configureView(tester);
      DetectionItem grouped(
        String name,
        String dateTaken, {
        bool? validated,
        List<DetectionBox> boxes = const [],
        Map<String, dynamic> data = const {},
      }) {
        return DetectionItem(
          filename: name,
          path: '${tempDir.path}/$name',
          fileType: 'jpg',
          dateTaken: dateTaken,
          width: 10,
          height: 10,
          species: const ['豹猫'],
          confidence: 0.95,
          detectionBoxes: boxes,
          detectionData: {'物种名称': '豹猫', ...data},
          validated: validated,
        );
      }

      final wholeImage = grouped(
        'whole.jpg',
        '2026-11-10T12:03:00Z',
        validated: true,
        boxes: const [
          DetectionBox(
            species: '豹猫',
            bbox: [0.1, 0.1, 0.4, 0.4],
            confidence: 0.9,
            observationId: 'whole-unconfirmed',
          ),
        ],
        data: const {'最低置信度': '人工校验'},
      );
      final perBox = grouped(
        'per-box.jpg',
        '2026-11-10T12:03:01Z',
        validated: false,
        boxes: const [
          DetectionBox(
            species: '豹猫',
            bbox: [0.1, 0.1, 0.4, 0.4],
            confidence: 0.9,
            observationId: 'per-box-confirmed',
            feedbackStatus: 'confirmed',
          ),
          DetectionBox(
            species: '空',
            bbox: [0.5, 0.5, 0.9, 0.9],
            confidence: 0.8,
            observationId: 'per-box-empty',
            feedbackStatus: 'confirmed',
          ),
        ],
      );
      final emptyBox = grouped(
        'empty-box.jpg',
        '2026-11-10T12:03:02Z',
        validated: false,
        boxes: const [
          DetectionBox(
            species: '空',
            bbox: [0.2, 0.2, 0.7, 0.7],
            confidence: 0.7,
            observationId: 'empty-box-confirmed',
            feedbackStatus: 'confirmed',
          ),
        ],
      );

      await tester.pumpWidget(
        _RegressionHarness(
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [wholeImage, perBox, emptyBox],
          burstSize: 4,
        ),
      );
      await settleFrames(tester);

      expect(bucketTitles(tester), ['豹猫']);
      expect(isSelectedBucketValidated(tester), isTrue);
    },
  );

  testWidgets(
    'boxed rejection clusters require every valid box to be confirmed',
    (tester) async {
      configureView(tester);
      final key = GlobalKey<_RegressionHarnessState>();
      final unconfirmed = createPhoto(
        'cluster-pair.jpg',
        dateTaken: '2026-11-10T12:04:00Z',
        species: '拒识/Unknown',
        boxes: [clusterBox('cluster-2', 2), clusterBox('cluster-5', 5)],
      );
      await tester.pumpWidget(
        _RegressionHarness(
          key: key,
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [unconfirmed],
          autoGroup: false,
        ),
      );
      await settleFrames(tester);

      expect(selectedBucketTitle(tester), '拒识（簇2）、拒识（簇5）');
      expect(isSelectedBucketValidated(tester), isFalse);

      final oneConfirmed = createPhoto(
        'cluster-pair.jpg',
        dateTaken: '2026-11-10T12:04:00Z',
        species: '拒识/Unknown',
        boxes: [
          clusterBox('cluster-2', 2, confirmed: true),
          clusterBox('cluster-5', 5),
        ],
      );
      key.currentState!.updateItems([oneConfirmed]);
      await settleFrames(tester);
      expect(selectedBucketTitle(tester), '拒识（簇2）、拒识（簇5）');
      expect(isSelectedBucketValidated(tester), isFalse);

      final allConfirmed = createPhoto(
        'cluster-pair.jpg',
        dateTaken: '2026-11-10T12:04:00Z',
        species: '拒识/Unknown',
        boxes: [
          clusterBox('cluster-2', 2, confirmed: true),
          clusterBox('cluster-5', 5, confirmed: true),
        ],
      );
      key.currentState!.updateItems([allConfirmed]);
      await settleFrames(tester);
      expect(selectedBucketTitle(tester), '拒识（簇2）、拒识（簇5）');
      expect(isSelectedBucketValidated(tester), isTrue);
    },
  );

  testWidgets('skipped videos stay outside group completion', (tester) async {
    configureView(tester);
    final photo = createPhoto(
      'known.jpg',
      dateTaken: '2026-11-10T12:05:00Z',
      species: '豹猫',
      boxes: const [
        DetectionBox(
          species: '豹猫',
          bbox: [0.1, 0.1, 0.4, 0.4],
          confidence: 0.9,
          observationId: 'skipped-group-known',
          feedbackStatus: 'confirmed',
        ),
      ],
    );
    final skippedVideo = DetectionItem(
      filename: 'skipped.mp4',
      path: '${tempDir.path}/skipped.mp4',
      fileType: 'mp4',
      dateTaken: '2026-11-10T12:05:01Z',
      width: 10,
      height: 10,
    );
    await tester.pumpWidget(
      _RegressionHarness(
        apiClient: apiClient,
        initialInputPath: tempDir.path,
        initialItems: [photo, skippedVideo],
        burstSize: 2,
        videoMode: 'skip',
      ),
    );
    await settleFrames(tester);

    expect(bucketTitles(tester), ['豹猫']);
    expect(isSelectedBucketValidated(tester), isTrue);
  });

  testWidgets(
    'species click hydrates details without replacing the bucket list',
    (tester) async {
      configureView(tester);
      final boar = createPhoto(
        'boar.jpg',
        species: '野猪',
        dateTaken: '2026-11-10T14:00:00Z',
      );
      final items = [
        for (var i = 0; i < 23309; i++) createPhoto('cat-$i.jpg'),
        boar,
      ];
      await tester.pumpWidget(
        _RegressionHarness(
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: items,
          burstSize: 3,
          hydrateMetadata: true,
          onLoadMetadataAsync: (item, update) async {
            if (item.path != boar.path) return;
            update(
              DetectionItem(
                filename: item.filename,
                path: item.path,
                fileType: item.fileType,
                dateTaken: '2025-01-01T01:00:00Z',
                width: 1920,
                detectionData: const {
                  'capture_time': {'source': 'exif'},
                },
              ),
            );
          },
        ),
      );
      await waitUntilPrepared(tester);
      await settleFrames(tester);
      List<Object?> buckets() => tester
          .widget<SelectableListCard>(
            find.byKey(const ValueKey('validation-species-list')),
          )
          .items;
      final before = buckets();
      await tapBucket(tester, '野猪');
      expect(buckets(), same(before));
      final viewer = tester.widget<DetectionMediaViewer>(
        find.byType(DetectionMediaViewer),
      );
      expect(viewer.item.width, 1920);
      expect(viewer.item.groupingTime, boar.groupingTime);
      expect(selectedBucketTitle(tester), '野猪');
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'details during preparation and after failed lookup never restart clustering',
    (tester) async {
      configureView(tester);
      final pending = Completer<http.Response>();
      var requests = 0;
      final api = NeriApiClient(
        httpClient: MockClient((_) async {
          requests++;
          return pending.future;
        }),
      );
      addTearDown(api.close);
      final key = GlobalKey<_RegressionHarnessState>();
      final cat = createPhoto('cat.jpg');
      final unknown = createPhoto(
        'unknown.jpg',
        species: '拒识/Unknown',
        boxes: const [
          DetectionBox(
            species: '拒识/Unknown',
            confidence: 0.9,
            bbox: [0.1, 0.1, 0.5, 0.5],
            observationId: 'legacy-observation',
          ),
        ],
      );
      await tester.pumpWidget(
        _RegressionHarness(
          key: key,
          apiClient: api,
          initialInputPath: tempDir.path,
          initialItems: [cat, unknown],
          classificationModelPath: 'model.neri.json',
          burstSize: 1,
          hydrateMetadata: true,
          onLoadMetadataAsync: (item, update) async {
            if (item.path == unknown.path) update(unknown);
          },
        ),
      );
      for (var i = 0; i < 20 && requests == 0; i++) {
        await tester.pump(const Duration(milliseconds: 16));
      }
      expect(requests, 1);
      final details = cat.mergePreviewMetadata(
        DetectionItem(
          filename: cat.filename,
          path: cat.path,
          fileType: cat.fileType,
          width: 800,
        ),
      );
      key.currentState!.updateItems([details, unknown]);
      await settleFrames(tester);
      pending.complete(http.Response('{}', 503));
      await waitUntilPrepared(tester);
      await settleFrames(tester);
      expect(requests, 1);
      expect(
        tester
            .widget<DetectionMediaViewer>(find.byType(DetectionMediaViewer))
            .item
            .width,
        800,
      );
      await tapBucket(tester, '拒识（簇信息未加载）');
      await waitUntilPrepared(tester);
      expect(requests, 1);
      expect(activeViewerPath(tester), unknown.path);
      expect(tester.takeException(), isNull);
    },
  );

  test('validation filter settings round-trip and tolerate stale values', () {
    const view = (
      status: GroupValidationStatus.manualReview,
      order: SpeciesGroupOrder.mostFiles,
      targets: ValidationTargets(species: {'家牛', '豹猫'}, clusters: {3, 9}),
    );
    const boxes = (selected: '豹猫', thresholds: {'global': 0.4, '豹猫': 0.6});
    final (restored, filters) = decodeValidationFilters(
      encodeValidationFilters(view, boxes),
    );
    expect(restored.status, view.status);
    expect(restored.order, view.order);
    expect(restored.targets.species, view.targets.species);
    expect(restored.targets.clusters, view.targets.clusters);
    expect(filters.selected, boxes.selected);
    expect(filters.thresholds, boxes.thresholds);
    final (fallback, defaults) = decodeValidationFilters({
      'order': 'obsolete',
      'status': null,
      'species': [null, ' '],
      'clusters': [-1, '2'],
      'thresholds': {'global': 1.2, '豹猫': '0.7'},
    });
    expect(fallback, defaultValidationGroupView);
    expect(defaults.thresholds, defaultValidationBoxFilters.thresholds);
  });

  testWidgets('manual review isolates flagged bursts and drops resolved ones', (
    tester,
  ) async {
    configureView(tester);
    final key = GlobalKey<_RegressionHarnessState>();
    final ordinary = [
      for (var i = 1; i <= 3; i++)
        createPhoto(
          '$i.jpg',
          species: '中亚兔',
          boxes: [dinoKnownBox('$i', confirmed: false)],
        ),
    ];
    await tester.pumpWidget(
      _RegressionHarness(
        key: key,
        apiClient: apiClient,
        initialInputPath: tempDir.path,
        burstSize: 2,
        groupView: const (
          status: GroupValidationStatus.manualReview,
          order: SpeciesGroupOrder.standard,
          targets: ValidationTargets(species: {'中亚兔'}),
        ),
        initialItems: [
          ...ordinary,
          createPhoto('4.jpg', species: 'Unknown', boxes: [dinoNoiseBox('4')]),
        ],
      ),
    );
    await settleFrames(tester);
    expect(bucketTitles(tester), ['中亚兔（需人工校验）']);
    expect((selectedBucketTile(tester).subtitle! as Text).data, '1 组 / 2 个文件');
    key.currentState!.updateItems([
      ...ordinary,
      createPhoto('4.jpg', species: '中亚兔', boxes: [dinoKnownBox('4')]),
    ]);
    await settleFrames(tester);
    expect(find.text('没有符合当前筛选条件的物种分组'), findsOneWidget);
    expect(find.byType(DetectionMediaViewer), findsNothing);
  });

  testWidgets(
    'clean and mixed bursts use one bucket each under one species filter',
    (tester) async {
      configureView(tester);
      await tester.pumpWidget(
        _RegressionHarness(
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          burstSize: 2,
          groupView: const (
            status: GroupValidationStatus.pending,
            order: SpeciesGroupOrder.standard,
            targets: ValidationTargets(species: {'中亚兔'}),
          ),
          initialItems: [
            for (final i in [1, 2, 3])
              createPhoto(
                '$i.jpg',
                species: '中亚兔',
                boxes: [dinoKnownBox('$i', confirmed: false)],
              ),
            createPhoto(
              '4.jpg',
              species: 'Unknown',
              boxes: [dinoNoiseBox('4')],
            ),
          ],
        ),
      );
      await settleFrames(tester);
      expect(bucketTitles(tester), ['中亚兔', '中亚兔（需人工校验）']);
      expect(selectedBucketTitle(tester), '中亚兔');
      expect(isSelectedBucketValidated(tester), isFalse);
      expect(
        (selectedBucketTile(tester).subtitle! as Text).data,
        '1 组 / 2 个文件',
      );
      await tapBucket(tester, '中亚兔（需人工校验）');
      expect(
        (selectedBucketTile(tester).subtitle! as Text).data,
        '1 组 / 2 个文件',
      );
      expect(find.text('噪声'), findsNothing);
    },
  );

  Future<void> chooseAllBoxes(WidgetTester tester) async {
    await tester.tap(find.byKey(const ValueKey('quick-mark-scope')));
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const ValueKey('quick-scope-all')));
    await tester.pumpAndSettle();
  }

  for (final batch in [false, true]) {
    testWidgets(
      'one species click submits all boxes without a shared count (batch=$batch)',
      (tester) async {
        configureView(tester);
        final key = GlobalKey<_RegressionHarnessState>();
        await tester.pumpWidget(
          _RegressionHarness(
            key: key,
            apiClient: apiClient,
            initialInputPath: tempDir.path,
            quickMarkSpecies: const ['家牛'],
            initialItems: [
              createPhoto(
                '1.jpg',
                boxes: [dinoKnownBox('1', confirmed: false), dinoNoiseBox('1')],
              ),
              if (batch)
                createPhoto(
                  '2.jpg',
                  boxes: [dinoKnownBox('2', confirmed: false)],
                ),
            ],
          ),
        );
        await settleFrames(tester);
        expect(find.text('仅拒识 ×1'), findsOneWidget);
        await chooseAllBoxes(tester);
        expect(find.text(batch ? '逐图计数' : '全框 ×2'), findsOneWidget);
        await tester.tap(find.byKey(const ValueKey('species-家牛')));
        await settleFrames(tester);
        expect(key.currentState!.marks, [
          ('label_all_boxes', '家牛', null, batch ? 2 : 1),
        ]);
        expect(tester.takeException(), isNull);
      },
    );
  }

  for (final batch in [false, true]) {
    testWidgets(
      'other annotation inherits the active box count (batch=$batch)',
      (tester) async {
        configureView(tester);
        final key = GlobalKey<_RegressionHarnessState>();
        await tester.pumpWidget(
          _RegressionHarness(
            key: key,
            apiClient: apiClient,
            initialInputPath: tempDir.path,
            initialItems: [
              createPhoto(
                '1.jpg',
                species: '环颈雉,Unknown',
                boxes: [dinoKnownBox('1', confirmed: false), dinoNoiseBox('1')],
              ),
              if (batch) createPhoto('2.jpg', boxes: [dinoKnownBox('2')]),
            ],
          ),
        );
        await settleFrames(tester);
        await chooseAllBoxes(tester);
        await tester.tap(find.text('其他'));
        await tester.pumpAndSettle();
        final field = find.byKey(const ValueKey('other-species-count'));
        final mode = batch ? '逐图计数' : '全框 ×2';
        expect(tester.widget<TextField>(field).controller!.text, mode);
        final name = find.widgetWithText(TextField, '物种名称（多种用逗号分隔）');
        await tester.enterText(name, '豹猫,野猪');
        await tester.tap(find.widgetWithText(FilledButton, '确定'));
        await tester.pumpAndSettle();
        expect(key.currentState!.marks, isEmpty);
        expect(find.textContaining('自动计数需要一个明确物种'), findsOneWidget);
        await tester.enterText(name, '环颈雉');
        await tester.pumpAndSettle();
        expect(tester.widget<TextField>(field).controller!.text, mode);
        await tester.tap(find.widgetWithText(FilledButton, '确定'));
        await tester.pumpAndSettle();
        expect(key.currentState!.marks, [
          ('label_all_boxes', '环颈雉', null, batch ? 2 : 1),
        ]);
      },
    );
  }

  testWidgets(
    'other annotation allows manual quantities and restoring all boxes',
    (tester) async {
      configureView(tester);
      final key = GlobalKey<_RegressionHarnessState>();
      await tester.pumpWidget(
        _RegressionHarness(
          key: key,
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [
            createPhoto('1.jpg', boxes: [dinoKnownBox('1')]),
          ],
        ),
      );
      await settleFrames(tester);
      await tester.tap(find.text('其他'));
      await tester.pumpAndSettle();
      final field = find.byKey(const ValueKey('other-species-count'));
      await tester.tap(field);
      await tester.pumpAndSettle();
      expect(tester.widget<TextField>(field).readOnly, isFalse);
      await tester.tap(find.byTooltip('恢复全框 ×1'));
      await tester.pumpAndSettle();
      expect(tester.widget<TextField>(field).controller!.text, '全框 ×1');
      await tester.tap(find.byTooltip('手动填写数量'));
      await tester.pumpAndSettle();
      await tester.enterText(
        find.widgetWithText(TextField, '物种名称（多种用逗号分隔）'),
        '豹猫,野猪',
      );
      await tester.enterText(field, '2,3');
      await tester.tap(find.widgetWithText(FilledButton, '确定'));
      await tester.pumpAndSettle();
      expect(key.currentState!.marks, [('update', '豹猫,野猪', '2,3', 1)]);
    },
  );

  for (final emptyFirst in [true, false]) {
    testWidgets(
      'mixed selection skips the uncountable file (emptyFirst=$emptyFirst)',
      (tester) async {
        configureView(tester);
        final key = GlobalKey<_RegressionHarnessState>();
        final empty = createPhoto('01.jpg', species: '中亚兔');
        final counted = createPhoto(
          '02.jpg',
          species: '中亚兔',
          boxes: [
            dinoKnownBox('2a', confirmed: false),
            dinoKnownBox('2b', confirmed: false),
          ],
        );
        await tester.pumpWidget(
          _RegressionHarness(
            key: key,
            apiClient: apiClient,
            initialInputPath: tempDir.path,
            autoGroup: false,
            initialItems: [empty, counted],
            quickMarkSpecies: const ['中亚兔'],
          ),
        );
        await settleFrames(tester);
        await tester.tap(
          find.text(emptyFirst ? empty.filename : counted.filename).first,
        );
        await settleFrames(tester);
        expect(find.text('全框 ×2'), emptyFirst ? findsNothing : findsOneWidget);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
        await tester.tap(
          find.text(emptyFirst ? counted.filename : empty.filename).first,
        );
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
        await settleFrames(tester);
        expect(find.text('逐图计数'), findsOneWidget);
        await tester.tap(find.text('其他'));
        await tester.pumpAndSettle();
        final countField = find.byKey(const ValueKey('other-species-count'));
        expect(tester.widget<TextField>(countField).controller!.text, '逐图计数');
        await tester.tap(find.widgetWithText(TextButton, '取消'));
        await tester.pumpAndSettle();
        expect(key.currentState!.marks, isEmpty);
        await tester.tap(find.byKey(const ValueKey('species-中亚兔')));
        await settleFrames(tester);
        expect(key.currentState!.marks, [('label_all_boxes', '中亚兔', null, 1)]);
        expect(key.currentState!._items.first, same(empty));
        expect(key.currentState!._items.last.validated, isTrue);
        expect(find.textContaining('跳过 1 个无有效框文件'), findsOneWidget);
        await tester.tap(find.byTooltip('撤回上一步校验'));
        await settleFrames(tester);
        expect(key.currentState!.marks.last, ('unverified', null, null, 1));
        expect(key.currentState!._items.first, same(empty));
        expect(tester.takeException(), isNull);
      },
    );
  }

  testWidgets('collapsed bursts 401 and 405 count only eligible files', (
    tester,
  ) async {
    configureView(tester);
    final key = GlobalKey<_RegressionHarnessState>();
    final empty = createPhoto('IMAG1601.JPG', species: '空', validated: true);
    final files = [
      empty,
      for (final i in [1602, 1603, 1604, 1617, 1618, 1619, 1620])
        createPhoto(
          'IMAG$i.${i % 4 == 0 ? 'MOV' : 'JPG'}',
          species: '中亚兔',
          boxes: [
            dinoKnownBox('$i', confirmed: false),
            if (i == 1603 || i == 1619) dinoNoiseBox('$i'),
          ],
        ),
    ];
    await tester.pumpWidget(
      _RegressionHarness(
        key: key,
        apiClient: apiClient,
        initialInputPath: tempDir.path,
        burstSize: 3,
        initialItems: files,
        quickMarkSpecies: const ['中亚兔'],
      ),
    );
    await settleFrames(tester);
    expect(find.text('仅拒识 ×1'), findsOneWidget);
    final groups = find.text('中亚兔（需人工校验） · 4 个文件');
    expect(groups, findsNWidgets(2));
    await tester.tap(groups.first);
    await tester.sendKeyDownEvent(LogicalKeyboardKey.shiftLeft);
    await tester.tap(groups.last);
    await tester.sendKeyUpEvent(LogicalKeyboardKey.shiftLeft);
    await settleFrames(tester);
    expect(find.text('仅拒识 ×2'), findsOneWidget);
    await chooseAllBoxes(tester);
    expect(find.text('逐图计数'), findsOneWidget);
    await tester.tap(find.byKey(const ValueKey('species-中亚兔')));
    await settleFrames(tester);
    expect(key.currentState!.marks, [('label_all_boxes', '中亚兔', null, 7)]);
    expect(key.currentState!._items.first, same(empty));
    expect(
      key.currentState!._items.skip(1).every((item) => item.validated == true),
      isTrue,
    );
    expect(tester.takeException(), isNull);
  });

  testWidgets('hidden rejections count, empty and auto-excluded boxes do not', (
    tester,
  ) async {
    configureView(tester);
    final key = GlobalKey<_RegressionHarnessState>();
    const bounds = [0.1, 0.1, 0.4, 0.4];
    await tester.pumpWidget(
      _RegressionHarness(
        key: key,
        apiClient: apiClient,
        initialInputPath: tempDir.path,
        quickMarkSpecies: const ['家牛'],
        initialItems: [
          createPhoto(
            '1.jpg',
            species: '家牛,Unknown',
            boxes: const [
              DetectionBox(species: '家牛', bbox: bounds, confidence: 0.95),
              DetectionBox(species: 'Unknown', bbox: bounds, confidence: 0.01),
              DetectionBox(
                species: '空',
                bbox: bounds,
                feedbackStatus: 'confirmed',
              ),
              DetectionBox(
                species: 'Unknown',
                bbox: bounds,
                falsePositive: {'level': 'high', 'exclude': true},
              ),
            ],
          ),
        ],
      ),
    );
    await settleFrames(tester);
    expect(selectedBucketTitle(tester), '家牛（需人工校验）');
    await chooseAllBoxes(tester);
    expect(find.text('全框 ×2'), findsOneWidget);
    await tester.tap(find.byKey(const ValueKey('quantity-1')));
    await settleFrames(tester);
    await tester.tap(find.byKey(const ValueKey('species-家牛')));
    await settleFrames(tester);
    expect(key.currentState!.marks, [('update', '家牛', '1', 1)]);
  });

  testWidgets('other annotation respects manual mode on the quick panel', (
    tester,
  ) async {
    configureView(tester);
    final key = GlobalKey<_RegressionHarnessState>();
    await tester.pumpWidget(
      _RegressionHarness(
        key: key,
        apiClient: apiClient,
        initialInputPath: tempDir.path,
        initialItems: [
          createPhoto('1.jpg', boxes: [dinoKnownBox('1')]),
        ],
      ),
    );
    await settleFrames(tester);
    await tester.tap(find.byKey(const ValueKey('quick-mark-auto-count')));
    await settleFrames(tester);
    await tester.tap(find.text('其他'));
    await tester.pumpAndSettle();
    final field = find.byKey(const ValueKey('other-species-count'));
    expect(tester.widget<TextField>(field).readOnly, isFalse);
    expect(tester.widget<TextField>(field).controller!.text, '1');
    await tester.enterText(field, '6');
    await tester.tap(find.widgetWithText(FilledButton, '确定'));
    await tester.pumpAndSettle();
    expect(key.currentState!.marks, [('update', '豹猫', '6', 1)]);
  });

  testWidgets('manual mode retains explicit quantities on a photo with boxes', (
    tester,
  ) async {
    configureView(tester);
    final key = GlobalKey<_RegressionHarnessState>();
    await tester.pumpWidget(
      _RegressionHarness(
        key: key,
        apiClient: apiClient,
        initialInputPath: tempDir.path,
        quickMarkSpecies: const ['赤狐', '家牛'],
        initialItems: [
          createPhoto('1.jpg', boxes: [dinoKnownBox('1', confirmed: false)]),
        ],
      ),
    );
    await settleFrames(tester);
    for (final button in [
      'quick-mark-auto-count',
      'species-赤狐',
      'species-家牛',
      'quantity-1',
    ]) {
      await tester.tap(find.byKey(ValueKey(button)));
      await settleFrames(tester);
    }
    expect(key.currentState!.marks, isEmpty);
    await tester.tap(find.byKey(const ValueKey('quantity-1')));
    await settleFrames(tester);
    expect(key.currentState!.marks, [('update', '赤狐,家牛', '1,1', 1)]);
  });

  testWidgets(
    'quick mark columns pair quantities in order and support repeats',
    (tester) async {
      configureView(tester);
      final image = createPhoto('multi.jpg');
      await tester.pumpWidget(
        _RegressionHarness(
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [image],
          quickMarkSpecies: const ['赤狐', '赤麻鸭', '大白鹭'],
        ),
      );
      await settleFrames(tester);
      Future<void> mark(String key) async {
        final button = find.byKey(ValueKey(key));
        await tester.ensureVisible(button);
        await tester.pump();
        await tester.tap(button);
        await settleFrames(tester);
      }

      await mark('species-赤狐');
      await mark('species-赤麻鸭');
      await mark('species-大白鹭');
      expect(find.text('#3'), findsOneWidget);
      await mark('quantity-1');
      expect(find.text('#1 · ×1'), findsOneWidget);
      await mark('quantity-1');
      expect(find.text('#2 · ×1'), findsOneWidget);
      expect(find.text('×2'), findsOneWidget);
      expect(find.textContaining('已标记'), findsNothing);
      await mark('quantity-1');
      expect(find.textContaining('已标记 ${image.filename}'), findsOneWidget);
      expect(find.text('#3'), findsNothing);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'reselecting a species keeps the expanded member and pending mark',
    (tester) async {
      configureView(tester);
      final first = createPhoto('cat-0.jpg');
      final second = createPhoto('cat-1.jpg');
      await tester.pumpWidget(
        _RegressionHarness(
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [first, second],
          quickMarkSpecies: const ['赤麻鸭'],
        ),
      );
      await settleFrames(tester);
      await tester.tap(find.byTooltip('展开分组'));
      await settleFrames(tester);
      await tester.tap(find.text(second.filename).first);
      await settleFrames(tester);
      await tester.tap(find.text('赤麻鸭').first);
      await tapBucket(tester, '豹猫');
      expect(activeViewerPath(tester), second.path);
      expect(find.byTooltip('折叠分组'), findsOneWidget);
      await tester.tap(find.text('1').last);
      await settleFrames(tester);
      expect(find.textContaining('已标记 ${second.filename}'), findsOneWidget);
    },
  );

  testWidgets(
    'collapsed group 200 previews a rejected photo before the confirmed video',
    (tester) async {
      configureView(tester);
      final photos = [
        for (var i = 797; i <= 799; i++)
          createPhoto(
            'IMAG0$i.JPG',
            species: 'Unknown',
            boxes: [clusterBox('$i', 7, species: 'Unknown')],
          ),
      ];
      final video = createPhoto(
        'IMAG0800.MOV',
        species: '中亚兔',
        boxes: [dinoKnownBox('800')],
      );
      await tester.pumpWidget(
        _RegressionHarness(
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [...photos, video],
          burstSize: 3,
        ),
      );
      await settleFrames(tester);
      expect(selectedBucketTitle(tester), '中亚兔（需人工校验）');
      expect(activeViewerPath(tester), photos.first.path);
      await tester.tap(find.byTooltip('展开分组'));
      await settleFrames(tester);
      await tester.tap(find.text(video.filename).first);
      await settleFrames(tester);
      expect(activeViewerPath(tester), video.path);
      await tester.tap(find.byTooltip('折叠分组'));
      await settleFrames(tester);
      expect(activeViewerPath(tester), photos.first.path);
    },
  );

  testWidgets(
    'switching buckets and moving down prefer outstanding rejections over named photos',
    (tester) async {
      configureView(tester);
      final first = createPhoto('00.jpg', dateTaken: '2026-11-10T09:00:00Z');
      final mixed = [
        for (var i = 1; i <= 4; i++)
          createPhoto(
            '0$i.jpg',
            species: i.isOdd ? '中亚兔' : 'Unknown',
            boxes: i.isOdd
                ? [dinoKnownBox('$i', confirmed: false)]
                : [clusterBox('$i', 1, species: 'Unknown')],
          ),
      ];
      await tester.pumpWidget(
        _RegressionHarness(
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [first, ...mixed],
          burstSize: 2,
        ),
      );
      await settleFrames(tester);
      await tapBucket(tester, '中亚兔（需人工校验）');
      expect(activeViewerPath(tester), mixed[1].path);
      await tester.sendKeyEvent(LogicalKeyboardKey.arrowDown);
      await settleFrames(tester);
      expect(activeViewerPath(tester), mixed[3].path);
    },
  );

  testWidgets(
    'an empty photo precedes a named video when neither has valid boxes',
    (tester) async {
      configureView(tester);
      final photo = createPhoto('01.jpg', species: '空');
      final video = createPhoto('02.mov', species: '中亚兔');
      await tester.pumpWidget(
        _RegressionHarness(
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [photo, video],
        ),
      );
      await settleFrames(tester);
      expect(activeViewerPath(tester), photo.path);
    },
  );

  testWidgets('a boxed photo wins over a boxless rejection and a boxed video', (
    tester,
  ) async {
    configureView(tester);
    final photo = createPhoto(
      '03.jpg',
      species: '中亚兔',
      boxes: [dinoKnownBox('03')],
    );
    await tester.pumpWidget(
      _RegressionHarness(
        apiClient: apiClient,
        initialInputPath: tempDir.path,
        burstSize: 3,
        initialItems: [
          createPhoto('01.jpg', species: '空'),
          createPhoto('02.jpg', species: 'Unknown'),
          photo,
          createPhoto(
            '04.mov',
            species: 'Unknown',
            boxes: [dinoNoiseBox('04')],
          ),
        ],
      ),
    );
    await settleFrames(tester);
    expect(activeViewerPath(tester), photo.path);
  });

  testWidgets('group 526 falls back to video only while it has valid boxes', (
    tester,
  ) async {
    configureView(tester);
    final key = GlobalKey<_RegressionHarnessState>();
    final photos = [
      for (var i = 2101; i <= 2103; i++)
        createPhoto('IMAG$i.JPG', species: '空'),
    ];
    final video = createPhoto(
      'IMAG2104.MOV',
      species: 'Unknown',
      boxes: [dinoNoiseBox('2104')],
    );
    await tester.pumpWidget(
      _RegressionHarness(
        key: key,
        apiClient: apiClient,
        initialInputPath: tempDir.path,
        burstSize: 3,
        initialItems: [...photos, video],
      ),
    );
    await settleFrames(tester);
    expect(activeViewerPath(tester), video.path);
    await tester.tap(find.byTooltip('展开分组'));
    await settleFrames(tester);
    await tester.tap(find.text(photos.last.filename).first);
    await settleFrames(tester);
    expect(activeViewerPath(tester), photos.last.path);
    await tester.tap(find.byTooltip('折叠分组'));
    await settleFrames(tester);
    expect(activeViewerPath(tester), video.path);
    key.currentState!.refreshWith([
      ...photos,
      createPhoto(
        video.filename,
        species: '空',
        validated: true,
        boxes: const [
          DetectionBox(
            species: '空',
            bbox: [1, 1, 8, 8],
            frameIndex: 1,
            feedbackStatus: 'confirmed',
          ),
        ],
      ),
    ]);
    await settleFrames(tester);
    expect(activeViewerPath(tester), photos.first.path);
    expect(tester.takeException(), isNull);
  });

  testWidgets('excluded or invalid photo boxes do not mask a usable video', (
    tester,
  ) async {
    configureView(tester);
    final video = createPhoto(
      '04.mov',
      species: '中亚兔',
      boxes: [dinoKnownBox('04')],
    );
    await tester.pumpWidget(
      _RegressionHarness(
        apiClient: apiClient,
        initialInputPath: tempDir.path,
        burstSize: 3,
        initialItems: [
          createPhoto(
            '01.jpg',
            species: '空',
            validated: true,
            boxes: const [
              DetectionBox(
                species: '空',
                bbox: [0, 0, 1, 1],
                feedbackStatus: 'confirmed',
              ),
            ],
          ),
          createPhoto(
            '02.jpg',
            species: 'Unknown',
            boxes: const [
              DetectionBox(
                species: 'Unknown',
                bbox: [0, 0, 1, 1],
                falsePositive: {'level': 'high', 'exclude': true},
              ),
            ],
          ),
          createPhoto(
            '03.jpg',
            species: 'Unknown',
            boxes: const [
              DetectionBox(species: 'Unknown', bbox: [1, 1, 1, 3]),
            ],
          ),
          video,
        ],
      ),
    );
    await settleFrames(tester);
    expect(activeViewerPath(tester), video.path);
    expect(tester.takeException(), isNull);
  });

  testWidgets('a video-only group still opens its video', (tester) async {
    configureView(tester);
    final video = createPhoto('01.mov', species: '中亚兔');
    await tester.pumpWidget(
      _RegressionHarness(
        apiClient: apiClient,
        initialInputPath: tempDir.path,
        initialItems: [
          video,
          createPhoto('02.mov', species: '中亚兔'),
        ],
      ),
    );
    await settleFrames(tester);
    expect(activeViewerPath(tester), video.path);
  });

  testWidgets(
    'a collapsed video preview switches to a newly loaded rejection photo',
    (tester) async {
      configureView(tester);
      final key = GlobalKey<_RegressionHarnessState>();
      final video = createPhoto('04.mov', species: '中亚兔');
      final photo = createPhoto(
        '03.jpg',
        species: 'Unknown',
        boxes: [dinoNoiseBox('3')],
      );
      await tester.pumpWidget(
        _RegressionHarness(
          key: key,
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [video],
        ),
      );
      await settleFrames(tester);
      expect(activeViewerPath(tester), video.path);
      key.currentState!.refreshWith([photo, video]);
      await settleFrames(tester);
      expect(activeViewerPath(tester), photo.path);
      expect(tester.takeException(), isNull);
    },
  );

  for (final batch in [true, false]) {
    testWidgets(
      'corrected photos leave the old species even with an unreviewed empty video (batch=$batch)',
      (tester) async {
        configureView(tester);
        final key = GlobalKey<_RegressionHarnessState>();
        final photos = [
          for (var i = 357; i <= 359; i++)
            createPhoto('IMAG0$i.JPG', species: '赤狐'),
        ];
        final video = createPhoto('IMAG0360.MOV', species: '空');
        await tester.pumpWidget(
          _RegressionHarness(
            key: key,
            apiClient: apiClient,
            initialInputPath: tempDir.path,
            initialItems: [...photos, video],
            quickMarkSpecies: const ['未定'],
            burstSize: 3,
          ),
        );
        await settleFrames(tester);
        await tapBucket(tester, '赤狐');
        await tester.tap(find.byTooltip('展开分组'));
        await settleFrames(tester);
        await tester.tap(find.text(photos.first.filename).first);
        await settleFrames(tester);
        if (batch) {
          await tester.sendKeyDownEvent(LogicalKeyboardKey.shiftLeft);
          await tester.tap(find.text(photos.last.filename).first);
          await tester.sendKeyUpEvent(LogicalKeyboardKey.shiftLeft);
          await settleFrames(tester);
        }
        for (var i = 0; i < (batch ? 1 : 3); i++) {
          await tester.tap(find.text('未定').last);
          await settleFrames(tester);
          await tester.tap(find.text('1').last);
          await settleFrames(tester);
        }
        final updated = key.currentState!._items;
        expect(
          updated.take(3).map((item) => item.species.single),
          everyElement('未定'),
        );
        expect(updated.last, same(video));
        expect(find.text('未定 · 4 个文件'), findsOneWidget);
        expect(selectedBucketTitle(tester), '未定');
        expect(isSelectedBucketValidated(tester), isFalse);
        expect(activeViewerPath(tester), video.path);
        expect(find.byTooltip('折叠分组'), findsOneWidget);
        key.currentState!.refreshWith([...updated]);
        await settleFrames(tester);
        expect(selectedBucketTitle(tester), '未定');
        expect(isSelectedBucketValidated(tester), isFalse);
      },
    );
  }

  testWidgets(
    'unrelated DINO cluster does not move an unfinished ordinary burst',
    (tester) async {
      configureView(tester);
      final first = createPhoto('cat-0.jpg');
      final second = createPhoto('cat-1.jpg');
      final rejected = createPhoto(
        'unknown.jpg',
        dateTaken: '2026-11-10T14:00:00Z',
        species: '拒识/Unknown',
        boxes: [clusterBox('other', 2)],
      );
      await tester.pumpWidget(
        _RegressionHarness(
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [first, second, rejected],
          quickMarkSpecies: const ['赤麻鸭'],
        ),
      );
      await settleFrames(tester);
      await tapBucket(tester, '豹猫');
      await tester.tap(find.byTooltip('展开分组'));
      await settleFrames(tester);
      Future<void> mark() async {
        await tester.tap(find.text('赤麻鸭').first);
        await settleFrames(tester);
        await tester.tap(find.text('1').last);
        await settleFrames(tester);
      }

      await mark();
      expect(selectedBucketTitle(tester), '豹猫');
      expect(activeViewerPath(tester), second.path);
      await mark();
      expect(selectedBucketTitle(tester), '赤麻鸭');
      expect(isSelectedBucketValidated(tester), isTrue);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'clicking video hydrates UTC details without splitting burst or changing species bucket',
    (tester) async {
      configureView(tester);
      final first = createPhoto(
        'cat.jpg',
        dateTaken: '2025-11-22T10:00:00',
        species: '豹猫',
      );
      final burst = [
        for (var i = 1133; i <= 1135; i++)
          createPhoto(
            'IMAG$i.JPG',
            dateTaken: null,
            modifiedAt: '2025-11-22T16:32:20',
            species: '环颈雉',
          ),
      ];
      final video = createPhoto(
        'IMAG1136.MOV',
        dateTaken: null,
        modifiedAt: '2025-11-22T16:32:32',
        species: '环颈雉',
      );
      final key = GlobalKey<_RegressionHarnessState>();
      await tester.pumpWidget(
        _RegressionHarness(
          key: key,
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [first, ...burst, video],
          hydrateMetadata: true,
          onLoadMetadataAsync: (item, update) async {
            if (item.path != video.path) return;
            await Future<void>.delayed(const Duration(milliseconds: 20));
            update(
              DetectionItem(
                filename: item.filename,
                path: item.path,
                fileType: item.fileType,
                dateTaken: '2025-11-23T00:32:22+08:00',
                // Simulate an older response arriving after the current results.
                species: const ['家羊'],
                detectionData: const {'物种名称': '家羊'},
                width: 1920,
                height: 1080,
              ),
            );
          },
        ),
      );
      await settleFrames(tester);
      await tapBucket(tester, '环颈雉');
      await tester.tap(find.byTooltip('展开分组'));
      await settleFrames(tester);
      expect(find.textContaining('第 2/2 组'), findsWidgets);
      await tester.tap(find.text('IMAG1136.MOV').first);
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 50)),
      );
      await settleFrames(tester);
      expect(selectedBucketTitle(tester), '环颈雉');
      expect(activeViewerPath(tester), video.path);
      expect(find.textContaining('第 2/2 组'), findsWidgets);
      expect(find.textContaining('第 3/3 组'), findsNothing);
      for (final item in burst) {
        expect(find.text(item.filename), findsOneWidget);
      }
      expect(find.byTooltip('折叠分组'), findsOneWidget);
      expect(
        (selectedBucketTile(tester).subtitle! as Text).data,
        '1 组 / 4 个文件',
      );
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'ordinary multi-species bursts sort and deduplicate species names',
    (tester) async {
      configureView(tester);
      await tester.pumpWidget(
        _RegressionHarness(
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          burstSize: 2,
          initialItems: [
            createPhoto(
              '1.jpg',
              species: '家羊,家犬,家犬',
              boxes: const [
                DetectionBox(
                  species: '家羊',
                  bbox: [0.1, 0.1, 0.3, 0.3],
                  confidence: 0.9,
                ),
                DetectionBox(
                  species: '家犬',
                  bbox: [0.2, 0.2, 0.4, 0.4],
                  confidence: 0.9,
                ),
                DetectionBox(
                  species: '家犬',
                  bbox: [0.3, 0.3, 0.5, 0.5],
                  confidence: 0.9,
                ),
              ],
            ),
            createPhoto(
              '2.jpg',
              species: '家犬,家羊',
              boxes: const [
                DetectionBox(
                  species: '家犬',
                  bbox: [0.1, 0.1, 0.3, 0.3],
                  confidence: 0.9,
                ),
                DetectionBox(
                  species: '家羊',
                  bbox: [0.2, 0.2, 0.4, 0.4],
                  confidence: 0.9,
                ),
              ],
            ),
          ],
        ),
      );
      await settleFrames(tester);
      expect(bucketTitles(tester), ['家犬、家羊']);
      expect(selectedBucketTitle(tester), '家犬、家羊');
      expect(
        (selectedBucketTile(tester).subtitle! as Text).data,
        '1 组 / 2 个文件',
      );
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'screenshot group combines 家犬、家羊 and Unknown without duplicate buckets',
    (tester) async {
      configureView(tester);
      await tester.pumpWidget(
        _RegressionHarness(
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          burstSize: 3,
          initialItems: screenshotMixedSpeciesItems(),
        ),
      );
      await settleFrames(tester);
      expect(bucketTitles(tester), ['家犬、家羊（需人工校验）']);
      expect(selectedBucketTitle(tester), '家犬、家羊（需人工校验）');
      expect(
        (selectedBucketTile(tester).subtitle! as Text).data,
        '1 组 / 3 个文件',
      );
      expect(find.text('拒识（未分簇）'), findsNothing);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets('single species filter matches a mixed species combination', (
    tester,
  ) async {
    configureView(tester);
    await tester.pumpWidget(
      _RegressionHarness(
        apiClient: apiClient,
        initialInputPath: tempDir.path,
        burstSize: 3,
        groupView: const (
          status: GroupValidationStatus.pending,
          order: SpeciesGroupOrder.standard,
          targets: ValidationTargets(species: {'家羊'}),
        ),
        initialItems: [
          ...screenshotMixedSpeciesItems(),
          createPhoto(
            'other.jpg',
            dateTaken: '2026-11-10T12:05:00Z',
            species: '豹猫',
          ),
        ],
      ),
    );
    await settleFrames(tester);
    expect(bucketTitles(tester), ['家犬、家羊（需人工校验）']);
    expect(selectedBucketTitle(tester), '家犬、家羊（需人工校验）');
    expect((selectedBucketTile(tester).subtitle! as Text).data, '1 组 / 3 个文件');
    expect(tester.takeException(), isNull);
  });

  testWidgets(
    'mixed known species and noise collapse into one sorted combination',
    (tester) async {
      configureView(tester);
      final person = const DetectionBox(
        species: '人员',
        bbox: [0, 0, 1, 1],
        confidence: 0.9,
      );
      final sheep = const DetectionBox(
        species: '家羊',
        bbox: [1, 1, 2, 2],
        confidence: 0.9,
      );
      final noise = DetectionBox(
        species: '拒识/Unknown',
        bbox: const [2, 2, 3, 3],
        observationId: 'dinov3:noise',
        rejectionCluster: const {
          'cluster_id': 'fp:noise',
          'is_noise': true,
          'density_verified': false,
        },
      );
      await tester.pumpWidget(
        _RegressionHarness(
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          classificationModelPath: 'test.neri.json',
          burstSize: 3,
          initialItems: [
            createPhoto('1.jpg', species: '人员', boxes: [person]),
            createPhoto('2.jpg', species: '人员,家羊', boxes: [person, sheep]),
            createPhoto('3.jpg', species: '拒识/Unknown', boxes: [noise]),
            createPhoto('4.jpg', species: '人员', boxes: [person]),
            createPhoto('5.jpg', species: '家羊', boxes: [sheep]),
            createPhoto('6.jpg', species: '拒识/Unknown', boxes: [noise]),
          ],
        ),
      );
      await settleFrames(tester);
      expect(bucketTitles(tester), ['人员、家羊（需人工校验）']);
      expect(selectedBucketTitle(tester), '人员、家羊（需人工校验）');
      expect(
        (selectedBucketTile(tester).subtitle! as Text).data,
        '2 组 / 6 个文件',
      );
      expect(find.text('人员'), findsNothing);
      expect(find.text('家羊'), findsNothing);
      expect(find.text('噪声'), findsNothing);
      expect(find.textContaining('人员、人员'), findsNothing);
      expect(find.textContaining('家羊、家羊'), findsNothing);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'non-first bucket regroup keeps selected bucket, expansion, and item when burst size changes',
    (tester) async {
      configureView(tester);
      final cat = createPhoto(
        'cat-0.jpg',
        dateTaken: '2026-11-10T10:00:00Z',
        species: '豹猫',
      );
      final boar0 = createPhoto(
        'boar-0.jpg',
        dateTaken: '2026-11-10T12:00:00Z',
        species: '野猪',
      );
      final boar1 = createPhoto(
        'boar-1.jpg',
        dateTaken: '2026-11-10T12:00:02Z',
        species: '野猪',
      );
      final boar2 = createPhoto(
        'boar-2.jpg',
        dateTaken: '2026-11-10T12:00:04Z',
        species: '野猪',
      );
      final boar3 = createPhoto(
        'boar-3.jpg',
        dateTaken: '2026-11-10T12:00:06Z',
        species: '野猪',
      );

      final key = GlobalKey<_RegressionHarnessState>();
      await tester.pumpWidget(
        _RegressionHarness(
          key: key,
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [cat, boar0, boar1, boar2, boar3],
          burstSize: 4,
        ),
      );
      await settleFrames(tester);

      await tapBucket(tester, '野猪');
      expect(selectedBucketTitle(tester), '野猪');

      await tester.tap(find.byTooltip('展开分组'));
      await settleFrames(tester);
      await tester.tap(find.text('boar-2.jpg').first);
      await settleFrames(tester);
      expect(activeViewerPath(tester), boar2.path);

      key.currentState!.setBurstSize(2);
      await settleFrames(tester);

      expect(selectedBucketTitle(tester), '野猪');
      expect(activeViewerPath(tester), boar2.path);
      expect(find.byTooltip('折叠分组'), findsWidgets);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'non-first bucket cluster key change keeps selected item in updated cluster bucket',
    (tester) async {
      configureView(tester);
      final cat = createPhoto('cat-0.jpg', species: '豹猫');
      final rejA = createPhoto(
        'rej-a.jpg',
        species: '拒识/Unknown',
        boxes: [clusterBox('a', 10)],
      );
      final rejB = createPhoto(
        'rej-b.jpg',
        species: '拒识/Unknown',
        boxes: [clusterBox('b', 2)],
      );

      final key = GlobalKey<_RegressionHarnessState>();
      await tester.pumpWidget(
        _RegressionHarness(
          key: key,
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [cat, rejA, rejB],
          classificationModelPath: 'model.neri.json',
          autoGroup: false,
        ),
      );
      await settleFrames(tester);

      await tapBucket(tester, '拒识（簇10）');
      expect(selectedBucketTitle(tester), '拒识（簇10）');
      expect(activeViewerPath(tester), rejA.path);

      final updatedRejA = createPhoto(
        'rej-a.jpg',
        species: '拒识/Unknown',
        boxes: [clusterBox('a', 3)],
      );
      key.currentState!.updateItems([cat, updatedRejA, rejB]);
      await settleFrames(tester);

      expect(selectedBucketTitle(tester), '拒识（簇3）');
      expect(activeViewerPath(tester), rejA.path);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'pure multi-cluster bucket title and selection survive metadata regroup',
    (tester) async {
      configureView(tester);
      final shared = createPhoto(
        'shared.jpg',
        species: '拒识/Unknown',
        boxes: [clusterBox('s1', 1), clusterBox('s2', 2)],
      );
      final other = createPhoto(
        'other.jpg',
        species: '拒识/Unknown',
        boxes: [clusterBox('o1', 1)],
      );

      final key = GlobalKey<_RegressionHarnessState>();
      await tester.pumpWidget(
        _RegressionHarness(
          key: key,
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [other, shared],
          classificationModelPath: 'model.neri.json',
          autoGroup: false,
        ),
      );
      await settleFrames(tester);

      expect(
        bucketTitles(tester),
        unorderedEquals(['拒识（簇1）', '拒识（簇1）、拒识（簇2）']),
      );
      expect(bucketTitles(tester), isNot(contains('拒识（簇2）')));
      await tapBucket(tester, '拒识（簇1）、拒识（簇2）');
      expect(selectedBucketTitle(tester), '拒识（簇1）、拒识（簇2）');
      expect(activeViewerPath(tester), shared.path);

      final updatedShared = createPhoto(
        'shared.jpg',
        dateTaken: '2026-11-10T12:05:00Z',
        species: '拒识/Unknown',
        boxes: [clusterBox('s1', 1), clusterBox('s2', 2)],
      );
      key.currentState!.updateItems([other, updatedShared]);
      await settleFrames(tester);

      expect(selectedBucketTitle(tester), '拒识（簇1）、拒识（簇2）');
      expect(activeViewerPath(tester), shared.path);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'cluster-only filter exposes a mixed group under its matched cluster',
    (tester) async {
      configureView(tester);
      final mixed = createPhoto(
        'mixed.jpg',
        species: '家犬,拒识/Unknown',
        boxes: [
          const DetectionBox(
            species: '家犬',
            bbox: [0.1, 0.1, 0.3, 0.3],
            confidence: 0.9,
          ),
          clusterBox('mixed-cluster-2', 2),
        ],
      );
      final clusterOne = createPhoto(
        'cluster-one.jpg',
        species: '拒识/Unknown',
        boxes: [clusterBox('other-cluster-1', 1)],
      );
      await tester.pumpWidget(
        _RegressionHarness(
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          groupView: const (
            status: GroupValidationStatus.all,
            order: SpeciesGroupOrder.standard,
            targets: ValidationTargets(clusters: {2}),
          ),
          initialItems: [clusterOne, mixed],
          classificationModelPath: 'model.neri.json',
          autoGroup: false,
        ),
      );
      await settleFrames(tester);

      expect(bucketTitles(tester), ['拒识（簇2）']);
      expect(selectedBucketTitle(tester), '拒识（簇2）');
      expect(activeViewerPath(tester), mixed.path);
      expect(find.text('家犬（需人工校验）'), findsNothing);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'validating last remaining group follows updated item to validated bucket',
    (tester) async {
      configureView(tester);
      final cat = createPhoto(
        'cat-0.jpg',
        dateTaken: '2026-11-10T10:00:00Z',
        species: '豹猫',
      );
      final boar0 = createPhoto(
        'boar-0.jpg',
        dateTaken: '2026-11-10T12:00:00Z',
        species: '野猪',
      );
      final boar1 = createPhoto(
        'boar-1.jpg',
        dateTaken: '2026-11-10T12:00:02Z',
        species: '野猪',
      );
      final egret = createPhoto(
        'egret-0.jpg',
        dateTaken: '2026-11-10T14:00:00Z',
        species: '大白鹭',
        validated: true,
      );

      await tester.pumpWidget(
        _RegressionHarness(
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [cat, boar0, boar1, egret],
        ),
      );
      await settleFrames(tester);

      await tapBucket(tester, '野猪');
      expect(selectedBucketTitle(tester), '野猪');
      expect(isSelectedBucketValidated(tester), isFalse);
      expect(activeViewerPath(tester), boar0.path);

      await tester.tap(find.text('正确').first);
      await settleFrames(tester);

      expect(selectedBucketTitle(tester), '野猪');
      expect(isSelectedBucketValidated(tester), isTrue);
      expect(activeViewerPath(tester), anyOf(boar0.path, boar1.path));
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'a confirmed species with unresolved noise stays one manual-review bucket',
    (tester) async {
      configureView(tester);
      final item = createPhoto(
        'cluster-confirmed.jpg',
        species: '中亚兔,拒识/Unknown',
        boxes: [
          dinoKnownBox('cluster-confirmed', confirmed: true),
          dinoNoiseBox('cluster-confirmed', confirmed: false),
        ],
      );

      await tester.pumpWidget(
        _RegressionHarness(
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [item],
          autoGroup: false,
        ),
      );
      await settleFrames(tester);
      await tapBucket(tester, '中亚兔（需人工校验）');

      expect(bucketTitles(tester), ['中亚兔（需人工校验）']);
      expect(selectedBucketTitle(tester), '中亚兔（需人工校验）');
      expect(isSelectedBucketValidated(tester), isFalse);
      expect(find.text('噪声'), findsNothing);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'validating last remaining group with species change follows updated item to new species bucket',
    (tester) async {
      configureView(tester);
      final cat = createPhoto(
        'cat-0.jpg',
        dateTaken: '2026-11-10T10:00:00Z',
        species: '豹猫',
      );
      final boar = createPhoto(
        'boar-0.jpg',
        dateTaken: '2026-11-10T12:00:00Z',
        species: '野猪',
      );

      await tester.pumpWidget(
        _RegressionHarness(
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [cat, boar],
          quickMarkSpecies: const ['赤麻鸭'],
        ),
      );
      await settleFrames(tester);

      await tapBucket(tester, '野猪');
      expect(selectedBucketTitle(tester), '野猪');
      expect(activeViewerPath(tester), boar.path);

      await tester.tap(find.text('赤麻鸭').first);
      await settleFrames(tester);
      await tester.tap(find.text('1').last);
      await settleFrames(tester);

      expect(selectedBucketTitle(tester), '赤麻鸭');
      expect(isSelectedBucketValidated(tester), isTrue);
      expect(activeViewerPath(tester), boar.path);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'intentional next-item navigation stays in non-first bucket when another group remains',
    (tester) async {
      configureView(tester);
      final cat = createPhoto(
        'cat-0.jpg',
        dateTaken: '2026-11-10T10:00:00Z',
        species: '豹猫',
      );
      final boarA = createPhoto(
        'boar-a.jpg',
        dateTaken: '2026-11-10T12:00:00Z',
        species: '野猪',
      );
      final boarB = createPhoto(
        'boar-b.jpg',
        dateTaken: '2026-11-10T14:00:00Z',
        species: '野猪',
      );

      await tester.pumpWidget(
        _RegressionHarness(
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [cat, boarA, boarB],
        ),
      );
      await settleFrames(tester);

      await tapBucket(tester, '野猪');
      expect(activeViewerPath(tester), boarA.path);

      await tester.tap(find.text('正确').first);
      await settleFrames(tester);

      expect(selectedBucketTitle(tester), '野猪');
      expect(isSelectedBucketValidated(tester), isFalse);
      expect(activeViewerPath(tester), boarB.path);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'detector_category box details dialog skips explain API request and shows detector confidence',
    (tester) async {
      configureView(tester);
      final requests = <Uri>[];
      final guardApi = NeriApiClient(
        httpClient: MockClient((request) async {
          requests.add(request.url);
          return http.Response(
            '{}',
            200,
            headers: const {'content-type': 'application/json; charset=utf-8'},
          );
        }),
      );
      addTearDown(guardApi.close);

      final human = createPhoto(
        'human-0.jpg',
        species: '人',
        boxes: const [
          DetectionBox(
            species: '人',
            confidence: 0.912,
            bbox: [0.2, 0.2, 0.6, 0.8],
            observationId: 'obs-human-1',
            candidates: [
              {
                'name': '人',
                'conf': 0.912,
                'raw_det_conf': 0.912,
                'classification_source': 'detector_category',
                'source': 'detector_category',
                'confidence_kind': 'detector_confidence',
                'gate_mode': 'detector',
                'accepted': true,
              },
            ],
          ),
        ],
      );

      await tester.pumpWidget(
        _RegressionHarness(
          apiClient: guardApi,
          initialInputPath: tempDir.path,
          initialItems: [human],
          classificationModelPath: 'model.neri.json',
        ),
      );
      await settleFrames(tester);

      final viewer = tester.widget<DetectionMediaViewer>(
        find.byType(DetectionMediaViewer),
      );
      viewer.boxEditing!.showMenu(
        human.detectionBoxes.first,
        const Offset(300, 300),
      );
      await settleFrames(tester);
      await tester.tap(find.text('详细信息'));
      await settleFrames(tester);

      final dialog = find.byKey(const ValueKey('dino-detection-box-dialog'));
      expect(dialog, findsOneWidget);
      expect(find.byType(DinoFeatureExplanationPanel), findsNothing);
      expect(
        find.descendant(of: dialog, matching: find.textContaining('探测器类别直接保留')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: dialog, matching: find.textContaining('0.912')),
        findsWidgets,
      );
      expect(requests.where((uri) => uri.path.endsWith('/explain')), isEmpty);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'removing last item in non-first bucket prefers same species or nearest meaningful bucket',
    (tester) async {
      configureView(tester);
      final first = createPhoto(
        'antelope-0.jpg',
        dateTaken: '2026-11-10T10:00:00Z',
        species: '斑羚',
      );
      final boarUnverified = createPhoto(
        'boar-0.jpg',
        dateTaken: '2026-11-10T12:00:00Z',
        species: '野猪',
      );
      final third = createPhoto(
        'cat-0.jpg',
        dateTaken: '2026-11-10T14:00:00Z',
        species: '豹猫',
      );
      final boarValidated = createPhoto(
        'boar-1.jpg',
        dateTaken: '2026-11-10T16:00:00Z',
        species: '野猪',
        validated: true,
      );

      final key = GlobalKey<_RegressionHarnessState>();
      await tester.pumpWidget(
        _RegressionHarness(
          key: key,
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [first, boarUnverified, third, boarValidated],
        ),
      );
      await settleFrames(tester);

      await tapBucket(tester, '野猪');
      expect(selectedBucketTitle(tester), '野猪');
      expect(isSelectedBucketValidated(tester), isFalse);

      // Remove unverified boar-0 while validated boar-1 remains: chooses same species.
      key.currentState!.updateItems([first, third, boarValidated]);
      await settleFrames(tester);

      expect(selectedBucketTitle(tester), '野猪');
      expect(isSelectedBucketValidated(tester), isTrue);
      expect(activeViewerPath(tester), boarValidated.path);

      // Remove validated boar-1 as well: chooses nearest remaining bucket rather than first blindly.
      key.currentState!.updateItems([first, third]);
      await settleFrames(tester);
      expect(selectedBucketTitle(tester), '豹猫');
      expect(activeViewerPath(tester), third.path);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'async metadata timestamp update in non-first bucket keeps bucket, selection, and expansion',
    (tester) async {
      configureView(tester);
      final cat = createPhoto(
        'cat-0.jpg',
        dateTaken: '2026-11-10T10:00:00Z',
        species: '豹猫',
      );
      final boar0 = createPhoto(
        'boar-0.jpg',
        dateTaken: '2026-11-10T12:00:00Z',
        species: '野猪',
      );
      final boar1 = createPhoto(
        'boar-1.jpg',
        dateTaken: '2026-11-10T12:00:02Z',
        species: '野猪',
      );
      final boar2 = createPhoto(
        'boar-2.jpg',
        dateTaken: '2026-11-10T12:00:04Z',
        species: '野猪',
      );

      final key = GlobalKey<_RegressionHarnessState>();
      await tester.pumpWidget(
        _RegressionHarness(
          key: key,
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [cat, boar0, boar1, boar2],
          onLoadMetadataAsync: (item, update) async {
            if (item.path == boar1.path) {
              await Future<void>.delayed(const Duration(milliseconds: 20));
              update(
                DetectionItem(
                  filename: item.filename,
                  path: item.path,
                  fileType: item.fileType,
                  dateTaken: '2026-11-10T12:50:00Z',
                  modifiedAt: item.modifiedAt,
                  width: item.width,
                  height: item.height,
                  species: item.species,
                  confidence: item.confidence,
                  detectionBoxes: item.detectionBoxes,
                  detectionData: item.detectionData,
                  validated: item.validated,
                ),
              );
            }
          },
        ),
      );
      await settleFrames(tester);

      await tapBucket(tester, '野猪');
      await tester.tap(find.byTooltip('展开分组'));
      await settleFrames(tester);
      await tester.tap(find.text('boar-1.jpg').first);
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 50)),
      );
      await settleFrames(tester);

      expect(selectedBucketTitle(tester), '野猪');
      expect(activeViewerPath(tester), boar1.path);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'async metadata cluster update in large list preserves selection through preparation',
    (tester) async {
      configureView(tester);
      final items = <DetectionItem>[
        for (var i = 0; i < 518; i++)
          createPhoto(
            'cat-$i.jpg',
            dateTaken:
                '2026-11-10T10:00:${(i % 60).toString().padLeft(2, '0')}Z',
            species: '豹猫',
          ),
        createPhoto(
          'target-a.jpg',
          species: '拒识/Unknown',
          boxes: const [
            DetectionBox(
              species: '拒识/Unknown',
              bbox: [0.1, 0.1, 0.4, 0.4],
              observationId: 'dinov3:target-a',
            ),
          ],
        ),
        createPhoto(
          'target-b.jpg',
          species: '拒识/Unknown',
          boxes: [clusterBox('target-b', 2)],
        ),
      ];

      final key = GlobalKey<_RegressionHarnessState>();
      await tester.pumpWidget(
        _RegressionHarness(
          key: key,
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: items,
          classificationModelPath: 'model.neri.json',
          autoGroup: false,
        ),
      );
      await waitUntilPrepared(tester);
      await settleFrames(tester);

      await tapBucket(tester, '拒识（未聚类）');
      expect(selectedBucketTitle(tester), '拒识（未聚类）');
      expect(activeViewerPath(tester), items[518].path);

      final updatedItems = List<DetectionItem>.from(items);
      updatedItems[518] = createPhoto(
        'target-a.jpg',
        species: '拒识/Unknown',
        boxes: [clusterBox('target-a', 5)],
      );
      key.currentState!.updateItems(updatedItems);
      await waitUntilPrepared(tester);
      await settleFrames(tester);

      expect(selectedBucketTitle(tester), '拒识（簇5）');
      expect(activeViewerPath(tester), items[518].path);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'refresh preserves current selected bucket, file, and expanded group',
    (tester) async {
      configureView(tester);
      final cat = createPhoto(
        'cat-0.jpg',
        dateTaken: '2026-11-10T10:00:00Z',
        species: '豹猫',
      );
      final boar0 = createPhoto(
        'boar-0.jpg',
        dateTaken: '2026-11-10T12:00:00Z',
        species: '野猪',
      );
      final boar1 = createPhoto(
        'boar-1.jpg',
        dateTaken: '2026-11-10T12:00:02Z',
        species: '野猪',
      );

      final key = GlobalKey<_RegressionHarnessState>();
      await tester.pumpWidget(
        _RegressionHarness(
          key: key,
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: [cat, boar0, boar1],
        ),
      );
      await settleFrames(tester);

      await tapBucket(tester, '野猪');
      await tester.tap(find.byTooltip('展开分组'));
      await settleFrames(tester);
      await tester.tap(find.text('boar-1.jpg').first);
      await settleFrames(tester);
      expect(activeViewerPath(tester), boar1.path);

      key.currentState!.refreshWith([
        createPhoto(
          'cat-0.jpg',
          dateTaken: '2026-11-10T10:00:00Z',
          species: '豹猫',
        ),
        createPhoto(
          'boar-0.jpg',
          dateTaken: '2026-11-10T12:00:00Z',
          species: '野猪',
        ),
        createPhoto(
          'boar-1.jpg',
          dateTaken: '2026-11-10T12:00:02Z',
          species: '野猪',
        ),
      ]);
      await settleFrames(tester);

      expect(selectedBucketTitle(tester), '野猪');
      expect(activeViewerPath(tester), boar1.path);
      expect(find.byTooltip('折叠分组'), findsOneWidget);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'transient empty items during load preserves selection for same inputPath and resets when inputPath changes',
    (tester) async {
      configureView(tester);
      final dirA = Directory('${tempDir.path}/dirA')..createSync();
      final dirB = Directory('${tempDir.path}/dirB')..createSync();
      final catA = createPhoto(
        'cat-a.jpg',
        dir: dirA,
        dateTaken: '2026-11-10T10:00:00Z',
        species: '豹猫',
      );
      final boarA0 = createPhoto(
        'boar-a0.jpg',
        dir: dirA,
        dateTaken: '2026-11-10T12:00:00Z',
        species: '野猪',
      );
      final boarA1 = createPhoto(
        'boar-a1.jpg',
        dir: dirA,
        dateTaken: '2026-11-10T12:00:02Z',
        species: '野猪',
      );
      final catB = createPhoto(
        'cat-b.jpg',
        dir: dirB,
        dateTaken: '2026-11-10T10:00:00Z',
        species: '豹猫',
      );
      final boarB = createPhoto(
        'boar-b.jpg',
        dir: dirB,
        dateTaken: '2026-11-10T12:00:00Z',
        species: '野猪',
      );

      final key = GlobalKey<_RegressionHarnessState>();
      await tester.pumpWidget(
        _RegressionHarness(
          key: key,
          apiClient: apiClient,
          initialInputPath: dirA.path,
          initialItems: [catA, boarA0, boarA1],
        ),
      );
      await settleFrames(tester);

      await tapBucket(tester, '野猪');
      await tester.tap(find.byTooltip('展开分组'));
      await settleFrames(tester);
      await tester.tap(find.text('boar-a1.jpg').first);
      await settleFrames(tester);
      expect(selectedBucketTitle(tester), '野猪');
      expect(activeViewerPath(tester), boarA1.path);

      // Transient empty items while reloading the same inputPath.
      key.currentState!.setLoadingItems(loading: true, items: const []);
      await settleFrames(tester);

      key.currentState!.setLoadingItems(
        loading: false,
        items: [catA, boarA0, boarA1],
      );
      await settleFrames(tester);

      expect(selectedBucketTitle(tester), '野猪');
      expect(activeViewerPath(tester), boarA1.path);
      expect(find.byTooltip('折叠分组'), findsOneWidget);

      // Switching inputPath resets selection to the new folder's default.
      key.currentState!.switchInput(dirB.path, [catB, boarB]);
      await settleFrames(tester);

      expect(selectedBucketTitle(tester), '豹猫');
      expect(activeViewerPath(tester), catB.path);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets('unconfirmed DINO noise keeps a mixed file group unconfirmed', (
    tester,
  ) async {
    configureView(tester);
    final items = [
      for (var index = 0; index < 4; index++)
        dinoMixedPhoto(
          'noise-$index.jpg',
          dateTaken: '2026-11-10T12:00:0${index}Z',
        ),
    ];
    await tester.pumpWidget(
      _RegressionHarness(
        apiClient: apiClient,
        initialInputPath: tempDir.path,
        initialItems: items,
      ),
    );
    await settleFrames(tester);

    expect(bucketTitles(tester), ['中亚兔（需人工校验）']);
    expect(selectedBucketTitle(tester), '中亚兔（需人工校验）');
    expect(isSelectedBucketValidated(tester), isFalse);
    expect(find.text('噪声'), findsNothing);
    expect(
      tester
          .widget<IconButton>(
            find.byKey(const ValueKey('manual-rejection-review')),
          )
          .onPressed,
      isNotNull,
    );
    expect(tester.takeException(), isNull);
  });

  testWidgets(
    'confirming mixed DINO noise merges groups into one confirmed bucket',
    (tester) async {
      configureView(tester);
      final key = GlobalKey<_RegressionHarnessState>();
      final initialItems = [
        for (var index = 0; index < 4; index++)
          dinoMixedPhoto(
            'confirmed-a-$index.jpg',
            dateTaken: '2026-11-10T12:00:0${index}Z',
          ),
        for (var index = 0; index < 4; index++)
          dinoMixedPhoto(
            'confirmed-b-$index.jpg',
            dateTaken: '2026-11-10T12:05:0${index}Z',
          ),
      ];
      await tester.pumpWidget(
        _RegressionHarness(
          key: key,
          apiClient: apiClient,
          initialInputPath: tempDir.path,
          initialItems: initialItems,
        ),
      );
      await settleFrames(tester);

      expect(bucketTitles(tester), ['中亚兔（需人工校验）']);
      expect(isSelectedBucketValidated(tester), isFalse);

      DetectionItem reviewedPhoto(String name, String dateTaken) => createPhoto(
        name,
        dateTaken: dateTaken,
        species: '中亚兔',
        validated: true,
        boxes: [
          DetectionBox(
            species: '中亚兔',
            bbox: const [0.1, 0.1, 0.4, 0.4],
            confidence: 0.9,
            observationId: 'dinov3:$name-known',
            feedbackStatus: 'confirmed',
          ),
          DetectionBox(
            species: '中亚兔',
            bbox: const [0.5, 0.5, 0.9, 0.9],
            confidence: 0.3,
            observationId: 'dinov3:$name-noise',
            feedbackStatus: 'confirmed',
          ),
        ],
      );
      final reviewedItems = [
        for (var index = 0; index < 4; index++)
          reviewedPhoto(
            'confirmed-a-$index.jpg',
            '2026-11-10T12:00:0${index}Z',
          ),
        for (var index = 0; index < 4; index++)
          reviewedPhoto(
            'confirmed-b-$index.jpg',
            '2026-11-10T12:05:0${index}Z',
          ),
      ];
      key.currentState!.updateItems(reviewedItems);
      await settleFrames(tester);

      expect(bucketTitles(tester), ['中亚兔']);
      expect(selectedBucketTitle(tester), '中亚兔');
      expect(isSelectedBucketValidated(tester), isTrue);
      expect(
        (selectedBucketTile(tester).subtitle! as Text).data,
        '2 组 / 8 个文件',
      );
      expect(find.text('中亚兔（需人工校验）'), findsNothing);
      expect(find.text('噪声'), findsNothing);
      expect(
        tester
            .widget<Icon>(
              find.byKey(const ValueKey('selected-bucket-selection-mark')),
            )
            .icon,
        Icons.check_circle_rounded,
      );
      expect(tester.takeException(), isNull);
    },
  );
}

class _RegressionHarness extends StatefulWidget {
  const _RegressionHarness({
    this.groupView = defaultValidationGroupView,
    super.key,
    required this.apiClient,
    required this.initialInputPath,
    required this.initialItems,
    this.classificationModelPath,
    this.autoGroup = true,
    this.burstSize = 4,
    this.videoMode = 'fast',
    this.quickMarkSpecies = const <String>['豹猫'],
    this.onLoadMetadataAsync,
    this.hydrateMetadata = false,
  });

  final NeriApiClient apiClient;
  final ValidationGroupView groupView;
  final String initialInputPath;
  final List<DetectionItem> initialItems;
  final String? classificationModelPath;
  final bool autoGroup;
  final int burstSize;
  final String videoMode;
  final List<String> quickMarkSpecies;
  final bool hydrateMetadata;
  final Future<void> Function(
    DetectionItem item,
    void Function(DetectionItem updated) applyUpdate,
  )?
  onLoadMetadataAsync;

  @override
  State<_RegressionHarness> createState() => _RegressionHarnessState();
}

class _RegressionHarnessState extends State<_RegressionHarness> {
  final marks = <(String, String?, String?, int)>[];
  late String _inputPath = widget.initialInputPath;
  late List<DetectionItem> _items = widget.initialItems;
  late int _burstSize = widget.burstSize;
  bool _loading = false;
  int _refreshVersion = 0;

  void setBurstSize(int value) => setState(() => _burstSize = value);

  void updateItems(List<DetectionItem> next) => setState(() => _items = next);

  void refreshWith(List<DetectionItem> next) => setState(() {
    _refreshVersion++;
    _items = next;
  });

  void setLoadingItems({
    required bool loading,
    required List<DetectionItem> items,
  }) => setState(() {
    _loading = loading;
    _items = items;
  });

  void switchInput(String inputPath, List<DetectionItem> items) => setState(() {
    _inputPath = inputPath;
    _items = items;
    _loading = false;
  });

  DetectionItem _markCopy(
    DetectionItem item,
    String action, {
    String? speciesName,
  }) {
    final nextSpecies =
        action == 'update' && speciesName != null && speciesName.isNotEmpty
        ? [speciesName]
        : item.species;
    final nextData = Map<String, dynamic>.from(item.detectionData)
      ..['物种名称'] = nextSpecies.join(',')
      ..['最低置信度'] = '人工校验';
    final updated = item.mergeValidationUpdate(
      DetectionItem(
        filename: item.filename,
        path: item.path,
        fileType: item.fileType,
        dateTaken: item.dateTaken,
        modifiedAt: item.modifiedAt,
        width: item.width,
        height: item.height,
        species: nextSpecies,
        confidence: item.confidence,
        detectionBoxes: item.detectionBoxes,
        detectionData: nextData,
        validated: action == 'unverified' ? null : true,
      ),
    );
    return updated;
  }

  Future<DetectionItem> _markItem(
    DetectionItem item,
    String action, {
    String? speciesName,
    String? speciesCount,
    String? speciesType,
    String? remark,
  }) async {
    marks.add((action, speciesName, speciesCount, 1));
    final updated = _markCopy(item, action, speciesName: speciesName);
    setState(() {
      _items = [
        for (final current in _items)
          if (current.path == updated.path) updated else current,
      ];
    });
    return updated;
  }

  Future<List<DetectionItem>> _markItems(
    List<DetectionItem> items,
    String action, {
    String? speciesName,
    String? speciesCount,
    String? speciesType,
    String? remark,
  }) async {
    marks.add((action, speciesName, speciesCount, items.length));
    final updatedByPath = {
      for (final item in items)
        item.path: _markCopy(item, action, speciesName: speciesName),
    };
    setState(() {
      _items = [
        for (final current in _items) updatedByPath[current.path] ?? current,
      ];
    });
    return [for (final item in items) updatedByPath[item.path]!];
  }

  Future<void> _handleLoadMetadata(DetectionItem item) async {
    final callback = widget.onLoadMetadataAsync;
    if (callback == null) return;
    await callback(item, (updated) {
      if (!mounted) return;
      setState(() {
        _items = [
          for (final current in _items)
            if (current.path == updated.path)
              widget.hydrateMetadata
                  ? current.mergePreviewMetadata(updated)
                  : updated
            else
              current,
        ];
      });
    });
  }

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      home: Scaffold(
        body: SpeciesValidationScreen(
          groupView: widget.groupView,
          apiClient: widget.apiClient,
          classificationModelPath: widget.classificationModelPath,
          videoMode: widget.videoMode,
          inputPath: _inputPath,
          rootInputPath: _inputPath,
          rootItems: _items,
          exportFormatMode: 'ask',
          items: _items,
          loading: _loading,
          refreshVersion: _refreshVersion,
          speciesTypes: const <String, String>{'豹猫': '兽类', '野猪': '兽类'},
          useCombinedConfidence: false,
          minFrameRatio: 0,
          autoGroup: widget.autoGroup,
          collapseGroups: true,
          autoGroupDetectBurst: false,
          autoGroupBurstSize: _burstSize,
          autoGroupGapSeconds: 1800,
          autoSortQuickMarks: false,
          undoSteps: 20,
          quickMarkSpecies: widget.quickMarkSpecies,
          quickMarkRecentHistory: const <String>[],
          quickMarkUsageCounts: const <String, int>{},
          quantityButtons: const <String>['1'],
          exportColumns: const <String>[],
          favoritePhotoPaths: const <String>[],
          favoritePhotoExportMode: favoritePhotoExportAsk,
          emptyPhotoDeleteMode: emptyPhotoDeleteAsk,
          onRefresh: () async {},
          onLoadMetadata: _handleLoadMetadata,
          onOpenExternal: (_) {},
          onMarkItem: _markItem,
          onMarkItems: _markItems,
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
    );
  }
}
