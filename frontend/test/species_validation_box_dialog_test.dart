import 'dart:async';
import 'dart:collection';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart' show LogicalKeyboardKey;
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:neri_flutter/src/api_client.dart';
import 'package:neri_flutter/src/app_theme.dart';
import 'package:neri_flutter/src/main_window.dart';
import 'package:neri_flutter/src/models/job.dart';
import 'package:neri_flutter/src/utils/validation_status.dart';
import 'package:neri_flutter/src/models/settings.dart';
import 'package:neri_flutter/src/screens/species_validation_screen.dart';
import 'package:neri_flutter/src/screens/preview_screen.dart';
import 'package:neri_flutter/src/widgets/detection_media_viewer.dart';
import 'package:neri_flutter/src/widgets/dino_feature_scatter.dart';
import 'package:neri_flutter/src/widgets/sequence_pending_notice.dart';

void main() {
  late Directory directory;
  late String imagePath;

  setUp(() async {
    directory = await Directory.systemTemp.createTemp('neri_box_dialog_');
    imagePath = '${directory.path}/bird.png';
    await File(imagePath).writeAsBytes(
      base64Decode(
        'iVBORw0KGgoAAAANSUhEUgAAAAoAAAAKCAIAAAACUFjqAAAAFUlEQVR4nGP8//8/A27AhEduBEsDAKXjAxF9kqZqAAAAAElFTkSuQmCC',
      ),
    );
  });

  tearDown(() async => directory.delete(recursive: true));

  const sampled = {
    '物种名称': '空',
    'video_mode': 'fast',
    'sequence_completed': true,
    'sequence_status': 'complete',
    'sampled_frames': [0, 165, 329],
    'total_frames': 330,
    'total_frames_processed': 330,
    '检测框': [],
  };

  test(
    'box feedback surfaces UTF-8 detail and keeps the HTTP fallback',
    () async {
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          final body =
              jsonDecode(utf8.decode(request.bodyBytes))
                  as Map<String, dynamic>;
          if (body['action'] == 'update') {
            return http.Response.bytes(
              utf8.encode(jsonEncode({'detail': '该视频检测框暂不支持增量学习'})),
              400,
              headers: const {'content-type': 'application/json'},
            );
          }
          return http.Response('not-json', 400);
        }),
      );
      addTearDown(api.close);
      Future<DinoBoxFeedbackResult> submit(String action) =>
          api.markDinoBoxFeedback(
            inputPath: directory.path,
            filePath: imagePath,
            observationId: 'bird-1',
            action: action,
            feedbackOperationId: 'op-$action',
          );

      await expectLater(
        submit('update'),
        throwsA(
          isA<ApiException>().having(
            (error) => error.message,
            'message',
            '该视频检测框暂不支持增量学习',
          ),
        ),
      );
      await expectLater(
        submit('empty'),
        throwsA(
          isA<http.ClientException>().having(
            (error) => error.message,
            'message',
            'Neri API 请求失败 (400)',
          ),
        ),
      );
    },
  );

  test('box feedback reads the optional video learning message', () {
    Map<String, dynamic> payload({Object? message}) => {
      'operation_id': 'op-1',
      'item': {
        'path': imagePath,
        'filename': 'bird.png',
        'file_type': 'png',
        'species': const ['中亚兔'],
        'detection_boxes': const <Map<String, dynamic>>[],
      },
      if (message != null) 'video_learning_message': message,
    };
    expect(
      DinoBoxFeedbackResult.fromJson(payload()).videoLearningMessage,
      isNull,
    );
    expect(
      DinoBoxFeedbackResult.fromJson(
        payload(message: '   '),
      ).videoLearningMessage,
      isNull,
    );
    expect(
      DinoBoxFeedbackResult.fromJson(
        payload(message: ' 已保存，但本次未参与学习。 '),
      ).videoLearningMessage,
      '已保存，但本次未参与学习。',
    );
  });

  test(
    'legacy feedback reconciles all original boxes without setting validated',
    () {
      DetectionItem legacy(
        List<Map<String, dynamic>> boxes, {
        bool risk = false,
      }) => DetectionItem(
        filename: 'a.jpg',
        path: imagePath,
        fileType: 'jpg',
        validated: false,
        detectionData: {
          '检测框': boxes,
          if (risk) 'annotation_review': {'kind': 'risk'},
        },
      );
      const rabbit = {
        '物种': '中亚兔',
        'feedback_status': 'confirmed',
        'label_source': 'cluster_review',
      };
      const empty = {
        '物种': '空',
        'feedback_status': 'confirmed',
        'label_source': 'box_annotation',
      };
      const automatic = {
        '物种': 'Unknown',
        'false_positive': {'level': 'high', 'exclude': true},
      };
      final complete = legacy([rabbit, empty]);
      expect(complete.effectiveReview, ReviewState.complete);
      expect(complete.validated, isFalse);
      expect(legacy([empty]).effectiveReview, ReviewState.empty);
      expect(legacy([empty], risk: true).effectiveReview, ReviewState.review);
      expect(legacy([rabbit, automatic]).effectiveReview, ReviewState.partial);
      expect(legacy([automatic]).effectiveReview, ReviewState.pending);
      expect(legacy([]).effectiveReview, ReviewState.pending);
      final changed = DetectionItem.fromJson({
        'path': imagePath,
        'review_status': 'partial',
      });
      expect(
        complete.mergeValidationUpdate(changed).reviewSummary('0.47'),
        '部分校验',
      );
      expect(changed.mergePreviewMetadata(complete).reviewStatus, 'partial');
      expect(
        changed.mergeValidationUpdate(legacy([])).effectiveReview,
        ReviewState.pending,
      );
    },
  );

  test(
    'sampled empty video requires a successful run and no hidden targets',
    () {
      DetectionItem video(Map<String, dynamic> extra) => DetectionItem(
        filename: 'a.mov',
        path: 'a.mov',
        fileType: 'mov',
        detectionData: {...sampled, ...extra},
      );
      expect(video({}).sampledWithoutTarget, isTrue);
      expect(video({}).effectiveReview.completed, isFalse);
      for (final extra in [
        {'sequence_status': 'failed'},
        {'sequence_pending': true},
        {'error': 'decode'},
        {'total_frames_processed': 2},
        {'sampled_frames': []},
        {
          '检测框': [
            {'物种': 'Unknown'},
          ],
        },
        {
          'species_votes': {'赤狐': 1},
        },
        {
          'annotation_review': {'kind': 'conflict'},
        },
      ]) {
        expect(video(extra).sampledWithoutTarget, isFalse, reason: '$extra');
      }
    },
  );

  testWidgets(
    'cluster-confirmed burst completes with a sampled video and reopens on undo',
    (tester) async {
      _setSize(tester, 1280);
      final api = NeriApiClient(
        httpClient: MockClient((_) async => _jsonResponse({})),
      );
      addTearDown(api.close);
      for (final i in [1, 2, 3]) {
        File(imagePath).copySync('${directory.path}/$i.png');
      }
      Future<void> show({bool undo = false, bool videoTarget = false}) async {
        final items = [
          for (final i in [1, 2, 3])
            DetectionItem(
              filename: '$i.png',
              path: '${directory.path}/$i.png',
              fileType: 'png',
              dateTaken: '2026-01-01T07:13:0$i',
              width: 10,
              height: 10,
              validated: false,
              species: const ['中亚兔'],
              detectionData: const {
                '物种名称': '中亚兔',
                '最低置信度': '0.473',
                '物种数量': '1',
              },
              detectionBoxes: [
                DetectionBox(
                  species: '中亚兔',
                  bbox: const [1, 1, 8, 8],
                  confidence: 0.473,
                  feedbackStatus: undo && i == 3 ? null : 'confirmed',
                ),
              ],
            ),
          DetectionItem(
            filename: '4.mov',
            path: '${directory.path}/4.mov',
            fileType: 'mov',
            dateTaken: '2026-01-01T07:13:05',
            detectionData: sampled,
            detectionBoxes: videoTarget
                ? const [
                    DetectionBox(species: 'Unknown', bbox: [1, 1, 8, 8]),
                  ]
                : const [],
          ),
        ];
        await tester.pumpWidget(
          _screen(
            api,
            directory.path,
            items.first,
            itemsOverride: items,
            autoGroup: true,
          ),
        );
        await _waitForImage(tester);
      }

      await show();
      expect(find.byIcon(Icons.pending_actions_rounded), findsNothing);
      expect(find.textContaining('置信度: 人工校验'), findsOneWidget);
      await show(undo: true);
      expect(find.byIcon(Icons.pending_actions_rounded), findsOneWidget);
      await show(videoTarget: true);
      expect(find.text('中亚兔（需人工校验）'), findsOneWidget);
      expect(find.text('拒识（未分簇）'), findsNothing);
      expect(find.byIcon(Icons.pending_actions_rounded), findsOneWidget);
    },
  );

  DetectionItem rejectedDinoItem() => DetectionItem(
    filename: 'bird.png',
    path: imagePath,
    fileType: 'png',
    width: 10,
    height: 10,
    species: const ['Unknown'],
    confidence: 0.086,
    detectionData: const {
      '物种名称': 'Unknown',
      '物种数量': '3',
      'sequence_completed': true,
    },
    detectionBoxes: [
      for (final score in [0.171, 0.116, 0.086])
        DetectionBox(
          species: 'Unknown',
          confidence: score,
          bbox: const [0.1, 0.1, 0.7, 0.7],
          candidates: [
            {
              'name': 'Unknown',
              'conf': score,
              'accepted': false,
              'raw_det_conf': 0.94,
              'box_known_score': -1.399,
              'box_threshold': -0.993,
              'sequence_known_score': -1.911,
              'sequence_threshold': -0.332,
              'source': 'dinov3_ridge_within',
            },
            {'name': '备选物种', 'conf': 0.999},
          ],
        ),
    ],
  );

  testWidgets(
    'DINO validation retains all rejected boxes and replaces the confidence slider with readonly scores',
    (tester) async {
      _setSize(tester, 1280);
      final api = NeriApiClient(
        httpClient: MockClient((_) async => _jsonResponse({})),
      );
      addTearDown(api.close);
      await tester.pumpWidget(_screen(api, directory.path, rejectedDinoItem()));
      await _waitForImage(tester);
      final viewer = tester.widget<DetectionMediaViewer>(
        find.byType(DetectionMediaViewer),
      );
      expect(viewer.visibleBoxes.length, 3);
      expect(viewer.visibleBoxes.map((box) => box.species).toSet(), {
        'Unknown',
      });
      expect(find.byType(Slider), findsNothing);
      expect(find.text('显示物种'), findsNothing);
      expect(
        find.byKey(const ValueKey('dino-rejection-single-line')),
        findsOneWidget,
      );
      expect(find.byTooltip('单框 -1.399 < 门限 -0.993（未通过）'), findsNWidgets(3));
      expect(find.byTooltip('序列 -1.911 < 门限 -0.332（未通过）'), findsNWidgets(3));
      expect(find.textContaining('最终拒识 · Unknown'), findsNWidgets(3));
      expect(find.textContaining('物种: Unknown  |  数量: 3'), findsOneWidget);
      expect(
        tester
            .getCenter(find.byKey(const ValueKey('dino-rejection-single-line')))
            .dy,
        closeTo(tester.getCenter(find.byType(Switch)).dy, 1),
      );
      await tester.tap(find.text('其他'));
      await tester.pumpAndSettle();
      final text = tester
          .widgetList<TextField>(find.byType(TextField))
          .map((field) => field.controller?.text)
          .toList();
      expect(text, contains('Unknown'));
      expect(text, contains('全框 ×3'));
      await tester.tap(find.byTooltip('手动填写数量'));
      await tester.pumpAndSettle();
      final countField = find.byKey(const ValueKey('other-species-count'));
      expect(tester.widget<TextField>(countField).controller!.text, '3');
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'DINO preview ignores a stale display confidence threshold and shows readonly gates',
    (tester) async {
      _setSize(tester, 1280);
      final selected = rejectedDinoItem();
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: PreviewScreen(
              inputPath: directory.path,
              items: [selected],
              selectedIndex: 0,
              selectedItem: selected,
              speciesTypes: const {},
              useCombinedConfidence: true,
              showDetections: true,
              onShowDetectionsChanged: (_) {},
              selectedSpeciesFilter: previewAllSpeciesLabel,
              onSpeciesFilterChanged: (_) {},
              confidenceThreshold: 0.95,
              onConfidenceThresholdChanged: (_) =>
                  fail('DINO confidence is readonly'),
              detecting: false,
              loading: false,
              onDetectCurrentImage: (_) {},
              onSelected: (_, _) {},
              onLoadMetadata: (_) async {},
              onRefresh: () async {},
              onOpenExternal: (_) {},
            ),
          ),
        ),
      );
      await _waitForImage(tester);
      final viewer = tester.widget<DetectionMediaViewer>(
        find.byType(DetectionMediaViewer),
      );
      expect(viewer.visibleBoxes.length, 3);
      expect(
        viewer.visibleBoxes.every((box) => box.species == 'Unknown'),
        isTrue,
      );
      expect(find.byType(Slider), findsNothing);
      expect(find.text('显示物种'), findsNothing);
      expect(
        find.byKey(const ValueKey('dino-rejection-single-line')),
        findsOneWidget,
      );
      expect(find.byTooltip('单框 -1.399 < 门限 -0.993（未通过）'), findsNWidgets(3));
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'legacy YOLO validation keeps the confidence slider and filtering',
    (tester) async {
      _setSize(tester, 1280);
      final api = NeriApiClient(
        httpClient: MockClient((_) async => _jsonResponse({})),
      );
      addTearDown(api.close);
      final legacy = DetectionItem(
        filename: 'bird.png',
        path: imagePath,
        fileType: 'png',
        width: 10,
        height: 10,
        confidence: 0.1,
        species: const ['bird'],
        detectionBoxes: const [
          DetectionBox(
            species: 'bird',
            confidence: 0.1,
            bbox: [0.1, 0.1, 0.7, 0.7],
            candidates: [
              {'name': 'bird', 'conf': 0.1},
            ],
          ),
        ],
      );
      await tester.pumpWidget(_screen(api, directory.path, legacy));
      await _waitForImage(tester);
      expect(
        tester
            .widget<DetectionMediaViewer>(find.byType(DetectionMediaViewer))
            .visibleBoxes,
        isEmpty,
      );
      expect(find.byType(Slider), findsOneWidget);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets('legacy preview and validation scan detection boxes linearly', (
    tester,
  ) async {
    _setSize(tester, 1280);
    const belowThreshold = DetectionBox(
      species: 'bird',
      confidence: 0.1,
      bbox: [0.1, 0.1, 0.7, 0.7],
    );
    const withCandidate = DetectionBox(
      species: 'sparrow',
      confidence: 0.1,
      bbox: [0.2, 0.2, 0.8, 0.8],
      candidates: [
        {'name': 'sparrow', 'conf': 0.1},
        {'name': 'bird', 'conf': 0.8},
      ],
    );
    final boxes = _CountingList([
      for (var i = 0; i < 256; i++) ...[belowThreshold, withCandidate],
    ]);
    final rawBoxes = _CountingList([
      for (var i = 0; i < boxes.length; i++)
        {
          'bbox': [i, i, i + 1, i + 1],
        },
    ]);
    final item = DetectionItem(
      filename: 'bird.png',
      path: '${directory.path}/unavailable.png',
      fileType: 'png',
      width: 10,
      height: 10,
      detectionBoxes: boxes,
      detectionData: {'检测框': rawBoxes},
    );

    void expectFilteredBoxes() {
      final viewer = tester.widget<DetectionMediaViewer>(
        find.byType(DetectionMediaViewer),
      );
      expect(viewer.visibleBoxes, hasLength(256));
      expect(viewer.visibleBoxes.every((box) => box.species == 'bird'), isTrue);
      expect(boxes.reads, lessThan(boxes.length * 32));
      expect(rawBoxes.reads, lessThan(rawBoxes.length * 32));
    }

    await tester.pumpWidget(_preview(item, selectedSpecies: 'bird'));
    expectFilteredBoxes();

    final api = NeriApiClient(
      httpClient: MockClient((_) async => _jsonResponse({})),
    );
    addTearDown(api.close);
    boxes.reads = 0;
    rawBoxes.reads = 0;
    await tester.pumpWidget(_screen(api, directory.path, item));
    expectFilteredBoxes();
    await tester.pumpWidget(const SizedBox.shrink());
  });

  testWidgets('Neri preview keeps the legacy toolbar usable when resized', (
    tester,
  ) async {
    _setSize(tester, 1280);
    final item = DetectionItem(
      filename: 'bird.png',
      path: '${directory.path}/unavailable.png',
      fileType: 'png',
      species: const ['bird'],
    );
    double? changedConfidence;
    bool? showDetections;
    DetectionItem? redetected;
    await tester.pumpWidget(
      _preview(
        item,
        onConfidenceChanged: (value) => changedConfidence = value,
        onShowDetectionsChanged: (value) => showDetections = value,
        onDetect: (selected) => redetected = selected,
      ),
    );
    final toggle = find.byType(Switch);
    final slider = find.byType(Slider);
    final detect = find.text('检测当前图像');
    expect(
      tester.getCenter(slider).dy,
      closeTo(tester.getCenter(toggle).dy, 1),
    );
    expect(
      tester.getCenter(detect).dy,
      closeTo(tester.getCenter(toggle).dy, 1),
    );

    for (final width in [600.0, 480.0]) {
      tester.view.physicalSize = Size(width, 900);
      await tester.pump();
      expect(tester.takeException(), isNull);
      expect(tester.getSize(slider).width, greaterThan(100));
      expect(
        tester.getCenter(toggle).dy,
        lessThan(tester.getCenter(slider).dy),
      );
      expect(find.byType(DropdownMenu<String>), findsOneWidget);

      changedConfidence = null;
      await tester.tapAt(
        tester.getCenter(slider) + Offset(tester.getSize(slider).width / 4, 0),
      );
      expect(changedConfidence, greaterThan(0.25));
    }
    await tester.tap(toggle);
    expect(showDetections, isFalse);
    await tester.tap(detect);
    expect(redetected, same(item));
    await tester.pumpWidget(const SizedBox.shrink());
  });

  testWidgets('Neri preview fits large text near the toolbar breakpoint', (
    tester,
  ) async {
    _setSize(tester, 704);
    final item = DetectionItem(
      filename: 'bird.png',
      path: '${directory.path}/unavailable.png',
      fileType: 'png',
    );
    await tester.pumpWidget(_preview(item, textScale: 1.6));
    final slider = find.byType(Slider);
    for (final size in [
      const Size(704, 900),
      const Size(600, 900),
      const Size(480, 420),
      const Size(1024, 900),
    ]) {
      tester.view.physicalSize = size;
      await tester.pump();
      expect(tester.takeException(), isNull);
      expect(tester.getSize(slider).width, greaterThan(100));
      if (size.height == 420) {
        await tester.ensureVisible(slider);
        await tester.pump();
        expect(tester.getRect(slider).bottom, lessThan(size.height));
      }
    }
    await tester.pumpWidget(const SizedBox.shrink());
  });

  testWidgets('a mixed item keeps DINO treatment in preview and validation', (
    tester,
  ) async {
    _setSize(tester, 1280);
    const plainBox = DetectionBox(
      species: 'sparrow',
      confidence: 0.1,
      bbox: [0.1, 0.1, 0.7, 0.7],
    );
    final item = DetectionItem(
      filename: 'bird.png',
      path: '${directory.path}/unavailable.png',
      fileType: 'png',
      width: 10,
      height: 10,
      detectionBoxes: const [
        plainBox,
        DetectionBox(
          species: 'bird',
          confidence: 0.9,
          bbox: [0.2, 0.2, 0.8, 0.8],
          candidates: [
            {'name': 'bird', 'accepted': false, 'box_known_score': 0.1},
          ],
        ),
      ],
    );
    List<DetectionBox> visibleBoxes() => tester
        .widget<DetectionMediaViewer>(find.byType(DetectionMediaViewer))
        .visibleBoxes;
    final scores = find.byKey(const ValueKey('dino-rejection-single-line'));
    final toggle = find.byType(Switch);
    await tester.pumpWidget(
      _preview(item, selectedSpecies: 'bird', confidence: 0.95),
    );
    expect(visibleBoxes().map((box) => box.species), ['sparrow', 'Unknown']);
    expect(find.byType(Slider), findsNothing);
    expect(
      tester.getCenter(scores).dy,
      closeTo(tester.getCenter(toggle).dy, 1),
    );

    tester.view.physicalSize = const Size(480, 900);
    await tester.pump();
    expect(tester.takeException(), isNull);
    expect(tester.getCenter(toggle).dy, lessThan(tester.getCenter(scores).dy));
    expect(tester.getSize(scores).width, greaterThan(300));

    tester.view.physicalSize = const Size(1280, 900);
    final api = NeriApiClient(
      httpClient: MockClient((_) async => _jsonResponse({})),
    );
    addTearDown(api.close);
    await tester.pumpWidget(_screen(api, directory.path, item));
    final filtered = visibleBoxes();
    expect(filtered.map((box) => box.species), ['sparrow', 'Unknown']);
    expect(filtered.first, same(plainBox));
    expect(filtered.last.observationId, startsWith('dinov3:'));
    await tester.pumpWidget(const SizedBox.shrink());
  });

  for (final batch in [false, true]) {
    testWidgets('correct passes active filters to callback batch=$batch', (
      tester,
    ) async {
      _setSize(tester, 1280);
      final api = NeriApiClient(
        httpClient: MockClient((_) async => _jsonResponse({})),
      );
      addTearDown(api.close);
      Map<String, double>? captured;
      double? frameRatio;
      String? entrypoint;
      Future<DetectionItem> markItem(
        DetectionItem item,
        String action, {
        String? speciesName,
        String? speciesCount,
        String? speciesType,
        String? remark,
        String? feedbackOperationId,
        Map<String, double>? confidenceSettings,
        double? minFrameRatio,
      }) async {
        captured = confidenceSettings;
        frameRatio = minFrameRatio;
        entrypoint = 'single';
        return item;
      }

      Future<List<DetectionItem>> markItems(
        List<DetectionItem> items,
        String action, {
        String? speciesName,
        String? speciesCount,
        String? speciesType,
        String? remark,
        String? feedbackOperationId,
        Map<String, double>? confidenceSettings,
        double? minFrameRatio,
      }) async {
        captured = confidenceSettings;
        frameRatio = minFrameRatio;
        entrypoint = 'batch';
        return items;
      }

      final items = <DetectionItem>[];
      for (var index = 0; index < (batch ? 4 : 1); index++) {
        // This test exercises annotation requests, independently of image decoding.
        final path = '${directory.path}/missing-$index.jpg';
        items.add(
          DetectionItem(
            filename: 'IMG_$index.png',
            path: path,
            fileType: 'png',
            dateTaken: '2026-11-13T12:00:0$index',
            width: 10,
            height: 10,
            species: const ['bird'],
            detectionBoxes: const [
              DetectionBox(
                species: 'bird',
                confidence: 0.95,
                bbox: [0, 0, 8, 8],
              ),
            ],
          ),
        );
      }
      await tester.pumpWidget(
        _screen(
          api,
          directory.path,
          items.first,
          itemsOverride: items,
          autoGroup: batch,
          minFrameRatio: 0.3,
          onMarkItem: markItem,
          onMarkItems: markItems,
        ),
      );
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 50)),
      );
      await tester.pumpAndSettle();
      final previousConfidence = tester
          .widget<Slider>(find.byType(Slider))
          .value;
      tester.widget<Slider>(find.byType(Slider)).onChanged!(0.8);
      await tester.pumpAndSettle();
      await tester.tap(find.text('正确').first);
      await tester.pump();
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 50)),
      );
      await tester.pump();
      expect(entrypoint, batch ? 'batch' : 'single');
      expect(captured?['global'], 0.8);
      expect(frameRatio, 0.3);
      tester.widget<Slider>(find.byType(Slider)).onChanged!(previousConfidence);
      await tester.pump(const Duration(seconds: 5));
      await tester.pumpWidget(const SizedBox.shrink());
      await tester.runAsync(() async {
        imageCache.clear();
        imageCache.clearLiveImages();
        await Future<void>.delayed(const Duration(milliseconds: 100));
      });
    });
  }

  test('resolveDinoValidationModelPath accepts dinov3 only', () {
    ModelInfo model(String backend, String path) =>
        ModelInfo(name: 'model', path: path, backend: backend);

    expect(
      resolveDinoValidationModelPath(
        model('dinov3', 'model.dinov3'),
        'model.dinov3',
      ),
      'model.dinov3',
    );
    expect(
      resolveDinoValidationModelPath(model('yolo', 'model.pt'), 'model.pt'),
      isNull,
    );
    expect(
      resolveDinoValidationModelPath(model('dinov3', 'model.dinov3'), '   '),
      isNull,
    );
    expect(resolveDinoValidationModelPath(null, 'model.dinov3'), isNull);
  });

  DetectionItem item({String? observationId = 'bird-1'}) => DetectionItem(
    filename: 'bird.png',
    path: imagePath,
    fileType: 'png',
    width: 10,
    height: 10,
    species: const ['中亚兔'],
    confidence: 0.752,
    detectionBoxes: [
      DetectionBox(
        species: '中亚兔',
        predictedSpecies: '中亚兔',
        confidence: 0.752,
        bbox: const [0.2, 0.2, 0.8, 0.8],
        observationId: observationId,
        candidates: const [
          {'name': '中亚兔', 'conf': 0.752},
        ],
      ),
    ],
  );

  testWidgets(
    'offline TGEF boxes support geometry, relabelling, empty and undo without learning',
    (tester) async {
      _setSize(tester, 1280);
      final writes = <Map<String, dynamic>>[];
      final previous = <Map<String, dynamic>>[];
      var saved = <String, dynamic>{
        'species': '中亚兔',
        'bbox': [.2, .2, .8, .8],
        'candidates': [
          {
            'name': '中亚兔',
            'inference_recipe': 'tgef',
            'known_score': 1.4,
            'accepted': true,
          },
        ],
      };
      Map<String, dynamic> record() => {
        'filename': 'bird.png',
        'path': imagePath,
        'file_type': 'png',
        'width': 10,
        'height': 10,
        'species': [saved['species']],
        'detection_boxes': [saved],
      };
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          expect(request.method, 'POST');
          final body =
              jsonDecode(utf8.decode(request.bodyBytes))
                  as Map<String, dynamic>;
          expect(body, isNot(contains('classification_model_path')));
          writes.add(body);
          if (request.url.path.endsWith('/revert')) {
            saved = previous.removeLast();
          } else {
            expect(request.url.path, endsWith('/feedback/box'));
            expect(body['observation_id'], startsWith('dinov3:'));
            previous.add(saved);
            saved = {
              ...saved,
              'observation_id': body['observation_id'],
              if (body['bbox'] != null) 'bbox': body['bbox'],
              if (body['action'] == 'update') 'species': body['species_name'],
              if (body['action'] == 'empty') 'species': '空',
              if (body['action'] != 'geometry') 'feedback_status': 'confirmed',
            };
          }
          return _jsonResponse({
            'operation_id': body['feedback_operation_id'],
            'item': record(),
          });
        }),
      );
      addTearDown(api.close);
      final original = DetectionItem.fromJson(record());
      await tester.pumpWidget(
        _screen(api, directory.path, original, classificationModelPath: null),
      );
      await _waitForImage(tester);
      await _openBoxDetails(tester);
      expect(find.text('检测框详情'), findsOneWidget);
      expect(find.byType(DinoFeatureExplanationPanel), findsNothing);
      expect(
        tester
            .widget<OutlinedButton>(find.widgetWithText(OutlinedButton, '修改物种'))
            .onPressed,
        isNotNull,
      );
      await tester.tap(find.text('关闭'));
      await tester.pumpAndSettle();
      expect(writes, isEmpty);
      final center = tester.getCenter(find.byType(Image));
      await tester.tapAt(center, kind: PointerDeviceKind.mouse);
      await tester.pumpAndSettle();
      await tester.dragFrom(
        center,
        const Offset(32, 0),
        kind: PointerDeviceKind.mouse,
      );
      await tester.pumpAndSettle();
      expect(writes.single['action'], 'geometry');
      expect(writes.single['previous_bbox'], [.2, .2, .8, .8]);
      await _openBoxMenu(tester);
      expect(find.text('联动标空'), findsOneWidget);
      await tester.tap(find.widgetWithText(MenuItemButton, '修改物种'));
      await tester.pumpAndSettle();
      await tester.enterText(
        find.descendant(
          of: find.byType(AlertDialog),
          matching: find.byType(TextField),
        ),
        '赤狐',
      );
      await tester.tap(find.text('确定'));
      await tester.pumpAndSettle();
      expect(writes.last['species_name'], '赤狐');
      await _openBoxMenu(tester);
      expect(find.text('联动标空'), findsNothing);
      await tester.tap(find.widgetWithText(MenuItemButton, '空'));
      await tester.pumpAndSettle();
      expect(writes.last['action'], 'empty');
      expect(saved['species'], '空');
      // Selecting a model later must not associate earlier local edits with it.
      await tester.pumpWidget(
        _screen(
          api,
          directory.path,
          DetectionItem.fromJson(record()),
          classificationModelPath: 'another.neri.json',
        ),
      );
      await tester.pumpAndSettle();
      for (final expected in ['赤狐', '中亚兔', '中亚兔']) {
        await tester.tap(find.byTooltip('撤回上一步校验'));
        await tester.pumpAndSettle();
        expect(saved['species'], expected);
      }
      expect(saved['bbox'], [.2, .2, .8, .8]);
      expect(writes, hasLength(6));
    },
  );

  testWidgets(
    'select, move, resize and undo one box without changing the photo label',
    (tester) async {
      _setSize(tester, 1280);
      final requests = <Map<String, dynamic>>[];
      final history = <List<double>>[];
      var coords = [0.2, 0.2, 0.8, 0.8];
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          final body = jsonDecode(request.body) as Map<String, dynamic>;
          requests.add(body);
          if (request.url.path.endsWith('/revert')) {
            coords = history.removeLast();
          } else {
            history.add(coords);
            coords = List<double>.from(body['bbox'] as List);
          }
          return _jsonResponse({
            'operation_id': body['feedback_operation_id'],
            'item': {
              'filename': 'bird.png',
              'path': imagePath,
              'file_type': 'png',
              'species': ['中亚兔'],
              'detection_boxes': [
                {
                  'species': '中亚兔',
                  'observation_id': 'bird-1',
                  'bbox': coords,
                  'confidence': 0.752,
                },
              ],
            },
          });
        }),
      );
      addTearDown(api.close);
      await tester.pumpWidget(
        _screen(
          api,
          directory.path,
          item(),
          onMarkItems:
              (
                items,
                action, {
                speciesName,
                speciesCount,
                speciesType,
                remark,
              }) async {
                fail('box undo must not unverify the photo');
              },
        ),
      );
      await _waitForImage(tester);
      final image = find.byType(Image);
      final center = tester.getCenter(image);
      final side = tester.getSize(image).shortestSide;
      DetectionMediaViewer viewer() => tester.widget<DetectionMediaViewer>(
        find.byType(DetectionMediaViewer),
      );
      await tester.tapAt(center, kind: PointerDeviceKind.mouse);
      await tester.pumpAndSettle();
      expect(viewer().selectedObservationId, 'bird-1');
      expect(find.byType(AlertDialog), findsNothing);
      expect(requests, isEmpty);
      final mouse = await tester.startGesture(
        center,
        kind: PointerDeviceKind.mouse,
      );
      await mouse.moveBy(Offset(side * .1, 0));
      await tester.pump();
      expect(requests, isEmpty);
      await mouse.up();
      await tester.pumpAndSettle();
      expect(requests.single['action'], 'geometry');
      expect(requests.single['observation_id'], 'bird-1');
      expect(requests.single['previous_bbox'], [.2, .2, .8, .8]);
      expect(coords[0], closeTo(.3, .001));
      expect(coords[2], closeTo(.9, .001));
      expect(viewer().visibleBoxes.single.bbox, coords);
      final moved = coords;
      await tester.dragFrom(
        center + Offset(side * .4, side * .3),
        Offset(side, side),
        kind: PointerDeviceKind.mouse,
      );
      await tester.pumpAndSettle();
      expect(requests.length, 2);
      expect(requests.last['previous_bbox'], moved);
      expect(coords[0], closeTo(.3, .001));
      expect(coords[2], 1);
      expect(coords[3], 1);
      for (final expected in [
        moved,
        [.2, .2, .8, .8],
      ]) {
        await tester.tap(find.byIcon(Icons.undo_rounded));
        await tester.pumpAndSettle();
        expect(viewer().visibleBoxes.single.bbox, expected);
      }
      expect(requests.length, 4);
      expect(
        requests[2]['feedback_operation_id'],
        requests[1]['feedback_operation_id'],
      );
      expect(
        requests[3]['feedback_operation_id'],
        requests[0]['feedback_operation_id'],
      );
    },
  );

  for (final reloadFails in [false, true]) {
    testWidgets(
      'stale drag reloads only this file and never retries the write (reloadFails=$reloadFails)',
      (tester) async {
        _setSize(tester, 1280);
        final writes = <Map<String, dynamic>>[];
        var reads = 0;
        final published = <DetectionItem>[];
        var refreshes = 0;
        const latest = [.3, .2, .9, .8];
        Map<String, dynamic> snapshot(List<double> coords) => {
          'filename': 'bird.png',
          'path': imagePath,
          'file_type': 'png',
          'species': ['中亚兔'],
          'detection_boxes': [
            {'species': '中亚兔', 'observation_id': 'bird-1', 'bbox': coords},
          ],
        };
        final api = NeriApiClient(
          httpClient: MockClient((request) async {
            if (request.method == 'GET') {
              reads++;
              expect(request.url.path, '/api/preview/item');
              expect(request.url.queryParameters['file_path'], imagePath);
              if (reloadFails) return http.Response('offline', 503);
              return _jsonResponse(snapshot(latest));
            }
            final body =
                jsonDecode(utf8.decode(request.bodyBytes))
                    as Map<String, dynamic>;
            writes.add(body);
            if (writes.length == 1) {
              return http.Response(
                '{"detail":"previous_bbox is stale and does not match the current box"}',
                400,
              );
            }
            return _jsonResponse({
              'operation_id': body['feedback_operation_id'],
              'item': snapshot(List<double>.from(body['bbox'] as List)),
            });
          }),
        );
        addTearDown(api.close);
        await tester.pumpWidget(
          _screen(
            api,
            directory.path,
            item(),
            onItemUpdated: published.add,
            onRefresh: () async {
              refreshes++;
            },
          ),
        );
        await _waitForImage(tester);
        final center = tester.getCenter(find.byType(Image));
        await tester.tapAt(center);
        await tester.pumpAndSettle();
        await tester.dragFrom(
          center,
          const Offset(30, 0),
          kind: PointerDeviceKind.mouse,
        );
        await tester.pumpAndSettle();
        expect(writes, hasLength(1));
        expect(reads, 1);
        expect(refreshes, 0);
        expect(find.textContaining('previous_bbox'), findsNothing);
        expect(
          find.textContaining(reloadFails ? '自动刷新失败' : '已加载最新位置'),
          findsOneWidget,
        );
        final viewer = tester.widget<DetectionMediaViewer>(
          find.byType(DetectionMediaViewer),
        );
        expect(
          viewer.visibleBoxes.single.bbox,
          reloadFails ? [.2, .2, .8, .8] : latest,
        );
        expect(
          tester
              .widget<IconButton>(
                find.widgetWithIcon(IconButton, Icons.undo_rounded),
              )
              .onPressed,
          isNull,
        );
        if (reloadFails) {
          expect(published, isEmpty);
        } else {
          expect(published.single.detectionBoxes.single.bbox, latest);
          await tester.dragFrom(
            center,
            const Offset(-30, 0),
            kind: PointerDeviceKind.mouse,
          );
          await tester.pumpAndSettle();
          expect(writes, hasLength(2));
          expect(writes.last['previous_bbox'], latest);
          expect(
            published.last.detectionBoxes.single.bbox,
            writes.last['bbox'],
          );
        }
        expect(tester.takeException(), isNull);
      },
    );
  }

  testWidgets(
    'a refresh during drag cannot authorize an edit based on old bounds',
    (tester) async {
      _setSize(tester, 1280);
      final fresh = <String, dynamic>{
        'filename': 'bird.png',
        'path': imagePath,
        'file_type': 'png',
        'width': 10,
        'height': 10,
        'species': ['中亚兔'],
        'detection_boxes': [
          {
            'species': '中亚兔',
            'observation_id': 'bird-1',
            'bbox': [.3, .2, .9, .8],
          },
        ],
      };
      final methods = <String>[];
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          methods.add(request.method);
          return _jsonResponse(fresh);
        }),
      );
      addTearDown(api.close);
      await tester.pumpWidget(_screen(api, directory.path, item()));
      await _waitForImage(tester);
      final center = tester.getCenter(find.byType(Image));
      await tester.tapAt(center, kind: PointerDeviceKind.mouse);
      await tester.pumpAndSettle();
      final drag = await tester.startGesture(
        center,
        kind: PointerDeviceKind.mouse,
      );
      await drag.moveBy(const Offset(32, 0));
      await tester.pump();
      await tester.pumpWidget(
        _screen(api, directory.path, DetectionItem.fromJson(fresh)),
      );
      await drag.up();
      await tester.pumpAndSettle();
      expect(methods, ['GET']);
      expect(
        tester
            .widget<DetectionMediaViewer>(find.byType(DetectionMediaViewer))
            .visibleBoxes
            .single
            .bbox,
        [.3, .2, .9, .8],
      );
      expect(find.textContaining('本次拖动未保存'), findsOneWidget);
    },
  );

  testWidgets('a failed drag keeps the saved box and creates no undo entry', (
    tester,
  ) async {
    _setSize(tester, 1280);
    var writes = 0;
    final api = NeriApiClient(
      httpClient: MockClient((request) async {
        writes++;
        return http.Response('{"detail":"stale box"}', 400);
      }),
    );
    addTearDown(api.close);
    await tester.pumpWidget(_screen(api, directory.path, item()));
    await _waitForImage(tester);
    final center = tester.getCenter(find.byType(Image));
    await tester.tapAt(center);
    await tester.pumpAndSettle();
    await tester.dragFrom(center, const Offset(25, 30));
    await tester.pumpAndSettle();
    expect(writes, 1);
    final viewer = tester.widget<DetectionMediaViewer>(
      find.byType(DetectionMediaViewer),
    );
    expect(viewer.visibleBoxes.single.bbox, [.2, .2, .8, .8]);
    expect(find.text('检测框反馈失败：stale box'), findsOneWidget);
    final undo = tester.widget<IconButton>(
      find.widgetWithIcon(IconButton, Icons.undo_rounded),
    );
    expect(undo.onPressed, isNull);
  });

  testWidgets(
    'box feedback shows the backend video learning notice after saving',
    (tester) async {
      _setSize(tester, 1280);
      const notice = '该视频帧已保存为人工确认，但同轨迹同物种已满足取帧上限，本次未参与学习。';
      final requests = <Map<String, dynamic>>[];
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          final body =
              jsonDecode(utf8.decode(request.bodyBytes))
                  as Map<String, dynamic>;
          requests.add(body);
          return _jsonResponse({
            'operation_id': body['feedback_operation_id'],
            'video_learning_message': notice,
            'item': {
              'path': imagePath,
              'filename': 'bird.png',
              'file_type': 'png',
              'species': const ['空'],
              'detection_boxes': [
                {
                  'observation_id': 'bird-1',
                  'species': '空',
                  'feedback_status': 'confirmed',
                  'bbox': [.2, .2, .8, .8],
                },
              ],
            },
          });
        }),
      );
      addTearDown(api.close);
      await tester.pumpWidget(_screen(api, directory.path, item()));
      await _waitForImage(tester);
      await _openBoxMenu(tester);
      await tester.tap(
        find.descendant(
          of: find.byType(MenuItemButton),
          matching: find.text('空'),
        ),
      );
      await tester.pumpAndSettle();

      expect(requests.single['action'], 'empty');
      expect(find.text(notice), findsOneWidget);
      expect(find.textContaining('检测框反馈失败'), findsNothing);
      expect(tester.takeException(), isNull);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'score click shows a hidden rejection and can inspect a discarded box without restoring it',
    (tester) async {
      _setSize(tester, 1400);
      final calls = <String>[];
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          calls.add(request.url.path);
          return _jsonResponse({});
        }),
      );
      addTearDown(api.close);
      final photo = DetectionItem.fromJson({
        'path': imagePath,
        'filename': 'bird.png',
        'file_type': 'png',
        'species': ['Unknown'],
        'detection_data': {'sequence_completed': true},
        'detection_boxes': [
          {
            'species': '空',
            'feedback_status': 'confirmed',
            'bbox': [.05, .1, .25, .4],
          },
          {
            'species': 'Unknown',
            'bbox': [.55, .45, .9, .8],
            'candidates': [
              {
                'inference_recipe': 'tgef',
                'known_score': -2.692,
                'threshold': -1.018,
                'accepted': false,
              },
            ],
          },
        ],
      });
      await tester.pumpWidget(_screen(api, directory.path, photo));
      await _waitForImage(tester);
      final toggle = find.byType(Switch).first;
      if (tester.widget<Switch>(toggle).value) await tester.tap(toggle);
      await tester.pumpAndSettle();
      final score = find.text('TGEF -2.692 < -1.018');
      await tester.ensureVisible(score);
      await tester.pumpAndSettle();
      await tester.tap(score);
      await tester.pumpAndSettle();
      expect(tester.widget<Switch>(toggle).value, isTrue);
      final marker = find.byKey(const ValueKey('score-box-1'));
      expect(marker, findsOneWidget);
      expect(
        tester.getCenter(marker).dx,
        greaterThan(tester.getCenter(find.byType(Image)).dx),
      );
      final first = find.byKey(const ValueKey('locate-detection-0'));
      await tester.ensureVisible(first);
      await tester.pumpAndSettle();
      await tester.tap(first);
      await tester.pumpAndSettle();
      expect(marker, findsNothing);
      expect(find.text('#1 · 已标空'), findsOneWidget);
      expect(
        tester
            .widget<DetectionMediaViewer>(find.byType(DetectionMediaViewer))
            .visibleBoxes
            .single
            .species,
        'Unknown',
      );
      expect(calls, isEmpty);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'file and box menus share row height, rounded icons and dividers',
    (tester) async {
      _setSize(tester, 1280);
      final api = NeriApiClient(
        httpClient: MockClient((_) async => _jsonResponse({})),
      );
      addTearDown(api.close);
      await tester.pumpWidget(_screen(api, directory.path, item()));
      await _waitForImage(tester);
      await _openBoxMenu(tester, tester.getCenter(find.text('bird.png').first));
      final fileAction = find.widgetWithText(MenuItemButton, '批量标记为空');
      expect(fileAction, findsOneWidget);
      final height = tester.getSize(fileAction).height;
      final center = tester.getCenter(find.byType(Image));
      await tester.tapAt(center);
      await tester.pumpAndSettle();
      await _openBoxMenu(tester, center);
      for (final entry in const {
        '空': Icons.hide_image_rounded,
        '修改物种': Icons.edit_note_rounded,
        '详细信息': Icons.info_rounded,
      }.entries) {
        final action = find.widgetWithText(MenuItemButton, entry.key);
        expect(tester.getSize(action).height, height);
        expect(
          find.descendant(of: action, matching: find.byIcon(entry.value)),
          findsOneWidget,
        );
      }
      final menu = find
          .ancestor(
            of: find.text('详细信息'),
            matching: find.byType(SingleChildScrollView),
          )
          .first;
      expect(
        find.descendant(of: menu, matching: find.byType(Divider)),
        findsOneWidget,
      );
    },
  );

  testWidgets('an already reviewed seed reloads without a second write', (
    tester,
  ) async {
    _setSize(tester, 1280);
    final calls = <String>[];
    final refreshed = <String>[];
    final client = NeriApiClient(
      httpClient: MockClient((request) async {
        calls.add(request.url.pathSegments.last);
        return http.Response.bytes(
          utf8.encode(jsonEncode({'detail': '目标已人工标注，请勿联动覆盖'})),
          400,
        );
      }),
    );
    addTearDown(client.close);
    await tester.pumpWidget(
      _screen(
        client,
        directory.path,
        item(),
        autoGroup: true,
        itemsOverride: [
          item(),
          DetectionItem(
            path: '${directory.path}/next.png',
            filename: 'next.png',
            fileType: 'png',
            species: const ['中亚兔'],
            detectionBoxes: item(observationId: 'bird-2').detectionBoxes,
          ),
        ],
        onRefreshChangedPaths: (paths) async => refreshed.addAll(paths),
      ),
    );
    await _waitForImage(tester);
    await _openBoxMenu(tester);
    await tester.tap(find.text('联动标空'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('连拍组对应框'));
    await tester.pumpAndSettle();
    expect(calls, ['review']);
    expect(refreshed, [imagePath]);
    expect(find.textContaining('未重复标空'), findsOneWidget);
    await tester.pumpWidget(const SizedBox.shrink());
  });

  for (final (model, tracks) in <(String?, bool)>[
    ('model.dino', false),
    (null, false),
    ('model.dino', true),
  ]) {
    testWidgets(
      'linked empty previews the current burst and undoes one operation ($model, track=$tracks)',
      (tester) async {
        _setSize(tester, 1280);
        final secondPath = '${directory.path}/other.png';
        File(imagePath).copySync(secondPath);
        final calls = <String>[];
        final refreshedPaths = <String>[];
        var fullRefreshCount = 0;
        final pending = Completer<void>();
        List<Map<String, dynamic>> batchRows(bool empty) => [
          for (final (i, name) in ['bird.png', 'other.png'].indexed)
            {
              'filename': name,
              'path': i == 0 ? imagePath : secondPath,
              'file_type': 'png',
              'species': [empty ? '空' : '中亚兔'],
              'detection_data': {
                '物种名称': empty ? '空' : '中亚兔',
                'sequence_completed': true,
              },
              'detection_boxes': [
                {
                  'species': empty ? '空' : '中亚兔',
                  'observation_id': 'bird-${i + 1}',
                  'bbox': [.2, .2, .8, .8],
                  if (empty) 'feedback_status': 'confirmed',
                  'candidates': [
                    {
                      'source': 'dinov3_ridge_within',
                      'name': 'Unknown',
                      'accepted': false,
                    },
                  ],
                },
              ],
            },
        ];
        final second = DetectionItem(
          path: secondPath,
          filename: 'other.png',
          fileType: 'png',
          species: const ['中亚兔'],
          detectionBoxes: item(observationId: 'bird-2').detectionBoxes,
        );
        final api = NeriApiClient(
          httpClient: MockClient((request) async {
            final endpoint = request.url.pathSegments.last;
            calls.add(endpoint);
            final body = jsonDecode(request.body) as Map<String, dynamic>;
            if (endpoint == 'review' || endpoint == 'revert') {
              expect(body['classification_model_path'], model);
              if (model == null) {
                expect(body.containsKey('classification_model_path'), isFalse);
              }
            }
            if (endpoint == 'review') {
              expect(body['scope'], 'burst');
              expect(body['track_review'], isTrue);
              expect(
                body['burst_paths'],
                unorderedEquals([imagePath, secondPath]),
              );
              expect(body['observation_id'], 'bird-1');
              return _jsonResponse({
                'review_id': 'session',
                if (tracks) 'track_review': true,
                'candidates': [
                  for (var i = 0; i < (tracks ? 1 : 2); i++)
                    {
                      if (tracks) ...{
                        'track_id': 'event:a:track_1',
                        'linked_count': 2,
                        'linked_file_count': 2,
                        'linked_paths': [imagePath, secondPath],
                      },
                      'path': i == 0 ? imagePath : secondPath,
                      'bbox': [.2, .2, .8, .8],
                      'seed': i == 0,
                      'score': i == 0 ? 1 : .87,
                      'species': '中亚兔',
                      'observation_id': 'bird-${i + 1}',
                      'reason': '轨迹相同',
                    },
                ],
              });
            }
            if (endpoint == 'apply') {
              expect(body['review_id'], 'session');
              expect(body['observation_ids'], [
                'bird-1',
                if (!tracks) 'bird-2',
              ]);
              return _jsonResponse({
                'operation_id': 'fp:batch',
                'paths': [imagePath, secondPath],
                'items': batchRows(true),
                'count': 2,
              });
            }
            expect(endpoint, 'revert');
            expect(body['feedback_operation_id'], 'fp:batch');
            return _jsonResponse({
              'operation_id': 'fp:batch',
              'paths': [imagePath, secondPath],
              'items': batchRows(false),
              'restored_count': 2,
            });
          }),
        );
        addTearDown(api.close);
        final first = item();
        await tester.pumpWidget(
          _screen(
            api,
            directory.path,
            first,
            classificationModelPath: model,
            itemsOverride: [first, second],
            autoGroup: true,
            onRefresh: () async => fullRefreshCount++,
            onRefreshChangedPaths: (paths) async {
              refreshedPaths.addAll(paths);
              await pending.future;
            },
          ),
        );
        await _waitForImage(tester);
        await _openBoxMenu(tester);
        await tester.tap(find.text('联动标空'));
        await tester.pumpAndSettle();
        expect(find.text('同机位相似框'), findsOneWidget);
        await tester.tap(find.text('连拍组对应框'));
        await tester.pumpAndSettle();
        expect(calls, ['review']);
        expect(
          find.byKey(const ValueKey('fp-review-dialog')),
          findsOneWidget,
          reason: tester
              .widgetList<Text>(find.byType(Text))
              .map((e) => e.data)
              .whereType<String>()
              .where((s) => s.contains('失败'))
              .join(' '),
        );
        for (var i = 0; i < 8; i++) {
          await tester.runAsync(
            () => Future<void>.delayed(const Duration(milliseconds: 10)),
          );
          await tester.pump();
        }
        if (tracks) {
          expect(find.text('连拍组联动标空复核'), findsOneWidget);
          expect(find.text('总影响 2 框 / 1 轨迹'), findsOneWidget);
          expect(
            find.byKey(const ValueKey('fp-candidate-card-1')),
            findsNothing,
          );
        }
        for (final key in [
          if (!tracks) 'fp-select-all',
          'fp-batch-submit',
          'fp-confirm-batch',
        ]) {
          await tester.tap(find.byKey(ValueKey(key)));
          await tester.pumpAndSettle();
        }
        expect(calls, ['review', 'apply']);
        final viewer = tester.widget<DetectionMediaViewer>(
          find.byType(DetectionMediaViewer),
        );
        expect(viewer.item.detectionBoxes.single.species, '空');
        expect(viewer.visibleBoxes, isEmpty);
        expect(pending.isCompleted, isFalse);
        expect(fullRefreshCount, 0);
        expect(refreshedPaths.toSet(), {imagePath, secondPath});
        refreshedPaths.clear();
        await tester.tap(find.byIcon(Icons.undo_rounded));
        await tester.pumpAndSettle();
        expect(calls, ['review', 'apply', 'revert']);
        expect(
          tester
              .widget<DetectionMediaViewer>(find.byType(DetectionMediaViewer))
              .item
              .detectionBoxes
              .single
              .species,
          '中亚兔',
        );
        pending.complete();
        await tester.pumpAndSettle();
        expect(fullRefreshCount, 0);
        expect(refreshedPaths.toSet(), {imagePath, secondPath});
        await tester.pumpWidget(const SizedBox.shrink());
      },
    );
  }

  for (final outcome in ['merge', 'failure', 'cancel', 'early']) {
    testWidgets(
      'box menu starts a single progressive camera review ($outcome)',
      (tester) async {
        _setSize(tester, 1280);
        final searches = <Map<String, dynamic>>[];
        final cancelled = <String>[];
        final applied = <String, dynamic>{};
        final ready = Completer<void>();
        final candidates =
            _reviewResult(
                  reviewId: 'quick',
                  seedPath: imagePath,
                  secondPath: imagePath,
                )['candidates']
                as List;
        final api = NeriApiClient(
          httpClient: MockClient((request) async {
            if (request.method == 'POST' &&
                request.url.path.endsWith('/search')) {
              searches.add(
                jsonDecode(utf8.decode(request.bodyBytes))
                    as Map<String, dynamic>,
              );
              if (searches.length == 1) {
                return _jsonResponse(
                  _searchJob(
                    jobId: 'fast',
                    state: 'done',
                    result: {
                      'review_id': 'quick',
                      'can_refine': true,
                      'candidates': [candidates.first],
                    },
                  ),
                );
              }
              return _jsonResponse(
                _searchJob(jobId: 'deep', state: 'running', progress: 0.42),
              );
            }
            if (request.method == 'GET' &&
                request.url.path.endsWith('/search/deep')) {
              await ready.future;
              return _jsonResponse(
                _searchJob(
                  jobId: 'deep',
                  state: outcome == 'failure' ? 'error' : 'done',
                  result: {
                    'review_id': 'combined',
                    'matched_ids': [],
                    'candidates': [candidates.last],
                  },
                ),
              );
            }
            if (request.url.path.endsWith('/apply')) {
              applied.addAll(
                jsonDecode(utf8.decode(request.bodyBytes))
                    as Map<String, dynamic>,
              );
              return _jsonResponse({
                'operation_id': 'fp:merged',
                'paths': [imagePath],
                'items': [],
                'count': (applied['observation_ids'] as List).length,
              });
            }
            if (request.method == 'DELETE') {
              cancelled.add(request.url.pathSegments.last);
              return _jsonResponse({'discarded': true});
            }
            return http.Response.bytes(File(imagePath).readAsBytesSync(), 200);
          }),
        );
        addTearDown(api.close);
        await tester.pumpWidget(_screen(api, directory.path, item()));
        await _waitForImage(tester);
        await _openBoxMenu(tester);
        await tester.tap(find.text('联动标空'));
        await tester.pumpAndSettle();
        expect(find.text('深度搜索（固定背景）'), findsNothing);
        await tester.tap(find.text('同机位相似框'));
        await tester.pumpAndSettle();
        expect(searches.first['scope'], 'camera');
        expect(searches.first['progressive'], isTrue);
        expect(searches.last, {'scope': 'refine', 'review_id': 'quick'});
        expect(searches, hasLength(2));
        expect(find.byKey(const ValueKey('fp-review-dialog')), findsOneWidget);
        final bar = find.byKey(const ValueKey('fp-camera-progress-bar'));
        expect(tester.widget<LinearProgressIndicator>(bar).value, 0.42);
        expect(find.text('42%'), findsOneWidget);
        final added = find.byKey(const ValueKey('fp-candidate-checkbox-1'));
        expect(added, findsNothing);
        final overlay = find.byKey(const ValueKey('fp-original-box-overlay'));
        for (var i = 0; i < 80 && overlay.evaluate().isEmpty; i++) {
          await tester.runAsync(
            () => Future<void>.delayed(const Duration(milliseconds: 10)),
          );
          await tester.pump();
        }
        expect(overlay, findsOneWidget);
        if (outcome == 'merge' || outcome == 'failure') {
          ready.complete();
          await tester.pump(const Duration(milliseconds: 400));
          await tester.pumpAndSettle();
          expect(bar, findsNothing);
        }
        if (outcome == 'merge') {
          expect(find.text('重叠 ×2'), findsOneWidget);
          await tester.tap(find.byKey(const ValueKey('overlap-member-bird-2')));
          await tester.pumpAndSettle();
          expect(tester.widget<Checkbox>(added).value, isFalse);
          await tester.tap(added);
          await tester.pumpAndSettle();
        } else if (outcome == 'failure') {
          expect(find.textContaining('仍可使用快速结果'), findsOneWidget);
          expect(added, findsNothing);
        }
        if (outcome == 'cancel') {
          await tester.tap(find.byKey(const ValueKey('fp-review-cancel')));
        } else {
          await tester.tap(find.byKey(const ValueKey('fp-batch-submit')));
          await tester.pumpAndSettle();
          final cross = find.byKey(const ValueKey('fp-confirm-cross-group'));
          if (cross.evaluate().isNotEmpty) {
            await tester.tap(cross);
            await tester.pumpAndSettle();
          }
          await tester.tap(find.byKey(const ValueKey('fp-confirm-batch')));
        }
        await tester.pumpAndSettle();
        if (!ready.isCompleted) {
          expect(cancelled, contains('deep'));
          ready.complete();
          await tester.pumpAndSettle();
        }
        if (outcome == 'cancel') {
          expect(applied, isEmpty);
        } else {
          expect(
            applied['review_id'],
            outcome == 'merge' ? 'combined' : 'quick',
          );
          expect(
            applied['observation_ids'],
            unorderedEquals(['bird-1', if (outcome == 'merge') 'bird-2']),
          );
        }
        await tester.pumpWidget(const SizedBox.shrink());
      },
    );
  }

  testWidgets(
    'camera search waits for file totals and keeps them across phases',
    (tester) async {
      _setSize(tester, 1280);
      final secondPath = '${directory.path}/other.png';
      File(imagePath).copySync(secondPath);
      final calls = <String>[];
      final second = DetectionItem(
        path: secondPath,
        filename: 'other.png',
        fileType: 'png',
        species: const ['中亚兔'],
        detectionBoxes: item(observationId: 'bird-2').detectionBoxes,
      );
      Map<String, dynamic>? applyBody;
      var polls = 0;
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          calls.add('${request.method} ${request.url.path}');
          final endpoint = request.url.pathSegments.last;
          if (request.method == 'POST' && endpoint == 'search') {
            final body = jsonDecode(request.body) as Map<String, dynamic>;
            expect(body['scope'], 'camera');
            expect(body.containsKey('seeds'), isFalse);
            expect(body['track_review'], isTrue);
            expect(body['file_path'], imagePath);
            expect(body['observation_id'], 'bird-1');
            expect(body.containsKey('burst_paths'), isFalse);
            return _jsonResponse(
              _searchJob(
                jobId: 'job-normal',
                state: 'running',
                phase: '正在准备同机位相似框',
                progress: 0.01,
              ),
            );
          }
          if (request.method == 'GET' && endpoint == 'job-normal') {
            polls++;
            if (polls == 1) {
              return _jsonResponse(
                _searchJob(
                  jobId: 'job-normal',
                  state: 'running',
                  phase: '正在比对同机位照片',
                  completed: 2,
                  total: 5,
                  progress: 0.4,
                  photoCount: 7,
                  cameraPhotoTotal: 2562,
                  cameraVideoTotal: 853,
                ),
              );
            }
            if (polls == 2) {
              return _jsonResponse(
                _searchJob(
                  jobId: 'job-normal',
                  state: 'running',
                  phase: '正在检查视频帧',
                  completed: 3,
                  total: 5,
                  progress: 0.6,
                  cameraPhotoTotal: 2562,
                  cameraVideoTotal: 853,
                ),
              );
            }
            return _jsonResponse(
              _searchJob(
                jobId: 'job-normal',
                state: 'done',
                phase: '已找到同机位相似框',
                completed: 5,
                total: 5,
                progress: 1,
                photosReady: true,
                photoCount: 1,
                cameraPhotoTotal: 2562,
                cameraVideoTotal: 853,
                result: _reviewResult(
                  reviewId: 'review-normal',
                  seedPath: imagePath,
                  secondPath: secondPath,
                ),
              ),
            );
          }
          if (request.method == 'POST' && endpoint == 'apply') {
            applyBody = jsonDecode(request.body) as Map<String, dynamic>;
            return _jsonResponse({
              'operation_id': 'fp:normal',
              'paths': [imagePath, secondPath],
              'count': 2,
            });
          }
          throw StateError('unexpected ${request.method} ${request.url}');
        }),
      );
      addTearDown(api.close);
      final first = item();
      await tester.pumpWidget(
        _screen(
          api,
          directory.path,
          first,
          itemsOverride: [first, second],
          autoGroup: true,
        ),
      );
      await _waitForImage(tester);
      await _openBoxMenu(tester);
      await tester.tap(find.text('联动标空'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('同机位相似框'));
      await tester.pump();
      await tester.pump();

      expect(find.byKey(const ValueKey('fp-review-progress')), findsOneWidget);
      expect(find.text('正在准备同机位相似框'), findsOneWidget);
      expect(find.text('正在统计…'), findsOneWidget);
      expect(find.textContaining('0/0'), findsNothing);
      expect(find.text('1%'), findsNothing);
      expect(
        tester
            .widget<LinearProgressIndicator>(
              find.byKey(const ValueKey('fp-review-progress-bar')),
            )
            .value,
        isNull,
      );
      expect(find.text('先看照片'), findsNothing);
      expect(find.byKey(const ValueKey('fp-review-cancel')), findsOneWidget);

      await tester.pump(const Duration(milliseconds: 300));
      await tester.pump();
      expect(find.text('正在比对同机位照片'), findsOneWidget);
      expect(find.text('本机位 2562 张照片 · 853 个视频'), findsOneWidget);
      expect(find.text('40%'), findsOneWidget);
      expect(find.text('已检查 2/5'), findsOneWidget);
      expect(find.text('正在统计…'), findsNothing);
      expect(
        tester
            .widget<LinearProgressIndicator>(
              find.byKey(const ValueKey('fp-review-progress-bar')),
            )
            .value,
        closeTo(0.4, 0.0001),
      );

      await tester.pump(const Duration(milliseconds: 300));
      await tester.pump();
      expect(find.text('正在检查视频帧'), findsOneWidget);
      expect(find.text('本机位 2562 张照片 · 853 个视频'), findsOneWidget);
      expect(find.text('60%'), findsOneWidget);
      expect(find.text('已检查 3/5'), findsOneWidget);

      await tester.pump(const Duration(milliseconds: 300));
      await tester.pump();
      await tester.pump();
      await tester.pumpAndSettle();
      expect(find.byKey(const ValueKey('fp-review-dialog')), findsOneWidget);
      expect(find.byKey(const ValueKey('fp-review-progress')), findsNothing);
      for (var i = 0; i < 8; i++) {
        await tester.runAsync(
          () => Future<void>.delayed(const Duration(milliseconds: 10)),
        );
        await tester.pump();
      }

      for (final key in [
        'fp-select-all',
        'fp-batch-submit',
        'fp-confirm-batch',
      ]) {
        if (key == 'fp-confirm-batch') {
          expect(
            find.byKey(const ValueKey('fp-confirm-cross-group')),
            findsNothing,
          );
        }
        await tester.tap(find.byKey(ValueKey(key)));
        await tester.pumpAndSettle();
      }
      expect(applyBody?['review_id'], 'review-normal');
      expect(
        applyBody?['observation_ids'],
        unorderedEquals(['bird-1', 'bird-2']),
      );
      expect(polls, 3);
      expect(calls, [
        'POST /api/dino/feedback/false-positives/search',
        'GET /api/dino/feedback/false-positives/search/job-normal',
        'GET /api/dino/feedback/false-positives/search/job-normal',
        'GET /api/dino/feedback/false-positives/search/job-normal',
        'POST /api/dino/feedback/false-positives/apply',
      ]);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'cancelling camera search restores UI and ignores a late completion',
    (tester) async {
      _setSize(tester, 1280);
      final secondPath = '${directory.path}/other.png';
      File(imagePath).copySync(secondPath);
      final second = DetectionItem(
        path: secondPath,
        filename: 'other.png',
        fileType: 'png',
        species: const ['中亚兔'],
        detectionBoxes: item(observationId: 'bird-2').detectionBoxes,
      );
      final latePoll = Completer<http.Response>();
      final calls = <String>[];
      var getCalls = 0;
      var deleteCalls = 0;
      var applyCalls = 0;
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          calls.add('${request.method} ${request.url.path}');
          final endpoint = request.url.pathSegments.last;
          if (request.method == 'POST' && endpoint == 'search') {
            return _jsonResponse(
              _searchJob(
                jobId: 'job-cancel',
                state: 'running',
                phase: '正在比对同机位照片',
                completed: 1,
                total: 4,
                progress: 0.25,
              ),
            );
          }
          if (request.method == 'GET' && endpoint == 'job-cancel') {
            getCalls++;
            return latePoll.future;
          }
          if (request.method == 'DELETE' && endpoint == 'job-cancel') {
            deleteCalls++;
            return _jsonResponse(
              _searchJob(jobId: 'job-cancel', state: 'cancelled', phase: '已取消'),
            );
          }
          if (request.method == 'POST' && endpoint == 'apply') {
            applyCalls++;
            return _jsonResponse({
              'operation_id': 'fp:unexpected',
              'paths': [imagePath, secondPath],
              'count': 2,
            });
          }
          throw StateError('unexpected ${request.method} ${request.url}');
        }),
      );
      addTearDown(api.close);
      final first = item();
      await tester.pumpWidget(
        _screen(api, directory.path, first, itemsOverride: [first, second]),
      );
      await _waitForImage(tester);
      await _openBoxMenu(tester);
      await tester.tap(find.text('联动标空'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('同机位相似框'));
      await tester.pump();
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 300));
      await tester.pump();
      expect(getCalls, 1);

      await tester.tap(find.byKey(const ValueKey('fp-review-cancel')));
      await tester.pump();
      await tester.pump();
      expect(find.byKey(const ValueKey('fp-review-progress')), findsNothing);
      expect(find.byKey(const ValueKey('fp-review-dialog')), findsNothing);
      expect(deleteCalls, 1);

      latePoll.complete(
        _jsonResponse(
          _searchJob(
            jobId: 'job-cancel',
            state: 'done',
            phase: '已完成',
            completed: 4,
            total: 4,
            progress: 1,
            result: _reviewResult(
              reviewId: 'review-late',
              seedPath: imagePath,
              secondPath: secondPath,
            ),
          ),
        ),
      );
      await tester.pump();
      await tester.pump();
      expect(find.byKey(const ValueKey('fp-review-dialog')), findsNothing);
      expect(find.byKey(const ValueKey('fp-review-progress')), findsNothing);
      expect(applyCalls, 0);

      await tester.pump(const Duration(milliseconds: 900));
      await tester.pump();
      expect(getCalls, 1);
      expect(calls.where((call) => call.startsWith('DELETE ')), [
        'DELETE /api/dino/feedback/false-positives/search/job-cancel',
      ]);
      await _openBoxMenu(tester);
      expect(find.text('联动标空'), findsOneWidget);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'camera search can prioritize ready photos and stop waiting for video',
    (tester) async {
      _setSize(tester, 1280);
      final secondPath = '${directory.path}/other.png';
      File(imagePath).copySync(secondPath);
      final second = DetectionItem(
        path: secondPath,
        filename: 'other.png',
        fileType: 'png',
        species: const ['中亚兔'],
        detectionBoxes: item(observationId: 'bird-2').detectionBoxes,
      );
      final calls = <String>[];
      var getCalls = 0;
      var photosCalls = 0;
      var reviewDeleteCalls = 0;
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          calls.add('${request.method} ${request.url.path}');
          final endpoint = request.url.pathSegments.last;
          if (request.method == 'POST' && endpoint == 'search') {
            return _jsonResponse(
              _searchJob(
                jobId: 'job-photos',
                state: 'running',
                phase: '正在比对同机位照片',
                completed: 1,
                total: 4,
                progress: 0.25,
              ),
            );
          }
          if (request.method == 'GET' && endpoint == 'job-photos') {
            getCalls++;
            if (getCalls == 1) {
              return _jsonResponse(
                _searchJob(
                  jobId: 'job-photos',
                  state: 'running',
                  phase: '照片已扫描，尚未命中相似框',
                  completed: 2,
                  total: 4,
                  progress: 0.5,
                  photosReady: true,
                  photoCount: 0,
                ),
              );
            }
            return _jsonResponse(
              _searchJob(
                jobId: 'job-photos',
                state: 'running',
                phase: '照片相似框已就绪，正在检查视频',
                completed: 3,
                total: 4,
                progress: 0.75,
                photosReady: true,
                photoCount: 2,
              ),
            );
          }
          if (request.method == 'POST' && endpoint == 'photos') {
            photosCalls++;
            return _jsonResponse(
              _searchJob(
                jobId: 'job-photos',
                state: 'done',
                phase: '照片相似框已就绪',
                completed: 4,
                total: 4,
                progress: 1,
                photosReady: true,
                photoCount: 2,
                result: _reviewResult(
                  reviewId: 'review-photos',
                  seedPath: imagePath,
                  secondPath: secondPath,
                ),
              ),
            );
          }
          if (request.method == 'DELETE' && endpoint == 'review-photos') {
            reviewDeleteCalls++;
            return _jsonResponse({'discarded': true});
          }
          throw StateError('unexpected ${request.method} ${request.url}');
        }),
      );
      addTearDown(api.close);
      final first = item();
      await tester.pumpWidget(
        _screen(api, directory.path, first, itemsOverride: [first, second]),
      );
      await _waitForImage(tester);
      await _openBoxMenu(tester);
      await tester.tap(find.text('联动标空'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('同机位相似框'));
      await tester.pump();
      await tester.pump();
      expect(find.text('25%'), findsOneWidget);
      expect(find.text('已检查 1/4'), findsOneWidget);
      expect(find.text('先看照片'), findsNothing);

      await tester.pump(const Duration(milliseconds: 300));
      await tester.pump();
      expect(find.text('照片已扫描，尚未命中相似框'), findsOneWidget);
      expect(find.text('50%'), findsOneWidget);
      expect(find.text('已检查 2/4'), findsOneWidget);
      expect(find.text('先看照片'), findsNothing);

      await tester.pump(const Duration(milliseconds: 300));
      await tester.pump();
      expect(find.text('75%'), findsOneWidget);
      expect(find.text('已检查 3/4'), findsOneWidget);
      expect(find.text('先看照片'), findsOneWidget);

      await tester.tap(find.text('先看照片'));
      await tester.pump();
      await tester.pump();
      await tester.pumpAndSettle();
      expect(photosCalls, 1);
      expect(find.byKey(const ValueKey('fp-review-dialog')), findsOneWidget);
      expect(find.byKey(const ValueKey('fp-review-progress')), findsNothing);
      for (var i = 0; i < 8; i++) {
        await tester.runAsync(
          () => Future<void>.delayed(const Duration(milliseconds: 10)),
        );
        await tester.pump();
      }

      await tester.pump(const Duration(milliseconds: 600));
      await tester.pump();
      expect(getCalls, 2);
      await tester.tap(find.byTooltip('关闭复核'));
      await tester.pumpAndSettle();
      await tester.pump();
      expect(reviewDeleteCalls, 1);
      expect(
        calls,
        contains(
          'DELETE /api/dino/feedback/false-positives/review/review-photos',
        ),
      );
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'fixed false positives have their own review group and keep action',
    (tester) async {
      _setSize(tester, 1280);
      final marked = DetectionItem.fromJson({
        'path': imagePath,
        'file_type': 'png',
        'filename': 'bird.png',
        'species': ['赤狐'],
        'detection_data': {'sequence_completed': true},
        'detection_boxes': [
          {
            'bbox': [.2, .2, .8, .8],
            'observation_id': 'dinov3:sample',
            'species': '赤狐',
            'false_positive': {
              'rule_id': 'r1',
              'level': 'high',
              'exclude': true,
              'number': 1,
              'events': 3,
              'reason': '背景与目标一致',
            },
          },
        ],
      });
      String? action;
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          action = (jsonDecode(request.body) as Map)['action'] as String;
          return _jsonResponse({
            'operation_id': 'kept',
            'item': {
              'path': imagePath,
              'file_type': 'png',
              'filename': 'bird.png',
              'species': ['赤狐'],
              'detection_boxes': [
                {
                  'bbox': [.2, .2, .8, .8],
                  'observation_id': 'dinov3:sample',
                  'species': '赤狐',
                },
              ],
            },
          });
        }),
      );
      addTearDown(api.close);
      await tester.pumpWidget(_screen(api, directory.path, marked));
      await _waitForImage(tester);
      expect(
        find.descendant(
          of: find.byKey(const ValueKey('validation-species-list')),
          matching: find.textContaining('疑似固定误检 1'),
        ),
        findsOneWidget,
      );
      expect(find.textContaining('导出排除'), findsWidgets);
      await _openBoxMenu(tester);
      await tester.tap(find.text('查看匹配依据'));
      await tester.pumpAndSettle();
      expect(find.textContaining('背景与目标一致'), findsOneWidget);
      expect(find.text('忘记此规则'), findsOneWidget);
      await tester.tap(find.text('关闭'));
      await tester.pumpAndSettle();
      await _openBoxMenu(tester);
      await tester.tap(find.text('恢复为有效目标'));
      await tester.pumpAndSettle();
      expect(action, 'keep');
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  for (final quickAction in ['修改物种', '空']) {
    testWidgets('box menu $quickAction bypasses feature explanation', (
      tester,
    ) async {
      _setSize(tester, 1280);
      final requests = <http.Request>[];
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          requests.add(request);
          final body = jsonDecode(request.body) as Map;
          final species = body['species_name'] ?? '空';
          return _jsonResponse({
            'operation_id': body['feedback_operation_id'],
            'item': {
              'path': imagePath,
              'filename': 'bird.png',
              'file_type': 'png',
              'species': [species],
              'detection_boxes': [
                {
                  'observation_id': 'bird-1',
                  'species': species,
                  'feedback_status': 'confirmed',
                  'bbox': [.2, .2, .8, .8],
                },
              ],
            },
          });
        }),
      );
      addTearDown(api.close);
      await tester.pumpWidget(
        _screen(api, directory.path, item(), speciesTypes: const {'赤狐': '兽'}),
      );
      await _waitForImage(tester);
      await _openBoxMenu(
        tester,
        tester.getTopLeft(find.byType(Image)) + const Offset(5, 5),
      );
      expect(find.text('详细信息'), findsNothing);
      await _openBoxMenu(tester);
      expect(find.byType(AlertDialog), findsNothing);
      expect(requests, isEmpty);
      Finder menuLabel(String label) => find.descendant(
        of: find.byType(MenuItemButton),
        matching: find.text(label),
      );
      for (final label in ['空', '修改物种', '详细信息']) {
        expect(menuLabel(label), findsOneWidget);
      }
      await tester.tap(menuLabel(quickAction));
      await tester.pumpAndSettle();
      if (quickAction == '修改物种') {
        final field = find.descendant(
          of: find.byType(AlertDialog),
          matching: find.byType(TextField),
        );
        expect(field, findsOneWidget);
        await tester.enterText(field, 'chihu');
        await tester.pumpAndSettle();
        final match = find.byKey(const ValueKey('species-option-赤狐'));
        expect(match, findsOneWidget);
        await tester.tap(match);
        await tester.pumpAndSettle();
        expect(tester.widget<TextField>(field).controller!.text, '赤狐');
        await tester.tap(find.text('确定'));
        await tester.pumpAndSettle();
      }
      expect(requests.single.url.path, endsWith('/feedback/box'));
      final body = jsonDecode(requests.single.body) as Map;
      expect(body['action'], quickAction == '空' ? 'empty' : 'update');
      expect(body['observation_id'], 'bird-1');
      expect(body['species_name'], quickAction == '空' ? null : '赤狐');
      expect(body.containsKey('bbox'), isFalse);
      expect(find.byType(DinoFeatureExplanationPanel), findsNothing);
    });
  }

  testWidgets(
    'video uses the current frame and pixel units; cancelling a drag discards it',
    (tester) async {
      const active = DetectionBox(
        species: '兔',
        observationId: 'frame-0',
        frameIndex: 0,
        bbox: [100, 50, 300, 150],
      );
      const later = DetectionBox(
        species: '兔',
        observationId: 'frame-50',
        frameIndex: 50,
        bbox: [100, 50, 300, 150],
      );
      final saved = <List<double>>[];
      DetectionBox? menuBox;
      var backgroundTaps = 0;
      await tester.pumpWidget(
        MaterialApp(
          home: Center(
            child: SizedBox(
              width: 400,
              height: 400,
              child: DinoVideoDetectionOverlay(
                boxes: const [active, later],
                mediaSize: const Size(800, 400),
                position: Duration.zero,
                duration: const Duration(seconds: 10),
                detectionData: const {'total_frames_processed': 100},
                isPlaying: false,
                selectedObservationId: 'frame-0',
                onBackgroundTap: () => backgroundTaps++,
                boxEditing: DetectionBoxEditing(
                  canEdit: (_) => true,
                  showMenu: (box, _) => menuBox = box,
                  save: (box, coords) async {
                    expect(box.observationId, 'frame-0');
                    saved.add(coords);
                  },
                ),
              ),
            ),
          ),
        ),
      );
      final origin = tester.getTopLeft(find.byType(DinoVideoDetectionOverlay));
      final corner = origin + const Offset(50, 125);
      await _openBoxMenu(tester, origin + const Offset(100, 150));
      expect(menuBox?.observationId, 'frame-0');
      expect(backgroundTaps, 0);
      final mouse = await tester.startGesture(
        corner,
        kind: PointerDeviceKind.mouse,
      );
      await mouse.moveBy(const Offset(24, 12));
      await mouse.cancel();
      await tester.pump();
      expect(saved, isEmpty);
      await tester.dragFrom(
        corner,
        const Offset(-80, -60),
        kind: PointerDeviceKind.mouse,
      );
      await tester.pumpAndSettle();
      expect(saved.single, [0, 0, 300, 150]);
      await tester.tapAt(origin + const Offset(5, 5));
      expect(backgroundTaps, 1);
    },
  );

  testWidgets(
    'paused video keeps the selected frame box editable across overlay rebuilds',
    (tester) async {
      const selected = DetectionBox(
        species: '兔',
        observationId: 'frame-0',
        frameIndex: 0,
        bbox: [100, 50, 300, 150],
      );
      const later = DetectionBox(
        species: '兔',
        observationId: 'frame-50',
        frameIndex: 50,
        bbox: [100, 50, 300, 150],
      );
      final saved = <List<double>>[];

      Widget overlay(Duration position) => MaterialApp(
        home: Center(
          child: SizedBox(
            width: 400,
            height: 400,
            child: DinoVideoDetectionOverlay(
              boxes: const [selected, later],
              mediaSize: const Size(800, 400),
              position: position,
              duration: const Duration(seconds: 10),
              detectionData: const {'total_frames_processed': 100},
              isPlaying: false,
              selectedObservationId: 'frame-0',
              boxEditing: DetectionBoxEditing(
                canEdit: (_) => true,
                showMenu: (_, _) {},
                save: (box, coords) async {
                  expect(box.observationId, 'frame-0');
                  saved.add(coords);
                },
              ),
            ),
          ),
        ),
      );

      await tester.pumpWidget(overlay(Duration.zero));
      await tester.pumpWidget(overlay(const Duration(seconds: 10)));
      final origin = tester.getTopLeft(find.byType(DinoVideoDetectionOverlay));
      await tester.dragFrom(
        origin + const Offset(50, 125),
        const Offset(-80, -60),
        kind: PointerDeviceKind.mouse,
      );
      await tester.pumpAndSettle();

      expect(saved, hasLength(1));
    },
  );

  Future<void> tapExport(WidgetTester tester, {String label = '导出'}) async {
    final button = find.widgetWithText(FilledButton, label);
    await tester.ensureVisible(button);
    await tester.pumpAndSettle();
    await tester.tap(button);
    await tester.pump(const Duration(milliseconds: 300));
  }

  for (final width in [900.0, 1280.0]) {
    testWidgets('pending results remain visible at width $width', (
      tester,
    ) async {
      _setSize(tester, width);
      tester.view.physicalSize = Size(width, 790);
      final api = NeriApiClient(
        httpClient: MockClient((request) async => _jsonResponse({})),
      );
      addTearDown(api.close);
      final pending = DetectionItem(
        filename: 'bird.png',
        path: imagePath,
        fileType: 'png',
        width: 10,
        height: 10,
        species: const ['拒识/Unknown'],
        detectionBoxes: const [
          DetectionBox(species: '拒识/Unknown', bbox: [0.2, 0.2, 0.8, 0.8]),
        ],
        detectionData: const {'sequence_pending': true},
      );
      await tester.pumpWidget(_screen(api, directory.path, pending));
      await _waitForImage(tester);
      if (width < 1000) {
        final scroll = tester.state<ScrollableState>(
          find.byType(Scrollable).first,
        );
        scroll.position.jumpTo(scroll.position.maxScrollExtent);
        await tester.pumpAndSettle();
      }
      expect(find.byTooltip(SequencePendingNotice.message), findsOneWidget);
      expect(find.textContaining('临时结果 · 序列待汇总'), findsNothing);
      expect(find.textContaining('置信度: N/A'), findsOneWidget);
      expect(tester.takeException(), isNull);
      await tester.pumpWidget(const SizedBox.shrink());
    });
  }

  testWidgets('selected child can export every media directory in root', (
    tester,
  ) async {
    _setSize(tester, 1280);
    Map<String, dynamic>? exportBody;
    final api = NeriApiClient(
      httpClient: MockClient((request) async {
        if (request.url.path == '/api/validation/export') {
          exportBody = jsonDecode(request.body) as Map<String, dynamic>;
          return _jsonResponse({
            'output_path': '${directory.path}/result.csv',
            'output_paths': [
              '${directory.path}/result.csv',
              '${directory.path}/other/result.csv',
            ],
            'file_format': 'csv',
            'exported_count': 1,
            'favorite_exported_count': 2,
            'favorite_output_dir': '${directory.path}/first_only',
          });
        }
        return _jsonResponse({});
      }),
    );
    addTearDown(api.close);
    await tester.pumpWidget(
      _screen(
        api,
        directory.path,
        item(),
        rootPath: directory.parent.path,
        exportMode: 'ask',
      ),
    );
    await _waitForImage(tester);
    await tapExport(tester);
    expect(find.text('选择导出范围'), findsOneWidget);
    expect(find.widgetWithText(FilledButton, '仅导出当前子文件夹'), findsOneWidget);
    expect(find.widgetWithText(TextButton, '导出全部目录'), findsOneWidget);
    await tester.tap(find.text('导出全部目录'));
    await tester.pump(const Duration(milliseconds: 300));
    expect(find.text('选择导出格式'), findsOneWidget);
    final csv = find.widgetWithText(FilledButton, 'CSV');
    final excel = find.widgetWithText(TextButton, 'Excel');
    expect(
      tester.getRect(csv).left,
      greaterThanOrEqualTo(tester.getRect(excel).right),
    );
    await tester.tap(csv);
    await tester.pump(const Duration(milliseconds: 300));
    expect(exportBody?['input_path'], directory.parent.path);
    expect(exportBody?['per_directory'], true);
    expect(exportBody?['file_format'], 'csv');
    expect(find.textContaining('2 个收藏媒体文件到对应表格目录'), findsOneWidget);
    await tester.pump(const Duration(seconds: 5));
  });

  testWidgets('current child export keeps selected input and one table', (
    tester,
  ) async {
    _setSize(tester, 1280);
    Map<String, dynamic>? exportBody;
    final api = NeriApiClient(
      httpClient: MockClient((request) async {
        if (request.url.path == '/api/validation/export') {
          exportBody = jsonDecode(request.body) as Map<String, dynamic>;
          return _jsonResponse({
            'output_path': '${directory.path}/result.csv',
            'file_format': 'csv',
            'exported_count': 1,
          });
        }
        return _jsonResponse({});
      }),
    );
    addTearDown(api.close);
    await tester.pumpWidget(
      _screen(
        api,
        directory.path,
        item(),
        rootPath: directory.parent.path,
        exportMode: 'csv',
      ),
    );
    await _waitForImage(tester);
    await tapExport(tester, label: '导出为csv');
    await tester.tap(find.text('仅导出当前子文件夹'));
    await tester.pump(const Duration(milliseconds: 300));
    expect(find.text('选择导出格式'), findsNothing);
    expect(exportBody?['input_path'], directory.path);
    expect(exportBody?['per_directory'], false);
    await tester.pump(const Duration(seconds: 5));
  });

  testWidgets('format choice can be remembered', (tester) async {
    _setSize(tester, 1280);
    String? savedMode;
    String? format;
    final api = NeriApiClient(
      httpClient: MockClient((request) async {
        if (request.url.path == '/api/validation/export') {
          format =
              (jsonDecode(request.body) as Map<String, dynamic>)['file_format']
                  as String;
          return _jsonResponse({
            'output_path': '${directory.path}/result.xlsx',
            'file_format': 'excel',
            'exported_count': 1,
          });
        }
        return _jsonResponse({});
      }),
    );
    addTearDown(api.close);
    await tester.pumpWidget(
      _screen(
        api,
        directory.path,
        item(),
        onFormatModeChanged: (mode) async => savedMode = mode,
      ),
    );
    await _waitForImage(tester);
    await tapExport(tester);
    expect(find.text('选择导出范围'), findsNothing);
    await tester.tap(find.text('不再询问'));
    await tester.pump(const Duration(milliseconds: 300));
    await tester.tap(find.text('Excel'));
    await tester.pump(const Duration(milliseconds: 300));
    expect(savedMode, 'excel');
    expect(format, 'excel');
    await tester.pump(const Duration(seconds: 5));
  });

  for (final width in [1280.0, 600.0]) {
    testWidgets('CSV is primary and remember aligns with cancel at $width', (
      tester,
    ) async {
      _setSize(tester, width);
      final api = NeriApiClient(
        httpClient: MockClient((_) async => _jsonResponse({})),
      );
      addTearDown(api.close);
      await tester.pumpWidget(_screen(api, directory.path, item()));
      await _waitForImage(tester);
      await tapExport(tester);

      expect(find.widgetWithText(FilledButton, 'CSV'), findsOneWidget);
      expect(find.widgetWithText(TextButton, 'Excel'), findsOneWidget);
      final rememberY = tester.getCenter(find.text('不再询问')).dy;
      final cancelY = tester.getCenter(find.text('取消')).dy;
      expect((rememberY - cancelY).abs(), lessThan(3));
    });
  }

  testWidgets('cancelled export choice sends no request', (tester) async {
    _setSize(tester, 1280);
    var exports = 0;
    final api = NeriApiClient(
      httpClient: MockClient((request) async {
        if (request.url.path == '/api/validation/export') exports++;
        return _jsonResponse({});
      }),
    );
    addTearDown(api.close);
    await tester.pumpWidget(_screen(api, directory.path, item()));
    await _waitForImage(tester);
    await tapExport(tester);
    await tester.tap(find.text('取消'));
    await tester.pump(const Duration(milliseconds: 300));
    expect(exports, 0);
  });

  testWidgets('cancelled child scope sends no request', (tester) async {
    _setSize(tester, 1280);
    var exports = 0;
    final api = NeriApiClient(
      httpClient: MockClient((request) async {
        if (request.url.path == '/api/validation/export') exports++;
        return _jsonResponse({});
      }),
    );
    addTearDown(api.close);
    await tester.pumpWidget(
      _screen(api, directory.path, item(), rootPath: directory.parent.path),
    );
    await _waitForImage(tester);
    await tapExport(tester);
    await tester.tap(find.text('取消'));
    await tester.pump(const Duration(milliseconds: 300));
    expect(exports, 0);
  });

  for (final width in [1280.0, 600.0]) {
    testWidgets('export button fills right actions without card at $width', (
      tester,
    ) async {
      _setSize(tester, width);
      final api = NeriApiClient(
        httpClient: MockClient((_) async => _jsonResponse({})),
      );
      addTearDown(api.close);
      await tester.pumpWidget(
        _screen(
          api,
          directory.path,
          item(),
          theme: buildNeriTheme(ColorScheme.fromSeed(seedColor: Colors.brown)),
        ),
      );
      await _waitForImage(tester);
      final exportButton = find.widgetWithText(FilledButton, '导出');
      expect(
        find.ancestor(of: exportButton, matching: find.byType(Card)),
        findsNothing,
      );
      final quickMarkCard = find
          .ancestor(of: find.text('正确'), matching: find.byType(Card))
          .first;
      final quantityCard = find
          .ancestor(of: find.text('1'), matching: find.byType(Card))
          .first;
      final exportSize = tester.getSize(exportButton);
      expect(
        exportSize.width,
        tester.getSize(quickMarkCard).width +
            8 +
            tester.getSize(quantityCard).width,
      );
      expect(exportSize.height, 64);
    });
  }

  testWidgets(
    'unrelated metadata preserves confirmed box feedback before parent refresh',
    (tester) async {
      _setSize(tester, 1280);
      final original = item();
      final other = DetectionItem(
        filename: 'other.png',
        path: '${directory.path}/missing.png',
        fileType: 'png',
        species: const ['中亚兔'],
      );
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          if (request.method == 'POST') {
            final body = jsonDecode(request.body) as Map;
            return _jsonResponse({
              'operation_id': body['feedback_operation_id'],
              'item': {
                'path': imagePath,
                'species': ['已确认物种'],
                'detection_boxes': [
                  {
                    'species': '已确认物种',
                    'bbox': [0.2, 0.2, 0.8, 0.8],
                    'confidence': 0.752,
                    'observation_id': 'bird-1',
                  },
                ],
              },
            });
          }
          return _jsonResponse({'species': '中亚兔', 'nearest_species': []});
        }),
      );
      addTearDown(api.close);
      await tester.pumpWidget(
        _screen(
          api,
          directory.path,
          original,
          itemsOverride: [original, other],
        ),
      );
      await _waitForImage(tester);
      await _openBoxDetails(tester);
      await tester.pumpAndSettle();
      final dialog = find.byKey(const ValueKey('dino-detection-box-dialog'));
      await tester.tap(
        find.descendant(
          of: dialog,
          matching: find.widgetWithText(OutlinedButton, '正确'),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('物种：已确认物种'), findsOneWidget);
      await tester.tap(
        find.descendant(
          of: dialog,
          matching: find.widgetWithText(TextButton, '关闭'),
        ),
      );
      await tester.pumpAndSettle();
      await tester.pumpWidget(
        _screen(
          api,
          directory.path,
          original,
          itemsOverride: [
            original,
            DetectionItem(
              filename: other.filename,
              path: other.path,
              fileType: other.fileType,
              species: other.species,
              width: 20,
            ),
          ],
        ),
      );
      await tester.pumpAndSettle();
      await _openBoxDetails(tester);
      await tester.pumpAndSettle();
      expect(
        find.text('物种：已确认物种'),
        findsOneWidget,
        reason:
            'An unrelated metadata echo must not overwrite newer cache-only feedback',
      );
      expect(tester.takeException(), isNull);
      await tester.pumpWidget(const SizedBox());
    },
  );

  testWidgets('box feedback refreshes cached row subtitles', (tester) async {
    _setSize(tester, 1280);
    final original = item();
    final api = NeriApiClient(
      httpClient: MockClient((request) async {
        if (request.method == 'POST') {
          final body = jsonDecode(request.body) as Map;
          return _jsonResponse({
            'operation_id': body['feedback_operation_id'],
            'item': {
              'filename': original.filename,
              'path': original.path,
              'file_type': original.fileType,
              'width': original.width,
              'height': original.height,
              'species': ['已确认物种'],
              'detection_boxes': [
                {
                  'species': '已确认物种',
                  'bbox': [0.2, 0.2, 0.8, 0.8],
                  'confidence': 0.752,
                  'observation_id': 'bird-1',
                },
              ],
            },
          });
        }
        return _jsonResponse({'species': '中亚兔', 'nearest_species': []});
      }),
    );
    addTearDown(api.close);
    await tester.pumpWidget(_screen(api, directory.path, original));
    await _waitForImage(tester);
    Finder rowTile() => find
        .ancestor(
          of: find.text('bird.png').first,
          matching: find.byType(ListTile),
        )
        .first;
    expect(
      find.descendant(of: rowTile(), matching: find.text('中亚兔')),
      findsOneWidget,
    );

    await _openBoxDetails(tester);
    await tester.pumpAndSettle();
    final dialog = find.byKey(const ValueKey('dino-detection-box-dialog'));
    await tester.tap(
      find.descendant(
        of: dialog,
        matching: find.widgetWithText(OutlinedButton, '正确'),
      ),
    );
    await tester.pumpAndSettle();
    await tester.tap(
      find.descendant(
        of: dialog,
        matching: find.widgetWithText(TextButton, '关闭'),
      ),
    );
    await tester.pumpAndSettle();

    expect(
      find.descendant(of: rowTile(), matching: find.text('已确认物种')),
      findsOneWidget,
      reason: 'The visible row must use the merged feedback item',
    );
    expect(
      find.descendant(of: rowTile(), matching: find.text('中亚兔')),
      findsNothing,
    );
    expect(tester.takeException(), isNull);
    await tester.pumpWidget(const SizedBox());
  });

  testWidgets(
    'preview detail refresh updates visible rows used by batch menu',
    (tester) async {
      _setSize(tester, 1280);
      final original = item();
      final refreshed = DetectionItem(
        filename: original.filename,
        path: original.path,
        fileType: original.fileType,
        dateTaken: original.dateTaken,
        modifiedAt: original.modifiedAt,
        width: 20,
        height: original.height,
        sizeBytes: original.sizeBytes,
        species: original.species,
        confidence: original.confidence,
        detectionBoxes: original.detectionBoxes,
        detectionData: original.detectionData,
        error: original.error,
        validated: original.validated,
        reviewStatus: original.reviewStatus,
        previewGroupingTime: original.groupingTime,
      );
      expect(refreshed.isPreviewDetailUpdateOf(original), isTrue);
      final marked = <DetectionItem>[];
      final api = NeriApiClient(
        httpClient: MockClient((_) async => _jsonResponse({})),
      );
      addTearDown(api.close);
      Future<List<DetectionItem>> onMarkItems(
        List<DetectionItem> candidates,
        String action, {
        String? speciesName,
        String? speciesCount,
        String? speciesType,
        String? remark,
      }) async {
        marked.addAll(candidates);
        return candidates;
      }

      await tester.pumpWidget(
        _screen(api, directory.path, original, onMarkItems: onMarkItems),
      );
      await _waitForImage(tester);
      await tester.pumpWidget(
        _screen(api, directory.path, refreshed, onMarkItems: onMarkItems),
      );
      await tester.pumpAndSettle();

      await _openBoxMenu(tester, tester.getCenter(find.text('bird.png').first));
      final action = find.widgetWithText(MenuItemButton, '批量标记为正确');
      expect(action, findsOneWidget);
      await tester.tap(action);
      await tester.pumpAndSettle();

      expect(marked, hasLength(1));
      expect(
        marked.single.width,
        20,
        reason: 'Batch actions must read the refreshed visible row instance',
      );
      expect(tester.takeException(), isNull);
      await tester.pumpWidget(const SizedBox());
    },
  );

  for (final width in [1280.0, 600.0]) {
    testWidgets(
      'box menu opens details and feature explanation at width $width',
      (tester) async {
        _setSize(tester, width);
        final requests = <http.Request>[];
        final feedback = Completer<http.Response>();
        final api = NeriApiClient(
          httpClient: MockClient((request) async {
            requests.add(request);
            if (request.method == 'POST') return feedback.future;
            return _jsonResponse({
              'species': '中亚兔',
              'nearest_species': [
                {'name': '中亚兔', 'squared_distance': 0.1},
              ],
            });
          }),
        );
        addTearDown(api.close);
        await tester.pumpWidget(_screen(api, directory.path, item()));
        await _waitForImage(tester);

        expect(
          find.byKey(const ValueKey('dino-feature-explanation-button')),
          findsNothing,
        );
        expect(
          find.byKey(const ValueKey('detection-box-details')),
          findsNothing,
        );
        expect(requests, isEmpty);
        final center = tester.getCenter(find.byType(Image));
        await tester.tapAt(
          tester.getTopLeft(find.byType(Image)) + const Offset(10, 10),
        );
        await tester.pump();
        expect(find.byType(AlertDialog), findsNothing);

        await _openBoxDetails(tester, center);
        await tester.pumpAndSettle();
        final dialog = find.byKey(const ValueKey('dino-detection-box-dialog'));
        expect(dialog, findsOneWidget);
        expect(
          find.descendant(of: dialog, matching: find.text('#1 中亚兔 · 检测框校验')),
          findsOneWidget,
        );
        expect(
          find.descendant(of: dialog, matching: find.text('置信度：0.752')),
          findsOneWidget,
        );
        expect(
          find.descendant(of: dialog, matching: find.text('候选：中亚兔 75.2%')),
          findsOneWidget,
        );
        expect(
          find.descendant(
            of: dialog,
            matching: find.byType(DinoFeatureExplanationPanel),
          ),
          findsOneWidget,
        );
        expect(find.text('最近类：中亚兔'), findsOneWidget);
        expect(requests.single.url.path, endsWith('/bird-1/explain'));
        expect(
          requests.single.url.queryParameters['classification_model_path'],
          'model.dino',
        );

        final correct = find.descendant(
          of: dialog,
          matching: find.widgetWithText(OutlinedButton, '正确'),
        );
        await tester.tap(correct);
        await tester.pump();
        final buttons = find.descendant(
          of: dialog,
          matching: find.byType(OutlinedButton),
        );
        expect(
          tester
              .widgetList<OutlinedButton>(buttons)
              .every((button) => button.onPressed == null),
          isTrue,
        );
        final body = jsonDecode(requests.last.body) as Map<String, dynamic>;
        expect(body['observation_id'], 'bird-1');
        expect(body['file_path'], imagePath);
        expect(body['action'], 'correct');
        feedback.complete(
          _jsonResponse({
            'item': {
              'path': imagePath,
              'species': ['已确认物种'],
              'detection_boxes': [
                {
                  'species': '已确认物种',
                  'bbox': [0.2, 0.2, 0.8, 0.8],
                  'confidence': 0.752,
                  'observation_id': 'bird-1',
                },
              ],
            },
            'operation_id': body['feedback_operation_id'],
          }),
        );
        await tester.pumpAndSettle();
        expect(find.text('物种：已确认物种'), findsOneWidget);
        expect(tester.widget<OutlinedButton>(correct).onPressed, isNotNull);
        await tester.tap(
          find.descendant(
            of: dialog,
            matching: find.widgetWithText(TextButton, '关闭'),
          ),
        );
        await tester.pumpAndSettle();
        expect(dialog, findsNothing);
        expect(
          find.byKey(const ValueKey('detection-box-details')),
          findsNothing,
        );
        await tester.pump(const Duration(seconds: 5));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        await tester.pumpWidget(const SizedBox.shrink());
      },
    );
  }

  testWidgets(
    'box without observation still opens details with disabled feedback',
    (tester) async {
      _setSize(tester, 1280);
      final requests = <http.Request>[];
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          requests.add(request);
          return _jsonResponse({});
        }),
      );
      addTearDown(api.close);
      await tester.pumpWidget(
        _screen(api, directory.path, item(observationId: null)),
      );
      await _waitForImage(tester);
      await _openBoxDetails(tester);
      await tester.pumpAndSettle();
      final dialog = find.byKey(const ValueKey('dino-detection-box-dialog'));
      expect(dialog, findsOneWidget);
      expect(find.text('该检测框没有可用的特征空间数据'), findsOneWidget);
      expect(
        find.byKey(const ValueKey('detection-box-details')),
        findsOneWidget,
      );
      final buttons = find.descendant(
        of: dialog,
        matching: find.byType(OutlinedButton),
      );
      expect(
        tester
            .widgetList<OutlinedButton>(buttons)
            .every((button) => button.onPressed == null),
        isTrue,
      );
      expect(requests, isEmpty);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'dinov3 box details separate per-box recognition evidence and sequence gate score',
    (tester) async {
      _setSize(tester, 1280);
      final api = NeriApiClient(
        httpClient: MockClient((_) async => _jsonResponse({})),
      );
      addTearDown(api.close);
      final dinov3Item = DetectionItem(
        filename: 'bird.png',
        path: imagePath,
        fileType: 'png',
        width: 10,
        height: 10,
        species: const ['岩松鼠'],
        confidence: 0.785,
        detectionBoxes: const [
          DetectionBox(
            species: '岩松鼠',
            predictedSpecies: '岩松鼠',
            confidence: 0.785,
            bbox: [0.2, 0.2, 0.8, 0.8],
            trackId: 'event:cam1:2026-11-01T10:00:00:track_00',
            candidates: [
              {
                'name': '岩松鼠',
                'conf': 0.785,
                'raw_det_conf': 0.722,
                'box_known_score': 1.090,
                'box_threshold': -0.993,
                'sequence_known_score': 0.864,
                'sequence_threshold': -0.332,
                'within_score': 0.480,
                'ridge_score': 0.256,
                'raw_ridge_score': 0.241,
              },
              {
                'name': '人员',
                'source': 'local_learning',
                'assistive_match': true,
                'similarity': 0.93,
                'support_count': 2,
              },
              {'name': '猪獾', 'ridge_score': 0.142},
            ],
          ),
        ],
      );
      await tester.pumpWidget(_screen(api, directory.path, dinov3Item));
      await _waitForImage(tester);
      await _openBoxDetails(tester);
      await tester.pumpAndSettle();

      final details = find.byKey(const ValueKey('detection-box-details'));
      expect(details, findsOneWidget);
      expect(
        find.descendant(of: details, matching: find.text('置信度：0.785')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: details, matching: find.text('检测置信度：0.722')),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: details,
          matching: find.text('单框门控：1.090 (阈值 -0.993)'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: details,
          matching: find.text('序列门控：0.864 (阈值 -0.332)'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(of: details, matching: find.text('Within分数：0.480')),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: details,
          matching: find.text('Ridge分数：0.256 (单框 0.241)'),
        ),
        findsOneWidget,
      );
      expect(
        find.text('候选：岩松鼠 78.5% / 本地候选 人员，相似度 0.93，2 条样本 / 猪獾 Ridge 0.142'),
        findsOneWidget,
      );
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'TGEF box details and explanation show score threshold and raw components',
    (tester) async {
      _setSize(tester, 1280);
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          if (request.method == 'GET' &&
              request.url.path.endsWith('/explain')) {
            return _jsonResponse({
              'species': '岩羊',
              'accepted': true,
              'best_known_species': '岩羊',
              'known_score': -0.125,
              'threshold': -0.250,
              'trust_score': 1.100,
              'top3_cosine': 0.340,
              'discrimination_evidence': 0.800,
              'rejection': {'mode': 'tgef'},
              'nearest_species': [
                {
                  'name': '岩羊',
                  'squared_distance': 0.1,
                  'cosine_score': 0.9,
                  'source': 'base',
                },
              ],
              'projection': {
                'method': 'none',
                'species': ['岩羊'],
                'points': [
                  {'kind': 'current', 'species': '岩羊', 'x': 0, 'y': 0},
                ],
              },
              'current_example_available': false,
            });
          }
          return _jsonResponse({});
        }),
      );
      addTearDown(api.close);
      final tgefItem = DetectionItem(
        filename: 'bird.png',
        path: imagePath,
        fileType: 'png',
        width: 10,
        height: 10,
        species: const ['岩羊'],
        confidence: 0.880,
        detectionBoxes: const [
          DetectionBox(
            species: '岩羊',
            predictedSpecies: '岩羊',
            confidence: 0.880,
            bbox: [0.2, 0.2, 0.8, 0.8],
            observationId: 'bird-1',
            candidates: [
              {
                'name': '岩羊',
                'inference_recipe': 'tgef',
                'accepted': true,
                'known_score': -0.125,
                'threshold': -0.250,
                'trust_score': 1.100,
                'top3_cosine': 0.340,
                'discrimination_evidence': 0.800,
              },
            ],
          ),
        ],
      );
      await tester.pumpWidget(_screen(api, directory.path, tgefItem));
      await _waitForImage(tester);
      await _openBoxDetails(tester);
      await tester.pumpAndSettle();

      final dialog = find.byKey(const ValueKey('dino-detection-box-dialog'));
      final details = find.byKey(const ValueKey('detection-box-details'));
      expect(dialog, findsOneWidget);
      expect(details, findsOneWidget);
      expect(
        find.descendant(
          of: details,
          matching: find.text('TGEF 分数：-0.125 (阈值 -0.250 · 通过)'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(of: details, matching: find.text('类别距离比 T：1.100')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: details, matching: find.text('前三近邻平均余弦：0.340')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: details, matching: find.text('最大分类概率 q：0.800')),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: dialog,
          matching: find.text(
            '候选：岩羊 TGEF -0.125 (阈值 -0.250) · T 1.100 · 近邻 0.340 · q 0.800',
          ),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(of: dialog, matching: find.text('TGEF 分数 -0.1250')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: dialog, matching: find.text('阈值 -0.2500')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: dialog, matching: find.text('类别距离比 T 1.1000')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: dialog, matching: find.text('前三近邻平均余弦 0.3400')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: dialog, matching: find.text('分类证据 q 0.8000')),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: dialog,
          matching: find.textContaining('TGEF 综合类别距离比'),
        ),
        findsOneWidget,
      );
      expect(find.byType(DinoFeatureScatter), findsNothing);
      expect(find.textContaining('p×q'), findsNothing);
      expect(find.textContaining('Ridge'), findsNothing);
      expect(find.textContaining('TGEF 概率'), findsNothing);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'dinov3 box without observation id synthesizes one and enables feedback',
    (tester) async {
      _setSize(tester, 1280);
      final expectedObservationId = synthesizeDinoV3ObservationId(
        imagePath,
        0,
        const [0.2, 0.2, 0.8, 0.8],
      );
      expect(expectedObservationId, startsWith('dinov3:'));
      Map<String, dynamic>? feedbackBody;
      final dinov3Item = DetectionItem(
        filename: 'bird.png',
        path: imagePath,
        fileType: 'png',
        width: 10,
        height: 10,
        species: const ['岩松鼠'],
        confidence: 0.785,
        detectionBoxes: const [
          DetectionBox(
            species: '岩松鼠',
            confidence: 0.785,
            bbox: [0.2, 0.2, 0.8, 0.8],
            candidates: [
              {
                'name': '岩松鼠',
                'conf': 0.785,
                'best_known_species': '岩松鼠',
                'ridge_score': 0.256,
                'within_score': 0.480,
                'box_known_score': 1.090,
                'sequence_known_score': 0.864,
              },
            ],
          ),
        ],
      );
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          if (request.method == 'GET' &&
              request.url.path.endsWith('/explain')) {
            return _jsonResponse({
              'species': '岩松鼠',
              'known_score': 0.864,
              'threshold': -0.332,
              'rejection': {'mode': 'ridge_within'},
              'nearest_species': [
                {
                  'name': '岩松鼠',
                  'squared_distance': 0.1,
                  'cosine_score': 0.9,
                  'source': 'memory',
                },
              ],
              'projection': {
                'method': 'pca',
                'species': ['岩松鼠'],
                'points': [
                  {'kind': 'current', 'species': '岩松鼠', 'x': 0, 'y': 0},
                ],
              },
              'current_example_available': false,
            });
          }
          if (request.method == 'POST' &&
              request.url.path.endsWith('/api/dino/feedback/box')) {
            feedbackBody = jsonDecode(request.body) as Map<String, dynamic>;
            return _jsonResponse({
              'item': {
                'filename': 'bird.png',
                'path': imagePath,
                'file_type': 'png',
                'species': ['岩松鼠'],
                'detection_boxes': [
                  {
                    'species': '岩松鼠',
                    'bbox': [0.2, 0.2, 0.8, 0.8],
                    'confidence': 0.785,
                    'observation_id': expectedObservationId,
                    'predicted_species': '岩松鼠',
                  },
                ],
              },
              'operation_id': feedbackBody?['feedback_operation_id'],
            });
          }
          return _jsonResponse({});
        }),
      );
      addTearDown(api.close);
      await tester.pumpWidget(_screen(api, directory.path, dinov3Item));
      await _waitForImage(tester);
      await _openBoxDetails(tester);
      await tester.pumpAndSettle();

      final dialog = find.byKey(const ValueKey('dino-detection-box-dialog'));
      expect(dialog, findsOneWidget);
      expect(
        find.descendant(of: dialog, matching: find.text('#1 岩松鼠 · 检测框校验')),
        findsOneWidget,
      );
      final panel = tester.widget<DinoFeatureExplanationPanel>(
        find.byType(DinoFeatureExplanationPanel),
      );
      expect(panel.observationId, expectedObservationId);
      expect(find.text('序列门控 0.8640'), findsOneWidget);
      expect(
        find.text('二维图用于展示白化特征空间近邻；实际判定结合因果历史适配、Within 近邻与 Ridge 序列门控。'),
        findsOneWidget,
      );
      expect(find.textContaining('该检测框缺少检测框标识'), findsNothing);

      for (final label in ['正确', '修改物种', '空 / 误检', '不参与学习']) {
        final button = find.descendant(
          of: dialog,
          matching: find.widgetWithText(OutlinedButton, label),
        );
        expect(button, findsOneWidget);
        expect(
          tester.widget<OutlinedButton>(button).onPressed,
          isNotNull,
          reason:
              '$label should be enabled for a synthesized dinov3 observation',
        );
      }

      await tester.tap(
        find.descendant(
          of: dialog,
          matching: find.widgetWithText(OutlinedButton, '正确'),
        ),
      );
      await tester.pumpAndSettle();
      expect(feedbackBody?['observation_id'], expectedObservationId);
      expect(feedbackBody?['file_path'], imagePath);

      await tester.pump(const Duration(seconds: 5));
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'a located empty box supports selection, movement, resize and its own menu without restoring',
    (tester) async {
      _setSize(tester, 1280);
      var coords = [.2, .2, .8, .8];
      final writes = <Map<String, dynamic>>[];
      final refreshedPaths = <String>[];
      var fullRefreshCount = 0;
      Map<String, dynamic> payload() => {
        'filename': 'bird.png',
        'path': imagePath,
        'file_type': 'png',
        'width': 10,
        'height': 10,
        'species': ['中亚兔'],
        'detection_data': {
          '物种名称': '中亚兔',
          '物种数量': '1',
          '最低置信度': '人工校验',
          'image_annotation': {'species': '中亚兔', 'count': '1'},
          'annotation_review': {'kind': 'conflict', 'reason': '请核对空框'},
          'sequence_completed': true,
        },
        'detection_boxes': [
          {
            'species': '空',
            'feedback_status': 'confirmed',
            'observation_id': 'dinov3:empty-edit',
            'bbox': coords,
            'candidates': [
              {
                'source': 'dinov3_ridge_within',
                'name': '中亚兔',
                'accepted': true,
                'box_known_score': 1.297,
                'box_threshold': -1.018,
              },
            ],
          },
        ],
      };
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          final body = jsonDecode(request.body) as Map<String, dynamic>;
          writes.add(body);
          coords = List<double>.from(body['bbox'] as List);
          return _jsonResponse({
            'operation_id': body['feedback_operation_id'],
            'item': payload(),
          });
        }),
      );
      addTearDown(api.close);
      await tester.pumpWidget(
        _screen(
          api,
          directory.path,
          DetectionItem.fromJson(payload()),
          onItemUpdated: (_) {},
          onRefresh: () async => fullRefreshCount++,
          onRefreshChangedPaths: (paths) async => refreshedPaths.addAll(paths),
        ),
      );
      await _waitForImage(tester);
      final locate = find.byKey(const ValueKey('locate-detection-0'));
      await tester.ensureVisible(locate);
      await tester.pumpAndSettle();
      await tester.tapAt(
        tester.getTopLeft(locate) +
            Offset(20, tester.getSize(locate).height / 2),
      );
      await tester.pumpAndSettle();
      final highlight = find.byKey(const ValueKey('score-box-0'));
      final center = tester.getCenter(highlight);
      final side = tester.getSize(find.byType(Image)).shortestSide;
      DetectionMediaViewer viewer() => tester.widget<DetectionMediaViewer>(
        find.byType(DetectionMediaViewer),
      );
      expect(viewer().visibleBoxes, isEmpty);
      await tester.tapAt(center, kind: PointerDeviceKind.mouse);
      await tester.pumpAndSettle();
      expect(viewer().selectedObservationId, 'dinov3:empty-edit');
      expect(writes, isEmpty);
      await tester.dragFrom(
        center,
        Offset(.1 * side, 0),
        kind: PointerDeviceKind.mouse,
      );
      await tester.pumpAndSettle();
      expect(writes.single['previous_bbox'], [.2, .2, .8, .8]);
      expect(coords[0], closeTo(.3, .001));
      final moved = coords;
      await tester.dragFrom(
        center + Offset(.4 * side, .3 * side),
        Offset(side, side),
        kind: PointerDeviceKind.mouse,
      );
      await tester.pumpAndSettle();
      expect(writes.length, 2);
      expect(writes.last['previous_bbox'], moved);
      expect(coords[2], 1);
      expect(coords[3], 1);
      expect(fullRefreshCount, 0);
      expect(refreshedPaths, isNotEmpty);
      expect(refreshedPaths.every((path) => path == imagePath), isTrue);
      expect(viewer().visibleBoxes, isEmpty);
      expect(viewer().item.detectionBoxes.single.species, '空');
      expect(viewer().item.detectionData['物种数量'], '1');
      await tester.tapAt(center - Offset(side * .45, 0));
      await tester.pumpAndSettle();
      expect(viewer().selectedObservationId, isNull);
      expect(viewer().scoreFocus, isNull);
      await tester.tapAt(
        tester.getTopLeft(locate) +
            Offset(20, tester.getSize(locate).height / 2),
      );
      await tester.pumpAndSettle();
      await _openBoxMenu(tester, tester.getCenter(highlight));
      expect(find.text('恢复为有效目标'), findsOneWidget);
      expect(find.text('修改物种'), findsOneWidget);
      expect(find.text('详细信息'), findsOneWidget);
      await tester.tap(find.text('恢复为有效目标'));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('dino-restore-box-dialog')),
        findsOneWidget,
      );
      expect(writes.map((w) => w['action']), ['geometry', 'geometry']);
      expect(
        writes.every((w) => w['observation_id'] == 'dinov3:empty-edit'),
        isTrue,
      );
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'annotation conflict keeps ordinary groups and restores with clicked bbox, reload and undo',
    (tester) async {
      _setSize(tester, 1280);
      Map<String, dynamic>? feedbackBody;
      Map<String, dynamic>? revertBody;
      var refreshCount = 0;
      final slowScan = Completer<void>();
      String? restoreOperationId;
      final conflict = DetectionItem(
        filename: 'bird.png',
        path: imagePath,
        fileType: 'png',
        width: 10,
        height: 10,
        species: const ['中亚兔'],
        confidence: 0.42,
        detectionData: const {
          '最低置信度': '人工校验',
          '物种名称': '中亚兔',
          '物种数量': '1',
          'image_annotation': {
            'species': '中亚兔',
            'count': '1',
            'source': 'human',
          },
          'annotation_review': {
            'kind': 'conflict',
            'reason': '整图标注中亚兔 1 只，但唯一检测框被人工标为空',
          },
          'sequence_completed': true,
        },
        detectionBoxes: const [
          DetectionBox(
            species: '空',
            predictedSpecies: '中亚兔',
            feedbackStatus: 'confirmed',
            observationId: 'dinov3:conflict-1',
            bbox: [0.1, 0.2, 0.7, 0.8],
            candidates: [
              {
                'name': 'Unknown',
                'accepted': false,
                'source': 'dinov3_ridge_within',
                'box_known_score': -1.2,
                'box_threshold': -0.5,
              },
            ],
          ),
        ],
      );
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          if (request.method == 'POST' &&
              request.url.path.endsWith('/api/dino/feedback/box')) {
            feedbackBody = jsonDecode(request.body) as Map<String, dynamic>;
            restoreOperationId =
                feedbackBody!['feedback_operation_id'] as String?;
            return _jsonResponse({
              'item': {
                'filename': 'bird.png',
                'path': imagePath,
                'file_type': 'png',
                'width': 10,
                'height': 10,
                'species': ['中亚兔'],
                'confidence': 0.42,
                'detection_data': {
                  '最低置信度': '人工校验',
                  '物种名称': '中亚兔',
                  '物种数量': '1',
                  'image_annotation': {
                    'species': '中亚兔',
                    'count': '1',
                    'source': 'human',
                  },
                  'sequence_completed': true,
                },
                'detection_boxes': [
                  {
                    'species': '中亚兔',
                    'predicted_species': '中亚兔',
                    'feedback_status': 'confirmed',
                    'observation_id': 'dinov3:conflict-1',
                    'bbox': [0.1, 0.2, 0.7, 0.8],
                  },
                ],
              },
              'operation_id': restoreOperationId,
              'affected_species': const <String>[],
            });
          }
          if (request.method == 'POST' &&
              request.url.path.endsWith('/api/dino/feedback/revert')) {
            revertBody = jsonDecode(request.body) as Map<String, dynamic>;
            return _jsonResponse({
              'operation_id': revertBody!['feedback_operation_id'],
              'affected_species': const <String>[],
            });
          }
          return _jsonResponse({});
        }),
      );
      addTearDown(api.close);

      await tester.pumpWidget(
        _screen(
          api,
          directory.path,
          conflict,
          onItemUpdated: (_) {},
          onRefresh: () async {
            refreshCount++;
            if (refreshCount == 1) await slowScan.future;
          },
        ),
      );
      await _waitForImage(tester);

      final speciesList = find.byKey(const ValueKey('validation-species-list'));
      expect(
        find.descendant(of: speciesList, matching: find.text('标注冲突')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: speciesList, matching: find.text('中亚兔')),
        findsOneWidget,
      );
      expect(find.textContaining('整图标注中亚兔 1 只'), findsOneWidget);
      final banner = find.byKey(const ValueKey('annotation-review-conflict'));
      final beforeLocation = tester.getRect(banner);
      final viewerSize = tester.getSize(find.byType(DetectionMediaViewer));

      final locate = find.byKey(const ValueKey('locate-detection-0'));
      await tester.ensureVisible(locate);
      await tester.pumpAndSettle();
      await tester.tapAt(
        tester.getTopLeft(locate) +
            Offset(24, tester.getSize(locate).height / 2),
      );
      await tester.pumpAndSettle();
      expect(feedbackBody, isNull);
      expect(find.byKey(const ValueKey('score-box-0')), findsOneWidget);

      final confirm = find.byKey(const ValueKey('confirm-restore-focused-box'));
      expect(tester.getRect(banner), beforeLocation);
      expect(tester.getSize(find.byType(DetectionMediaViewer)), viewerSize);
      expect(
        tester.getRect(confirm).right,
        closeTo(beforeLocation.right - 11, 2),
      );
      await tester.ensureVisible(confirm);
      await tester.pumpAndSettle();
      await tester.tap(confirm);
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('dino-restore-box-dialog')),
        findsOneWidget,
      );
      final speciesField = tester.widget<TextField>(
        find.byKey(const ValueKey('dino-restore-species-field')),
      );
      expect(speciesField.controller?.text, '中亚兔');
      expect(feedbackBody, isNull);

      await tester.tap(find.byKey(const ValueKey('dino-restore-confirm')));
      await tester.pumpAndSettle();
      expect(feedbackBody, isNotNull);
      expect(feedbackBody!['action'], 'restore');
      expect(feedbackBody!['observation_id'], 'dinov3:conflict-1');
      expect(feedbackBody!['previous_bbox'], [0.1, 0.2, 0.7, 0.8]);
      expect(feedbackBody!['species_name'], '中亚兔');
      expect(feedbackBody!.containsKey('bbox'), isFalse);
      expect(refreshCount, 1);

      // The server already saved this frame. Undo and editing must work
      // even when the camera scan still has thousands of files to read.
      expect(slowScan.isCompleted, isFalse);
      await _openBoxMenu(tester);
      expect(find.text('修改物种'), findsOneWidget);
      await tester.sendKeyEvent(LogicalKeyboardKey.escape);
      await tester.pumpAndSettle();
      await tester.tap(find.byTooltip('撤回上一步校验'));
      await tester.pumpAndSettle();
      expect(revertBody, isNotNull);
      expect(revertBody!['feedback_operation_id'], restoreOperationId);
      slowScan.complete();
      await tester.pumpAndSettle();

      await tester.pump(const Duration(seconds: 5));
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'risk group requires manual species on a narrow layout and sends previous_bbox',
    (tester) async {
      tester.view.physicalSize = const Size(360, 1400);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      Map<String, dynamic>? feedbackBody;
      final risk = DetectionItem(
        filename: 'bird.png',
        path: imagePath,
        fileType: 'png',
        width: 10,
        height: 10,
        species: const ['Unknown'],
        detectionData: const {
          'sequence_completed': true,
          'annotation_review': {'kind': 'risk', 'reason': '旧联动将唯一框标空，但整图未人工复核'},
        },
        detectionBoxes: const [
          DetectionBox(
            species: '空',
            predictedSpecies: '岩松鼠',
            feedbackStatus: 'confirmed',
            observationId: 'dinov3:risk-1',
            bbox: [0.2, 0.25, 0.6, 0.75],
            candidates: [
              {
                'name': 'Unknown',
                'accepted': false,
                'source': 'dinov3_ridge_within',
                'box_known_score': -1.3,
                'box_threshold': -0.5,
              },
            ],
          ),
        ],
      );
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          if (request.method == 'POST' &&
              request.url.path.endsWith('/api/dino/feedback/box')) {
            feedbackBody = jsonDecode(request.body) as Map<String, dynamic>;
            return _jsonResponse({
              'item': {
                'filename': 'bird.png',
                'path': imagePath,
                'file_type': 'png',
                'width': 10,
                'height': 10,
                'species': ['赤狐'],
                'detection_boxes': [
                  {
                    'species': '赤狐',
                    'feedback_status': 'confirmed',
                    'observation_id': 'dinov3:risk-1',
                    'bbox': [0.2, 0.25, 0.6, 0.75],
                  },
                ],
              },
              'operation_id': feedbackBody!['feedback_operation_id'],
            });
          }
          return _jsonResponse({});
        }),
      );
      addTearDown(api.close);

      await tester.pumpWidget(
        _screen(
          api,
          directory.path,
          risk,
          speciesTypes: const {'中亚兔': '兽类', '赤狐': '兽类'},
        ),
      );
      await _waitForImage(tester);
      expect(tester.takeException(), isNull);
      final speciesList = find.byKey(const ValueKey('validation-species-list'));
      expect(
        find.descendant(of: speciesList, matching: find.text('疑似误标')),
        findsOneWidget,
      );
      final riskBanner = find.byKey(const ValueKey('annotation-review-risk'));
      final riskBefore = tester.getRect(riskBanner);

      final locate = find.byKey(const ValueKey('locate-detection-0'));
      await tester.ensureVisible(locate);
      await tester.pumpAndSettle();
      await tester.tapAt(
        tester.getTopLeft(locate) +
            Offset(24, tester.getSize(locate).height / 2),
      );
      await tester.pumpAndSettle();
      final confirm = find.byKey(const ValueKey('confirm-restore-focused-box'));
      expect(tester.getRect(riskBanner), riskBefore);
      expect(tester.getRect(confirm).right, closeTo(riskBefore.right - 11, 2));
      await tester.ensureVisible(confirm);
      await tester.pumpAndSettle();
      await tester.tap(confirm);
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);

      final confirmButton = find.byKey(const ValueKey('dino-restore-confirm'));
      expect(tester.widget<FilledButton>(confirmButton).onPressed, isNull);
      final input = find.byKey(const ValueKey('dino-restore-species-field'));
      await tester.enterText(input, 'zyt');
      await tester.pumpAndSettle();
      final match = find.byKey(const ValueKey('species-option-中亚兔'));
      expect(match, findsOneWidget);
      await tester.enterText(input, 'zhongya');
      await tester.pumpAndSettle();
      await tester.tap(match);
      await tester.pumpAndSettle();
      expect(tester.widget<TextField>(input).controller!.text, '中亚兔');
      expect(feedbackBody, isNull);
      await tester.pump();
      expect(tester.widget<FilledButton>(confirmButton).onPressed, isNotNull);
      await tester.tap(confirmButton);
      await tester.pumpAndSettle();

      expect(feedbackBody, isNotNull);
      expect(feedbackBody!['action'], 'restore');
      expect(feedbackBody!['species_name'], '中亚兔');
      expect(feedbackBody!['previous_bbox'], [0.2, 0.25, 0.6, 0.75]);
      expect(feedbackBody!.containsKey('bbox'), isFalse);

      await tester.pump(const Duration(seconds: 5));
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'confirmed empty photo asks to edit the whole image before restoring a box',
    (tester) async {
      _setSize(tester, 1280);
      final requests = <http.Request>[];
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          requests.add(request);
          return _jsonResponse({});
        }),
      );
      addTearDown(api.close);
      final emptyPhoto = DetectionItem(
        filename: 'bird.png',
        path: imagePath,
        fileType: 'png',
        width: 10,
        height: 10,
        species: const ['空'],
        detectionData: const {
          '最低置信度': '人工校验',
          '物种名称': '空',
          '物种数量': '0',
          'image_annotation': {'species': '空', 'count': '0', 'source': 'human'},
          'annotation_review': {
            'kind': 'risk',
            'reason': '旧联动框仍为人工误检，整图已人工确认空',
          },
          'sequence_completed': true,
        },
        detectionBoxes: const [
          DetectionBox(
            species: '空',
            predictedSpecies: '岩松鼠',
            feedbackStatus: 'confirmed',
            observationId: 'dinov3:empty-photo-1',
            bbox: [0.15, 0.2, 0.55, 0.65],
            candidates: [
              {
                'name': 'Unknown',
                'accepted': false,
                'source': 'dinov3_ridge_within',
              },
            ],
          ),
        ],
      );
      await tester.pumpWidget(_screen(api, directory.path, emptyPhoto));
      await _waitForImage(tester);
      final locate = find.byKey(const ValueKey('locate-detection-0'));
      await tester.ensureVisible(locate);
      await tester.pumpAndSettle();
      await tester.tapAt(
        tester.getTopLeft(locate) +
            Offset(24, tester.getSize(locate).height / 2),
      );
      await tester.pumpAndSettle();

      expect(find.textContaining('整图已确认为空，请先修改整图标注'), findsOneWidget);
      expect(
        find.byKey(const ValueKey('confirm-restore-focused-box')),
        findsNothing,
      );
      final edit = find.byKey(const ValueKey('edit-empty-image-from-review'));
      expect(edit, findsOneWidget);
      await tester.tap(edit);
      await tester.pumpAndSettle();
      expect(find.text('其他标注'), findsOneWidget);
      expect(requests, isEmpty);
      await tester.tap(find.widgetWithText(TextButton, '取消'));
      await tester.pumpAndSettle();
      expect(requests, isEmpty);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'collapsed annotation group selects its conflict file instead of the first burst member',
    (tester) async {
      _setSize(tester, 1280);
      final plainPath = '${directory.path}/a_plain.png';
      final conflictPath = '${directory.path}/b_conflict.png';
      final imageBytes = File(imagePath).readAsBytesSync();
      File(plainPath).writeAsBytesSync(imageBytes);
      File(conflictPath).writeAsBytesSync(imageBytes);
      final plain = DetectionItem(
        filename: 'a_plain.png',
        path: plainPath,
        fileType: 'png',
        width: 10,
        height: 10,
        species: const ['赤狐'],
        confidence: 0.9,
        detectionData: const {
          '最低置信度': '人工校验',
          '物种名称': '赤狐',
          '物种数量': '1',
          'image_annotation': {'species': '赤狐', 'count': '1'},
          'sequence_completed': true,
        },
        detectionBoxes: const [
          DetectionBox(
            species: '赤狐',
            predictedSpecies: '赤狐',
            confidence: 0.9,
            feedbackStatus: 'image_label',
            observationId: 'dinov3:plain-1',
            bbox: [0.15, 0.2, 0.55, 0.65],
            candidates: [
              {
                'name': '赤狐',
                'accepted': true,
                'box_known_score': 0.8,
                'box_threshold': 0.1,
                'source': 'dinov3_ridge_within',
              },
            ],
          ),
        ],
      );
      final conflict = DetectionItem(
        filename: 'b_conflict.png',
        path: conflictPath,
        fileType: 'png',
        width: 10,
        height: 10,
        species: const ['中亚兔'],
        confidence: 0.42,
        detectionData: const {
          '最低置信度': '人工校验',
          '物种名称': '中亚兔',
          '物种数量': '1',
          'image_annotation': {'species': '中亚兔', 'count': '1'},
          'annotation_review': {
            'kind': 'conflict',
            'reason': '整图标注中亚兔 1 只，但唯一检测框被人工标为空',
          },
          'sequence_completed': true,
        },
        detectionBoxes: const [
          DetectionBox(
            species: '空',
            predictedSpecies: '中亚兔',
            feedbackStatus: 'confirmed',
            observationId: 'dinov3:group-conflict-1',
            bbox: [0.2, 0.2, 0.7, 0.7],
            candidates: [
              {
                'name': 'Unknown',
                'accepted': false,
                'source': 'dinov3_ridge_within',
              },
            ],
          ),
        ],
      );
      final api = NeriApiClient(
        httpClient: MockClient((_) async => _jsonResponse({})),
      );
      addTearDown(api.close);

      await tester.pumpWidget(
        _screen(
          api,
          directory.path,
          plain,
          itemsOverride: [plain, conflict],
          autoGroup: true,
        ),
      );
      await _pumpUntilImageDecoded(tester);
      await tester.pump(const Duration(milliseconds: 300));
      DetectionMediaViewer viewer() => tester.widget<DetectionMediaViewer>(
        find.byType(DetectionMediaViewer),
      );
      expect(viewer().item.path, conflictPath);

      final speciesList = find.byKey(const ValueKey('validation-species-list'));
      await tester.tap(
        find.descendant(of: speciesList, matching: find.textContaining('赤狐')),
      );
      await tester.pump();
      await _pumpUntilImageDecoded(tester);
      await tester.pump(const Duration(milliseconds: 300));
      expect(viewer().item.path, plainPath);
      await tester.tap(
        find.descendant(of: speciesList, matching: find.text('标注冲突')),
      );
      await tester.pump();
      await _pumpUntilImageDecoded(tester);
      await tester.pump(const Duration(milliseconds: 300));
      expect(viewer().item.path, conflictPath);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'annotation conflict and risk records stay out of empty photo deletion',
    (tester) async {
      _setSize(tester, 1280);
      Map<String, dynamic>? exportBody;
      final conflict = DetectionItem(
        filename: 'bird.png',
        path: imagePath,
        fileType: 'png',
        width: 10,
        height: 10,
        species: const ['Unknown'],
        detectionData: const {
          'sequence_completed': true,
          'annotation_review': {'kind': 'conflict', 'reason': '整图与检测框标注冲突'},
        },
        detectionBoxes: const [
          DetectionBox(
            species: '空',
            feedbackStatus: 'confirmed',
            observationId: 'dinov3:export-conflict',
            bbox: [0.1, 0.1, 0.5, 0.5],
            candidates: [
              {
                'name': 'Unknown',
                'accepted': false,
                'source': 'dinov3_ridge_within',
              },
            ],
          ),
        ],
      );
      final risk = DetectionItem(
        filename: 'risk.png',
        path: '${directory.path}/risk.png',
        fileType: 'png',
        width: 10,
        height: 10,
        species: const ['Unknown'],
        detectionData: const {
          'sequence_completed': true,
          'annotation_review': {'kind': 'risk', 'reason': '旧联动标空但未整图复核'},
        },
        detectionBoxes: const [
          DetectionBox(
            species: '空',
            feedbackStatus: 'confirmed',
            observationId: 'dinov3:export-risk',
            bbox: [0.2, 0.2, 0.6, 0.6],
            candidates: [
              {
                'name': 'Unknown',
                'accepted': false,
                'source': 'dinov3_ridge_within',
              },
            ],
          ),
        ],
      );
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          if (request.url.path == '/api/validation/export') {
            exportBody = jsonDecode(request.body) as Map<String, dynamic>;
            return _jsonResponse({
              'output_path': '${directory.path}/result.csv',
              'file_format': 'csv',
              'exported_count': 2,
            });
          }
          return _jsonResponse({});
        }),
      );
      addTearDown(api.close);

      await tester.pumpWidget(
        _screen(
          api,
          directory.path,
          conflict,
          itemsOverride: [conflict, risk],
          exportMode: 'csv',
        ),
      );
      await _waitForImage(tester);
      await tapExport(tester, label: '导出为csv');
      expect(exportBody, isNotNull);
      expect(exportBody!['delete_empty_photos'], isFalse);
      expect(exportBody!['empty_photo_paths'], isEmpty);
      await tester.pump(const Duration(seconds: 5));
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'preview shows annotation conflict notice and locates the excluded box without overflow',
    (tester) async {
      tester.view.physicalSize = const Size(360, 1100);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      final conflict = DetectionItem(
        filename: 'bird.png',
        path: imagePath,
        fileType: 'png',
        width: 10,
        height: 10,
        species: const ['中亚兔'],
        confidence: 0.42,
        detectionData: const {
          '最低置信度': '人工校验',
          '物种名称': '中亚兔',
          '物种数量': '1',
          'image_annotation': {'species': '中亚兔', 'count': '1'},
          'annotation_review': {
            'kind': 'conflict',
            'reason': '整图标注中亚兔 1 只，但唯一检测框被人工标为空',
          },
          'sequence_completed': true,
        },
        detectionBoxes: const [
          DetectionBox(
            species: '空',
            predictedSpecies: '中亚兔',
            feedbackStatus: 'confirmed',
            observationId: 'dinov3:preview-conflict',
            bbox: [0.1, 0.2, 0.7, 0.8],
            candidates: [
              {
                'name': 'Unknown',
                'accepted': false,
                'source': 'dinov3_ridge_within',
              },
            ],
          ),
        ],
      );
      await tester.pumpWidget(_preview(conflict, textScale: 1.6));
      await _waitForImage(tester);
      expect(tester.takeException(), isNull);
      expect(
        find.byKey(const ValueKey('annotation-review-conflict')),
        findsOneWidget,
      );
      expect(
        find.byKey(const ValueKey('dino-score-review-conflict')),
        findsOneWidget,
      );
      expect(find.byKey(const ValueKey('dino-review-box-0')), findsOneWidget);

      final locate = find.byKey(const ValueKey('locate-detection-0'));
      await tester.ensureVisible(locate);
      await tester.pumpAndSettle();
      await tester.tapAt(
        tester.getTopLeft(locate) +
            Offset(24, tester.getSize(locate).height / 2),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const ValueKey('score-box-0')), findsOneWidget);
      expect(tester.takeException(), isNull);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );
}

class _CountingList<T> extends ListBase<T> {
  _CountingList(this._items);

  final List<T> _items;
  int reads = 0;

  @override
  int get length => _items.length;

  @override
  set length(int value) => _items.length = value;

  @override
  T operator [](int index) {
    reads++;
    return _items[index];
  }

  @override
  void operator []=(int index, T value) => _items[index] = value;
}

Widget _preview(
  DetectionItem item, {
  String selectedSpecies = previewAllSpeciesLabel,
  double confidence = 0.25,
  double textScale = 1,
  ValueChanged<double>? onConfidenceChanged,
  ValueChanged<bool>? onShowDetectionsChanged,
  ValueChanged<DetectionItem>? onDetect,
}) => MaterialApp(
  theme: buildNeriTheme(ColorScheme.fromSeed(seedColor: Colors.green)),
  builder: (context, child) => MediaQuery(
    data: MediaQuery.of(
      context,
    ).copyWith(textScaler: TextScaler.linear(textScale)),
    child: child!,
  ),
  home: Scaffold(
    body: PreviewScreen(
      inputPath: File(item.path).parent.path,
      items: [item],
      selectedIndex: 0,
      selectedItem: item,
      speciesTypes: const {},
      useCombinedConfidence: false,
      showDetections: true,
      onShowDetectionsChanged: onShowDetectionsChanged ?? (_) {},
      selectedSpeciesFilter: selectedSpecies,
      onSpeciesFilterChanged: (_) {},
      confidenceThreshold: confidence,
      onConfidenceThresholdChanged: onConfidenceChanged ?? (_) {},
      detecting: false,
      loading: false,
      onDetectCurrentImage: onDetect ?? (_) {},
      onSelected: (_, _) {},
      onLoadMetadata: (_) async {},
      onRefresh: () async {},
      onOpenExternal: (_) {},
    ),
  ),
);

Future<void> _openBoxMenu(WidgetTester tester, [Offset? position]) async {
  await tester.tapAt(
    position ?? tester.getCenter(find.byType(Image)),
    kind: PointerDeviceKind.mouse,
    buttons: kSecondaryMouseButton,
  );
  await tester.pumpAndSettle();
}

Future<void> _openBoxDetails(WidgetTester tester, [Offset? position]) async {
  await _openBoxMenu(tester, position);
  await tester.tap(find.text('详细信息'));
  await tester.pumpAndSettle();
}

void _setSize(WidgetTester tester, double width) {
  tester.view.physicalSize = Size(width, 900);
  tester.view.devicePixelRatio = 1;
  addTearDown(tester.view.resetPhysicalSize);
  addTearDown(tester.view.resetDevicePixelRatio);
}

Future<void> _waitForImage(WidgetTester tester) async {
  for (
    var attempt = 0;
    attempt < 100 && find.byType(Image).evaluate().isEmpty;
    attempt++
  ) {
    await tester.runAsync(
      () => Future<void>.delayed(const Duration(milliseconds: 10)),
    );
    await tester.pump();
  }
  expect(find.byType(Image), findsOneWidget);
  await tester.pumpAndSettle();
}

Future<void> _pumpUntilImageDecoded(WidgetTester tester) async {
  for (var attempt = 0; attempt < 100; attempt++) {
    await tester.runAsync(
      () => Future<void>.delayed(const Duration(milliseconds: 10)),
    );
    await tester.pump(const Duration(milliseconds: 10));
    if (tester
        .widgetList<RawImage>(find.byType(RawImage))
        .any((widget) => widget.image != null)) {
      return;
    }
  }
  fail('The selected image did not finish loading');
}

http.Response _jsonResponse(Map<String, dynamic> json) => http.Response(
  jsonEncode(json),
  200,
  headers: const {'content-type': 'application/json; charset=utf-8'},
);

Map<String, dynamic> _searchJob({
  required String jobId,
  required String state,
  String phase = '',
  int completed = 0,
  int total = 0,
  double progress = 0,
  bool photosReady = false,
  int photoCount = 0,
  int cameraPhotoTotal = 0,
  int cameraVideoTotal = 0,
  String? error,
  Map<String, dynamic>? result,
}) => {
  'job_id': jobId,
  'state': state,
  'phase': phase,
  'completed': completed,
  'total': total,
  'progress': progress,
  'photos_ready': photosReady,
  'photo_count': photoCount,
  'camera_photo_total': cameraPhotoTotal,
  'camera_video_total': cameraVideoTotal,
  if (error != null) 'error': error,
  if (result != null) 'result': result,
};

Map<String, dynamic> _reviewResult({
  required String reviewId,
  required String seedPath,
  required String secondPath,
}) => {
  'review_id': reviewId,
  'candidates': [
    {
      'path': seedPath,
      'bbox': [.2, .2, .8, .8],
      'seed': true,
      'score': 1,
      'species': '中亚兔',
      'observation_id': 'bird-1',
      'reason': '种子框',
    },
    {
      'path': secondPath,
      'bbox': [.2, .2, .8, .8],
      'seed': false,
      'score': .87,
      'species': '中亚兔',
      'observation_id': 'bird-2',
      'reason': '同机位相似',
    },
  ],
};

Widget _screen(
  NeriApiClient api,
  String path,
  DetectionItem item, {
  String? classificationModelPath = 'model.dino',
  String? rootPath,
  String exportMode = 'ask',
  Future<void> Function(String)? onFormatModeChanged,
  ThemeData? theme,
  List<DetectionItem>? itemsOverride,
  bool autoGroup = false,
  double minFrameRatio = 0,
  MarkValidationItem? onMarkItem,
  MarkValidationItems? onMarkItems,
  Future<void> Function()? onRefresh,
  ValueChanged<DetectionItem>? onItemUpdated,
  RefreshValidationChangedPaths? onRefreshChangedPaths,
  Map<String, String> speciesTypes = const {},
}) => MaterialApp(
  theme: theme,
  home: Scaffold(
    body: SpeciesValidationScreen(
      apiClient: api,
      inputPath: path,
      rootInputPath: rootPath ?? path,
      rootItems: itemsOverride ?? [item],
      exportFormatMode: exportMode,
      classificationModelPath: classificationModelPath,
      items: itemsOverride ?? [item],
      loading: false,
      refreshVersion: 0,
      speciesTypes: speciesTypes,
      useCombinedConfidence: false,
      minFrameRatio: minFrameRatio,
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
      onRefresh: onRefresh ?? () async {},
      onLoadMetadata: (_) async {},
      onOpenExternal: (_) {},
      onMarkItem:
          onMarkItem ??
          (
            candidate,
            action, {
            speciesName,
            speciesCount,
            speciesType,
            remark,
          }) async => candidate,
      onMarkItems:
          onMarkItems ??
          (
            candidates,
            action, {
            speciesName,
            speciesCount,
            speciesType,
            remark,
          }) async => candidates,
      onItemUpdated: onItemUpdated,
      onRefreshChangedPaths: onRefreshChangedPaths,
      onQuickMarkUsed: (_) async {},
      onQuickMarkReverted: (_) async {},
      onRedetectItems: (_, {required confidence}) async {},
      onFavoritePhotoPathsChanged: (_) async {},
      onFavoritePhotoExportModeChanged: (_) async {},
      onExportFormatModeChanged: onFormatModeChanged ?? (_) async {},
      onEmptyPhotoDeleteModeChanged: (_) async {},
      onAutoGroupInferredBurstSizeChanged: (_) {},
    ),
  ),
);
