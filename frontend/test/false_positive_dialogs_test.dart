import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/models/false_positive.dart';
import 'package:neri_flutter/src/widgets/false_positive_dialogs.dart';

const _pngBase64 =
    'iVBORw0KGgoAAAANSUhEUgAAAAoAAAAKCAIAAAACUFjqAAAAFUlEQVR4nGP8//8/A27AhEduBEsDAKXjAxF9kqZqAAAAAElFTkSuQmCC';

late Directory _tempDirectory;

void _setScreen(WidgetTester tester, Size size) {
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1;
  addTearDown(tester.view.resetPhysicalSize);
  addTearDown(tester.view.resetDevicePixelRatio);
}

String _writeImage(String relativePath) {
  final file = File(
    '${_tempDirectory.path}${Platform.pathSeparator}$relativePath',
  );
  file.parent.createSync(recursive: true);
  file.writeAsBytesSync(base64Decode(_pngBase64));
  return file.path;
}

String _missingPath(String relativePath) {
  return '${_tempDirectory.path}${Platform.pathSeparator}$relativePath';
}

Future<void> _openReview(
  WidgetTester tester, {
  required List<FalsePositiveCandidate> candidates,
  required bool burst,
  required ValueChanged<List<FalsePositiveCandidate>?> onResult,
  Size size = const Size(600, 750),
  Map<String, String> burstKeys = const {},
  Future<Uint8List> Function(String)? loadThumbnail,
}) async {
  _setScreen(tester, size);
  await tester.pumpWidget(
    MaterialApp(
      home: Builder(
        builder: (context) => Scaffold(
          body: TextButton(
            onPressed: () async {
              onResult(
                await showFalsePositiveReview(
                  context,
                  candidates: candidates,
                  burst: burst,
                  burstKeys: burstKeys,
                  loadThumbnail: loadThumbnail,
                ),
              );
            },
            child: const Text('打开复核'),
          ),
        ),
      ),
    ),
  );
  await tester.tap(find.text('打开复核'));
  await tester.pumpAndSettle();
  await _flushPreviewReads(tester);
}

// File reads run on the OS thread pool; pumping just the fake clock never
// advances pending opens/reads/closes before temporary directory cleanup.
Future<void> _flushPreviewReads(WidgetTester tester) async {
  for (var i = 0; i < 8; i++) {
    await tester.runAsync(
      () => Future<void>.delayed(const Duration(milliseconds: 10)),
    );
    await tester.pump();
  }
}

Future<void> _openSettings(
  WidgetTester tester, {
  required Map<String, dynamic> settings,
  required List<Map<String, dynamic>> rules,
  required String cameraPath,
  required ValueChanged<Map<String, dynamic>?> onResult,
  Size size = const Size(600, 750),
}) async {
  _setScreen(tester, size);
  await tester.pumpWidget(
    MaterialApp(
      home: Builder(
        builder: (context) => Scaffold(
          body: TextButton(
            onPressed: () async {
              onResult(
                await showFalsePositiveSettings(
                  context,
                  settings: settings,
                  rules: rules,
                  cameraPath: cameraPath,
                ),
              );
            },
            child: const Text('打开设置'),
          ),
        ),
      ),
    ),
  );
  await tester.tap(find.text('打开设置'));
  await tester.pumpAndSettle();
}

Future<void> _waitForFinder(WidgetTester tester, Finder finder) async {
  for (var attempt = 0; attempt < 80 && finder.evaluate().isEmpty; attempt++) {
    await tester.runAsync(
      () => Future<void>.delayed(const Duration(milliseconds: 10)),
    );
    await tester.pump();
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUp(() {
    _tempDirectory = Directory.systemTemp.createTempSync(
      'neri_false_positive_dialogs_',
    );
  });

  tearDown(() async {
    imageCache.clear();
    imageCache.clearLiveImages();
    if (!_tempDirectory.existsSync()) return;
    Object? lastError;
    for (var attempt = 0; attempt < 40; attempt++) {
      try {
        _tempDirectory.deleteSync(recursive: true);
        return;
      } on FileSystemException catch (error) {
        lastError = error;
        await Future<void>.delayed(const Duration(milliseconds: 25));
      }
    }
    if (lastError != null) throw lastError;
  });

  test('FalsePositiveCandidate parses and serializes the agreed JSON keys', () {
    final candidate = FalsePositiveCandidate.fromJson(<String, dynamic>{
      'path': r'C:\photos\burst\frame_01.jpg',
      'observation_id': 'obs-1',
      'species': '獐',
      'reason': '同连拍外观接近',
      'bbox': <dynamic>[0.1, '0.2', 0.6, 0.8],
      'score': '0.93',
      'seed': true,
      'frame_index': '4',
      'preview_path': r'C:\temp\frame_01_preview.jpg',
    });

    expect(candidate.path, r'C:\photos\burst\frame_01.jpg');
    expect(candidate.observationId, 'obs-1');
    expect(candidate.species, '獐');
    expect(candidate.reason, '同连拍外观接近');
    expect(candidate.bbox, <double>[0.1, 0.2, 0.6, 0.8]);
    expect(candidate.score, 0.93);
    expect(candidate.seed, isTrue);
    expect(candidate.frameIndex, 4);
    expect(candidate.previewPath, r'C:\temp\frame_01_preview.jpg');
    expect(candidate.filename, 'frame_01.jpg');

    final json = candidate.toJson();
    expect(json['path'], candidate.path);
    expect(json['observation_id'], 'obs-1');
    expect(json['species'], '獐');
    expect(json['reason'], '同连拍外观接近');
    expect(json['bbox'], <double>[0.1, 0.2, 0.6, 0.8]);
    expect(json['score'], 0.93);
    expect(json['seed'], isTrue);
    expect(json['frame_index'], 4);
    expect(json['preview_path'], r'C:\temp\frame_01_preview.jpg');

    final empty = FalsePositiveCandidate.fromJson(<String, dynamic>{});
    expect(empty.path, isEmpty);
    expect(empty.observationId, isEmpty);
    expect(empty.bbox, isEmpty);
    expect(empty.score, 0);
    expect(empty.seed, isFalse);
    expect(empty.frameIndex, isNull);
    expect(empty.previewPath, isNull);
    expect(empty.otherBoxes, isEmpty);
    expect(empty.onlyBox, isFalse);
  });

  test(
    'FalsePositiveCandidate parses frame context fields and keeps legacy JSON',
    () {
      final candidate = FalsePositiveCandidate.fromJson(<String, dynamic>{
        'path': r'C:\photos\camera\frame_02.jpg',
        'observation_id': 'obs-2',
        'species': '白鹭',
        'bbox': <dynamic>[12, '24.5', 120, 240],
        'score': 0.8,
        'only_box': 'true',
        'other_boxes': <dynamic>[
          <String, dynamic>{
            'bbox': <dynamic>[0.1, '0.2', 0.35, 0.6],
            'species': '池鹭',
            'auto_excluded': false,
          },
          <String, dynamic>{
            'bbox': <dynamic>[5, 2, 9, 8],
            'species': '獐',
            'auto_excluded': 1,
          },
          'ignored',
        ],
      });

      expect(candidate.onlyBox, isTrue);
      expect(candidate.otherBoxes, hasLength(2));
      expect(candidate.otherBoxes[0].bbox, <double>[0.1, 0.2, 0.35, 0.6]);
      expect(candidate.otherBoxes[0].species, '池鹭');
      expect(candidate.otherBoxes[0].autoExcluded, isFalse);
      expect(candidate.otherBoxes[1].bbox, <double>[5, 2, 9, 8]);
      expect(candidate.otherBoxes[1].species, '獐');
      expect(candidate.otherBoxes[1].autoExcluded, isTrue);

      final json = candidate.toJson();
      expect(json['only_box'], isTrue);
      final otherBoxes = json['other_boxes'] as List<dynamic>;
      expect(otherBoxes, hasLength(2));
      expect((otherBoxes[0] as Map<String, dynamic>)['bbox'], <double>[
        0.1,
        0.2,
        0.35,
        0.6,
      ]);
      expect((otherBoxes[0] as Map<String, dynamic>)['species'], '池鹭');
      expect((otherBoxes[0] as Map<String, dynamic>)['auto_excluded'], isFalse);
      expect((otherBoxes[1] as Map<String, dynamic>)['auto_excluded'], isTrue);

      final legacy = FalsePositiveCandidate.fromJson(<String, dynamic>{
        'path': 'legacy.jpg',
        'observation_id': 'legacy',
      });
      expect(legacy.onlyBox, isFalse);
      expect(legacy.otherBoxes, isEmpty);
      expect(legacy.toJson()['only_box'], isFalse);
      expect(legacy.toJson()['other_boxes'], isEmpty);
    },
  );

  testWidgets(
    'review dialog sorts candidates, defaults the seed, and opens the original location',
    (tester) async {
      final seedPath = _writeImage('burst/frame_01.png');
      final highPath = _writeImage('burst/frame_02.png');
      final missingLowPath = _missingPath('burst/missing.png');
      final videoSeedPath = _missingPath('video/frame_01.mp4');
      final candidates = <FalsePositiveCandidate>[
        FalsePositiveCandidate(
          path: missingLowPath,
          observationId: 'low',
          species: '獐',
          reason: '同机位外观较低',
          bbox: const <double>[0.2, 0.2, 0.4, 0.5],
          score: 0.72,
          frameIndex: 3,
        ),
        FalsePositiveCandidate(
          path: videoSeedPath,
          previewPath: seedPath,
          observationId: 'seed',
          species: '獐',
          reason: '用户选中的原始框',
          bbox: const <double>[0.1, 0.2, 0.5, 0.8],
          score: 0.86,
          seed: true,
          frameIndex: 1,
        ),
        FalsePositiveCandidate(
          path: highPath,
          observationId: 'high',
          species: '獐',
          reason: '同连拍外观高度相似',
          bbox: const <double>[0.2, 0.2, 0.6, 0.8],
          score: 0.95,
          frameIndex: 2,
        ),
      ];
      List<FalsePositiveCandidate>? result;
      var completed = false;
      await _openReview(
        tester,
        candidates: candidates,
        burst: true,
        onResult: (value) {
          result = value;
          completed = true;
        },
      );

      expect(tester.takeException(), isNull);
      expect(find.text('连拍相似框复核'), findsOneWidget);
      expect(
        tester
            .widget<Checkbox>(
              find.byKey(const ValueKey('fp-candidate-checkbox-1')),
            )
            .value,
        isTrue,
      );
      expect(
        tester
            .widget<Checkbox>(
              find.byKey(const ValueKey('fp-candidate-checkbox-2')),
            )
            .value,
        isFalse,
      );
      expect(
        tester
            .widget<Checkbox>(
              find.byKey(const ValueKey('fp-candidate-checkbox-0')),
            )
            .value,
        isFalse,
      );

      Offset position(int i) =>
          tester.getTopLeft(find.byKey(ValueKey('fp-candidate-card-$i')));
      final high = position(2);
      expect(position(1).dy, high.dy);
      expect(position(1).dx, greaterThan(high.dx));
      expect(position(0).dx, greaterThan(position(1).dx));
      await tester.tap(find.byKey(const ValueKey('fp-sort-direction')));
      await tester.pumpAndSettle();
      expect(position(0), high);
      expect(
        tester
            .widget<Checkbox>(
              find.byKey(const ValueKey('fp-candidate-checkbox-1')),
            )
            .value,
        isTrue,
      );
      final thumbnailSlider = tester.widget<Slider>(
        find.byKey(const ValueKey('fp-thumbnail-size')),
      );
      thumbnailSlider.onChanged!(200);
      await tester.pumpAndSettle();
      expect(find.text('200px'), findsOneWidget);
      thumbnailSlider.onChanged!(140);
      await tester.pumpAndSettle();
      await _flushPreviewReads(tester);

      expect(find.text('frame_02.png'), findsOneWidget);
      expect(find.text('frame_01.mp4'), findsOneWidget);
      expect(find.text('相似度 95%'), findsOneWidget);
      expect(find.text('相似度 86%'), findsOneWidget);
      expect(find.text('匹配理由：同连拍外观高度相似'), findsOneWidget);
      expect(find.text('当前选中框'), findsOneWidget);
      await _waitForFinder(tester, find.text('原图缺失'));
      expect(find.text('原图缺失'), findsOneWidget);

      final cropImageFinder = find.descendant(
        of: find.byKey(const ValueKey('fp-candidate-crop-1')),
        matching: find.byType(Image),
      );
      await _waitForFinder(tester, cropImageFinder);
      expect(cropImageFinder, findsOneWidget);
      final cropImage = tester.widget<Image>(cropImageFinder);
      expect(cropImage.image, isA<ResizeImage>());
      final cropProvider = cropImage.image as ResizeImage;
      expect(cropProvider.imageProvider, isA<MemoryImage>());
      expect(cropProvider.width, 240);

      await tester.tap(find.byKey(const ValueKey('fp-candidate-original-1')));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('fp-original-location-dialog')),
        findsOneWidget,
      );
      expect(find.text('原图位置'), findsOneWidget);
      final overlay = find.descendant(
        of: find.byKey(const ValueKey('fp-original-location-dialog')),
        matching: find.byKey(const ValueKey('fp-original-box-overlay')),
      );
      await _waitForFinder(tester, overlay);
      expect(overlay, findsOneWidget);
      await tester.tap(find.byTooltip('关闭原图位置'));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('fp-original-location-dialog')),
        findsNothing,
      );

      await tester.tap(find.byKey(const ValueKey('fp-review-cancel')));
      await tester.pumpAndSettle();
      expect(completed, isTrue);
      expect(result, isNull);
      expect(find.byKey(const ValueKey('fp-review-dialog')), findsNothing);
    },
  );

  testWidgets(
    'review dialog supports threshold, selection controls, and cross-group confirmation',
    (tester) async {
      final candidates = <FalsePositiveCandidate>[
        FalsePositiveCandidate(
          path: _writeImage('burst/frame_b.png'),
          observationId: 'same-group',
          species: '獐',
          reason: '同连拍相似',
          bbox: const <double>[0.15, 0.2, 0.5, 0.75],
          score: 0.75,
        ),
        FalsePositiveCandidate(
          path: _writeImage('burst/frame_a.png'),
          observationId: 'seed',
          species: '獐',
          reason: '用户选中框',
          bbox: const <double>[0.1, 0.2, 0.5, 0.8],
          score: 0.9,
          seed: true,
        ),
        FalsePositiveCandidate(
          path: _missingPath('burst/frame_c.png'),
          observationId: 'cross-group',
          species: '獐',
          reason: '同机位另一独立事件',
          bbox: const <double>[0.2, 0.2, 0.6, 0.8],
          score: 0.62,
        ),
      ];
      List<FalsePositiveCandidate>? result;
      var completed = false;
      await _openReview(
        tester,
        candidates: candidates,
        burst: false,
        onResult: (value) {
          result = value;
          completed = true;
        },
      );

      expect(tester.takeException(), isNull);
      expect(find.text('机位相似框复核'), findsOneWidget);
      expect(
        tester
            .widget<Checkbox>(
              find.byKey(const ValueKey('fp-candidate-checkbox-1')),
            )
            .value,
        isTrue,
      );

      var slider = tester.widget<Slider>(
        find.byKey(const ValueKey('fp-threshold-slider')),
      );
      slider.onChanged!(0.8);
      await tester.pump();
      expect(find.byKey(const ValueKey('fp-candidate-card-1')), findsOneWidget);
      expect(find.byKey(const ValueKey('fp-candidate-card-0')), findsNothing);
      expect(find.byKey(const ValueKey('fp-candidate-card-2')), findsNothing);
      expect(
        tester
            .widget<Text>(find.byKey(const ValueKey('fp-threshold-value')))
            .data,
        '80%',
      );

      slider = tester.widget<Slider>(
        find.byKey(const ValueKey('fp-threshold-slider')),
      );
      slider.onChanged!(0);
      await tester.pump();
      expect(find.byKey(const ValueKey('fp-candidate-card-0')), findsOneWidget);
      expect(find.byKey(const ValueKey('fp-candidate-card-2')), findsOneWidget);

      await tester.tap(find.byKey(const ValueKey('fp-select-all')));
      await tester.pump();
      for (final index in <int>[0, 1, 2]) {
        expect(
          tester
              .widget<Checkbox>(
                find.byKey(ValueKey('fp-candidate-checkbox-$index')),
              )
              .value,
          isTrue,
        );
      }
      expect(find.text('批量标空（3 框）'), findsOneWidget);

      await tester.tap(find.byKey(const ValueKey('fp-invert-selection')));
      await tester.pump();
      expect(
        tester
            .widget<FilledButton>(find.byKey(const ValueKey('fp-batch-submit')))
            .onPressed,
        isNull,
      );

      await tester.tap(find.byKey(const ValueKey('fp-select-all')));
      await tester.pump();
      await tester.tap(find.byKey(const ValueKey('fp-clear-selection')));
      await tester.pump();
      expect(
        tester
            .widget<FilledButton>(find.byKey(const ValueKey('fp-batch-submit')))
            .onPressed,
        isNull,
      );

      await tester.tap(find.byKey(const ValueKey('fp-candidate-checkbox-1')));
      await tester.pump();
      await tester.tap(find.byKey(const ValueKey('fp-candidate-checkbox-2')));
      await tester.pump();
      expect(find.text('批量标空（2 框）'), findsOneWidget);

      await tester.tap(find.byKey(const ValueKey('fp-batch-submit')));
      await tester.pumpAndSettle();
      await _flushPreviewReads(tester);
      expect(find.byKey(const ValueKey('fp-confirm-dialog')), findsOneWidget);
      expect(find.text('将把 2 个框标记为空 / 误检。请确认名单：'), findsOneWidget);
      expect(find.textContaining('无法确认是否属于同一连拍组'), findsOneWidget);
      expect(find.text('我确认跨组标空'), findsNothing);
      expect(
        find.byKey(const ValueKey('fp-confirm-cross-group')),
        findsOneWidget,
      );
      expect(
        tester
            .widget<FilledButton>(
              find.byKey(const ValueKey('fp-confirm-batch')),
            )
            .onPressed,
        isNull,
      );

      await tester.tap(find.byKey(const ValueKey('fp-confirm-cross-group')));
      await tester.pumpAndSettle();
      expect(
        tester
            .widget<FilledButton>(
              find.byKey(const ValueKey('fp-confirm-batch')),
            )
            .onPressed,
        isNotNull,
      );
      await tester.tap(find.byKey(const ValueKey('fp-confirm-batch')));
      await tester.pumpAndSettle();

      expect(completed, isTrue);
      expect(
        result!.map((candidate) => candidate.observationId).toList(),
        <String>['seed', 'cross-group'],
      );
      expect(find.byKey(const ValueKey('fp-review-dialog')), findsNothing);
    },
  );

  testWidgets(
    'a large camera review requests only visible crops and keeps the current preview',
    (tester) async {
      final file = _writeImage('camera/seed.png');
      final bytes = File(file).readAsBytesSync();
      final loads = <String>[];
      await _openReview(
        tester,
        candidates: [
          for (var i = 0; i < 500; i++)
            FalsePositiveCandidate(
              path: file,
              observationId: 'dinov3:$i',
              score: 1 - i / 500,
              bbox: const [.1, .1, .7, .7],
              frameIndex: i,
              seed: i == 0,
            ),
        ],
        burst: false,
        size: const Size(1260, 780),
        loadThumbnail: (id) async {
          loads.add(id);
          return bytes;
        },
        onResult: (_) {},
      );
      expect(loads.length, inInclusiveRange(2, 60));
      expect(find.byKey(const ValueKey('fp-candidate-card-499')), findsNothing);
      final initial = loads.length;
      await tester.tap(find.byKey(const ValueKey('fp-candidate-crop-1')));
      await tester.pumpAndSettle();
      expect(find.textContaining('帧 1 ·'), findsOneWidget);
      expect(loads.length, initial);
      await tester.drag(
        find.byKey(const ValueKey('fp-grid-scroll')),
        const Offset(0, -720),
      );
      await tester.pumpAndSettle();
      expect(loads.length, greaterThan(initial));
      expect(loads.length, lessThan(500));
      expect(tester.takeException(), isNull);
      await tester.tap(find.byKey(const ValueKey('fp-review-cancel')));
      await tester.pumpAndSettle();
    },
  );

  testWidgets('camera scope checks selected bursts, not the number of files', (
    tester,
  ) async {
    final entries = [
      for (final n in ['0415', '0416', '0417', '0419'])
        FalsePositiveCandidate(
          path: _writeImage('03/IMAG$n.JPG'),
          observationId: n,
          bbox: const [.1, .2, .4, .6],
          score: n == '0419' ? .7 : .95,
          seed: n == '0415',
          reason: '跨事件同位置',
        ),
    ];
    List<FalsePositiveCandidate>? submitted;
    await _openReview(
      tester,
      candidates: entries,
      burst: false,
      burstKeys: {
        for (final c in entries) c.path: c.observationId == '0419' ? 'B' : 'A',
      },
      size: const Size(1260, 780),
      onResult: (v) => submitted = v,
    );
    Future<void> press(String key) async {
      await tester.tap(find.byKey(ValueKey(key)));
      await tester.pumpAndSettle();
    }

    expect(find.textContaining('跨事件同位置'), findsNothing);
    await press('fp-select-all');
    expect(find.textContaining('2 个连拍组'), findsOneWidget);
    await press('fp-batch-submit');
    expect(find.text('我确认跨组标空'), findsOneWidget);
    expect(
      tester
          .widget<FilledButton>(find.byKey(const ValueKey('fp-confirm-batch')))
          .onPressed,
      isNull,
    );
    await press('fp-confirm-cancel');
    await press('fp-candidate-checkbox-3');
    expect(find.textContaining('同一连拍组'), findsOneWidget);
    await press('fp-batch-submit');
    expect(find.byKey(const ValueKey('fp-confirm-cross-group')), findsNothing);
    await press('fp-confirm-batch');
    expect(submitted?.map((c) => c.observationId), ['0415', '0416', '0417']);
  });

  testWidgets(
    'select-all dialog includes or preserves unique boxes and keeps final confirmation',
    (tester) async {
      final imagePath = _writeImage('unique/frame.png');
      final candidates = <FalsePositiveCandidate>[
        FalsePositiveCandidate(
          path: imagePath,
          observationId: 'only-seed',
          species: '獐',
          reason: '当前唯一有效框',
          bbox: const <double>[0.1, 0.2, 0.5, 0.8],
          score: 0.82,
          seed: true,
          onlyBox: true,
          otherBoxes: const <FalsePositiveOtherBox>[
            FalsePositiveOtherBox(
              bbox: <double>[0.05, 0.05, 0.25, 0.25],
              species: '已自动排除',
              autoExcluded: true,
            ),
          ],
        ),
        FalsePositiveCandidate(
          path: imagePath,
          observationId: 'normal',
          species: '獐',
          reason: '同帧普通候选',
          bbox: const <double>[0.55, 0.3, 0.8, 0.75],
          score: 0.7,
        ),
      ];
      List<FalsePositiveCandidate>? result;
      var completed = false;
      await _openReview(
        tester,
        candidates: candidates,
        burst: true,
        size: const Size(360, 640),
        onResult: (value) {
          result = value;
          completed = true;
        },
      );

      expect(tester.takeException(), isNull);
      Checkbox checkbox(int index) => tester.widget<Checkbox>(
        find.byKey(ValueKey('fp-candidate-checkbox-$index')),
      );
      final uniqueCard = find.byKey(const ValueKey('fp-candidate-card-0'));
      expect(
        find.descendant(of: uniqueCard, matching: find.text('唯一有效框')),
        findsOneWidget,
      );
      expect(checkbox(0).value, isFalse);
      expect(checkbox(1).value, isFalse);

      Future<void> press(String key) async {
        await tester.tap(find.byKey(ValueKey(key)));
        await tester.pumpAndSettle();
      }

      await press('fp-select-all');
      expect(
        find.byKey(const ValueKey('fp-select-all-dialog')),
        findsOneWidget,
      );
      expect(
        find.byKey(const ValueKey('fp-select-all-include')),
        findsOneWidget,
      );
      expect(
        find.byKey(const ValueKey('fp-select-all-preserve')),
        findsOneWidget,
      );
      expect(
        find.byKey(const ValueKey('fp-select-all-cancel')),
        findsOneWidget,
      );
      await press('fp-select-all-cancel');
      expect(find.byKey(const ValueKey('fp-select-all-dialog')), findsNothing);
      expect(checkbox(0).value, isFalse);
      expect(checkbox(1).value, isFalse);

      await press('fp-select-all');
      await press('fp-select-all-preserve');
      expect(checkbox(0).value, isFalse);
      expect(checkbox(1).value, isTrue);

      await press('fp-invert-selection');
      expect(checkbox(0).value, isFalse);
      expect(checkbox(1).value, isFalse);

      await press('fp-candidate-checkbox-0');
      expect(checkbox(0).value, isTrue);
      expect(checkbox(1).value, isFalse);

      await press('fp-invert-selection');
      expect(checkbox(0).value, isTrue);
      expect(checkbox(1).value, isTrue);

      await press('fp-clear-selection');
      expect(checkbox(0).value, isFalse);
      expect(checkbox(1).value, isFalse);

      await press('fp-candidate-checkbox-0');
      expect(checkbox(0).value, isTrue);
      expect(checkbox(1).value, isFalse);

      await press('fp-select-all');
      await press('fp-select-all-preserve');
      expect(checkbox(0).value, isFalse);
      expect(checkbox(1).value, isTrue);

      await press('fp-select-all');
      await press('fp-select-all-include');
      expect(checkbox(0).value, isTrue);
      expect(checkbox(1).value, isTrue);

      await press('fp-clear-selection');
      expect(checkbox(0).value, isFalse);
      expect(checkbox(1).value, isFalse);

      await press('fp-candidate-checkbox-0');
      expect(checkbox(0).value, isTrue);
      expect(find.text('批量标空（1 框）'), findsOneWidget);

      await press('fp-batch-submit');
      expect(tester.takeException(), isNull);
      expect(find.byKey(const ValueKey('fp-confirm-dialog')), findsOneWidget);
      expect(
        find.byKey(const ValueKey('fp-confirm-unique-box-warning')),
        findsOneWidget,
      );
      expect(find.textContaining('1 个唯一有效框'), findsOneWidget);
      expect(
        find.byKey(const ValueKey('fp-confirm-cross-group')),
        findsNothing,
      );
      expect(
        tester
            .widget<FilledButton>(
              find.byKey(const ValueKey('fp-confirm-batch')),
            )
            .onPressed,
        isNotNull,
      );

      await press('fp-confirm-batch');
      expect(completed, isTrue);
      expect(
        result!.map((candidate) => candidate.observationId).toList(),
        <String>['only-seed'],
      );
      expect(find.byKey(const ValueKey('fp-review-dialog')), findsNothing);
    },
  );

  testWidgets(
    'select-all remains available when every visible candidate is a unique box',
    (tester) async {
      final bytes = base64Decode(_pngBase64);
      final candidates = <FalsePositiveCandidate>[
        for (var index = 0; index < 3; index++)
          FalsePositiveCandidate(
            path: 'unique/only-$index.png',
            previewBytes: bytes,
            observationId: 'only-$index',
            species: '獐',
            reason: '当前唯一有效框',
            bbox: <double>[0.1 + index * 0.2, 0.2, 0.3 + index * 0.2, 0.7],
            score: 0.9 - index * 0.1,
            seed: index == 0,
            onlyBox: true,
          ),
      ];
      List<FalsePositiveCandidate>? result;
      var completed = false;
      await _openReview(
        tester,
        candidates: candidates,
        burst: true,
        onResult: (value) {
          result = value;
          completed = true;
        },
      );

      expect(tester.takeException(), isNull);
      Checkbox checkbox(int index) => tester.widget<Checkbox>(
        find.byKey(ValueKey('fp-candidate-checkbox-$index')),
      );
      Future<void> press(String key) async {
        await tester.tap(find.byKey(ValueKey(key)));
        await tester.pumpAndSettle();
      }

      for (var index = 0; index < 3; index++) {
        expect(checkbox(index).value, isFalse);
      }

      await press('fp-select-all');
      expect(
        find.byKey(const ValueKey('fp-select-all-dialog')),
        findsOneWidget,
      );
      await press('fp-select-all-preserve');
      for (var index = 0; index < 3; index++) {
        expect(checkbox(index).value, isFalse);
      }

      await press('fp-select-all');
      await press('fp-select-all-cancel');
      for (var index = 0; index < 3; index++) {
        expect(checkbox(index).value, isFalse);
      }

      await press('fp-select-all');
      await press('fp-select-all-include');
      for (var index = 0; index < 3; index++) {
        expect(checkbox(index).value, isTrue);
      }

      await press('fp-batch-submit');
      expect(tester.takeException(), isNull);
      expect(
        find.byKey(const ValueKey('fp-confirm-unique-box-warning')),
        findsOneWidget,
      );
      expect(find.textContaining('3 个唯一有效框'), findsOneWidget);
      expect(
        tester
            .widget<FilledButton>(
              find.byKey(const ValueKey('fp-confirm-batch')),
            )
            .onPressed,
        isNotNull,
      );
      await press('fp-confirm-batch');

      expect(completed, isTrue);
      expect(
        result!.map((candidate) => candidate.observationId).toList(),
        <String>['only-0', 'only-1', 'only-2'],
      );
    },
  );

  testWidgets(
    'select-all only considers visible candidates when deciding to warn',
    (tester) async {
      final bytes = base64Decode(_pngBase64);
      final candidates = <FalsePositiveCandidate>[
        FalsePositiveCandidate(
          path: 'unique/visible-normal.png',
          previewBytes: bytes,
          observationId: 'visible-normal',
          bbox: const <double>[0.1, 0.1, 0.3, 0.3],
          score: 0.95,
        ),
        FalsePositiveCandidate(
          path: 'unique/visible-unique.png',
          previewBytes: bytes,
          observationId: 'visible-unique',
          bbox: const <double>[0.2, 0.2, 0.4, 0.4],
          score: 0.8,
          onlyBox: true,
        ),
        FalsePositiveCandidate(
          path: 'unique/hidden-normal.png',
          previewBytes: bytes,
          observationId: 'hidden-normal',
          bbox: const <double>[0.3, 0.3, 0.5, 0.5],
          score: 0.6,
        ),
        FalsePositiveCandidate(
          path: 'unique/hidden-unique.png',
          previewBytes: bytes,
          observationId: 'hidden-unique',
          bbox: const <double>[0.4, 0.4, 0.6, 0.6],
          score: 0.5,
          onlyBox: true,
        ),
      ];
      await _openReview(
        tester,
        candidates: candidates,
        burst: false,
        onResult: (_) {},
      );

      expect(tester.takeException(), isNull);
      Checkbox checkbox(int index) => tester.widget<Checkbox>(
        find.byKey(ValueKey('fp-candidate-checkbox-$index')),
      );
      Future<void> press(String key) async {
        await tester.tap(find.byKey(ValueKey(key)));
        await tester.pumpAndSettle();
      }

      Future<void> setThreshold(double value) async {
        tester
            .widget<Slider>(find.byKey(const ValueKey('fp-threshold-slider')))
            .onChanged!(value);
        await tester.pump();
      }

      await setThreshold(0.9);
      expect(find.byKey(const ValueKey('fp-candidate-card-0')), findsOneWidget);
      expect(find.byKey(const ValueKey('fp-candidate-card-1')), findsNothing);
      await press('fp-select-all');
      expect(find.byKey(const ValueKey('fp-select-all-dialog')), findsNothing);
      expect(checkbox(0).value, isTrue);

      await setThreshold(0);
      expect(checkbox(0).value, isTrue);
      expect(checkbox(1).value, isFalse);
      expect(checkbox(2).value, isFalse);
      expect(checkbox(3).value, isFalse);

      await press('fp-clear-selection');
      await setThreshold(0.8);
      await press('fp-candidate-checkbox-1');
      expect(checkbox(0).value, isFalse);
      expect(checkbox(1).value, isTrue);

      await press('fp-select-all');
      expect(
        find.byKey(const ValueKey('fp-select-all-dialog')),
        findsOneWidget,
      );
      await press('fp-select-all-cancel');
      expect(checkbox(0).value, isFalse);
      expect(checkbox(1).value, isTrue);

      await press('fp-select-all');
      await press('fp-select-all-preserve');
      expect(checkbox(0).value, isTrue);
      expect(checkbox(1).value, isFalse);

      await press('fp-select-all');
      await press('fp-select-all-include');
      expect(checkbox(0).value, isTrue);
      expect(checkbox(1).value, isTrue);

      await setThreshold(0);
      expect(checkbox(2).value, isFalse);
      expect(checkbox(3).value, isFalse);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'preview overlays draw valid other boxes, species, legend, and release image files',
    (tester) async {
      final imagePath = _writeImage('wide/frame_overlay.png');
      final candidates = <FalsePositiveCandidate>[
        FalsePositiveCandidate(
          path: imagePath,
          observationId: 'only-seed',
          species: '獐',
          reason: '当前唯一有效框',
          bbox: const <double>[0.1, 0.2, 0.45, 0.75],
          score: 0.82,
          seed: true,
          onlyBox: true,
          otherBoxes: const <FalsePositiveOtherBox>[
            FalsePositiveOtherBox(
              bbox: <double>[0.05, 0.05, 0.25, 0.25],
              species: '已排除框',
              autoExcluded: true,
            ),
          ],
        ),
        FalsePositiveCandidate(
          path: imagePath,
          observationId: 'multi-box',
          species: '獐',
          reason: '同帧还有其它有效框',
          bbox: const <double>[0.6, 0.55, 0.85, 0.85],
          score: 0.94,
          otherBoxes: const <FalsePositiveOtherBox>[
            FalsePositiveOtherBox(
              bbox: <double>[0.55, 0.15, 0.8, 0.4],
              species: '白鹭',
            ),
            FalsePositiveOtherBox(bbox: <double>[5, 2, 9, 8], species: '池鹭'),
            FalsePositiveOtherBox(
              bbox: <double>[0.05, 0.05, 0.25, 0.25],
              species: '已排除框',
              autoExcluded: true,
            ),
          ],
        ),
      ];
      await _openReview(
        tester,
        candidates: candidates,
        burst: false,
        size: const Size(1400, 900),
        onResult: (_) {},
      );

      expect(tester.takeException(), isNull);
      final preview = find.byKey(const ValueKey('fp-wide-preview'));
      final previewOverlay = find.descendant(
        of: preview,
        matching: find.byKey(const ValueKey('fp-original-box-overlay')),
      );
      await _waitForFinder(tester, previewOverlay);
      expect(previewOverlay, findsOneWidget);
      expect(
        find.descendant(of: preview, matching: find.text('当前候选')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: preview, matching: find.text('唯一有效框')),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: preview,
          matching: find.byKey(const ValueKey('fp-candidate-box-label')),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: preview,
          matching: find.byKey(const ValueKey('fp-other-box-label-0')),
        ),
        findsNothing,
      );
      expect(find.text('已排除框'), findsNothing);
      expect(
        find.descendant(
          of: find.byKey(const ValueKey('fp-candidate-card-1')),
          matching: find.text('同帧其它框 2'),
        ),
        findsOneWidget,
      );

      await tester.tap(find.byKey(const ValueKey('fp-candidate-crop-1')));
      await tester.pump();
      expect(
        find.descendant(of: preview, matching: find.text('其它有效框 2')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: preview, matching: find.text('唯一有效框')),
        findsNothing,
      );
      final firstOtherLabel = find.descendant(
        of: preview,
        matching: find.byKey(const ValueKey('fp-other-box-label-0')),
      );
      final secondOtherLabel = find.descendant(
        of: preview,
        matching: find.byKey(const ValueKey('fp-other-box-label-1')),
      );
      expect(
        find.descendant(of: firstOtherLabel, matching: find.text('白鹭')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: secondOtherLabel, matching: find.text('池鹭')),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: preview,
          matching: find.byKey(const ValueKey('fp-other-box-label-2')),
        ),
        findsNothing,
      );
      expect(find.text('已排除框'), findsNothing);

      await tester.tap(find.text('放大查看'));
      await tester.pumpAndSettle();
      final enlarged = find.byKey(
        const ValueKey('fp-original-location-dialog'),
      );
      await _waitForFinder(tester, enlarged);
      final enlargedOverlay = find.descendant(
        of: enlarged,
        matching: find.byKey(const ValueKey('fp-original-box-overlay')),
      );
      await _waitForFinder(tester, enlargedOverlay);
      expect(enlargedOverlay, findsOneWidget);
      expect(
        find.descendant(of: enlarged, matching: find.text('其它有效框 2')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: enlarged, matching: find.text('白鹭')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: enlarged, matching: find.text('池鹭')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: enlarged, matching: find.text('已排除框')),
        findsNothing,
      );
      expect(
        find.descendant(
          of: enlarged,
          matching: find.byKey(const ValueKey('fp-candidate-box-label')),
        ),
        findsOneWidget,
      );
      expect(tester.takeException(), isNull);

      await tester.tap(find.byTooltip('关闭原图位置'));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('fp-review-cancel')));
      await tester.pumpAndSettle();
      await _flushPreviewReads(tester);
      File(imagePath).deleteSync();
      expect(File(imagePath).existsSync(), isFalse);
    },
  );

  testWidgets(
    'review dialog and enlarged original stay overflow-free on narrow screens',
    (tester) async {
      final imagePath = _writeImage('narrow/frame.png');
      final candidates = <FalsePositiveCandidate>[
        FalsePositiveCandidate(
          path: imagePath,
          observationId: 'only-seed',
          species: '獐',
          reason: '当前唯一有效框',
          bbox: const <double>[0.1, 0.2, 0.45, 0.75],
          score: 0.9,
          seed: true,
          onlyBox: true,
          otherBoxes: const <FalsePositiveOtherBox>[
            FalsePositiveOtherBox(
              bbox: <double>[0.05, 0.05, 0.25, 0.25],
              species: '已排除框',
              autoExcluded: true,
            ),
          ],
        ),
        FalsePositiveCandidate(
          path: imagePath,
          observationId: 'multi-box',
          species: '獐',
          reason: '同帧还有其它有效框',
          bbox: const <double>[0.6, 0.55, 0.85, 0.85],
          score: 0.8,
          otherBoxes: const <FalsePositiveOtherBox>[
            FalsePositiveOtherBox(
              bbox: <double>[0.55, 0.15, 0.8, 0.4],
              species: '白鹭',
            ),
            FalsePositiveOtherBox(bbox: <double>[5, 2, 9, 8], species: '池鹭'),
          ],
        ),
      ];
      await _openReview(
        tester,
        candidates: candidates,
        burst: true,
        size: const Size(360, 640),
        onResult: (_) {},
      );

      expect(tester.takeException(), isNull);
      expect(find.byKey(const ValueKey('fp-wide-preview')), findsNothing);
      expect(
        find.descendant(
          of: find.byKey(const ValueKey('fp-candidate-card-0')),
          matching: find.text('唯一有效框'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: find.byKey(const ValueKey('fp-candidate-card-1')),
          matching: find.text('同帧其它框 2'),
        ),
        findsOneWidget,
      );

      final originalButton = find.byKey(
        const ValueKey('fp-candidate-original-0'),
      );
      await tester.ensureVisible(originalButton);
      await tester.tap(originalButton);
      await tester.pumpAndSettle();
      final enlarged = find.byKey(
        const ValueKey('fp-original-location-dialog'),
      );
      await _waitForFinder(tester, enlarged);
      await _waitForFinder(
        tester,
        find.descendant(
          of: enlarged,
          matching: find.byKey(const ValueKey('fp-original-box-overlay')),
        ),
      );
      expect(
        find.descendant(of: enlarged, matching: find.text('唯一有效框')),
        findsOneWidget,
      );
      expect(
        find.byKey(const ValueKey('fp-original-location-notice')),
        findsOneWidget,
      );
      expect(tester.takeException(), isNull);

      await tester.tap(find.byTooltip('关闭原图位置'));
      await tester.pumpAndSettle();
      final uniqueCheckbox = find.byKey(
        const ValueKey('fp-candidate-checkbox-0'),
      );
      await tester.ensureVisible(uniqueCheckbox);
      await tester.tap(uniqueCheckbox);
      await tester.pump();
      await tester.tap(find.byKey(const ValueKey('fp-batch-submit')));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('fp-confirm-unique-box-warning')),
        findsOneWidget,
      );
      expect(tester.takeException(), isNull);
      await tester.tap(find.byKey(const ValueKey('fp-confirm-cancel')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('fp-review-cancel')));
      await tester.pumpAndSettle();
    },
  );

  testWidgets(
    'review dialog adapts to a wide window with an original preview pane',
    (tester) async {
      final imagePath = _writeImage('wide/frame.png');
      final candidates = <FalsePositiveCandidate>[
        FalsePositiveCandidate(
          path: imagePath,
          observationId: 'seed',
          species: '獐',
          reason: '用户选中框',
          bbox: const <double>[0.1, 0.2, 0.5, 0.8],
          score: 0.96,
          seed: true,
        ),
        FalsePositiveCandidate(
          path: imagePath,
          observationId: 'similar',
          species: '獐',
          reason: '同机位高度相似',
          bbox: const <double>[0.2, 0.25, 0.55, 0.8],
          score: 0.9,
        ),
      ];
      await _openReview(
        tester,
        candidates: candidates,
        burst: false,
        size: const Size(1400, 900),
        onResult: (_) {},
      );

      expect(tester.takeException(), isNull);
      expect(find.byKey(const ValueKey('fp-wide-preview')), findsOneWidget);
      expect(find.text('原图位置'), findsOneWidget);
      expect(find.text('放大查看'), findsOneWidget);
      final dialogSize = tester.getSize(
        find.byKey(const ValueKey('fp-review-dialog')),
      );
      expect(dialogSize.width, lessThanOrEqualTo(1400));
      expect(dialogSize.height, lessThanOrEqualTo(900));

      await tester.tap(find.byKey(const ValueKey('fp-review-cancel')));
      await tester.pumpAndSettle();
    },
  );

  testWidgets(
    'settings dialog explains protections, edits values, and returns forget ids',
    (tester) async {
      final settings = <String, dynamic>{
        'enabled': false,
        'min_events': 2,
        'position': 'unexpected',
        'appearance': 'standard',
        'apply_history': false,
        'custom_key': 'keep-me',
      };
      final rules = <Map<String, dynamic>>[
        <String, dynamic>{
          'rule_id': 'rule-a',
          'events': 4,
          'reason': '树枝晃动',
          'high_count': 3,
          'suspect_count': 1,
          'extra': 'ignored',
        },
        <String, dynamic>{
          'rule_id': 'rule-b',
          'events': 6,
          'reason': '光斑误检',
          'high_count': 5,
          'suspect_count': 2,
        },
      ];
      Map<String, dynamic>? result;
      var completed = false;
      await _openSettings(
        tester,
        settings: settings,
        rules: rules,
        cameraPath: r'C:\Cameras\北坡',
        onResult: (value) {
          result = value;
          completed = true;
        },
      );

      expect(tester.takeException(), isNull);
      expect(find.text('误检记忆设置'), findsOneWidget);
      expect(find.textContaining('当前机位：C:\\Cameras\\北坡'), findsOneWidget);
      expect(find.textContaining('同目录：'), findsOneWidget);
      expect(find.textContaining('保护人工标注：'), findsOneWidget);
      expect(find.text('树枝晃动'), findsOneWidget);
      expect(find.text('光斑误检'), findsOneWidget);
      expect(find.text('事件 4 次 · 高可信 3 · 疑似 1'), findsOneWidget);

      SwitchListTile switchTile(String key) =>
          tester.widget<SwitchListTile>(find.byKey(ValueKey(key)));
      expect(switchTile('fp-setting-enabled').value, isFalse);
      expect(switchTile('fp-setting-apply-history').value, isFalse);
      expect(switchTile('fp-setting-apply-future').value, isTrue);
      expect(switchTile('fp-setting-export-exclude').value, isTrue);
      expect(switchTile('fp-setting-show-boxes').value, isTrue);
      expect(
        tester
            .widget<Text>(find.byKey(const ValueKey('fp-min-events-value')))
            .data,
        '3',
      );
      expect(
        tester
            .widget<IconButton>(
              find.byKey(const ValueKey('fp-min-events-decrement')),
            )
            .onPressed,
        isNull,
      );

      final increment = find.byKey(const ValueKey('fp-min-events-increment'));
      await tester.ensureVisible(increment);
      await tester.tap(increment);
      await tester.pump();
      expect(
        tester
            .widget<Text>(find.byKey(const ValueKey('fp-min-events-value')))
            .data,
        '4',
      );

      final enabledTile = find.byKey(const ValueKey('fp-setting-enabled'));
      await tester.ensureVisible(enabledTile);
      await tester.tap(enabledTile);
      await tester.pump();
      expect(switchTile('fp-setting-enabled').value, isTrue);

      final positionMode = find.byKey(const ValueKey('fp-position-mode'));
      await tester.ensureVisible(positionMode);
      final standardSegment = find.descendant(
        of: positionMode,
        matching: find.text('标准'),
      );
      await tester.tap(standardSegment);
      await tester.pump();
      final positionSelector = tester.widget<SegmentedButton<String>>(
        find.descendant(
          of: positionMode,
          matching: find.byType(SegmentedButton<String>),
        ),
      );
      expect(positionSelector.selected, <String>{'standard'});

      final applyFutureTile = find.byKey(
        const ValueKey('fp-setting-apply-future'),
      );
      await tester.ensureVisible(applyFutureTile);
      await tester.tap(applyFutureTile);
      await tester.pump();
      expect(switchTile('fp-setting-apply-future').value, isFalse);

      final forgetFirst = find.byKey(const ValueKey('fp-forget-rule-0'));
      await tester.ensureVisible(forgetFirst);
      await tester.tap(forgetFirst);
      await tester.pump();
      expect(find.text('取消忘记'), findsOneWidget);
      expect(find.textContaining('保存后将忘记 1 条规则'), findsOneWidget);
      await tester.tap(forgetFirst);
      await tester.pump();
      expect(find.text('取消忘记'), findsNothing);
      expect(find.text('忘记'), findsNWidgets(2));
      await tester.tap(forgetFirst);
      await tester.pump();
      expect(find.text('取消忘记'), findsOneWidget);

      await tester.tap(find.byKey(const ValueKey('fp-settings-save')));
      await tester.pumpAndSettle();

      expect(completed, isTrue);
      expect(result, isNotNull);
      expect(result!['enabled'], isTrue);
      expect(result!['min_events'], 4);
      expect(result!['position'], 'standard');
      expect(result!['appearance'], 'standard');
      expect(result!['apply_history'], isFalse);
      expect(result!['apply_future'], isFalse);
      expect(result!['export_exclude'], isTrue);
      expect(result!['show_boxes'], isTrue);
      expect(result!['forget_rule_ids'], <String>['rule-a']);
      expect(result!['custom_key'], 'keep-me');
      expect(settings['min_events'], 2);
      expect(settings['position'], 'unexpected');
      expect(settings.containsKey('forget_rule_ids'), isFalse);
    },
  );

  testWidgets(
    'settings dialog defaults all protections on and cancel returns null on wide windows',
    (tester) async {
      final settings = <String, dynamic>{};
      Map<String, dynamic>? result;
      var completed = false;
      await _openSettings(
        tester,
        settings: settings,
        rules: const <Map<String, dynamic>>[],
        cameraPath: r'C:\Cameras\东坡',
        size: const Size(1200, 850),
        onResult: (value) {
          result = value;
          completed = true;
        },
      );

      expect(tester.takeException(), isNull);
      expect(
        find.byKey(const ValueKey('fp-settings-config-pane')),
        findsOneWidget,
      );
      expect(
        find.byKey(const ValueKey('fp-settings-rules-pane')),
        findsOneWidget,
      );
      expect(find.text('当前机位还没有固定的误检规则'), findsOneWidget);
      expect(
        tester
            .widget<SwitchListTile>(
              find.byKey(const ValueKey('fp-setting-enabled')),
            )
            .value,
        isTrue,
      );
      expect(
        tester
            .widget<SwitchListTile>(
              find.byKey(const ValueKey('fp-setting-apply-history')),
            )
            .value,
        isTrue,
      );
      expect(
        tester
            .widget<SwitchListTile>(
              find.byKey(const ValueKey('fp-setting-apply-future')),
            )
            .value,
        isTrue,
      );
      expect(
        tester
            .widget<SwitchListTile>(
              find.byKey(const ValueKey('fp-setting-export-exclude')),
            )
            .value,
        isTrue,
      );
      expect(
        tester
            .widget<SwitchListTile>(
              find.byKey(const ValueKey('fp-setting-show-boxes')),
            )
            .value,
        isTrue,
      );
      expect(
        tester
            .widget<Text>(find.byKey(const ValueKey('fp-min-events-value')))
            .data,
        '3',
      );
      final positionSelector = tester.widget<SegmentedButton<String>>(
        find.descendant(
          of: find.byKey(const ValueKey('fp-position-mode')),
          matching: find.byType(SegmentedButton<String>),
        ),
      );
      final appearanceSelector = tester.widget<SegmentedButton<String>>(
        find.descendant(
          of: find.byKey(const ValueKey('fp-appearance-mode')),
          matching: find.byType(SegmentedButton<String>),
        ),
      );
      expect(positionSelector.selected, <String>{'high'});
      expect(appearanceSelector.selected, <String>{'high'});

      await tester.tap(find.byKey(const ValueKey('fp-settings-cancel')));
      await tester.pumpAndSettle();
      expect(completed, isTrue);
      expect(result, isNull);
      expect(settings, isEmpty);
      expect(find.byKey(const ValueKey('fp-settings-dialog')), findsNothing);
    },
  );

  testWidgets(
    'shared preview image cache reuses identical bytes across cards and bounds thumbnail decode width',
    (tester) async {
      clearFalsePositiveImageCache();
      final sharedPath = _writeImage('shared.png');
      final candidates = [
        FalsePositiveCandidate(
          path: sharedPath,
          observationId: 'dinov3:shared-1',
          bbox: const [0, 0, 8, 8],
          otherBoxes: const [],
          onlyBox: true,
          species: '赤狐',
          score: 0.9,
          reason: '相似背景',
          seed: true,
        ),
        FalsePositiveCandidate(
          path: sharedPath,
          observationId: 'dinov3:shared-2',
          bbox: const [1, 1, 9, 9],
          otherBoxes: const [],
          onlyBox: true,
          species: '赤狐',
          score: 0.85,
          reason: '相似背景',
          seed: false,
        ),
      ];
      final thumbBytes = base64Decode(_pngBase64);
      await _openReview(
        tester,
        candidates: candidates,
        burst: false,
        loadThumbnail: (_) async => thumbBytes,
        onResult: (_) {},
      );

      final resizeImages = tester
          .widgetList<Image>(find.byType(Image))
          .where((img) => img.image is ResizeImage)
          .toList();
      expect(resizeImages, isNotEmpty);
      for (final img in resizeImages) {
        final resized = img.image as ResizeImage;
        expect(resized.width, isNotNull);
        expect(resized.imageProvider, isA<MemoryImage>());
      }
      final detailImages = resizeImages
          .where(
            (img) => identical(
              ((img.image as ResizeImage).imageProvider as MemoryImage).bytes,
              thumbBytes,
            ),
          )
          .toList();
      expect(detailImages.length, greaterThanOrEqualTo(2));
      clearFalsePositiveImageCache();
    },
  );
}
