import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:neri_flutter/src/models/job.dart';
import 'package:neri_flutter/src/screens/species_validation_screen.dart';
import 'package:neri_flutter/src/widgets/preview_progress.dart';
import 'package:neri_flutter/src/widgets/quick_mark_panel.dart';

import 'startup_loading_test.dart' as startup;

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUp(() {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(
          const MethodChannel('window_manager'),
          (call) async => call.method == 'isMaximized' ? false : null,
        );
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(
          const MethodChannel('neri/windows_shell'),
          (_) async => null,
        );
  });

  late Directory rootDirectory;
  setUp(() async {
    rootDirectory = await Directory.systemTemp.createTemp(
      'neri_local_refresh_',
    );
  });
  tearDown(() async {
    if (await rootDirectory.exists()) {
      await rootDirectory.delete(recursive: true);
    }
  });

  String path(String relative) =>
      '${rootDirectory.path}${Platform.pathSeparator}'
      '${relative.split('/').join(Platform.pathSeparator)}';

  Map<String, dynamic> itemJson(
    String relative, {
    bool marked = false,
    String species = '豹猫',
    List<double> bbox = const [0.1, 0.2, 0.6, 0.7],
  }) => {
    'filename': relative.split('/').last,
    'path': path(relative),
    'file_type': 'png',
    'modified_at': '2026-10-10T12:00:00',
    'species': [species],
    'confidence': 0.9,
    'detection_data': {
      '物种名称': species,
      '物种数量': '1',
      '最低置信度': '人工校验',
      'sequence_completed': true,
    },
    'detection_boxes': [
      {
        'species': species,
        'confidence': 0.9,
        'bbox': bbox,
        'observation_id': 'obs-${relative.replaceAll('/', '-')}',
        if (marked)
          'false_positive': const {
            'number': 1,
            'level': 'high',
            'exclude': true,
            'rule_id': 'rule-1',
          },
      },
    ],
  };

  Future<startup.StartupBackend> mountValidation(
    WidgetTester tester,
    List<Map<String, dynamic>> initialItems,
  ) async {
    final backend = startup.StartupBackend();
    await startup.mount(
      tester,
      backend,
      preferences: {'last_input_path': rootDirectory.path},
    );
    backend.preview.complete(_jsonResponse(initialItems));
    await startup.settleStartup(tester);
    await tester.tap(find.text('校验').first);
    await tester.pump();
    await startup.settleStartup(tester);
    return backend;
  }

  SpeciesValidationScreen validationScreen(WidgetTester tester) => tester
      .widget<SpeciesValidationScreen>(find.byType(SpeciesValidationScreen));

  http.Response snapshot(List<Map<String, dynamic>> items) => http.Response(
    jsonEncode(items),
    200,
    headers: const {
      'content-type': 'application/json; charset=utf-8',
      'x-neri-deferred-memory': '1',
    },
  );

  testWidgets(
    'legacy tracks load before idle quality work and keep the active validation items',
    (tester) async {
      final backend = startup.StartupBackend()..hasJobs = false;
      final pending = Completer<http.Response>();
      final batches = <Map<String, dynamic>>[];
      backend.qualityHandler = (body) {
        batches.add(body);
        return pending.future;
      };
      final items = [
        for (var i = 0; i < 2; i++)
          {
            ...itemJson('camera/fox$i.png'),
            'detection_boxes': [
              {
                'species': '豹猫',
                'bbox': [.1, .2, .6, .7],
                'observation_id': 'dinov3:old$i',
                'track_id': 'event:cam:track_1',
              },
            ],
          },
      ];
      await startup.mount(
        tester,
        backend,
        preferences: {'last_input_path': rootDirectory.path},
      );
      backend.preview.complete(_jsonResponse(items));
      await startup.settleStartup(tester);
      await tester.tap(find.text('校验').first);
      await tester.pump();
      await startup.settleStartup(tester);
      final original = validationScreen(tester).items;
      expect(original, hasLength(2));
      expect(batches, isEmpty);
      await tester.pump(const Duration(seconds: 1));
      await startup.settleStartup(tester);
      expect(batches.single['tracks'], [
        ['dinov3:old0', 'dinov3:old1'],
      ]);
      expect(validationScreen(tester).interactionBlocked, isFalse);
      expect(backend.submittedOptions, isEmpty);
      pending.complete(
        _jsonResponse({
          'metrics': {
            'dinov3:old1': {
              'bbox': [.1, .2, .6, .7],
              'review_sharpness': 17,
              'review_track_cosine': .91,
            },
          },
        }),
      );
      await startup.settleStartup(tester);
      await tester.pump(const Duration(milliseconds: 150));
      final screen = validationScreen(tester);
      expect(
        screen.reviewQuality!.lookup('dinov3:old1', [
          .1,
          .2,
          .6,
          .7,
        ], null)?['review_sharpness'],
        17,
      );
      expect(screen.items, same(original));
      expect(backend.previewChangesBodies, isEmpty);
      await startup.cleanup(tester, backend);
    },
  );

  testWidgets(
    'saved results are interactive while the memory task runs, and new edits win',
    (tester) async {
      const name = 'camera-a/fox.png';
      const other = 'camera-a/other.png';
      final jobs = <Completer<http.Response>>[];
      final backend = startup.StartupBackend()..hasJobs = false;
      backend.memoryHandler = (_) {
        final job = Completer<http.Response>();
        jobs.add(job);
        return job.future;
      };
      await startup.mount(
        tester,
        backend,
        preferences: {'last_input_path': rootDirectory.path},
      );
      await tester.tap(find.text('校验').first);
      await tester.pump();
      backend.preview.complete(snapshot([itemJson(name), itemJson(other)]));
      await startup.settleStartup(tester);
      await tester.pump(const Duration(milliseconds: 250));
      await startup.settleStartup(tester);
      expect(jobs, hasLength(1));
      final version = validationScreen(tester).refreshVersion;
      expect(validationScreen(tester).items, hasLength(2));
      expect(validationScreen(tester).loading, isFalse);
      expect(validationScreen(tester).interactionBlocked, isFalse);
      final progress = find.descendant(
        of: find.byType(AppBar),
        matching: find.byType(PreviewProgressStrip),
      );
      final filter = find.byKey(const ValueKey('validation-group-filter'));
      final refresh = find.byWidgetPredicate(
        (widget) => widget is IconButton && widget.tooltip == '重启 Python 后端并刷新',
      );
      void expectProgressBesideRefresh() {
        final status = tester.getRect(progress);
        final button = tester.getRect(refresh);
        final spacing = tester
            .widget<AppBar>(find.byType(AppBar))
            .titleSpacing!;
        expect(button.left - status.right, closeTo(spacing, 1));
        expect(status.center.dy, closeTo(button.center.dy, 1));
      }

      List<Rect> layout() => [
        tester.getRect(find.byType(SpeciesValidationScreen)),
        tester.getRect(find.byKey(const ValueKey('validation-species-list'))),
        tester.getRect(find.byType(QuickMarkPanel)),
        tester.getRect(filter),
        tester.getRect(refresh),
      ];
      expect(find.textContaining('后台比对误检记忆'), findsNothing);
      final initialLayout = layout();
      await tester.pump(const Duration(milliseconds: 650));
      await tester.pump();
      expect(
        find.descendant(
          of: progress,
          matching: find.textContaining('后台比对误检记忆'),
        ),
        findsOneWidget,
      );
      expect(find.textContaining('约 22%'), findsOneWidget);
      expect(layout(), initialLayout);
      expectProgressBesideRefresh();
      expect(
        tester.getTopLeft(progress).dx,
        greaterThanOrEqualTo(tester.getTopRight(filter).dx),
      );
      tester.view.physicalSize = const Size(600, 750);
      await tester.pump();
      expect(tester.takeException(), isNull);
      final tooltip = tester.widget<Tooltip>(
        find.descendant(of: progress, matching: find.byType(Tooltip)),
      );
      expect(tooltip.message, contains('后台比对误检记忆'));
      expect(tooltip.message, contains('约 22%'));
      expect(tooltip.message, contains('可继续校验'));
      expect(filter.hitTestable(), findsOneWidget);
      expectProgressBesideRefresh();
      tester.view.physicalSize = const Size(1400, 1100);
      await tester.pump();
      await tester.tap(find.text('预览').first);
      await startup.settleStartup(tester);
      expect(
        find.descendant(of: progress, matching: find.textContaining('约 22%')),
        findsOneWidget,
      );
      expectProgressBesideRefresh();
      await tester.tap(find.text('校验').first);
      await startup.settleStartup(tester);
      expect(backend.previewRequests, 1);
      expect(jobs, hasLength(1));
      validationScreen(tester).onItemUpdated!(
        DetectionItem.fromJson(itemJson(name, species: '人工物种')),
      );
      await tester.pump();
      await startup.settleStartup(tester);
      expect(
        backend.cancelledScans,
        contains(backend.memoryRequests.first['scan_id']),
      );
      jobs.first.complete(
        _jsonResponse([
          itemJson(name, marked: true),
          itemJson(other, marked: true),
        ]),
      );
      await startup.settleStartup(tester);
      expect(
        validationScreen(
          tester,
        ).items.every((v) => !v.detectionBoxes.first.isSuspect),
        isTrue,
      );
      await tester.pump(const Duration(milliseconds: 850));
      await startup.settleStartup(tester);
      expect(jobs, hasLength(2));
      jobs.last.complete(_jsonResponse([itemJson(other, marked: true)]));
      await startup.settleStartup(tester);
      final screen = validationScreen(tester);
      expect(screen.items.firstWhere((v) => v.path == path(name)).species, [
        '人工物种',
      ]);
      expect(
        screen.items
            .firstWhere((v) => v.path == path(other))
            .detectionBoxes
            .first
            .isSuspect,
        isTrue,
      );
      expect(screen.refreshVersion, version);
      expect(find.textContaining('后台比对误检记忆'), findsNothing);
      expect(layout(), initialLayout);
      await startup.cleanup(tester, backend);
    },
  );

  testWidgets('a finished comparison waits for pending quick marks', (
    tester,
  ) async {
    const name = 'camera/fox.png';
    final request = Completer<http.Response>();
    final backend = startup.StartupBackend()
      ..hasJobs = false
      ..memoryHandler = (_) => request.future;
    backend.savedSettings['quick_mark_list'] = ['赤狐'];
    await startup.mount(
      tester,
      backend,
      preferences: {'last_input_path': rootDirectory.path},
    );
    await tester.tap(find.text('校验').first);
    await tester.pump();
    backend.preview.complete(snapshot([itemJson(name)]));
    await startup.settleStartup(tester);
    await tester.pump(const Duration(milliseconds: 300));
    await startup.settleStartup(tester);
    expect(backend.memoryRequests, hasLength(1));
    // In automatic count mode a species tap submits immediately. Exercise
    // the manual selection that must survive an incoming comparison.
    final autoCount = find.byKey(const ValueKey('quick-mark-auto-count'));
    if (autoCount.evaluate().isNotEmpty) {
      await tester.tap(autoCount);
      await tester.pump();
    }
    final mark = find.byKey(const ValueKey('species-赤狐'));
    await tester.tap(mark);
    await tester.pump();
    request.complete(_jsonResponse([itemJson(name, marked: true)]));
    await startup.settleStartup(tester);
    await tester.pump(const Duration(milliseconds: 300));
    expect(
      validationScreen(tester).items.single.detectionBoxes.single.isSuspect,
      isFalse,
    );
    expect(find.textContaining('物种: 赤狐'), findsOneWidget);
    await tester.tap(mark);
    await tester.pump(const Duration(milliseconds: 200));
    await startup.settleStartup(tester);
    expect(
      validationScreen(tester).items.single.detectionBoxes.single.isSuspect,
      isTrue,
    );
    await startup.cleanup(tester, backend);
  });

  testWidgets(
    'duplicate child reads join, switching cancels and ignores late answers',
    (tester) async {
      final a = path('camera-a'), b = path('camera-b');
      final backend = startup.StartupBackend()
        ..hasJobs = false
        ..directories = [a, b];
      final first = backend.scopedPreviews[a] = Completer<http.Response>();
      final last = backend.scopedPreviews[b] = Completer<http.Response>();
      await startup.mount(
        tester,
        backend,
        preferences: {'last_input_path': rootDirectory.path},
      );
      await tester.tap(find.text('校验').first);
      await startup.settleStartup(tester);
      Future<void> choose(String label) async {
        await tester.tap(
          find.byKey(const ValueKey('directory-scope-selector')),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 350));
        await tester.tap(find.text(label).last);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 350));
        await tester.pump(const Duration(milliseconds: 350));
        await startup.settleStartup(tester);
      }

      await choose('camera-a');
      expect(validationScreen(tester).inputPath, a);
      final token = backend.previewScans.last;
      final refresh = validationScreen(tester).onRefresh();
      await startup.settleStartup(tester);
      expect(backend.previewPaths.where((p) => p == a), hasLength(1));
      await choose('camera-b');
      expect(backend.cancelledScans, contains(token));
      expect(
        backend.cancelledScans,
        isNot(contains(backend.previewScans.first)),
      );
      last.complete(_jsonResponse([itemJson('camera-b/fox.png')]));
      await startup.settleStartup(tester);
      first.complete(_jsonResponse([itemJson('camera-a/fox.png')]));
      await startup.settleStartup(tester);
      await refresh;
      expect(validationScreen(tester).inputPath, b);
      expect(
        validationScreen(tester).items.single.path,
        path('camera-b/fox.png'),
      );
      expect(validationScreen(tester).loading, isFalse);
      await startup.cleanup(tester, backend);
    },
  );

  testWidgets(
    'geometry-only edits on disk survive polling after reopening validation',
    (tester) async {
      const name = 'camera-a/IMAG2345.png';
      File(path(name))
        ..createSync(recursive: true)
        ..writeAsBytesSync(
          base64Decode(
            'iVBORw0KGgoAAAANSUhEUgAAAAoAAAAKCAIAAAACUFjqAAAAFUlEQVR4nGP8//8/A27AhEduBEsDAKXjAxF9kqZqAAAAAElFTkSuQmCC',
          ),
        );
      Map<String, dynamic> row(double left) => {
        ...itemJson(
          name,
          species: 'Unknown',
          bbox: [left, 1052.34375, 4000, 1285.15625],
        ),
        'detection_data': {'物种名称': 'Unknown', '最低置信度': '0.492'},
        'review_status': 'pending',
      };
      const saved = 3892.6300578034693;
      final backend = await mountValidation(tester, [row(saved)]);
      final before = backend.details.length;
      backend.jobResults = [row(3725)];
      backend.processed++;
      await tester.pump(const Duration(seconds: 3));
      await _waitFor(
        tester,
        () => backend.details.length > before,
        'no job poll',
      );
      await startup.settleStartup(tester);
      final current = validationScreen(tester).items.single;
      expect(current.detectionBoxes.single.bbox.first, saved);
      expect(current.detectionBoxes.single.hasHumanLabel, isFalse);
      expect(current.reviewStatus, 'pending');
      await startup.cleanup(tester, backend);
    },
  );

  testWidgets(
    'batch clears survive late job results and cached reloads remain provisional',
    (tester) async {
      final names = ['camera-a/IMAG0429.png', 'camera-a/IMAG0430.png'];
      for (final name in names) {
        File(path(name))
          ..createSync(recursive: true)
          ..writeAsBytesSync(
            base64Decode(
              'iVBORw0KGgoAAAANSUhEUgAAAAoAAAAKCAIAAAACUFjqAAAAFUlEQVR4nGP8//8/A27AhEduBEsDAKXjAxF9kqZqAAAAAElFTkSuQmCC',
            ),
          );
      }
      Map<String, dynamic> row(String name, {required bool cleared}) => {
        ...itemJson(name, species: '赤狐'),
        'detection_data': {
          '物种名称': cleared ? '赤狐' : '赤狐,Unknown',
          '物种数量': cleared ? '1' : '1,1',
          'sequence_completed': true,
        },
        'detection_boxes': [
          {
            'species': '赤狐',
            'bbox': [.5, .3, .8, .6],
            'observation_id': 'fox-$name',
          },
          {
            'species': cleared ? '空' : 'Unknown',
            'bbox': [.2, .3, .4, .5],
            'observation_id': 'spot-$name',
            if (cleared) 'feedback_status': 'confirmed',
          },
        ],
      };
      final stale = [for (final name in names) row(name, cleared: false)];
      final backend = await mountValidation(tester, stale);
      final before = backend.details.length;
      validationScreen(tester).onItemsUpdated!([
        for (final name in names)
          DetectionItem.fromJson(row(name, cleared: true)),
      ]);
      await tester.pump();
      backend.jobResults = stale;
      backend.processed++;
      await tester.pump(const Duration(seconds: 3));
      await _waitFor(
        tester,
        () => backend.details.length > before,
        'job polling did not run',
      );
      await startup.settleStartup(tester);
      final current = validationScreen(tester).items;
      expect(current.length, 2);
      for (final file in current) {
        expect(file.detectionBoxes.last.species, '空');
        expect(file.detectionBoxes.last.feedbackStatus, 'confirmed');
      }
      await startup.flushPreviewCache(tester, backend.previewCache);
      final cached = await tester.runAsync(
        () => backend.previewCache.read(rootDirectory.path),
      );
      expect(cached, isNotNull);
      expect(cached!.isProvisional, isTrue);
      expect(cached.items, hasLength(2));
      for (final file in cached.items) {
        expect(file.isCachedPreview, isTrue);
        expect(file.species, ['赤狐']);
        expect(file.detectionBoxes, isEmpty);
        expect(file.detectionData, isEmpty);
      }
      await startup.cleanup(tester, backend);
    },
  );

  testWidgets(
    'local preview changes use only the changed camera and keep item order',
    (tester) async {
      final initialItems = [
        itemJson('camera-a/same.png', marked: true),
        itemJson('camera-a/photo.png'),
        itemJson('camera-b/same.png', marked: true),
        itemJson('nested/camera-a/same.png', marked: true),
      ];
      final backend = await mountValidation(tester, initialItems);
      final initialPaths = validationScreen(
        tester,
      ).items.map((item) => item.path).toList();
      final previewRequestsBefore = backend.previewRequests;
      final groupingVersion = validationScreen(tester).refreshVersion;
      final changedPath = path('camera-a/photo.png');
      final saved = DetectionItem.fromJson(
        itemJson(
          'camera-a/photo.png',
          species: '赤狐',
          bbox: const [0.25, 0.25, 0.75, 0.75],
        ),
      );

      validationScreen(tester).onItemUpdated!(saved);
      await tester.pump();
      final afterImmediate = validationScreen(tester).items;
      expect(
        validationScreen(tester).refreshVersion,
        groupingVersion,
        reason: 'Saving a box must not rebuild the whole directory',
      );
      expect(
        afterImmediate.map((item) => item.path).toList(),
        initialPaths,
        reason: 'Immediate box saves must not reorder the validation list.',
      );
      expect(
        afterImmediate
            .firstWhere((item) => item.path == changedPath)
            .detectionBoxes
            .single
            .bbox,
        [0.25, 0.25, 0.75, 0.75],
      );

      final responseCompleter = Completer<http.Response>();
      backend.previewChangesHandler = (_) => responseCompleter.future;
      final refresh = validationScreen(tester).onRefreshChangedPaths!([
        changedPath,
      ]);
      var refreshDone = false;
      refresh.then((_) => refreshDone = true);
      await _waitFor(
        tester,
        () => backend.previewChangesBodies.length == 1,
        'preview changes request was not sent',
      );
      final body = backend.previewChangesBodies.single;
      expect(body['input_path'], rootDirectory.path);
      expect(body['paths'], [changedPath]);
      expect(body['marked_paths'], [path('camera-a/same.png')]);

      responseCompleter.complete(
        _changesResponse([
          itemJson(
            'camera-a/photo.png',
            marked: true,
            species: '赤狐',
            bbox: const [0.25, 0.25, 0.75, 0.75],
          ),
          itemJson('camera-a/same.png'),
          itemJson('camera-b/same.png', species: '越界机位'),
        ]),
      );
      await _waitFor(tester, () => refreshDone, 'refresh did not complete');
      await tester.pump();

      final updated = validationScreen(tester).items;
      expect(
        validationScreen(tester).refreshVersion,
        groupingVersion,
        reason: 'Updating camera markers must preserve incremental grouping',
      );
      expect(updated.map((item) => item.path).toList(), initialPaths);
      final changed = updated.firstWhere((item) => item.path == changedPath);
      expect(changed.detectionBoxes.single.falsePositive['number'], 1);
      expect(
        updated
            .firstWhere((item) => item.path == path('camera-b/same.png'))
            .species,
        ['豹猫'],
        reason: 'A response item from another camera must not be applied.',
      );
      expect(
        updated
            .firstWhere((item) => item.path == path('camera-a/same.png'))
            .detectionBoxes
            .single
            .falsePositive,
        isEmpty,
      );
      expect(
        backend.previewRequests,
        previewRequestsBefore,
        reason: 'Local refresh must not request a full directory scan.',
      );
      await startup.cleanup(tester, backend);
    },
  );

  testWidgets(
    'consecutive local edits coalesce and stale responses cannot overwrite newer saves',
    (tester) async {
      final firstPath = path('camera-a/first.png');
      final otherPath = path('camera-a/other.png');
      final backend = await mountValidation(tester, [
        itemJson('camera-a/first.png'),
        itemJson('camera-a/other.png'),
      ]);
      final responses = <Completer<http.Response>>[];
      backend.previewChangesHandler = (_) {
        final completer = Completer<http.Response>();
        responses.add(completer);
        return completer.future;
      };

      var firstRefreshDone = false;
      final firstRefresh = validationScreen(tester).onRefreshChangedPaths!([
        firstPath,
      ]);
      firstRefresh.then((_) => firstRefreshDone = true);
      await _waitFor(
        tester,
        () => responses.length == 1,
        'first local refresh was not sent',
      );

      final newer = DetectionItem.fromJson(
        itemJson(
          'camera-a/first.png',
          species: '最新种',
          bbox: const [0.3, 0.3, 0.8, 0.8],
        ),
      );
      validationScreen(tester).onItemUpdated!(newer);
      await tester.pump();
      validationScreen(tester).onRefreshChangedPaths!([firstPath]);
      validationScreen(tester).onRefreshChangedPaths!([otherPath]);
      await tester.pump();
      expect(responses, hasLength(1));

      responses[0].complete(
        _changesResponse([
          itemJson(
            'camera-a/first.png',
            species: '旧种',
            bbox: const [0.1, 0.1, 0.5, 0.5],
          ),
        ]),
      );
      await _waitFor(
        tester,
        () => responses.length == 2,
        'queued local refresh was not coalesced into one follow-up',
      );
      final stillNewer = validationScreen(
        tester,
      ).items.firstWhere((item) => item.path == firstPath);
      expect(
        stillNewer.detectionBoxes.single.species,
        '最新种',
        reason: 'A late response must not overwrite a newer local save.',
      );
      expect(
        backend.previewChangesBodies[1]['paths'],
        unorderedEquals([firstPath, otherPath]),
      );

      responses[1].complete(
        _changesResponse([
          itemJson(
            'camera-a/first.png',
            species: '最新种',
            bbox: const [0.3, 0.3, 0.8, 0.8],
          ),
          itemJson('camera-a/other.png', species: '第二个新种'),
        ]),
      );
      await _waitFor(
        tester,
        () => firstRefreshDone,
        'coalesced refresh did not complete',
      );
      await tester.pump();
      expect(
        validationScreen(tester).items
            .firstWhere((item) => item.path == firstPath)
            .detectionBoxes
            .single
            .species,
        '最新种',
      );
      expect(
        validationScreen(tester).items
            .firstWhere((item) => item.path == otherPath)
            .detectionBoxes
            .single
            .species,
        '第二个新种',
      );
      await startup.cleanup(tester, backend);
    },
  );

  testWidgets('local refresh preserves the selected directory scope', (
    tester,
  ) async {
    final cameraA = path('camera-a/same.png');
    final cameraB = path('camera-b/same.png');
    final backend = await mountValidation(tester, [
      itemJson('camera-a/same.png'),
      itemJson('camera-b/same.png'),
    ]);
    final selector = find.byKey(const ValueKey('directory-scope-selector'));
    await tester.tap(selector);
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 350));
    await tester.tap(find.text('camera-b').last);
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 350));
    await startup.settleStartup(tester);
    await tester.pump(const Duration(milliseconds: 350));
    expect(validationScreen(tester).inputPath, path('camera-b'));
    expect(validationScreen(tester).items.map((item) => item.path), [cameraB]);

    backend.previewChangesHandler = (_) async =>
        _changesResponse([itemJson('camera-a/same.png', species: '机位甲新物种')]);
    final future = validationScreen(tester).onRefreshChangedPaths!([cameraA]);
    var done = false;
    future.then((_) => done = true);
    await _waitFor(tester, () => done, 'directory refresh did not complete');
    await tester.pump();

    expect(validationScreen(tester).inputPath, path('camera-b'));
    expect(validationScreen(tester).items.map((item) => item.path), [cameraB]);
    await startup.cleanup(tester, backend);
  });

  testWidgets(
    'same-camera edits requeue changed paths from an in-flight batch refresh',
    (tester) async {
      final batchFirst = path('camera-a/batch-first.png');
      final batchSecond = path('camera-a/batch-second.png');
      final latest = path('camera-a/latest.png');
      final backend = await mountValidation(tester, [
        itemJson('camera-a/batch-first.png'),
        itemJson('camera-a/batch-second.png'),
        itemJson('camera-a/latest.png'),
      ]);
      final responses = <Completer<http.Response>>[];
      backend.previewChangesHandler = (_) {
        final completer = Completer<http.Response>();
        responses.add(completer);
        return completer.future;
      };

      var done = false;
      validationScreen(
        tester,
      ).onRefreshChangedPaths!([batchFirst, batchSecond]).then((_) {
        done = true;
      });
      await _waitFor(
        tester,
        () => responses.length == 1,
        'batch local refresh was not sent',
      );

      validationScreen(tester).onItemUpdated!(
        DetectionItem.fromJson(itemJson('camera-a/latest.png', species: '新保存')),
      );
      await tester.pump();
      validationScreen(tester).onRefreshChangedPaths!([latest]);
      await tester.pump();

      responses[0].complete(
        _changesResponse([
          itemJson('camera-a/batch-first.png', species: '旧批量结果'),
          itemJson('camera-a/batch-second.png', species: '旧批量结果'),
        ]),
      );
      await _waitFor(
        tester,
        () => responses.length == 2,
        'superseded batch paths were not requeued',
      );
      expect(
        backend.previewChangesBodies[1]['paths'],
        unorderedEquals([batchFirst, batchSecond, latest]),
      );
      expect(
        validationScreen(tester).items
            .firstWhere((item) => item.path == batchFirst)
            .detectionBoxes
            .single
            .species,
        '豹猫',
        reason: 'The superseded batch response must not publish stale items.',
      );

      responses[1].complete(
        _changesResponse([
          itemJson('camera-a/batch-first.png', species: '新批量结果'),
          itemJson('camera-a/batch-second.png', species: '新批量结果'),
          itemJson('camera-a/latest.png', species: '新保存'),
        ]),
      );
      await _waitFor(tester, () => done, 'requeued refresh did not complete');
      await tester.pump();
      expect(
        validationScreen(tester).items
            .firstWhere((item) => item.path == batchFirst)
            .detectionBoxes
            .single
            .species,
        '新批量结果',
      );
      expect(
        validationScreen(tester).items
            .firstWhere((item) => item.path == batchSecond)
            .detectionBoxes
            .single
            .species,
        '新批量结果',
      );
      await startup.cleanup(tester, backend);
    },
  );
}

http.Response _jsonResponse(Object body) => http.Response(
  jsonEncode(body),
  200,
  headers: const {'content-type': 'application/json; charset=utf-8'},
);

http.Response _changesResponse(List<Map<String, dynamic>> items) =>
    _jsonResponse({'items': items});

Future<void> _waitFor(
  WidgetTester tester,
  bool Function() condition,
  String reason,
) async {
  for (var attempt = 0; attempt < 200; attempt++) {
    if (condition()) return;
    await tester.runAsync(
      () => Future<void>.delayed(const Duration(milliseconds: 2)),
    );
    await tester.pump();
  }
  fail(reason);
}
