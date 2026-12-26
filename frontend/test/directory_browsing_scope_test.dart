import 'dart:io';
import 'dart:convert';
import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:neri_flutter/src/screens/preview_screen.dart';
import 'package:neri_flutter/src/screens/species_validation_screen.dart';
import 'package:neri_flutter/src/screens/settings_screen.dart';
import 'package:neri_flutter/src/models/job.dart';
import 'package:neri_flutter/src/utils/directory_browsing_scope.dart';
import 'package:neri_flutter/src/utils/local_detection_items.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'startup_loading_test.dart' as startup;

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  final root = Directory('scope-test-root').absolute.path;
  DetectionItem item(String relative) => DetectionItem(
    filename: relative.split('/').last,
    path: '$root/$relative',
    fileType: 'jpg',
  );

  test(
    'subtree refresh removes stale media and preserves sibling directories',
    () {
      final removed = item('camera-a/removed.jpg');
      final nested = item('camera-a/nested/old.jpg');
      final sibling = item('camera-b/same.jpg');
      final similarName = item('camera-a-extra/same.jpg');
      final replacement = item('camera-a/new.jpg');
      final merged = replaceDirectoryPreviewItems(
        [removed, nested, sibling, similarName],
        [replacement],
        File(removed.path).parent.path,
      );
      expect(merged, [sibling, similarName, replacement]);
      expect(
        replaceDirectoryPreviewItems(
          merged,
          [],
          File(removed.path).parent.path,
        ),
        [sibling, similarName],
      );
    },
  );

  test(
    'returning to a directory reuses its filtered list until data changes',
    () {
      final first = item('camera-a/photo.jpg');
      final second = item('camera-b/photo.jpg');
      final source = [first, second];
      final scope = DirectoryBrowsingScope()..update(source, root);
      final all = scope.items;
      scope.select(File(first.path).parent.path);
      final camera = scope.items;
      scope.select(null);
      expect(identical(scope.items, all), isTrue);
      scope.select(File(first.path).parent.path);
      expect(identical(scope.items, camera), isTrue);
      final next = item('camera-a/new.jpg');
      scope.update([first, second, next], root);
      expect(scope.items, [first, next]);
      expect(identical(scope.items, camera), isFalse);
    },
  );

  test(
    'directory preparation leaves the old selection until its filter is ready',
    () async {
      final source = [
        for (var i = 0; i < 20000; i++) item('camera-${i % 4}/$i.jpg'),
      ];
      final scope = DirectoryBrowsingScope()..update(source, root);
      final previous = scope.items;
      final path = File(source.first.path).parent.path;
      final future = scope.selectAsync(path);
      expect(identical(scope.items, previous), isTrue);
      expect(scope.selected, isNull);
      var timerTicks = 0;
      final timer = Timer.periodic(
        const Duration(milliseconds: 1),
        (_) => timerTicks++,
      );
      expect(await future, isTrue);
      timer.cancel();
      expect(timerTicks, greaterThan(1));
      expect(scope.selected, path);
      expect(scope.items.length, 5000);
      expect(
        scope.items.every((entry) => entry.path.contains('camera-0')),
        isTrue,
      );
    },
  );

  test(
    'directory preparation cannot publish after its source changes',
    () async {
      final source = [for (var i = 0; i < 20000; i++) item('camera-a/$i.jpg')];
      final scope = DirectoryBrowsingScope()..update(source, root);
      final future = scope.selectAsync(File(source.first.path).parent.path);
      final replacement = item('camera-b/new.jpg');
      scope.update([replacement], root);
      expect(await future, isFalse);
      expect(scope.items, [replacement]);
      expect(scope.selected, isNull);
    },
  );

  test(
    'metadata updates reuse cached membership and preserve new media order',
    () {
      final source = [
        item('camera-a/1.jpg'),
        item('camera-a/2.jpg'),
        item('camera-b/3.jpg'),
      ];
      final scope = DirectoryBrowsingScope()..update(source, root);
      final camera = File(source.first.path).parent.path;
      scope.select(camera);
      var pathReads = 0;
      final next = [
        for (final entry in source.reversed)
          _CountingPathItem(entry.path, () => pathReads++),
      ];
      scope.update(next, root);
      expect(
        pathReads,
        lessThanOrEqualTo(9),
        reason:
            'Metadata changes must reuse membership instead of parsing every file path again',
      );
      expect(scope.items, [next[1], next[2]]);
      scope.select(null);
      expect(identical(scope.items, next), isTrue);
    },
  );

  testWidgets(
    'loading one timestamp in a large root preserves snapshot order and recognition',
    (tester) async {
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
      final backend = startup.StartupBackend();
      await startup.mount(tester, backend);
      final input = Directory('startup-test-input').absolute.path;
      backend.preview.complete(
        http.Response(
          jsonEncode([
            for (var i = 0; i < 10000; i++)
              {
                'filename': 'same.jpg',
                'path': '$input/camera-$i/same.jpg',
                'file_type': 'jpg',
                'modified_at': '2026-10-10T12:00:00',
                if (i == 9999) 'species': ['人员'],
              },
          ]),
          200,
          headers: const {'content-type': 'application/json; charset=utf-8'},
        ),
      );
      await startup.settleStartup(tester);
      await tester.tap(find.text('预览').first);
      await tester.pump();
      await startup.settleStartup(tester);
      // Background decoding/sorting uses real isolates; wait for the snapshot
      // rather than assuming a fixed number of fake-clock frames completes it.
      for (var attempt = 0; attempt < 200; attempt++) {
        if (tester
                .widget<PreviewScreen>(find.byType(PreviewScreen))
                .items
                .length ==
            10000) {
          break;
        }
        await tester.runAsync(
          () => Future<void>.delayed(const Duration(milliseconds: 10)),
        );
        await tester.pump();
      }
      final screen = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
      expect(screen.items.length, 10000);
      final photo = screen.items.last;
      backend.previewMetadata = {
        'filename': photo.filename,
        'path': photo.path,
        'file_type': 'jpg',
        'date_taken': '2020-01-01T12:00:00',
        'modified_at': photo.modifiedAt,
        'species': ['家羊'],
      };
      final watch = Stopwatch()..start();
      await tester.runAsync(() => screen.onLoadMetadata(photo));
      watch.stop();
      await tester.pump();
      final updated = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
      expect(
        updated.items.map((item) => item.path),
        screen.items.map((item) => item.path),
      );
      expect(updated.items.last.path, photo.path);
      expect(updated.items.last.dateTaken, '2020-01-01T12:00:00');
      expect(updated.items.last.species, ['人员']);
      expect(
        watch.elapsedMilliseconds,
        lessThan(700),
        reason:
            'A single metadata update must avoid seconds of synchronous root sorting',
      );
      expect(tester.takeException(), isNull);
      await startup.cleanup(tester, backend);
    },
  );

  test(
    'only terminal directories are listed while all media remain accessible',
    () {
      final first = item('camera-a/photo.jpg');
      final nested = item('camera-a/nested/photo.jpg');
      final second = item('camera-b/photo.jpg');
      final source = [first, nested, second];
      final scope = DirectoryBrowsingScope()..update(source, root);
      expect(scope.directories.map(scope.label), [
        'camera-a/nested',
        'camera-b',
      ]);
      expect(scope.items, source);
      scope.select(File(nested.path).parent.path);
      expect(scope.items, [nested]);
      expect(
        validationItemsInInputFolder(source, scope.inputPath),
        scope.items,
      );
      scope.select(File(second.path).parent.path);
      expect(scope.items, [second]);
      final cached = scope.items;
      scope.update(source, root);
      expect(identical(cached, scope.items), isTrue);
      scope.select(null);
      expect(scope.inputPath, root);
      expect(scope.items, source);
    },
  );

  test('year and site ancestors are omitted from terminal camera choices', () {
    final source = [
      item('2021/1号样地巴尔峡-寒山样区czc/2/photo.jpg'),
      item('2021/1号样地巴尔峡-寒山样区czc/10/photo.jpg'),
      item('2021/2号样地/2/photo.jpg'),
      item('2022/1号样地/2/photo.jpg'),
    ];
    final scope = DirectoryBrowsingScope()..update(source, root);
    expect(scope.directories.map(scope.label), [
      '2021/1号样地巴尔峡-寒山样区czc/10',
      '2021/1号样地巴尔峡-寒山样区czc/2',
      '2021/2号样地/2',
      '2022/1号样地/2',
    ]);
    scope.select(File(source.first.path).parent.path);
    expect(scope.items, [source.first]);
  });

  test('a newly nested media directory removes its ancestor choice', () {
    final parent = item('camera/photo.jpg');
    final child = item('camera/nested/photo.jpg');
    final scope = DirectoryBrowsingScope()..update([parent], root);
    scope.select(scope.directories.single);
    scope.update([parent, child], root);
    expect(scope.directories.map(scope.label), ['camera/nested']);
    expect(scope.selected, isNull);
    expect(scope.items, [parent, child]);
  });

  test('changed roots and removed directories clear obsolete selections', () {
    final source = [item('camera-a/photo.jpg')];
    final scope = DirectoryBrowsingScope()..update(source, root);
    scope.select(scope.directories.single);
    scope.update([], root);
    expect(scope.selected, isNull);
    scope.update(source, root);
    scope.select(scope.directories.single);
    scope.update(source, '$root-other');
    expect(scope.selected, isNull);
    expect(scope.items, isEmpty);
  });

  test('directory cache survives empty media loads and switching roots', () {
    final photo = item('camera/photo.jpg');
    final directory = File(photo.path).parent.path;
    final scope = DirectoryBrowsingScope()..update([], root);
    scope.cacheDirectories([directory], root);
    scope.select(directory);
    scope.update([], root);
    expect(scope.selected, directory);
    scope.update([photo], root);
    expect(scope.items, [photo]);
    expect(scope.selected, directory);
    scope.update([], '$root-other');
    expect(scope.directories, isEmpty);
    scope.update([], root);
    expect(scope.directories, [directory]);
    scope.select(directory);
    scope.cacheDirectories([], root);
    expect(scope.selected, isNull);
    expect(scope.directories, isEmpty);
  });

  testWidgets('directory choices work before media and during refresh', (
    tester,
  ) async {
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
    final input = Directory('startup-test-input').absolute.path;
    final camera = Directory('$input/camera-b').path;
    final backend = startup.StartupBackend()
      ..directories = [
        Directory('$input/camera-a').path,
        camera,
        for (var i = 0; i < 30; i++) Directory('$input/camera-extra-$i').path,
      ];
    await startup.mount(tester, backend);
    await tester.tap(find.text('预览').first);
    await tester.pump();
    await startup.settleStartup(tester);
    expect(backend.preview.isCompleted, isFalse);
    expect(
      tester.widget<PreviewScreen>(find.byType(PreviewScreen)).loading,
      isTrue,
    );
    expect(
      tester
          .widget<FilledButton>(
            find.byKey(const ValueKey('directory-scope-selector')),
          )
          .onPressed,
      isNotNull,
    );
    final directoryButton = find.byKey(
      const ValueKey('directory-scope-selector'),
    );
    for (final height in [1100.0, 520.0]) {
      tester.view.physicalSize = Size(1400, height);
      await tester.pump();
      await tester.tap(directoryButton);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 700));
      final menu = find.ancestor(
        of: find.byType(MenuItemButton).first,
        matching: find.byWidgetPredicate(
          (widget) => widget is Material && widget.elevation == 8,
        ),
      );
      final buttonRect = tester.getRect(directoryButton);
      final menuRect = tester.getRect(menu);
      expect(menuRect.top, greaterThanOrEqualTo(buttonRect.bottom + 8));
      expect(menuRect.left, closeTo(buttonRect.left, 0.1));
      expect(menuRect.height, lessThanOrEqualTo(480));
      expect(menuRect.bottom, lessThan(height));
      if (height == 1100) {
        await tester.tap(directoryButton);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 700));
      }
    }
    await tester.tap(find.text('camera-b').last);
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 350));
    await tester.pump(const Duration(milliseconds: 350));
    await tester.pump();
    expect(
      tester.widget<PreviewScreen>(find.byType(PreviewScreen)).inputPath,
      camera,
    );
    final media = http.Response(
      jsonEncode([
        for (final dir in ['camera-a', 'camera-b'])
          {
            'filename': 'same.jpg',
            'path': '$input/$dir/same.jpg',
            'file_type': 'jpg',
          },
      ]),
      200,
    );
    backend.preview.complete(media);
    await startup.settleStartup(tester);
    var screen = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
    expect(screen.items.single.path, '$input/camera-b/same.jpg');
    backend.refreshedPreview = Completer<http.Response>();
    screen.onRefresh();
    await tester.pump();
    screen = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
    expect(screen.loading, isTrue);
    expect(screen.items.single.path, '$input/camera-b/same.jpg');
    expect(
      find.descendant(
        of: find.byType(PreviewScreen),
        matching: find.byType(LinearProgressIndicator),
      ),
      findsNothing,
    );
    expect(
      tester
          .widget<FilledButton>(
            find.byKey(const ValueKey('directory-scope-selector')),
          )
          .onPressed,
      isNotNull,
    );
    backend.refreshedPreview!.complete(media);
    await startup.settleStartup(tester);
    await startup.cleanup(tester, backend);
  });

  for (final parentStatus in [200, 409]) {
    testWidgets(
      'child preview loads before pending parent finishes ($parentStatus)',
      (tester) async {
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
        final input = Directory('startup-test-input').absolute.path;
        final camera = Directory('$input/camera-b').path;
        final childResponse = Completer<http.Response>();
        final backend = startup.StartupBackend()
          ..directories = [Directory('$input/camera-a').path, camera];
        backend.scopedPreviews[camera] = childResponse;
        try {
          await startup.mount(tester, backend);
          await tester.tap(find.text('预览').first);
          await tester.pump();
          await startup.settleStartup(tester);
          await tester.tap(
            find.byKey(const ValueKey('directory-scope-selector')),
          );
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 350));
          await tester.tap(find.text('camera-b').last);
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 350));
          await tester.pump(const Duration(milliseconds: 350));
          await startup.settleStartup(tester);
          expect(backend.preview.isCompleted, isFalse);
          expect(backend.previewPaths, contains(camera));
          expect(backend.backgroundPreviewPaths, isNot(contains(camera)));
          expect(backend.backgroundPreviewPaths, hasLength(1));
          childResponse.complete(
            http.Response(
              jsonEncode([
                {
                  'filename': 'child.jpg',
                  'path': '$camera/child.jpg',
                  'file_type': 'jpg',
                },
              ]),
              200,
            ),
          );
          await startup.settleStartup(tester);
          var screen = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
          expect(screen.inputPath, camera);
          expect(screen.items.map((item) => item.filename), ['child.jpg']);
          expect(screen.loading, isFalse);
          expect(backend.preview.isCompleted, isFalse);

          // Another child can take priority while the first child's request
          // is still running. Its late response must not change the selection.
          final sibling = Directory('$input/camera-a').path;
          final siblingResponse = Completer<http.Response>();
          backend.scopedPreviews[sibling] = siblingResponse;
          final selector = find.byKey(
            const ValueKey('directory-scope-selector'),
          );
          await tester.tap(selector);
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 350));
          await tester.tap(find.text('camera-a').last);
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 350));
          await tester.pump(const Duration(milliseconds: 350));
          await startup.settleStartup(tester);
          expect(backend.previewPaths.last, sibling);
          expect(siblingResponse.isCompleted, isFalse);
          expect(tester.widget<FilledButton>(selector).onPressed, isNotNull);
          await tester.tap(selector);
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 350));
          await tester.tap(find.text('camera-b').last);
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 350));
          await tester.pump(const Duration(milliseconds: 350));
          await startup.settleStartup(tester);
          siblingResponse.complete(
            http.Response(
              jsonEncode([
                {
                  'filename': 'late-sibling.jpg',
                  'path': '$sibling/late-sibling.jpg',
                  'file_type': 'jpg',
                },
              ]),
              200,
            ),
          );
          await startup.settleStartup(tester);
          screen = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
          expect(screen.inputPath, camera);
          expect(screen.items.map((item) => item.filename), ['child.jpg']);
          expect(screen.loading, isFalse);
          backend.preview.complete(
            http.Response(
              parentStatus == 200
                  ? jsonEncode([
                      {
                        'filename': 'stale.jpg',
                        'path': '$camera/stale.jpg',
                        'file_type': 'jpg',
                      },
                      {
                        'filename': 'parent-sibling.jpg',
                        'path': '$input/camera-a/parent-sibling.jpg',
                        'file_type': 'jpg',
                      },
                    ])
                  : '{"detail":"Preview scan superseded"}',
              parentStatus,
            ),
          );
          await startup.settleStartup(tester);
          screen = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
          expect(screen.items.map((item) => item.filename), ['child.jpg']);
          expect(screen.loading, isFalse);
          expect(find.textContaining('无法读取输入文件夹预览'), findsNothing);

          // A completed background parent is reused; a failed one is retried.
          final requestsBeforeReturning = backend.previewRequests;
          backend.refreshedPreview = Completer<http.Response>();
          await tester.tap(
            find.byKey(const ValueKey('directory-scope-selector')),
          );
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 350));
          await tester.tap(find.text('全部目录').last);
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 350));
          await tester.pump(const Duration(milliseconds: 350));
          await startup.settleStartup(tester);
          if (parentStatus == 200) {
            expect(backend.previewRequests, requestsBeforeReturning);
            screen = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
            expect(
              screen.items.map((item) => item.filename),
              unorderedEquals(['child.jpg', 'parent-sibling.jpg']),
            );
          } else {
            expect(Directory(backend.previewPaths.last).absolute.path, input);
            expect(backend.previewRequests, requestsBeforeReturning + 1);
            expect(
              tester.widget<PreviewScreen>(find.byType(PreviewScreen)).loading,
              isTrue,
            );
            backend.refreshedPreview!.complete(
              http.Response(
                jsonEncode([
                  for (final dir in ['camera-a', 'camera-b'])
                    {
                      'filename': 'complete.jpg',
                      'path': '$input/$dir/complete.jpg',
                      'file_type': 'jpg',
                    },
                ]),
                200,
              ),
            );
            await startup.settleStartup(tester);
          }
          screen = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
          expect(Directory(screen.inputPath).absolute.path, input);
          expect(screen.items, hasLength(2));
          expect(screen.loading, isFalse);
          expect(tester.takeException(), isNull);
        } finally {
          await startup.cleanup(tester, backend);
        }
      },
    );
  }

  for (final page in ['预览', '校验']) {
    testWidgets('all-directory feedback waits for the root scan on $page', (
      tester,
    ) async {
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
      final input = Directory('startup-test-input').absolute.path;
      final camera = Directory('$input/camera-b').path;
      final backend = startup.StartupBackend()..directories = [camera];
      backend.scopedPreviews[camera] = Completer<http.Response>()
        ..complete(
          http.Response(
            jsonEncode([
              {
                'filename': 'child.jpg',
                'path': '$camera/child.jpg',
                'file_type': 'jpg',
              },
            ]),
            200,
          ),
        );
      final selector = find.byKey(const ValueKey('directory-scope-selector'));
      Future<void> choose(String label) async {
        await tester.tap(selector);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 350));
        await tester.tap(find.text(label).last);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 350));
        await tester.pump(const Duration(milliseconds: 350));
        await startup.settleStartup(tester);
      }

      try {
        await startup.mount(tester, backend);
        await tester.tap(find.text(page).first);
        await tester.pump();
        await startup.settleStartup(tester);
        await choose('camera-b');
        expect(tester.widget<FilledButton>(selector).onPressed, isNotNull);
        expect(backend.preview.isCompleted, isFalse);
        final requestsBeforeReturning = backend.previewRequests;
        await choose('全部目录');
        await tester.pump(const Duration(seconds: 8));
        await startup.settleStartup(tester);
        expect(backend.previewRequests, requestsBeforeReturning);
        expect(find.text('正在加载全部目录…'), findsOneWidget);
        expect(
          find.byKey(const ValueKey('directory-switch-progress')),
          findsOneWidget,
        );
        expect(tester.widget<FilledButton>(selector).onPressed, isNull);
        if (page == '预览') {
          await tester.tap(find.text('关闭'));
          await tester.pump();
          expect(
            tester.widget<SnackBar>(find.byType(SnackBar)).animation!.status,
            AnimationStatus.reverse,
          );
          expect(
            find.byKey(const ValueKey('directory-switch-progress')),
            findsOneWidget,
          );
          expect(tester.widget<FilledButton>(selector).onPressed, isNull);
        }
        if (page == '校验') {
          expect(
            tester
                .widget<AbsorbPointer>(
                  find.byKey(const ValueKey('validation-directory-content')),
                )
                .absorbing,
            isTrue,
          );
        }

        // A large root needs asynchronous grouping after the scan completes.
        backend.preview.complete(
          http.Response(
            jsonEncode([
              for (var index = 0; index < 600; index++)
                {
                  'filename': 'root-$index.jpg',
                  'path': '$input/camera-a/root-$index.jpg',
                  'file_type': 'jpg',
                },
            ]),
            200,
          ),
        );
        for (var frame = 0; frame < 100; frame++) {
          await tester.pump(const Duration(milliseconds: 20));
          if (tester.widget<FilledButton>(selector).onPressed != null) break;
          expect(
            find.byKey(const ValueKey('directory-switch-progress')),
            findsOneWidget,
          );
        }
        await startup.settleStartup(tester);
        await tester.pump(const Duration(milliseconds: 350));
        expect(find.text('正在加载全部目录…'), findsNothing);
        expect(
          find.byKey(const ValueKey('directory-switch-progress')),
          findsNothing,
        );
        expect(tester.widget<FilledButton>(selector).onPressed, isNotNull);
        if (page == '校验') {
          final screen = tester.widget<SpeciesValidationScreen>(
            find.byType(SpeciesValidationScreen),
          );
          expect(screen.items, hasLength(601));
          expect(screen.loading, isFalse);
          expect(
            tester
                .widget<AbsorbPointer>(
                  find.byKey(const ValueKey('validation-directory-content')),
                )
                .absorbing,
            isFalse,
          );
        } else {
          final screen = tester.widget<PreviewScreen>(
            find.byType(PreviewScreen),
          );
          expect(screen.items, hasLength(601));
          expect(screen.loading, isFalse);
        }
        expect(tester.takeException(), isNull);
      } finally {
        await startup.cleanup(tester, backend);
      }
    });
  }

  for (final scenario in [(false, true), (true, true), (false, false)]) {
    final (rememberAll, indexed) = scenario;
    testWidgets(
      'restart restores the last directory (all: $rememberAll, index: $indexed)',
      (tester) async {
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
        final input = Directory('startup-test-input').absolute.path;
        final camera = '$input/camera-b';
        final media = http.Response(
          jsonEncode([
            {
              'filename': 'child.jpg',
              'path': '$camera/child.jpg',
              'file_type': 'jpg',
            },
          ]),
          200,
        );
        final backend = startup.StartupBackend()..directories = [camera];
        late Map<String, Object> savedPreferences;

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

        try {
          await startup.mount(tester, backend);
          backend.preview.complete(media);
          await startup.settleStartup(tester);
          await tester.tap(find.text('预览').first);
          await tester.pump();
          await startup.settleStartup(tester);
          await choose('camera-b');
          if (rememberAll) await choose('全部目录');
          final preferences = await SharedPreferences.getInstance();
          savedPreferences = {
            for (final key in ['last_input_path', 'last_browse_directory'])
              key: preferences.getString(key)!,
          };
          final saved = jsonDecode(
            savedPreferences['last_browse_directory'] as String,
          );
          expect(saved['root'], 'startup-test-input');
          expect(saved['path'], rememberAll ? isNull : camera);
        } finally {
          await startup.cleanup(tester, backend);
        }

        final restarted = startup.StartupBackend()
          ..directories = indexed ? [camera] : null;
        restarted.scopedPreviews[camera] = Completer<http.Response>()
          ..complete(media);
        try {
          await startup.mount(tester, restarted, preferences: savedPreferences);
          if (!indexed) {
            // Without the lightweight index, restore from the full snapshot.
            restarted.preview.complete(media);
            await startup.settleStartup(tester);
          }
          await tester.tap(find.text('预览').first);
          await tester.pump();
          await startup.settleStartup(tester);
          final screen = tester.widget<PreviewScreen>(
            find.byType(PreviewScreen),
          );
          expect(
            Directory(screen.inputPath).absolute.path,
            rememberAll ? input : camera,
          );
          expect(restarted.preview.isCompleted, !indexed);
          if (indexed) expect(restarted.backgroundPreviewPaths, hasLength(1));
          if (rememberAll) {
            expect(restarted.previewPaths, isNot(contains(camera)));
            expect(screen.loading, isTrue);
          } else {
            if (indexed) expect(restarted.previewPaths, contains(camera));
            expect(screen.items.single.filename, 'child.jpg');
            expect(screen.loading, isFalse);
          }
          expect(tester.takeException(), isNull);
        } finally {
          await startup.cleanup(tester, restarted);
        }
      },
    );
  }

  for (final invalidSelection in ['removed', 'different-root', 'malformed']) {
    testWidgets('startup ignores $invalidSelection saved directory', (
      tester,
    ) async {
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
      final input = Directory('startup-test-input').absolute.path;
      final savedPath = invalidSelection == 'different-root'
          ? '$input/camera-b'
          : '$input/removed-camera';
      final backend = startup.StartupBackend()
        ..directories = ['$input/camera-b'];
      try {
        await startup.mount(
          tester,
          backend,
          preferences: {
            'last_input_path': 'startup-test-input',
            'last_browse_directory': invalidSelection == 'malformed'
                ? '{invalid'
                : jsonEncode({
                    'root': invalidSelection == 'different-root'
                        ? 'other-input'
                        : 'startup-test-input',
                    'path': savedPath,
                  }),
          },
        );
        await tester.tap(find.text('预览').first);
        await tester.pump();
        await startup.settleStartup(tester);
        final screen = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
        expect(Directory(screen.inputPath).absolute.path, input);
        expect(backend.previewPaths, isNot(contains(savedPath)));
        expect(tester.takeException(), isNull);
      } finally {
        await startup.cleanup(tester, backend);
      }
    });
  }

  testWidgets(
    'validation toolbar filters and sorts groups without changing directory scope',
    (tester) async {
      final messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      messenger.setMockMethodCallHandler(
        const MethodChannel('window_manager'),
        (call) async => call.method == 'isMaximized' ? false : null,
      );
      messenger.setMockMethodCallHandler(
        const MethodChannel('neri/windows_shell'),
        (_) async => null,
      );
      final backend = startup.StartupBackend();
      backend.savedSettings['auto_group'] = false;
      final input = Directory('startup-test-input').absolute.path;
      final camera = Directory('$input/camera-a').path;
      final otherCamera = Directory('$input/camera-b').path;
      backend.savedSettings['validation_filters'] = {
        'status': 'pending',
        'order': 'mostFiles',
        'species': ['豹猫', '中亚兔'],
        'selected': '豹猫',
        'thresholds': {'global': 0.3, '豹猫': 0.5},
      };
      backend.directories = [camera, otherCamera];
      final data = [
        for (final entry in ['中亚兔', '中亚兔', '赤狐', '豹猫', '豹猫', '豹猫'].indexed)
          {
            'filename': '${entry.$1}.jpg',
            'path': '${entry.$1 < 2 ? camera : otherCamera}/${entry.$1}.jpg',
            'file_type': 'jpg',
            'species': [entry.$2],
            'confidence': .95,
            'validated': entry.$2 == '赤狐',
            'detection_data': {'物种名称': entry.$2},
          },
      ];
      http.Response response(List rows) => http.Response(
        jsonEncode(rows),
        200,
        headers: const {'content-type': 'application/json; charset=utf-8'},
      );
      backend.preview.complete(response(data));
      backend.scopedPreviews[camera] = Completer<http.Response>()
        ..complete(response(data.take(2).toList()));
      final filter = find.byKey(const ValueKey('validation-group-filter'));
      final directory = find.byKey(const ValueKey('directory-scope-selector'));
      final list = find.byKey(const ValueKey('validation-species-list'));
      List<String> labels() => tester
          .widgetList<ListTile>(
            find.descendant(of: list, matching: find.byType(ListTile)),
          )
          .map((tile) => (tile.title! as Text).data!)
          .where((text) => text.trim().isNotEmpty)
          .toList();
      Future<void> tap(Finder target) async {
        await tester.tap(target);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 350));
        await tester.pump();
      }

      Future<void> choose(String label) =>
          tap(find.widgetWithText(MenuItemButton, label));
      try {
        await startup.mount(tester, backend);
        expect(filter, findsNothing);
        await tap(find.text('校验').first);
        await startup.settleStartup(tester);
        expect(
          tester.getTopLeft(filter).dx,
          greaterThan(tester.getTopRight(directory).dx),
        );
        expect(labels(), ['豹猫', '中亚兔']);
        final restored = tester.widget<SpeciesValidationScreen>(
          find.byType(SpeciesValidationScreen),
        );
        expect(restored.boxFilters.selected, '豹猫');
        expect(restored.boxFilters.thresholds, {'global': 0.3, '豹猫': 0.5});
        await tap(filter);
        await choose('恢复默认');
        final original = labels();
        expect(original, hasLength(3));
        await tap(filter);
        await choose('物种名 · A → Z');
        expect(labels(), ['豹猫', '赤狐', '中亚兔']);
        await choose('物种名 · Z → A');
        expect(labels(), ['中亚兔', '赤狐', '豹猫']);
        await choose('文件数量 · 从多到少');
        expect(labels(), ['豹猫', '中亚兔', '赤狐']);
        await choose('文件数量 · 从少到多');
        expect(labels(), ['赤狐', '中亚兔', '豹猫']);
        await choose('未校验');
        expect(labels(), ['中亚兔', '豹猫']);
        await choose('已校验');
        expect(labels(), ['赤狐']);
        final saved = backend.savedSettings['validation_filters'] as Map;
        expect(saved['status'], 'complete');
        expect(saved['order'], 'fewestFiles');
        expect(saved['species'], isEmpty);
        expect(saved['thresholds'], {'global': 0.3, '豹猫': 0.5});
        final screen = tester.widget<SpeciesValidationScreen>(
          find.byType(SpeciesValidationScreen),
        );
        expect(screen.items, hasLength(6));
        expect(screen.rootItems, hasLength(6));
        await choose('恢复默认');
        expect(labels(), original);
        await tap(filter);
        await choose('已校验');
        await tap(filter);
        await tap(directory);
        await choose('camera-a');
        await startup.settleStartup(tester);
        for (
          var i = 0;
          i < 10 && find.text('显示全部分组').hitTestable().evaluate().isEmpty;
          i++
        ) {
          await tester.pump(const Duration(milliseconds: 100));
        }
        expect(
          tester
              .widget<SpeciesValidationScreen>(
                find.byType(SpeciesValidationScreen),
              )
              .items,
          hasLength(2),
        );
        expect(find.text('没有符合「已校验」的物种分组'), findsOneWidget);
        await tap(find.text('显示全部分组'));
        expect(labels(), ['中亚兔']);
        tester.view.physicalSize = const Size(600, 750);
        await tester.pump();
        expect(tester.widget(filter), isA<IconButton>());
        await tap(filter);
        expect(find.text('排序方式'), findsOneWidget);
        await choose('物种和聚类簇');
        expect(find.widgetWithText(CheckboxListTile, '中亚兔'), findsOneWidget);
        expect(find.text('当前目录暂无聚类簇'), findsOneWidget);
        expect(find.widgetWithText(CheckboxListTile, '赤狐'), findsNothing);
        await tap(find.text('取消'));
        await tap(find.text('预览').first);
        expect(filter, findsNothing);
      } finally {
        await startup.cleanup(tester, backend);
      }
    },
  );

  testWidgets(
    'cluster filter uses all cluster numbers and intersects species and status',
    (tester) async {
      final messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      messenger.setMockMethodCallHandler(
        const MethodChannel('window_manager'),
        (call) async => call.method == 'isMaximized' ? false : null,
      );
      messenger.setMockMethodCallHandler(
        const MethodChannel('neri/windows_shell'),
        (_) async => null,
      );
      final backend = startup.StartupBackend();
      final input = Directory('startup-test-input').absolute.path;
      Map<String, dynamic> sample(
        int day,
        List<int> clusters, {
        String? species,
        bool validated = false,
      }) => {
        'filename': '$day.jpg',
        'path': '$input/$day.jpg',
        'file_type': 'jpg',
        'date_taken': '2026-01-0${day}T10:00:00',
        'confidence': .95,
        'validated': validated,
        'species': [species ?? 'Unknown'],
        'detection_data': {'sequence_completed': true},
        'detection_boxes': [
          if (species != null)
            {
              'species': species,
              'bbox': [.1, .2, .3, .4],
              'confidence': .9,
            },
          for (final n in clusters)
            {
              'species': 'Unknown',
              'bbox': [.2, .2, .7, .7],
              'observation_id': 'dinov3:$day-$n',
              'rejection_cluster': {
                'cluster_id': 'test:$n',
                'candidate_number': n,
                'status': 'clustered',
                'density_verified': true,
              },
            },
        ],
      };
      backend.preview.complete(
        http.Response(
          jsonEncode([
            sample(1, [1]),
            sample(2, [1, 2], species: '赤狐'),
            sample(3, [10], species: '赤狐'),
            sample(4, [1, 10], species: '中亚兔', validated: true),
            sample(5, [2]),
          ]),
          200,
          headers: const {'content-type': 'application/json; charset=utf-8'},
        ),
      );
      final filter = find.byKey(const ValueKey('validation-group-filter'));
      final list = find.byKey(const ValueKey('validation-species-list'));
      List<String> titles() => tester
          .widgetList<ListTile>(
            find.descendant(of: list, matching: find.byType(ListTile)),
          )
          .map((tile) => (tile.title! as Text).data!.trim())
          .where((text) => text.isNotEmpty)
          .toList();
      Future<void> tap(Finder finder) async {
        await tester.tap(finder);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 350));
        await tester.pump();
      }

      Future<void> pick() async {
        await tap(filter);
        await tap(find.widgetWithText(MenuItemButton, '物种和聚类簇'));
      }

      Finder checkbox(String label) =>
          find.widgetWithText(CheckboxListTile, label);
      try {
        await startup.mount(tester, backend);
        await tap(find.text('校验').first);
        await startup.settleStartup(tester);
        final original = titles();
        expect(
          original,
          unorderedEquals(['中亚兔（需人工校验）', '赤狐（需人工校验）', '拒识（簇1）', '拒识（簇2）']),
        );
        await tap(filter);
        await tap(find.widgetWithText(MenuItemButton, '需人工校验'));
        expect(titles(), unorderedEquals(['中亚兔（需人工校验）', '赤狐（需人工校验）']));
        expect(
          backend.savedSettings['validation_filters']['status'],
          'manualReview',
        );
        await tap(filter);
        await pick();
        expect(checkbox('簇10'), findsOneWidget);
        await tester.enterText(
          find
              .descendant(
                of: find.byType(AlertDialog),
                matching: find.byType(TextField),
              )
              .last,
          '簇1',
        );
        await tester.pump();
        expect(checkbox('簇10'), findsNothing);
        await tap(checkbox('簇1'));
        await tap(find.text('应用'));
        expect(titles(), unorderedEquals(['拒识（簇1）']));
        await pick();
        await tap(checkbox('赤狐'));
        await tap(find.text('应用'));
        expect(titles(), unorderedEquals(['拒识（簇1）']));
        await pick();
        await tap(checkbox('簇10'));
        await tap(find.text('取消'));
        expect(titles(), unorderedEquals(['拒识（簇1）']));
        await pick();
        await tap(checkbox('簇10'));
        await tap(find.text('应用'));
        expect(titles(), unorderedEquals(['拒识（簇1）', '拒识（簇10）']));
        final saved = backend.savedSettings['validation_filters'] as Map;
        expect(saved['status'], 'manualReview');
        expect(saved['species'], ['赤狐']);
        expect(saved['clusters'], [1, 10]);
        await tap(filter);
        await tap(find.widgetWithText(MenuItemButton, '已校验'));
        expect(find.text('没有符合当前筛选条件的物种分组'), findsOneWidget);
        await tap(find.widgetWithText(MenuItemButton, '恢复默认'));
        expect(titles(), original);
        await pick();
        await tap(checkbox('簇2'));
        await tap(find.text('应用'));
        expect(titles(), unorderedEquals(['拒识（簇2）']));
        await pick();
        await tap(checkbox('簇1'));
        await tap(checkbox('赤狐'));
        await tap(checkbox('中亚兔'));
        await tap(find.text('应用'));
        expect(titles(), unorderedEquals(['拒识（簇1）', '拒识（簇1）、拒识（簇2）']));
      } finally {
        await startup.cleanup(tester, backend);
      }
    },
  );

  testWidgets('an open picker follows the first large validation snapshot', (
    tester,
  ) async {
    final messenger =
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
    messenger.setMockMethodCallHandler(
      const MethodChannel('window_manager'),
      (call) async => call.method == 'isMaximized' ? false : null,
    );
    messenger.setMockMethodCallHandler(
      const MethodChannel('neri/windows_shell'),
      (_) async => null,
    );
    final backend = startup.StartupBackend();
    final input = Directory('startup-test-input').absolute.path;
    Future<void> tap(Finder finder) async {
      await tester.tap(finder);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 350));
      await tester.pump();
    }

    Finder option(String name) => find.widgetWithText(CheckboxListTile, name);
    try {
      await startup.mount(tester, backend);
      await tap(find.text('校验').first);
      await tap(find.byKey(const ValueKey('validation-group-filter')));
      await tap(find.widgetWithText(MenuItemButton, '物种和聚类簇'));
      expect(find.byType(AlertDialog), findsOneWidget);
      expect(find.text('正在加载物种和聚类簇…'), findsOneWidget);
      expect(
        tester
            .widget<FilledButton>(find.widgetWithText(FilledButton, '应用'))
            .onPressed,
        isNull,
      );
      backend.preview.complete(
        http.Response(
          jsonEncode([
            for (var i = 0; i < 520; i++)
              {
                'filename': 'img$i.jpg',
                'path': '$input/img$i.jpg',
                'file_type': 'jpg',
                'species': ['赤狐'],
                'detection_data': {'sequence_completed': true},
                'detection_boxes': [
                  {
                    'species': '赤狐',
                    'bbox': [.1, .2, .3, .4],
                    'confidence': .95,
                  },
                  if (i == 519)
                    for (final number in [1, 10])
                      {
                        'species': 'Unknown',
                        'bbox': [.5, .5, .9, .9],
                        'observation_id': 'dinov3:$i-$number',
                        'rejection_cluster': {
                          'cluster_id': 'camera:$number',
                          'candidate_number': number,
                          'status': 'clustered',
                          'density_verified': true,
                        },
                      },
                ],
              },
          ]),
          200,
          headers: const {'content-type': 'application/json; charset=utf-8'},
        ),
      );
      for (var i = 0; i < 40 && option('簇10').evaluate().isEmpty; i++) {
        await tester.runAsync(
          () => Future<void>.delayed(const Duration(milliseconds: 20)),
        );
        await tester.pump(const Duration(milliseconds: 50));
      }
      expect(option('赤狐'), findsOneWidget);
      expect(find.text('物种（1）'), findsOneWidget);
      expect(find.text('聚类簇（2）'), findsOneWidget);
      expect(option('簇1'), findsOneWidget);
      expect(option('簇10'), findsOneWidget);
      await tap(option('赤狐'));
      await tap(option('簇10'));
      await tap(find.text('应用'));
      final list = find.byKey(const ValueKey('validation-species-list'));
      expect(
        find.descendant(of: list, matching: find.text('拒识（簇10）')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: list, matching: find.text('赤狐')),
        findsNothing,
      );
    } finally {
      await startup.cleanup(tester, backend);
    }
  });

  testWidgets('AppBar directory selector switches duplicate media paths', (
    tester,
  ) async {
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
    final backend = startup.StartupBackend();
    await startup.mount(tester, backend);
    final input = Directory('startup-test-input').absolute.path;
    backend.preview.complete(
      http.Response(
        jsonEncode([
          for (final directory in ['camera-a', 'camera-b'])
            {
              'filename': 'same.jpg',
              'path': '$input/$directory/same.jpg',
              'file_type': 'jpg',
            },
        ]),
        200,
      ),
    );
    await startup.settleStartup(tester);
    await tester.tap(find.text('预览').first);
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 350));
    expect(
      find.descendant(of: find.byType(AppBar), matching: find.text('全部目录')),
      findsOneWidget,
    );
    final selector = tester.widget<FilledButton>(
      find.byKey(const ValueKey('directory-scope-selector')),
    );
    expect(selector.onPressed, isNotNull);
    await tester.tap(find.byKey(const ValueKey('directory-scope-selector')));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 350));
    await tester.pump(const Duration(milliseconds: 350));
    await tester.pump();
    await tester.tap(find.text('camera-b').last);
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 350));
    await tester.pump(const Duration(milliseconds: 350));
    await tester.pump();
    final preview = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
    expect(preview.items.map((item) => item.path), [
      '$input/camera-b/same.jpg',
    ]);
    expect(
      preview.inputPath.replaceAll('\\', '/'),
      '$input/camera-b'.replaceAll('\\', '/'),
    );
    expect(tester.takeException(), isNull);
    await startup.cleanup(tester, backend);
  });

  testWidgets(
    'directory switching shows feedback and blocks validation before source changes',
    (tester) async {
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
      final backend = startup.StartupBackend();
      await startup.mount(tester, backend);
      final input = Directory('startup-test-input').absolute.path;
      backend.preview.complete(
        http.Response(
          jsonEncode([
            for (final directory in ['camera-a', 'camera-b'])
              {
                'filename': 'same.jpg',
                'path': '$input/$directory/same.jpg',
                'file_type': 'jpg',
              },
          ]),
          200,
        ),
      );
      await startup.settleStartup(tester);
      await tester.tap(find.text('校验').first);
      await tester.pump();
      await startup.settleStartup(tester);
      final selector = find.byKey(const ValueKey('directory-scope-selector'));
      await tester.tap(selector);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 350));
      await tester.tap(find.text('camera-b').last);
      await tester.pump();
      // MenuItemButton invokes its action after the menu dismissal frame.
      await tester.pump(const Duration(milliseconds: 1));
      expect(
        find.descendant(
          of: find.byType(SnackBar),
          matching: find.text('正在加载目录…'),
        ),
        findsOneWidget,
      );
      expect(
        find.byKey(const ValueKey('directory-switch-progress')),
        findsOneWidget,
      );
      expect(tester.widget<FilledButton>(selector).onPressed, isNull);
      expect(
        tester
            .widget<AbsorbPointer>(
              find.byKey(const ValueKey('validation-directory-content')),
            )
            .absorbing,
        isTrue,
        reason:
            'Validation must be blocked while directory filtering still displays the old snapshot',
      );
      expect(find.byType(SnackBarAction), findsOneWidget);
      expect(find.text('关闭'), findsOneWidget);
      expect(
        find.descendant(
          of: find.byType(SpeciesValidationScreen),
          matching: find.byType(LinearProgressIndicator),
        ),
        findsNothing,
      );
      await startup.settleStartup(tester);
      expect(
        tester.widget<FilledButton>(selector).onPressed,
        isNotNull,
        reason: 'A small cached directory needs only frame preparation',
      );
      await tester.pump(const Duration(milliseconds: 350));
      expect(find.text('正在加载目录…'), findsNothing);
      final child = tester.widget<SpeciesValidationScreen>(
        find.byType(SpeciesValidationScreen),
      );
      expect(child.items, hasLength(1));
      // An already-visible notice must not queue the loading feedback behind
      // its exit animation while the root is rebuilding.
      ScaffoldMessenger.of(
        tester.element(find.byType(SpeciesValidationScreen)),
      ).showSnackBar(
        const SnackBar(
          content: Text('Existing notification'),
          duration: Duration(minutes: 1),
        ),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 350));
      expect(find.text('Existing notification'), findsOneWidget);
      await tester.tap(selector);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 350));
      await tester.tap(find.text('全部目录').last);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 1));
      expect(
        find.descendant(
          of: find.byType(SnackBar),
          matching: find.text('正在加载全部目录…'),
        ),
        findsOneWidget,
      );
      expect(
        find.byKey(const ValueKey('directory-switch-progress')),
        findsOneWidget,
      );
      expect(tester.widget<FilledButton>(selector).onPressed, isNull);
      expect(
        tester
            .widget<AbsorbPointer>(
              find.byKey(const ValueKey('validation-directory-content')),
            )
            .absorbing,
        isTrue,
        reason:
            'Validation must be blocked while directory filtering still displays the old snapshot',
      );
      expect(
        tester
            .widget<SpeciesValidationScreen>(
              find.byType(SpeciesValidationScreen),
            )
            .items,
        same(child.items),
        reason:
            'The loading hint must get its own frame before rebuilding the root',
      );
      await startup.settleStartup(tester);
      await tester.pump(const Duration(milliseconds: 350));
      final all = tester.widget<SpeciesValidationScreen>(
        find.byType(SpeciesValidationScreen),
      );
      expect(all.items, hasLength(2));
      expect(Directory(all.inputPath).absolute.path, input);
      expect(find.text('正在加载全部目录…'), findsNothing);
      expect(
        find.byKey(const ValueKey('directory-switch-progress')),
        findsNothing,
      );
      expect(tester.widget<FilledButton>(selector).onPressed, isNotNull);
      final previewRequests = backend.previewRequests;
      await tester.tap(find.text('预览').first);
      await startup.settleStartup(tester);
      expect(
        backend.previewRequests,
        previewRequests + 1,
        reason:
            'Without a recursive watcher, switching result pages must rescan for external changes',
      );
      expect(
        tester.widget<PreviewScreen>(find.byType(PreviewScreen)).items,
        hasLength(2),
      );
      expect(tester.takeException(), isNull);
      await startup.cleanup(tester, backend);
    },
  );

  testWidgets('interleaved camera timestamps preserve per-camera bursts', (
    tester,
  ) async {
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
    final backend = startup.StartupBackend();
    await startup.mount(tester, backend);
    final input = Directory('startup-test-input').absolute.path;
    backend.preview.complete(
      http.Response(
        jsonEncode([
          for (var second = 0; second < 2; second++)
            for (final directory in ['camera-a', 'camera-b'])
              {
                'filename': '$second.jpg',
                'path': '$input/$directory/$second.jpg',
                'file_type': 'jpg',
                'date_taken': '2026-10-10T12:00:0$second',
              },
        ]),
        200,
      ),
    );
    await startup.settleStartup(tester);
    await tester.tap(find.text('校验').first);
    await tester.pump();
    await startup.settleStartup(tester);
    await tester.tap(find.text('设置').first);
    await tester.pump();
    await startup.settleStartup(tester);
    expect(
      tester
          .widget<SettingsScreen>(find.byType(SettingsScreen))
          .autoGroupInferredBurstSize,
      2,
    );
    await startup.cleanup(tester, backend);
  });
}

class _CountingPathItem extends DetectionItem {
  _CountingPathItem(this.originalPath, this.onRead)
    : super(filename: 'updated.jpg', path: originalPath, fileType: 'jpg');
  final String originalPath;
  final void Function() onRead;
  @override
  String get path {
    onRead();
    return originalPath;
  }
}
