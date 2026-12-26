import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:neri_flutter/src/models/job.dart';
import 'package:neri_flutter/src/screens/preview_screen.dart';
import 'package:neri_flutter/src/screens/species_validation_screen.dart';
import 'package:neri_flutter/src/utils/preview_snapshot_cache.dart';
import 'package:neri_flutter/src/widgets/detection_media_viewer.dart';

import 'startup_loading_test.dart' as startup;

class _DelayedCache extends PreviewSnapshotCache {
  final pending = Completer<PreviewSnapshot?>();

  @override
  Future<PreviewSnapshot?> read(String scope) => pending.future;

  @override
  Future<void> setMaxBytes(int bytes) async {}

  @override
  Future<void> write(
    String scope,
    List<DetectionItem> items, {
    List<String> directories = const [],
  }) async {}
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('cache size setting handles saved integers and invalid values', () {
    expect(normalizePreviewCacheLimitMb(null), 512);
    expect(normalizePreviewCacheLimitMb(0), 0);
    expect(normalizePreviewCacheLimitMb(512), 512);
    expect(normalizePreviewCacheLimitMb('37'), 37);
    expect(normalizePreviewCacheLimitMb(256.0), 256);
    for (final invalid in [-1, 16385, 'unknown', 1.5, double.infinity]) {
      expect(normalizePreviewCacheLimitMb(invalid), 512);
    }
  });

  group('persistent snapshots', () {
    late Directory directory;
    late PreviewSnapshotCache cache;
    setUp(() async {
      directory = await Directory.systemTemp.createTemp('neri-preview-cache-');
      cache = PreviewSnapshotCache(directory: directory);
    });
    tearDown(() async {
      await cache.flush();
      await directory.delete(recursive: true);
    });

    test(
      'another instance restores lightweight list metadata and directories',
      () async {
        final photo = DetectionItem(
          filename: '照片.jpg',
          path: '/camera/照片.jpg',
          fileType: 'jpg',
          dateTaken: '2026-10-11T12:00:00',
          modifiedAt: '2026-10-11T13:00:00',
          width: 640,
          height: 480,
          sizeBytes: 1234,
          species: ['fox'],
          confidence: 0.8,
          validated: true,
          reviewStatus: 'complete',
          error: 'example',
          detectionData: {
            'remark': 'checked',
            '检测框': [
              {'raw': List.filled(512, 'x').join()},
            ],
          },
          detectionBoxes: [
            DetectionBox(
              species: 'fox',
              bbox: [1, 2, 3, 4],
              confidence: 0.8,
              frameIndex: 1,
              timestamp: 1.5,
              trackId: 'track',
              observationId: 'observation',
              registryId: 42,
              predictedSpecies: 'fox',
              feedbackStatus: 'confirmed',
              candidates: [
                {'species': 'fox', 'score': 0.8},
              ],
            ),
          ],
        );
        await cache.write('/camera', [photo], directories: ['/camera/child']);
        final stored = await directory.list().toList();
        final storedText = await stored.whereType<File>().single.readAsString();
        expect(storedText, isNot(contains('detection_data')));
        expect(storedText, isNot(contains('detection_boxes')));
        expect(storedText, isNot(contains('observation')));
        expect(storedText, isNot(contains('remark')));

        final restored = await PreviewSnapshotCache(
          directory: directory,
        ).read('/camera');
        final item = restored!.items.single;
        expect(restored.isProvisional, isTrue);
        expect(restored.directories, ['/camera/child']);
        expect(item.isCachedPreview, isTrue);
        expect(item.filename, photo.filename);
        expect(item.path, photo.path);
        expect(item.fileType, photo.fileType);
        expect(item.dateTaken, photo.dateTaken);
        expect(item.modifiedAt, photo.modifiedAt);
        expect([item.width, item.height, item.sizeBytes], [640, 480, 1234]);
        expect(item.species, ['fox']);
        expect(item.confidence, 0.8);
        expect(item.validated, isTrue);
        expect(item.reviewStatus, 'complete');
        expect(item.error, 'example');
        expect(item.detectionData, isEmpty);
        expect(item.detectionBoxes, isEmpty);
      },
    );

    test(
      'directory identities stay separate and relative paths resolve consistently',
      () async {
        await cache.write('cache-root/camera', [
          const DetectionItem(
            filename: 'one.jpg',
            path: '/camera/one.jpg',
            fileType: 'jpg',
          ),
        ]);
        await cache.write('cache-root/camera-extra', []);
        expect(
          (await cache.read(
            Directory('cache-root/camera').absolute.path,
          ))!.items.single.filename,
          'one.jpg',
        );
        expect((await cache.read('cache-root/camera-extra'))!.items, isEmpty);
        expect(await cache.read('cache-root/unscanned'), isNull);
      },
    );

    test(
      'a refreshed child preserves newer review patches for cached siblings',
      () async {
        DetectionItem photo(String camera, bool validated) => DetectionItem(
          filename: 'same.jpg',
          path: '/root/$camera/same.jpg',
          fileType: 'jpg',
          validated: validated,
        );

        await cache.write('/root', [photo('a', false), photo('b', false)]);
        final stale = (await cache.read('/root'))!.items;
        await cache.patch('/root', [photo('b', true)]);
        await cache.write('/root', [
          photo('a', true),
          stale.singleWhere((item) => item.path.contains('/b/')),
        ]);
        await cache.patch('/root', stale);
        final current = (await cache.read('/root'))!.items;
        expect(current, hasLength(2));
        expect(current.every((item) => item.validated == true), isTrue);
      },
    );

    test('queued newer and empty scans replace older snapshots', () async {
      final first = cache.write('/camera', [
        const DetectionItem(
          filename: 'removed.jpg',
          path: '/camera/removed.jpg',
          fileType: 'jpg',
        ),
      ]);
      final second = cache.write('/camera', []);
      await Future.wait([first, second]);
      expect(
        (await PreviewSnapshotCache(
          directory: directory,
        ).read('/camera'))!.items,
        isEmpty,
      );
    });

    test(
      'patches replace matching full paths without rewriting the snapshot',
      () async {
        const cameraPhoto = DetectionItem(
          filename: 'photo.jpg',
          path: '/camera/photo.jpg',
          fileType: 'jpg',
          species: ['fox'],
          detectionBoxes: [
            DetectionBox(species: 'fox', bbox: [1.0, 2.0, 3.0, 4.0]),
          ],
        );
        const otherPhoto = DetectionItem(
          filename: 'photo.jpg',
          path: '/other/photo.jpg',
          fileType: 'jpg',
          species: ['deer'],
          detectionBoxes: [
            DetectionBox(species: 'deer', bbox: [5.0, 6.0, 7.0, 8.0]),
          ],
        );
        await cache.write(
          '/root',
          [cameraPhoto, otherPhoto],
          directories: ['/camera', '/other'],
        );
        final baseFile = (await directory.list().toList())
            .whereType<File>()
            .single;
        final originalBytes = await baseFile.readAsBytes();

        await cache.patch('/root', [
          const DetectionItem(
            filename: 'photo.jpg',
            path: '/camera/photo.jpg',
            fileType: 'jpg',
            species: ['fox', 'updated'],
            confidence: 0.9,
            validated: true,
            reviewStatus: 'complete',
            error: 'patched',
            detectionData: {'cleared': true},
          ),
          const DetectionItem(
            filename: 'ghost.jpg',
            path: '/camera/ghost.jpg',
            fileType: 'jpg',
          ),
        ]);
        await cache.patch('/root', [
          const DetectionItem(
            filename: 'photo.jpg',
            path: '/other/photo.jpg',
            fileType: 'jpg',
            species: ['deer'],
            validated: false,
            reviewStatus: 'partial',
          ),
        ]);

        expect(await baseFile.readAsBytes(), originalBytes);
        final files = (await directory.list().toList())
            .whereType<File>()
            .toList();
        expect(
          files.where((file) => file.path.endsWith('.patch.json')),
          hasLength(1),
        );
        final patchText = await files
            .singleWhere((file) => file.path.endsWith('.patch.json'))
            .readAsString();
        expect(patchText, isNot(contains('detection_data')));
        expect(patchText, isNot(contains('detection_boxes')));
        final restored = await PreviewSnapshotCache(
          directory: directory,
        ).read('/root');
        final byPath = {for (final item in restored!.items) item.path: item};
        expect(restored.directories, ['/camera', '/other']);
        expect(
          byPath.keys,
          unorderedEquals(['/camera/photo.jpg', '/other/photo.jpg']),
        );
        final camera = byPath['/camera/photo.jpg']!;
        expect(camera.species, ['fox', 'updated']);
        expect(camera.confidence, 0.9);
        expect(camera.validated, isTrue);
        expect(camera.reviewStatus, 'complete');
        expect(camera.error, 'patched');
        expect(camera.detectionBoxes, isEmpty);
        expect(camera.detectionData, isEmpty);
        final other = byPath['/other/photo.jpg']!;
        expect(other.species, ['deer']);
        expect(other.validated, isFalse);
        expect(other.reviewStatus, 'partial');
        expect(other.detectionBoxes, isEmpty);
        expect(other.detectionData, isEmpty);
      },
    );

    test(
      'full writes stay ordered with patches and replace stale sidecars',
      () async {
        const boxed = DetectionItem(
          filename: 'photo.jpg',
          path: '/camera/photo.jpg',
          fileType: 'jpg',
          species: ['fox'],
          detectionBoxes: [
            DetectionBox(species: 'fox', bbox: [1.0, 2.0, 3.0, 4.0]),
          ],
        );
        const cleared = DetectionItem(
          filename: 'photo.jpg',
          path: '/camera/photo.jpg',
          fileType: 'jpg',
          species: ['empty'],
          validated: true,
          reviewStatus: 'empty',
          detectionData: {'cleared': true},
        );
        const authoritative = DetectionItem(
          filename: 'photo.jpg',
          path: '/camera/photo.jpg',
          fileType: 'jpg',
          species: ['deer'],
          confidence: 0.7,
          reviewStatus: 'review',
          detectionBoxes: [
            DetectionBox(species: 'deer', bbox: [5.0, 6.0, 7.0, 8.0]),
          ],
          detectionData: {'restored': true},
        );
        await cache.write('/camera', [boxed]);

        await cache.patch('/camera', [cleared]);
        await cache.write('/camera', [authoritative]);
        var restored = await PreviewSnapshotCache(
          directory: directory,
        ).read('/camera');
        expect(restored!.items.single.species, ['deer']);
        expect(restored.items.single.confidence, 0.7);
        expect(restored.items.single.reviewStatus, 'review');
        expect(restored.items.single.detectionBoxes, isEmpty);
        expect(restored.items.single.detectionData, isEmpty);
        expect(
          (await directory.list().toList()).whereType<File>().where(
            (file) => file.path.endsWith('.patch.json'),
          ),
          isEmpty,
        );

        final fullWrite = cache.write('/camera', [authoritative]);
        final followingPatch = cache.patch('/camera', [cleared]);
        await Future.wait([fullWrite, followingPatch]);
        restored = await PreviewSnapshotCache(
          directory: directory,
        ).read('/camera');
        expect(restored!.items.single.species, ['empty']);
        expect(restored.items.single.validated, isTrue);
        expect(restored.items.single.reviewStatus, 'empty');
        expect(restored.items.single.detectionBoxes, isEmpty);
        expect(restored.items.single.detectionData, isEmpty);
      },
    );

    test('patches without a base snapshot do not create sidecars', () async {
      await cache.patch('/missing', [
        const DetectionItem(
          filename: 'ghost.jpg',
          path: '/missing/ghost.jpg',
          fileType: 'jpg',
        ),
      ]);
      expect(await directory.list().toList(), isEmpty);
      expect(await cache.read('/missing'), isNull);
    });

    test(
      'sidecars count toward maxBytes and evict with their snapshot',
      () async {
        cache = PreviewSnapshotCache(directory: directory, maxBytes: 4096);
        await cache.write('/first', [
          const DetectionItem(
            filename: 'first.jpg',
            path: '/first/first.jpg',
            fileType: 'jpg',
          ),
        ]);
        final firstBase = (await directory.list().toList())
            .whereType<File>()
            .single;
        final beforePatch = (await directory.list().toList())
            .whereType<File>()
            .map((file) => file.path)
            .toSet();
        await cache.patch('/first', [
          const DetectionItem(
            filename: 'first.jpg',
            path: '/first/first.jpg',
            fileType: 'jpg',
            species: ['first', 'patched'],
            reviewStatus: 'empty',
            error: 'cleared',
            detectionData: {'cleared': true},
          ),
        ]);
        final firstPatch = (await directory.list().toList())
            .whereType<File>()
            .singleWhere((file) => !beforePatch.contains(file.path));
        await cache.write('/second', [
          const DetectionItem(
            filename: 'second.jpg',
            path: '/second/second.jpg',
            fileType: 'jpg',
          ),
        ]);
        final secondBase = (await directory.list().toList())
            .whereType<File>()
            .singleWhere(
              (file) =>
                  file.path != firstBase.path && file.path != firstPatch.path,
            );

        await firstBase.setLastModified(DateTime.utc(2000));
        await secondBase.setLastModified(DateTime.utc(2001));
        await firstPatch.setLastModified(DateTime.utc(2002));
        final firstGroupSize =
            await firstBase.length() + await firstPatch.length();
        await cache.setMaxBytes(firstGroupSize);

        expect(await cache.read('/first'), isNotNull);
        final retainedFirst = (await cache.read('/first'))!.items.single;
        expect(retainedFirst.species, ['first', 'patched']);
        expect(retainedFirst.reviewStatus, 'empty');
        expect(retainedFirst.error, 'cleared');
        expect(retainedFirst.detectionData, isEmpty);
        expect(retainedFirst.detectionBoxes, isEmpty);
        expect(await cache.read('/second'), isNull);
        final retained = (await directory.list().toList())
            .whereType<File>()
            .toList();
        final retainedBytes = (await Future.wait(
          retained.map((file) => file.length()),
        )).fold<int>(0, (sum, size) => sum + size);
        expect(retainedBytes, lessThanOrEqualTo(firstGroupSize));

        await cache.setMaxBytes(0);
        expect(await directory.list().toList(), isEmpty);
      },
    );

    test('oversized patches do not evict smaller usable snapshots', () async {
      cache = PreviewSnapshotCache(directory: directory, maxBytes: 1024);
      await cache.write('/small', [
        const DetectionItem(
          filename: 'small.jpg',
          path: '/small/small.jpg',
          fileType: 'jpg',
        ),
      ]);
      await cache.write('/large', [
        const DetectionItem(
          filename: 'large.jpg',
          path: '/large/large.jpg',
          fileType: 'jpg',
        ),
      ]);
      await cache.patch('/large', [
        DetectionItem(
          filename: 'photo.jpg',
          path: '/large/large.jpg',
          fileType: 'jpg',
          error: List.filled(2048, 'x').join(),
        ),
      ]);
      expect(await cache.read('/large'), isNull);
      expect(await cache.read('/small'), isNotNull);
      expect((await directory.list().toList()).whereType<File>(), hasLength(1));
    });

    test('rejects historical version snapshots and patches', () async {
      for (final oldVersion in [1, 2]) {
        await cache.write('/camera', [
          const DetectionItem(
            filename: 'photo.jpg',
            path: '/camera/photo.jpg',
            fileType: 'jpg',
          ),
        ]);
        final baseFile = (await directory.list().toList())
            .whereType<File>()
            .single;
        final baseData =
            jsonDecode(await baseFile.readAsString()) as Map<String, dynamic>;
        expect(baseData['version'], 3);
        baseData['version'] = oldVersion;
        await baseFile.writeAsString(jsonEncode(baseData));
        expect(await cache.read('/camera'), isNull);

        await cache.write('/camera', [
          const DetectionItem(
            filename: 'photo.jpg',
            path: '/camera/photo.jpg',
            fileType: 'jpg',
          ),
        ]);
        await cache.patch('/camera', [
          const DetectionItem(
            filename: 'photo.jpg',
            path: '/camera/photo.jpg',
            fileType: 'jpg',
            reviewStatus: 'complete',
          ),
        ]);
        final patchFile = (await directory.list().toList())
            .whereType<File>()
            .singleWhere((file) => file.path.endsWith('.patch.json'));
        final patchData =
            jsonDecode(await patchFile.readAsString()) as Map<String, dynamic>;
        expect(patchData['version'], 3);
        patchData['version'] = oldVersion;
        await patchFile.writeAsString(jsonEncode(patchData));
        expect(await cache.read('/camera'), isNull);
      }
    });

    for (final invalid in ['malformed', 'version', 'scope', 'item']) {
      test('ignores $invalid cached data', () async {
        await cache.write('/camera', []);
        final file = (await directory.list().toList()).whereType<File>().single;
        final data =
            jsonDecode(await file.readAsString()) as Map<String, dynamic>;
        if (invalid == 'version') data['version'] = 999;
        if (invalid == 'scope') data['scope'] = '/another-camera';
        if (invalid == 'item') {
          data['items'] = [
            {'width': 'bad'},
          ];
        }
        await file.writeAsString(
          invalid == 'malformed' ? '{invalid' : jsonEncode(data),
        );
        expect(await cache.read('/camera'), isNull);
      });
    }

    test(
      'retains more than sixteen directories within the byte limit',
      () async {
        expect(cache.maxBytes, 512 * previewCacheMegabyte);
        final scopes = List.generate(20, (index) => '/camera-$index');
        for (final scope in scopes) {
          await cache.write(scope, []);
        }
        expect(
          (await directory.list().toList()).whereType<File>(),
          hasLength(20),
        );
        for (final scope in scopes) {
          expect(await cache.read(scope), isNotNull, reason: scope);
        }
      },
    );
    test('keeps recent directories within the byte limit', () async {
      await cache.write('/first', []);
      final first = (await directory.list().toList()).whereType<File>().single;
      // Consecutive writes can share an mtime on Windows. Set explicit ages
      // so this test checks recency without relying on filesystem clock ticks.
      await first.setLastModified(DateTime.utc(2000));
      await cache.write('/second', []);
      final second = (await directory.list().toList())
          .whereType<File>()
          .firstWhere((file) => file.path != first.path);
      await second.setLastModified(DateTime.utc(2001));
      await cache.setMaxBytes(await first.length() + await second.length());
      await cache.write('/third', []);
      expect(await cache.read('/first'), isNull);
      expect(await cache.read('/second'), isNotNull);
      expect(await cache.read('/third'), isNotNull);
    });

    test('oversized snapshots do not evict smaller usable snapshots', () async {
      cache = PreviewSnapshotCache(directory: directory, maxBytes: 1024);
      await cache.write('/small', []);
      await cache.write('/large', [
        DetectionItem(
          filename: 'photo.jpg',
          path: '/large/photo.jpg',
          fileType: 'jpg',
          error: List.filled(2048, 'x').join(),
        ),
      ]);
      expect(await cache.read('/large'), isNull);
      expect(await cache.read('/small'), isNotNull);
    });

    test('unwritable cache does not interrupt scanning', () async {
      final blocked = File('${directory.path}/blocked');
      await blocked.writeAsString('not a directory');
      final unavailable = PreviewSnapshotCache(
        directory: Directory(blocked.path),
      );
      await unavailable.write('/camera', []);
      expect(await unavailable.read('/camera'), isNull);
    });

    test(
      'lowering the byte limit immediately keeps only recent fitting scans',
      () async {
        await cache.write('/first', []);
        final oldest = (await directory.list().toList())
            .whereType<File>()
            .single;
        await oldest.setLastModified(DateTime.utc(2000));
        await cache.write('/second', []);
        final files = (await directory.list().toList())
            .whereType<File>()
            .toList();
        final sizes = await Future.wait(files.map((file) => file.length()));
        final size = sizes.reduce((a, b) => a > b ? a : b);
        await cache.setMaxBytes(size);
        expect(await cache.read('/first'), isNull);
        expect(await cache.read('/second'), isNotNull);
        expect(
          (await directory.list().toList()).whereType<File>(),
          hasLength(1),
        );
      },
    );

    test(
      'disabling caching clears existing and queued writes until enabled again',
      () async {
        await cache.write('/old', []);
        final pending = cache.write('/queued', []);
        final disable = cache.setMaxBytes(0);
        final later = cache.write('/later', []);
        await Future.wait([pending, disable, later]);
        expect(cache.maxBytes, 0);
        expect(await cache.read('/old'), isNull);
        expect(await cache.read('/queued'), isNull);
        expect(await cache.read('/later'), isNull);
        expect(await directory.list().toList(), isEmpty);
        await cache.setMaxBytes(4096);
        await cache.write('/later', []);
        expect(await cache.read('/later'), isNotNull);
      },
    );

    test(
      'new limit applies to subsequent writes and increases allow larger scans',
      () async {
        await cache.setMaxBytes(1024);
        final large = DetectionItem(
          filename: 'photo.jpg',
          path: '/large/photo.jpg',
          fileType: 'jpg',
          error: List.filled(2048, 'x').join(),
        );
        await cache.write('/large', [large]);
        expect(await cache.read('/large'), isNull);
        await cache.setMaxBytes(4096);
        await cache.write('/large', [large]);
        expect(
          (await cache.read('/large'))!.items.single.filename,
          'photo.jpg',
        );
      },
    );
  });

  group('cached directory browsing', () {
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

    for (final limit in [0, 256]) {
      testWidgets('startup applies the saved $limit MB cache limit', (
        tester,
      ) async {
        final input = Directory('startup-test-input').absolute.path;
        final directory = (await tester.runAsync(
          () => Directory.systemTemp.createTemp('neri-limit-test-'),
        ))!;
        final cache = PreviewSnapshotCache(directory: directory);
        await tester.runAsync(
          () => cache.write('startup-test-input', [
            DetectionItem(
              filename: 'cached.jpg',
              path: '$input/cached.jpg',
              fileType: 'jpg',
            ),
          ]),
        );
        final backend = startup.StartupBackend(previewCache: cache);
        backend.savedSettings[previewCacheLimitSettingKey] = limit;
        try {
          await startup.mount(tester, backend);
          await tester.tap(find.text('预览').first);
          await tester.pump();
          await startup.settleStartup(tester);
          expect(cache.maxBytes, limit * previewCacheMegabyte);
          final screen = tester.widget<PreviewScreen>(
            find.byType(PreviewScreen),
          );
          if (limit == 0) {
            expect(screen.items, isEmpty);
            await startup.flushPreviewCache(tester, cache);
            expect(
              await tester.runAsync(() => directory.list().toList()),
              isEmpty,
            );
          } else {
            expect(screen.items.single.filename, 'cached.jpg');
            expect(screen.items.single.isCachedPreview, isTrue);
          }
          expect(tester.takeException(), isNull);
        } finally {
          await startup.cleanup(tester, backend);
          await tester.runAsync(() => directory.delete(recursive: true));
        }
      });
    }

    testWidgets(
      'cache settings save presets, custom sizes and disabling through the app',
      (tester) async {
        final backend = startup.StartupBackend();
        try {
          await startup.mount(tester, backend);
          await tester.tap(find.text('设置').first);
          await tester.pump();
          await startup.settleStartup(tester);
          await tester.tap(find.text('基础设置').first);
          await tester.pumpAndSettle();
          final selector = find.byKey(
            const ValueKey('preview-cache-limit-selector'),
          );
          await tester.ensureVisible(selector);
          await tester.pumpAndSettle();
          Future<void> choose(String label) async {
            await tester.tap(
              find.descendant(of: selector, matching: find.byType(TextButton)),
            );
            await tester.pumpAndSettle();
            final choice = find.widgetWithText(MenuItemButton, label);
            await tester.ensureVisible(choice);
            await tester.pumpAndSettle();
            await tester.tap(choice);
            await tester.pumpAndSettle();
          }

          Future<void> save() async {
            await tester.pump(const Duration(seconds: 1));
            await startup.settleStartup(tester);
            await startup.flushPreviewCache(tester, backend.previewCache);
            await tester.pump();
          }

          expect(
            find.descendant(of: selector, matching: find.text('512 MB')),
            findsOneWidget,
          );
          expect(backend.previewCache.maxBytes, 512 * previewCacheMegabyte);
          await choose('256 MB');
          await save();
          expect(backend.savedSettings[previewCacheLimitSettingKey], 256);
          expect(backend.previewCache.maxBytes, 256 * previewCacheMegabyte);
          await choose('自定义…');
          final field = find.byKey(const ValueKey('preview-cache-limit-input'));
          for (final invalid in ['-1', '16385', '1.5', '']) {
            await tester.enterText(field, invalid);
            await tester.pump();
            expect(
              tester
                  .widget<FilledButton>(find.widgetWithText(FilledButton, '应用'))
                  .onPressed,
              isNull,
            );
          }
          await tester.enterText(field, '37');
          await tester.pump();
          await tester.tap(find.widgetWithText(FilledButton, '应用'));
          await tester.pumpAndSettle();
          await save();
          expect(backend.savedSettings[previewCacheLimitSettingKey], 37);
          expect(backend.previewCache.maxBytes, 37 * previewCacheMegabyte);
          await choose('不保留');
          await save();
          expect(backend.savedSettings[previewCacheLimitSettingKey], 0);
          expect(backend.previewCache.maxBytes, 0);
          expect(tester.takeException(), isNull);
        } finally {
          await startup.cleanup(tester, backend);
        }
      },
    );

    for (final mode in ['all', 'child', 'child-only', 'removed-child']) {
      testWidgets(
        '$mode shows persisted cache before scans finish and then replaces stale files',
        (tester) async {
          final input = Directory('startup-test-input').absolute.path;
          final camera = '$input/camera-b';
          final sibling = '$input/camera-a';
          final cacheDirectory = await tester.runAsync(
            () => Directory.systemTemp.createTemp('neri-warm-cache-'),
          );
          final cache = PreviewSnapshotCache(directory: cacheDirectory!);
          final cached = DetectionItem(
            filename: 'removed.jpg',
            path: '$camera/removed.jpg',
            fileType: 'jpg',
          );
          await tester.runAsync(
            () => cache.write(
              mode == 'child-only' ? camera : 'startup-test-input',
              [cached],
              directories: [sibling, camera],
            ),
          );
          // A new cache instance must find results written by an earlier session.
          final restartedCache = PreviewSnapshotCache(
            directory: cacheDirectory,
          );
          final backend = startup.StartupBackend(previewCache: restartedCache)
            ..directories = mode == 'child-only' ? [sibling, camera] : null;
          final childResponse = Completer<http.Response>();
          backend.scopedPreviews[camera] = childResponse;
          http.Response media(String directory, String filename) =>
              http.Response(
                jsonEncode([
                  {
                    'filename': filename,
                    'path': '$directory/$filename',
                    'file_type': 'jpg',
                  },
                ]),
                200,
              );
          try {
            await startup.mount(
              tester,
              backend,
              preferences: {
                'last_input_path': 'startup-test-input',
                'last_browse_directory': jsonEncode({
                  'root': 'startup-test-input',
                  'path': mode == 'all' ? null : camera,
                }),
              },
            );
            await tester.tap(find.text('预览').first);
            await tester.pump();
            await startup.settleStartup(tester);
            var screen = tester.widget<PreviewScreen>(
              find.byType(PreviewScreen),
            );
            expect(
              Directory(screen.inputPath).absolute.path,
              mode == 'all' ? input : camera,
            );
            expect(screen.items.single.filename, 'removed.jpg');
            expect(screen.items.single.isCachedPreview, isTrue);
            expect(backend.preview.isCompleted, isFalse);
            expect(screen.loading, isTrue);

            if (mode == 'removed-child') {
              // A fresh index corrects a directory restored from an older cache.
              backend.directories = [sibling];
              screen.onRefresh();
              await tester.pump();
              await startup.settleStartup(tester);
              screen = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
              expect(Directory(screen.inputPath).absolute.path, input);
              childResponse.complete(
                http.Response('{"detail":"missing directory"}', 400),
              );
              await startup.settleStartup(tester);
              expect(find.textContaining('无法读取输入文件夹预览'), findsNothing);
            } else if (mode != 'all') {
              expect(backend.previewPaths, contains(camera));
              childResponse.complete(media(camera, 'new-child.jpg'));
              await startup.settleStartup(tester);
              screen = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
              expect(screen.items.single.filename, 'new-child.jpg');
              expect(screen.items.single.isCachedPreview, isFalse);
              expect(screen.loading, isFalse);
            }
            backend.preview.complete(
              http.Response(
                jsonEncode([
                  {
                    'filename': 'new-root.jpg',
                    'path': '$sibling/new-root.jpg',
                    'file_type': 'jpg',
                  },
                  if (mode != 'removed-child')
                    {
                      'filename': 'stale-child.jpg',
                      'path': '$camera/stale-child.jpg',
                      'file_type': 'jpg',
                    },
                ]),
                200,
              ),
            );
            await startup.settleStartup(tester);
            screen = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
            expect(screen.loading, isFalse);
            expect(screen.items.every((item) => !item.isCachedPreview), isTrue);
            expect(
              screen.items.map((item) => item.filename),
              mode == 'removed-child'
                  ? ['new-root.jpg']
                  : mode == 'all'
                  ? unorderedEquals(['new-root.jpg', 'stale-child.jpg'])
                  : ['new-child.jpg'],
            );
            await startup.flushPreviewCache(tester, restartedCache);
            final persisted = await tester.runAsync(() async {
              return PreviewSnapshotCache(
                directory: cacheDirectory,
              ).read('startup-test-input');
            });
            expect(
              persisted!.items.map((item) => item.filename),
              unorderedEquals([
                'new-root.jpg',
                if (mode != 'removed-child')
                  mode == 'all' ? 'stale-child.jpg' : 'new-child.jpg',
              ]),
            );
            expect(tester.takeException(), isNull);
          } finally {
            await startup.cleanup(tester, backend);
            await tester.runAsync(() => cacheDirectory.delete(recursive: true));
          }
        },
      );
    }

    testWidgets(
      'cached preview is marked provisional and blocks actions until refreshed',
      (tester) async {
        final input = Directory('startup-test-input').absolute.path;
        final cacheDirectory = await tester.runAsync(
          () => Directory.systemTemp.createTemp('neri-provisional-cache-'),
        );
        final cache = PreviewSnapshotCache(directory: cacheDirectory!);
        await tester.runAsync(
          () => cache.write(input, [
            DetectionItem(
              filename: 'stale.jpg',
              path: '$input/stale.jpg',
              fileType: 'jpg',
              species: ['旧种'],
              validated: true,
              reviewStatus: 'complete',
              detectionData: {'物种名称': '旧种'},
              detectionBoxes: [
                DetectionBox(
                  species: '旧种',
                  bbox: [0.1, 0.1, 0.4, 0.4],
                  observationId: 'old',
                ),
              ],
            ),
          ]),
        );
        final restartedCache = PreviewSnapshotCache(directory: cacheDirectory);
        final backend = startup.StartupBackend(previewCache: restartedCache);
        try {
          await startup.mount(
            tester,
            backend,
            preferences: {'last_input_path': 'startup-test-input'},
          );
          await tester.tap(find.text('预览').first);
          await tester.pump();
          await startup.settleStartup(tester);

          var screen = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
          expect(screen.items.single.isCachedPreview, isTrue);
          expect(screen.items.single.detectionBoxes, isEmpty);
          expect(screen.items.single.detectionData, isEmpty);
          expect(find.textContaining('临时快照'), findsWidgets);
          expect(find.byTooltip('临时快照，正在刷新'), findsWidgets);
          final detectButton = find.ancestor(
            of: find.text('检测当前图像'),
            matching: find.byType(FilledButton),
          );
          expect(tester.widget<FilledButton>(detectButton).onPressed, isNull);

          backend.previewMetadata = {
            'filename': 'stale.jpg',
            'path': '$input/stale.jpg',
            'file_type': 'jpg',
            'species': ['当前物种'],
            'validated': false,
            'detection_boxes': [
              {
                'species': '当前物种',
                'bbox': [0.1, 0.1, 0.4, 0.4],
                'confidence': 0.98,
              },
            ],
          };
          await screen.onLoadMetadata(screen.items.single);
          await tester.pump();
          screen = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
          expect(screen.readOnlyDetail!.detectionBoxes.single.species, '当前物种');
          expect(screen.items.single.isCachedPreview, isTrue);
          expect(screen.items.single.detectionBoxes, isEmpty);
          expect(tester.widget<FilledButton>(detectButton).onPressed, isNull);

          await tester.tap(find.text('校验').first);
          await tester.pump();
          await startup.settleStartup(tester);
          var validation = tester.widget<SpeciesValidationScreen>(
            find.byType(SpeciesValidationScreen),
          );
          expect(validation.items, isEmpty);
          expect(validation.loading, isTrue);
          expect(validation.interactionBlocked, isTrue);
          expect(backend.previewChangesBodies, isEmpty);
          expect(backend.submittedOptions, isEmpty);

          backend.preview.complete(
            http.Response(
              jsonEncode([
                {
                  'filename': 'fresh.jpg',
                  'path': '$input/fresh.jpg',
                  'file_type': 'jpg',
                  'species': ['新种'],
                  'confidence': 0.9,
                  'validated': true,
                  'review_status': 'complete',
                  'detection_data': {'物种名称': '新种', '物种数量': '1'},
                  'detection_boxes': [
                    {
                      'species': '新种',
                      'bbox': [0.2, 0.2, 0.8, 0.8],
                      'confidence': 0.9,
                      'observation_id': 'fresh-observation',
                    },
                  ],
                },
              ]),
              200,
              headers: const {
                'content-type': 'application/json; charset=utf-8',
              },
            ),
          );
          await startup.settleStartup(tester);
          validation = tester.widget<SpeciesValidationScreen>(
            find.byType(SpeciesValidationScreen),
          );
          expect(validation.items.single.isCachedPreview, isFalse);
          expect(validation.items.single.detectionBoxes, hasLength(1));
          expect(validation.items.single.detectionData['物种名称'], '新种');
          expect(validation.loading, isFalse);
          expect(validation.interactionBlocked, isFalse);

          await tester.tap(find.text('预览').first);
          await tester.pump();
          await startup.settleStartup(tester);
          screen = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
          expect(screen.items.single.isCachedPreview, isFalse);
          expect(screen.readOnlyDetail, isNull);
          expect(find.textContaining('临时快照'), findsNothing);
          expect(
            tester.widget<FilledButton>(detectButton).onPressed,
            isNotNull,
          );
          expect(tester.takeException(), isNull);
        } finally {
          await startup.cleanup(tester, backend);
          await tester.runAsync(() => cacheDirectory.delete(recursive: true));
        }
      },
    );

    testWidgets(
      'cached validation previews only the matching current photo while waiting',
      (tester) async {
        final input = Directory('startup-test-input').absolute.path;
        final cacheDirectory = await tester.runAsync(
          () => Directory.systemTemp.createTemp('neri-validation-preview-'),
        );
        final cache = PreviewSnapshotCache(directory: cacheDirectory!);
        final imagePath = '$input/camera/current.jpg';
        final otherPath = '$input/camera/other.jpg';
        await tester.runAsync(
          () => cache.write(input, [
            DetectionItem(
              filename: 'current.jpg',
              path: imagePath,
              fileType: 'jpg',
              species: ['缓存旧种'],
              detectionData: {'物种名称': '缓存旧种'},
              detectionBoxes: [
                DetectionBox(
                  species: '临时旧框',
                  bbox: [0.1, 0.1, 0.4, 0.4],
                ),
              ],
            ),
            DetectionItem(
              filename: 'other.jpg',
              path: otherPath,
              fileType: 'jpg',
              species: ['缓存旧种'],
            ),
          ]),
        );
        final backend = startup.StartupBackend(
          previewCache: PreviewSnapshotCache(directory: cacheDirectory),
        );
        try {
          await startup.mount(
            tester,
            backend,
            preferences: {'last_input_path': 'startup-test-input'},
          );
          await tester.tap(find.text('预览').first);
          await tester.pump();
          await startup.settleStartup(tester);

          var preview = tester.widget<PreviewScreen>(
            find.byType(PreviewScreen),
          );
          final imageIndex = preview.items.indexWhere(
            (item) => item.path == imagePath,
          );
          final otherIndex = preview.items.indexWhere(
            (item) => item.path == otherPath,
          );
          expect(imageIndex, isNonNegative);
          expect(otherIndex, isNonNegative);
          expect(preview.items.every((item) => item.isCachedPreview), isTrue);

          final previewRequestsBefore = backend.previewRequests;
          await tester.tap(find.text('校验').first);
          await tester.pump();
          await startup.settleStartup(tester);

          var validation = tester.widget<SpeciesValidationScreen>(
            find.byType(SpeciesValidationScreen),
          );
          expect(validation.items, isEmpty);
          expect(validation.loading, isTrue);
          expect(validation.interactionBlocked, isTrue);
          expect(find.byType(ValidationReadOnlyPreview), findsNothing);
          expect(find.text('正在读取待校验图像…'), findsOneWidget);
          expect(backend.previewRequests, previewRequestsBefore);

          await tester.tap(find.text('预览').first);
          await tester.pump();
          await startup.settleStartup(tester);
          preview = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
          preview.onSelected(imageIndex, preview.items[imageIndex]);
          await tester.pump();
          await startup.settleStartup(tester);

          backend.previewMetadata = {
            'filename': 'current.jpg',
            'path': imagePath,
            'file_type': 'jpg',
            'species': ['当前新种'],
            'detection_data': {'物种名称': '当前新种'},
            'detection_boxes': [
              {
                'species': '当前新框',
                'bbox': [0.2, 0.2, 0.6, 0.6],
                'confidence': 0.93,
              },
            ],
          };
          preview = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
          await preview.onLoadMetadata(preview.items[imageIndex]);
          await tester.pump();
          preview = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
          expect(preview.readOnlyDetail?.path, imagePath);
          expect(
            preview.readOnlyDetail!.detectionBoxes.single.species,
            '当前新框',
          );

          await tester.tap(find.text('校验').first);
          await tester.pump();
          await startup.settleStartup(tester);

          validation = tester.widget<SpeciesValidationScreen>(
            find.byType(SpeciesValidationScreen),
          );
          expect(validation.items, isEmpty);
          expect(validation.loading, isTrue);
          expect(validation.interactionBlocked, isTrue);
          expect(backend.previewRequests, previewRequestsBefore);
          final readOnlyPreview = tester.widget<ValidationReadOnlyPreview>(
            find.byType(ValidationReadOnlyPreview),
          );
          expect(readOnlyPreview.item.path, imagePath);
          expect(
            readOnlyPreview.item.detectionBoxes.single.species,
            '当前新框',
          );
          final readOnlyFinder = find.byKey(
            const ValueKey('validation-read-only-preview'),
          );
          expect(readOnlyFinder, findsOneWidget);
          expect(
            find.descendant(
              of: readOnlyFinder,
              matching: find.text('只读预览'),
            ),
            findsOneWidget,
          );
          expect(
            find.descendant(
              of: readOnlyFinder,
              matching: find.text('current.jpg'),
            ),
            findsOneWidget,
          );
          expect(
            find.descendant(
              of: readOnlyFinder,
              matching: find.text('正在加载待校验列表…'),
            ),
            findsOneWidget,
          );
          final previewImage = find.descendant(
            of: readOnlyFinder,
            matching: find.byType(Image),
          );
          expect(previewImage, findsOneWidget);
          expect(tester.widget<Image>(previewImage).fit, BoxFit.contain);
          final frameSize = tester.getSize(
            find.byKey(const ValueKey('validation-read-only-preview-frame')),
          );
          expect(frameSize.width, lessThanOrEqualTo(320));
          expect(frameSize.height, lessThanOrEqualTo(180));
          expect(find.byType(DetectionImageViewport), findsNothing);
          expect(find.byType(ValidationVideoPlayer), findsNothing);
          expect(find.textContaining('临时旧框'), findsNothing);
          expect(find.textContaining('当前新框'), findsNothing);
          expect(find.textContaining('缓存旧种'), findsNothing);

          await tester.tap(find.text('预览').first);
          await tester.pump();
          await startup.settleStartup(tester);
          preview = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
          preview.onSelected(otherIndex, preview.items[otherIndex]);
          await tester.pump();
          await startup.settleStartup(tester);
          await tester.tap(find.text('校验').first);
          await tester.pump();
          await startup.settleStartup(tester);

          validation = tester.widget<SpeciesValidationScreen>(
            find.byType(SpeciesValidationScreen),
          );
          expect(validation.items, isEmpty);
          expect(validation.loading, isTrue);
          expect(validation.interactionBlocked, isTrue);
          expect(find.byType(ValidationReadOnlyPreview), findsNothing);
          expect(readOnlyFinder, findsNothing);
          expect(find.text('current.jpg'), findsNothing);
          expect(find.text('正在读取待校验图像…'), findsOneWidget);
          expect(find.byType(ValidationVideoPlayer), findsNothing);
          expect(backend.previewRequests, previewRequestsBefore);

          backend.preview.complete(
            http.Response(
              jsonEncode([
                {
                  'filename': 'fresh.jpg',
                  'path': '$input/camera/fresh.jpg',
                  'file_type': 'jpg',
                  'species': ['新种'],
                },
              ]),
              200,
              headers: const {
                'content-type': 'application/json; charset=utf-8',
              },
            ),
          );
          await startup.settleStartup(tester);
          validation = tester.widget<SpeciesValidationScreen>(
            find.byType(SpeciesValidationScreen),
          );
          expect(validation.items.single.filename, 'fresh.jpg');
          expect(validation.items.single.isCachedPreview, isFalse);
          expect(validation.loading, isFalse);
          expect(validation.interactionBlocked, isFalse);
          expect(find.byType(ValidationReadOnlyPreview), findsNothing);
          expect(readOnlyFinder, findsNothing);
          expect(tester.takeException(), isNull);
        } finally {
          await startup.cleanup(tester, backend);
          await tester.runAsync(() => cacheDirectory.delete(recursive: true));
        }
      },
    );

    testWidgets('validation read-only preview never mounts video playback', (
      tester,
    ) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: ValidationReadOnlyPreview(
              item: DetectionItem(
                filename: 'clip.mp4',
                path: '/camera/clip.mp4',
                fileType: 'mp4',
              ),
            ),
          ),
        ),
      );
      expect(
        find.byKey(const ValueKey('validation-read-only-preview')),
        findsNothing,
      );
      expect(find.byType(ValidationVideoPlayer), findsNothing);
      expect(tester.takeException(), isNull);
    });

    testWidgets(
      'mixed directories keep refreshed camera validation available while siblings stay cached',
      (tester) async {
        final input = Directory('startup-test-input').absolute.path;
        final cameraA = '$input/camera-a';
        final cameraB = '$input/camera-b';
        final cacheDirectory = await tester.runAsync(
          () => Directory.systemTemp.createTemp('neri-mixed-cache-'),
        );
        final cache = PreviewSnapshotCache(directory: cacheDirectory!);
        await tester.runAsync(
          () => cache.write(
            input,
            [
              DetectionItem(
                filename: 'a-stale.jpg',
                path: '$cameraA/a-stale.jpg',
                fileType: 'jpg',
              ),
              DetectionItem(
                filename: 'b-stale.jpg',
                path: '$cameraB/b-stale.jpg',
                fileType: 'jpg',
              ),
            ],
            directories: [cameraA, cameraB],
          ),
        );
        final backend = startup.StartupBackend(
          previewCache: PreviewSnapshotCache(directory: cacheDirectory),
        );
        final cameraAResponse = Completer<http.Response>();
        final cameraBResponse = Completer<http.Response>();
        backend.scopedPreviews[cameraA] = cameraAResponse;
        backend.scopedPreviews[cameraB] = cameraBResponse;
        http.Response media(String directory, String filename) => http.Response(
          jsonEncode([
            {
              'filename': filename,
              'path': '$directory/$filename',
              'file_type': 'jpg',
              'species': ['新种'],
              'detection_boxes': [
                {
                  'species': '新种',
                  'bbox': [0.2, 0.2, 0.8, 0.8],
                  'observation_id': filename,
                },
              ],
            },
          ]),
          200,
          headers: const {'content-type': 'application/json; charset=utf-8'},
        );
        try {
          await startup.mount(
            tester,
            backend,
            preferences: {'last_input_path': 'startup-test-input'},
          );
          await tester.tap(find.text('预览').first);
          await tester.pump();
          await startup.settleStartup(tester);
          Future<void> chooseDirectory(String label) async {
            await tester.tap(
              find.byKey(const ValueKey('directory-scope-selector')),
            );
            await tester.pump();
            await tester.pump(const Duration(milliseconds: 350));
            await tester.tap(find.text(label).last);
            await tester.pump();
            await tester.pump(const Duration(milliseconds: 350));
            await startup.settleStartup(tester);
          }

          await chooseDirectory('camera-a');
          cameraAResponse.complete(media(cameraA, 'a-fresh.jpg'));
          await startup.settleStartup(tester);
          await tester.tap(find.text('校验').first);
          await tester.pump();
          await startup.settleStartup(tester);
          var validation = tester.widget<SpeciesValidationScreen>(
            find.byType(SpeciesValidationScreen),
          );
          expect(validation.items.single.filename, 'a-fresh.jpg');
          expect(validation.items.single.isCachedPreview, isFalse);
          expect(validation.loading, isFalse);
          expect(validation.interactionBlocked, isFalse);

          await tester.tap(find.text('预览').first);
          await tester.pump();
          await startup.settleStartup(tester);
          await chooseDirectory('camera-b');
          final preview = tester.widget<PreviewScreen>(
            find.byType(PreviewScreen),
          );
          final cameraBRefresh = preview.onRefresh();
          unawaited(cameraBRefresh);
          await tester.pump();
          await startup.settleStartup(tester);
          await tester.tap(find.text('校验').first);
          await tester.pump();
          await startup.settleStartup(tester);
          validation = tester.widget<SpeciesValidationScreen>(
            find.byType(SpeciesValidationScreen),
          );
          expect(validation.items, isEmpty);
          expect(validation.loading, isTrue);
          expect(validation.interactionBlocked, isTrue);

          cameraBResponse.complete(media(cameraB, 'b-fresh.jpg'));
          await startup.settleStartup(tester);
          await cameraBRefresh;
          validation = tester.widget<SpeciesValidationScreen>(
            find.byType(SpeciesValidationScreen),
          );
          expect(validation.items.single.filename, 'b-fresh.jpg');
          expect(validation.items.single.isCachedPreview, isFalse);
          expect(validation.loading, isFalse);
          expect(validation.interactionBlocked, isFalse);
          expect(tester.takeException(), isNull);
        } finally {
          await startup.cleanup(tester, backend);
          await tester.runAsync(() => cacheDirectory.delete(recursive: true));
        }
      },
    );

    testWidgets(
      'failed cached refresh shows retry state without unlocking validation',
      (tester) async {
        final input = Directory('startup-test-input').absolute.path;
        final cacheDirectory = await tester.runAsync(
          () => Directory.systemTemp.createTemp('neri-failed-cache-'),
        );
        final cache = PreviewSnapshotCache(directory: cacheDirectory!);
        await tester.runAsync(
          () => cache.write(input, [
            DetectionItem(
              filename: 'stale.jpg',
              path: '$input/stale.jpg',
              fileType: 'jpg',
              species: ['旧种'],
              detectionBoxes: [
                DetectionBox(species: '旧种', bbox: [0.1, 0.1, 0.4, 0.4]),
              ],
            ),
          ]),
        );
        final backend = startup.StartupBackend(
          previewCache: PreviewSnapshotCache(directory: cacheDirectory),
        );
        try {
          await startup.mount(
            tester,
            backend,
            preferences: {'last_input_path': 'startup-test-input'},
          );
          await tester.tap(find.text('预览').first);
          await tester.pump();
          await startup.settleStartup(tester);
          backend.preview.complete(
            http.Response('{"detail":"temporary failure"}', 503),
          );
          await startup.settleStartup(tester);

          final screen = tester.widget<PreviewScreen>(
            find.byType(PreviewScreen),
          );
          expect(screen.items.single.isCachedPreview, isTrue);
          expect(screen.loading, isFalse);
          expect(screen.loadFailed, isTrue);
          expect(find.textContaining('刷新失败'), findsWidgets);
          expect(find.text('重试刷新'), findsOneWidget);
          final detectButton = find.ancestor(
            of: find.text('检测当前图像'),
            matching: find.byType(FilledButton),
          );
          expect(tester.widget<FilledButton>(detectButton).onPressed, isNull);

          await tester.tap(find.text('校验').first);
          await tester.pump();
          await startup.settleStartup(tester);
          expect(find.byType(SpeciesValidationScreen), findsNothing);
          expect(find.textContaining('暂不可校验'), findsOneWidget);
          expect(find.text('重新获取'), findsOneWidget);

          backend.refreshedPreview = Completer<http.Response>();
          await tester.tap(find.text('重新获取'));
          await tester.pump();
          await startup.settleStartup(tester);
          final retrying = tester.widget<SpeciesValidationScreen>(
            find.byType(SpeciesValidationScreen),
          );
          expect(retrying.items, isEmpty);
          expect(retrying.loading, isTrue);
          expect(retrying.interactionBlocked, isTrue);

          backend.refreshedPreview!.complete(
            http.Response(
              jsonEncode([
                {
                  'filename': 'fresh.jpg',
                  'path': '$input/fresh.jpg',
                  'file_type': 'jpg',
                  'species': ['新种'],
                },
              ]),
              200,
              headers: const {
                'content-type': 'application/json; charset=utf-8',
              },
            ),
          );
          await startup.settleStartup(tester);
          final refreshed = tester.widget<SpeciesValidationScreen>(
            find.byType(SpeciesValidationScreen),
          );
          expect(refreshed.items.single.filename, 'fresh.jpg');
          expect(refreshed.items.single.isCachedPreview, isFalse);
          expect(refreshed.loading, isFalse);
          expect(refreshed.interactionBlocked, isFalse);
          expect(tester.takeException(), isNull);
        } finally {
          await startup.cleanup(tester, backend);
          await tester.runAsync(() => cacheDirectory.delete(recursive: true));
        }
      },
    );

    testWidgets('a late cache read cannot replace a fresh scan', (
      tester,
    ) async {
      final input = Directory('startup-test-input').absolute.path;
      final cache = _DelayedCache();
      final backend = startup.StartupBackend(previewCache: cache);
      backend.preview.complete(
        http.Response(
          jsonEncode([
            {
              'filename': 'fresh.jpg',
              'path': '$input/fresh.jpg',
              'file_type': 'jpg',
            },
          ]),
          200,
        ),
      );
      try {
        await startup.mount(tester, backend);
        await tester.tap(find.text('预览').first);
        await tester.pump();
        await startup.settleStartup(tester);
        cache.pending.complete(
          PreviewSnapshot([
            DetectionItem(
              filename: 'stale.jpg',
              path: '$input/stale.jpg',
              fileType: 'jpg',
              isCachedPreview: true,
            ),
          ], const []),
        );
        await startup.settleStartup(tester);
        final screen = tester.widget<PreviewScreen>(find.byType(PreviewScreen));
        expect(screen.items.single.filename, 'fresh.jpg');
        expect(screen.items.single.isCachedPreview, isFalse);
        expect(tester.takeException(), isNull);
      } finally {
        if (!cache.pending.isCompleted) cache.pending.complete(null);
        await startup.cleanup(tester, backend);
      }
    });
  });
}
