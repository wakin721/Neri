import 'dart:async';
import 'dart:io';

import 'package:neri_flutter/src/widgets/app_menu_style.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:neri_flutter/src/api_client.dart';
import 'package:neri_flutter/src/model_sync_controller.dart';
import 'package:neri_flutter/src/models/model_sync_status.dart';
import 'package:neri_flutter/src/models/settings.dart';
import 'package:neri_flutter/src/screens/start_screen.dart';

// Flutter's widget binding returns a synthetic HTTP 400 for all requests.
// Use the real Dart transport only for the ephemeral loopback server below.
class _LoopbackHttpOverrides extends HttpOverrides {}

void main() {
  test(
    'real socket closed before response headers recovers on the next GET',
    () async {
      final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      addTearDown(() => server.close(force: true));
      var calls = 0;
      server.listen((request) async {
        expect(request.method, 'GET');
        expect(request.uri.path, '/api/model-sync/status');
        calls++;
        if (calls == 2) {
          final socket = await request.response.detachSocket(
            writeHeaders: false,
          );
          socket.destroy();
          return;
        }
        request.response.write(
          calls == 1
              ? '{"state":"downloading","run_id":"real"}'
              : '{"state":"completed","run_id":"real"}',
        );
        await request.response.close();
      });
      final client = HttpOverrides.runWithHttpOverrides(
        () => NeriApiClient(baseUrl: 'http://127.0.0.1:${server.port}'),
        _LoopbackHttpOverrides(),
      );
      addTearDown(client.close);
      final done = Completer<void>();
      final controller = ModelSyncController(
        client,
        pollInterval: const Duration(milliseconds: 30),
        onCatalogChanged: () async => done.complete(),
      );
      addTearDown(controller.dispose);
      await controller.refreshStatus();
      await done.future.timeout(const Duration(seconds: 5));
      expect(calls, 3);
      expect(controller.warning, isNull);
      expect(controller.status?.state, 'completed');
    },
  );

  testWidgets('a late startup read cannot overwrite a manual retry', (
    tester,
  ) async {
    final lateResponse = Completer<http.Response>();
    var reads = 0;
    var posts = 0;
    final client = NeriApiClient(
      httpClient: MockClient((request) async {
        if (request.method == 'POST') {
          posts++;
          return http.Response('{"state":"completed","run_id":"new"}', 200);
        }
        if (++reads == 1) throw http.ClientException('offline');
        return lateResponse.future;
      }),
    );
    addTearDown(client.close);
    final controller = ModelSyncController(
      client,
      onCatalogChanged: () async {},
    );
    addTearDown(controller.dispose);
    await controller.refreshStatus();
    await tester.pump(controller.pollInterval);
    expect(reads, 2);
    await controller.runNow();
    lateResponse.complete(
      http.Response('{"state":"checking","run_id":"old"}', 200),
    );
    await tester.pump(const Duration(seconds: 6));
    expect(controller.status?.runId, 'new');
    expect(reads, 2);
    expect(posts, 1);
  });

  testWidgets(
    'a broken status socket preserves progress and never restarts sync',
    (tester) async {
      final calls = <String>[];
      var refreshes = 0;
      final client = NeriApiClient(
        httpClient: MockClient((request) async {
          calls.add('${request.method} ${request.url.path}');
          if (calls.length == 1) {
            return http.Response('{"state":"checking","run_id":"job"}', 202);
          }
          if (calls.length == 2) {
            return http.Response(
              '{"state":"downloading","run_id":"job","received_bytes":5,"total_bytes":10}',
              200,
            );
          }
          if (calls.length == 3) {
            throw http.ClientException(
              'Connection closed before full header was received',
              request.url,
            );
          }
          return http.Response('{"state":"completed","run_id":"job"}', 200);
        }),
      );
      addTearDown(client.close);
      final controller = ModelSyncController(
        client,
        onCatalogChanged: () async => refreshes++,
      );
      addTearDown(controller.dispose);
      await controller.runNow();
      await tester.pump(controller.pollInterval);
      final active = controller.status;
      expect(active?.progress, 0.5);
      await tester.pump(controller.pollInterval);
      expect(controller.status, same(active));
      expect(controller.warning, isNull);
      expect(tester.takeException(), isNull);
      await tester.pump(controller.pollInterval);
      await tester.pump(const Duration(seconds: 10));
      expect(controller.status?.state, 'completed');
      expect(refreshes, 1);
      expect(calls, [
        'POST /api/model-sync/run',
        'GET /api/model-sync/status',
        'GET /api/model-sync/status',
        'GET /api/model-sync/status',
      ]);
    },
  );

  testWidgets(
    'a stalled read times out and a late response cannot rewind status',
    (tester) async {
      final pending = Completer<http.Response>();
      var reads = 0;
      var refreshed = 0;
      final client = NeriApiClient(
        httpClient: MockClient((request) async {
          if (++reads == 1) return pending.future;
          return http.Response('{"state":"completed","run_id":"startup"}', 200);
        }),
      );
      addTearDown(client.close);
      final controller = ModelSyncController(
        client,
        onCatalogChanged: () async => refreshed++,
      );
      addTearDown(controller.dispose);
      final first = controller.refreshStatus();
      await tester.pump(const Duration(seconds: 4));
      await controller.refreshStatus();
      expect(reads, 1);
      await tester.pump(const Duration(seconds: 1));
      await first;
      expect(controller.warning, isNull);
      await tester.pump(controller.pollInterval);
      pending.complete(http.Response('{"state":"checking"}', 200));
      await tester.pump(const Duration(seconds: 6));
      expect(controller.status?.state, 'completed');
      expect(reads, 2);
      expect(refreshed, 1);
    },
  );

  testWidgets('disposing during a broken read never schedules more requests', (
    tester,
  ) async {
    final pending = Completer<http.Response>();
    var reads = 0;
    final client = NeriApiClient(
      httpClient: MockClient((request) async {
        reads++;
        return pending.future;
      }),
    );
    addTearDown(client.close);
    final controller = ModelSyncController(
      client,
      onCatalogChanged: () async {},
    );
    final first = controller.refreshStatus();
    await tester.pump();
    controller.dispose();
    pending.completeError(http.ClientException('closed'));
    await first;
    await tester.pump(const Duration(seconds: 10));
    expect(reads, 1);
    expect(tester.takeException(), isNull);
  });

  testWidgets('a catalog error does not start another sync or status loop', (
    tester,
  ) async {
    var reads = 0;
    final client = NeriApiClient(
      httpClient: MockClient((request) async {
        if (++reads == 1) return http.Response('{"state":"checking"}', 200);
        return http.Response('{"state":"completed"}', 200);
      }),
    );
    addTearDown(client.close);
    final controller = ModelSyncController(
      client,
      onCatalogChanged: () async => throw http.ClientException('catalog'),
    );
    addTearDown(controller.dispose);
    await controller.refreshStatus();
    await tester.pump(controller.pollInterval);
    await tester.pump(const Duration(seconds: 6));
    expect(controller.warning, contains('模型列表刷新失败'));
    expect(controller.status?.state, 'completed');
    expect(reads, 2);
    expect(tester.takeException(), isNull);
  });

  test('model metadata exposes user and NeriCloud source labels', () {
    const user = ModelInfo(
      name: 'bird.pt',
      path: r'C:\Neri\res\model\detect\user\bird.pt',
      source: 'user',
      kind: 'detect',
    );
    const synced = ModelInfo(
      name: 'bird.pt',
      path: r'C:\Neri\res\model\detect\sync\bird.pt',
      source: 'sync',
      kind: 'detect',
    );

    expect(user.sourceLabel, '用户模型');
    expect(user.displayName, '用户模型 / bird.pt');
    expect(synced.sourceLabel, 'NeriCloud');
    expect(synced.displayName, 'NeriCloud / bird.pt');
    expect(user.path, isNot(synced.path));
  });

  test('settings JSON defaults to lowercase canonical model roots', () {
    final settings = NeriSettings.fromJson(const <String, dynamic>{});
    expect(settings.modelDirectory, 'res/model/detect');
    expect(settings.classificationModelDirectory, 'res/model/cls');
  });

  test('model sync status parses active download progress', () {
    final status = ModelSyncStatus.fromJson(<String, dynamic>{
      'state': 'downloading',
      'run_id': 'abc',
      'current_file': 'detect/bird.pt',
      'total_files': 3,
      'completed_files': 1,
      'received_bytes': 25,
      'total_bytes': 100,
      'last_successful_sync': '2026-09-07T01:00:00+00:00',
      'manifest_id': 'a' * 64,
      'error': null,
      'cloud_detect_count': 4,
      'cloud_cls_count': 2,
    });

    expect(status.isActive, isTrue);
    expect(status.progress, 0.25);
    expect(status.currentFile, 'detect/bird.pt');
    expect(status.cloudDetectCount, 4);
    expect(status.cloudClsCount, 2);
  });

  test('model sync API reads status and starts a manual run', () async {
    final requests = <http.Request>[];
    final client = NeriApiClient(
      httpClient: MockClient((request) async {
        requests.add(request);
        return http.Response(
          '{"state":"checking","run_id":"run-1","total_files":2,'
          '"completed_files":0,"received_bytes":0,'
          '"cloud_detect_count":1,"cloud_cls_count":1}',
          request.method == 'GET' || request.method == 'POST' ? 200 : 405,
          headers: const {'content-type': 'application/json'},
        );
      }),
    );

    final status = await client.fetchModelSyncStatus();
    final started = await client.runModelSync();

    expect(status.state, 'checking');
    expect(started.runId, 'run-1');
    expect(requests.map((request) => request.method), <String>['GET', 'POST']);
    expect(requests.map((request) => request.url.path), <String>[
      '/api/model-sync/status',
      '/api/model-sync/run',
    ]);
  });

  testWidgets('duplicate model filenames show user and NeriCloud sources', (
    tester,
  ) async {
    final inputController = TextEditingController();
    addTearDown(inputController.dispose);

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: StartScreen(
            settings: const NeriSettings(
              appTitle: 'Neri',
              appVersion: 'test',
              supportedImageExtensions: <String>['.jpg'],
              supportedVideoExtensions: <String>[],
              modelDirectory: 'res/model/detect',
              classificationModelDirectory: 'res/model/cls',
              availableModels: <ModelInfo>[
                ModelInfo(
                  name: 'bird.pt',
                  path: r'C:\Neri\res\model\detect\user\bird.pt',
                  source: 'user',
                  kind: 'detect',
                ),
                ModelInfo(
                  name: 'bird.pt',
                  path: r'C:\Neri\res\model\detect\sync\bird.pt',
                  source: 'sync',
                  kind: 'detect',
                ),
              ],
              availableClassificationModels: <ModelInfo>[],
              speciesTypes: <String, String>{},
              settings: <String, dynamic>{},
              gpuAvailable: false,
              missingYoloDependencies: <String>[],
            ),
            inputController: inputController,
            selectedModelPath: '',
            onModelChanged: (_) {},
            selectedClassificationModelPath: '',
            onClassificationModelChanged: (_) {},
            videoMode: 'fast',
            onVideoModeChanged: (_) {},
            vidStride: 3,
            onVidStrideChanged: (_) {},
            useFp16: false,
            onUseFp16Changed: (_) {},
            confidence: 0.25,
            onConfidenceChanged: (_) {},
            iou: 0.45,
            onIouChanged: (_) {},
            submitting: false,
            onCreateJob: () {},
            onCancelJob: (_) {},
            onResumeJob: (_) {},
            onDeleteJob: (_) {},
            onClearJobs: () {},
            pendingStartJobIds: const <String>{},
            pendingStopJobIds: const <String>{},
            jobs: const [],
          ),
        ),
      ),
    );

    final modelMenu = tester
        .widgetList<AppFormMenu<String>>(find.byType(AppFormMenu<String>))
        .first;
    final entries = modelMenu.options;
    final labels = entries.map((entry) => entry.label);
    expect(
      labels,
      containsAllInOrder(<String>['用户模型', 'bird.pt', 'NeriCloud', 'bird.pt']),
    );
    expect(
      entries.singleWhere((entry) => entry.label == '用户模型').enabled,
      isFalse,
    );
    expect(
      entries.singleWhere((entry) => entry.label == 'NeriCloud').enabled,
      isFalse,
    );
  });

  testWidgets(
    'sync controller refreshes catalog once when active run finishes',
    (tester) async {
      var statusReads = 0;
      var catalogRefreshes = 0;
      final client = NeriApiClient(
        httpClient: MockClient((request) async {
          if (request.method == 'POST') {
            return http.Response('{"state":"checking","run_id":"run-1"}', 202);
          }
          statusReads++;
          if (statusReads == 1) {
            return http.Response(
              '{"state":"downloading","run_id":"run-1",'
              '"current_file":"detect/bird.pt","received_bytes":5,'
              '"total_bytes":10}',
              200,
            );
          }
          return http.Response(
            '{"state":"completed","run_id":"run-1",'
            '"received_bytes":10,"total_bytes":10}',
            200,
          );
        }),
      );
      final controller = ModelSyncController(
        client,
        pollInterval: const Duration(milliseconds: 10),
        onCatalogChanged: () async => catalogRefreshes++,
      );
      addTearDown(controller.dispose);

      await controller.runNow();
      await tester.pump(const Duration(milliseconds: 15));
      await tester.pump(const Duration(milliseconds: 15));
      await tester.pump(const Duration(milliseconds: 15));

      expect(controller.status?.state, 'completed');
      expect(catalogRefreshes, 1);
      expect(statusReads, greaterThanOrEqualTo(2));
    },
  );
}
