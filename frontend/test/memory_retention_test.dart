import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:neri_flutter/src/api_client.dart';
import 'package:neri_flutter/src/local_maintenance_status.dart';
import 'package:neri_flutter/src/main_window.dart';
import 'package:neri_flutter/src/models/theme_settings.dart';
import 'package:neri_flutter/src/privacy/privacy_status.dart';
import 'package:neri_flutter/src/utils/preview_snapshot_cache.dart';
import 'package:shared_preferences/shared_preferences.dart';

class _RetentionBackend {
  late final cacheDirectory = Directory.systemTemp.createTempSync(
    'neri-retention-test-',
  );
  late final previewCache = PreviewSnapshotCache(directory: cacheDirectory);
  final details = <String>[];
  int previewRequests = 0;

  Map<String, dynamic> _job(String id) => {
    'id': id,
    'input_dir': 'photos',
    'state': id == 'running' ? 'running' : 'completed',
    'processed': id == 'running' ? 1 : 10,
    'total': 10,
    'created_at': id == 'running' ? '2026-01-02' : '2026-01-01',
    'updated_at': id == 'running' ? '2026-01-02' : '2026-01-01',
    'message': id == 'running' ? '运行中' : '已完成',
  };

  late final api = NeriApiClient(
    httpClient: MockClient((request) async {
      final path = request.url.path;
      if (path == '/api/health') return http.Response('{}', 200);
      if (path == '/api/privacy') {
        return http.Response(
          jsonEncode({
            'agreement_version': privacyAgreementVersion,
            'agreement_accepted': true,
            'participation_decided': true,
          }),
          200,
          headers: const {'content-type': 'application/json; charset=utf-8'},
        );
      }
      if (path == '/api/settings') {
        return http.Response(
          jsonEncode({
            'settings': const <String, dynamic>{},
            'gpu_probe_fresh': true,
            'gpu_available': false,
            'pytorch_available': false,
            'available_models': const <dynamic>[],
            'available_classification_models': const <dynamic>[],
          }),
          200,
          headers: const {'content-type': 'application/json; charset=utf-8'},
        );
      }
      if (path == '/api/jobs') {
        return http.Response(
          jsonEncode([_job('history'), _job('running')]),
          200,
          headers: const {'content-type': 'application/json; charset=utf-8'},
        );
      }
      if (path.startsWith('/api/jobs/')) {
        final id = path.split('/').last;
        details.add(id);
        return http.Response(
          jsonEncode({
            ..._job(id),
            'results': [
              {
                'filename': 'a.jpg',
                'path': 'photos/a.jpg',
                'file_type': 'jpg',
              },
            ],
          }),
          200,
          headers: const {'content-type': 'application/json; charset=utf-8'},
        );
      }
      if (path == '/api/preview') {
        previewRequests++;
        return http.Response(
          jsonEncode([
            {'filename': 'a.jpg', 'path': 'photos/a.jpg', 'file_type': 'jpg'},
          ]),
          200,
          headers: const {'content-type': 'application/json; charset=utf-8'},
        );
      }
      if (path == '/api/preview/directories') {
        return http.Response('[]', 200);
      }
      return http.Response('{}', 503);
    }),
  );
}

Future<void> _settle(WidgetTester tester) async {
  for (var i = 0; i < 12; i++) {
    await tester.runAsync(
      () => Future<void>.delayed(const Duration(milliseconds: 10)),
    );
    await tester.pump(const Duration(milliseconds: 1));
  }
}

void main() {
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

  testWidgets(
    'non-empty input path skips completed history details and evicts on collapse',
    (tester) async {
      final backend = _RetentionBackend();
      addTearDown(() async {
        if (backend.cacheDirectory.existsSync()) {
          backend.cacheDirectory.deleteSync(recursive: true);
        }
      });
      SharedPreferences.setMockInitialValues({
        'last_input_path': 'photos',
        'onboarding_seen': true,
      });
      tester.view.physicalSize = const Size(1400, 1100);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      await tester.pumpWidget(
        MaterialApp(
          home: MainWindow(
            apiClient: backend.api,
            themeNotifier: ValueNotifier(const ThemeSettings()),
            previewCache: backend.previewCache,
            maintenanceStatusStore: LocalMaintenanceStatusStore(
              logsDirectory: backend.cacheDirectory,
            ),
          ),
        ),
      );
      await _settle(tester);

      // Opening Preview & Validation with an active inputPath fetches only the
      // running job's details, never completed historical tasks.
      await tester.tap(find.text('预览').first);
      await tester.pump();
      await _settle(tester);
      expect(backend.details, isNot(contains('history')));
      expect(backend.details, contains('running'));

      await tester.tap(find.text('校验').first);
      await tester.pump();
      await _settle(tester);
      expect(backend.details, isNot(contains('history')));

      // Expanding a historical job on the start page fetches its details;
      // collapsing evicts them so re-expanding refetches from the backend.
      await tester.tap(find.text('开始').first);
      await tester.pump();
      await _settle(tester);

      final historyButton = find.byTooltip('任务历史');
      await tester.ensureVisible(historyButton);
      await tester.pump();
      await tester.tap(historyButton);
      await tester.pump(const Duration(milliseconds: 300));
      await _settle(tester);

      final tiles = find.byType(ExpansionTile);
      expect(tiles, findsWidgets);
      final historyTile = find.ancestor(
        of: find.text('已完成'),
        matching: find.byType(ExpansionTile),
      );
      await tester.tap(historyTile);
      await _settle(tester);
      expect(backend.details.where((id) => id == 'history').length, 1);

      await tester.tap(historyTile);
      await _settle(tester);

      await tester.tap(historyTile);
      await _settle(tester);
      expect(backend.details.where((id) => id == 'history').length, 2);

      await tester.pumpWidget(const SizedBox.shrink());
      await tester.pump(const Duration(seconds: 1));
    },
  );
}
