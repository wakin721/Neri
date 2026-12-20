import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:neri_flutter/src/api_client.dart';
import 'package:neri_flutter/src/models/settings.dart';
import 'package:neri_flutter/src/models/theme_settings.dart';
import 'package:neri_flutter/src/privacy/privacy_status.dart';
import 'package:neri_flutter/src/privacy/training_upload_diagnostics.dart';
import 'package:neri_flutter/src/screens/settings_screen.dart';

Map<String, dynamic> diagnostics({bool enabled = true, int uploaded = 4}) => {
  'status': {
    'agreement_version': privacyAgreementVersion,
    'agreement_accepted': true,
    'participation_decided': true,
    'training_enabled': enabled,
    'device_id': '0123456789abcdef0123456789abcdef',
    'stats': {
      'pending': 2,
      'uploading': 1,
      'uploaded': uploaded,
      'failed': 0,
      'skipped': 3,
    },
  },
  'worker_running': true,
  'debounce_seconds': 17,
  'poll_seconds': 2,
  'request_timeout_seconds': 91,
  'retry_initial_seconds': 30,
  'retry_max_seconds': 3600,
  'default_chunk_bytes': 5242880,
  'max_empty_per_folder': 3,
  'max_image_edge': 2048,
  'jpeg_quality': 82,
  'max_image_bytes': 16777216,
  'image_suffixes': ['.jpg', '.png'],
  // Even unexpected fields must not reach the UI or clipboard.
  'broker_url': 'https://private.example/secret-destination',
};

void main() {
  test(
    'upload privacy diagnostics report required processing and missing dependencies',
    () {
      final data = diagnostics();
      data['privacy_blurring'] = {
        'required': true,
        'model': 'yolo26n_w8a32.tflite',
        'runtime': 'LiteRT',
        'requires_pytorch': false,
        'dependencies_available': false,
        'model_cached': false,
      };
      final missing = TrainingUploadDiagnostics.fromJson(data);
      expect(
        missing.copyText,
        contains('设备匿名 ID：0123456789abcdef0123456789abcdef'),
      );
      expect(missing.copyText, contains('完成前不会上传照片'));
      expect(missing.copyText, contains('无需安装 PyTorch'));
      expect(missing.copyText, contains('首次处理时从 Ultralytics 官方 GitHub 下载'));
      (data['privacy_blurring']
              as Map<String, dynamic>)['dependencies_available'] =
          true;
      final ready = TrainingUploadDiagnostics.fromJson(data);
      expect(ready.copyText, contains('打码失败不上传'));
      expect(ready.copyText, contains('自动检测仍可能漏检'));
      data.remove('privacy_blurring');
      expect(
        TrainingUploadDiagnostics.fromJson(data).copyText,
        contains('服务未确认强制打码状态'),
      );
    },
  );
  Future<void> openDebug(
    WidgetTester tester,
    NeriApiClient client, {
    bool openUpload = true,
  }) async {
    tester.view.physicalSize = const Size(1100, 850);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    final theme = ValueNotifier(const ThemeSettings());
    addTearDown(theme.dispose);
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: SettingsScreen(
            settings: NeriSettings.fromJson({
              'settings': {'debug_mode': true},
            }),
            autoGroupInferredBurstSize: null,
            apiClient: client,
            themeNotifier: theme,
            onUpdateTheme: (_) {},
            closeBehavior: 'ask',
            onCloseBehaviorChanged: (_) {},
            onSaveSettings: (_) async {},
            onCheckForUpdates:
                ({required channel, required downloadSource}) async {},
            onShowMessage: (_) {},
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    await tester.tap(find.text('调试模式'));
    await tester.pumpAndSettle();
    expect(find.text('上传详细设置'), findsOneWidget);
    if (!openUpload) return;
    await tester.tap(find.text('上传详细设置'));
    await tester.pumpAndSettle();
  }

  testWidgets(
    'debug settings adapt, refresh diagnostics and guard crash actions',
    (tester) async {
      var reads = 0;
      final client = NeriApiClient(
        httpClient: MockClient((request) async {
          if (request.url.path == '/api/debug/runtime') {
            reads++;
            return http.Response(
              jsonEncode({
                'backend_version': 'test-runtime',
                'pytorch_installed': reads > 1,
                'pytorch_version': reads > 1 ? '2.8.0' : null,
                'gpu_available': reads > 1,
                'gpu_devices': ['Demo adapter'],
                if (reads == 1) 'error': 'Missing torch',
              }),
              200,
            );
          }
          return http.Response('{}', 200);
        }),
      );
      addTearDown(client.close);
      await openDebug(tester, client, openUpload: false);
      final system = find.text('系统信息');
      final hardware = find.text('计算环境');
      expect(
        tester.getTopLeft(system).dy,
        closeTo(tester.getTopLeft(hardware).dy, 1),
      );
      expect(find.text('未安装'), findsOneWidget);
      expect(find.textContaining('Missing torch'), findsNothing);
      await tester.tap(find.text('设备与诊断'));
      await tester.pumpAndSettle();
      expect(find.textContaining('Missing torch'), findsOneWidget);
      await tester.tap(find.byTooltip('刷新'));
      await tester.pumpAndSettle();
      expect(reads, 2);
      expect(find.text('2.8.0'), findsOneWidget);
      expect(find.textContaining('Missing torch'), findsNothing);
      tester.view.physicalSize = const Size(550, 800);
      await tester.pumpAndSettle();
      expect(
        tester.getTopLeft(hardware).dy,
        greaterThan(tester.getTopLeft(system).dy),
      );
      expect(find.text('模拟前端崩溃'), findsNothing);
      await tester.ensureVisible(find.text('崩溃测试'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('崩溃测试'));
      await tester.pumpAndSettle();
      await tester.ensureVisible(find.text('模拟前端崩溃'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('模拟前端崩溃'));
      await tester.pumpAndSettle();
      expect(find.text('模拟崩溃'), findsOneWidget);
      await tester.tap(find.text('取消'));
      await tester.pumpAndSettle();
      expect(find.text('模拟崩溃'), findsNothing);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'debug upload details poll, copy only visible facts and stop after closing',
    (tester) async {
      var reads = 0;
      final slowResponse = Completer<http.Response>();
      final client = NeriApiClient(
        httpClient: MockClient((request) async {
          if (request.url.path == '/api/debug/training-upload') {
            expect(request.method, 'GET');
            reads++;
            if (reads == 2) return slowResponse.future;
            return http.Response(jsonEncode(diagnostics()), 200);
          }
          return http.Response('{}', 200);
        }),
      );
      addTearDown(client.close);
      String? copied;
      tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
        SystemChannels.platform,
        (call) async {
          if (call.method == 'Clipboard.setData') {
            copied = (call.arguments as Map)['text'] as String;
          }
          return null;
        },
      );
      addTearDown(
        () => tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          SystemChannels.platform,
          null,
        ),
      );
      await openDebug(tester, client);
      final dialog = find.byType(AlertDialog);
      expect(
        find.descendant(
          of: dialog,
          matching: find.byIcon(Icons.refresh_rounded),
        ),
        findsNothing,
      );
      expect(find.textContaining('17 秒'), findsOneWidget);
      expect(find.textContaining('91 秒'), findsOneWidget);
      await tester.pump(const Duration(seconds: 2));
      await tester.pump(const Duration(seconds: 4));
      expect(reads, 2);
      expect(
        find.descendant(
          of: dialog,
          matching: find.byType(CircularProgressIndicator),
        ),
        findsNothing,
      );
      slowResponse.complete(
        http.Response(
          jsonEncode(diagnostics(enabled: false, uploaded: 9)),
          200,
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('未参加'), findsOneWidget);
      expect(find.textContaining('已上传 9'), findsOneWidget);
      await tester.tap(find.text('复制上传设置'));
      await tester.pumpAndSettle();
      expect(copied, contains('已上传 9'));
      expect(copied, contains('2048'));
      expect(copied, isNot(contains('private.example')));
      expect(copied, isNot(contains('broker_url')));
      await tester.tap(find.text('关闭'));
      await tester.pumpAndSettle();
      final readsAfterClose = reads;
      await tester.pump(const Duration(seconds: 6));
      expect(reads, readsAfterClose);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets('debug upload diagnostics retry automatically after failure', (
    tester,
  ) async {
    var reads = 0;
    final client = NeriApiClient(
      httpClient: MockClient((request) async {
        if (request.url.path == '/api/debug/training-upload') {
          reads++;
          return reads == 1
              ? http.Response('offline', 503)
              : http.Response(jsonEncode(diagnostics()), 200);
        }
        return http.Response('{}', 200);
      }),
    );
    addTearDown(client.close);
    await openDebug(tester, client);
    expect(find.textContaining('自动重试'), findsOneWidget);
    await tester.pump(const Duration(seconds: 2));
    await tester.pumpAndSettle();
    expect(find.text('已参加'), findsOneWidget);
    expect(find.textContaining('读取失败'), findsNothing);
    await tester.tap(find.text('关闭'));
    await tester.pumpAndSettle();
    expect(tester.takeException(), isNull);
  });
}
