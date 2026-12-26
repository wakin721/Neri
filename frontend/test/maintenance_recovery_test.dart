import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:neri_flutter/src/api_client.dart';
import 'package:neri_flutter/src/local_maintenance_status.dart';
import 'package:neri_flutter/src/models/theme_settings.dart';
import 'package:neri_flutter/src/screens/settings_screen.dart';

const _runningStatus = MaintenanceStatus(
  state: 'running',
  operation: 'install_pytorch',
  message: '正在安装运行环境...',
  progress: 45,
  statusPath: 'maintenance-status.json',
);

const _interruptedStatus = MaintenanceStatus(
  state: 'failed',
  operation: 'install_pytorch',
  message: '上次环境维护任务已中断，可以重新安装。',
  progress: 45,
  error: 'maintenance worker is no longer running',
);

const _readyMessage = '环境维护任务异常中断，Python 后端已自动恢复。';
const _notReadyMessage = '环境维护任务异常中断，Python 后端尚未就绪，请稍后重试或重新启动 Neri。';

http.Response _jsonResponse(Map<String, dynamic> data) {
  return http.Response.bytes(
    utf8.encode(jsonEncode(data)),
    200,
    headers: const {'content-type': 'application/json; charset=utf-8'},
  );
}

class _MaintenanceStatusStore extends LocalMaintenanceStatusStore {
  _MaintenanceStatusStore(this.outcome);

  final MaintenanceStatus outcome;
  int readCalls = 0;
  int checkWorkerCalls = 0;
  String? lastPath;

  @override
  Future<MaintenanceStatus> read({String? path}) async {
    readCalls++;
    lastPath = path;
    return _runningStatus;
  }

  @override
  Future<MaintenanceStatus> checkWorker(MaintenanceStatus status) async {
    checkWorkerCalls++;
    return outcome;
  }
}

class _MaintenanceApi {
  _MaintenanceApi() {
    client = NeriApiClient(
      httpClient: MockClient((request) async {
        if (request.url.path == '/api/environment/maintenance-status') {
          statusRequests++;
          if (statusRequests == 1) return _jsonResponse(_runningStatusJson);
          return http.Response('offline', 503);
        }
        return _jsonResponse(const <String, dynamic>{});
      }),
    );
  }

  late final NeriApiClient client;
  int statusRequests = 0;
}

const _runningStatusJson = <String, dynamic>{
  'state': 'running',
  'operation': 'install_pytorch',
  'message': '正在安装运行环境...',
  'progress': 45,
  'status_path': 'maintenance-status.json',
};

Future<void> _flushAsync(WidgetTester tester) async {
  for (var i = 0; i < 8; i++) {
    await tester.pump(const Duration(milliseconds: 1));
  }
}

Future<void> _mountSettings(
  WidgetTester tester, {
  required MaintenanceBackendRecoveryCallback? onRecover,
  required List<String> messages,
  required _MaintenanceStatusStore store,
}) async {
  await tester.binding.setSurfaceSize(const Size(1200, 900));
  addTearDown(() => tester.binding.setSurfaceSize(null));
  final api = _MaintenanceApi();
  addTearDown(api.client.close);
  final theme = ValueNotifier(const ThemeSettings());
  addTearDown(theme.dispose);
  await tester.pumpWidget(
    MaterialApp(
      home: Scaffold(
        body: SettingsScreen(
          settings: null,
          autoGroupInferredBurstSize: null,
          apiClient: api.client,
          themeNotifier: theme,
          onUpdateTheme: (_) {},
          closeBehavior: 'ask',
          onCloseBehaviorChanged: (_) {},
          onSaveSettings: (_) async {},
          onCheckForUpdates:
              ({required channel, required downloadSource}) async {},
          onShowMessage: messages.add,
          backendReady: false,
          maintenanceStatusStore: store,
          onRecoverBackendAfterMaintenanceInterruption: onRecover,
        ),
      ),
    ),
  );
  await _flushAsync(tester);
}

void main() {
  testWidgets('interrupted maintenance triggers backend recovery once', (
    tester,
  ) async {
    final store = _MaintenanceStatusStore(_interruptedStatus);
    final recovery = Completer<MaintenanceBackendRecoveryResult>();
    final messages = <String>[];
    var recoveryCalls = 0;
    await _mountSettings(
      tester,
      store: store,
      messages: messages,
      onRecover: () {
        recoveryCalls++;
        return recovery.future;
      },
    );

    expect(store.readCalls, 1);
    expect(store.checkWorkerCalls, 1);
    expect(store.lastPath, 'maintenance-status.json');
    expect(recoveryCalls, 1);
    expect(messages, ['环境维护任务异常中断，正在自动恢复 Python 后端...']);

    await tester.pump(const Duration(seconds: 5));
    expect(recoveryCalls, 1);
    expect(store.checkWorkerCalls, 1);

    recovery.complete(MaintenanceBackendRecoveryResult.ready);
    await _flushAsync(tester);
    expect(recoveryCalls, 1);
    expect(messages.last, _readyMessage);
    await tester.pumpWidget(const SizedBox.shrink());
  });

  testWidgets('recovery reports when the backend is not ready', (tester) async {
    final store = _MaintenanceStatusStore(_interruptedStatus);
    final messages = <String>[];
    var recoveryCalls = 0;
    await _mountSettings(
      tester,
      store: store,
      messages: messages,
      onRecover: () async {
        recoveryCalls++;
        return MaintenanceBackendRecoveryResult.notReady;
      },
    );

    expect(recoveryCalls, 1);
    expect(messages.last, _notReadyMessage);
    expect(messages, isNot(contains(_readyMessage)));
    await tester.pumpWidget(const SizedBox.shrink());
  });

  testWidgets('disposed settings do not show a recovery result', (
    tester,
  ) async {
    final store = _MaintenanceStatusStore(_interruptedStatus);
    final recovery = Completer<MaintenanceBackendRecoveryResult>();
    final messages = <String>[];
    await _mountSettings(
      tester,
      store: store,
      messages: messages,
      onRecover: () => recovery.future,
    );

    await tester.pumpWidget(const SizedBox.shrink());
    recovery.complete(MaintenanceBackendRecoveryResult.ready);
    await _flushAsync(tester);
    expect(messages, ['环境维护任务异常中断，正在自动恢复 Python 后端...']);
  });

  for (final scenario in <(String, MaintenanceStatus)>[
    (
      'normal completion',
      const MaintenanceStatus(
        state: 'completed',
        operation: 'install_pytorch',
        message: '环境维护已完成。',
        progress: 100,
      ),
    ),
    (
      'ordinary failure',
      const MaintenanceStatus(
        state: 'failed',
        operation: 'install_pytorch',
        message: '安装失败，请检查网络后重试。',
        progress: 45,
        error: 'pip exited with code 1',
      ),
    ),
  ]) {
    testWidgets('${scenario.$1} does not trigger backend recovery', (
      tester,
    ) async {
      final status = scenario.$2;
      final store = _MaintenanceStatusStore(status);
      final messages = <String>[];
      var recoveryCalls = 0;
      await _mountSettings(
        tester,
        store: store,
        messages: messages,
        onRecover: () async {
          recoveryCalls++;
          return MaintenanceBackendRecoveryResult.ready;
        },
      );

      expect(recoveryCalls, 0);
      expect(messages, [status.message]);
      await tester.pumpWidget(const SizedBox.shrink());
    });
  }
}
