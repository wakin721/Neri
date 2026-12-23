import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:neri_flutter/src/api_client.dart';
import 'package:neri_flutter/src/main_window.dart';
import 'package:neri_flutter/src/models/job.dart';
import 'package:neri_flutter/src/models/theme_settings.dart';
import 'package:neri_flutter/src/privacy/privacy_status.dart';
import 'package:neri_flutter/src/screens/start_screen.dart';
import 'package:neri_flutter/src/utils/preview_snapshot_cache.dart';
import 'package:shared_preferences/shared_preferences.dart';

typedef _PreflightReply = FutureOr<http.Response> Function();

// Prompt tests use a mock backend. Keep preview I/O disabled even after the
// settings response arrives so no disk worker can outlive the widget.
class _PreflightPreviewCache extends PreviewSnapshotCache {
  _PreflightPreviewCache() : super(maxBytes: 0);

  @override
  Future<void> setMaxBytes(int bytes) async {}
}

class _PreflightBackend {
  _PreflightBackend({
    required this.preflightPayload,
    List<_PreflightReply>? preflightReplies,
    this.settings = const {
      'selected_model': 'detector.tflite',
      'confidence': 0.25,
      'iou': 0.45,
    },
    this.availableModels = const [
      {
        'name': 'detector.tflite',
        'path': 'detector.tflite',
        'backend': 'litert',
      },
    ],
  }) : preflightReplies = preflightReplies ?? <_PreflightReply>[];

  final Map<String, dynamic> preflightPayload;
  final List<_PreflightReply> preflightReplies;
  final Map<String, dynamic> settings;
  final List<Map<String, dynamic>> availableModels;
  final List<Map<String, dynamic>> submittedJobs = <Map<String, dynamic>>[];
  Completer<void>? preflightGate;
  int preflightCalls = 0;

  final previewCache = _PreflightPreviewCache();

  late final api = NeriApiClient(
    httpClient: MockClient((request) async {
      final path = request.url.path;
      if (path == '/api/health') return http.Response('{}', 200);
      if (path == '/api/shutdown') return http.Response('{}', 200);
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
            'settings': settings,
            'gpu_available': false,
            'litert_available': true,
            'pytorch_available': false,
            'available_models': availableModels,
            'available_classification_models': const <dynamic>[],
          }),
          200,
          headers: const {'content-type': 'application/json; charset=utf-8'},
        );
      }
      if (path == '/api/jobs/preflight' && request.method == 'POST') {
        preflightCalls++;
        if (preflightGate != null) {
          await preflightGate!.future;
        }
        if (preflightReplies.isNotEmpty) {
          return await preflightReplies.removeAt(0)();
        }
        return http.Response(
          jsonEncode(preflightPayload),
          200,
          headers: const {'content-type': 'application/json; charset=utf-8'},
        );
      }
      if (path == '/api/jobs') {
        if (request.method == 'POST') {
          final body =
              jsonDecode(utf8.decode(request.bodyBytes))
                  as Map<String, dynamic>;
          submittedJobs.add(body);
          return http.Response(
            jsonEncode({
              'id': 'job-1',
              'input_dir': body['input_dir'] ?? '',
              'state': 'queued',
              'processed': 0,
              'total': 5,
              'created_at': '2026-12-22T00:00:00Z',
              'updated_at': '2026-12-22T00:00:00Z',
            }),
            202,
            headers: const {'content-type': 'application/json; charset=utf-8'},
          );
        }
        return http.Response('[]', 200);
      }
      if (path == '/api/preview') {
        return http.Response('[]', 200);
      }
      if (path == '/api/preview/directories') {
        return http.Response('[]', 200);
      }
      return http.Response('{}', 503);
    }),
  );
}

Future<void> _mountMainWindow(
  WidgetTester tester,
  _PreflightBackend backend, {
  Future<bool?> Function(BuildContext, JobPreflightResult)?
  preflightDecisionDialog,
}) async {
  SharedPreferences.setMockInitialValues(const {
    'last_input_path': 'E:/sample_camera',
    'onboarding_seen': true,
  });
  tester.view.physicalSize = const Size(1400, 1000);
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.resetPhysicalSize);
  addTearDown(tester.view.resetDevicePixelRatio);
  await tester.pumpWidget(
    MaterialApp(
      home: MainWindow(
        apiClient: backend.api,
        themeNotifier: ValueNotifier(const ThemeSettings()),
        previewCache: backend.previewCache,
        preflightDecisionDialog: preflightDecisionDialog,
      ),
    ),
  );
  for (var i = 0; i < 120; i++) {
    await tester.runAsync(
      () => Future<void>.delayed(const Duration(milliseconds: 10)),
    );
    await tester.pump(const Duration(milliseconds: 10));
    final startScreens = find.byType(StartScreen);
    if (find.text('程序启动中').evaluate().isEmpty &&
        find.text('无法读取隐私设置').evaluate().isEmpty &&
        startScreens.evaluate().isNotEmpty &&
        tester.widget<StartScreen>(startScreens).settings != null) {
      break;
    }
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
          (call) async => null,
        );
  });

  Future<void> teardownWindow(WidgetTester tester) async {
    await tester.pump();
    await tester.pumpWidget(const SizedBox.shrink());
    await tester.pump(const Duration(seconds: 3));
    await tester.runAsync(
      () => Future<void>.delayed(const Duration(milliseconds: 50)),
    );
  }

  testWidgets(
    'preflight prompts when manual annotations exist: cancel, skip, and overwrite',
    (tester) async {
      final backend = _PreflightBackend(
        preflightPayload: const {
          'has_manual_annotations': true,
          'manual_annotated_count': 3,
          'validated_count': 2,
          'partial_box_manual_count': 1,
          'total_media_files': 10,
          'camera_count': 1,
        },
      );
      await _mountMainWindow(tester, backend);

      // 1. Cancel aborts without creating a job
      await tester.tap(find.text('开始处理'));
      await tester.pumpAndSettle();
      expect(backend.preflightCalls, 1);
      expect(
        find.byKey(const ValueKey('skip-manual-annotations-dialog')),
        findsOneWidget,
      );
      expect(find.textContaining('3 个已有人工标注的文件'), findsOneWidget);
      expect(find.textContaining('整图已校验 2 个'), findsOneWidget);
      expect(find.textContaining('部分框人工标注 1 个'), findsOneWidget);
      expect(find.textContaining('“恢复为有效目标”'), findsOneWidget);

      await tester.tap(find.byKey(const ValueKey('preflight-cancel')));
      await tester.pumpAndSettle();
      expect(backend.submittedJobs, isEmpty);

      // 2. Skip submits skip_manual_annotations: true
      await tester.tap(find.text('开始处理'));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('preflight-skip')));
      await tester.pumpAndSettle();
      expect(backend.submittedJobs.length, 1);
      final skipOptions =
          backend.submittedJobs.last['options'] as Map<String, dynamic>;
      expect(skipOptions['skip_manual_annotations'], isTrue);

      // 3. Overwrite omits skip_manual_annotations
      await tester.tap(find.text('开始处理'));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('preflight-overwrite')));
      await tester.pumpAndSettle();
      expect(backend.submittedJobs.length, 2);
      final overwriteOptions =
          backend.submittedJobs.last['options'] as Map<String, dynamic>;
      expect(overwriteOptions.containsKey('skip_manual_annotations'), isFalse);

      await teardownWindow(tester);
    },
  );

  testWidgets(
    'pending confirmation blocks a second tray start and duplicate submission',
    (tester) async {
      final backend = _PreflightBackend(
        preflightPayload: const {
          'has_manual_annotations': true,
          'manual_annotated_count': 3,
          'validated_count': 2,
          'partial_box_manual_count': 1,
          'total_media_files': 10,
          'camera_count': 1,
        },
      );
      await _mountMainWindow(tester, backend);

      await tester.tap(find.text('开始处理'));
      await tester.pumpAndSettle();
      expect(backend.preflightCalls, 1);
      expect(
        find.byKey(
          const ValueKey('skip-manual-annotations-dialog'),
          skipOffstage: false,
        ),
        findsOneWidget,
      );

      final messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      final trayAction = messenger.handlePlatformMessage(
        'neri/windows_shell',
        const StandardMethodCodec().encodeMethodCall(
          const MethodCall('trayAction', 'toggleProcessing'),
        ),
        null,
      );
      await tester.pump();
      await tester.pumpAndSettle();

      var dialogCount = 0;
      while (true) {
        final skipButton = find.byKey(
          const ValueKey('preflight-skip'),
          skipOffstage: false,
        );
        if (skipButton.evaluate().isEmpty) break;
        dialogCount++;
        await tester.tap(skipButton.last);
        await tester.pumpAndSettle();
      }
      await trayAction;
      await tester.pumpAndSettle();

      expect(dialogCount, 1);
      expect(backend.preflightCalls, 1);
      expect(backend.submittedJobs, hasLength(1));
      expect(find.text('开始处理'), findsOneWidget);

      await teardownWindow(tester);
    },
  );

  testWidgets('pending model selection blocks a duplicate tray start', (
    tester,
  ) async {
    final backend = _PreflightBackend(
      preflightPayload: const {
        'has_manual_annotations': false,
        'manual_annotated_count': 0,
        'validated_count': 0,
        'partial_box_manual_count': 0,
        'total_media_files': 10,
        'camera_count': 1,
      },
      settings: const {'confidence': 0.25, 'iou': 0.45},
      availableModels: const <Map<String, dynamic>>[],
    );
    await _mountMainWindow(tester, backend);

    await tester.tap(find.text('开始处理'));
    await tester.pumpAndSettle();
    expect(find.text('请选择检测模型', skipOffstage: false), findsOneWidget);
    expect(backend.preflightCalls, 0);

    final messenger =
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
    final trayAction = messenger.handlePlatformMessage(
      'neri/windows_shell',
      const StandardMethodCodec().encodeMethodCall(
        const MethodCall('trayAction', 'toggleProcessing'),
      ),
      null,
    );
    await tester.pump();
    await tester.pumpAndSettle();

    var dialogCount = 0;
    while (true) {
      final dismiss = find.text('知道了', skipOffstage: false);
      if (dismiss.evaluate().isEmpty) break;
      dialogCount++;
      await tester.tap(dismiss.last);
      await tester.pumpAndSettle();
    }
    await trayAction;
    await tester.pumpAndSettle();

    expect(dialogCount, 1);
    expect(backend.preflightCalls, 0);
    expect(backend.submittedJobs, isEmpty);
    await teardownWindow(tester);
  });

  testWidgets(
    'clean preflight submits immediately and protects annotations added in queue',
    (tester) async {
      final backend = _PreflightBackend(
        preflightPayload: const {
          'has_manual_annotations': false,
          'manual_annotated_count': 0,
          'validated_count': 0,
          'partial_box_manual_count': 0,
          'total_media_files': 10,
          'camera_count': 1,
        },
      );
      await _mountMainWindow(tester, backend);

      await tester.tap(find.text('开始处理'));
      await tester.pumpAndSettle();
      expect(backend.preflightCalls, 1);
      expect(
        find.byKey(const ValueKey('skip-manual-annotations-dialog')),
        findsNothing,
      );
      expect(backend.submittedJobs.length, 1);
      final options =
          backend.submittedJobs.last['options'] as Map<String, dynamic>;
      expect(options['skip_manual_annotations'], isTrue);

      await teardownWindow(tester);
    },
  );

  testWidgets(
    'start button enters submitting state immediately during slow preflight and blocks duplicate taps',
    (tester) async {
      final gate = Completer<void>();
      final backend = _PreflightBackend(
        preflightPayload: const {
          'has_manual_annotations': true,
          'manual_annotated_count': 2,
          'validated_count': 2,
          'partial_box_manual_count': 0,
          'total_media_files': 5,
          'camera_count': 1,
        },
      )..preflightGate = gate;
      await _mountMainWindow(tester, backend);

      await tester.tap(find.text('开始处理'));
      await tester.pump();
      expect(backend.preflightCalls, 1);
      expect(find.text('提交中...'), findsOneWidget);

      // Second tap while preflight is in flight is ignored
      await tester.tap(find.text('提交中...'));
      await tester.pump();
      expect(backend.preflightCalls, 1);

      gate.complete();
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('skip-manual-annotations-dialog')),
        findsOneWidget,
      );

      await tester.tap(find.byKey(const ValueKey('preflight-cancel')));
      await tester.pumpAndSettle();
      expect(find.text('开始处理'), findsOneWidget);
      expect(backend.submittedJobs, isEmpty);

      await teardownWindow(tester);
    },
  );

  final failures = <({String name, _PreflightReply reply})>[
    (name: 'HTTP 500', reply: () => http.Response('{"detail":"预检服务异常"}', 500)),
    (
      name: 'timeout',
      reply: () => throw TimeoutException('simulated preflight timeout'),
    ),
    (name: 'non-object response', reply: () => http.Response('[]', 200)),
    (
      name: 'incomplete response',
      reply: () => http.Response(
        jsonEncode(const {'has_manual_annotations': false}),
        200,
      ),
    ),
  ];
  for (final failure in failures) {
    testWidgets(
      'preflight ${failure.name} never submits by default and can retry',
      (tester) async {
        final backend = _PreflightBackend(
          preflightPayload: const {
            'has_manual_annotations': false,
            'manual_annotated_count': 0,
            'validated_count': 0,
            'partial_box_manual_count': 0,
            'total_media_files': 10,
            'camera_count': 1,
          },
          preflightReplies: <_PreflightReply>[failure.reply],
        );
        await _mountMainWindow(tester, backend);

        await tester.tap(find.text('开始处理'));
        await tester.pumpAndSettle();

        expect(backend.preflightCalls, 1);
        expect(backend.submittedJobs, isEmpty);
        expect(
          find.byKey(const ValueKey('preflight-failure-dialog')),
          findsOneWidget,
        );
        expect(
          find.byKey(const ValueKey('preflight-failure-retry')),
          findsOneWidget,
        );
        expect(
          find.byKey(const ValueKey('preflight-failure-cancel')),
          findsOneWidget,
        );
        expect(
          find.byKey(const ValueKey('preflight-legacy-continue')),
          findsNothing,
        );

        await tester.tap(find.byKey(const ValueKey('preflight-failure-retry')));
        await tester.pumpAndSettle();

        expect(backend.preflightCalls, 2);
        expect(backend.submittedJobs, hasLength(1));
        expect(
          (backend.submittedJobs.single['options']
              as Map<String, dynamic>)['skip_manual_annotations'],
          isTrue,
        );

        await teardownWindow(tester);
      },
    );
  }

  testWidgets(
    'preflight HTTP 404 needs explicit legacy confirmation before submitting',
    (tester) async {
      final backend = _PreflightBackend(
        preflightPayload: const {
          'has_manual_annotations': false,
          'manual_annotated_count': 0,
          'validated_count': 0,
          'partial_box_manual_count': 0,
          'total_media_files': 10,
          'camera_count': 1,
        },
        preflightReplies: <_PreflightReply>[
          () => http.Response('{"detail":"Not Found"}', 404),
          () => http.Response('{"detail":"Not Found"}', 404),
        ],
      );
      await _mountMainWindow(tester, backend);

      await tester.tap(find.text('开始处理'));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const ValueKey('preflight-legacy-continue')),
        findsOneWidget,
      );
      expect(backend.submittedJobs, isEmpty);

      await tester.tap(find.byKey(const ValueKey('preflight-failure-cancel')));
      await tester.pumpAndSettle();
      expect(backend.submittedJobs, isEmpty);
      expect(find.text('开始处理'), findsOneWidget);

      await tester.tap(find.text('开始处理'));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('preflight-legacy-continue')));
      await tester.pumpAndSettle();

      expect(backend.preflightCalls, 2);
      expect(backend.submittedJobs, hasLength(1));
      expect(
        (backend.submittedJobs.single['options'] as Map<String, dynamic>)
            .containsKey('skip_manual_annotations'),
        isFalse,
      );

      await teardownWindow(tester);
    },
  );

  testWidgets(
    'manual annotation dialog exception recovers through failure prompt and retry',
    (tester) async {
      final backend = _PreflightBackend(
        preflightPayload: const {
          'has_manual_annotations': true,
          'manual_annotated_count': 2,
          'validated_count': 2,
          'partial_box_manual_count': 0,
          'total_media_files': 5,
          'camera_count': 1,
        },
      );
      var decisionCalls = 0;
      await _mountMainWindow(
        tester,
        backend,
        preflightDecisionDialog: (_, _) async {
          decisionCalls++;
          if (decisionCalls == 1) {
            throw StateError('simulated dialog failure');
          }
          return false;
        },
      );

      await tester.tap(find.text('开始处理'));
      await tester.pumpAndSettle();

      expect(backend.submittedJobs, isEmpty);
      expect(
        find.byKey(const ValueKey('preflight-failure-dialog')),
        findsOneWidget,
      );
      expect(
        find.byKey(const ValueKey('preflight-legacy-continue')),
        findsNothing,
      );

      await tester.tap(find.byKey(const ValueKey('preflight-failure-retry')));
      await tester.pumpAndSettle();

      expect(backend.preflightCalls, 2);
      expect(decisionCalls, 2);
      expect(
        (backend.submittedJobs.single['options'] as Map<String, dynamic>)
            .containsKey('skip_manual_annotations'),
        isFalse,
      );

      await teardownWindow(tester);
    },
  );
}
