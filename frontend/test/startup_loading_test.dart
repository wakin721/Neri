import 'dart:io';
import 'dart:async';
import 'dart:convert';

import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:neri_flutter/src/api_client.dart';
import 'package:neri_flutter/src/main_window.dart';
import 'package:neri_flutter/src/models/model_acceleration.dart';
import 'package:neri_flutter/src/frontend_version.dart';
import 'package:neri_flutter/src/local_maintenance_status.dart';
import 'package:neri_flutter/src/models/theme_settings.dart';
import 'package:neri_flutter/src/privacy/privacy_consent_dialog.dart';
import 'package:neri_flutter/src/privacy/privacy_status.dart';
import 'package:neri_flutter/src/screens/preview_screen.dart';
import 'package:neri_flutter/src/screens/species_validation_screen.dart';
import 'package:neri_flutter/src/screens/start_screen.dart';
import 'package:neri_flutter/src/screens/settings_screen.dart';
import 'package:neri_flutter/src/widgets/summary_dialog_button.dart';
import 'package:neri_flutter/src/widgets/detection_media_viewer.dart';
import 'package:neri_flutter/src/widgets/expressive_loading_indicator.dart';
import 'package:neri_flutter/src/utils/preview_snapshot_cache.dart';
import 'package:neri_flutter/src/utils/startup_preferences.dart';
import 'package:shared_preferences/shared_preferences.dart';

class StartupBackend {
  StartupBackend({PreviewSnapshotCache? previewCache})
    : _providedPreviewCache = previewCache;

  final PreviewSnapshotCache? _providedPreviewCache;
  late final cacheDirectory = Directory.systemTemp.createTempSync(
    'neri-preview-test-',
  );
  late final previewCache =
      _providedPreviewCache ?? PreviewSnapshotCache(directory: cacheDirectory);
  Completer<http.Response>? healthResponse;
  Completer<void>? initialSettingsGate;
  Completer<void>? summariesGate;
  Completer<http.Response>? gpuSettingsResponse;
  final preview = Completer<http.Response>();
  Completer<http.Response>? refreshedPreview;
  final scopedPreviews = <String, Completer<http.Response>>{};
  final previewPaths = <String>[];
  final cancelledScans = <String>[];
  final previewScans = <String>[];
  final memoryRequests = <Map<String, dynamic>>[];
  Future<http.Response> Function(Map<String, dynamic>)? memoryHandler;
  Future<http.Response> Function(Map<String, dynamic>)? qualityHandler;
  final savedSettings = <String, dynamic>{};
  final submittedOptions = <Map<String, dynamic>>[];
  int accelerationWrites = 0;
  final backgroundPreviewPaths = <String>[];
  final previewChangesBodies = <Map<String, dynamic>>[];
  Future<http.Response> Function(Map<String, dynamic> body)?
  previewChangesHandler;
  List<String>? directories;
  final details = <String>[];
  Map<String, Object?>? previewMetadata;
  int dinoStatusRequests = 0;
  int settingsRequests = 0;
  final gpuProbeRequests = <bool>[];
  int summaryRequests = 0;
  int previewRequests = 0;
  bool consent = true;
  bool hasJobs = true;
  final installs = <String>[];
  bool stopped = false;
  bool offline = false;
  bool failDetails = false;
  bool advanceDuringDetail = false;
  int processed = 1;
  List<Map<String, dynamic>> jobResults = const [];
  bool pytorchAvailable = false;
  bool gpuAvailable = false;
  bool preferenceOnlyResponse = false;
  bool tensorrtEncoderAvailable = false;
  String? acceleratorModel;
  Completer<void>? settingsWriteGate;
  int activeSettingsWrites = 0;
  int maxConcurrentSettingsWrites = 0;
  final settingsPutPayloads = <Map<String, dynamic>>[];
  List<Map<String, dynamic>> availableModels = const <Map<String, dynamic>>[];
  List<Map<String, dynamic>> availableClassificationModels =
      const <Map<String, dynamic>>[];
  Map<String, dynamic> dinoStatusPayload = <String, dynamic>{
    'installed': false,
    'healthy': false,
    'message': 'Neri1.1 未安装。',
  };

  Map<String, dynamic> job(String id) => {
    'id': id,
    'input_dir': id,
    'state': id == 'running' ? 'running' : 'completed',
    'processed': id == 'running' ? processed : 1,
    'total': 3008,
    'created_at': 'created',
    'updated_at': id == 'running' ? '$processed' : 'completed',
  };

  late final api = NeriApiClient(
    httpClient: MockClient((request) async {
      final path = request.url.path;
      if (path == '/api/health') {
        if (healthResponse != null && !stopped) return healthResponse!.future;
        return http.Response('{}', stopped ? 503 : 200);
      }
      if (path == '/api/shutdown') {
        stopped = true;
        return http.Response('{}', 200);
      }
      if (path == '/api/privacy') {
        if (request.method == 'PUT') {
          consent = true;
        }
        return http.Response(
          jsonEncode({
            'agreement_version': privacyAgreementVersion,
            'agreement_accepted': consent,
            'participation_decided': consent,
          }),
          200,
        );
      }
      if (path == '/api/environment/package-source') {
        return http.Response('{"source":"official"}', 200);
      }
      if (acceleratorModel != null && path == '/api/models/classes') {
        return http.Response('[]', 200);
      }
      if (acceleratorModel != null && path == '/api/model-sync/status') {
        return http.Response(
          '{"state":"completed","run_id":"models-ready"}',
          200,
        );
      }
      if (path == '/api/environment/install-dinov3') {
        final choice = jsonDecode(request.body)['runtime_choice'] as String;
        expectSync(savedSettings['dino_runtime_choice'], choice);
        installs.add(choice);
        return http.Response(
          '{"operation":"install_dinov3","message":"started"}',
          202,
        );
      }
      if (path == '/api/environment/maintenance-status') {
        return http.Response('{"state":"idle"}', 200);
      }
      if (path == '/api/environment/dinov3-status') {
        if (offline) throw http.ClientException('Backend offline');
        dinoStatusRequests++;
        return http.Response(
          jsonEncode(dinoStatusPayload),
          200,
          headers: {'content-type': 'application/json; charset=utf-8'},
        );
      }
      if (path == '/api/settings') {
        if (offline) throw http.ClientException('Backend offline');
        settingsRequests++;
        final probeGpu =
            request.url.queryParameters['probe_gpu'] != 'false' &&
            !(request.method == 'PUT' && preferenceOnlyResponse);
        if (request.method == 'GET') {
          gpuProbeRequests.add(probeGpu);
          if (!probeGpu) await initialSettingsGate?.future;
          if (probeGpu && gpuSettingsResponse != null) {
            return gpuSettingsResponse!.future;
          }
        }
        if (request.method == 'PUT') {
          activeSettingsWrites++;
          if (activeSettingsWrites > maxConcurrentSettingsWrites) {
            maxConcurrentSettingsWrites = activeSettingsWrites;
          }
          try {
            await settingsWriteGate?.future;
            final patch =
                jsonDecode(request.body)['settings'] as Map<String, dynamic>;
            settingsPutPayloads.add(Map<String, dynamic>.from(patch));
            if (patch.containsKey(modelAccelerationSettingKey)) {
              accelerationWrites++;
            }
            savedSettings.addAll(patch);
          } finally {
            activeSettingsWrites--;
          }
        }
        return http.Response(
          jsonEncode({
            'settings': savedSettings,
            'gpu_probe_fresh': probeGpu,
            'gpu_available': gpuAvailable && probeGpu,
            if (acceleratorModel != null) ...{
              'litert_available': true,
              if (probeGpu) ...{
                'nvidia_gpu_available': true,
                'tensorrt_available': true,
                'tensorrt_model_path': acceleratorModel,
              },
            },
            'tensorrt_encoder_available': tensorrtEncoderAvailable && probeGpu,
            'pytorch_available': pytorchAvailable,
            'available_models': availableModels,
            'available_classification_models': [
              for (final model in availableClassificationModels)
                {...model, if (!probeGpu) 'tensorrt_encoder_compatible': false},
            ],
          }),
          200,
          headers: {'content-type': 'application/json; charset=utf-8'},
        );
      }
      if (path == '/api/jobs/preflight' && request.method == 'POST') {
        return http.Response(
          jsonEncode({
            'has_manual_annotations': false,
            'manual_annotated_count': 0,
            'validated_count': 0,
            'partial_box_manual_count': 0,
            'total_media_files': 0,
            'camera_count': 0,
          }),
          200,
          headers: const {'content-type': 'application/json; charset=utf-8'},
        );
      }
      if (path == '/api/jobs') {
        if (offline) throw http.ClientException('Backend offline');
        if (request.method == 'POST') {
          final body =
              jsonDecode(utf8.decode(request.bodyBytes))
                  as Map<String, dynamic>;
          submittedOptions.add(body['options'] as Map<String, dynamic>);
          return http.Response(jsonEncode(job('running')), 200);
        }
        summaryRequests++;
        expectSync(request.url.queryParameters['include_results'], 'false');
        await summariesGate?.future;
        return http.Response(
          jsonEncode(hasJobs ? [job('history'), job('running')] : []),
          200,
        );
      }
      if (path.startsWith('/api/jobs/')) {
        final id = path.split('/').last;
        details.add(id);
        if (failDetails) return http.Response('{}', 500);
        if (advanceDuringDetail) processed++;
        return http.Response(
          jsonEncode({...job(id), if (id == 'running') 'results': jobResults}),
          200,
          headers: const {'content-type': 'application/json; charset=utf-8'},
        );
      }
      if (path == '/api/preview/progress') {
        if (request.method == 'DELETE') {
          cancelledScans.add(request.url.queryParameters['scan_id']!);
          return http.Response('', 204);
        }
        return http.Response(
          '{"stage":"matching","processed":2,"total":9}',
          200,
        );
      }
      if (path == '/api/dino/feedback/review-quality' &&
          qualityHandler != null) {
        return qualityHandler!(
          jsonDecode(utf8.decode(request.bodyBytes)) as Map<String, dynamic>,
        );
      }
      if (path == '/api/preview/memory') {
        final body =
            jsonDecode(utf8.decode(request.bodyBytes)) as Map<String, dynamic>;
        memoryRequests.add(body);
        return memoryHandler!(body);
      }
      if (path == '/api/preview') {
        if (request.url.queryParameters['scan_id'] case final token?) {
          previewScans.add(token);
        }
        previewRequests++;
        final inputPath = request.url.queryParameters['input_path']!;
        previewPaths.add(inputPath);
        if (request.url.queryParameters['background'] == 'true') {
          backgroundPreviewPaths.add(inputPath);
        }
        final scoped = scopedPreviews[inputPath];
        if (scoped != null) return scoped.future;
        return (refreshedPreview ?? preview).future;
      }
      if (path == '/api/preview/directories' && directories != null) {
        return http.Response(jsonEncode(directories), 200);
      }
      if (path == '/api/preview/item' && previewMetadata != null) {
        return http.Response(
          jsonEncode(previewMetadata),
          200,
          headers: const {'content-type': 'application/json; charset=utf-8'},
        );
      }
      if (path == '/api/preview/changes' && request.method == 'POST') {
        final body =
            jsonDecode(utf8.decode(request.bodyBytes)) as Map<String, dynamic>;
        previewChangesBodies.add(body);
        if (previewChangesHandler != null) {
          return previewChangesHandler!(body);
        }
        return http.Response(
          jsonEncode({'items': <dynamic>[]}),
          200,
          headers: const {'content-type': 'application/json; charset=utf-8'},
        );
      }
      // Optional component checks and update-source lookup fail safely.
      return http.Response('{}', 503);
    }),
  );
}

Future<void> settleStartup(WidgetTester tester) async {
  // Maintenance status and local preferences use real filesystem futures.
  for (var i = 0; i < 12; i++) {
    await tester.runAsync(
      () => Future<void>.delayed(const Duration(milliseconds: 10)),
    );
    await tester.pump(const Duration(milliseconds: 1));
  }
}

Future<void> mount(
  WidgetTester tester,
  StartupBackend backend, {
  Map<String, Object>? preferences,
  bool legacyUser = true,
  StartupPreferences? preferencesStore,
}) async {
  final initialPreferences = Map<String, Object>.from(
    preferences ?? const {'last_input_path': 'startup-test-input'},
  );
  if (legacyUser) {
    initialPreferences.putIfAbsent('onboarding_seen', () => true);
  }
  SharedPreferences.setMockInitialValues(initialPreferences);
  tester.view.physicalSize = const Size(1400, 1100);
  tester.view.devicePixelRatio = 1;
  await tester.pumpWidget(
    MaterialApp(
      home: MainWindow(
        apiClient: backend.api,
        themeNotifier: ValueNotifier(const ThemeSettings()),
        previewCache: backend.previewCache,
        preferences: preferencesStore,
        maintenanceStatusStore: LocalMaintenanceStatusStore(
          logsDirectory: backend.cacheDirectory,
        ),
      ),
    ),
  );
  await settleStartup(tester);
}

Future<void> flushPreviewCache(
  WidgetTester tester,
  PreviewSnapshotCache cache,
) async {
  // Cache operations queue their continuations in the widget test's fake-async
  // zone, but compute() completes on real isolates. Keep pumping that zone
  // between real async turns instead of awaiting the queue inside runAsync().
  final pending = cache.flush();
  var completed = false;
  pending.then<void>(
    (_) => completed = true,
    onError: (Object error, StackTrace stackTrace) {
      completed = true;
    },
  );
  final stopwatch = Stopwatch()..start();
  while (!completed && stopwatch.elapsed < const Duration(seconds: 10)) {
    await tester.runAsync(
      () => Future<void>.delayed(const Duration(milliseconds: 10)),
    );
    await tester.pump();
  }
  expect(completed, isTrue, reason: 'Preview cache writes did not finish.');
  await pending;
}

Future<void> cleanup(WidgetTester tester, StartupBackend backend) async {
  if (backend.gpuSettingsResponse?.isCompleted == false) {
    backend.gpuSettingsResponse!.complete(http.Response('{}', 200));
  }
  for (final preview in backend.scopedPreviews.values) {
    if (!preview.isCompleted) preview.complete(http.Response('[]', 200));
  }
  if (backend.refreshedPreview?.isCompleted == false) {
    backend.refreshedPreview!.complete(http.Response('[]', 200));
  }
  if (!backend.preview.isCompleted) {
    backend.preview.complete(http.Response('[]', 200));
  }
  await tester.pump();
  await tester.pumpWidget(const SizedBox());
  await tester.pump(const Duration(seconds: 1));
  await tester.runAsync(
    () => Future<void>.delayed(const Duration(milliseconds: 50)),
  );
  await flushPreviewCache(tester, backend.previewCache);
  await tester.runAsync(() async {
    if (backend._providedPreviewCache == null) {
      await backend.cacheDirectory.delete(recursive: true);
    }
  });
  tester.view.resetPhysicalSize();
  tester.view.resetDevicePixelRatio();
}

Future<void> openGuideFromSettings(WidgetTester tester) async {
  await tester.tap(find.text('设置').first);
  await tester.pump();
  final entry = find.text('新手指引');
  expect(entry, findsOneWidget);
  await tester.tap(entry);
  await tester.pump(const Duration(milliseconds: 400));
  await tester.pump();
}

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

  testWidgets(
    'window close choices can be changed and dismissed without exiting',
    (tester) async {
      final backend = StartupBackend()..hasJobs = false;
      await mount(tester, backend, preferences: {'onboarding_seen': true});
      await tester.tap(find.byTooltip('关闭').first);
      await tester.pump(const Duration(milliseconds: 400));
      await tester.pump();
      expect(find.text('关闭主窗口？'), findsOneWidget);
      await tester.tap(find.text('隐藏到任务托盘'));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 400));
      expect(find.text('不再提醒'), findsOneWidget);
      await tester.tap(find.byTooltip('关闭').last);
      await tester.pump();
      expect(find.text('关闭主窗口？'), findsNothing);
      expect(backend.stopped, isFalse);
      await cleanup(tester, backend);
    },
  );

  testWidgets(
    'title bar keeps restart and window controls without guide entry',
    (tester) async {
      final backend = StartupBackend()..hasJobs = false;
      backend.preview.complete(http.Response('[]', 200));
      await mount(tester, backend);
      final appBar = find.byType(AppBar);
      expect(find.byTooltip('新手指引'), findsNothing);
      expect(find.text('新手指引'), findsNothing);
      expect(
        find.descendant(
          of: appBar,
          matching: find.byTooltip('重启 Python 后端并刷新'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(of: appBar, matching: find.byType(VerticalDivider)),
        findsNothing,
      );
      for (final tooltip in ['最小化', '最大化', '关闭']) {
        expect(
          find.descendant(of: appBar, matching: find.byTooltip(tooltip)),
          findsOneWidget,
        );
      }
      await cleanup(tester, backend);
    },
  );

  testWidgets(
    'first launch with a saved directory opens guide and does not repeat',
    (tester) async {
      final backend = StartupBackend()..hasJobs = false;
      backend.preview.complete(http.Response('[]', 200));
      await mount(
        tester,
        backend,
        preferences: const {'last_input_path': 'startup-test-input'},
        legacyUser: false,
      );
      expect(find.text('开始体验'), findsOneWidget);
      await tester.tap(find.text('跳过指引'));
      await tester.pump();
      await settleStartup(tester);
      expect(
        (await SharedPreferences.getInstance()).getBool('onboarding_seen'),
        isTrue,
      );
      expect(find.text('开始体验'), findsNothing);

      final summariesBefore = backend.summaryRequests;
      await tester.pump(const Duration(seconds: 10));
      await settleStartup(tester);
      expect(backend.summaryRequests, greaterThan(summariesBefore));
      expect(find.text('开始体验'), findsNothing);
      await cleanup(tester, backend);

      final restarted = StartupBackend()..hasJobs = false;
      restarted.preview.complete(http.Response('[]', 200));
      await mount(
        tester,
        restarted,
        preferences: const {
          'last_input_path': 'startup-test-input',
          'onboarding_seen': true,
        },
        legacyUser: false,
      );
      expect(find.text('开始体验'), findsNothing);
      await cleanup(tester, restarted);
    },
  );

  testWidgets(
    'privacy consent completion opens guide once settings are ready',
    (tester) async {
      final backend = StartupBackend()
        ..hasJobs = false
        ..consent = false;
      backend.preview.complete(http.Response('[]', 200));
      await mount(
        tester,
        backend,
        preferences: const {'last_input_path': 'startup-test-input'},
        legacyUser: false,
      );
      expect(find.text('开始体验'), findsNothing);
      expect(backend.settingsRequests, 0);

      final checkbox = find.byKey(privacyAgreementCheckboxKey);
      for (var i = 0; i < 20; i++) {
        if (checkbox.evaluate().isNotEmpty &&
            tester.widget<CheckboxListTile>(checkbox).enabled == true) {
          break;
        }
        await tester.runAsync(
          () => Future<void>.delayed(const Duration(milliseconds: 10)),
        );
        await tester.pump();
      }
      expect(checkbox, findsOneWidget);
      expect(tester.widget<CheckboxListTile>(checkbox).enabled, isTrue);
      await tester.ensureVisible(checkbox);
      await tester.pump();
      await tester.tap(checkbox);
      await tester.pump();
      final decline = find.byKey(privacyDeclineOptionKey);
      await tester.ensureVisible(decline);
      await tester.pump();
      await tester.tap(decline);
      await tester.pump();
      final save = find.byKey(privacySaveButtonKey);
      await tester.ensureVisible(save);
      await tester.pump();
      expect(tester.widget<FilledButton>(save).onPressed, isNotNull);
      await tester.tap(save);
      await settleStartup(tester);
      expect(backend.settingsRequests, greaterThan(0));
      expect(find.text('开始体验'), findsOneWidget);
      await cleanup(tester, backend);
    },
  );

  testWidgets('settings guide entry opens in the compact layout', (
    tester,
  ) async {
    final backend = StartupBackend()..hasJobs = false;
    backend.preview.complete(http.Response('[]', 200));
    await mount(tester, backend);
    tester.view.physicalSize = const Size(640, 700);
    await tester.pump();
    await tester.tap(find.text('设置').first);
    await tester.pump();
    expect(find.byType(TabBar), findsOneWidget);
    await openGuideFromSettings(tester);
    expect(find.text('开始体验'), findsOneWidget);
    await tester.tap(find.text('跳过指引'));
    await tester.pump();
    await settleStartup(tester);
    expect(find.text('开始体验'), findsNothing);
    await cleanup(tester, backend);
  });

  testWidgets('new users can skip setup, finish the tour and reopen it', (
    tester,
  ) async {
    final backend = StartupBackend()..hasJobs = false;
    await mount(tester, backend, preferences: {}, legacyUser: false);
    Future<void> tap(String name) async {
      await tester.tap(find.text(name).last);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 550));
    }

    await tap('开始体验');
    await tap('稍后下载');
    expect(find.text('选择相机文件夹'), findsOneWidget);
    tester.view.physicalSize = const Size(930, 680);
    await tester.pump();
    await tester.pump();
    void expectPage(int index, Type screen) {
      expect(
        tester
            .widget<NavigationRail>(find.byType(NavigationRail))
            .selectedIndex,
        index,
      );
      expect(find.byType(screen), findsOneWidget);
    }

    await tap('下一步');
    await tap('下一步');
    expectPage(0, StartScreen);
    await tap('下一步');
    expectPage(1, PreviewScreen);
    expect(find.text('看看相机拍到了什么'), findsOneWidget);
    await tap('下一步');
    expectPage(2, SpeciesValidationScreen);
    expect(find.text('核对识别出的物种'), findsOneWidget);
    final filter = find.byKey(const ValueKey('validation-group-filter'));
    expect(tester.widget<FilledButton>(filter).onPressed, isNull);

    await tester.tap(find.byTooltip('上一步'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 550));
    expectPage(1, PreviewScreen);
    await tester.sendKeyEvent(LogicalKeyboardKey.arrowLeft);
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 550));
    expectPage(0, StartScreen);
    await tester.sendKeyEvent(LogicalKeyboardKey.arrowRight);
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 550));
    expectPage(1, PreviewScreen);
    await tester.tapAt(tester.getCenter(find.text('预览').first));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 550));
    expectPage(2, SpeciesValidationScreen);
    Future<void> tapControl(String name) async {
      await tester.tap(find.byKey(ValueKey(name)));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 550));
    }

    await tap('练习人工校验');
    expectPage(2, SpeciesValidationScreen);
    expect(find.byKey(const ValueKey('guide-validation-row')), findsOneWidget);
    expect(find.byKey(const ValueKey('bucket-review-menu')), findsNothing);
    await tester.sendKeyEvent(LogicalKeyboardKey.arrowRight);
    await tester.pump();
    await tap('梅花鹿（需人工校验）');
    expect(
      find.byKey(const ValueKey('guide-validation-review')),
      findsOneWidget,
    );
    await tapControl('bucket-review-menu');
    expect(
      find.byKey(const ValueKey('guide-cr-checkbox-deer-1')),
      findsOneWidget,
    );
    await tapControl('cr-checkbox-deer-1');
    await tester.enterText(
      find.byKey(const ValueKey('cr-species-input')),
      '梅花鹿',
    );
    await tester.pump();
    await tap('批量赋标（2 框）');
    await tap('确认联动赋标（2 框）');
    expect(find.textContaining('校验完成！'), findsOneWidget);
    await tap('练习标空误检');
    expectPage(2, SpeciesValidationScreen);
    final photo = tester.getRect(find.byType(DetectionImageViewport));
    await tester.tapAt(
      Offset(photo.left + photo.width * .86, photo.center.dy),
      kind: PointerDeviceKind.mouse,
      buttons: kSecondaryMouseButton,
    );
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 550));
    await tap('联动标空');
    await tap('连拍组对应框');
    await tap('全选');
    await tap('保留单个框');
    await tap('批量标空（3 框）');
    await tap('确认标空（3 框）');
    expect(find.textContaining('3 个示例误检框标空'), findsOneWidget);
    expect(
      tester
          .widget<DetectionImageViewport>(find.byType(DetectionImageViewport))
          .visibleBoxes,
      hasLength(1),
    );
    expect(find.text('给同簇的鹿赋标'), findsNothing);
    expect(find.byKey(const ValueKey('guide-practice-finish')), findsOneWidget);
    await tap('下一步');
    expectPage(2, SpeciesValidationScreen);
    expect(find.text('9 / 9'), findsOneWidget);
    await tap('返回');
    expect(find.text('8 / 9'), findsOneWidget);
    expect(find.byKey(const ValueKey('guide-practice-finish')), findsOneWidget);
    await tap('下一步');
    expect(find.byKey(const ValueKey('guide-practice-link')), findsOneWidget);
    await tapControl('bucket-review-menu');
    await tester.tap(
      find.byKey(const ValueKey('cr-target-tree-1')),
      kind: PointerDeviceKind.mouse,
      buttons: kSecondaryMouseButton,
    );
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 550));
    await tapControl('anomaly-link-single');
    await tapControl('cr-link-camera-confirm');
    await tapControl('fp-select-all');
    await tapControl('fp-batch-submit');
    await tapControl('fp-confirm-cross-group');
    await tapControl('fp-confirm-batch');
    await tap('历史误检记忆');
    await tapControl('fp-forget-rule-0');
    await tapControl('fp-settings-save');
    await tap('完成');
    expectPage(2, SpeciesValidationScreen);
    expect(tester.widget<FilledButton>(filter).onPressed, isNotNull);
    expect(
      (await SharedPreferences.getInstance()).getBool('onboarding_seen'),
      isTrue,
    );
    expect(backend.installs, isEmpty);
    expect(backend.savedSettings.containsKey('dino_runtime_choice'), isFalse);
    await openGuideFromSettings(tester);
    expect(find.text('开始体验'), findsOneWidget);
    await tap('跳过指引');
    expect(find.text('开始体验'), findsNothing);
    await cleanup(tester, backend);
  });

  for (final (label, choice) in [
    ('自动', 'auto'),
    ('LiteRT', 'cpu'),
    ('PyTorch', 'gpu'),
  ]) {
    testWidgets(
      'onboarding confirms and persists $choice before installation',
      (tester) async {
        final backend = StartupBackend()..hasJobs = false;
        await mount(tester, backend, preferences: {}, legacyUser: false);
        Future<void> tap(String text) async {
          await tester.tap(find.text(text).last);
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 500));
        }

        await tap('开始体验');
        if (choice != 'auto') await tap(label);
        await tap('下载并安装');
        await tap('取消');
        expect(backend.installs, isEmpty);
        expect(
          backend.savedSettings.containsKey('dino_runtime_choice'),
          isFalse,
        );
        await tap('下载并安装');
        await tap('开始安装');
        await settleStartup(tester);
        expect(backend.installs, [choice]);
        expect(find.text('继续体验'), findsOneWidget);
        await cleanup(tester, backend);
      },
    );
  }

  testWidgets(
    'onboarding skips a matching healthy component and respects dismissal',
    (tester) async {
      final backend = StartupBackend()
        ..hasJobs = false
        ..dinoStatusPayload = {
          'installed': true,
          'healthy': true,
          'encoder_backend': 'litert',
          'resolved_runtime_choice': 'cpu',
        };
      await mount(tester, backend, preferences: {'onboarding_seen': true});
      expect(find.text('开始体验'), findsNothing);
      await openGuideFromSettings(tester);
      for (final label in ['开始体验', 'LiteRT', '下载并安装']) {
        await tester.tap(find.text(label).last);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 500));
      }
      expect(find.textContaining('无需重复下载'), findsOneWidget);
      expect(backend.installs, isEmpty);
      await cleanup(tester, backend);
    },
  );

  testWidgets(
    'cleanup drains queued preview cache writes',
    (tester) async {
      final backend = StartupBackend();
      for (var i = 0; i < 8; i++) {
        unawaited(backend.previewCache.write('queued-$i', const []));
      }
      await cleanup(tester, backend);
      expect(backend.cacheDirectory.existsSync(), isFalse);
    },
    timeout: const Timeout(Duration(seconds: 30)),
  );

  testWidgets(
    'startup and idle polling keep histories out of shell critical path',
    (tester) async {
      final backend = StartupBackend()
        ..healthResponse = Completer<http.Response>();
      await mount(tester, backend);
      expect(backend.settingsRequests, 0);
      expect(backend.dinoStatusRequests, 0);
      expect(
        find.text('Neri ${frontendVersion.split(RegExp(r'[-_+(]')).first}'),
        findsOneWidget,
      );
      backend.healthResponse!.complete(http.Response('{}', 200));
      await settleStartup(tester);
      expect(
        find.text('Neri ${frontendVersion.split(RegExp(r'[-_+(]')).first}'),
        findsOneWidget,
      );
      expect(backend.settingsRequests, 2);
      expect(backend.dinoStatusRequests, 1);
      expect(find.byType(SettingsScreen, skipOffstage: false), findsNothing);
      expect(backend.summaryRequests, 1);
      expect(backend.previewRequests, 1);
      expect(backend.details, isEmpty);
      expect(find.text('程序启动中'), findsNothing);
      // Histories render only in their dialog; startup has no global spinner.
      expect(find.byType(LinearProgressIndicator), findsNothing);
      await tester.pump(const Duration(seconds: 2));
      await settleStartup(tester);
      expect(backend.summaryRequests, greaterThanOrEqualTo(2));
      expect(backend.details, isEmpty);
      final history = find.byTooltip('任务历史');
      await tester.ensureVisible(history);
      await tester.pump();
      await tester.tap(history);
      await tester.pump(const Duration(milliseconds: 300));
      expect(find.byType(LinearProgressIndicator), findsNWidgets(2));
      expect(backend.details, isEmpty);
      await tester.tap(find.text('history'));
      await tester.pump();
      await settleStartup(tester);
      expect(backend.details, ['history']);
      expect(
        tester.widget<StartScreen>(find.byType(StartScreen)).failedJobDetailIds,
        isEmpty,
      );
      await tester.tap(find.byTooltip('关闭任务历史'));
      await tester.pump(const Duration(milliseconds: 300));
      backend.processed++;
      await tester.pump(const Duration(seconds: 2));
      await settleStartup(tester);
      expect(backend.details, ['history']);
      await tester.tap(find.text('设置').first);
      await tester.pump();
      await settleStartup(tester);
      expect(find.byType(SettingsScreen), findsOneWidget);
      expect(backend.dinoStatusRequests, 2);
      await cleanup(tester, backend);
    },
  );

  testWidgets(
    'idle job polling pauses while minimized and resumes on restore',
    (tester) async {
      final backend = StartupBackend()..hasJobs = false;
      await mount(tester, backend, preferences: {});
      Future<void> sendWindowEvent(String event) async {
        await TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .handlePlatformMessage(
              'window_manager',
              const StandardMethodCodec().encodeMethodCall(
                MethodCall('onEvent', {'eventName': event}),
              ),
              null,
            );
      }

      final startupSummaries = backend.summaryRequests;
      await tester.pump(const Duration(seconds: 2));
      expect(backend.summaryRequests, startupSummaries);
      await tester.pump(const Duration(seconds: 8));
      expect(backend.summaryRequests, startupSummaries + 1);

      await sendWindowEvent('minimize');
      await tester.pump(const Duration(seconds: 10));
      expect(backend.summaryRequests, startupSummaries + 1);

      backend.hasJobs = true;
      await sendWindowEvent('restore');
      await tester.pump();
      expect(backend.summaryRequests, startupSummaries + 2);

      await sendWindowEvent('minimize');
      await tester.pump(const Duration(seconds: 2));
      expect(backend.summaryRequests, startupSummaries + 3);
      await cleanup(tester, backend);
    },
  );

  testWidgets('startup requests settings and job summaries concurrently', (
    tester,
  ) async {
    final settings = Completer<void>();
    final summaries = Completer<void>();
    final backend = StartupBackend()
      ..initialSettingsGate = settings
      ..summariesGate = summaries;
    try {
      await mount(tester, backend, preferences: {});
      expect(backend.gpuProbeRequests, [false]);
      expect(backend.summaryRequests, 1);

      settings.complete();
      await tester.pump();
      expect(backend.gpuProbeRequests, [false]);

      summaries.complete();
      await settleStartup(tester);
      expect(backend.gpuProbeRequests, [false, true]);
      expect(backend.details, isEmpty);
      expect(find.text('程序启动中'), findsNothing);
    } finally {
      if (!settings.isCompleted) settings.complete();
      if (!summaries.isCompleted) summaries.complete();
      await cleanup(tester, backend);
    }
  });

  testWidgets('slow GPU detection does not hold the shell or history polling', (
    tester,
  ) async {
    final backend = StartupBackend()
      ..gpuSettingsResponse = Completer<http.Response>();
    await mount(tester, backend);
    expect(backend.gpuProbeRequests, [false, true]);
    expect(find.text('程序启动中'), findsNothing);
    final start = tester.widget<StartScreen>(find.byType(StartScreen));
    expect(start.settings, isNotNull);
    expect(start.settings!.gpuAvailable, isFalse);
    final summaries = backend.summaryRequests;
    await tester.pump(const Duration(seconds: 2));
    await settleStartup(tester);
    expect(backend.summaryRequests, greaterThan(summaries));
    expect(backend.details, isEmpty);
    backend.gpuSettingsResponse!.complete(
      http.Response('{"gpu_available":true}', 200),
    );
    await settleStartup(tester);
    expect(
      tester
          .widget<StartScreen>(find.byType(StartScreen))
          .settings!
          .gpuAvailable,
      isTrue,
    );
    await cleanup(tester, backend);
  });

  testWidgets(
    'delayed GPU probe publishes encoder and per-model TensorRT compatibility',
    (tester) async {
      final backend = StartupBackend()
        ..gpuSettingsResponse = Completer<http.Response>()
        ..tensorrtEncoderAvailable = true
        ..availableClassificationModels = <Map<String, dynamic>>[
          {
            'name': 'TGEF',
            'path': 'res/model/cls/tgef.neri.json',
            'kind': 'cls',
            'backend': 'dinov3',
            'encoder_backend': 'pytorch',
            'inference_recipe': 'tgef',
            'tensorrt_encoder_compatible': true,
          },
        ];
      await mount(tester, backend);
      final initial = tester
          .widget<StartScreen>(find.byType(StartScreen))
          .settings!;
      expect(initial.tensorrtEncoderAvailable, isFalse);
      expect(
        initial.availableClassificationModels.single.tensorrtEncoderCompatible,
        isFalse,
      );

      backend.gpuSettingsResponse!.complete(
        http.Response(
          jsonEncode({
            'gpu_available': true,
            'nvidia_gpu_available': true,
            'tensorrt_available': false,
            'tensorrt_encoder_available': true,
            'available_classification_models':
                backend.availableClassificationModels,
          }),
          200,
        ),
      );
      await settleStartup(tester);

      final probed = tester
          .widget<StartScreen>(find.byType(StartScreen))
          .settings!;
      expect(probed.tensorrtEncoderAvailable, isTrue);
      expect(
        probed.availableClassificationModels.single.tensorrtEncoderCompatible,
        isTrue,
      );
      await cleanup(tester, backend);
    },
  );

  testWidgets('a late preference response preserves a newer GPU probe', (
    tester,
  ) async {
    final backend = StartupBackend()
      ..hasJobs = false
      ..gpuSettingsResponse = Completer<http.Response>()
      ..preferenceOnlyResponse = true;
    backend.preview.complete(http.Response('[]', 200));
    await mount(tester, backend);
    final gate = backend.settingsWriteGate = Completer<void>();
    try {
      await tester.tap(find.text('校验').first);
      await tester.pump();
      await tester
          .widget<SpeciesValidationScreen>(find.byType(SpeciesValidationScreen))
          .onQuickMarkUsed('赤狐');
      await tester.pump(const Duration(milliseconds: 650));
      expect(backend.activeSettingsWrites, 1);
      backend.gpuSettingsResponse!.complete(
        http.Response(
          jsonEncode({
            'gpu_available': true,
            'nvidia_gpu_available': true,
            'tensorrt_encoder_available': true,
            'available_classification_models': [
              {
                'name': 'TGEF',
                'path': 'res/model/cls/tgef.neri.json',
                'kind': 'cls',
                'backend': 'dinov3',
                'tensorrt_encoder_compatible': true,
              },
            ],
          }),
          200,
        ),
      );
      await tester.pump();
      await tester.tap(find.text('开始').first);
      await tester.pump();
      StartScreen start() =>
          tester.widget<StartScreen>(find.byType(StartScreen));
      expect(start().settings!.gpuAvailable, isTrue);
      gate.complete();
      await settleStartup(tester);
      final saved = start().settings!;
      expect(saved.gpuAvailable, isTrue);
      expect(saved.nvidiaGpuAvailable, isTrue);
      expect(saved.tensorrtEncoderAvailable, isTrue);
      expect(
        saved.availableClassificationModels.single.tensorrtEncoderCompatible,
        isTrue,
      );
      expect(backend.savedSettings['quick_mark_usage_counts'], {'赤狐': 1});
    } finally {
      if (!gate.isCompleted) gate.complete();
      await cleanup(tester, backend);
    }
  });

  testWidgets('NVIDIA probe promotes Larch and respects saved manual modes', (
    tester,
  ) async {
    const lite = 'res/model/detect/bundled/MDV6.tflite';
    const pt = 'res/model/detect/user/MDV6.pt';
    const larch = 'res/model/detect/user/larch.pt';
    final backend = StartupBackend()
      ..gpuAvailable = true
      ..pytorchAvailable = true
      ..acceleratorModel = larch
      ..availableModels = [
        {
          'name': 'MDV6',
          'path': lite,
          'backend': 'litert',
          'supports_video_all': false,
        },
        {'name': 'MDV6', 'path': pt, 'backend': 'yolo'},
        {'name': 'Larch', 'path': larch, 'backend': 'yolo'},
      ];
    backend.savedSettings.addAll({
      'selected_model': lite,
      'imgsz': 1920,
      'use_fp16': false,
      'video_mode': 'fast',
    });
    await mount(tester, backend);
    StartScreen start() => tester.widget<StartScreen>(find.byType(StartScreen));
    expect(modelAccelerationModeFromSettings(start().settings), 'auto');
    expect(start().selectedModelPath, larch);
    expect(start().useFp16, isTrue);
    final status = find.byKey(const ValueKey('model-acceleration-status'));
    final selector = find.byKey(const ValueKey('model-acceleration-selector'));
    expect(find.text('模型加速选项'), findsNothing);
    expect(status, findsNothing);
    expect(find.text('仅影响探测后端'), findsNothing);
    expect(
      find.descendant(
        of: find.byKey(const ValueKey('current-detection-backend')),
        matching: find.textContaining('TensorRT FP16'),
      ),
      findsOneWidget,
    );
    Future<void> choose(String label) async {
      await tester.tap(find.text('设置').first);
      await tester.pump();
      await settleStartup(tester);
      expect(find.text('模型加速选项'), findsOneWidget);
      expect(status, findsOneWidget);
      await tester.ensureVisible(selector);
      await tester.pump();
      await tester.tap(selector);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 300));
      final option = find.widgetWithText(MenuItemButton, label);
      await tester.ensureVisible(option);
      await tester.pump();
      await tester.tap(option);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 350));
      await tester.tap(find.text('开始').first);
      await tester.pump();
      expect(status, findsNothing);
      expect(selector, findsNothing);
    }

    for (final entry in [
      ('litert', lite, 'LiteRT'),
      ('pytorch', pt, 'PyTorch'),
      ('tensorrt_fp16', larch, 'TensorRT FP16'),
      ('auto', larch, '自动'),
    ]) {
      await choose(entry.$3);
      await settleStartup(tester);
      expect(modelAccelerationModeFromSettings(start().settings), entry.$1);
      expect(start().selectedModelPath, entry.$2);
      expect(backend.savedSettings['selected_model'], entry.$2);
      expect(backend.savedSettings['model_acceleration'], entry.$1);
      expect(backend.savedSettings['use_fp16'], isFalse);
      expect(backend.savedSettings['imgsz'], 1920);
    }
    // Submitting immediately after switching pages must use the new choice,
    // even when the settings response has not arrived yet.
    backend.settingsWriteGate = Completer<void>();
    await choose('LiteRT');
    start().onCreateJob();
    await tester.pump();
    expect(backend.submittedOptions, isEmpty);
    backend.settingsWriteGate!.complete();
    await settleStartup(tester);
    expect(backend.submittedOptions.single['model_acceleration'], 'litert');
    expect(backend.submittedOptions.single['model_path'], lite);
    expect(backend.submittedOptions.single['use_fp16'], isFalse);
    await cleanup(tester, backend);

    final reopened = StartupBackend()
      ..gpuAvailable = true
      ..pytorchAvailable = true
      ..acceleratorModel = larch
      ..availableModels = backend.availableModels;
    reopened.savedSettings.addAll(backend.savedSettings);
    await mount(tester, reopened);
    expect(modelAccelerationModeFromSettings(start().settings), 'litert');
    expect(start().selectedModelPath, lite);
    expect(start().useFp16, isFalse);
    expect(status, findsNothing);
    start().onVidStrideChanged(8);
    await tester.pump(const Duration(milliseconds: 350));
    await settleStartup(tester);
    expect(reopened.savedSettings['vid_stride'], 8);
    expect(reopened.accelerationWrites, 0);
    expect(modelAccelerationModeFromSettings(start().settings), 'litert');
    await cleanup(tester, reopened);
  });

  for (final entry in [
    ('auto', 'larch.pt', 'TensorRT FP16'),
    ('litert', 'MDV6.tflite', 'LiteRT'),
    ('pytorch', 'MDV6.pt', 'PyTorch'),
    ('tensorrt_fp16', 'larch.pt', 'TensorRT FP16'),
  ]) {
    testWidgets(
      'NVIDIA probe respects the saved acceleration preference $entry',
      (tester) async {
        const lite = 'MDV6.tflite';
        const pt = 'MDV6.pt';
        const larch = 'larch.pt';
        final backend = StartupBackend()
          ..gpuAvailable = true
          ..pytorchAvailable = true
          ..acceleratorModel = larch
          ..availableModels = [
            {
              'name': 'MDV6',
              'path': lite,
              'backend': 'litert',
              'supports_video_all': false,
            },
            {'name': 'MDV6', 'path': pt, 'backend': 'yolo'},
            {'name': 'Larch', 'path': larch, 'backend': 'yolo'},
          ];
        backend.savedSettings.addAll({
          'selected_model': lite,
          'model_acceleration': entry.$1,
          'imgsz': 1920,
          'use_fp16': false,
          'video_mode': 'fast',
        });
        await mount(tester, backend);
        final start = tester.widget<StartScreen>(find.byType(StartScreen));
        expect(start.selectedModelPath, entry.$2);
        expect(find.text('当前后端 · ${entry.$3}'), findsOneWidget);
        expect(
          find.byKey(const ValueKey('model-acceleration-selector')),
          findsNothing,
        );
        expect(backend.savedSettings['use_fp16'], isFalse);
        expect(backend.savedSettings['imgsz'], 1920);
        await cleanup(tester, backend);
      },
    );
  }

  testWidgets(
    'FP16 persists the last start-page choice and restores it after the GPU probe',
    (tester) async {
      final backend = StartupBackend()..gpuAvailable = true;
      await mount(tester, backend);
      StartScreen start() =>
          tester.widget<StartScreen>(find.byType(StartScreen));
      expect(start().useFp16, isFalse);
      backend.settingsWriteGate = Completer<void>();
      start().onUseFp16Changed(true);
      start().onUseFp16Changed(false);
      backend.settingsWriteGate!.complete();
      await settleStartup(tester);
      expect(backend.savedSettings['use_fp16'], false);
      start().onUseFp16Changed(true);
      await settleStartup(tester);
      expect(backend.savedSettings['use_fp16'], true);
      await cleanup(tester, backend);

      final reopened = StartupBackend()
        ..gpuSettingsResponse = Completer<http.Response>();
      reopened.savedSettings.addAll(backend.savedSettings);
      await mount(tester, reopened);
      expect(start().useFp16, isFalse);
      expect(start().settings!.settings['use_fp16'], true);
      reopened.gpuSettingsResponse!.complete(
        http.Response('{"gpu_available":true}', 200),
      );
      await settleStartup(tester);
      expect(start().useFp16, isTrue);
      start().onUseFp16Changed(false);
      await settleStartup(tester);
      expect(reopened.savedSettings['use_fp16'], false);
      await cleanup(tester, reopened);
    },
  );

  testWidgets('start screen persists video mode and stride changes', (
    tester,
  ) async {
    const detectorPath = 'res/model/detect/sync/MDV6-yolov10-c.pt';
    const classifierPath = 'res/model/cls/user/Neri-TGEF-48.neri.json';
    final backend = StartupBackend()
      ..pytorchAvailable = true
      ..availableModels = <Map<String, dynamic>>[
        <String, dynamic>{
          'name': 'MDV6-yolov10-c',
          'path': detectorPath,
          'kind': 'detect',
          'supports_video_fast': true,
          'supports_video_all': true,
        },
      ]
      ..availableClassificationModels = <Map<String, dynamic>>[
        <String, dynamic>{
          'name': 'Neri-TGEF-48',
          'path': classifierPath,
          'kind': 'cls',
          'backend': 'dinov3',
          'encoder_backend': 'pytorch',
          'inference_recipe': 'tgef',
          'requires_detector': true,
          'supports_video_fast': true,
          'supports_video_all': true,
        },
      ];
    backend.savedSettings.addAll(<String, dynamic>{
      'selected_model': detectorPath,
      'selected_classification_model': classifierPath,
      'video_mode': 'fast',
      'vid_stride': 3,
    });

    await mount(tester, backend);
    StartScreen start() => tester.widget<StartScreen>(find.byType(StartScreen));
    expect(start().videoMode, 'fast');

    start().onVideoModeChanged('all');
    await tester.pump();
    expect(start().videoMode, 'all');

    start().onVidStrideChanged(1);
    await tester.pump(const Duration(milliseconds: 350));
    await settleStartup(tester);

    expect(backend.savedSettings['video_mode'], 'all');
    expect(backend.savedSettings['vid_stride'], 1);
    await cleanup(tester, backend);
  });

  testWidgets(
    'running detail advancing during request succeeds and retry recovers',
    (tester) async {
      final backend = StartupBackend();
      await mount(tester, backend);
      var screen = tester.widget<StartScreen>(find.byType(StartScreen));
      backend.failDetails = true;
      screen.onJobExpansionChanged!(screen.jobs.last, true);
      await tester.pump();
      await settleStartup(tester);
      screen = tester.widget<StartScreen>(find.byType(StartScreen));
      expect(screen.failedJobDetailIds, contains('running'));
      expect(screen.loadingJobDetailIds, isEmpty);
      backend.failDetails = false;
      backend.advanceDuringDetail = true;
      screen.onRetryJobDetails!(screen.jobs.last);
      await tester.pump();
      await settleStartup(tester);
      screen = tester.widget<StartScreen>(find.byType(StartScreen));
      expect(screen.failedJobDetailIds, isEmpty);
      expect(screen.loadingJobDetailIds, isEmpty);
      expect(backend.details, ['running', 'running']);
      await cleanup(tester, backend);
    },
  );

  testWidgets('auto group rules remain interactive in a short dialog', (
    tester,
  ) async {
    final backend = StartupBackend()..savedSettings['auto_group'] = true;
    await mount(tester, backend);
    await tester.tap(find.text('设置').first);
    await tester.pumpAndSettle();
    await tester.tap(find.text('基础设置').first);
    await tester.pumpAndSettle();
    final rules = find.byType(SummaryDialogButton).first;
    await tester.ensureVisible(rules);
    await tester.pumpAndSettle();
    await tester.tap(rules);
    await tester.pumpAndSettle();
    tester.view.physicalSize = const Size(600, 450);
    await tester.pumpAndSettle();
    expect(find.text('自动识别连拍张数'), findsOneWidget);
    expect(
      find.descendant(
        of: find.byType(AlertDialog),
        matching: find.byType(Slider),
      ),
      findsNWidgets(2),
    );
    await tester.tap(find.text('取消'));
    await tester.pumpAndSettle();
    expect(find.byType(AlertDialog), findsNothing);
    await cleanup(tester, backend);
  });

  testWidgets('compact settings menu keeps the selected section on resize', (
    tester,
  ) async {
    final backend = StartupBackend();
    await mount(tester, backend);
    tester.view.physicalSize = const Size(640, 700);
    await tester.pump();
    await tester.tap(find.text('设置').first);
    await settleStartup(tester);
    await tester.tap(find.byTooltip('切换设置分区'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 400));
    await tester.tap(find.widgetWithText(CheckedPopupMenuItem<int>, '外观主题'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 400));
    await settleStartup(tester);
    expect(find.text('外观与主题'), findsOneWidget);
    expect(find.text('新手指引'), findsOneWidget);
    expect(find.byType(TabBar), findsOneWidget);
    tester.view.physicalSize = const Size(1280, 800);
    await tester.pump();
    expect(find.byType(NavigationDrawer), findsOneWidget);
    expect(find.text('外观与主题'), findsOneWidget);
    expect(find.text('新手指引'), findsOneWidget);
    expect(find.byTooltip('切换设置分区'), findsNothing);
    expect(tester.takeException(), isNull);
    await cleanup(tester, backend);
  });

  testWidgets('opening preview then validation loads current job details', (
    tester,
  ) async {
    final backend = StartupBackend();
    await mount(tester, backend, preferences: const {'last_input_path': ''});
    expect(backend.details, isEmpty);
    await tester.tap(find.text('预览').first);
    await tester.pump();
    await settleStartup(tester);
    expect(backend.details.toSet(), {'history', 'running'});
    backend.processed++;
    await tester.tap(find.text('校验').first);
    await tester.pump();
    await settleStartup(tester);
    expect(backend.details.where((id) => id == 'running').length, 2);
    await cleanup(tester, backend);
  });

  for (final page in ['预览', '校验']) {
    testWidgets('first opening $page shows loading until media arrives', (
      tester,
    ) async {
      final backend = StartupBackend();
      await mount(tester, backend);
      await tester.tap(find.text(page).first);
      await tester.pump();
      await settleStartup(tester);
      if (page == '预览') {
        expect(find.byType(LinearProgressIndicator), findsNothing);
        expect(find.byType(ExpressiveLoadingIndicator), findsOneWidget);
        expect(find.byIcon(Icons.image_search_rounded), findsOneWidget);
        expect(find.text('正在读取预览图像…'), findsOneWidget);
        expect(find.text('暂无预览图像。'), findsNothing);
        final refresh = find.widgetWithText(FilledButton, '重新获取');
        expect(tester.widget<FilledButton>(refresh).onPressed, isNull);
        expect(
          find.descendant(
            of: refresh,
            matching: find.byType(CircularProgressIndicator),
          ),
          findsOneWidget,
        );
      } else {
        expect(find.byType(LinearProgressIndicator), findsNothing);
        expect(find.byType(ExpressiveLoadingIndicator), findsOneWidget);
        expect(find.byIcon(Icons.fact_check_outlined), findsOneWidget);
        expect(find.text('正在读取待校验图像…'), findsOneWidget);
        expect(find.text('暂无待校验图像。'), findsNothing);
        final refresh = find.widgetWithText(FilledButton, '重新获取');
        expect(tester.widget<FilledButton>(refresh).onPressed, isNull);
        expect(
          find.descendant(
            of: refresh,
            matching: find.byType(CircularProgressIndicator),
          ),
          findsOneWidget,
        );
      }
      backend.preview.complete(
        http.Response(
          jsonEncode([
            {
              'filename': 'first.jpg',
              'path':
                  '${Directory('startup-test-input').absolute.path}/first.jpg',
              'file_type': 'jpg',
            },
          ]),
          200,
        ),
      );
      await settleStartup(tester);
      expect(find.byType(LinearProgressIndicator), findsNothing);
      expect(find.byIcon(Icons.open_in_new_rounded), findsWidgets);
      expect(tester.takeException(), isNull);
      await cleanup(tester, backend);
    });
  }

  testWidgets('privacy consent continues to gate settings and jobs', (
    tester,
  ) async {
    final backend = StartupBackend()..consent = false;
    await mount(tester, backend, preferences: {}, legacyUser: false);
    expect(find.text('开始体验'), findsNothing);
    expect(backend.settingsRequests, 0);
    expect(backend.summaryRequests, 0);
    expect(backend.previewRequests, 0);
    await cleanup(tester, backend);
  });

  testWidgets(
    'silent poll after backend disconnect refreshes settings and component status even when jobs are unchanged',
    (tester) async {
      final backend = StartupBackend()
        ..dinoStatusPayload = <String, dynamic>{
          'installed': false,
          'healthy': false,
          'display_name': 'Neri1.2preview',
          'message': 'Neri1.2preview 未安装。',
        };
      await mount(tester, backend);
      backend.preview.complete(http.Response('[]', 200));
      await settleStartup(tester);

      await tester.tap(find.text('设置').first);
      await settleStartup(tester);
      await tester.tap(find.text('环境维护').first);
      await settleStartup(tester);
      expect(find.text('Neri1.2preview 未安装。'), findsOneWidget);

      final summariesBefore = backend.summaryRequests;
      final settingsBefore = backend.settingsRequests;
      final dinoBefore = backend.dinoStatusRequests;

      // Normal online silent poll must not reload settings or re-check DINO status.
      await tester.pump(const Duration(seconds: 2));
      await settleStartup(tester);
      expect(backend.summaryRequests, greaterThan(summariesBefore));
      expect(backend.settingsRequests, settingsBefore);
      expect(backend.dinoStatusRequests, dinoBefore);

      // Backend goes offline during silent poll -> UI marks backend not ready.
      backend.offline = true;
      await tester.pump(const Duration(seconds: 2));
      await settleStartup(tester);
      expect(find.text('等待后端就绪...'), findsOneWidget);

      final settingsOffline = backend.settingsRequests;
      final dinoOffline = backend.dinoStatusRequests;

      // Backend returns with identical jobs, updated torch/models, and installed DINOv3.
      backend.offline = false;
      backend.pytorchAvailable = true;
      backend.availableModels = <Map<String, dynamic>>[
        {
          'name': 'MDV6-yolov10-c',
          'path': 'res/model/detect/sync/MDV6-yolov10-c.pt',
          'source': 'sync',
          'kind': 'detect',
          'backend': 'yolo',
        },
      ];
      backend.availableClassificationModels = <Map<String, dynamic>>[
        {
          'name': 'Neri1.2preview',
          'path': 'res/model/DINOv3/Neri1.2preview.neri.json',
          'source': 'user',
          'kind': 'cls',
          'backend': 'dinov3',
          'encoder_backend': 'pytorch',
        },
      ];
      backend.dinoStatusPayload = <String, dynamic>{
        'installed': true,
        'healthy': true,
        'display_name': 'Neri1.2preview',
        'encoder_backend': 'pytorch',
        'runtime_choice': 'gpu',
        'resolved_runtime_choice': 'gpu',
        'message': 'Neri1.2preview 已安装。',
      };

      await tester.pump(const Duration(seconds: 2));
      await settleStartup(tester);

      expect(find.text('等待后端就绪...'), findsNothing);
      expect(find.text('Neri1.2preview 已安装。'), findsOneWidget);
      expect(backend.settingsRequests, settingsOffline + 1);
      expect(backend.dinoStatusRequests, dinoOffline + 1);

      final settingsScreen = tester.widget<SettingsScreen>(
        find.byType(SettingsScreen),
      );
      expect(settingsScreen.backendReady, isTrue);
      expect(settingsScreen.settings?.pytorchAvailable, isTrue);
      expect(
        settingsScreen.settings?.availableClassificationModels.any(
          (model) => model.path == 'res/model/DINOv3/Neri1.2preview.neri.json',
        ),
        isTrue,
      );

      // Subsequent normal poll while online remains quiet on settings & DINO status.
      await tester.pump(const Duration(seconds: 2));
      await settleStartup(tester);
      expect(backend.settingsRequests, settingsOffline + 1);
      expect(backend.dinoStatusRequests, dinoOffline + 1);

      await cleanup(tester, backend);
    },
  );

  testWidgets(
    'settings saves serialize FIFO so slow responses cannot clobber newer edits',
    (tester) async {
      final backend = StartupBackend()
        ..gpuAvailable = true
        ..savedSettings.addAll(<String, dynamic>{
          'use_fp16': false,
          'video_mode': 'fast',
        });
      await mount(tester, backend);
      StartScreen start() =>
          tester.widget<StartScreen>(find.byType(StartScreen));

      // Trigger two overlapping start-settings saves while the first PUT is blocked.
      backend.settingsWriteGate = Completer<void>();
      start().onUseFp16Changed(true);
      await tester.pump();
      start().onVideoModeChanged('skip');
      await tester.pump();
      expect(backend.activeSettingsWrites, 1);

      backend.settingsWriteGate!.complete();
      await settleStartup(tester);

      expect(backend.maxConcurrentSettingsWrites, 1);
      expect(backend.savedSettings['use_fp16'], isTrue);
      expect(backend.savedSettings['video_mode'], 'skip');
      expect(start().useFp16, isTrue);
      expect(start().videoMode, 'skip');

      await cleanup(tester, backend);
    },
  );

  testWidgets('slow start settings saves preserve quick marks and undo', (
    tester,
  ) async {
    const countsKey = 'quick_mark_usage_counts';
    const historyKey = 'quick_mark_recent_history';
    final backend = StartupBackend()..hasJobs = false;
    backend.preview.complete(http.Response('[]', 200));
    await mount(tester, backend);

    SpeciesValidationScreen validation() => tester
        .widget<SpeciesValidationScreen>(find.byType(SpeciesValidationScreen));

    Future<Completer<void>> holdStartSave(int stride) async {
      final gate = backend.settingsWriteGate = Completer<void>();
      final start = tester.widget<StartScreen>(find.byType(StartScreen));
      start.onVidStrideChanged(stride);
      await tester.pump(const Duration(milliseconds: 300));
      expect(backend.activeSettingsWrites, 1);
      await tester.tap(find.text('校验').first);
      await tester.pump();
      return gate;
    }

    try {
      final firstSave = await holdStartSave(4);
      await validation().onQuickMarkUsed('赤狐');
      await tester.pump();
      expect(validation().quickMarkRecentHistory, ['赤狐']);
      expect(validation().quickMarkUsageCounts, {'赤狐': 1});

      await tester.pump(const Duration(milliseconds: 200));
      firstSave.complete();
      await tester.pump();
      expect(backend.activeSettingsWrites, 0);
      expect(backend.settingsPutPayloads, hasLength(1));

      await validation().onQuickMarkUsed('灰雁');
      await tester.pump(const Duration(milliseconds: 600));
      expect(backend.settingsPutPayloads, hasLength(2));
      expect(backend.settingsPutPayloads.last[countsKey], {'赤狐': 1, '灰雁': 1});
      expect(backend.settingsPutPayloads.last[historyKey], ['赤狐', '灰雁']);

      await tester.tap(find.text('开始').first);
      await tester.pump();
      final secondSave = await holdStartSave(5);
      await validation().onQuickMarkReverted('灰雁');
      await tester.pump(const Duration(milliseconds: 200));
      secondSave.complete();
      await tester.pump();
      expect(backend.activeSettingsWrites, 0);
      expect(backend.settingsPutPayloads, hasLength(3));

      await validation().onQuickMarkUsed('豹猫');
      await tester.pump(const Duration(milliseconds: 600));
      expect(backend.settingsPutPayloads, hasLength(4));
      expect(backend.settingsPutPayloads.last[countsKey], {'赤狐': 1, '豹猫': 1});
      expect(backend.settingsPutPayloads.last[historyKey], ['赤狐', '豹猫']);
    } finally {
      final gate = backend.settingsWriteGate;
      if (gate != null && !gate.isCompleted) gate.complete();
      await cleanup(tester, backend);
    }
  });

  testWidgets('startup shares one preferences load and restores last input', (
    tester,
  ) async {
    final backend = StartupBackend()..hasJobs = false;
    backend.preview.complete(http.Response('[]', 200));
    var loads = 0;
    final preferencesStore = StartupPreferences(
      loader: () async {
        loads++;
        return SharedPreferences.getInstance();
      },
    );

    await mount(
      tester,
      backend,
      preferences: const {
        'last_input_path': 'startup-test-input',
        'onboarding_seen': true,
      },
      preferencesStore: preferencesStore,
    );

    expect(loads, 1);
    expect(backend.previewPaths, contains('startup-test-input'));
    await cleanup(tester, backend);
  });

  testWidgets(
    'switching result pages rescans when recursive watching is unavailable',
    (tester) async {
      final backend = StartupBackend()..hasJobs = false;
      backend.preview.complete(http.Response('[]', 200));
      await mount(tester, backend);

      await tester.tap(find.text('预览').first);
      await tester.pump();
      await settleStartup(tester);
      final requestsBeforeSwitch = backend.previewRequests;
      backend.refreshedPreview = Completer<http.Response>()
        ..complete(
          http.Response(
            jsonEncode([
              {
                'filename': 'new-after-open.jpg',
                'file_type': 'jpg',
                'path':
                    '${Directory('startup-test-input').absolute.path}/new-after-open.jpg',
              },
            ]),
            200,
            headers: const {'content-type': 'application/json;charset=utf-8'},
          ),
        );

      await tester.tap(find.text('校验').first);
      await tester.pump();
      await settleStartup(tester);

      expect(backend.previewRequests, requestsBeforeSwitch + 1);
      final page = tester.widget<SpeciesValidationScreen>(
        find.byType(SpeciesValidationScreen),
      );
      expect(
        page.items.map((item) => item.filename),
        contains('new-after-open.jpg'),
      );
      await cleanup(tester, backend);
    },
  );

  testWidgets(
    'switching result pages rescans while preview memory comparison is in flight',
    (tester) async {
      final backend = StartupBackend()..hasJobs = false;
      final memoryGates = <Completer<http.Response>>[];
      backend.memoryHandler = (_) {
        final gate = Completer<http.Response>();
        memoryGates.add(gate);
        return gate.future;
      };
      final inputPath = Directory('startup-test-input').absolute.path;
      backend.preview.complete(
        http.Response(
          jsonEncode([
            {
              'filename': 'initial.png',
              'path': '$inputPath/initial.png',
              'file_type': 'png',
              'detection_boxes': [
                {
                  'species': '豹猫',
                  'confidence': 0.9,
                  'bbox': const [0.1, 0.2, 0.6, 0.7],
                  'observation_id': 'obs-initial',
                },
              ],
            },
          ]),
          200,
          headers: const {
            'content-type': 'application/json;charset=utf-8',
            'x-neri-deferred-memory': '1',
          },
        ),
      );
      await mount(tester, backend);

      await tester.tap(find.text('预览').first);
      await tester.pump();
      await settleStartup(tester);
      // Let the delayed in-memory comparison start and wait on the backend.
      await tester.pump(const Duration(milliseconds: 200));
      await settleStartup(tester);
      expect(backend.memoryRequests, hasLength(1));

      final requestsBeforeSwitch = backend.previewRequests;
      backend.refreshedPreview = Completer<http.Response>()
        ..complete(
          http.Response(
            jsonEncode([
              {
                'filename': 'new-after-open.jpg',
                'file_type': 'jpg',
                'path': '$inputPath/new-after-open.jpg',
              },
            ]),
            200,
            headers: const {'content-type': 'application/json;charset=utf-8'},
          ),
        );

      await tester.tap(find.text('校验').first);
      await tester.pump();
      await settleStartup(tester);

      expect(backend.previewRequests, requestsBeforeSwitch + 1);
      final page = tester.widget<SpeciesValidationScreen>(
        find.byType(SpeciesValidationScreen),
      );
      expect(
        page.items.map((item) => item.filename),
        contains('new-after-open.jpg'),
      );
      for (final gate in memoryGates) {
        if (!gate.isCompleted) gate.complete(http.Response('[]', 200));
      }
      await settleStartup(tester);
      await cleanup(tester, backend);
    },
  );
}
