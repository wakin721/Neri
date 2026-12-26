import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:neri_flutter/src/api_client.dart';
import 'package:neri_flutter/src/widgets/dino_learning_history_import_dialog.dart';
import 'package:neri_flutter/src/widgets/dino_learning_status.dart';
import 'package:neri_flutter/src/widgets/dino_tgef_adaptation_panel.dart';
import 'package:shared_preferences/shared_preferences.dart';

http.Response jsonResponse(Map<String, dynamic> data, [int status = 200]) =>
    http.Response.bytes(
      utf8.encode(jsonEncode(data)),
      status,
      headers: {'content-type': 'application/json; charset=utf-8'},
    );

Map<String, dynamic> historyTask({
  required String jobId,
  required String state,
  String message = '',
  int scanned = 0,
  int total = 0,
  int processed = 0,
  int imported = 0,
  int duplicates = 0,
  int skipped = 0,
  int conflicts = 0,
  int errors = 0,
  int reused = 0,
  List<Map<String, dynamic>>? groups,
}) {
  return {
    'job_id': jobId,
    'state': state,
    'message': message,
    'scanned': scanned,
    'total': total,
    'processed': processed,
    'imported': imported,
    'duplicates': duplicates,
    'skipped': skipped,
    'conflicts': conflicts,
    'errors': errors,
    'reused': reused,
    if (state == 'ready') 'groups': groups ?? const <Map<String, dynamic>>[],
  };
}

Map<String, dynamic> learningStatus({
  required bool detailed,
  required Map<String, int> learnedSpeciesCounts,
}) {
  return {
    'state': 'ready',
    'learned_count': learnedSpeciesCounts.values.fold<int>(
      0,
      (total, count) => total + count,
    ),
    'pending_count': 0,
    'species_counts': <String, int>{},
    'learned_species_counts': learnedSpeciesCounts,
    'class_count': 2,
    if (detailed) 'original_species': const ['赤狐', '豹猫'],
    if (detailed) 'current_species': const ['赤狐', '豹猫'],
    'calibration_available': true,
    'message': '人工确认的相似样本用于本地候选提示。',
    'last_update': null,
    'last_error': null,
    'rejection': {
      'box_threshold': null,
      'sequence_threshold': -0.3,
      'gate_mode': 'sequence',
    },
    'tgef_adaptation': {
      'active': false,
      'stale': false,
      'positive_species': const <String>[],
      'negative_species': const <String>[],
      'positive_count': 0,
      'negative_count': 0,
      'profile': 'standard',
      'revision': 'rev-1',
      'source': '',
      'sources': const <Map<String, dynamic>>[],
    },
  };
}

Widget learningHost(NeriApiClient api) => MaterialApp(
  home: Scaffold(
    body: DinoLearningStatus(apiClient: api, modelPath: 'tgef.neri.json'),
  ),
);

Widget historyDialogHost({
  required NeriApiClient api,
  String modelPath = 'tgef.neri.json',
  Duration pollInterval = const Duration(milliseconds: 20),
  Future<void> Function()? onLearningChanged,
  DinoHistoryDirectoryPicker? directoryPicker,
  Future<String?> Function()? recentInputPathLoader,
}) => MaterialApp(
  home: Scaffold(
    body: Builder(
      builder: (context) => Center(
        child: FilledButton(
          key: const ValueKey('open-history-dialog'),
          onPressed: () => showDialog<void>(
            context: context,
            barrierDismissible: false,
            builder: (_) => DinoLearningHistoryImportDialog(
              apiClient: api,
              modelPath: modelPath,
              pollInterval: pollInterval,
              onLearningChanged: onLearningChanged,
              directoryPicker: directoryPicker,
              recentInputPathLoader: recentInputPathLoader,
            ),
          ),
          child: const Text('打开'),
        ),
      ),
    ),
  ),
);

Future<void> openTgefTab(WidgetTester tester) async {
  await tester.pump();
  await tester.tap(find.byTooltip('查看学习明细'));
  await tester.pumpAndSettle();
  await tester.tap(find.text('TGEF 本地增量'));
  await tester.pumpAndSettle();
}

Future<void> revealHistoryTarget(WidgetTester tester, Finder target) async {
  await tester.ensureVisible(target);
  await tester.pumpAndSettle();
}

bool buttonEnabled<T extends ButtonStyleButton>(WidgetTester tester, Key key) {
  return tester.widget<T>(find.byKey(key)).onPressed != null;
}

void main() {
  test('history API posts the required bodies on every endpoint', () async {
    final calls = <({String path, Map<String, dynamic> body})>[];
    final api = NeriApiClient(
      httpClient: MockClient((request) async {
        expect(request.method, 'POST');
        final body = Map<String, dynamic>.from(
          jsonDecode(request.body) as Map<String, dynamic>,
        );
        calls.add((path: request.url.path, body: body));
        return switch (request.url.path) {
          '/api/dino/learning/history/roots' => jsonResponse({
            'roots': [' C:\\survey\\A ', 'C:\\survey\\A', '', ' C:\\survey\\B'],
          }),
          '/api/dino/learning/history/scan' => jsonResponse(
            historyTask(jobId: 'scan-1', state: 'scanning', scanned: 2),
          ),
          '/api/dino/learning/history/import' => jsonResponse(
            historyTask(jobId: 'import-1', state: 'importing', total: 4),
          ),
          '/api/dino/learning/history/status' => jsonResponse(
            historyTask(
              jobId: 'import-1',
              state: 'done',
              message: '导入完成',
              scanned: 20,
              total: 4,
              processed: 4,
              imported: 3,
              duplicates: 1,
              reused: 1,
            ),
          ),
          '/api/dino/learning/history/cancel' => jsonResponse(
            historyTask(jobId: 'scan-1', state: 'cancelled', message: '已取消'),
          ),
          _ => jsonResponse({'detail': 'not found'}, 404),
        };
      }),
    );
    addTearDown(api.close);

    final roots = await api.fetchDinoLearningHistoryRoots('tgef.neri.json');
    expect(roots, [r'C:\survey\A', r'C:\survey\B']);

    final scan = await api.scanDinoLearningHistory(
      classificationModelPath: 'tgef.neri.json',
      roots: const [r'C:\survey\A'],
    );
    expect(scan['state'], 'scanning');
    expect(scan['job_id'], 'scan-1');

    final imported = await api.importDinoLearningHistory(
      jobId: 'scan-1',
      groups: const ['north-a-fox', 'north-a-leopard'],
    );
    expect(imported['state'], 'importing');

    final status = await api.fetchDinoLearningHistoryStatus('import-1');
    expect(status['state'], 'done');
    expect(status['duplicates'], 1);
    expect(status['reused'], 1);

    final cancelled = await api.cancelDinoLearningHistory('scan-1');
    expect(cancelled['state'], 'cancelled');

    expect(calls.map((call) => call.path), [
      '/api/dino/learning/history/roots',
      '/api/dino/learning/history/scan',
      '/api/dino/learning/history/import',
      '/api/dino/learning/history/status',
      '/api/dino/learning/history/cancel',
    ]);
    expect(calls[0].body, {'classification_model_path': 'tgef.neri.json'});
    expect(calls[1].body, {
      'classification_model_path': 'tgef.neri.json',
      'roots': [r'C:\survey\A'],
    });
    expect(calls[2].body, {
      'job_id': 'scan-1',
      'groups': ['north-a-fox', 'north-a-leopard'],
    });
    expect(calls[3].body, {'job_id': 'import-1'});
    expect(calls[4].body, {'job_id': 'scan-1'});
  });

  test('history API surfaces backend detail messages', () async {
    final api = NeriApiClient(
      httpClient: MockClient((_) async {
        return jsonResponse({
          'detail': {'message': '调查目录不可读取'},
        }, 409);
      }),
    );
    addTearDown(api.close);

    await expectLater(
      api.scanDinoLearningHistory(
        classificationModelPath: 'tgef.neri.json',
        roots: const [r'C:\survey\A'],
      ),
      throwsA(
        isA<http.ClientException>().having(
          (error) => error.message,
          'message',
          '调查目录不可读取',
        ),
      ),
    );
  });

  testWidgets(
    'TGEF page imports filtered history without enabling adaptation',
    (tester) async {
      await tester.binding.setSurfaceSize(const Size(1100, 900));
      addTearDown(() => tester.binding.setSurfaceSize(null));

      const recentPath = r'C:\surveys\Recent';
      const pickedPath = r'C:\surveys\Picked';
      SharedPreferences.setMockInitialValues({'last_input_path': recentPath});
      addTearDown(() => SharedPreferences.setMockInitialValues({}));

      const dialogsChannel = MethodChannel('neri/dialogs');
      final dialogCalls = <MethodCall>[];
      tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
        dialogsChannel,
        (call) async {
          dialogCalls.add(call);
          if (call.method == 'chooseDirectory') return pickedPath;
          return null;
        },
      );
      addTearDown(
        () => tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          dialogsChannel,
          null,
        ),
      );

      final groups = [
        {
          'id': 'north-a-fox',
          'region': '北坡',
          'camera': '机位 A',
          'species': '赤狐',
          'count': 4,
        },
        {
          'id': 'north-a-leopard',
          'region': '北坡',
          'camera': '机位 A',
          'species': '豹猫',
          'count': 2,
        },
        {
          'id': 'north-b-fox',
          'region': '北坡',
          'camera': '机位 B',
          'species': '赤狐',
          'count': 3,
        },
        {
          'id': 'south-a-fox',
          'region': '南坡',
          'camera': '机位 A',
          'species': '赤狐',
          'count': 5,
        },
        {
          'id': 'west-c-boar',
          'region': '西岭',
          'camera': '机位 C',
          'species': '野猪',
          'count': 7,
        },
      ];

      var learned = <String, int>{};
      var adaptationRequests = 0;
      final scanRequests = <Map<String, dynamic>>[];
      final importRequests = <Map<String, dynamic>>[];
      final historyStatusRequests = <Map<String, dynamic>>[];
      final learningStatusRequests = <Map<String, dynamic>>[];
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          final body = Map<String, dynamic>.from(
            jsonDecode(request.body) as Map<String, dynamic>,
          );
          switch (request.url.path) {
            case '/api/dino/learning/status':
              learningStatusRequests.add(body);
              return jsonResponse(
                learningStatus(
                  detailed: body['include_species'] == true,
                  learnedSpeciesCounts: learned,
                ),
              );
            case '/api/dino/learning/history/roots':
              return jsonResponse({
                'roots': [r'C:\surveys\North', r'C:\surveys\South'],
              });
            case '/api/dino/learning/history/scan':
              scanRequests.add(body);
              return jsonResponse(
                historyTask(
                  jobId: 'scan-1',
                  state: 'scanning',
                  message: '正在扫描历史样本',
                  scanned: 12,
                ),
              );
            case '/api/dino/learning/history/status':
              historyStatusRequests.add(body);
              if (body['job_id'] == 'scan-1') {
                return jsonResponse(
                  historyTask(
                    jobId: 'scan-1',
                    state: 'ready',
                    message: '部分扫描失败：1 个历史库损坏，其余可读取记录已完成扫描。',
                    scanned: 120,
                    groups: groups,
                  ),
                );
              }
              learned = {'赤狐': 3, '豹猫': 2};
              return jsonResponse(
                historyTask(
                  jobId: 'import-1',
                  state: 'done',
                  message: '已导入并完成去重',
                  scanned: 120,
                  total: 6,
                  processed: 6,
                  imported: 5,
                  duplicates: 1,
                  reused: 2,
                ),
              );
            case '/api/dino/learning/history/import':
              importRequests.add(body);
              return jsonResponse(
                historyTask(
                  jobId: 'import-1',
                  state: 'importing',
                  message: '正在导入历史样本',
                  scanned: 120,
                  total: 6,
                ),
              );
            case '/api/dino/learning/tgef-adaptation':
              adaptationRequests++;
              return jsonResponse({'state': 'ready'});
          }
          return jsonResponse({'detail': 'unexpected request'}, 404);
        }),
      );
      addTearDown(api.close);

      await tester.pumpWidget(learningHost(api));
      await openTgefTab(tester);

      final historyEntry = find.byKey(const ValueKey('tgef-history-import'));
      expect(historyEntry, findsOneWidget);
      expect(
        buttonEnabled<OutlinedButton>(
          tester,
          const ValueKey('tgef-history-import'),
        ),
        isTrue,
      );
      await tester.tap(historyEntry);
      await tester.pumpAndSettle();

      expect(find.text('历史样本批量导入'), findsOneWidget);
      expect(find.text('最近输入目录'), findsOneWidget);
      expect(find.text('North'), findsOneWidget);
      expect(find.text('South'), findsOneWidget);
      expect(
        find.byKey(const ValueKey('dino-history-scope-notice')),
        findsOneWidget,
      );
      expect(
        find.textContaining('人工逐框标注（含明确人工确认的视频框）'),
        findsOneWidget,
      );
      expect(find.textContaining('有效按簇确认'), findsOneWidget);
      expect(find.textContaining('整图单一物种的整图人工标注'), findsOneWidget);
      expect(find.textContaining('空片、纯预测结果、整段视频推算'), findsOneWidget);
      expect(find.textContaining('无框照片'), findsOneWidget);
      expect(find.textContaining('扫描数按扫描过的照片行统计'), findsOneWidget);
      expect(
        buttonEnabled<FilledButton>(
          tester,
          const ValueKey('dino-history-scan'),
        ),
        isFalse,
      );

      final recentTile = find.byKey(
        const ValueKey('dino-history-root-C:/surveys/Recent'),
      );
      await revealHistoryTarget(tester, recentTile);
      await tester.tap(recentTile);
      final northTile = find.byKey(
        const ValueKey('dino-history-root-C:/surveys/North'),
      );
      await tester.tap(northTile);
      await tester.pump();
      final pickDirectory = find.byKey(
        const ValueKey('dino-history-pick-directory'),
      );
      await revealHistoryTarget(tester, pickDirectory);
      await tester.tap(pickDirectory);
      await tester.pumpAndSettle();

      expect(dialogCalls, hasLength(1));
      expect(dialogCalls.single.method, 'chooseDirectory');
      expect(
        (dialogCalls.single.arguments as Map)['initialDirectory'],
        recentPath,
      );
      expect(
        tester
            .widget<CheckboxListTile>(
              find.byKey(const ValueKey('dino-history-root-C:/surveys/Picked')),
            )
            .value,
        isTrue,
      );
      expect(find.textContaining('已选择 3 个扫描目录'), findsOneWidget);

      await tester.tap(find.byKey(const ValueKey('dino-history-scan')));
      await tester.pump();
      await tester.pump();

      expect(scanRequests, hasLength(1));
      expect(scanRequests.single, {
        'classification_model_path': 'tgef.neri.json',
        'roots': [recentPath, r'C:\surveys\North', pickedPath],
      });
      expect(
        find.byKey(const ValueKey('dino-history-scanning')),
        findsOneWidget,
      );
      expect(find.text('已扫描照片行'), findsOneWidget);

      await tester.pump(const Duration(milliseconds: 650));
      await tester.pumpAndSettle();

      expect(historyStatusRequests, contains(equals({'job_id': 'scan-1'})));
      expect(find.text('部分扫描失败：1 个历史库损坏，其余可读取记录已完成扫描。'), findsOneWidget);
      expect(find.textContaining('扫描数按照片行统计'), findsOneWidget);
      expect(find.text('当前显示 5 / 5 个组合'), findsOneWidget);
      expect(
        find.byKey(const ValueKey('dino-history-filter-camera-机位 C')),
        findsOneWidget,
      );

      await tester.tap(
        find.byKey(const ValueKey('dino-history-filter-region-北坡')),
      );
      await tester.pump();
      expect(
        find.byKey(const ValueKey('dino-history-filter-camera-机位 C')),
        findsNothing,
      );
      expect(
        find.byKey(const ValueKey('dino-history-filter-species-野猪')),
        findsNothing,
      );

      await tester.tap(
        find.byKey(const ValueKey('dino-history-filter-region-南坡')),
      );
      await tester.tap(
        find.byKey(const ValueKey('dino-history-filter-camera-机位 A')),
      );
      await tester.tap(
        find.byKey(const ValueKey('dino-history-filter-species-赤狐')),
      );
      await tester.tap(
        find.byKey(const ValueKey('dino-history-filter-species-豹猫')),
      );
      await tester.pump();

      expect(find.text('当前显示 3 / 5 个组合'), findsOneWidget);
      expect(find.text('北坡 → 机位 A → 赤狐'), findsOneWidget);

      final selectAll = find.byKey(const ValueKey('dino-history-select-all'));
      await revealHistoryTarget(tester, selectAll);
      await tester.tap(selectAll);
      await tester.pump();
      expect(find.textContaining('已选 3 个非空组合，预计处理 11 个目标框'), findsOneWidget);
      expect(
        buttonEnabled<FilledButton>(
          tester,
          const ValueKey('dino-history-import'),
        ),
        isTrue,
      );

      final clear = find.byKey(const ValueKey('dino-history-clear-groups'));
      await revealHistoryTarget(tester, clear);
      await tester.tap(clear);
      await tester.pump();
      expect(find.textContaining('请至少选择一个非空组合后才能开始导入'), findsOneWidget);
      expect(
        buttonEnabled<FilledButton>(
          tester,
          const ValueKey('dino-history-import'),
        ),
        isFalse,
      );

      await tester.tap(selectAll);
      await tester.pump();
      final southGroup = find.byKey(
        const ValueKey('dino-history-group-south-a-fox'),
      );
      await revealHistoryTarget(tester, southGroup);
      await tester.tap(southGroup);
      await tester.pump();
      expect(find.textContaining('已选 2 个非空组合，预计处理 6 个目标框'), findsOneWidget);

      final statusCountBeforeImportDone = learningStatusRequests.length;
      await tester.tap(find.byKey(const ValueKey('dino-history-import')));
      await tester.pump();
      await tester.pump();

      expect(importRequests, hasLength(1));
      expect(importRequests.single, {
        'job_id': 'scan-1',
        'groups': ['north-a-fox', 'north-a-leopard'],
      });
      expect(
        find.byKey(const ValueKey('dino-history-importing')),
        findsOneWidget,
      );
      expect(find.text('目标框进度：0 / 6'), findsOneWidget);
      expect(find.byKey(const ValueKey('dino-history-cancel')), findsOneWidget);

      await tester.pump(const Duration(milliseconds: 650));
      await tester.pumpAndSettle();

      expect(historyStatusRequests, contains(equals({'job_id': 'import-1'})));
      expect(find.byKey(const ValueKey('dino-history-result')), findsOneWidget);
      expect(find.text('导入完成'), findsOneWidget);
      expect(find.text('新增（含复用）'), findsOneWidget);
      expect(find.text('其中复用'), findsOneWidget);
      expect(find.text('6 / 6'), findsOneWidget);
      expect(find.textContaining('历史样本导入任务已完成'), findsOneWidget);
      expect(adaptationRequests, 0);
      expect(
        learningStatusRequests.length,
        greaterThan(statusCountBeforeImportDone),
      );
      expect(learningStatusRequests.last['include_species'], isTrue);
      final panel = tester.widget<DinoTgefAdaptationPanel>(
        find.byType(DinoTgefAdaptationPanel, skipOffstage: false),
      );
      expect(panel.learnedSpeciesCounts, {'赤狐': 3, '豹猫': 2});

      await tester.tap(find.byKey(const ValueKey('dino-history-finish')));
      await tester.pumpAndSettle();
      expect(find.text('历史样本批量导入'), findsNothing);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets('history dialog polls progress, cancels, and stops polling', (
    tester,
  ) async {
    await tester.binding.setSurfaceSize(const Size(1100, 900));
    addTearDown(() => tester.binding.setSurfaceSize(null));

    var scanPolls = 0;
    var statusRequests = 0;
    final cancelBodies = <Map<String, dynamic>>[];
    final api = NeriApiClient(
      httpClient: MockClient((request) async {
        final body = Map<String, dynamic>.from(
          jsonDecode(request.body) as Map<String, dynamic>,
        );
        switch (request.url.path) {
          case '/api/dino/learning/history/roots':
            return jsonResponse({
              'roots': [r'C:\survey\Cancel'],
            });
          case '/api/dino/learning/history/scan':
            return jsonResponse(
              historyTask(jobId: 'scan-cancel', state: 'scanning', scanned: 0),
            );
          case '/api/dino/learning/history/status':
            statusRequests++;
            scanPolls++;
            return jsonResponse(
              historyTask(
                jobId: 'scan-cancel',
                state: 'scanning',
                message: '正在读取照片',
                scanned: scanPolls * 8,
              ),
            );
          case '/api/dino/learning/history/cancel':
            cancelBodies.add(body);
            return jsonResponse(
              historyTask(
                jobId: 'scan-cancel',
                state: 'cancelled',
                message: '扫描已取消',
                scanned: scanPolls * 8,
              ),
            );
        }
        return jsonResponse({'detail': 'unexpected request'}, 404);
      }),
    );
    addTearDown(api.close);

    await tester.pumpWidget(
      historyDialogHost(
        api: api,
        pollInterval: const Duration(milliseconds: 20),
        recentInputPathLoader: () async => null,
      ),
    );
    await tester.tap(find.byKey(const ValueKey('open-history-dialog')));
    await tester.pumpAndSettle();

    await tester.tap(
      find.byKey(const ValueKey('dino-history-root-C:/survey/Cancel')),
    );
    await tester.pump();
    await tester.tap(find.byKey(const ValueKey('dino-history-scan')));
    await tester.pump();
    await tester.pump();

    expect(find.byKey(const ValueKey('dino-history-scanning')), findsOneWidget);
    await tester.pump(const Duration(milliseconds: 25));
    await tester.pump();
    expect(find.text('8'), findsOneWidget);
    expect(statusRequests, greaterThanOrEqualTo(1));

    await tester.tap(find.byKey(const ValueKey('dino-history-cancel')));
    await tester.pump();
    await tester.pump();

    expect(cancelBodies, [
      {'job_id': 'scan-cancel'},
    ]);
    expect(
      find.byKey(const ValueKey('dino-history-cancelled')),
      findsOneWidget,
    );
    expect(find.text('扫描已取消'), findsOneWidget);

    final requestsAfterCancel = statusRequests;
    await tester.pump(const Duration(milliseconds: 120));
    await tester.pump();
    expect(statusRequests, requestsAfterCancel);

    await tester.tap(find.byKey(const ValueKey('dino-history-close')));
    await tester.pumpAndSettle();
    expect(find.text('历史样本批量导入'), findsNothing);
  });

  testWidgets('history dialog shows start errors and failed task messages', (
    tester,
  ) async {
    await tester.binding.setSurfaceSize(const Size(1100, 900));
    addTearDown(() => tester.binding.setSurfaceSize(null));

    var scanAttempt = 0;
    final api = NeriApiClient(
      httpClient: MockClient((request) async {
        switch (request.url.path) {
          case '/api/dino/learning/history/roots':
            return jsonResponse({
              'roots': [r'C:\survey\Error'],
            });
          case '/api/dino/learning/history/scan':
            scanAttempt++;
            if (scanAttempt == 1) {
              return jsonResponse({'detail': '调查目录不可读取'}, 400);
            }
            return jsonResponse(
              historyTask(
                jobId: 'scan-failed',
                state: 'failed',
                message: '历史索引损坏',
              ),
            );
        }
        return jsonResponse({'detail': 'unexpected request'}, 404);
      }),
    );
    addTearDown(api.close);

    await tester.pumpWidget(
      historyDialogHost(
        api: api,
        pollInterval: const Duration(milliseconds: 20),
        recentInputPathLoader: () async => null,
      ),
    );
    await tester.tap(find.byKey(const ValueKey('open-history-dialog')));
    await tester.pumpAndSettle();
    await tester.tap(
      find.byKey(const ValueKey('dino-history-root-C:/survey/Error')),
    );
    await tester.pump();

    await tester.tap(find.byKey(const ValueKey('dino-history-scan')));
    await tester.pump();
    await tester.pump();
    expect(find.byKey(const ValueKey('dino-history-error')), findsOneWidget);
    expect(find.textContaining('启动扫描失败：调查目录不可读取'), findsOneWidget);
    expect(
      buttonEnabled<FilledButton>(tester, const ValueKey('dino-history-scan')),
      isTrue,
    );

    await tester.tap(find.byKey(const ValueKey('dino-history-scan')));
    await tester.pump();
    await tester.pump();
    final failed = find.byKey(const ValueKey('dino-history-failed'));
    expect(failed, findsOneWidget);
    expect(
      find.descendant(of: failed, matching: find.text('历史扫描失败')),
      findsOneWidget,
    );
    expect(
      find.descendant(of: failed, matching: find.text('历史索引损坏')),
      findsOneWidget,
    );

    await tester.tap(find.byKey(const ValueKey('dino-history-close')));
    await tester.pumpAndSettle();
  });
}
