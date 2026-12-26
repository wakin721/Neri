import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:neri_flutter/src/api_client.dart';
import 'package:neri_flutter/src/widgets/dino_learning_status.dart';
import 'package:neri_flutter/src/widgets/dino_tgef_adaptation_panel.dart';

http.Response jsonResponse(Map<String, dynamic> data, [int status = 200]) =>
    http.Response.bytes(
      utf8.encode(jsonEncode(data)),
      status,
      headers: {'content-type': 'application/json; charset=utf-8'},
    );

Map<String, dynamic> tgefStatus({
  required Map<String, int> learnedCounts,
  required List<String> originalSpecies,
  bool detailed = true,
  bool includeAdaptation = true,
  bool includeSources = true,
  bool includeSource = true,
  bool active = false,
  bool stale = false,
  bool screened = false,
  List<String> positiveSpecies = const [],
  List<String> negativeSpecies = const [],
  int positiveCount = 0,
  int negativeCount = 0,
  String profile = 'standard',
  String revision = 'rev-1',
  String source = '',
  List<Map<String, dynamic>>? sources,
  String? mode,
  int eligibleCount = 0,
}) {
  return {
    'state': 'ready',
    'learned_count': learnedCounts.values.fold<int>(
      0,
      (total, count) => total + count,
    ),
    'pending_count': 0,
    'species_counts': <String, int>{},
    'learned_species_counts': learnedCounts,
    'class_count': originalSpecies.length,
    if (detailed) 'original_species': originalSpecies,
    if (detailed) 'current_species': originalSpecies,
    'calibration_available': true,
    'message': '人工确认的相似样本用于本地候选提示。',
    'last_update': null,
    'last_error': null,
    'rejection': {
      'box_threshold': null,
      'sequence_threshold': -0.3,
      'gate_mode': 'sequence',
      if (screened) 'screened': true,
    },
    if (includeAdaptation)
      'tgef_adaptation': {
        if (mode != null) 'mode': mode,
        if (mode != null) 'eligible_count': eligibleCount,
        'active': active,
        'stale': stale,
        'positive_species': positiveSpecies,
        'negative_species': negativeSpecies,
        'positive_count': positiveCount,
        'negative_count': negativeCount,
        'profile': profile,
        'revision': revision,
        if (includeSource) 'source': source,
        if (detailed && includeSources && sources != null) 'sources': sources,
      },
  };
}

Widget host(NeriApiClient api, {String modelPath = 'tgef.neri.json'}) =>
    MaterialApp(
      home: Scaffold(
        body: DinoLearningStatus(apiClient: api, modelPath: modelPath),
      ),
    );

Future<void> openLearningDetails(WidgetTester tester) async {
  await tester.pump();
  await tester.tap(find.byTooltip('查看学习明细'));
  await tester.pumpAndSettle();
}

Future<void> openTgefTab(WidgetTester tester) async {
  await openLearningDetails(tester);
  await tester.tap(find.text('TGEF 本地增量'));
  await tester.pumpAndSettle();
}

Future<void> revealBelow(WidgetTester tester, Finder target) async {
  final panel = find.byKey(const PageStorageKey('tgef-adaptation-panel'));
  if (target.evaluate().isEmpty) {
    await tester.dragUntilVisible(target, panel, const Offset(0, -180));
  } else {
    await tester.ensureVisible(target);
  }
  await tester.pumpAndSettle();
}

Future<void> revealAbove(WidgetTester tester, Finder target) async {
  final panel = find.byKey(const PageStorageKey('tgef-adaptation-panel'));
  await tester.dragUntilVisible(target, panel, const Offset(0, 180));
  await tester.pumpAndSettle();
}

TgefSpeciesRole roleFor(WidgetTester tester, String species) {
  final button = tester.widget<SegmentedButton<TgefSpeciesRole>>(
    find.byKey(ValueKey('tgef-role-$species')),
  );
  return button.selected.single;
}

void main() {
  test(
    'TGEF adaptation API sends source and deduplicates identical requests',
    () async {
      final requests = <Map<String, dynamic>>[];
      final pending = Completer<http.Response>();
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          requests.add(
            Map<String, dynamic>.from(
              jsonDecode(request.body) as Map<String, dynamic>,
            ),
          );
          return pending.future;
        }),
      );
      addTearDown(api.close);

      final first = api.applyDinoTgefAdaptation(
        classificationModelPath: 'tgef.neri.json',
        enabled: true,
        positiveSpecies: const ['马'],
        negativeSpecies: const ['豹猫'],
        profile: 'strict',
        revision: 'rev-1',
        source: r'C:\surveys\A',
      );
      final second = api.applyDinoTgefAdaptation(
        classificationModelPath: 'tgef.neri.json',
        enabled: true,
        positiveSpecies: const ['马'],
        negativeSpecies: const ['豹猫'],
        profile: 'strict',
        revision: 'rev-1',
        source: r'C:\surveys\A',
      );
      expect(identical(first, second), isTrue);
      await Future<void>.delayed(Duration.zero);
      expect(requests, hasLength(1));
      await expectLater(
        api.applyDinoTgefAdaptation(
          classificationModelPath: 'tgef.neri.json',
          enabled: true,
          positiveSpecies: const ['人员'],
          negativeSpecies: const ['豹猫'],
          profile: 'strict',
          revision: 'rev-1',
          source: r'C:\surveys\A',
        ),
        throwsA(isA<http.ClientException>()),
      );

      pending.complete(jsonResponse({'state': 'ready', 'tgef_adaptation': {}}));
      final results = await Future.wait([first, second]);
      expect(results.map((result) => result['state']), everyElement('ready'));
      expect(requests.single, {
        'classification_model_path': 'tgef.neri.json',
        'enabled': true,
        'positive_species': ['马'],
        'negative_species': ['豹猫'],
        'profile': 'strict',
        'revision': 'rev-1',
        'source': r'C:\surveys\A',
      });
    },
  );

  test(
    'TGEF auto-full API uses the mode protocol for enable and rollback',
    () async {
      final requests = <Map<String, dynamic>>[];
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          requests.add(
            Map<String, dynamic>.from(
              jsonDecode(request.body) as Map<String, dynamic>,
            ),
          );
          return jsonResponse({'state': 'ready'});
        }),
      );
      addTearDown(api.close);

      await api.applyDinoTgefAdaptation(
        classificationModelPath: 'tgef.neri.json',
        mode: 'auto_full',
        enabled: true,
        revision: 'rev-1',
      );
      await api.applyDinoTgefAdaptation(
        classificationModelPath: 'tgef.neri.json',
        mode: 'auto_full',
        enabled: false,
        revision: 'rev-2',
        positiveSpecies: const [],
        negativeSpecies: const [],
      );

      expect(requests, [
        {
          'classification_model_path': 'tgef.neri.json',
          'mode': 'auto_full',
          'enabled': true,
          'positive_species': <String>[],
          'negative_species': <String>[],
          'revision': 'rev-1',
        },
        {
          'classification_model_path': 'tgef.neri.json',
          'mode': 'auto_full',
          'enabled': false,
          'positive_species': <String>[],
          'negative_species': <String>[],
          'revision': 'rev-2',
        },
      ]);
    },
  );

  test(
    'TGEF snapshot exposes new mode counts and preserves legacy fallback',
    () {
      final current = TgefAdaptationSnapshot.fromJson({
        'mode': 'AUTO_FULL',
        'active': true,
        'stale': true,
        'eligible_count': 9,
        'positive_count': 7,
        'negative_count': 0,
        'positive_species': ['马', '赤狐'],
        'negative_species': <String>[],
        'revision': 'rev-2',
        'sources': [
          {
            'path': r'C:\surveys\A',
            'species_counts': {'马': 2, '赤狐': 1},
          },
        ],
      });
      expect(current.hasMode, isTrue);
      expect(current.isAutoFull, isTrue);
      expect(current.eligibleCount, 9);
      expect(current.positiveCount, 7);
      expect(current.negativeCount, 0);
      expect(current.stale, isTrue);
      expect(current.mode, 'auto_full');
      expect(current.positiveSpecies, ['马', '赤狐']);
      expect(current.sources.single.path, r'C:\surveys\A');

      final legacy = TgefAdaptationSnapshot.fromJson({
        'active': false,
        'stale': false,
        'positive_species': ['马'],
        'negative_species': ['豹猫'],
        'positive_count': 2,
        'negative_count': 1,
        'revision': 'rev-1',
      });
      expect(legacy.isLegacy, isTrue);
      expect(legacy.hasMode, isFalse);
      expect(legacy.hasSavedSelection, isTrue);
    },
  );

  testWidgets(
    'TGEF dialog filters candidates by source and applies the selected roles',
    (tester) async {
      await tester.binding.setSurfaceSize(const Size(1100, 900));
      addTearDown(() => tester.binding.setSurfaceSize(null));
      const sourceA = r'C:\surveys\A';
      const sourceB = r'C:\surveys\B';
      final learned = {'马': 2, '人员': 3, '赤狐': 1, '豹猫': 2};
      final sources = [
        {
          'path': sourceA,
          'species_counts': {'马': 2, '赤狐': 1},
        },
        {
          'path': sourceB,
          'species_counts': {'人员': 3, '豹猫': 2},
        },
      ];
      var active = false;
      var positive = <String>[];
      var negative = <String>[];
      var profile = 'standard';
      var revision = 'rev-1';
      var source = '';
      var positiveCount = 0;
      var negativeCount = 0;
      final requests = <Map<String, dynamic>>[];
      final pending = Completer<http.Response>();
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          if (request.url.path == '/api/dino/learning/status') {
            final detailed =
                jsonDecode(request.body)['include_species'] == true;
            return jsonResponse(
              tgefStatus(
                detailed: detailed,
                learnedCounts: learned,
                originalSpecies: const ['马', '人员'],
                sources: sources,
                active: active,
                positiveSpecies: positive,
                negativeSpecies: negative,
                positiveCount: positiveCount,
                negativeCount: negativeCount,
                profile: profile,
                revision: revision,
                source: source,
              ),
            );
          }
          if (request.url.path == '/api/dino/learning/tgef-adaptation') {
            requests.add(
              Map<String, dynamic>.from(
                jsonDecode(request.body) as Map<String, dynamic>,
              ),
            );
            return pending.future;
          }
          return jsonResponse({});
        }),
      );
      addTearDown(api.close);

      await tester.pumpWidget(host(api));
      await openTgefTab(tester);

      expect(find.text('本地增量未启用'), findsOneWidget);
      expect(find.text('全部调查（全部样本）'), findsOneWidget);
      expect(find.textContaining('范围只筛选本次训练样本'), findsOneWidget);
      expect(find.textContaining('未重新应用前继续沿用上一次快照'), findsOneWidget);
      final dropdown = find.byKey(const ValueKey('tgef-source-dropdown'));
      await tester.ensureVisible(dropdown);
      await tester.tap(dropdown);
      await tester.pumpAndSettle();
      await tester.tap(find.text(sourceB).last);
      await tester.pumpAndSettle();

      expect(find.textContaining('训练范围：B'), findsOneWidget);
      expect(find.textContaining('待应用范围：B（尚未应用）'), findsOneWidget);
      expect(
        find.byKey(const PageStorageKey('tgef-adaptation-panel')),
        findsOneWidget,
      );

      await revealBelow(tester, find.text('严格'));
      await tester.tap(find.text('严格'));
      await tester.pump();

      await revealBelow(tester, find.byKey(const ValueKey('tgef-species-人员')));
      expect(find.byKey(const ValueKey('tgef-species-马')), findsNothing);
      expect(roleFor(tester, '人员'), TgefSpeciesRole.positive);
      expect(roleFor(tester, '豹猫'), TgefSpeciesRole.ignore);

      final leopard = find.byKey(const ValueKey('tgef-species-豹猫'));
      await revealBelow(tester, leopard);
      await tester.tap(
        find.descendant(
          of: leopard,
          matching: find.byKey(const ValueKey('tgef-role-negative')),
        ),
      );
      await tester.pump();
      expect(roleFor(tester, '豹猫'), TgefSpeciesRole.negative);

      await tester.tap(find.byKey(const ValueKey('tgef-apply-adaptation')));
      await tester.pump();
      expect(find.text('正在应用…'), findsOneWidget);
      await tester.tap(find.byKey(const ValueKey('tgef-apply-adaptation')));
      await tester.pump();
      expect(requests, hasLength(1));
      expect(requests.single, {
        'classification_model_path': 'tgef.neri.json',
        'enabled': true,
        'positive_species': ['人员'],
        'negative_species': ['豹猫'],
        'profile': 'strict',
        'revision': 'rev-1',
        'source': sourceB,
      });

      active = true;
      positive = ['人员'];
      negative = ['豹猫'];
      profile = 'strict';
      revision = 'rev-2';
      source = sourceB;
      positiveCount = 1;
      negativeCount = 1;
      pending.complete(
        jsonResponse(
          tgefStatus(
            detailed: true,
            learnedCounts: learned,
            originalSpecies: const ['马', '人员'],
            sources: sources,
            active: active,
            positiveSpecies: positive,
            negativeSpecies: negative,
            positiveCount: positiveCount,
            negativeCount: negativeCount,
            profile: profile,
            revision: revision,
            source: source,
          ),
        ),
      );
      await tester.pumpAndSettle();
      final panel = tester.widget<DinoTgefAdaptationPanel>(
        find.byType(DinoTgefAdaptationPanel),
      );
      expect(panel.snapshot.active, isTrue);
      expect(panel.snapshot.profile, 'strict');
      expect(panel.snapshot.source, sourceB);
      expect(panel.snapshot.revision, 'rev-2');
      expect(roleFor(tester, '人员'), TgefSpeciesRole.positive);
      expect(roleFor(tester, '豹猫'), TgefSpeciesRole.negative);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'TGEF dialog supports catalog select, clear, role exclusivity, and fallback',
    (tester) async {
      await tester.binding.setSurfaceSize(const Size(1100, 900));
      addTearDown(() => tester.binding.setSurfaceSize(null));
      const sourceA = r'C:\surveys\A';
      const sourceB = r'C:\surveys\B';
      final learned = {'马': 2, '人员': 3, '赤狐': 1, '豹猫': 2};
      final sources = [
        {
          'path': sourceA,
          'species_counts': {'马': 2, '赤狐': 1},
        },
        {
          'path': sourceB,
          'species_counts': {'人员': 3, '豹猫': 2},
        },
      ];
      var active = true;
      var positive = <String>['马'];
      var negative = <String>['赤狐'];
      var revision = 'rev-1';
      final requests = <Map<String, dynamic>>[];
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          if (request.url.path == '/api/dino/learning/status') {
            final detailed =
                jsonDecode(request.body)['include_species'] == true;
            return jsonResponse(
              tgefStatus(
                detailed: detailed,
                learnedCounts: learned,
                originalSpecies: const ['马', '人员'],
                sources: sources,
                active: active,
                positiveSpecies: positive,
                negativeSpecies: negative,
                positiveCount: active ? 2 : 0,
                negativeCount: active ? 1 : 0,
                revision: revision,
              ),
            );
          }
          if (request.url.path == '/api/dino/learning/tgef-adaptation') {
            final body = Map<String, dynamic>.from(
              jsonDecode(request.body) as Map<String, dynamic>,
            );
            requests.add(body);
            if (body['enabled'] == false) {
              active = false;
              positive = <String>[];
              negative = <String>[];
              revision = 'rev-2';
            }
            return jsonResponse(
              tgefStatus(
                detailed: true,
                learnedCounts: learned,
                originalSpecies: const ['马', '人员'],
                sources: sources,
                active: active,
                positiveSpecies: positive,
                negativeSpecies: negative,
                positiveCount: active ? 2 : 0,
                negativeCount: active ? 1 : 0,
                revision: revision,
              ),
            );
          }
          return jsonResponse({});
        }),
      );
      addTearDown(api.close);

      await tester.pumpWidget(host(api));
      await openTgefTab(tester);

      final selectAll = find.byKey(const ValueKey('tgef-select-catalog'));
      await revealBelow(tester, selectAll);
      await tester.tap(selectAll);
      await tester.pump();

      final person = find.byKey(const ValueKey('tgef-species-人员'));
      await revealBelow(tester, person);
      expect(roleFor(tester, '人员'), TgefSpeciesRole.positive);

      final horse = find.byKey(const ValueKey('tgef-species-马'));
      await revealBelow(tester, horse);
      final horseButton = tester.widget<SegmentedButton<TgefSpeciesRole>>(
        find.byKey(const ValueKey('tgef-role-马')),
      );
      expect(horseButton.segments.map((segment) => segment.value), [
        TgefSpeciesRole.positive,
        TgefSpeciesRole.ignore,
      ]);
      expect(roleFor(tester, '马'), TgefSpeciesRole.positive);

      final leopard = find.byKey(const ValueKey('tgef-species-豹猫'));
      await revealBelow(tester, leopard);
      await tester.tap(
        find.descendant(
          of: leopard,
          matching: find.byKey(const ValueKey('tgef-role-positive')),
        ),
      );
      await tester.pump();
      expect(roleFor(tester, '豹猫'), TgefSpeciesRole.positive);
      await tester.tap(
        find.descendant(
          of: leopard,
          matching: find.byKey(const ValueKey('tgef-role-negative')),
        ),
      );
      await tester.pump();
      expect(roleFor(tester, '豹猫'), TgefSpeciesRole.negative);

      final fox = find.byKey(const ValueKey('tgef-species-赤狐'));
      await revealBelow(tester, fox);
      expect(roleFor(tester, '赤狐'), TgefSpeciesRole.negative);

      final clear = find.byKey(const ValueKey('tgef-clear-roles'));
      await revealAbove(tester, clear);
      await tester.tap(clear);
      await tester.pump();
      expect(
        tester
            .widget<FilledButton>(
              find.byKey(const ValueKey('tgef-apply-adaptation')),
            )
            .onPressed,
        isNull,
      );
      expect(find.textContaining('至少选择一个有本地样本的正例物种'), findsOneWidget);

      await tester.tap(find.byKey(const ValueKey('tgef-disable-adaptation')));
      await tester.pumpAndSettle();
      expect(requests, hasLength(1));
      expect(requests.single, {
        'classification_model_path': 'tgef.neri.json',
        'enabled': false,
        'positive_species': <String>[],
        'negative_species': <String>[],
        'profile': 'standard',
        'revision': 'rev-1',
        'source': '',
      });
      final panel = tester.widget<DinoTgefAdaptationPanel>(
        find.byType(DinoTgefAdaptationPanel),
      );
      expect(panel.snapshot.active, isFalse);
      expect(panel.learnedSpeciesCounts, learned);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'TGEF adaptation falls back to total learned counts when sources are absent',
    (tester) async {
      await tester.binding.setSurfaceSize(const Size(1100, 900));
      addTearDown(() => tester.binding.setSurfaceSize(null));
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          if (request.url.path == '/api/dino/learning/status') {
            final detailed =
                jsonDecode(request.body)['include_species'] == true;
            return jsonResponse(
              tgefStatus(
                detailed: detailed,
                learnedCounts: const {'马': 2, '豹猫': 1},
                originalSpecies: const ['马'],
                includeSources: false,
                includeSource: false,
                active: true,
                stale: true,
                positiveSpecies: const ['马'],
                negativeSpecies: const ['豹猫'],
                positiveCount: 2,
                negativeCount: 1,
              ),
            );
          }
          return jsonResponse({});
        }),
      );
      addTearDown(api.close);

      await tester.pumpWidget(host(api));
      await openTgefTab(tester);

      expect(find.textContaining('学习样本已变化，需要重新应用后才会生效。'), findsOneWidget);
      final dropdown = tester.widget<DropdownButton<String>>(
        find.byKey(const ValueKey('tgef-source-dropdown')),
      );
      expect(dropdown.value, '');
      expect(dropdown.items, hasLength(1));
      expect(find.text('当前接口未提供分来源样本，使用全部学习记录。'), findsOneWidget);
      await revealBelow(tester, find.byKey(const ValueKey('tgef-species-马')));
      expect(find.byKey(const ValueKey('tgef-species-马')), findsOneWidget);
      expect(find.byKey(const ValueKey('tgef-species-豹猫')), findsOneWidget);
      expect(roleFor(tester, '马'), TgefSpeciesRole.positive);
      expect(roleFor(tester, '豹猫'), TgefSpeciesRole.negative);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets('TGEF empty sample notice includes video boxes', (tester) async {
    await tester.binding.setSurfaceSize(const Size(1100, 900));
    addTearDown(() => tester.binding.setSurfaceSize(null));
    final api = NeriApiClient(
      httpClient: MockClient((request) async {
        if (request.url.path == '/api/dino/learning/status') {
          final detailed = jsonDecode(request.body)['include_species'] == true;
          return jsonResponse(
            tgefStatus(
              detailed: detailed,
              learnedCounts: const {},
              originalSpecies: const ['马'],
            ),
          );
        }
        return jsonResponse({});
      }),
    );
    addTearDown(api.close);

    await tester.pumpWidget(host(api));
    await openTgefTab(tester);
    final notice = find.textContaining('先人工确认照片或视频框并等待学习完成');
    await revealBelow(tester, notice);
    expect(notice, findsOneWidget);
    await tester.pumpWidget(const SizedBox.shrink());
  });

  testWidgets(
    'screened rejection explains that raw TGEF gate values are reference only',
    (tester) async {
      await tester.binding.setSurfaceSize(const Size(1100, 900));
      addTearDown(() => tester.binding.setSurfaceSize(null));
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          if (request.url.path == '/api/dino/learning/status') {
            final detailed =
                jsonDecode(request.body)['include_species'] == true;
            return jsonResponse(
              tgefStatus(
                detailed: detailed,
                learnedCounts: const {'马': 2},
                originalSpecies: const ['马'],
                screened: true,
              ),
            );
          }
          return jsonResponse({});
        }),
      );
      addTearDown(api.close);

      await tester.pumpWidget(host(api));
      await openLearningDetails(tester);
      expect(find.text('TGEF 原始分数和阈值仅供参考，以分层核验决定为准。'), findsOneWidget);
      expect(find.textContaining('自动放行还须通过本地近邻检查'), findsNothing);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets('active TGEF adaptation also requires the local neighbor check', (
    tester,
  ) async {
    await tester.binding.setSurfaceSize(const Size(1100, 900));
    addTearDown(() => tester.binding.setSurfaceSize(null));
    final api = NeriApiClient(
      httpClient: MockClient((request) async {
        if (request.url.path == '/api/dino/learning/status') {
          final detailed = jsonDecode(request.body)['include_species'] == true;
          return jsonResponse(
            tgefStatus(
              detailed: detailed,
              learnedCounts: const {'马': 2},
              originalSpecies: const ['马'],
              active: true,
              positiveSpecies: const ['马'],
              positiveCount: 1,
            ),
          );
        }
        return jsonResponse({});
      }),
    );
    addTearDown(api.close);

    await tester.pumpWidget(host(api));
    await openLearningDetails(tester);
    expect(find.text('当前已启用 TGEF 本地增量，自动放行还须通过本地近邻检查。'), findsOneWidget);
    await tester.pumpWidget(const SizedBox.shrink());
  });

  testWidgets(
    'TGEF auto-full panel enables automatically, rolls back, and re-enables',
    (tester) async {
      await tester.binding.setSurfaceSize(const Size(1100, 900));
      addTearDown(() => tester.binding.setSurfaceSize(null));
      const learned = {'马': 2, '赤狐': 3};
      const eligibleCount = 5;
      var mode = 'off';
      var active = false;
      var positiveCount = 0;
      var revision = 'rev-1';
      final requests = <Map<String, dynamic>>[];

      Map<String, dynamic> currentStatus({required bool detailed}) =>
          tgefStatus(
            detailed: detailed,
            learnedCounts: learned,
            originalSpecies: const ['马', '赤狐'],
            active: active,
            positiveSpecies: active ? const ['马', '赤狐'] : const [],
            positiveCount: positiveCount,
            negativeCount: 0,
            revision: revision,
            mode: mode,
            eligibleCount: eligibleCount,
          );

      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          if (request.url.path == '/api/dino/learning/status') {
            final detailed =
                jsonDecode(request.body)['include_species'] == true;
            return jsonResponse(currentStatus(detailed: detailed));
          }
          if (request.url.path == '/api/dino/learning/tgef-adaptation') {
            final body = Map<String, dynamic>.from(
              jsonDecode(request.body) as Map<String, dynamic>,
            );
            requests.add(body);
            revision = 'rev-${requests.length + 1}';
            if (body['enabled'] == true) {
              mode = 'auto_full';
              active = true;
              positiveCount = eligibleCount;
            } else {
              mode = 'off';
              active = false;
              positiveCount = 0;
            }
            return jsonResponse(currentStatus(detailed: true));
          }
          return jsonResponse({});
        }),
      );
      addTearDown(api.close);

      await tester.pumpWidget(host(api));
      await openTgefTab(tester);

      expect(find.text('自动全量拟合未开启'), findsOneWidget);
      expect(find.byKey(const ValueKey('tgef-source-dropdown')), findsNothing);
      expect(find.byKey(const ValueKey('tgef-profile')), findsNothing);
      expect(find.byKey(const ValueKey('tgef-species-马')), findsNothing);
      expect(find.byKey(const ValueKey('tgef-role-马')), findsNothing);

      final candidateSummary = find.text('候选 5 个 · 拟合样本 0 个');
      await revealBelow(tester, candidateSummary);
      expect(candidateSummary, findsOneWidget);
      final rollbackCopy = find.textContaining('不会删除确认记录');
      await revealBelow(tester, rollbackCopy);
      expect(rollbackCopy, findsOneWidget);
      expect(find.textContaining('正例'), findsNothing);

      final apply = find.byKey(const ValueKey('tgef-apply-adaptation'));
      expect(tester.widget<FilledButton>(apply).onPressed, isNotNull);
      await tester.tap(apply);
      await tester.pumpAndSettle();

      expect(requests, hasLength(1));
      expect(requests.single, {
        'classification_model_path': 'tgef.neri.json',
        'mode': 'auto_full',
        'enabled': true,
        'positive_species': <String>[],
        'negative_species': <String>[],
        'revision': 'rev-1',
      });
      var panel = tester.widget<DinoTgefAdaptationPanel>(
        find.byType(DinoTgefAdaptationPanel),
      );
      expect(panel.snapshot.mode, 'auto_full');
      expect(panel.snapshot.active, isTrue);
      expect(panel.snapshot.eligibleCount, eligibleCount);
      expect(panel.snapshot.positiveCount, eligibleCount);
      expect(panel.snapshot.negativeCount, 0);
      expect(panel.snapshot.revision, 'rev-2');
      expect(find.text('自动全量拟合'), findsOneWidget);
      expect(find.byKey(const ValueKey('tgef-apply-adaptation')), findsNothing);
      expect(find.textContaining('只有在本页'), findsNothing);
      expect(find.textContaining('正例'), findsNothing);
      final rollback = find.byKey(const ValueKey('tgef-disable-adaptation'));
      expect(tester.widget<OutlinedButton>(rollback).onPressed, isNotNull);

      await tester.tap(rollback);
      await tester.pumpAndSettle();

      expect(requests, hasLength(2));
      expect(requests.last, {
        'classification_model_path': 'tgef.neri.json',
        'mode': 'auto_full',
        'enabled': false,
        'positive_species': <String>[],
        'negative_species': <String>[],
        'revision': 'rev-2',
      });
      panel = tester.widget<DinoTgefAdaptationPanel>(
        find.byType(DinoTgefAdaptationPanel),
      );
      expect(panel.snapshot.mode, 'off');
      expect(panel.snapshot.active, isFalse);
      expect(panel.snapshot.positiveCount, 0);
      expect(panel.snapshot.eligibleCount, eligibleCount);
      expect(
        find.byKey(const ValueKey('tgef-disable-adaptation')),
        findsNothing,
      );
      expect(tester.widget<FilledButton>(apply).onPressed, isNotNull);
      expect(find.text('开启自动全量'), findsOneWidget);

      await tester.tap(apply);
      await tester.pumpAndSettle();
      expect(requests, hasLength(3));
      expect(requests.last['enabled'], isTrue);
      expect(requests.last['revision'], 'rev-3');
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'TGEF new mode keeps legacy manual configuration switchable and reversible',
    (tester) async {
      await tester.binding.setSurfaceSize(const Size(1100, 900));
      addTearDown(() => tester.binding.setSurfaceSize(null));
      final requests = <Map<String, dynamic>>[];
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          if (request.url.path == '/api/dino/learning/status') {
            final detailed =
                jsonDecode(request.body)['include_species'] == true;
            final enabled =
                requests.isNotEmpty && requests.last['enabled'] == true;
            return jsonResponse(
              tgefStatus(
                detailed: detailed,
                learnedCounts: const {'马': 3, '豹猫': 2},
                originalSpecies: const ['马'],
                active: true,
                positiveSpecies: const ['马'],
                negativeSpecies: enabled ? const [] : const ['豹猫'],
                positiveCount: 3,
                negativeCount: enabled ? 0 : 2,
                revision: enabled ? 'rev-2' : 'rev-1',
                mode: enabled ? 'auto_full' : 'manual',
                eligibleCount: 5,
              ),
            );
          }
          if (request.url.path == '/api/dino/learning/tgef-adaptation') {
            requests.add(
              Map<String, dynamic>.from(
                jsonDecode(request.body) as Map<String, dynamic>,
              ),
            );
            return jsonResponse(
              tgefStatus(
                detailed: true,
                learnedCounts: const {'马': 3, '豹猫': 2},
                originalSpecies: const ['马'],
                active: true,
                positiveSpecies: const ['马'],
                positiveCount: 3,
                revision: 'rev-2',
                mode: 'auto_full',
                eligibleCount: 5,
              ),
            );
          }
          return jsonResponse({});
        }),
      );
      addTearDown(api.close);

      await tester.pumpWidget(host(api));
      await openTgefTab(tester);

      expect(find.text('旧版手动拟合'), findsOneWidget);
      expect(find.byKey(const ValueKey('tgef-source-dropdown')), findsNothing);
      expect(find.byKey(const ValueKey('tgef-profile')), findsNothing);
      expect(find.byKey(const ValueKey('tgef-species-马')), findsNothing);
      expect(find.byKey(const ValueKey('tgef-role-negative')), findsNothing);
      expect(find.textContaining('当前加载旧版手动拟合'), findsOneWidget);

      final apply = find.byKey(const ValueKey('tgef-apply-adaptation'));
      final rollback = find.byKey(const ValueKey('tgef-disable-adaptation'));
      expect(tester.widget<FilledButton>(apply).onPressed, isNotNull);
      expect(tester.widget<OutlinedButton>(rollback).onPressed, isNotNull);
      expect(find.text('改用自动全量'), findsOneWidget);

      await tester.tap(apply);
      await tester.pumpAndSettle();
      expect(requests.single, {
        'classification_model_path': 'tgef.neri.json',
        'mode': 'auto_full',
        'enabled': true,
        'positive_species': <String>[],
        'negative_species': <String>[],
        'revision': 'rev-1',
      });
      final panel = tester.widget<DinoTgefAdaptationPanel>(
        find.byType(DinoTgefAdaptationPanel),
      );
      expect(panel.snapshot.mode, 'auto_full');
      expect(panel.snapshot.active, isTrue);
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets(
    'TGEF enabled auto-full while inactive shows fitting and rollback',
    (tester) async {
      await tester.binding.setSurfaceSize(const Size(1100, 900));
      addTearDown(() => tester.binding.setSurfaceSize(null));
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          if (request.url.path == '/api/dino/learning/status') {
            final detailed =
                jsonDecode(request.body)['include_species'] == true;
            return jsonResponse(
              tgefStatus(
                detailed: detailed,
                learnedCounts: const {'马': 4, '赤狐': 3},
                originalSpecies: const ['马', '赤狐'],
                active: false,
                stale: true,
                positiveSpecies: const ['马'],
                positiveCount: 4,
                revision: 'rev-3',
                mode: 'auto_full',
                eligibleCount: 7,
              ),
            );
          }
          return jsonResponse({});
        }),
      );
      addTearDown(api.close);

      await tester.pumpWidget(host(api));
      await openTgefTab(tester);

      expect(find.text('正在自动拟合'), findsOneWidget);
      expect(find.textContaining('正在后台更新'), findsOneWidget);
      expect(find.text('原模型'), findsOneWidget);
      expect(find.byKey(const ValueKey('tgef-apply-adaptation')), findsNothing);
      expect(find.textContaining('只有在本页'), findsNothing);
      expect(
        tester
            .widget<OutlinedButton>(
              find.byKey(const ValueKey('tgef-disable-adaptation')),
            )
            .onPressed,
        isNotNull,
      );
      await tester.pumpWidget(const SizedBox.shrink());
    },
  );

  testWidgets('TGEF auto-full can be enabled without candidates and waits', (
    tester,
  ) async {
    await tester.binding.setSurfaceSize(const Size(1100, 900));
    addTearDown(() => tester.binding.setSurfaceSize(null));
    var mode = 'off';
    var active = false;
    var stale = false;
    var revision = 'rev-1';
    final requests = <Map<String, dynamic>>[];
    Map<String, dynamic> currentStatus({required bool detailed}) => tgefStatus(
      detailed: detailed,
      learnedCounts: const {},
      originalSpecies: const ['马'],
      active: active,
      stale: stale,
      revision: revision,
      mode: mode,
      eligibleCount: 0,
    );
    final api = NeriApiClient(
      httpClient: MockClient((request) async {
        if (request.url.path == '/api/dino/learning/status') {
          final detailed = jsonDecode(request.body)['include_species'] == true;
          return jsonResponse(currentStatus(detailed: detailed));
        }
        if (request.url.path == '/api/dino/learning/tgef-adaptation') {
          final body = Map<String, dynamic>.from(
            jsonDecode(request.body) as Map<String, dynamic>,
          );
          requests.add(body);
          mode = body['enabled'] == true ? 'auto_full' : 'off';
          active = false;
          stale = false;
          revision = 'rev-2';
          return jsonResponse(currentStatus(detailed: true));
        }
        return jsonResponse({});
      }),
    );
    addTearDown(api.close);

    await tester.pumpWidget(host(api));
    await openTgefTab(tester);

    expect(find.text('自动全量拟合未开启'), findsOneWidget);
    final apply = find.byKey(const ValueKey('tgef-apply-adaptation'));
    expect(tester.widget<FilledButton>(apply).onPressed, isNotNull);
    final offNotice = find.textContaining('仍可先开启');
    await revealBelow(tester, offNotice);
    expect(offNotice, findsOneWidget);

    await tester.tap(apply);
    await tester.pumpAndSettle();

    expect(requests.single, {
      'classification_model_path': 'tgef.neri.json',
      'mode': 'auto_full',
      'enabled': true,
      'positive_species': <String>[],
      'negative_species': <String>[],
      'revision': 'rev-1',
    });
    final panel = tester.widget<DinoTgefAdaptationPanel>(
      find.byType(DinoTgefAdaptationPanel),
    );
    expect(panel.snapshot.mode, 'auto_full');
    expect(panel.snapshot.active, isFalse);
    expect(find.text('等待动物样本'), findsOneWidget);
    expect(find.byKey(const ValueKey('tgef-apply-adaptation')), findsNothing);
    expect(
      tester
          .widget<OutlinedButton>(
            find.byKey(const ValueKey('tgef-disable-adaptation')),
          )
          .onPressed,
      isNotNull,
    );
    final waitingNotice = find.textContaining('会自动开始拟合');
    await revealBelow(tester, waitingNotice);
    expect(waitingNotice, findsOneWidget);
    await tester.pumpWidget(const SizedBox.shrink());
  });

  testWidgets('models without tgef_adaptation keep the original dialog', (
    tester,
  ) async {
    final api = NeriApiClient(
      httpClient: MockClient((request) async {
        if (request.url.path == '/api/dino/learning/status') {
          final detailed = jsonDecode(request.body)['include_species'] == true;
          return jsonResponse(
            tgefStatus(
              detailed: detailed,
              learnedCounts: const {'马': 2},
              originalSpecies: const ['马', '人员'],
              includeAdaptation: false,
            ),
          );
        }
        return jsonResponse({});
      }),
    );
    addTearDown(api.close);

    await tester.pumpWidget(host(api, modelPath: 'production.neri.json'));
    await openLearningDetails(tester);
    expect(find.text('TGEF 本地增量'), findsNothing);
    expect(find.text('原有物种（2）'), findsOneWidget);
    await tester.pumpWidget(const SizedBox.shrink());
  });
}
