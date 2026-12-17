import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:neri_flutter/src/api_client.dart';
import 'package:neri_flutter/src/models/job.dart';
import 'package:neri_flutter/src/models/settings.dart';
import 'package:neri_flutter/src/models/theme_settings.dart';
import 'package:neri_flutter/src/screens/preview_screen.dart';
import 'package:neri_flutter/src/screens/settings_screen.dart';
import 'package:neri_flutter/src/widgets/summary_dialog_button.dart';
import 'package:neri_flutter/src/widgets/validation_group_menu.dart';

void main() {
  testWidgets(
    'validation target picker searches species without losing checks',
    (tester) async {
      final available = ValueNotifier<ValidationTargets?>(
        const ValidationTargets(
          species: {'赤狐', '灰雁', '大白鹭'},
          clusters: {1, 10},
        ),
      );
      addTearDown(available.dispose);
      ValidationGroupView? changed;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ValidationGroupMenu(
              view: const (
                status: GroupValidationStatus.all,
                order: SpeciesGroupOrder.standard,
                targets: ValidationTargets(species: {'赤狐'}),
              ),
              availableTargets: available,
              onChanged: (value) => changed = value,
            ),
          ),
        ),
      );

      await tester.tap(find.byKey(const ValueKey('validation-group-filter')));
      await tester.pumpAndSettle();
      await tester.tap(find.widgetWithText(MenuItemButton, '物种和聚类簇'));
      await tester.pumpAndSettle();

      final speciesSearch = find.byKey(
        const ValueKey('validation-group-species-search'),
      );
      expect(speciesSearch, findsOneWidget);
      const options = ['大白鹭', '灰雁', '赤狐'];

      Future<void> expectOnlyMatch(String query, String expected) async {
        await tester.enterText(speciesSearch, query);
        await tester.pumpAndSettle();
        for (final option in options) {
          expect(
            find.widgetWithText(CheckboxListTile, option),
            option == expected ? findsOneWidget : findsNothing,
            reason: '$query should match $expected',
          );
        }
      }

      await expectOnlyMatch('dbl', '大白鹭');
      await expectOnlyMatch('huiyan', '灰雁');
      await expectOnlyMatch('cihu', '赤狐');
      await expectOnlyMatch('灰', '灰雁');

      await tester.enterText(speciesSearch, '');
      await tester.pumpAndSettle();
      expect(
        tester
            .widget<CheckboxListTile>(
              find.widgetWithText(CheckboxListTile, '赤狐'),
            )
            .value,
        isTrue,
      );

      await tester.tap(find.widgetWithText(CheckboxListTile, '灰雁'));
      await tester.pump();
      await tester.enterText(speciesSearch, 'dbl');
      await tester.pumpAndSettle();
      expect(find.widgetWithText(CheckboxListTile, '灰雁'), findsNothing);
      await tester.enterText(speciesSearch, '');
      await tester.pumpAndSettle();
      expect(
        tester
            .widget<CheckboxListTile>(
              find.widgetWithText(CheckboxListTile, '灰雁'),
            )
            .value,
        isTrue,
      );

      await tester.tap(find.widgetWithText(FilledButton, '应用'));
      await tester.pumpAndSettle();
      expect(changed, isNotNull);
      expect(changed!.targets.species, unorderedEquals({'赤狐', '灰雁'}));
      expect(changed!.targets.clusters, isEmpty);
    },
  );

  testWidgets(
    'recognized species dialog searches and keeps hidden selections',
    (tester) async {
      await tester.binding.setSurfaceSize(const Size(1400, 1000));
      addTearDown(() => tester.binding.setSurfaceSize(null));
      final api = _modelClassesApi([
        {'id': 0, 'name': 'chihu', 'display_name': '赤狐'},
        {'id': 1, 'name': 'dabailu', 'display_name': '大白鹭'},
        {'id': 2, 'name': 'huiyan', 'display_name': '灰雁'},
        {'id': 3, 'name': 'canglu', 'display_name': '苍鹭'},
      ]);
      final theme = ValueNotifier(const ThemeSettings());
      final saves = <Map<String, dynamic>>[];
      addTearDown(api.close);
      addTearDown(theme.dispose);

      await tester.pumpWidget(
        _settingsApp(
          api: api,
          theme: theme,
          onSave: (draft) async => saves.add(draft),
          settings: const {
            'selected_species_names': ['赤狐'],
          },
        ),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 100));

      final trigger = find.widgetWithText(SummaryDialogButton, '赤狐');
      expect(trigger, findsOneWidget);
      await tester.ensureVisible(trigger);
      await tester.pump();
      await tester.tap(trigger);
      await tester.pumpAndSettle();

      final speciesSearch = find.byKey(
        const ValueKey('settings-species-search'),
      );
      expect(speciesSearch, findsOneWidget);

      await tester.enterText(speciesSearch, 'dbl');
      await tester.pumpAndSettle();
      expect(find.widgetWithText(CheckboxListTile, '大白鹭'), findsOneWidget);
      expect(find.widgetWithText(CheckboxListTile, '灰雁'), findsNothing);
      await tester.tap(find.widgetWithText(CheckboxListTile, '大白鹭'));
      await tester.pump();

      await tester.enterText(speciesSearch, 'hy');
      await tester.pumpAndSettle();
      expect(find.widgetWithText(CheckboxListTile, '灰雁'), findsOneWidget);
      await tester.tap(find.widgetWithText(CheckboxListTile, '灰雁'));
      await tester.pump();

      await tester.enterText(speciesSearch, '');
      await tester.pumpAndSettle();
      for (final selected in ['赤狐', '大白鹭', '灰雁']) {
        expect(
          tester
              .widget<CheckboxListTile>(
                find.widgetWithText(CheckboxListTile, selected),
              )
              .value,
          isTrue,
        );
      }
      expect(
        tester
            .widget<CheckboxListTile>(
              find.widgetWithText(CheckboxListTile, '苍鹭'),
            )
            .value,
        isFalse,
      );

      await tester.tap(find.widgetWithText(FilledButton, '确定'));
      await tester.pumpAndSettle();
      expect(
        find.widgetWithText(SummaryDialogButton, '赤狐, 大白鹭, 灰雁'),
        findsOneWidget,
      );
      await tester.pumpWidget(const SizedBox.shrink());
      await tester.pump();
    },
  );

  testWidgets(
    'quick mark add and edit search candidates and keep custom names',
    (tester) async {
      await tester.binding.setSurfaceSize(const Size(1400, 1000));
      addTearDown(() => tester.binding.setSurfaceSize(null));
      final api = _modelClassesApi([
        {'id': 0, 'name': 'huiyan', 'display_name': '灰雁'},
        {'id': 1, 'name': 'dabailu', 'display_name': '大白鹭'},
        {'id': 2, 'name': 'chihu', 'display_name': '赤狐'},
      ]);
      final theme = ValueNotifier(const ThemeSettings());
      final saves = <Map<String, dynamic>>[];
      addTearDown(api.close);
      addTearDown(theme.dispose);

      await tester.pumpWidget(
        _settingsApp(
          api: api,
          theme: theme,
          onSave: (draft) async => saves.add(draft),
          settings: const {
            'quick_mark_list': ['灰雁', '赤狐'],
          },
        ),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 100));
      await tester.tap(find.text('基础设置').first);
      await tester.pumpAndSettle();

      final trigger = find.widgetWithText(SummaryDialogButton, '灰雁、赤狐');
      expect(trigger, findsOneWidget);
      await tester.ensureVisible(trigger);
      await tester.pump();
      await tester.tap(trigger);
      await tester.pumpAndSettle();

      Finder dialogFields() => find.descendant(
        of: find.byType(AlertDialog),
        matching: find.byType(TextField),
      );
      expect(dialogFields(), findsNWidgets(3));

      await tester.enterText(dialogFields().at(1), 'dbl');
      await tester.pumpAndSettle();
      expect(find.byKey(const ValueKey('species-option-大白鹭')), findsOneWidget);
      await tester.tap(find.byKey(const ValueKey('species-option-大白鹭')));
      await tester.pumpAndSettle();
      expect(
        tester.widget<TextField>(dialogFields().at(1)).controller?.text,
        '大白鹭',
      );

      await tester.enterText(dialogFields().at(2), '自定义编辑');
      await tester.pumpAndSettle();
      expect(
        tester.widget<TextField>(dialogFields().at(2)).controller?.text,
        '自定义编辑',
      );

      final newField = find.byKey(const ValueKey('settings-quick-mark-new'));
      await tester.enterText(newField, 'ma');
      await tester.pumpAndSettle();
      await tester.tap(find.widgetWithText(FilledButton, '新增'));
      await tester.pumpAndSettle();
      expect(
        tester.widget<TextField>(dialogFields().at(3)).controller?.text,
        '马',
      );

      await tester.enterText(newField, '自定义新增');
      await tester.pumpAndSettle();
      await tester.tap(find.widgetWithText(FilledButton, '新增'));
      await tester.pumpAndSettle();
      expect(dialogFields(), findsNWidgets(5));

      await tester.enterText(dialogFields().at(1), 'h');
      await tester.pumpAndSettle();
      await tester.tap(find.widgetWithText(FilledButton, '保存'));
      await tester.pumpAndSettle();
      expect(find.byType(AlertDialog), findsOneWidget);
      expect(find.text('请从物种联想结果中选择「h」对应的规范物种'), findsOneWidget);

      await tester.enterText(dialogFields().at(1), '大白鹭');
      await tester.pumpAndSettle();
      await tester.tap(find.widgetWithText(FilledButton, '保存'));
      await tester.pumpAndSettle();
      await tester.pump(const Duration(milliseconds: 900));
      await tester.pump();
      expect(saves, isNotEmpty);
      expect(saves.last['quick_mark_list'], ['大白鹭', '自定义编辑', '马', '自定义新增']);
      await tester.pumpWidget(const SizedBox.shrink());
      await tester.pump();
    },
  );

  testWidgets('preview species dropdown filters existing options', (
    tester,
  ) async {
    await tester.binding.setSurfaceSize(const Size(1200, 900));
    addTearDown(() => tester.binding.setSurfaceSize(null));
    final item = DetectionItem(
      filename: 'bird.png',
      path: 'unavailable.png',
      fileType: 'png',
      species: const ['灰雁', '大白鹭', '赤狐'],
      confidence: 0.9,
    );
    var selected = '灰雁';
    String? lastChanged;

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: StatefulBuilder(
            builder: (context, setHarnessState) {
              return PreviewScreen(
                inputPath: 'preview-test',
                items: [item],
                selectedIndex: 0,
                selectedItem: item,
                speciesTypes: const {},
                useCombinedConfidence: false,
                showDetections: true,
                onShowDetectionsChanged: (_) {},
                selectedSpeciesFilter: selected,
                onSpeciesFilterChanged: (value) {
                  lastChanged = value;
                  setHarnessState(() => selected = value);
                },
                confidenceThreshold: 0.25,
                onConfidenceThresholdChanged: (_) {},
                detecting: false,
                loading: false,
                onDetectCurrentImage: (_) {},
                onSelected: (_, _) {},
                onLoadMetadata: (_) async {},
                onRefresh: () async {},
                onOpenExternal: (_) {},
              );
            },
          ),
        ),
      ),
    );
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 100));

    final dropdown = find.byKey(const ValueKey('preview-species-filter'));
    // Let the missing-image read finish outside the fake async clock.
    for (
      var i = 0;
      i < 40 && find.byType(CircularProgressIndicator).evaluate().isNotEmpty;
      i++
    ) {
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 10)),
      );
      await tester.pump();
    }
    expect(dropdown, findsOneWidget);
    const allOptions = ['全局设置', '灰雁', '大白鹭', '赤狐'];

    await tester.tap(dropdown);
    await tester.pumpAndSettle();
    for (final option in allOptions) {
      expect(find.widgetWithText(MenuItemButton, option), findsOneWidget);
    }

    Future<void> filterAndSelect(String query, String expected) async {
      final field = find.descendant(
        of: dropdown,
        matching: find.byType(TextField),
      );
      await tester.enterText(field, query);
      await tester.pumpAndSettle();
      for (final option in allOptions) {
        expect(
          find.widgetWithText(MenuItemButton, option),
          option == expected ? findsOneWidget : findsNothing,
          reason: '$query should match $expected',
        );
      }
      await tester.tap(find.widgetWithText(MenuItemButton, expected));
      await tester.pumpAndSettle();
      expect(lastChanged, expected);
    }

    await filterAndSelect('赤', '赤狐');
    await tester.tap(dropdown);
    await tester.pumpAndSettle();
    await filterAndSelect('huiyan', '灰雁');
    await tester.tap(dropdown);
    await tester.pumpAndSettle();
    await filterAndSelect('cihu', '赤狐');
    await tester.tap(dropdown);
    await tester.pumpAndSettle();
    await filterAndSelect('dbl', '大白鹭');
    await tester.pumpWidget(const SizedBox.shrink());
    await tester.pump();
  });
}

http.Response _jsonResponse(Object value) => http.Response.bytes(
  utf8.encode(jsonEncode(value)),
  200,
  headers: const {'content-type': 'application/json; charset=utf-8'},
);

NeriApiClient _modelClassesApi(List<Map<String, dynamic>> classes) {
  return NeriApiClient(
    httpClient: MockClient((request) async {
      if (request.url.path == '/api/models/classes') {
        return _jsonResponse(classes);
      }
      if (request.url.path == '/api/environment/dinov3-status') {
        return _jsonResponse({
          'installed': false,
          'healthy': false,
          'message': 'Neri1.2preview 未安装。',
        });
      }
      return _jsonResponse({});
    }),
  );
}

Widget _settingsApp({
  required NeriApiClient api,
  required ValueNotifier<ThemeSettings> theme,
  required ValueChanged<Map<String, dynamic>> onSave,
  required Map<String, dynamic> settings,
}) {
  return MaterialApp(
    home: Scaffold(
      body: SettingsScreen(
        settings: NeriSettings.fromJson({
          'selected_model': 'detector.pt',
          'available_models': [
            {'name': 'Detector', 'path': 'detector.pt'},
          ],
          'available_classification_models': <Map<String, dynamic>>[],
          'species_types': <String, String>{},
          'settings': settings,
        }),
        autoGroupInferredBurstSize: null,
        apiClient: api,
        themeNotifier: theme,
        onUpdateTheme: (_) {},
        closeBehavior: 'ask',
        onCloseBehaviorChanged: (_) {},
        onSaveSettings: (draft) async => onSave(draft),
        onCheckForUpdates:
            ({required channel, required downloadSource}) async {},
        onShowMessage: (_) {},
      ),
    ),
  );
}
