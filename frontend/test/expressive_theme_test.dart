import 'dart:ui' as ui;

import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/app_theme.dart';
import 'package:neri_flutter/src/widgets/expressive_action_button.dart';
import 'package:neri_flutter/src/widgets/expressive_dialog.dart';
import 'package:neri_flutter/src/widgets/expressive_loading_indicator.dart';
import 'package:neri_flutter/src/widgets/quick_mark_panel.dart';
import 'package:neri_flutter/src/widgets/rounded_scroll_viewport.dart';
import 'package:neri_flutter/src/widgets/selectable_list_card.dart';
import 'package:neri_flutter/src/widgets/settings_section.dart';
import 'package:neri_flutter/src/widgets/workspace_panels.dart';

Widget _actionHost(VoidCallback? onPressed, {bool disableAnimations = false}) {
  return MaterialApp(
    theme: buildNeriTheme(ColorScheme.fromSeed(seedColor: Colors.teal)),
    home: MediaQuery(
      data: MediaQueryData(disableAnimations: disableAnimations),
      child: Scaffold(
        body: Center(
          child: ExpressiveActionButton(
            onPressed: onPressed,
            icon: const Icon(Icons.play_arrow_rounded),
            label: const Text('Run'),
          ),
        ),
      ),
    ),
  );
}

double _actionScale(WidgetTester tester) => tester
    .widget<ScaleTransition>(
      find.descendant(
        of: find.byType(ExpressiveActionButton),
        matching: find.byType(ScaleTransition),
      ),
    )
    .scale
    .value;

void main() {
  testWidgets(
    'compact marking matches the single-column reference and pins both footers',
    (tester) async {
      tester.view.devicePixelRatio = 1;
      tester.view.physicalSize = const Size(800, 720);
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      Future<void> show(double height) => tester.pumpWidget(
        MaterialApp(
          theme: buildNeriTheme(ColorScheme.fromSeed(seedColor: Colors.teal)),
          home: Scaffold(
            body: SizedBox(
              width: QuickMarkPanel.width,
              height: height,
              child: QuickMarkPanel(
                species: const [
                  '人员',
                  '赤狐',
                  '鹅喉羚',
                  '中亚兔',
                  '工作人员',
                  '车辆',
                  '家马',
                  '蒙古野驴',
                  '鹗',
                ],
                quantities: const [
                  '1',
                  '2',
                  '3',
                  '4',
                  '5',
                  '6',
                  '7',
                  '8',
                  '9',
                  '10',
                  '25',
                  '50',
                ],
                pendingSpecies: const [],
                pendingQuantities: const [],
                onSpecies: (_) {},
                onQuantity: (_) {},
                onCorrect: () {},
                onEmpty: () {},
                onOther: () {},
                onUndo: null,
                undoTooltip: '撤回上一步校验',
                enabled: true,
              ),
            ),
          ),
        ),
      );
      await show(625);
      Rect rect(String label) =>
          tester.getRect(find.widgetWithText(FilledButton, label));
      expect(tester.getSize(find.byType(QuickMarkPanel)).width, 190);
      expect(rect('人员').size, const Size(88, 36));
      expect(rect('1').size, const Size(62, 30));
      expect(rect('正确').top, rect('1').top);
      expect(rect('空').top, rect('正确').bottom + 6);
      expect(rect('人员').top, rect('空').bottom + 18);
      expect(rect('赤狐').top, rect('人员').bottom + 6);
      expect(rect('2').top, rect('1').bottom + 6);
      expect(rect('50').left, rect('1').left);
      expect(rect('其他').size, const Size(88, 40));
      final undo = find.widgetWithIcon(IconButton, Icons.undo_rounded);
      expect(tester.getRect(undo).size, const Size.square(40));
      expect(tester.getRect(undo).bottom, rect('其他').bottom);
      await show(320);
      for (final key in ['mark-species', 'mark-quantities']) {
        final list = find.byKey(PageStorageKey(key));
        final clip = find.ancestor(
          of: list,
          matching: find.byType(RoundedScrollViewport),
        );
        final button = rect(key == 'mark-species' ? '人员' : '1');
        expect(
          tester.widget<RoundedScrollViewport>(clip).radius,
          button.height / 2,
        );
        expect(tester.getRect(clip), tester.getRect(list));
      }
      final footer = rect('其他');
      final undoRect = tester.getRect(undo);
      await tester.drag(find.text('赤狐'), const Offset(0, -220));
      await tester.drag(find.text('4'), const Offset(0, -220));
      await tester.pumpAndSettle();
      expect(rect('其他'), footer);
      expect(tester.getRect(undo), undoRect);
      expect(find.text('50').hitTestable(), findsOneWidget);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets('settings keep rounded edges and the last control reachable', (
    tester,
  ) async {
    var taps = 0;
    Future<void> show(double height) => tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: SizedBox(
            width: 520,
            height: height,
            child: SettingsSection(
              title: 'Settings',
              subtitle: 'Options',
              icon: Icons.tune,
              child: GestureDetector(
                behavior: HitTestBehavior.opaque,
                onTap: () => taps++,
                child: SizedBox(
                  height: 800,
                  child: Align(
                    alignment: Alignment.bottomCenter,
                    child: FilledButton(
                      onPressed: () => taps++,
                      child: const Text('Last'),
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
    await show(360);
    final scroll = find.byType(SingleChildScrollView);
    final title = find.text('Settings');
    final heading = tester.getRect(title);
    await tester.drag(scroll, const Offset(0, -140));
    await tester.pumpAndSettle();
    expect(tester.getRect(title), heading);
    final viewport = tester.getRect(scroll);
    expect(viewport, tester.getRect(find.byType(Card)).deflate(10));
    for (final y in [viewport.top + 2, viewport.bottom - 2]) {
      await tester.tapAt(Offset(viewport.left + 2, y));
      await tester.tapAt(Offset(viewport.right - 2, y));
    }
    expect(taps, 0);
    await tester.tapAt(viewport.bottomCenter - const Offset(0, 2));
    expect(taps, 1);

    await show(160);
    await tester.ensureVisible(find.text('Last'));
    await tester.pumpAndSettle();
    expect(title.hitTestable(), findsNothing);
    await tester.tap(find.text('Last'));
    expect(taps, 2);
    expect(tester.takeException(), isNull);
  });

  testWidgets('custom light and dark schemes survive in the rendered app', (
    tester,
  ) async {
    for (final brightness in Brightness.values) {
      final scheme = ColorScheme.fromSeed(
        seedColor: Colors.deepOrange,
        brightness: brightness,
      ).copyWith(primary: const Color(0xff345678));
      late ThemeData inheritedTheme;
      await tester.pumpWidget(
        MaterialApp(
          theme: buildNeriTheme(scheme),
          home: Builder(
            builder: (context) {
              inheritedTheme = Theme.of(context);
              return const Scaffold(body: Text('Content'));
            },
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(inheritedTheme.colorScheme, scheme);
      expect(inheritedTheme.brightness, brightness);
      expect(inheritedTheme.scaffoldBackgroundColor, scheme.surface);
      expect(tester.takeException(), isNull);
    }
  });

  testWidgets(
    'dialogs wrap long labels and respect reduced motion in dark mode',
    (tester) async {
      const label = '需要安装联合模型组件与运行环境';
      final scheme = ColorScheme.fromSeed(
        seedColor: Colors.teal,
        brightness: Brightness.dark,
      );
      tester.view.physicalSize = const Size(460, 610);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      await tester.pumpWidget(
        MaterialApp(
          theme: buildNeriTheme(scheme),
          builder: (context, child) => MediaQuery(
            data: MediaQuery.of(context).copyWith(
              textScaler: TextScaler.linear(1.4),
              disableAnimations: true,
            ),
            child: child!,
          ),
          home: Scaffold(
            body: Builder(
              builder: (context) => FilledButton(
                onPressed: () => showDialog<void>(
                  context: context,
                  builder: (dialog) => AlertDialog(
                    title: const NeriDialogTitle(
                      icon: Icons.download_rounded,
                      title: label,
                    ),
                    content: const Text('安装前请确认模型版本。'),
                    actions: [
                      TextButton(
                        onPressed: () => Navigator.pop(dialog),
                        child: const Text('取消'),
                      ),
                    ],
                  ),
                ),
                child: const Text('打开'),
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.text('打开'));
      await tester.pumpAndSettle();
      expect(find.text(label), findsOneWidget);
      final glyph = find.byType(NeriEmblem);
      final transform = tester.widget<Transform>(
        find
            .descendant(
              of: find.byType(NeriEntrance),
              matching: find.byType(Transform),
            )
            .first,
      );
      expect(transform.transform.isIdentity(), isTrue);
      expect(
        tester
            .widget<Icon>(
              find.descendant(of: glyph, matching: find.byType(Icon)),
            )
            .color,
        scheme.onPrimaryContainer,
      );
      await tester.tap(find.text('取消'));
      await tester.pumpAndSettle();
      expect(find.byType(AlertDialog), findsNothing);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'workspace emblem animates only while loading and honors reduced motion',
    (tester) async {
      Future<void> show({required bool loading, bool reduce = false}) {
        return tester.pumpWidget(
          MaterialApp(
            home: MediaQuery(
              data: MediaQueryData(disableAnimations: reduce),
              child: Scaffold(
                body: WorkspaceEmptyState(
                  icon: Icons.fact_check_outlined,
                  message: loading ? '正在读取待校验图像…' : '暂无待校验图像。',
                  loading: loading,
                ),
              ),
            ),
          ),
        );
      }

      final emblem = find.byType(NeriEmblem);
      final icon = find.byIcon(Icons.fact_check_outlined);
      await show(loading: false);
      await tester.pumpAndSettle();
      final bounds = tester.getRect(emblem);
      final iconBounds = tester.getRect(icon);
      final originalColor = tester.widget<Icon>(icon).color;
      await show(loading: true);
      final indicator = find.byType(ExpressiveLoadingIndicator);
      expect(find.descendant(of: indicator, matching: icon), findsOneWidget);
      expect(tester.widget<Icon>(icon).color, originalColor);
      expect(emblem, findsNothing);
      for (final ms in [350, 850, 650, 950, 1200, 700]) {
        await tester.pump(Duration(milliseconds: ms));
        expect(tester.binding.transientCallbackCount, greaterThan(0));
        expect(tester.getRect(indicator), bounds);
        expect(tester.getRect(icon), iconBounds);
      }
      await show(loading: true, reduce: true);
      await tester.pumpAndSettle();
      expect(tester.binding.transientCallbackCount, 0);
      expect(tester.getRect(indicator), bounds);
      expect(tester.getRect(icon), iconBounds);
      await show(loading: true);
      await tester.pump(const Duration(milliseconds: 400));
      expect(tester.binding.transientCallbackCount, greaterThan(0));
      await show(loading: false);
      await tester.pumpAndSettle();
      expect(tester.binding.transientCallbackCount, 0);
      expect(indicator, findsNothing);
      expect(icon, findsOneWidget);
      expect(tester.getRect(emblem), bounds);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets('morphing background stays centered through all seven shapes', (
    tester,
  ) async {
    const size = 92.0;
    await tester.pumpWidget(
      const MaterialApp(
        home: Center(
          child: ExpressiveLoadingIndicator(
            icon: Icons.fact_check_outlined,
            size: size,
          ),
        ),
      ),
    );
    final background = tester.renderObject<RenderRepaintBoundary>(
      find.descendant(
        of: find.byType(ExpressiveLoadingIndicator),
        matching: find.byType(RepaintBoundary),
      ),
    );
    final icon = find.byIcon(Icons.fact_check_outlined);
    final center = tester.getCenter(icon);
    await tester.pump();
    for (var frame = 0; frame < 14; frame++) {
      if (frame > 0) await tester.pump(const Duration(microseconds: 333333));
      expect(tester.getCenter(icon), center);
      // A centered bounding box alone does not guarantee a centered silhouette.
      final offset = await tester.runAsync(() async {
        final image = await background.toImage();
        try {
          final rgba = (await image.toByteData(
            format: ui.ImageByteFormat.rawRgba,
          ))!;
          var mass = 0;
          var xSum = 0.0;
          var ySum = 0.0;
          for (var y = 0; y < image.height; y++) {
            for (var x = 0; x < image.width; x++) {
              final alpha = rgba.getUint8((y * image.width + x) * 4 + 3);
              mass += alpha;
              xSum += (x + .5) * alpha;
              ySum += (y + .5) * alpha;
            }
          }
          expect(mass, greaterThan(0));
          return Offset(xSum / mass, ySum / mass) -
              const Offset(size / 2, size / 2);
        } finally {
          image.dispose();
        }
      });
      expect(offset!.distance, lessThan(.1), reason: 'sample $frame');
    }
    await tester.pumpWidget(const SizedBox.shrink());
  });

  testWidgets('primary action activates once and disabled action stays inert', (
    tester,
  ) async {
    var activations = 0;
    await tester.pumpWidget(_actionHost(() => activations++));
    await tester.tap(find.text('Run'));
    await tester.pumpAndSettle();
    expect(activations, 1);

    await tester.pumpWidget(_actionHost(null));
    await tester.tap(find.text('Run'));
    await tester.pumpAndSettle();
    expect(activations, 1);
    expect(_actionScale(tester), closeTo(1, 0.001));
  });

  testWidgets(
    'primary action has a large target and only active taps vibrate',
    (tester) async {
      final feedback = <Object?>[];
      final messenger = tester.binding.defaultBinaryMessenger;
      messenger.setMockMethodCallHandler(SystemChannels.platform, (call) async {
        if (call.method == 'HapticFeedback.vibrate') {
          feedback.add(call.arguments);
        }
        return null;
      });
      addTearDown(
        () => messenger.setMockMethodCallHandler(SystemChannels.platform, null),
      );
      await tester.pumpWidget(_actionHost(() {}));
      final target = tester.getSize(find.byType(FilledButton));
      expect(target.height, greaterThanOrEqualTo(48));
      expect(target.width, greaterThanOrEqualTo(48));
      await tester.tap(find.text('Run'));
      await tester.pumpAndSettle();
      await tester.pumpWidget(_actionHost(null));
      await tester.tap(find.text('Run'));
      await tester.pumpAndSettle();
      expect(feedback, ['HapticFeedbackType.lightImpact']);
    },
  );

  testWidgets('holding an action contracts it and releasing restores it', (
    tester,
  ) async {
    var activations = 0;
    await tester.pumpWidget(_actionHost(() => activations++));
    final gesture = await tester.startGesture(
      tester.getCenter(find.text('Run')),
    );
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 250));
    expect(_actionScale(tester), lessThan(0.99));
    expect(activations, 0);
    await gesture.up();
    await tester.pumpAndSettle();
    expect(_actionScale(tester), closeTo(1, 0.001));
    expect(activations, 1);
  });

  testWidgets('reduced motion keeps the action still while preserving taps', (
    tester,
  ) async {
    var activations = 0;
    await tester.pumpWidget(
      _actionHost(() => activations++, disableAnimations: true),
    );
    final gesture = await tester.startGesture(
      tester.getCenter(find.text('Run')),
    );
    await tester.pump(const Duration(milliseconds: 250));
    expect(_actionScale(tester), 1);
    await gesture.up();
    await tester.pumpAndSettle();
    expect(_actionScale(tester), 1);
    expect(activations, 1);
  });

  testWidgets('list selection and lazy secondary-click menus still work', (
    tester,
  ) async {
    int? selected;
    int? menuItem;
    var menuActivations = 0;
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: SelectableListCard<int>(
            items: const [0, 1, 2],
            selectedIndex: 0,
            titleBuilder: (item) => 'Item $item',
            onSelected: (index, item) => selected = item,
            onMenuOpening: (index, item) => menuItem = item,
            menuChildrenBuilder: (context, index, item) => [
              MenuItemButton(
                onPressed: () => menuActivations++,
                child: Text('Inspect $item'),
              ),
            ],
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    expect(find.text('Inspect 1'), findsNothing);
    await tester.tap(find.text('Item 1'));
    expect(selected, 1);
    await tester.tap(
      find.text('Item 1'),
      kind: PointerDeviceKind.mouse,
      buttons: kSecondaryMouseButton,
    );
    await tester.pumpAndSettle();
    expect(menuItem, 1);
    expect(find.text('Inspect 1'), findsOneWidget);
    await tester.tap(find.text('Inspect 1'));
    await tester.pumpAndSettle();
    expect(menuActivations, 1);
    expect(find.text('Inspect 1'), findsNothing);
  });

  testWidgets(
    'partially scrolled rows follow the rounded viewport at both ends',
    (tester) async {
      final taps = <int>[];
      await tester.pumpWidget(
        MaterialApp(
          home: Center(
            child: SizedBox(
              width: 240,
              height: 168,
              child: SelectableListCard<int>(
                items: const [0, 1, 2, 3, 4],
                selectedIndex: 2,
                padding: const EdgeInsets.symmetric(vertical: 6),
                titleBuilder: (item) => 'Row $item',
                subtitleBuilder: (item) => 'Group $item',
                onSelected: (index, item) => taps.add(item),
              ),
            ),
          ),
        ),
      );
      final list = find.byType(ListView);
      final scrollable = tester.state<ScrollableState>(
        find.descendant(of: list, matching: find.byType(Scrollable)),
      );
      scrollable.position.jumpTo(40);
      await tester.pumpAndSettle();

      final viewport = tester.getRect(list);
      expect(viewport, tester.getRect(find.byType(Card)).deflate(8));
      for (final y in [viewport.top + 2, viewport.bottom - 2]) {
        await tester.tapAt(Offset(viewport.left + 2, y));
        await tester.tapAt(Offset(viewport.right - 2, y));
      }
      expect(taps, isEmpty);
      await tester.tapAt(viewport.topCenter + const Offset(0, 2));
      await tester.tapAt(viewport.bottomCenter - const Offset(0, 2));
      expect(taps, [0, 2]);
    },
  );

  testWidgets('jumping selection scrolls a cached offscreen row into view', (
    tester,
  ) async {
    var selectedIndex = 0;
    late StateSetter updateSelection;
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: Center(
            child: SizedBox(
              width: 320,
              height: 240,
              child: StatefulBuilder(
                builder: (context, setState) {
                  updateSelection = setState;
                  return SelectableListCard<int>(
                    items: List.generate(20, (index) => index),
                    selectedIndex: selectedIndex,
                    titleBuilder: (item) => 'Row $item',
                    onSelected: (index, item) {},
                  );
                },
              ),
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    final list = find.byType(ListView);
    final scrollable = tester.state<ScrollableState>(
      find.descendant(of: list, matching: find.byType(Scrollable)),
    );
    expect(scrollable.position.pixels, 0);
    updateSelection(() => selectedIndex = 6);
    await tester.pumpAndSettle();
    expect(scrollable.position.pixels, greaterThan(0));
    final viewport = tester.getRect(list);
    final selectedRow = tester.getRect(find.text('Row 6'));
    expect(selectedRow.top, greaterThanOrEqualTo(viewport.top));
    expect(selectedRow.bottom, lessThanOrEqualTo(viewport.bottom));
    expect(tester.takeException(), isNull);
  });

  testWidgets(
    'distant selections remain visible without building intervening rows',
    (tester) async {
      final items = List.generate(10000, (index) => index);
      var built = 0;
      Future<void> show(int selected) async {
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: MediaQuery(
                data: MediaQueryData(textScaler: TextScaler.linear(1.8)),
                child: SizedBox(
                  width: 360,
                  height: 260,
                  child: SelectableListCard<int>(
                    items: items,
                    padding: const EdgeInsets.symmetric(vertical: 12),
                    selectedIndex: selected,
                    titleBuilder: (item) {
                      built++;
                      return 'Photo $item';
                    },
                    subtitleBuilder: (_) => '物种',
                    onSelected: (_, _) {},
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
      }

      for (final index in [9000, 9999, 160, 0]) {
        built = 0;
        await show(index);
        final viewport = tester.getRect(find.byType(ListView));
        final tile = tester.getRect(
          find.widgetWithText(ListTile, 'Photo $index'),
        );
        expect(tile.top, greaterThanOrEqualTo(viewport.top - 0.01));
        expect(tile.bottom, lessThanOrEqualTo(viewport.bottom + 0.01));
        expect(built, lessThan(80));
      }
    },
  );
}
