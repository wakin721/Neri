import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/widgets/cluster_batch_review_dialog.dart';
import 'package:neri_flutter/src/widgets/detection_media_viewer.dart';
import 'package:neri_flutter/src/widgets/onboarding_cluster.dart';

void main() {
  Future<void> showGuide(
    WidgetTester tester, {
    VoidCallback? onBack,
    VoidCallback? onSkip,
    VoidCallback? onFinish,
    Size size = const Size(1200, 900),
  }) async {
    tester.view.physicalSize = size;
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: Center(
            child: OnboardingCluster(
              onBack: onBack ?? () {},
              onSkip: onSkip ?? () {},
              onFinish: onFinish ?? () {},
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
  }

  Finder key(String name) => find.byKey(ValueKey(name));
  Finder getPhoto() => find.byType(DetectionImageViewport);
  FilledButton finish(WidgetTester tester) =>
      tester.widget<FilledButton>(find.widgetWithText(FilledButton, '完成'));

  Future<void> openMenu(
    WidgetTester tester, {
    bool tree = false,
    bool touch = false,
  }) async {
    final rect = tester.getRect(getPhoto());
    final point = tree
        ? Offset(rect.left + rect.width * .86, rect.center.dy)
        : rect.center;
    if (touch) {
      await tester.longPressAt(point);
    } else {
      await tester.tapAt(
        point,
        kind: PointerDeviceKind.mouse,
        buttons: kSecondaryMouseButton,
      );
    }
    await tester.pumpAndSettle();
    expect(find.text('联动标空'), findsOneWidget);
    expect(find.textContaining(tree ? '打开「联动标空」' : '点菜单中高亮的'), findsOneWidget);
    final submenu = tester.widget<SubmenuButton>(key('linked-empty-box-menu'));
    expect(submenu.style?.side, tree ? isNotNull : isNull);
    if (!tree) {
      expect(
        tester
            .widget<MenuItemButton>(key('cluster-batch-review-box-menu'))
            .style
            ?.side,
        isNotNull,
      );
    }
    expect(
      key('cluster-batch-review-box-menu'),
      tree ? findsNothing : findsOneWidget,
    );
  }

  testWidgets(
    'step 8 uses real box hit testing and keeps navigation accessible',
    (tester) async {
      var back = 0;
      var skip = 0;
      await showGuide(
        tester,
        size: const Size(380, 670),
        onBack: () => back++,
        onSkip: () => skip++,
      );
      expect(find.text('8 / 8'), findsOneWidget);
      expect(finish(tester).onPressed, isNull);
      expect(
        tester.widget<DetectionImageViewport>(getPhoto()).visibleBoxes,
        hasLength(2),
      );
      await tester.tapAt(
        tester.getTopLeft(getPhoto()) + const Offset(30, 30),
        kind: PointerDeviceKind.mouse,
        buttons: kSecondaryMouseButton,
      );
      await tester.pumpAndSettle();
      expect(find.text('联动标空'), findsNothing);
      await tester.tap(find.text('跳过'));
      await tester.ensureVisible(find.text('返回'));
      await tester.tap(find.text('返回'));
      expect(back, 1);
      expect(skip, 1);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'right click opens real cluster review, cancel is inert and confirmation labels only the sample',
    (tester) async {
      var completed = 0;
      await showGuide(tester, onFinish: () => completed++);
      Future<void> openCluster() async {
        await openMenu(tester);
        await tester.tap(key('cluster-batch-review-box-menu'));
        await tester.pump();
        // Native image decoding and PNG encoding run outside the test clock.
        for (var i = 0; i < 60; i++) {
          await tester.runAsync(
            () => Future<void>.delayed(const Duration(milliseconds: 15)),
          );
          await tester.pump(const Duration(milliseconds: 30));
          if (key('cr-context-deer-1').evaluate().isNotEmpty &&
              find.byType(CircularProgressIndicator).evaluate().isEmpty) {
            break;
          }
        }
        expect(key('cr-context-deer-1'), findsOneWidget);
        expect(find.byType(CircularProgressIndicator), findsNothing);
        expect(find.byTooltip('重新加载图片'), findsNothing);
        await tester.pumpAndSettle();
        expect(find.byType(ClusterBatchReviewDialog), findsOneWidget);
        expect(find.text('已选 5 框'), findsOneWidget);
      }

      await openCluster();
      expect(key('guide-cr-exclude-fox'), findsOneWidget);
      await tester.tap(key('cr-cancel'));
      await tester.pumpAndSettle();
      expect(finish(tester).onPressed, isNull);
      await openCluster();
      await tester.tap(find.text('按连拍'));
      await tester.pumpAndSettle();
      expect(key('guide-cr-mode-all'), findsOneWidget);
      await tester.tap(find.text('全部目标'));
      await tester.pumpAndSettle();
      expect(key('guide-cr-exclude-fox'), findsOneWidget);
      await tester.tap(key('cr-exclude-fox'));
      await tester.pumpAndSettle();
      expect(key('guide-cr-species-input'), findsOneWidget);
      await tester.enterText(key('cr-species-input'), '梅花鹿');
      await tester.pumpAndSettle();
      expect(key('guide-cr-assign-species-button'), findsOneWidget);
      await tester.tap(key('cr-species-clear'));
      await tester.pumpAndSettle();
      expect(key('guide-cr-species-input'), findsOneWidget);
      await tester.enterText(key('cr-species-input'), '梅花鹿');
      await tester.pumpAndSettle();
      expect(find.text('已选 4 框'), findsOneWidget);
      await tester.tap(key('cr-assign-species-button'));
      await tester.pumpAndSettle();
      expect(key('cr-confirm-dialog'), findsOneWidget);
      expect(key('guide-cr-confirm-submit'), findsOneWidget);
      await tester.tap(key('cr-confirm-submit'));
      await tester.pumpAndSettle();
      expect(find.textContaining('4 个示例框赋标'), findsOneWidget);
      expect(
        tester
            .widget<DetectionImageViewport>(getPhoto())
            .visibleBoxes
            .first
            .hasHumanLabel,
        isTrue,
      );
      expect(completed, 0);
      expect(key('guide-practice-empty'), findsOneWidget);
      expect(finish(tester).onPressed, isNull);
      await openMenu(tester, tree: true);
      await tester.tap(key('linked-empty-box-menu'));
      await tester.pumpAndSettle();
      expect(
        tester.widget<MenuItemButton>(key('linked-empty-burst')).style?.side,
        isNotNull,
      );
      await tester.tap(key('linked-empty-burst'));
      await tester.pumpAndSettle();
      expect(key('guide-fp-select-all'), findsOneWidget);
      tester.widget<Slider>(key('fp-threshold-slider')).onChanged!(1);
      await tester.pumpAndSettle();
      expect(key('guide-fp-threshold-slider'), findsOneWidget);
      tester.widget<Slider>(key('fp-threshold-slider')).onChanged!(0);
      await tester.pumpAndSettle();
      expect(key('guide-fp-select-all'), findsOneWidget);
      await tester.tap(key('fp-select-all'));
      await tester.pumpAndSettle();
      expect(key('guide-fp-select-all-preserve'), findsOneWidget);
      await tester.tap(key('fp-select-all-cancel'));
      await tester.pumpAndSettle();
      expect(key('guide-fp-select-all'), findsOneWidget);
      await tester.tap(key('fp-select-all'));
      await tester.pumpAndSettle();
      await tester.tap(key('fp-select-all-include'));
      await tester.pumpAndSettle();
      expect(key('guide-fp-batch-submit'), findsOneWidget);
      await tester.tap(key('fp-batch-submit'));
      await tester.pumpAndSettle();
      expect(key('fp-confirm-unique-box-warning'), findsOneWidget);
      expect(key('guide-fp-confirm-batch'), findsOneWidget);
      await tester.tap(key('fp-confirm-batch'));
      await tester.pumpAndSettle();
      expect(key('guide-practice-finish'), findsOneWidget);
      await tester.tap(find.text('完成'));
      expect(completed, 1);
    },
  );

  testWidgets(
    'long press opens camera review and retains the cross-group safeguard',
    (tester) async {
      await showGuide(tester);
      await openMenu(tester, tree: true, touch: true);
      await tester.tap(find.text('联动标空'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('同机位相似框'));
      await tester.pumpAndSettle();
      expect(key('fp-review-dialog'), findsOneWidget);
      expect(find.text('原图缺失'), findsNothing);
      await tester.tap(key('fp-select-all'));
      await tester.pumpAndSettle();
      await tester.tap(key('fp-select-all-preserve'));
      await tester.pumpAndSettle();
      // The seed frame stays visible if it wasn't included in the batch.
      await tester.tap(key('fp-candidate-checkbox-0'));
      await tester.pumpAndSettle();
      await tester.tap(key('fp-batch-submit'));
      await tester.pumpAndSettle();
      final confirm = key('fp-confirm-batch');
      expect(key('guide-fp-confirm-cross-group'), findsOneWidget);
      expect(key('fp-confirm-unique-box-warning'), findsNothing);
      expect(tester.widget<FilledButton>(confirm).onPressed, isNull);
      await tester.tap(key('fp-confirm-cross-group'));
      await tester.pumpAndSettle();
      expect(key('guide-fp-confirm-batch'), findsOneWidget);
      await tester.tap(confirm);
      await tester.pumpAndSettle();
      expect(find.textContaining('3 个示例误检框标空'), findsOneWidget);
      expect(
        tester.widget<DetectionImageViewport>(getPhoto()).visibleBoxes,
        hasLength(2),
      );
      expect(key('guide-practice-cluster'), findsOneWidget);
      expect(finish(tester).onPressed, isNull);
      await tester.tap(find.text('再练一次'));
      await tester.pumpAndSettle();
      expect(finish(tester).onPressed, isNull);
      expect(
        tester.widget<DetectionImageViewport>(getPhoto()).visibleBoxes,
        hasLength(2),
      );
    },
  );
}
