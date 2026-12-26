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
    bool camera = false,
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
              cameraPractice: camera,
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

  Future<void> openPracticeReview(WidgetTester tester, String id) async {
    await tester.tap(key('bucket-review-menu'));
    await tester.pump();
    for (var i = 0; i < 60; i++) {
      await tester.runAsync(
        () => Future<void>.delayed(const Duration(milliseconds: 15)),
      );
      await tester.pump(const Duration(milliseconds: 30));
      if (key('cr-checkbox-$id').evaluate().isNotEmpty &&
          find.byType(CircularProgressIndicator).evaluate().isEmpty) {
        break;
      }
    }
    await tester.pumpAndSettle();
  }

  testWidgets(
    'validation demo highlights the real row button and supports retry on narrow screens',
    (tester) async {
      tester.view.physicalSize = const Size(420, 700);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      var done = false;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Center(
              child: StatefulBuilder(
                builder: (_, update) => OnboardingValidationPractice(
                  completed: done,
                  onCompleted: (value) => update(() => done = value),
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      Future<void> tap(Finder target) async {
        await tester.tap(target);
        await tester.pumpAndSettle();
      }

      expect(key('bucket-review-menu'), findsNothing);
      await tap(find.text('梅花鹿（需人工校验）'));
      final button = key('bucket-review-menu');
      expect(
        tester
            .getRect(key('guide-validation-review'))
            .contains(tester.getCenter(button)),
        isTrue,
      );
      expect(find.byTooltip('异常审核与按簇标注'), findsOneWidget);
      await openPracticeReview(tester, 'deer-1');
      await tap(key('cr-cancel'));
      expect(done, isFalse);
      expect(key('guide-validation-review'), findsOneWidget);
      await openPracticeReview(tester, 'deer-1');
      await tap(key('anomaly-filter-轨迹冲突'));
      expect(key('guide-anomaly-filter-all'), findsOneWidget);
      await tap(key('anomaly-filter-全部异常'));
      await tap(key('cr-exclude-deer-1'));
      expect(key('guide-cr-exclude-deer-1'), findsOneWidget);
      await tap(key('cr-exclude-deer-1'));
      if (key('guide-cr-checkbox-deer-1').evaluate().isNotEmpty) {
        await tap(key('cr-checkbox-deer-1'));
      }
      expect(key('guide-cr-species-input'), findsOneWidget);
      await tester.enterText(key('cr-species-input'), '赤狐');
      await tester.pumpAndSettle();
      expect(
        tester.widget<FilledButton>(key('cr-assign-species-button')).onPressed,
        isNull,
      );
      await tester.enterText(key('cr-species-input'), '梅花鹿');
      await tester.pumpAndSettle();
      await tap(key('cr-assign-species-button'));
      expect(key('guide-cr-confirm-submit'), findsOneWidget);
      await tap(key('cr-confirm-submit'));
      expect(done, isTrue);
      await tap(find.text('再练一次'));
      expect(done, isFalse);
      expect(key('guide-validation-row'), findsOneWidget);
      expect(button, findsNothing);
      expect(tester.takeException(), isNull);
    },
  );

  Finder getPhoto() => find.byType(DetectionImageViewport);
  FilledButton finish(WidgetTester tester) =>
      tester.widget<FilledButton>(key('practice-continue'));

  Future<void> openMenu(WidgetTester tester, {bool touch = false}) async {
    final rect = tester.getRect(getPhoto());
    final point = Offset(rect.left + rect.width * .86, rect.center.dy);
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
    expect(find.textContaining('打开「联动标空」'), findsOneWidget);
    final submenu = tester.widget<SubmenuButton>(key('linked-empty-box-menu'));
    expect(submenu.style?.side, isNotNull);
    expect(key('cluster-batch-review-box-menu'), findsNothing);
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
      expect(find.text('8 / 9'), findsOneWidget);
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

  testWidgets('step 8 only reviews tree errors and keeps the confirmed deer', (
    tester,
  ) async {
    var completed = 0;
    await showGuide(tester, onFinish: () => completed++);
    expect(find.text('给同簇的鹿赋标'), findsNothing);
    expect(find.textContaining('按簇批量标注'), findsNothing);
    expect(key('guide-practice-cluster'), findsNothing);
    final deer = tester
        .widget<DetectionImageViewport>(getPhoto())
        .visibleBoxes
        .first;
    expect(deer.hasHumanLabel, isTrue);
    expect(deer.species, '梅花鹿');
    await tester.tapAt(
      tester.getCenter(getPhoto()),
      kind: PointerDeviceKind.mouse,
      buttons: kSecondaryMouseButton,
    );
    await tester.pumpAndSettle();
    expect(key('cluster-batch-review-box-menu'), findsNothing);
    expect(key('linked-empty-box-menu'), findsNothing);
    expect(key('guide-practice-empty'), findsOneWidget);
    expect(finish(tester).onPressed, isNull);
    await openMenu(tester);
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
    await tester.tap(find.text('下一步'));
    expect(completed, 1);
  });

  testWidgets(
    'camera practice reviews linked tracks and forgets only the sample hint',
    (tester) async {
      var completed = 0;
      await showGuide(tester, camera: true, onFinish: () => completed++);
      Future<void> tap(String target) async {
        await tester.tap(key(target));
        await tester.pumpAndSettle();
      }

      Future<void> openAudit() async {
        await openPracticeReview(tester, 'tree-1');
        expect(key('guide-practice-tree-menu'), findsOneWidget);
        expect(key('anomaly-link-empty'), findsNothing);
        expect(find.text('勾选簇3'), findsOneWidget);
      }

      Future<void> openLink({bool touch = false}) async {
        final tile = key('cr-target-tree-1');
        if (touch) {
          final rect = tester.getRect(tile);
          await tester.longPressAt(Offset(rect.center.dx, rect.top + 36));
        } else {
          await tester.tap(
            tile,
            kind: PointerDeviceKind.mouse,
            buttons: kSecondaryMouseButton,
          );
        }
        await tester.pumpAndSettle();
        await tap('anomaly-link-single');
      }

      expect(find.text('9 / 9'), findsOneWidget);
      expect(key('guide-practice-link'), findsOneWidget);
      expect(
        find.descendant(
          of: key('practice-species-list'),
          matching: find.byTooltip('异常审核与按簇标注'),
        ),
        findsOneWidget,
      );
      expect(
        tester
            .getRect(key('guide-practice-link'))
            .contains(tester.getCenter(key('bucket-review-menu'))),
        isTrue,
      );
      await openAudit();
      expect(find.byType(ClusterBatchReviewDialog), findsOneWidget);
      await tap('bucket-select-cluster-example:3');
      expect(tester.widget<Checkbox>(key('cr-checkbox-tree-1')).value, isTrue);
      await tester.tap(key('cr-cancel'));
      await tester.pumpAndSettle();
      expect(key('guide-practice-link'), findsOneWidget);
      expect(finish(tester).onPressed, isNull);
      await openAudit();
      await tap('anomaly-filter-物种不一致');
      expect(key('guide-anomaly-filter-all'), findsOneWidget);
      await tap('anomaly-filter-全部异常');
      await tap('cr-exclude-tree-1');
      expect(key('guide-cr-exclude-tree-1'), findsOneWidget);
      await tap('cr-exclude-tree-1');
      await openLink();
      expect(key('guide-cr-link-camera-confirm'), findsOneWidget);
      await tap('cr-link-camera-cancel');
      await openLink();
      await tap('cr-link-camera-confirm');
      expect(find.text('同机位联动标空复核'), findsOneWidget);
      expect(key('guide-fp-select-all'), findsOneWidget);
      await tap('fp-review-cancel');
      expect(key('guide-practice-link'), findsOneWidget);
      tester.view.physicalSize = const Size(380, 670);
      await tester.pumpAndSettle();
      await openAudit();
      await openLink(touch: true);
      await tap('cr-link-camera-confirm');
      tester.widget<Slider>(key('fp-threshold-slider')).onChanged!(1);
      await tester.pumpAndSettle();
      expect(key('guide-fp-threshold-slider'), findsOneWidget);
      tester.widget<Slider>(key('fp-threshold-slider')).onChanged!(0);
      await tester.pumpAndSettle();
      await tap('fp-select-all');
      expect(key('guide-fp-batch-submit'), findsOneWidget);
      expect(
        tester.widget<Text>(key('fp-selected-count')).data,
        contains('总影响 3 框 / 2 轨迹'),
      );
      await tap('fp-batch-submit');
      expect(key('guide-fp-confirm-cross-group'), findsOneWidget);
      expect(
        tester.widget<FilledButton>(key('fp-confirm-batch')).onPressed,
        isNull,
      );
      await tap('fp-confirm-cross-group');
      expect(key('guide-fp-confirm-batch'), findsOneWidget);
      await tap('fp-confirm-batch');
      expect(key('guide-practice-memory'), findsOneWidget);
      final tree = tester
          .widget<DetectionImageViewport>(getPhoto())
          .visibleBoxes
          .last;
      expect(tree.isSuspect, isTrue);
      expect(tree.autoExcluded, isFalse);
      expect(tree.reviewLabel, contains('待复核'));
      expect(finish(tester).onPressed, isNull);
      tester.view.physicalSize = const Size(1200, 900);
      await tester.pumpAndSettle();
      await tester.tap(find.text('历史误检记忆'));
      await tester.pumpAndSettle();
      expect(key('guide-fp-forget-rule-0'), findsOneWidget);
      await tap('fp-forget-rule-0');
      expect(key('guide-fp-settings-save'), findsOneWidget);
      await tap('fp-forget-rule-0');
      expect(key('guide-fp-forget-rule-0'), findsOneWidget);
      await tap('fp-settings-cancel');
      expect(key('guide-practice-memory'), findsOneWidget);
      tester.view.physicalSize = const Size(380, 670);
      await tester.pumpAndSettle();
      await tester.tap(find.text('历史误检记忆'));
      await tester.pumpAndSettle();
      await tap('fp-forget-rule-0');
      await tap('fp-settings-save');
      expect(key('guide-practice-finish'), findsOneWidget);
      expect(
        tester
            .widget<DetectionImageViewport>(getPhoto())
            .visibleBoxes
            .last
            .isSuspect,
        isFalse,
      );
      await tester.tap(find.text('完成'));
      expect(completed, 1);
      await tester.tap(find.text('再练一次'));
      await tester.pumpAndSettle();
      expect(key('guide-practice-link'), findsOneWidget);
      expect(finish(tester).onPressed, isNull);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'long press opens camera review and retains the cross-group safeguard',
    (tester) async {
      await showGuide(tester);
      await openMenu(tester, touch: true);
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
      expect(key('guide-practice-finish'), findsOneWidget);
      expect(finish(tester).onPressed, isNotNull);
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
