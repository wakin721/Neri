import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/widgets/review_zoom_viewport.dart';

const _viewportKey = ValueKey('review-zoom-viewport');
const _contentKey = ValueKey('review-test-content');
const _boxesKey = ValueKey('review-test-boxes');
const _toggleKey = ValueKey('review-toggle-boxes');
const _fitKey = ValueKey('review-fit');
const _zoomInKey = ValueKey('review-zoom-in');
const _zoomOutKey = ValueKey('review-zoom-out');
const _percentageKey = ValueKey('review-zoom-percentage');

Widget _buildViewport({
  required List<double> scales,
  required List<bool> boxes,
  Size size = const Size(600, 400),
  bool initialShowBoxes = true,
  bool canToggleBoxes = true,
  bool showToolbar = true,
}) {
  return MaterialApp(
    home: Scaffold(
      body: Align(
        alignment: Alignment.topLeft,
        child: SizedBox(
          width: size.width,
          height: size.height,
          child: ReviewZoomViewport(
            initialShowBoxes: initialShowBoxes,
            canToggleBoxes: canToggleBoxes,
            showToolbar: showToolbar,
            builder: (context, showBoxes, scale) {
              scales.add(scale);
              boxes.add(showBoxes);
              return FittedBox(
                key: _contentKey,
                fit: BoxFit.contain,
                child: SizedBox(
                  width: 320,
                  height: 180,
                  child: ColoredBox(
                    color: showBoxes ? Colors.teal : Colors.orange,
                    child: Stack(
                      fit: StackFit.expand,
                      children: [
                        const Center(child: Text('content')),
                        if (showBoxes)
                          const Center(child: Text('boxes', key: _boxesKey)),
                      ],
                    ),
                  ),
                ),
              );
            },
          ),
        ),
      ),
    ),
  );
}

void main() {
  testWidgets(
    'initial target focus accounts for letterboxing, edge clamping and manual fit',
    (tester) async {
      for (final size in [const Size(4000, 3000), const Size(1080, 1920)]) {
        for (final target in [
          const Rect.fromLTRB(.975, .02, 1, .07),
          const Rect.fromLTRB(.0, .85, .04, .9),
          const Rect.fromLTRB(.05, .06, .95, .96),
        ]) {
          await tester.pumpWidget(
            MaterialApp(
              home: Scaffold(
                body: ReviewZoomViewport(
                  key: ValueKey((size, target)),
                  imageSize: size,
                  initialFocus: target,
                  builder: (_, _, _) => Center(
                    child: AspectRatio(
                      aspectRatio: size.aspectRatio,
                      child: const ColoredBox(
                        key: _contentKey,
                        color: Colors.black,
                      ),
                    ),
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();
          final bounds = tester.getRect(find.byKey(_viewportKey));
          final image = tester.getRect(find.byKey(_contentKey));
          for (final point in [target.topLeft, target.bottomRight]) {
            expect(
              bounds
                  .inflate(.1)
                  .contains(
                    image.topLeft +
                        Offset(point.dx * image.width, point.dy * image.height),
                  ),
              isTrue,
            );
          }
          if (target.width < .1) {
            expect(find.text('100%'), findsNothing);
            await tester.tap(find.byKey(_fitKey));
            await tester.pumpAndSettle();
            expect(find.text('100%'), findsOneWidget);
            expect(
              (tester.getRect(find.byKey(_contentKey)).center - bounds.center)
                  .distance,
              lessThan(.01),
            );
          }
        }
      }
    },
  );

  testWidgets('no overlay can be toggled when a frame has no annotations', (
    tester,
  ) async {
    final boxes = <bool>[];
    await tester.pumpWidget(
      _buildViewport(
        scales: <double>[],
        boxes: boxes,
        initialShowBoxes: false,
        canToggleBoxes: false,
      ),
    );
    expect(boxes.last, isFalse);
    expect(
      tester.widget<FilterChip>(find.byKey(_toggleKey)).onSelected,
      isNull,
    );
  });

  testWidgets('图像视口与底部工具栏分区显示缩放比例和识别框开关', (tester) async {
    final scales = <double>[];
    final boxes = <bool>[];
    await tester.pumpWidget(_buildViewport(scales: scales, boxes: boxes));
    await tester.pump();

    final viewportRect = tester.getRect(find.byKey(_viewportKey));
    final toggleRect = tester.getRect(find.byKey(_toggleKey));
    expect(viewportRect.top, 0);
    expect(viewportRect.height, lessThan(400));
    expect(toggleRect.top, greaterThanOrEqualTo(viewportRect.bottom));
    expect(scales.last, 1.0);
    expect(boxes.last, isTrue);
    expect(find.text('识别框'), findsOneWidget);
    expect(find.text('100%'), findsOneWidget);
    expect(find.byKey(_percentageKey), findsOneWidget);
    expect(find.textContaining('Ctrl+滚轮'), findsOneWidget);
    expect(find.textContaining('拖动'), findsOneWidget);
    for (final key in [
      _viewportKey,
      _toggleKey,
      _zoomOutKey,
      _zoomInKey,
      _fitKey,
    ]) {
      expect(find.byKey(key), findsOneWidget);
    }
  });

  testWidgets('普通滚轮不缩放，Ctrl 滚轮按光标位置缩放并限制在 1 到 12 倍', (tester) async {
    final scales = <double>[];
    final boxes = <bool>[];
    await tester.pumpWidget(_buildViewport(scales: scales, boxes: boxes));
    await tester.pump();

    final viewportFinder = find.byKey(_viewportKey);
    final viewportRect = tester.getRect(viewportFinder);
    final focalLocal = Offset(
      viewportRect.width * 0.25,
      viewportRect.height * 0.3,
    );
    final pointer = TestPointer(1, PointerDeviceKind.mouse);
    await tester.sendEventToBinding(
      pointer.hover(viewportRect.topLeft + focalLocal),
    );

    bool? ordinaryAllowsDefault;
    await tester.sendEventToBinding(
      pointer.scroll(
        const Offset(0, -120),
        onRespond: ({required bool allowPlatformDefault}) {
          ordinaryAllowsDefault = allowPlatformDefault;
        },
      ),
    );
    await tester.pump();
    expect(scales.last, 1.0);
    expect(ordinaryAllowsDefault, isTrue);

    final beforeCtrlCalls = scales.length;
    bool? ctrlAllowsDefault;
    await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
    try {
      await tester.sendEventToBinding(
        pointer.scroll(
          const Offset(0, -120),
          onRespond: ({required bool allowPlatformDefault}) {
            ctrlAllowsDefault = allowPlatformDefault;
          },
        ),
      );
      await tester.pump();
    } finally {
      await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
    }

    final zoomedScale = scales.last;
    expect(zoomedScale, greaterThan(1.0));
    expect(zoomedScale, lessThan(12.0));
    expect(ctrlAllowsDefault, isFalse);
    expect(scales.length, beforeCtrlCalls + 1);
    expect(find.text('${(zoomedScale * 100).round()}%'), findsOneWidget);

    final viewportTopLeft = viewportRect.topLeft;
    final center = viewportRect.size.center(Offset.zero);
    final contentTopLeftLocal =
        tester.getTopLeft(find.byKey(_contentKey)) - viewportTopLeft;
    final currentOffset = contentTopLeftLocal - center * (1.0 - zoomedScale);
    final mappedFocal =
        center + currentOffset + (focalLocal - center) * zoomedScale;
    expect(mappedFocal.dx, closeTo(focalLocal.dx, 0.01));
    expect(mappedFocal.dy, closeTo(focalLocal.dy, 0.01));

    bool? afterReleaseAllowsDefault;
    await tester.sendEventToBinding(
      pointer.scroll(
        const Offset(0, -120),
        onRespond: ({required bool allowPlatformDefault}) {
          afterReleaseAllowsDefault = allowPlatformDefault;
        },
      ),
    );
    await tester.pump();
    expect(scales.last, zoomedScale);
    expect(afterReleaseAllowsDefault, isTrue);

    await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
    try {
      await tester.sendEventToBinding(pointer.scroll(const Offset(0, -5000)));
      await tester.pump();
      expect(scales.last, closeTo(12.0, 0.000001));
      expect(find.text('1200%'), findsOneWidget);
      expect(
        tester.widget<IconButton>(find.byKey(_zoomInKey)).onPressed,
        isNull,
      );

      await tester.sendEventToBinding(pointer.scroll(const Offset(0, 10000)));
      await tester.pump();
      expect(scales.last, closeTo(1.0, 0.000001));
      expect(find.text('100%'), findsOneWidget);
      expect(
        tester.widget<IconButton>(find.byKey(_zoomOutKey)).onPressed,
        isNull,
      );
      expect(tester.widget<IconButton>(find.byKey(_fitKey)).onPressed, isNull);
    } finally {
      await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
    }
  });

  testWidgets('缩放后按住鼠标左键拖动平移且不会拖出可视范围', (tester) async {
    final scales = <double>[];
    final boxes = <bool>[];
    await tester.pumpWidget(_buildViewport(scales: scales, boxes: boxes));
    await tester.pump();
    await tester.tap(find.byKey(_zoomInKey), kind: PointerDeviceKind.mouse);
    await tester.pump();

    final zoomedScale = scales.last;
    expect(zoomedScale, closeTo(1.25, 0.000001));
    final viewportRect = tester.getRect(find.byKey(_viewportKey));
    final center = viewportRect.center;
    final maxX = viewportRect.width * (zoomedScale - 1.0) / 2;
    final maxY = viewportRect.height * (zoomedScale - 1.0) / 2;

    final gesture = await tester.startGesture(
      center,
      kind: PointerDeviceKind.mouse,
      buttons: kPrimaryButton,
    );
    await gesture.moveBy(const Offset(-1000, -1000));
    await tester.pump();
    await gesture.up();
    await tester.pump();

    final pannedCenter =
        tester.getCenter(find.byKey(_contentKey)) - viewportRect.topLeft;
    expect(pannedCenter.dx, closeTo(viewportRect.width / 2 - maxX, 0.01));
    expect(pannedCenter.dy, closeTo(viewportRect.height / 2 - maxY, 0.01));

    final contentBox = tester.renderObject<RenderBox>(find.byKey(_contentKey));
    final topLeft =
        contentBox.localToGlobal(Offset.zero) - viewportRect.topLeft;
    final bottomRight =
        contentBox.localToGlobal(contentBox.size.bottomRight(Offset.zero)) -
        viewportRect.topLeft;
    expect(topLeft.dx, lessThanOrEqualTo(0.01));
    expect(topLeft.dy, lessThanOrEqualTo(0.01));
    expect(bottomRight.dx, greaterThanOrEqualTo(viewportRect.width - 0.01));
    expect(bottomRight.dy, greaterThanOrEqualTo(viewportRect.height - 0.01));

    final back = await tester.startGesture(
      center,
      kind: PointerDeviceKind.mouse,
      buttons: kPrimaryButton,
    );
    await back.moveBy(const Offset(1000, 1000));
    await tester.pump();
    await back.up();
    await tester.pump();

    final backTopLeft =
        tester.getTopLeft(find.byKey(_contentKey)) - viewportRect.topLeft;
    expect(backTopLeft.dx, closeTo(0, 0.01));
    expect(backTopLeft.dy, closeTo(0, 0.01));
    final backBottomRight =
        contentBox.localToGlobal(contentBox.size.bottomRight(Offset.zero)) -
        viewportRect.topLeft;
    expect(backBottomRight.dx, greaterThanOrEqualTo(viewportRect.width - 0.01));
    expect(
      backBottomRight.dy,
      greaterThanOrEqualTo(viewportRect.height - 0.01),
    );
  });

  testWidgets('切换识别框保留缩放平移，适应窗口恢复初始视图', (tester) async {
    final scales = <double>[];
    final boxes = <bool>[];
    await tester.pumpWidget(_buildViewport(scales: scales, boxes: boxes));
    await tester.pump();

    for (var i = 0; i < 2; i++) {
      await tester.tap(find.byKey(_zoomInKey), kind: PointerDeviceKind.mouse);
      await tester.pump();
    }
    final zoomedScale = scales.last;
    expect(zoomedScale, closeTo(1.5625, 0.000001));
    final viewportRect = tester.getRect(find.byKey(_viewportKey));

    final pan = await tester.startGesture(
      viewportRect.center,
      kind: PointerDeviceKind.mouse,
      buttons: kPrimaryButton,
    );
    await pan.moveBy(const Offset(-60, -30));
    await tester.pump();
    await pan.up();
    await tester.pump();

    final beforeToggleCenter = tester.getCenter(find.byKey(_contentKey));
    final beforeToggleTopLeft = tester.getTopLeft(find.byKey(_contentKey));
    expect((beforeToggleCenter - viewportRect.center).distance, greaterThan(1));

    await tester.tap(find.byKey(_toggleKey), kind: PointerDeviceKind.mouse);
    await tester.pump();
    expect(boxes.last, isFalse);
    expect(scales.last, closeTo(zoomedScale, 0.000001));
    expect(find.byKey(_boxesKey), findsNothing);
    expect(
      (tester.getCenter(find.byKey(_contentKey)) - beforeToggleCenter).distance,
      lessThan(0.01),
    );
    expect(
      (tester.getTopLeft(find.byKey(_contentKey)) - beforeToggleTopLeft)
          .distance,
      lessThan(0.01),
    );

    await tester.tap(find.byKey(_toggleKey), kind: PointerDeviceKind.mouse);
    await tester.pump();
    expect(boxes.last, isTrue);
    expect(find.byKey(_boxesKey), findsOneWidget);
    expect(
      (tester.getCenter(find.byKey(_contentKey)) - beforeToggleCenter).distance,
      lessThan(0.01),
    );

    await tester.tap(find.byKey(_toggleKey), kind: PointerDeviceKind.mouse);
    await tester.pump();
    expect(boxes.last, isFalse);

    await tester.tap(find.byKey(_fitKey), kind: PointerDeviceKind.mouse);
    await tester.pump();
    expect(scales.last, closeTo(1.0, 0.000001));
    expect(boxes.last, isFalse);
    expect(find.text('100%'), findsOneWidget);
    expect(
      (tester.getTopLeft(find.byKey(_contentKey)) - viewportRect.topLeft)
          .distance,
      lessThan(0.01),
    );
    expect(
      (tester.getCenter(find.byKey(_contentKey)) - viewportRect.center)
          .distance,
      lessThan(0.01),
    );
  });

  testWidgets('保持触摸双指缩放', (tester) async {
    final scales = <double>[];
    final boxes = <bool>[];
    await tester.pumpWidget(_buildViewport(scales: scales, boxes: boxes));
    await tester.pump();

    final viewportRect = tester.getRect(find.byKey(_viewportKey));
    final center = viewportRect.center;
    final first = await tester.startGesture(
      center + const Offset(-20, 0),
      pointer: 1,
      kind: PointerDeviceKind.touch,
    );
    final second = await tester.startGesture(
      center + const Offset(20, 0),
      pointer: 2,
      kind: PointerDeviceKind.touch,
    );
    try {
      await tester.pump();
      await first.moveTo(center + const Offset(-70, 0));
      await second.moveTo(center + const Offset(70, 0));
      await tester.pump();
      expect(scales.last, greaterThan(2.5));
      expect(scales.last, lessThanOrEqualTo(12.0));
    } finally {
      await first.up();
      await second.up();
      await tester.pump();
    }
  });

  testWidgets('可隐藏工具栏以避免右侧预览重复缩放控件', (tester) async {
    final scales = <double>[];
    final boxes = <bool>[];
    await tester.pumpWidget(
      _buildViewport(scales: scales, boxes: boxes, showToolbar: false),
    );
    await tester.pump();

    expect(find.byKey(_viewportKey), findsOneWidget);
    expect(find.byKey(_fitKey), findsNothing);
    expect(find.byKey(_zoomInKey), findsNothing);
    expect(find.byKey(_toggleKey), findsNothing);
  });

  testWidgets('小窗口工具栏不溢出并在空间不足时隐藏操作提示', (tester) async {
    final scales = <double>[];
    final boxes = <bool>[];
    await tester.pumpWidget(
      _buildViewport(scales: scales, boxes: boxes, size: const Size(240, 150)),
    );
    await tester.pump();

    expect(tester.takeException(), isNull);
    final viewportRect = tester.getRect(find.byKey(_viewportKey));
    final toggleRect = tester.getRect(find.byKey(_toggleKey));
    expect(viewportRect.height, greaterThan(0));
    expect(toggleRect.top, greaterThanOrEqualTo(viewportRect.bottom));
    expect(find.text('识别框'), findsOneWidget);
    expect(find.text('100%'), findsOneWidget);
    expect(find.textContaining('Ctrl+滚轮'), findsNothing);
    for (final key in [_zoomOutKey, _zoomInKey, _fitKey]) {
      expect(find.byKey(key), findsOneWidget);
    }
  });
}
