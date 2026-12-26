import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/widgets/review_thumbnail_strip.dart';

const _itemCount = 12;
const _stripWidth = 400.0;

Widget _buildStrip({ValueChanged<int>? onTap, ScrollBehavior? scrollBehavior}) {
  return MaterialApp(
    scrollBehavior: scrollBehavior,
    home: Scaffold(
      body: Align(
        alignment: Alignment.topLeft,
        child: SizedBox(
          width: _stripWidth,
          child: ReviewThumbnailStrip(
            itemCount: _itemCount,
            itemBuilder: (context, index) => Material(
              key: ValueKey('thumbnail-$index'),
              color: Theme.of(context).colorScheme.primaryContainer,
              child: InkWell(
                onTap: onTap == null ? null : () => onTap(index),
                child: Center(child: Text('thumbnail-$index')),
              ),
            ),
          ),
        ),
      ),
    ),
  );
}

ScrollPosition _stripPosition(WidgetTester tester) {
  final scrollable = find.descendant(
    of: find.byType(ReviewThumbnailStrip),
    matching: find.byType(Scrollable),
  );
  return tester.state<ScrollableState>(scrollable).position;
}

Finder _thumbnail(int index) => find.byKey(ValueKey('thumbnail-$index'));

Future<TestPointer> _wheelPointerAt(
  WidgetTester tester,
  Offset position,
) async {
  final pointer = TestPointer(1, PointerDeviceKind.mouse);
  await tester.sendEventToBinding(pointer.hover(position));
  return pointer;
}

void main() {
  testWidgets('鼠标拖动可浏览尾项且不会误触点击', (tester) async {
    final taps = <int>[];
    await tester.pumpWidget(_buildStrip(onTap: taps.add));
    await tester.pumpAndSettle();

    final stripFinder = find.byType(ReviewThumbnailStrip);
    expect(tester.getSize(stripFinder).height, 132);
    expect(_thumbnail(11).hitTestable(), findsNothing);

    await tester.tap(_thumbnail(0), kind: PointerDeviceKind.mouse);
    await tester.pump();
    expect(taps, <int>[0]);

    final topLeft = tester.getTopLeft(stripFinder);
    for (var drag = 0; drag < 5; drag++) {
      final gesture = await tester.startGesture(
        topLeft + const Offset(380, 60),
        kind: PointerDeviceKind.mouse,
      );
      await gesture.moveBy(const Offset(-280, 0));
      await tester.pump();
      await gesture.up();
      await tester.pumpAndSettle();
    }

    expect(_stripPosition(tester).pixels, greaterThan(0));
    expect(taps, <int>[0]);
    expect(_thumbnail(11).hitTestable(), findsOneWidget);

    await tester.tap(_thumbnail(11), kind: PointerDeviceKind.mouse);
    await tester.pump();
    expect(taps, <int>[0, 11]);
  });

  testWidgets('垂直滚轮横向滚动且不会双倍滚动', (tester) async {
    final taps = <int>[];
    await tester.pumpWidget(_buildStrip(onTap: taps.add));
    await tester.pumpAndSettle();

    final center = tester.getCenter(find.byType(ReviewThumbnailStrip));
    final pointer = await _wheelPointerAt(tester, center);

    var didAllowPlatformDefault = true;
    await tester.sendEventToBinding(
      pointer.scroll(
        const Offset(0, 120),
        onRespond: ({required bool allowPlatformDefault}) {
          didAllowPlatformDefault = allowPlatformDefault;
        },
      ),
    );
    await tester.pump();

    expect(_stripPosition(tester).pixels, closeTo(120, 0.001));
    expect(didAllowPlatformDefault, isFalse);
    expect(taps, isEmpty);
    expect(_thumbnail(11).hitTestable(), findsNothing);

    await tester.sendEventToBinding(pointer.scroll(const Offset(0, 2000)));
    await tester.pumpAndSettle();

    final position = _stripPosition(tester);
    expect(position.pixels, closeTo(position.maxScrollExtent, 0.001));
    expect(_thumbnail(0).hitTestable(), findsNothing);
    expect(_thumbnail(11).hitTestable(), findsOneWidget);
    expect(taps, isEmpty);
  });

  testWidgets('Shift 滚轮只横向滚动一次', (tester) async {
    await tester.pumpWidget(_buildStrip());
    await tester.pumpAndSettle();

    final center = tester.getCenter(find.byType(ReviewThumbnailStrip));
    final pointer = await _wheelPointerAt(tester, center);

    await tester.sendKeyDownEvent(LogicalKeyboardKey.shiftLeft);
    try {
      await tester.sendEventToBinding(pointer.scroll(const Offset(0, 120)));
      await tester.pump();
    } finally {
      await tester.sendKeyUpEvent(LogicalKeyboardKey.shiftLeft);
    }

    expect(_stripPosition(tester).pixels, closeTo(120, 0.001));
  });

  testWidgets('缩略图到达末端后让外层纵向滚动接管', (tester) async {
    final outerController = ScrollController();
    try {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ListView(
              controller: outerController,
              children: [
                const SizedBox(height: 40),
                Align(
                  alignment: Alignment.topLeft,
                  child: SizedBox(
                    width: _stripWidth,
                    child: ReviewThumbnailStrip(
                      itemCount: _itemCount,
                      itemBuilder: (context, index) => ColoredBox(
                        key: ValueKey('parent-thumbnail-$index'),
                        color: Colors.blueGrey,
                        child: Center(child: Text('parent-$index')),
                      ),
                    ),
                  ),
                ),
                const SizedBox(height: 1200),
              ],
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final stripFinder = find.byType(ReviewThumbnailStrip);
      final center = tester.getCenter(stripFinder);
      final pointer = await _wheelPointerAt(tester, center);

      await tester.sendEventToBinding(pointer.scroll(const Offset(0, 2000)));
      await tester.pumpAndSettle();

      final innerPosition = _stripPosition(tester);
      expect(
        innerPosition.pixels,
        closeTo(innerPosition.maxScrollExtent, 0.001),
      );
      expect(outerController.offset, 0);

      await tester.sendEventToBinding(pointer.scroll(const Offset(0, 120)));
      await tester.pumpAndSettle();

      expect(outerController.offset, closeTo(120, 0.001));
      expect(
        innerPosition.pixels,
        closeTo(innerPosition.maxScrollExtent, 0.001),
      );
    } finally {
      await tester.pumpWidget(const SizedBox.shrink());
      outerController.dispose();
    }
  });

  testWidgets('保留外层 ScrollBehavior 且可安全卸载', (tester) async {
    final behavior = const MaterialScrollBehavior().copyWith(
      physics: const BouncingScrollPhysics(),
      scrollbars: true,
    );

    await tester.pumpWidget(_buildStrip(scrollBehavior: behavior));
    await tester.pumpAndSettle();

    expect(_stripPosition(tester).physics, isA<BouncingScrollPhysics>());
    expect(find.byType(Scrollbar), findsOneWidget);

    await tester.pumpWidget(const SizedBox.shrink());
    await tester.pump();
  });
}
