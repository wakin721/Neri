import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/widgets/selectable_list_card.dart';

const _speciesListKey = ValueKey('validation-species-list');

Widget _buildSpeciesList({
  int itemCount = 18,
  int selectedIndex = 0,
  void Function(int index, int value)? onSelected,
}) {
  return SelectableListCard<int>(
    key: _speciesListKey,
    wrapTitles: true,
    items: List<int>.generate(itemCount, (index) => index),
    selectedIndex: selectedIndex,
    padding: const EdgeInsets.symmetric(vertical: 6),
    leadingBuilder: (_) => const Icon(Icons.fact_check_outlined),
    titleBuilder: (index) => '拒识簇 #$index',
    subtitleBuilder: (index) => '${index + 1} 个文件',
    onSelected: onSelected ?? (_, _) {},
  );
}

Widget _buildHost({
  double height = 240,
  void Function(int index, int value)? onSelected,
}) {
  return MaterialApp(
    home: Scaffold(
      body: Align(
        alignment: Alignment.topLeft,
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: SizedBox(
            width: 320,
            height: height,
            child: _buildSpeciesList(onSelected: onSelected),
          ),
        ),
      ),
    ),
  );
}

ScrollPosition _speciesPosition(WidgetTester tester) {
  final scrollable = find.descendant(
    of: find.byKey(_speciesListKey),
    matching: find.byType(Scrollable),
  );
  return tester.state<ScrollableState>(scrollable).position;
}

Future<TestPointer> _wheelPointerAt(
  WidgetTester tester,
  Offset position,
) async {
  final pointer = TestPointer(1, PointerDeviceKind.mouse);
  await tester.sendEventToBinding(pointer.hover(position));
  return pointer;
}

void main() {
  testWidgets('鼠标滚轮滚动物种分桶列表且不会误触选择', (tester) async {
    final selections = <int>[];
    await tester.pumpWidget(
      _buildHost(onSelected: (index, _) => selections.add(index)),
    );
    await tester.pumpAndSettle();

    final position = _speciesPosition(tester);
    expect(position.maxScrollExtent, greaterThan(120));
    final pointer = await _wheelPointerAt(
      tester,
      tester.getCenter(find.byKey(_speciesListKey)),
    );
    var allowedPlatformDefault = true;
    await tester.sendEventToBinding(
      pointer.scroll(
        const Offset(0, 120),
        onRespond: ({required bool allowPlatformDefault}) {
          allowedPlatformDefault = allowPlatformDefault;
        },
      ),
    );
    await tester.pumpAndSettle();

    expect(position.pixels, closeTo(120, 0.001));
    expect(allowedPlatformDefault, isFalse);
    expect(selections, isEmpty);
  });

  testWidgets('指针位于圆角卡片内边距时仍可滚动物种列表', (tester) async {
    await tester.pumpWidget(_buildHost());
    await tester.pumpAndSettle();

    final cardRect = tester.getRect(find.byKey(_speciesListKey));
    final position = _speciesPosition(tester);
    final pointer = await _wheelPointerAt(
      tester,
      Offset(cardRect.left + 2, cardRect.center.dy),
    );
    var allowedPlatformDefault = true;
    await tester.sendEventToBinding(
      pointer.scroll(
        const Offset(0, 120),
        onRespond: ({required bool allowPlatformDefault}) {
          allowedPlatformDefault = allowPlatformDefault;
        },
      ),
    );
    await tester.pumpAndSettle();

    expect(position.pixels, closeTo(120, 0.001));
    expect(allowedPlatformDefault, isFalse);
  });

  testWidgets('物种栏缩矮后鼠标滚轮仍保持有效', (tester) async {
    final height = ValueNotifier<double>(260);
    addTearDown(height.dispose);
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: Align(
            alignment: Alignment.topLeft,
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: ValueListenableBuilder<double>(
                valueListenable: height,
                builder: (context, value, _) => SizedBox(
                  width: 320,
                  height: value,
                  child: _buildSpeciesList(),
                ),
              ),
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();

    final position = _speciesPosition(tester);
    height.value = 180;
    await tester.pumpAndSettle();
    expect(position.pixels, 0);
    expect(position.maxScrollExtent, greaterThan(120));
    final pointer = await _wheelPointerAt(
      tester,
      tester.getCenter(find.byKey(_speciesListKey)),
    );
    await tester.sendEventToBinding(pointer.scroll(const Offset(0, 120)));
    await tester.pump();
    height.value = 120;
    await tester.pumpAndSettle();
    await tester.pump();

    expect(position.pixels, closeTo(120, 0.001));
  });

  testWidgets('物种列表到末端后由外层纵向列表接管滚轮', (tester) async {
    final outerController = ScrollController();
    try {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ListView(
              controller: outerController,
              children: [
                const SizedBox(height: 40),
                SizedBox(height: 180, child: _buildSpeciesList()),
                const SizedBox(height: 1200),
              ],
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final position = _speciesPosition(tester);
      final pointer = await _wheelPointerAt(
        tester,
        tester.getCenter(find.byKey(_speciesListKey)),
      );
      await tester.sendEventToBinding(pointer.scroll(const Offset(0, 5000)));
      await tester.pumpAndSettle();

      expect(position.pixels, closeTo(position.maxScrollExtent, 0.001));
      expect(outerController.offset, 0);

      await tester.sendEventToBinding(pointer.scroll(const Offset(0, 120)));
      await tester.pumpAndSettle();

      expect(outerController.offset, closeTo(120, 0.001));
      expect(position.pixels, closeTo(position.maxScrollExtent, 0.001));
    } finally {
      await tester.pumpWidget(const SizedBox.shrink());
      outerController.dispose();
    }
  });
}
