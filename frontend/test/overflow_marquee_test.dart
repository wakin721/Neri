import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/widgets/overflow_marquee.dart';

const longDevice = 'CUDA: NVIDIA GeForce RTX 5070 Ti';

Widget example({
  double width = 120,
  String text = longDevice,
  bool reduced = false,
  bool active = true,
  double scale = 1,
}) {
  return MaterialApp(
    home: MediaQuery(
      data: MediaQueryData(
        disableAnimations: reduced,
        textScaler: TextScaler.linear(scale),
      ),
      child: TickerMode(
        enabled: active,
        child: Center(
          child: SizedBox(
            width: width,
            child: OverflowMarquee(text, style: const TextStyle(fontSize: 14)),
          ),
        ),
      ),
    ),
  );
}

ScrollPosition position(WidgetTester tester) =>
    tester.state<ScrollableState>(find.byType(Scrollable)).position;

Future<void> advance(WidgetTester tester) async {
  await tester.pump(const Duration(seconds: 2));
  await tester.pump(const Duration(milliseconds: 500));
}

void main() {
  testWidgets('covered values stop while a modal is open and resume on close', (
    tester,
  ) async {
    await tester.pumpWidget(example());
    await tester.pumpAndSettle();
    await advance(tester);
    final scroll = position(tester);
    expect(scroll.pixels, greaterThan(0));
    final context = tester.element(find.byType(OverflowMarquee));
    final dialog = showDialog<void>(
      context: context,
      builder: (_) => const AlertDialog(content: Text('Details')),
    );
    await tester.pumpAndSettle();
    await advance(tester);
    expect(scroll.pixels, 0);
    expect(scroll.isScrollingNotifier.value, isFalse);
    Navigator.of(context).pop();
    await tester.pumpAndSettle();
    await dialog;
    await advance(tester);
    expect(scroll.pixels, greaterThan(0));
    await tester.pumpWidget(const SizedBox());
  });

  testWidgets('only overlong values move, pause at the edges and reverse', (
    tester,
  ) async {
    await tester.pumpWidget(example());
    await tester.pumpAndSettle();
    final value = tester.widget<Text>(find.text(longDevice));
    expect(value.maxLines, 1);
    expect(value.softWrap, isFalse);
    expect(position(tester).maxScrollExtent, greaterThan(0));
    expect(position(tester).pixels, 0);
    await advance(tester);
    expect(position(tester).pixels, greaterThan(0));
    await tester.pumpAndSettle();
    final end = position(tester).maxScrollExtent;
    expect(position(tester).pixels, end);
    await tester.pump(const Duration(seconds: 1));
    expect(position(tester).pixels, end);
    await advance(tester);
    expect(position(tester).pixels, lessThan(end));
    await tester.pumpWidget(example(text: 'GPU'));
    await tester.pumpAndSettle();
    await advance(tester);
    expect(position(tester).maxScrollExtent, 0);
    expect(position(tester).pixels, 0);
    await tester.pumpWidget(const SizedBox());
  });

  testWidgets(
    'resizes and scaled text restart at the beginning, no hidden animation',
    (tester) async {
      await tester.pumpWidget(example(width: 780));
      await tester.pumpAndSettle();
      expect(position(tester).maxScrollExtent, 0);
      await tester.pumpWidget(example(width: 200, scale: 1.6));
      await tester.pumpAndSettle();
      await advance(tester);
      expect(position(tester).pixels, greaterThan(0));
      await tester.pumpWidget(example(width: 780));
      await tester.pumpAndSettle();
      expect(position(tester).pixels, 0);
      await tester.pumpWidget(example(active: false));
      await tester.pumpAndSettle();
      await advance(tester);
      expect(position(tester).pixels, 0);
      await tester.pumpWidget(example(reduced: true));
      await tester.pumpAndSettle();
      await advance(tester);
      expect(position(tester).pixels, 0);
      expect(find.byTooltip(longDevice), findsOneWidget);
      await tester.pumpWidget(const SizedBox());
    },
  );

  testWidgets('hover pauses scrolling and changing the value resets it', (
    tester,
  ) async {
    await tester.pumpWidget(example());
    await tester.pumpAndSettle();
    await advance(tester);
    final mouse = await tester.createGesture(kind: PointerDeviceKind.mouse);
    await mouse.addPointer();
    await mouse.moveTo(tester.getCenter(find.byType(OverflowMarquee)));
    await tester.pump();
    final paused = position(tester).pixels;
    expect(paused, greaterThan(0));
    await tester.pump(const Duration(seconds: 2));
    expect(position(tester).pixels, paused);
    await mouse.moveTo(Offset.zero);
    await advance(tester);
    expect(position(tester).pixels, greaterThan(paused));
    await tester.pumpWidget(example(text: 'GPU 2 / $longDevice'));
    await tester.pumpAndSettle();
    expect(position(tester).pixels, 0);
    await mouse.removePointer();
    await tester.pumpWidget(const SizedBox());
  });
}
