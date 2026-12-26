import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

// The native codec completes on real time, outside the widget test clock.
Future<void> pumpReviewFrame(WidgetTester tester) async {
  for (
    var i = 0;
    i < 100 &&
        find.byKey(const ValueKey('review-frame-surface')).evaluate().isEmpty;
    i++
  ) {
    await tester.runAsync(
      () => Future<void>.delayed(const Duration(milliseconds: 5)),
    );
    await tester.pump(const Duration(milliseconds: 20));
  }
  expect(find.byKey(const ValueKey('review-frame-surface')), findsOneWidget);
  await tester.pumpAndSettle();
}
