import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/widgets/partzoom_review_dialog.dart';
import 'package:neri_flutter/src/models/review_frame.dart';

import 'support/review_frame_helper.dart';

void main() {
  testWidgets('confirmation and exclusions determine the submitted observations', (
    tester,
  ) async {
    tester.view.physicalSize = const Size(1200, 900);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    ClusterReviewSelection? selection;
    final fullRequests = <String>[];
    await tester.pumpWidget(
      MaterialApp(
        home: Builder(
          builder: (context) => Scaffold(
            body: TextButton(
              onPressed: () async {
                selection = await showDialog<ClusterReviewSelection>(
                  context: context,
                  builder: (_) => PartZoomReviewDialog(
                    frames: const [
                      ClusterReviewFrame('a', '獐.jpg', 'u1', 1),
                      ClusterReviewFrame('b', '异类.jpg', 'u2', 2),
                    ],
                    loadImage: (_) async => base64Decode(
                      'iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAAEklEQVR4nGNkaGCAAyYEEx8HABoEAIgBCl8RAAAAAElFTkSuQmCC',
                    ),
                    loadFrame: (id) async {
                      fullRequests.add(id);
                      return ReviewFrame(
                        base64Decode(
                          'iVBORw0KGgoAAAANSUhEUgAAAAoAAAAKCAIAAAACUFjqAAAAFUlEQVR4nGP8//8/A27AhEduBEsDAKXjAxF9kqZqAAAAAElFTkSuQmCC',
                        ),
                        boxes: const [Rect.fromLTRB(.1, .2, .4, .7)],
                      );
                    },
                  ),
                );
              },
              child: const Text('打开'),
            ),
          ),
        ),
      ),
    );
    await tester.tap(find.text('打开'));
    await tester.pumpAndSettle();
    await tester.enterText(find.byType(TextField), '獐');
    await tester.pump();
    expect(
      tester.widget<FilledButton>(find.byType(FilledButton)).onPressed,
      isNull,
    );
    await tester.tap(find.byType(Checkbox).last);
    await tester.pumpAndSettle();
    expect(fullRequests, isEmpty);
    await tester.tap(find.byKey(const ValueKey('partzoom-expand-a')));
    await pumpReviewFrame(tester);
    expect(fullRequests, ['a']);
    await tester.tap(find.byTooltip('关闭代表图'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('确认代表连拍'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('给保留目标一键赋标'));
    await tester.pumpAndSettle();
    expect(selection!.ids, ['a']);
    expect(selection!.confirmed, ['a']);
    expect(selection!.species, '獐');
  });
}
