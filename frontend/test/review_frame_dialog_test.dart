import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:neri_flutter/src/api_client.dart';
import 'package:neri_flutter/src/models/review_frame.dart';
import 'package:neri_flutter/src/widgets/review_frame_dialog.dart';

import 'support/review_frame_helper.dart';

const _png =
    'iVBORw0KGgoAAAANSUhEUgAAAAoAAAAKCAIAAAACUFjqAAAAFUlEQVR4nGP8//8/A27AhEduBEsDAKXjAxF9kqZqAAAAAElFTkSuQmCC';
const _payload = {
  'image_base64': _png,
  'width': 10,
  'height': 10,
  'boxes': [
    [.1, .2, .3, .4],
    [.7, .5, 1.0, .8],
  ],
};

Future<void> _open(
  WidgetTester tester,
  Future<ReviewFrame> Function() load, {
  bool focusTarget = false,
}) async {
  await tester.pumpWidget(
    MaterialApp(
      home: Builder(
        builder: (context) => Scaffold(
          body: TextButton(
            onPressed: () => showReviewFrameDialog(
              context,
              title: 'IMAG0232.MOV',
              load: load,
              focusTarget: focusTarget,
            ),
            child: const Text('查看'),
          ),
        ),
      ),
    ),
  );
  await tester.tap(find.text('查看'));
  await tester.pump();
}

void main() {
  test(
    'full frame request keeps the selected box first, distinct from a thumbnail',
    () async {
      final client = NeriApiClient(
        httpClient: MockClient((request) async {
          expect(request.method, 'GET');
          expect(request.url.pathSegments.last, 'review-frame');
          expect(request.url.pathSegments[4], 'dinov3:actor/1');
          return http.Response(jsonEncode(_payload), 200);
        }),
      );
      addTearDown(client.close);
      final frame = await client.fetchReviewFrame('dinov3:actor/1');
      expect(frame.bytes, base64Decode(_png));
      expect(frame.boxes, const [
        Rect.fromLTRB(.1, .2, .3, .4),
        Rect.fromLTRB(.7, .5, 1, .8),
      ]);
      expect(
        () => ReviewFrame.fromJson({
          ..._payload,
          'boxes': [
            [0, 0, 2, 1],
          ],
        }),
        throwsFormatException,
      );
    },
  );

  testWidgets(
    'fits the complete image and toggles overlays in place after zooming',
    (tester) async {
      tester.view.physicalSize = const Size(1280, 800);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      var loads = 0;
      await _open(tester, () async {
        loads++;
        return ReviewFrame.fromJson(_payload);
      });
      await pumpReviewFrame(tester);
      final surface = find.byKey(const ValueKey('review-frame-surface'));
      final image = find.descendant(
        of: surface,
        matching: find.byType(RawImage),
      );
      final original = tester.widget<RawImage>(image).image!;
      final fitted = tester.getRect(surface);
      expect(fitted.width, closeTo(fitted.height, .01));
      expect(fitted.height, greaterThan(540));
      expect(tester.widget<CustomPaint>(surface).foregroundPainter, isNotNull);
      await tester.tap(find.byKey(const ValueKey('review-zoom-in')));
      await tester.pumpAndSettle();
      final zoomed = tester.getRect(surface);
      expect(zoomed.width, greaterThan(fitted.width));
      for (final visible in [false, true]) {
        await tester.tap(find.byKey(const ValueKey('review-toggle-boxes')));
        await tester.pumpAndSettle();
        expect(
          tester.widget<CustomPaint>(surface).foregroundPainter != null,
          visible,
        );
        expect(tester.getRect(surface), zoomed);
        expect(tester.widget<RawImage>(image).image, same(original));
      }
      expect(loads, 1);
      await tester.tap(find.byKey(const ValueKey('review-fit')));
      await tester.pumpAndSettle();
      expect(tester.getRect(surface), fitted);
      await tester.tap(find.byTooltip('关闭代表图'));
      await tester.pumpAndSettle();
      expect(original.debugDisposed, isTrue);
    },
  );

  testWidgets(
    'focusTarget starts on the selected box and fit restores the complete frame',
    (tester) async {
      tester.view.physicalSize = const Size(1280, 800);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      await _open(
        tester,
        () async => ReviewFrame.fromJson({
          ..._payload,
          'boxes': [
            [.91, .9, .98, .97],
            [.7, .5, 1.0, .8],
          ],
        }),
        focusTarget: true,
      );
      await pumpReviewFrame(tester);
      final surface = find.byKey(const ValueKey('review-frame-surface'));
      final focused = tester.getRect(surface);
      expect(find.text('100%'), findsNothing);
      await tester.tap(find.byKey(const ValueKey('review-fit')));
      await tester.pumpAndSettle();
      final fitted = tester.getRect(surface);
      expect(fitted.width, lessThan(focused.width));
      expect(find.text('100%'), findsOneWidget);
      expect(
        tester
            .getRect(find.byKey(const ValueKey('review-zoom-viewport')))
            .contains(fitted.center),
        isTrue,
      );
    },
  );

  testWidgets(
    'failure retries the full frame and late responses cannot reopen a closed preview',
    (tester) async {
      var calls = 0;
      final delayed = Completer<ReviewFrame>();
      await _open(tester, () async {
        if (++calls == 1) throw const FormatException('bad response');
        return delayed.future;
      });
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('cr-expanded-preview-retry')));
      await tester.pump();
      await tester.tap(find.byTooltip('关闭代表图'));
      await tester.pumpAndSettle();
      delayed.complete(ReviewFrame.fromJson(_payload));
      await tester.pumpAndSettle();
      expect(calls, 2);
      expect(
        find.byKey(const ValueKey('cr-expanded-preview-dialog')),
        findsNothing,
      );
      expect(tester.takeException(), isNull);
    },
  );
}
