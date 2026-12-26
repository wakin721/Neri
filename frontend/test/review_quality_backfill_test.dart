import 'dart:async';
import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:neri_flutter/src/api_client.dart';
import 'package:neri_flutter/src/models/job.dart';
import 'package:neri_flutter/src/utils/review_quality.dart';
import 'package:neri_flutter/src/utils/review_quality_backfill.dart';

const bounds = [.1, .1, .6, .7];

DetectionItem photo(
  int index, {
  String camera = 'cam',
  bool scored = false,
}) => DetectionItem(
  filename: '$index.jpg',
  path: '$camera/$index.jpg',
  fileType: 'jpg',
  detectionBoxes: [
    DetectionBox(
      species: 'Unknown',
      bbox: bounds,
      trackId: 'event:1:track_1',
      observationId: 'dinov3:$index',
      candidates: [
        {
          'raw_det_conf': .9,
          if (scored) ...{'review_sharpness': 14, 'review_track_cosine': .8},
        },
      ],
    ),
  ],
);

Map<String, dynamic> result() => {
  'metrics': {
    for (var i = 0; i < 2; i++)
      'dinov3:$i': {
        'bbox': bounds,
        'review_sharpness': i == 0 ? 2 : 13,
        'review_track_cosine': .8,
        'width': 1600,
        'height': 900,
      },
  },
};

void main() {
  testWidgets(
    'idle supplement changes the next representative, never the current review',
    (tester) async {
      final items = [photo(0), photo(1), photo(2, camera: 'other')];
      final requests = <List<List<String>>>[];
      var idle = false;
      final task = ReviewQualityBackfill((root, groups, abort) async {
        requests.add(groups);
        return result();
      }, () => idle);
      addTearDown(task.cancel);
      task.schedule('cam', items);
      await tester.pump(const Duration(seconds: 1));
      expect(requests, isEmpty);
      ReviewQuality quality(DetectionItem item) {
        final box = item.detectionBoxes.single;
        return ReviewQuality.forBox(
          item,
          box,
          supplement: task.lookup(box.observationId, box.bbox, box.frameIndex),
        );
      }

      final track = items.take(2).toList();
      final previous = reviewRepresentative(track, quality);
      idle = true;
      await tester.pump(const Duration(seconds: 1));
      await tester.pump(const Duration(milliseconds: 150));
      expect(requests.single.single, ['dinov3:0', 'dinov3:1']);
      expect(previous, same(items.first));
      expect(reviewRepresentative(track, quality), same(items[1]));
      expect(items.first.detectionBoxes.single.candidates.first, {
        'raw_det_conf': .9,
      });
      expect(task.lookup('dinov3:0', bounds, 3), isNull);
      expect(task.lookup('dinov3:0', [.2, .1, .6, .7], null), isNull);
      final view = task.supplementView({
        'observation_id': 'dinov3:1',
        'bbox': bounds,
        'review_sharpness': 11,
      });
      expect(view['review_track_cosine'], .8);
      expect(view['review_sharpness'], 11);
    },
  );

  testWidgets(
    'changing directories aborts stale results and complete tracks need no request',
    (tester) async {
      final pending = Completer<Map<String, dynamic>>();
      var aborted = false;
      var calls = 0;
      final task = ReviewQualityBackfill((root, groups, abort) {
        calls++;
        abort.then((_) => aborted = true);
        return pending.future;
      }, () => true);
      addTearDown(task.cancel);
      task.schedule('cam', [photo(0), photo(1)]);
      await tester.pump(const Duration(seconds: 1));
      task.schedule('other', [photo(0, scored: true), photo(1, scored: true)]);
      pending.complete(result());
      await tester.pump(const Duration(seconds: 1));
      expect(aborted, isTrue);
      expect(calls, 1);
      expect(task.lookup('dinov3:0', bounds, null), isNull);
    },
  );

  testWidgets(
    'a busy service yields and an offline service never blocks review',
    (tester) async {
      var calls = 0;
      final task = ReviewQualityBackfill((_, _, _) async {
        if (++calls == 1) return {'busy': true};
        throw StateError('offline');
      }, () => true);
      task.schedule('cam', [photo(0), photo(1)]);
      await tester.pump(const Duration(seconds: 1));
      await tester.pump(const Duration(seconds: 1));
      expect(calls, 2);
      expect(task.lookup('dinov3:0', bounds, null), isNull);
      task.cancel();
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets('a long recording keeps every frame in a bounded request', (
    tester,
  ) async {
    final sizes = <int>[];
    final work = ReviewQualityBackfill((_, tracks, _) async {
      sizes.add(tracks.single.length);
      return {'metrics': {}};
    }, () => true);
    final clip = DetectionItem(
      filename: 'clip.mov',
      path: 'cam/clip.mov',
      fileType: 'mov',
      detectionBoxes: [
        for (var i = 0; i < 10001; i++)
          DetectionBox(
            species: 'Unknown',
            bbox: bounds,
            trackId: '1',
            frameIndex: i,
            observationId: 'box:$i',
          ),
      ],
    );
    work.schedule('cam', [clip]);
    await tester.pump(const Duration(seconds: 1));
    for (var i = 0; i < 45 && sizes.length < 2; i++) {
      await tester.pump(const Duration(milliseconds: 150));
    }
    expect(sizes, [5000, 5001]);
    work.cancel();
    await tester.pump();
  });

  test('API sends saved IDs only and does not request detection', () async {
    final client = NeriApiClient(
      httpClient: MockClient((request) async {
        expect(request.url.path, '/api/dino/feedback/review-quality');
        expect(jsonDecode(request.body), {
          'input_path': 'cam',
          'tracks': [
            ['dinov3:0', 'dinov3:1'],
          ],
        });
        return http.Response(jsonEncode(result()), 200);
      }),
    );
    addTearDown(client.close);
    expect(
      await client.reviewQualityBatch('cam', [
        ['dinov3:0', 'dinov3:1'],
      ], Completer<void>().future),
      result(),
    );
  });
}
