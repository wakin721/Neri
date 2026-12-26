import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:neri_flutter/src/api_client.dart';
import 'package:neri_flutter/src/models/job.dart';
import 'package:neri_flutter/src/widgets/cluster_batch_review_dialog.dart';

const _png =
    'iVBORw0KGgoAAAANSUhEUgAAAAoAAAAKCAIAAAACUFjqAAAAFUlEQVR4nGP8//8/A27AhEduBEsDAKXjAxF9kqZqAAAAAElFTkSuQmCC';

ClusterReviewTarget _photo(
  String id, {
  bool accepted = false,
  bool video = false,
  bool mixed = false,
  List<ClusterReviewTarget> linked = const [],
}) {
  final name = '$id.${video ? 'mov' : 'jpg'}';
  final box = DetectionBox(
    species: accepted ? '家羊' : 'Unknown',
    accepted: accepted,
    bbox: const [10, 10, 40, 40],
    observationId: id,
  );
  return ClusterReviewTarget(
    observationId: id,
    clusterId: '',
    clusterNumber: 0,
    box: box,
    item: DetectionItem(
      filename: name,
      path: '01/$name',
      fileType: video ? 'mov' : 'jpg',
      detectionBoxes: [
        box,
        if (mixed)
          const DetectionBox(
            species: '赤狐',
            accepted: true,
            bbox: [20, 20, 50, 50],
          ),
      ],
    ),
    issues: const {'拒识'},
    linkedTargets: linked,
  );
}

Finder _key(String value) => find.byKey(ValueKey(value));

Future<void> _tap(WidgetTester tester, String value) async {
  await tester.tap(_key(value));
  await tester.pumpAndSettle();
}

Future<void> _open(
  WidgetTester tester,
  Future<Map<String, String>> Function(List<List<String>>, Future<void>) load, {
  ValueChanged<ClusterBatchReviewSelection?>? onResult,
}) async {
  tester.view.physicalSize = const Size(1280, 860);
  tester.view.devicePixelRatio = 1;
  addTearDown(tester.view.resetPhysicalSize);
  addTearDown(tester.view.resetDevicePixelRatio);
  await tester.pumpWidget(
    MaterialApp(
      home: Builder(
        builder: (context) => Scaffold(
          body: TextButton(
            onPressed: () async {
              final result = await showDialog<ClusterBatchReviewSelection>(
                context: context,
                builder: (_) => ClusterBatchReviewDialog(
                  clusterId: '',
                  clusterNumber: 0,
                  targets: [
                    _photo('a'),
                    _photo('b'),
                    _photo('c', linked: [_photo('frame')]),
                    _photo('animal', accepted: true),
                    _photo('two', mixed: true),
                    _photo('v', video: true),
                    _photo('protected', linked: [_photo('p', accepted: true)]),
                  ],
                  anomalyReview: true,
                  enableCameraLink: true,
                  loadThumbnail: (_) async => base64Decode(_png),
                  loadContext: (_) async => base64Decode(_png),
                  loadEmptyPriority: load,
                ),
              );
              onResult?.call(result);
            },
            child: const Text('open'),
          ),
        ),
      ),
    ),
  );
  await tester.tap(find.text('open'));
  await tester.pumpAndSettle();
}

void main() {
  test(
    'empty priority POST uses representative first and preserves server order',
    () async {
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          expect(request.url.path, '/api/dino/feedback/empty-priority');
          expect(jsonDecode(request.body), {
            'input_path': '01',
            'tracks': [
              ['a'],
              ['b', 'c'],
            ],
          });
          return http.Response.bytes(
            utf8.encode(
              jsonEncode({
                'priority': [
                  {'id': 'b', 'reason': '相似'},
                  {'id': 'a', 'reason': '位置'},
                  {'id': 'b', 'reason': '重复'},
                ],
              }),
            ),
            200,
          );
        }),
      );
      final hints = await api.emptyPhotoPriority('01', [
        ['a'],
        ['b', 'c'],
      ], Completer<void>().future);
      expect(hints.keys, ['b', 'a']);
      expect(hints['b'], '相似');
    },
  );

  testWidgets(
    'ranks once per track, isolates selection and still requires manual confirmation',
    (tester) async {
      List<List<String>>? requested;
      ClusterBatchReviewSelection? submitted;
      await _open(tester, (tracks, _) async {
        requested = tracks;
        return {'c': '外观相似', 'b': '位置重复', 'animal': '忽略', 'unknown': '忽略'};
      }, onResult: (s) => submitted = s);
      expect(requested, [
        ['a'],
        ['b'],
        ['c', 'frame'],
      ]);
      expect(find.text('疑似空片 2'), findsOneWidget);
      double x(String id) => tester.getTopLeft(_key('cr-target-$id')).dx;
      expect(x('c'), lessThan(x('b')));
      expect(tester.widget<Checkbox>(_key('cr-checkbox-c')).value, isTrue);
      await _tap(tester, 'anomaly-filter-疑似空片');
      expect(_key('cr-target-animal'), findsNothing);
      expect(_key('cr-target-a'), findsNothing);
      expect(_key('cr-target-frame'), findsNothing);
      expect(tester.widget<Checkbox>(_key('cr-checkbox-c')).value, isFalse);
      expect(
        tester.widget<FilledButton>(_key('cr-mark-empty-button')).onPressed,
        isNull,
      );
      await _tap(tester, 'cr-sort-direction');
      expect(x('b'), lessThan(x('c')));
      await _tap(tester, 'cr-checkbox-c');
      expect(find.text('批量标空（2 框）'), findsOneWidget);
      await _tap(tester, 'anomaly-filter-全部异常');
      expect(tester.widget<Checkbox>(_key('cr-checkbox-a')).value, isTrue);
      await _tap(tester, 'anomaly-filter-疑似空片');
      await _tap(tester, 'cr-mark-empty-button');
      expect(submitted, isNull);
      expect(find.text('将已选 1 条轨迹的 2 个框标为空，涉及 2 个文件。'), findsOneWidget);
      await _tap(tester, 'cr-confirm-submit');
      expect(submitted!.observationIds, unorderedEquals(['c', 'frame']));
    },
  );

  testWidgets(
    'a late response does not reorder a live grid or change its selection',
    (tester) async {
      final response = Completer<Map<String, String>>();
      await _open(tester, (_, _) => response.future);
      expect(find.text('疑似空片 · 计算中'), findsOneWidget);
      await _tap(tester, 'cr-clear-selection');
      final original = tester.getTopLeft(_key('cr-target-a'));
      response.complete({'c': '外观相似'});
      await tester.pumpAndSettle();
      expect(tester.getTopLeft(_key('cr-target-a')), original);
      expect(tester.widget<Checkbox>(_key('cr-checkbox-c')).value, isFalse);
      await _tap(tester, 'anomaly-filter-疑似空片');
      expect(_key('cr-target-c'), findsOneWidget);
      expect(_key('cr-target-a'), findsNothing);
    },
  );

  test(
    'large ranking requests encode linked observations off the UI thread',
    () async {
      final tracks = [List.generate(150, (i) => 'frame-$i')];
      final api = NeriApiClient(
        httpClient: MockClient((request) async {
          expect(jsonDecode(utf8.decode(request.bodyBytes)), {
            'input_path': '黑河01',
            'tracks': tracks,
          });
          return http.Response('{"priority":[]}', 200);
        }),
      );
      addTearDown(api.close);
      expect(
        await api.emptyPhotoPriority('黑河01', tracks, Completer<void>().future),
        isEmpty,
      );
    },
  );

  testWidgets('no matching tracks leaves the other filters intact', (
    tester,
  ) async {
    await _open(tester, (_, _) async => {});
    await _tap(tester, 'anomaly-filter-疑似空片');
    expect(find.textContaining('当前没有符合条件的疑似空片'), findsOneWidget);
    expect(
      tester.widget<FilledButton>(_key('cr-mark-empty-button')).onPressed,
      isNull,
    );
    await _tap(tester, 'anomaly-filter-全部异常');
    expect(_key('cr-target-a'), findsOneWidget);
    expect(tester.widget<Checkbox>(_key('cr-checkbox-a')).value, isTrue);
  });

  testWidgets('failed ranking leaves review usable', (tester) async {
    await _open(tester, (_, _) async => throw StateError('offline'));
    expect(find.text('疑似空片 · 暂不可用'), findsOneWidget);
    await _tap(tester, 'anomaly-filter-拒识');
    expect(_key('cr-target-a'), findsOneWidget);
  });

  testWidgets(
    'closing the dialog aborts pending work and ignores late results',
    (tester) async {
      var aborted = false;
      final response = Completer<Map<String, String>>();
      await _open(tester, (_, abort) {
        abort.then((_) => aborted = true);
        return response.future;
      });
      await _tap(tester, 'cr-cancel');
      expect(aborted, isTrue);
      response.complete({'c': '外观相似'});
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
    },
  );
}
