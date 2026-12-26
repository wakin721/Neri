import 'dart:convert';
import 'dart:io';

import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:neri_flutter/src/api_client.dart';
import 'package:neri_flutter/src/models/job.dart';
import 'package:neri_flutter/src/screens/species_validation_screen.dart';
import 'package:neri_flutter/src/widgets/detection_media_viewer.dart';
import 'package:neri_flutter/src/widgets/quick_mark_panel.dart';
import 'package:neri_flutter/src/widgets/cluster_batch_review_dialog.dart';

import 'support/fake_validation_video_backend.dart';
import 'support/review_frame_helper.dart';

void main() {
  late Directory directory;
  late String imagePath;

  setUp(() async {
    directory = await Directory.systemTemp.createTemp('neri_quick_box_');
    imagePath = '${directory.path}/bird.png';
    await File(imagePath).writeAsBytes(
      base64Decode(
        'iVBORw0KGgoAAAANSUhEUgAAAAoAAAAKCAIAAAACUFjqAAAAFUlEQVR4nGP8//8/A27AhEduBEsDAKXjAxF9kqZqAAAAAElFTkSuQmCC',
      ),
    );
  });

  tearDown(() async {
    imageCache.clear();
    imageCache.clearLiveImages();
    // Windows may still hold the preview file while a native decode finishes.
    for (var attempt = 0; await directory.exists(); attempt++) {
      try {
        await directory.delete(recursive: true);
        break;
      } on FileSystemException catch (error) {
        if (error.osError?.errorCode != 32 || attempt >= 19) rethrow;
        await Future<void>.delayed(const Duration(milliseconds: 25));
      }
    }
  });

  DetectionBox knownBox(String id, List<double> bbox) => DetectionBox(
    species: '中亚兔',
    bbox: bbox,
    confidence: 0.91,
    observationId: 'dinov3:$id',
    candidates: const [
      {
        'name': '中亚兔',
        'conf': 0.91,
        'accepted': true,
        'source': 'dinov3_ridge_within',
      },
    ],
  );

  DetectionItem photo(
    String name, {
    required List<DetectionBox> boxes,
    String species = '中亚兔',
    String dateTaken = '2026-11-10T12:00:00Z',
  }) => DetectionItem(
    filename: name,
    path: '${directory.path}/$name',
    fileType: 'png',
    dateTaken: dateTaken,
    modifiedAt: '2026-11-10T12:00:00Z',
    width: 10,
    height: 10,
    species: [species],
    confidence: 0.9,
    detectionBoxes: boxes,
    detectionData: {'物种名称': species, 'sequence_completed': true},
  );

  List<DetectionBox> twoBoxes(String prefix) => [
    knownBox('$prefix-a', const [0.05, 0.05, 0.35, 0.35]),
    knownBox('$prefix-b', const [0.65, 0.65, 0.95, 0.95]),
  ];

  Future<void> pumpScreen(
    WidgetTester tester,
    NeriApiClient api,
    List<DetectionItem> items, {
    List<String> quickMarkSpecies = const ['赤狐'],
    List<String> quantityButtons = const ['1', '2'],
    bool autoGroup = false,
    int burstSize = 4,
    MarkValidationItem? onMarkItem,
    MarkValidationItems? onMarkItems,
  }) async {
    tester.view.physicalSize = const Size(1280, 900);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    await tester.pumpWidget(
      _screen(
        api,
        directory.path,
        items,
        quickMarkSpecies: quickMarkSpecies,
        quantityButtons: quantityButtons,
        autoGroup: autoGroup,
        burstSize: burstSize,
        onMarkItem: onMarkItem,
        onMarkItems: onMarkItems,
      ),
    );
    await _waitForImage(tester);
  }

  DetectionBox animal(
    String id,
    String species,
    String track, {
    int? frame,
    bool human = false,
  }) => DetectionBox(
    species: species,
    observationId: 'dinov3:$id',
    trackId: track,
    frameIndex: frame,
    source: species == '人员' ? 'detector_category' : 'dinov3_ridge_within',
    bbox: const [0.1, 0.1, 0.4, 0.4],
    accepted: species != 'Unknown',
    feedbackStatus: human ? 'confirmed' : null,
    confidence: 0.85,
  );

  NeriApiClient scopeClient(
    List<Map<String, dynamic>> requests, {
    List<Map<String, dynamic>>? featureRequests,
    List<Map<String, dynamic>>? priorityRequests,
    List<String>? frameRequests,
    List<Uri>? imageRequests,
    Map<String, dynamic> suggestions = const {},
    http.Response Function(Map<String, dynamic>)? reviewResponse,
  }) => NeriApiClient(
    httpClient: MockClient((request) async {
      if (request.method == 'GET') {
        if (request.url.path.endsWith('/review-frame')) {
          frameRequests?.add(request.url.pathSegments[4]);
          return _jsonResponse({
            'image_base64': base64Encode(File(imagePath).readAsBytesSync()),
            'width': 10,
            'height': 10,
            'boxes': [
              [.1, .1, .4, .4],
            ],
          });
        }
        imageRequests?.add(request.url);
        return http.Response.bytes(File(imagePath).readAsBytesSync(), 200);
      }
      final body =
          jsonDecode(utf8.decode(request.bodyBytes)) as Map<String, dynamic>;
      if (request.url.path.endsWith('/track-suggestions')) {
        featureRequests?.add(body);
        return _jsonResponse({'suggestions': suggestions});
      }
      if (request.url.path == '/api/dino/feedback/empty-priority') {
        priorityRequests?.add(body);
        return _jsonResponse({
          'priority': [
            if (priorityRequests != null)
              {'id': (body['tracks'] as List).first.first, 'reason': '历史空片相似'},
          ],
        });
      }
      requests.add({...body, 'url': request.url.path});
      if (reviewResponse != null && request.url.path.endsWith('-review')) {
        return reviewResponse(body);
      }
      return _jsonResponse({
        'operation_id': body['feedback_operation_id'],
        'paths': [imagePath],
        'count': (body['observation_ids'] as List?)?.length ?? 0,
        'restored_count': 3,
        'items': [],
      });
    }),
  );

  Future<void> tapKey(WidgetTester tester, String key) async {
    await tester.tap(find.byKey(ValueKey(key)));
    await tester.pumpAndSettle();
  }

  Future<void> assignReviewedSpecies(WidgetTester tester) async {
    expect(find.byKey(const ValueKey('cr-mark-empty-button')), findsOneWidget);
    await tester.enterText(
      find.byKey(const ValueKey('cr-species-input')),
      '赤狐',
    );
    await tester.pumpAndSettle();
    await tapKey(tester, 'cr-assign-species-button');
  }

  List<DetectionItem> foxBurst() => [
    for (var i = 0; i < 3; i++)
      photo(
        i == 0 ? 'bird.png' : 'fox$i.jpg',
        species: '赤狐',
        boxes: [animal('fox$i', '赤狐', 'event:fox')],
      ),
    DetectionItem(
      filename: 'clip.mov',
      path: '${directory.path}/clip.mov',
      dateTaken: '2026-11-10T12:00:01Z',
      fileType: 'mov',
      species: const ['家马', '人员'],
      detectionData: const {'物种名称': '家马,人员', 'sequence_completed': true},
      detectionBoxes: [
        for (var i = 0; i < 15; i++)
          animal('horse$i', '家马', 'animal:1', frame: i * 5),
        animal('person', '人员', 'person:2', frame: 10),
      ],
    ),
  ];

  testWidgets(
    'expanding an anomaly or its comparison keeps the pending selection',
    (tester) async {
      final frameRequests = <String>[];
      final imageRequests = <Uri>[];
      final writes = <Map<String, dynamic>>[];
      final api = scopeClient(
        writes,
        frameRequests: frameRequests,
        imageRequests: imageRequests,
      );
      addTearDown(api.close);
      await pumpScreen(tester, api, foxBurst(), autoGroup: true, burstSize: 3);
      await tapKey(tester, 'quick-review-anomalies');
      expect(frameRequests, isEmpty);
      expect(
        imageRequests.any(
          (uri) =>
              uri.queryParameters['context'] == 'true' &&
              uri.queryParameters['focus'] == 'true',
        ),
        isTrue,
      );
      expect(
        imageRequests
            .where((uri) => uri.queryParameters['context'] == 'false')
            .every((uri) => !uri.queryParameters.containsKey('focus')),
        isTrue,
      );
      await tapKey(tester, 'cr-checkbox-dinov3:horse0');
      for (final id in ['cr-expand-preview', 'anomaly-expand-primary-赤狐']) {
        await tester.ensureVisible(find.byKey(ValueKey(id)));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(ValueKey(id)));
        await pumpReviewFrame(tester);
        expect(find.text('100%'), findsNothing);
        expect(
          find.byKey(const ValueKey('review-toggle-boxes')),
          findsOneWidget,
        );
        await tapKey(tester, 'review-toggle-boxes');
        await tester.tap(find.byTooltip('关闭代表图'));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const ValueKey('cluster-batch-review-dialog')),
          findsOneWidget,
        );
        expect(find.textContaining('已选 1'), findsWidgets);
      }
      expect(frameRequests, ['dinov3:horse0', 'dinov3:fox0']);
      expect(writes, isEmpty);
      await _finish(tester);
    },
  );

  testWidgets(
    'validation checks align with the review and group toggle icons',
    (tester) async {
      final api = scopeClient([]);
      addTearDown(api.close);
      final files = [
        for (var i = 0; i < 4; i++)
          photo(
            i == 0 ? 'bird.png' : 'sheep$i.png',
            species: i < 2 ? '家羊' : '家羊,Unknown',
            dateTaken: '2026-11-10T12:0${i ~/ 2}:0${i % 2}Z',
            boxes: [
              animal('sheep$i', '家羊', 'event:${i ~/ 2}:track_1'),
              if (i >= 2)
                animal(
                  'unknown$i',
                  'Unknown',
                  'event:2:track_2',
                ).withRejectionCluster({
                  'cluster_id': 'example:340',
                  'candidate_number': 340,
                  'run_id': 'example',
                  'density_verified': true,
                  'status': 'clustered',
                }),
            ],
          ),
      ];
      for (final file in files.skip(1)) {
        File(imagePath).copySync(file.path);
      }
      await pumpScreen(tester, api, files, autoGroup: true, burstSize: 2);
      final speciesList = find.byKey(const ValueKey('validation-species-list'));
      Future<void> selectSpecies(String name) async {
        await tester.tap(
          find.descendant(of: speciesList, matching: find.text(name)),
        );
        await tester.pump(const Duration(milliseconds: 300));
        await _waitForImage(tester);
      }

      await selectSpecies('家羊（需人工校验）');
      final review = find.descendant(
        of: speciesList,
        matching: find.byIcon(Icons.fact_check_rounded),
      );
      final reviewX = tester.getCenter(review).dx;
      await selectSpecies('家羊');
      final selected = find.byKey(
        const ValueKey('selected-bucket-selection-mark'),
      );
      expect(tester.getCenter(selected).dx, closeTo(reviewX, .01));

      final expand = find.byTooltip('展开分组');
      final groupX = tester.getCenter(expand).dx;
      expect(groupX, closeTo(reviewX, .01));
      await tester.tap(expand);
      await tester.pump(const Duration(milliseconds: 300));
      await _waitForImage(tester);
      final collapse = find.byTooltip('折叠分组');
      expect(tester.getCenter(collapse).dx, closeTo(groupX, .01));
      final photoTile = find.widgetWithText(ListTile, 'sheep1.png');
      await tester.tap(photoTile);
      await tester.pump(const Duration(milliseconds: 300));
      await _waitForImage(tester);
      final check = find.descendant(
        of: photoTile,
        matching: find.byIcon(Icons.check_circle_rounded),
      );
      expect(tester.getCenter(check).dx, closeTo(groupX, .01));
      await tester.tap(collapse);
      await tester.pump(const Duration(milliseconds: 300));
      await _waitForImage(tester);
      expect(tester.getCenter(expand).dx, closeTo(groupX, .01));
      await _finish(tester);
    },
  );

  testWidgets(
    'mixed rejection bucket opens one anomaly list and selects a cluster for submission',
    (tester) async {
      final writes = <Map<String, dynamic>>[];
      final api = scopeClient(writes);
      addTearDown(api.close);
      DetectionBox clustered(String id, int cluster, String track) =>
          animal(id, 'Unknown', track).withRejectionCluster({
            'cluster_id': 'example:$cluster',
            'candidate_number': cluster,
            'run_id': 'example',
            'density_verified': true,
            'status': 'clustered',
          });
      File(imagePath).copySync('${directory.path}/second.png');
      await pumpScreen(tester, api, [
        photo(
          'bird.png',
          species: 'Unknown',
          boxes: [
            clustered('a340', 340, 'event:340:track_1'),
            clustered('b340', 340, 'event:340:track_2'),
            clustered('c341', 341, 'event:341:track_1'),
            animal('plain', 'Unknown', 'event:plain:track_1'),
          ],
        ),
        photo(
          'second.png',
          species: 'Unknown',
          boxes: [clustered('linked340', 340, 'event:340:track_1')],
        ),
      ], autoGroup: true);
      expect(
        find.byKey(const ValueKey('manual-rejection-review')),
        findsNothing,
      );
      expect(find.byTooltip('按簇批量标注'), findsNothing);

      await tapKey(tester, 'bucket-review-menu');
      expect(
        find.byKey(const ValueKey('cluster-batch-review-dialog')),
        findsOneWidget,
      );
      final dialog = tester.widget<ClusterBatchReviewDialog>(
        find.byType(ClusterBatchReviewDialog),
      );
      final route = tester.element(find.byType(ClusterBatchReviewDialog));
      expect(dialog.anomalyReview, isTrue);
      expect(dialog.targets, hasLength(4));
      for (final pair in const [
        ('a340', '340', '拒识'),
        ('b340', '340', '拒识'),
        ('c341', '341', '拒识'),
        ('plain', '', '拒识'),
      ]) {
        final tile = find.byKey(ValueKey('cr-target-dinov3:${pair.$1}'));
        expect(tile, findsOneWidget);
        expect(
          find.descendant(of: tile, matching: find.textContaining('拒识')),
          findsWidgets,
        );
        if (pair.$2.isNotEmpty) {
          expect(
            find.descendant(
              of: tile,
              matching: find.textContaining('簇${pair.$2}'),
            ),
            findsOneWidget,
          );
        }
      }
      expect(find.text('勾选簇340'), findsOneWidget);
      expect(find.text('勾选簇341'), findsOneWidget);
      final cluster340 = find.byKey(
        const ValueKey('bucket-select-cluster-example:340'),
      );
      expect(cluster340, findsOneWidget);
      expect(
        find.byKey(const ValueKey('bucket-select-cluster-example:341')),
        findsOneWidget,
      );
      expect(find.byKey(const ValueKey('anomaly-link-empty')), findsNothing);
      expect(
        find.byKey(const ValueKey('anomaly-link-empty-hint')),
        findsNothing,
      );
      expect(
        find.byKey(const ValueKey('cr-mark-empty-button')),
        findsOneWidget,
      );

      await tester.tap(cluster340);
      await tester.pumpAndSettle();
      bool? checked(String id) => tester
          .widget<Checkbox>(find.byKey(ValueKey('cr-checkbox-dinov3:$id')))
          .value;
      expect(checked('a340'), isTrue);
      expect(checked('b340'), isTrue);
      expect(checked('c341'), isNot(isTrue));
      expect(checked('plain'), isNot(isTrue));

      await tester.enterText(
        find.byKey(const ValueKey('cr-species-input')),
        '赤狐',
      );
      await tester.pumpAndSettle();
      expect(
        tester
            .widget<FilledButton>(
              find.byKey(const ValueKey('cr-assign-species-button')),
            )
            .onPressed,
        isNotNull,
      );
      await tapKey(tester, 'cr-assign-species-button');
      expect(
        tester
            .widget<Text>(find.byKey(const ValueKey('cr-confirm-count')))
            .data,
        contains('2 条轨迹'),
      );
      expect(writes, isEmpty);

      await tapKey(tester, 'cr-confirm-submit');
      expect(writes, hasLength(1));
      expect(writes.single['url'], endsWith('/cluster-review'));
      expect(writes.single['cluster_id'], 'example:340');
      expect(writes.single['species_name'], '赤狐');
      expect(
        writes.single['observation_ids'],
        unorderedEquals(['dinov3:a340', 'dinov3:linked340', 'dinov3:b340']),
      );
      expect(
        tester.element(find.byType(ClusterBatchReviewDialog)),
        same(route),
      );
      expect(cluster340, findsNothing);
      expect(find.byKey(const ValueKey('cr-target-dinov3:a340')), findsNothing);
      expect(find.byKey(const ValueKey('cr-target-dinov3:b340')), findsNothing);
      expect(checked('c341'), isFalse);
      expect(checked('plain'), isFalse);
      await tapKey(tester, 'cr-select-all');
      await tapKey(tester, 'cr-mark-empty-button');
      await tapKey(tester, 'cr-confirm-submit');
      expect(writes, hasLength(2));
      expect(writes.last['url'], endsWith('/scoped-review'));
      expect(
        writes.last['observation_ids'],
        unorderedEquals(['dinov3:c341', 'dinov3:plain']),
      );
      expect(writes.last['species_name'], '空');
      expect(
        tester.element(find.byType(ClusterBatchReviewDialog)),
        same(route),
      );
      expect(find.text('当前没有待人工审核的异常目标。'), findsOneWidget);
      expect(find.text('异常审核与按簇标注'), findsOneWidget);
      await tapKey(tester, 'cr-cancel');
      expect(writes, hasLength(2));
      await _finish(tester);
    },
  );

  for (final mode in ['review', 'cancel', 'stop-search']) {
    testWidgets(
      'right-click anomaly link reviews one track despite other checked cameras ($mode)',
      (tester) async {
        final cancel = mode == 'cancel';
        final calls = <String, Map<String, dynamic>>{};
        for (final camera in ['camA', 'camB']) {
          Directory('${directory.path}/$camera').createSync(recursive: true);
        }
        final files = [
          for (var i = 0; i < 2; i++)
            photo(
              'camA/${i == 0 ? 'bird.png' : 'other.png'}',
              species: '家羊,Unknown',
              boxes: [
                animal('sheep$i', '家羊', 'event:a:track_1'),
                animal('a$i', 'Unknown', 'event:a:track_2'),
                animal('b$i', 'Unknown', 'event:a:track_3'),
              ],
            ),
          photo(
            'camB/other.png',
            species: '家羊,Unknown',
            boxes: [
              animal('sheepC', '家羊', 'event:c:track_1'),
              animal('c0', 'Unknown', 'event:c:track_2'),
            ],
          ),
        ];
        for (final file in files) {
          File(imagePath).copySync(file.path);
        }
        final api = NeriApiClient(
          httpClient: MockClient((request) async {
            final route = request.url.path;
            if (route.endsWith('/search/job1')) {
              if (request.method == 'DELETE') calls['stop'] = {};
              return _jsonResponse({
                'job_id': 'job1',
                'state': 'running',
                'phase': '比对固定背景',
                'progress': 0.4,
                'completed': 2,
                'total': 5,
              });
            }
            if (request.method == 'GET') {
              return http.Response.bytes(
                File(imagePath).readAsBytesSync(),
                200,
              );
            }
            if (route.endsWith('/track-suggestions')) {
              return _jsonResponse({'suggestions': {}});
            }
            if (route.endsWith('/empty-priority')) {
              return _jsonResponse({'priority': []});
            }
            final action = request.method == 'DELETE'
                ? 'discard'
                : request.url.pathSegments.last;
            final body = request.bodyBytes.isEmpty
                ? <String, dynamic>{}
                : jsonDecode(utf8.decode(request.bodyBytes))
                      as Map<String, dynamic>;
            calls[action] = body;
            if (action == 'search') {
              if (mode == 'stop-search') {
                return _jsonResponse({
                  'job_id': 'job1',
                  'state': 'running',
                  'phase': '比对固定背景',
                  'progress': 0.2,
                  'completed': 1,
                  'total': 5,
                });
              }
              final seedIds = [
                for (final seed in body['seeds'] as List)
                  (seed as Map<String, dynamic>)['observation_id']
                      .toString()
                      .split(':')
                      .last,
              ];
              return _jsonResponse({
                'job_id': 'job1',
                'state': 'done',
                'result': {
                  'review_id': 'fixed-123',
                  'candidates': [
                    for (final id in [
                      seedIds.contains('a0') ? 'a0' : seedIds.first,
                      'extra',
                    ])
                      {
                        'path': imagePath,
                        'observation_id': 'dinov3:$id',
                        'species': 'Unknown',
                        'bbox': [.1, .1, .4, .4],
                        'reason': '同位置相似背景',
                        'score': id == 'extra' ? 0.96 : 1,
                        'seed': id != 'extra',
                        'linked_count': 2,
                        'linked_file_count': 2,
                        'track_id': 'track-$id',
                        'only_box': false,
                      },
                  ],
                },
              });
            }
            if (action == 'discard') return _jsonResponse({'discarded': true});
            return _jsonResponse({
              'operation_id': 'fp:fixed',
              'count': 2,
              'applied_observation_ids': ['dinov3:a0', 'dinov3:a1'],
              'restored_count': 2,
              'paths': files.map((f) => f.path).toList(),
              'items': [],
            });
          }),
        );
        addTearDown(api.close);
        await pumpScreen(tester, api, files, autoGroup: true, burstSize: 2);
        await tapKey(tester, 'manual-rejection-review');
        Finder key(String id) => find.byKey(ValueKey(id));
        final audit = key('cluster-batch-review-dialog');
        final original = tester.element(audit);
        expect(key('cr-mark-empty-button'), findsOneWidget);
        expect(key('anomaly-link-empty'), findsNothing);
        expect(key('anomaly-link-empty-hint'), findsNothing);
        for (final id in ['dinov3:a0', 'dinov3:b0', 'dinov3:c0']) {
          final checkbox = key('cr-checkbox-$id');
          if (tester.widget<Checkbox>(checkbox).value != true) {
            await tapKey(tester, 'cr-checkbox-$id');
          }
          expect(tester.widget<Checkbox>(checkbox).value, isTrue);
        }
        await tester.tap(
          key('cr-target-dinov3:a0'),
          kind: PointerDeviceKind.mouse,
          buttons: kSecondaryMouseButton,
        );
        await tester.pumpAndSettle();
        await tapKey(tester, 'anomaly-link-single');
        expect(find.textContaining('仅使用右击的这条轨迹'), findsOneWidget);
        expect(find.textContaining('2 个未保护框，涉及 2 个文件'), findsOneWidget);
        expect(calls, isEmpty);
        await tapKey(tester, 'cr-link-camera-confirm');
        expect(calls.keys, ['search']);
        expect(calls['search']!['scope'], 'fixed');
        final seeds = calls['search']!['seeds'] as List;
        expect(
          seeds.map((s) => s['observation_id']),
          unorderedEquals(['dinov3:a0', 'dinov3:a1']),
        );
        expect(seeds.first['track_id'], isNotEmpty);
        expect(seeds.first['bbox'], [.1, .1, .4, .4]);
        if (mode == 'stop-search') {
          await tester.pump(const Duration(milliseconds: 350));
          await tester.pump();
          expect(key('fp-review-progress'), findsOneWidget);
          expect(find.text('40%'), findsOneWidget);
          await tapKey(tester, 'fp-review-cancel');
          expect(key('fp-review-progress'), findsNothing);
          expect(tester.element(audit), same(original));
          expect(calls.keys, ['search', 'stop']);
          expect(
            tester.widget<Checkbox>(key('cr-checkbox-dinov3:b0')).value,
            isTrue,
          );
          expect(
            tester.widget<Checkbox>(key('cr-checkbox-dinov3:c0')).value,
            isTrue,
          );
          await tapKey(tester, 'cr-cancel');
          await _finish(tester);
          return;
        }
        expect(find.byKey(const ValueKey('fp-review-dialog')), findsOneWidget);
        final overlay = find.byKey(const ValueKey('fp-original-box-overlay'));
        for (var i = 0; i < 80 && overlay.evaluate().isEmpty; i++) {
          await tester.runAsync(
            () => Future<void>.delayed(const Duration(milliseconds: 10)),
          );
          await tester.pump();
        }
        expect(overlay, findsOneWidget);
        if (cancel) {
          await tapKey(tester, 'fp-review-cancel');
          expect(calls.keys, ['search', 'discard']);
          expect(tester.element(audit), same(original));
          expect(key('cr-target-dinov3:a0'), findsOneWidget);
          expect(
            tester.widget<Checkbox>(key('cr-checkbox-dinov3:b0')).value,
            isTrue,
          );
          expect(
            tester.widget<Checkbox>(key('cr-checkbox-dinov3:c0')).value,
            isTrue,
          );
          await tapKey(tester, 'cr-cancel');
        } else {
          await tapKey(tester, 'fp-batch-submit');
          expect(calls.keys, ['search']);
          if (find
              .byKey(const ValueKey('fp-confirm-cross-group'))
              .evaluate()
              .isNotEmpty) {
            await tapKey(tester, 'fp-confirm-cross-group');
          }
          await tapKey(tester, 'fp-confirm-batch');
          expect(calls['apply']!['review_id'], 'fixed-123');
          expect(calls['apply']!['observation_ids'], ['dinov3:a0']);
          expect(tester.element(audit), same(original));
          expect(key('cr-target-dinov3:a0'), findsNothing);
          expect(
            tester.widget<Checkbox>(key('cr-checkbox-dinov3:b0')).value,
            isTrue,
          );
          expect(
            tester.widget<Checkbox>(key('cr-checkbox-dinov3:c0')).value,
            isTrue,
          );
          await tester.tap(
            key('cr-target-dinov3:c0'),
            kind: PointerDeviceKind.mouse,
            buttons: kSecondaryMouseButton,
          );
          await tester.pumpAndSettle();
          await tapKey(tester, 'anomaly-link-single');
          expect(find.textContaining('仅使用右击的这条轨迹'), findsOneWidget);
          expect(find.textContaining('1 个未保护框，涉及 1 个文件'), findsOneWidget);
          await tapKey(tester, 'cr-link-camera-confirm');
          final nextSeeds = calls['search']!['seeds'] as List;
          expect(nextSeeds.map((s) => s['observation_id']), ['dinov3:c0']);
          await tapKey(tester, 'fp-review-cancel');
          await tapKey(tester, 'cr-cancel');
          await tester.tap(find.byTooltip('撤回上一步校验'));
          await tester.pumpAndSettle();
          expect(calls['revert']!['feedback_operation_id'], 'fp:fixed');
        }
        await _finish(tester);
      },
    );
  }

  testWidgets(
    'empty choice in the species field marks selected tracks only after confirmation',
    (tester) async {
      final writes = <Map<String, dynamic>>[];
      final api = scopeClient(writes);
      addTearDown(api.close);
      await pumpScreen(tester, api, foxBurst(), autoGroup: true, burstSize: 3);
      await tapKey(tester, 'quick-review-anomalies');
      await tapKey(tester, 'cr-checkbox-dinov3:horse0');
      Finder key(String s) => find.byKey(ValueKey(s));
      final field = key('cr-species-input');
      await tester.tap(field);
      await tester.pumpAndSettle();
      expect(key('species-option-空'), findsOneWidget);
      await tapKey(tester, 'species-option-空');
      expect(find.text('批量标空（15 框）'), findsOneWidget);
      expect(
        tester.widget<FilledButton>(key('cr-assign-species-button')).onPressed,
        isNull,
      );
      await tester.enterText(field, 'Unknown');
      await tester.pumpAndSettle();
      expect(
        tester.widget<FilledButton>(key('cr-assign-species-button')).onPressed,
        isNull,
      );
      await tester.enterText(field, 'kong');
      await tester.pumpAndSettle();
      expect(key('species-option-空'), findsOneWidget);
      expect(
        tester.widget<FilledButton>(key('cr-assign-species-button')).onPressed,
        isNull,
      );
      await tester.enterText(field, '空');
      await tester.pumpAndSettle();
      await tapKey(tester, 'cr-mark-empty-button');
      expect(writes, isEmpty);
      expect(find.text('确认标空（15 框）'), findsOneWidget);
      await tapKey(tester, 'cr-confirm-submit');
      expect(writes.single['scope'], 'animals');
      expect(writes.single['species_name'], '空');
      expect(
        writes.single['observation_ids'],
        unorderedEquals([for (var i = 0; i < 15; i++) 'dinov3:horse$i']),
      );
      await _finish(tester);
    },
  );

  testWidgets(
    'a failed batch can be retried before labeling another track in the same file',
    (tester) async {
      final writes = <Map<String, dynamic>>[];
      DetectionItem frame({bool edited = false}) => photo(
        'bird.png',
        species: 'Unknown',
        boxes: [
          animal(
            'a',
            edited ? '空' : 'Unknown',
            'event:a:track_1',
            human: edited,
          ),
          animal('b', 'Unknown', 'event:a:track_2'),
        ],
      );
      final api = scopeClient(
        writes,
        reviewResponse: (body) {
          if (writes.length == 1) {
            return http.Response('{"detail":"save failed"}', 500);
          }
          return _jsonResponse({
            'paths': [imagePath],
            'operation_id': body['feedback_operation_id'],
            'count': 1,
            'items': [if (writes.length == 2) _itemJson(frame(edited: true))],
          });
        },
      );
      addTearDown(api.close);
      await pumpScreen(tester, api, [frame()]);
      await tapKey(tester, 'manual-rejection-review');
      Finder key(String value) => find.byKey(ValueKey(value));
      final dialog = tester.element(key('cluster-batch-review-dialog'));
      await tapKey(tester, 'cr-select-all');
      await tapKey(tester, 'cr-checkbox-dinov3:b');
      await tapKey(tester, 'cr-mark-empty-button');
      await tapKey(tester, 'cr-confirm-submit');
      expect(writes.single['observation_ids'], ['dinov3:a']);
      expect(find.textContaining('范围标注失败'), findsOneWidget);
      expect(
        tester.widget<Checkbox>(key('cr-checkbox-dinov3:a')).value,
        isTrue,
      );
      expect(
        tester.widget<Checkbox>(key('cr-checkbox-dinov3:b')).value,
        isFalse,
      );
      await tapKey(tester, 'cr-mark-empty-button');
      await tapKey(tester, 'cr-confirm-submit');
      expect(tester.element(key('cluster-batch-review-dialog')), same(dialog));
      expect(key('cr-target-dinov3:a'), findsNothing);
      expect(writes[1]['species_name'], '空');
      await tapKey(tester, 'cr-checkbox-dinov3:b');
      await assignReviewedSpecies(tester);
      await tapKey(tester, 'cr-confirm-submit');
      expect(writes, hasLength(3));
      expect(writes.last['observation_ids'], ['dinov3:b']);
      expect(writes.last['species_name'], '赤狐');
      expect(
        writes.last['feedback_operation_id'],
        isNot(writes[1]['feedback_operation_id']),
      );
      expect(tester.element(key('cluster-batch-review-dialog')), same(dialog));
      expect(find.text('当前没有待人工审核的异常目标。'), findsOneWidget);
      await tapKey(tester, 'cr-cancel');
      await _finish(tester);
    },
  );

  testWidgets(
    'direct empty ignores checked tracks, stays in the review and supports undo',
    (tester) async {
      final writes = <Map<String, dynamic>>[];
      final reads = <Map<String, dynamic>>[];
      final api = scopeClient(writes, priorityRequests: reads);
      addTearDown(api.close);
      await pumpScreen(
        tester,
        api,
        [
          for (final (i, name) in ['bird.png', 'second.png'].indexed)
            photo(
              name,
              species: 'Unknown',
              boxes: [
                animal('a$i', 'Unknown', 'event:a:track_1'),
                animal('b$i', 'Unknown', 'event:a:track_2'),
              ],
            ),
        ],
        autoGroup: true,
        burstSize: 2,
      );
      await tapKey(tester, 'manual-rejection-review');
      expect(reads.single['tracks'], [
        ['dinov3:a0', 'dinov3:a1'],
        ['dinov3:b0', 'dinov3:b1'],
      ]);
      expect(find.text('疑似空片 1'), findsOneWidget);
      Finder key(String s) => find.byKey(ValueKey(s));
      final dialog = tester.element(key('cluster-batch-review-dialog'));
      await tapKey(tester, 'cr-select-all');
      await tapKey(tester, 'cr-checkbox-dinov3:a0');
      expect(
        tester.widget<Checkbox>(key('cr-checkbox-dinov3:b0')).value,
        isTrue,
      );
      await tapKey(tester, 'cr-target-dinov3:a0');
      await tester.tap(
        key('cr-context-dinov3:a0'),
        kind: PointerDeviceKind.mouse,
        buttons: kSecondaryMouseButton,
      );
      await tester.pumpAndSettle();
      expect(key('anomaly-link-single'), findsOneWidget);
      await tapKey(tester, 'anomaly-empty-single');
      expect(find.text('仅标空当前轨迹'), findsOneWidget);
      expect(find.text('确认标空（2 框）'), findsOneWidget);
      await tester.tap(find.text('返回核对'));
      await tester.pumpAndSettle();
      expect(writes, isEmpty);
      expect(
        tester.widget<Checkbox>(key('cr-checkbox-dinov3:a0')).value,
        isFalse,
      );
      await tester.tap(
        key('cr-target-dinov3:a0'),
        kind: PointerDeviceKind.mouse,
        buttons: kSecondaryMouseButton,
      );
      await tester.pumpAndSettle();
      await tapKey(tester, 'anomaly-empty-single');
      expect(writes, isEmpty);
      await tapKey(tester, 'cr-confirm-submit');
      expect(writes.single['scope'], 'rejected');
      expect(writes.single['species_name'], '空');
      expect(
        writes.single['observation_ids'],
        unorderedEquals(['dinov3:a0', 'dinov3:a1']),
      );
      expect(tester.element(key('cluster-batch-review-dialog')), same(dialog));
      expect(key('cr-target-dinov3:a0'), findsNothing);
      expect(find.text('疑似空片 0'), findsOneWidget);
      expect(
        tester.widget<Checkbox>(key('cr-checkbox-dinov3:b0')).value,
        isTrue,
      );
      await tapKey(tester, 'cr-cancel');
      await tester.tap(find.byTooltip('撤回上一步校验'));
      await tester.pumpAndSettle();
      expect(
        writes.last['feedback_operation_id'],
        writes.first['feedback_operation_id'],
      );
      expect(writes.last['url'], '/api/dino/feedback/revert');
      await _finish(tester);
    },
  );

  for (final empty in [true, false]) {
    testWidgets(
      'three stills outweigh one different 15-frame video track (empty=$empty)',
      (tester) async {
        final requests = <Map<String, dynamic>>[];
        final features = <Map<String, dynamic>>[];
        final api = scopeClient(
          requests,
          featureRequests: features,
          suggestions: {
            'dinov3:horse0': {'species': '赤狐', 'similarity': 0.95},
          },
        );
        addTearDown(api.close);
        await pumpScreen(
          tester,
          api,
          foxBurst(),
          autoGroup: true,
          burstSize: 3,
        );
        expect(
          find.byKey(const ValueKey('manual-rejection-review')),
          findsOneWidget,
        );
        await tapKey(tester, 'quick-review-anomalies');
        final gallery = tester.widget<ClusterBatchReviewDialog>(
          find.byType(ClusterBatchReviewDialog),
        );
        expect(gallery.anomalyReview, isTrue);
        final track = gallery.targets.single;
        expect(track.box.species, '家马');
        expect(track.issues, {'物种不一致'});
        expect(track.linkedTargets, hasLength(15));
        expect(track.primaryTargets.keys, ['赤狐']);
        expect(track.primaryTargets['赤狐']!.primarySupport, '3 文件 · 1 轨迹');
        expect(find.textContaining('相似度 0.950'), findsOneWidget);
        expect(track.suggestedSpecies, '赤狐');
        expect(features.single['queries'].single['references'], {
          '赤狐': ['dinov3:fox0'],
        });
        expect(requests, isEmpty);
        await tapKey(tester, 'cr-checkbox-dinov3:horse0');
        await tapKey(
          tester,
          empty ? 'cr-mark-empty-button' : 'anomaly-assign-赤狐',
        );
        expect(requests, isEmpty);
        await tapKey(tester, 'cr-confirm-submit');
        expect(requests.single['scope'], 'animals');
        expect(requests.single['species_name'], empty ? '空' : '赤狐');
        expect(
          requests.single['observation_ids'],
          unorderedEquals([for (var i = 0; i < 15; i++) 'dinov3:horse$i']),
        );
        expect(find.text('当前没有待人工审核的异常目标。'), findsOneWidget);
        await tapKey(tester, 'cr-cancel');
        await tester.tap(find.byTooltip('撤回上一步校验'));
        await tester.pumpAndSettle();
        expect(
          requests.last['feedback_operation_id'],
          requests.first['feedback_operation_id'],
        );
        expect(requests.last['url'], '/api/dino/feedback/revert');
        await _finish(tester);
      },
    );
  }

  testWidgets(
    'an accepted below-gate track is reviewed even without a rejection',
    (tester) async {
      final requests = <Map<String, dynamic>>[];
      final api = scopeClient(requests);
      addTearDown(api.close);
      await pumpScreen(tester, api, [
        photo(
          'bird.png',
          species: '家羊',
          boxes: [
            animal('reference', '家羊', 'a'),
            const DetectionBox(
              species: '家羊',
              bbox: [0.1, 0.1, 0.5, 0.5],
              observationId: 'dinov3:low-gate',
              trackId: 'b',
              accepted: true,
              confidence: 0.69,
              candidates: [
                {
                  'name': '家羊',
                  'accepted': true,
                  'known_score': -1.6,
                  'threshold': -1.379,
                  'inference_recipe': 'tgef',
                  'source': 'dinov3_ridge_within',
                },
              ],
            ),
          ],
        ),
      ]);
      await tapKey(tester, 'manual-rejection-review');
      final dialog = tester.widget<ClusterBatchReviewDialog>(
        find.byType(ClusterBatchReviewDialog),
      );
      expect(dialog.targets.single.issues, {'低置信度'});
      expect(
        dialog.targets.single.primaryTargets['家羊']!.observationId,
        'dinov3:reference',
      );
      expect(find.textContaining('组内建议'), findsWidgets);
      expect(requests, isEmpty);
      await _finish(tester);
    },
  );

  testWidgets(
    'a balanced three species burst has no forced primary and starts unchecked',
    (tester) async {
      final requests = <Map<String, dynamic>>[];
      final api = scopeClient(requests);
      addTearDown(api.close);
      await pumpScreen(tester, api, [
        photo(
          'bird.png',
          species: '家羊,家牛,家马',
          boxes: [
            for (var i = 0; i < 5; i++) animal('s$i', '家羊', 's$i'),
            for (var i = 0; i < 4; i++) animal('c$i', '家牛', 'c$i'),
            for (var i = 0; i < 3; i++) animal('h$i', '家马', 'h$i'),
          ],
        ),
      ]);
      await tapKey(tester, 'manual-rejection-review');
      final dialog = tester.widget<ClusterBatchReviewDialog>(
        find.byType(ClusterBatchReviewDialog),
      );
      expect(dialog.targets, hasLength(12));
      expect(
        dialog.targets.every(
          (t) => t.primaryTargets.isEmpty && t.suggestedSpecies == null,
        ),
        isTrue,
      );
      expect(find.textContaining('已选 0'), findsWidgets);
      expect(requests, isEmpty);
      await _finish(tester);
    },
  );

  testWidgets(
    'two main species, hidden weak target and rejected targets use independent filters',
    (tester) async {
      final requests = <Map<String, dynamic>>[];
      final api = scopeClient(requests);
      addTearDown(api.close);
      await pumpScreen(tester, api, [
        photo(
          'bird.png',
          species: '家羊,家马,家牛,Unknown',
          boxes: [
            for (var i = 0; i < 30; i++) animal('sheep$i', '家羊', 's$i'),
            for (var i = 0; i < 12; i++) animal('horse$i', '家马', 'h$i'),
            animal('cow', '家牛', 'c'),
            animal('unknown', 'Unknown', 'u'),
            animal('person', '人员', 'p'),
            animal('car', '车辆', 'v'),
            const DetectionBox(
              species: '家羊',
              bbox: [.1, .2, .3, .4],
              accepted: true,
              confidence: 0.1,
              observationId: 'dinov3:weak',
              trackId: 'weak',
            ),
          ],
        ),
      ]);
      await tapKey(tester, 'manual-rejection-review');
      final gallery = tester.widget<ClusterBatchReviewDialog>(
        find.byType(ClusterBatchReviewDialog),
      );
      expect(gallery.targets, hasLength(3));
      final issues = {
        for (final t in gallery.targets) t.observationId: t.issues,
      };
      expect(issues['dinov3:weak'], {'低置信度'});
      expect(issues['dinov3:cow'], {'物种不一致'});
      expect(issues['dinov3:unknown'], {'拒识'});
      for (final t in gallery.targets) {
        expect(t.primaryTargets.keys, unorderedEquals(['家羊', '家马']));
      }
      await tapKey(tester, 'anomaly-filter-物种不一致');
      await tapKey(tester, 'cr-select-all');
      await assignReviewedSpecies(tester);
      await tapKey(tester, 'cr-confirm-submit');
      expect(requests.single['observation_ids'], ['dinov3:cow']);
      expect(requests.single['species_name'], '赤狐');
      await _finish(tester);
    },
  );

  testWidgets(
    'conflicting labels on a single track review together without including human decisions',
    (tester) async {
      final requests = <Map<String, dynamic>>[];
      final api = scopeClient(requests);
      addTearDown(api.close);
      await pumpScreen(
        tester,
        api,
        [
          photo(
            'bird.png',
            species: '家羊',
            boxes: [animal('one', '家羊', 'event:x')],
          ),
          photo(
            'two.png',
            species: '家牛',
            boxes: [animal('two', '家牛', 'event:x')],
          ),
          photo(
            'three.png',
            species: '家羊',
            boxes: [animal('three', '家羊', 'event:x', human: true)],
          ),
        ],
        autoGroup: true,
        burstSize: 3,
      );
      await tapKey(tester, 'manual-rejection-review');
      final gallery = tester.widget<ClusterBatchReviewDialog>(
        find.byType(ClusterBatchReviewDialog),
      );
      expect(gallery.targets.single.issues, contains('轨迹冲突'));
      expect(
        gallery.targets.single.linkedTargets.map((t) => t.observationId),
        unorderedEquals(['dinov3:one', 'dinov3:two']),
      );
      expect(requests, isEmpty);
      await _finish(tester);
    },
  );

  testWidgets(
    'reviewed minority and native people stay out of the anomaly queue',
    (tester) async {
      final api = scopeClient([]);
      addTearDown(api.close);
      await pumpScreen(tester, api, [
        photo(
          'bird.png',
          species: '家羊,家牛,人员',
          boxes: [
            for (var i = 0; i < 9; i++) animal('sheep$i', '家羊', 's$i'),
            animal('cow', '家牛', 'cow', human: true),
            animal('person', '人员', 'person'),
          ],
        ),
      ]);
      expect(
        find.byKey(const ValueKey('manual-rejection-review')),
        findsNothing,
      );
      expect(
        find.byKey(const ValueKey('quick-review-anomalies')),
        findsNothing,
      );
      await _finish(tester);
    },
  );

  testWidgets(
    'manual gallery exposes one crop per track and links only the checked photo track',
    (tester) async {
      final requests = <Map<String, dynamic>>[];
      final api = scopeClient(requests);
      addTearDown(api.close);
      final files = [
        for (var i = 0; i < 3; i++)
          photo(
            i == 0 ? 'bird.png' : 's$i.png',
            species: '家羊,Unknown',
            boxes: [
              animal('known$i', '家羊', 'event:first:track_1'),
              animal('reject$i', 'Unknown', 'event:first:track_2'),
              animal('manual$i', '家羊', 'event:first:track_2', human: true),
            ],
          ),
        DetectionItem(
          filename: 'clip.mov',
          path: '${directory.path}/clip.mov',
          fileType: 'mov',
          dateTaken: '2026-11-10T12:00:02Z',
          species: const ['人员', '家羊', 'Unknown'],
          detectionBoxes: [
            animal('person', '人员', 'v1', frame: 5),
            animal('v3a', 'Unknown', 'event:first:track_2', frame: 5),
            for (var i = 1; i < 35; i++)
              animal(
                'v3-$i',
                'Unknown',
                'event:first:track_2',
                frame: 5 + i * 5,
              ),
          ],
          detectionData: const {
            '物种名称': '人员,家羊,Unknown',
            'sequence_completed': true,
          },
        ),
      ];
      await pumpScreen(tester, api, files, autoGroup: true, burstSize: 3);
      await tapKey(tester, 'manual-rejection-review');
      final gallery = tester.widget<ClusterBatchReviewDialog>(
        find.byType(ClusterBatchReviewDialog),
      );
      expect(gallery.manualReview, isTrue);
      expect(gallery.targets, hasLength(2));
      final video = gallery.targets.singleWhere(
        (t) => t.item.fileType == 'mov',
      );
      expect(video.linkedTargets, hasLength(35));
      expect(
        gallery.targets.singleWhere((t) => t != video).linkedTargets,
        hasLength(3),
      );
      // Right-click a video while both tracks are checked. Paging the preview
      // must still link the whole video track, without including the photos.
      expect(
        find.byKey(const ValueKey('cr-mark-empty-button')),
        findsOneWidget,
      );
      expect(find.byKey(const ValueKey('anomaly-link-empty')), findsNothing);
      expect(
        find.byKey(const ValueKey('anomaly-link-empty-hint')),
        findsNothing,
      );
      final tile = find.byKey(ValueKey('cr-target-${video.observationId}'));
      await tester.tap(tile);
      await tester.pumpAndSettle();
      for (final preview in [false, true]) {
        if (preview) await tapKey(tester, 'track-next');
        final surface = preview
            ? find.byKey(
                ValueKey('cr-context-${video.linkedTargets[1].observationId}'),
              )
            : tile;
        final rect = tester.getRect(surface);
        await tester.tapAt(
          Offset(rect.center.dx, rect.top + rect.height * (preview ? .5 : .21)),
          kind: PointerDeviceKind.mouse,
          buttons: kSecondaryMouseButton,
        );
        await tester.pumpAndSettle();
        await tapKey(tester, 'anomaly-link-single');
        expect(find.textContaining('仅使用右击的这条轨迹'), findsOneWidget);
        expect(find.textContaining('35 个未保护框，涉及 1 个文件'), findsOneWidget);
        await tapKey(tester, 'cr-link-camera-cancel');
      }
      expect(requests, isEmpty);
      await tapKey(tester, 'cr-checkbox-${video.observationId}');
      await tester.enterText(
        find.byKey(const ValueKey('cr-species-input')),
        '家羊',
      );
      await tester.pumpAndSettle();
      await tapKey(tester, 'cr-assign-species-button');
      expect(requests, isEmpty);
      expect(find.textContaining('3 个文件'), findsWidgets);
      await tapKey(tester, 'cr-confirm-submit');
      expect(requests.single['scope'], 'rejected');
      expect(requests.single['species_name'], '家羊');
      expect(
        requests.single['observation_ids'],
        unorderedEquals(['dinov3:reject0', 'dinov3:reject1', 'dinov3:reject2']),
      );
      expect(
        find.byKey(ValueKey('cr-target-${video.observationId}')),
        findsOneWidget,
      );
      expect(
        find.byKey(const ValueKey('cr-target-dinov3:reject0')),
        findsNothing,
      );
      await tapKey(tester, 'cr-cancel');
      await tester.tap(find.byTooltip('撤回上一步校验'));
      await tester.pumpAndSettle();
      expect(
        requests.last['feedback_operation_id'],
        requests.first['feedback_operation_id'],
      );
      expect(requests.last['url'], '/api/dino/feedback/revert');
      await _finish(tester);
    },
  );

  testWidgets(
    'a single photo opens its whole event track within the same camera only',
    (tester) async {
      final requests = <Map<String, dynamic>>[];
      final api = scopeClient(requests);
      addTearDown(api.close);
      const track = 'event:camera-01:track_11';
      final legacy = DetectionBox.fromJson({
        'observation_id': 'dinov3:second',
        'species': 'Unknown',
        'bbox': [0.1, 0.1, 0.5, 0.5],
        'accepted': false,
        'candidates': [
          {'name': 'Unknown', 'track_id': track, 'raw_det_conf': 0.99},
        ],
      });
      await pumpScreen(tester, api, [
        photo(
          'bird.png',
          species: '家羊,Unknown',
          boxes: [
            animal('sheep', '家羊', 'p1'),
            animal('first', 'Unknown', track),
          ],
        ),
        photo('second.png', species: 'Unknown', boxes: [legacy]),
        photo(
          'other-camera/third.png',
          species: 'Unknown',
          boxes: [animal('third', 'Unknown', track)],
        ),
        photo(
          'fourth.png',
          species: 'Unknown',
          boxes: [animal('fourth', 'Unknown', 'event:camera-02:track_11')],
        ),
        photo(
          'fifth.png',
          species: '家羊',
          boxes: [animal('fifth', '家羊', track, human: true)],
        ),
      ]);
      await tapKey(tester, 'quick-complete-species');
      await tapKey(tester, 'open-manual-review');
      final gallery = tester.widget<ClusterBatchReviewDialog>(
        find.byType(ClusterBatchReviewDialog),
      );
      expect(gallery.targets.single.observationId, 'dinov3:second');
      expect(gallery.targets.single.linkedTargets, hasLength(2));
      await assignReviewedSpecies(tester);
      await tapKey(tester, 'cr-confirm-submit');
      expect(
        requests.single['observation_ids'],
        unorderedEquals(['dinov3:first', 'dinov3:second']),
      );
      await _finish(tester);
    },
  );

  testWidgets(
    'confirmation opens the track gallery and leaves untracked boxes separate',
    (tester) async {
      final requests = <Map<String, dynamic>>[];
      final frames = <String>[];
      final api = scopeClient(requests, frameRequests: frames);
      addTearDown(api.close);
      await pumpScreen(tester, api, [
        photo(
          'bird.png',
          species: '家羊,Unknown',
          boxes: [
            animal('sheep', '家羊', 'known'),
            animal('a', 'Unknown', ''),
            animal('b', 'Unknown', ''),
          ],
        ),
      ]);
      await tapKey(tester, 'quick-complete-species');
      await tester.tap(find.byKey(const ValueKey('scope-expand-0')));
      await pumpReviewFrame(tester);
      expect(frames, ['dinov3:a']);
      await tester.tap(find.byTooltip('关闭代表图'));
      await tester.pumpAndSettle();
      await tapKey(tester, 'open-manual-review');
      final gallery = tester.widget<ClusterBatchReviewDialog>(
        find.byType(ClusterBatchReviewDialog),
      );
      expect(gallery.targets, hasLength(2));
      await assignReviewedSpecies(tester);
      expect(requests, isEmpty);
      await tapKey(tester, 'cr-confirm-submit');
      expect(requests.single['scope'], 'rejected');
      expect(requests.single['species_name'], '赤狐');
      expect(
        requests.single['observation_ids'],
        unorderedEquals(['dinov3:a', 'dinov3:b']),
      );
      await _finish(tester);
    },
  );

  testWidgets(
    'burst completion preserves people, groups rejected tracks and undoes once',
    (tester) async {
      final requests = <Map<String, dynamic>>[];
      final api = scopeClient(requests);
      addTearDown(api.close);
      final files = [
        for (var i = 0; i < 3; i++)
          photo(
            i == 0 ? 'bird.png' : 's$i.png',
            species: '家羊,Unknown',
            boxes: [
              animal('known$i', '家羊', 'p1'),
              animal('reject$i', 'Unknown', 'p2'),
            ],
          ),
        DetectionItem(
          filename: 'clip.mov',
          path: '${directory.path}/clip.mov',
          fileType: 'mov',
          dateTaken: '2026-11-10T12:00:02Z',
          species: const ['人员', '家羊', 'Unknown'],
          detectionBoxes: [
            animal('person', '人员', 'v1', frame: 5),
            animal('sheep', '家羊', 'v2', frame: 5),
            animal('v3a', 'Unknown', 'v3', frame: 5),
            animal('v3b', 'Unknown', 'v3', frame: 10),
          ],
          detectionData: const {
            '物种名称': '人员,家羊,Unknown',
            'sequence_completed': true,
          },
        ),
      ];
      await pumpScreen(
        tester,
        api,
        files,
        autoGroup: true,
        burstSize: 3,
        quickMarkSpecies: const ['家羊'],
      );
      expect(find.text('仅拒识 ×2'), findsOneWidget);
      await tester.tap(find.byTooltip('展开分组'));
      await tester.pumpAndSettle();
      expect(find.text('仅拒识 ×1'), findsOneWidget);
      await tapKey(tester, 'quick-complete-species');
      expect(find.textContaining('2 个拒识目标（5 个框）'), findsOneWidget);
      expect(find.text('视频 · 2 帧'), findsOneWidget);
      expect(find.text('照片 · 3 张'), findsOneWidget);
      expect(requests, isEmpty);
      await tapKey(tester, 'scope-confirm');
      expect(requests, hasLength(1));
      final data = requests.first;
      expect(data['url'], '/api/dino/feedback/scoped-review');
      expect(data['scope'], 'complete');
      expect(data['species_name'], '家羊');
      expect(data['observation_ids'], hasLength(10));
      expect(data['previous_species']['dinov3:person'], '人员');
      expect(data['previous_tracks']['dinov3:v3b'], 'v3');
      await tester.tap(find.byTooltip('撤回上一步校验'));
      await tester.pumpAndSettle();
      expect(requests, hasLength(2));
      expect(requests.last['url'], '/api/dino/feedback/revert');
      expect(
        requests.last['feedback_operation_id'],
        data['feedback_operation_id'],
      );
      await _finish(tester);
    },
  );

  testWidgets('selected video box can switch to its own track only', (
    tester,
  ) async {
    installFakeValidationVideoBackend();
    final requests = <Map<String, dynamic>>[];
    final api = scopeClient(requests);
    addTearDown(api.close);
    final clip = DetectionItem(
      filename: 'clip.mov',
      path: '${directory.path}/clip.mov',
      fileType: 'mov',
      dateTaken: '2026-11-10T12:00:02Z',
      species: const ['人员', '家羊', 'Unknown'],
      detectionBoxes: [
        animal('p', '人员', 'v1', frame: 5),
        animal('s', '家羊', 'v2', frame: 5),
        animal('a', 'Unknown', 'v3', frame: 5),
        animal('b', 'Unknown', 'v3', frame: 10),
        animal('c', 'Unknown', 'v4', frame: 10),
      ],
      detectionData: const {
        '物种名称': '人员,家羊,Unknown',
        'sequence_completed': true,
      },
    );
    tester.view.physicalSize = const Size(1280, 900);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    await tester.pumpWidget(
      _screen(
        api,
        directory.path,
        [clip],
        quickMarkSpecies: const ['家羊'],
        quantityButtons: const ['1', '2'],
      ),
    );
    await tester.pump();
    tester
        .widget<DetectionMediaViewer>(find.byType(DetectionMediaViewer))
        .onDetectionBoxSelected!(clip.detectionBoxes[2]);
    await tester.pump();
    expect(find.text('仅此框'), findsOneWidget);
    await tapKey(tester, 'quick-mark-scope');
    await tapKey(tester, 'quick-scope-track');
    await tapKey(tester, 'species-家羊');
    expect(find.text('视频 · 2 帧'), findsOneWidget);
    await tapKey(tester, 'scope-confirm');
    expect(requests.single['scope'], 'track');
    expect(requests.single['observation_ids'], ['dinov3:a', 'dinov3:b']);
    await _finish(tester);
  });

  testWidgets(
    'rejections-only preview allows excluding a target without touching known animals',
    (tester) async {
      final requests = <Map<String, dynamic>>[];
      final api = scopeClient(requests);
      addTearDown(api.close);
      await pumpScreen(
        tester,
        api,
        [
          photo(
            'bird.png',
            boxes: [
              animal('human', '人员', 'p1'),
              animal('sheep', '家羊', 'p2'),
              animal('dog', '家犬', 'p3'),
              animal('x', 'Unknown', 'p4'),
              animal('y', 'Unknown', 'p5'),
            ],
          ),
        ],
        quickMarkSpecies: const ['家羊'],
      );
      expect(
        find.byKey(const ValueKey('quick-complete-species')),
        findsNothing,
      );
      await tapKey(tester, 'species-家羊');
      await tapKey(tester, 'scope-target-1');
      await tapKey(tester, 'scope-confirm');
      expect(requests.single['scope'], 'rejected');
      expect(requests.single['observation_ids'], ['dinov3:x']);
      await _finish(tester);
    },
  );

  testWidgets('animal-only action skips personnel and prior human labels', (
    tester,
  ) async {
    final requests = <Map<String, dynamic>>[];
    final api = scopeClient(requests);
    addTearDown(api.close);
    await pumpScreen(
      tester,
      api,
      [
        photo(
          'bird.png',
          boxes: [
            animal('human', '人员', 'p1'),
            animal('sheep', '家羊', 'p2'),
            animal('dog', '家犬', 'p3', human: true),
            animal('x', 'Unknown', 'p4'),
          ],
        ),
      ],
      quickMarkSpecies: const ['家羊'],
    );
    await tapKey(tester, 'quick-mark-scope');
    await tapKey(tester, 'quick-scope-animals');
    await tapKey(tester, 'species-家羊');
    await tester.tap(find.widgetWithText(TextButton, '取消'));
    await tester.pumpAndSettle();
    expect(requests, isEmpty);
    await tapKey(tester, 'species-家羊');
    await tapKey(tester, 'scope-confirm');
    expect(requests.single['scope'], 'animals');
    expect(requests.single['observation_ids'], ['dinov3:sheep', 'dinov3:x']);
    await _finish(tester);
  });

  testWidgets(
    'manually selected box updates only that box and disables quantities',
    (tester) async {
      final item = photo('bird.png', boxes: twoBoxes('one'));
      final requests = <http.Request>[];
      final api = _feedbackClient(requests: requests, items: [item]);
      addTearDown(api.close);
      final wholeMarks = <(String, String?)>[];
      final batchMarks = <(String, String?, List<String>)>[];

      await pumpScreen(
        tester,
        api,
        [item],
        onMarkItem:
            (
              candidate,
              action, {
              speciesName,
              speciesCount,
              speciesType,
              remark,
            }) async {
              wholeMarks.add((action, speciesName));
              return candidate;
            },
        onMarkItems:
            (
              candidates,
              action, {
              speciesName,
              speciesCount,
              speciesType,
              remark,
            }) async {
              batchMarks.add((
                action,
                speciesName,
                candidates.map((candidate) => candidate.path).toList(),
              ));
              return candidates;
            },
      );

      expect(find.text('全框 ×2'), findsOneWidget);
      expect(find.text('仅此框'), findsNothing);
      await _tapBox(tester, item.detectionBoxes.last.bbox);

      expect(find.text('仅此框'), findsOneWidget);
      expect(_quickButtonEnabled(tester, 'quantity-1'), isFalse);
      expect(_quickButtonEnabled(tester, 'quantity-2'), isFalse);

      await tester.tap(find.byKey(const ValueKey('species-赤狐')));
      await tester.pumpAndSettle();

      expect(requests, hasLength(1));
      expect(requests.single.url.path, '/api/dino/feedback/box');
      final body = jsonDecode(requests.single.body) as Map<String, dynamic>;
      expect(body['file_path'], imagePath);
      expect(body['observation_id'], 'dinov3:one-b');
      expect(body['action'], 'update');
      expect(body['species_name'], '赤狐');
      expect(body.containsKey('bbox'), isFalse);
      expect(wholeMarks, isEmpty);
      expect(batchMarks, isEmpty);
      await _finish(tester);
    },
  );

  testWidgets('empty quick mark targets only the selected box', (tester) async {
    final item = photo('bird.png', boxes: twoBoxes('empty'));
    final requests = <http.Request>[];
    final api = _feedbackClient(requests: requests, items: [item]);
    addTearDown(api.close);
    final wholeMarks = <String>[];
    final batchMarks = <String>[];

    await pumpScreen(
      tester,
      api,
      [item],
      onMarkItem:
          (
            candidate,
            action, {
            speciesName,
            speciesCount,
            speciesType,
            remark,
          }) async {
            wholeMarks.add(action);
            return candidate;
          },
      onMarkItems:
          (
            candidates,
            action, {
            speciesName,
            speciesCount,
            speciesType,
            remark,
          }) async {
            batchMarks.add(action);
            return candidates;
          },
    );

    await _tapBox(tester, item.detectionBoxes.first.bbox);
    expect(find.text('仅此框'), findsOneWidget);
    expect(_quickButtonEnabled(tester, 'quantity-1'), isFalse);
    final empty = find.descendant(
      of: find.byType(QuickMarkPanel),
      matching: find.text('空'),
    );
    expect(empty, findsOneWidget);

    await tester.tap(empty);
    await tester.pumpAndSettle();

    expect(requests, hasLength(1));
    expect(requests.single.url.path, '/api/dino/feedback/box');
    final body = jsonDecode(requests.single.body) as Map<String, dynamic>;
    expect(body['observation_id'], 'dinov3:empty-a');
    expect(body['action'], 'empty');
    expect(body.containsKey('species_name'), isFalse);
    expect(wholeMarks, isEmpty);
    expect(batchMarks, isEmpty);
    await _finish(tester);
  });

  testWidgets(
    'selected collapsed-group box ignores the group until either cancel action',
    (tester) async {
      final secondPath = '${directory.path}/second.png';
      File(imagePath).copySync(secondPath);
      final first = photo('bird.png', boxes: twoBoxes('group-a'));
      final second = photo(
        'second.png',
        boxes: twoBoxes('group-b'),
        dateTaken: '2026-11-10T12:00:01Z',
      );
      final items = [first, second];
      final requests = <http.Request>[];
      final api = _feedbackClient(requests: requests, items: items);
      addTearDown(api.close);
      final wholeMarks = <(String, String?)>[];
      final batchMarks = <(String, String?, List<String>)>[];

      await pumpScreen(
        tester,
        api,
        items,
        autoGroup: true,
        burstSize: 2,
        onMarkItem:
            (
              candidate,
              action, {
              speciesName,
              speciesCount,
              speciesType,
              remark,
            }) async {
              wholeMarks.add((action, speciesName));
              return candidate;
            },
        onMarkItems:
            (
              candidates,
              action, {
              speciesName,
              speciesCount,
              speciesType,
              remark,
            }) async {
              batchMarks.add((
                action,
                speciesName,
                candidates.map((candidate) => candidate.path).toList(),
              ));
              return candidates;
            },
      );

      expect(find.text('逐图计数'), findsOneWidget);
      expect(find.text('仅此框'), findsNothing);
      final viewer = tester.widget<DetectionMediaViewer>(
        find.byType(DetectionMediaViewer),
      );
      final target = viewer.visibleBoxes.first;
      await _tapBox(tester, target.bbox);

      expect(find.text('仅此框'), findsOneWidget);
      expect(_quickButtonEnabled(tester, 'quantity-1'), isFalse);
      await tester.tap(find.byKey(const ValueKey('species-赤狐')));
      await tester.pumpAndSettle();

      expect(requests, hasLength(1));
      expect(requests.single.url.path, '/api/dino/feedback/box');
      final body = jsonDecode(requests.single.body) as Map<String, dynamic>;
      expect(body['observation_id'], target.observationId);
      expect(body['action'], 'update');
      expect(body['species_name'], '赤狐');
      expect(wholeMarks, isEmpty);
      expect(batchMarks, isEmpty);

      await _tapBlank(tester);
      expect(find.text('仅此框'), findsNothing);
      expect(find.text('逐图计数'), findsOneWidget);
      expect(_quickButtonEnabled(tester, 'quantity-1'), isTrue);
      expect(
        tester
            .widget<DetectionMediaViewer>(find.byType(DetectionMediaViewer))
            .selectedObservationId,
        isNull,
      );

      await _tapBox(tester, target.bbox);
      expect(find.text('仅此框'), findsOneWidget);
      await tester.tap(find.text('仅此框'));
      await tester.pumpAndSettle();
      expect(find.text('仅此框'), findsNothing);
      expect(find.text('逐图计数'), findsOneWidget);
      expect(_quickButtonEnabled(tester, 'quantity-1'), isTrue);
      expect(
        tester
            .widget<DetectionMediaViewer>(find.byType(DetectionMediaViewer))
            .selectedObservationId,
        isNull,
      );
      expect(requests, hasLength(1));
      expect(wholeMarks, isEmpty);
      expect(batchMarks, isEmpty);

      await tester.tap(find.byKey(const ValueKey('species-赤狐')));
      await tester.pumpAndSettle();
      expect(batchMarks, hasLength(1));
      expect(batchMarks.single.$1, 'label_all_boxes');
      expect(batchMarks.single.$2, '赤狐');
      expect(batchMarks.single.$3, unorderedEquals([first.path, second.path]));
      expect(wholeMarks, isEmpty);
      expect(requests, hasLength(1));
      await _finish(tester);
    },
  );

  testWidgets(
    'auto-highlighted rejection cluster keeps per-file counting without a manual selection',
    (tester) async {
      const cluster = {
        'cluster_id': 'run:1',
        'candidate_number': 1,
        'run_id': 'run',
        'model_fingerprint': 'encoder:checkpoint',
        'event_count': 5,
        'min_cluster_events': 5,
        'density_verified': true,
        'is_noise': false,
        'status': 'clustered',
      };
      DetectionBox rejectedBox(String id, List<double> bbox) => DetectionBox(
        species: 'Unknown',
        bbox: bbox,
        confidence: 0.31,
        observationId: 'dinov3:$id',
        rejectionCluster: cluster,
        candidates: const [
          {
            'name': 'Unknown',
            'conf': 0.31,
            'accepted': false,
            'source': 'dinov3_ridge_within',
          },
        ],
      );
      List<DetectionBox> rejectedBoxes(String prefix) => [
        rejectedBox('$prefix-a', const [0.05, 0.05, 0.35, 0.35]),
        rejectedBox('$prefix-b', const [0.65, 0.65, 0.95, 0.95]),
      ];

      final secondPath = '${directory.path}/second.png';
      File(imagePath).copySync(secondPath);
      final first = photo(
        'bird.png',
        boxes: rejectedBoxes('cluster-a'),
        species: 'Unknown',
      );
      final second = photo(
        'second.png',
        boxes: rejectedBoxes('cluster-b'),
        species: 'Unknown',
        dateTaken: '2026-11-10T12:00:01Z',
      );
      final requests = <http.Request>[];
      final api = _feedbackClient(requests: requests, items: [first, second]);
      addTearDown(api.close);
      final wholeMarks = <(String, String?)>[];
      final batchMarks = <(String, String?, List<String>)>[];

      await pumpScreen(
        tester,
        api,
        [first, second],
        autoGroup: true,
        burstSize: 2,
        onMarkItem:
            (
              candidate,
              action, {
              speciesName,
              speciesCount,
              speciesType,
              remark,
            }) async {
              wholeMarks.add((action, speciesName));
              return candidate;
            },
        onMarkItems:
            (
              candidates,
              action, {
              speciesName,
              speciesCount,
              speciesType,
              remark,
            }) async {
              batchMarks.add((
                action,
                speciesName,
                candidates.map((candidate) => candidate.path).toList(),
              ));
              return candidates;
            },
      );

      expect(find.text('逐图计数'), findsOneWidget);
      expect(find.text('仅此框'), findsNothing);
      final viewer = tester.widget<DetectionMediaViewer>(
        find.byType(DetectionMediaViewer),
      );
      expect(viewer.selectedObservationId, isNotNull);
      expect(
        viewer.visibleBoxes.map((box) => box.observationId),
        contains(viewer.selectedObservationId),
      );

      await tester.tap(find.byKey(const ValueKey('species-赤狐')));
      await tester.pumpAndSettle();

      expect(requests, isEmpty);
      expect(wholeMarks, isEmpty);
      expect(batchMarks, hasLength(1));
      expect(batchMarks.single.$1, 'label_all_boxes');
      expect(batchMarks.single.$2, '赤狐');
      expect(batchMarks.single.$3, unorderedEquals([first.path, second.path]));
      await _finish(tester);
    },
  );
}

Widget _screen(
  NeriApiClient api,
  String directoryPath,
  List<DetectionItem> items, {
  required List<String> quickMarkSpecies,
  required List<String> quantityButtons,
  bool autoGroup = false,
  int burstSize = 4,
  MarkValidationItem? onMarkItem,
  MarkValidationItems? onMarkItems,
}) => MaterialApp(
  home: Scaffold(
    body: SpeciesValidationScreen(
      apiClient: api,
      inputPath: directoryPath,
      classificationModelPath: 'model.dino',
      items: items,
      rootInputPath: directoryPath,
      rootItems: items,
      exportFormatMode: 'ask',
      loading: false,
      refreshVersion: 0,
      speciesTypes: const {},
      useCombinedConfidence: false,
      minFrameRatio: 0,
      autoGroup: autoGroup,
      collapseGroups: autoGroup,
      autoGroupDetectBurst: false,
      autoGroupBurstSize: burstSize,
      autoGroupGapSeconds: 1800,
      autoSortQuickMarks: false,
      undoSteps: 20,
      quickMarkSpecies: quickMarkSpecies,
      quickMarkRecentHistory: const [],
      quickMarkUsageCounts: const {},
      quantityButtons: quantityButtons,
      exportColumns: const [],
      favoritePhotoPaths: const [],
      favoritePhotoExportMode: favoritePhotoExportAsk,
      emptyPhotoDeleteMode: emptyPhotoDeleteAsk,
      onRefresh: () async {},
      onLoadMetadata: (_) async {},
      onOpenExternal: (_) {},
      onMarkItem:
          onMarkItem ??
          (
            item,
            action, {
            speciesName,
            speciesCount,
            speciesType,
            remark,
          }) async => item,
      onMarkItems:
          onMarkItems ??
          (
            items,
            action, {
            speciesName,
            speciesCount,
            speciesType,
            remark,
          }) async => items,
      onQuickMarkUsed: (_) async {},
      onQuickMarkReverted: (_) async {},
      onRedetectItems: (_, {required confidence}) async {},
      onFavoritePhotoPathsChanged: (_) async {},
      onFavoritePhotoExportModeChanged: (_) async {},
      onExportFormatModeChanged: (_) async {},
      onEmptyPhotoDeleteModeChanged: (_) async {},
      onAutoGroupInferredBurstSizeChanged: (_) {},
    ),
  ),
);

NeriApiClient _feedbackClient({
  required List<http.Request> requests,
  required List<DetectionItem> items,
}) => NeriApiClient(
  httpClient: MockClient((request) async {
    if (!request.url.path.endsWith('/api/dino/feedback/box')) {
      return _jsonResponse({});
    }
    requests.add(request);
    final body = jsonDecode(request.body) as Map<String, dynamic>;
    final original = items.firstWhere(
      (item) => item.path == body['file_path'],
      orElse: () => items.first,
    );
    return _jsonResponse({
      'operation_id': body['feedback_operation_id'],
      'affected_species': const <String>[],
      'item': _itemJson(original),
    });
  }),
);

Map<String, dynamic> _itemJson(DetectionItem item) => {
  'filename': item.filename,
  'path': item.path,
  'file_type': item.fileType,
  if (item.dateTaken != null) 'date_taken': item.dateTaken,
  if (item.modifiedAt != null) 'modified_at': item.modifiedAt,
  if (item.width != null) 'width': item.width,
  if (item.height != null) 'height': item.height,
  'species': item.species,
  if (item.confidence != null) 'confidence': item.confidence,
  'validated': item.validated,
  'detection_data': item.detectionData,
  'detection_boxes': [
    for (final box in item.detectionBoxes)
      {
        'species': box.species,
        'bbox': box.bbox,
        if (box.confidence != null) 'confidence': box.confidence,
        'observation_id': box.observationId,
        if (box.trackId != null) 'track_id': box.trackId,
        if (box.source != null) 'source': box.source,
        if (box.accepted != null) 'accepted': box.accepted,
        if (box.feedbackStatus != null) 'feedback_status': box.feedbackStatus,
        'candidates': box.candidates,
        if (box.rejectionCluster.isNotEmpty)
          'rejection_cluster': box.rejectionCluster,
      },
  ],
};

http.Response _jsonResponse(Map<String, dynamic> json) => http.Response(
  jsonEncode(json),
  200,
  headers: const {'content-type': 'application/json; charset=utf-8'},
);

bool _quickButtonEnabled(WidgetTester tester, String key) {
  final button = find.descendant(
    of: find.byKey(ValueKey(key)),
    matching: find.byType(FilledButton),
  );
  expect(button, findsOneWidget);
  return tester.widget<FilledButton>(button).onPressed != null;
}

Future<void> _tapBox(WidgetTester tester, List<double> bbox) async {
  final image = tester.getRect(find.byType(Image));
  final side = image.size.shortestSide;
  final fitted = Rect.fromCenter(
    center: image.center,
    width: side,
    height: side,
  );
  final position = Offset(
    fitted.left + ((bbox[0] + bbox[2]) / 2) * fitted.width,
    fitted.top + ((bbox[1] + bbox[3]) / 2) * fitted.height,
  );
  await tester.tapAt(position, kind: PointerDeviceKind.mouse);
  await tester.pumpAndSettle();
}

Future<void> _tapBlank(WidgetTester tester) async {
  await tester.tapAt(
    tester.getCenter(find.byType(Image)),
    kind: PointerDeviceKind.mouse,
  );
  await tester.pumpAndSettle();
}

Future<void> _waitForImage(WidgetTester tester) async {
  // Wait for the native file decoder, not just the Image widget. Otherwise
  // Windows can keep the fixture mapped past the end of the fake clock.
  final decoded = find.byWidgetPredicate(
    (w) => w is RawImage && w.image != null,
  );
  for (
    var attempt = 0;
    attempt < 100 && decoded.evaluate().isEmpty;
    attempt++
  ) {
    await tester.runAsync(
      () => Future<void>.delayed(const Duration(milliseconds: 10)),
    );
    await tester.pump();
  }
  expect(find.byType(Image), findsOneWidget);
  expect(decoded, findsOneWidget);
  await tester.pumpAndSettle();
}

Future<void> _finish(WidgetTester tester) async {
  await tester.pump(const Duration(seconds: 5));
  await tester.pumpWidget(const SizedBox.shrink());
  await tester.pump();
}
