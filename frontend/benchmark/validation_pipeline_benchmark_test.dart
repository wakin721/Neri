// Run from frontend:
// flutter test --no-pub benchmark/validation_pipeline_benchmark_test.dart --reporter expanded
import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/models/job.dart';
import 'package:neri_flutter/src/models/rejection_cluster.dart';
import 'package:neri_flutter/src/utils/dino_rejection.dart';
import 'package:neri_flutter/src/utils/result_json_decoder.dart';
import 'package:neri_flutter/src/utils/validation_selection_path_set.dart';

List<Map<String, dynamic>> _resultItems(int count) => [
  for (var index = 0; index < count; index++)
    {
      'filename': '$index.jpg',
      'path': '红外相机/2026-12-22/$index.jpg',
      'file_type': 'jpg',
      'detection_data': {
        'capture_time': '2026-12-22T12:00:00Z',
        'camera': '机位-${index % 32}',
      },
      'detection_boxes': [
        {
          'species': '豹猫',
          'bbox': [0.1, 0.2, 0.3, 0.4],
          'confidence': 0.91,
          'observation_id': 'obs:$index',
        },
      ],
    },
];

double _speedup(int baselineMicros, int optimizedMicros) =>
    optimizedMicros == 0 ? 0 : baselineMicros / optimizedMicros;

void main() {
  test('benchmark large result JSON decoding', () async {
    const itemCount = 16000;
    final bytes = Uint8List.fromList(
      utf8.encode(jsonEncode(_resultItems(itemCount))),
    );
    expect(bytes.length, greaterThan(64 * 1024));

    final syncWatch = Stopwatch()..start();
    final raw = jsonDecode(utf8.decode(bytes)) as List<dynamic>;
    final syncItems = raw
        .whereType<Map<String, dynamic>>()
        .map(DetectionItem.fromJson)
        .toList(growable: false);
    syncWatch.stop();

    var mainLoopTicks = 0;
    final timer = Timer.periodic(const Duration(milliseconds: 1), (_) {
      mainLoopTicks++;
    });
    final asyncWatch = Stopwatch()..start();
    final decoded = await decodeDetectionItems(bytes);
    asyncWatch.stop();
    timer.cancel();

    expect(syncItems, hasLength(itemCount));
    expect(decoded, hasLength(itemCount));
    expect(decoded.last.path, syncItems.last.path);
    stdout.writeln(
      'BENCH json_decode items=$itemCount bytes=${bytes.length} '
      'sync_ms=${syncWatch.elapsedMicroseconds / 1000} '
      'async_ms=${asyncWatch.elapsedMicroseconds / 1000} '
      'main_loop_ticks=$mainLoopTicks',
    );
  });

  test('benchmark repeated persisted rejection cluster reads', () {
    const boxCount = 4000;
    const rounds = 8;
    final rawMaps = <Map<String, dynamic>>[
      for (var index = 0; index < boxCount; index++)
        {
          'cluster_id': 'model:${index % 200}',
          'candidate_number': index % 200,
          'model_fingerprint': 'fm-$index',
          'event_count': 8,
          'min_cluster_events': 5,
          'density_verified': true,
          'status': 'clustered',
          'dominant_prediction': '豹猫',
          'prediction_agreement': 0.96,
        },
    ];
    final boxes = <DetectionBox>[
      for (var index = 0; index < boxCount; index++)
        DetectionBox(
          species: '拒识/Unknown',
          bbox: const [0.1, 0.1, 0.4, 0.4],
          observationId: 'obs:$index',
          rejectionCluster: rawMaps[index],
        ),
    ];
    final items = <DetectionItem>[
      for (var index = 0; index < boxCount; index++)
        DetectionItem(
          filename: '$index.jpg',
          path: '$index.jpg',
          fileType: 'jpg',
          detectionBoxes: [boxes[index]],
        ),
    ];

    final directWatch = Stopwatch()..start();
    var directCount = 0;
    for (var round = 0; round < rounds + 1; round++) {
      for (final rawMap in rawMaps) {
        directCount += RejectionCluster.fromJson(rawMap).number;
      }
    }
    directWatch.stop();

    final cachedWatch = Stopwatch()..start();
    var cachedCount = 0;
    for (var round = 0; round < rounds + 1; round++) {
      for (var index = 0; index < boxCount; index++) {
        cachedCount += persistedRejectionCluster(
          items[index],
          boxes[index],
        )!.number;
      }
    }
    cachedWatch.stop();

    expect(cachedCount, directCount);
    expect(
      persistedRejectionCluster(items.last, boxes.last),
      same(persistedRejectionCluster(items.last, boxes.last)),
    );
    stdout.writeln(
      'BENCH persisted_clusters boxes=$boxCount rounds=${rounds + 1} '
      'direct_ms=${directWatch.elapsedMicroseconds / 1000} '
      'cached_ms=${cachedWatch.elapsedMicroseconds / 1000} '
      'speedup=${_speedup(directWatch.elapsedMicroseconds, cachedWatch.elapsedMicroseconds).toStringAsFixed(2)}',
    );
  });

  test('benchmark selected-group lookup on a large row list', () {
    const groupCount = 5000;
    const rowsPerGroup = 5;
    final signatureByPath = <String, String>{
      for (var group = 0; group < groupCount; group++)
        for (var row = 0; row < rowsPerGroup; row++)
          'group-$group/$row.jpg': 'group-$group',
    };
    final selectedPaths = List<String>.generate(
      groupCount,
      (index) => 'group-$index/0.jpg',
    );
    final selectedSignatures = {
      for (var group = 0; group < groupCount; group++) 'group-$group',
    };

    final baselineWatch = Stopwatch()..start();
    var baselineMatches = 0;
    for (var group = 0; group < groupCount; group++) {
      final signature = 'group-$group';
      if (selectedPaths.any((path) => signatureByPath[path] == signature)) {
        baselineMatches++;
      }
    }
    for (var group = 0; group < groupCount; group++) {
      for (var row = 0; row < rowsPerGroup; row++) {
        if (selectedPaths.contains('group-$group/$row.jpg')) {
          baselineMatches++;
        }
      }
    }
    baselineWatch.stop();

    final indexedWatch = Stopwatch()..start();
    final selection = ValidationSelectionPathSet(
      (path) => signatureByPath[path],
    );
    selection.addAll(selectedPaths);
    var indexedMatches = 0;
    for (var group = 0; group < groupCount; group++) {
      if (selection.hasSelectedGroup('group-$group')) indexedMatches++;
    }
    for (var group = 0; group < groupCount; group++) {
      for (var row = 0; row < rowsPerGroup; row++) {
        if (selection.contains('group-$group/$row.jpg')) indexedMatches++;
      }
    }
    indexedWatch.stop();

    expect(selectedSignatures, hasLength(groupCount));
    expect(indexedMatches, baselineMatches);
    stdout.writeln(
      'BENCH selected_groups rows=${groupCount * rowsPerGroup} '
      'selected=$groupCount '
      'baseline_ms=${baselineWatch.elapsedMicroseconds / 1000} '
      'indexed_ms=${indexedWatch.elapsedMicroseconds / 1000} '
      'speedup=${_speedup(baselineWatch.elapsedMicroseconds, indexedWatch.elapsedMicroseconds).toStringAsFixed(2)}',
    );
  });
}
