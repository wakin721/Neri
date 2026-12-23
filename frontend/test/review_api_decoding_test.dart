import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:neri_flutter/src/api_client.dart';

http.Response _jsonResponse(Object data, {int status = 200}) =>
    http.Response.bytes(
      utf8.encode(jsonEncode(data)),
      status,
      headers: const {'content-type': 'application/json'},
    );

void main() {
  test('large rejection cluster responses remain keyed by observation ID', () async {
    final response = _jsonResponse({
      for (var index = 0; index < 512; index++)
        '检测框:$index': {
          'cluster_id': '模型:簇1',
          'candidate_number': 1,
          'status': 'clustered',
          'density_verified': true,
          'event_count': 8,
          'min_cluster_events': 5,
        },
    });
    expect(response.bodyBytes.length, greaterThan(64 * 1024));
    final client = NeriApiClient(
      httpClient: MockClient((request) async {
        expect(request.method, 'POST');
        expect(request.url.path, '/api/dino/feedback/rejection-clusters');
        expect(jsonDecode(request.body), {
          'classification_model_path': '模型.neri.json',
          'observation_ids': ['检测框:0'],
        });
        return response;
      }),
    );
    addTearDown(client.close);

    final clusters = await client.fetchDinoRejectionClusters('模型.neri.json', [
      '检测框:0',
    ]);
    expect(clusters, hasLength(512));
    expect(clusters['检测框:0']?.id, '模型:簇1');
    expect(clusters['检测框:511']?.isClustered, isTrue);
  });

  test('large false positive responses preserve nested results and job defaults', () async {
    final hits = [
      for (var index = 0; index < 600; index++)
        {
          'path': '机位一/2026-11-14T1200_连续拍摄原始照片_$index.jpg',
          'bbox': [10, 20, 100, 120],
          'observation_id': '原始检测框:$index',
        },
    ];
    final response = _jsonResponse({
      'state': 'done',
      'phase': 'photos',
      'photos_ready': true,
      'photo_count': hits.length,
      'progress': 1.2,
      'result': {'hits': hits},
    });
    expect(response.bodyBytes.length, greaterThan(64 * 1024));
    final client = NeriApiClient(httpClient: MockClient((_) async => response));
    addTearDown(client.close);

    final preview = await client.falsePositiveRequest('review', {});
    expect(preview['result'], {'hits': hits});
    final started = await client.startFalsePositiveSearch({});
    expect(started.jobId, isEmpty);
    final polled = await client.fetchFalsePositiveSearch('job:status');
    expect(polled.jobId, 'job:status');
    final prioritized = await client.prioritizeFalsePositiveSearchPhotos(
      'job:photos',
    );
    expect(prioritized.jobId, 'job:photos');
    for (final job in [started, polled, prioritized]) {
      expect(job.isTerminal, isTrue);
      expect(job.photosReady, isTrue);
      expect(job.photoCount, hits.length);
      expect(job.progress, 1.0);
      expect(job.result, {'hits': hits});
    }
  });

  test('false positive conflicts keep their detail and status code', () async {
    final client = NeriApiClient(
      httpClient: MockClient(
        (_) async => _jsonResponse({'detail': '请刷新结果'}, status: 409),
      ),
    );
    addTearDown(client.close);

    await expectLater(
      client.falsePositiveRequest('apply', {}),
      throwsA(
        isA<ApiException>()
            .having((error) => error.statusCode, 'statusCode', 409)
            .having((error) => error.message, 'message', '请刷新结果'),
      ),
    );
  });
}
