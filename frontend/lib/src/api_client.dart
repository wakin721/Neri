import 'dart:async';
import 'dart:convert';
import 'dart:io' show HttpClient;
import 'dart:typed_data';

import 'package:http/http.dart' as http;
import 'package:http/io_client.dart' show IOClient;

import 'models/dino_explanation.dart';
import 'models/dino_feedback.dart';
import 'models/export_result.dart';
import 'models/job.dart';
import 'models/model_acceleration.dart';
import 'models/model_sync_status.dart';
import 'models/rejection_cluster.dart';
import 'models/settings.dart';
import 'models/video_processing_mode.dart';
import 'privacy/privacy_status.dart';
import 'privacy/training_upload_diagnostics.dart';
import 'utils/result_json_decoder.dart';

export 'models/dino_explanation.dart';
export 'models/dino_feedback.dart';

part 'api_client_core.dart';

class NeriApiClient with _CoreApiRequests {
  factory NeriApiClient({
    http.Client? httpClient,
    String baseUrl = 'http://127.0.0.1:721',
  }) {
    // Retire idle sockets before the local Uvicorn server's 5 s cutoff.
    final client =
        httpClient ??
        IOClient(
          HttpClient()
            ..idleTimeout = const Duration(seconds: 3)
            ..maxConnectionsPerHost = 12,
        );
    return NeriApiClient._(client, baseUrl);
  }

  NeriApiClient._(this._httpClient, this.baseUrl);

  @override
  final http.Client _httpClient;
  @override
  final String baseUrl;
  Future<Map<String, dynamic>>? _tgefAdaptationRequest;
  String? _tgefAdaptationRequestKey;

  Future<void> discardFalsePositiveReview(String id) async {
    await _httpClient.delete(
      _dinoUri(
        '/api/dino/feedback/false-positives/review/${Uri.encodeComponent(id)}',
      ),
    );
  }

  Future<Map<String, dynamic>> falsePositiveRequest(
    String action,
    Map<String, dynamic> body,
  ) async {
    final response = await _httpClient.post(
      _dinoUri('/api/dino/feedback/false-positives/$action'),
      headers: const {'content-type': 'application/json'},
      body: jsonEncode(body),
    );
    if (response.statusCode == 400 || response.statusCode == 409) {
      try {
        final error = jsonDecode(utf8.decode(response.bodyBytes));
        if (error is Map && error['detail'] is String) {
          throw ApiException(
            error['detail'] as String,
            statusCode: response.statusCode,
          );
        }
      } on FormatException {
        // Preserve the standard HTTP error for non-JSON responses.
      }
    }
    _ensureDinoSuccess(response);
    return jsonDecode(utf8.decode(response.bodyBytes)) as Map<String, dynamic>;
  }

  Future<FalsePositiveSearchJob> startFalsePositiveSearch(
    Map<String, dynamic> body,
  ) async {
    final response = await falsePositiveRequest('search', body);
    return FalsePositiveSearchJob.fromJson(response);
  }

  Future<FalsePositiveSearchJob> fetchFalsePositiveSearch(String jobId) async {
    final response = await _httpClient.get(
      _dinoUri(
        '/api/dino/feedback/false-positives/search/${Uri.encodeComponent(jobId)}',
      ),
    );
    _ensureDinoSuccess(response);
    return FalsePositiveSearchJob.fromJson(
      jsonDecode(utf8.decode(response.bodyBytes)) as Map<String, dynamic>,
      fallbackJobId: jobId,
    );
  }

  Future<FalsePositiveSearchJob> prioritizeFalsePositiveSearchPhotos(
    String jobId,
  ) async {
    final response = await _httpClient.post(
      _dinoUri(
        '/api/dino/feedback/false-positives/search/${Uri.encodeComponent(jobId)}/photos',
      ),
    );
    _ensureDinoSuccess(response);
    return FalsePositiveSearchJob.fromJson(
      jsonDecode(utf8.decode(response.bodyBytes)) as Map<String, dynamic>,
      fallbackJobId: jobId,
    );
  }

  Future<void> cancelFalsePositiveSearch(String jobId) async {
    final response = await _httpClient.delete(
      _dinoUri(
        '/api/dino/feedback/false-positives/search/${Uri.encodeComponent(jobId)}',
      ),
    );
    _ensureDinoSuccess(response);
  }

  Future<Map<String, dynamic>> dinoLearning(
    String action,
    String modelPath, {
    String? calibrationPath,
    bool includeSpecies = false,
  }) async {
    final response = await _httpClient.post(
      _dinoUri('/api/dino/learning/$action'),
      headers: const {'content-type': 'application/json'},
      body: jsonEncode({
        'classification_model_path': modelPath,
        if (includeSpecies) 'include_species': true,
        if (calibrationPath != null) 'calibration_path': calibrationPath,
      }),
    );
    if (response.statusCode < 200 || response.statusCode >= 300) {
      String detail = '请求失败 (${response.statusCode})';
      try {
        final data = jsonDecode(response.body) as Map<String, dynamic>;
        detail = data['detail']?.toString() ?? detail;
      } catch (_) {}
      throw http.ClientException(detail);
    }
    return jsonDecode(response.body) as Map<String, dynamic>;
  }

  Future<Map<String, dynamic>> applyDinoTgefAdaptation({
    required String classificationModelPath,
    required bool enabled,
    required List<String> positiveSpecies,
    required List<String> negativeSpecies,
    required String profile,
    required String revision,
    required String source,
  }) {
    final body = <String, dynamic>{
      'classification_model_path': classificationModelPath,
      'enabled': enabled,
      'positive_species': positiveSpecies,
      'negative_species': negativeSpecies,
      'profile': profile,
      'revision': revision,
      'source': source,
    };
    final requestKey = jsonEncode(body);
    final pending = _tgefAdaptationRequest;
    if (pending != null) {
      if (_tgefAdaptationRequestKey == requestKey) return pending;
      return Future<Map<String, dynamic>>.error(
        http.ClientException('TGEF 本地增量正在应用中，请等待完成'),
      );
    }
    late final Future<Map<String, dynamic>> guarded;
    guarded = _sendDinoTgefAdaptation(body).whenComplete(() {
      if (identical(_tgefAdaptationRequest, guarded)) {
        _tgefAdaptationRequest = null;
        _tgefAdaptationRequestKey = null;
      }
    });
    _tgefAdaptationRequest = guarded;
    _tgefAdaptationRequestKey = requestKey;
    return guarded;
  }

  Future<Map<String, dynamic>> _sendDinoTgefAdaptation(
    Map<String, dynamic> body,
  ) async {
    final response = await _httpClient
        .post(
          _dinoUri('/api/dino/learning/tgef-adaptation'),
          headers: const {'content-type': 'application/json'},
          body: jsonEncode(body),
        )
        .timeout(
          const Duration(minutes: 5),
          onTimeout: () => throw TimeoutException('TGEF 本地增量应用超时，请稍后重试'),
        );
    _ensureDinoSuccess(response);
    final decoded = jsonDecode(utf8.decode(response.bodyBytes));
    if (decoded is! Map<String, dynamic>) {
      throw const FormatException('TGEF 本地增量响应格式异常');
    }
    return decoded;
  }

  Future<List<String>> fetchDinoLearningHistoryRoots(String modelPath) async {
    final data = await _postDinoLearningHistory('roots', {
      'classification_model_path': modelPath,
    });
    final rawRoots = data['roots'];
    if (rawRoots is! List) {
      throw const FormatException('历史样本根目录响应格式异常');
    }
    final seen = <String>{};
    final roots = <String>[];
    for (final item in rawRoots) {
      final path = item?.toString().trim() ?? '';
      if (path.isNotEmpty && seen.add(path)) roots.add(path);
    }
    return List<String>.unmodifiable(roots);
  }

  Future<Map<String, dynamic>> scanDinoLearningHistory({
    required String classificationModelPath,
    required List<String> roots,
  }) => _postDinoLearningHistory('scan', {
    'classification_model_path': classificationModelPath,
    'roots': roots,
  });

  Future<Map<String, dynamic>> importDinoLearningHistory({
    required String jobId,
    required List<String> groups,
  }) => _postDinoLearningHistory('import', {'job_id': jobId, 'groups': groups});

  Future<Map<String, dynamic>> fetchDinoLearningHistoryStatus(String jobId) =>
      _postDinoLearningHistory('status', {'job_id': jobId});

  Future<Map<String, dynamic>> cancelDinoLearningHistory(String jobId) =>
      _postDinoLearningHistory('cancel', {'job_id': jobId});

  Future<Map<String, dynamic>> _postDinoLearningHistory(
    String action,
    Map<String, dynamic> body,
  ) async {
    final response = await _httpClient.post(
      _dinoUri('/api/dino/learning/history/$action'),
      headers: const {'content-type': 'application/json'},
      body: jsonEncode(body),
    );
    if (response.statusCode < 200 || response.statusCode >= 300) {
      String detail = '请求失败 (${response.statusCode})';
      try {
        final decoded = jsonDecode(utf8.decode(response.bodyBytes));
        if (decoded is Map) {
          final rawDetail = decoded['detail'];
          if (rawDetail is String && rawDetail.trim().isNotEmpty) {
            detail = rawDetail.trim();
          } else if (rawDetail is Map) {
            final message = rawDetail['message']?.toString().trim();
            if (message != null && message.isNotEmpty) detail = message;
          }
        }
      } catch (_) {
        // Keep the HTTP status fallback for non-JSON error responses.
      }
      throw http.ClientException(detail);
    }
    final decoded = jsonDecode(utf8.decode(response.bodyBytes));
    if (decoded is! Map<String, dynamic>) {
      throw const FormatException('历史样本接口响应格式异常');
    }
    return decoded;
  }

  Uri _dinoUri(String path, [Map<String, String>? query]) =>
      Uri.parse('$baseUrl$path').replace(queryParameters: query);

  Future<ModelSyncStatus> fetchModelSyncStatus() async {
    final abort = Completer<void>();
    final request = http.AbortableRequest(
      'GET',
      _dinoUri('/api/model-sync/status'),
      abortTrigger: abort.future,
    );
    // A stalled status read must not hold up later polls or close the shared
    // client, which may also be saving annotations.
    final response = await _httpClient
        .send(request)
        .then(http.Response.fromStream)
        .timeout(
          const Duration(seconds: 5),
          onTimeout: () {
            abort.complete();
            throw TimeoutException('读取模型同步状态超时');
          },
        );
    _ensureDinoSuccess(response);
    try {
      return ModelSyncStatus.fromJson(
        jsonDecode(response.body) as Map<String, dynamic>,
      );
    } on TypeError {
      throw const FormatException('模型同步状态格式异常');
    }
  }

  Future<ModelSyncStatus> runModelSync() async {
    final response = await _httpClient.post(_dinoUri('/api/model-sync/run'));
    _ensureDinoSuccess(response);
    return ModelSyncStatus.fromJson(
      jsonDecode(response.body) as Map<String, dynamic>,
    );
  }

  Future<DinoComponentStatus> fetchDinoComponentStatus() async {
    final response = await _httpClient.get(
      _dinoUri('/api/environment/dinov3-status'),
    );
    _ensureDinoSuccess(response);
    return DinoComponentStatus.fromJson(
      jsonDecode(response.body) as Map<String, dynamic>,
    );
  }

  Future<({bool available, int downloadBytes, String runtime})> checkDinoUpdate(
    String runtimeChoice,
  ) async {
    final response = await _httpClient
        .get(
          _dinoUri('/api/environment/dinov3-update', {
            'runtime_choice': runtimeChoice,
          }),
        )
        .timeout(const Duration(seconds: 45));
    _ensureDinoSuccess(response);
    final data = jsonDecode(response.body) as Map<String, dynamic>;
    return (
      available: data['available'] as bool,
      downloadBytes: data['download_bytes'] as int,
      runtime: data['runtime'] as String,
    );
  }

  Future<MaintenanceStartResponse> installDinoV3({
    required String envChoice,
    String packageSource = 'auto',
    String runtimeChoice = 'auto',
    String? acceleration,
    bool repairOnly = false,
  }) async {
    final normalizedRuntimeChoice = switch (runtimeChoice
        .trim()
        .toLowerCase()) {
      'cpu' => 'cpu',
      'gpu' => 'gpu',
      _ => 'auto',
    };
    final response = await _httpClient.post(
      _dinoUri('/api/environment/install-dinov3'),
      headers: const {'content-type': 'application/json'},
      body: jsonEncode({
        'env_choice': envChoice,
        'package_source': packageSource,
        'runtime_choice': normalizedRuntimeChoice,
        if (acceleration != null) 'acceleration': acceleration,
        if (repairOnly) 'repair_only': true,
      }),
    );
    _ensureDinoSuccess(response);
    return MaintenanceStartResponse.fromJson(
      jsonDecode(response.body) as Map<String, dynamic>,
    );
  }

  Future<MaintenanceStartResponse> removeDinoV3() async {
    final response = await _httpClient.post(
      _dinoUri('/api/environment/remove-dinov3'),
    );
    _ensureDinoSuccess(response);
    return MaintenanceStartResponse.fromJson(
      jsonDecode(response.body) as Map<String, dynamic>,
    );
  }

  @override
  Future<DinoBoxFeedbackResult> markDinoBoxFeedback({
    required String inputPath,
    required String filePath,
    String? classificationModelPath,
    required String observationId,
    required String action,
    String? speciesName,
    List<double>? bbox,
    List<double>? previousBbox,
    required String feedbackOperationId,
  }) async {
    final response = await _httpClient.post(
      _dinoUri('/api/dino/feedback/box'),
      headers: const {'content-type': 'application/json'},
      body: jsonEncode({
        'input_path': inputPath,
        'file_path': filePath,
        if (classificationModelPath != null &&
            classificationModelPath.trim().isNotEmpty)
          'classification_model_path': classificationModelPath.trim(),
        'observation_id': observationId,
        'action': action,
        if (bbox != null) 'bbox': bbox,
        if (previousBbox != null) 'previous_bbox': previousBbox,
        if (speciesName != null && speciesName.trim().isNotEmpty)
          'species_name': speciesName.trim(),
        'feedback_operation_id': feedbackOperationId,
      }),
    );
    if (response.statusCode < 200 || response.statusCode >= 300) {
      final detail = _feedbackErrorDetail(response);
      if (detail != null) {
        throw ApiException(detail, statusCode: response.statusCode);
      }
    }
    _ensureDinoSuccess(response);
    return DinoBoxFeedbackResult.fromJson(
      jsonDecode(utf8.decode(response.bodyBytes)) as Map<String, dynamic>,
    );
  }

  String? _feedbackErrorDetail(http.Response response) {
    try {
      final decoded = jsonDecode(utf8.decode(response.bodyBytes));
      if (decoded is Map) {
        final detail = decoded['detail'];
        if (detail is String && detail.trim().isNotEmpty) {
          return detail.trim();
        }
        if (detail is Map) {
          final message = detail['message'];
          if (message is String && message.trim().isNotEmpty) {
            return message.trim();
          }
        }
      }
    } catch (_) {}
    return null;
  }

  @override
  Future<DinoFeatureExplanation> fetchDinoFeatureExplanation(
    String classificationModelPath,
    String observationId,
  ) async {
    final response = await _httpClient.get(
      _dinoUri(
        '/api/dino/feedback/observations/${Uri.encodeComponent(observationId)}/explain',
        {'classification_model_path': classificationModelPath},
      ),
    );
    _ensureDinoSuccess(response);
    return DinoFeatureExplanation.fromJson(
      jsonDecode(response.body) as Map<String, dynamic>,
    );
  }

  @override
  Future<Uint8List> fetchDinoObservationExample(
    String classificationModelPath,
    String observationId,
  ) async {
    final response = await _httpClient.get(
      _dinoUri(
        '/api/dino/feedback/observations/${Uri.encodeComponent(observationId)}/example',
        {'classification_model_path': classificationModelPath},
      ),
    );
    _ensureDinoSuccess(response);
    return response.bodyBytes;
  }

  @override
  Future<DinoFeedbackRevertResult> revertDinoFeedback({
    String? classificationModelPath,
    required String feedbackOperationId,
  }) async {
    final response = await _httpClient.post(
      _dinoUri('/api/dino/feedback/revert'),
      headers: const {'content-type': 'application/json'},
      body: jsonEncode({
        if (classificationModelPath != null &&
            classificationModelPath.trim().isNotEmpty)
          'classification_model_path': classificationModelPath.trim(),
        'feedback_operation_id': feedbackOperationId,
      }),
    );
    _ensureDinoSuccess(response);
    return DinoFeedbackRevertResult.fromJson(
      jsonDecode(response.body) as Map<String, dynamic>,
    );
  }

  @override
  Future<DetectionItem> markValidationItem({
    required String inputPath,
    required String filePath,
    required String action,
    String? speciesName,
    String? speciesCount,
    String? speciesType,
    String? remark,
    String? classificationModelPath,
    String? feedbackOperationId,
    Map<String, double>? confidenceSettings,
    double minFrameRatio = 0,
  }) async {
    final updated = await super.markValidationItem(
      inputPath: inputPath,
      filePath: filePath,
      action: action,
      speciesName: speciesName,
      speciesCount: speciesCount,
      speciesType: speciesType,
      remark: remark,
      classificationModelPath: classificationModelPath,
      feedbackOperationId: feedbackOperationId,
      confidenceSettings: confidenceSettings,
      minFrameRatio: minFrameRatio,
    );
    return updated;
  }

  void _ensureDinoSuccess(http.Response response) {
    if (response.statusCode >= 200 && response.statusCode < 300) return;
    var message = 'Neri API 请求失败 (${response.statusCode})';
    try {
      final decoded = jsonDecode(response.body);
      if (decoded is Map<String, dynamic>) {
        final detail = decoded['detail'];
        if (detail is String && detail.trim().isNotEmpty) {
          message = '$message：${detail.trim()}';
        } else if (detail is Map<String, dynamic>) {
          final detailMessage = detail['message']?.toString().trim() ?? '';
          if (detailMessage.isNotEmpty) {
            message = '$message：$detailMessage';
          }
        } else if (detail is List && detail.isNotEmpty) {
          final details = detail
              .map(
                (item) => item is Map
                    ? (item['msg'] ?? item['message'] ?? item).toString()
                    : item.toString(),
              )
              .map((item) => item.trim())
              .where((item) => item.isNotEmpty)
              .join('；');
          if (details.isNotEmpty) message = '$message：$details';
        }
      }
    } catch (_) {
      // Keep the status-only message when the backend did not return JSON.
    }
    throw http.ClientException(message, response.request?.url);
  }
}

class FalsePositiveSearchJob {
  const FalsePositiveSearchJob({
    required this.jobId,
    required this.state,
    required this.phase,
    required this.completed,
    required this.total,
    required this.progress,
    required this.photosReady,
    required this.photoCount,
    this.error,
    this.result,
  });

  factory FalsePositiveSearchJob.fromJson(
    Map<String, dynamic> json, {
    String fallbackJobId = '',
  }) {
    final rawState = json['state']?.toString().trim() ?? '';
    final state = switch (rawState) {
      'running' || 'done' || 'cancelled' || 'error' => rawState,
      _ => 'error',
    };
    final rawCompleted = json['completed'];
    final rawTotal = json['total'];
    final rawProgress = json['progress'];
    final rawPhotoCount = json['photo_count'];
    final rawProgressValue = rawProgress is num ? rawProgress.toDouble() : 0.0;
    final progress = rawProgressValue.isFinite
        ? rawProgressValue.clamp(0.0, 1.0).toDouble()
        : 0.0;
    final rawResult = json['result'];
    final result = rawResult is Map<String, dynamic>
        ? rawResult
        : rawResult is Map
        ? Map<String, dynamic>.from(rawResult)
        : null;
    final rawError = json['error'];
    final error = rawError?.toString();
    return FalsePositiveSearchJob(
      jobId: json['job_id']?.toString() ?? fallbackJobId,
      state: state,
      phase: json['phase']?.toString() ?? '',
      completed: rawCompleted is num ? rawCompleted.toInt() : 0,
      total: rawTotal is num ? rawTotal.toInt() : 0,
      progress: progress,
      photosReady: json['photos_ready'] == true,
      photoCount: rawPhotoCount is num ? rawPhotoCount.toInt() : 0,
      error: error,
      result: result,
    );
  }

  final String jobId;
  final String state;
  final String phase;
  final int completed;
  final int total;
  final double progress;
  final bool photosReady;
  final int photoCount;
  final String? error;
  final Map<String, dynamic>? result;

  bool get isTerminal => state != 'running';
}

class DinoComponentStatus {
  const DinoComponentStatus({
    required this.installed,
    required this.healthy,
    required this.architecture,
    required this.componentVersion,
    required this.displayName,
    required this.message,
    this.classCount,
    this.featureDim,
    this.manifest,
    this.encoderBackend,
    this.runtimeChoice,
    this.resolvedRuntimeChoice,
  });

  factory DinoComponentStatus.fromJson(Map<String, dynamic> json) {
    return DinoComponentStatus(
      installed: json['installed'] as bool? ?? false,
      healthy: json['healthy'] as bool? ?? false,
      architecture: json['architecture'] as String? ?? 'DINOv3 ViT-B/16',
      componentVersion: (json['component_version'] as num?)?.toInt() ?? 1,
      displayName: json['display_name'] as String? ?? '联合模型',
      classCount: (json['class_count'] as num?)?.toInt(),
      featureDim: (json['feature_dim'] as num?)?.toInt(),
      manifest: json['manifest'] as String?,
      encoderBackend: _normalizedOptionalStatusText(json['encoder_backend']),
      runtimeChoice: _normalizedOptionalStatusText(json['runtime_choice']),
      resolvedRuntimeChoice: _normalizedOptionalStatusText(
        json['resolved_runtime_choice'],
      ),
      message: json['message'] as String? ?? '',
    );
  }

  final bool installed;
  final bool healthy;
  final String architecture;
  final int componentVersion;
  final String displayName;
  final int? classCount;
  final int? featureDim;
  final String? manifest;
  final String? encoderBackend;
  final String? runtimeChoice;
  final String? resolvedRuntimeChoice;
  final String message;
}

String? _normalizedOptionalStatusText(dynamic value) {
  if (value is! String) return null;
  final trimmed = value.trim();
  return trimmed.isEmpty ? null : trimmed;
}
