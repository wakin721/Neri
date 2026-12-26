import 'job.dart';

class RejectionCluster {
  const RejectionCluster({
    required this.id,
    required this.number,
    required this.modelFingerprint,
    required this.eventCount,
    required this.minClusterEvents,
    required this.densityVerified,
    this.isNoiseFlag = false,
    this.status = '',
    this.runId = '',
    this.reviewUnit = '',
    this.representativeRank = 0,
    this.centerSimilarity,
    this.membershipStrength,
    this.internalCompactness,
    this.dominantPrediction = '',
    this.predictionAgreement,
  });

  factory RejectionCluster.fromJson(Map<String, dynamic> json) {
    final status = json['status']?.toString().trim() ?? '';
    final isNoiseFlag = json['is_noise'] == true;
    final densityVerified = json['density_verified'] == true && !isNoiseFlag;
    return RejectionCluster(
      id: json['cluster_id']?.toString() ?? '',
      number: (json['candidate_number'] as num?)?.toInt() ?? 0,
      modelFingerprint: json['model_fingerprint']?.toString() ?? '',
      eventCount: (json['event_count'] as num?)?.toInt() ?? 0,
      minClusterEvents: (json['min_cluster_events'] as num?)?.toInt() ?? 5,
      densityVerified: densityVerified,
      isNoiseFlag: isNoiseFlag,
      status: status,
      runId: json['run_id']?.toString() ?? '',
      reviewUnit: json['review_unit']?.toString() ?? '',
      representativeRank: (json['representative_rank'] as num?)?.toInt() ?? 0,
      centerSimilarity: _finiteDouble(
        json['center_similarity'] ?? json['centroid_similarity'],
      ),
      membershipStrength: _finiteDouble(json['membership_strength']),
      internalCompactness: _finiteDouble(json['internal_compactness']),
      dominantPrediction: json['dominant_prediction']?.toString().trim() ?? '',
      predictionAgreement: _finiteDouble(json['prediction_agreement']),
    );
  }

  final String id;
  final int number;
  final String modelFingerprint;
  final int eventCount;
  final int minClusterEvents;
  final bool densityVerified;
  final bool isNoiseFlag;
  final String status;
  final String runId;
  final String reviewUnit;
  final int representativeRank;
  final double? centerSimilarity;
  final double? membershipStrength;
  final double? internalCompactness;
  final String dominantPrediction;
  final double? predictionAgreement;

  bool get isFailed => status == 'failed';
  bool get isClustered => !isFailed && !isNoise && number > 0 && id.isNotEmpty;
  bool get isNoise {
    if (isFailed) return false;
    if (status == 'noise') return true;
    if (status == 'clustered') {
      return isNoiseFlag || !densityVerified || number <= 0;
    }
    return isNoiseFlag || eventCount < minClusterEvents || !densityVerified;
  }
}

double? _finiteDouble(Object? value) {
  final parsed = value is num
      ? value.toDouble()
      : double.tryParse(value?.toString() ?? '');
  return parsed != null && parsed.isFinite ? parsed : null;
}

int? _positiveInt(Object? value) {
  if (value is num) {
    if (!value.isFinite || value <= 0 || value != value.truncate()) return null;
    return value.toInt();
  }
  final parsed = int.tryParse(value?.toString().trim() ?? '');
  return parsed != null && parsed > 0 ? parsed : null;
}

class ClusterLearningResult {
  ClusterLearningResult.fromJson(Map<String, dynamic> json)
    : operationId = json['operation_id'] as String,
      featureEvents = (json['feature_events'] as num).toInt(),
      learning = json['learning'] as Map<String, dynamic>,
      items = (json['items'] as List)
          .map((item) => DetectionItem.fromJson(item as Map<String, dynamic>))
          .toList();

  final String operationId;
  final int featureEvents;
  final Map<String, dynamic> learning;
  final List<DetectionItem> items;
}

class SimilarRejectionHit {
  const SimilarRejectionHit({
    required this.observationId,
    required this.filePath,
    required this.filename,
    required this.camera,
    required this.bbox,
    this.frameIndex,
    this.timestamp,
    this.clusterId = '',
    this.clusterNumber = 0,
    this.isNoise = false,
    this.trackId = '',
    this.bestKnownSpecies = '',
    this.confidence,
    required this.similarity,
    required this.rawSimilarity,
    required this.role,
  });

  factory SimilarRejectionHit.fromJson(Map<String, dynamic> json) {
    final bboxRaw = json['bbox'];
    final bbox = bboxRaw is List
        ? bboxRaw
              .whereType<num>()
              .map((value) => value.toDouble())
              .toList(growable: false)
        : const <double>[];
    return SimilarRejectionHit(
      observationId: json['observation_id']?.toString() ?? '',
      filePath: json['file_path']?.toString() ?? '',
      filename: json['filename']?.toString() ?? '',
      camera: json['camera']?.toString() ?? '',
      bbox: bbox,
      frameIndex: (json['frame_index'] as num?)?.toInt(),
      timestamp: _finiteDouble(json['timestamp']),
      clusterId: json['cluster_id']?.toString() ?? '',
      clusterNumber: (json['cluster_number'] as num?)?.toInt() ?? 0,
      isNoise: json['is_noise'] == true,
      trackId: json['track_id']?.toString() ?? '',
      bestKnownSpecies: json['best_known_species']?.toString() ?? '',
      confidence: _finiteDouble(json['confidence']),
      similarity: _finiteDouble(json['similarity']) ?? 0.0,
      rawSimilarity: _finiteDouble(json['raw_similarity']) ?? 0.0,
      role: json['role']?.toString() ?? 'candidate',
    );
  }

  final String observationId;
  final String filePath;
  final String filename;
  final String camera;
  final List<double> bbox;
  final int? frameIndex;
  final double? timestamp;
  final String clusterId;
  final int clusterNumber;
  final bool isNoise;
  final String trackId;
  final String bestKnownSpecies;
  final double? confidence;
  final double similarity;
  final double rawSimilarity;
  final String role;

  bool get isPositive => role == 'positive';
  bool get isFailedCluster =>
      !isNoise && clusterNumber <= 0 && clusterId.endsWith(':failed');
  String get badgeLabel {
    if (isNoise) return '噪声';
    if (clusterNumber > 0) return '簇$clusterNumber';
    return isFailedCluster ? '聚类失败' : '未聚类';
  }
}

class SimilarSearchProgress {
  SimilarSearchProgress.fromJson(Map<String, dynamic> json)
    : phase = json['phase']?.toString().trim() ?? '',
      unit = json['unit']?.toString().trim() ?? '',
      completed = _positiveInt(json['completed']) ?? 0,
      total = _positiveInt(json['total']) ?? 0,
      progress = _finiteDouble(json['progress'])?.clamp(0.0, 1.0).toDouble();

  final String phase;
  final String unit;
  final int completed;
  final int total;
  final double? progress;
}

class SimilarRejectionSearchResult {
  const SimilarRejectionSearchResult({
    required this.items,
    required this.indexedCount,
    required this.missingFeatureCount,
    required this.positiveCount,
    required this.negativeCount,
    required this.queryMs,
    this.buildMs = 0.0,
    this.featureSpace,
    this.featureDimension,
    this.featureSpaceVersion = 0,
    this.incompatibleFeatureCount = 0,
    this.skippedDatabaseCount = 0,
    this.skippedDirectoryCount = 0,
  });

  factory SimilarRejectionSearchResult.fromJson(Map<String, dynamic> json) {
    final rawItems = json['items'] as List<dynamic>? ?? const <dynamic>[];
    final space = json['feature_space']?.toString().trim();
    return SimilarRejectionSearchResult(
      items: rawItems
          .whereType<Map>()
          .map(
            (item) =>
                SimilarRejectionHit.fromJson(Map<String, dynamic>.from(item)),
          )
          .toList(growable: false),
      indexedCount: (json['indexed_count'] as num?)?.toInt() ?? 0,
      missingFeatureCount:
          (json['missing_feature_count'] as num?)?.toInt() ?? 0,
      positiveCount: (json['positive_count'] as num?)?.toInt() ?? 0,
      negativeCount: (json['negative_count'] as num?)?.toInt() ?? 0,
      queryMs: _finiteDouble(json['query_ms']) ?? 0.0,
      buildMs: _finiteDouble(json['build_ms']) ?? 0.0,
      featureSpace: space == null || space.isEmpty ? null : space,
      featureDimension: _positiveInt(json['feature_dimension']),
      featureSpaceVersion:
          (json['feature_space_version'] as num?)?.toInt() ?? 0,
      incompatibleFeatureCount:
          (json['incompatible_feature_count'] as num?)?.toInt() ?? 0,
      skippedDatabaseCount:
          (json['skipped_database_count'] as num?)?.toInt() ?? 0,
      skippedDirectoryCount:
          (json['skipped_directory_count'] as num?)?.toInt() ?? 0,
    );
  }

  final List<SimilarRejectionHit> items;
  final int indexedCount;
  final int missingFeatureCount;
  final int positiveCount;
  final int negativeCount;
  final double queryMs;
  final double buildMs;
  final String? featureSpace;
  final int? featureDimension;
  final int featureSpaceVersion;
  final int incompatibleFeatureCount;
  final int skippedDatabaseCount;
  final int skippedDirectoryCount;
}
