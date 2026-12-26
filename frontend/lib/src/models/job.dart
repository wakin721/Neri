class DetectionBox {
  const DetectionBox({
    required this.species,
    required this.bbox,
    this.confidence,
    this.frameIndex,
    this.timestamp,
    this.trackId,
    this.observationId,
    this.registryId,
    this.predictedSpecies,
    this.feedbackStatus,
    this.photoBoxNumber,
    this.falsePositive = const {},
    this.falsePositiveProtected = false,
    this.labelSource,
    this.sequencePending,
    this.accepted,
    this.source,
    this.rejectionCluster = const <String, dynamic>{},
    this.candidates = const <Map<String, dynamic>>[],
  });

  factory DetectionBox.fromJson(
    Map<String, dynamic> json, {
    int? photoBoxNumber,
  }) {
    final rawBbox = json['bbox'] as List<dynamic>? ?? const <dynamic>[];
    // Older records can carry the saved track on the primary candidate only.
    final candidates = json['candidates'];
    final first = candidates is List ? candidates.firstOrNull : null;
    return DetectionBox(
      species: json['species'] as String? ?? 'Unknown',
      confidence: (json['confidence'] as num?)?.toDouble(),
      frameIndex: _intFromJson(json['frame_index']),
      timestamp: _doubleFromJson(json['timestamp']),
      trackId:
          _stringFromJson(json['track_id'] ?? json['trackId']) ??
          (first is Map
              ? _stringFromJson(first['track_id'] ?? first['trackId'])
              : null),
      observationId:
          _stringFromJson(json['observation_id']) ??
          _stringFromJson(json['edit_id']),
      registryId: _intFromJson(json['registry_id']),
      predictedSpecies: _stringFromJson(json['predicted_species']),
      feedbackStatus: _stringFromJson(json['feedback_status']),
      falsePositive:
          json['false_positive'] as Map<String, dynamic>? ?? const {},
      falsePositiveProtected: json['false_positive_protected'] == true,
      labelSource: _stringFromJson(json['label_source']),
      sequencePending: json['sequence_pending'] is bool
          ? json['sequence_pending'] as bool
          : null,
      accepted: json['accepted'] is bool ? json['accepted'] as bool : null,
      source: _stringFromJson(json['source']),
      photoBoxNumber: json['frame_index'] == null && json['timestamp'] == null
          ? photoBoxNumber
          : null,
      rejectionCluster: json['rejection_cluster'] is Map
          ? Map<String, dynamic>.from(json['rejection_cluster'] as Map)
          : const <String, dynamic>{},
      bbox: rawBbox
          .map(
            (item) => item is num
                ? item.toDouble()
                : double.tryParse(item.toString()),
          )
          .whereType<double>()
          .toList(),
      candidates: (json['candidates'] as List<dynamic>? ?? const <dynamic>[])
          .whereType<Map<String, dynamic>>()
          .toList(),
    );
  }

  final String species;
  final double? confidence;
  final int? frameIndex;
  final double? timestamp;
  final String? trackId;
  final String? observationId;
  final int? registryId;
  final String? predictedSpecies;
  final String? feedbackStatus;
  final Map<String, dynamic> falsePositive;
  final bool falsePositiveProtected;
  final String? labelSource;
  final bool? sequencePending;
  final bool? accepted;
  final String? source;
  bool get isSuspect => !hasHumanLabel && falsePositive.isNotEmpty;
  bool get autoExcluded =>
      isSuspect &&
      falsePositive['level'] == 'high' &&
      falsePositive['exclude'] == true;
  String get reviewLabel =>
      '疑似固定误检 ${falsePositive['number'] ?? ''} · ${autoExcluded ? '导出排除' : '待复核'}';
  // Keep photo overlays aligned with the score list after hiding false positives.
  final int? photoBoxNumber;
  bool get hasHumanLabel =>
      feedbackStatus == 'confirmed' || feedbackStatus == 'image_label';
  final Map<String, dynamic> rejectionCluster;

  DetectionBox withRejectionCluster(
    Map<String, dynamic> metadata, {
    String? observationId,
  }) => DetectionBox(
    species: species,
    bbox: bbox,
    confidence: confidence,
    frameIndex: frameIndex,
    timestamp: timestamp,
    trackId: trackId,
    observationId: observationId ?? this.observationId,
    registryId: registryId,
    predictedSpecies: predictedSpecies,
    feedbackStatus: feedbackStatus,
    photoBoxNumber: photoBoxNumber,
    falsePositive: falsePositive,
    falsePositiveProtected: falsePositiveProtected,
    labelSource: labelSource,
    sequencePending: sequencePending,
    accepted: accepted,
    source: source,
    candidates: candidates,
    rejectionCluster: metadata,
  );

  DetectionBox withFalsePositive(Map<String, dynamic> marker) => DetectionBox(
    species: species,
    bbox: bbox,
    confidence: confidence,
    frameIndex: frameIndex,
    timestamp: timestamp,
    trackId: trackId,
    observationId: observationId,
    registryId: registryId,
    predictedSpecies: predictedSpecies,
    feedbackStatus: feedbackStatus,
    photoBoxNumber: photoBoxNumber,
    falsePositive: marker,
    falsePositiveProtected: falsePositiveProtected,
    labelSource: labelSource,
    sequencePending: sequencePending,
    accepted: accepted,
    source: source,
    rejectionCluster: rejectionCluster,
    candidates: candidates,
  );

  final List<double> bbox;
  final List<Map<String, dynamic>> candidates;

  static int? _intFromJson(Object? value) {
    if (value is int) return value;
    if (value is num) return value.round();
    return int.tryParse(value?.toString() ?? '');
  }

  static double? _doubleFromJson(Object? value) {
    if (value is num) return value.toDouble();
    return double.tryParse(value?.toString() ?? '');
  }

  static String? _stringFromJson(Object? value) {
    final text = value?.toString().trim();
    return text == null || text.isEmpty ? null : text;
  }
}

typedef MediaGroupingTime = ({
  String? dateTaken,
  String? timeTaken,
  String? modifiedAt,
});

class DetectionItem {
  const DetectionItem({
    required this.filename,
    required this.path,
    required this.fileType,
    this.dateTaken,
    this.modifiedAt,
    this.width,
    this.height,
    this.sizeBytes,
    this.species = const <String>[],
    this.confidence,
    this.detectionBoxes = const <DetectionBox>[],
    this.detectionData = const <String, dynamic>{},
    this.error,
    this.validated,
    this.reviewStatus,
    this.previewGroupingTime,
    this.isCachedPreview = false,
  });

  factory DetectionItem.fromJson(Map<String, dynamic> json) {
    return DetectionItem(
      filename: json['filename'] as String? ?? '',
      path: json['path'] as String? ?? '',
      fileType: json['file_type'] as String? ?? '',
      dateTaken: json['date_taken'] as String?,
      modifiedAt: json['modified_at'] as String?,
      width: json['width'] as int?,
      height: json['height'] as int?,
      sizeBytes: json['size_bytes'] as int?,
      species: (json['species'] as List<dynamic>? ?? const <dynamic>[])
          .map((item) => item.toString())
          .toList(),
      confidence: (json['confidence'] as num?)?.toDouble(),
      detectionBoxes:
          (json['detection_boxes'] as List<dynamic>? ?? const <dynamic>[])
              .whereType<Map<String, dynamic>>()
              .indexed
              .map(
                (entry) => DetectionBox.fromJson(
                  entry.$2,
                  photoBoxNumber: entry.$1 + 1,
                ),
              )
              .toList(),
      detectionData:
          json['detection_data'] as Map<String, dynamic>? ??
          const <String, dynamic>{},
      error: json['error'] as String?,
      validated: json['validated'] as bool?,
      reviewStatus: json['review_status'] as String?,
    );
  }

  final String filename;
  final String path;
  final String fileType;
  final String? dateTaken;
  final String? modifiedAt;
  final int? width;
  final int? height;
  final int? sizeBytes;
  final List<String> species;
  final double? confidence;
  final List<DetectionBox> detectionBoxes;
  final Map<String, dynamic> detectionData;
  final String? error;
  final bool? validated;

  /// Read-only reconciliation. Never use it as an explicit whole-image edit.
  final String? reviewStatus;

  /// Lazy detail loading must not change the current scan's sequence. This
  /// snapshot is session-local; a fresh scan can adopt new capture metadata.
  final MediaGroupingTime? previewGroupingTime;

  final bool isCachedPreview;

  MediaGroupingTime get groupingTime =>
      previewGroupingTime ??
      (
        dateTaken: dateTaken,
        timeTaken: detectionData['拍摄时间']?.toString(),
        modifiedAt: modifiedAt,
      );

  /// Only accept the changes allowed by mergePreviewMetadata. In particular,
  /// a validation response can also carry a frozen clock, but new annotations.
  bool isPreviewDetailUpdateOf(DetectionItem previous) {
    if (previewGroupingTime != previous.groupingTime ||
        path != previous.path ||
        filename != previous.filename ||
        fileType != previous.fileType ||
        error != previous.error ||
        validated != previous.validated ||
        reviewStatus != previous.reviewStatus ||
        confidence != previous.confidence ||
        !identical(species, previous.species) ||
        !identical(detectionBoxes, previous.detectionBoxes) ||
        isCachedPreview != previous.isCachedPreview) {
      return false;
    }
    final before = previous.detectionData;
    final after = detectionData;
    if (identical(before, after)) return true;
    for (final key in before.keys) {
      if (key == 'capture_time') continue;
      if (!after.containsKey(key) || !identical(before[key], after[key])) {
        return false;
      }
    }
    return after.keys.every(
      (key) => key == 'capture_time' || before.containsKey(key),
    );
  }

  /// Hydrate descriptive metadata without replacing recognition/annotation
  /// state or the ordering used to build the currently displayed groups.
  DetectionItem mergePreviewMetadata(DetectionItem metadata) {
    if (metadata.path != path) {
      throw ArgumentError('Metadata must belong to the same media file');
    }
    return DetectionItem(
      filename: filename,
      path: path,
      fileType: fileType,
      dateTaken: metadata.dateTaken ?? dateTaken,
      modifiedAt: metadata.modifiedAt ?? modifiedAt,
      width: metadata.width ?? width,
      height: metadata.height ?? height,
      sizeBytes: metadata.sizeBytes ?? sizeBytes,
      species: species,
      confidence: confidence,
      detectionBoxes: detectionBoxes,
      detectionData: {
        ...detectionData,
        if (metadata.detectionData['capture_time'] != null)
          'capture_time': metadata.detectionData['capture_time'],
      },
      error: error,
      validated: validated,
      reviewStatus: reviewStatus,
      previewGroupingTime: groupingTime,
      isCachedPreview: isCachedPreview,
    );
  }

  /// Legacy interrupted DINOv3 jobs may keep the pending marker only on
  /// accepted candidates; rejected boxes instead retain their backend source.
  bool get isSequencePending {
    if (error != null ||
        detectionData['sequence_status'] == 'failed' ||
        validated == true ||
        detectionData['最低置信度'] == '人工校验' ||
        detectionData['sequence_completed'] == true) {
      return false;
    }
    if (detectionData['sequence_pending'] == true) return true;
    bool pendingBox(Map<dynamic, dynamic> box) {
      if (box['sequence_pending'] == true ||
          box['source'] == 'dinov3_ridge_within') {
        return true;
      }
      final candidates = box['候选项'] ?? box['candidates'];
      return candidates is List &&
          candidates.whereType<Map>().any(
            (candidate) =>
                candidate['sequence_pending'] == true ||
                candidate['source'] == 'dinov3_ridge_within',
          );
    }

    final rawBoxes = detectionData['检测框'];
    if (rawBoxes is List && rawBoxes.whereType<Map>().any(pendingBox)) {
      return true;
    }
    return detectionBoxes.any(
      (box) =>
          box.sequencePending == true ||
          box.source == 'dinov3_ridge_within' ||
          box.candidates.any(
            (candidate) =>
                candidate['sequence_pending'] == true ||
                candidate['source'] == 'dinov3_ridge_within',
          ),
    );
  }

  // Feedback endpoints also serve the detail viewer. Keep their full response
  // intact, but retain the same fields as a bulk preview in long-lived lists.
  Map<String, dynamic> _previewDataAfterEdit() {
    final raw = detectionData['检测框'];
    // Legacy records can rely on the original boxes for their review state.
    if (reviewStatus == null ||
        (raw is List && raw.isNotEmpty && detectionBoxes.isEmpty)) {
      return detectionData;
    }
    Map<String, dynamic>? compact;
    for (final key in const [
      '检测框',
      'tracks',
      'detect_results',
      'objects',
      'names_map',
      'video_reference',
      'all_classes',
      'all_confidences',
    ]) {
      if (!detectionData.containsKey(key)) continue;
      if (detectionBoxes.isEmpty &&
          (key == 'all_classes' || key == 'all_confidences')) {
        final samples = detectionData[key];
        if (samples is List && samples.isNotEmpty) continue;
      }
      (compact ??= Map.of(detectionData)).remove(key);
    }
    return compact ?? detectionData;
  }

  DetectionItem mergeValidationUpdate(DetectionItem update) {
    return DetectionItem(
      filename: update.filename.isNotEmpty ? update.filename : filename,
      path: update.path.isNotEmpty ? update.path : path,
      fileType: update.fileType.isNotEmpty ? update.fileType : fileType,
      dateTaken: update.dateTaken ?? dateTaken,
      modifiedAt: update.modifiedAt ?? modifiedAt,
      width: update.width ?? width,
      height: update.height ?? height,
      sizeBytes: update.sizeBytes ?? sizeBytes,
      species: update.species,
      confidence: update.confidence,
      detectionBoxes: update.detectionBoxes,
      detectionData: update._previewDataAfterEdit(),
      error: update.error,
      validated: update.validated,
      reviewStatus: update.reviewStatus,
      // Batch targets may not have had their preview loaded yet.
      previewGroupingTime: groupingTime,
      isCachedPreview: false,
    );
  }
}

class ProcessingJob {
  const ProcessingJob({
    required this.id,
    required this.state,
    required this.inputDir,
    required this.createdAt,
    required this.updatedAt,
    this.outputDir,
    this.total = 0,
    this.processed = 0,
    this.failedCount = 0,
    this.elapsedSeconds = 0,
    this.speed = 0,
    this.remainingSeconds,
    this.sequenceStage,
    this.sequenceProcessed = 0,
    this.sequenceTotal = 0,
    this.message = '',
    this.results = const <DetectionItem>[],
    this.error,
    this.active = false,
  });

  factory ProcessingJob.fromJson(Map<String, dynamic> json) {
    return ProcessingJob(
      id: json['id'] as String? ?? '',
      state: json['state'] as String? ?? 'queued',
      inputDir: json['input_dir'] as String? ?? '',
      outputDir: json['output_dir'] as String?,
      total: json['total'] as int? ?? 0,
      processed: json['processed'] as int? ?? 0,
      failedCount: (json['failed_count'] as num?)?.toInt() ?? 0,
      elapsedSeconds: _doubleFromJobJson(json['elapsed_seconds']) ?? 0,
      speed: _doubleFromJobJson(json['speed']) ?? 0,
      remainingSeconds: _doubleFromJobJson(json['remaining_seconds']),
      sequenceStage: json['sequence_stage'] as String?,
      sequenceProcessed: (json['sequence_processed'] as num?)?.toInt() ?? 0,
      sequenceTotal: (json['sequence_total'] as num?)?.toInt() ?? 0,
      message: json['message'] as String? ?? '',
      results: (json['results'] as List<dynamic>? ?? const <dynamic>[])
          .whereType<Map<String, dynamic>>()
          .map(DetectionItem.fromJson)
          .toList(),
      error: json['error'] as String?,
      active: json['active'] as bool? ?? false,
      createdAt: json['created_at'] as String? ?? '',
      updatedAt: json['updated_at'] as String? ?? '',
    );
  }

  final String id;
  final String state;
  final String inputDir;
  final String? outputDir;
  final int total;
  final int processed;
  final int failedCount;
  final double elapsedSeconds;
  final double speed;
  final double? remainingSeconds;
  final String? sequenceStage;
  final int sequenceProcessed;
  final int sequenceTotal;
  final String message;
  final List<DetectionItem> results;
  final String? error;
  final bool active;
  final String createdAt;
  final String updatedAt;

  double get progress => total == 0 ? 0 : processed / total;
  bool get isSummarizing => state == 'running' && sequenceStage != null;
  double? get sequenceProgress => sequenceTotal > 0
      ? (sequenceProcessed / sequenceTotal).clamp(0.0, 1.0).toDouble()
      : null;
  bool get isActive => state == 'queued' || state == 'running';
  bool get isWorkerActive => isActive || active;
  bool get hasFailedItems => failedCount > 0;
  bool get canResume => !active && (state == 'cancelled' || state == 'failed');
  bool get canRetryFailed => !active && state == 'completed' && hasFailedItems;
}

double? _doubleFromJobJson(Object? value) {
  if (value is num) return value.toDouble();
  return double.tryParse(value?.toString() ?? '');
}

class JobPreflightResult {
  const JobPreflightResult({
    this.hasManualAnnotations = false,
    this.manualAnnotatedCount = 0,
    this.validatedCount = 0,
    this.partialBoxManualCount = 0,
    this.totalMediaFiles = 0,
    this.cameraCount = 0,
  });

  static const empty = JobPreflightResult();

  factory JobPreflightResult.fromJson(Map<String, dynamic> json) {
    final hasManualRaw = json['has_manual_annotations'];
    if (hasManualRaw is! bool) {
      throw const FormatException('人工标注预检响应缺少有效的 has_manual_annotations');
    }
    final manualCount = _requiredPreflightCount(json, 'manual_annotated_count');
    return JobPreflightResult(
      hasManualAnnotations: hasManualRaw || manualCount > 0,
      manualAnnotatedCount: manualCount,
      validatedCount: _requiredPreflightCount(json, 'validated_count'),
      partialBoxManualCount: _requiredPreflightCount(
        json,
        'partial_box_manual_count',
      ),
      totalMediaFiles: _requiredPreflightCount(json, 'total_media_files'),
      cameraCount: _requiredPreflightCount(json, 'camera_count'),
    );
  }

  final bool hasManualAnnotations;
  final int manualAnnotatedCount;
  final int validatedCount;
  final int partialBoxManualCount;
  final int totalMediaFiles;
  final int cameraCount;
}

int _requiredPreflightCount(Map<String, dynamic> json, String key) {
  final value = json[key];
  if (value is int && value >= 0) return value;
  if (value is num &&
      value.isFinite &&
      value >= 0 &&
      value == value.roundToDouble()) {
    return value.toInt();
  }
  throw FormatException('人工标注预检响应字段 $key 无效');
}
