import 'job.dart';

class DinoBoxFeedbackResult {
  const DinoBoxFeedbackResult({
    required this.item,
    required this.operationId,
    required this.affectedSpecies,
    this.videoLearningMessage,
  });

  factory DinoBoxFeedbackResult.fromJson(Map<String, dynamic> json) {
    final videoLearningMessage =
        json['video_learning_message']?.toString().trim() ?? '';
    return DinoBoxFeedbackResult(
      item: DetectionItem.fromJson(json['item'] as Map<String, dynamic>),
      operationId: json['operation_id'] as String? ?? '',
      affectedSpecies:
          (json['affected_species'] as List<dynamic>? ?? const <dynamic>[])
              .map((value) => value.toString())
              .toList(),
      videoLearningMessage: videoLearningMessage.isEmpty
          ? null
          : videoLearningMessage,
    );
  }

  final DetectionItem item;
  final String operationId;
  final List<String> affectedSpecies;
  final String? videoLearningMessage;
}

class DinoFeedbackRevertResult {
  const DinoFeedbackRevertResult({
    required this.operationId,
    required this.affectedSpecies,
    this.restoredCount = 0,
    this.item,
    this.paths = const <String>[],
    this.items = const <DetectionItem>[],
  });

  factory DinoFeedbackRevertResult.fromJson(Map<String, dynamic> json) {
    final items = batchFeedbackItems(json);
    return DinoFeedbackRevertResult(
      items: items,
      item: json['item'] is Map<String, dynamic>
          ? DetectionItem.fromJson(json['item'] as Map<String, dynamic>)
          : null,
      paths: (json['paths'] as List<dynamic>? ?? const <dynamic>[])
          .map((value) => value.toString().trim())
          .where((value) => value.isNotEmpty)
          .toList(),
      operationId: json['operation_id'] as String? ?? '',
      restoredCount:
          (json['restored_count'] as num?)?.toInt() ??
          (json['count'] as num?)?.toInt() ??
          items.length,
      affectedSpecies:
          (json['affected_species'] as List<dynamic>? ?? const <dynamic>[])
              .map((value) => value.toString())
              .toList(),
    );
  }

  final String operationId;
  final List<String> affectedSpecies;
  final int restoredCount;
  final DetectionItem? item;
  final List<String> paths;
  final List<DetectionItem> items;
}

class DinoClusterReviewResult {
  const DinoClusterReviewResult({
    required this.operationId,
    required this.paths,
    required this.count,
    required this.items,
    required this.affectedSpecies,
  });

  factory DinoClusterReviewResult.fromJson(Map<String, dynamic> json) {
    final items = batchFeedbackItems(json);
    final paths = (json['paths'] as List<dynamic>? ?? const <dynamic>[])
        .map((value) => value.toString().trim())
        .where((value) => value.isNotEmpty)
        .toList(growable: false);
    return DinoClusterReviewResult(
      operationId: json['operation_id']?.toString() ?? '',
      paths: paths.isEmpty
          ? items
                .map((item) => item.path)
                .where((path) => path.isNotEmpty)
                .toList(growable: false)
          : paths,
      count:
          (json['count'] as num?)?.toInt() ??
          (json['restored_count'] as num?)?.toInt() ??
          items.length,
      items: items,
      affectedSpecies:
          (json['affected_species'] as List<dynamic>? ?? const <dynamic>[])
              .map((value) => value.toString())
              .toList(growable: false),
    );
  }

  final String operationId;
  final List<String> paths;
  final int count;
  final List<DetectionItem> items;
  final List<String> affectedSpecies;
}

List<DetectionItem> batchFeedbackItems(Map<String, dynamic> json) =>
    (json['items'] as List? ?? const [])
        .whereType<Map<String, dynamic>>()
        .map(DetectionItem.fromJson)
        .toList(growable: false);
