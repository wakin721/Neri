import 'dart:typed_data';

class FalsePositiveOtherBox {
  const FalsePositiveOtherBox({
    this.bbox = const <double>[],
    this.species = '',
    this.autoExcluded = false,
  });

  factory FalsePositiveOtherBox.fromJson(Map<String, dynamic> json) {
    return FalsePositiveOtherBox(
      bbox: _bboxFromJson(json['bbox']),
      species: json['species']?.toString() ?? '',
      autoExcluded: _boolFromJson(json['auto_excluded']),
    );
  }

  final List<double> bbox;
  final String species;
  final bool autoExcluded;

  Map<String, dynamic> toJson() {
    return <String, dynamic>{
      'bbox': List<double>.from(bbox),
      'species': species,
      'auto_excluded': autoExcluded,
    };
  }
}

class FalsePositiveCandidate {
  const FalsePositiveCandidate({
    required this.path,
    required this.observationId,
    this.species = '',
    this.reason = '',
    this.bbox = const <double>[],
    this.score = 0,
    this.seed = false,
    this.linkedCount = 1,
    this.linkedFileCount = 1,
    this.linkedPaths = const [],
    this.linkedViews = const [],
    this.trackId,
    this.frameIndex,
    this.previewPath,
    this.previewBytes,
    this.otherBoxes = const <FalsePositiveOtherBox>[],
    this.onlyBox = false,
    this.recommendedKeep,
    this.recommendationModel,
    this.recommendationConfidence,
  });

  factory FalsePositiveCandidate.fromJson(Map<String, dynamic> json) {
    final rawScore = json['score'];
    final parsedScore = rawScore is num
        ? rawScore.toDouble()
        : double.tryParse(rawScore?.toString() ?? '');
    return FalsePositiveCandidate(
      path: json['path']?.toString() ?? '',
      observationId: json['observation_id']?.toString() ?? '',
      species: json['species']?.toString() ?? '',
      reason: json['reason']?.toString() ?? '',
      bbox: _bboxFromJson(json['bbox']),
      score: parsedScore != null && parsedScore.isFinite ? parsedScore : 0,
      seed: _boolFromJson(json['seed']),
      linkedCount: _intFromJson(json['linked_count']) ?? 1,
      linkedFileCount: _intFromJson(json['linked_file_count']) ?? 1,
      linkedPaths:
          (json['linked_paths'] as List?)?.whereType<String>().toList() ??
          const [],
      linkedViews:
          (json['linked_views'] as List?)
              ?.whereType<Map<String, dynamic>>()
              .toList(growable: false) ??
          const [],
      trackId: _optionalStringFromJson(json['track_id']),
      frameIndex: _intFromJson(json['frame_index']),
      previewPath: _optionalStringFromJson(json['preview_path']),
      otherBoxes: _otherBoxesFromJson(json['other_boxes']),
      onlyBox: _boolFromJson(json['only_box']),
      recommendedKeep: _optionalStringFromJson(json['recommended_keep']),
      recommendationModel: _optionalStringFromJson(
        json['recommendation_model'],
      ),
      recommendationConfidence: _doubleFromJson(
        json['recommendation_confidence'],
      ),
    );
  }

  final String path;
  final String observationId;
  final String species;
  final String reason;
  final List<double> bbox;
  final double score;
  final bool seed;
  final int linkedCount;
  final int linkedFileCount;
  final List<String> linkedPaths;
  final List<Map<String, dynamic>> linkedViews;
  final String? trackId;
  final int? frameIndex;
  final String? previewPath;

  /// Optional in-memory source for local previews. Never sent to the backend.
  final Uint8List? previewBytes;
  final List<FalsePositiveOtherBox> otherBoxes;
  final bool onlyBox;
  final String? recommendedKeep;
  final String? recommendationModel;
  final double? recommendationConfidence;

  String get filename {
    final normalized = path.replaceAll('\\', '/');
    final trimmed = normalized.replaceFirst(RegExp(r'/+$'), '');
    final index = trimmed.lastIndexOf('/');
    return index >= 0 ? trimmed.substring(index + 1) : trimmed;
  }

  Map<String, dynamic> toJson() {
    return <String, dynamic>{
      'path': path,
      'observation_id': observationId,
      'species': species,
      'reason': reason,
      'bbox': List<double>.from(bbox),
      'score': score,
      'seed': seed,
      'linked_count': linkedCount,
      'linked_file_count': linkedFileCount,
      if (linkedPaths.isNotEmpty) 'linked_paths': linkedPaths,
      if (linkedViews.isNotEmpty) 'linked_views': linkedViews,
      'track_id': trackId,
      'frame_index': frameIndex,
      'preview_path': previewPath,
      'other_boxes': <Map<String, dynamic>>[
        for (final box in otherBoxes) box.toJson(),
      ],
      'only_box': onlyBox,
      'recommended_keep': recommendedKeep,
      'recommendation_model': recommendationModel,
      'recommendation_confidence': recommendationConfidence,
    };
  }
}

List<double> _bboxFromJson(Object? rawBbox) {
  if (rawBbox is! List) return const <double>[];
  return rawBbox
      .map(
        (item) => item is num
            ? item.toDouble()
            : double.tryParse(item?.toString() ?? ''),
      )
      .whereType<double>()
      .where((value) => value.isFinite)
      .toList(growable: false);
}

List<FalsePositiveOtherBox> _otherBoxesFromJson(Object? value) {
  if (value is! List) return const <FalsePositiveOtherBox>[];
  final boxes = <FalsePositiveOtherBox>[];
  for (final item in value) {
    if (item is Map) {
      boxes.add(
        FalsePositiveOtherBox.fromJson(Map<String, dynamic>.from(item)),
      );
    }
  }
  return List<FalsePositiveOtherBox>.unmodifiable(boxes);
}

bool _boolFromJson(Object? value) {
  if (value is bool) return value;
  if (value is num) return value != 0;
  final text = value?.toString().trim().toLowerCase();
  return text == 'true' || text == '1' || text == 'yes' || text == 'on';
}

int? _intFromJson(Object? value) {
  if (value is int) return value;
  if (value is num) return value.round();
  return int.tryParse(value?.toString() ?? '');
}

String? _optionalStringFromJson(Object? value) {
  final text = value?.toString();
  if (text == null || text.trim().isEmpty) return null;
  return text;
}

double? _doubleFromJson(Object? value) {
  if (value is num && value.isFinite) return value.toDouble();
  final parsed = double.tryParse(value?.toString() ?? '');
  return parsed != null && parsed.isFinite ? parsed : null;
}
