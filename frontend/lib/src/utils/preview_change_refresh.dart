import 'dart:io';

import '../models/job.dart';

String previewPathKey(String path) {
  final normalized = path
      .trim()
      .replaceAll('\\', '/')
      .replaceAll(RegExp(r'/+$'), '');
  return Platform.isWindows ? normalized.toLowerCase() : normalized;
}

String previewDirectoryKey(String filePath) {
  final trimmed = filePath.trim();
  if (trimmed.isEmpty) return '';
  return previewPathKey(File(trimmed).absolute.parent.path);
}

List<String> uniquePreviewChangedPaths(Iterable<String> paths) {
  final seen = <String>{};
  final result = <String>[];
  for (final raw in paths) {
    final path = raw.trim();
    if (path.isEmpty) continue;
    if (seen.add(previewPathKey(path))) result.add(path);
  }
  return result;
}

bool detectionItemHasFalsePositiveMark(DetectionItem item) {
  return item.detectionBoxes.any((box) => box.falsePositive.isNotEmpty);
}

/// Job history contains the original inference, not subsequent feedback.
/// Only a fresh database read or an explicit edit can supersede a review.
bool hasPreviewReview(DetectionItem item) =>
    const {
      'complete',
      'empty',
      'partial',
      'review',
    }.contains(item.reviewStatus) ||
    item.validated == true ||
    item.detectionData['image_annotation'] is Map ||
    item.detectionData['最低置信度'] == '人工校验' ||
    item.detectionData['annotation_review'] is Map ||
    item.detectionBoxes.any(
      (box) => box.hasHumanLabel || box.falsePositive.isNotEmpty,
    );

/// A geometry-only edit keeps the original observation ID and can still be
/// pending classification. Never reset its bounds from a worker snapshot.
bool canApplyPreviewJobResult(DetectionItem current, DetectionItem result) {
  if (hasPreviewReview(current)) return false;
  if (current.detectionBoxes.isEmpty) return true;
  final saved = <String, List<double>>{
    for (final box in current.detectionBoxes)
      if (box.observationId?.isNotEmpty == true) box.observationId!: box.bbox,
  };
  for (final box in result.detectionBoxes) {
    final previous = saved[box.observationId];
    if (previous != null && !_deepEquals(previous, box.bbox)) return false;
  }
  return true;
}

/// Collect existing markers from the exact parent directories of changed files.
/// Somewhere else in the same-named folder is a different camera.
List<String> previewMarkedPathsForChangedFiles(
  Iterable<DetectionItem> items,
  Iterable<String> changedPaths,
) {
  final directories = <String>{
    for (final path in uniquePreviewChangedPaths(changedPaths))
      previewDirectoryKey(path),
  }..remove('');
  if (directories.isEmpty) return const <String>[];

  final seen = <String>{};
  final result = <String>[];
  for (final item in items) {
    if (!detectionItemHasFalsePositiveMark(item) ||
        item.path.trim().isEmpty ||
        !directories.contains(previewDirectoryKey(item.path))) {
      continue;
    }
    if (seen.add(previewPathKey(item.path))) result.add(item.path);
  }
  return result;
}

DetectionItem mergePreviewChangeItem(
  DetectionItem current,
  DetectionItem update,
) {
  return current.mergeValidationUpdate(update);
}

const double _previewBoxTolerance = 1e-3;

class _PreviewBoxIdentity {
  const _PreviewBoxIdentity({
    required this.observationIds,
    required this.frameIndex,
    required this.timestamp,
    required this.bbox,
  });

  final Set<String> observationIds;
  final int? frameIndex;
  final double? timestamp;
  final List<double>? bbox;

  bool get hasIdentity => observationIds.isNotEmpty || bbox != null;
}

_PreviewBoxIdentity _previewDetectionBoxIdentity(DetectionBox box) {
  final observation = _previewNonEmptyText(box.observationId);
  return _PreviewBoxIdentity(
    observationIds: observation == null
        ? const <String>{}
        : <String>{observation},
    frameIndex: box.frameIndex,
    timestamp: box.timestamp,
    bbox: _previewValidBbox(box.bbox),
  );
}

_PreviewBoxIdentity _previewRawBoxIdentity(Map box) => _PreviewBoxIdentity(
  observationIds: _previewRawObservationIds(box),
  frameIndex: _previewRawFrameIndex(box),
  timestamp: _previewRawTimestamp(box),
  bbox: _previewRawBbox(box),
);

List<double>? _previewValidBbox(List<double> bbox) {
  if (bbox.length < 4) return null;
  final result = <double>[];
  for (var index = 0; index < 4; index++) {
    final value = bbox[index];
    if (!value.isFinite) return null;
    result.add(value);
  }
  return result;
}

bool _samePreviewBbox(List<double> left, List<double> right) {
  for (var index = 0; index < 4; index++) {
    if ((left[index] - right[index]).abs() > _previewBoxTolerance) {
      return false;
    }
  }
  return true;
}

bool _samePreviewIdentity(_PreviewBoxIdentity left, _PreviewBoxIdentity right) {
  if (left.frameIndex != right.frameIndex) return false;
  final shareObservation =
      left.observationIds.isNotEmpty &&
      right.observationIds.isNotEmpty &&
      left.observationIds.intersection(right.observationIds).isNotEmpty;
  if (left.observationIds.isNotEmpty &&
      right.observationIds.isNotEmpty &&
      !shareObservation) {
    return false;
  }
  if (left.timestamp != null &&
      right.timestamp != null &&
      (left.timestamp! - right.timestamp!).abs() > _previewBoxTolerance) {
    return false;
  }
  final leftBbox = left.bbox;
  final rightBbox = right.bbox;
  if (leftBbox != null && rightBbox != null) {
    return _samePreviewBbox(leftBbox, rightBbox);
  }
  if (leftBbox != null || rightBbox != null) return false;
  return shareObservation ||
      (left.observationIds.isEmpty && right.observationIds.isEmpty);
}

List<int?> _matchPreviewIdentities<T, U>(
  List<T> current,
  List<U> projection,
  _PreviewBoxIdentity? Function(T) currentIdentity,
  _PreviewBoxIdentity? Function(U) projectionIdentity,
) {
  final matches = List<int?>.filled(current.length, null);
  if (projection.isEmpty) return matches;
  final currentIdentities = <_PreviewBoxIdentity?>[
    for (final item in current) currentIdentity(item),
  ];
  final projectionIdentities = <_PreviewBoxIdentity?>[
    for (final item in projection) projectionIdentity(item),
  ];
  final used = List<bool>.filled(projection.length, false);
  final sharedLength = current.length < projection.length
      ? current.length
      : projection.length;
  for (var index = 0; index < sharedLength; index++) {
    final left = currentIdentities[index];
    final right = projectionIdentities[index];
    if (left != null && right != null && _samePreviewIdentity(left, right)) {
      matches[index] = index;
      used[index] = true;
    }
  }

  final byObservation = <String, List<int>>{};
  for (var index = 0; index < projection.length; index++) {
    final identity = projectionIdentities[index];
    if (used[index] || identity == null) continue;
    for (final observation in identity.observationIds) {
      byObservation.putIfAbsent(observation, () => <int>[]).add(index);
    }
  }
  for (var index = 0; index < current.length; index++) {
    if (matches[index] != null) continue;
    final identity = currentIdentities[index];
    if (identity == null) continue;
    var matched = false;
    for (final observation in identity.observationIds) {
      for (final candidate in byObservation[observation] ?? const <int>[]) {
        final source = projectionIdentities[candidate];
        if (!used[candidate] &&
            source != null &&
            _samePreviewIdentity(identity, source)) {
          matches[index] = candidate;
          used[candidate] = true;
          matched = true;
          break;
        }
      }
      if (matched) break;
    }
  }

  final byFrame = <int?, List<int>>{};
  for (var index = 0; index < projection.length; index++) {
    final identity = projectionIdentities[index];
    if (used[index] || identity == null || !identity.hasIdentity) continue;
    byFrame.putIfAbsent(identity.frameIndex, () => <int>[]).add(index);
  }
  for (var index = 0; index < current.length; index++) {
    if (matches[index] != null) continue;
    final identity = currentIdentities[index];
    if (identity == null || !identity.hasIdentity) continue;
    final candidates = byFrame[identity.frameIndex];
    if (candidates == null) continue;
    int? bestIndex;
    int? bestDistance;
    for (final candidate in candidates) {
      final source = projectionIdentities[candidate];
      if (used[candidate] ||
          source == null ||
          !_samePreviewIdentity(identity, source)) {
        continue;
      }
      final distance = (index - candidate).abs();
      if (bestIndex == null || distance < bestDistance!) {
        bestIndex = candidate;
        bestDistance = distance;
      }
    }
    if (bestIndex != null) {
      matches[index] = bestIndex;
      used[bestIndex] = true;
    }
  }
  return matches;
}

DetectionItem mergePreviewMemory(
  DetectionItem current,
  DetectionItem? projection,
) {
  if (projection != null &&
      previewPathKey(current.path) != previewPathKey(projection.path)) {
    return current;
  }

  final projectedBoxes = projection?.detectionBoxes ?? const <DetectionBox>[];
  List<DetectionBox>? nextBoxes;
  final currentBoxes = current.detectionBoxes;
  if (currentBoxes.isNotEmpty) {
    final matches = projection == null
        ? null
        : _matchPreviewIdentities<DetectionBox, DetectionBox>(
            currentBoxes,
            projectedBoxes,
            _previewDetectionBoxIdentity,
            _previewDetectionBoxIdentity,
          );
    for (var index = 0; index < currentBoxes.length; index++) {
      final matchIndex = matches == null || index >= matches.length
          ? null
          : matches[index];
      final desired = matchIndex == null
          ? const <String, dynamic>{}
          : projectedBoxes[matchIndex].falsePositive;
      final box = currentBoxes[index];
      if (_deepEquals(box.falsePositive, desired)) continue;
      nextBoxes ??= List<DetectionBox>.of(currentBoxes);
      nextBoxes[index] = box.withFalsePositive(
        desired.isEmpty
            ? const <String, dynamic>{}
            : Map<String, dynamic>.from(desired),
      );
    }
  }

  Map<String, dynamic>? nextDetectionData;
  final rawValue = current.detectionData['检测框'];
  if (rawValue is List && rawValue.isNotEmpty) {
    final rawBoxes = rawValue;
    final rawMatches = projection == null
        ? null
        : _matchPreviewIdentities<dynamic, DetectionBox>(
            rawBoxes,
            projectedBoxes,
            (entry) => entry is Map ? _previewRawBoxIdentity(entry) : null,
            _previewDetectionBoxIdentity,
          );

    List<dynamic>? nextRawBoxes;
    for (var index = 0; index < rawBoxes.length; index++) {
      final entry = rawBoxes[index];
      if (entry is! Map) continue;
      final matchIndex = rawMatches == null || index >= rawMatches.length
          ? null
          : rawMatches[index];
      final desired = matchIndex == null
          ? null
          : projectedBoxes[matchIndex].falsePositive;
      final hasMarker = entry.containsKey('false_positive');
      if (desired == null || desired.isEmpty) {
        if (!hasMarker) continue;
        nextRawBoxes ??= _copyPreviewRawBoxes(rawBoxes);
        final updated = Map<String, dynamic>.from(entry);
        updated.remove('false_positive');
        nextRawBoxes[index] = updated;
        continue;
      }
      if (hasMarker && _deepEquals(entry['false_positive'], desired)) {
        continue;
      }
      nextRawBoxes ??= _copyPreviewRawBoxes(rawBoxes);
      final updated = Map<String, dynamic>.from(entry);
      updated['false_positive'] = Map<String, dynamic>.from(desired);
      nextRawBoxes[index] = updated;
    }
    if (nextRawBoxes != null) {
      nextDetectionData = Map<String, dynamic>.of(current.detectionData);
      nextDetectionData['检测框'] = nextRawBoxes;
    }
  }

  if (nextBoxes == null && nextDetectionData == null) return current;

  return DetectionItem(
    filename: current.filename,
    path: current.path,
    fileType: current.fileType,
    dateTaken: current.dateTaken,
    modifiedAt: current.modifiedAt,
    width: current.width,
    height: current.height,
    sizeBytes: current.sizeBytes,
    species: current.species,
    confidence: current.confidence,
    detectionBoxes: nextBoxes ?? current.detectionBoxes,
    detectionData: nextDetectionData ?? current.detectionData,
    error: current.error,
    validated: current.validated,
    reviewStatus: current.reviewStatus,
    previewGroupingTime: current.previewGroupingTime,
    isCachedPreview: current.isCachedPreview,
  );
}

List<dynamic> _copyPreviewRawBoxes(List<dynamic> rawBoxes) {
  if (rawBoxes is List<Map<String, dynamic>>) {
    return List<Map<String, dynamic>>.of(rawBoxes);
  }
  return List<dynamic>.of(rawBoxes);
}

String? _previewNonEmptyText(Object? value) {
  final text = value?.toString().trim();
  return text == null || text.isEmpty ? null : text;
}

Set<String> _previewRawObservationIds(Map box) {
  final ids = <String>{};
  void add(Object? value) {
    final text = _previewNonEmptyText(value);
    if (text != null) ids.add(text);
  }

  add(box['observation_id']);
  add(box['observationId']);
  final candidates = box['候选项'] ?? box['candidates'];
  if (candidates is List) {
    for (final candidate in candidates) {
      if (candidate is! Map) continue;
      add(candidate['observation_id']);
      add(candidate['observationId']);
    }
  }
  return ids;
}

Object? _previewFirstPresent(Map box, List<String> keys) {
  for (final key in keys) {
    if (box.containsKey(key) && box[key] != null) return box[key];
  }
  return null;
}

double? _previewCoerceDouble(Object? value) {
  if (value == null || value is bool) return null;
  final number = value is num
      ? value.toDouble()
      : double.tryParse(value.toString());
  return number == null || !number.isFinite ? null : number;
}

List<double>? _previewParseBbox(Object? value) {
  var raw = value;
  if (raw is Map) {
    raw = <Object?>[
      _previewFirstPresent(raw, const ['x1', 'left', 'xmin']),
      _previewFirstPresent(raw, const ['y1', 'top', 'ymin']),
      _previewFirstPresent(raw, const ['x2', 'right', 'xmax']),
      _previewFirstPresent(raw, const ['y2', 'bottom', 'ymax']),
    ];
  }
  if (raw is! List || raw.length < 4) return null;
  final bbox = <double>[];
  for (var index = 0; index < 4; index++) {
    final number = _previewCoerceDouble(raw[index]);
    if (number == null) return null;
    bbox.add(number);
  }
  return bbox;
}

List<double>? _previewRawBbox(Map box) {
  for (final key in const ['边界框', 'bbox', 'box', 'xyxy']) {
    if (!box.containsKey(key) || box[key] == null) continue;
    return _previewParseBbox(box[key]);
  }
  return null;
}

int? _previewRawFrameIndex(Map box) {
  for (final key in const [
    'frame_index',
    'frameIndex',
    'frame',
    '帧索引',
    '帧序号',
  ]) {
    if (!box.containsKey(key) || box[key] == null) continue;
    final number = _previewCoerceDouble(box[key]);
    return number?.round();
  }
  return null;
}

double? _previewRawTimestamp(Map box) {
  for (final key in const ['timestamp', 'time', '时间', '秒']) {
    if (!box.containsKey(key) || box[key] == null) continue;
    return _previewCoerceDouble(box[key]);
  }
  return null;
}

bool sameDetectionItemContent(DetectionItem left, DetectionItem right) {
  if (identical(left, right)) return true;
  if (left.filename != right.filename ||
      left.path != right.path ||
      left.fileType != right.fileType ||
      left.dateTaken != right.dateTaken ||
      left.modifiedAt != right.modifiedAt ||
      left.width != right.width ||
      left.height != right.height ||
      left.sizeBytes != right.sizeBytes ||
      left.confidence != right.confidence ||
      left.error != right.error ||
      left.validated != right.validated ||
      left.reviewStatus != right.reviewStatus ||
      !_deepEquals(left.species, right.species) ||
      !_deepEquals(left.detectionData, right.detectionData)) {
    return false;
  }
  final leftBoxes = left.detectionBoxes;
  final rightBoxes = right.detectionBoxes;
  if (leftBoxes.length != rightBoxes.length) return false;
  for (var index = 0; index < leftBoxes.length; index++) {
    final before = leftBoxes[index];
    final after = rightBoxes[index];
    if (before.species != after.species ||
        before.bbox.length != after.bbox.length ||
        before.confidence != after.confidence ||
        before.frameIndex != after.frameIndex ||
        before.timestamp != after.timestamp ||
        before.trackId != after.trackId ||
        before.observationId != after.observationId ||
        before.registryId != after.registryId ||
        before.predictedSpecies != after.predictedSpecies ||
        before.feedbackStatus != after.feedbackStatus ||
        before.photoBoxNumber != after.photoBoxNumber ||
        before.falsePositiveProtected != after.falsePositiveProtected ||
        before.labelSource != after.labelSource ||
        before.sequencePending != after.sequencePending ||
        before.accepted != after.accepted ||
        before.source != after.source ||
        !_deepEquals(before.bbox, after.bbox) ||
        !_deepEquals(before.falsePositive, after.falsePositive) ||
        !_deepEquals(before.rejectionCluster, after.rejectionCluster) ||
        !_deepEquals(before.candidates, after.candidates)) {
      return false;
    }
  }
  return true;
}

bool _deepEquals(Object? left, Object? right) {
  if (identical(left, right)) return true;
  if (left is num && right is num) return left == right;
  if (left is List && right is List) {
    if (left.length != right.length) return false;
    for (var index = 0; index < left.length; index++) {
      if (!_deepEquals(left[index], right[index])) return false;
    }
    return true;
  }
  if (left is Map && right is Map) {
    if (left.length != right.length) return false;
    for (final entry in left.entries) {
      if (!right.containsKey(entry.key) ||
          !_deepEquals(entry.value, right[entry.key])) {
        return false;
      }
    }
    return true;
  }
  return left == right;
}

class PreviewChangeSnapshot {
  const PreviewChangeSnapshot({
    required this.sequence,
    required this.cameraKeys,
  });

  final int sequence;
  final Set<String> cameraKeys;
}

/// Monotonic local versions reject responses superseded by newer edits or
/// queued refreshes, including other files in the same camera.
class PreviewChangeVersionTracker {
  bool wasEdited(String path) =>
      _pathVersions.containsKey(previewPathKey(path));

  void reset() {
    _pathVersions.clear();
    _cameraVersions.clear();
  }

  int _sequence = 0;
  final Map<String, int> _pathVersions = <String, int>{};
  final Map<String, int> _cameraVersions = <String, int>{};

  void recordItemUpdate(DetectionItem item) {
    final path = item.path.trim();
    if (path.isEmpty) return;
    _sequence++;
    _pathVersions[previewPathKey(path)] = _sequence;
  }

  void recordChangedPaths(Iterable<String> paths) {
    final changed = uniquePreviewChangedPaths(paths);
    if (changed.isEmpty) return;
    _sequence++;
    for (final path in changed) {
      _pathVersions[previewPathKey(path)] = _sequence;
      final directory = previewDirectoryKey(path);
      if (directory.isNotEmpty) _cameraVersions[directory] = _sequence;
    }
  }

  PreviewChangeSnapshot snapshotForChangedPaths(Iterable<String> paths) {
    final cameraKeys = <String>{
      for (final path in uniquePreviewChangedPaths(paths))
        previewDirectoryKey(path),
    }..remove('');
    return PreviewChangeSnapshot(
      sequence: _sequence,
      cameraKeys: Set<String>.unmodifiable(cameraKeys),
    );
  }

  bool canApply(PreviewChangeSnapshot snapshot, DetectionItem item) {
    final path = item.path.trim();
    if (path.isEmpty) return false;
    final directory = previewDirectoryKey(path);
    if (!snapshot.cameraKeys.contains(directory)) return false;
    if ((_cameraVersions[directory] ?? 0) > snapshot.sequence) return false;
    if ((_pathVersions[previewPathKey(path)] ?? 0) > snapshot.sequence) {
      return false;
    }
    return true;
  }

  List<String> supersededChangedPaths(
    PreviewChangeSnapshot snapshot,
    Iterable<String> paths,
  ) {
    final stale = <String>[];
    for (final path in uniquePreviewChangedPaths(paths)) {
      final directorySuperseded =
          (_cameraVersions[previewDirectoryKey(path)] ?? 0) > snapshot.sequence;
      final pathSuperseded =
          (_pathVersions[previewPathKey(path)] ?? 0) > snapshot.sequence;
      if (directorySuperseded || pathSuperseded) stale.add(path);
    }
    return stale;
  }
}
