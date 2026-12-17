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
