import 'dart:convert';
import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:flutter/foundation.dart';
import 'package:path/path.dart' as p;

import '../crash_reporter.dart';
import '../models/job.dart';
import 'media_display_order.dart';
import 'preview_change_refresh.dart';

const previewCacheLimitSettingKey = 'preview_cache_max_mb';
const defaultPreviewCacheLimitMb = 512;
const maximumPreviewCacheLimitMb = 16384;
const previewCacheMegabyte = 1024 * 1024;
const _previewSnapshotVersion = 2;

int normalizePreviewCacheLimitMb(Object? value) {
  final parsed = value is int
      ? value
      : value is String
      ? int.tryParse(value)
      : value is num && value.isFinite && value == value.roundToDouble()
      ? value.toInt()
      : null;
  return parsed != null && parsed >= 0 && parsed <= maximumPreviewCacheLimitMb
      ? parsed
      : defaultPreviewCacheLimitMb;
}

class PreviewSnapshot {
  const PreviewSnapshot(this.items, this.directories);

  final List<DetectionItem> items;
  final List<String> directories;
}

/// Disposable scan snapshots, separate from preferences and detection databases.
class PreviewSnapshotCache {
  PreviewSnapshotCache({
    Directory? directory,
    int maxBytes = defaultPreviewCacheLimitMb * previewCacheMegabyte,
  }) : _directory = directory,
       _maxBytes = maxBytes;

  final Directory? _directory;
  int _maxBytes;
  bool _limitApplied = false;
  int get maxBytes => _maxBytes;
  Future<void> _pendingWrite = Future<void>.value();

  Future<String> _resolveDirectoryPath() async {
    final directory = _directory;
    if (directory != null) return directory.path;
    final logsDirectory = await CrashReporter.logsDirectoryAsync;
    return p.join(logsDirectory.parent.path, 'temp', 'preview_cache');
  }

  Future<PreviewSnapshot?> read(String scope) async {
    // Atomic replacement lets readers use the last completed snapshot while a
    // large background scan is being saved for another directory.
    if (_maxBytes == 0) return null;
    final directory = await _resolveDirectoryPath();
    final snapshot = await compute(_readSnapshot, (
      directory,
      _scopeKey(scope),
      _maxBytes,
    ));
    return _maxBytes == 0 ? null : snapshot;
  }

  Future<void> write(
    String scope,
    List<DetectionItem> items, {
    List<String> directories = const [],
  }) {
    if (_maxBytes == 0) return _pendingWrite;
    final key = _scopeKey(scope);
    // Keep writes ordered so an older scan cannot replace a newer snapshot.
    return _pendingWrite = _pendingWrite.then((_) async {
      // A newly selected limit also applies to scans already waiting to save.
      if (_maxBytes == 0) return;
      final directory = await _resolveDirectoryPath();
      await compute(_writeSnapshot, (
        directory: directory,
        scope: key,
        items: items,
        directories: directories,
        maxBytes: _maxBytes,
      ));
    });
  }

  Future<void> patch(String scope, List<DetectionItem> updates) {
    if (updates.isEmpty || _maxBytes == 0) return _pendingWrite;
    final key = _scopeKey(scope);
    final copiedUpdates = List<DetectionItem>.of(updates);
    // Keep patches in the same queue as full writes so persisted operations
    // are applied in call order.
    return _pendingWrite = _pendingWrite.then((_) async {
      if (_maxBytes == 0) return;
      final directory = await _resolveDirectoryPath();
      await compute(_patchSnapshot, (
        directory: directory,
        scope: key,
        updates: copiedUpdates,
        maxBytes: _maxBytes,
      ));
    });
  }

  Future<void> setMaxBytes(int bytes) {
    if (bytes < 0) throw ArgumentError.value(bytes, 'bytes');
    if (_limitApplied && bytes == _maxBytes) return _pendingWrite;
    _limitApplied = true;
    _maxBytes = bytes;
    return _pendingWrite = _pendingWrite.then((_) async {
      final directory = await _resolveDirectoryPath();
      await compute(_trimSnapshots, (directory, _maxBytes));
    });
  }

  Future<void> flush() => _pendingWrite;
}

String _scopeKey(String scope) {
  final absolute = p.normalize(p.absolute(scope));
  return Platform.isWindows ? absolute.toLowerCase() : absolute;
}

String _scopeHash(String scope) =>
    sha256.convert(utf8.encode(scope)).toString();

File _snapshotFile(String directory, String scope) =>
    File(p.join(directory, '${_scopeHash(scope)}.json'));

File _patchFile(String directory, String scope) =>
    File(p.join(directory, '${_scopeHash(scope)}.patch.json'));

Future<PreviewSnapshot?> _readSnapshot((String, String, int) request) async {
  final (directory, scope, maxBytes) = request;
  try {
    final file = _snapshotFile(directory, scope);
    final patchFile = _patchFile(directory, scope);
    var totalBytes = await file.length();
    final hasPatch = await patchFile.exists();
    if (hasPatch) totalBytes += await patchFile.length();
    if (totalBytes > maxBytes) return null;
    final data = jsonDecode(await file.readAsString());
    if (data is! Map<String, dynamic> ||
        data['version'] != _previewSnapshotVersion ||
        data['scope'] != scope ||
        data['items'] is! List ||
        data['directories'] is! List) {
      return null;
    }
    final baseItems = (data['items'] as List)
        .cast<Map<String, dynamic>>()
        .map(DetectionItem.fromJson)
        .toList();
    final updates = hasPatch
        ? await _readPatchItems(patchFile, scope)
        : const <DetectionItem>[];
    return PreviewSnapshot(
      sortMediaItemsForDisplay(_applyPatchUpdates(baseItems, updates)),
      (data['directories'] as List).cast<String>().toList(),
    );
  } on FileSystemException {
    return null;
  } on FormatException {
    return null;
  } on TypeError {
    return null;
  }
}

Future<List<DetectionItem>> _readPatchItems(File file, String scope) async {
  final data = jsonDecode(await file.readAsString());
  if (data is! Map<String, dynamic> ||
      data['version'] != _previewSnapshotVersion ||
      data['scope'] != scope ||
      data['items'] is! List) {
    throw const FormatException('Invalid preview cache patch');
  }
  return (data['items'] as List)
      .cast<Map<String, dynamic>>()
      .map(DetectionItem.fromJson)
      .toList();
}

Future<List<DetectionItem>> _readPatchItemsForUpdate(
  File file,
  String scope,
) async {
  if (!await file.exists()) return const <DetectionItem>[];
  try {
    return await _readPatchItems(file, scope);
  } on FormatException {
    return const <DetectionItem>[];
  } on TypeError {
    return const <DetectionItem>[];
  }
}

List<DetectionItem> _applyPatchUpdates(
  List<DetectionItem> items,
  List<DetectionItem> updates,
) {
  if (updates.isEmpty) return items;
  final updatesByPath = <String, DetectionItem>{};
  for (final update in updates) {
    final key = previewPathKey(update.path);
    if (key.isNotEmpty) updatesByPath[key] = update;
  }
  if (updatesByPath.isEmpty) return items;
  // Replace only rows already present in the full snapshot. Never introduce a
  // new path from a patch sidecar.
  return [
    for (final item in items) updatesByPath[previewPathKey(item.path)] ?? item,
  ];
}

typedef _WriteRequest = ({
  String directory,
  String scope,
  List<DetectionItem> items,
  List<String> directories,
  int maxBytes,
});

Future<void> _writeSnapshot(_WriteRequest request) async {
  File? temporary;
  try {
    final directory = Directory(request.directory);
    await directory.create(recursive: true);
    final target = _snapshotFile(request.directory, request.scope);
    final patchFile = _patchFile(request.directory, request.scope);
    temporary = File(
      '${target.path}.${DateTime.now().microsecondsSinceEpoch}.tmp',
    );
    await temporary.writeAsString(
      jsonEncode({
        'version': _previewSnapshotVersion,
        'scope': request.scope,
        'directories': request.directories,
        'items': request.items.map(_itemJson).toList(),
      }),
      flush: true,
    );
    await temporary.rename(target.path);
    try {
      if (await patchFile.exists()) await patchFile.delete();
    } on FileSystemException {
      // Snapshot persistence remains best effort when a sidecar is locked.
    }
    await _trimSnapshots((request.directory, request.maxBytes));
  } on FileSystemException {
    // Read-only storage or cleanup failures must not interrupt browsing.
  } on JsonUnsupportedObjectError {
    // An unserializable snapshot is still usable in memory.
  } finally {
    try {
      if (temporary != null && await temporary.exists()) {
        await temporary.delete();
      }
    } on FileSystemException {
      // Temporary files can be removed by the existing cache cleanup action.
    }
  }
}

typedef _PatchRequest = ({
  String directory,
  String scope,
  List<DetectionItem> updates,
  int maxBytes,
});

Future<void> _patchSnapshot(_PatchRequest request) async {
  File? temporary;
  try {
    final baseFile = _snapshotFile(request.directory, request.scope);
    if (!await baseFile.exists()) return;
    final directory = Directory(request.directory);
    await directory.create(recursive: true);
    final target = _patchFile(request.directory, request.scope);
    final existing = await _readPatchItemsForUpdate(target, request.scope);
    final updatesByPath = <String, DetectionItem>{};
    for (final update in [...existing, ...request.updates]) {
      final key = previewPathKey(update.path);
      if (key.isNotEmpty) updatesByPath[key] = update;
    }
    if (updatesByPath.isEmpty) return;
    temporary = File(
      '${target.path}.${DateTime.now().microsecondsSinceEpoch}.tmp',
    );
    await temporary.writeAsString(
      jsonEncode({
        'version': _previewSnapshotVersion,
        'scope': request.scope,
        'items': updatesByPath.values.map(_itemJson).toList(),
      }),
      flush: true,
    );
    await temporary.rename(target.path);
    await _trimSnapshots((request.directory, request.maxBytes));
  } on FileSystemException {
    // Snapshot patches are best effort, like full snapshot writes.
  } on JsonUnsupportedObjectError {
    // An unserializable update is still usable in memory.
  } finally {
    try {
      if (temporary != null && await temporary.exists()) {
        await temporary.delete();
      }
    } on FileSystemException {
      // Temporary files can be removed by the existing cache cleanup action.
    }
  }
}

String _cacheGroupKey(String path) {
  final name = p.basenameWithoutExtension(path);
  const patchSuffix = '.patch';
  return name.endsWith(patchSuffix)
      ? name.substring(0, name.length - patchSuffix.length)
      : name;
}

Future<void> _trimSnapshots((String, int) request) async {
  final (path, maxBytes) = request;
  try {
    final directory = Directory(path);
    if (!await directory.exists()) return;
    // Snapshot bases and their patch sidecars share an eviction entry.
    final groups = <String, List<({File file, FileStat stat})>>{};
    await for (final entry in directory.list()) {
      if (entry is File && entry.path.endsWith('.json')) {
        final stat = await entry.stat();
        (groups[_cacheGroupKey(entry.path)] ??= []).add((
          file: entry,
          stat: stat,
        ));
      }
    }
    final snapshots =
        <
          ({
            List<({File file, FileStat stat})> files,
            int size,
            DateTime modified,
          })
        >[];
    for (final files in groups.values) {
      var size = 0;
      var modified = files.first.stat.modified;
      for (final entry in files) {
        size += entry.stat.size;
        if (entry.stat.modified.isAfter(modified)) {
          modified = entry.stat.modified;
        }
      }
      snapshots.add((files: files, size: size, modified: modified));
    }
    snapshots.sort((a, b) => b.modified.compareTo(a.modified));
    var bytes = 0;
    for (final snapshot in snapshots) {
      final hasBase = snapshot.files.any(
        (entry) => !entry.file.path.endsWith('.patch.json'),
      );
      if (!hasBase) {
        for (final entry in snapshot.files) {
          try {
            await entry.file.delete();
          } on FileSystemException {
            // Cache cleanup is best effort when an entry is locked.
          }
        }
        continue;
      }
      if (maxBytes == 0 || bytes + snapshot.size > maxBytes) {
        snapshot.files.sort((a, b) {
          final aIsPatch = a.file.path.endsWith('.patch.json');
          final bIsPatch = b.file.path.endsWith('.patch.json');
          if (aIsPatch == bIsPatch) return 0;
          return aIsPatch ? 1 : -1;
        });
        for (final entry in snapshot.files) {
          try {
            await entry.file.delete();
          } on FileSystemException {
            // Cache cleanup is best effort when an entry is locked.
          }
        }
      } else {
        bytes += snapshot.size;
      }
    }
  } on FileSystemException {
    // Cache cleanup is best effort when files are locked or storage is read-only.
  }
}

Map<String, dynamic> _itemJson(DetectionItem item) => {
  'filename': item.filename,
  'path': item.path,
  'file_type': item.fileType,
  'date_taken': item.dateTaken,
  'modified_at': item.modifiedAt,
  'width': item.width,
  'height': item.height,
  'size_bytes': item.sizeBytes,
  'species': item.species,
  'confidence': item.confidence,
  'detection_boxes': [
    for (final box in item.detectionBoxes)
      {
        'species': box.species,
        'bbox': box.bbox,
        'confidence': box.confidence,
        'frame_index': box.frameIndex,
        'timestamp': box.timestamp,
        'track_id': box.trackId,
        'observation_id': box.observationId,
        'registry_id': box.registryId,
        'predicted_species': box.predictedSpecies,
        'feedback_status': box.feedbackStatus,
        'candidates': box.candidates,
      },
  ],
  'detection_data': item.detectionData,
  'error': item.error,
  'validated': item.validated,
  'review_status': item.reviewStatus,
};
