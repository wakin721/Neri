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
const _previewSnapshotVersion = 3;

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

  bool get isProvisional => items.any((item) => item.isCachedPreview);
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
    // A child scan can finish while the root still contains old siblings.
    // Never replace the full snapshot or discard its newer review patches.
    if (items.any((item) => item.isCachedPreview)) {
      return patch(scope, items);
    }
    final key = _scopeKey(scope);
    final snapshotItems = [for (final item in items) _snapshotItemJson(item)];
    final snapshotDirectories = List<String>.of(directories);
    // Keep writes ordered so an older scan cannot replace a newer snapshot.
    return _pendingWrite = _pendingWrite.then((_) async {
      // A newly selected limit also applies to scans already waiting to save.
      if (_maxBytes == 0) return;
      final directory = await _resolveDirectoryPath();
      await compute(_writeSnapshot, (
        directory: directory,
        scope: key,
        items: snapshotItems,
        directories: snapshotDirectories,
        maxBytes: _maxBytes,
      ));
    });
  }

  Future<void> patch(String scope, List<DetectionItem> updates) {
    if (updates.isEmpty || _maxBytes == 0) return _pendingWrite;
    final key = _scopeKey(scope);
    final copiedUpdates = [
      for (final update in updates)
        if (!update.isCachedPreview) _snapshotItemJson(update),
    ];
    if (copiedUpdates.isEmpty) return _pendingWrite;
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
    final baseItems = _snapshotItemMaps(data['items']);
    final updates = hasPatch
        ? await _readPatchItemMaps(patchFile, scope)
        : const <Map<String, dynamic>>[];
    final updatesByPath = _indexSnapshotItems(updates);
    final effectiveItems = [
      for (final item in baseItems)
        updatesByPath[previewPathKey(item['path'] as String? ?? '')] ?? item,
    ];
    return PreviewSnapshot(
      sortMediaItemsForDisplay([
        for (final item in effectiveItems) _cachedSnapshotItem(item),
      ]),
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

List<Map<String, dynamic>> _snapshotItemMaps(Object? value) {
  if (value is! List) {
    throw const FormatException('Invalid preview cache items');
  }
  return [
    for (final entry in value)
      if (entry is Map<String, dynamic>)
        entry
      else
        throw const FormatException('Invalid preview cache item'),
  ];
}

DetectionItem _cachedSnapshotItem(Map<String, dynamic> json) {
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
    error: json['error'] as String?,
    validated: json['validated'] as bool?,
    reviewStatus: json['review_status'] as String?,
    isCachedPreview: true,
  );
}

Future<List<Map<String, dynamic>>> _readPatchItemMaps(
  File file,
  String scope,
) async {
  final data = jsonDecode(await file.readAsString());
  if (data is! Map<String, dynamic> ||
      data['version'] != _previewSnapshotVersion ||
      data['scope'] != scope ||
      data['items'] is! List) {
    throw const FormatException('Invalid preview cache patch');
  }
  return _snapshotItemMaps(data['items']);
}

Future<List<Map<String, dynamic>>> _readPatchItemsForUpdate(
  File file,
  String scope,
) async {
  if (!await file.exists()) return const <Map<String, dynamic>>[];
  try {
    return await _readPatchItemMaps(file, scope);
  } on FormatException {
    return const <Map<String, dynamic>>[];
  } on TypeError {
    return const <Map<String, dynamic>>[];
  }
}

Map<String, Map<String, dynamic>> _indexSnapshotItems(
  Iterable<Map<String, dynamic>> items,
) {
  final updatesByPath = <String, Map<String, dynamic>>{};
  for (final update in items) {
    final key = previewPathKey(update['path'] as String? ?? '');
    if (key.isNotEmpty) updatesByPath[key] = update;
  }
  return updatesByPath;
}

typedef _WriteRequest = ({
  String directory,
  String scope,
  List<Map<String, dynamic>> items,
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
        'items': request.items,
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
  List<Map<String, dynamic>> updates,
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
    final updatesByPath = <String, Map<String, dynamic>>{};
    for (final update in [...existing, ...request.updates]) {
      final key = previewPathKey(update['path'] as String? ?? '');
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
        'items': updatesByPath.values.toList(),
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

Map<String, dynamic> _snapshotItemJson(DetectionItem item) => {
  'filename': item.filename,
  'path': item.path,
  'file_type': item.fileType,
  if (item.dateTaken != null) 'date_taken': item.dateTaken,
  if (item.modifiedAt != null) 'modified_at': item.modifiedAt,
  if (item.width != null) 'width': item.width,
  if (item.height != null) 'height': item.height,
  if (item.sizeBytes != null) 'size_bytes': item.sizeBytes,
  'species': List<String>.of(item.species),
  if (item.confidence != null) 'confidence': item.confidence,
  if (item.error != null) 'error': item.error,
  if (item.validated != null) 'validated': item.validated,
  if (item.reviewStatus != null) 'review_status': item.reviewStatus,
};
