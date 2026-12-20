import 'dart:async';
import 'dart:io';

import 'package:flutter/foundation.dart';

import '../api_client_core.dart';
import '../models/job.dart';
import 'preview_change_refresh.dart';

typedef PreviewProgress = ({
  String stage,
  int done,
  int total,
  int camera,
  int cameras,
});

/// One request owns its cancellation handle through decoding and publication.
class PreviewOperation {
  PreviewOperation(this.path, this._api);
  static int _sequence = 0;
  final String id = '${DateTime.now().microsecondsSinceEpoch}-${++_sequence}';
  final String path;
  final NeriApiClient _api;
  final _abort = Completer<void>();
  Future<void> get abort => _abort.future;
  bool get cancelled => _abort.isCompleted;
  bool deferred = false;
  late final Future<void> task;

  void cancel() {
    if (cancelled) return;
    _abort.complete();
    unawaited(_api.cancelPreview(id));
  }
}

/// Only a lightweight root snapshot may outlive a change of camera.
/// All expensive comparisons run serially for the visible scope.
class PreviewWork {
  PreviewWork(this.api);
  final NeriApiClient api;
  final progress = ValueNotifier<PreviewProgress?>(null);
  PreviewOperation? _root, _child, _memory, _visible;
  final _queue = <String, String>{};
  Timer? _poll, _debounce;
  String? _scope;
  bool _closed = false;

  bool get comparing => _memory != null || _queue.isNotEmpty;

  void _track(PreviewOperation? op, {int camera = 0, int cameras = 0}) {
    if (_closed || identical(_visible, op)) return;
    _visible = op;
    _poll?.cancel();
    progress.value = null;
    if (op == null) return;
    var pending = false;
    _poll = Timer.periodic(const Duration(milliseconds: 500), (_) async {
      if (pending) return;
      pending = true;
      try {
        final status = await api.previewProgress(op.id);
        if (_closed || _visible != op || op.cancelled) return;
        progress.value = (
          stage:
              status?['stage'] as String? ??
              (camera > 0 ? 'matching' : 'receiving'),
          done: status?['processed'] as int? ?? 0,
          total: status?['total'] as int? ?? 0,
          camera: camera,
          cameras: cameras,
        );
      } catch (_) {
        // A status read must not affect the underlying directory load.
      } finally {
        pending = false;
      }
    });
  }

  Future<void> read(
    String path, {
    required bool root,
    required Future<void> Function(PreviewOperation) load,
  }) {
    final current = root ? _root : _child;
    if (current != null &&
        previewPathKey(current.path) == previewPathKey(path)) {
      _track(current);
      return current.task;
    }
    current?.cancel();
    _clearMemory();
    final op = PreviewOperation(path, api);
    if (root) {
      _root = op;
    } else {
      _child = op;
    }
    _track(op);
    op.task = load(op).whenComplete(() {
      if (_root == op) _root = null;
      if (_child == op) _child = null;
      if (_visible == op) _track(null);
    });
    return op.task;
  }

  void changeScope({bool cancelRoot = false}) {
    _child?.cancel();
    _child = null;
    if (cancelRoot) {
      _root?.cancel();
      _root = null;
    }
    _clearMemory();
    _track(null);
  }

  void _clearMemory() {
    _scope = null;
    _debounce?.cancel();
    _queue.clear();
    if (_visible == _memory) _track(null);
    _memory?.cancel();
    _memory = null;
  }

  void startMemory(String scope, List<DetectionItem> items) {
    _clearMemory();
    _scope = previewPathKey(scope);
    for (final item in items) {
      if (item.detectionBoxes.isEmpty || item.path.isEmpty) continue;
      final camera = File(item.path).parent.path;
      _queue[previewPathKey(camera)] = camera;
    }
    _schedule();
  }

  // Invalidate the whole camera, including decisions for other burst groups.
  void edited(Iterable<String> paths) {
    final scope = _scope;
    if (scope == null || _closed) return;
    var changed = false;
    for (final path in paths) {
      final camera = File(path).parent.path;
      final key = previewPathKey(camera);
      if (key != scope && !key.startsWith('$scope/')) continue;
      _queue[key] = camera;
      changed = true;
      if (_memory != null && previewPathKey(_memory!.path) == key) {
        _memory!.cancel();
        _memory = null;
        _track(null);
      }
    }
    if (changed) _schedule(afterEdit: true);
  }

  void _schedule({bool afterEdit = false}) {
    _debounce?.cancel();
    if (_queue.isEmpty || _closed) return;
    _debounce = Timer(Duration(milliseconds: afterEdit ? 750 : 160), () {
      if (_memory == null) unawaited(_drain());
    });
  }

  late void Function(String camera, List<DetectionItem> marked) onMemory;
  late bool Function() canPublish;
  late void Function() onFailure;

  Future<void> _drain() async {
    var completed = 0;
    var failed = false;
    while (!_closed && _queue.isNotEmpty) {
      final camera = _queue.remove(_queue.keys.first)!;
      final op = _memory = PreviewOperation(camera, api);
      _track(op, camera: ++completed, cameras: completed + _queue.length);
      try {
        final items = await api.fetchPreviewMemory(camera, op.id, op.abort);
        // The server no longer has a progress record. A user can keep a
        // pending species selection indefinitely without us polling it.
        if (_visible == op) _track(null);
        while (!op.cancelled && !canPublish()) {
          await Future<void>.delayed(const Duration(milliseconds: 100));
        }
        if (!op.cancelled) onMemory(camera, items);
      } catch (error) {
        if (!op.cancelled) {
          failed = true;
          debugPrint('Background preview comparison failed: $error');
        }
      }
      if (op.cancelled || _memory != op) return;
      _memory = null;
      if (_visible == op) _track(null);
    }
    if (failed && !_closed) onFailure();
  }

  void dispose() {
    changeScope(cancelRoot: true);
    _closed = true;
    progress.dispose();
  }
}
