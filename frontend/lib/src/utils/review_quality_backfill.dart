import 'dart:async';

import 'package:flutter/foundation.dart' show listEquals;

import '../models/job.dart';
import 'dino_rejection.dart';
import 'media_file_types.dart';
import 'preview_change_refresh.dart';

typedef QualityBatchLoader =
    Future<Map<String, dynamic>> Function(
      String root,
      List<List<String>> tracks,
      Future<void> abort,
    );

/// Idle work for the current directory. No notification, mutation of detection
/// items, or refresh of open dialogs: only newly created reviews read results.
class ReviewQualityBackfill {
  ReviewQualityBackfill(this.load, this.canRun);

  final QualityBatchLoader load;
  final bool Function() canRun;
  final _metrics = <String, Map<String, dynamic>>{};
  Completer<void>? _stop;
  Timer? _timer;
  Completer<void>? _sleeping;
  static const _delay = Duration(milliseconds: 850);

  Map<String, dynamic>? lookup(String? id, List<dynamic> bbox, int? frame) {
    final data = _metrics[id];
    if (data == null ||
        data['frame_index'] != frame ||
        !listEquals(data['bbox'] as List?, bbox)) {
      return null;
    }
    return data;
  }

  void cancel() {
    _timer?.cancel();
    _timer = null;
    _sleeping?.complete();
    _sleeping = null;
    if (_stop?.isCompleted == false) _stop!.complete();
    _stop = null;
    _metrics.clear();
  }

  Future<void> _pause(Duration duration) {
    final gate = _sleeping = Completer<void>();
    _timer = Timer(duration, () {
      _sleeping = null;
      gate.complete();
    });
    return gate.future;
  }

  Map<String, dynamic> supplementView(Map<String, dynamic> view) {
    final bbox = view['bbox'];
    if (bbox is! List) return view;
    final id = view['observation_id'];
    final frame = view['frame_index'];
    if (id is! String || (frame != null && frame is! int)) return view;
    final data = lookup(id, bbox, frame as int?);
    if (data == null) return view;
    return {
      ...view,
      for (final key in [
        'review_sharpness',
        'review_track_cosine',
        'raw_det_conf',
        'width',
        'height',
      ])
        if (view[key] == null && data[key] != null) key: data[key],
    };
  }

  void schedule(String root, List<DetectionItem> items) {
    cancel();
    if (root.trim().isEmpty || items.isEmpty) return;
    final stop = _stop = Completer<void>();
    _timer = Timer(_delay, () => unawaited(_run(root, items, stop)));
  }

  Future<void> _run(
    String root,
    List<DetectionItem> items,
    Completer<void> stop,
  ) async {
    final groups = <(String, String, String), List<String>>{};
    final missing = <(String, String, String)>{};
    final seen = <String>{};
    var n = 0;
    // Yield while building the work list as well as between HTTP batches.
    Future<bool> ready() async {
      while (!stop.isCompleted && !canRun()) {
        await _pause(_delay);
      }
      return !stop.isCompleted;
    }

    if (!await ready()) return;
    for (final item in items) {
      if (item.isCachedPreview || item.isSequencePending) continue;
      final video = isVideoFileType(item.fileType);
      String? directory;
      for (final box in item.detectionBoxes) {
        if (++n % 256 == 0) {
          await Future<void>.delayed(Duration.zero);
          if (!await ready()) return;
        }
        final id = box.observationId;
        final track = box.trackId?.trim();
        if (track == null ||
            track.isEmpty ||
            id == null ||
            (!id.startsWith('dinov3:') && !id.startsWith('box:')) ||
            box.sequencePending == true ||
            !seen.add(id)) {
          continue;
        }
        final candidate = primaryDinoCandidate(box);
        final event =
            (candidate?['event_id'] ?? item.detectionData['event_id'] ?? '')
                .toString();
        final location =
            video || box.frameIndex != null || box.timestamp != null
            ? item.path
            : (directory ??= previewDirectoryKey(item.path));
        final key = (location, event, track);
        groups.putIfAbsent(key, () => []).add(id);
        final cosine = candidate?['review_track_cosine'];
        final sharpness =
            candidate?['review_sharpness'] ?? candidate?['sharpness'];
        if (cosine is! num ||
            !cosine.isFinite ||
            sharpness is! num ||
            !sharpness.isFinite) {
          missing.add(key);
        }
      }
    }

    var batch = <List<String>>[];
    var count = 0;
    Future<bool> submit() async {
      if (batch.isEmpty) return true;
      try {
        while (await ready()) {
          // Long videos can take more than two minutes on a camera card.
          // Scope cancellation still aborts the HTTP request immediately.
          final response = await load(root, batch, stop.future);
          if (stop.isCompleted) return false;
          if (response['busy'] == true) {
            await _pause(_delay);
            continue;
          }
          final values = response['metrics'];
          if (values is! Map) return false;
          for (final track in batch) {
            for (final id in track) {
              final value = values[id];
              if (value is Map<String, dynamic> && value['bbox'] is List) {
                _metrics[id] = value;
              }
            }
          }
          batch = [];
          count = 0;
          await _pause(const Duration(milliseconds: 120));
          return true;
        }
      } catch (_) {
        // Older/offline services and cancelled scopes use the existing scorer.
        if (!stop.isCompleted) stop.complete();
      }
      return false;
    }

    for (final key in missing) {
      final ids = groups[key]!;
      if (ids.length < 2) continue;
      // Keep each track intact up to the API limit. For longer recordings
      // use balanced windows so there is never a final one-frame group.
      final windows = (ids.length + 9999) ~/ 10000;
      for (var i = 0; i < windows; i++) {
        final members = windows == 1
            ? ids
            : ids.sublist(
                i * ids.length ~/ windows,
                (i + 1) * ids.length ~/ windows,
              );
        if (count + members.length > 64 && !await submit()) return;
        batch.add(members);
        count += members.length;
      }
    }
    await submit();
  }
}
