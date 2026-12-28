import 'dart:math' as math;

import '../models/job.dart';
import 'media_file_types.dart';
import 'preview_change_refresh.dart';

/// Coverage of the smaller box catches fragments inside a much larger box.
/// This threshold is only for review. It never suppresses a detection.
const _reviewCoverage = .35;

/// Compare only boxes from the same media frame. Never infer a shared frame
/// for a movie that has neither frame numbers nor timestamps.
Map<String, Map<String, double>> reviewOverlaps(DetectionItem item) {
  final result = <String, Map<String, double>>{};
  _forEachOverlap(
    [
      for (final box in item.detectionBoxes)
        if (!box.autoExcluded && box.species != '空')
          ReviewBox<DetectionBox>(
            box,
            box.observationId?.trim() ?? '',
            item.path,
            box.bbox,
            frame: box.frameIndex,
            time: box.timestamp,
            video: isVideoFileType(item.fileType),
          ),
    ],
    (a, b, coverage) {
      if (a.id == b.id) return;
      if (a.id.isNotEmpty) (result[a.id] ??= {})[b.id] = coverage;
      if (b.id.isNotEmpty) (result[b.id] ??= {})[a.id] = coverage;
    },
  );
  return result;
}

/// A group operates on exact observations. Its owner may represent a longer
/// track, but is used only to navigate back to the existing review controls.
class ReviewBox<T> {
  ReviewBox(
    this.owner,
    this.id,
    this.path,
    this.bbox, {
    this.frame,
    this.time,
    bool? video,
  }) : video = video ?? isVideoFileType(path.split('.').last);
  final T owner;
  final String id, path;
  final List<double> bbox;
  final int? frame;
  final double? time;
  final bool video;
  double get area => (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]);
}

void _forEachOverlap<T>(
  Iterable<ReviewBox<T>> items,
  void Function(ReviewBox<T>, ReviewBox<T>, double) match,
) {
  final frames = <Object, List<ReviewBox<T>>>{};
  final paths = <String, String>{};
  for (final box in items) {
    final b = box.bbox;
    if (b.length != 4 ||
        !b.every((v) => v.isFinite) ||
        b[2] <= b[0] ||
        b[3] <= b[1]) {
      continue;
    }
    final frame = box.frame;
    final time = box.time;
    final key = frame != null && frame >= 0
        ? ('frame', frame)
        : time != null && time.isFinite && time >= 0
        ? ('time', time)
        : box.video
        ? null
        : 'photo';
    if (key != null) {
      final path = paths.putIfAbsent(box.path, () => previewPathKey(box.path));
      (frames[(path, key)] ??= []).add(box);
    }
  }
  for (final boxes in frames.values) {
    if (boxes.length < 2) continue;
    boxes.sort((a, b) => a.bbox[0].compareTo(b.bbox[0]));
    for (var i = 0; i < boxes.length; i++) {
      final a = boxes[i].bbox;
      final area = (a[2] - a[0]) * (a[3] - a[1]);
      for (var j = i + 1; j < boxes.length; j++) {
        final b = boxes[j].bbox;
        if (b[0] >= a[2]) break;
        final height = math.min(a[3], b[3]) - math.max(a[1], b[1]);
        if (height <= 0) continue;
        final smaller = math.min(area, (b[2] - b[0]) * (b[3] - b[1]));
        final coverage = (math.min(a[2], b[2]) - b[0]) * height / smaller;
        if (!coverage.isFinite || coverage < _reviewCoverage) continue;
        match(boxes[i], boxes[j], coverage);
      }
    }
  }
}

/// Keep the incoming sort order for cards. Union only within the same frame;
/// two tracks meeting on several frames share a card, never a write scope.
class ReviewStacks<T> {
  ReviewStacks(List<T> owners, Iterable<ReviewBox<T>> boxes) {
    final seen = <String>{};
    final valid = boxes.where(
      (b) => b.id.isNotEmpty && b.path.trim().isNotEmpty && seen.add(b.id),
    );
    final roots = <ReviewBox<T>, ReviewBox<T>>{};
    ReviewBox<T> root(ReviewBox<T> b) {
      var r = b;
      while (roots[r] != null && roots[r] != r) {
        r = roots[r]!;
      }
      while (b != r) {
        final next = roots[b]!;
        roots[b] = r;
        b = next;
      }
      return r;
    }

    _forEachOverlap(valid, (a, b, _) {
      final ra = root(a), rb = root(b);
      roots[ra] = ra;
      roots[rb] = ra;
    });
    final clusters = <ReviewBox<T>, List<ReviewBox<T>>>{};
    for (final box in roots.keys.toList()) {
      (clusters[root(box)] ??= []).add(box);
    }
    for (final group in clusters.values) {
      group.sort((a, b) {
        final d = b.area.compareTo(a.area);
        return d == 0 ? a.id.compareTo(b.id) : d;
      });
      for (final owner in group.map((b) => b.owner).toSet()) {
        (byOwner[owner] ??= []).add(group);
      }
    }
    // Do not transitively hide a different frame behind an unrelated owner.
    final shown = <T>{};
    for (final owner in owners) {
      if (shown.contains(owner)) continue;
      final group = byOwner[owner]?.first;
      if (group == null) {
        cards.add(owner);
        continue;
      }
      final cover = group.firstWhere((b) => !shown.contains(b.owner)).owner;
      cards.add(cover);
      cardGroups[cover] = group;
      for (final b in group) {
        if (shown.add(b.owner)) coverFor[b.owner] = cover;
      }
    }
  }
  final cards = <T>[];
  final coverFor = <T, T>{};
  final cardGroups = <T, List<ReviewBox<T>>>{};
  final byOwner = <T, List<List<ReviewBox<T>>>>{};
}
