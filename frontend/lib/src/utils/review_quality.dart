import 'dart:math' as math;

import '../models/job.dart';
import 'dino_rejection.dart';

/// Per-crop evidence only. No image reads or model calls on dialog open.
class ReviewQuality {
  const ReviewQuality({
    this.confidence,
    this.sharpness,
    this.cosine,
    this.area = 0,
    this.clipped = false,
  });

  final double? confidence, sharpness, cosine;
  final double area;
  final bool clipped;

  static double? _finite(Object? value) =>
      value is num && value.isFinite ? value.toDouble() : null;

  factory ReviewQuality.forBox(
    DetectionItem item,
    DetectionBox box, {
    Map<String, dynamic>? supplement,
  }) {
    final candidate = primaryDinoCandidate(box);
    return ReviewQuality.fromMetrics(
      box.bbox,
      (item.width ?? 0) > 0
          ? item.width
          : _finite(supplement?['width'])?.toInt(),
      (item.height ?? 0) > 0
          ? item.height
          : _finite(supplement?['height'])?.toInt(),
      confidence:
          _finite(candidate?['raw_det_conf']) ??
          _finite(supplement?['raw_det_conf']) ??
          box.confidence,
      sharpness:
          _finite(candidate?['review_sharpness']) ??
          _finite(candidate?['sharpness']) ??
          supplement?['review_sharpness'],
      cosine:
          _finite(candidate?['review_track_cosine']) ??
          supplement?['review_track_cosine'],
    );
  }

  factory ReviewQuality.fromMetrics(
    List<double> bbox,
    int? width,
    int? height, {
    Object? confidence,
    Object? sharpness,
    Object? cosine,
  }) {
    var area = 0.0;
    var clipped = false;
    if (bbox.length == 4 && bbox.every((v) => v.isFinite)) {
      final normalized = bbox.every((v) => v.abs() <= 1);
      final w = normalized
          ? 1
          : (width ?? 0) > 0
          ? width
          : null;
      final h = normalized
          ? 1
          : (height ?? 0) > 0
          ? height
          : null;
      final x = w ?? 1;
      final y = h ?? 1;
      final left = bbox[0] / x, top = bbox[1] / y;
      final right = bbox[2] / x, bottom = bbox[3] / y;
      if (right > left && bottom > top) {
        final dx = w == null
            ? right - left
            : right.clamp(0, 1) - left.clamp(0, 1);
        final dy = h == null
            ? bottom - top
            : bottom.clamp(0, 1) - top.clamp(0, 1);
        area = (dx * dy).toDouble();
        clipped =
            left <= .015 ||
            top <= .015 ||
            (w != null && right >= .985) ||
            (h != null && bottom >= .985);
      }
    }
    return ReviewQuality(
      confidence: _finite(confidence)?.clamp(0.0, 1.0),
      sharpness: _finite(sharpness)?.abs(),
      cosine: _finite(cosine)?.clamp(-1.0, 1.0),
      area: area.isFinite ? area : 0,
      clipped: clipped,
    );
  }
}

/// Scores are relative to the same track. Missing cached signals receive the
/// track mean, so an older frame neither wins nor loses for missing metadata.
T reviewRepresentative<T>(
  List<T> members,
  ReviewQuality Function(T) quality, {
  bool Function(T next, T best)? breakTie,
}) {
  if (members.length == 1) return members.first;
  final metrics = members.map(quality).toList(growable: false);
  double mean(double? Function(ReviewQuality) get) {
    var sum = 0.0;
    var n = 0;
    for (final item in metrics) {
      final value = get(item);
      if (value != null) {
        sum += value;
        n++;
      }
    }
    return n == 0 ? 0 : sum / n;
  }

  final confidence = mean((m) => m.confidence);
  final sharpness = mean((m) => m.sharpness);
  final cosine = mean((m) => m.cosine);
  var maxArea = 0.0, maxInterior = 0.0, maxSharpness = 0.0;
  for (final m in metrics) {
    maxArea = math.max(maxArea, m.area);
    if (!m.clipped) maxInterior = math.max(maxInterior, m.area);
    maxSharpness = math.max(maxSharpness, m.sharpness ?? 0);
  }
  var best = members.first;
  var bestScore = double.negativeInfinity;
  for (var i = 0; i < metrics.length; i++) {
    final m = metrics[i];
    if (maxArea > 0 && m.area <= 0) continue;
    final area = maxArea > 0 ? m.area / maxArea : 0.0;
    // Same border and relative silhouette heuristic as track_completeness.
    final completeness = !m.clipped
        ? 1.0
        : maxInterior > 0
        ? (.65 * m.area / maxInterior).clamp(.15, .65)
        : .75 + .25 * area;
    final detail = maxSharpness > 0
        ? (m.sharpness ?? sharpness) / maxSharpness
        : 0.0;
    final score =
        .30 * (m.confidence ?? confidence) +
        .25 * detail +
        .20 * area +
        .15 * completeness +
        .10 * ((m.cosine ?? cosine) + 1) / 2;
    if (score > bestScore ||
        (score == bestScore && (breakTie?.call(members[i], best) ?? false))) {
      bestScore = score;
      best = members[i];
    }
  }
  return best;
}
