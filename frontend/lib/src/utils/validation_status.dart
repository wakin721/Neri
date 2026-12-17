import '../models/job.dart';

enum ReviewState {
  complete,
  empty,
  partial,
  review,
  pending;

  bool get completed => this == complete || this == empty;
}

bool _emptyName(String name) =>
    const {'空', 'empty', '无'}.contains(name.trim().toLowerCase());

bool _resolved(String name) => !const {
  '',
  'unknown',
  'unknow',
  '未知物种',
  '待确认',
  '待核实',
  '拒识/unknown',
  '未知',
}.contains(name.trim().toLowerCase());

// Old preview snapshots and in-flight inference results lack review_status.
// Count the original boxes before confidence filtering or automatic exclusion.
ReviewState _legacyState(DetectionItem item) {
  final data = item.detectionData;
  final annotation = data['image_annotation'];
  final manual =
      annotation is Map &&
      (annotation['source'] == 'human' ||
          annotation.keys.any(const {'species', '物种', 'label'}.contains));
  final label = manual
      ? annotation['species'] ?? annotation['物种'] ?? annotation['label']
      : data['物种名称'] ?? data['物种'];
  // Early snapshots retained only a file flag and summary.
  // Never promote a bare flag when the original box records are available.
  final legacyFlag =
      item.validated == true &&
      !data.containsKey('检测框') &&
      _resolved(label?.toString() ?? '');
  final whole = manual || legacyFlag || data['最低置信度'] == '人工校验';
  final count = manual ? annotation['count'] : data['物种数量'];
  final wholeEmpty =
      whole &&
      (_emptyName(label?.toString() ?? '') || num.tryParse('$count') == 0);
  final raw = data['检测框'];
  final hasRaw = raw is List && raw.isNotEmpty;
  final total = hasRaw ? raw.length : item.detectionBoxes.length;
  var checked = 0;
  var empty = 0;
  for (var i = 0; i < total; i++) {
    final entry = hasRaw ? raw[i] : null;
    if (hasRaw && entry is! Map) continue;
    final box = hasRaw ? null : item.detectionBoxes[i];
    final status = entry?['feedback_status'] ?? box?.feedbackStatus;
    final name = (entry?['物种'] ?? entry?['species'] ?? box?.species ?? '')
        .toString();
    if ((status != 'confirmed' && status != 'image_label') ||
        !_resolved(name)) {
      continue;
    }
    checked++;
    if (_emptyName(name)) {
      empty++;
    } else if (wholeEmpty &&
        status == 'confirmed' &&
        entry?['label_source'] != 'image_annotation') {
      return ReviewState.review;
    }
  }
  if (whole) {
    if (wholeEmpty) return ReviewState.empty;
    if (!_resolved(label?.toString() ?? '')) return ReviewState.review;
    if (empty > 0 && empty == total) {
      return ReviewState.review;
    }
    return ReviewState.complete;
  }
  if (checked == 0) return ReviewState.pending;
  if (checked < total) return ReviewState.partial;
  return empty == total ? ReviewState.empty : ReviewState.complete;
}

// Edits, undo and metadata hydration replace the immutable DetectionItem.
// Share one calculation across the bucket, file list and summary for that item.
final _states = Expando<ReviewState>();
const validationVideoTypes = {
  'mp4',
  'avi',
  'mov',
  'mkv',
  'wmv',
  'flv',
  'webm',
  'm4v',
  'ts',
};

extension ValidationStatus on DetectionItem {
  ReviewState get effectiveReview => _states[this] ??= _resolveReview();

  ReviewState _resolveReview() {
    final issue = detectionData['annotation_review'];
    if (issue is Map &&
        (issue['kind'] == 'risk' || issue['kind'] == 'conflict')) {
      return ReviewState.review;
    }
    return switch (reviewStatus) {
      'complete' => ReviewState.complete,
      'empty' => ReviewState.empty,
      'partial' => ReviewState.partial,
      'review' => ReviewState.review,
      'pending' => ReviewState.pending,
      _ => _legacyState(this),
    };
  }

  // This exception applies only alongside reviewed photos in a burst. It
  // must never change a video's own validation flag or authorize deletion.
  bool get sampledWithoutTarget {
    if (!validationVideoTypes.contains(fileType.toLowerCase())) {
      return false;
    }
    final d = detectionData;
    if (d['sampled_frames'] is! List ||
        (d['sampled_frames'] as List).isEmpty ||
        d['sequence_completed'] != true ||
        d['sequence_status'] != 'complete' ||
        d['sequence_pending'] == true ||
        d['video_mode'] != 'fast' ||
        d['物种名称'] != '空' ||
        error != null ||
        d['error'] != null ||
        detectionBoxes.isNotEmpty ||
        confidence != null ||
        species.any((name) => !_emptyName(name)) ||
        effectiveReview != ReviewState.pending) {
      return false;
    }
    final total = d['total_frames'];
    if (total is! num || total <= 0 || d['total_frames_processed'] != total) {
      return false;
    }
    for (final key in const [
      '检测框',
      '分类候选项',
      'tracks',
      'video_tracks',
      'all_classes',
      'all_confidences',
      'species_votes',
    ]) {
      final value = d[key];
      if (value != null &&
          !(value is List && value.isEmpty || value is Map && value.isEmpty)) {
        return false;
      }
    }
    return true;
  }

  String reviewSummary(String confidence) => switch (effectiveReview) {
    ReviewState.complete || ReviewState.empty => '人工校验',
    ReviewState.partial => '部分校验',
    ReviewState.review => '待复核',
    ReviewState.pending => sampledWithoutTarget ? '抽帧未检出' : confidence,
  };
}
