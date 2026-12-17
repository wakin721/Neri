import 'package:flutter/material.dart';

import '../models/job.dart';

enum AnnotationReviewKind { conflict, risk }

class AnnotationReview {
  const AnnotationReview({required this.kind, required this.reason});

  final AnnotationReviewKind kind;
  final String reason;

  bool get isConflict => kind == AnnotationReviewKind.conflict;
  bool get isRisk => kind == AnnotationReviewKind.risk;
  String get kindValue => isConflict ? 'conflict' : 'risk';
  String get label => isConflict ? '标注冲突' : '疑似误标';
  String get defaultReason => isConflict
      ? '整图标注与检测框的人工标空记录不一致，请核对后恢复或修正标注。'
      : '检测框曾被人工标空但缺少整图复核，请确认是否恢复。';
}

AnnotationReview? annotationReviewFor(DetectionItem item) {
  final raw = item.detectionData['annotation_review'];
  if (raw is! Map) return null;
  final kindText = raw['kind']?.toString().trim().toLowerCase() ?? '';
  final kind = switch (kindText) {
    'conflict' => AnnotationReviewKind.conflict,
    'risk' => AnnotationReviewKind.risk,
    _ => null,
  };
  if (kind == null) return null;
  final rawReason = raw['reason']?.toString().trim() ?? '';
  final review = AnnotationReview(kind: kind, reason: rawReason);
  return AnnotationReview(
    kind: kind,
    reason: rawReason.isEmpty ? review.defaultReason : rawReason,
  );
}

bool isConfirmedEmptyDinoBox(DetectionBox box) {
  final status = box.feedbackStatus?.trim().toLowerCase();
  return status == 'confirmed' && box.species.trim() == '空';
}

bool _isEmptyLabel(String value) {
  final normalized = value.trim().toLowerCase();
  return normalized == '空' || normalized == 'empty';
}

String? _wholeImageSpecies(DetectionItem item) {
  final annotation = item.detectionData['image_annotation'];
  if (annotation is Map) {
    for (final key in const ['species', 'species_name', '物种名称', 'name']) {
      final value = annotation[key]?.toString().trim() ?? '';
      if (value.isNotEmpty) return value;
    }
  }
  final manual =
      item.validated == true ||
      item.detectionData['最低置信度']?.toString().trim() == '人工校验';
  if (!manual) return null;
  final summary = item.detectionData['物种名称']?.toString().trim() ?? '';
  return summary.isEmpty ? null : summary;
}

bool isConfirmedEmptyImage(DetectionItem item) {
  final annotation = item.detectionData['image_annotation'];
  if (annotation is Map) {
    final species = _wholeImageSpecies(item);
    if (species != null) return _isEmptyLabel(species);
  }
  final manual =
      item.validated == true ||
      item.detectionData['最低置信度']?.toString().trim() == '人工校验';
  if (!manual) return false;
  return _isEmptyLabel(item.detectionData['物种名称']?.toString().trim() ?? '');
}

bool _isReliableImageSpecies(String value) {
  final species = value.trim();
  if (species.isEmpty) return false;
  if (RegExp(r'[,，、;；\n]').hasMatch(species)) return false;
  final normalized = species.toLowerCase();
  const unreliable = {
    '空',
    'empty',
    'unknown',
    'unknow',
    '未检测',
    '未识别',
    '错误',
    '需人工校验',
    '未知鸟',
    '未知',
    '未知物种',
    '待确认',
    '待核实',
    '无',
  };
  return !unreliable.contains(normalized) && !unreliable.contains(species);
}

String? reliableImageAnnotationSpecies(DetectionItem item) {
  final species = _wholeImageSpecies(item);
  if (species == null || !_isReliableImageSpecies(species)) return null;
  return species.trim();
}

List<double>? restorePreviousBbox(DetectionBox box) {
  if (box.bbox.length != 4) return null;
  final bbox = box.bbox.take(4).toList(growable: false);
  if (bbox.any((value) => !value.isFinite)) return null;
  if (bbox[2] <= bbox[0] || bbox[3] <= bbox[1]) return null;
  return bbox;
}

class AnnotationReviewBanner extends StatelessWidget {
  const AnnotationReviewBanner({
    this.review,
    this.title,
    this.message,
    this.status,
    this.actionLabel,
    this.onAction,
    this.actionKey,
    this.actionIcon = Icons.restore_rounded,
    super.key,
  });

  final AnnotationReview? review;
  final String? title;
  final String? message;
  final String? status;
  final String? actionLabel;
  final VoidCallback? onAction;
  final Key? actionKey;
  final IconData actionIcon;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colorScheme = theme.colorScheme;
    final conflict = review?.isConflict ?? false;
    final risk = review?.isRisk ?? false;
    final background = conflict
        ? colorScheme.errorContainer
        : risk
        ? colorScheme.tertiaryContainer
        : colorScheme.surfaceContainerHighest.withValues(alpha: 0.62);
    final foreground = conflict
        ? colorScheme.onErrorContainer
        : risk
        ? colorScheme.onTertiaryContainer
        : colorScheme.onSurfaceVariant;
    final icon = conflict
        ? Icons.error_outline_rounded
        : risk
        ? Icons.report_problem_rounded
        : Icons.restore_rounded;
    final resolvedTitle = title ?? review?.label ?? '标注提示';
    final resolvedMessage = message ?? review?.reason ?? '';

    final action = actionLabel;
    return Container(
      key: ValueKey('annotation-review-${review?.kindValue ?? 'manual-empty'}'),
      width: double.infinity,
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        color: background,
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: foreground.withValues(alpha: 0.24)),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.center,
        children: [
          Icon(icon, size: 20, color: foreground),
          const SizedBox(width: 8),
          Expanded(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  resolvedTitle,
                  style: theme.textTheme.labelLarge?.copyWith(
                    color: foreground,
                    fontWeight: FontWeight.w700,
                  ),
                ),
                if (resolvedMessage.isNotEmpty) ...[
                  const SizedBox(height: 2),
                  Text(
                    resolvedMessage,
                    softWrap: true,
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: foreground,
                      height: 1.35,
                    ),
                  ),
                ],
                if (status != null) ...[
                  const SizedBox(height: 2),
                  Tooltip(
                    message: status!,
                    child: Text(
                      status!,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: foreground,
                        height: 1.35,
                      ),
                    ),
                  ),
                ],
              ],
            ),
          ),
          if (action != null) ...[
            const SizedBox(width: 8),
            TextButton.icon(
              key: actionKey,
              onPressed: onAction,
              style: TextButton.styleFrom(
                foregroundColor: foreground,
                disabledForegroundColor: foreground.withValues(alpha: 0.45),
                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                minimumSize: const Size(0, 36),
                tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                visualDensity: VisualDensity.compact,
              ),
              icon: Icon(actionIcon, size: 18),
              label: Text(action),
            ),
          ],
        ],
      ),
    );
  }
}
