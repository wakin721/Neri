import 'package:flutter/material.dart';
import 'package:flutter/gestures.dart';

import '../models/job.dart';
import '../utils/dino_rejection.dart';
import 'annotation_review.dart';
import 'rounded_scroll_viewport.dart';

class DinoRejectionScores extends StatelessWidget {
  const DinoRejectionScores({
    required this.boxes,
    this.detectionData,
    this.onLocate,
    this.locatedIndex,
    this.annotationReview,
    this.restoreSupported = false,
    super.key,
  });

  final List<DetectionBox> boxes;
  final ValueChanged<int>? onLocate;
  final int? locatedIndex;
  final Map<String, dynamic>? detectionData;
  final AnnotationReview? annotationReview;
  final bool restoreSupported;

  Map<dynamic, dynamic>? _rawBoxFor(DetectionBox box, int index) =>
      findRawDinoBox(box, index, detectionData?['检测框']);

  String _gateComparison(
    String label,
    double? score,
    double? threshold,
    bool? passed,
  ) {
    if (score == null) {
      return '$label 未记录';
    }
    final scoreText = score.toStringAsFixed(3);
    if (threshold == null) {
      if (passed == null) return '$label $scoreText / 门限 未记录';
      return '$label $scoreText / 门限 未记录（${passed ? '通过' : '未通过'}）';
    }
    final compared = score >= threshold;
    final op = compared ? '≥' : '<';
    final thresholdText = threshold.toStringAsFixed(3);
    if (passed != null && passed != compared) {
      final savedText = passed ? '通过' : '未通过';
      return '$label $scoreText $op 门限 $thresholdText（记录$savedText，与比较不一致）';
    }
    final outcome = (passed ?? compared) ? '通过' : '未通过';
    return '$label $scoreText $op 门限 $thresholdText（$outcome）';
  }

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      key: const ValueKey('dino-rejection-single-line'),
      height: 36,
      child: ScrollConfiguration(
        behavior: ScrollConfiguration.of(
          context,
        ).copyWith(dragDevices: PointerDeviceKind.values.toSet()),
        child: RoundedScrollViewport.singleChild(
          radius: 12,
          scrollDirection: Axis.horizontal,
          primary: false,
          child: Row(
            children: [
              const Tooltip(
                message:
                    'DINO 拒识判定分数（只读）\n以下为该图本次识别时记录的原始分数与当时门限，自动学习后不会覆盖历史判定。\n分数越低越易拒识；双门控模型要求单框和序列均通过，实验模型按事件门控接纳，TGEF 以分数 ≥ 阈值放行。\n点击条目可定位对应检测框，人工标空的框定位后可主动确认恢复；悬停可查看完整比较，内容较多时可横向拖动。',
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Text('拒识', style: TextStyle(fontWeight: FontWeight.w600)),
                    SizedBox(width: 4),
                    Icon(Icons.info_outline_rounded, size: 16),
                  ],
                ),
              ),
              if (annotationReview != null) ...[
                const SizedBox(width: 6),
                _scoreReviewBadge(
                  context,
                  annotationReview!,
                  key: ValueKey(
                    'dino-score-review-${annotationReview!.kindValue}',
                  ),
                ),
              ],
              const SizedBox(width: 8),
              if (boxes.isEmpty) const Text('暂无检测框', maxLines: 1),
              for (var i = 0; i < boxes.length; i++) ...[
                if (i > 0) const SizedBox(width: 8),
                _buildBoxRow(
                  context,
                  i,
                  dinoRejectionInfo(boxes[i], rawBox: _rawBoxFor(boxes[i], i)),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }

  Widget _scoreReviewBadge(
    BuildContext context,
    AnnotationReview review, {
    Key? key,
  }) {
    final colorScheme = Theme.of(context).colorScheme;
    final color = review.isConflict ? colorScheme.error : colorScheme.tertiary;
    return Tooltip(
      message: review.reason,
      child: Container(
        key: key,
        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
        decoration: BoxDecoration(
          color: color.withValues(alpha: 0.14),
          borderRadius: BorderRadius.circular(6),
          border: Border.all(color: color.withValues(alpha: 0.42)),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(
              review.isConflict
                  ? Icons.error_outline_rounded
                  : Icons.report_problem_rounded,
              size: 13,
              color: color,
            ),
            const SizedBox(width: 3),
            Text(
              review.label,
              maxLines: 1,
              softWrap: false,
              style: Theme.of(context).textTheme.bodySmall?.copyWith(
                color: color,
                fontWeight: FontWeight.w700,
                fontSize: 11,
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _gate(
    BuildContext context,
    String label,
    double? score,
    double? threshold,
    bool? passed,
  ) {
    final value = score?.toStringAsFixed(3) ?? '—';
    final boundary = threshold?.toStringAsFixed(3) ?? '—';
    final comparison = score != null && threshold != null
        ? (score >= threshold ? '≥' : '<')
        : '/';
    return Tooltip(
      message: _gateComparison(label, score, threshold, passed),
      child: Text(
        '$label $value $comparison $boundary',
        maxLines: 1,
        softWrap: false,
        style: Theme.of(context).textTheme.bodySmall,
      ),
    );
  }

  Widget _buildBoxRow(
    BuildContext context,
    int index,
    DinoBoxRejectionInfo info,
  ) {
    final theme = Theme.of(context);
    final colorScheme = theme.colorScheme;
    final box = boxes[index];
    final restorable = isConfirmedEmptyDinoBox(box);
    final reviewHit = annotationReview != null && restorable;
    final warningColor = reviewHit
        ? annotationReview!.isConflict
              ? colorScheme.error
              : colorScheme.tertiary
        : null;
    final statusColor = reviewHit
        ? warningColor!
        : info.finalRejected
        ? colorScheme.error
        : info.isImageLabeled
        ? colorScheme.secondary
        : colorScheme.primary;

    final selected = locatedIndex == index;
    final bbox = box.bbox;
    final canLocate =
        onLocate != null &&
        bbox.length >= 4 &&
        bbox.take(4).every((v) => v.isFinite) &&
        bbox[2] > bbox[0] &&
        bbox[3] > bbox[1];
    final row = Padding(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 5),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Text(
            '#${index + 1} ${info.finalLabel}',
            maxLines: 1,
            softWrap: false,
            style: theme.textTheme.bodySmall?.copyWith(
              fontWeight: FontWeight.w600,
              color: statusColor,
            ),
          ),
          if (reviewHit) ...[
            const SizedBox(width: 6),
            _scoreReviewBadge(
              context,
              annotationReview!,
              key: ValueKey('dino-review-box-$index'),
            ),
          ] else if (restoreSupported && restorable) ...[
            const SizedBox(width: 6),
            Tooltip(
              message: '人工标空框，点击定位后可主动确认恢复',
              child: Icon(
                Icons.restore_rounded,
                key: ValueKey('dino-restorable-box-$index'),
                size: 15,
                color: statusColor,
              ),
            ),
          ],
          const SizedBox(width: 10),
          if (info.classificationConfidence != null) ...[
            Tooltip(
              message: '当前框对最终候选物种的分类证据，仅用于比较，不是分类正确率。事件分数单独用于接纳或拒识。',
              child: Text(
                '分类证据 ${info.classificationConfidence!.toStringAsFixed(3)}',
                style: theme.textTheme.bodySmall,
              ),
            ),
            const SizedBox(width: 10),
          ],
          if (info.isDetectorCategory)
            Tooltip(
              message: '保留探测器识别出的人员／车辆类别，不参与动物序列的物种投票。',
              child: Text(
                '探测证据 ${info.rawDetConf?.toStringAsFixed(3) ?? '—'}',
                style: theme.textTheme.bodySmall,
              ),
            )
          else if (info.isTgefSingleGate)
            _gate(
              context,
              'TGEF',
              info.tgefScore,
              info.tgefThreshold,
              info.tgefPassed,
            )
          else if (info.isExperimentSingleGate)
            _gate(
              context,
              '实验事件',
              info.sequenceScore,
              info.sequenceThreshold,
              info.sequencePassed,
            )
          else if (info.isLegacySingleGate && info.legacyScore != null)
            _gate(
              context,
              '旧版门控',
              info.legacyScore,
              info.legacyThreshold,
              info.legacyPassed,
            )
          else ...[
            _gate(
              context,
              '单框',
              info.boxScore,
              info.boxThreshold,
              info.boxPassed,
            ),
            const SizedBox(width: 10),
            _gate(
              context,
              '序列',
              info.sequenceScore,
              info.sequenceThreshold,
              info.sequencePassed,
            ),
          ],
          if (info.hasInconsistentRecord) ...[
            const SizedBox(width: 8),
            Tooltip(
              message: '记录不一致，建议重新识别',
              child: Icon(
                Icons.warning_amber_rounded,
                size: 16,
                color: colorScheme.error,
              ),
            ),
          ],
        ],
      ),
    );
    final radius = BorderRadius.circular(8);
    return Material(
      color: selected
          ? colorScheme.secondaryContainer
          : reviewHit
          ? warningColor!.withValues(alpha: 0.08)
          : colorScheme.surfaceContainerHighest.withValues(alpha: 0.35),
      shape: RoundedRectangleBorder(
        borderRadius: radius,
        side: selected
            ? BorderSide(color: colorScheme.primary)
            : reviewHit
            ? BorderSide(color: warningColor!.withValues(alpha: 0.55))
            : BorderSide.none,
      ),
      child: canLocate
          ? Semantics(
              button: true,
              selected: selected,
              label: restorable
                  ? restoreSupported
                        ? '定位第 ${index + 1} 个检测框，人工标空，可确认恢复'
                        : '定位第 ${index + 1} 个检测框，人工标空'
                  : '定位第 ${index + 1} 个检测框',
              child: InkWell(
                key: ValueKey('locate-detection-$index'),
                borderRadius: radius,
                onTap: () => onLocate!(index),
                child: row,
              ),
            )
          : row,
    );
  }
}
