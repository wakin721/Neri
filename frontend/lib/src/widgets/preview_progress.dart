import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

import '../utils/preview_work.dart';

/// Only this part of the title bar listens for progress updates.
class PreviewProgressStrip extends StatelessWidget {
  const PreviewProgressStrip({required this.progress, super.key});
  final ValueListenable<PreviewProgress?> progress;
  static const _gap = 12.0;
  static const _indicatorSize = 24.0;
  static const compactWidth = _gap + _indicatorSize;

  @override
  Widget build(BuildContext context) => ValueListenableBuilder(
    valueListenable: progress,
    builder: (context, value, _) {
      if (value == null) return const SizedBox.shrink();
      final background = value.camera > 0;
      final stage = switch (value.stage) {
        'listing' => '正在查找媒体文件',
        'indexing' => background ? '正在读取机位记录' : '正在读取已有识别结果',
        'preparing' => '正在整理照片和视频',
        'matching' => '后台比对误检记忆',
        _ => '正在接收识别结果',
      };
      // Matching also includes descriptor preparation and rule building.
      // Its work estimate is not a literal count of photos checked.
      final fraction = value.total > 0
          ? (value.done / value.total).clamp(0.0, 1.0)
          : null;
      final matching = value.stage == 'matching';
      final count = matching && fraction != null
          ? '约 ${(100 * value.done ~/ value.total).clamp(0, 100)}%'
          : value.total > 0
          ? '${value.done} / ${value.total}'
          : value.done > 0
          ? '已找到 ${value.done} 个文件'
          : '';
      final summary = count.isEmpty ? stage : '$stage  $count';
      final label = [
        summary,
        if (value.cameras > 1) '机位 ${value.camera}/${value.cameras}',
        if (background) '可继续校验',
      ].join('  ·  ');
      final theme = Theme.of(context);
      final colors = theme.colorScheme;
      final icon = Icon(
        background ? Icons.manage_search_rounded : Icons.folder_open_rounded,
        size: 18,
        color: colors.primary,
      );
      return Padding(
        padding: const EdgeInsetsDirectional.only(start: _gap),
        child: Tooltip(
          message: label,
          excludeFromSemantics: true,
          child: Semantics(
            label: label,
            excludeSemantics: true,
            child: LayoutBuilder(
              builder: (context, bounds) {
                final scale = (MediaQuery.textScalerOf(context).scale(12) / 12)
                    .clamp(1.0, double.infinity);
                final width = bounds.maxWidth / scale;
                if (width < 100) {
                  return SizedBox.square(
                    dimension: _indicatorSize,
                    child: fraction == null
                        ? icon
                        : CircularProgressIndicator(
                            value: fraction,
                            strokeWidth: 3,
                          ),
                  );
                }
                final text = switch (width) {
                  >= 295 => label,
                  >= 210 => summary,
                  >= 150 when matching && count.isNotEmpty => '误检比对  $count',
                  _ => count.isEmpty ? stage : count,
                };
                return Material(
                  color: colors.surfaceContainerLow,
                  shape: const StadiumBorder(),
                  child: Padding(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 12,
                      vertical: 8,
                    ),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        icon,
                        const SizedBox(width: 8),
                        Flexible(
                          child: Text(
                            text,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: theme.textTheme.labelMedium?.copyWith(
                              color: colors.onSurfaceVariant,
                              fontFeatures: const [
                                FontFeature.tabularFigures(),
                              ],
                            ),
                          ),
                        ),
                        if (fraction != null &&
                            width >= (value.cameras > 1 ? 440 : 370)) ...[
                          const SizedBox(width: 12),
                          SizedBox(
                            width: 72,
                            child: LinearProgressIndicator(value: fraction),
                          ),
                        ],
                      ],
                    ),
                  ),
                );
              },
            ),
          ),
        ),
      );
    },
  );
}
