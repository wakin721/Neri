import 'dart:math' as math;

import 'package:flutter/material.dart';

/// Shared frame for reviewing a set of detections. The calling workflow
/// owns selection policy, submission and its own confirmation safeguards.
class BatchReviewLayout extends StatelessWidget {
  const BatchReviewLayout({
    super.key,
    required this.dialogKey,
    required this.title,
    required this.subtitle,
    this.subtitleTooltip,
    required this.closeTooltip,
    required this.controls,
    required this.targets,
    required this.preview,
    required this.footer,
  });

  final Key dialogKey;
  final String title, subtitle, closeTooltip;
  final String? subtitleTooltip;
  final Widget controls, targets, footer;
  final Widget? preview;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final screen = MediaQuery.sizeOf(context);
    final inset = screen.width < 640 ? 12.0 : 24.0;
    final caption = Text(
      subtitle,
      maxLines: 1,
      overflow: TextOverflow.ellipsis,
      style: theme.textTheme.bodySmall?.copyWith(
        color: theme.colorScheme.onSurfaceVariant,
      ),
    );
    return Dialog(
      key: dialogKey,
      insetPadding: EdgeInsets.all(inset),
      clipBehavior: Clip.antiAlias,
      child: SizedBox(
        width: (screen.width - inset * 2).clamp(320.0, 1180.0),
        height: (screen.height - inset * 2).clamp(420.0, 820.0),
        child: Column(
          children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 12, 8, 10),
              child: Row(
                children: [
                  Icon(
                    Icons.fact_check_rounded,
                    color: theme.colorScheme.primary,
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          title,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: theme.textTheme.titleLarge,
                        ),
                        const SizedBox(height: 2),
                        Tooltip(
                          message: subtitleTooltip ?? subtitle,
                          child: caption,
                        ),
                      ],
                    ),
                  ),
                  IconButton(
                    tooltip: closeTooltip,
                    onPressed: () => Navigator.of(context).pop(),
                    icon: const Icon(Icons.close_rounded),
                  ),
                ],
              ),
            ),
            const Divider(height: 1),
            controls,
            const Divider(height: 1),
            Expanded(
              child: LayoutBuilder(
                builder: (context, bounds) {
                  final pane = preview;
                  if (pane == null) return targets;
                  if (bounds.maxWidth >= 840) {
                    return Row(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        Expanded(flex: 13, child: targets),
                        const VerticalDivider(width: 1),
                        Expanded(flex: 9, child: pane),
                      ],
                    );
                  }
                  final height = math.min(
                    bounds.maxHeight * .5,
                    (bounds.maxHeight * .42).clamp(132.0, 260.0),
                  );
                  return Column(
                    children: [
                      SizedBox(height: height, child: pane),
                      const Divider(height: 1),
                      Expanded(child: targets),
                    ],
                  );
                },
              ),
            ),
            const Divider(height: 1),
            footer,
          ],
        ),
      ),
    );
  }
}

class BatchReviewControls extends StatelessWidget {
  const BatchReviewControls({
    super.key,
    required this.prefix,
    required this.leading,
    required this.lowFirst,
    required this.onSort,
    required this.thumbnailSize,
    required this.onSize,
    required this.onAll,
    required this.onInvert,
    required this.onClear,
    required this.selectedCount,
    required this.description,
    this.badges = const [],
  });

  final String prefix, description;
  final Widget leading;
  final bool lowFirst;
  final VoidCallback onSort;
  final double thumbnailSize;
  final ValueChanged<double> onSize;
  final VoidCallback? onAll, onInvert, onClear;
  final int selectedCount;
  final List<Widget> badges;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final style = TextButton.styleFrom(
      visualDensity: VisualDensity.compact,
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
      minimumSize: const Size(0, 30),
      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
    );
    return Padding(
      padding: const EdgeInsets.fromLTRB(12, 8, 12, 8),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Wrap(
            spacing: 12,
            runSpacing: 4,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              leading,
              TextButton.icon(
                key: ValueKey('$prefix-sort-direction'),
                style: style,
                onPressed: onSort,
                icon: Icon(
                  lowFirst ? Icons.arrow_upward : Icons.arrow_downward,
                  size: 16,
                ),
                label: Text(lowFirst ? '从低到高' : '从高到低'),
              ),
              Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Icon(
                    Icons.photo_size_select_large_rounded,
                    size: 18,
                    color: scheme.onSurfaceVariant,
                  ),
                  SizedBox(
                    width: 126,
                    child: Slider(
                      key: ValueKey('$prefix-thumbnail-size'),
                      value: thumbnailSize,
                      min: 100,
                      max: 200,
                      divisions: 10,
                      label: '${thumbnailSize.round()} px',
                      onChanged: onSize,
                    ),
                  ),
                  SizedBox(
                    width: 42,
                    child: Text(
                      '${thumbnailSize.round()}px',
                      textAlign: TextAlign.end,
                      style: theme.textTheme.labelSmall,
                    ),
                  ),
                ],
              ),
            ],
          ),
          const SizedBox(height: 4),
          Wrap(
            spacing: 2,
            runSpacing: 4,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              TextButton.icon(
                key: ValueKey('$prefix-select-all'),
                onPressed: onAll,
                style: style,
                icon: const Icon(Icons.select_all_rounded, size: 17),
                label: const Text('全选'),
              ),
              TextButton.icon(
                key: ValueKey('$prefix-invert-selection'),
                onPressed: onInvert,
                style: style,
                icon: const Icon(Icons.flip_rounded, size: 17),
                label: const Text('反选'),
              ),
              TextButton.icon(
                key: ValueKey('$prefix-clear-selection'),
                onPressed: onClear,
                style: style,
                icon: const Icon(Icons.deselect_rounded, size: 17),
                label: const Text('取消选择'),
              ),
              ReviewChip(label: '已选 $selectedCount 框', emphasized: true),
              ...badges,
            ],
          ),
          const SizedBox(height: 2),
          Text(
            description,
            key: ValueKey('$prefix-sort-description'),
            style: theme.textTheme.labelSmall?.copyWith(
              color: scheme.onSurfaceVariant,
            ),
          ),
        ],
      ),
    );
  }
}

double reviewImageHeight(double size) => (size * .68).clamp(68.0, 136.0);

SliverGridDelegate reviewGrid(double size) =>
    SliverGridDelegateWithMaxCrossAxisExtent(
      maxCrossAxisExtent: size + 16,
      mainAxisExtent: reviewImageHeight(size) + 86,
      crossAxisSpacing: 10,
      mainAxisSpacing: 10,
    );

class ReviewTile extends StatelessWidget {
  const ReviewTile({
    super.key,
    required this.active,
    required this.selected,
    required this.onTap,
    required this.child,
    this.protected = false,
    this.excluded = false,
  });
  final bool active, selected, protected, excluded;
  final VoidCallback onTap;
  final Widget child;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final borderColor = active
        ? scheme.primary
        : selected
        ? scheme.primary.withValues(alpha: 0.65)
        : excluded
        ? scheme.error.withValues(alpha: 0.65)
        : scheme.outlineVariant.withValues(alpha: 0.75);
    return Card(
      margin: EdgeInsets.zero,
      elevation: 0,
      color: selected
          ? scheme.secondaryContainer.withValues(alpha: .35)
          : protected
          ? scheme.surfaceContainerLow.withValues(alpha: .72)
          : scheme.surfaceContainerLow,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(14),
        side: BorderSide(color: borderColor, width: active ? 2 : 1),
      ),
      clipBehavior: Clip.antiAlias,
      child: InkWell(onTap: onTap, child: child),
    );
  }
}

class ReviewChip extends StatelessWidget {
  const ReviewChip({
    required this.label,
    this.emphasized = false,
    this.warning = false,
    this.icon,
  });

  final String label;
  final bool emphasized;
  final bool warning;
  final IconData? icon;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final foreground = warning
        ? scheme.onErrorContainer
        : emphasized
        ? scheme.onPrimaryContainer
        : scheme.onSurfaceVariant;
    final background = warning
        ? scheme.errorContainer
        : emphasized
        ? scheme.primaryContainer
        : scheme.surfaceContainerHighest;
    final text = Text(
      label,
      maxLines: 1,
      overflow: TextOverflow.ellipsis,
      style: theme.textTheme.labelSmall?.copyWith(
        color: foreground,
        fontWeight: warning || emphasized ? FontWeight.w600 : null,
      ),
    );
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
      decoration: BoxDecoration(
        color: background,
        borderRadius: BorderRadius.circular(999),
      ),
      child: icon == null
          ? text
          : Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Icon(icon, size: 12, color: foreground),
                const SizedBox(width: 3),
                text,
              ],
            ),
    );
  }
}
