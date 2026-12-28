import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'expressive_dialog.dart';
import 'review_frame_dialog.dart';
import 'review_guide.dart';
import 'rounded_scroll_viewport.dart';

/// Shared frame for reviewing a set of detections. The calling workflow
/// owns selection policy, submission and its own confirmation safeguards.
class BatchReviewLayout extends StatelessWidget {
  const BatchReviewLayout({
    super.key,
    required this.dialogKey,
    required this.title,
    required this.subtitle,
    this.subtitleTooltip,
    this.headerAction,
    this.guide,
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
  final Widget? preview, headerAction;
  final ReviewGuideStep? guide;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final screen = MediaQuery.sizeOf(context);
    final compact = screen.width < 720 || screen.height < 600;
    final inset = compact ? 8.0 : 20.0;
    final gutter = compact ? 8.0 : 14.0;
    final titleRow = Row(
      children: [
        NeriEmblem(Icons.fact_check_rounded, size: compact ? 40 : 48),
        const SizedBox(width: 12),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Semantics(
                header: true,
                child: Text(
                  title,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style:
                      (compact
                              ? theme.textTheme.titleMedium
                              : theme.textTheme.titleLarge)
                          ?.copyWith(fontWeight: FontWeight.w700),
                ),
              ),
              Tooltip(
                message: subtitleTooltip ?? subtitle,
                child: Text(
                  subtitle,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: colors.onSurfaceVariant,
                  ),
                ),
              ),
            ],
          ),
        ),
        if (headerAction != null && !compact) ...[
          headerAction!,
          const SizedBox(width: 16),
        ],
        IconButton.filledTonal(
          tooltip: closeTooltip,
          style: IconButton.styleFrom(
            visualDensity: VisualDensity.standard,
            backgroundColor: colors.surface,
            foregroundColor: colors.onSurfaceVariant,
          ),
          onPressed: () => Navigator.of(context).pop(),
          icon: const Icon(Icons.close_rounded),
        ),
      ],
    );
    final grid = RoundedScrollCard(radius: 24, inset: 8, child: targets);
    final pane = preview;
    final content = LayoutBuilder(
      builder: (context, bounds) {
        if (pane == null) return grid;
        final detail = Material(
          color: colors.surfaceContainerLow,
          borderRadius: BorderRadius.circular(24),
          clipBehavior: Clip.antiAlias,
          child: pane,
        );
        if (bounds.maxWidth >= 840) {
          return Row(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Expanded(flex: 13, child: grid),
              SizedBox(width: gutter),
              Expanded(flex: 9, child: detail),
            ],
          );
        }
        final height = math.min(bounds.maxHeight * .48, 254.0);
        return Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            SizedBox(height: height, child: detail),
            SizedBox(height: gutter),
            Expanded(child: grid),
          ],
        );
      },
    );
    return Dialog(
      key: dialogKey,
      insetPadding: EdgeInsets.all(inset),
      backgroundColor: colors.surfaceContainer,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(28)),
      clipBehavior: Clip.antiAlias,
      child: SizedBox(
        width: (screen.width - inset * 2).clamp(320.0, 1180.0),
        height: (screen.height - inset * 2).clamp(420.0, 820.0),
        child: Padding(
          padding: EdgeInsets.all(gutter),
          child: LayoutBuilder(
            builder: (context, constraints) {
              final scale = MediaQuery.textScalerOf(context).scale(14) / 14;
              // In very short windows keep the controls and the review area
              // reachable without squeezing the preview into a zero-height row.
              // The view selector moves onto a second line at compact widths.
              final stackedHeader = compact && headerAction != null;
              final minimumHeight = switch (constraints.maxWidth) {
                < 560 when stackedHeader => 800.0,
                < 840 => stackedHeader ? 640.0 : 590.0,
                _ => 510.0,
              };
              final short =
                  constraints.maxHeight <
                  (minimumHeight + (guide == null ? 0 : 56)) *
                      scale.clamp(1, 1.8);
              final parts = Column(
                mainAxisSize: short ? MainAxisSize.min : MainAxisSize.max,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 4),
                    child: titleRow,
                  ),
                  if (stackedHeader) ...[
                    const SizedBox(height: 6),
                    Align(child: headerAction),
                  ],
                  SizedBox(height: compact ? 6 : 12),
                  controls,
                  SizedBox(height: gutter),
                  if (short)
                    SizedBox(
                      height: constraints.maxWidth < 840 ? 432 : 320,
                      child: content,
                    )
                  else
                    Expanded(child: content),
                  SizedBox(height: gutter),
                  footer,
                ],
              );
              final body = short
                  ? RoundedScrollViewport.singleChild(
                      radius: 20,
                      primary: false,
                      child: parts,
                    )
                  : parts;
              if (guide == null) return body;
              return Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  ReviewGuideBar(guide!),
                  const SizedBox(height: 8),
                  Expanded(child: body),
                ],
              );
            },
          ),
        ),
      ),
    );
  }
}

class BatchReviewControls extends StatelessWidget {
  const BatchReviewControls({
    super.key,
    required this.prefix,
    this.leading,
    this.lowFirst = false,
    this.onSort,
    this.showSelection = true,
    required this.thumbnailSize,
    required this.onSize,
    required this.onAll,
    required this.onInvert,
    required this.onClear,
    required this.selectedCount,
    required this.description,
    this.guide,
    this.badges = const [],
  });

  final String prefix, description;
  final ReviewGuideStep? guide;
  final Widget? leading;
  final bool lowFirst;
  final VoidCallback? onSort;
  final bool showSelection;
  final double thumbnailSize;
  final ValueChanged<double> onSize;
  final VoidCallback? onAll, onInvert, onClear;
  final int selectedCount;
  final List<Widget> badges;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    return Material(
      color: scheme.surface,
      borderRadius: BorderRadius.circular(22),
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
        child: LayoutBuilder(
          builder: (context, constraints) {
            final scaledWidth =
                constraints.maxWidth *
                14 /
                MediaQuery.textScalerOf(context).scale(14);
            final compact = scaledWidth < 710;
            Widget action(
              String key,
              IconData icon,
              String label,
              VoidCallback? callback,
            ) {
              void handle() {
                HapticFeedback.lightImpact();
                callback?.call();
              }

              final id = ValueKey('$prefix-$key');
              if (compact) {
                return IconButton(
                  key: id,
                  tooltip: label,
                  visualDensity: VisualDensity.standard,
                  onPressed: callback == null ? null : handle,
                  icon: Icon(icon, size: 20),
                );
              }
              return TextButton.icon(
                key: id,
                style: TextButton.styleFrom(
                  minimumSize: const Size(48, 48),
                  visualDensity: VisualDensity.standard,
                  padding: const EdgeInsets.symmetric(horizontal: 10),
                ),
                onPressed: callback == null ? null : handle,
                icon: Icon(icon, size: 19),
                label: Text(label),
              );
            }

            final actions = Wrap(
              crossAxisAlignment: WrapCrossAlignment.center,
              spacing: 2,
              children: [
                if (showSelection) ...[
                  guideAction(
                    guide,
                    '$prefix-select-all',
                    action('select-all', Icons.select_all_rounded, '全选', onAll),
                  ),
                  action(
                    'invert-selection',
                    Icons.flip_rounded,
                    '反选',
                    onInvert,
                  ),
                  action(
                    'clear-selection',
                    Icons.deselect_rounded,
                    '取消选择',
                    onClear,
                  ),
                ],
                Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 6),
                  child: ReviewChip(
                    label: '已选 $selectedCount 框',
                    emphasized: true,
                  ),
                ),
                ...badges,
              ],
            );
            final sort = Tooltip(
              message: description,
              child: FilledButton.tonalIcon(
                key: ValueKey('$prefix-sort-direction'),
                style: FilledButton.styleFrom(
                  minimumSize: const Size(48, 40),
                  visualDensity: VisualDensity.standard,
                  tapTargetSize: MaterialTapTargetSize.padded,
                  padding: const EdgeInsets.symmetric(horizontal: 14),
                  backgroundColor: scheme.surfaceContainer,
                  foregroundColor: scheme.onSurface,
                ),
                onPressed: () {
                  HapticFeedback.lightImpact();
                  onSort?.call();
                },
                icon: Icon(
                  lowFirst
                      ? Icons.arrow_upward_rounded
                      : Icons.arrow_downward_rounded,
                  size: 18,
                ),
                label: Text(lowFirst ? '从低到高' : '从高到低'),
              ),
            );
            final sizeControl = Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Tooltip(
                  message: '缩略图大小',
                  child: Icon(
                    Icons.photo_size_select_large_rounded,
                    size: 20,
                    color: scheme.onSurfaceVariant,
                  ),
                ),
                SizedBox(
                  width: compact ? 104 : 136,
                  child: Slider(
                    key: ValueKey('$prefix-thumbnail-size'),
                    value: thumbnailSize,
                    min: 100,
                    max: 200,
                    divisions: 10,
                    label: '${thumbnailSize.round()} px',
                    semanticFormatterCallback: (value) =>
                        '缩略图 ${value.round()} 像素',
                    onChanged: onSize,
                  ),
                ),
                Text(
                  '${thumbnailSize.round()}px',
                  style: theme.textTheme.labelMedium?.copyWith(
                    color: scheme.onSurfaceVariant,
                  ),
                ),
              ],
            );
            final tools = Wrap(
              spacing: 12,
              runSpacing: 4,
              crossAxisAlignment: WrapCrossAlignment.center,
              children: [
                if (leading != null) leading!,
                if (!compact && leading == null && description.isNotEmpty)
                  Text(
                    description,
                    key: ValueKey('$prefix-sort-description'),
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: scheme.onSurfaceVariant,
                    ),
                  ),
                if (onSort != null) sort,
                sizeControl,
              ],
            );
            return Wrap(
              alignment: WrapAlignment.spaceBetween,
              crossAxisAlignment: WrapCrossAlignment.center,
              spacing: 8,
              runSpacing: 4,
              children: [
                if (leading != null) tools,
                actions,
                if (leading == null) tools,
                if (leading != null)
                  Text(
                    description,
                    key: ValueKey('$prefix-sort-description'),
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: scheme.onSurfaceVariant,
                    ),
                  ),
              ],
            );
          },
        ),
      ),
    );
  }
}

const double defaultReviewThumbnailSize = 180;

double reviewImageHeight(double size) => (size * .84).clamp(68.0, 168.0);

SliverGridDelegate reviewGrid(double size) =>
    SliverGridDelegateWithMaxCrossAxisExtent(
      maxCrossAxisExtent: size + 16,
      // The card footer contains two metadata lines and up to two chips.
      // Keep enough room for its vertical padding at compact test and window
      // sizes instead of letting the footer overflow by a few pixels.
      mainAxisExtent: reviewImageHeight(size) + 94,
      crossAxisSpacing: 10,
      mainAxisSpacing: 10,
    );

/// Use the same circular marker and 48 dp hit area for every review grid.
/// A null value indicates a partially selected track.
class ReviewTileCheckbox extends StatelessWidget {
  const ReviewTileCheckbox({
    super.key,
    required this.checkboxKey,
    required this.label,
    required this.value,
    required this.onChanged,
  });

  final Key checkboxKey;
  final String label;
  final bool? value;
  final ValueChanged<bool?>? onChanged;

  @override
  Widget build(BuildContext context) => Stack(
    alignment: Alignment.center,
    children: [
      CircleAvatar(
        radius: 13,
        backgroundColor: Theme.of(context).colorScheme.surface,
      ),
      Checkbox(
        key: checkboxKey,
        value: value,
        tristate: value == null,
        semanticLabel: label,
        shape: const CircleBorder(),
        onChanged: onChanged,
        visualDensity: VisualDensity.standard,
        materialTapTargetSize: MaterialTapTargetSize.padded,
      ),
    ],
  );
}

class ReviewTile extends StatelessWidget {
  const ReviewTile({
    super.key,
    required this.active,
    required this.selected,
    required this.onTap,
    this.onCtrlTap,
    required this.child,
    this.onSecondaryTapUp,
    this.protected = false,
    this.excluded = false,
  });
  final bool active, selected, protected, excluded;
  final VoidCallback onTap;
  final VoidCallback? onCtrlTap;
  final GestureTapUpCallback? onSecondaryTapUp;
  final Widget child;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final fill = excluded
        ? Color.alphaBlend(
            scheme.errorContainer.withValues(alpha: .38),
            scheme.surface,
          )
        : active && selected
        ? scheme.primaryContainer
        : selected
        ? Color.alphaBlend(
            scheme.secondaryContainer.withValues(alpha: .55),
            scheme.surface,
          )
        : scheme.surface;
    return Semantics(
      selected: selected,
      button: true,
      child: Card(
        margin: EdgeInsets.zero,
        elevation: 0,
        color: protected ? scheme.surfaceContainer : fill,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(active ? 20 : 14),
          side: active
              ? BorderSide(color: scheme.primary, width: 2.5)
              : BorderSide.none,
        ),
        clipBehavior: Clip.antiAlias,
        child: InkWell(
          onTap: () => handleReviewPhotoTap(onTap: onTap, onExpand: onCtrlTap),
          onSecondaryTapUp: onSecondaryTapUp,
          child: child,
        ),
      ),
    );
  }
}

class ReviewChip extends StatelessWidget {
  const ReviewChip({
    super.key,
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
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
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
                Flexible(child: text),
              ],
            ),
    );
  }
}
