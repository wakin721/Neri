import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'rounded_scroll_viewport.dart';

/// Pending species and quantities are ordered. The screen owns submission,
/// so a repeated quantity must still generate a separate press.
class QuickMarkPanel extends StatelessWidget {
  const QuickMarkPanel({
    super.key,
    required this.species,
    required this.quantities,
    required this.pendingSpecies,
    required this.pendingQuantities,
    required this.onSpecies,
    required this.onQuantity,
    required this.onCorrect,
    required this.onEmpty,
    required this.onOther,
    required this.onUndo,
    required this.undoTooltip,
    required this.enabled,
    this.boxCountLabel,
    this.selectedBoxOnly = false,
    this.autoCount = false,
    this.onToggleAutoCount,
    this.scopeLabel,
    this.scopeOptions = const {},
    this.selectedScope,
    this.onScopeChanged,
    this.completionSpecies,
    this.onReviewAnomalies,
    this.onComplete,
    this.scopedOnly = false,
  });

  final List<String> species;
  final List<String> quantities;
  final List<String> pendingSpecies;
  final List<String> pendingQuantities;
  final ValueChanged<String> onSpecies;
  final ValueChanged<String> onQuantity;
  final VoidCallback onCorrect;
  final VoidCallback onEmpty;
  final VoidCallback onOther;
  final VoidCallback? onUndo;
  final String undoTooltip;
  final bool enabled;
  final String? boxCountLabel;
  final bool selectedBoxOnly;
  final bool autoCount;
  final VoidCallback? onToggleAutoCount;
  final String? scopeLabel;
  final Map<String, String> scopeOptions;
  final String? selectedScope;
  final ValueChanged<String>? onScopeChanged;
  final String? completionSpecies;
  final VoidCallback? onReviewAnomalies;
  final VoidCallback? onComplete;
  final bool scopedOnly;

  static const double _padding = 8;
  static const double _numberWidth = 62;
  static const double _gap = 8;
  static const double width = 88 + _numberWidth + _gap + 4 * _padding;

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final completionSpeciesName = completionSpecies?.trim();
    final completionLabel = onReviewAnomalies != null
        ? '审核异常目标'
        : completionSpeciesName != null &&
              completionSpeciesName.isNotEmpty &&
              onComplete != null
        ? '补全为$completionSpeciesName并确认'
        : null;
    return Row(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Expanded(
          child: _MarkColumn(
            label: '物种',
            header: [
              _MarkButton(label: '正确', onPressed: enabled ? onCorrect : null),
              const SizedBox(height: 6),
              _MarkButton(label: '空', onPressed: enabled ? onEmpty : null),
              if (completionLabel != null) ...[
                const SizedBox(height: 6),
                _CompleteSpeciesButton(
                  key: ValueKey(
                    onReviewAnomalies == null
                        ? 'quick-complete-species'
                        : 'quick-review-anomalies',
                  ),
                  label: completionLabel,
                  onPressed: enabled ? onReviewAnomalies ?? onComplete : null,
                ),
              ],
              const Divider(height: 18),
            ],
            items: species,
            pending: pendingSpecies,
            pairedCounts: pendingQuantities,
            minimumHeight: completionLabel == null ? null : 272,
            onPressed: enabled ? onSpecies : null,
            footer: _MarkButton(
              label: '其他',
              height: 40,
              onPressed: enabled ? onOther : null,
            ),
          ),
        ),
        const SizedBox(width: _gap),
        SizedBox(
          width: _numberWidth + 2 * _padding,
          child: _MarkColumn(
            label: '数量',
            header: [
              if (scopeOptions.isNotEmpty) ...[
                _ScopeMenuButton(
                  key: const ValueKey('quick-mark-scope'),
                  label: scopeLabel,
                  options: scopeOptions,
                  selectedScope: selectedScope,
                  enabled: enabled,
                  onChanged: onScopeChanged,
                ),
                const Divider(height: 14),
              ] else if (selectedBoxOnly) ...[
                _MarkButton(
                  key: const ValueKey('quick-mark-selected-box'),
                  label: '仅此框',
                  tooltip: '只标记选中的检测框。点击这里或画面空白处取消选框。',
                  active: true,
                  onPressed: enabled ? onToggleAutoCount : null,
                ),
                const Divider(height: 14),
              ] else if (boxCountLabel != null) ...[
                _MarkButton(
                  key: const ValueKey('quick-mark-auto-count'),
                  label: autoCount ? boxCountLabel! : '手动数量',
                  tooltip: autoCount
                      ? '单击物种逐图标记全部有效框，含筛选隐藏的框。视频按轨迹计数，跳过无有效框的文件。点击切换为手动数量或多物种。'
                      : '点击恢复按框计数，并清除待提交的选择',
                  active: autoCount,
                  onPressed: enabled ? onToggleAutoCount : null,
                ),
                const Divider(height: 14),
              ],
            ],
            numeric: true,
            items: quantities,
            pending: pendingQuantities,
            onPressed: enabled && !selectedBoxOnly && !scopedOnly
                ? onQuantity
                : null,
            footer: Center(
              child: IconButton.filledTonal(
                tooltip: undoTooltip,
                style: IconButton.styleFrom(
                  backgroundColor: colors.primaryContainer,
                  foregroundColor: colors.onPrimaryContainer,
                  minimumSize: const Size.square(40),
                  fixedSize: const Size.square(40),
                  tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                  visualDensity: VisualDensity.standard,
                  shape: const CircleBorder(),
                ),
                onPressed: enabled ? onUndo : null,
                icon: const Icon(Icons.undo_rounded, size: 20),
              ),
            ),
          ),
        ),
      ],
    );
  }
}

class _MarkColumn extends StatelessWidget {
  const _MarkColumn({
    required this.label,
    required this.items,
    required this.pending,
    required this.onPressed,
    required this.footer,
    this.header = const [],
    this.minimumHeight,
    this.pairedCounts = const [],
    this.numeric = false,
  });

  final String label;
  final List<Widget> header;
  final List<String> items;
  final List<String> pending;
  final List<String> pairedCounts;
  final ValueChanged<String>? onPressed;
  final Widget footer;
  final double? minimumHeight;
  final bool numeric;

  String? _badge(String value, int order) {
    if (order < 0 || pending.length < 2) return null;
    if (numeric) {
      final repeats = pending.where((q) => q == value).length;
      return repeats > 1 ? '×$repeats' : null;
    }
    return order < pairedCounts.length
        ? '#${order + 1} · ×${pairedCounts[order]}'
        : '#${order + 1}';
  }

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final buttonHeight = numeric ? 30.0 : 36.0;
    final content = Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        ...header,
        Expanded(
          child: Semantics(
            label: label,
            container: true,
            child: RoundedScrollViewport(
              radius: buttonHeight / 2,
              child: ListView.separated(
                key: PageStorageKey(
                  numeric ? 'mark-quantities' : 'mark-species',
                ),
                primary: false,
                padding: EdgeInsets.zero,
                itemCount: items.length,
                separatorBuilder: (_, _) => const SizedBox(height: 6),
                itemBuilder: (context, index) {
                  final value = items[index];
                  final order = pending.indexOf(value);
                  return _MarkButton(
                    key: ValueKey('${numeric ? 'quantity' : 'species'}-$value'),
                    label: value,
                    active: order >= 0,
                    height: buttonHeight,
                    badge: _badge(value, order),
                    onPressed: onPressed == null
                        ? null
                        : () => onPressed!(value),
                  );
                },
              ),
            ),
          ),
        ),
        const Divider(height: 14),
        footer,
      ],
    );
    return Card.filled(
      margin: EdgeInsets.zero,
      color: colors.surfaceContainerLow,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(26)),
      child: Padding(
        padding: const EdgeInsets.fromLTRB(
          QuickMarkPanel._padding,
          10,
          QuickMarkPanel._padding,
          8,
        ),
        child: LayoutBuilder(
          builder: (context, constraints) {
            final minHeight = minimumHeight;
            if (minHeight != null &&
                constraints.maxHeight.isFinite &&
                constraints.maxHeight < minHeight) {
              return SingleChildScrollView(
                child: SizedBox(height: minHeight, child: content),
              );
            }
            return content;
          },
        ),
      ),
    );
  }
}

class _ScopeMenuButton extends StatelessWidget {
  const _ScopeMenuButton({
    super.key,
    required this.label,
    required this.options,
    required this.selectedScope,
    required this.enabled,
    required this.onChanged,
  });

  final String? label;
  final Map<String, String> options;
  final String? selectedScope;
  final bool enabled;
  final ValueChanged<String>? onChanged;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final selectedTitle = selectedScope == null ? null : options[selectedScope];
    final explicitLabel = label?.trim();
    final anchorLabel = explicitLabel == null || explicitLabel.isEmpty
        ? selectedTitle ?? '范围'
        : explicitLabel;
    final media = MediaQuery.of(context);
    final menuWidth = (media.size.width - 24).clamp(160.0, 360.0).toDouble();
    final menuHeight = (media.size.height - 48).clamp(160.0, 360.0).toDouble();
    final canChange = enabled && onChanged != null;
    return Tooltip(
      message: anchorLabel,
      excludeFromSemantics: true,
      child: MenuAnchor(
        alignmentOffset: const Offset(0, 6),
        consumeOutsideTap: true,
        style: MenuStyle(
          minimumSize: WidgetStatePropertyAll(Size(menuWidth, 0)),
          maximumSize: WidgetStatePropertyAll(Size(menuWidth, menuHeight)),
        ),
        menuChildren: [
          for (final entry in options.entries)
            Semantics(
              selected: entry.key == selectedScope,
              child: MenuItemButton(
                key: ValueKey('quick-scope-${entry.key}'),
                style: MenuItemButton.styleFrom(
                  minimumSize: Size(menuWidth - 12, 48),
                  padding: const EdgeInsets.symmetric(
                    horizontal: 12,
                    vertical: 8,
                  ),
                  foregroundColor: entry.key == selectedScope
                      ? colors.onSecondaryContainer
                      : colors.onSurface,
                  backgroundColor: entry.key == selectedScope
                      ? colors.secondaryContainer
                      : Colors.transparent,
                  shape: entry.key == selectedScope
                      ? const StadiumBorder()
                      : RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(14),
                        ),
                  textStyle: theme.textTheme.labelLarge?.copyWith(
                    fontWeight: entry.key == selectedScope
                        ? FontWeight.w700
                        : FontWeight.w500,
                  ),
                ),
                leadingIcon: entry.key == selectedScope
                    ? const Icon(Icons.check_rounded, size: 20)
                    : const SizedBox(width: 20),
                onPressed: canChange
                    ? () {
                        HapticFeedback.selectionClick();
                        onChanged!(entry.key);
                      }
                    : null,
                child: ConstrainedBox(
                  constraints: BoxConstraints(maxWidth: menuWidth - 72),
                  child: Text(entry.value, softWrap: true),
                ),
              ),
            ),
        ],
        builder: (context, controller, child) {
          return Semantics(
            button: true,
            enabled: canChange,
            selected: selectedScope != null,
            child: SizedBox(
              height: 36,
              child: FilledButton.tonal(
                onPressed: canChange
                    ? () {
                        if (controller.isOpen) {
                          controller.close();
                        } else {
                          controller.open();
                        }
                      }
                    : null,
                style: FilledButton.styleFrom(
                  backgroundColor: colors.secondaryContainer,
                  foregroundColor: colors.onSecondaryContainer,
                  disabledBackgroundColor: colors.onSurface.withValues(
                    alpha: 0.12,
                  ),
                  disabledForegroundColor: colors.onSurface.withValues(
                    alpha: 0.38,
                  ),
                  minimumSize: Size.zero,
                  visualDensity: VisualDensity.standard,
                  tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                  padding: const EdgeInsets.symmetric(horizontal: 4),
                  textStyle: theme.textTheme.labelLarge?.copyWith(
                    fontWeight: FontWeight.w600,
                  ),
                ),
                child: FittedBox(
                  fit: BoxFit.scaleDown,
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Text(anchorLabel, maxLines: 1),
                      const SizedBox(width: 1),
                      const Icon(Icons.arrow_drop_down_rounded, size: 16),
                    ],
                  ),
                ),
              ),
            ),
          );
        },
      ),
    );
  }
}

class _CompleteSpeciesButton extends StatelessWidget {
  const _CompleteSpeciesButton({
    super.key,
    required this.label,
    required this.onPressed,
  });

  final String label;
  final VoidCallback? onPressed;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final baseStyle = theme.textTheme.labelLarge?.copyWith(
      fontWeight: FontWeight.w800,
      height: 1.15,
    );
    final fontSize = baseStyle?.fontSize ?? 14;
    final lineHeight = MediaQuery.textScalerOf(context).scale(fontSize) * 1.15;
    final buttonHeight = (lineHeight * 2 + 12)
        .clamp(44.0, double.infinity)
        .toDouble();
    return Tooltip(
      message: label,
      excludeFromSemantics: true,
      child: SizedBox(
        height: buttonHeight,
        child: FilledButton(
          onPressed: onPressed == null
              ? null
              : () {
                  HapticFeedback.selectionClick();
                  onPressed!();
                },
          style: FilledButton.styleFrom(
            backgroundColor: colors.primary,
            foregroundColor: colors.onPrimary,
            disabledBackgroundColor: colors.onSurface.withValues(alpha: 0.12),
            disabledForegroundColor: colors.onSurface.withValues(alpha: 0.38),
            minimumSize: Size.zero,
            visualDensity: VisualDensity.standard,
            tapTargetSize: MaterialTapTargetSize.shrinkWrap,
            padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 4),
            textStyle: baseStyle,
          ),
          child: Center(
            child: Text(
              label,
              maxLines: 2,
              softWrap: true,
              textAlign: TextAlign.center,
              overflow: TextOverflow.ellipsis,
            ),
          ),
        ),
      ),
    );
  }
}

class _MarkButton extends StatelessWidget {
  const _MarkButton({
    super.key,
    required this.label,
    required this.onPressed,
    this.height = 36,
    this.active = false,
    this.badge,
    this.tooltip,
  });

  final String label;
  final VoidCallback? onPressed;
  final double height;
  final bool active;
  final String? badge;
  final String? tooltip;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final foreground = active ? colors.onPrimary : colors.onSecondaryContainer;
    return Semantics(
      selected: active,
      child: Tooltip(
        message: tooltip ?? label,
        excludeFromSemantics: true,
        child: SizedBox(
          height: height,
          child: FilledButton.tonal(
            onPressed: onPressed == null
                ? null
                : () {
                    HapticFeedback.selectionClick();
                    onPressed!();
                  },
            style: FilledButton.styleFrom(
              backgroundColor: active
                  ? colors.primary
                  : colors.secondaryContainer,
              foregroundColor: foreground,
              minimumSize: Size.zero,
              visualDensity: VisualDensity.standard,
              tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              padding: const EdgeInsets.symmetric(horizontal: 4),
              textStyle: theme.textTheme.labelLarge?.copyWith(
                fontWeight: active ? FontWeight.w700 : FontWeight.w500,
                fontFeatures: const [FontFeature.tabularFigures()],
              ),
            ),
            child: FittedBox(
              fit: BoxFit.scaleDown,
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Text(label, maxLines: 1),
                  if (badge != null)
                    Text(
                      badge!,
                      style: theme.textTheme.labelSmall?.copyWith(
                        color: foreground,
                        height: 1,
                      ),
                    ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}
