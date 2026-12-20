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

  static const double _padding = 8;
  static const double _numberWidth = 62;
  static const double _gap = 8;
  static const double width = 88 + _numberWidth + _gap + 4 * _padding;

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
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
              const Divider(height: 18),
            ],
            items: species,
            pending: pendingSpecies,
            pairedCounts: pendingQuantities,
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
            numeric: true,
            items: quantities,
            pending: pendingQuantities,
            onPressed: enabled ? onQuantity : null,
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
        child: Column(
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
                        key: ValueKey(
                          '${numeric ? 'quantity' : 'species'}-$value',
                        ),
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
  });

  final String label;
  final VoidCallback? onPressed;
  final double height;
  final bool active;
  final String? badge;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final foreground = active ? colors.onPrimary : colors.onSecondaryContainer;
    return Semantics(
      selected: active,
      child: Tooltip(
        message: label,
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
