import 'package:flutter/material.dart';

import '../utils/species_search.dart';
import 'review_guide.dart';
import 'species_autocomplete.dart';

class ReviewSpeciesType extends StatelessWidget {
  const ReviewSpeciesType(this.type, {super.key});
  final String type;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Padding(
      padding: const EdgeInsets.only(top: 8),
      child: Text(
        '物种类型：${type.isEmpty ? '待补全' : type}',
        style: theme.textTheme.labelLarge?.copyWith(
          color: theme.colorScheme.primary,
        ),
      ),
    );
  }
}

/// Common species entry, selection summary and confirmation triggers.
/// The caller decides which labels, boxes and actions are permitted.
class ReviewLabelFooter extends StatelessWidget {
  const ReviewLabelFooter({
    super.key,
    required this.prefix,
    required this.count,
    required this.summaryText,
    required this.index,
    required this.controller,
    this.focusNode,
    required this.isAssignable,
    this.onAssign,
    this.onEmpty,
    this.submitButton,
    this.summaryIcon = Icons.undo_rounded,
    this.guide,
    this.compact = false,
    this.allowDirectEmpty = false,
    this.prefilled = false,
    this.onChanged,
    this.submitOnEnter = false,
  });

  final String prefix, summaryText;
  final int count;
  final SpeciesSearchIndex index;
  final TextEditingController controller;
  final FocusNode? focusNode;
  final IconData summaryIcon;

  /// Workflows that require a single action after checking representatives
  /// replace the normal mark-empty/assign pair without duplicating the layout.
  final Widget? submitButton;
  final bool Function(String) isAssignable;
  final VoidCallback? onAssign, onEmpty;
  final ReviewGuideStep? guide;
  final bool compact, allowDirectEmpty, prefilled, submitOnEnter;
  final ValueChanged<String>? onChanged;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final species = controller.text.trim();
    final resolved = index.resolve(species);
    final assignable = resolved != null && isAssignable(resolved);
    // A fuzzy or phonetic match alone must never mark a track empty.
    final markEmpty = allowDirectEmpty && species == '空';
    final colors = theme.colorScheme;
    final search = guideAction(
      guide,
      '$prefix-species-input',
      SpeciesAutocomplete(
        fieldKey: ValueKey('$prefix-species-input'),
        onChanged: onChanged,
        onSubmitted:
            submitOnEnter && count > 0 && assignable && onAssign != null
            ? (_) => onAssign!()
            : null,
        prefilledQuery: prefilled ? species : null,
        emptyQueryOptions: allowDirectEmpty ? const ['空'] : const [],
        index: index,
        controller: controller,
        focusNode: focusNode,
        direction: OptionsViewOpenDirection.up,
        decoration: InputDecoration(
          isDense: true,
          filled: true,
          fillColor: colors.surfaceContainer,
          prefixIcon: const Icon(Icons.search_rounded),
          hintText: allowDirectEmpty ? '输入物种名或「空」' : '搜索或输入物种名',
          helperText: markEmpty || (allowDirectEmpty && species.isEmpty)
              ? null
              : species.isEmpty
              ? '支持拼音、首字母或自定义物种'
              : resolved == null
              ? '请选择候选物种，或继续输入名称。'
              : compact && assignable && species == resolved
              ? null
              : assignable
              ? '将批量赋标为“$resolved”'
              : compact
              ? allowDirectEmpty
                    ? '请选择物种或「空」。'
                    : '请输入明确物种名。'
              : '“空 / Unknown”请使用批量标空，或输入明确物种名。',
          helperStyle: theme.textTheme.bodySmall?.copyWith(
            color: species.isNotEmpty && !assignable
                ? colors.error
                : colors.onSurfaceVariant,
          ),
          helperMaxLines: 2,
          enabledBorder: OutlineInputBorder(
            borderRadius: BorderRadius.circular(28),
            borderSide: BorderSide.none,
          ),
          focusedBorder: OutlineInputBorder(
            borderRadius: BorderRadius.circular(28),
            borderSide: BorderSide(color: colors.primary, width: 2),
          ),
          suffixIcon: species.isEmpty
              ? null
              : IconButton(
                  key: ValueKey('$prefix-species-clear'),
                  tooltip: '清空物种输入',
                  onPressed: () {
                    onChanged?.call('');
                    controller.clear();
                    focusNode?.requestFocus();
                  },
                  icon: const Icon(Icons.clear_rounded, size: 18),
                ),
        ),
      ),
      radius: 18,
    );
    final summary = Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Icon(summaryIcon, size: 17, color: colors.onSurfaceVariant),
        const SizedBox(width: 6),
        Flexible(
          child: Semantics(
            liveRegion: true,
            child: Text(
              summaryText,
              key: ValueKey('$prefix-selected-summary'),
              maxLines: compact ? null : 2,
              overflow: compact ? TextOverflow.clip : TextOverflow.ellipsis,
              style: theme.textTheme.bodySmall?.copyWith(
                color: colors.onSurfaceVariant,
              ),
            ),
          ),
        ),
      ],
    );
    final cancel = TextButton(
      key: ValueKey('$prefix-cancel'),
      style: TextButton.styleFrom(visualDensity: VisualDensity.standard),
      onPressed: () => Navigator.of(context).pop(),
      child: const Text('取消'),
    );
    final emptyButton = FilledButton.tonalIcon(
      key: ValueKey('$prefix-mark-empty-button'),
      onPressed: count == 0 || guide != null ? null : onEmpty,
      style: FilledButton.styleFrom(
        foregroundColor: markEmpty ? colors.onError : colors.onErrorContainer,
        backgroundColor: markEmpty ? colors.error : colors.errorContainer,
        minimumSize: const Size(48, 48),
        padding: EdgeInsets.symmetric(horizontal: compact ? 12 : 16),
        visualDensity: VisualDensity.standard,
        shape: const StadiumBorder(),
      ),
      icon: const Icon(Icons.block_rounded, size: 18),
      label: Text('批量标空（$count 框）', textAlign: TextAlign.center),
    );
    final assignButton = guideAction(
      guide,
      '$prefix-assign-species-button',
      FilledButton.icon(
        key: ValueKey('$prefix-assign-species-button'),
        onPressed:
            count == 0 ||
                !assignable ||
                (guide != null &&
                    guide?.target != '$prefix-assign-species-button')
            ? null
            : onAssign,
        style: FilledButton.styleFrom(
          minimumSize: const Size(48, 48),
          padding: EdgeInsets.symmetric(horizontal: compact ? 12 : 18),
          visualDensity: VisualDensity.standard,
          shape: const StadiumBorder(),
        ),
        icon: const Icon(Icons.sell_outlined, size: 18),
        label: Text('批量赋标（$count 框）', textAlign: TextAlign.center),
      ),
    );

    final actions = [
      cancel,
      if (submitButton == null) ...[
        emptyButton,
        assignButton,
      ] else
        submitButton!,
    ];
    return Material(
      color: colors.surface,
      borderRadius: BorderRadius.circular(24),
      child: Padding(
        padding: const EdgeInsets.fromLTRB(14, 12, 14, 10),
        child: LayoutBuilder(
          builder: (context, bounds) {
            final scale = MediaQuery.textScalerOf(context).scale(14) / 14;
            final width = bounds.maxWidth / scale;
            if (width >= (compact ? 900 : 914)) {
              return Row(
                children: [
                  Expanded(flex: compact ? 5 : 7, child: search),
                  const SizedBox(width: 18),
                  Expanded(flex: 4, child: summary),
                  Row(
                    mainAxisSize: MainAxisSize.min,
                    spacing: 6,
                    children: actions,
                  ),
                ],
              );
            }
            return Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                if (width >= 560)
                  Row(
                    children: [
                      Expanded(child: search),
                      const SizedBox(width: 12),
                      Expanded(child: summary),
                    ],
                  )
                else ...[
                  search,
                  const SizedBox(height: 8),
                  summary,
                ],
                const SizedBox(height: 6),
                Wrap(
                  alignment: WrapAlignment.end,
                  crossAxisAlignment: WrapCrossAlignment.center,
                  spacing: 6,
                  runSpacing: 4,
                  children: actions,
                ),
              ],
            );
          },
        ),
      ),
    );
  }
}
