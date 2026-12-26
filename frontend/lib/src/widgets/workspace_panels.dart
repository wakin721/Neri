import 'package:flutter/material.dart';

import '../models/job.dart';
import '../utils/species_search.dart';
import 'annotation_review.dart';
import 'app_menu_style.dart';
import 'dino_rejection_scores.dart';
import 'expressive_action_button.dart';
import 'expressive_dialog.dart';
import 'expressive_loading_indicator.dart';
import 'sequence_pending_notice.dart';

class WorkspaceEmptyState extends StatelessWidget {
  const WorkspaceEmptyState({
    required this.icon,
    required this.message,
    this.loading = false,
    this.onRefresh,
    super.key,
  });

  final IconData icon;
  final String message;
  final bool loading;
  final VoidCallback? onRefresh;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    return Center(
      child: SingleChildScrollView(
        primary: false,
        padding: const EdgeInsets.all(16),
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 440),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              NeriEntrance(
                initialScale: .84,
                child: loading
                    ? ExpressiveLoadingIndicator(icon: icon, size: 92)
                    : NeriEmblem(icon, size: 92),
              ),
              const SizedBox(height: 20),
              Semantics(
                liveRegion: loading,
                child: Text(
                  message,
                  textAlign: TextAlign.center,
                  style: theme.textTheme.titleLarge?.copyWith(
                    color: scheme.onSurface,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
              if (onRefresh != null) ...[
                const SizedBox(height: 20),
                ExpressiveActionButton(
                  onPressed: loading ? null : onRefresh,
                  icon: loading
                      ? const SizedBox.square(
                          dimension: 20,
                          child: CircularProgressIndicator(strokeWidth: 2),
                        )
                      : const Icon(Icons.refresh_rounded),
                  label: const Text('重新获取'),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}

/// Shared presentation of the populated preview and validation workspaces.
/// The screens own the filter values and decide which controls apply.
class WorkspaceResultPanel extends StatelessWidget {
  const WorkspaceResultPanel({
    required this.item,
    required this.summary,
    required this.showDetections,
    required this.onShowDetectionsChanged,
    required this.confidence,
    this.action,
    this.locatedIndex,
    this.onLocate,
    this.restoreSupported = false,
    this.reviewBanner,
    super.key,
  });

  final DetectionItem item;
  final String summary;
  final bool showDetections;
  final ValueChanged<bool> onShowDetectionsChanged;
  final WorkspaceConfidenceControls? confidence;
  final Widget? action;
  final int? locatedIndex;
  final ValueChanged<int>? onLocate;
  final bool restoreSupported;
  final Widget? reviewBanner;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    return Card.filled(
      margin: EdgeInsets.zero,
      color: scheme.surfaceContainerLow,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(24)),
      child: Padding(
        padding: const EdgeInsets.fromLTRB(16, 12, 16, 8),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              children: [
                const NeriEmblem(Icons.analytics_rounded, size: 36),
                const SizedBox(width: 10),
                Flexible(
                  child: Tooltip(
                    message: summary,
                    excludeFromSemantics: true,
                    child: Text(
                      summary,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.titleSmall?.copyWith(
                        fontWeight: FontWeight.w600,
                        color: scheme.onSurface,
                      ),
                    ),
                  ),
                ),
                SequencePendingNotice(item: item),
              ],
            ),
            const SizedBox(height: 10),
            LayoutBuilder(builder: _buildToolbar),
            if (reviewBanner != null) ...[
              const SizedBox(height: 8),
              reviewBanner!,
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildToolbar(BuildContext context, BoxConstraints constraints) {
    final width = constraints.maxWidth;
    final scale = MediaQuery.textScalerOf(context).scale(14) / 14;
    final labelStyle = Theme.of(context).textTheme.labelLarge;
    final toggle = MergeSemantics(
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Flexible(child: Text('显示结果', style: labelStyle)),
          const SizedBox(width: 4),
          Switch(value: showDetections, onChanged: onShowDetectionsChanged),
        ],
      ),
    );
    final trailing = action;
    final filterWidth = confidence == null
        ? 160.0
        : WorkspaceConfidenceControls.inlineWidth(scale);
    final toggleWidth = 80 + 64 * scale;
    final actionWidth = trailing == null ? 0.0 : 104 + 104 * scale;
    final inline = width >= toggleWidth + filterWidth + actionWidth;
    final filters =
        confidence ??
        DinoRejectionScores(
          boxes: item.detectionBoxes,
          detectionData: item.detectionData,
          annotationReview: annotationReviewFor(item),
          locatedIndex: locatedIndex,
          onLocate: onLocate,
          restoreSupported: restoreSupported,
        );
    if (inline) {
      return Row(
        children: [
          toggle,
          const SizedBox(width: 12),
          Expanded(child: filters),
          if (trailing != null) ...[const SizedBox(width: 12), trailing],
        ],
      );
    }
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Wrap(
          alignment: WrapAlignment.spaceBetween,
          crossAxisAlignment: WrapCrossAlignment.center,
          spacing: 12,
          runSpacing: 8,
          children: [toggle, ?trailing],
        ),
        const SizedBox(height: 8),
        filters,
      ],
    );
  }
}

class WorkspaceConfidenceControls extends StatelessWidget {
  const WorkspaceConfidenceControls({
    required this.speciesOptions,
    this.filterKey,
    required this.selectedSpecies,
    required this.globalOption,
    required this.onSpeciesChanged,
    required this.value,
    required this.onChanged,
    this.onChangeEnd,
    super.key,
  });

  final List<String> speciesOptions;
  final Key? filterKey;
  final String selectedSpecies;
  final String globalOption;
  final ValueChanged<String> onSpeciesChanged;
  final double value;
  final ValueChanged<double> onChanged;
  final ValueChanged<double>? onChangeEnd;

  // Reserve the menu and a usable slider track before fitting scaled labels.
  static double inlineWidth(double scale) => 280 + 100 * scale;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final label = value.toStringAsFixed(2);
    final selector = Wrap(
      spacing: 8,
      runSpacing: 8,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: [
        Text('置信度', style: theme.textTheme.labelLarge),
        SizedBox(
          width: 150,
          child: DropdownMenu<String>(
            key: filterKey,
            initialSelection: selectedSpecies,
            enableFilter: true,
            requestFocusOnTap: true,
            filterCallback: (entries, filter) {
              final query = filter.trim();
              if (query.isEmpty ||
                  entries.any(
                    (entry) =>
                        entry.value == selectedSpecies && entry.label == query,
                  )) {
                return entries;
              }
              final matches = SpeciesSearchIndex(
                entries.map((entry) => entry.label),
              ).search(query).toSet();
              return entries
                  .where((entry) => matches.contains(entry.label))
                  .toList();
            },
            expandedInsets: EdgeInsets.zero,
            label: const Text('物种'),
            menuStyle: appDropdownMenuStyle(context, minWidth: 150),
            dropdownMenuEntries: [
              for (final species in speciesOptions)
                DropdownMenuEntry<String>(
                  value: species,
                  label: species == globalOption ? '全局设置' : species,
                ),
            ],
            onSelected: (species) {
              if (species != null) onSpeciesChanged(species);
            },
          ),
        ),
      ],
    );
    final slider = Row(
      children: [
        Expanded(
          child: Semantics(
            label: '置信度',
            child: Slider(
              value: value,
              min: 0.05,
              max: 0.95,
              divisions: 90,
              label: label,
              onChanged: onChanged,
              onChangeEnd: onChangeEnd,
            ),
          ),
        ),
        Text(
          label,
          style: theme.textTheme.labelLarge?.copyWith(
            color: theme.colorScheme.primary,
            fontWeight: FontWeight.w700,
          ),
        ),
      ],
    );
    return LayoutBuilder(
      builder: (context, constraints) {
        final scale = MediaQuery.textScalerOf(context).scale(14) / 14;
        if (constraints.maxWidth < inlineWidth(scale)) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [selector, slider],
          );
        }
        return Row(
          children: [
            selector,
            const SizedBox(width: 12),
            Expanded(child: slider),
          ],
        );
      },
    );
  }
}
