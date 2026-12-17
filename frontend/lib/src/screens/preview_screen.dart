import 'dart:async';

import 'package:flutter/material.dart';

import '../models/job.dart';
import '../utils/dino_rejection.dart';
import '../widgets/annotation_review.dart';
import '../widgets/dino_rejection_scores.dart';
import '../utils/detection_species.dart';
import '../widgets/app_menu_style.dart';
import '../widgets/detection_media_viewer.dart';
import '../widgets/selectable_list_card.dart';
import '../widgets/sequence_pending_notice.dart';
import '../widgets/workspace_split_metrics.dart';
import '../utils/species_search.dart';
import '../utils/validation_status.dart';

const previewAllSpeciesLabel = '全局设置';

class PreviewScreen extends StatefulWidget {
  const PreviewScreen({
    required this.inputPath,
    required this.items,
    required this.selectedIndex,
    required this.selectedItem,
    required this.speciesTypes,
    required this.useCombinedConfidence,
    required this.showDetections,
    required this.onShowDetectionsChanged,
    required this.selectedSpeciesFilter,
    required this.onSpeciesFilterChanged,
    required this.confidenceThreshold,
    required this.onConfidenceThresholdChanged,
    required this.detecting,
    required this.loading,
    required this.onDetectCurrentImage,
    required this.onSelected,
    required this.onLoadMetadata,
    required this.onRefresh,
    required this.onOpenExternal,
    super.key,
  });

  final String inputPath;
  final List<DetectionItem> items;
  final int selectedIndex;
  final DetectionItem? selectedItem;
  final Map<String, String> speciesTypes;
  final bool useCombinedConfidence;
  final bool showDetections;
  final ValueChanged<bool> onShowDetectionsChanged;
  final String selectedSpeciesFilter;
  final ValueChanged<String> onSpeciesFilterChanged;
  final double confidenceThreshold;
  final ValueChanged<double> onConfidenceThresholdChanged;
  final bool detecting;
  final bool loading;
  final ValueChanged<DetectionItem> onDetectCurrentImage;
  final void Function(int index, DetectionItem item) onSelected;
  final Future<void> Function(DetectionItem item) onLoadMetadata;
  final Future<void> Function() onRefresh;
  final void Function(String path) onOpenExternal;

  @override
  State<PreviewScreen> createState() => _PreviewScreenState();
}

class _PreviewScreenState extends State<PreviewScreen> {
  DetectionBoxFocus? _scoreFocus;

  @override
  void didUpdateWidget(PreviewScreen oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!widget.showDetections ||
        !(_scoreFocus?.matches(widget.selectedItem) ?? false)) {
      _scoreFocus = null;
    }
  }

  DetectionItem? _filteredItem;
  (String, double)? _filterKey;
  List<DetectionBox> _filteredBoxes = const [];

  @override
  Widget build(BuildContext context) {
    if (widget.items.isEmpty) {
      return Padding(
        padding: const EdgeInsets.all(16),
        child: _EmptyPreviewState(
          inputPath: widget.inputPath,
          loading: widget.loading,
          onRefresh: widget.onRefresh,
        ),
      );
    }

    return Padding(
      padding: const EdgeInsets.all(previewPagePadding),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          if (widget.items.isEmpty)
            Text(
              widget.inputPath.isEmpty ? '请先在开始界面设置输入文件夹。' : '该输入文件夹中暂无可预览图像。',
            )
          else
            Expanded(
              child: LayoutBuilder(
                builder: (context, constraints) {
                  return _buildWorkspace(context, constraints);
                },
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildWorkspace(BuildContext context, BoxConstraints constraints) {
    final availableWidth = constraints.maxWidth;
    final safeIndex = widget.selectedIndex
        .clamp(0, widget.items.length - 1)
        .toInt();
    final item = widget.selectedItem ?? widget.items[safeIndex];
    final useHorizontalLayout = availableWidth >= 900;

    if (useHorizontalLayout) {
      final listWidth = previewLeadingPaneWidth(availableWidth);
      return Row(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          SizedBox(width: listWidth, child: _buildFileList(context)),
          const VerticalDivider(width: previewWorkspaceDividerWidth),
          Expanded(child: _buildPreviewDetail(context, item)),
        ],
      );
    }

    final preferredListHeight = availableWidth < 600 ? 220.0 : 280.0;
    final listHeight = (constraints.maxHeight * 0.35)
        .clamp(0.0, preferredListHeight)
        .toDouble();
    return Column(
      children: [
        SizedBox(height: listHeight, child: _buildFileList(context)),
        const SizedBox(height: 16),
        Expanded(child: _buildPreviewDetail(context, item)),
      ],
    );
  }

  Widget _buildFileList(BuildContext context) {
    final colorScheme = Theme.of(context).colorScheme;
    final selectedPath =
        widget.selectedItem?.path ??
        (widget.items.isEmpty
            ? null
            : widget
                  .items[widget.selectedIndex
                      .clamp(0, widget.items.length - 1)
                      .toInt()]
                  .path);
    return SelectableListCard<DetectionItem>(
      items: widget.items,
      selectedIndex: widget.selectedIndex,
      leadingBuilder: (item) => Icon(_previewFileIcon(item)),
      titleBuilder: (item) => item.filename,
      subtitleBuilder: _finalResultLabel,
      trailingBuilder: (item) {
        final selected = item.path == selectedPath;
        final review = annotationReviewFor(item);
        if (!selected && item.error == null && review == null) return null;
        return Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            if (item.error != null)
              Icon(
                Icons.error_outline_rounded,
                color: colorScheme.error,
                size: 20,
              ),
            if (review != null) ...[
              if (item.error != null) const SizedBox(width: 6),
              Tooltip(
                message: review.reason,
                child: Icon(
                  review.isConflict
                      ? Icons.error_outline_rounded
                      : Icons.report_problem_rounded,
                  color: colorScheme.error,
                  size: 20,
                ),
              ),
            ],
            if (selected) ...[
              if (item.error != null || review != null)
                const SizedBox(width: 6),
              Icon(
                Icons.check_circle_rounded,
                color: colorScheme.primary,
                size: 20,
              ),
            ],
          ],
        );
      },
      onSelected: (index, item) {
        widget.onSelected(index, item);
        unawaited(widget.onLoadMetadata(item));
      },
    );
  }

  Widget _buildPreviewDetail(BuildContext context, DetectionItem item) {
    final dino = isDinoItem(item);
    final speciesOptions = dino
        ? const <String>[previewAllSpeciesLabel]
        : detectionSpeciesOptions(item, globalOption: previewAllSpeciesLabel);
    final filterApplies =
        !dino && speciesOptions.contains(widget.selectedSpeciesFilter);
    final effectiveSpecies = filterApplies
        ? widget.selectedSpeciesFilter
        : previewAllSpeciesLabel;
    final visibleBoxes = _filteredPreviewBoxes(item, effectiveSpecies, dino);
    final review = annotationReviewFor(item);

    final media = Card.filled(
      margin: EdgeInsets.zero,
      clipBehavior: Clip.antiAlias,
      child: DetectionMediaViewer(
        item: item,
        scoreFocus: _scoreFocus,
        onDismissFocus: () => setState(() => _scoreFocus = null),
        visibleBoxes: visibleBoxes,
        showDetections: widget.showDetections,
        onOpenExternal: () => widget.onOpenExternal(item.path),
      ),
    );
    final details = [
      const SizedBox(height: 10), // 与校验界面保持 10 的间距
      _ImageInfoCard(
        item: item,
        visibleBoxes: visibleBoxes,
        speciesTypes: widget.speciesTypes,
        useCombinedConfidence: widget.useCombinedConfidence,
      ),
      if (review != null) ...[
        const SizedBox(height: 10),
        AnnotationReviewBanner(review: review),
      ],
      const SizedBox(height: 10),
      _PreviewDetectionControls(
        item: item,
        locatedIndex: _scoreFocus?.index,
        onLocate: (index) {
          if (!widget.showDetections) widget.onShowDetectionsChanged(true);
          setState(() => _scoreFocus = DetectionBoxFocus(item, index));
        },
        dino: dino,
        selectedSpecies: effectiveSpecies,
        speciesOptions: speciesOptions,
        showDetections: widget.showDetections,
        onShowDetectionsChanged: widget.onShowDetectionsChanged,
        confidenceThreshold: widget.confidenceThreshold,
        onConfidenceThresholdChanged: widget.onConfidenceThresholdChanged,
        detecting: widget.detecting,
        onSpeciesFilterChanged: widget.onSpeciesFilterChanged,
        onDetectCurrentImage: widget.onDetectCurrentImage,
      ),
    ];
    return LayoutBuilder(
      builder: (context, constraints) {
        final minHeight = 280 + _previewTextGrowth(context) * 12;
        return SingleChildScrollView(
          primary: false,
          child: SizedBox(
            height: constraints.maxHeight.clamp(minHeight, double.infinity),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Expanded(child: media),
                ...details,
              ],
            ),
          ),
        );
      },
    );
  }

  List<DetectionBox> _filteredPreviewBoxes(
    DetectionItem item,
    String selectedSpecies,
    bool dino,
  ) {
    final key = (selectedSpecies, widget.confidenceThreshold);
    if (identical(_filteredItem, item) && _filterKey == key)
      return _filteredBoxes;
    final boxes = <DetectionBox>[];
    for (final box in item.detectionBoxes) {
      if (dino) {
        final finalBox = dinoFinalBox(box);
        if (finalBox.species != '空' &&
            finalBox.bbox.length >= 4 &&
            (selectedSpecies == previewAllSpeciesLabel ||
                finalBox.species == selectedSpecies)) {
          boxes.add(finalBox);
        }
        continue;
      }
      var visibleBox = box;
      if (selectedSpecies != previewAllSpeciesLabel &&
          box.species != selectedSpecies) {
        Map<String, dynamic>? candidate;
        for (final value in box.candidates) {
          if (value['name']?.toString().trim() == selectedSpecies) {
            candidate = value;
            break;
          }
        }
        if (candidate == null) continue;
        visibleBox = DetectionBox(
          species: selectedSpecies,
          confidence: candidateConfidence(candidate),
          bbox: box.bbox,
          frameIndex: box.frameIndex,
          timestamp: box.timestamp,
          trackId: box.trackId,
          candidates: box.candidates,
        );
      }
      final confidence = visibleBox.confidence;
      final matchesConfidence =
          confidence == null || confidence >= widget.confidenceThreshold;
      if (matchesConfidence && visibleBox.bbox.length >= 4) {
        boxes.add(visibleBox);
      }
    }
    _filteredItem = item;
    _filterKey = key;
    _filteredBoxes = boxes;
    return boxes;
  }

  String _finalResultLabel(DetectionItem item) {
    final finalSpecies = item.detectionData['物种名称']?.toString().trim();
    if (finalSpecies != null && finalSpecies.isNotEmpty) {
      return finalSpecies;
    }

    final species = item.species
        .map((name) => name.trim())
        .where((name) => name.isNotEmpty && name != 'Unknown')
        .toList();
    if (species.isNotEmpty) return species.join('、');

    final boxSpecies = item.detectionBoxes
        .map((box) => box.species.trim())
        .where((name) => name.isNotEmpty && name != 'Unknown')
        .toSet()
        .toList();
    return boxSpecies.isEmpty ? item.fileType : boxSpecies.join('、');
  }

  IconData _previewFileIcon(DetectionItem item) {
    return _isPreviewImage(item) ? Icons.image_rounded : Icons.movie_rounded;
  }

  bool _isPreviewImage(DetectionItem item) {
    const imageTypes = {'png', 'jpg', 'jpeg', 'bmp', 'gif', 'tiff', 'webp'};
    return imageTypes.contains(item.fileType.toLowerCase());
  }
}

class _EmptyPreviewState extends StatelessWidget {
  const _EmptyPreviewState({
    required this.inputPath,
    required this.loading,
    required this.onRefresh,
  });

  final String inputPath;
  final bool loading;
  final Future<void> Function() onRefresh;

  @override
  Widget build(BuildContext context) {
    final hasInputPath = inputPath.trim().isNotEmpty;
    return Center(
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          const Icon(Icons.image_search_rounded, size: 56),
          const SizedBox(height: 12),
          Text(hasInputPath ? '暂无预览图像。' : '请先在开始界面设置输入文件夹。'),
          if (hasInputPath) ...[
            const SizedBox(height: 16),
            FilledButton.icon(
              onPressed: loading ? null : onRefresh,
              icon: loading
                  ? const SizedBox(
                      width: 18,
                      height: 18,
                      child: CircularProgressIndicator(strokeWidth: 2),
                    )
                  : const Icon(Icons.refresh_rounded),
              label: const Text('重新获取'),
            ),
          ],
        ],
      ),
    );
  }
}

class _ImageInfoCard extends StatelessWidget {
  const _ImageInfoCard({
    required this.item,
    required this.visibleBoxes,
    required this.speciesTypes,
    required this.useCombinedConfidence,
  });

  final DetectionItem item;
  final List<DetectionBox> visibleBoxes;
  final Map<String, String> speciesTypes;
  final bool useCombinedConfidence;

  @override
  Widget build(BuildContext context) {
    final summary = _summaryFor(item, visibleBoxes);
    final colorScheme = Theme.of(context).colorScheme;
    final confidenceLabel = useCombinedConfidence ? '综合置信度' : '置信度';

    return Card.outlined(
      margin: EdgeInsets.zero,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
        child: Row(
          children: [
            Container(
              padding: const EdgeInsets.all(8),
              decoration: BoxDecoration(
                color: colorScheme.primaryContainer,
                shape: BoxShape.circle,
              ),
              child: Icon(
                Icons.analytics_rounded,
                color: colorScheme.onPrimaryContainer,
                size: 20,
              ),
            ),
            const SizedBox(width: 12),
            Expanded(
              child: Row(
                children: [
                  Flexible(
                    child: Text(
                      '物种: ${summary.species}  |  数量: ${summary.count}  |  类型: ${summary.type}  |  $confidenceLabel: ${summary.confidence}',
                      textWidthBasis: TextWidthBasis.longestLine,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                        fontSize: 15,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                  SequencePendingNotice(item: item),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }

  _DetectionSummary _summaryFor(
    DetectionItem item,
    List<DetectionBox> visibleBoxes,
  ) {
    var species = _primarySpecies(item);
    var count = item.detectionData['物种数量']?.toString() ?? '';
    var confidence = item.detectionData['最低置信度']?.toString() ?? '';
    final imageAnnotation = item.detectionData['image_annotation'];
    final hasManualAnnotation =
        item.detectionData['最低置信度'] == '人工校验' || imageAnnotation is Map;

    if (visibleBoxes.isNotEmpty && !hasManualAnnotation) {
      final counts = _isVideo(item)
          ? _trackCountsBySpecies(visibleBoxes)
          : _boxCountsBySpecies(visibleBoxes);
      final confidences = <double>[];
      for (final box in visibleBoxes) {
        if (box.confidence != null) confidences.add(box.confidence!);
      }
      species = counts.keys.join(',');
      count = counts.values.join(',');
      if (confidences.isNotEmpty) {
        confidence = confidences
            .reduce((a, b) => a < b ? a : b)
            .toStringAsFixed(2);
      }
    }

    if (count.trim().isEmpty && imageAnnotation is Map) {
      count = imageAnnotation['count']?.toString().trim() ?? '';
    }
    if (count.trim().isEmpty) {
      count = species == '空'
          ? '空'
          : (visibleBoxes.isEmpty ? '未知' : visibleBoxes.length.toString());
    }
    if (confidence.trim().isEmpty) {
      confidence = item.confidence?.toStringAsFixed(2) ?? 'N/A';
    }

    if (item.effectiveReview == ReviewState.empty) {
      species = '空';
      count = '空';
    }
    return _DetectionSummary(
      species: species,
      count: count,
      type: _typeLabel(species, item),
      confidence: item.reviewSummary(confidence),
    );
  }

  String _primarySpecies(DetectionItem item) {
    final raw = item.detectionData['物种名称'];
    if (raw != null && raw.toString().trim().isNotEmpty) {
      return raw.toString().trim();
    }
    if (item.species.isNotEmpty) return item.species.join(',');
    if (item.error != null) return '错误';
    return '未检测';
  }

  String _typeLabel(String species, DetectionItem item) {
    final manualType = item.detectionData['物种类型']?.toString().trim();
    if (manualType != null && manualType.isNotEmpty) return manualType;
    if (species == '空' || species == '未知鸟' || species == '未检测') return '空';
    final matchedTypes = species
        .split(',')
        .map((name) => name.trim())
        .where((name) => name.isNotEmpty)
        .map((name) => speciesTypes[name] ?? '')
        .where((speciesType) => speciesType.isNotEmpty)
        .toSet()
        .toList();
    if (matchedTypes.isNotEmpty) return matchedTypes.join(',');
    if (species.contains('人') || species.contains('牧民')) return '人员';
    return '待补全';
  }

  bool _isVideo(DetectionItem item) {
    const videoTypes = {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv', 'webm'};
    return videoTypes.contains(item.fileType.toLowerCase());
  }

  Map<String, int> _boxCountsBySpecies(List<DetectionBox> boxes) {
    final counts = <String, int>{};
    for (final box in boxes) {
      counts[box.species] = (counts[box.species] ?? 0) + 1;
    }
    return counts;
  }

  Map<String, int> _trackCountsBySpecies(List<DetectionBox> boxes) {
    final trackVotes = <String, Map<String, int>>{};
    final fallbackCounts = <String, int>{};
    for (var index = 0; index < boxes.length; index++) {
      final box = boxes[index];
      final trackId = box.trackId?.trim();
      if (trackId == null || trackId.isEmpty) {
        fallbackCounts[box.species] = (fallbackCounts[box.species] ?? 0) + 1;
        continue;
      }
      final votes = trackVotes.putIfAbsent(trackId, () => <String, int>{});
      votes[box.species] = (votes[box.species] ?? 0) + 1;
    }

    final counts = <String, int>{};
    for (final votes in trackVotes.values) {
      final species = votes.entries
          .reduce((a, b) => a.value >= b.value ? a : b)
          .key;
      counts[species] = (counts[species] ?? 0) + 1;
    }
    for (final entry in fallbackCounts.entries) {
      counts[entry.key] = (counts[entry.key] ?? 0) + entry.value;
    }
    return counts;
  }
}

class _DetectionSummary {
  const _DetectionSummary({
    required this.species,
    required this.count,
    required this.type,
    required this.confidence,
  });

  final String species;
  final String count;
  final String type;
  final String confidence;
}

class _PreviewDetectionControls extends StatelessWidget {
  const _PreviewDetectionControls({
    required this.locatedIndex,
    required this.onLocate,
    required this.item,
    required this.dino,
    required this.selectedSpecies,
    required this.speciesOptions,
    required this.showDetections,
    required this.onShowDetectionsChanged,
    required this.confidenceThreshold,
    required this.onConfidenceThresholdChanged,
    required this.detecting,
    required this.onSpeciesFilterChanged,
    required this.onDetectCurrentImage,
  });

  final DetectionItem item;
  final bool dino;
  final int? locatedIndex;
  final ValueChanged<int> onLocate;
  final String selectedSpecies;
  final List<String> speciesOptions;
  final bool showDetections;
  final ValueChanged<bool> onShowDetectionsChanged;
  final double confidenceThreshold;
  final ValueChanged<double> onConfidenceThresholdChanged;
  final bool detecting;
  final ValueChanged<String> onSpeciesFilterChanged;
  final ValueChanged<DetectionItem> onDetectCurrentImage;

  @override
  Widget build(BuildContext context) {
    final toggle = Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Text(
          '显示结果',
          style: dino ? null : const TextStyle(fontWeight: FontWeight.w500),
        ),
        if (!dino) const SizedBox(width: 4),
        Switch(value: showDetections, onChanged: onShowDetectionsChanged),
      ],
    );
    final onDetect = detecting || !_isPreviewImage(item)
        ? null
        : () => onDetectCurrentImage(item);
    final detectLabel = Text(detecting ? '检测中...' : '检测当前图像');
    final detectButton = dino
        ? FilledButton(onPressed: onDetect, child: detectLabel)
        : FilledButton.icon(
            onPressed: onDetect,
            icon: detecting
                ? const SizedBox(
                    width: 18,
                    height: 18,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  )
                : const Icon(Icons.center_focus_strong_rounded, size: 18),
            label: detectLabel,
          );

    return Card.outlined(
      margin: EdgeInsets.zero,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
        child: LayoutBuilder(
          builder: (context, constraints) {
            final width = constraints.maxWidth;
            final textGrowth = _previewTextGrowth(context);
            final singleRow = dino
                ? width >= 480 + textGrowth * 10
                : width >= 640 + textGrowth * 17;
            final filters = dino
                ? DinoRejectionScores(
                    boxes: item.detectionBoxes,
                    detectionData: item.detectionData,
                    locatedIndex: locatedIndex,
                    onLocate: onLocate,
                    annotationReview: annotationReviewFor(item),
                  )
                : _buildConfidenceControls(
                    context,
                    stacked: width < 360 + textGrowth * 7,
                  );
            if (singleRow) {
              final gap = dino ? 10.0 : 16.0;
              return Row(
                children: [
                  toggle,
                  SizedBox(width: gap),
                  Expanded(child: filters),
                  SizedBox(width: gap),
                  detectButton,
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
                  children: [toggle, detectButton],
                ),
                const SizedBox(height: 8),
                filters,
              ],
            );
          },
        ),
      ),
    );
  }

  Widget _buildConfidenceControls(
    BuildContext context, {
    required bool stacked,
  }) {
    final speciesIndex = SpeciesSearchIndex(speciesOptions);
    final speciesMenu = Wrap(
      spacing: 8,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: [
        const Text('置信度', style: TextStyle(fontWeight: FontWeight.w500)),
        SizedBox(
          width: 150,
          child: DropdownMenu<String>(
            key: const ValueKey('preview-species-filter'),
            initialSelection: selectedSpecies,
            expandedInsets: EdgeInsets.zero,
            menuStyle: appDropdownMenuStyle(context, minWidth: 150),
            label: const Text('物种'),
            enableFilter: true,
            requestFocusOnTap: true,
            filterCallback: (entries, filter) {
              final query = filter.trim();
              if (query.isEmpty || query == selectedSpecies) return entries;
              final matches = speciesIndex.search(query).toSet();
              return [
                for (final entry in entries)
                  if (matches.contains(entry.value)) entry,
              ];
            },
            dropdownMenuEntries: [
              for (final species in speciesOptions)
                DropdownMenuEntry<String>(value: species, label: species),
            ],
            onSelected: (value) {
              if (value != null) onSpeciesFilterChanged(value);
            },
          ),
        ),
      ],
    );
    final confidenceText = confidenceThreshold.toStringAsFixed(2);
    final slider = Row(
      children: [
        Expanded(
          child: Slider(
            value: confidenceThreshold,
            min: 0.05,
            max: 0.95,
            divisions: 90,
            label: confidenceText,
            onChanged: onConfidenceThresholdChanged,
          ),
        ),
        ConstrainedBox(
          constraints: const BoxConstraints(minWidth: 36),
          child: Text(confidenceText, maxLines: 1),
        ),
      ],
    );
    if (stacked) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [speciesMenu, slider],
      );
    }
    return Row(
      children: [
        speciesMenu,
        const SizedBox(width: 16),
        Expanded(child: slider),
      ],
    );
  }

  bool _isPreviewImage(DetectionItem item) {
    const imageTypes = {'png', 'jpg', 'jpeg', 'bmp', 'gif', 'tiff', 'webp'};
    return imageTypes.contains(item.fileType.toLowerCase());
  }
}

double _previewTextGrowth(BuildContext context) =>
    (MediaQuery.textScalerOf(context).scale(14) - 14)
        .clamp(0.0, double.infinity)
        .toDouble();
