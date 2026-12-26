import 'dart:async';

import 'package:flutter/material.dart';

import '../models/job.dart';
import '../utils/detection_species.dart';
import '../utils/dino_rejection.dart';
import '../utils/validation_status.dart';
import '../widgets/annotation_review.dart';
import '../widgets/detection_media_viewer.dart';
import '../widgets/expressive_action_button.dart';
import '../widgets/rounded_scroll_viewport.dart';
import '../widgets/selectable_list_card.dart';
import '../widgets/workspace_panels.dart';
import '../widgets/workspace_split_metrics.dart';
import '../utils/media_file_types.dart';

const previewAllSpeciesLabel = '全局设置';

class PreviewScreen extends StatefulWidget {
  const PreviewScreen({
    required this.inputPath,
    required this.items,
    required this.selectedIndex,
    required this.selectedItem,
    this.readOnlyDetail,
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
    this.loadFailed = false,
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
  final DetectionItem? readOnlyDetail;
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
  final bool loadFailed;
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
      final hasInputPath = widget.inputPath.trim().isNotEmpty;
      return WorkspaceEmptyState(
        icon: Icons.image_search_rounded,
        message: !hasInputPath
            ? '请先在开始界面设置输入文件夹。'
            : widget.loadFailed
            ? '读取预览失败，请重试。'
            : widget.loading
            ? '正在读取预览图像…'
            : '暂无预览图像。',
        loading: hasInputPath && widget.loading,
        onRefresh: hasInputPath ? widget.onRefresh : null,
      );
    }

    return Padding(
      padding: const EdgeInsets.all(previewPagePadding),
      child: LayoutBuilder(builder: _buildWorkspace),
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
          const SizedBox(width: previewWorkspaceDividerWidth),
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
      leadingBuilder: (item) {
        final selected = item.path == selectedPath;
        return Icon(
          _previewFileIcon(item),
          color: selected
              ? colorScheme.onSecondaryContainer
              : colorScheme.onSurfaceVariant,
        );
      },
      titleBuilder: (item) => item.filename,
      subtitleBuilder: _finalResultLabel,
      trailingBuilder: (item) {
        final selected = item.path == selectedPath;
        if (item.isCachedPreview) {
          final failed = widget.loadFailed;
          return Tooltip(
            message: failed ? '临时快照，刷新失败' : '临时快照，正在刷新',
            child: Icon(
              failed ? Icons.sync_problem_rounded : Icons.sync_rounded,
              semanticLabel: failed ? '临时快照，刷新失败' : '临时快照，正在刷新',
              color: colorScheme.onSurfaceVariant,
              size: 20,
            ),
          );
        }
        final review = annotationReviewFor(item);
        if (!selected && item.error == null && review == null) return null;
        return Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            if (item.error != null)
              Icon(
                Icons.error_outline_rounded,
                semanticLabel: '错误',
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
                semanticLabel: '当前选中',
                color: colorScheme.onSecondaryContainer,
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

  Widget _buildPreviewDetail(BuildContext context, DetectionItem row) {
    final isProvisional = row.isCachedPreview;
    final item = isProvisional ? widget.readOnlyDetail ?? row : row;
    final dino = isDinoItem(item);
    final speciesOptions = dino
        ? const <String>[previewAllSpeciesLabel]
        : detectionSpeciesOptions(item, globalOption: previewAllSpeciesLabel);
    final filterApplies =
        !dino && speciesOptions.contains(widget.selectedSpeciesFilter);
    final effectiveSpecies = filterApplies
        ? widget.selectedSpeciesFilter
        : previewAllSpeciesLabel;
    final visibleBoxes = item.isCachedPreview
        ? const <DetectionBox>[]
        : _filteredPreviewBoxes(item, effectiveSpecies, dino);
    final colorScheme = Theme.of(context).colorScheme;
    final review = isProvisional ? null : annotationReviewFor(item);

    final media = Card.filled(
      margin: EdgeInsets.zero,
      color: colorScheme.surfaceContainerLowest,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
      clipBehavior: Clip.antiAlias,
      child: DetectionMediaViewer(
        item: item,
        scoreFocus: _scoreFocus,
        onDismissFocus: () => setState(() => _scoreFocus = null),
        visibleBoxes: visibleBoxes,
        showDetections: widget.showDetections && !item.isCachedPreview,
        onOpenExternal: () => widget.onOpenExternal(item.path),
      ),
    );
    final summary = _summaryFor(item, visibleBoxes);
    final confidenceLabel = widget.useCombinedConfidence ? '综合置信度' : '置信度';
    final details = WorkspaceResultPanel(
      item: item,
      summary:
          '物种: ${summary.species}  |  数量: ${summary.count}  |  类型: ${summary.type}  |  $confidenceLabel: ${summary.confidence}',
      showDetections: widget.showDetections,
      onShowDetectionsChanged: widget.onShowDetectionsChanged,
      locatedIndex: _scoreFocus?.index,
      onLocate: (index) {
        if (!widget.showDetections) widget.onShowDetectionsChanged(true);
        setState(() => _scoreFocus = DetectionBoxFocus(item, index));
      },
      confidence: dino
          ? null
          : WorkspaceConfidenceControls(
              filterKey: const ValueKey('preview-species-filter'),
              speciesOptions: speciesOptions,
              selectedSpecies: effectiveSpecies,
              globalOption: previewAllSpeciesLabel,
              onSpeciesChanged: widget.onSpeciesFilterChanged,
              value: widget.confidenceThreshold,
              onChanged: widget.onConfidenceThresholdChanged,
            ),
      action: ExpressiveActionButton(
        onPressed: widget.detecting || isProvisional || !_isPreviewImage(item)
            ? null
            : () => widget.onDetectCurrentImage(item),
        icon: widget.detecting
            ? const SizedBox.square(
                dimension: 18,
                child: CircularProgressIndicator(strokeWidth: 2),
              )
            : const Icon(Icons.center_focus_strong_rounded),
        label: Text(widget.detecting ? '检测中...' : '检测当前图像'),
      ),
    );
    return LayoutBuilder(
      builder: (context, constraints) {
        final scale = MediaQuery.textScalerOf(context).scale(14) / 14;
        final minHeight =
            (constraints.maxWidth < 420 ? 400.0 : 320.0) +
            180 * (scale - 1).clamp(0.0, double.infinity);
        return RoundedScrollViewport.singleChild(
          radius: 20,
          primary: false,
          child: SizedBox(
            height: constraints.maxHeight.clamp(minHeight, double.infinity),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Expanded(child: media),
                if (isProvisional) ...[
                  const SizedBox(height: 10),
                  AnnotationReviewBanner(
                    title: widget.loadFailed ? '刷新失败 · 临时快照' : '临时快照 · 正在刷新',
                    message: !item.isCachedPreview
                        ? '已从源文件夹读取当前文件的详情。列表刷新完成前仅可浏览。'
                        : widget.loadFailed
                        ? '未能获取最新识别与审核结果。请重试刷新。'
                        : '列表来自缓存，识别与审核状态待确认。选择文件可查看最新详情，刷新完成前仅可浏览。',
                    actionLabel: widget.loadFailed ? '重试刷新' : null,
                    onAction: widget.loadFailed
                        ? () => unawaited(widget.onRefresh())
                        : null,
                  ),
                ],
                if (review != null) ...[
                  const SizedBox(height: 10),
                  AnnotationReviewBanner(review: review),
                ],
                const SizedBox(height: 10),
                details,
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
    if (identical(_filteredItem, item) && _filterKey == key) {
      return _filteredBoxes;
    }
    final boxes = <DetectionBox>[];
    for (final box in item.detectionBoxes) {
      if (box.hasHumanLabel && box.species == '空') continue;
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

    if (!item.isCachedPreview && item.effectiveReview == ReviewState.empty) {
      species = '空';
      count = '空';
    }
    return _DetectionSummary(
      species: species,
      count: count,
      type: _typeLabel(species, item),
      confidence: item.isCachedPreview
          ? (widget.loadFailed ? '刷新失败' : '刷新中')
          : item.reviewSummary(confidence),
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
        .map((name) => widget.speciesTypes[name] ?? '')
        .where((speciesType) => speciesType.isNotEmpty)
        .toSet()
        .toList();
    if (matchedTypes.isNotEmpty) return matchedTypes.join(',');
    if (species.contains('人') || species.contains('牧民')) return '人员';
    return '待补全';
  }

  bool _isVideo(DetectionItem item) {
    return isVideoFileType(
      item.fileType,
      extensions: previewVideoMediaExtensions,
    );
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
