import 'dart:async';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart' show ScrollCacheExtent;

import '../models/review_frame.dart';
import '../utils/species_search.dart';
import 'batch_review_layout.dart';
import 'review_frame_dialog.dart';
import 'review_preview_pane.dart';
import 'review_label_footer.dart';
import 'review_overlap_gallery.dart';
import '../models/job.dart';

class ClusterReviewFrame {
  const ClusterReviewFrame(
    this.id,
    this.filename,
    this.unit,
    this.rank, {
    this.path = '',
    this.box,
  });
  final String path;
  final DetectionBox? box;
  final String id, filename, unit;
  final int rank;
}

class ClusterReviewSelection {
  const ClusterReviewSelection(
    this.species,
    this.ids,
    this.confirmed, {
    this.emptyIds = const [],
    this.frameOnly = false,
  });
  final List<String> emptyIds;
  final bool frameOnly;
  final String species;
  final List<String> ids, confirmed;
}

class PartZoomReviewDialog extends StatefulWidget {
  const PartZoomReviewDialog({
    super.key,
    required this.frames,
    this.existingSpecies = const [],
    this.speciesTypes = const {},
    this.speciesUsageCounts = const {},
    required this.loadImage,
    this.loadFrame,
    this.loadContext,
    this.onLocate,
    this.onBatchSubmit,
  });
  final List<ClusterReviewFrame> frames;
  final List<String> existingSpecies;
  final Map<String, String> speciesTypes;
  final Map<String, int> speciesUsageCounts;
  final Future<Uint8List> Function(String id) loadImage;
  final ReviewFrameLoader? loadFrame;
  final Future<Uint8List> Function(String id)? loadContext;
  final ValueChanged<String>? onLocate;
  final Future<bool> Function(ClusterReviewSelection selection)? onBatchSubmit;

  @override
  State<PartZoomReviewDialog> createState() => _PartZoomReviewDialogState();
}

class _PartZoomReviewDialogState extends State<PartZoomReviewDialog> {
  final _frames = <ClusterReviewFrame>[];
  final excluded = <String>{};
  final confirmed = <String, String>{};
  final excludedFrames = <String>{};
  final _thumbnails = ReviewImageCache.thumbnails();
  final _contexts = ReviewImageCache.contexts();
  final frameIndex = <String, int>{};
  final groups = <String, List<ClusterReviewFrame>>{};
  final species = TextEditingController();
  late final _search = SpeciesSearchIndex(
    widget.existingSpecies,
    usageCounts: widget.speciesUsageCounts,
    speciesTypes: widget.speciesTypes,
  );
  String? _activeUnit;
  double _thumbnailSize = defaultReviewThumbnailSize;
  bool _lowFirst = true;
  bool _submitting = false;

  @override
  void initState() {
    super.initState();
    _frames.addAll(widget.frames);
    for (final frame in _frames) {
      groups.putIfAbsent(frame.unit, () => []).add(frame);
    }
    final units = _priorityUnits();
    final stacks = _stacks(units);
    for (final entry in stacks.byOwner.entries) {
      final frame = entry.value.first.firstWhere((b) => b.owner == entry.key);
      frameIndex[entry.key] = groups[entry.key]!.indexWhere(
        (f) => f.id == frame.id,
      );
    }
    _activeUnit = units.isEmpty ? null : units.first;
  }

  @override
  void dispose() {
    _thumbnails.dispose();
    _contexts.dispose();
    species.dispose();
    super.dispose();
  }

  List<String> _priorityUnits() {
    return groups.keys.toList()..sort((a, b) {
      int rank(String unit) {
        final value = groups[unit]!.first.rank;
        return value == 0 ? 4 : value;
      }

      final cmp = rank(a).compareTo(rank(b));
      return cmp == 0 ? a.compareTo(b) : cmp;
    });
  }

  Future<Uint8List> _loadCachedImage(String id) =>
      _thumbnails.load(id, widget.loadImage);

  Future<Uint8List> _loadCachedContext(String id) {
    final loadContext = widget.loadContext;
    if (loadContext == null) return _loadCachedImage(id);
    return _contexts.load(id, loadContext);
  }

  void _retryImage(String id) {
    setState(() => _thumbnails.evict(id));
  }

  void _retryContext(String id) {
    setState(() {
      if (widget.loadContext == null) {
        _thumbnails.evict(id);
      } else {
        _contexts.evict(id);
      }
    });
  }

  Future<void> _openFrame(BuildContext context, ClusterReviewFrame frame) {
    final loadFrame = widget.loadFrame;
    return showReviewFrameDialog(
      context,
      title: '连拍代表图 · ${frame.filename}',
      load: () async {
        if (loadFrame != null) return loadFrame(frame.id);
        final loadContext = widget.loadContext ?? widget.loadImage;
        return ReviewFrame(await loadContext(frame.id));
      },
    );
  }

  bool _isRetained(String unit) =>
      !excluded.contains(unit) &&
      groups[unit]!.any((frame) => !excludedFrames.contains(frame.id));

  int _indexFor(String unit) {
    final frames = groups[unit]!;
    return (frameIndex[unit] ?? 0).clamp(0, frames.length - 1).toInt();
  }

  void _setGroupKept(String unit, bool keep) {
    setState(() {
      confirmed.remove(unit);
      if (keep) {
        excluded.remove(unit);
      } else {
        excluded.add(unit);
      }
    });
  }

  void _toggleFrame(ClusterReviewFrame frame) {
    setState(() {
      confirmed.remove(frame.unit);
      if (!excludedFrames.add(frame.id)) {
        excludedFrames.remove(frame.id);
      }
    });
  }

  void _selectAllGroups() {
    setState(excluded.clear);
  }

  void _invertGroups() {
    setState(() {
      for (final unit in groups.keys) {
        if (excluded.remove(unit)) continue;
        excluded.add(unit);
        confirmed.remove(unit);
      }
    });
  }

  void _clearGroups() {
    setState(() {
      excluded.addAll(groups.keys);
      confirmed.clear();
    });
  }

  void _stepFrame(String unit, int delta) {
    final frames = groups[unit]!;
    final next = _indexFor(unit) + delta;
    if (next < 0 || next >= frames.length) return;
    setState(() => frameIndex[unit] = next);
  }

  void _removeSubmitted(ClusterReviewSelection selection) {
    final submitted = <String>{...selection.ids, ...selection.emptyIds};
    if (submitted.isEmpty) return;
    excludedFrames.removeAll(submitted);
    _frames.removeWhere((frame) => submitted.contains(frame.id));
    for (final unit in groups.keys.toList()) {
      final frames = groups[unit]!;
      final previousIndex = _indexFor(unit);
      final currentId = frames[previousIndex].id;
      final remaining = frames
          .where((frame) => !submitted.contains(frame.id))
          .toList();
      if (remaining.isEmpty) {
        groups.remove(unit);
        excluded.remove(unit);
        confirmed.remove(unit);
        frameIndex.remove(unit);
        continue;
      }
      groups[unit] = remaining;
      if (submitted.contains(confirmed[unit])) confirmed.remove(unit);
      final retainedIndex = remaining.indexWhere(
        (frame) => frame.id == currentId,
      );
      frameIndex[unit] = retainedIndex >= 0
          ? retainedIndex
          : previousIndex.clamp(0, remaining.length - 1).toInt();
    }
    final units = _priorityUnits();
    _activeUnit = _activeUnit != null && groups.containsKey(_activeUnit)
        ? _activeUnit
        : units.isEmpty
        ? null
        : units.first;
  }

  Future<void> _submit(ClusterReviewSelection selection) async {
    final onBatchSubmit = widget.onBatchSubmit;
    if (onBatchSubmit == null) {
      Navigator.pop(context, selection);
      return;
    }
    if (_submitting) return;
    setState(() => _submitting = true);
    var submitted = false;
    try {
      submitted = await onBatchSubmit(selection);
    } catch (_) {
      submitted = false;
    }
    if (!mounted) return;
    setState(() {
      _submitting = false;
      if (submitted) _removeSubmitted(selection);
    });
  }

  @override
  Widget build(BuildContext context) {
    final priorityUnits = _priorityUnits();
    final units = _lowFirst ? priorityUnits : priorityUnits.reversed.toList();
    final retained = priorityUnits.where(_isRetained).toList();
    final requiredUnits = retained.take(3).toSet();
    final resolved = _search.resolve(species.text);
    final ready =
        requiredUnits.isNotEmpty &&
        requiredUnits.every(confirmed.containsKey) &&
        resolved != null &&
        resolved.isNotEmpty;
    final checkedCount = requiredUnits.where(confirmed.containsKey).length;
    final retainedBoxes = retained.fold<int>(
      0,
      (count, unit) =>
          count +
          groups[unit]!
              .where((frame) => !excludedFrames.contains(frame.id))
              .length,
    );
    final keptGroups = units.where((unit) => !excluded.contains(unit)).length;
    final activeUnit = _activeUnit != null && groups.containsKey(_activeUnit)
        ? _activeUnit
        : priorityUnits.isEmpty
        ? null
        : priorityUnits.first;
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;

    return BatchReviewLayout(
      dialogKey: const ValueKey('partzoom-review-dialog'),
      title: '按簇审核',
      subtitle: '${groups.length} 段连拍 · ${_frames.length} 个目标框',
      subtitleTooltip: 'Ctrl+点击缩略图查看原图位置；全选与反选只调整整组保留状态',
      closeTooltip: '关闭按簇审核',
      controls: BatchReviewControls(
        prefix: 'partzoom',
        lowFirst: _lowFirst,
        onSort: () => setState(() => _lowFirst = !_lowFirst),
        thumbnailSize: _thumbnailSize,
        onSize: (value) => setState(() => _thumbnailSize = value),
        onAll: units.isEmpty ? null : _selectAllGroups,
        onInvert: units.isEmpty ? null : _invertGroups,
        onClear: units.isNotEmpty && excluded.length < units.length
            ? _clearGroups
            : null,
        selectedCount: retainedBoxes,
        description: '保留组 $keptGroups/${units.length} · 缩略图可调大小',
        badges: [
          ReviewChip(label: '保留 ${retained.length} 段', emphasized: true),
        ],
      ),
      targets: units.isEmpty
          ? Center(
              child: Padding(
                padding: const EdgeInsets.all(24),
                child: Text(
                  '没有可审核的目标框。',
                  style: theme.textTheme.bodyMedium?.copyWith(
                    color: scheme.onSurfaceVariant,
                  ),
                ),
              ),
            )
          : _buildGrid(context, units, requiredUnits),
      preview: activeUnit == null
          ? null
          : _buildPreview(
              context,
              activeUnit,
              representative: requiredUnits.contains(activeUnit),
            ),
      footer: _buildFooter(
        context,
        resolved: resolved,
        ready: ready,
        retained: retained,
        requiredUnits: requiredUnits,
        checkedCount: checkedCount,
      ),
    );
  }

  ReviewStacks<String> _stacks(List<String> units) => ReviewStacks(units, [
    for (final f in _frames)
      if (f.box case final box?)
        if (!box.autoExcluded && box.species != '空')
          ReviewBox(
            f.unit,
            f.id,
            f.path,
            box.bbox,
            frame: box.frameIndex,
            time: box.timestamp,
          ),
  ]);
  Widget _buildGrid(
    BuildContext context,
    List<String> units,
    Set<String> requiredUnits,
  ) {
    final framesById = {for (final f in _frames) f.id: f};
    final stacks = _stacks(units);
    final active = _activeUnit;
    Widget image(ReviewBox<String> b) => ReviewImage(
      future: _loadCachedImage(b.id),
      decodeWidth: 360,
      onRetry: () => _retryImage(b.id),
    );
    return OverlapGallery<String>(
      groups: stacks.byOwner[active],
      focused: active == null ? null : groups[active]![_indexFor(active)].id,
      image: image,
      isEditable: (b) =>
          !excluded.contains(b.owner) && !excludedFrames.contains(b.id),
      onFocus: (b) => setState(() {
        _activeUnit = b.owner;
        frameIndex[b.owner] = groups[b.owner]!.indexOf(framesById[b.id]!);
      }),
      onZoom: (b) => unawaited(_openFrame(context, framesById[b.id]!)),
      species: () => _search.resolve(species.text) ?? '',
      speciesType: _search.typeOf,
      onApply: (decision) => _submit(
        ClusterReviewSelection(
          decision.label,
          decision.ids,
          [],
          frameOnly: true,
          emptyIds: decision.emptyOverrides,
        ),
      ),
      grid: GridView.builder(
        key: const ValueKey('partzoom-grid'),
        padding: const EdgeInsets.only(bottom: 6),
        gridDelegate: reviewGrid(_thumbnailSize),
        itemCount: stacks.cards.length,
        addAutomaticKeepAlives: false,
        scrollCacheExtent: const ScrollCacheExtent.pixels(120),
        itemBuilder: (context, index) {
          final cover = stacks.cards[index];
          final group = stacks.cardGroups[cover];
          final unit =
              active != null &&
                  stacks.coverFor[active] == cover &&
                  group?.any((b) => b.owner == active) == true
              ? active
              : cover;
          final frames = groups[unit]!;
          final frame = frames[_indexFor(unit)];
          final kept = !excluded.contains(unit);
          final frameExcluded = excludedFrames.contains(frame.id);
          final representative = requiredUnits.contains(unit);
          final scheme = Theme.of(context).colorScheme;
          final textTheme = Theme.of(context).textTheme;
          final imageHeight = reviewImageHeight(_thumbnailSize);
          final decodeWidth =
              (_thumbnailSize * MediaQuery.devicePixelRatioOf(context))
                  .round()
                  .clamp(64, 1024)
                  .toInt();
          final status = !kept
              ? '已剔除，留待审核'
              : confirmed.containsKey(unit)
              ? '已核对'
              : '本次赋标';
          final Widget chip;
          if (!kept) {
            chip = const ReviewChip(label: '整组已剔除', warning: true);
          } else if (frameExcluded) {
            chip = const ReviewChip(label: '此框已剔除', warning: true);
          } else if (representative) {
            chip = const ReviewChip(label: '代表连拍', emphasized: true);
          } else if (confirmed.containsKey(unit)) {
            chip = const ReviewChip(label: '已核对', emphasized: true);
          } else {
            chip = const ReviewChip(label: '保留组');
          }
          return reviewStackCard(
            group: group,
            image: image,
            child: ReviewTile(
              key: ValueKey('partzoom-tile-$unit'),
              active: _activeUnit == unit,
              selected: kept,
              excluded: !kept || frameExcluded,
              onTap: () => setState(() => _activeUnit = unit),
              onCtrlTap: () => unawaited(_openFrame(context, frame)),
              onSecondaryTapUp: reviewLocationHandler(
                context,
                frame.id,
                widget.onLocate,
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  SizedBox(
                    height: imageHeight,
                    child: Stack(
                      fit: StackFit.expand,
                      children: [
                        ColoredBox(
                          color: scheme.surfaceContainerHighest,
                          child: Opacity(
                            opacity: !kept || frameExcluded ? .36 : 1,
                            child: ReviewImage(
                              key: ValueKey('partzoom-thumb-${frame.id}'),
                              future: _loadCachedImage(frame.id),
                              decodeWidth: decodeWidth,
                              onRetry: () => _retryImage(frame.id),
                              retryLabel: '重新加载目标图',
                              retryKey: ValueKey(
                                'partzoom-thumb-retry-${frame.id}',
                              ),
                            ),
                          ),
                        ),
                        Positioned(
                          left: 0,
                          top: 0,
                          child: ReviewTileCheckbox(
                            checkboxKey: ValueKey('partzoom-keep-$unit'),
                            label: '保留连拍 ${frame.filename}',
                            value: kept,
                            onChanged: (value) =>
                                _setGroupKept(unit, value == true),
                          ),
                        ),
                        Positioned(
                          left: 4,
                          right: 4,
                          bottom: 4,
                          child: Align(
                            alignment: Alignment.centerLeft,
                            child: chip,
                          ),
                        ),
                      ],
                    ),
                  ),
                  Expanded(
                    child: Padding(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 6,
                        vertical: 4,
                      ),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Tooltip(
                            message: frame.filename,
                            child: Text(
                              frame.filename,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: textTheme.labelMedium,
                            ),
                          ),
                          const SizedBox(height: 2),
                          Text(
                            '${frames.length} 个目标框 · ${frameExcluded ? '此框已剔除' : status}',
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: textTheme.labelSmall?.copyWith(
                              color: scheme.onSurfaceVariant,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ],
              ),
            ),
          );
        },
      ),
    );
  }

  Widget _buildPreview(
    BuildContext context,
    String unit, {
    required bool representative,
  }) {
    final frames = groups[unit]!;
    final index = _indexFor(unit);
    final frame = frames[index];
    final kept = !excluded.contains(unit);
    final frameExcluded = excludedFrames.contains(frame.id);
    final confirmedHere = confirmed.containsKey(unit);
    final contextFuture = _loadCachedContext(frame.id);
    final decodeWidth =
        (MediaQuery.sizeOf(context).width *
                MediaQuery.devicePixelRatioOf(context) *
                .5)
            .round()
            .clamp(320, 1400)
            .toInt();
    final compactButtonStyle = TextButton.styleFrom(
      minimumSize: const Size(48, 48),
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
      visualDensity: VisualDensity.standard,
    );
    void expand() => unawaited(_openFrame(context, frame));
    final subtitle = [
      representative ? '前三个代表连拍' : '普通连拍',
      '第 ${index + 1}/${frames.length} 帧',
      !kept
          ? '整组已剔除'
          : frameExcluded
          ? '此框已剔除'
          : confirmedHere
          ? '已核对代表连拍'
          : '待确认',
    ].join(' · ');
    final details = [
      '文件：${frame.filename}',
      '连拍组：${frame.unit}',
      '组内目标框：${frames.length} 个',
      '当前帧：${index + 1}/${frames.length}',
      '目标 ID：${frame.id}',
    ].join('\n');

    return FutureBuilder<Uint8List>(
      key: ValueKey('partzoom-preview-future-${frame.id}'),
      future: contextFuture,
      builder: (context, snapshot) {
        final imageReady =
            snapshot.connectionState == ConnectionState.done &&
            snapshot.hasData;
        return ReviewPreviewPane(
          key: ValueKey('partzoom-preview-${frame.id}'),
          filename: frame.filename,
          subtitle: subtitle,
          fileDetails: details,
          isVideo: false,
          infoKey: ValueKey('partzoom-info-${frame.id}'),
          expandKey: ValueKey('partzoom-expand-${frame.id}'),
          expandLabel: '展开代表图',
          onExpand: expand,
          onSecondaryTapUp: reviewLocationHandler(
            context,
            frame.id,
            widget.onLocate,
          ),
          photo: Opacity(
            opacity: !kept || frameExcluded ? .45 : 1,
            child: ReviewImage(
              key: ValueKey('partzoom-context-${frame.id}'),
              future: contextFuture,
              decodeWidth: decodeWidth,
              onRetry: () => _retryContext(frame.id),
              retryKey: ValueKey('partzoom-context-retry-${frame.id}'),
            ),
          ),
          legendNote: '${frames.length} 个目标框',
          currentLabel: '当前框',
          otherLabel: null,
          detailsBuilder: (context, width, height, scale) => Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              ReviewPreviewDetail(
                width: width,
                height: height,
                scale: scale,
                thumbnail: ReviewImage(
                  future: _loadCachedImage(frame.id),
                  decodeWidth: 320,
                  onRetry: () => _retryImage(frame.id),
                  retryKey: ValueKey('partzoom-detail-thumb-retry-${frame.id}'),
                ),
                title: '第 ${index + 1}/${frames.length} 帧',
                description: subtitle,
                onExpand: expand,
              ),
              const SizedBox(height: 6),
              Wrap(
                spacing: 4,
                runSpacing: 4,
                crossAxisAlignment: WrapCrossAlignment.center,
                children: [
                  if (frames.length > 1) ...[
                    IconButton(
                      key: ValueKey('partzoom-prev-$unit'),
                      tooltip: '上一帧',
                      onPressed: index == 0 ? null : () => _stepFrame(unit, -1),
                      icon: const Icon(Icons.chevron_left_rounded),
                    ),
                    Text(
                      '${index + 1}/${frames.length}',
                      style: Theme.of(context).textTheme.labelLarge,
                    ),
                    IconButton(
                      key: ValueKey('partzoom-next-$unit'),
                      tooltip: '下一帧',
                      onPressed: index + 1 == frames.length
                          ? null
                          : () => _stepFrame(unit, 1),
                      icon: const Icon(Icons.chevron_right_rounded),
                    ),
                  ],
                  if (frames.length > 1)
                    TextButton.icon(
                      key: ValueKey('partzoom-frame-toggle-${frame.id}'),
                      style: compactButtonStyle,
                      onPressed: () => _toggleFrame(frame),
                      icon: Icon(
                        frameExcluded
                            ? Icons.undo_rounded
                            : Icons.hide_image_outlined,
                        size: 18,
                      ),
                      label: Text(frameExcluded ? '保留此框' : '剔除此框'),
                    ),
                  TextButton.icon(
                    key: ValueKey('partzoom-group-toggle-$unit'),
                    style: compactButtonStyle,
                    onPressed: () => _setGroupKept(unit, !kept),
                    icon: Icon(
                      kept
                          ? Icons.filter_alt_off_outlined
                          : Icons.restore_rounded,
                      size: 18,
                    ),
                    label: Text(kept ? '剔除整组' : '保留整组'),
                  ),
                  if (representative && !frameExcluded)
                    FilledButton(
                      key: ValueKey('partzoom-confirm-$unit'),
                      style: FilledButton.styleFrom(
                        minimumSize: const Size(48, 48),
                        padding: const EdgeInsets.symmetric(horizontal: 12),
                        visualDensity: VisualDensity.standard,
                      ),
                      onPressed: imageReady && species.text.trim().isNotEmpty
                          ? () => setState(() => confirmed[unit] = frame.id)
                          : null,
                      child: Text(confirmedHere ? '已核对' : '确认代表连拍'),
                    ),
                ],
              ),
            ],
          ),
        );
      },
    );
  }

  Widget _buildFooter(
    BuildContext context, {
    required String? resolved,
    required bool ready,
    required List<String> retained,
    required Set<String> requiredUnits,
    required int checkedCount,
  }) {
    final submit = FilledButton(
      key: const ValueKey('partzoom-submit'),
      style: FilledButton.styleFrom(
        minimumSize: const Size(48, 48),
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
        visualDensity: VisualDensity.standard,
      ),
      onPressed: ready && !_submitting
          ? () => unawaited(
              _submit(
                ClusterReviewSelection(
                  resolved!,
                  [
                    for (final unit in retained)
                      for (final frame in groups[unit]!)
                        if (!excludedFrames.contains(frame.id)) frame.id,
                  ],
                  [for (final unit in requiredUnits) confirmed[unit]!],
                ),
              ),
            )
          : null,
      child: const Text('给保留目标一键赋标', textAlign: TextAlign.center),
    );

    return ReviewLabelFooter(
      prefix: 'partzoom',
      count: retained.length,
      index: _search,
      controller: species,
      isAssignable: (name) => name.isNotEmpty,
      onChanged: (_) => setState(confirmed.clear),
      summaryIcon: ready
          ? Icons.task_alt_rounded
          : Icons.pending_actions_rounded,
      summaryText:
          '保留 ${retained.length} 段连拍，已核对 $checkedCount/${requiredUnits.length} 段代表连拍',
      submitButton: submit,
    );
  }
}
