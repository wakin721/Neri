import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart' show ScrollCacheExtent;
import 'package:flutter/services.dart';

import '../models/job.dart';
import '../utils/species_search.dart';
import 'batch_review_layout.dart';
import 'expressive_dialog.dart';
import 'review_guide.dart';
import 'rounded_scroll_viewport.dart';
import 'species_autocomplete.dart';

enum ClusterBatchViewMode { all, burst, track }

enum ClusterBatchReviewAction { markEmpty, assignSpecies }

class ClusterReviewTarget {
  const ClusterReviewTarget({
    required this.observationId,
    required this.clusterId,
    required this.clusterNumber,
    required this.item,
    required this.box,
    this.reviewUnit = '',
    this.representativeRank = 0,
    this.trackId = '',
    this.burstKey = '',
    this.centerSimilarity,
    this.membershipStrength,
    this.protectionReason,
  });

  final String observationId;
  final String clusterId;
  final int clusterNumber;
  final DetectionItem item;
  final DetectionBox box;
  final String reviewUnit;
  final int representativeRank;
  final String trackId;
  final String burstKey;
  final double? centerSimilarity;
  final double? membershipStrength;
  final String? protectionReason;

  bool get isProtected =>
      protectionReason != null && protectionReason!.trim().isNotEmpty;
  bool get isSelectable => !isProtected;

  double? get similarityScore => centerSimilarity ?? membershipStrength;

  String get trajectoryId {
    final track = trackId.trim();
    return track.isNotEmpty ? track : reviewUnit.trim();
  }

  String get trajectoryLabel {
    final key = trajectoryId;
    if (key.isEmpty) return '未记录轨迹';
    if (key.length < 32) return '轨迹 $key';
    final suffix = RegExp(r'track_(\d+)$').firstMatch(key);
    return suffix == null ? '单轨迹' : '轨迹 ${suffix.group(1)}';
  }

  String get locationLabel {
    final path = item.path.split(RegExp(r'[\\/]'));
    final camera = path.length > 1 ? path[path.length - 2] : '';
    final date = item.dateTaken ?? item.modifiedAt;
    return [
      if (camera.isNotEmpty) '机位 $camera',
      if (date != null) date.replaceFirst('T', ' ').split('.').first,
      if (box.frameIndex != null) '帧 ${box.frameIndex}',
    ].join(' · ');
  }

  String get similarityLabel => centerSimilarity != null ? '中心相似度' : '聚类归属度';

  String get similarityText {
    final score = similarityScore;
    return '$similarityLabel ${score == null ? '—' : score.toStringAsFixed(3)}';
  }

  String get displayFilename {
    final filename = item.filename.trim();
    if (filename.isNotEmpty) return filename;
    final parts = item.path.split(RegExp(r'[\\/]'));
    return parts.isEmpty ? item.path : parts.last;
  }
}

class ClusterBatchReviewSelection {
  const ClusterBatchReviewSelection({
    required this.action,
    required this.speciesName,
    required this.observationIds,
  });

  final ClusterBatchReviewAction action;
  final String speciesName;
  final List<String> observationIds;

  bool get markEmpty => action == ClusterBatchReviewAction.markEmpty;
}

class ClusterReviewPractice {
  const ClusterReviewPractice({
    required this.outlierId,
    required this.outlierName,
    required this.species,
  });

  final String outlierId;
  final String outlierName;
  final String species;
}

class ClusterBatchReviewDialog extends StatefulWidget {
  const ClusterBatchReviewDialog({
    super.key,
    required this.clusterId,
    required this.clusterNumber,
    required this.targets,
    required this.loadThumbnail,
    required this.loadContext,
    this.existingSpecies = const <String>[],
    this.practice,
  });

  final String clusterId;
  final int clusterNumber;
  final List<ClusterReviewTarget> targets;
  final Future<Uint8List> Function(String observationId) loadThumbnail;
  final Future<Uint8List> Function(String observationId) loadContext;
  final List<String> existingSpecies;
  final ClusterReviewPractice? practice;

  @override
  State<ClusterBatchReviewDialog> createState() =>
      _ClusterBatchReviewDialogState();
}

class _ClusterReviewGroup {
  const _ClusterReviewGroup({
    required this.key,
    required this.title,
    required this.subtitle,
    required this.targets,
    required this.representative,
  });

  final String key;
  final String title;
  final String subtitle;
  final List<ClusterReviewTarget> targets;
  final ClusterReviewTarget representative;
}

class _ClusterBatchReviewDialogState extends State<ClusterBatchReviewDialog> {
  static const _maxThumbnailCache = 256;
  static const _maxContextCache = 16;

  late final List<ClusterReviewTarget> _targets;
  late final Map<String, ClusterReviewTarget> _byId;
  late final Set<String> _selectableTargetIds;
  late final Set<String> _allRepresentativeIds;
  late final int _protectedCountValue;
  late final int _totalFileCount;
  late final String _sortDescriptionText;
  late final SpeciesSearchIndex _speciesSearch;
  late final TextEditingController _speciesController;
  late final FocusNode _speciesFocusNode;
  final Map<ClusterBatchViewMode, List<_ClusterReviewGroup>> _groupsCache =
      <ClusterBatchViewMode, List<_ClusterReviewGroup>>{};

  final Set<String> _selected = <String>{};
  final Set<String> _excluded = <String>{};
  final Set<String> _expandedGroups = <String>{};
  final Map<String, Future<Uint8List>> _thumbnails =
      <String, Future<Uint8List>>{};
  final Map<String, Future<Uint8List>> _contexts =
      <String, Future<Uint8List>>{};

  ClusterBatchViewMode _viewMode = ClusterBatchViewMode.all;
  bool _lowFirst = false;
  double _thumbnailSize = 140;
  String? _activeId;
  int _selectedFileCount = 0;

  @override
  void initState() {
    super.initState();
    final seen = <String>{};
    _targets = <ClusterReviewTarget>[
      for (final target in widget.targets)
        if (target.observationId.trim().isNotEmpty &&
            seen.add(target.observationId.trim()))
          target,
    ]..sort(_compareTargets);
    _byId = <String, ClusterReviewTarget>{
      for (final target in _targets) target.observationId: target,
    };
    _selectableTargetIds = <String>{
      for (final target in _targets)
        if (target.isSelectable) target.observationId,
    };
    _allRepresentativeIds = <String>{
      for (final target in _targets)
        if (target.representativeRank > 0) target.observationId,
    };
    _protectedCountValue = _targets
        .where((target) => target.isProtected)
        .length;
    _totalFileCount = _targets
        .map((target) => target.item.path)
        .where((path) => path.isNotEmpty)
        .toSet()
        .length;
    final centerCount = _targets
        .where((target) => target.centerSimilarity != null)
        .length;
    _sortDescriptionText = centerCount == 0
        ? '排序：按聚类归属度'
        : centerCount == _targets.length
        ? '排序：按中心相似度'
        : '排序：优先中心相似度，缺失项按聚类归属度';
    _speciesSearch = SpeciesSearchIndex(
      widget.existingSpecies.where((name) => !_isReservedSpeciesName(name)),
    );
    _speciesController = TextEditingController();
    _speciesFocusNode = FocusNode();
    _speciesController.addListener(_handleSpeciesChanged);
    _selected.addAll(_selectableTargetIds);
    _refreshSelectedFileCount();
    _activeId =
        _targets
            .where((target) => target.isSelectable)
            .firstOrNull
            ?.observationId ??
        _targets.firstOrNull?.observationId;
  }

  @override
  void dispose() {
    _speciesController.removeListener(_handleSpeciesChanged);
    _speciesController.dispose();
    _speciesFocusNode.dispose();
    super.dispose();
  }

  void _handleSpeciesChanged() {
    if (mounted) setState(() {});
  }

  int _compareTargets(ClusterReviewTarget left, ClusterReviewTarget right) {
    final leftScore = left.similarityScore;
    final rightScore = right.similarityScore;
    if (leftScore != null || rightScore != null) {
      if (leftScore == null) return 1;
      if (rightScore == null) return -1;
      final score = _lowFirst
          ? leftScore.compareTo(rightScore)
          : rightScore.compareTo(leftScore);
      if (score != 0) return score;
    }
    final leftRank = left.representativeRank > 0
        ? left.representativeRank
        : 1 << 30;
    final rightRank = right.representativeRank > 0
        ? right.representativeRank
        : 1 << 30;
    final rank = leftRank.compareTo(rightRank);
    if (rank != 0) return rank;
    final filename = left.displayFilename.compareTo(right.displayFilename);
    if (filename != 0) return filename;
    return left.observationId.compareTo(right.observationId);
  }

  bool _isReservedSpeciesName(String value) {
    final name = value.trim();
    if (name.isEmpty) return true;
    final lower = name.toLowerCase();
    return lower == '空' ||
        lower == 'empty' ||
        lower == 'unknown' ||
        name == '未检测' ||
        name == '错误' ||
        name == '需人工校验' ||
        name.startsWith('拒识') ||
        RegExp(r'^簇\d+$').hasMatch(name) ||
        name.startsWith('未知物种 #') ||
        name.startsWith('新模式候选 #');
  }

  bool _isAssignableSpecies(String value) => !_isReservedSpeciesName(value);

  ClusterReviewTarget? get _activeTarget =>
      _activeId == null ? null : _byId[_activeId];

  List<String> _selectableIds({bool includeExcluded = false}) => <String>[
    for (final observationId in _selectableTargetIds)
      if (includeExcluded || !_excluded.contains(observationId)) observationId,
  ];

  int get _selectedCount => _selected.length;

  int get _protectedCount => _protectedCountValue;

  String get _sortDescription => _sortDescriptionText;

  void _refreshSelectedFileCount() {
    _selectedFileCount = _selected
        .map((observationId) => _byId[observationId]?.item.path ?? '')
        .where((path) => path.isNotEmpty)
        .toSet()
        .length;
  }

  double get _tileImageHeight => math.max(68, _thumbnailSize * .6);

  Future<Uint8List> _thumbnailFor(String observationId) {
    final cached = _thumbnails[observationId];
    if (cached != null) return cached;
    final future = widget.loadThumbnail(observationId);
    _thumbnails[observationId] = future;
    while (_thumbnails.length > _maxThumbnailCache) {
      final oldest = _thumbnails.keys.firstWhere(
        (key) => key != observationId,
        orElse: () => '',
      );
      if (oldest.isEmpty) break;
      _thumbnails.remove(oldest);
    }
    return future;
  }

  Future<Uint8List> _contextFor(String observationId) {
    final cached = _contexts[observationId];
    if (cached != null) return cached;
    final future = widget.loadContext(observationId);
    _contexts[observationId] = future;
    while (_contexts.length > _maxContextCache) {
      final oldest = _contexts.keys.firstWhere(
        (key) => key != observationId,
        orElse: () => '',
      );
      if (oldest.isEmpty) break;
      _contexts.remove(oldest);
    }
    return future;
  }

  void _retryThumbnail(String observationId) {
    setState(() {
      _thumbnails.remove(observationId);
    });
  }

  void _retryContext(String observationId) {
    setState(() {
      _contexts.remove(observationId);
    });
  }

  void _toggleSelected(String observationId, bool? value) {
    final target = _byId[observationId];
    if (target == null ||
        !target.isSelectable ||
        _excluded.contains(observationId)) {
      return;
    }
    HapticFeedback.selectionClick();
    setState(() {
      if (value == true) {
        _selected.add(observationId);
      } else {
        _selected.remove(observationId);
      }
      _refreshSelectedFileCount();
    });
  }

  void _toggleExcluded(String observationId) {
    final target = _byId[observationId];
    if (target == null || !target.isSelectable) return;
    HapticFeedback.lightImpact();
    setState(() {
      if (_excluded.add(observationId)) {
        _selected.remove(observationId);
      } else {
        _excluded.remove(observationId);
      }
      _refreshSelectedFileCount();
    });
  }

  void _selectAll() {
    setState(() {
      _selected
        ..clear()
        ..addAll(_selectableIds());
      _refreshSelectedFileCount();
    });
  }

  void _invertSelection() {
    setState(() {
      for (final observationId in _selectableIds()) {
        if (!_selected.add(observationId)) {
          _selected.remove(observationId);
        }
      }
      _refreshSelectedFileCount();
    });
  }

  void _clearSelection() {
    if (_selected.isEmpty) return;
    setState(() {
      _selected.clear();
      _refreshSelectedFileCount();
    });
  }

  void _activate(String observationId) {
    if (_activeId == observationId) return;
    setState(() => _activeId = observationId);
  }

  void _setViewMode(ClusterBatchViewMode mode) {
    if (_viewMode == mode) return;
    HapticFeedback.selectionClick();
    setState(() {
      _viewMode = mode;
      _expandedGroups.clear();
      if (mode != ClusterBatchViewMode.all) {
        final groups = _groupsFor(mode);
        if (groups.isNotEmpty) _expandedGroups.add(groups.first.key);
      }
    });
  }

  void _toggleGroup(String key) {
    HapticFeedback.selectionClick();
    setState(() {
      if (!_expandedGroups.add(key)) {
        _expandedGroups.remove(key);
      }
    });
  }

  ClusterReviewTarget _representativeForGroup(
    List<ClusterReviewTarget> targets,
  ) {
    final ranked =
        targets
            .where((target) => target.representativeRank > 0)
            .toList(growable: false)
          ..sort(
            (left, right) =>
                left.representativeRank.compareTo(right.representativeRank),
          );
    if (ranked.isNotEmpty) return ranked.first;
    // Reversing sort order for outlier inspection must not select the
    // least typical target as the group's cover.
    return targets.reduce(
      (a, b) => (b.similarityScore ?? -2) > (a.similarityScore ?? -2) ? b : a,
    );
  }

  List<_ClusterReviewGroup> _groupsFor(ClusterBatchViewMode mode) {
    if (mode == ClusterBatchViewMode.all) return const <_ClusterReviewGroup>[];
    return _groupsCache.putIfAbsent(mode, () => _buildGroups(mode));
  }

  List<_ClusterReviewGroup> _buildGroups(ClusterBatchViewMode mode) {
    final buckets = <String, List<ClusterReviewTarget>>{};
    for (final target in _targets) {
      final key = switch (mode) {
        ClusterBatchViewMode.burst =>
          target.burstKey.trim().isNotEmpty
              ? 'burst:${target.burstKey.trim()}'
              : 'burst:file:${target.item.path}',
        ClusterBatchViewMode.track =>
          target.trajectoryId.isNotEmpty
              ? 'track:${target.trajectoryId}'
              : 'track:file:${target.item.path}',
        ClusterBatchViewMode.all => 'all',
      };
      buckets.putIfAbsent(key, () => <ClusterReviewTarget>[]).add(target);
    }
    final groups = <_ClusterReviewGroup>[];
    for (final entry in buckets.entries) {
      final targets = entry.value;
      final representative = _representativeForGroup(targets);
      final fileCount = targets
          .map((target) => target.item.path)
          .where((path) => path.isNotEmpty)
          .toSet()
          .length;
      final title = mode == ClusterBatchViewMode.burst
          ? '连拍 · ${representative.displayFilename}'
          : representative.trajectoryId.isNotEmpty
          ? representative.trajectoryLabel
          : '未记录轨迹 · ${representative.displayFilename}';
      groups.add(
        _ClusterReviewGroup(
          key: entry.key,
          title: title,
          subtitle:
              '${targets.length} 框 · $fileCount 文件 · 代表 ${representative.displayFilename}',
          targets: targets,
          representative: representative,
        ),
      );
    }
    return groups;
  }

  Future<void> _confirmSubmit({required bool markEmpty}) async {
    final guide = widget.practice == null
        ? null
        : const ReviewGuideStep(
            4,
            4,
            'cr-confirm-submit',
            '核对物种和数量，点「确认赋标」完成这项练习。',
          );
    final chosen = _targets
        .where(
          (target) =>
              target.isSelectable &&
              !_excluded.contains(target.observationId) &&
              _selected.contains(target.observationId),
        )
        .toList(growable: false);
    if (chosen.isEmpty) return;
    final species = _speciesSearch.resolve(_speciesController.text) ?? '';
    if (!markEmpty && !_isAssignableSpecies(species)) return;
    final files = chosen
        .map((target) => target.item.path)
        .where((path) => path.isNotEmpty)
        .toSet();
    HapticFeedback.lightImpact();
    final accepted = await showDialog<bool>(
      context: context,
      barrierDismissible: false,
      builder: (dialogContext) => AlertDialog(
        key: const ValueKey('cr-confirm-dialog'),
        title: NeriDialogTitle(
          icon: markEmpty ? Icons.block_rounded : Icons.sell_rounded,
          title: markEmpty ? '确认批量标空' : '确认批量赋标',
          danger: markEmpty,
        ),
        content: SizedBox(
          width: 430,
          child: RoundedScrollViewport.singleChild(
            padding: const EdgeInsets.symmetric(vertical: 6),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                if (guide != null) ...[
                  ReviewGuideBar(guide),
                  const SizedBox(height: 12),
                ],
                Text(
                  markEmpty
                      ? '将把 ${chosen.length} 个框标记为空，涉及 ${files.length} 个文件。'
                      : '将把 ${chosen.length} 个框标记为“$species”，涉及 ${files.length} 个文件。',
                  key: const ValueKey('cr-confirm-count'),
                ),
                const SizedBox(height: 10),
                Text(
                  '簇 ${widget.clusterNumber} · 仅修改已勾选的检测框',
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                  style: Theme.of(dialogContext).textTheme.bodySmall,
                ),
                if (_protectedCount > 0 || _excluded.isNotEmpty) ...[
                  const SizedBox(height: 8),
                  Text(
                    '已人工标注保护 $_protectedCount 框'
                    '${_excluded.isEmpty ? '' : '，已筛除异类 ${_excluded.length} 框'}。',
                    style: Theme.of(dialogContext).textTheme.bodySmall,
                  ),
                ],
                const SizedBox(height: 10),
                const Text('其他检测框和已有人工标注保持不变。本次操作不会训练模型。'),
              ],
            ),
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(dialogContext).pop(false),
            child: const Text('返回核对'),
          ),
          guideAction(
            guide,
            'cr-confirm-submit',
            FilledButton(
              key: const ValueKey('cr-confirm-submit'),
              style: markEmpty
                  ? FilledButton.styleFrom(
                      backgroundColor: Theme.of(
                        dialogContext,
                      ).colorScheme.error,
                      foregroundColor: Theme.of(
                        dialogContext,
                      ).colorScheme.onError,
                    )
                  : null,
              onPressed: () {
                HapticFeedback.lightImpact();
                Navigator.of(dialogContext).pop(true);
              },
              child: Text(
                markEmpty
                    ? '确认标空（${chosen.length} 框）'
                    : '确认赋标（${chosen.length} 框）',
              ),
            ),
          ),
        ],
      ),
    );
    if (!mounted || accepted != true) return;
    Navigator.of(context).pop(
      ClusterBatchReviewSelection(
        action: markEmpty
            ? ClusterBatchReviewAction.markEmpty
            : ClusterBatchReviewAction.assignSpecies,
        speciesName: markEmpty ? '空' : species,
        observationIds: chosen
            .map((target) => target.observationId)
            .toList(growable: false),
      ),
    );
  }

  Future<void> _openExpandedPreview(ClusterReviewTarget target) {
    final decodeWidth =
        (MediaQuery.sizeOf(context).width *
                MediaQuery.devicePixelRatioOf(context))
            .round()
            .clamp(320, 1400)
            .toInt();
    return showDialog<void>(
      context: context,
      builder: (dialogContext) => Dialog(
        key: const ValueKey('cr-expanded-preview-dialog'),
        insetPadding: const EdgeInsets.all(24),
        clipBehavior: Clip.antiAlias,
        child: SizedBox(
          width: 760,
          height: 620,
          child: Column(
            children: [
              Padding(
                padding: const EdgeInsets.fromLTRB(16, 12, 8, 8),
                child: Row(
                  children: [
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            '代表图 · ${target.displayFilename}',
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: Theme.of(
                              dialogContext,
                            ).textTheme.titleMedium,
                          ),
                          Text(
                            target.similarityText,
                            style: Theme.of(dialogContext).textTheme.bodySmall,
                          ),
                        ],
                      ),
                    ),
                    IconButton(
                      tooltip: '关闭代表图',
                      onPressed: () => Navigator.of(dialogContext).pop(),
                      icon: const Icon(Icons.close_rounded),
                    ),
                  ],
                ),
              ),
              Expanded(
                child: Padding(
                  padding: const EdgeInsets.fromLTRB(12, 0, 12, 12),
                  child: ClipRRect(
                    borderRadius: BorderRadius.circular(20),
                    child: ColoredBox(
                      color: Colors.black,
                      child: InteractiveViewer(
                        maxScale: 6,
                        child: SizedBox.expand(
                          child: _ReviewImage(
                            future: _thumbnailFor(target.observationId),
                            decodeWidth: decodeWidth,
                            fit: BoxFit.contain,
                            onRetry: () =>
                                _retryThumbnail(target.observationId),
                            retryKey: const ValueKey(
                              'cr-expanded-preview-retry',
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  ReviewGuideStep? get _guideStep {
    final practice = widget.practice;
    if (practice == null) return null;
    if (_selected.contains(practice.outlierId)) {
      if (_viewMode != ClusterBatchViewMode.all) {
        return const ReviewGuideStep(1, 4, 'cr-mode-all', '点「全部目标」，找到混入的目标。');
      }
      return ReviewGuideStep(
        1,
        4,
        'cr-exclude-${practice.outlierId}',
        '找出${practice.outlierName}，点它右上角高亮的「筛除异类」按钮。',
      );
    }
    if (_selected.isEmpty) {
      if (_selectableTargetIds.every(_excluded.contains)) {
        if (_viewMode != ClusterBatchViewMode.all) {
          return const ReviewGuideStep(
            1,
            4,
            'cr-mode-all',
            '先切换到「全部目标」恢复要标注的框。',
          );
        }
        final id = _selectableTargetIds.firstWhere(
          (id) => id != practice.outlierId,
        );
        return ReviewGuideStep(1, 4, 'cr-exclude-$id', '点高亮的撤销按钮，恢复要标注的目标。');
      }
      return const ReviewGuideStep(
        1,
        4,
        'cr-select-all',
        '点「全选」勾选目标，已筛除的框不会被选中。',
      );
    }
    if (_speciesSearch.resolve(_speciesController.text.trim()) !=
        practice.species) {
      return ReviewGuideStep(
        2,
        4,
        'cr-species-input',
        '在高亮的输入框里填写「${practice.species}」，也可以从搜索结果中选择。',
      );
    }
    return ReviewGuideStep(
      3,
      4,
      'cr-assign-species-button',
      '已选 $_selectedCount 个框。确认它们都是${practice.species}后，点「批量赋标」。',
    );
  }

  Widget _buildModeSwitch(BuildContext context, ReviewGuideStep? guide) {
    final colors = Theme.of(context).colorScheme;
    const modes = [
      (ClusterBatchViewMode.all, Icons.grid_view_rounded, '全部目标'),
      (ClusterBatchViewMode.burst, Icons.burst_mode_rounded, '按连拍'),
      (ClusterBatchViewMode.track, Icons.timeline_rounded, '按轨迹'),
    ];
    final shortLabels =
        MediaQuery.sizeOf(context).width < 430 ||
        MediaQuery.textScalerOf(context).scale(14) > 18;
    return Wrap(
      key: const ValueKey('cr-view-mode'),
      alignment: WrapAlignment.center,
      spacing: 2,
      children: [
        for (final (mode, icon, title) in modes)
          Builder(
            builder: (context) {
              final selected = _viewMode == mode;
              const round = Radius.circular(24);
              const join = Radius.circular(6);
              final shape = RoundedRectangleBorder(
                borderRadius: BorderRadius.horizontal(
                  left: selected || mode == modes.first.$1 ? round : join,
                  right: selected || mode == modes.last.$1 ? round : join,
                ),
              );
              return guideAction(
                guide,
                'cr-mode-${mode.name}',
                Semantics(
                  selected: selected,
                  inMutuallyExclusiveGroup: true,
                  child: FilledButton(
                    style: FilledButton.styleFrom(
                      shape: shape,
                      backgroundColor: selected
                          ? colors.primary
                          : colors.surface,
                      foregroundColor: selected
                          ? colors.onPrimary
                          : colors.onSurfaceVariant,
                      minimumSize: const Size(48, 44),
                      tapTargetSize: MaterialTapTargetSize.padded,
                      padding: EdgeInsets.symmetric(
                        horizontal: shortLabels ? 10 : 18,
                      ),
                      visualDensity: VisualDensity.standard,
                    ),
                    onPressed: () => _setViewMode(mode),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        if (!shortLabels) ...[
                          if (selected)
                            NeriEntrance(
                              offset: 0,
                              initialScale: .68,
                              child: Icon(icon, size: 19),
                            )
                          else
                            Icon(icon, size: 19),
                          const SizedBox(width: 8),
                        ],
                        Text(
                          title,
                          style: TextStyle(
                            fontWeight: selected
                                ? FontWeight.w700
                                : FontWeight.w500,
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              );
            },
          ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final guide = _guideStep;
    return BatchReviewLayout(
      dialogKey: const ValueKey('cluster-batch-review-dialog'),
      title: '按簇批量标注 · 簇${widget.clusterNumber}',
      guide: guide,
      subtitle: guide == null
          ? '${_targets.length} 个目标框 · $_totalFileCount 个文件'
          : '练习 · 不会修改真实标注',
      subtitleTooltip: '完整簇 ID：${widget.clusterId}',
      closeTooltip: '关闭按簇批量标注',
      headerAction: _buildModeSwitch(context, guide),
      controls: BatchReviewControls(
        prefix: 'cr',
        guide: guide,
        lowFirst: _lowFirst,
        onSort: () => setState(() {
          _lowFirst = !_lowFirst;
          _targets.sort(_compareTargets);
          _groupsCache.clear();
          if (_targets.isNotEmpty) _activeId = _targets.first.observationId;
        }),
        thumbnailSize: _thumbnailSize,
        onSize: (value) => setState(() => _thumbnailSize = value),
        onAll: _selectableTargetIds.isEmpty ? null : _selectAll,
        onInvert: _selectableTargetIds.isEmpty ? null : _invertSelection,
        onClear: _selected.isEmpty ? null : _clearSelection,
        selectedCount: _selectedCount,
        description: _sortDescription,
        badges: [
          if (_protectedCount > 0)
            ReviewChip(
              label: '保护 $_protectedCount 框',
              icon: Icons.lock_outline_rounded,
            ),
          if (_excluded.isNotEmpty)
            ReviewChip(label: '筛除异类 ${_excluded.length} 框', warning: true),
        ],
      ),
      targets: _buildTargetArea(context, theme),
      preview: _buildPreviewPane(context, theme, _activeTarget),
      footer: _buildFooter(context, theme, guide),
    );
  }

  Widget _buildTargetArea(BuildContext context, ThemeData theme) {
    if (_targets.isEmpty) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Text(
            '当前目录没有属于此簇的可复核检测框。',
            textAlign: TextAlign.center,
            style: theme.textTheme.bodyMedium?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ),
      );
    }
    final slivers = <Widget>[];
    if (_viewMode == ClusterBatchViewMode.all) {
      slivers.add(_buildGridSliver(_targets, _allRepresentativeIds));
    } else {
      final groups = _groupsFor(_viewMode);
      // A SliverToBoxAdapter per group eagerly loaded every representative
      // image. Build only the visible headers between the expanded grids.
      var start = 0;
      for (var i = 0; i < groups.length; i++) {
        final group = groups[i];
        final expanded = _expandedGroups.contains(group.key);
        if (!expanded && i != groups.length - 1) continue;
        final first = start;
        slivers.add(
          SliverList.builder(
            itemCount: i - first + 1,
            itemBuilder: (context, index) {
              final entry = groups[first + index];
              return Padding(
                padding: const EdgeInsets.only(top: 8, bottom: 2),
                child: _buildGroupHeader(
                  context,
                  theme,
                  entry,
                  _expandedGroups.contains(entry.key),
                ),
              );
            },
          ),
        );
        start = i + 1;
        if (expanded) {
          slivers.add(
            _buildGridSliver(group.targets, <String>{
              group.representative.observationId,
            }),
          );
        }
      }
    }
    slivers.add(const SliverToBoxAdapter(child: SizedBox(height: 12)));
    return CustomScrollView(
      key: const ValueKey('cr-grid-scroll'),
      // The five practice targets must be mounted for guided scrolling.
      scrollCacheExtent: widget.practice == null
          ? const ScrollCacheExtent.pixels(120)
          : const ScrollCacheExtent.viewport(6),
      slivers: slivers,
    );
  }

  Widget _buildGridSliver(
    List<ClusterReviewTarget> targets,
    Set<String> representativeIds,
  ) {
    final scale = MediaQuery.textScalerOf(context).scale(12) / 12;
    return SliverLayoutBuilder(
      builder: (context, constraints) {
        const gap = 8.0;
        final available = constraints.crossAxisExtent + gap;
        // Leave room for two independent 48 dp targets and legible scores.
        final minWidth = math.max(108.0, 108 * scale);
        final count = (available / _thumbnailSize)
            .round()
            .clamp(1, math.max(1, (available / (minWidth + gap)).floor()))
            .toInt();
        return SliverGrid(
          gridDelegate: SliverGridDelegateWithFixedCrossAxisCount(
            crossAxisCount: count,
            mainAxisExtent: _tileImageHeight + 8 + 54 * math.max(1, scale),
            crossAxisSpacing: gap,
            mainAxisSpacing: gap,
          ),
          delegate: SliverChildBuilderDelegate(
            (context, index) => _buildTargetTile(
              targets[index],
              representative: representativeIds.contains(
                targets[index].observationId,
              ),
            ),
            childCount: targets.length,
            addAutomaticKeepAlives: false,
          ),
        );
      },
    );
  }

  Widget _buildGroupHeader(
    BuildContext context,
    ThemeData theme,
    _ClusterReviewGroup group,
    bool expanded,
  ) {
    final scheme = theme.colorScheme;
    final decodeWidth = (180 * MediaQuery.devicePixelRatioOf(context))
        .round()
        .clamp(120, 360)
        .toInt();
    return Material(
      key: ValueKey('cr-group-${_viewMode.name}-${group.key}'),
      color: expanded ? scheme.secondaryContainer : scheme.surface,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: () => _toggleGroup(group.key),
        child: Padding(
          padding: const EdgeInsets.fromLTRB(4, 6, 8, 6),
          child: Row(
            children: [
              IconButton(
                key: ValueKey('cr-group-toggle-${_viewMode.name}-${group.key}'),
                tooltip: expanded ? '折叠代表图组' : '展开代表图组',
                visualDensity: VisualDensity.standard,
                onPressed: () => _toggleGroup(group.key),
                icon: Icon(
                  expanded
                      ? Icons.expand_less_rounded
                      : Icons.expand_more_rounded,
                ),
              ),
              GestureDetector(
                behavior: HitTestBehavior.opaque,
                onTap: () => _activate(group.representative.observationId),
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(10),
                  child: SizedBox(
                    key: ValueKey(
                      'cr-group-thumb-${_viewMode.name}-${group.key}',
                    ),
                    width: 70,
                    height: 56,
                    child: ColoredBox(
                      color: scheme.surfaceContainerHighest,
                      child: _ReviewImage(
                        future: _thumbnailFor(
                          group.representative.observationId,
                        ),
                        decodeWidth: decodeWidth,
                        fit: BoxFit.contain,
                        onRetry: () =>
                            _retryThumbnail(group.representative.observationId),
                        retryKey: ValueKey(
                          'cr-group-retry-${_viewMode.name}-${group.key}',
                        ),
                      ),
                    ),
                  ),
                ),
              ),
              const SizedBox(width: 10),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      children: [
                        Expanded(
                          child: Text(
                            group.title,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: theme.textTheme.titleSmall,
                          ),
                        ),
                        const SizedBox(width: 6),
                        const ReviewChip(label: '代表图', emphasized: true),
                      ],
                    ),
                    const SizedBox(height: 2),
                    Text(
                      group.subtitle,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: scheme.onSurfaceVariant,
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildTargetTile(
    ClusterReviewTarget target, {
    required bool representative,
  }) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final id = target.observationId;
    final guide = _guideStep;
    final selected = _selected.contains(id);
    final active = _activeId == id;
    final excluded = _excluded.contains(id);
    final protected = target.isProtected;
    final decodeWidth = math.max(
      64,
      (_thumbnailSize * MediaQuery.devicePixelRatioOf(context)).round(),
    );
    final status = protected
        ? target.protectionReason ?? '受保护'
        : excluded
        ? '已筛除异类'
        : target.trajectoryLabel;
    final indicatorColor = protected || excluded
        ? scheme.error
        : scheme.onSurfaceVariant;
    return ReviewTile(
      key: ValueKey('cr-target-$id'),
      selected: selected,
      active: active,
      excluded: excluded,
      protected: protected,
      onTap: () => _activate(id),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          SizedBox(
            height: _tileImageHeight,
            child: Stack(
              fit: StackFit.expand,
              children: [
                ColoredBox(
                  color: scheme.surfaceContainerHighest,
                  child: Opacity(
                    opacity: excluded
                        ? .36
                        : protected
                        ? .68
                        : 1,
                    child: _ReviewImage(
                      future: _thumbnailFor(id),
                      decodeWidth: decodeWidth,
                      fit: BoxFit.contain,
                      onRetry: () => _retryThumbnail(id),
                      retryKey: ValueKey('cr-thumb-retry-$id'),
                    ),
                  ),
                ),
                Positioned(
                  left: 0,
                  top: 0,
                  child: protected
                      ? Tooltip(
                          message: target.protectionReason!,
                          child: SizedBox.square(
                            dimension: 48,
                            child: Center(
                              child: _badgeIcon(
                                Icons.lock_outline_rounded,
                                scheme,
                              ),
                            ),
                          ),
                        )
                      : Stack(
                          alignment: Alignment.center,
                          children: [
                            CircleAvatar(
                              radius: 13,
                              backgroundColor: scheme.surface,
                            ),
                            Checkbox(
                              key: ValueKey('cr-checkbox-$id'),
                              value: selected,
                              semanticLabel: '选择 ${target.displayFilename}',
                              shape: const CircleBorder(),
                              onChanged: excluded
                                  ? null
                                  : (value) => _toggleSelected(id, value),
                              visualDensity: VisualDensity.standard,
                              materialTapTargetSize:
                                  MaterialTapTargetSize.padded,
                            ),
                          ],
                        ),
                ),
                if (!protected)
                  Positioned(
                    right: 0,
                    top: 0,
                    child: IconButton(
                      key: ValueKey('cr-exclude-$id'),
                      tooltip: excluded ? '恢复目标' : '筛除异类',
                      style: IconButton.styleFrom(
                        minimumSize: const Size.square(48),
                        padding: EdgeInsets.zero,
                        visualDensity: VisualDensity.standard,
                      ),
                      onPressed: () => _toggleExcluded(id),
                      icon: guideAction(
                        guide,
                        'cr-exclude-$id',
                        _badgeIcon(
                          excluded
                              ? Icons.undo_rounded
                              : Icons.filter_alt_off_rounded,
                          scheme,
                          highlighted: guide?.target == 'cr-exclude-$id',
                        ),
                        radius: 13,
                      ),
                    ),
                  ),
                if (representative && !excluded)
                  const Positioned(
                    left: 6,
                    bottom: 6,
                    child: ReviewChip(label: '代表图', emphasized: true),
                  ),
              ],
            ),
          ),
          Expanded(
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 9),
              child: Column(
                mainAxisAlignment: MainAxisAlignment.center,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  // Scrolling to a guide target can leave the stationary mouse
                  // over a neighbouring label. Don't cover the action with it.
                  Tooltip(
                    message: guide == null ? target.item.path : '',
                    child: Text(
                      target.displayFilename,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.labelMedium?.copyWith(
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),
                  const SizedBox(height: 2),
                  Text(
                    target.similarityText,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.labelSmall?.copyWith(
                      color: active ? scheme.primary : scheme.onSurfaceVariant,
                      fontFeatures: const [FontFeature.tabularFigures()],
                    ),
                  ),
                  const SizedBox(height: 2),
                  Row(
                    children: [
                      Icon(
                        protected
                            ? Icons.lock_outline_rounded
                            : excluded
                            ? Icons.filter_alt_off_rounded
                            : Icons.timeline_rounded,
                        size: 14,
                        color: indicatorColor,
                      ),
                      const SizedBox(width: 4),
                      Expanded(
                        child: Tooltip(
                          message: guide == null ? status : '',
                          child: Text(
                            status,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: theme.textTheme.labelSmall?.copyWith(
                              color: indicatorColor,
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _badgeIcon(
    IconData icon,
    ColorScheme colors, {
    bool highlighted = false,
  }) => CircleAvatar(
    radius: 13,
    backgroundColor: highlighted
        ? colors.primary
        : colors.surface.withValues(alpha: .96),
    foregroundColor: highlighted ? colors.onPrimary : colors.onSurfaceVariant,
    child: Icon(icon, size: 16),
  );

  Widget _buildPreviewPane(
    BuildContext context,
    ThemeData theme,
    ClusterReviewTarget? target,
  ) {
    if (target == null) {
      return const Center(child: Text('选择目标查看原图上下文。'));
    }
    final colors = theme.colorScheme;
    final id = target.observationId;
    final decodeWidth =
        (MediaQuery.sizeOf(context).width *
                MediaQuery.devicePixelRatioOf(context) *
                .5)
            .round()
            .clamp(320, 1400)
            .toInt();
    final excluded = _excluded.contains(id);
    final location = target.locationLabel.isEmpty
        ? target.displayFilename
        : target.locationLabel;
    void expand() => unawaited(_openExpandedPreview(target));
    return LayoutBuilder(
      key: const ValueKey('cr-preview-pane'),
      builder: (context, constraints) {
        final scale = MediaQuery.textScalerOf(context).scale(14) / 14;
        final compact = constraints.maxHeight < 300 * scale;
        final narrow = constraints.maxWidth < 390 * scale;
        final expandButton = narrow || compact
            ? IconButton.filledTonal(
                key: const ValueKey('cr-expand-preview'),
                visualDensity: VisualDensity.standard,
                tooltip: '展开代表图',
                onPressed: expand,
                icon: const Icon(Icons.open_in_full_rounded, size: 18),
              )
            : FilledButton.tonalIcon(
                key: const ValueKey('cr-expand-preview'),
                style: FilledButton.styleFrom(
                  minimumSize: const Size(48, 40),
                  visualDensity: VisualDensity.standard,
                  tapTargetSize: MaterialTapTargetSize.padded,
                  padding: const EdgeInsets.symmetric(horizontal: 14),
                ),
                onPressed: expand,
                icon: const Icon(Icons.open_in_full_rounded, size: 17),
                label: const Text('展开代表图'),
              );
        final header = Row(
          children: [
            Icon(
              Icons.center_focus_strong_rounded,
              color: colors.primary,
              size: 21,
            ),
            const SizedBox(width: 8),
            Expanded(
              child: Tooltip(
                message:
                    '${target.item.path}\n$location\n${target.similarityText} · ${target.trajectoryLabel}',
                child: Text(
                  target.displayFilename,
                  semanticsLabel: '当前目标 · ${target.displayFilename}',
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.titleMedium?.copyWith(
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ),
            ),
            if (target.isProtected || excluded)
              ReviewChip(label: excluded ? '已筛除' : '已保护', warning: true),
            const SizedBox(width: 6),
            expandButton,
          ],
        );
        final photo = ClipRRect(
          borderRadius: BorderRadius.circular(16),
          child: ColoredBox(
            color: Colors.black,
            child: _ReviewImage(
              key: ValueKey('cr-context-$id'),
              future: _contextFor(id),
              decodeWidth: decodeWidth,
              fit: BoxFit.contain,
              onRetry: () => _retryContext(id),
              retryKey: ValueKey('cr-context-retry-$id'),
            ),
          ),
        );
        final legend = Row(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            for (final (name, color) in const [
              ('当前框', Color(0xFFFFD600)),
              ('同帧其他框', Color(0xFF00BCD4)),
            ]) ...[
              if (name != '当前框') const SizedBox(width: 16),
              Container(
                width: 13,
                height: 13,
                decoration: BoxDecoration(
                  color: color.withValues(alpha: .18),
                  border: Border.all(color: color, width: 2),
                  borderRadius: BorderRadius.circular(3),
                ),
              ),
              const SizedBox(width: 5),
              Flexible(
                child: Text(
                  name,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.labelMedium,
                ),
              ),
            ],
          ],
        );
        final details = Row(
          children: [
            if (!narrow && !compact) ...[
              ClipRRect(
                borderRadius: BorderRadius.circular(14),
                child: ColoredBox(
                  color: colors.surfaceContainerHighest,
                  child: SizedBox(
                    width: 88,
                    height: 76,
                    child: _ReviewImage(
                      key: ValueKey('cr-crop-$id'),
                      future: _thumbnailFor(id),
                      decodeWidth: 320,
                      fit: BoxFit.contain,
                      onRetry: () => _retryThumbnail(id),
                      retryKey: const ValueKey('cr-preview-thumb-retry'),
                    ),
                  ),
                ),
              ),
              const SizedBox(width: 12),
            ],
            Expanded(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    location,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.labelLarge,
                  ),
                  const SizedBox(height: 6),
                  Wrap(
                    spacing: 4,
                    runSpacing: 4,
                    children: [
                      ReviewChip(
                        label: target.similarityText,
                        emphasized: true,
                      ),
                      if (target.box.photoBoxNumber != null)
                        ReviewChip(label: '框 #${target.box.photoBoxNumber}'),
                      if (target.trajectoryId.isNotEmpty)
                        ReviewChip(label: target.trajectoryLabel),
                      if (target.representativeRank > 0)
                        const ReviewChip(label: '代表图', emphasized: true),
                    ],
                  ),
                ],
              ),
            ),
          ],
        );
        final landscape = compact && constraints.maxWidth >= 500;
        if (landscape) {
          return Padding(
            padding: const EdgeInsets.all(10),
            child: Row(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Expanded(child: photo),
                const SizedBox(width: 12),
                Expanded(
                  child: Column(
                    children: [
                      header,
                      Expanded(
                        child: RoundedScrollViewport.singleChild(
                          primary: false,
                          child: details,
                        ),
                      ),
                      legend,
                    ],
                  ),
                ),
              ],
            ),
          );
        }
        return Padding(
          padding: EdgeInsets.fromLTRB(12, compact ? 2 : 8, 12, 10),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              header,
              if (!compact) const SizedBox(height: 6),
              Expanded(child: photo),
              const SizedBox(height: 8),
              legend,
              if (!compact) ...[
                const SizedBox(height: 10),
                ConstrainedBox(
                  constraints: BoxConstraints(
                    maxHeight: constraints.maxHeight * .28,
                  ),
                  child: RoundedScrollViewport.singleChild(
                    radius: 16,
                    primary: false,
                    child: ColoredBox(
                      color: colors.surface,
                      child: Padding(
                        padding: const EdgeInsets.all(8),
                        child: details,
                      ),
                    ),
                  ),
                ),
              ],
            ],
          ),
        );
      },
    );
  }

  Widget _buildFooter(
    BuildContext context,
    ThemeData theme,
    ReviewGuideStep? guide,
  ) {
    final count = _selectedCount;
    final species = _speciesController.text.trim();
    final resolved = _speciesSearch.resolve(species);
    final assignable = resolved != null && _isAssignableSpecies(resolved);
    final colors = theme.colorScheme;
    final search = guideAction(
      guide,
      'cr-species-input',
      SpeciesAutocomplete(
        fieldKey: const ValueKey('cr-species-input'),
        index: _speciesSearch,
        controller: _speciesController,
        focusNode: _speciesFocusNode,
        direction: OptionsViewOpenDirection.up,
        decoration: InputDecoration(
          isDense: true,
          filled: true,
          fillColor: colors.surfaceContainer,
          prefixIcon: const Icon(Icons.search_rounded),
          hintText: '搜索或输入物种名',
          helperText: species.isEmpty
              ? '支持拼音、首字母或自定义物种'
              : resolved == null
              ? '请选择候选物种，或继续输入名称。'
              : assignable
              ? '将批量赋标为“$resolved”'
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
                  key: const ValueKey('cr-species-clear'),
                  tooltip: '清空物种输入',
                  onPressed: () {
                    _speciesController.clear();
                    _speciesFocusNode.requestFocus();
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
        Icon(Icons.undo_rounded, size: 17, color: colors.onSurfaceVariant),
        const SizedBox(width: 6),
        Flexible(
          child: Text(
            count == 0
                ? '尚未选择目标'
                : '已选 $count 框 · $_selectedFileCount 文件 · 可整批撤销',
            key: const ValueKey('cr-selected-summary'),
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.bodySmall?.copyWith(
              color: colors.onSurfaceVariant,
            ),
          ),
        ),
      ],
    );
    final cancel = TextButton(
      key: const ValueKey('cr-cancel'),
      style: TextButton.styleFrom(visualDensity: VisualDensity.standard),
      onPressed: () => Navigator.of(context).pop(),
      child: const Text('取消'),
    );
    final emptyButton = FilledButton.tonalIcon(
      key: const ValueKey('cr-mark-empty-button'),
      onPressed: count == 0 || guide != null
          ? null
          : () => unawaited(_confirmSubmit(markEmpty: true)),
      style: FilledButton.styleFrom(
        foregroundColor: colors.onErrorContainer,
        backgroundColor: colors.errorContainer,
        minimumSize: const Size(48, 48),
        padding: const EdgeInsets.symmetric(horizontal: 16),
        visualDensity: VisualDensity.standard,
        shape: const StadiumBorder(),
      ),
      icon: const Icon(Icons.block_rounded, size: 18),
      label: Text('批量标空（$count 框）', textAlign: TextAlign.center),
    );
    final assignButton = guideAction(
      guide,
      'cr-assign-species-button',
      FilledButton.icon(
        key: const ValueKey('cr-assign-species-button'),
        onPressed:
            count == 0 ||
                !assignable ||
                (guide != null && guide.target != 'cr-assign-species-button')
            ? null
            : () => unawaited(_confirmSubmit(markEmpty: false)),
        style: FilledButton.styleFrom(
          minimumSize: const Size(48, 48),
          padding: const EdgeInsets.symmetric(horizontal: 18),
          visualDensity: VisualDensity.standard,
          shape: const StadiumBorder(),
        ),
        icon: const Icon(Icons.sell_outlined, size: 18),
        label: Text('批量赋标（$count 框）', textAlign: TextAlign.center),
      ),
    );
    return Material(
      color: colors.surface,
      borderRadius: BorderRadius.circular(24),
      child: Padding(
        padding: const EdgeInsets.fromLTRB(14, 12, 14, 10),
        child: LayoutBuilder(
          builder: (context, bounds) {
            final width =
                bounds.maxWidth *
                14 /
                MediaQuery.textScalerOf(context).scale(14);
            if (width >= 914) {
              return Row(
                children: [
                  Expanded(flex: 7, child: search),
                  const SizedBox(width: 18),
                  Expanded(flex: 4, child: summary),
                  cancel,
                  const SizedBox(width: 6),
                  emptyButton,
                  const SizedBox(width: 8),
                  assignButton,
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
                  children: [cancel, emptyButton, assignButton],
                ),
              ],
            );
          },
        ),
      ),
    );
  }
}

class _ReviewImage extends StatelessWidget {
  const _ReviewImage({
    super.key,
    required this.future,
    required this.decodeWidth,
    required this.fit,
    required this.onRetry,
    required this.retryKey,
  });

  final Future<Uint8List> future;
  final int decodeWidth;
  final BoxFit fit;
  final VoidCallback onRetry;
  final Key retryKey;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return FutureBuilder<Uint8List>(
      future: future,
      builder: (context, snapshot) {
        if (snapshot.hasData) {
          return Image.memory(
            snapshot.data!,
            fit: fit,
            cacheWidth: decodeWidth,
            gaplessPlayback: true,
            errorBuilder: (context, error, stackTrace) =>
                _buildError(context, scheme),
          );
        }
        if (snapshot.hasError) return _buildError(context, scheme);
        return Center(
          child: SizedBox(
            width: 22,
            height: 22,
            child: CircularProgressIndicator(
              strokeWidth: 2,
              color: scheme.primary,
            ),
          ),
        );
      },
    );
  }

  Widget _buildError(BuildContext context, ColorScheme scheme) {
    return Center(
      child: IconButton(
        key: retryKey,
        tooltip: '重新加载图片',
        onPressed: onRetry,
        icon: Icon(Icons.refresh_rounded, color: scheme.onSurfaceVariant),
      ),
    );
  }
}
