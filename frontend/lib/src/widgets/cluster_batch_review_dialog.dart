import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/gestures.dart'
    show DragStartBehavior, PointerDeviceKind;
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart' show ScrollCacheExtent;
import 'package:flutter/services.dart';

import '../models/job.dart';
import '../models/review_frame.dart';
import '../utils/media_file_types.dart';
import '../utils/preview_change_refresh.dart';
import '../utils/review_quality.dart';
import '../utils/species_search.dart';
import 'batch_review_layout.dart';
import 'expressive_dialog.dart';
import 'review_guide.dart';
import 'review_frame_dialog.dart';
import 'review_preview_pane.dart';
import 'rounded_scroll_viewport.dart';
import 'species_autocomplete.dart';
import 'track_photo_pager.dart';

part 'cluster_anomaly_part.dart';

enum ClusterBatchViewMode { all, burst, track }

enum ClusterBatchReviewAction { markEmpty, assignSpecies, linkCameraEmpty }

class ClusterReviewTarget {
  const ClusterReviewTarget({
    required this.observationId,
    required this.clusterId,
    required this.clusterNumber,
    required this.item,
    required this.box,
    this.reviewUnit = '',
    this.qualitySupplement,
    this.representativeRank = 0,
    this.trackId = '',
    this.eventId = '',
    this.burstKey = '',
    this.centerSimilarity,
    this.membershipStrength,
    this.protectionReason,
    this.linkedTargets = const <ClusterReviewTarget>[],
    this.issues = const <String>{},
    this.primaryTargets = const <String, ClusterReviewTarget>{},
    this.primarySupport = '',
    this.suggestedSpecies,
  });

  final String observationId;
  final String clusterId;
  final int clusterNumber;
  final DetectionItem item;
  final DetectionBox box;
  final String reviewUnit;
  final Map<String, dynamic>? qualitySupplement;
  final int representativeRank;
  final String trackId;
  final String eventId;
  final String burstKey;
  final double? centerSimilarity;
  final double? membershipStrength;
  final String? protectionReason;
  final List<ClusterReviewTarget> linkedTargets;
  final Set<String> issues;
  final Map<String, ClusterReviewTarget> primaryTargets;
  final String primarySupport;
  final String? suggestedSpecies;

  bool get isProtected =>
      protectionReason != null && protectionReason!.trim().isNotEmpty;
  // review_unit can also describe identical content. Only a scoped track
  // identifier can link multiple boxes for a single annotation.
  Object get trackKey {
    final id = trackId.trim();
    final path = item.path;
    if (id.isEmpty || path.trim().isEmpty) return observationId;
    final event = eventId.trim();
    if (box.frameIndex != null ||
        box.timestamp != null ||
        isVideoFileType(item.fileType) ||
        isVideoFileType(path.split('.').last)) {
      return (clusterId, 'video', previewPathKey(path), event, id);
    }
    final scope = event.isNotEmpty
        ? 'event:$event'
        : id.startsWith('event:')
        ? 'event'
        : burstKey.trim();
    if (scope.isEmpty) return observationId;
    return (clusterId, 'photo', previewDirectoryKey(path), scope, id);
  }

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
  bool get linkCameraEmpty =>
      action == ClusterBatchReviewAction.linkCameraEmpty;
}

class ClusterBatchReviewDialog extends StatefulWidget {
  const ClusterBatchReviewDialog({
    super.key,
    required this.clusterId,
    required this.clusterNumber,
    required this.targets,
    required this.loadThumbnail,
    required this.loadContext,
    this.loadFrame,
    this.existingSpecies = const <String>[],
    this.practiceSpecies,
    bool manualReview = false,
    bool anomalyReview = false,
    this.enableCameraLink = false,
    this.initialAnomalyIds,
    this.onCameraLink,
    this.onMarkTrackEmpty,
    this.onBatchSubmit,
    this.practiceCameraLink = false,
    this.loadSuggestions,
    this.loadEmptyPriority,
  }) : manualReview = manualReview || anomalyReview,
       anomalyReview = anomalyReview;

  final String clusterId;
  final int clusterNumber;
  final List<ClusterReviewTarget> targets;
  final Future<Uint8List> Function(String observationId) loadThumbnail;
  final Future<Uint8List> Function(String observationId) loadContext;
  final ReviewFrameLoader? loadFrame;
  final List<String> existingSpecies;
  final String? practiceSpecies;
  final bool manualReview;
  final bool anomalyReview;
  final bool enableCameraLink;

  /// Other bursts of a shared cluster are visible but require an explicit choice.
  final Set<String>? initialAnomalyIds;

  /// Runs a nested review and returns only the IDs actually saved.
  final Future<Set<String>> Function(List<String> ids)? onCameraLink;
  final Future<Set<String>> Function(List<String> ids)? onMarkTrackEmpty;

  /// Keep the review open and remove only the observations saved by the host.
  final Future<Set<String>> Function(ClusterBatchReviewSelection selection)?
  onBatchSubmit;
  final bool practiceCameraLink;
  final Future<Map<String, ({String species, double similarity})>> Function(
    List<ClusterReviewTarget>,
  )?
  loadSuggestions;
  final Future<Map<String, String>> Function(
    List<List<String>> tracks,
    Future<void> abort,
  )?
  loadEmptyPriority;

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
  late final Map<String, List<ClusterReviewTarget>> _linkedByRepresentative;
  late final List<ClusterReviewTarget> _allEffectiveTargets;
  late final Set<String> _selectableTargetIds;
  late final Set<String> _allRepresentativeIds;
  late int _protectedCountValue;
  late int _totalFileCount;
  late final String _sortDescriptionText;
  late final SpeciesSearchIndex _speciesSearch;
  late final TextEditingController _speciesController;
  late final FocusNode _speciesFocusNode;
  final Map<ClusterBatchViewMode, List<_ClusterReviewGroup>> _groupsCache =
      <ClusterBatchViewMode, List<_ClusterReviewGroup>>{};

  final Set<String> _normalSelection = <String>{};
  final Set<String> _emptySelection = <String>{};
  Set<String> get _selected => _anomalyFilter == _AnomalyFilter.suspectedEmpty
      ? _emptySelection
      : _normalSelection;
  final Set<String> _excluded = <String>{};
  final Set<String> _expandedGroups = <String>{};
  final Map<String, Future<Uint8List>> _thumbnails =
      <String, Future<Uint8List>>{};
  final Map<String, Future<Uint8List>> _contexts =
      <String, Future<Uint8List>>{};

  ClusterBatchViewMode _viewMode = ClusterBatchViewMode.all;
  final _trackByBox = <String, _ClusterReviewGroup>{};
  bool get _trackView => _viewMode == ClusterBatchViewMode.track;
  int _selectedTrackCount = 0;
  bool _lowFirst = false;
  late double _thumbnailSize;
  String? _activeId;
  int _selectedFileCount = 0;
  int _selectedBoxCount = 0;
  Map<String, ({String species, double similarity})> _anomalySuggestions =
      const <String, ({String species, double similarity})>{};
  bool _anomalySuggestionsLoading = false;
  bool _anomalySuggestionsFailed = false;
  int _anomalySuggestionGeneration = 0;
  _AnomalyFilter _anomalyFilter = _AnomalyFilter.all;
  final _emptyAbort = Completer<void>();
  final _emptyPriority = <String, String>{};
  bool _emptyLoading = false;
  bool _emptyUnavailable = false;
  bool _reviewStarted = false;
  bool _pinEmpty = false;
  bool _weakPriorityFirst = false;
  final _anomalyScroll = ScrollController(keepScrollOffset: false);
  int _gridColumns = 1;
  double _gridRowStride = 0;

  @override
  void initState() {
    super.initState();
    _thumbnailSize = widget.anomalyReview ? 180 : 140;
    _lowFirst = widget.manualReview;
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
    _linkedByRepresentative = <String, List<ClusterReviewTarget>>{
      if (widget.manualReview)
        for (final target in _targets)
          target.observationId: _dedupeTargets([
            ...target.linkedTargets,
            target,
          ]),
    };
    _allEffectiveTargets = widget.manualReview
        ? _dedupeTargets(
            _linkedByRepresentative.values.expand((targets) => targets),
          )
        : _targets;
    _selectableTargetIds = <String>{
      for (final target in _targets)
        if (target.isSelectable) target.observationId,
    };
    _allRepresentativeIds = widget.manualReview
        ? <String>{for (final target in _targets) target.observationId}
        : <String>{
            for (final target in _targets)
              if (target.representativeRank > 0) target.observationId,
          };
    _refreshTargetCounts();
    if (!widget.manualReview) {
      final tracks = _groupsFor(ClusterBatchViewMode.track);
      for (final track in tracks) {
        for (final member in track.targets) {
          _trackByBox[member.observationId] = track;
        }
      }
      if (tracks.length < _targets.length) {
        _viewMode = ClusterBatchViewMode.track;
      }
    }
    if (widget.anomalyReview) {
      _sortDescriptionText = '排序：异常代表图';
    } else if (widget.manualReview) {
      _sortDescriptionText = '排序：按轨迹代表文件';
    } else {
      final centerCount = _targets
          .where((target) => target.centerSimilarity != null)
          .length;
      _sortDescriptionText = centerCount == 0
          ? '排序：按聚类归属度'
          : centerCount == _targets.length
          ? '排序：按中心相似度'
          : '排序：优先中心相似度，缺失项按聚类归属度';
    }
    _speciesSearch = SpeciesSearchIndex([
      if (_allowDirectEmpty) '空',
      ...widget.existingSpecies.where((name) => !_isReservedSpeciesName(name)),
    ]);
    _speciesController = TextEditingController();
    _speciesFocusNode = FocusNode();
    _speciesController.addListener(_handleSpeciesChanged);
    if (widget.anomalyReview) {
      _selected.addAll(<String>{
        for (final target in _targets)
          if (_anomalyShouldSelectByDefault(target)) target.observationId,
      });
    } else {
      _selected.addAll(_selectableTargetIds);
    }
    _refreshSelectedFileCount();
    final initialTargets = _visibleReviewTargets;
    _activeId =
        initialTargets
            .where((target) => target.isSelectable)
            .firstOrNull
            ?.observationId ??
        initialTargets.firstOrNull?.observationId;
    if (widget.anomalyReview) {
      unawaited(_loadAnomalySuggestions());
      if (widget.loadEmptyPriority != null) {
        _emptyLoading = true;
        WidgetsBinding.instance.addPostFrameCallback((_) {
          if (mounted) unawaited(_loadEmptyPriority());
        });
      }
    }
  }

  @override
  void dispose() {
    if (!_emptyAbort.isCompleted) _emptyAbort.complete();
    _anomalyScroll.dispose();
    _speciesController.removeListener(_handleSpeciesChanged);
    _speciesController.dispose();
    _speciesFocusNode.dispose();
    super.dispose();
  }

  void _handleSpeciesChanged() {
    if (mounted) setState(() {});
  }

  void _updateClusterState(VoidCallback callback) => setState(callback);

  BuildContext get _clusterContext => context;

  ScrollBehavior _mouseDragScrollBehavior(BuildContext context) {
    return ScrollConfiguration.of(
      context,
    ).copyWith(dragDevices: PointerDeviceKind.values.toSet());
  }

  List<ClusterReviewTarget> _dedupeTargets(
    Iterable<ClusterReviewTarget> targets,
  ) {
    final result = <ClusterReviewTarget>[];
    final indexById = <String, int>{};
    for (final target in targets) {
      final id = target.observationId.trim();
      if (id.isEmpty) continue;
      final existingIndex = indexById[id];
      if (existingIndex != null) {
        if (!result[existingIndex].isProtected && target.isProtected) {
          result[existingIndex] = target;
        }
        continue;
      }
      indexById[id] = result.length;
      result.add(target);
    }
    return result;
  }

  String _extensionForPath(String path) {
    final fileName = path.trim().split(RegExp(r'[/\\]')).last;
    final separator = fileName.lastIndexOf('.');
    if (separator < 0 || separator == fileName.length - 1) return '';
    return fileName.substring(separator + 1);
  }

  bool _isFrameTarget(ClusterReviewTarget target) {
    return target.box.frameIndex != null ||
        target.box.timestamp != null ||
        isVideoFileType(target.item.fileType) ||
        isVideoFileType(_extensionForPath(target.item.path));
  }

  ({int count, String unit}) _associationSummary(
    Iterable<ClusterReviewTarget> targets,
  ) {
    final items = targets.toList(growable: false);
    final usesFrames = items.any(_isFrameTarget);
    final keys = <String>{};
    for (final target in items) {
      final path = target.item.path.trim();
      final observationId = target.observationId.trim();
      final media = path.isNotEmpty ? path : observationId;
      if (!usesFrames) {
        keys.add(media);
        continue;
      }
      final frameIndex = target.box.frameIndex;
      if (frameIndex != null) {
        keys.add('$media#frame:$frameIndex');
        continue;
      }
      final timestamp = target.box.timestamp;
      if (timestamp != null) {
        keys.add('$media#time:${timestamp.toStringAsFixed(3)}');
        continue;
      }
      if (isVideoFileType(target.item.fileType) ||
          isVideoFileType(_extensionForPath(target.item.path))) {
        keys.add('$media#target:$observationId');
      } else {
        keys.add('$media#image');
      }
    }
    return (count: keys.length, unit: usesFrames ? '帧' : '张');
  }

  String _associationLabel(Iterable<ClusterReviewTarget> targets) {
    final summary = _associationSummary(targets);
    return '关联 ${summary.count} ${summary.unit}';
  }

  List<ClusterReviewTarget> _linkedTargetsForId(String representativeId) {
    return _linkedByRepresentative[representativeId] ?? <ClusterReviewTarget>[];
  }

  String _linkedAssociationLabel(String representativeId) {
    return _associationLabel(_linkedTargetsForId(representativeId));
  }

  int _compareTargets(ClusterReviewTarget left, ClusterReviewTarget right) {
    if (widget.manualReview) {
      final track = left.trajectoryLabel.compareTo(right.trajectoryLabel);
      if (track != 0) return _lowFirst ? track : -track;
      final filename = left.displayFilename.compareTo(right.displayFilename);
      if (filename != 0) return _lowFirst ? filename : -filename;
      final observationId = left.observationId.compareTo(right.observationId);
      return _lowFirst ? observationId : -observationId;
    }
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
  bool get _allowDirectEmpty =>
      widget.anomalyReview &&
      widget.practiceSpecies == null &&
      !widget.practiceCameraLink;

  ClusterReviewTarget? get _activeTarget {
    final target = _activeId == null ? null : _byId[_activeId];
    if (target == null) return null;
    if (widget.anomalyReview && !_anomalyMatchesFilter(target)) return null;
    return target;
  }

  List<String> _selectableIds({bool includeExcluded = false}) => <String>[
    for (final observationId
        in widget.anomalyReview
            ? _anomalyVisibleSelectableIds
            : _selectableTargetIds)
      if (includeExcluded || !_excluded.contains(observationId)) observationId,
  ];

  List<ClusterReviewTarget> get _selectedRepresentatives =>
      <ClusterReviewTarget>[
        for (final target
            in widget.anomalyReview ? _anomalyVisibleTargets : _targets)
          if (target.isSelectable &&
              !_excluded.contains(target.observationId) &&
              _selected.contains(target.observationId))
            target,
      ];

  List<ClusterReviewTarget> _effectiveTargetsForRepresentatives(
    Iterable<ClusterReviewTarget> representatives,
  ) {
    final selectedRepresentatives = representatives.toList(growable: false);
    if (!widget.manualReview) return selectedRepresentatives;
    final seen = <String>{};
    final result = <ClusterReviewTarget>[];
    for (final representative in selectedRepresentatives) {
      for (final target in _linkedTargetsForId(representative.observationId)) {
        final id = target.observationId.trim();
        if (id.isEmpty ||
            target.isProtected ||
            _excluded.contains(target.observationId) ||
            _excluded.contains(id) ||
            !seen.add(id)) {
          continue;
        }
        result.add(target);
      }
    }
    return result;
  }

  List<ClusterReviewTarget> get _selectedEffectiveTargets =>
      _effectiveTargetsForRepresentatives(_selectedRepresentatives);

  int get _selectedCount =>
      widget.anomalyReview ? _selectedRepresentatives.length : _selected.length;

  int get _protectedCount => _protectedCountValue;

  void _refreshTargetCounts() {
    _protectedCountValue = _allEffectiveTargets
        .where((t) => t.isProtected)
        .length;
    _totalFileCount = _allEffectiveTargets
        .map((t) => t.item.path)
        .where((path) => path.isNotEmpty)
        .toSet()
        .length;
  }

  String get _sortDescription => _anomalyFilter == _AnomalyFilter.suspectedEmpty
      ? '排序：疑似空片优先级'
      : _pinEmpty && _anomalyFilter == _AnomalyFilter.all
      ? '排序：疑似空片优先'
      : _sortDescriptionText;

  void _refreshSelectedFileCount() {
    final selected = _selectedEffectiveTargets;
    if (_trackView) {
      _selectedTrackCount = selected
          .map((t) => _trackByBox[t.observationId])
          .toSet()
          .length;
    }
    _selectedBoxCount = selected.length;
    _selectedFileCount = selected
        .map((target) => target.item.path)
        .where((path) => path.isNotEmpty)
        .toSet()
        .length;
  }

  double get _tileImageHeight =>
      math.max(68, _thumbnailSize * (widget.anomalyReview ? .84 : .6));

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

  List<ClusterReviewTarget> get _visibleReviewTargets {
    if (widget.anomalyReview) return _anomalyVisibleTargets;
    if (!_trackView) return _targets;
    return [
      for (final target in _targets)
        if (_trackByBox[target.observationId]!.representative == target) target,
    ];
  }

  Iterable<String> _tileIds(String id) sync* {
    if (!_trackView) {
      yield id;
      return;
    }
    for (final member in _trackByBox[id]!.targets) {
      if (member.isSelectable) yield member.observationId;
    }
  }

  void _toggleSelected(String observationId, bool? value) {
    final target = _byId[observationId];
    if (target == null ||
        !target.isSelectable ||
        (widget.anomalyReview && !_anomalyMatchesFilter(target)) ||
        (!_trackView && _excluded.contains(observationId))) {
      return;
    }
    HapticFeedback.selectionClick();
    setState(() {
      for (final id in _tileIds(observationId)) {
        if (_excluded.contains(id)) continue;
        if (value == true) {
          _selected.add(id);
        } else {
          _selected.remove(id);
        }
      }
      _refreshSelectedFileCount();
    });
  }

  void _toggleExcluded(String observationId) {
    final target = _byId[observationId];
    if (target == null || !target.isSelectable) return;
    HapticFeedback.lightImpact();
    setState(() {
      final ids = _tileIds(observationId).toList();
      if (ids.every(_excluded.contains)) {
        _excluded.removeAll(ids);
      } else {
        _excluded.addAll(ids);
        _normalSelection.removeAll(ids);
        _emptySelection.removeAll(ids);
      }
      _refreshSelectedFileCount();
    });
  }

  void _selectAll() {
    setState(() {
      if (widget.anomalyReview) {
        _selected.addAll(_selectableIds());
      } else {
        _selected
          ..clear()
          ..addAll(_selectableIds());
      }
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
    if (widget.anomalyReview) {
      if (_selectedEffectiveTargets.isEmpty) return;
      setState(() {
        _selected.removeAll(_anomalyVisibleSelectableIds);
        _refreshSelectedFileCount();
      });
      return;
    }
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
      if (_trackView) {
        _activeId = _trackByBox[_activeId]?.representative.observationId;
        _refreshSelectedFileCount();
      } else if (mode == ClusterBatchViewMode.burst) {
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
    final buckets = <Object, List<ClusterReviewTarget>>{};
    for (final target in _targets) {
      final Object key = switch (mode) {
        ClusterBatchViewMode.burst =>
          target.burstKey.trim().isNotEmpty
              ? 'burst:${target.burstKey.trim()}'
              : 'burst:file:${target.item.path}',
        ClusterBatchViewMode.track => target.trackKey,
        ClusterBatchViewMode.all => 'all',
      };
      buckets.putIfAbsent(key, () => <ClusterReviewTarget>[]).add(target);
    }
    final groups = <_ClusterReviewGroup>[];
    for (final entry in buckets.entries) {
      final targets = entry.value;
      final editable = targets.where((t) => t.isSelectable).toList();
      final choices = editable.isEmpty ? targets : editable;
      final representative = mode == ClusterBatchViewMode.track
          ? reviewRepresentative(
              choices,
              (t) => ReviewQuality.forBox(
                t.item,
                t.box,
                supplement: t.qualitySupplement,
              ),
              breakTie: (a, b) =>
                  a.representativeRank > 0 &&
                  (b.representativeRank <= 0 ||
                      a.representativeRank < b.representativeRank),
            )
          : _representativeForGroup(choices);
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
          key: mode == ClusterBatchViewMode.track
              ? 'track:${representative.observationId}'
              : entry.key as String,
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

  Future<void> _confirmSubmit({
    bool markEmpty = false,
    ClusterReviewTarget? single,
  }) async {
    final manualReview = widget.manualReview || _trackView;
    final resolvedAction = markEmpty
        ? ClusterBatchReviewAction.markEmpty
        : ClusterBatchReviewAction.assignSpecies;
    final guide = widget.practiceSpecies == null
        ? null
        : const ReviewGuideStep(
            4,
            4,
            'cr-confirm-submit',
            '核对物种和数量，点「确认联动赋标」完成校验。',
          );
    assert(single == null || markEmpty);
    final chosen = single == null
        ? _selectedEffectiveTargets
        : _cameraLinkEligibility(single).targets;
    if (chosen.isEmpty) return;
    final species = markEmpty
        ? '空'
        : _speciesSearch.resolve(_speciesController.text) ?? '';
    if (!markEmpty && !_isAssignableSpecies(species)) {
      return;
    }
    final chosenTrackCount = single != null
        ? 1
        : _trackView
        ? _selectedTrackCount
        : manualReview
        ? _selectedRepresentatives.length
        : chosen.length;
    final files = chosen
        .map((target) => target.item.path)
        .where((path) => path.isNotEmpty)
        .toSet();
    final protectionNotice = manualReview
        ? <String>[
            if (_protectedCount > 0) '保护 $_protectedCount 框不会被联动修改',
            if (_excluded.isNotEmpty)
              _trackView
                  ? '已排除 ${_excluded.length} 个框'
                  : '已排除 ${_excluded.length} 条轨迹',
          ].join('，')
        : null;
    final titleText = single != null
        ? '仅标空当前轨迹'
        : widget.anomalyReview && markEmpty
        ? '标空已选轨迹'
        : manualReview
        ? markEmpty
              ? '确认联动标空'
              : '确认联动赋标'
        : markEmpty
        ? '确认批量标空'
        : '确认批量赋标';
    final countText = single != null
        ? '将「${single.displayFilename}」所在轨迹的 ${chosen.length} 个框标为空，涉及 ${files.length} 个文件。'
        : widget.anomalyReview && markEmpty
        ? '将已选 $chosenTrackCount 条轨迹的 ${chosen.length} 个框标为空，涉及 ${files.length} 个文件。'
        : manualReview
        ? markEmpty
              ? '将联动 $chosenTrackCount 条轨迹的 ${chosen.length} 个框标记为空，涉及 ${files.length} 个文件。'
              : '将联动 $chosenTrackCount 条轨迹的 ${chosen.length} 个框标记为“$species”，涉及 ${files.length} 个文件。'
        : markEmpty
        ? '将把 ${chosen.length} 个框标记为空，涉及 ${files.length} 个文件。'
        : '将把 ${chosen.length} 个框标记为“$species”，涉及 ${files.length} 个文件。';
    final detailText = single != null
        ? '忽略其他勾选，不搜索同机位相似目标。'
        : widget.anomalyReview && markEmpty
        ? '仅标空当前可见的已选轨迹，不搜索同机位相似目标。'
        : widget.anomalyReview
        ? '仅处理当前可见的已选轨迹，其他目标不变'
        : _trackView
        ? '簇 ${widget.clusterNumber} · 仅联动当前簇内已选轨迹的可编辑框'
        : manualReview
        ? '仅联动当前已勾选的轨迹代表及其关联框'
        : '簇 ${widget.clusterNumber} · 仅修改已勾选的检测框';
    final noteText = single != null
        ? '其他轨迹和受保护框保持不变，可撤销。'
        : widget.anomalyReview
        ? '未选及受保护目标保持不变。本次操作不会训练模型。'
        : manualReview
        ? '联动仅修改所选轨迹内未受保护的关联框，其他检测框和已有人工标注保持不变。本次操作不会训练模型。'
        : '其他检测框和已有人工标注保持不变。本次操作不会训练模型。';
    final confirmLabel = widget.anomalyReview && markEmpty
        ? '确认标空（${chosen.length} 框）'
        : widget.manualReview
        ? markEmpty
              ? '确认联动标空（${chosen.length} 框）'
              : '确认联动赋标（${chosen.length} 框）'
        : markEmpty
        ? '确认标空（${chosen.length} 框）'
        : '确认赋标（${chosen.length} 框）';
    HapticFeedback.lightImpact();
    final accepted = await showDialog<bool>(
      context: context,
      barrierDismissible: false,
      builder: (dialogContext) => AlertDialog(
        key: const ValueKey('cr-confirm-dialog'),
        title: NeriDialogTitle(
          icon: markEmpty ? Icons.block_rounded : Icons.sell_rounded,
          title: titleText,
          danger: markEmpty,
        ),
        content: SizedBox(
          width: 430,
          child: ScrollConfiguration(
            behavior: _mouseDragScrollBehavior(dialogContext),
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
                  Text(countText, key: const ValueKey('cr-confirm-count')),
                  const SizedBox(height: 10),
                  Text(
                    detailText,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: Theme.of(dialogContext).textTheme.bodySmall,
                  ),
                  if (!manualReview &&
                      (_protectedCount > 0 || _excluded.isNotEmpty)) ...[
                    const SizedBox(height: 8),
                    Text(
                      '已人工标注保护 $_protectedCount 框'
                      '${_excluded.isEmpty ? '' : '，已筛除异类 ${_excluded.length} 框'}。',
                      style: Theme.of(dialogContext).textTheme.bodySmall,
                    ),
                  ] else if (manualReview &&
                      protectionNotice != null &&
                      protectionNotice.isNotEmpty) ...[
                    const SizedBox(height: 8),
                    Text(
                      '$protectionNotice。',
                      style: Theme.of(dialogContext).textTheme.bodySmall,
                    ),
                  ],
                  const SizedBox(height: 10),
                  Text(noteText),
                ],
              ),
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
              child: Text(confirmLabel),
            ),
          ),
        ],
      ),
    );
    if (!mounted || accepted != true) return;
    final ids = chosen
        .map((target) => target.observationId)
        .toList(growable: false);
    final saveTrack = widget.onMarkTrackEmpty;
    if (single != null && saveTrack != null) {
      final saved = await saveTrack(ids);
      if (mounted && saved.isNotEmpty) _removeReviewedTracks(saved);
      return;
    }
    await _submitSelection(
      ClusterBatchReviewSelection(
        action: resolvedAction,
        speciesName: species,
        observationIds: ids,
      ),
    );
  }

  Future<void> _submitSelection(ClusterBatchReviewSelection selection) async {
    final submit = widget.onBatchSubmit;
    if (submit == null) {
      Navigator.of(context).pop(selection);
      return;
    }
    final saved = await submit(selection);
    if (mounted && saved.isNotEmpty) _removeReviewedTracks(saved);
  }

  Future<void> _openExpandedPreview(
    ClusterReviewTarget target,
    String representativeId,
  ) {
    final id = target.observationId;
    final kind = widget.anomalyReview
        ? '异常代表图'
        : widget.manualReview
        ? '轨迹代表图'
        : '代表图';
    final loader = widget.loadFrame;
    return showReviewFrameDialog(
      context,
      title: '$kind · ${target.displayFilename}',
      focusTarget: widget.anomalyReview,
      subtitle: widget.manualReview
          ? '${_linkedAssociationLabel(representativeId)} · ${target.trajectoryLabel}'
          : target.similarityText,
      load: () async => loader == null
          ? ReviewFrame(await widget.loadContext(id))
          : await loader(id),
    );
  }

  ReviewGuideStep? get _guideStep {
    if (widget.practiceCameraLink) {
      final id = _targets.single.observationId;
      if (_anomalyVisibleTargets.isEmpty) {
        return const ReviewGuideStep(
          1,
          2,
          'anomaly-filter-all',
          '点「全部异常」，找回树框。',
        );
      }
      if (_excluded.contains(id)) {
        return ReviewGuideStep(1, 2, 'cr-exclude-$id', '先恢复树框，再右击它。');
      }
      return const ReviewGuideStep(
        1,
        2,
        'practice-tree-menu',
        '右击树干缩略图，选择「同机位联动标空」。触屏可长按。这里也能按簇勾选目标，不必另开窗口。',
      );
    }
    final species = widget.practiceSpecies;
    if (species == null || !widget.anomalyReview) return null;
    final id = _targets.single.observationId;
    if (_anomalyVisibleTargets.isEmpty) {
      return const ReviewGuideStep(
        1,
        4,
        'anomaly-filter-all',
        '点「全部异常」重新显示这条轨迹。',
      );
    }
    if (_excluded.contains(id)) {
      return ReviewGuideStep(1, 4, 'cr-exclude-$id', '点撤销按钮，恢复梅花鹿代表图。');
    }
    if (!_selected.contains(id)) {
      return ReviewGuideStep(
        1,
        4,
        'cr-checkbox-$id',
        '核对代表图里的梅花鹿，点左上角的圆圈。勾选这一张，就能一起校验同一轨迹的 2 张照片。',
      );
    }
    if (_speciesSearch.resolve(_speciesController.text.trim()) != species) {
      return ReviewGuideStep(
        2,
        4,
        'cr-species-input',
        '在高亮的输入框里填写「$species」，也可以从搜索结果中选择。',
      );
    }
    return ReviewGuideStep(
      3,
      4,
      'cr-assign-species-button',
      '已选 $_selectedBoxCount 个框。确认它们都是「$species」后，点「批量赋标」。',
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
    final manualReview = widget.manualReview;
    final visibleSelectableIds = widget.anomalyReview
        ? _anomalyVisibleSelectableIds
        : _selectableTargetIds;
    final hasVisibleSelection = widget.anomalyReview
        ? _selectedRepresentatives.isNotEmpty
        : _selected.isNotEmpty;
    final anomalySubtitle = widget.anomalyReview
        ? _anomalyVisibleTargets.length == _targets.length
              ? '${_targets.length} 个异常目标 · 关联 ${_allEffectiveTargets.length} 个框 · $_totalFileCount 个文件'
              : '显示 ${_anomalyVisibleTargets.length}/${_targets.length} 个异常目标 · 关联 ${_allEffectiveTargets.length} 个框 · $_totalFileCount 个文件'
        : null;
    final reviewControls = BatchReviewControls(
      prefix: 'cr',
      guide: guide,
      lowFirst: _anomalyFilter == _AnomalyFilter.suspectedEmpty
          ? _weakPriorityFirst
          : _pinEmpty && _anomalyFilter == _AnomalyFilter.all
          ? false
          : _lowFirst,
      onSort: () => setState(() {
        if (_anomalyFilter == _AnomalyFilter.suspectedEmpty) {
          _weakPriorityFirst = !_weakPriorityFirst;
        } else {
          _lowFirst =
              _pinEmpty && _anomalyFilter == _AnomalyFilter.all || !_lowFirst;
          _pinEmpty = false;
          _targets.sort(_compareTargets);
        }
        _groupsCache.remove(ClusterBatchViewMode.burst);
        if (_targets.isNotEmpty) {
          _activeId = _visibleReviewTargets.firstOrNull?.observationId;
        }
      }),
      thumbnailSize: _thumbnailSize,
      onSize: (value) => setState(() => _thumbnailSize = value),
      onAll: visibleSelectableIds.isEmpty ? null : _selectAll,
      onInvert: visibleSelectableIds.isEmpty ? null : _invertSelection,
      onClear: hasVisibleSelection ? _clearSelection : null,
      selectedCount: manualReview ? _selectedBoxCount : _selectedCount,
      description: _trackView ? '勾选代表图可联动同簇轨迹，切换「全部目标」可逐框调整' : _sortDescription,
      badges: [
        if (widget.enableCameraLink && _allowDirectEmpty)
          const ReviewChip(
            key: ValueKey('anomaly-link-instruction'),
            label: '右击缩略图或预览图，可单独联动标空当前轨迹',
            icon: Icons.info_outline_rounded,
            warning: true,
          ),
        if (_protectedCount > 0)
          ReviewChip(
            label: '保护 $_protectedCount 框',
            icon: Icons.lock_outline_rounded,
          ),
        if (_excluded.isNotEmpty)
          ReviewChip(
            label: manualReview
                ? '筛除异类 ${_excluded.length} 条轨迹'
                : '筛除异类 ${_excluded.length} 框',
            warning: true,
          ),
      ],
    );
    final layout = ScrollConfiguration(
      behavior: _mouseDragScrollBehavior(context),
      child: BatchReviewLayout(
        dialogKey: const ValueKey('cluster-batch-review-dialog'),
        title: widget.anomalyReview
            ? widget.targets.any(
                    (t) => t.clusterNumber > 0 && t.clusterId.isNotEmpty,
                  )
                  ? '异常审核与按簇标注'
                  : '异常目标人工审核'
            : manualReview
            ? '拒识框人工审核'
            : '按簇批量标注 · 簇${widget.clusterNumber}',
        guide: guide,
        subtitle: guide == null
            ? widget.anomalyReview
                  ? anomalySubtitle!
                  : manualReview
                  ? '${_targets.length} 个目标 · 关联 ${_allEffectiveTargets.length} 个框 · $_totalFileCount 个文件'
                  : _trackView
                  ? '${_groupsFor(ClusterBatchViewMode.track).length} 条轨迹 · ${_targets.length} 个框 · $_totalFileCount 个文件'
                  : '${_targets.length} 个目标框 · $_totalFileCount 个文件'
            : '练习 · 不会修改真实标注',
        subtitleTooltip: manualReview ? null : '完整簇 ID：${widget.clusterId}',
        closeTooltip: widget.anomalyReview
            ? '关闭异常目标人工审核'
            : manualReview
            ? '关闭拒识框人工审核'
            : '关闭按簇批量标注',
        headerAction: manualReview ? null : _buildModeSwitch(context, guide),
        controls: widget.anomalyReview
            ? Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: <Widget>[
                  Padding(
                    padding: const EdgeInsets.fromLTRB(2, 0, 2, 4),
                    child: _buildAnomalyFilters(context),
                  ),
                  reviewControls,
                ],
              )
            : reviewControls,
        targets: KeyedSubtree(
          key: ValueKey(_anomalyFilter == _AnomalyFilter.suspectedEmpty),
          child: _buildTargetArea(context, theme),
        ),
        preview: _buildPreviewPane(context, _activeTarget),
        footer: _buildFooter(context, theme, guide),
      ),
    );
    if (widget.loadEmptyPriority == null) return layout;
    return Focus(
      canRequestFocus: false,
      onKeyEvent: (_, _) {
        _reviewStarted = true;
        return KeyEventResult.ignored;
      },
      child: Listener(
        onPointerDown: (_) => _reviewStarted = true,
        onPointerSignal: (_) => _reviewStarted = true,
        onPointerPanZoomStart: (_) => _reviewStarted = true,
        child: layout,
      ),
    );
  }

  Widget _buildTargetArea(BuildContext context, ThemeData theme) {
    if (_targets.isEmpty) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Text(
            widget.anomalyReview
                ? '当前没有待人工审核的异常目标。'
                : widget.manualReview
                ? '当前没有待人工审核的拒识框。'
                : '当前目录没有属于此簇的可复核检测框。',
            textAlign: TextAlign.center,
            style: theme.textTheme.bodyMedium?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ),
      );
    }
    final visibleTargets = _visibleReviewTargets;
    if (visibleTargets.isEmpty) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Text(
            _anomalyFilter == _AnomalyFilter.suspectedEmpty
                ? '当前没有符合条件的疑似空片，其他异常仍可正常审核。'
                : '当前筛选没有匹配的异常目标。',
            textAlign: TextAlign.center,
            style: theme.textTheme.bodyMedium?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ),
      );
    }
    final slivers = <Widget>[];
    if (_trackView) {
      slivers.add(
        _buildGridSliver(visibleTargets, {
          for (final t in visibleTargets)
            if (_trackByBox[t.observationId]!.targets.length > 1)
              t.observationId,
        }),
      );
    } else if (widget.manualReview || _viewMode == ClusterBatchViewMode.all) {
      slivers.add(_buildGridSliver(visibleTargets, _allRepresentativeIds));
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
    return ScrollConfiguration(
      behavior: _mouseDragScrollBehavior(context),
      child: CustomScrollView(
        key: const ValueKey('cr-grid-scroll'),
        controller: widget.anomalyReview ? _anomalyScroll : null,
        dragStartBehavior: DragStartBehavior.down,
        scrollCacheExtent: const ScrollCacheExtent.pixels(120),
        slivers: slivers,
      ),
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
        final extent =
            _tileImageHeight +
            8 +
            (widget.anomalyReview ? _anomalyTileFooterExtent : 54) *
                math.max(1, scale);
        if (widget.anomalyReview) {
          _gridColumns = count;
          _gridRowStride = extent + gap;
        }
        return SliverGrid(
          gridDelegate: SliverGridDelegateWithFixedCrossAxisCount(
            crossAxisCount: count,
            mainAxisExtent: extent,
            crossAxisSpacing: gap,
            mainAxisSpacing: gap,
          ),
          delegate: SliverChildBuilderDelegate(
            (context, index) {
              final target = targets[index];
              final tile = _buildTargetTile(
                target,
                representative: representativeIds.contains(
                  target.observationId,
                ),
              );
              if (!_canLinkTrack(target)) return tile;
              return guideAction(
                widget.practiceCameraLink ? _guideStep : null,
                'practice-tree-menu',
                GestureDetector(
                  onLongPressStart: (details) => unawaited(
                    _showCameraLinkMenu(target, details.globalPosition),
                  ),
                  child: tile,
                ),
                radius: 18,
              );
            },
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
    final track = _trackView ? _trackByBox[id] : null;
    final available = _tileIds(
      id,
    ).where((id) => !_excluded.contains(id)).toList();
    final selectedCount = available.where(_selected.contains).length;
    final selected = selectedCount > 0;
    final partial = selected && selectedCount < available.length;
    final active = _activeId == id;
    final protected = target.isProtected;
    final excluded = !protected && available.isEmpty;
    final manualReview = widget.manualReview;
    final decodeWidth = math.max(
      64,
      (_thumbnailSize * MediaQuery.devicePixelRatioOf(context)).round(),
    );
    final status = protected
        ? target.protectionReason ?? '受保护'
        : excluded
        ? manualReview
              ? '已筛除轨迹'
              : '已筛除异类'
        : partial
        ? '已选 $selectedCount / ${available.length} 框'
        : _trackView && target.trackId.isEmpty
        ? '单框'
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
      onTap: () {
        if (widget.anomalyReview &&
            HardwareKeyboard.instance.isControlPressed) {
          unawaited(_openExpandedPreview(target, id));
        } else {
          _activate(id);
        }
      },
      onSecondaryTapUp: _cameraLinkHandler(target),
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
                            guideAction(
                              guide,
                              'cr-checkbox-$id',
                              Checkbox(
                                key: ValueKey('cr-checkbox-$id'),
                                value: partial ? null : selected,
                                tristate: partial,
                                semanticLabel: '选择 ${target.displayFilename}',
                                shape: const CircleBorder(),
                                onChanged: excluded
                                    ? null
                                    : (value) => _toggleSelected(
                                        id,
                                        partial ? true : value,
                                      ),
                                visualDensity: VisualDensity.standard,
                                materialTapTargetSize:
                                    MaterialTapTargetSize.padded,
                              ),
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
                if (representative && !excluded && !widget.anomalyReview)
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
              child: widget.anomalyReview
                  ? _buildAnomalyTileDetails(
                      context,
                      target,
                      active: active,
                      excluded: excluded,
                    )
                  : Column(
                      mainAxisAlignment: MainAxisAlignment.center,
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        // Scrolling to a guide target can leave the stationary
                        // mouse over a neighbouring label. Don't cover the
                        // action with it.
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
                          manualReview
                              ? _linkedAssociationLabel(id)
                              : track != null
                              ? '关联 ${track.targets.length} 框 · 可标 ${available.length} 框'
                              : target.similarityText,
                          key: manualReview || _trackView
                              ? ValueKey('cr-linked-$id')
                              : null,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: theme.textTheme.labelSmall?.copyWith(
                            color: active
                                ? scheme.primary
                                : scheme.onSurfaceVariant,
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

  Widget _buildPreviewPane(BuildContext context, ClusterReviewTarget? target) {
    if (target == null) {
      return const Center(child: Text('选择目标查看原图上下文。'));
    }
    final id = target.observationId;
    final members = widget.manualReview
        ? _linkedTargetsForId(id)
        : _trackView
        ? _trackByBox[id]!.targets
        : const <ClusterReviewTarget>[];
    return TrackPhotoPager<ClusterReviewTarget>(
      key: ValueKey((_viewMode, id)),
      members: members,
      representative: target,
      id: (member) => member.observationId,
      builder: (view, controls) =>
          _trackPreview(context, target, view, controls),
    );
  }

  Widget _trackPreview(
    BuildContext context,
    ClusterReviewTarget representative,
    ClusterReviewTarget target,
    Widget? controls,
  ) {
    final id = target.observationId;
    final repId = representative.observationId;
    final anomaly = widget.anomalyReview;
    final manual = widget.manualReview;
    final linked = manual
        ? _linkedAssociationLabel(repId)
        : _trackView
        ? _associationLabel(_trackByBox[id]!.targets)
        : target.similarityText;
    final status = [
      if (anomaly) '原物种：${_anomalyOriginalSpecies(target)}' else linked,
      if (_excluded.contains(manual ? repId : id))
        '已筛除'
      else if (target.isProtected)
        '已保护'
      else if (anomaly && target.box.accepted == true)
        '已接纳'
      else if (!manual && target.representativeRank > 0)
        '代表图',
      if (anomaly) ..._orderedAnomalyIssues(representative),
      if (_emptyPriority[repId] case final reason?) '疑似空片 · $reason',
      if (anomaly && representative.clusterNumber > 0)
        '簇${representative.clusterNumber}',
    ].join(' · ');
    final location = target.locationLabel;
    final boxLabel = target.box.photoBoxNumber == null
        ? null
        : '框 #${target.box.photoBoxNumber}';
    final metadata = [
      if (boxLabel != null) boxLabel,
      if (target.trajectoryId.isNotEmpty) target.trajectoryLabel,
      if (target.protectionReason?.isNotEmpty == true) target.protectionReason!,
    ];
    void expand() => unawaited(_openExpandedPreview(target, repId));
    return ReviewPreviewPane(
      key: const ValueKey('cr-preview-pane'),
      trackControls: controls,
      filename: target.displayFilename,
      subtitle: status,
      fileDetails: [
        if (location.isNotEmpty) location,
        [linked, ...metadata].join(' · '),
        target.item.path,
      ].join('\n\n'),
      isVideo: _isFrameTarget(target),
      infoKey: ValueKey(anomaly ? 'anomaly-file-info' : 'cr-file-info'),
      expandKey: const ValueKey('cr-expand-preview'),
      onExpand: expand,
      photo: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTap: anomaly
            ? () {
                if (HardwareKeyboard.instance.isControlPressed) expand();
              }
            : null,
        onSecondaryTapUp: _cameraLinkHandler(representative),
        child: _ReviewImage(
          key: ValueKey('cr-context-$id'),
          future: _contextFor(id),
          decodeWidth:
              (MediaQuery.sizeOf(context).width *
                      MediaQuery.devicePixelRatioOf(context) *
                      .5)
                  .round()
                  .clamp(320, 1400),
          fit: BoxFit.contain,
          onRetry: () => _retryContext(id),
          retryKey: ValueKey('cr-context-retry-$id'),
        ),
      ),
      legendNote: anomaly
          ? linked
          : manual
          ? target.trajectoryLabel
          : '簇${target.clusterNumber}',
      detailsBuilder: (context, width, height, scale) {
        if (anomaly) {
          return _anomalyDetails(context, representative, width, height, scale);
        }
        return ReviewPreviewDetail(
          width: width,
          height: height,
          scale: scale,
          onExpand: expand,
          thumbnail: _ReviewImage(
            key: ValueKey('cr-crop-$id'),
            future: _thumbnailFor(id),
            decodeWidth: 320,
            fit: BoxFit.contain,
            onRetry: () => _retryThumbnail(id),
            retryKey: const ValueKey('cr-preview-thumb-retry'),
          ),
          title: location.isEmpty ? '当前目标' : location,
          description: metadata.join(' · '),
        );
      },
    );
  }

  Widget _buildFooter(
    BuildContext context,
    ThemeData theme,
    ReviewGuideStep? guide,
  ) {
    final manualReview = widget.manualReview;
    final count = manualReview ? _selectedBoxCount : _selectedCount;
    final selectedTrackCount = _trackView
        ? _selectedTrackCount
        : _selectedCount;
    final species = _speciesController.text.trim();
    final resolved = _speciesSearch.resolve(species);
    final assignable = resolved != null && _isAssignableSpecies(resolved);
    // A fuzzy or phonetic match alone must never mark a track empty.
    final markEmpty = _allowDirectEmpty && species == '空';
    final colors = theme.colorScheme;
    final search = guideAction(
      guide,
      'cr-species-input',
      SpeciesAutocomplete(
        fieldKey: const ValueKey('cr-species-input'),
        emptyQueryOptions: _allowDirectEmpty ? const ['空'] : const [],
        index: _speciesSearch,
        controller: _speciesController,
        focusNode: _speciesFocusNode,
        direction: OptionsViewOpenDirection.up,
        decoration: InputDecoration(
          isDense: true,
          filled: true,
          fillColor: colors.surfaceContainer,
          prefixIcon: const Icon(Icons.search_rounded),
          hintText: _allowDirectEmpty ? '输入物种名或「空」' : '搜索或输入物种名',
          helperText: markEmpty || (_allowDirectEmpty && species.isEmpty)
              ? null
              : species.isEmpty
              ? '支持拼音、首字母或自定义物种'
              : resolved == null
              ? '请选择候选物种，或继续输入名称。'
              : widget.anomalyReview && assignable && species == resolved
              ? null
              : assignable
              ? '将批量赋标为“$resolved”'
              : widget.anomalyReview
              ? _allowDirectEmpty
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
                ? manualReview || _trackView
                      ? '尚未选择轨迹'
                      : '尚未选择目标'
                : manualReview || _trackView
                ? '已选 $selectedTrackCount 条轨迹 · $count 框 · $_selectedFileCount 文件'
                : '已选 $count 框 · $_selectedFileCount 文件 · 可整批撤销',
            key: const ValueKey('cr-selected-summary'),
            maxLines: widget.anomalyReview ? null : 2,
            overflow: widget.anomalyReview
                ? TextOverflow.clip
                : TextOverflow.ellipsis,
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
        foregroundColor: markEmpty ? colors.onError : colors.onErrorContainer,
        backgroundColor: markEmpty ? colors.error : colors.errorContainer,
        minimumSize: const Size(48, 48),
        padding: EdgeInsets.symmetric(
          horizontal: widget.anomalyReview ? 12 : 16,
        ),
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
            : () => unawaited(_confirmSubmit()),
        style: FilledButton.styleFrom(
          minimumSize: const Size(48, 48),
          padding: EdgeInsets.symmetric(
            horizontal: widget.anomalyReview ? 12 : 18,
          ),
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
            final scale = MediaQuery.textScalerOf(context).scale(14) / 14;
            final width = bounds.maxWidth / scale;
            if (width >= (widget.anomalyReview ? 900 : 914)) {
              return Row(
                children: [
                  Expanded(flex: widget.anomalyReview ? 5 : 7, child: search),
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
