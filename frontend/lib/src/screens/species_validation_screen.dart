import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart' show listEquals;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../api_client.dart';
import '../models/export_result.dart';
import '../models/false_positive.dart';
import '../widgets/false_positive_dialogs.dart';
import '../models/job.dart';
import '../models/rejection_cluster.dart';
import '../models/video_processing_mode.dart';
import '../utils/detection_species.dart';
import '../utils/species_search.dart';
import '../utils/validation_status.dart';
import '../widgets/species_autocomplete.dart';
import '../utils/dino_rejection.dart';
import '../utils/quick_mark_sort.dart';
import '../utils/media_display_order.dart';
import '../utils/preview_change_refresh.dart';
import '../utils/validation_cache_delta.dart';
import '../utils/startup_timing.dart';
import '../utils/validation_selection_modifiers.dart';
import '../widgets/cluster_batch_review_dialog.dart';
import '../widgets/partzoom_review_dialog.dart';
import '../widgets/annotation_review.dart';
import '../widgets/detection_box_menu.dart';
import '../widgets/detection_media_viewer.dart';
import '../widgets/dino_feature_scatter.dart';
import '../widgets/expressive_dialog.dart';
import '../widgets/quick_mark_panel.dart';
import '../widgets/rounded_scroll_viewport.dart';
import '../widgets/selectable_list_card.dart';
import '../widgets/validation_group_menu.dart';
import '../widgets/workspace_panels.dart';
import '../widgets/workspace_split_metrics.dart';

import 'package:lpinyin/lpinyin.dart';

typedef MarkValidationItem =
    Future<DetectionItem> Function(
      DetectionItem item,
      String action, {
      String? speciesName,
      String? speciesCount,
      String? speciesType,
      String? remark,
    });

typedef MarkValidationItems =
    Future<List<DetectionItem>> Function(
      List<DetectionItem> items,
      String action, {
      String? speciesName,
      String? speciesCount,
      String? speciesType,
      String? remark,
    });

typedef MarkValidationItemWithFeedback =
    Future<DetectionItem> Function(
      DetectionItem item,
      String action, {
      String? speciesName,
      String? speciesCount,
      String? speciesType,
      String? remark,
      String? feedbackOperationId,
    });

typedef MarkValidationItemsWithFeedback =
    Future<List<DetectionItem>> Function(
      List<DetectionItem> items,
      String action, {
      String? speciesName,
      String? speciesCount,
      String? speciesType,
      String? remark,
      String? feedbackOperationId,
    });

typedef RedetectValidationItems =
    Future<void> Function(
      List<DetectionItem> items, {
      required double confidence,
    });

typedef MarkValidationItemWithFilters =
    Future<DetectionItem> Function(
      DetectionItem item,
      String action, {
      String? speciesName,
      String? speciesCount,
      String? speciesType,
      String? remark,
      String? feedbackOperationId,
      Map<String, double>? confidenceSettings,
      double? minFrameRatio,
    });

typedef MarkValidationItemsWithFilters =
    Future<List<DetectionItem>> Function(
      List<DetectionItem> items,
      String action, {
      String? speciesName,
      String? speciesCount,
      String? speciesType,
      String? remark,
      String? feedbackOperationId,
      Map<String, double>? confidenceSettings,
      double? minFrameRatio,
    });

typedef RefreshValidationChangedPaths =
    Future<void> Function(Iterable<String> paths);

const favoritePhotoExportAsk = 'ask';
const favoritePhotoExportAlways = 'export';
const favoritePhotoExportNever = 'skip';
const emptyPhotoDeleteAsk = 'ask';
const emptyPhotoDeleteAlways = 'delete';
const emptyPhotoDeleteNever = 'keep';

const validationExportColumns = <String>[
  '文件名',
  '相对路径',
  '格式',
  '检测状态',
  '拍摄日期',
  '拍摄时间',
  '工作天数',
  '物种名称',
  '学名',
  '目名',
  '目拉丁名',
  '科名',
  '科拉丁名',
  '属名',
  '属拉丁名',
  '物种类型',
  '物种数量',
  '最低置信度',
  '独立探测首只',
  '备注',
];

const validationQuantityButtons = <String>[
  '1',
  '2',
  '3',
  '4',
  '5',
  '6',
  '7',
  '8',
  '9',
  '10',
  '25',
  '50',
];

List<DetectionItem> dinoValidationEffectiveItems(
  Iterable<DetectionItem> items,
  Map<String, DetectionItem> authoritativeByPath,
) {
  return [
    for (final item in items)
      authoritativeByPath[item.path] == null
          ? item
          : item.mergeValidationUpdate(authoritativeByPath[item.path]!),
  ];
}

String dinoValidationLearningFeedbackSummary(
  Iterable<DetectionItem> items, {
  bool learningRequested = true,
}) {
  final targets = items.toList(growable: false);
  if (targets.isEmpty) return '';

  final counts = <String, int>{};
  var totalWithMessage = 0;
  for (final item in targets) {
    final feedback = item.detectionData['learning_feedback'];
    if (feedback is! Map) continue;
    final status = feedback['status']?.toString().trim() ?? '';
    if (!learningRequested && status != 'unverified') continue;
    final message = feedback['message']?.toString().trim() ?? '';
    if (message.isEmpty) continue;
    totalWithMessage += 1;
    counts[message] = (counts[message] ?? 0) + 1;
  }
  if (counts.isEmpty) return '';
  if (targets.length == 1 ||
      (counts.length == 1 && totalWithMessage == targets.length)) {
    return counts.keys.first;
  }
  return [
    for (final entry in counts.entries) '${entry.value} 个文件：${entry.key}',
  ].join('；');
}

String dinoFeedbackPanelTitle(
  DetectionBox box,
  List<DetectionBox> visibleBoxes,
) {
  var numberedBoxes = visibleBoxes;
  if (box.frameIndex != null) {
    final sameFrame = visibleBoxes
        .where((candidate) => candidate.frameIndex == box.frameIndex)
        .toList(growable: false);
    if (sameFrame.isNotEmpty) numberedBoxes = sameFrame;
  } else if (box.timestamp != null) {
    final sameTimestamp = visibleBoxes
        .where(
          (candidate) =>
              candidate.timestamp != null &&
              (candidate.timestamp! - box.timestamp!).abs() < 0.000001,
        )
        .toList(growable: false);
    if (sameTimestamp.isNotEmpty) numberedBoxes = sameTimestamp;
  }

  final observationId = box.observationId?.trim() ?? '';
  final boxIndex = numberedBoxes.indexWhere((candidate) {
    final candidateObservationId = candidate.observationId?.trim() ?? '';
    if (observationId.isNotEmpty && candidateObservationId == observationId) {
      return true;
    }
    return identical(candidate, box);
  });
  final boxNumber = box.photoBoxNumber ?? (boxIndex >= 0 ? boxIndex + 1 : 1);
  final species = _feedbackSpecies(box);
  return '#$boxNumber ${species.isEmpty ? 'Unknown' : species} · 检测框校验';
}

String _feedbackSpecies(DetectionBox box) {
  final current = box.species.trim();
  if (box.hasHumanLabel && current.isNotEmpty) return current;
  final predicted = box.predictedSpecies?.trim() ?? '';
  return predicted.isNotEmpty ? predicted : current;
}

bool _sameDetectionBoxSelection(DetectionBox left, DetectionBox right) {
  final leftObservationId = left.observationId?.trim() ?? '';
  final rightObservationId = right.observationId?.trim() ?? '';
  if (leftObservationId.isNotEmpty || rightObservationId.isNotEmpty) {
    return leftObservationId.isNotEmpty &&
        leftObservationId == rightObservationId;
  }
  if (left.frameIndex != right.frameIndex ||
      (left.trackId?.trim() ?? '') != (right.trackId?.trim() ?? '')) {
    return false;
  }
  final leftTimestamp = left.timestamp;
  final rightTimestamp = right.timestamp;
  if ((leftTimestamp == null) != (rightTimestamp == null)) return false;
  if (leftTimestamp != null &&
      rightTimestamp != null &&
      (leftTimestamp - rightTimestamp).abs() > 0.000001) {
    return false;
  }
  if (left.bbox.length < 4 || right.bbox.length < 4) return false;
  for (var index = 0; index < 4; index++) {
    if ((left.bbox[index] - right.bbox[index]).abs() > 0.000001) {
      return false;
    }
  }
  return true;
}

String synthesizeDinoV3ObservationId(
  String filePath,
  int boxIndex,
  List<double> bbox,
) {
  final payload = jsonEncode({
    'p': filePath,
    'i': boxIndex,
    'b': bbox.take(4).map((v) => double.parse(v.toStringAsFixed(2))).toList(),
  });
  final encoded = base64Url.encode(utf8.encode(payload)).replaceAll('=', '');
  return 'dinov3:$encoded';
}

DetectionBox _withSynthesizedDinoV3ObservationId(
  DetectionItem item,
  DetectionBox box,
  int boxIndex,
) {
  if ((box.observationId?.trim() ?? '').isNotEmpty) return box;
  if (box.candidates.isEmpty) return box;
  final primaryCandidate = box.candidates.first;
  if (!isDinoDecision(box) || box.bbox.length < 4) return box;
  final filePath = item.path.trim();
  if (filePath.isEmpty) return box;
  final predictedSpecies =
      (primaryCandidate['best_known_species'] ??
              primaryCandidate['predicted_species'])
          ?.toString()
          .trim() ??
      '';
  final existingPredictedSpecies = box.predictedSpecies?.trim() ?? '';
  return DetectionBox(
    species: box.species,
    confidence: box.confidence,
    bbox: box.bbox,
    frameIndex: box.frameIndex,
    timestamp: box.timestamp,
    trackId: box.trackId,
    candidates: box.candidates,
    observationId: synthesizeDinoV3ObservationId(filePath, boxIndex, box.bbox),
    registryId: box.registryId,
    predictedSpecies: existingPredictedSpecies.isNotEmpty
        ? box.predictedSpecies
        : predictedSpecies.isEmpty
        ? box.predictedSpecies
        : predictedSpecies,
    feedbackStatus: box.feedbackStatus,
    photoBoxNumber: box.photoBoxNumber,
    falsePositive: box.falsePositive,
    rejectionCluster: box.rejectionCluster,
  );
}

const _validationImageTypes = {
  'png',
  'jpg',
  'jpeg',
  'bmp',
  'gif',
  'tiff',
  'webp',
};

class _FalsePositiveSearchException implements Exception {
  const _FalsePositiveSearchException(this.message);

  final String message;

  @override
  String toString() => message;
}

class SpeciesValidationScreen extends StatefulWidget {
  const SpeciesValidationScreen({
    this.groupView = defaultValidationGroupView,
    this.onTargetsChanged,
    this.onShowAllGroups,
    required this.apiClient,
    required this.inputPath,
    this.classificationModelPath,
    this.detectionConfidence = 0.25,
    this.videoMode = defaultVideoProcessingMode,
    required this.items,
    required this.rootInputPath,
    required this.rootItems,
    required this.exportFormatMode,
    required this.loading,
    this.interactionBlocked = false,
    required this.refreshVersion,
    required this.speciesTypes,
    required this.useCombinedConfidence,
    required this.minFrameRatio,
    required this.autoGroup,
    required this.collapseGroups,
    required this.autoGroupDetectBurst,
    required this.autoGroupBurstSize,
    required this.autoGroupGapSeconds,
    required this.autoSortQuickMarks,
    required this.undoSteps,
    required this.quickMarkSpecies,
    required this.quickMarkRecentHistory,
    required this.quickMarkUsageCounts,
    required this.quantityButtons,
    required this.exportColumns,
    required this.favoritePhotoPaths,
    required this.favoritePhotoExportMode,
    required this.emptyPhotoDeleteMode,
    required this.onRefresh,
    required this.onLoadMetadata,
    required this.onOpenExternal,
    required this.onMarkItem,
    required this.onMarkItems,
    this.onItemUpdated,
    this.onItemsUpdated,
    this.onRefreshChangedPaths,
    required this.onQuickMarkUsed,
    required this.onQuickMarkReverted,
    required this.onRedetectItems,
    required this.onFavoritePhotoPathsChanged,
    required this.onFavoritePhotoExportModeChanged,
    required this.onExportFormatModeChanged,
    required this.onEmptyPhotoDeleteModeChanged,
    required this.onAutoGroupInferredBurstSizeChanged,
    super.key,
  });

  final NeriApiClient apiClient;
  final ValidationGroupView groupView;
  final ValueChanged<ValidationTargets?>? onTargetsChanged;
  final VoidCallback? onShowAllGroups;
  final String inputPath;
  final String? classificationModelPath;
  final double detectionConfidence;
  final String videoMode;
  final List<DetectionItem> items;
  final String rootInputPath;
  final List<DetectionItem> rootItems;
  final String exportFormatMode;
  final bool loading;
  final bool interactionBlocked;
  final int refreshVersion;
  final Map<String, String> speciesTypes;
  final bool useCombinedConfidence;
  final double minFrameRatio;
  final bool autoGroup;
  final bool collapseGroups;
  final bool autoGroupDetectBurst;
  final int autoGroupBurstSize;
  final int autoGroupGapSeconds;
  final bool autoSortQuickMarks;
  final int undoSteps;
  final List<String> quickMarkSpecies;
  final List<String> quickMarkRecentHistory;
  final Map<String, int> quickMarkUsageCounts;
  final List<String> quantityButtons;
  final List<String> exportColumns;
  final List<String> favoritePhotoPaths;
  final String favoritePhotoExportMode;
  final String emptyPhotoDeleteMode;
  final Future<void> Function() onRefresh;
  final Future<void> Function(DetectionItem item) onLoadMetadata;
  final void Function(String path) onOpenExternal;
  final MarkValidationItem onMarkItem;
  final MarkValidationItems onMarkItems;
  final ValueChanged<DetectionItem>? onItemUpdated;
  final ValueChanged<List<DetectionItem>>? onItemsUpdated;
  final RefreshValidationChangedPaths? onRefreshChangedPaths;
  final Future<void> Function(String speciesName) onQuickMarkUsed;
  final Future<void> Function(String speciesName) onQuickMarkReverted;
  final RedetectValidationItems onRedetectItems;
  final Future<void> Function(List<String> paths) onFavoritePhotoPathsChanged;
  final Future<void> Function(String mode) onFavoritePhotoExportModeChanged;
  final Future<void> Function(String mode) onExportFormatModeChanged;
  final Future<void> Function(String mode) onEmptyPhotoDeleteModeChanged;
  final ValueChanged<int?> onAutoGroupInferredBurstSizeChanged;

  @override
  State<SpeciesValidationScreen> createState() =>
      SpeciesValidationScreenState();
}

enum _ValidationListFocus { species, photos }

const _validationMenuDivider = Padding(
  padding: EdgeInsets.symmetric(vertical: 4),
  child: Divider(height: 1, indent: 12, endIndent: 12),
);

class _MarkHistoryEntry {
  _MarkHistoryEntry(
    Iterable<DetectionItem> items, {
    this.feedbackOperationId,
    this.feedbackModel,
    this.clusterFeedback = false,
    this.boxFeedback = false,
    Iterable<String>? quickMarkSpecies,
  }) : items = items.toList(),
       quickMarkSpecies = List<String>.from(
         quickMarkSpecies ?? const <String>[],
       );

  final List<DetectionItem> items;
  final List<String> quickMarkSpecies;
  final String? feedbackOperationId;
  final String? feedbackModel;
  final bool clusterFeedback;
  final bool boxFeedback;
}

class SpeciesValidationScreenState extends State<SpeciesValidationScreen>
    with WidgetsBindingObserver {
  static const _globalSpecies = 'global';
  static const _quickSpecies = <String>[
    '灰雁',
    '大白鹭',
    '绿头鸭',
    '赤嘴潜鸭',
    '赤麻鸭',
    '青头潜鸭',
    '马',
    '黑翅长脚鹬',
    '未知鸟',
  ];
  // 使用静态变量持久化保存跨界面的状态
  static String? _savedInputPath;
  static String? _savedSelectedPath;
  static String? _savedSelectedBucketKey;
  static String _savedSelectedQuantity = '1';
  static String _savedSelectedSpeciesFilter = _globalSpecies;
  static final Map<String, double> _savedConfidenceSettings = <String, double>{
    _globalSpecies: 0.25,
  };
  static bool _savedShowDetections = true;
  static _ValidationListFocus? _savedActiveList;

  String? get _selectedPath => _savedSelectedPath;
  set _selectedPath(String? value) => _savedSelectedPath = value;

  String? get _selectedBucketKey => _savedSelectedBucketKey;
  set _selectedBucketKey(String? value) => _savedSelectedBucketKey = value;

  String get _selectedQuantity => _savedSelectedQuantity;
  set _selectedQuantity(String value) => _savedSelectedQuantity = value;

  String get _selectedSpeciesFilter => _savedSelectedSpeciesFilter;
  set _selectedSpeciesFilter(String value) =>
      _savedSelectedSpeciesFilter = value;

  double _confidenceFor(String species) {
    return _savedConfidenceSettings[species] ??
        _savedConfidenceSettings[_globalSpecies] ??
        0.25;
  }

  double get _confidence => _confidenceFor(_selectedSpeciesFilter);

  String get _confidenceSettingsSignature {
    final entries = _savedConfidenceSettings.entries.toList()
      ..sort((left, right) => left.key.compareTo(right.key));
    return entries
        .map((entry) => '${entry.key}:${entry.value.toStringAsFixed(6)}')
        .join('|');
  }

  bool get _showDetections => _savedShowDetections;
  set _showDetections(bool value) => _savedShowDetections = value;

  _ValidationListFocus? get _activeList => _savedActiveList;
  set _activeList(_ValidationListFocus? value) => _savedActiveList = value;

  // 临时状态（标记中、导出中不需要跨界面保存）
  bool _marking = false;
  bool _pauseVideoForDialog = false;
  bool _boxRefreshRunning = false;
  bool _boxRefreshPending = false;
  final Set<String> _pendingBoxRefreshPaths = <String>{};
  String? _reviewProgress;
  bool _reviewSearchActive = false;
  FalsePositiveSearchJob? _reviewSearchJob;
  NeriApiClient? _reviewSearchClient;
  bool _reviewSearchPhotosRequested = false;
  int _reviewSearchGeneration = 0;
  int? _reviewSearchPollGeneration;
  Timer? _reviewSearchTimer;
  Completer<FalsePositiveSearchJob?>? _reviewSearchCompleter;
  Map<String, String> get _availableSpeciesTypes => widget.speciesTypes;
  Timer? _snackBarCloseTimer;
  ScaffoldFeatureController<SnackBar, SnackBarClosedReason>?
  _snackBarController;
  bool _exporting = false;
  String? _selectedObservationId;
  DetectionBoxFocus? _scoreFocus;
  // Selection, score focus and the display switch affect only the viewer
  // and score strip. Do not rebuild the directory and menus on each click.
  final _boxViewRevision = ValueNotifier<int>(0);
  int _feedbackOperationSequence = 0;
  final List<_MarkHistoryEntry> _markHistory = <_MarkHistoryEntry>[];
  final List<String> _pendingSpeciesNames = <String>[];
  final List<String> _pendingQuantities = <String>[];
  String? _pendingItemPath;
  final List<String> _sessionQuickMarkHistory = <String>[];
  final Set<String> _selectedPaths = <String>{};
  final ValidationSelectionModifiers _selectionModifiers =
      ValidationSelectionModifiers();
  String? _selectionAnchorPath;
  String? _selectedGroupSignature;
  List<Set<String>> _preservedExpandedGroupPaths = const <Set<String>>[];
  Set<String>? _preservedSelectedGroupPaths;
  String? _previousBucketKeyContext;
  String? _previousBucketSpeciesContext;
  bool? _previousBucketValidatedContext;
  int? _previousBucketIndexContext;
  int? _previousBucketClusterNumberContext;
  bool? _bucketCacheAutoGroup;
  String? _bucketCacheVideoMode;
  bool? _bucketCacheAutoGroupDetectBurst;
  int? _bucketCacheBurstSize;
  int? _bucketCacheGapSeconds;
  String? _bucketCacheConfidenceSignature;
  double? _bucketCacheMinFrameRatio;
  String? _bucketCachePathSignature;
  String? _bucketCacheGroupingSignature;
  int? _bucketCacheRefreshVersion;
  List<DetectionItem>? _bucketCacheItemsIdentity;
  Map<String, int> _bucketCacheItemIndexByPath = const <String, int>{};
  final Set<String> _pendingValidationEchoPaths = <String>{};
  List<_SpeciesBucket> _bucketCache = const <_SpeciesBucket>[];
  List<_SpeciesBucket>? _reportedBuckets;
  bool _reportedLoading = false;
  List<_SpeciesBucket>? _viewSource;
  ValidationGroupView? _cachedView;
  List<_SpeciesBucket> _viewBuckets = const [];
  final Map<String, RejectionCluster?> _rejectionClusters = {};
  String? _clusterModelPath;
  int? _clusterRefreshVersion;
  bool _clusterLookupFailed = false;
  Map<String, DetectionItem> _bucketCacheItemByPath =
      const <String, DetectionItem>{};
  Map<String, _ValidationGroupIndexEntry> _bucketCacheGroupByPath =
      const <String, _ValidationGroupIndexEntry>{};
  Map<String, _ValidationMediaGroup> _bucketCacheGroupBySignature =
      const <String, _ValidationMediaGroup>{};
  Map<String, int> _bucketCacheGroupIndexBySignature = const <String, int>{};
  int _bucketCacheGroupCount = 0;
  List<_ValidationMediaGroup> _bucketCacheOrderedGroups = const [];
  final Map<String, _MediaTimestampCacheEntry> _mediaTimestampCache =
      <String, _MediaTimestampCacheEntry>{};
  final Map<String, String> _groupSpeciesLabelCache = <String, String>{};
  // Remember the original species across successive edits to the same burst.
  final Map<String, Set<String>> _deferredGroupSpecies = {};
  final Set<String> _expandedGroupSignatures = <String>{};
  int? _lastReportedAutoGroupInferredBurstSize;

  int _preparationGeneration = 0;
  bool _preparing = false;
  Object? _preparationError;
  Future<void>? _preparationFuture;
  Widget? _lastReadyContent;
  bool _hasReadyMedia = false;
  List<DetectionItem>? _lastReadyItems;
  bool get _interactionBlocked => _preparing || widget.interactionBlocked;
  bool get acceptsMemoryUpdates =>
      !_interactionBlocked &&
      !_marking &&
      !_reviewSearchActive &&
      !_exporting &&
      _pendingItemPath == null;

  /// Directory switching keeps its Snackbar alive until the latest snapshot
  /// is ready; metadata arriving in the meantime can replace that snapshot.
  Future<void> waitUntilReady() async {
    while (_preparing && mounted) {
      await _preparationFuture;
    }
    if (_preparationError != null) {
      throw StateError('Validation preparation failed');
    }
  }

  void _startPreparation([String reason = 'retry']) {
    final generation = ++_preparationGeneration;
    _preparing = true;
    _preparationError = null;
    _preparationFuture = _prepareBuckets(generation, reason);
  }

  bool get _requiresPreparation {
    if (widget.items.length >= 512) return true;
    final model = widget.classificationModelPath?.trim() ?? '';
    if (model.isEmpty) return false;
    final changed =
        _clusterModelPath != model ||
        _clusterRefreshVersion != widget.refreshVersion;
    return widget.items.any(
      (item) => item.detectionBoxes.any(
        (box) =>
            _isRejectedSpeciesName(box.species) &&
            box.observationId != null &&
            !box.observationId!.startsWith('dinov3:') &&
            !box.observationId!.startsWith('box:') &&
            (changed || !_rejectionClusters.containsKey(box.observationId)),
      ),
    );
  }

  Future<void> _loadRejectionClusters(
    List<DetectionItem> items,
    int generation,
    _ValidationWorkBudget budget,
  ) async {
    final model = widget.classificationModelPath?.trim() ?? '';
    if (_clusterModelPath != model ||
        _clusterRefreshVersion != widget.refreshVersion) {
      _rejectionClusters.clear();
      _clusterModelPath = model;
      _clusterRefreshVersion = widget.refreshVersion;
      _clusterLookupFailed = false;
    }
    if (model.isEmpty) return;
    final pendingIds = <String>{};
    for (var index = 0; index < items.length; index++) {
      for (final box in items[index].detectionBoxes) {
        if (_isRejectedSpeciesName(box.species) &&
            box.observationId != null &&
            !box.observationId!.startsWith('dinov3:') &&
            !box.observationId!.startsWith('box:') &&
            !_rejectionClusters.containsKey(box.observationId)) {
          pendingIds.add(box.observationId!);
        }
      }
      if (index % 128 == 0) await budget.checkpoint();
    }
    final ids = pendingIds.toList();
    try {
      for (var offset = 0; offset < ids.length; offset += 10000) {
        final batch = ids.sublist(
          offset,
          (offset + 10000).clamp(0, ids.length),
        );
        final resolved = await widget.apiClient.fetchDinoRejectionClusters(
          model,
          batch,
        );
        if (!mounted || generation != _preparationGeneration) return;
        for (final id in batch) {
          _rejectionClusters[id] = resolved[id];
        }
      }
      _clusterLookupFailed = false;
    } catch (error) {
      if (!mounted || generation != _preparationGeneration) return;
      _clusterLookupFailed = true;
      debugPrint('Unable to load rejection clusters: $error');
    }
  }

  Future<void> _prepareBuckets(int generation, String reason) async {
    final items = widget.items;
    final timing = StartupTiming(logFileName: 'validation_timing.log');
    timing.mark('prepare_start items=${items.length} reason=$reason');
    final budget = _ValidationWorkBudget(
      () => !mounted || generation != _preparationGeneration,
    );
    try {
      // Yield before any large traversal so the loading frame reaches paint.
      await Future<void>.delayed(Duration.zero);
      await budget.checkpoint(force: true);
      await _loadRejectionClusters(items, generation, budget);
      timing.mark('prepare_clusters_ready');
      await budget.checkpoint(force: true);
      final indices = await mediaDisplayIndicesAsync(
        items,
        byDirectory: widget.autoGroup,
      );
      await budget.checkpoint(force: true);
      final ordered = <DetectionItem>[];
      for (final index in indices) {
        ordered.add(items[index]);
        if (ordered.length % 128 == 0) await budget.checkpoint();
      }
      final groups = <_ValidationMediaGroup>[];
      int? inferred;
      if (widget.autoGroup) {
        final gapThreshold = Duration(
          seconds: widget.autoGroupGapSeconds.clamp(1, 3600),
        );
        final counts = <int, int>{};
        var runLength = 0;
        DetectionItem? previous;
        void finishRun() {
          if (runLength == 0) return;
          final size = runLength.clamp(1, 20);
          counts[size] = (counts[size] ?? 0) + 1;
          runLength = 0;
        }

        for (var i = 0; i < ordered.length; i++) {
          final item = ordered[i];
          if (previous != null &&
              (File(previous.path).parent.path != File(item.path).parent.path ||
                  (_mediaGap(previous, item) ?? Duration.zero) >=
                      gapThreshold)) {
            finishRun();
          }
          if (_isImage(item)) runLength++;
          previous = item;
          if (i % 128 == 0) await budget.checkpoint();
        }
        finishRun();
        final entries = counts.entries.toList()
          ..sort((a, b) {
            final comparison = b.value.compareTo(a.value);
            return comparison != 0 ? comparison : b.key.compareTo(a.key);
          });
        inferred = entries.isEmpty
            ? widget.autoGroupBurstSize.clamp(1, 20)
            : entries.first.key;
        final burst = widget.autoGroupDetectBurst
            ? inferred
            : widget.autoGroupBurstSize.clamp(1, 20);
        var current = <DetectionItem>[];
        var currentPhotoCount = 0;
        for (var i = 0; i < ordered.length; i++) {
          final item = ordered[i];
          if (_shouldStartNewAutoGroup(
            current,
            item,
            burstSize: burst,
            currentPhotoCount: currentPhotoCount,
            gapThreshold: gapThreshold,
          )) {
            groups.add(_ValidationMediaGroup(current));
            current = <DetectionItem>[];
            currentPhotoCount = 0;
          }
          current.add(item);
          if (_isImage(item)) currentPhotoCount++;
          if (i % 128 == 0) await budget.checkpoint();
        }
        if (current.isNotEmpty) groups.add(_ValidationMediaGroup(current));
      } else {
        for (var i = 0; i < ordered.length; i++) {
          groups.add(_ValidationMediaGroup([ordered[i]]));
          if (i % 128 == 0) await budget.checkpoint();
        }
      }
      final bucketMap = <String, _SpeciesBucket>{};
      final labels = <String, String>{};
      final groupIndices = <String, int>{};
      for (var i = 0; i < groups.length; i++) {
        final group = groups[i];
        final species = widget.autoGroup
            ? _primarySpeciesForGroup(group)
            : _bucketSpeciesForItem(group.items.first);
        final groupLabels = _clusterBucketLabels(group, species);
        labels[group.signature] =
            widget.autoGroup && _usesDinoClusterGrouping(group)
            ? groupLabels.map((e) => e.title).join('、')
            : species;
        groupIndices[group.signature] = i;
        for (final label in _withReviewLabels(group, groupLabels)) {
          final validated = _groupCompleteForBucket(group, label);
          final key = '${validated ? 1 : 0}::${label.key}';
          final bucket = bucketMap.putIfAbsent(
            key,
            () => _SpeciesBucket(
              key: key,
              isValidated: validated,
              species: label.title,
              targets: label.targets,
              items: [],
              groups: [],
            ),
          );
          bucket.items.addAll(group.items);
          bucket.groups.add(group);
        }
        if (i % 128 == 0) await budget.checkpoint();
      }
      final buckets = bucketMap.values.toList()..sort(_SpeciesBucket.compare);
      final itemByPath = <String, DetectionItem>{};
      final itemIndices = <String, int>{};
      final paths = <String>[];
      final signatures = <String>[];
      for (var i = 0; i < items.length; i++) {
        final item = items[i];
        paths.add(item.path);
        signatures.add(
          [
            item.path,
            item.groupingTime.dateTaken ?? '',
            item.groupingTime.timeTaken ?? '',
            item.groupingTime.modifiedAt ?? '',
            item.fileType,
            _primarySpeciesAfterConfidenceFilter(item),
            item.effectiveReview,
            item.sampledWithoutTarget,
            _rejectionGroupingSignature(item),
            annotationReviewFor(item)?.kindValue ?? '',
            item.error ?? '',
          ].join('\u001d'),
        );
        itemByPath[item.path] = item;
        itemIndices[item.path] = i;
        if (i % 128 == 0) await budget.checkpoint();
      }
      final groupByPath = <String, _ValidationGroupIndexEntry>{};
      final groupBySignature = <String, _ValidationMediaGroup>{};
      var traversed = 0;
      for (final bucket in buckets) {
        for (final group in bucket.groups) {
          groupBySignature[group.signature] = group;
          final entry = _ValidationGroupIndexEntry(
            index: groupIndices[group.signature]!,
            group: group,
            signature: group.signature,
          );
          for (final item in group.items) {
            groupByPath[item.path] = entry;
            if (++traversed % 128 == 0) await budget.checkpoint();
          }
        }
      }
      var pruned = 0;
      for (final path in _mediaTimestampCache.keys.toList()) {
        if (!itemByPath.containsKey(path)) _mediaTimestampCache.remove(path);
        if (++pruned % 128 == 0) await budget.checkpoint();
      }
      final pathSignature = paths.join('\u001f');
      final groupingSignature = signatures.join('\u001f');
      await budget.checkpoint(force: true);
      // Everything above is private working data. Publish one complete cache
      // only after confirming that its source/configuration is still current.
      _captureSelectionContextSnapshot();
      final expanded = _snapshotExpandedGroupPaths();
      final selectedPaths = _snapshotSelectedGroupPaths();
      final previousSelectedPath = _selectedPath;
      _bucketCacheAutoGroup = widget.autoGroup;
      _bucketCacheVideoMode = normalizeVideoProcessingMode(widget.videoMode);
      _bucketCacheAutoGroupDetectBurst = widget.autoGroupDetectBurst;
      _bucketCacheBurstSize = widget.autoGroupBurstSize;
      _bucketCacheGapSeconds = widget.autoGroupGapSeconds;
      _bucketCacheConfidenceSignature = _confidenceSettingsSignature;
      _bucketCacheMinFrameRatio = _minFrameRatio;
      _bucketCacheRefreshVersion = widget.refreshVersion;
      _bucketCacheItemsIdentity = items;
      _bucketCachePathSignature = pathSignature;
      _bucketCacheGroupingSignature = groupingSignature;
      _bucketCache = buckets;
      _bucketCacheGroupCount = groups.length;
      _bucketCacheOrderedGroups = groups;
      _bucketCacheGroupIndexBySignature = groupIndices;
      _bucketCacheItemByPath = itemByPath;
      _bucketCacheItemIndexByPath = itemIndices;
      _bucketCacheGroupByPath = groupByPath;
      _bucketCacheGroupBySignature = groupBySignature;
      // Only detail-only changes can arrive without superseding this generation.
      if (!identical(items, widget.items)) {
        _publishPreviewDetails({
          for (var i = 0; i < items.length; i++)
            if (!identical(items[i], widget.items[i]))
              items[i].path: widget.items[i],
        });
      }
      _groupSpeciesLabelCache
        ..clear()
        ..addAll(labels);
      _pendingValidationEchoPaths.clear();
      _deferredGroupSpecies.clear();
      _restoreGroupUiStateAfterRegroup(
        expandedGroupPaths: expanded,
        selectedGroupPaths: selectedPaths,
      );
      if (_selectedPath != null && _selectedPath != previousSelectedPath) {
        final nextSelected = itemByPath[_selectedPath!];
        if (nextSelected != null) {
          unawaited(widget.onLoadMetadata(nextSelected));
        }
      }
      _discardMarkHistoryForPaths(
        _markHistory
            .expand((entry) => entry.items)
            .map((item) => item.path)
            .where((path) => !itemByPath.containsKey(path))
            .toSet(),
      );
      _notifyAutoGroupInferredBurstSize(inferred);
      setState(() => _preparing = false);
      timing.mark('prepare_ready groups=${groups.length}');
    } on _ValidationPreparationCancelled {
      timing.mark('prepare_cancelled');
      // A newer directory, metadata snapshot or disposal owns the UI now.
    } catch (error) {
      if (mounted && generation == _preparationGeneration) {
        setState(() {
          _preparing = false;
          _preparationError = error;
        });
      }
    }
  }

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    final normalizedInput = widget.inputPath.trim();
    if (normalizedInput.isNotEmpty && _savedInputPath != widget.inputPath) {
      _savedInputPath = widget.inputPath;
      _savedSelectedPath = null;
      _savedSelectedBucketKey = null;
    }
    if (_requiresPreparation) _startPreparation('initial');
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (!TickerMode.valuesOf(context).enabled && _reviewSearchActive) {
      _abortReviewSearch(updateUi: false);
    }
  }

  @override
  void dispose() {
    _boxViewRevision.dispose();
    _snackBarCloseTimer?.cancel();
    _preparationGeneration++;
    _abortReviewSearch(updateUi: false);
    WidgetsBinding.instance.removeObserver(this);
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state != AppLifecycleState.resumed) {
      _selectionModifiers.clear();
    }
  }

  bool get _useCollapsedGroups => widget.autoGroup && widget.collapseGroups;
  int get _undoHistoryLimit => widget.undoSteps.clamp(10, 200).toInt();
  List<String> get _quantityOptions {
    final source = widget.quantityButtons.isEmpty
        ? validationQuantityButtons
        : widget.quantityButtons;
    final seen = <String>{};
    final result = <String>[];
    for (final value in source) {
      final parsed = int.tryParse(value.trim());
      if (parsed == null || parsed <= 0) continue;
      final label = parsed.toString();
      if (seen.add(label)) result.add(label);
    }
    return result.isEmpty ? validationQuantityButtons : result;
  }

  String get _favoritePhotoExportMode {
    return switch (widget.favoritePhotoExportMode) {
      favoritePhotoExportAlways => favoritePhotoExportAlways,
      favoritePhotoExportNever => favoritePhotoExportNever,
      _ => favoritePhotoExportAsk,
    };
  }

  String get _emptyPhotoDeleteMode {
    return switch (widget.emptyPhotoDeleteMode) {
      emptyPhotoDeleteAlways => emptyPhotoDeleteAlways,
      emptyPhotoDeleteNever => emptyPhotoDeleteNever,
      _ => emptyPhotoDeleteAsk,
    };
  }

  String get _undoTooltip => '撤回上一步校验';

  @override
  void didUpdateWidget(covariant SpeciesValidationScreen oldWidget) {
    super.didUpdateWidget(oldWidget);
    if ((oldWidget.inputPath != widget.inputPath ||
            oldWidget.rootInputPath != widget.rootInputPath ||
            (!oldWidget.interactionBlocked && widget.interactionBlocked)) &&
        _reviewSearchActive) {
      _abortReviewSearch(updateUi: false);
    }
    final groupingSettingsChanged =
        oldWidget.inputPath != widget.inputPath ||
        oldWidget.classificationModelPath != widget.classificationModelPath ||
        oldWidget.videoMode != widget.videoMode ||
        oldWidget.refreshVersion != widget.refreshVersion ||
        oldWidget.autoGroup != widget.autoGroup ||
        oldWidget.autoGroupDetectBurst != widget.autoGroupDetectBurst ||
        oldWidget.autoGroupBurstSize != widget.autoGroupBurstSize ||
        oldWidget.autoGroupGapSeconds != widget.autoGroupGapSeconds ||
        oldWidget.minFrameRatio != widget.minFrameRatio;
    final preparationChanged =
        groupingSettingsChanged || !identical(oldWidget.items, widget.items);
    if (preparationChanged &&
        !groupingSettingsChanged &&
        _preparationError == null &&
        oldWidget.collapseGroups == widget.collapseGroups &&
        (_preparing ||
            (identical(oldWidget.items, _bucketCacheItemsIdentity) &&
                _bucketCacheConfidenceSignature ==
                    _confidenceSettingsSignature)) &&
        _tryAdoptPreviewDetails(oldWidget.items)) {
      return;
    }
    // Recognition and validation deltas may change membership, but rarely
    // change burst boundaries. Try those before rebuilding a large list.
    final adoptedItemUpdates =
        preparationChanged &&
        !groupingSettingsChanged &&
        !_preparing &&
        _bucketCacheConfidenceSignature == _confidenceSettingsSignature &&
        _tryAdoptValidationEchoWithoutGlobalSignatures(
          includeMetadataUpdates: true,
        );
    if (preparationChanged) _preparationError = null;
    if (preparationChanged &&
        !adoptedItemUpdates &&
        _requiresPreparation &&
        (_preparing || _pendingValidationEchoPaths.isEmpty)) {
      _startPreparation(
        oldWidget.inputPath != widget.inputPath
            ? 'directory'
            : oldWidget.refreshVersion != widget.refreshVersion
            ? 'refresh'
            : groupingSettingsChanged
            ? 'settings'
            : _preparing
            ? 'snapshot_during_preparation'
            : 'snapshot_changed',
      );
    } else if (preparationChanged && _preparing) {
      _preparationGeneration++;
      _preparing = false;
      _preparationError = null;
    }
    if (oldWidget.inputPath != widget.inputPath) {
      _savedInputPath = widget.inputPath;
      _selectionModifiers.clear();
      _selectedPaths.clear();
      _selectedPath = null;
      _selectedBucketKey = null;
      _selectedObservationId = null;
      _selectionAnchorPath = null;
      _selectedGroupSignature = null;
      _expandedGroupSignatures.clear();
      _markHistory.clear();
      _pendingValidationEchoPaths.clear();
      _clearPreservedSelectionSnapshots();
    }
    if (oldWidget.autoGroup != widget.autoGroup ||
        oldWidget.collapseGroups != widget.collapseGroups ||
        oldWidget.autoGroupDetectBurst != widget.autoGroupDetectBurst ||
        oldWidget.autoGroupBurstSize != widget.autoGroupBurstSize ||
        oldWidget.autoGroupGapSeconds != widget.autoGroupGapSeconds) {
      _captureSelectionContextSnapshot();
      if (oldWidget.autoGroup != widget.autoGroup ||
          oldWidget.collapseGroups != widget.collapseGroups) {
        _expandedGroupSignatures.clear();
        _preservedExpandedGroupPaths = const <Set<String>>[];
      }
      _selectedGroupSignature = null;
      _pendingValidationEchoPaths.clear();
    }
    if (oldWidget.refreshVersion != widget.refreshVersion) {
      _pendingValidationEchoPaths.clear();
    }
    if (widget.items.isEmpty) {
      _notifyAutoGroupInferredBurstSize(null);
      final keepSelectionAcrossTransientLoad =
          oldWidget.inputPath == widget.inputPath &&
          widget.inputPath.trim().isNotEmpty;
      if (keepSelectionAcrossTransientLoad) {
        _captureSelectionContextSnapshot();
      } else {
        _selectedPath = null;
        _selectedBucketKey = null;
        _selectedObservationId = null;
        _selectedPaths.clear();
        _markHistory.clear();
        _selectionAnchorPath = null;
        _selectedGroupSignature = null;
        _expandedGroupSignatures.clear();
        _clearPreservedSelectionSnapshots();
      }
      _bucketCacheAutoGroup = null;
      _bucketCacheAutoGroupDetectBurst = null;
      _bucketCacheBurstSize = null;
      _bucketCacheGapSeconds = null;
      _bucketCacheConfidenceSignature = null;
      _bucketCacheMinFrameRatio = null;
      _bucketCachePathSignature = null;
      _bucketCacheGroupingSignature = null;
      _bucketCacheRefreshVersion = null;
      _bucketCacheItemsIdentity = null;
      _bucketCacheItemIndexByPath = const <String, int>{};
      _pendingValidationEchoPaths.clear();
      _bucketCache = const <_SpeciesBucket>[];
      _viewSource = null;
      _viewBuckets = const [];
      _bucketCacheItemByPath = const <String, DetectionItem>{};
      _bucketCacheGroupByPath = const <String, _ValidationGroupIndexEntry>{};
      _bucketCacheGroupBySignature = const <String, _ValidationMediaGroup>{};
      _bucketCacheGroupIndexBySignature = const <String, int>{};
      _bucketCacheGroupCount = 0;
      _bucketCacheOrderedGroups = const [];
      _mediaTimestampCache.clear();
      _groupSpeciesLabelCache.clear();
      _deferredGroupSpecies.clear();
      return;
    }
    if (_preparing) return;
    if (identical(oldWidget.items, widget.items) &&
        oldWidget.inputPath == widget.inputPath &&
        _selectedPath != null)
      return;
    final validPaths = widget.items.map((item) => item.path).toSet();
    if (_selectedPath != null && !validPaths.contains(_selectedPath)) {
      _captureSelectionContextSnapshot();
    }
    _selectedPaths.removeWhere((path) => !validPaths.contains(path));
    _discardMarkHistoryForPaths(
      _markHistory
          .expand((entry) => entry.items)
          .map((item) => item.path)
          .where((path) => !validPaths.contains(path))
          .toSet(),
    );
    if (_selectionAnchorPath != null &&
        !validPaths.contains(_selectionAnchorPath)) {
      _selectionAnchorPath = null;
    }
    if (_selectedPaths.isEmpty &&
        _selectedPath != null &&
        validPaths.contains(_selectedPath)) {
      _selectedPaths.add(_selectedPath!);
      _selectionAnchorPath ??= _selectedPath;
      _setSelectedGroupFromPath(_selectedPath);
    }
  }

  @override
  Widget build(BuildContext context) {
    if (widget.items.length >= 512 &&
        !_preparing &&
        _preparationError == null &&
        _bucketCacheConfidenceSignature != _confidenceSettingsSignature) {
      _startPreparation('confidence');
    }
    final initialLoading =
        !_hasReadyMedia &&
        (_preparing ||
            (widget.loading &&
                widget.items.isEmpty &&
                widget.inputPath.trim().isNotEmpty));
    if (!initialLoading &&
        !_preparing &&
        (!widget.interactionBlocked ||
            _lastReadyContent == null ||
            !identical(_lastReadyItems, widget.items))) {
      _lastReadyContent = _buildReadyContent(context);
      _lastReadyItems = widget.items;
      if (widget.items.isNotEmpty && _preparationError == null) {
        _hasReadyMedia = true;
      }
    }
    _publishAvailableTargets();
    return AbsorbPointer(
      key: const ValueKey('validation-directory-content'),
      absorbing: _interactionBlocked,
      child: ExcludeFocus(
        excluding: _interactionBlocked,
        child: initialLoading
            ? WorkspaceEmptyState(
                icon: Icons.fact_check_outlined,
                loading: true,
                onRefresh: widget.onRefresh,
                message: !_preparing
                    ? '正在读取待校验图像…'
                    : (widget.classificationModelPath?.trim().isNotEmpty ??
                          false)
                    ? '正在整理校验分组；首次核验较大拒识库可能需要几分钟，结果会缓存。'
                    : '正在整理校验分组…',
              )
            : Stack(
                fit: StackFit.expand,
                children: [
                  _lastReadyContent ?? const SizedBox.expand(),
                  if (_reviewSearchActive || _reviewProgress != null) ...[
                    const ModalBarrier(
                      dismissible: false,
                      color: Colors.black26,
                    ),
                    Center(
                      child: _reviewSearchActive
                          ? _buildReviewSearchCard(Theme.of(context))
                          : Card(
                              child: Padding(
                                padding: const EdgeInsets.all(20),
                                child: Row(
                                  mainAxisSize: MainAxisSize.min,
                                  children: [
                                    const SizedBox.square(
                                      dimension: 22,
                                      child: CircularProgressIndicator(
                                        strokeWidth: 2,
                                      ),
                                    ),
                                    const SizedBox(width: 16),
                                    Text(_reviewProgress!),
                                  ],
                                ),
                              ),
                            ),
                    ),
                  ],
                ],
              ),
      ),
    );
  }

  Widget _buildReviewSearchCard(ThemeData theme) {
    final job = _reviewSearchJob;
    final rawProgress = job?.progress ?? 0.0;
    final progress = rawProgress.isFinite
        ? rawProgress.clamp(0.0, 1.0).toDouble()
        : 0.0;
    final completed = job?.completed ?? 0;
    final total = job?.total ?? 0;
    final rawPhase = job?.phase.trim() ?? '';
    final phase = rawPhase.isEmpty ? '正在准备同机位相似框…' : rawPhase;
    final percent = (progress * 100).round();
    final canShowPhotos =
        job != null &&
        job.state == 'running' &&
        job.photosReady &&
        job.photoCount > 0;

    return ConstrainedBox(
      constraints: const BoxConstraints(maxWidth: 440),
      child: Card(
        key: const ValueKey('fp-review-progress'),
        margin: const EdgeInsets.all(24),
        child: Padding(
          padding: const EdgeInsets.all(20),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Row(
                children: [
                  Expanded(
                    child: Text(
                      phase,
                      style: theme.textTheme.titleSmall,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                  const SizedBox(width: 12),
                  Text('$percent%', style: theme.textTheme.titleSmall),
                ],
              ),
              const SizedBox(height: 12),
              LinearProgressIndicator(
                key: const ValueKey('fp-review-progress-bar'),
                value: progress,
                minHeight: 7,
              ),
              const SizedBox(height: 10),
              Row(
                children: [
                  Expanded(
                    child: Text(
                      '已检查 $completed/$total',
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: theme.colorScheme.onSurfaceVariant,
                      ),
                    ),
                  ),
                  if (canShowPhotos) ...[
                    Tooltip(
                      message: '已有 ${job.photoCount} 个照片框达到相似条件，停止等待视频',
                      child: OutlinedButton(
                        key: const ValueKey('fp-review-photos-first'),
                        onPressed: _reviewSearchPhotosRequested
                            ? null
                            : () => unawaited(_prioritizeReviewSearchPhotos()),
                        child: const Text('先看照片'),
                      ),
                    ),
                    const SizedBox(width: 8),
                  ],
                  TextButton(
                    key: const ValueKey('fp-review-cancel'),
                    onPressed: _cancelReviewSearch,
                    child: const Text('取消'),
                  ),
                ],
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildReadyContent(BuildContext context) {
    if (_preparationError != null) {
      return Center(
        child: FilledButton.tonal(
          onPressed: () => setState(_startPreparation),
          child: const Text('目录加载失败，点击重试'),
        ),
      );
    }
    if (widget.inputPath.isEmpty) {
      return const WorkspaceEmptyState(
        icon: Icons.fact_check_outlined,
        message: '请先在开始界面设置输入文件夹。',
      );
    }
    if (widget.items.isEmpty) {
      return WorkspaceEmptyState(
        icon: Icons.fact_check_outlined,
        loading: widget.loading,
        message: widget.loading ? '正在读取待校验图像…' : '暂无待校验图像。',
        onRefresh: widget.onRefresh,
      );
    }

    final buckets = _currentBuckets();
    if (buckets.isEmpty &&
        (widget.groupView.status != GroupValidationStatus.all ||
            !widget.groupView.targets.isEmpty)) {
      return Center(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            const Icon(Icons.filter_list_off_rounded, size: 32),
            const SizedBox(height: 12),
            Text(
              widget.groupView.targets.isEmpty
                  ? '没有符合「${widget.groupView.status.label}」的物种分组'
                  : '没有符合当前筛选条件的物种分组',
            ),
            const SizedBox(height: 12),
            Wrap(
              spacing: 8,
              children: [
                if (_markHistory.isNotEmpty)
                  TextButton.icon(
                    icon: const Icon(Icons.undo_rounded),
                    onPressed: _marking ? null : _undoRecentMarks,
                    label: Text(_undoTooltip),
                  ),
                if (widget.onShowAllGroups != null)
                  FilledButton.tonal(
                    onPressed: widget.onShowAllGroups,
                    child: const Text('显示全部分组'),
                  ),
              ],
            ),
          ],
        ),
      );
    }
    if (buckets.isEmpty) {
      _selectedBucketKey = null;
    } else {
      final currentBucketIndex = _selectedBucketKey == null
          ? -1
          : buckets.indexWhere((bucket) => bucket.key == _selectedBucketKey);
      final bucketMissing = currentBucketIndex < 0;
      final selectedPathMissingFromBucket =
          bucketMissing ||
          _selectedPath == null ||
          !buckets[currentBucketIndex].items.any(
            (item) => item.path == _selectedPath,
          );
      if (bucketMissing || selectedPathMissingFromBucket) {
        final previousSelectedPath = _selectedPath;
        _reconcileBucketAndSelection(buckets: buckets);
        if (_selectedPath != null && _selectedPath != previousSelectedPath) {
          final nextSelected = _itemByPath(_selectedPath!);
          if (nextSelected != null) {
            _resetPendingMark();
            unawaited(widget.onLoadMetadata(nextSelected));
          }
        }
      }
    }
    final visibleRows = _visibleRows(buckets);
    if (visibleRows.isNotEmpty && !_hasVisibleSelection(visibleRows)) {
      _applyRowSelection(visibleRows.first);
      unawaited(widget.onLoadMetadata(visibleRows.first.item));
    } else if (_selectedPath != null && _selectedPaths.isEmpty) {
      _selectedPaths.add(_selectedPath!);
      _selectionAnchorPath = _selectedPath;
      _setSelectedGroupFromPath(_selectedPath, buckets: buckets);
    }
    final selectedItem = _selectedItemFromRows(visibleRows);
    if (!(_scoreFocus?.matches(selectedItem) ?? false)) _scoreFocus = null;

    return Theme(
      data: Theme.of(context).copyWith(
        menuTheme: MenuThemeData(
          style: MenuStyle(
            shape: WidgetStatePropertyAll(
              RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
            ),
          ),
        ),
      ),
      child: Focus(
        autofocus: true,
        onFocusChange: (hasFocus) {
          if (!hasFocus) _selectionModifiers.clear();
        },
        onKeyEvent: (node, event) => _handleKeyEvent(event),
        child: Padding(
          padding: const EdgeInsets.all(previewPagePadding),
          child: LayoutBuilder(
            builder: (context, constraints) {
              if (constraints.maxWidth < 980) {
                return _buildNarrowLayout(buckets, visibleRows, selectedItem);
              }
              final workspace = _buildWideLayout(
                constraints.maxWidth,
                buckets,
                visibleRows,
                selectedItem,
              );
              final scale = MediaQuery.textScalerOf(context).scale(14) / 14;
              final minHeight = 360.0 + 100 * (scale - 1).clamp(0.0, 3.0);
              if (constraints.maxHeight >= minHeight) return workspace;
              return RoundedScrollViewport.singleChild(
                radius: 20,
                primary: false,
                child: SizedBox(height: minHeight, child: workspace),
              );
            },
          ),
        ),
      ),
    );
  }

  KeyEventResult _handleKeyEvent(KeyEvent event) {
    if (_interactionBlocked) return KeyEventResult.handled;
    if (event is KeyUpEvent) {
      if (_selectionModifiers.release(event.logicalKey)) {
        return KeyEventResult.ignored;
      }
    } else if (event is KeyDownEvent || event is KeyRepeatEvent) {
      if (_selectionModifiers.press(event.logicalKey)) {
        return KeyEventResult.ignored;
      }
    }
    if (event is! KeyDownEvent && event is! KeyRepeatEvent) {
      return KeyEventResult.ignored;
    }
    if (event.logicalKey == LogicalKeyboardKey.arrowUp) {
      _moveSelectedPhoto(-1);
      return KeyEventResult.handled;
    }
    if (event.logicalKey == LogicalKeyboardKey.arrowDown) {
      _moveSelectedPhoto(1);
      return KeyEventResult.handled;
    }
    return KeyEventResult.ignored;
  }

  void _moveSelectedPhoto(int delta) {
    final visibleItems = _visibleItems(_currentBuckets());
    if (visibleItems.isEmpty) return;
    final currentIndex = visibleItems.indexWhere(
      (item) => item.path == _selectedPath,
    );
    final nextIndex = (currentIndex < 0 ? 0 : currentIndex + delta)
        .clamp(0, visibleItems.length - 1)
        .toInt();
    final nextItem = visibleItems[nextIndex];
    if (nextItem.path == _selectedPath) return;
    setState(() {
      _activeList = _ValidationListFocus.photos;
      _selectedPath = nextItem.path;
      _selectedPaths
        ..clear()
        ..add(nextItem.path);
      _selectionAnchorPath = nextItem.path;
      _setSelectedGroupFromItem(nextItem);
      _resetPendingMark();
    });
    unawaited(widget.onLoadMetadata(nextItem));
  }

  Widget _buildWideLayout(
    double availableWidth,
    List<_SpeciesBucket> buckets,
    List<_ValidationFileRow> visibleRows,
    DetectionItem selectedItem,
  ) {
    final visibleBoxes = _filteredBoxes(selectedItem);
    final listWidth = previewLeadingPaneWidth(availableWidth);
    return Row(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        SizedBox(
          width: listWidth,
          child: _buildLeftLists(buckets, visibleRows),
        ),
        const SizedBox(width: previewWorkspaceDividerWidth),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Expanded(child: _buildImagePanel(selectedItem, visibleBoxes)),
              const SizedBox(height: 10),
              _buildResultPanel(selectedItem, visibleBoxes),
            ],
          ),
        ),
        const SizedBox(width: 16),
        SizedBox(
          width: QuickMarkPanel.width,
          child: _buildRightActions(selectedItem),
        ),
      ],
    );
  }

  Widget _buildNarrowLayout(
    List<_SpeciesBucket> buckets,
    List<_ValidationFileRow> visibleRows,
    DetectionItem selectedItem,
  ) {
    final visibleBoxes = _filteredBoxes(selectedItem);
    final list = ListView(
      children: [
        SizedBox(
          height: 330,
          child: _buildImagePanel(selectedItem, visibleBoxes),
        ),
        const SizedBox(height: 10),
        LayoutBuilder(
          builder: (context, constraints) {
            final lists = _buildLeftLists(buckets, visibleRows);
            final marks = SizedBox(
              width: QuickMarkPanel.width,
              child: _buildRightActions(selectedItem),
            );
            if (constraints.maxWidth >= QuickMarkPanel.width + 300) {
              return SizedBox(
                height: 584,
                child: Row(
                  children: [
                    Expanded(child: lists),
                    const SizedBox(width: 12),
                    marks,
                  ],
                ),
              );
            }
            return Column(
              children: [
                SizedBox(height: 260, child: lists),
                const SizedBox(height: 10),
                SizedBox(height: 390, child: marks),
              ],
            );
          },
        ),
        const SizedBox(height: 10),
        _buildResultPanel(selectedItem, visibleBoxes),
      ],
    );
    return RoundedScrollViewport(radius: 20, child: list);
  }

  Widget _buildLeftLists(
    List<_SpeciesBucket> buckets,
    List<_ValidationFileRow> visibleRows,
  ) {
    final colorScheme = Theme.of(context).colorScheme;
    final selectedBucketIndex = buckets.indexWhere(
      (bucket) => bucket.key == _selectedBucketKey,
    );
    final selectedPhotoIndex = _selectedPhotoRowIndex(visibleRows);
    final selectedGroupSignatures = _computeSelectedGroupSignatures();
    final speciesRatio = switch (_activeList) {
      _ValidationListFocus.species => 0.66,
      _ValidationListFocus.photos => 0.34,
      null => 0.5,
    };

    final visibleItems = _itemsFromRows(visibleRows);

    return LayoutBuilder(
      builder: (context, constraints) {
        const gap = 10.0;
        final usableHeight = (constraints.maxHeight - gap).clamp(
          0.0,
          double.infinity,
        );
        return TweenAnimationBuilder<double>(
          tween: Tween<double>(end: speciesRatio),
          duration: MediaQuery.disableAnimationsOf(context)
              ? Duration.zero
              : const Duration(milliseconds: 240),
          curve: Curves.easeInOutCubic,
          builder: (context, ratio, _) {
            return Column(
              children: [
                SizedBox(
                  height: usableHeight * ratio,
                  child: RepaintBoundary(
                    child: SelectableListCard<_SpeciesBucket>(
                      key: const ValueKey('validation-species-list'),
                      items: buckets,
                      selectedIndex: selectedBucketIndex,
                      padding: const EdgeInsets.symmetric(vertical: 6),
                      menuChildrenBuilder: (context, index, bucket) {
                        final choices = _bucketClusterChoices(bucket);
                        if (choices.isEmpty) {
                          return const <Widget>[
                            MenuItemButton(
                              onPressed: null,
                              child: Text('当前分组没有可批量标注的簇'),
                            ),
                          ];
                        }
                        final enabled = !_marking && !_interactionBlocked;
                        return <Widget>[
                          for (final choice in choices)
                            MenuItemButton(
                              leadingIcon: const Icon(Icons.fact_check_rounded),
                              onPressed: enabled
                                  ? () => unawaited(
                                      _reviewClusterBatch(choice.$2),
                                    )
                                  : null,
                              child: Text(
                                choices.length == 1
                                    ? '按簇批量标注（簇${choice.$1}）'
                                    : '批量标注簇${choice.$1}',
                              ),
                            ),
                        ];
                      },
                      // 使用 Icon 区分已校验和未校验状态
                      leadingBuilder: (bucket) {
                        final selected = bucket.key == _selectedBucketKey;
                        final IconData icon;
                        final Color color;
                        final String semanticLabel;
                        if (bucket.isAnnotationConflict) {
                          icon = Icons.error_outline_rounded;
                          color = colorScheme.error;
                          semanticLabel = '标注冲突';
                        } else if (bucket.isAnnotationRisk) {
                          icon = Icons.report_problem_rounded;
                          color = Colors.deepOrange;
                          semanticLabel = '标注风险';
                        } else if (bucket.isFalsePositive) {
                          icon = Icons.warning_amber_rounded;
                          color = Colors.deepOrange;
                          semanticLabel = '疑似误检';
                        } else if (bucket.isValidated) {
                          icon = Icons.check_circle_rounded;
                          color = selected
                              ? colorScheme.onSecondaryContainer
                              : colorScheme.primary;
                          semanticLabel = '已校验';
                        } else {
                          icon = Icons.pending_actions_rounded;
                          color = selected
                              ? colorScheme.onSecondaryContainer
                              : colorScheme.onSurfaceVariant;
                          semanticLabel = '待校验';
                        }
                        return Tooltip(
                          message: bucket.clusterId == null
                              ? bucket.species
                              : '${bucket.species}\n${bucket.clusterId}',
                          child: Icon(
                            icon,
                            semanticLabel: semanticLabel,
                            color: color,
                          ),
                        );
                      },
                      titleBuilder: (bucket) => bucket.species,
                      subtitleBuilder: (bucket) => widget.autoGroup
                          ? '${bucket.groups.length} 组 / ${bucket.items.length} 个文件'
                          : '${bucket.items.length} 个文件',
                      trailingBuilder: (bucket) {
                        if (bucket.key != _selectedBucketKey) return null;
                        if (bucket.clusterNumber != null &&
                            bucket.key.contains('hdbscan::')) {
                          final targets = _reviewTargets(bucket);
                          final keys = targets.keys.toList()
                            ..sort(
                              (a, b) => a.$1 != b.$1
                                  ? a.$1.compareTo(b.$1)
                                  : a.$2.compareTo(b.$2),
                            );
                          final enabled = !_marking && !_interactionBlocked;
                          void review((int, String) key) => _reviewPartZoom(
                            key.$2,
                            targets[key]!.values.toList(),
                          );
                          final batchButton = _buildClusterBatchReviewButton(
                            _bucketClusterChoices(bucket),
                            enabled: enabled,
                          );
                          if (keys.length > 1) {
                            final legacy = PopupMenuButton<(int, String)>(
                              tooltip: '按簇审核',
                              icon: const Icon(Icons.fact_check_outlined),
                              enabled: enabled,
                              onSelected: review,
                              itemBuilder: (_) => [
                                for (final key in keys)
                                  PopupMenuItem(
                                    value: key,
                                    child: Text('审核簇${key.$1}'),
                                  ),
                              ],
                            );
                            return Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                legacy,
                                if (batchButton != null) batchButton,
                              ],
                            );
                          }
                          if (keys.isNotEmpty) {
                            final legacy = IconButton(
                              tooltip: '按簇审核',
                              icon: const Icon(Icons.fact_check_outlined),
                              onPressed: enabled
                                  ? () => review(keys.single)
                                  : null,
                            );
                            return Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                legacy,
                                if (batchButton != null) batchButton,
                              ],
                            );
                          }
                          if (batchButton != null) return batchButton;
                        }
                        if (bucket.clusterId != null &&
                            !bucket.key.contains('hdbscan::')) {
                          final legacy = IconButton(
                            tooltip: '确认簇物种并学习',
                            icon: const Icon(Icons.school_outlined),
                            onPressed:
                                _marking ||
                                    _interactionBlocked ||
                                    (widget.classificationModelPath
                                            ?.trim()
                                            .isEmpty ??
                                        true)
                                ? null
                                : () => _confirmClusterSpecies(bucket),
                          );
                          final batchButton = _buildClusterBatchReviewButton(
                            _bucketClusterChoices(bucket),
                            enabled: !_marking && !_interactionBlocked,
                          );
                          return Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              legacy,
                              if (batchButton != null) batchButton,
                            ],
                          );
                        }
                        if (bucket.isAnnotationConflict ||
                            bucket.isAnnotationRisk) {
                          return Icon(
                            bucket.isAnnotationConflict
                                ? Icons.error_outline_rounded
                                : Icons.report_problem_rounded,
                            color: bucket.isAnnotationConflict
                                ? colorScheme.error
                                : Colors.deepOrange,
                            size: 20,
                          );
                        }
                        return Icon(
                          Icons.check_circle_rounded,
                          key: const ValueKey('selected-bucket-selection-mark'),
                          color: colorScheme.primary,
                          size: 20,
                        );
                      },
                      onSelected: (index, bucket) {
                        if (_selectedBucketKey == bucket.key) {
                          setState(
                            () => _activeList = _ValidationListFocus.species,
                          );
                          return;
                        }
                        final first = bucket.isAnnotationReview
                            ? bucket.items.firstWhere(
                                (item) =>
                                    annotationReviewFor(item)?.kindValue ==
                                    bucket.annotationReviewKind,
                                orElse: () => bucket.items.first,
                              )
                            : bucket.isFalsePositive
                            ? bucket.items.firstWhere(
                                (item) => item.detectionBoxes.any(
                                  (box) =>
                                      box.isSuspect &&
                                      bucket.key.endsWith(
                                        _reviewKey(item, box),
                                      ),
                                ),
                                orElse: () => bucket.items.first,
                              )
                            : bucket.items.first;
                        setState(() {
                          _activeList = _ValidationListFocus.species;
                          _selectedBucketKey = bucket.key;
                          _selectedObservationId = null;
                          _selectedPath = first.path;
                          _selectedPaths
                            ..clear()
                            ..add(first.path);
                          _selectionAnchorPath = first.path;
                          _setSelectedGroupFromPath(
                            first.path,
                            buckets: buckets,
                          );
                          _resetPendingMark();
                        });
                        unawaited(widget.onLoadMetadata(first));
                      },
                    ),
                  ),
                ),
                const SizedBox(height: gap),
                SizedBox(
                  height: usableHeight * (1 - ratio),
                  child: SelectableListCard<_ValidationFileRow>(
                    key: ValueKey(_selectedBucketKey),
                    items: visibleRows,
                    selectedIndex: selectedPhotoIndex,
                    isSelected: (_, row) => _isRowSelected(
                      row,
                      selectedGroupSignatures: selectedGroupSignatures,
                    ),
                    padding: const EdgeInsets.symmetric(vertical: 6),
                    leadingBuilder: (row) {
                      final selected = _isRowSelected(
                        row,
                        selectedGroupSignatures: selectedGroupSignatures,
                      );
                      return Icon(
                        row.isGroupHeader
                            ? Icons.folder_copy_rounded
                            : _fileIcon(row.item),
                        color: selected
                            ? colorScheme.onSecondaryContainer
                            : colorScheme.onSurfaceVariant,
                      );
                    },
                    titleBuilder: (row) {
                      if (row.isGroupHeader) {
                        return _groupHeaderTitle(row);
                      }
                      return row.item.filename;
                    },
                    subtitleBuilder: (row) {
                      if (row.isGroupHeader) {
                        return _groupHeaderSubtitle(row);
                      }
                      return _fileListSubtitle(row);
                    },
                    tileColorBuilder: (index, row) {
                      if (!widget.autoGroup) return null;
                      if (row.visibleGroupIndex.isEven) return null;
                      return colorScheme.surfaceContainerHighest.withValues(
                        alpha: 0.42,
                      );
                    },
                    trailingBuilder: (row) {
                      final selected = _isRowSelected(
                        row,
                        selectedGroupSignatures: selectedGroupSignatures,
                      );
                      final hasError = row.isGroupHeader
                          ? row.group.items.any(
                              (candidate) => candidate.error != null,
                            )
                          : row.item.error != null;
                      final showDownArrow =
                          row.isGroupHeader && !row.groupExpanded && !selected;
                      final showUpArrow =
                          row.isGroupHeader && row.groupExpanded;
                      final showSelectedCheck =
                          selected && !(row.isGroupHeader && row.groupExpanded);

                      Widget groupToggleButton({
                        required IconData icon,
                        required Color color,
                        required String tooltip,
                      }) {
                        return IconButton(
                          tooltip: tooltip,
                          visualDensity: VisualDensity.standard,
                          constraints: const BoxConstraints.tightFor(
                            width: 48,
                            height: 48,
                          ),
                          padding: EdgeInsets.zero,
                          onPressed: () => _toggleGroupExpansionForRow(row),
                          icon: Icon(icon, size: 20, color: color),
                        );
                      }

                      if (showUpArrow) {
                        return groupToggleButton(
                          icon: Icons.expand_less_rounded,
                          color: colorScheme.onSurfaceVariant,
                          tooltip: '折叠分组',
                        );
                      }

                      if (!selected &&
                          !hasError &&
                          !showDownArrow &&
                          !showSelectedCheck) {
                        return null;
                      }
                      return Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          if (hasError)
                            Icon(
                              Icons.error_outline_rounded,
                              semanticLabel: '错误',
                              color: colorScheme.error,
                              size: 20,
                            ),
                          if (showDownArrow) ...[
                            if (hasError) const SizedBox(width: 6),
                            groupToggleButton(
                              icon: Icons.expand_more_rounded,
                              color: colorScheme.onSurfaceVariant,
                              tooltip: '展开分组',
                            ),
                          ],
                          if (showSelectedCheck) ...[
                            if (hasError || row.isGroupHeader)
                              const SizedBox(width: 6),
                            row.isGroupHeader
                                ? groupToggleButton(
                                    icon: Icons.check_circle_rounded,
                                    color: colorScheme.onSecondaryContainer,
                                    tooltip: row.groupExpanded
                                        ? '折叠分组'
                                        : '展开分组',
                                  )
                                : Icon(
                                    Icons.check_circle_rounded,
                                    color: colorScheme.onSecondaryContainer,
                                    size: 20,
                                  ),
                          ],
                        ],
                      );
                    },
                    onSelected: (index, row) {
                      setState(() => _activeList = _ValidationListFocus.photos);
                      _selectItemWithKeyboard(row.item, visibleItems, row: row);
                    },
                    onMenuOpening: (index, row) {
                      _prepareBatchContextMenu(row);
                    },
                    menuChildrenBuilder: (context, index, row) {
                      return _buildBatchMenuChildren(row, visibleItems);
                    },
                    onLongPress: (index, row) {
                      _toggleItemSelection(row.item, row: row);
                    },
                  ),
                ),
              ],
            );
          },
        );
      },
    );
  }

  Widget _buildImagePanel(
    DetectionItem item,
    List<DetectionBox> visibleBoxes,
  ) => ValueListenableBuilder<int>(
    valueListenable: _boxViewRevision,
    builder: (context, _, child) => _buildBoxViewer(item, visibleBoxes),
  );

  Widget _buildBoxViewer(DetectionItem item, List<DetectionBox> visibleBoxes) {
    final colorScheme = Theme.of(context).colorScheme;
    final target = _scoreFocus?.editTarget;
    // 增加 Card.filled 包装，与 preview_screen.dart 中的图像圆角保持一致
    return Card.filled(
      margin: EdgeInsets.zero,
      color: colorScheme.surfaceContainerLowest,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
      clipBehavior: Clip.antiAlias,
      child: LazyContextMenu(
        anchorId: item.path,
        builder: (context, openMenu) => DetectionMediaViewer(
          item: item,
          scoreFocus: _scoreFocus,
          // Wait for hit testing on a located empty box. Clearing it on
          // pointer-down would remove the target before tap-up or drag.
          onDismissFocus: target == null
              ? () {
                  if (_scoreFocus == null) return;
                  _scoreFocus = null;
                  _boxViewRevision.value++;
                }
              : null,
          visibleBoxes: visibleBoxes,
          showDetections: _showDetections,
          onOpenExternal: () => widget.onOpenExternal(item.path),
          selectedObservationId: _scoreFocus == null
              ? _clusterObservationForItem(item, visibleBoxes)
              : _selectedObservationId,
          onDetectionBoxSelected: (box) {
            final id = box?.observationId;
            final clear = target != null && id != target.observationId;
            if (_selectedObservationId == id && !clear) return;
            _selectedObservationId = id;
            if (clear) _scoreFocus = null;
            _boxViewRevision.value++;
          },
          boxEditing: DetectionBoxEditing(
            canEdit: _canEditBox,
            showMenu: (box, position) {
              if (_marking ||
                  _interactionBlocked ||
                  _selectedPath != item.path) {
                return;
              }
              openMenu(
                position,
                _buildBoxMenuChildren(item, box, visibleBoxes),
              );
            },
            save: (box, bbox) async {
              if (_selectedPath != item.path) return;
              await _submitDinoBoxFeedback(box, 'geometry', bbox: bbox);
            },
          ),
          pauseVideo: _pauseVideoForDialog,
          isFavorite: _isFavoritePhoto(item),
          onToggleFavorite: _isImage(item) || _isVideo(item)
              ? () => unawaited(_toggleFavoritePhoto(item))
              : null,
        ),
      ),
    );
  }

  bool _canEditBox(DetectionBox box) =>
      !_marking &&
      !_interactionBlocked &&
      (box.observationId?.trim().isNotEmpty ?? false);

  // A local box reference identifies a saved detection, not a model feature.
  String? _feedbackModelFor(DetectionBox box) {
    if (box.observationId?.startsWith('box:') == true) return null;
    final model = widget.classificationModelPath?.trim();
    return model == null || model.isEmpty ? null : model;
  }

  DetectionBox _authoritativeFeedbackBox(
    DetectionItem item,
    DetectionBox requested,
  ) {
    final requestedId = requested.observationId?.trim() ?? '';
    for (final entry in item.detectionBoxes.indexed) {
      final candidate = _withSynthesizedDinoV3ObservationId(
        item,
        entry.$2,
        entry.$1,
      );
      if (requestedId.isNotEmpty && candidate.observationId == requestedId) {
        return candidate;
      }
      if (_sameDetectionBoxSelection(candidate, requested)) return candidate;
    }
    return requested;
  }

  List<Widget> _buildBoxMenuChildren(
    DetectionItem item,
    DetectionBox box,
    List<DetectionBox> visibleBoxes,
  ) {
    final editable = _canEditBox(box);
    final currentItem = _bucketCacheItemByPath[item.path] ?? item;
    final currentBox = currentItem.detectionBoxes.firstWhere(
      (candidate) => _sameDetectionBoxSelection(candidate, box),
      orElse: () => box,
    );
    final persistedCluster = _persistedCluster(currentItem, currentBox);
    final canClusterReview =
        !_marking &&
        !_interactionBlocked &&
        !currentItem.isSequencePending &&
        persistedCluster != null &&
        persistedCluster.isClustered;
    final burst =
        _groupContextForItem(item)?.group.items ?? const <DetectionItem>[];
    final canLink =
        editable &&
        (_isImage(item) || box.frameIndex != null) &&
        !box.hasHumanLabel &&
        !_isManualDetection(item) &&
        item.validated != true &&
        !_isItemValidated(item);
    return [
      if (!isConfirmedEmptyDinoBox(box))
        MenuItemButton(
          leadingIcon: const Icon(Icons.hide_image_rounded),
          onPressed: editable
              ? () => unawaited(_submitDinoBoxFeedback(box, 'empty'))
              : null,
          child: Text(box.isSuspect ? '确认为误检' : '空'),
        ),
      ...detectionBoxBatchActions(
        clusterNumber: persistedCluster?.isClustered == true
            ? persistedCluster!.number
            : null,
        onCluster: canClusterReview
            ? () => unawaited(_reviewClusterBatch(persistedCluster.id))
            : null,
        onBurst: canLink && burst.length >= 2
            ? () => _reviewEmptyBoxes(item, box, burst)
            : null,
        onCamera: canLink ? () => _reviewEmptyBoxes(item, box, null) : null,
      ),
      if (box.isSuspect) ...[
        MenuItemButton(
          leadingIcon: const Icon(Icons.verified_outlined),
          onPressed: editable
              ? () => _submitDinoBoxFeedback(box, 'keep')
              : null,
          child: const Text('恢复为有效目标'),
        ),
        MenuItemButton(
          leadingIcon: const Icon(Icons.manage_search_rounded),
          onPressed: () => _showMatchReason(item, box),
          child: const Text('查看匹配依据'),
        ),
      ],
      if (isConfirmedEmptyDinoBox(box))
        MenuItemButton(
          leadingIcon: const Icon(Icons.restore_rounded),
          onPressed: editable
              ? () => unawaited(_confirmRestoreDinoBox(item, box))
              : null,
          child: const Text('恢复为有效目标'),
        ),
      MenuItemButton(
        leadingIcon: const Icon(Icons.edit_note_rounded),
        onPressed: editable
            ? () => unawaited(
                isConfirmedEmptyDinoBox(box)
                    ? _confirmRestoreDinoBox(item, box)
                    : _showDinoBoxSpeciesDialog(box),
              )
            : null,
        child: const Text('修改物种'),
      ),
      _validationMenuDivider,
      MenuItemButton(
        leadingIcon: const Icon(Icons.info_rounded),
        onPressed: () => unawaited(_showDinoBoxDialog(item, box, visibleBoxes)),
        child: const Text('详细信息'),
      ),
    ];
  }

  Future<void> _reviewEmptyBoxes(
    DetectionItem item,
    DetectionBox box,
    List<DetectionItem>? burst,
  ) async {
    if (!_canEditBox(box) || _selectedPath != item.path) return;
    final input = widget.inputPath;
    final model = _feedbackModelFor(box);
    final client = widget.apiClient;
    final cameraSearch = burst == null;
    final searchGeneration = cameraSearch ? ++_reviewSearchGeneration : null;
    final body = <String, dynamic>{
      'input_path': input,
      'file_path': item.path,
      if (model != null) 'classification_model_path': model,
      'observation_id': box.observationId,
      'bbox': box.bbox,
      'scope': cameraSearch ? 'camera' : 'burst',
      if (burst != null) 'burst_paths': burst.map((e) => e.path).toList(),
    };
    String? pendingReview;
    if (cameraSearch) {
      _reviewSearchTimer?.cancel();
      _reviewSearchTimer = null;
      _reviewSearchPollGeneration = null;
      _reviewSearchActive = true;
      _reviewSearchJob = null;
      _reviewSearchClient = client;
      _reviewSearchPhotosRequested = false;
      _reviewProgress = null;
      if (mounted) setState(() => _marking = true);
    } else {
      _reviewProgress = '正在查找连拍组对应框…';
      _setMarking(true);
    }
    try {
      final response = cameraSearch
          ? await _performCameraReviewSearch(
              generation: searchGeneration!,
              body: body,
              client: client,
            )
          : await client.falsePositiveRequest('review', body);
      if (response == null) return;
      pendingReview = response['review_id'] as String;
      if (!mounted || widget.inputPath != input || _selectedPath != item.path)
        return;
      if (!cameraSearch) setState(() => _reviewProgress = null);
      final matches = (response['candidates'] as List)
          .cast<Map<String, dynamic>>()
          .map(_reviewCandidate)
          .toList();
      if (matches.length < 2) {
        _showSnackBar('未找到其他可联动的检测框，未修改标注');
        return;
      }
      final selected = await showFalsePositiveReview(
        context,
        candidates: matches,
        burst: burst != null,
        burstKeys: burst == null ? _reviewBurstKeys(matches) : const {},
        loadThumbnail: (id) =>
            client.fetchDinoObservationReviewImage(id, context: false),
      );
      if (!mounted ||
          widget.inputPath != input ||
          selected == null ||
          selected.isEmpty)
        return;
      setState(() => _reviewProgress = '正在保存选中的 ${selected.length} 个框…');
      final keepSize = falsePositiveKeepSizeOf(selected);
      final result = await client.falsePositiveRequest('apply', {
        'review_id': response['review_id'],
        'observation_ids': selected.map((c) => c.observationId).toList(),
        if (keepSize != null)
          'keep_size': keepSize == FalsePositiveKeepSize.larger
              ? 'larger'
              : 'smaller',
        if (keepSize != null)
          'recommendation_scores': <String, double>{
            for (final candidate in selected)
              candidate.observationId: candidate.score,
          },
      });
      pendingReview = null;
      if (!mounted || widget.inputPath != input) return;
      final paths = (result['paths'] as List).cast<String>().toSet();
      final saved = batchFeedbackItems(result);
      final changed = saved.isNotEmpty
          ? saved
          : widget.items.where((i) => paths.contains(i.path)).toList();
      _recordMarkHistory(
        changed.isEmpty ? [item] : changed,
        feedbackOperationId: result['operation_id'] as String,
        feedbackModel: model,
        boxFeedback: true,
      );
      final feedbackCount = result['learning_feedback_count'];
      final learningText = feedbackCount is num && feedbackCount > 0
          ? '，已加入自学习样本 $feedbackCount 条'
          : '';
      _showSnackBar(
        '已将 ${paths.length} 个文件中的 ${result['count']} 个框标为空，可整批撤销$learningText',
      );
      _publishBatchFeedback(saved, paths);
    } catch (error) {
      if (mounted &&
          (!cameraSearch || searchGeneration == _reviewSearchGeneration)) {
        final message = error.toString();
        if (widget.inputPath == input &&
            (message.contains('目标已人工标注') ||
                message.contains('标注已改变') ||
                message.contains('目标位置已改变'))) {
          _showSnackBar('标注已更新，正在读取最新结果，未重复标空');
          _refreshAfterBoxEdit([item.path]);
        } else {
          _showSnackBar('联动标空失败：$error');
        }
      }
    } finally {
      if (pendingReview != null) {
        unawaited(
          client.discardFalsePositiveReview(pendingReview).catchError((_) {}),
        );
      }
      if (cameraSearch) {
        if (searchGeneration == _reviewSearchGeneration) {
          _reviewProgress = null;
          _deactivateReviewSearch(
            generation: searchGeneration!,
            rebuild: false,
          );
          _setMarking(false);
        }
      } else {
        _reviewProgress = null;
        _setMarking(false);
      }
    }
  }

  Map<String, String> _reviewBurstKeys(List<FalsePositiveCandidate> matches) {
    final pending = {for (final c in matches) previewPathKey(c.path)};
    final keys = <String, String>{};
    if (widget.autoGroup) {
      // Use the same group identities as the validation list, even when
      // other species, hidden rows or video frames are in this selection.
      for (final candidate in matches) {
        final entry = _bucketCacheGroupByPath[candidate.path];
        if (entry == null) continue;
        final key = previewPathKey(candidate.path);
        keys[key] = entry.signature;
        pending.remove(key);
      }
      if (pending.isNotEmpty) {
        for (final entry in _bucketCacheGroupByPath.entries) {
          final key = previewPathKey(entry.key);
          if (pending.remove(key)) keys[key] = entry.value.signature;
          if (pending.isEmpty) break;
        }
      }
    } else {
      // A flat file list is not a series of one-photo bursts. Resolve the
      // camera's sequence before filtering to the selected candidates.
      final cameras = matches.map((c) => previewDirectoryKey(c.path)).toSet();
      final files = widget.items
          .where((item) => cameras.contains(previewDirectoryKey(item.path)))
          .toList();
      final inferred = _clusterBurstKeys(files);
      for (final item in files) {
        final key = previewPathKey(item.path);
        if (pending.contains(key) && _mediaSortTimestamp(item) != null) {
          keys[key] = inferred[item.path]!;
        }
      }
    }
    return keys;
  }

  FalsePositiveCandidate _reviewCandidate(Map<String, dynamic> json) {
    // Automatic exclusions are projected in the live preview, not written to
    // the source detections DB. Do not count them as other surviving targets.
    final item = _bucketCacheItemByPath[json['path']];
    final others = json['other_boxes'];
    if (item == null || others is! List || others.isEmpty) {
      return FalsePositiveCandidate.fromJson(json);
    }
    final excluded = item.detectionBoxes
        .where(
          (box) => box.frameIndex == json['frame_index'] && box.autoExcluded,
        )
        .toList();
    if (excluded.isEmpty) return FalsePositiveCandidate.fromJson(json);
    final companions = [
      for (final other in others.whereType<Map<String, dynamic>>())
        if (excluded.any(
          (box) =>
              listEquals<num>(box.bbox, (other['bbox'] as List).cast<num>()),
        ))
          {...other, 'auto_excluded': true}
        else
          other,
    ];
    return FalsePositiveCandidate.fromJson({
      ...json,
      'other_boxes': companions,
      'only_box': companions.every((other) => other['auto_excluded'] == true),
    });
  }

  Future<Map<String, dynamic>?> _performCameraReviewSearch({
    required int generation,
    required Map<String, dynamic> body,
    required NeriApiClient client,
  }) async {
    final started = await client.startFalsePositiveSearch(body);
    if (!mounted ||
        generation != _reviewSearchGeneration ||
        !_reviewSearchActive) {
      if (started.jobId.isNotEmpty) {
        unawaited(
          client.cancelFalsePositiveSearch(started.jobId).catchError((_) {}),
        );
      }
      return null;
    }
    if (started.isTerminal) {
      return _consumeTerminalReviewSearchJob(started, generation);
    }
    if (started.jobId.isEmpty) {
      throw const _FalsePositiveSearchException('后台搜索未返回任务标识');
    }
    setState(() => _reviewSearchJob = started);
    final completer = Completer<FalsePositiveSearchJob?>();
    _reviewSearchCompleter = completer;
    _reviewSearchTimer = Timer.periodic(const Duration(milliseconds: 300), (_) {
      unawaited(_pollReviewSearch(generation));
    });
    final terminal = await completer.future;
    if (!mounted || generation != _reviewSearchGeneration || terminal == null) {
      return null;
    }
    return _consumeTerminalReviewSearchJob(terminal, generation);
  }

  Future<void> _pollReviewSearch(int generation) async {
    if (!mounted ||
        !_reviewSearchActive ||
        generation != _reviewSearchGeneration ||
        _reviewSearchPollGeneration == generation) {
      return;
    }
    final jobId = _reviewSearchJob?.jobId ?? '';
    if (jobId.isEmpty) return;
    final client = _reviewSearchClient ?? widget.apiClient;
    _reviewSearchPollGeneration = generation;
    try {
      final job = await client.fetchFalsePositiveSearch(jobId);
      _acceptReviewSearchJob(job, generation);
    } catch (error) {
      if (!mounted ||
          !_reviewSearchActive ||
          generation != _reviewSearchGeneration ||
          (_reviewSearchJob?.isTerminal ?? false)) {
        return;
      }
      _reviewSearchTimer?.cancel();
      _reviewSearchTimer = null;
      final completer = _reviewSearchCompleter;
      _reviewSearchCompleter = null;
      unawaited(client.cancelFalsePositiveSearch(jobId).catchError((_) {}));
      if (completer != null && !completer.isCompleted) {
        completer.completeError(error);
      }
    } finally {
      if (_reviewSearchPollGeneration == generation) {
        _reviewSearchPollGeneration = null;
      }
    }
  }

  void _acceptReviewSearchJob(FalsePositiveSearchJob job, int generation) {
    if (!mounted ||
        !_reviewSearchActive ||
        generation != _reviewSearchGeneration ||
        (_reviewSearchJob?.isTerminal ?? false)) {
      return;
    }
    setState(() {
      _reviewSearchJob = job;
      if (job.isTerminal) _reviewSearchPhotosRequested = false;
    });
    if (!job.isTerminal) return;
    _reviewSearchTimer?.cancel();
    _reviewSearchTimer = null;
    final completer = _reviewSearchCompleter;
    _reviewSearchCompleter = null;
    if (completer != null && !completer.isCompleted) {
      completer.complete(job);
    }
  }

  Map<String, dynamic>? _consumeTerminalReviewSearchJob(
    FalsePositiveSearchJob job,
    int generation,
  ) {
    if (!mounted || generation != _reviewSearchGeneration) return null;
    switch (job.state) {
      case 'done':
        final result = job.result;
        if (result == null) {
          throw const _FalsePositiveSearchException('后台搜索已完成，但没有返回复核结果');
        }
        _deactivateReviewSearch(generation: generation, rebuild: true);
        return result;
      case 'cancelled':
        return null;
      case 'error':
        final message = (job.error?.trim().isNotEmpty ?? false)
            ? job.error!.trim()
            : '后台搜索失败';
        throw _FalsePositiveSearchException(message);
      default:
        throw _FalsePositiveSearchException('后台搜索状态异常：${job.state}');
    }
  }

  Future<void> _prioritizeReviewSearchPhotos() async {
    final job = _reviewSearchJob;
    if (!_reviewSearchActive ||
        job == null ||
        job.state != 'running' ||
        _reviewSearchPhotosRequested ||
        !job.photosReady ||
        job.photoCount <= 0) {
      return;
    }
    final generation = _reviewSearchGeneration;
    final client = _reviewSearchClient ?? widget.apiClient;
    setState(() => _reviewSearchPhotosRequested = true);
    try {
      final updated = await client.prioritizeFalsePositiveSearchPhotos(
        job.jobId,
      );
      _acceptReviewSearchJob(updated, generation);
    } catch (error) {
      if (!mounted ||
          !_reviewSearchActive ||
          generation != _reviewSearchGeneration ||
          (_reviewSearchJob?.isTerminal ?? false)) {
        return;
      }
      setState(() => _reviewSearchPhotosRequested = false);
      _showSnackBar('优先查看照片失败：$error');
    }
  }

  void _cancelReviewSearch() {
    if (!_reviewSearchActive) return;
    _abortReviewSearch(updateUi: true);
  }

  void _abortReviewSearch({required bool updateUi}) {
    if (!_reviewSearchActive && _reviewSearchCompleter == null) return;
    final jobId = _reviewSearchJob?.jobId ?? '';
    final client = _reviewSearchClient ?? widget.apiClient;
    final cancelRemote = _reviewSearchActive && jobId.isNotEmpty;
    _reviewSearchGeneration++;
    _reviewSearchTimer?.cancel();
    _reviewSearchTimer = null;
    _reviewSearchPollGeneration = null;
    _reviewSearchActive = false;
    _reviewSearchJob = null;
    _reviewSearchClient = null;
    _reviewSearchPhotosRequested = false;
    final completer = _reviewSearchCompleter;
    _reviewSearchCompleter = null;
    if (completer != null && !completer.isCompleted) {
      completer.complete(null);
    }
    _marking = false;
    if (updateUi && mounted) setState(() {});
    if (cancelRemote) {
      unawaited(client.cancelFalsePositiveSearch(jobId).catchError((_) {}));
    }
  }

  void _deactivateReviewSearch({
    required int generation,
    required bool rebuild,
  }) {
    if (generation != _reviewSearchGeneration) return;
    _reviewSearchTimer?.cancel();
    _reviewSearchTimer = null;
    _reviewSearchPollGeneration = null;
    _reviewSearchActive = false;
    _reviewSearchJob = null;
    _reviewSearchClient = null;
    _reviewSearchPhotosRequested = false;
    final completer = _reviewSearchCompleter;
    _reviewSearchCompleter = null;
    if (completer != null && !completer.isCompleted) {
      completer.complete(null);
    }
    if (rebuild && mounted) setState(() {});
  }

  Future<void> _showMatchReason(DetectionItem item, DetectionBox box) async {
    final marker = box.falsePositive;
    final forget = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: Text(box.reviewLabel),
        content: Text(
          '依据 ${marker['events']} 个独立事件的人工标空记录。\n${marker['reason']}\n\n忘记规则后，已有证据将停止参与匹配，原有人工标注保持不变。',
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, true),
            child: const Text('忘记此规则'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context),
            child: const Text('关闭'),
          ),
        ],
      ),
    );
    if (forget != true || !mounted) return;
    try {
      await widget.apiClient.falsePositiveRequest('settings', {
        'camera_path': File(item.path).parent.path,
        'forget_rule_ids': [marker['rule_id']],
      });
      if (mounted) await widget.onRefresh();
    } catch (error) {
      if (mounted) _showSnackBar('忘记规则失败：$error');
    }
  }

  Future<void> _showDinoBoxDialog(
    DetectionItem item,
    DetectionBox selectedBox,
    List<DetectionBox> visibleBoxes,
  ) async {
    var busy = false;
    await showDialog<void>(
      context: context,
      builder: (dialogContext) => StatefulBuilder(
        builder: (context, setDialogState) {
          final currentItem = _bucketCacheItemByPath[item.path] ?? item;
          final box = currentItem.detectionBoxes.firstWhere(
            (candidate) => _sameDetectionBoxSelection(candidate, selectedBox),
            orElse: () => selectedBox,
          );
          final numberedBoxes = [
            for (final candidate in visibleBoxes)
              _sameDetectionBoxSelection(candidate, selectedBox)
                  ? box
                  : candidate,
          ];
          final classificationModelPath = _feedbackModelFor(box);
          final observationId = box.observationId?.trim() ?? '';
          final isDetectorCategory = _isDetectorCategoryBox(box);
          final detectorConfidence =
              dinoRejectionInfo(box).rawDetConf ?? box.confidence;

          Future<void> runAction(Future<void> Function() action) async {
            if (busy || _marking) return;
            setDialogState(() => busy = true);
            try {
              await action();
            } finally {
              if (dialogContext.mounted) {
                setDialogState(() => busy = false);
              }
            }
          }

          return AlertDialog(
            key: const ValueKey('dino-detection-box-dialog'),
            insetPadding: const EdgeInsets.all(16),
            title: NeriDialogTitle(
              icon: classificationModelPath == null
                  ? Icons.crop_free_rounded
                  : Icons.scatter_plot_rounded,
              title: classificationModelPath == null ? '检测框详情' : '特征空间位置与最近类别',
            ),
            content: SizedBox(
              width: 680,
              child: RoundedScrollViewport.singleChild(
                padding: const EdgeInsets.only(bottom: 6),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    _buildDinoFeedbackPanel(
                      box,
                      numberedBoxes,
                      busy: busy,
                      onFeedback: (action) => unawaited(
                        runAction(() => _submitDinoBoxFeedback(box, action)),
                      ),
                      onEditSpecies: () => unawaited(
                        runAction(() => _showDinoBoxSpeciesDialog(box)),
                      ),
                      restoreAvailable: isConfirmedEmptyDinoBox(box),
                      onRestore: () => unawaited(
                        runAction(
                          () => _confirmRestoreDinoBox(currentItem, box),
                        ),
                      ),
                    ),
                    const SizedBox(height: 16),
                    if (isDetectorCategory)
                      Text(
                        detectorConfidence != null
                            ? '该检测框由探测器类别直接保留（探测置信度 ${detectorConfidence.toStringAsFixed(3)}），跳过联合分类特征空间解释。'
                            : '该检测框由探测器类别直接保留，跳过联合分类特征空间解释。',
                      )
                    else if (classificationModelPath != null &&
                        observationId.isNotEmpty)
                      DinoFeatureExplanationPanel(
                        apiClient: widget.apiClient,
                        classificationModelPath: classificationModelPath,
                        observationId: observationId,
                      )
                    else
                      Text(
                        observationId.isEmpty ||
                                observationId.startsWith('box:')
                            ? '该检测框没有可用的特征空间数据'
                            : '可以直接标注。查看特征分析或参与模型学习时，请先选择对应的联合分类模型。',
                      ),
                  ],
                ),
              ),
            ),
            actions: [
              TextButton(
                onPressed: () => Navigator.of(dialogContext).pop(),
                child: const Text('关闭'),
              ),
            ],
          );
        },
      ),
    );
  }

  Map<(int, String), Map<String, ClusterReviewFrame>> _reviewTargets(
    _SpeciesBucket bucket,
  ) {
    final targets = <(int, String), Map<String, ClusterReviewFrame>>{};
    for (final item in bucket.items) {
      if (item.isSequencePending) continue;
      for (final box in _confidenceFilteredBoxes(item)) {
        final cluster = _persistedCluster(item, box);
        final id = box.observationId;
        if (id == null ||
            cluster == null ||
            !cluster.isClustered ||
            (bucket.clusterId != null && cluster.id != bucket.clusterId) ||
            cluster.reviewUnit.isEmpty ||
            !_isRejectedSpeciesName(box.species) ||
            box.feedbackStatus == 'confirmed')
          continue;
        final frames = targets.putIfAbsent((
          cluster.number,
          cluster.id,
        ), () => {});
        frames[id] = ClusterReviewFrame(
          id,
          item.filename,
          cluster.reviewUnit,
          cluster.representativeRank,
        );
      }
    }
    return targets;
  }

  List<(int, String)> _bucketClusterChoices(_SpeciesBucket bucket) {
    final seen = <String>{};
    final choices = <(int, String)>[];
    for (final item in bucket.items) {
      if (item.isSequencePending) continue;
      for (final box in item.detectionBoxes) {
        final cluster = _persistedCluster(item, box);
        if (cluster == null || !cluster.isClustered || !seen.add(cluster.id)) {
          continue;
        }
        choices.add((cluster.number, cluster.id));
      }
    }
    choices.sort(
      (left, right) => left.$1 != right.$1
          ? left.$1.compareTo(right.$1)
          : left.$2.compareTo(right.$2),
    );
    return choices;
  }

  Widget? _buildClusterBatchReviewButton(
    List<(int, String)> choices, {
    required bool enabled,
  }) {
    if (choices.isEmpty) return null;
    if (choices.length == 1) {
      final choice = choices.single;
      return IconButton(
        key: ValueKey('cluster-batch-review-${choice.$2}'),
        tooltip: '按簇批量标注',
        icon: const Icon(Icons.fact_check_rounded),
        visualDensity: VisualDensity.compact,
        padding: const EdgeInsets.all(6),
        constraints: const BoxConstraints(minWidth: 36, minHeight: 36),
        onPressed: enabled
            ? () => unawaited(_reviewClusterBatch(choice.$2))
            : null,
      );
    }
    return PopupMenuButton<String>(
      key: const ValueKey('cluster-batch-review-menu'),
      tooltip: '按簇批量标注',
      icon: const Icon(Icons.fact_check_rounded),
      enabled: enabled,
      padding: EdgeInsets.zero,
      onSelected: (clusterId) => unawaited(_reviewClusterBatch(clusterId)),
      itemBuilder: (_) => [
        for (final choice in choices)
          PopupMenuItem(value: choice.$2, child: Text('批量标注簇${choice.$1}')),
      ],
    );
  }

  String _candidateObservationId(Iterable<Object?> entries) {
    for (final entry in entries) {
      if (entry is! Map) continue;
      final value = entry['observation_id'] ?? entry['observationId'];
      final id = value?.toString().trim() ?? '';
      if (id.isNotEmpty) return id;
    }
    return '';
  }

  String _effectiveClusterObservationId(
    DetectionItem item,
    DetectionBox box,
    int boxIndex,
    Map<dynamic, dynamic>? raw,
  ) {
    final direct = box.observationId?.trim() ?? '';
    if (direct.isNotEmpty) return direct;
    final fromCandidates = _candidateObservationId(box.candidates);
    if (fromCandidates.isNotEmpty) return fromCandidates;
    final rawDirect = raw?['observation_id']?.toString().trim() ?? '';
    if (rawDirect.isNotEmpty) return rawDirect;
    for (final key in const <String>['候选项', 'candidates']) {
      final candidates = raw?[key];
      if (candidates is! List) continue;
      final id = _candidateObservationId(candidates);
      if (id.isNotEmpty) return id;
    }
    return _withSynthesizedDinoV3ObservationId(
          item,
          box,
          boxIndex,
        ).observationId?.trim() ??
        '';
  }

  double? _finiteMetricValue(Object? raw) {
    final value = raw is num
        ? raw.toDouble()
        : double.tryParse(raw?.toString() ?? '');
    return value != null && value.isFinite ? value : null;
  }

  double? _clusterMetricValue(
    DetectionBox box,
    Map<dynamic, dynamic>? raw,
    List<String> keys,
  ) {
    final sources = <Map<dynamic, dynamic>>[];
    void addSource(Object? value) {
      if (value is Map) sources.add(value);
    }

    addSource(raw);
    addSource(raw?['rejection_cluster']);
    for (final candidatesKey in const <String>['候选项', 'candidates']) {
      final candidates = raw?[candidatesKey];
      if (candidates is List) {
        for (final entry in candidates) {
          addSource(entry);
        }
      }
    }
    for (final candidate in box.candidates) {
      sources.add(candidate);
    }
    for (final key in keys) {
      for (final source in sources) {
        final value = _finiteMetricValue(source[key]);
        if (value != null) return value;
      }
    }
    return null;
  }

  String _clusterTrackId(DetectionBox box, Map<dynamic, dynamic>? raw) {
    final direct = box.trackId?.trim() ?? '';
    if (direct.isNotEmpty) return direct;
    final sources = <Map<dynamic, dynamic>>[];
    void addSource(Object? value) {
      if (value is Map) sources.add(value);
    }

    addSource(raw);
    addSource(raw?['rejection_cluster']);
    for (final candidatesKey in const <String>['候选项', 'candidates']) {
      final candidates = raw?[candidatesKey];
      if (candidates is List) {
        for (final entry in candidates) {
          addSource(entry);
        }
      }
    }
    for (final candidate in box.candidates) {
      sources.add(candidate);
    }
    for (final source in sources) {
      for (final key in const <String>[
        'track_id',
        'trackId',
        'trajectory_id',
        'trajectoryId',
        'track',
      ]) {
        final value = source[key]?.toString().trim() ?? '';
        if (value.isNotEmpty) return value;
      }
    }
    return '';
  }

  Map<String, String> _clusterBurstKeys([List<DetectionItem>? files]) {
    if (widget.autoGroup) {
      return {
        for (final item in widget.items)
          item.path: _bucketCacheGroupByPath.containsKey(item.path)
              ? 'group:${_bucketCacheGroupByPath[item.path]!.signature}'
              : 'file:${item.path}',
      };
    }
    final byDirectory = <String, List<DetectionItem>>{};
    for (final item in files ?? widget.items) {
      byDirectory.putIfAbsent(File(item.path).parent.path, () => []).add(item);
    }
    final ordered = [
      for (final directoryItems in byDirectory.values)
        ..._sortValidationItems(directoryItems),
    ];
    final gapThreshold = Duration(
      seconds: widget.autoGroupGapSeconds.clamp(1, 3600).toInt(),
    );
    final burstSize = widget.autoGroupDetectBurst
        ? _inferAutoGroupBurstSize(ordered, gapThreshold)
        : widget.autoGroupBurstSize.clamp(1, 20).toInt();
    final fallback = <String, String>{};
    var current = <DetectionItem>[];
    var groupIndex = 0;
    String? groupKey;
    for (final item in ordered) {
      if (_shouldStartNewAutoGroup(
        current,
        item,
        burstSize: burstSize,
        gapThreshold: gapThreshold,
      )) {
        current = <DetectionItem>[];
        groupIndex++;
        groupKey = null;
      }
      if (groupKey == null) {
        groupKey = 'time:${File(item.path).parent.path}:$groupIndex';
      }
      fallback[item.path] = groupKey;
      current.add(item);
    }
    return fallback;
  }

  List<ClusterReviewTarget> _collectClusterReviewTargets(String clusterId) {
    final targets = <ClusterReviewTarget>[];
    final seenObservationIds = <String>{};
    _currentBuckets();
    final burstKeys = _clusterBurstKeys();
    for (final source in widget.items) {
      final item = _bucketCacheItemByPath[source.path] ?? source;
      final rawBoxes = item.detectionData['检测框'];
      for (var index = 0; index < item.detectionBoxes.length; index++) {
        final box = item.detectionBoxes[index];
        final cluster = _persistedCluster(item, box);
        if (cluster == null ||
            !cluster.isClustered ||
            cluster.id != clusterId) {
          continue;
        }
        final rawBox = findRawDinoBox(box, index, rawBoxes);
        final observationId = _effectiveClusterObservationId(
          item,
          box,
          index,
          rawBox,
        );
        if (observationId.isEmpty || !seenObservationIds.add(observationId)) {
          continue;
        }
        final reviewUnit = cluster.reviewUnit.trim();
        final burstKey = burstKeys[item.path] ?? 'file:${item.path}';
        final rawFeedback =
            rawBox?['feedback_status']?.toString().trim().toLowerCase() ?? '';
        final rawLabelSource =
            rawBox?['label_source']?.toString().trim().toLowerCase() ?? '';
        final rawFalsePositive = rawBox?['false_positive'];
        final hasFalsePositiveProtection =
            box.falsePositive.isNotEmpty ||
            rawBox?['false_positive_protected'] == true ||
            rawFalsePositive == true ||
            (rawFalsePositive is Map && rawFalsePositive.isNotEmpty) ||
            (rawFalsePositive is List && rawFalsePositive.isNotEmpty);
        final primaryCandidate = primaryDinoCandidate(box);
        final candidateRejected =
            primaryCandidate?['accepted'] == false ||
            primaryCandidate?['box_accepted'] == false ||
            primaryCandidate?['sequence_accepted'] == false;
        final candidateAccepted =
            primaryCandidate?['accepted'] == true ||
            primaryCandidate?['box_accepted'] == true ||
            primaryCandidate?['sequence_accepted'] == true;
        final rejectedBoxSpecies =
            (rawBox?['物种'] ?? rawBox?['species'] ?? box.species)
                .toString()
                .trim();
        const allowedRejectedBoxSpecies = <String>{
          '',
          'Unknown',
          'unknown',
          '拒识/Unknown',
          '拒识/unknown',
        };
        String? protectionReason;
        if (item.isSequencePending || rawBox?['sequence_pending'] == true) {
          protectionReason = '序贯识别尚未完成';
        } else if (item.validated == true || _isItemValidated(item)) {
          protectionReason = '文件已人工校验';
        } else if (item.detectionData['image_annotation'] is Map) {
          protectionReason = '整图已人工标注';
        } else if (annotationReviewFor(item) != null) {
          protectionReason = '存在标注冲突或风险';
        } else if (box.hasHumanLabel) {
          protectionReason = '已人工标注';
        } else if (rawFeedback.isNotEmpty && rawFeedback != 'unverified') {
          protectionReason = '已人工标注';
        } else if (_isManualDetection(item)) {
          protectionReason = '人工检测框';
        } else if (rawLabelSource == 'image_annotation') {
          protectionReason = '已有整图人工标注';
        } else if (hasFalsePositiveProtection) {
          protectionReason = '受误检保护';
        } else if (rawBox?['accepted'] == true ||
            (candidateAccepted && !candidateRejected)) {
          protectionReason = '模型已接纳';
        } else if (!allowedRejectedBoxSpecies.contains(rejectedBoxSpecies)) {
          protectionReason = '已有非拒识物种标签';
        }
        targets.add(
          ClusterReviewTarget(
            observationId: observationId,
            clusterId: clusterId,
            clusterNumber: cluster.number,
            item: item,
            box: box,
            reviewUnit: reviewUnit,
            representativeRank: cluster.representativeRank,
            trackId: _clusterTrackId(box, rawBox),
            burstKey: burstKey,
            centerSimilarity:
                cluster.centerSimilarity ??
                _clusterMetricValue(box, rawBox, const <String>[
                  'center_similarity',
                  'centroid_similarity',
                ]),
            membershipStrength:
                cluster.membershipStrength ??
                _clusterMetricValue(box, rawBox, const <String>[
                  'membership_strength',
                ]),
            protectionReason: protectionReason,
          ),
        );
      }
    }
    return targets;
  }

  List<String> _speciesOptionsForEdit({
    DetectionBox? box,
    bool includeCatalogCandidates = false,
  }) {
    final result = <String>[];
    final seen = <String>{};
    const excluded = <String>{
      '空',
      '未检测',
      '错误',
      '需人工校验',
      '疑似误标',
      '标注冲突',
      '噪声',
      '未定',
    };
    void add(String value) {
      final name = value.trim();
      if (name.isEmpty ||
          excluded.contains(name) ||
          name.toLowerCase() == 'empty' ||
          _isRejectedSpeciesName(name) ||
          !seen.add(name)) {
        return;
      }
      result.add(name);
    }

    for (final name in widget.speciesTypes.keys) {
      add(name);
    }
    void addBox(DetectionBox candidateBox) {
      add(candidateBox.species);
      add(candidateBox.predictedSpecies ?? '');
      for (final candidate in candidateBox.candidates) {
        add(
          (candidate['best_known_species'] ??
                  candidate['name'] ??
                  candidate['predicted_species'] ??
                  '')
              .toString(),
        );
      }
    }

    if (box != null) addBox(box);
    for (final bucket in _bucketCache) {
      if (bucket.isAnnotationReview || bucket.isFalsePositive) continue;
      for (final name in bucket.targets.species) {
        add(name);
      }
    }
    if (includeCatalogCandidates) {
      for (final item in widget.items) {
        item.detectionBoxes.forEach(addBox);
      }
    }
    for (final name in [
      ...widget.quickMarkSpecies,
      ...widget.quickMarkUsageCounts.keys,
      ...widget.quickMarkRecentHistory,
      ..._sessionQuickMarkHistory,
      ..._quickSpecies,
    ]) {
      add(name);
    }
    return result;
  }

  String _newClusterReviewOperationId() {
    _feedbackOperationSequence += 1;
    return 'cr:${DateTime.now().microsecondsSinceEpoch}-$_feedbackOperationSequence';
  }

  Future<void> _reviewClusterBatch(String clusterId) async {
    final model = widget.classificationModelPath?.trim();
    if (_marking || _interactionBlocked) return;
    final initialInput = widget.inputPath;
    final targets = _collectClusterReviewTargets(clusterId);
    if (targets.isEmpty) {
      _showSnackBar('当前目录未找到属于该簇的检测框');
      return;
    }
    final clusterNumber = targets.first.clusterNumber;
    final selection = await showDialog<ClusterBatchReviewSelection>(
      context: context,
      barrierDismissible: false,
      builder: (_) => ClusterBatchReviewDialog(
        clusterId: clusterId,
        clusterNumber: clusterNumber,
        targets: targets,
        existingSpecies: _speciesOptionsForEdit(includeCatalogCandidates: true),
        loadThumbnail: (observationId) => widget.apiClient
            .fetchDinoObservationReviewImage(observationId, context: false),
        loadContext: (observationId) => widget.apiClient
            .fetchDinoObservationReviewImage(observationId, context: true),
      ),
    );
    if (!mounted ||
        widget.inputPath != initialInput ||
        selection == null ||
        selection.observationIds.isEmpty) {
      return;
    }
    final observationIds = <String>[];
    final selectedSeen = <String>{};
    for (final id in selection.observationIds) {
      final normalized = id.trim();
      if (normalized.isNotEmpty && selectedSeen.add(normalized)) {
        observationIds.add(normalized);
      }
    }
    if (observationIds.isEmpty) return;
    final targetById = <String, ClusterReviewTarget>{
      for (final target in targets) target.observationId: target,
    };
    final validObservationIds = <String>[];
    final previousBoxes = <String, List<double>>{};
    for (final observationId in observationIds) {
      final target = targetById[observationId];
      if (target == null) continue;
      if (target.box.bbox.length < 4) {
        _showSnackBar('所选检测框坐标无效，无法提交');
        return;
      }
      validObservationIds.add(observationId);
      previousBoxes[observationId] = target.box.bbox
          .take(4)
          .map((value) => value.toDouble())
          .toList(growable: false);
    }
    if (validObservationIds.isEmpty) return;
    final operationId = _newClusterReviewOperationId();
    _setMarking(true);
    try {
      final result = await widget.apiClient.reviewDinoCluster(
        inputPath: initialInput,
        classificationModelPath: model,
        clusterId: clusterId,
        observationIds: validObservationIds,
        previousBoxes: previousBoxes,
        speciesName: selection.speciesName,
        feedbackOperationId: operationId,
      );
      if (!mounted || widget.inputPath != initialInput) return;
      final paths = result.paths;
      final saved = result.items;
      final fallbackByPath = <String, DetectionItem>{
        for (final target in targets) target.item.path: target.item,
      };
      final changed = saved.isNotEmpty
          ? saved
          : <DetectionItem>[
              for (final path in paths)
                if (fallbackByPath[path] != null) fallbackByPath[path]!,
            ];
      final recordedOperationId = result.operationId.trim().isEmpty
          ? operationId
          : result.operationId.trim();
      setState(() {
        _recordMarkHistory(
          changed,
          feedbackOperationId: recordedOperationId,
          feedbackModel: model,
          boxFeedback: true,
        );
      });
      final count = result.count;
      _showSnackBar(
        selection.markEmpty
            ? '已将 $count 个框标为空（${paths.length} 个文件），可整批撤销'
            : '已为 $count 个框赋标为“${selection.speciesName}”（${paths.length} 个文件），可整批撤销',
      );
      _publishBatchFeedback(saved, paths);
    } catch (error) {
      if (!mounted || widget.inputPath != initialInput) return;
      final message = error.toString();
      if (message.contains('已人工标注') ||
          message.contains('不属于当前簇') ||
          message.contains('状态已变更') ||
          message.contains('请刷新')) {
        _showSnackBar('$message，正在刷新最新结果');
        _refreshAfterBoxEdit(targets.map((target) => target.item.path));
      } else {
        _showSnackBar('按簇批量标注失败：$message');
      }
    } finally {
      if (mounted) _setMarking(false);
    }
  }

  Future<void> _reviewPartZoom(
    String cluster,
    List<ClusterReviewFrame> frames,
  ) async {
    final model = widget.classificationModelPath?.trim() ?? '';
    if (_marking || _interactionBlocked) return;
    final choice = await showDialog<ClusterReviewSelection>(
      context: context,
      builder: (_) => PartZoomReviewDialog(
        frames: frames,
        existingSpecies: _speciesOptionsForEdit(),
        loadImage: (id) => model.isEmpty
            ? widget.apiClient.fetchDinoObservationReviewImage(
                id,
                context: false,
              )
            : widget.apiClient.fetchDinoObservationExample(model, id),
      ),
    );
    if (!mounted || choice == null) return;
    _setMarking(true);
    try {
      final result = await widget.apiClient.labelPartZoomCluster(
        inputPath: widget.inputPath,
        model: model,
        clusterId: cluster,
        observations: choice.ids,
        confirmed: choice.confirmed,
        species: choice.species,
        operationId: _newFeedbackOperationId(),
      );
      if (!mounted) return;
      setState(() => _mergeClusterFeedbackItems(result.items));
      await widget.onRefresh();
      if (mounted) _showSnackBar('已为 ${choice.ids.length} 个目标框赋标');
    } catch (error) {
      if (mounted) _showSnackBar('按簇赋标失败：$error');
    } finally {
      if (mounted) _setMarking(false);
    }
  }

  Future<void> _confirmClusterSpecies(_SpeciesBucket bucket) async {
    if (bucket.key.contains('hdbscan::')) return;
    final model = widget.classificationModelPath?.trim() ?? '';
    final clusterId = bucket.clusterId;
    if (_marking || _interactionBlocked || model.isEmpty || clusterId == null) {
      return;
    }
    final ids = <String>{};
    final targets = <String, DetectionItem>{};
    for (final source in widget.items) {
      final item = _bucketCacheItemByPath[source.path] ?? source;
      for (final box in _confidenceFilteredBoxes(item)) {
        if (box.observationId != null &&
            _isRejectedSpeciesName(box.species) &&
            _rejectionClusters[box.observationId]?.id == clusterId) {
          ids.add(box.observationId!);
          targets[item.path] = item;
        }
      }
    }
    if (ids.isEmpty) return;
    var draft = '';
    final search = SpeciesSearchIndex(
      _speciesOptionsForEdit(),
      usageCounts: _speciesUsageCounts(),
    );
    final species = await showDialog<String>(
      context: context,
      builder: (dialogContext) => StatefulBuilder(
        builder: (context, update) => AlertDialog(
          insetPadding: const EdgeInsets.all(16),
          title: NeriDialogTitle(
            icon: Icons.school_rounded,
            title: '确认拒识簇 #${bucket.clusterNumber} 并学习',
          ),
          content: SizedBox(
            width: 420,
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Text(
                  '当前视图：${targets.length} 个文件。只更新属于此簇的检测框，同文件其他簇保持原样。\n'
                  '学习使用此簇全部已保存的独立事件特征。新物种需完成注册后参与识别。',
                ),
                const SizedBox(height: 16),
                SpeciesAutocomplete(
                  index: search,
                  autofocus: true,
                  decoration: const InputDecoration(
                    labelText: '人工确认物种',
                    hintText: '物种名、拼音或首字母',
                  ),
                  onChanged: (value) =>
                      update(() => draft = search.resolve(value) ?? ''),
                  onSubmitted: (value) {
                    if (value.trim().isNotEmpty) {
                      Navigator.of(dialogContext).pop(value.trim());
                    }
                  },
                ),
              ],
            ),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(dialogContext).pop(),
              child: const Text('取消'),
            ),
            FilledButton(
              onPressed: draft.trim().isEmpty
                  ? null
                  : () => Navigator.of(dialogContext).pop(draft.trim()),
              child: const Text('确认并学习'),
            ),
          ],
        ),
      ),
    );
    if (!mounted || species == null) return;
    final operationId = _newFeedbackOperationId();
    _setMarking(true);
    try {
      final result = await widget.apiClient.confirmDinoCluster(
        inputPath: widget.inputPath,
        classificationModelPath: model,
        clusterId: clusterId,
        observationIds: ids.toList(),
        speciesName: species,
        feedbackOperationId: operationId,
      );
      if (!mounted) return;
      setState(() {
        _mergeClusterFeedbackItems(result.items);
        _recordMarkHistory(
          targets.values,
          feedbackOperationId: result.operationId,
          feedbackModel: model,
          clusterFeedback: true,
        );
      });
      unawaited(widget.onRefresh().catchError((_) {}));
      final learning = result.learning;
      final message = learning['needs_review'] == true
          ? '特征已保存，待复核；沿用原学习结果'
          : learning['status'] == 'candidate'
          ? '新物种特征已确认，请完成物种注册后启用'
          : learning['formal'] == true
          ? '已更新分类头增量记忆，参与后续识别'
          : learning['active'] == true
          ? '特征已收集，处于临时辅助学习阶段'
          : '特征已保存，待积累更多独立事件后启用';
      _showSnackBar('$message（${result.featureEvents} 个事件）');
    } catch (error) {
      if (mounted) _showSnackBar('簇确认或学习失败：$error');
    } finally {
      _setMarking(false);
    }
  }

  String _newFeedbackOperationId() {
    _feedbackOperationSequence += 1;
    return 'feedback-${DateTime.now().microsecondsSinceEpoch}-$_feedbackOperationSequence';
  }

  void _mergeClusterFeedbackItems(List<DetectionItem> updates) {
    _currentBuckets();
    _captureSelectionContextSnapshot();
    final selectedGroupPaths = _snapshotSelectedGroupPaths();
    final authoritative = <String, DetectionItem>{..._bucketCacheItemByPath};
    for (final update in updates) {
      authoritative[update.path] =
          authoritative[update.path]?.mergeValidationUpdate(update) ?? update;
    }
    final groups = _bucketCacheGroupBySignature.values.toList()
      ..sort(
        (a, b) => _globalGroupIndexForSignature(
          a.signature,
        ).compareTo(_globalGroupIndexForSignature(b.signature)),
      );
    for (final group in groups) {
      for (var index = 0; index < group.items.length; index++) {
        group.items[index] =
            authoritative[group.items[index].path] ?? group.items[index];
      }
    }
    _groupSpeciesLabelCache.clear();
    _bucketCache = _buildBuckets(groups);
    _rebuildBucketLookups();
    _bucketCacheItemByPath = authoritative;
    _bucketCacheGroupingSignature = null;
    _pendingValidationEchoPaths.addAll(updates.map((item) => item.path));
    _reconcileBucketAndSelection(selectedGroupPaths: selectedGroupPaths);
  }

  bool _isDetectorCategoryBox(DetectionBox box) {
    final primary = primaryDinoCandidate(box);
    if (primary == null) return false;
    final source = (primary['classification_source'] ?? primary['source'])
        ?.toString()
        .trim();
    return source == 'detector_category' ||
        primary['gate_mode'] == 'detector' ||
        primary['confidence_kind'] == 'detector_confidence';
  }

  DetectionItem _mergeDinoFeedbackItem(DetectionItem authoritative) {
    _currentBuckets();
    final current =
        _bucketCacheItemByPath[authoritative.path] ??
        widget.items.firstWhere(
          (candidate) => candidate.path == authoritative.path,
          orElse: () => authoritative,
        );
    final merged = dinoValidationEffectiveItems(
      <DetectionItem>[current],
      <String, DetectionItem>{authoritative.path: authoritative},
    ).single;

    if (_bucketCacheItemByPath.containsKey(merged.path)) {
      _bucketCacheItemByPath[merged.path] = merged;
    }
    final entry = _bucketCacheGroupByPath[merged.path];
    if (entry != null) {
      final members = entry.group.items;
      final index = members.indexWhere((item) => item.path == merged.path);
      if (index >= 0) members[index] = merged;
      _groupSpeciesLabelCache.remove(entry.signature);
    }
    for (final bucket in _bucketCache) {
      for (var index = 0; index < bucket.items.length; index++) {
        if (bucket.items[index].path == merged.path) {
          bucket.items[index] = merged;
        }
      }
    }
    return merged;
  }

  Future<void> _submitDinoBoxFeedback(
    DetectionBox box,
    String action, {
    String? speciesName,
    List<double>? bbox,
    List<double>? previousBbox,
  }) async {
    if (_marking || _interactionBlocked || widget.items.isEmpty) return;
    final item = widget.items.firstWhere(
      (candidate) => candidate.path == _selectedPath,
      orElse: () => widget.items.first,
    );
    final currentItem = _bucketCacheItemByPath[item.path] ?? item;
    final feedbackBox = _authoritativeFeedbackBox(currentItem, box);
    final observationId = feedbackBox.observationId?.trim() ?? '';
    final classificationModelPath = _feedbackModelFor(feedbackBox);
    if (observationId.isEmpty) return;
    final restoreCoords = restorePreviousBbox(feedbackBox);
    if (action == 'restore') {
      if (isConfirmedEmptyImage(currentItem)) {
        _showSnackBar('整图已确认为空，请先修改整图标注');
        return;
      }
      final coords = previousBbox ?? restoreCoords;
      if (coords == null ||
          coords.length != 4 ||
          coords.any((value) => !value.isFinite)) {
        _showSnackBar('检测框坐标无效，无法恢复');
        return;
      }
    }
    final operationId = _newFeedbackOperationId();
    final requestPreviousBbox = action == 'restore'
        ? List<double>.from(previousBbox ?? restoreCoords!)
        : bbox == null
        ? null
        : List<double>.from(feedbackBox.bbox);

    _setMarking(true);
    try {
      final result = await widget.apiClient.markDinoBoxFeedback(
        inputPath: widget.inputPath,
        filePath: item.path,
        classificationModelPath: classificationModelPath,
        observationId: observationId,
        action: action,
        speciesName: speciesName,
        bbox: action == 'restore' ? null : bbox,
        previousBbox: requestPreviousBbox,
        feedbackOperationId: operationId,
      );
      if (!mounted) return;
      late DetectionItem merged;
      setState(() {
        merged = _mergeDinoFeedbackItem(result.item);
        final focus = _scoreFocus;
        if (action == 'geometry' &&
            focus?.path == merged.path &&
            focus?.editTarget?.observationId == observationId) {
          final index = merged.detectionBoxes.indexWhere(
            (b) =>
                b.observationId == observationId && isConfirmedEmptyDinoBox(b),
          );
          if (index >= 0) _scoreFocus = _boxFocus(merged, index);
        }
      });
      final recordedOperationId = result.operationId.trim().isEmpty
          ? operationId
          : result.operationId.trim();
      _recordMarkHistory(
        <DetectionItem>[merged],
        feedbackOperationId: recordedOperationId,
        feedbackModel: classificationModelPath,
        boxFeedback: true,
      );
      _publishBoxChange(merged);
      final videoLearningMessage = result.videoLearningMessage?.trim() ?? '';
      if (videoLearningMessage.isNotEmpty) {
        _showSnackBar(videoLearningMessage);
      } else if (action == 'restore') {
        _showSnackBar('已恢复为有效目标，自动排除已取消，可撤销');
      } else {
        if (action != 'geometry') {
          _showSnackBar(
            action == 'empty'
                ? '已标为空，导出时将排除此框。整图人工数量保持不变。'
                : action == 'keep'
                ? '已恢复为有效目标，自动排除已取消'
                : '已记录检测框反馈',
          );
        }
      }
    } catch (error) {
      if (!mounted) return;
      _showSnackBar('检测框反馈失败：$error');
    } finally {
      _setMarking(false);
    }
  }

  void _publishBoxChange(DetectionItem item) {
    if (widget.onItemUpdated != null) {
      _pendingValidationEchoPaths.add(item.path);
      widget.onItemUpdated!(item);
    }
    _refreshAfterBoxEdit(<String>[item.path]);
  }

  Future<void> _refreshChangedPaths(Iterable<String> paths) async {
    final changed = uniquePreviewChangedPaths(paths);
    if (changed.isEmpty) return;
    final localRefresh = widget.onRefreshChangedPaths;
    if (localRefresh != null) {
      await localRefresh(changed);
    } else {
      await widget.onRefresh();
    }
  }

  void _publishBatchFeedback(
    List<DetectionItem> saved,
    Iterable<String> paths,
  ) {
    if (saved.isNotEmpty) {
      _pendingValidationEchoPaths.addAll(saved.map((item) => item.path));
      final publish = widget.onItemsUpdated;
      if (publish != null) {
        publish(saved);
      } else {
        setState(() => _mergeClusterFeedbackItems(saved));
        for (final item in saved) {
          widget.onItemUpdated?.call(item);
        }
      }
    }
    // The saved rows take effect immediately. This later refresh only
    // reconciles other camera matches, including rules that disappeared.
    _refreshAfterBoxEdit({...paths, for (final item in saved) item.path});
  }

  // The API already returned the saved file. Recompute camera rules in the
  // background and coalesce further edits into one follow-up refresh.
  void _refreshAfterBoxEdit(Iterable<String> paths) {
    final changed = uniquePreviewChangedPaths(paths);
    if (changed.isEmpty) return;
    if (widget.onRefreshChangedPaths != null) {
      final input = widget.inputPath;
      unawaited(
        _refreshChangedPaths(changed).catchError((Object error) {
          if (mounted && input == widget.inputPath) {
            _showSnackBar('检测框已保存，刷新失败：$error');
          }
        }),
      );
      return;
    }
    _pendingBoxRefreshPaths.addAll(changed);
    if (_boxRefreshRunning) {
      _boxRefreshPending = true;
      return;
    }
    _boxRefreshRunning = true;
    unawaited(_drainBoxRefresh());
  }

  Future<void> _drainBoxRefresh() async {
    try {
      do {
        _boxRefreshPending = false;
        final paths = _pendingBoxRefreshPaths.toList(growable: false);
        _pendingBoxRefreshPaths.clear();
        final input = widget.inputPath;
        try {
          if (paths.isEmpty) {
            await widget.onRefresh();
          } else {
            await _refreshChangedPaths(paths);
          }
        } catch (error) {
          if (mounted && input == widget.inputPath) {
            _showSnackBar('检测框已保存，刷新失败：$error');
          }
        }
      } while (mounted && _boxRefreshPending);
    } finally {
      _boxRefreshRunning = false;
    }
  }

  Future<void> _showDinoBoxSpeciesDialog(DetectionBox box) async {
    if (_marking) return;
    final initialSpecies = _feedbackSpecies(box);
    if (mounted) setState(() => _pauseVideoForDialog = true);
    _OtherSpeciesDraft? draft;
    try {
      draft = await showDialog<_OtherSpeciesDraft>(
        context: context,
        builder: (context) {
          return _OtherSpeciesDialog(
            boxOnly: true,
            initialSpecies: initialSpecies,
            initialCount: '1',
            initialType: widget.speciesTypes[initialSpecies] ?? '',
            initialRemark: '',
            speciesOptions: _speciesOptionsForEdit(box: box),
            speciesTypes: _availableSpeciesTypes,
            speciesUsageCounts: _speciesUsageCounts(),
          );
        },
      );
    } finally {
      if (mounted) setState(() => _pauseVideoForDialog = false);
    }
    if (!mounted || draft == null) return;
    final speciesName = draft.speciesName.trim();
    if (speciesName.isEmpty) return;
    await _submitDinoBoxFeedback(box, 'update', speciesName: speciesName);
  }

  DetectionBoxFocus _boxFocus(DetectionItem item, int index) {
    final box = _withSynthesizedDinoV3ObservationId(
      item,
      item.detectionBoxes[index],
      index,
    );
    final editable =
        isConfirmedEmptyDinoBox(box) &&
        (box.observationId?.trim().isNotEmpty ?? false);
    return DetectionBoxFocus(item, index, editTarget: editable ? box : null);
  }

  void _locateDinoScore(DetectionItem item, int index) {
    if (index < 0 || index >= item.detectionBoxes.length) return;
    _showDetections = true;
    _selectedObservationId = null;
    _scoreFocus = _boxFocus(item, index);
    _boxViewRevision.value++;
  }

  String _restoreStatus(DetectionItem item, DetectionBox? focusedBox) {
    if (isConfirmedEmptyImage(item)) {
      return '整图已确认为空，请先修改整图标注后再逐框恢复。';
    }
    if (focusedBox == null || !isConfirmedEmptyDinoBox(focusedBox)) {
      return '点击上方标空记录定位检测框';
    }
    final number =
        focusedBox.photoBoxNumber ??
        item.detectionBoxes.indexOf(focusedBox) + 1;
    return '已定位第 $number 个框，恢复后将参与导出';
  }

  Future<void> _confirmRestoreDinoBox(
    DetectionItem item,
    DetectionBox box,
  ) async {
    if (_marking || _interactionBlocked || _selectedPath != item.path) return;
    if (!_canEditBox(box)) {
      _showSnackBar('该检测框当前不可恢复');
      return;
    }
    final previousBbox = restorePreviousBbox(box);
    if (previousBbox == null) {
      _showSnackBar('检测框坐标无效，无法恢复');
      return;
    }
    final current = _bucketCacheItemByPath[item.path] ?? item;
    if (isConfirmedEmptyImage(current)) {
      final editImage = await showDialog<bool>(
        context: context,
        builder: (dialogContext) => AlertDialog(
          key: const ValueKey('dino-restore-empty-image-dialog'),
          title: const Text('请先修改整图标注'),
          content: const Text('整图已确认为空，请先修改整图标注，再逐框恢复检测框。'),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(dialogContext).pop(false),
              child: const Text('取消'),
            ),
            FilledButton(
              onPressed: () => Navigator.of(dialogContext).pop(true),
              child: const Text('修改整图'),
            ),
          ],
        ),
      );
      if (editImage == true && mounted && _selectedPath == current.path) {
        await _markOtherSpecies();
      }
      return;
    }
    final review = annotationReviewFor(current);
    final reliableSpecies = reliableImageAnnotationSpecies(current);
    final draft = await showDialog<String>(
      context: context,
      builder: (_) => _RestoreDinoBoxDialog(
        review: review,
        boxTitle: dinoFeedbackPanelTitle(box, current.detectionBoxes),
        bboxSummary: previousBbox
            .map((value) => value.toStringAsFixed(1))
            .join(', '),
        reliableSpecies: reliableSpecies,
        search: SpeciesSearchIndex(
          _speciesOptionsForEdit(box: box),
          usageCounts: _speciesUsageCounts(),
        ),
      ),
    );
    if (!mounted || draft == null || _selectedPath != current.path) return;
    final speciesName = draft.trim();
    await _submitDinoBoxFeedback(
      box,
      'restore',
      speciesName: speciesName.isEmpty ? null : speciesName,
      previousBbox: List<double>.from(previousBbox),
    );
  }

  Widget _buildDinoFeedbackPanel(
    DetectionBox box,
    List<DetectionBox> visibleBoxes, {
    required bool busy,
    required ValueChanged<String> onFeedback,
    required VoidCallback onEditSpecies,
    bool restoreAvailable = false,
    VoidCallback? onRestore,
  }) {
    double? candidateMetric(Map<String, dynamic> map, String key) {
      final raw = map[key];
      if (raw is num) {
        final val = raw.toDouble();
        return val.isFinite ? val : null;
      }
      if (raw != null) {
        final parsed = double.tryParse(raw.toString());
        if (parsed != null && parsed.isFinite) return parsed;
      }
      return null;
    }

    final title = dinoFeedbackPanelTitle(box, visibleBoxes);
    final observationId = box.observationId?.trim() ?? '';
    final canSubmit = !busy && _canEditBox(box);
    final bboxSummary = box.bbox
        .take(4)
        .map((value) => value.toStringAsFixed(1))
        .join(', ');
    final rejectionInfo = dinoRejectionInfo(box);
    final rawDetConf = rejectionInfo.rawDetConf;
    final boxKnownScore = rejectionInfo.boxScore;
    final boxThreshold = rejectionInfo.boxThreshold;
    final seqKnownScore = rejectionInfo.sequenceScore;
    final seqThreshold = rejectionInfo.sequenceThreshold;
    final withinScore = rejectionInfo.withinScore;
    final ridgeScore = rejectionInfo.ridgeScore;
    final rawRidgeScore = rejectionInfo.rawRidgeScore;
    final primary = primaryDinoCandidate(box);
    final isC1 = primary?['inference_recipe'] == 'dual_evidence_c1';
    final isTgef = rejectionInfo.isTgefSingleGate;
    final compatibility = isTgef
        ? null
        : candidateMetric(primary ?? const {}, 'compatibility_evidence');
    final discrimination =
        rejectionInfo.discriminationEvidence ??
        candidateMetric(primary ?? const {}, 'discrimination_evidence');
    final gateLabel = isC1
        ? 'C1 门控 p×q'
        : (rejectionInfo.isExperimentSingleGate ? '实验事件门控' : '序列门控');
    final support = primary?['photo_track_support'];
    final sources = support is Map && support['files'] is List
        ? (support['files'] as List)
              .map((p) => p.toString().split(RegExp(r'[\\/]')).last)
              .join('、')
        : '';
    final candidateSummary = box.candidates
        .take(3)
        .map((candidate) {
          final name = candidate['name']?.toString().trim() ?? '';
          if (name.isEmpty) return '';
          if (isTgefCandidate(candidate)) {
            String value(String key) =>
                candidateMetric(candidate, key)?.toStringAsFixed(3) ?? '—';
            final checks = [
              if (candidate['screened_accepted'] is bool)
                '分层核验${candidate['screened_accepted'] == true ? '通过' : '未通过'}',
              if (candidate['local_accepted'] is bool)
                '本地核验${candidate['local_accepted'] == true ? '通过' : '未通过'}',
            ];
            return '$name TGEF ${value('known_score')} '
                '(阈值 ${value('threshold')}) · '
                'T ${value('trust_score')} · '
                '近邻 ${value('top3_cosine')} · '
                'q ${value('discrimination_evidence')}'
                '${checks.isEmpty ? '' : ' · ${checks.join(' · ')}'}';
          }
          if (candidate['source'] == 'local_learning' &&
              candidate['assistive_match'] == true) {
            final similarity = candidateMetric(candidate, 'similarity');
            final count = candidate['support_count'];
            final value = similarity == null
                ? ''
                : '，相似度 ${similarity.toStringAsFixed(2)}';
            final support = count is int ? '，$count 条样本' : '';
            return '本地候选 $name$value$support';
          }
          final ridge = candidateMetric(candidate, 'ridge_score');
          if (ridge != null &&
              candidate['conf'] == null &&
              candidate['confidence'] == null &&
              candidate['score'] == null) {
            return '$name ${isC1 || isTgef ? 'logit' : 'Ridge'} ${ridge.toStringAsFixed(3)}';
          }
          final confidence = candidateConfidence(candidate);
          return '$name ${(confidence * 100).toStringAsFixed(1)}%';
        })
        .where((value) => value.isNotEmpty)
        .join(' / ');
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final compactShape = RoundedRectangleBorder(
      borderRadius: BorderRadius.circular(6),
    );
    ButtonStyle feedbackButtonStyle({bool prominent = false}) {
      return OutlinedButton.styleFrom(
        minimumSize: const Size(48, 48),
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
        shape: prominent ? const StadiumBorder() : compactShape,
        backgroundColor: prominent
            ? scheme.primaryContainer
            : Colors.transparent,
        foregroundColor: prominent
            ? scheme.onPrimaryContainer
            : scheme.onSurface,
        disabledBackgroundColor: prominent
            ? scheme.surfaceContainerHighest.withValues(alpha: 0.45)
            : Colors.transparent,
        disabledForegroundColor: scheme.onSurface.withValues(alpha: 0.38),
        side: prominent
            ? BorderSide.none
            : BorderSide(color: scheme.outlineVariant),
      );
    }

    return _ValidationPanel(
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text(
              title,
              style: theme.textTheme.titleSmall?.copyWith(
                fontWeight: FontWeight.w700,
              ),
            ),
            const SizedBox(height: 8),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: [
                OutlinedButton(
                  style: feedbackButtonStyle(prominent: true),
                  onPressed: canSubmit ? () => onFeedback('correct') : null,
                  child: const Text('正确'),
                ),
                OutlinedButton(
                  style: feedbackButtonStyle(),
                  onPressed: canSubmit ? onEditSpecies : null,
                  child: const Text('修改物种'),
                ),
                if (restoreAvailable)
                  OutlinedButton(
                    key: const ValueKey('restore-dino-box-from-details'),
                    style: feedbackButtonStyle(),
                    onPressed: canSubmit && onRestore != null
                        ? onRestore
                        : null,
                    child: const Text('恢复为有效目标'),
                  ),
                OutlinedButton(
                  style: feedbackButtonStyle(),
                  onPressed: canSubmit ? () => onFeedback('empty') : null,
                  child: const Text('空 / 误检'),
                ),
                OutlinedButton(
                  style: feedbackButtonStyle(),
                  onPressed: canSubmit ? () => onFeedback('unverified') : null,
                  child: const Text('不参与学习'),
                ),
              ],
            ),
            const SizedBox(height: 8),
            Container(
              key: const ValueKey('detection-box-details'),
              padding: const EdgeInsets.all(8),
              decoration: BoxDecoration(
                color: scheme.surfaceContainer,
                borderRadius: BorderRadius.circular(6),
              ),
              child: Wrap(
                spacing: 16,
                runSpacing: 6,
                children: [
                  Text(
                    '物种：${box.species.trim().isEmpty ? 'Unknown' : box.species.trim()}',
                  ),
                  if (box.confidence != null && !isTgef)
                    Text(
                      '${dinoConfidenceLabel(box)}：${box.confidence!.toStringAsFixed(3)}',
                    ),
                  if (rawDetConf != null)
                    Text('检测置信度：${rawDetConf.toStringAsFixed(3)}'),
                  if (isTgef && rejectionInfo.tgefScore != null)
                    Text(
                      rejectionInfo.tgefThreshold != null
                          ? 'TGEF 分数：${rejectionInfo.tgefScore!.toStringAsFixed(3)} (阈值 ${rejectionInfo.tgefThreshold!.toStringAsFixed(3)}${rejectionInfo.tgefPassed == null ? '' : ' · ${rejectionInfo.tgefPassed! ? '通过' : '未通过'}'})'
                          : 'TGEF 分数：${rejectionInfo.tgefScore!.toStringAsFixed(3)}',
                    ),
                  if (isTgef && rejectionInfo.trustScore != null)
                    Text(
                      '类别距离比 T：${rejectionInfo.trustScore!.toStringAsFixed(3)}',
                    ),
                  if (isTgef && rejectionInfo.top3Cosine != null)
                    Text(
                      '前三近邻平均余弦：${rejectionInfo.top3Cosine!.toStringAsFixed(3)}',
                    ),
                  if (isTgef && rejectionInfo.discriminationEvidence != null)
                    Text(
                      '最大分类概率 q：${rejectionInfo.discriminationEvidence!.toStringAsFixed(3)}',
                    ),
                  if (!isTgef &&
                      boxKnownScore != null &&
                      !rejectionInfo.isExperimentSingleGate)
                    Text(
                      boxThreshold != null
                          ? '单框门控：${boxKnownScore.toStringAsFixed(3)} (阈值 ${boxThreshold.toStringAsFixed(3)})'
                          : '单框门控：${boxKnownScore.toStringAsFixed(3)}',
                    ),
                  if (!isTgef && seqKnownScore != null)
                    Text(
                      seqThreshold != null
                          ? '$gateLabel：${seqKnownScore.toStringAsFixed(3)} (阈值 ${seqThreshold.toStringAsFixed(3)})'
                          : '$gateLabel：${seqKnownScore.toStringAsFixed(3)}',
                    ),
                  if (rejectionInfo.isLegacySingleGate &&
                      rejectionInfo.legacyScore != null)
                    Text(
                      rejectionInfo.legacyThreshold != null
                          ? '旧版门控：${rejectionInfo.legacyScore!.toStringAsFixed(3)} (阈值 ${rejectionInfo.legacyThreshold!.toStringAsFixed(3)})'
                          : '旧版门控：${rejectionInfo.legacyScore!.toStringAsFixed(3)}',
                    ),
                  if (rejectionInfo.hasInconsistentRecord)
                    Text(
                      '拒识记录不一致，建议重新识别',
                      style: TextStyle(
                        color: Theme.of(context).colorScheme.error,
                      ),
                    ),
                  if (!isTgef && compatibility != null)
                    Text('已知库相容性 p：${compatibility.toStringAsFixed(3)}'),
                  if (!isTgef && discrimination != null)
                    Text('分类证据 q：${discrimination.toStringAsFixed(3)}'),
                  if (!isC1 && !isTgef && withinScore != null)
                    Text('Within分数：${withinScore.toStringAsFixed(3)}'),
                  if (!isC1 && !isTgef && ridgeScore != null)
                    Text(
                      rejectionInfo.isExperimentSingleGate
                          ? '融合分类分数：${ridgeScore.toStringAsFixed(3)}'
                          : rawRidgeScore != null &&
                                (rawRidgeScore - ridgeScore).abs() > 1e-4
                          ? 'Ridge分数：${ridgeScore.toStringAsFixed(3)} (单框 ${rawRidgeScore.toStringAsFixed(3)})'
                          : 'Ridge分数：${ridgeScore.toStringAsFixed(3)}',
                    ),
                  if (bboxSummary.isNotEmpty) Text('边界框：$bboxSummary'),
                  if (box.frameIndex != null) Text('帧：${box.frameIndex}'),
                  if (box.timestamp != null)
                    Text('时间：${box.timestamp!.toStringAsFixed(3)} s'),
                  if ((box.trackId?.trim() ?? '').isNotEmpty)
                    Text('Track：${box.trackId!.trim()}'),
                  if ((box.predictedSpecies?.trim() ?? '').isNotEmpty)
                    Text('模型预测：${box.predictedSpecies!.trim()}'),
                ],
              ),
            ),
            if (sources.isNotEmpty) ...[
              Text('关联连拍：$sources'),
              if (support['review_recommended'] == true)
                Text(
                  '前序照片判为 ${(support['photo_species'] as List).join('、')}，与视频结果有分歧，请复核。',
                ),
            ],
            if (candidateSummary.isNotEmpty) ...[
              const SizedBox(height: 6),
              Text('候选：$candidateSummary'),
            ],
            if (observationId.isEmpty) ...[
              const SizedBox(height: 6),
              Text(
                '该检测框缺少检测框标识：可查看检测详情，但不能提交学习反馈。',
                style: TextStyle(
                  fontSize: 12,
                  color: Theme.of(context).colorScheme.onSurfaceVariant,
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildRightActions(DetectionItem item) {
    final pending = _pendingItemPath == item.path;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Expanded(
          child: QuickMarkPanel(
            species: _quickMarkSpecies(item),
            quantities: _quantityOptions,
            pendingSpecies: pending ? _pendingSpeciesNames : const [],
            pendingQuantities: pending ? _pendingQuantities : const [],
            enabled: !_marking,
            onCorrect: () => _markSelected('correct'),
            onEmpty: () => _markSelected('empty'),
            onOther: _markOtherSpecies,
            onSpecies: _markQuickSpecies,
            onQuantity: _markQuantity,
            undoTooltip: _undoTooltip,
            onUndo: _markHistory.isEmpty ? null : _undoRecentMarks,
          ),
        ),
        const SizedBox(height: 10),
        _buildExportControls(),
      ],
    );
  }

  Widget _buildResultPanel(
    DetectionItem item,
    List<DetectionBox> visibleBoxes,
  ) {
    final summary = _summaryFor(item, visibleBoxes);
    final confidenceLabel = widget.useCombinedConfidence ? '综合置信度' : '置信度';
    final summaryText =
        '物种: ${summary.species}  |  数量: ${summary.count}  |  类型: ${summary.type}  |  $confidenceLabel: ${summary.confidence}';
    final dino =
        isDinoItem(item) ||
        widget.classificationModelPath?.endsWith('.neri.json') == true;
    if (dino) {
      return ValueListenableBuilder<int>(
        valueListenable: _boxViewRevision,
        builder: (context, _, child) {
          final review = annotationReviewFor(item);
          final focus = _scoreFocus != null && _scoreFocus!.matches(item)
              ? _scoreFocus
              : null;
          final focusedBox = focus?.editTarget ?? focus?.box;
          final focusedRestorable =
              focusedBox != null && isConfirmedEmptyDinoBox(focusedBox);
          final emptyImage = isConfirmedEmptyImage(item);
          final hasEmptyBox =
              focusedRestorable ||
              item.detectionBoxes.any(isConfirmedEmptyDinoBox);
          final showReviewNotice = review != null || hasEmptyBox;
          String? actionLabel;
          VoidCallback? onAction;
          Key? actionKey;
          var actionIcon = Icons.restore_rounded;
          if (hasEmptyBox && !emptyImage) {
            actionLabel = '确认恢复此框';
            if (focusedRestorable) {
              actionKey = const ValueKey('confirm-restore-focused-box');
              if (_canEditBox(focusedBox) &&
                  restorePreviousBbox(focusedBox) != null) {
                onAction = () =>
                    unawaited(_confirmRestoreDinoBox(item, focusedBox));
              }
            }
          } else if (emptyImage && showReviewNotice) {
            actionLabel = '先修改整图';
            actionKey = const ValueKey('edit-empty-image-from-review');
            actionIcon = Icons.edit_note_rounded;
            onAction = _marking || _interactionBlocked
                ? null
                : () => unawaited(_markOtherSpecies());
          }
          return WorkspaceResultPanel(
            item: item,
            summary: summaryText,
            showDetections: _showDetections,
            onShowDetectionsChanged: (value) {
              _showDetections = value;
              if (!value) _scoreFocus = null;
              _boxViewRevision.value++;
            },
            confidence: null,
            locatedIndex: focus?.index,
            onLocate: (index) => _locateDinoScore(item, index),
            restoreSupported: true,
            reviewBanner: showReviewNotice
                ? AnnotationReviewBanner(
                    review: review,
                    title: review == null ? '人工标空框' : null,
                    status: hasEmptyBox || emptyImage
                        ? _restoreStatus(item, focusedBox)
                        : null,
                    actionLabel: actionLabel,
                    onAction: onAction,
                    actionKey: actionKey,
                    actionIcon: actionIcon,
                  )
                : null,
          );
        },
      );
    }
    final speciesOptions = detectionSpeciesOptions(
      item,
      globalOption: _globalSpecies,
    );
    final selectedSpecies = speciesOptions.contains(_selectedSpeciesFilter)
        ? _selectedSpeciesFilter
        : _globalSpecies;
    return WorkspaceResultPanel(
      item: item,
      summary: summaryText,
      showDetections: _showDetections,
      onShowDetectionsChanged: (value) {
        setState(() => _showDetections = value);
        _boxViewRevision.value++;
      },
      confidence: WorkspaceConfidenceControls(
        speciesOptions: speciesOptions,
        selectedSpecies: selectedSpecies,
        globalOption: _globalSpecies,
        onSpeciesChanged: (value) =>
            setState(() => _selectedSpeciesFilter = value),
        value: _confidenceFor(selectedSpecies),
        onChanged: (value) =>
            setState(() => _savedConfidenceSettings[selectedSpecies] = value),
      ),
    );
  }

  Widget _buildExportControls() {
    final label = switch (normalizeExportFormatMode(widget.exportFormatMode)) {
      'csv' => '导出为csv',
      'excel' => '导出为excel',
      _ => '导出',
    };
    return SizedBox(
      width: double.infinity,
      height: 64,
      child: Tooltip(
        message: label,
        excludeFromSemantics: true,
        child: FilledButton.icon(
          onPressed: _exporting ? null : _exportData,
          style: FilledButton.styleFrom(
            padding: const EdgeInsets.symmetric(horizontal: 12),
            textStyle: Theme.of(context).textTheme.titleMedium,
          ),
          icon: _exporting
              ? const SizedBox.square(
                  dimension: 18,
                  child: CircularProgressIndicator(strokeWidth: 2),
                )
              : const Icon(Icons.ios_share_rounded),
          label: Text(label, maxLines: 1, overflow: TextOverflow.ellipsis),
        ),
      ),
    );
  }

  void _selectItem(DetectionItem item) {
    setState(() {
      _selectedPath = item.path;
      _activeList = _ValidationListFocus.photos;
      _selectedPaths
        ..clear()
        ..add(item.path);
      _selectionAnchorPath = item.path;
      _setSelectedGroupFromItem(item);
      _resetPendingMark();
    });
    unawaited(widget.onLoadMetadata(item));
  }

  void _selectItemWithKeyboard(
    DetectionItem item,
    List<DetectionItem> visibleItems, {
    _ValidationFileRow? row,
  }) {
    final targetItem = row != null && row.isGroupHeader ? row.item : item;
    // Focus can change while a modifier is held, so the page may never have
    // received its key-down event. Read the current keyboard state on click.
    _selectionModifiers.synchronize(
      HardwareKeyboard.instance.logicalKeysPressed,
    );
    final rangeSelection = _selectionModifiers.rangeSelection;
    final toggleSelection = _selectionModifiers.toggleSelection;

    if (toggleSelection && !rangeSelection) {
      _toggleItemSelection(targetItem, row: row);
      return;
    }

    setState(() {
      _selectedPath = targetItem.path;
      _activeList = _ValidationListFocus.photos;
      if (rangeSelection && _selectionAnchorPath != null) {
        _selectedPaths
          ..clear()
          ..addAll(_rangeSelectionPaths(visibleItems, targetItem.path));
      } else {
        _selectedPaths
          ..clear()
          ..add(targetItem.path);
        _selectionAnchorPath = targetItem.path;
      }
      if (row == null) {
        _setSelectedGroupFromItem(targetItem);
      } else {
        _setSelectedGroupFromRow(row);
      }
      _resetPendingMark();
    });
    unawaited(widget.onLoadMetadata(targetItem));
  }

  void _toggleItemSelection(DetectionItem item, {_ValidationFileRow? row}) {
    final targetItem = row != null && row.isGroupHeader ? row.item : item;
    var activeItem = targetItem;
    setState(() {
      _activeList = _ValidationListFocus.photos;
      if (_selectedPaths.contains(targetItem.path) &&
          _selectedPaths.length > 1) {
        _selectedPaths.remove(targetItem.path);
        activeItem = _itemByPath(_selectedPaths.last)!;
      } else {
        _selectedPaths.add(targetItem.path);
      }
      _selectedPath = activeItem.path;
      _selectionAnchorPath = targetItem.path;
      _setSelectedGroupFromItem(activeItem);
      _resetPendingMark();
    });
    unawaited(widget.onLoadMetadata(activeItem));
  }

  Iterable<String> _rangeSelectionPaths(
    List<DetectionItem> visibleItems,
    String targetPath,
  ) sync* {
    final anchorIndex = visibleItems.indexWhere(
      (item) => item.path == _selectionAnchorPath,
    );
    final targetIndex = visibleItems.indexWhere(
      (item) => item.path == targetPath,
    );
    if (anchorIndex < 0 || targetIndex < 0) {
      yield targetPath;
      return;
    }
    final start = anchorIndex < targetIndex ? anchorIndex : targetIndex;
    final end = anchorIndex < targetIndex ? targetIndex : anchorIndex;
    for (var index = start; index <= end; index++) {
      yield visibleItems[index].path;
    }
  }

  List<DetectionItem> _selectedItemsIn(List<DetectionItem> visibleItems) {
    final selected = visibleItems
        .where((item) => _selectedPaths.contains(item.path))
        .toList();
    if (selected.isNotEmpty) return selected;
    final fallback = _selectedItem(visibleItems);
    return <DetectionItem>[fallback];
  }

  List<DetectionItem> _groupAwareSelectedItems(
    _ValidationFileRow row,
    List<DetectionItem> visibleItems,
  ) {
    if (row.isGroupHeader && row.groupExpanded) {
      return row.group.items;
    }

    final baseItems = _selectedPaths.contains(row.item.path)
        ? _selectedItemsIn(visibleItems)
        : <DetectionItem>[row.item];
    if (row.isGroupHeader || _useCollapsedGroups) {
      return _expandCollapsedGroupTargets(baseItems);
    }
    return baseItems;
  }

  void _prepareBatchContextMenu(_ValidationFileRow row) {
    if (row.isGroupHeader) {
      final groupHasSelection = row.group.items.any(
        (item) => _selectedPaths.contains(item.path),
      );
      final activeItemInGroup =
          _selectedPath != null &&
          row.group.items.any((item) => item.path == _selectedPath);
      DetectionItem? itemToLoad;
      setState(() {
        _activeList = _ValidationListFocus.photos;
        _setSelectedGroupFromRow(row);
        if (!groupHasSelection) {
          _selectedPaths
            ..clear()
            ..add(row.item.path);
          _selectionAnchorPath = row.item.path;
        }
        if (!activeItemInGroup) {
          _selectedPath = row.item.path;
          itemToLoad = row.item;
        }
        _resetPendingMark();
      });
      if (itemToLoad != null) {
        unawaited(widget.onLoadMetadata(itemToLoad!));
      }
      return;
    }

    if (!_selectedPaths.contains(row.item.path)) {
      _selectItem(row.item);
      return;
    }

    setState(() {
      _activeList = _ValidationListFocus.photos;
      _setSelectedGroupFromRow(row);
    });
  }

  List<Widget> _buildBatchMenuChildren(
    _ValidationFileRow row,
    List<DetectionItem> visibleItems,
  ) {
    final selectedItems = _groupAwareSelectedItems(row, visibleItems);
    final groupContext = _groupContextForItem(row.item);
    _ValidationGroupContext? groupToggleContext;
    if (_useCollapsedGroups &&
        groupContext != null &&
        groupContext.group.items.length > 1) {
      groupToggleContext = groupContext;
    }
    final count = selectedItems.length;
    return [
      if (groupToggleContext != null) ...[
        MenuItemButton(
          leadingIcon: Icon(
            groupToggleContext.expanded
                ? Icons.expand_less_rounded
                : Icons.expand_more_rounded,
          ),
          onPressed: () => _toggleGroupExpansion(groupToggleContext!),
          child: Text(groupToggleContext.expanded ? '折叠分组' : '展开分组'),
        ),
        _validationMenuDivider,
      ],
      MenuItemButton(
        leadingIcon: const Icon(Icons.check_circle_rounded),
        onPressed: _marking
            ? null
            : () => unawaited(_markBatch(selectedItems, 'correct')),
        child: _BatchMenuItem(label: '批量标记为正确', count: count),
      ),
      MenuItemButton(
        leadingIcon: const Icon(Icons.edit_note_rounded),
        onPressed: _marking
            ? null
            : () => unawaited(_markOtherSpecies(itemsOverride: selectedItems)),
        child: _BatchMenuItem(label: '批量标记为其他', count: count),
      ),
      MenuItemButton(
        leadingIcon: const Icon(Icons.hide_image_rounded),
        onPressed: _marking
            ? null
            : () => unawaited(_markBatch(selectedItems, 'empty')),
        child: _BatchMenuItem(label: '批量标记为空', count: count),
      ),
      _validationMenuDivider,
      MenuItemButton(
        leadingIcon: const Icon(Icons.auto_fix_high_rounded),
        onPressed: _marking
            ? null
            : () => unawaited(_redetectBatch(selectedItems)),
        child: _BatchMenuItem(label: '批量重新检测', count: count),
      ),
    ];
  }

  IconData _fileIcon(DetectionItem item) {
    return _isImage(item) ? Icons.image_rounded : Icons.movie_rounded;
  }

  bool _isImage(DetectionItem item) {
    return _validationImageTypes.contains(item.fileType.toLowerCase());
  }

  bool _isFavoritePhoto(DetectionItem item) {
    return (_isImage(item) || _isVideo(item)) &&
        widget.favoritePhotoPaths.any((path) => path.trim() == item.path);
  }

  Future<void> _toggleFavoritePhoto(DetectionItem item) async {
    if (!_isImage(item) && !_isVideo(item)) return;

    final favorites = <String>[];
    final seen = <String>{};
    for (final path in widget.favoritePhotoPaths) {
      final trimmed = path.trim();
      if (trimmed.isEmpty || !seen.add(trimmed)) continue;
      favorites.add(trimmed);
    }

    final isFavorite = favorites.remove(item.path);
    if (!isFavorite) {
      favorites.add(item.path);
    }

    try {
      await widget.onFavoritePhotoPathsChanged(favorites);
      if (!mounted) return;
      final mediaLabel = _isVideo(item) ? '视频' : '照片';
      _showSnackBar(isFavorite ? '已取消收藏$mediaLabel' : '已收藏$mediaLabel');
    } catch (error) {
      if (!mounted) return;
      _showSnackBar('更新收藏失败：$error');
    }
  }

  DetectionItem _selectedItem(List<DetectionItem> visibleItems) {
    if (visibleItems.isEmpty) {
      if (widget.items.isEmpty) {
        throw StateError('No validation item is available.');
      }
      return widget.items.first;
    }
    return visibleItems.firstWhere(
      (item) => item.path == _selectedPath,
      orElse: () => visibleItems.first,
    );
  }

  List<DetectionItem> _visibleItems(List<_SpeciesBucket> buckets) {
    if (buckets.isEmpty) return const [];
    if (_selectedBucketKey == null) return widget.items;
    final bucket = _selectedBucketFrom(buckets);
    if (!_useCollapsedGroups) return bucket.items;

    final visibleItems = <DetectionItem>[];
    for (final group in bucket.groups) {
      if (group.items.isEmpty) continue;
      final signature = _groupSignature(group);
      if (_expandedGroupSignatures.contains(signature)) {
        visibleItems.addAll(group.items);
      } else {
        visibleItems.add(_preferredGroupItem(group));
      }
    }
    return visibleItems;
  }

  _SpeciesBucket _selectedBucketFrom(List<_SpeciesBucket> buckets) {
    return buckets.firstWhere(
      (bucket) => bucket.key == _selectedBucketKey,
      orElse: () => buckets.isEmpty ? _SpeciesBucket.empty() : buckets.first,
    );
  }

  _ValidationGroupIndexEntry? _groupIndexEntryForPath(
    String? path, {
    List<_SpeciesBucket>? buckets,
  }) {
    if (path == null) return null;
    if (buckets == null ||
        identical(buckets, _bucketCache) ||
        identical(buckets, _viewBuckets)) {
      return _bucketCacheGroupByPath[path];
    }
    for (final bucket in buckets) {
      for (var index = 0; index < bucket.groups.length; index++) {
        final group = bucket.groups[index];
        final signature = _groupSignature(group);
        for (final item in group.items) {
          if (item.path == path) {
            return _ValidationGroupIndexEntry(
              index: _globalGroupIndexForSignature(signature, fallback: index),
              group: group,
              signature: signature,
            );
          }
        }
      }
    }
    return null;
  }

  _ValidationGroupContext? _groupContextForItem(
    DetectionItem item, {
    List<_SpeciesBucket>? buckets,
  }) {
    if (!widget.autoGroup) return null;
    final entry = _groupIndexEntryForPath(
      item.path,
      buckets: buckets ?? _currentBuckets(),
    );
    if (entry == null) return null;
    return _ValidationGroupContext(
      index: entry.index,
      group: entry.group,
      signature: entry.signature,
      expanded: _expandedGroupSignatures.contains(entry.signature),
    );
  }

  bool _isCollapsedGroupRow(
    DetectionItem item,
    _ValidationGroupContext? groupContext,
  ) {
    return _useCollapsedGroups &&
        groupContext != null &&
        !groupContext.expanded &&
        groupContext.group.items.length > 1 &&
        groupContext.group.items.any(
          (candidate) => candidate.path == item.path,
        );
  }

  List<DetectionItem> _expandCollapsedGroupTargets(
    Iterable<DetectionItem> items,
  ) {
    if (!_useCollapsedGroups) return items.toList();
    final selectedByPath = <String, DetectionItem>{};
    for (final item in items) {
      final groupContext = _groupContextForItem(item);
      final useWholeGroup = _isCollapsedGroupRow(item, groupContext);
      final targets = useWholeGroup && groupContext != null
          ? groupContext.group.items
          : <DetectionItem>[item];
      for (final target in targets) {
        selectedByPath[target.path] = target;
      }
    }
    return selectedByPath.values.toList();
  }

  List<DetectionItem> _selectedActionTargets(DetectionItem item) {
    final visibleItems = _visibleItems(_currentBuckets());
    final baseItems = _selectedPaths.contains(item.path)
        ? _selectedItemsIn(visibleItems)
        : <DetectionItem>[item];
    return _expandCollapsedGroupTargets(baseItems);
  }

  String? _groupSignatureForPath(
    String? path, {
    List<_SpeciesBucket>? buckets,
  }) {
    if (!_useCollapsedGroups || path == null) return null;
    return _groupIndexEntryForPath(
      path,
      buckets: buckets ?? _currentBuckets(),
    )?.signature;
  }

  void _setSelectedGroupFromPath(
    String? path, {
    List<_SpeciesBucket>? buckets,
  }) {
    _selectedGroupSignature = _groupSignatureForPath(path, buckets: buckets);
  }

  void _setSelectedGroupFromItem(DetectionItem item) {
    _setSelectedGroupFromPath(item.path);
  }

  void _setSelectedGroupFromRow(_ValidationFileRow row) {
    _selectedGroupSignature = _useCollapsedGroups ? row.group.signature : null;
  }

  void _toggleGroupExpansionForRow(_ValidationFileRow row) {
    if (!row.isGroupHeader) return;
    _toggleGroupExpansion(
      _ValidationGroupContext(
        index: row.groupIndex,
        group: row.group,
        signature: row.group.signature,
        expanded: row.groupExpanded,
      ),
    );
  }

  void _toggleGroupExpansion(_ValidationGroupContext groupContext) {
    DetectionItem? nextItemToLoad;
    final groupPaths = groupContext.group.items
        .map((item) => item.path)
        .toSet();
    final representative = _preferredGroupItem(groupContext.group);

    setState(() {
      if (groupContext.expanded) {
        _expandedGroupSignatures.remove(groupContext.signature);
        if (_selectedPath != null && groupPaths.contains(_selectedPath)) {
          _selectedPath = representative.path;
          _selectedPaths
            ..clear()
            ..add(representative.path);
          _selectionAnchorPath = representative.path;
          _selectedGroupSignature = groupContext.signature;
          nextItemToLoad = representative;
        }
      } else {
        _expandedGroupSignatures.add(groupContext.signature);
        _selectedPath = representative.path;
        _selectedGroupSignature = groupContext.signature;
        _selectedPaths
          ..clear()
          ..add(representative.path);
        _selectionAnchorPath = representative.path;
        nextItemToLoad = representative;
      }
      _activeList = _ValidationListFocus.photos;
      _resetPendingMark();
    });

    if (nextItemToLoad != null) {
      unawaited(widget.onLoadMetadata(nextItemToLoad!));
    }
  }

  RejectionCluster? _persistedCluster(DetectionItem item, DetectionBox box) {
    var data = box.rejectionCluster;
    if (data.isEmpty) {
      var boxIndex = item.detectionBoxes.indexWhere(
        (candidate) => identical(candidate, box),
      );
      if (boxIndex < 0) {
        final observationId = box.observationId?.trim() ?? '';
        if (observationId.isNotEmpty) {
          boxIndex = item.detectionBoxes.indexWhere(
            (candidate) => candidate.observationId?.trim() == observationId,
          );
        }
      }
      final raw = findRawDinoBox(box, boxIndex, item.detectionData['检测框']);
      final saved = raw?['rejection_cluster'];
      if (saved is Map) data = Map<String, dynamic>.from(saved);
    }
    return data.isEmpty ? null : RejectionCluster.fromJson(data);
  }

  bool _usesDinoClusterGrouping(_ValidationMediaGroup group) => group.items.any(
    (item) => _confidenceFilteredBoxes(
      item,
    ).any((box) => isDinoDecision(box) && _isRejectedSpeciesName(box.species)),
  );

  List<(String, String, int?)> _dinoItemBucketLabels(DetectionItem item) {
    final labels = <String, (String, String, int?)>{};
    final known = <String>{};
    for (final box in _confidenceFilteredBoxes(item)) {
      if (!_isRejectedSpeciesName(box.species)) {
        if (!_isFallbackSpecies(box.species)) known.add(box.species);
        continue;
      }
      final cluster = _persistedCluster(item, box);
      final (String, String, int?) label;
      if (item.isSequencePending) {
        label = ('hdbscan::pending', '拒识（待聚类）', null);
      } else if (cluster == null) {
        label = ('hdbscan::unassigned', '拒识（未聚类）', null);
      } else if (cluster.isFailed) {
        label = ('hdbscan::failed', '拒识（聚类失败）', null);
      } else if (cluster.isClustered) {
        label = (
          'hdbscan::${cluster.id}',
          '拒识（簇${cluster.number}）',
          cluster.number,
        );
      } else {
        label = ('hdbscan::noise', '噪声', null);
      }
      labels[label.$1] = label;
    }
    if (known.isNotEmpty) {
      final names = known.toList()..sort();
      final name = names.join('、');
      labels[name] = (name, name, null);
    }
    if (labels.isEmpty) {
      final name = _primarySpeciesAfterConfidenceFilter(item);
      labels[name] = (name, name, null);
    }
    return labels.values.toList();
  }

  String _rejectionGroupingSignature(
    DetectionItem item,
  ) => _confidenceFilteredBoxes(item)
      .where(isDinoDecision)
      .map((box) {
        final cluster = _persistedCluster(item, box);
        return '${box.observationId}:${box.species}:${cluster?.id}:${cluster?.status}:${item.isSequencePending}';
      })
      .join('|');

  String? _clusterObservationForItem(
    DetectionItem item,
    List<DetectionBox> boxes,
  ) {
    final bucket = _bucketCache
        .where((b) => b.key == _selectedBucketKey)
        .firstOrNull;
    if (bucket == null ||
        !bucket.key.contains('hdbscan::') ||
        bucket.clusterId == null) {
      return _selectedObservationId;
    }
    final members = boxes
        .where(
          (box) =>
              _isRejectedSpeciesName(box.species) &&
              _persistedCluster(item, box)?.id == bucket.clusterId,
        )
        .toList();
    if (members.any((box) => box.observationId == _selectedObservationId)) {
      return _selectedObservationId;
    }
    return members.firstOrNull?.observationId;
  }

  List<_ValidationMediaGroup> _buildValidationGroups(
    List<DetectionItem> items,
  ) {
    if (widget.autoGroup) return _buildAutoGroups(items);
    _notifyAutoGroupInferredBurstSize(null);
    return [
      for (final item in _sortValidationItems(items))
        _ValidationMediaGroup(<DetectionItem>[item]),
    ];
  }

  List<_BucketLabel> _clusterBucketLabels(
    _ValidationMediaGroup group,
    String rawSpecies,
  ) {
    if (_usesDinoClusterGrouping(group)) {
      final labels = <String, (String, String, int?)>{};
      for (final item in group.items) {
        if (_isSkippedUnrecognizedVideo(item)) continue;
        for (final label in _dinoItemBucketLabels(item)) {
          if (widget.autoGroup && !label.$1.startsWith('hdbscan::')) {
            // A photo can contribute "人员" while another contributes
            // "人员、家羊". Canonicalize individual names before building
            // both the bucket identity and title.
            for (final name in _splitGroupSpeciesNames(label.$2)) {
              labels[name] = (name, name, null);
            }
          } else {
            labels[label.$1] = label;
          }
        }
      }
      // Without burst grouping, a Part-Zoom photo can still contain several targets.
      final mixedPartZoomPhoto =
          labels.length > 1 &&
          group.items.any(
            (item) => _confidenceFilteredBoxes(item).any(
              (box) =>
                  _isRejectedSpeciesName(box.species) &&
                  (_persistedCluster(item, box)?.reviewUnit.isNotEmpty ??
                      false),
            ),
          );
      if (widget.autoGroup || mixedPartZoomPhoto) {
        if (labels.length > 1) {
          labels.removeWhere(
            (key, value) =>
                value.$2 == '空' || value.$2.toLowerCase() == 'empty',
          );
        }
        final ordered = labels.values.toList()
          ..sort((a, b) {
            final aKnown = !a.$1.startsWith('hdbscan::');
            final bKnown = !b.$1.startsWith('hdbscan::');
            if (aKnown != bKnown) return aKnown ? -1 : 1;
            if (a.$3 != null && b.$3 != null) {
              final number = a.$3!.compareTo(b.$3!);
              return number != 0 ? number : a.$1.compareTo(b.$1);
            }
            if ((a.$3 != null) != (b.$3 != null)) return a.$3 != null ? -1 : 1;
            return a.$2.compareTo(b.$2);
          });
        final ids = ordered.map((label) => label.$1).toList();
        final names = ordered
            .map((label) => label.$3 == null ? label.$2 : '簇${label.$3}')
            .toSet();
        final numbers = ordered
            .map((label) => label.$3)
            .whereType<int>()
            .toSet();
        return [
          (
            key: 'hdbscan::group::${jsonEncode(ids)}',
            title: names.join('、'),
            targets: ValidationTargets(
              species: {
                for (final label in ordered)
                  if (label.$3 == null) ..._splitGroupSpeciesNames(label.$2),
              },
              clusters: numbers,
            ),
          ),
        ];
      }
      return [
        for (final (key, title, number) in labels.values)
          (
            key: key,
            title: title,
            targets: number == null
                ? ValidationTargets(
                    species: _splitGroupSpeciesNames(title).toSet(),
                  )
                : ValidationTargets(clusters: {number}),
          ),
      ];
    }
    final names = _splitGroupSpeciesNames(rawSpecies).toSet().toList()..sort();
    if (!names.any(_isRejectedSpeciesName)) {
      final label = names.join('、');
      return [
        (
          key: label,
          title: label,
          targets: ValidationTargets(species: names.toSet()),
        ),
      ];
    }
    final known = names
        .where(
          (name) => !_isFallbackSpecies(name) && !_isRejectedSpeciesName(name),
        )
        .toList();
    final clusters = <String, RejectionCluster>{};
    var unassigned = false;
    var noise = false;
    for (final item in group.items) {
      if (!_splitGroupSpeciesNames(
        _primarySpeciesAfterConfidenceFilter(item),
      ).any(_isRejectedSpeciesName)) {
        continue;
      }
      final boxes = _confidenceFilteredBoxes(
        item,
      ).where((box) => _isRejectedSpeciesName(box.species)).toList();
      if (boxes.isEmpty) unassigned = true;
      for (final box in boxes) {
        final cluster = _rejectionClusters[box.observationId];
        if (cluster == null) {
          unassigned = true;
        } else if (cluster.isNoise) {
          noise = true;
        } else {
          clusters[cluster.id] = cluster;
        }
      }
    }
    final prefix = known.isEmpty ? '' : '${known.join('、')}、';
    return [
      for (final cluster in clusters.values)
        (
          key: '${known.join('、')}::${cluster.id}',
          title: '$prefix拒识簇 #${cluster.number}',
          targets: ValidationTargets(
            species: known.toSet(),
            clusters: {cluster.number},
          ),
        ),
      if (noise)
        (
          key: '${known.join('、')}::noise',
          title: '${prefix}噪声',
          targets: ValidationTargets(species: {...known, '噪声'}),
        ),
      if (unassigned || (clusters.isEmpty && !noise))
        (
          key: '${known.join('、')}::unassigned',
          title: '$prefix${_clusterLookupFailed ? '拒识（簇信息未加载）' : '拒识（未分簇）'}',
          targets: ValidationTargets(species: known.toSet()),
        ),
    ];
  }

  String _reviewKey(DetectionItem item, DetectionBox box) =>
      'fp::${File(item.path).parent.path}::${box.falsePositive['rule_id']}';

  Iterable<_BucketLabel> _withReviewLabels(
    _ValidationMediaGroup group,
    List<_BucketLabel> ordinary,
  ) sync* {
    final seenAnnotationKinds = <String>{};
    for (final item in group.items) {
      final review = annotationReviewFor(item);
      if (review == null || !seenAnnotationKinds.add(review.kindValue)) {
        continue;
      }
      yield (
        key: 'annotation_review::${review.kindValue}',
        title: review.label,
        targets: ValidationTargets(species: {review.label}),
      );
    }
    final seen = <String>{};
    for (final item in group.items) {
      for (final box in item.detectionBoxes) {
        if (!box.isSuspect) continue;
        final key = _reviewKey(item, box);
        if (!seen.add(key)) continue;
        final camera =
            File(
              item.path,
            ).parent.uri.pathSegments.where((s) => s.isNotEmpty).lastOrNull ??
            '';
        yield (
          key: key,
          title: '疑似固定误检 ${box.falsePositive['number']} · $camera',
          targets: const ValidationTargets(species: {'疑似固定误检'}),
        );
      }
    }
    for (final label in ordinary) {
      if (seen.isNotEmpty && label.title == '空') continue;
      yield label;
    }
  }

  List<_SpeciesBucket> _buildBuckets(List<_ValidationMediaGroup> groups) {
    final map = <String, _SpeciesBucket>{};

    for (final group in groups) {
      final species = widget.autoGroup
          ? _groupSpeciesLabel(group)
          : _bucketSpeciesForItem(group.items.first);
      for (final label in _withReviewLabels(
        group,
        _clusterBucketLabels(group, species),
      )) {
        final isValidated = _groupCompleteForBucket(group, label);
        final key = '${isValidated ? 1 : 0}::${label.key}';
        map.putIfAbsent(
          key,
          () => _SpeciesBucket(
            key: key,
            isValidated: isValidated,
            species: label.title,
            targets: label.targets,
            items: [],
            groups: [],
          ),
        );
        map[key]!
          ..items.addAll(group.items)
          ..groups.add(group);
      }
    }
    final buckets = map.values.toList()..sort(_SpeciesBucket.compare);
    return buckets;
  }

  // The dialog lives on a separate route and can open before the first scan
  // finishes. Publish the complete directory, independent of the active filter.
  void _publishAvailableTargets() {
    if (widget.onTargetsChanged == null) return;
    final loading =
        _preparing ||
        (widget.loading && widget.items.isEmpty && widget.inputPath.isNotEmpty);
    final source = loading ? null : _bucketCache;
    if (_reportedLoading == loading && identical(source, _reportedBuckets))
      return;
    _reportedLoading = loading;
    _reportedBuckets = source;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted || !identical(source, _reportedBuckets)) return;
      widget.onTargetsChanged?.call(
        source == null
            ? null
            : ValidationTargets(
                species: {
                  for (final bucket in source) ...bucket.targets.species,
                },
                clusters: {
                  for (final bucket in source) ...bucket.targets.clusters,
                },
              ),
      );
    });
  }

  List<_SpeciesBucket> _matchingBuckets(
    List<_SpeciesBucket> source,
    ValidationGroupView view,
  ) {
    final status = view.status.validated;
    final species = view.targets.species;
    final clusters = view.targets.clusters;
    // With burst grouping disabled, a single image may occur in separate
    // species and cluster buckets. Intersect their groups, not whole buckets.
    final speciesGroups =
        !widget.autoGroup && species.isNotEmpty && clusters.isNotEmpty
        ? <_ValidationMediaGroup>{
            for (final bucket in source)
              if (bucket.targets.species.any(species.contains))
                ...bucket.groups,
          }
        : null;
    final result = <_SpeciesBucket>[];
    for (final bucket in source) {
      if (status != null && bucket.isValidated != status) continue;
      if (clusters.isNotEmpty &&
          !bucket.targets.clusters.any(clusters.contains)) {
        continue;
      }
      if (species.isEmpty || bucket.targets.species.any(species.contains)) {
        result.add(bucket);
      } else if (speciesGroups != null) {
        final groups = bucket.groups.where(speciesGroups.contains).toList();
        if (groups.isEmpty) continue;
        result.add(
          _SpeciesBucket(
            key: bucket.key,
            species: bucket.species,
            isValidated: bucket.isValidated,
            targets: bucket.targets,
            groups: groups,
            items: groups.expand((group) => group.items).toList(),
          ),
        );
      }
    }
    return result;
  }

  // Filter only the species list. The complete cache still owns membership,
  // burst boundaries, group indices, and incremental validation updates.
  List<_SpeciesBucket> _displayBuckets(List<_SpeciesBucket> source) {
    final view = widget.groupView;
    if (identical(_viewSource, source) && _cachedView == view)
      return _viewBuckets;
    _viewSource = source;
    _cachedView = view;
    if (view == defaultValidationGroupView) return _viewBuckets = source;
    final buckets = _matchingBuckets(source, view);
    if (view.order != SpeciesGroupOrder.standard) {
      buckets.sort((a, b) {
        final byOrder = switch (view.order) {
          SpeciesGroupOrder.mostFiles => b.items.length.compareTo(
            a.items.length,
          ),
          SpeciesGroupOrder.fewestFiles => a.items.length.compareTo(
            b.items.length,
          ),
          SpeciesGroupOrder.nameAscending => a.sortName.compareTo(b.sortName),
          SpeciesGroupOrder.nameDescending => b.sortName.compareTo(a.sortName),
          SpeciesGroupOrder.standard => 0,
        };
        return byOrder != 0 ? byOrder : _SpeciesBucket.compare(a, b);
      });
    }
    return _viewBuckets = buckets;
  }

  List<_SpeciesBucket> _currentBuckets() => _displayBuckets(_allBuckets());

  List<_SpeciesBucket> _allBuckets() {
    if (_preparing) return const [];
    final hasSameGroupingSettings =
        _bucketCacheAutoGroup == widget.autoGroup &&
        _bucketCacheVideoMode ==
            normalizeVideoProcessingMode(widget.videoMode) &&
        _bucketCacheAutoGroupDetectBurst == widget.autoGroupDetectBurst &&
        _bucketCacheBurstSize == widget.autoGroupBurstSize &&
        _bucketCacheGapSeconds == widget.autoGroupGapSeconds &&
        _bucketCacheConfidenceSignature == _confidenceSettingsSignature &&
        _bucketCacheMinFrameRatio == _minFrameRatio &&
        _bucketCacheRefreshVersion == widget.refreshVersion;

    if (hasSameGroupingSettings &&
        identical(_bucketCacheItemsIdentity, widget.items)) {
      if (!_hasCompletedDeferredGroup()) {
        return _bucketCache;
      }
    }

    if (hasSameGroupingSettings &&
        _tryAdoptValidationEchoWithoutGlobalSignatures()) {
      if (!_hasCompletedDeferredGroup()) {
        return _bucketCache;
      }
    }

    final timing = StartupTiming(logFileName: 'validation_timing.log');
    final pathSignature = _itemsPathSignature(widget.items);
    final groupingSignature = _itemsGroupingSignature(widget.items);
    final canReuseCache =
        _bucketCachePathSignature == pathSignature &&
        _bucketCacheGroupingSignature == groupingSignature &&
        hasSameGroupingSettings;

    if (canReuseCache) {
      _updateCachedBucketItems();
      if (!_hasCompletedDeferredGroup()) {
        return _bucketCache;
      }
    }

    final reason = _bucketCacheItemsIdentity == null
        ? 'initial'
        : !hasSameGroupingSettings
        ? 'settings_or_refresh'
        : _bucketCachePathSignature != pathSignature
        ? 'paths_or_order'
        : _hasCompletedDeferredGroup()
        ? 'deferred_group'
        : 'grouping_changed';
    final buckets = _rebuildBucketCache(pathSignature, groupingSignature);
    timing.mark('rebuild_sync items=${widget.items.length} reason=$reason');
    return buckets;
  }

  List<_SpeciesBucket> _rebuildBucketCache(
    String pathSignature,
    String groupingSignature,
  ) {
    _captureSelectionContextSnapshot();
    final expandedGroupPaths = _snapshotExpandedGroupPaths();
    final selectedGroupPaths = _snapshotSelectedGroupPaths();

    _bucketCacheAutoGroup = widget.autoGroup;
    _bucketCacheVideoMode = normalizeVideoProcessingMode(widget.videoMode);
    _bucketCacheAutoGroupDetectBurst = widget.autoGroupDetectBurst;
    _bucketCacheBurstSize = widget.autoGroupBurstSize;
    _bucketCacheGapSeconds = widget.autoGroupGapSeconds;
    _bucketCacheConfidenceSignature = _confidenceSettingsSignature;
    _bucketCacheMinFrameRatio = _minFrameRatio;
    _bucketCachePathSignature = pathSignature;
    _bucketCacheGroupingSignature = groupingSignature;
    _bucketCacheRefreshVersion = widget.refreshVersion;
    _bucketCacheItemsIdentity = widget.items;
    _groupSpeciesLabelCache.clear();
    final groups = _buildValidationGroups(widget.items);
    _rebuildGlobalGroupIndexes(groups);
    _bucketCache = _buildBuckets(groups);
    _rebuildBucketLookups();
    _pendingValidationEchoPaths.clear();
    _deferredGroupSpecies.clear();
    _restoreGroupUiStateAfterRegroup(
      expandedGroupPaths: expandedGroupPaths,
      selectedGroupPaths: selectedGroupPaths,
    );
    return _bucketCache;
  }

  void _rebuildGlobalGroupIndexes(List<_ValidationMediaGroup> groups) {
    _bucketCacheGroupCount = groups.length;
    _bucketCacheOrderedGroups = groups;
    _bucketCacheGroupIndexBySignature = <String, int>{
      for (var index = 0; index < groups.length; index++)
        _groupSignature(groups[index]): index,
    };
  }

  int _globalGroupIndexForSignature(String signature, {int fallback = 0}) {
    return _bucketCacheGroupIndexBySignature[signature] ?? fallback;
  }

  void _restoreGroupUiStateAfterRegroup({
    required List<Set<String>> expandedGroupPaths,
    required Set<String>? selectedGroupPaths,
  }) {
    final effectiveExpanded = expandedGroupPaths.isNotEmpty
        ? expandedGroupPaths
        : _preservedExpandedGroupPaths;
    final effectiveSelectedGroupPaths =
        selectedGroupPaths ?? _preservedSelectedGroupPaths;
    final nextExpandedSignatures = <String>{};
    if (effectiveExpanded.isNotEmpty) {
      for (final bucket in _bucketCache) {
        for (final group in bucket.groups) {
          final signature = _groupSignature(group);
          final overlapsExpandedGroup = effectiveExpanded.any(
            (previousPaths) =>
                group.items.any((item) => previousPaths.contains(item.path)),
          );
          if (overlapsExpandedGroup) {
            nextExpandedSignatures.add(signature);
          }
        }
      }
    }

    _expandedGroupSignatures
      ..clear()
      ..addAll(nextExpandedSignatures);
    _reconcileBucketAndSelection(
      selectedGroupPaths: effectiveSelectedGroupPaths,
    );
    _preservedExpandedGroupPaths = const <Set<String>>[];
    _preservedSelectedGroupPaths = null;
  }

  List<Set<String>> _snapshotExpandedGroupPaths() {
    if (_bucketCacheGroupBySignature.isEmpty) {
      return _preservedExpandedGroupPaths;
    }
    return [
      for (final signature in _expandedGroupSignatures)
        if (_bucketCacheGroupBySignature[signature] case final group?)
          group.items.map((item) => item.path).toSet(),
    ];
  }

  Set<String>? _snapshotSelectedGroupPaths() {
    if (_bucketCacheGroupBySignature.isEmpty &&
        _bucketCacheGroupByPath.isEmpty) {
      return _preservedSelectedGroupPaths;
    }
    final selectedGroup = _selectedGroupSignature == null
        ? null
        : _bucketCacheGroupBySignature[_selectedGroupSignature!];
    if (selectedGroup != null) {
      return selectedGroup.items.map((item) => item.path).toSet();
    }
    if (_selectedPath != null) {
      final entry = _bucketCacheGroupByPath[_selectedPath!];
      if (entry != null) {
        return entry.group.items.map((item) => item.path).toSet();
      }
    }
    return _preservedSelectedGroupPaths;
  }

  void _captureSelectionContextSnapshot() {
    final visible = _displayBuckets(_bucketCache);
    if (visible.isNotEmpty && _selectedBucketKey != null) {
      final index = visible.indexWhere(
        (bucket) => bucket.key == _selectedBucketKey,
      );
      if (index >= 0) {
        final bucket = visible[index];
        _previousBucketKeyContext = bucket.key;
        _previousBucketSpeciesContext = bucket.species;
        _previousBucketValidatedContext = bucket.isValidated;
        _previousBucketIndexContext = index;
        _previousBucketClusterNumberContext = bucket.clusterNumber;
      }
    }
    if (_bucketCacheGroupBySignature.isNotEmpty) {
      _preservedExpandedGroupPaths = _snapshotExpandedGroupPaths();
    }
    final selectedGroupPaths = _snapshotSelectedGroupPaths();
    if (selectedGroupPaths != null && selectedGroupPaths.isNotEmpty) {
      _preservedSelectedGroupPaths = selectedGroupPaths;
    }
  }

  void _clearPreservedSelectionSnapshots() {
    _preservedExpandedGroupPaths = const <Set<String>>[];
    _preservedSelectedGroupPaths = null;
    _previousBucketKeyContext = null;
    _previousBucketSpeciesContext = null;
    _previousBucketValidatedContext = null;
    _previousBucketIndexContext = null;
    _previousBucketClusterNumberContext = null;
  }

  Set<String> _bucketSpeciesTokens(String species) {
    return species
        .split(RegExp('[,，、]'))
        .map((part) => part.trim())
        .where(
          (part) =>
              part.isNotEmpty &&
              part != '空' &&
              part.toLowerCase() != 'empty' &&
              !_isFallbackSpecies(part),
        )
        .toSet();
  }

  _SpeciesBucket _chooseBestBucketForPath(
    List<_SpeciesBucket> buckets,
    String path, {
    String? preferredKey,
    String? previousSpecies,
    bool? previousValidated,
    int? previousIndex,
    int? previousClusterNumber,
  }) {
    final candidates = <(int, _SpeciesBucket)>[];
    for (var index = 0; index < buckets.length; index++) {
      if (buckets[index].items.any((item) => item.path == path)) {
        candidates.add((index, buckets[index]));
      }
    }
    if (candidates.isEmpty) return buckets.first;
    if (candidates.length == 1) return candidates.first.$2;

    final prevTokens = previousSpecies == null
        ? const <String>{}
        : _bucketSpeciesTokens(previousSpecies);

    int scoreFor((int, _SpeciesBucket) entry) {
      final bucket = entry.$2;
      var score = 0;
      if (preferredKey != null && bucket.key == preferredKey) score += 10000;
      if (previousClusterNumber != null &&
          bucket.clusterNumber == previousClusterNumber) {
        score += 1000;
      }
      if (previousSpecies != null && bucket.species == previousSpecies) {
        score += 500;
      } else if (prevTokens.isNotEmpty &&
          _bucketSpeciesTokens(bucket.species).any(prevTokens.contains)) {
        score += 200;
      }
      if (previousValidated != null &&
          bucket.isValidated == previousValidated) {
        score += 100;
      }
      return score;
    }

    candidates.sort((a, b) {
      final scoreDiff = scoreFor(b).compareTo(scoreFor(a));
      if (scoreDiff != 0) return scoreDiff;
      if (previousIndex != null) {
        final distDiff = (a.$1 - previousIndex).abs().compareTo(
          (b.$1 - previousIndex).abs(),
        );
        if (distDiff != 0) return distDiff;
      }
      return a.$1.compareTo(b.$1);
    });
    return candidates.first.$2;
  }

  _SpeciesBucket _chooseNearestFallbackBucket(
    List<_SpeciesBucket> buckets, {
    String? previousSpecies,
    bool? previousValidated,
    int? previousIndex,
    int? previousClusterNumber,
  }) {
    if (previousSpecies != null && previousSpecies.isNotEmpty) {
      final exactMatches = <(int, _SpeciesBucket)>[];
      final tokenMatches = <(int, _SpeciesBucket)>[];
      final prevTokens = _bucketSpeciesTokens(previousSpecies);
      for (var index = 0; index < buckets.length; index++) {
        final bucket = buckets[index];
        if (bucket.species == previousSpecies) {
          exactMatches.add((index, bucket));
        } else if (previousClusterNumber != null &&
            bucket.clusterNumber == previousClusterNumber) {
          exactMatches.add((index, bucket));
        } else if (prevTokens.isNotEmpty &&
            _bucketSpeciesTokens(bucket.species).any(prevTokens.contains)) {
          tokenMatches.add((index, bucket));
        }
      }
      final pool = exactMatches.isNotEmpty ? exactMatches : tokenMatches;
      if (pool.isNotEmpty) {
        pool.sort((a, b) {
          if (a.$2.isValidated != b.$2.isValidated) {
            return a.$2.isValidated ? 1 : -1;
          }
          if (previousIndex != null) {
            final dist = (a.$1 - previousIndex).abs().compareTo(
              (b.$1 - previousIndex).abs(),
            );
            if (dist != 0) return dist;
          }
          return a.$1.compareTo(b.$1);
        });
        return pool.first.$2;
      }
    }
    if (previousIndex != null) {
      if (previousValidated != null) {
        final sameState = <(int, _SpeciesBucket)>[
          for (var index = 0; index < buckets.length; index++)
            if (buckets[index].isValidated == previousValidated)
              (index, buckets[index]),
        ];
        if (sameState.isNotEmpty) {
          sameState.sort((a, b) {
            final distA = (a.$1 - previousIndex).abs();
            final distB = (b.$1 - previousIndex).abs();
            if (distA != distB) return distA.compareTo(distB);
            final forwardA = a.$1 >= previousIndex ? 0 : 1;
            final forwardB = b.$1 >= previousIndex ? 0 : 1;
            if (forwardA != forwardB) return forwardA.compareTo(forwardB);
            return a.$1.compareTo(b.$1);
          });
          return sameState.first.$2;
        }
      }
      return buckets[previousIndex.clamp(0, buckets.length - 1).toInt()];
    }
    return buckets.first;
  }

  String? _groupSignatureForPathInBucket(String path, _SpeciesBucket bucket) {
    if (!_useCollapsedGroups) return null;
    for (final group in bucket.groups) {
      if (group.items.any((item) => item.path == path)) {
        return _groupSignature(group);
      }
    }
    return _groupSignatureForPath(path, buckets: _bucketCache);
  }

  void _reconcileBucketAndSelection({
    List<_SpeciesBucket>? buckets,
    Set<String>? selectedGroupPaths,
  }) {
    final activeBuckets = buckets ?? _displayBuckets(_bucketCache);
    if (activeBuckets.isEmpty) {
      _selectedBucketKey = null;
      _selectedGroupSignature = null;
      return;
    }

    final prevKey = _selectedBucketKey ?? _previousBucketKeyContext;
    final prevSpecies = _previousBucketSpeciesContext;
    final prevValidated = _previousBucketValidatedContext;
    final prevIndex = _previousBucketIndexContext;
    final prevClusterNumber = _previousBucketClusterNumberContext;
    final overlapPaths = selectedGroupPaths ?? _preservedSelectedGroupPaths;

    bool hasPath(String path) {
      if (_bucketCacheItemByPath.isNotEmpty) {
        return _bucketCacheItemByPath.containsKey(path);
      }
      return activeBuckets.any(
        (bucket) => bucket.items.any((item) => item.path == path),
      );
    }

    _selectedPaths.removeWhere((path) => !hasPath(path));
    var targetPath = _selectedPath;
    if (targetPath != null && !hasPath(targetPath)) {
      targetPath = null;
    }

    final currentBucketIndex = prevKey == null
        ? -1
        : activeBuckets.indexWhere((bucket) => bucket.key == prevKey);
    if (currentBucketIndex >= 0 && targetPath != null) {
      final currentBucket = activeBuckets[currentBucketIndex];
      if (currentBucket.items.any((item) => item.path == targetPath)) {
        _selectedBucketKey = currentBucket.key;
        if (_selectedPaths.isEmpty) _selectedPaths.add(targetPath);
        if (_selectionAnchorPath == null ||
            !currentBucket.items.any(
              (item) => item.path == _selectionAnchorPath,
            )) {
          _selectionAnchorPath = targetPath;
        }
        _selectedGroupSignature = _groupSignatureForPathInBucket(
          targetPath,
          currentBucket,
        );
        return;
      }
    }

    if (targetPath == null) {
      final searchBuckets = currentBucketIndex >= 0
          ? <_SpeciesBucket>[
              activeBuckets[currentBucketIndex],
              ...activeBuckets,
            ]
          : activeBuckets;
      for (final candidate in _selectedPaths) {
        if (searchBuckets.any(
          (bucket) => bucket.items.any((item) => item.path == candidate),
        )) {
          targetPath = candidate;
          break;
        }
      }
      if (targetPath == null &&
          overlapPaths != null &&
          overlapPaths.isNotEmpty) {
        for (final bucket in searchBuckets) {
          for (final group in bucket.groups) {
            if (!group.items.any((item) => overlapPaths.contains(item.path))) {
              continue;
            }
            final preferred = _preferredGroupItem(group);
            if (bucket.items.any((item) => item.path == preferred.path)) {
              targetPath = preferred.path;
            } else {
              targetPath = group.items.first.path;
            }
            break;
          }
          if (targetPath != null) break;
        }
      }
    }

    _SpeciesBucket chosenBucket;
    if (targetPath != null) {
      final containsTarget = activeBuckets.any(
        (bucket) => bucket.items.any((item) => item.path == targetPath),
      );
      if (containsTarget) {
        chosenBucket = _chooseBestBucketForPath(
          activeBuckets,
          targetPath,
          preferredKey: prevKey,
          previousSpecies: prevSpecies,
          previousValidated: prevValidated,
          previousIndex: prevIndex,
          previousClusterNumber: prevClusterNumber,
        );
      } else if (currentBucketIndex >= 0) {
        chosenBucket = activeBuckets[currentBucketIndex];
        targetPath = null;
      } else {
        chosenBucket = _chooseNearestFallbackBucket(
          activeBuckets,
          previousSpecies: prevSpecies,
          previousValidated: prevValidated,
          previousIndex: prevIndex,
          previousClusterNumber: prevClusterNumber,
        );
        targetPath = null;
      }
    } else if (currentBucketIndex >= 0) {
      chosenBucket = activeBuckets[currentBucketIndex];
    } else if (prevKey != null || prevSpecies != null || prevIndex != null) {
      chosenBucket = _chooseNearestFallbackBucket(
        activeBuckets,
        previousSpecies: prevSpecies,
        previousValidated: prevValidated,
        previousIndex: prevIndex,
        previousClusterNumber: prevClusterNumber,
      );
    } else {
      chosenBucket = activeBuckets.first;
    }

    _selectedBucketKey = chosenBucket.key;
    _selectedPath = targetPath;
    if (targetPath != null) {
      final bucketPaths = chosenBucket.items.map((item) => item.path).toSet();
      _selectedPaths.retainAll(bucketPaths);
      if (_selectedPaths.isEmpty) {
        _selectedPaths.add(targetPath);
      }
      if (_selectionAnchorPath == null ||
          !bucketPaths.contains(_selectionAnchorPath)) {
        _selectionAnchorPath = targetPath;
      }
      _selectedGroupSignature = _groupSignatureForPathInBucket(
        targetPath,
        chosenBucket,
      );
    } else {
      _selectedPaths.clear();
      _selectionAnchorPath = null;
      _selectedGroupSignature = null;
    }
  }

  String _itemsPathSignature(List<DetectionItem> items) {
    return items.map((item) => item.path).join('\u001f');
  }

  String _itemsGroupingSignature(List<DetectionItem> items) {
    return items
        .map(
          (item) => [
            item.path,
            item.groupingTime.dateTaken ?? '',
            item.groupingTime.timeTaken ?? '',
            item.groupingTime.modifiedAt ?? '',
            item.fileType,
            _primarySpeciesAfterConfidenceFilter(item),
            item.effectiveReview,
            item.sampledWithoutTarget,
            _rejectionGroupingSignature(item),
            annotationReviewFor(item)?.kindValue ?? '',
            item.error ?? '',
          ].join('\u001d'),
        )
        .join('\u001f');
  }

  String _groupSignature(_ValidationMediaGroup group) {
    return group.signature;
  }

  bool _sameGroupingBoundaryMetadata(
    DetectionItem previous,
    DetectionItem next,
  ) {
    if (previous.path != next.path ||
        previous.filename != next.filename ||
        previous.fileType != next.fileType ||
        previous.error != next.error) {
      return false;
    }
    if (_mediaSortTimestamp(previous) == _mediaSortTimestamp(next)) return true;

    // EXIF often corrects the filesystem timestamp by a second. That only
    // changes grouping if it changes chronological order or crosses a burst
    // gap. Inspect the two neighboring edges, including edges across groups.
    final entry = _bucketCacheGroupByPath[previous.path];
    if (entry == null || entry.index >= _bucketCacheOrderedGroups.length) {
      return false;
    }
    final members = entry.group.items;
    final memberIndex = members.indexWhere(
      (item) => item.path == previous.path,
    );
    if (memberIndex < 0) return false;
    final before = memberIndex > 0
        ? members[memberIndex - 1]
        : entry.index > 0
        ? _bucketCacheOrderedGroups[entry.index - 1].items.last
        : null;
    final after = memberIndex + 1 < members.length
        ? members[memberIndex + 1]
        : entry.index + 1 < _bucketCacheOrderedGroups.length
        ? _bucketCacheOrderedGroups[entry.index + 1].items.first
        : null;
    final directory = File(previous.path).parent.path;
    final gapThreshold = Duration(
      seconds: widget.autoGroupGapSeconds.clamp(1, 3600),
    );
    bool preservesEdge(DetectionItem left, DetectionItem right) {
      if (widget.autoGroup &&
          (File(left.path).parent.path != directory ||
              File(right.path).parent.path != directory)) {
        return true;
      }
      final leftIndex = _bucketCacheItemIndexByPath[left.path];
      final rightIndex = _bucketCacheItemIndexByPath[right.path];
      if (leftIndex == null || rightIndex == null) return false;
      final nextLeft = widget.items[leftIndex];
      final nextRight = widget.items[rightIndex];
      if (sortMediaItemsForDisplay([nextLeft, nextRight]).first.path !=
          left.path) {
        return false;
      }
      if (!widget.autoGroup) return true;
      final wasBoundary =
          (_mediaGap(left, right) ?? Duration.zero) >= gapThreshold;
      final isBoundary =
          (_mediaGap(nextLeft, nextRight) ?? Duration.zero) >= gapThreshold;
      return wasBoundary == isBoundary;
    }

    return (before == null || preservesEdge(before, previous)) &&
        (after == null || preservesEdge(previous, after));
  }

  /// A preview request must not reassign buckets, retry failed cluster lookups,
  /// or cancel an in-flight scan. Validate the entire delta before publishing.
  bool _tryAdoptPreviewDetails(List<DetectionItem> previous) {
    if (previous.length != widget.items.length) return false;
    final changes = <String, DetectionItem>{};
    for (var i = 0; i < previous.length; i++) {
      final old = previous[i];
      final next = widget.items[i];
      if (identical(old, next)) continue;
      if (!next.isPreviewDetailUpdateOf(old)) return false;
      // A local box correction can be newer than the parent's detail request.
      final cached = _preparing ? null : _bucketCacheItemByPath[next.path];
      changes[next.path] = cached == null || identical(cached, old)
          ? next
          : cached.mergePreviewMetadata(next);
    }
    if (!_preparing) _publishPreviewDetails(changes);
    return true;
  }

  void _publishPreviewDetails(Map<String, DetectionItem> changes) {
    _bucketCacheItemsIdentity = widget.items;
    if (changes.isEmpty) return;
    _bucketCacheItemByPath.addAll(changes);
    // A group can appear in several rejection buckets. Keep both the shared
    // group and each flattened item list current without sorting either.
    for (final path in changes.keys) {
      final members = _bucketCacheGroupByPath[path]?.group.items;
      if (members == null) continue;
      final index = members.indexWhere((item) => item.path == path);
      if (index >= 0) members[index] = changes[path]!;
    }
    for (final bucket in _bucketCache) {
      for (var i = 0; i < bucket.items.length; i++) {
        final replacement = changes[bucket.items[i].path];
        if (replacement != null) bucket.items[i] = replacement;
      }
    }
    StartupTiming(logFileName: 'validation_timing.log').mark(
      'preview_details items=${widget.items.length} changed=${changes.length}',
    );
  }

  bool _tryAdoptValidationEchoWithoutGlobalSignatures({
    bool includeMetadataUpdates = false,
  }) {
    // A group can belong to multiple rejection buckets. Its item objects and
    // all affected memberships must be updated together.
    if (!includeMetadataUpdates && _pendingValidationEchoPaths.isEmpty) {
      return false;
    }
    final previousItems = _bucketCacheItemsIdentity;
    if (previousItems == null || previousItems.length != widget.items.length) {
      return false;
    }
    final timing = StartupTiming(logFileName: 'validation_timing.log');
    final changedPaths = Set<String>.of(_pendingValidationEchoPaths);
    if (includeMetadataUpdates) {
      for (var index = 0; index < widget.items.length; index++) {
        final previous = previousItems[index];
        final next = widget.items[index];
        if (identical(previous, next)) continue;
        // A camera rule can touch hundreds of rows without changing order.
        // Fall back only when the old positions no longer match.
        if (previous.path != next.path) {
          return false;
        }
        changedPaths.add(next.path);
      }
      if (changedPaths.isEmpty) {
        _bucketCacheItemsIdentity = widget.items;
        return true;
      }
    }
    if (!ValidationCacheDelta.canAdoptPendingEcho<DetectionItem>(
      nextItems: widget.items,
      cachedLength: _bucketCacheItemIndexByPath.length,
      cachedIndexByPath: _bucketCacheItemIndexByPath,
      pendingPaths: changedPaths,
      pathOf: (item) => item.path,
      groupingSettingsUnchanged: true,
      refreshVersionUnchanged: true,
    )) {
      return false;
    }

    final pendingIndexes = <int>{};
    for (final path in changedPaths) {
      final index = _bucketCacheItemIndexByPath[path];
      if (index == null) return false;
      pendingIndexes.add(index);
    }
    for (var index = 0; index < widget.items.length; index++) {
      if (pendingIndexes.contains(index)) continue;
      if (!identical(previousItems[index], widget.items[index])) return false;
    }

    final replacements = <String, DetectionItem>{};
    final affectedGroups = <String, _ValidationMediaGroup>{};

    for (final path in changedPaths) {
      final globalIndex = _bucketCacheItemIndexByPath[path];
      final previous = _bucketCacheItemByPath[path];
      final groupEntry = _bucketCacheGroupByPath[path];
      if (globalIndex == null ||
          previous == null ||
          groupEntry == null ||
          globalIndex < 0 ||
          globalIndex >= widget.items.length) {
        return false;
      }

      final next = widget.items[globalIndex];
      if ((widget.classificationModelPath?.trim().isNotEmpty ?? false) &&
          next.detectionBoxes.any(
            (box) =>
                _isRejectedSpeciesName(box.species) &&
                box.observationId != null &&
                !box.observationId!.startsWith('dinov3:') &&
                !box.observationId!.startsWith('box:') &&
                !_rejectionClusters.containsKey(box.observationId),
          )) {
        return false;
      }
      if (!_sameGroupingBoundaryMetadata(previous, next)) {
        return false;
      }
      final groupItemIndex = groupEntry.group.items.indexWhere(
        (item) => item.path == path,
      );
      if (groupItemIndex < 0) return false;

      replacements[path] = next;
      affectedGroups[groupEntry.signature] = groupEntry.group;
    }

    final memberships = <String, List<_BucketLabel>>{};
    final validatedLabels = <String, Map<String, bool>>{};
    for (final entry in affectedGroups.entries) {
      final group = entry.value;
      final nextGroup = _ValidationMediaGroup(<DetectionItem>[
        for (final item in group.items) replacements[item.path] ?? item,
      ]);
      final isComplete = _groupComplete(nextGroup);
      final species = widget.autoGroup
          ? _primarySpeciesForGroup(nextGroup)
          : _bucketSpeciesForItem(nextGroup.items.first);
      // Keep a reviewer's place only while the old label still applies.
      // An unreviewed empty video affects completion, not the species name.
      final original = _deferredGroupSpecies[entry.key];
      if (original != null &&
          !isComplete &&
          _splitGroupSpeciesNames(species).toSet().containsAll(original) &&
          !_usesDinoClusterGrouping(nextGroup)) {
        continue;
      }
      final groupLabels = _withReviewLabels(
        nextGroup,
        _clusterBucketLabels(nextGroup, species),
      ).toList();
      memberships[entry.key] = groupLabels;
      validatedLabels[entry.key] = {
        for (final label in groupLabels)
          label.key: _groupCompleteForBucket(nextGroup, label),
      };
    }

    // All validation above used private working data. Publish item references
    // and only the affected group memberships, never recompute other groups.
    _captureSelectionContextSnapshot();
    final selectedGroupPaths = _snapshotSelectedGroupPaths();
    for (final entry in affectedGroups.entries) {
      final group = entry.value;
      for (var index = 0; index < group.items.length; index++) {
        group.items[index] =
            replacements[group.items[index].path] ?? group.items[index];
      }
      _groupSpeciesLabelCache.remove(entry.key);
    }
    final bucketMap = {for (final bucket in _bucketCache) bucket.key: bucket};
    final touched = <_SpeciesBucket>{};
    for (final bucket in _bucketCache) {
      if (bucket.groups.any(
        (group) => affectedGroups.containsKey(group.signature),
      )) {
        touched.add(bucket);
        bucket.groups.removeWhere(
          (group) => memberships.containsKey(group.signature),
        );
      }
    }
    for (final entry in memberships.entries) {
      final group = affectedGroups[entry.key]!;
      for (final label in entry.value) {
        final validated = validatedLabels[entry.key]![label.key]!;
        final key = '${validated ? 1 : 0}::${label.key}';
        final bucket = bucketMap.putIfAbsent(
          key,
          () => _SpeciesBucket(
            key: key,
            isValidated: validated,
            species: label.title,
            targets: label.targets,
            items: [],
            groups: [],
          ),
        );
        bucket.groups.add(group);
        touched.add(bucket);
      }
      _deferredGroupSpecies.remove(entry.key);
    }
    for (final bucket in touched) {
      bucket.groups.sort(
        (a, b) => _globalGroupIndexForSignature(
          a.signature,
        ).compareTo(_globalGroupIndexForSignature(b.signature)),
      );
      bucket.items
        ..clear()
        ..addAll(bucket.groups.expand((group) => group.items));
    }
    _bucketCache =
        bucketMap.values.where((bucket) => bucket.groups.isNotEmpty).toList()
          ..sort(_SpeciesBucket.compare);
    _bucketCacheItemByPath.addAll(replacements);
    _rebuildBucketLookups(preserveAuthoritativeItems: true);
    _pendingValidationEchoPaths.removeAll(replacements.keys);
    _bucketCacheItemsIdentity = widget.items;
    _bucketCacheGroupingSignature = null;
    _reconcileBucketAndSelection(selectedGroupPaths: selectedGroupPaths);
    timing.mark(
      'incremental_update items=${widget.items.length} changed=${replacements.length} groups=${affectedGroups.length}',
    );
    return true;
  }

  void _updateCachedBucketItems() {
    _bucketCacheItemsIdentity = widget.items;
    final latestByPath = <String, DetectionItem>{
      for (final item in widget.items) item.path: item,
    };
    _bucketCacheItemByPath = latestByPath;
    if (_bucketCache.isEmpty) return;
    for (final bucket in _bucketCache) {
      for (var index = 0; index < bucket.items.length; index++) {
        bucket.items[index] =
            latestByPath[bucket.items[index].path] ?? bucket.items[index];
      }
      for (final group in bucket.groups) {
        for (var index = 0; index < group.items.length; index++) {
          group.items[index] =
              latestByPath[group.items[index].path] ?? group.items[index];
        }
      }
    }
    _rebuildBucketLookups();
    _pendingValidationEchoPaths.clear();
  }

  void _rebuildBucketLookups({bool preserveAuthoritativeItems = false}) {
    // A per-box correction can be newer than the parent snapshot while its
    // refresh is pending. An unrelated delta must keep that authoritative item.
    if (!preserveAuthoritativeItems) {
      _bucketCacheItemByPath = <String, DetectionItem>{
        for (final item in widget.items) item.path: item,
      };
      _bucketCacheItemIndexByPath = <String, int>{
        for (var index = 0; index < widget.items.length; index++)
          widget.items[index].path: index,
      };
      _mediaTimestampCache.removeWhere(
        (path, _) => !_bucketCacheItemByPath.containsKey(path),
      );
    }
    final groupByPath = <String, _ValidationGroupIndexEntry>{};
    final groupBySignature = <String, _ValidationMediaGroup>{};
    for (final bucket in _bucketCache) {
      for (var index = 0; index < bucket.groups.length; index++) {
        final group = bucket.groups[index];
        final signature = _groupSignature(group);
        groupBySignature[signature] = group;
        final entry = _ValidationGroupIndexEntry(
          index: _globalGroupIndexForSignature(signature, fallback: index),
          group: group,
          signature: signature,
        );
        for (final item in group.items) {
          groupByPath[item.path] = entry;
        }
      }
    }
    _bucketCacheGroupByPath = groupByPath;
    _bucketCacheGroupBySignature = groupBySignature;
  }

  void _deferRegroupForItems(Iterable<DetectionItem> items) {
    if (!widget.autoGroup) return;
    final targetPaths = items.map((item) => item.path).toSet();
    if (targetPaths.isEmpty) return;
    _currentBuckets();
    for (final path in targetPaths) {
      final entry = _bucketCacheGroupByPath[path];
      if (entry != null &&
          !_deferredGroupSpecies.containsKey(entry.signature) &&
          !_groupComplete(entry.group) &&
          !_usesDinoClusterGrouping(entry.group)) {
        _deferredGroupSpecies[entry.signature] = _splitGroupSpeciesNames(
          _groupSpeciesLabel(entry.group),
        ).toSet();
      }
    }
  }

  bool _hasCompletedDeferredGroup() {
    for (final signature in _deferredGroupSpecies.keys) {
      final group = _bucketCacheGroupBySignature[signature];
      if (group == null || _groupComplete(group)) {
        return true;
      }
    }
    return false;
  }

  bool _groupComplete(_ValidationMediaGroup group) {
    var reviewedPhoto = false;
    var reviewedFile = false;
    var sampledVideo = false;
    for (final item in group.items) {
      if (_isSkippedUnrecognizedVideo(item)) continue;
      if (_isItemValidated(item)) {
        reviewedFile = true;
        if (_isImage(item)) reviewedPhoto = true;
      } else if (_isVideo(item) && item.sampledWithoutTarget) {
        sampledVideo = true;
      } else {
        return false;
      }
    }
    return sampledVideo ? reviewedPhoto : reviewedFile;
  }

  /// A bucket can contain only some targets from a file or burst. Count it as
  /// confirmed when every target represented by the bucket is human-confirmed;
  /// unresolved targets in other species or clusters must not block it, and
  /// unresolved targets inside the bucket must not be hidden.
  bool _groupCompleteForBucket(
    _ValidationMediaGroup group,
    _BucketLabel label,
  ) {
    final targetSpecies = label.targets.species
        .map((name) => name.trim())
        .where((name) => name.isNotEmpty)
        .toSet();
    final targetClusters = label.targets.clusters;
    if (targetSpecies.isEmpty && targetClusters.isEmpty) {
      return _groupComplete(group);
    }
    // Auto-grouped DINO buckets combine every label from the burst into one
    // bucket (for example "中亚兔、噪声、簇1"). Their bucket owns all visible
    // targets, including rejected boxes whose species is still Unknown/TGEF.
    final isCombinedDinoBucket = label.key.startsWith('hdbscan::group::');

    var relevantBoxCount = 0;
    var hasRelevantItemAnnotation = false;
    for (final item in group.items) {
      if (_isSkippedUnrecognizedVideo(item)) continue;
      // Whole-image/manual validation and legacy `validated=true` snapshots
      // may not carry per-box feedback statuses. Trust a completed item for
      // this bucket when its resolved species matches the bucket's targets.
      if (_isItemValidated(item)) {
        final itemSpecies = _splitGroupSpeciesNames(
          _primarySpeciesAfterConfidenceFilter(item),
        );
        if (isCombinedDinoBucket || itemSpecies.any(targetSpecies.contains)) {
          hasRelevantItemAnnotation = true;
          continue;
        }
      }
      // Match _groupComplete: a fast-sampled video without targets is covered
      // by the burst's reviewed photo instead of needing its own review.
      if (item.sampledWithoutTarget) continue;
      final visibleBoxes = _confidenceFilteredBoxes(item);
      final relevantBoxes = isCombinedDinoBucket
          ? visibleBoxes
          : visibleBoxes
                .where(
                  (box) => _boxBelongsToBucket(
                    item,
                    box,
                    targetSpecies,
                    targetClusters,
                    label.key,
                  ),
                )
                .toList();
      if (relevantBoxes.isNotEmpty) {
        relevantBoxCount += relevantBoxes.length;
        if (relevantBoxes.any((box) => !box.hasHumanLabel)) return false;
        continue;
      }
      // A file without boxes still belongs to the burst bucket. It must be
      // explicitly reviewed (for example as empty) before the bucket can be
      // complete; otherwise a pending empty video would be hidden by photos
      // that happen to have their own labels confirmed.
      if (item.detectionBoxes.isEmpty) {
        if (!item.effectiveReview.completed) return false;
        if (isCombinedDinoBucket) continue;
        // A whole-image confirmation has no per-box target to inspect. Keep it
        // eligible when its resolved species matches this bucket.
        final itemSpecies = _splitGroupSpeciesNames(
          _primarySpeciesAfterConfidenceFilter(item),
        );
        if (itemSpecies.any(targetSpecies.contains)) {
          hasRelevantItemAnnotation = true;
        }
        continue;
      }

      if (isCombinedDinoBucket) {
        // All visible targets in a combined DINO bucket belong to the bucket.
        // If filtering removed every box, the file still needs its own review.
        if (!item.effectiveReview.completed) return false;
        continue;
      }
    }
    if (relevantBoxCount == 0 && !hasRelevantItemAnnotation) {
      return _groupComplete(group);
    }
    return true;
  }

  /// Whether [box] is a concrete target represented by [label].
  ///
  /// Rejected DINO boxes keep `Unknown/TGEF` as their species while bucket
  /// titles use labels such as `噪声` or cluster numbers. Comparing species
  /// names alone would either ignore the rejected target or include every
  /// unrelated rejected target in the same file.
  bool _boxBelongsToBucket(
    DetectionItem item,
    DetectionBox box,
    Set<String> targetSpecies,
    Set<int> targetClusters,
    String labelKey,
  ) {
    final species = box.species.trim();
    if (!_isRejectedSpeciesName(species)) {
      return targetSpecies.contains(species);
    }
    if (labelKey.startsWith('hdbscan::')) {
      final cluster = _persistedCluster(item, box);
      if (targetClusters.isNotEmpty) {
        return cluster != null &&
            cluster.isClustered &&
            targetClusters.contains(cluster.number);
      }
      final title = item.isSequencePending
          ? '拒识（待聚类）'
          : cluster == null
          ? '拒识（未聚类）'
          : cluster.isFailed
          ? '拒识（聚类失败）'
          : cluster.isClustered
          ? '拒识（簇${cluster.number}）'
          : '噪声';
      return targetSpecies.contains(title);
    }
    if (targetClusters.isEmpty &&
        !targetSpecies.any(_isRejectedSpeciesName) &&
        !labelKey.endsWith('::noise') &&
        !labelKey.endsWith('::unassigned')) {
      return false;
    }
    final observationId = box.observationId?.trim() ?? '';
    final cluster = observationId.isEmpty
        ? null
        : _rejectionClusters[observationId];
    if (targetClusters.isNotEmpty) {
      return cluster != null &&
          !cluster.isNoise &&
          targetClusters.contains(cluster.number);
    }
    if (targetSpecies.contains('噪声') || labelKey.endsWith('::noise')) {
      return cluster != null && cluster.isNoise;
    }
    if (labelKey.endsWith('::unassigned')) return cluster == null;
    // Keep unknown legacy rejection buckets conservative: an unconfirmed
    // rejected target must never make the bucket look complete.
    return targetSpecies.any(_isRejectedSpeciesName);
  }

  List<_ValidationMediaGroup> _buildAutoGroups(List<DetectionItem> items) {
    final byDirectory = <String, List<DetectionItem>>{};
    for (final item in items) {
      byDirectory.putIfAbsent(File(item.path).parent.path, () => []).add(item);
    }
    // Keep each camera's chronological sequence contiguous before detecting
    // bursts; interleaved timestamps from other cameras must not split it.
    final orderedItems = [
      for (final directoryItems in byDirectory.values)
        ..._sortValidationItems(directoryItems),
    ];
    final groups = <_ValidationMediaGroup>[];
    var current = <DetectionItem>[];
    final gapThreshold = Duration(
      seconds: widget.autoGroupGapSeconds.clamp(1, 3600).toInt(),
    );
    final inferredBurstSize = _inferAutoGroupBurstSize(
      orderedItems,
      gapThreshold,
    );
    final burstSize = widget.autoGroupDetectBurst
        ? inferredBurstSize
        : widget.autoGroupBurstSize.clamp(1, 20).toInt();
    _notifyAutoGroupInferredBurstSize(inferredBurstSize);

    void flushCurrent() {
      if (current.isEmpty) return;
      final groupItems = List<DetectionItem>.from(current);
      groups.add(_ValidationMediaGroup(groupItems));
      current = <DetectionItem>[];
    }

    for (final item in orderedItems) {
      if (_shouldStartNewAutoGroup(
        current,
        item,
        burstSize: burstSize,
        gapThreshold: gapThreshold,
      )) {
        flushCurrent();
      }
      current.add(item);
    }

    flushCurrent();

    return groups;
  }

  void _notifyAutoGroupInferredBurstSize(int? value) {
    final normalized = value?.clamp(1, 20).toInt();
    if (_lastReportedAutoGroupInferredBurstSize == normalized) return;
    _lastReportedAutoGroupInferredBurstSize = normalized;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      widget.onAutoGroupInferredBurstSizeChanged(normalized);
    });
  }

  int _inferAutoGroupBurstSize(
    List<DetectionItem> orderedItems,
    Duration gapThreshold,
  ) {
    final counts = <int, int>{};
    var runLength = 0;
    DetectionItem? previous;

    void finishRun() {
      if (runLength <= 0) return;
      final clamped = runLength.clamp(1, 20).toInt();
      counts[clamped] = (counts[clamped] ?? 0) + 1;
      runLength = 0;
    }

    for (final item in orderedItems) {
      final previousItem = previous;
      final startsNewRun =
          previousItem != null &&
          (File(previousItem.path).parent.path != File(item.path).parent.path ||
              (_mediaGap(previousItem, item) ?? Duration.zero) >= gapThreshold);
      if (startsNewRun) finishRun();
      if (_isImage(item)) {
        runLength += 1;
      }
      previous = item;
    }
    finishRun();

    if (counts.isEmpty) return widget.autoGroupBurstSize.clamp(1, 20).toInt();
    final entries = counts.entries.toList()
      ..sort((a, b) {
        final countCompare = b.value.compareTo(a.value);
        if (countCompare != 0) return countCompare;
        return b.key.compareTo(a.key);
      });
    return entries.first.key;
  }

  bool _shouldStartNewAutoGroup(
    List<DetectionItem> current,
    DetectionItem next, {
    required int burstSize,
    required Duration gapThreshold,
    int? currentPhotoCount,
  }) {
    if (current.isEmpty) return false;
    if (File(current.last.path).parent.path != File(next.path).parent.path) {
      return true;
    }

    final photoCount = currentPhotoCount ?? current.where(_isImage).length;
    if (photoCount >= burstSize && _isImage(next)) return true;

    final gap = _mediaGap(current.last, next);
    if (gap != null) return gap >= gapThreshold;

    return false;
  }

  Duration? _mediaGap(DetectionItem previous, DetectionItem next) {
    final previousTime = _mediaSortTimestamp(previous);
    final nextTime = _mediaSortTimestamp(next);
    if (previousTime == null || nextTime == null) return null;
    final gap = nextTime.difference(previousTime).abs();
    return gap;
  }

  String _primarySpeciesForGroup(_ValidationMediaGroup group) {
    final orderedValidSpecies = <String>[];
    final seenValidSpecies = <String>{};
    final fallbackVotes = <String, _SpeciesVote>{};

    for (final item in group.items) {
      if (_isSkippedUnrecognizedVideo(item)) continue;
      final speciesNames = _splitGroupSpeciesNames(
        _primarySpeciesAfterConfidenceFilter(item),
      );
      final validSpeciesNames = speciesNames
          .where(
            (species) =>
                !_isFallbackSpecies(species) || _isRejectedSpeciesName(species),
          )
          .toList();

      if (validSpeciesNames.isNotEmpty) {
        for (final species in validSpeciesNames) {
          if (seenValidSpecies.add(species)) {
            orderedValidSpecies.add(species);
          }
        }
        continue;
      }

      final fallbackNames = speciesNames.isEmpty
          ? <String>['未检测']
          : speciesNames;
      for (final species in fallbackNames) {
        final vote = fallbackVotes.putIfAbsent(species, _SpeciesVote.new);
        vote.count += 1;
        if (_isItemValidated(item)) vote.validatedCount += 1;
      }
    }

    if (orderedValidSpecies.isNotEmpty) return orderedValidSpecies.join('、');
    if (fallbackVotes.isNotEmpty) return _topVotedSpecies(fallbackVotes);
    if (group.items.any(_isSkippedUnrecognizedVideo)) return '已跳过视频';
    return '未检测';
  }

  String _groupSpeciesLabel(_ValidationMediaGroup group) {
    final signature = _groupSignature(group);
    return _groupSpeciesLabelCache.putIfAbsent(signature, () {
      final raw = _primarySpeciesForGroup(group);
      return widget.autoGroup && _usesDinoClusterGrouping(group)
          ? _clusterBucketLabels(group, raw).map((e) => e.title).join('、')
          : raw;
    });
  }

  String _topVotedSpecies(Map<String, _SpeciesVote> votes) {
    final entries = votes.entries.toList()
      ..sort((a, b) {
        final countCompare = b.value.count.compareTo(a.value.count);
        if (countCompare != 0) return countCompare;
        final validatedCompare = b.value.validatedCount.compareTo(
          a.value.validatedCount,
        );
        if (validatedCompare != 0) return validatedCompare;
        return a.key.compareTo(b.key);
      });
    return entries.first.key;
  }

  bool _isFallbackSpecies(String species) {
    final normalized = species.trim();
    if (normalized.isEmpty || normalized == '空') return true;
    if (normalized.toLowerCase() == 'empty') return true;
    return const {'Unknown', '未检测', '错误', '需人工校验'}.contains(species);
  }

  List<String> _splitGroupSpeciesNames(String speciesName) {
    return speciesName
        .replaceAll('，', ',')
        .replaceAll('、', ',')
        .split(',')
        .map((name) => name.trim())
        .where((name) => name.isNotEmpty)
        .toList();
  }

  bool _hasValidSpecies(DetectionItem item) {
    return _splitGroupSpeciesNames(
      _primarySpeciesAfterConfidenceFilter(item),
    ).any((species) => !_isFallbackSpecies(species));
  }

  DetectionItem _preferredGroupItem(_ValidationMediaGroup group) {
    final key = _selectedBucketKey;
    final annotationKind =
        key != null && key.endsWith('::annotation_review::conflict')
        ? 'conflict'
        : key != null && key.endsWith('::annotation_review::risk')
        ? 'risk'
        : null;
    if (annotationKind != null) {
      DetectionItem? matchingFallback;
      for (final item in group.items) {
        if (annotationReviewFor(item)?.kindValue != annotationKind) continue;
        if (_isImage(item)) return item;
        matchingFallback ??= item;
      }
      if (matchingFallback != null) return matchingFallback;
    }
    if (key != null && key.contains('::fp::')) {
      for (final item in group.items) {
        if (item.detectionBoxes.any(
          (box) => box.isSuspect && key.endsWith(_reviewKey(item, box)),
        ))
          return item;
      }
    }
    DetectionItem? firstImage;
    DetectionItem? firstValid;
    for (final item in group.items) {
      final isImage = _isImage(item);
      final hasValidSpecies = _hasValidSpecies(item);
      if (isImage && hasValidSpecies) return item;
      firstImage ??= isImage ? item : null;
      firstValid ??= hasValidSpecies ? item : null;
    }
    return firstValid ?? firstImage ?? group.items.first;
  }

  bool _isItemValidated(DetectionItem item) {
    return item.effectiveReview.completed;
  }

  String _groupHeaderTitle(_ValidationFileRow row) {
    final species = _groupSpeciesLabel(row.group);
    return '$species · ${row.group.items.length} 个文件';
  }

  String _groupHeaderSubtitle(_ValidationFileRow row) {
    final state = row.groupExpanded ? '已展开' : '已折叠';
    return '${_groupOrdinalLabel(row)} · $state';
  }

  String _fileListSubtitle(_ValidationFileRow row) {
    final result = _finalResultLabel(row.item);
    final label = switch (row.item.effectiveReview) {
      ReviewState.partial => '部分校验 · $result',
      ReviewState.review => '待复核 · $result',
      ReviewState.pending when row.item.sampledWithoutTarget => '抽帧未检出',
      _ => result,
    };
    if (!widget.autoGroup) return label;
    if (_useCollapsedGroups && row.group.items.length > 1) {
      final state = row.groupExpanded ? '已展开' : '已折叠';
      final groupSize = row.group.items.length;
      if (row.groupExpanded) {
        return '${_groupOrdinalLabel(row)} · $state · $label';
      }
      return '${_groupOrdinalLabel(row)} · $state $groupSize 个文件 · $label';
    }
    return '${_groupOrdinalLabel(row)} · $label';
  }

  String _groupOrdinalLabel(_ValidationFileRow row) {
    final total = _bucketCacheGroupCount;
    final current = row.groupIndex + 1;
    if (total <= 0) return '第 $current 组';
    return '第 $current/$total 组';
  }

  List<DetectionItem> _sortValidationItems(List<DetectionItem> items) =>
      sortMediaItemsForDisplay(items);

  DateTime? _mediaSortTimestamp(DetectionItem item) {
    final dateText = item.groupingTime.dateTaken?.trim() ?? '';
    final timeText = item.groupingTime.timeTaken?.trim() ?? '';
    final modifiedAt = item.groupingTime.modifiedAt?.trim() ?? '';
    final cacheKey = '$dateText\u001d$timeText\u001d$modifiedAt';
    final cached = _mediaTimestampCache[item.path];
    if (cached != null && cached.cacheKey == cacheKey) {
      return cached.timestamp;
    }

    final timestamp = mediaSortTimestamp(item);
    _mediaTimestampCache[item.path] = _MediaTimestampCacheEntry(
      cacheKey: cacheKey,
      timestamp: timestamp,
    );
    return timestamp;
  }

  double _thresholdForSpecies(String species) {
    return _savedConfidenceSettings[species] ??
        _savedConfidenceSettings[_globalSpecies] ??
        0.25;
  }

  String _speciesFilterFor(DetectionItem item, {required bool dino}) {
    if (dino ||
        widget.classificationModelPath?.endsWith('.neri.json') == true) {
      return _globalSpecies;
    }
    return detectionSpeciesOptions(
          item,
          globalOption: _globalSpecies,
        ).contains(_selectedSpeciesFilter)
        ? _selectedSpeciesFilter
        : _globalSpecies;
  }

  DetectionBox? _boxAfterConfidenceFilter(
    DetectionBox box, {
    required bool dino,
  }) {
    if (dino || isDinoDecision(box)) {
      final finalBox = dinoFinalBox(box);
      return finalBox.species == '空' ? null : finalBox;
    }
    if (box.hasHumanLabel) return box.species == '空' ? null : box;
    if (box.candidates.isNotEmpty) {
      for (final candidate in box.candidates) {
        final species = candidate['name']?.toString().trim() ?? '';
        if (species.isEmpty) continue;
        final confidence = candidateConfidence(candidate);
        if (confidence < _thresholdForSpecies(species)) continue;
        return DetectionBox(
          species: species,
          confidence: confidence,
          bbox: box.bbox,
          frameIndex: box.frameIndex,
          timestamp: box.timestamp,
          trackId: box.trackId,
          candidates: box.candidates,
          observationId: box.observationId,
          registryId: box.registryId,
          predictedSpecies: box.predictedSpecies,
          feedbackStatus: box.feedbackStatus,
          rejectionCluster: box.rejectionCluster,
        );
      }
      return null;
    }

    final confidence = box.confidence;
    if (confidence != null && confidence < _thresholdForSpecies(box.species)) {
      return null;
    }
    return box;
  }

  Map<dynamic, dynamic>? _classificationCandidateAfterConfidence(
    DetectionItem item,
  ) {
    final rawCandidates = item.detectionData['分类候选项'];
    if (rawCandidates is! List) return null;
    for (final candidate in rawCandidates) {
      if (candidate is! Map) continue;
      final species = candidate['name']?.toString().trim() ?? '';
      if (species.isEmpty) continue;
      if (candidateConfidence(candidate) >= _thresholdForSpecies(species)) {
        return candidate;
      }
    }
    return null;
  }

  DetectionItem? _visibleBoxesItem;
  Object? _visibleBoxesSettings;
  List<DetectionBox> _visibleBoxes = const [];

  List<DetectionBox> _filteredBoxes(DetectionItem item) {
    final settings = (
      _selectedSpeciesFilter,
      _confidenceSettingsSignature,
      _minFrameRatio,
    );
    if (identical(_visibleBoxesItem, item) &&
        _visibleBoxesSettings == settings) {
      return _visibleBoxes;
    }
    final dino = isDinoItem(item);
    final trackFrameCounts = _trackFrameCountsForFilter(item);
    final selectedSpeciesFilter = _speciesFilterFor(item, dino: dino);
    final filtered = <DetectionBox>[];
    final boxes = item.detectionBoxes;
    for (var index = 0; index < boxes.length; index++) {
      final originalBox = _withSynthesizedDinoV3ObservationId(
        item,
        boxes[index],
        index,
      );
      final box = _boxAfterConfidenceFilter(originalBox, dino: dino);
      if (box == null) continue;
      final matchesSpecies =
          selectedSpeciesFilter == _globalSpecies ||
          box.species == selectedSpeciesFilter;
      if (matchesSpecies &&
          _passesMinFrameRatioFilter(item, box, trackFrameCounts) &&
          box.bbox.length >= 4) {
        filtered.add(box);
      }
    }
    _visibleBoxesItem = item;
    _visibleBoxesSettings = settings;
    _visibleBoxes = filtered;
    return filtered;
  }

  List<DetectionBox> _confidenceFilteredBoxes(DetectionItem item) {
    // Empty frames cannot contribute a detection or a rejection cluster.
    if (item.detectionBoxes.isEmpty) return const [];
    final dino = isDinoItem(item);
    final trackFrameCounts = _trackFrameCountsForFilter(item);
    final filtered = <DetectionBox>[];
    final boxes = item.detectionBoxes;
    for (var index = 0; index < boxes.length; index++) {
      final originalBox = _withSynthesizedDinoV3ObservationId(
        item,
        boxes[index],
        index,
      );
      final box = _boxAfterConfidenceFilter(originalBox, dino: dino);
      if (box != null &&
          !box.autoExcluded &&
          _passesMinFrameRatioFilter(item, box, trackFrameCounts) &&
          box.bbox.length >= 4) {
        filtered.add(box);
      }
    }
    return filtered;
  }

  double get _minFrameRatio => widget.minFrameRatio.clamp(0.0, 1.0).toDouble();

  Map<String, int>? _trackFrameCountsForFilter(DetectionItem item) {
    if (!_isVideo(item) || _minFrameRatio <= 0) return null;
    final counts = <String, int>{};
    for (final box in item.detectionBoxes) {
      final trackId = box.trackId?.trim();
      if (trackId == null || trackId.isEmpty) continue;
      counts[trackId] = (counts[trackId] ?? 0) + 1;
    }
    return counts.isEmpty ? null : counts;
  }

  bool _passesMinFrameRatioFilter(
    DetectionItem item,
    DetectionBox box,
    Map<String, int>? trackFrameCounts,
  ) {
    if (box.feedbackStatus == 'confirmed' ||
        box.feedbackStatus == 'image_label' ||
        !_isVideo(item) ||
        _isManualDetection(item) ||
        _minFrameRatio <= 0) {
      return true;
    }
    final trackId = box.trackId?.trim();
    if (trackId == null || trackId.isEmpty || trackFrameCounts == null) {
      return true;
    }
    final totalFrames = _totalFramesProcessed(item);
    final threshold = totalFrames * _minFrameRatio;
    return (trackFrameCounts[trackId] ?? 0) >= threshold;
  }

  double _totalFramesProcessed(DetectionItem item) {
    final raw = item.detectionData['total_frames_processed'];
    if (raw is num && raw > 0) return raw.toDouble();
    final parsed = double.tryParse(raw?.toString() ?? '');
    if (parsed != null && parsed > 0) return parsed;
    return 1;
  }

  bool _isManualDetection(DetectionItem item) {
    return item.detectionData['最低置信度'] == '人工校验' ||
        item.detectionData['image_annotation'] is Map;
  }

  double? _itemConfidence(DetectionItem item) {
    if (item.confidence != null) return item.confidence;
    final raw = item.detectionData['最低置信度'];
    if (raw is num) return raw.toDouble();
    return double.tryParse(raw?.toString() ?? '');
  }

  bool _isFilteredOutByConfidence(DetectionItem item) {
    if (_isManualDetection(item)) return false;
    if (_confidenceFilteredBoxes(item).isNotEmpty) return false;
    if (item.detectionBoxes.any((box) => box.bbox.length >= 4)) return true;
    final classificationCandidates = item.detectionData['分类候选项'];
    if (classificationCandidates is List &&
        classificationCandidates.isNotEmpty) {
      return _classificationCandidateAfterConfidence(item) == null;
    }
    final confidence = _itemConfidence(item);
    return confidence != null &&
        confidence < _thresholdForSpecies(_primarySpecies(item));
  }

  bool _isFilteredOutByVisibleFilters(
    DetectionItem item,
    List<DetectionBox> visibleBoxes,
  ) {
    if (_isManualDetection(item) || visibleBoxes.isNotEmpty) return false;
    if (item.detectionBoxes.any((box) => box.bbox.length >= 4)) return true;
    final classificationCandidates = item.detectionData['分类候选项'];
    if (classificationCandidates is List &&
        classificationCandidates.isNotEmpty) {
      return _classificationCandidateAfterConfidence(item) == null;
    }
    final confidence = _itemConfidence(item);
    return confidence != null &&
        confidence < _thresholdForSpecies(_primarySpecies(item));
  }

  String _primarySpeciesAfterConfidenceFilter(DetectionItem item) {
    if (item.effectiveReview == ReviewState.empty) return '空';
    if (_isManualDetection(item)) return _primarySpecies(item);

    final boxes = _confidenceFilteredBoxes(item);
    if (boxes.isNotEmpty) {
      final counts = _isVideo(item)
          ? _trackCountsBySpecies(boxes)
          : _boxCountsBySpecies(boxes);
      final species = counts.keys
          .map((name) => name.trim())
          .where((name) => name.isNotEmpty)
          .toList();
      if (species.isNotEmpty) return species.join(',');
    }

    final classificationCandidates = item.detectionData['分类候选项'];
    if (classificationCandidates is List &&
        classificationCandidates.isNotEmpty) {
      final candidate = _classificationCandidateAfterConfidence(item);
      return candidate?['name']?.toString().trim().isNotEmpty == true
          ? candidate!['name'].toString().trim()
          : '空';
    }

    if (_isFilteredOutByConfidence(item)) return '空';
    return _primarySpecies(item);
  }

  String _finalResultLabel(DetectionItem item) {
    if (_isSkippedUnrecognizedVideo(item)) return _skippedVideoGroupLabel(item);
    final filteredSpecies = _primarySpeciesAfterConfidenceFilter(item);
    final primarySpecies = _primarySpecies(item);
    if (filteredSpecies == '空' || filteredSpecies != primarySpecies) {
      return filteredSpecies;
    }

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

  String _primarySpecies(DetectionItem item) {
    final raw = item.detectionData['物种名称'];
    if (raw != null && raw.toString().trim().isNotEmpty) {
      return raw.toString().trim();
    }
    if (item.species.isNotEmpty) return item.species.join(',');
    final boxSpecies = item.detectionBoxes
        .map((box) => box.species.trim())
        .where((name) => name.isNotEmpty && name != 'Unknown')
        .toSet()
        .toList();
    if (boxSpecies.isNotEmpty) return boxSpecies.join(',');
    if (item.error != null) return '错误';
    return '未检测';
  }

  List<String> _quickMarkSpecies(DetectionItem _) {
    final configuredQuickSpecies = widget.quickMarkSpecies.isEmpty
        ? _quickSpecies
        : widget.quickMarkSpecies;
    final ordered = widget.autoSortQuickMarks
        ? autoSortedQuickMarks(
            configuredMarks: configuredQuickSpecies,
            usageCounts: widget.quickMarkUsageCounts,
            recentHistory: widget.quickMarkRecentHistory,
            sessionHistory: _sessionQuickMarkHistory,
          )
        : configuredQuickSpecies;
    return _uniqueSpecies([
      ...ordered,
      ...configuredQuickSpecies,
      ...widget.quickMarkRecentHistory.reversed,
      ...widget.quickMarkUsageCounts.keys,
      ..._quickSpecies,
    ]).take(configuredQuickSpecies.length).toList();
  }

  Map<String, int> _speciesUsageCounts() {
    final counts = Map<String, int>.from(widget.quickMarkUsageCounts);
    for (final species in _sessionQuickMarkHistory) {
      final cleaned = species.trim();
      if (cleaned.isEmpty || cleaned == 'Unknown' || cleaned == '空') {
        continue;
      }
      counts[cleaned] = (counts[cleaned] ?? 0) + 1;
    }
    return counts;
  }

  void _notifyQuickMarkUsed(String speciesName) {
    try {
      unawaited(widget.onQuickMarkUsed(speciesName).catchError((_) {}));
    } catch (_) {}
  }

  void _notifyQuickMarkReverted(Iterable<String> speciesNames) {
    final names = speciesNames.toList();
    if (names.isEmpty) return;
    try {
      unawaited(widget.onQuickMarkReverted(names.join(',')).catchError((_) {}));
    } catch (_) {}
  }

  void _revertSessionQuickMarkHistory(Iterable<String> speciesNames) {
    for (final species in speciesNames) {
      for (
        var index = _sessionQuickMarkHistory.length - 1;
        index >= 0;
        index--
      ) {
        if (_sessionQuickMarkHistory[index].trim() == species) {
          _sessionQuickMarkHistory.removeAt(index);
          break;
        }
      }
    }
  }

  List<String> _uniqueSpecies(Iterable<String> values) {
    final seen = <String>{};
    final result = <String>[];
    for (final value in values) {
      final species = value.trim();
      if (species.isEmpty ||
          species == 'Unknown' ||
          species == '空' ||
          seen.contains(species)) {
        continue;
      }
      seen.add(species);
      result.add(species);
    }
    return result;
  }

  _DetectionSummary _summaryFor(
    DetectionItem item,
    List<DetectionBox> visibleBoxes,
  ) {
    if (_isSkippedUnrecognizedVideo(item)) {
      final summary = _DetectionSummary(
        species: _skippedVideoGroupLabel(item),
        count: '',
        type: '视频',
        confidence: '已跳过',
      );
      return _pendingSummaryFor(item, summary) ?? summary;
    }
    var species = _primarySpeciesAfterConfidenceFilter(item);
    var count = item.detectionData['物种数量']?.toString() ?? '';
    var confidence = item.detectionData['最低置信度']?.toString() ?? '';
    final classificationCandidate = _classificationCandidateAfterConfidence(
      item,
    );
    if (classificationCandidate != null && item.detectionBoxes.isEmpty) {
      confidence = candidateConfidence(
        classificationCandidate,
      ).toStringAsFixed(2);
      count = '1';
    }

    final imageAnnotation = item.detectionData['image_annotation'];
    final hasManualAnnotation = _isManualDetection(item);
    if (!hasManualAnnotation && visibleBoxes.any((box) => box.autoExcluded)) {
      visibleBoxes = visibleBoxes.where((box) => !box.autoExcluded).toList();
    }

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
    } else if (_isFilteredOutByVisibleFilters(item, visibleBoxes)) {
      species = '空';
      count = '空';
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
    final summary = _DetectionSummary(
      species: species,
      count: count,
      type: _typeLabel(species, item),
      confidence: item.reviewSummary(confidence),
    );
    return _pendingSummaryFor(item, summary) ?? summary;
  }

  _DetectionSummary? _pendingSummaryFor(
    DetectionItem item,
    _DetectionSummary baseSummary,
  ) {
    if (_pendingItemPath != item.path ||
        (_pendingSpeciesNames.isEmpty && _pendingQuantities.isEmpty)) {
      return null;
    }

    final typeSpecies = _pendingSpeciesNames.join(',');
    return _DetectionSummary(
      species: _pendingSpeciesNames.isEmpty
          ? baseSummary.species
          : _pendingSpeciesNames.join('，'),
      count: _pendingQuantities.isEmpty ? '' : _pendingQuantities.join('，'),
      type: typeSpecies.isEmpty ? baseSummary.type : _typeLabel(typeSpecies),
      confidence: baseSummary.confidence,
    );
  }

  String _typeLabel(String species, [DetectionItem? item]) {
    final manualType = item?.detectionData['物种类型']?.toString().trim();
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

  String _otherDialogCount(
    DetectionItem item,
    List<DetectionBox> visibleBoxes,
    _DetectionSummary summary,
  ) {
    if (visibleBoxes.isEmpty) {
      return item.detectionData['物种数量']?.toString() ?? summary.count;
    }
    final counts = _isVideo(item)
        ? _trackCountsBySpecies(visibleBoxes)
        : _boxCountsBySpecies(visibleBoxes);
    if (counts.isEmpty) return summary.count;
    return counts.values.join(',');
  }

  bool _isVideo(DetectionItem item) {
    return validationVideoTypes.contains(item.fileType.toLowerCase());
  }

  bool _isSkippedUnrecognizedVideo(DetectionItem item) {
    if (normalizeVideoProcessingMode(widget.videoMode) !=
            videoProcessingModeSkip ||
        !_isVideo(item) ||
        item.error != null ||
        item.effectiveReview != ReviewState.pending ||
        _isManualDetection(item) ||
        item.isSequencePending ||
        isDinoItem(item) ||
        item.detectionBoxes.isNotEmpty ||
        item.confidence != null) {
      return false;
    }
    final data = item.detectionData;
    if (data['detection_completed'] == true ||
        (data['检测时间']?.toString().trim().isNotEmpty ?? false) ||
        (data['最低置信度']?.toString().trim().isNotEmpty ?? false) ||
        (data['检测框'] is List && (data['检测框'] as List).isNotEmpty) ||
        (data['分类候选项'] is List && (data['分类候选项'] as List).isNotEmpty)) {
      return false;
    }
    const placeholders = {'', 'Unknown', '未检测', '未识别'};
    return item.species.every((name) => placeholders.contains(name.trim())) &&
        placeholders.contains(data['物种名称']?.toString().trim() ?? '');
  }

  String _bucketSpeciesForItem(DetectionItem item) =>
      _isSkippedUnrecognizedVideo(item)
      ? '已跳过视频'
      : _primarySpeciesAfterConfidenceFilter(item);

  String _skippedVideoGroupLabel(DetectionItem item) {
    final group = _bucketCacheGroupByPath[item.path]?.group;
    return group == null ? '已跳过视频' : _groupSpeciesLabel(group);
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
    for (final box in boxes) {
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

  void _markQuickSpecies(String species) {
    if (_interactionBlocked) return;
    setState(() {
      _preparePendingMarkForSelectedPath();
      if (_pendingSpeciesNames.contains(species)) {
        _pendingSpeciesNames.remove(species);
      } else {
        _pendingSpeciesNames.add(species);
      }
      _clearPendingPathIfEmpty();
    });
    unawaited(_submitPendingMarkIfReady());
  }

  void _markQuantity(String quantity) {
    if (_interactionBlocked) return;
    setState(() {
      _preparePendingMarkForSelectedPath();
      _selectedQuantity = quantity;
      _pendingQuantities.add(quantity);
      _clearPendingPathIfEmpty();
    });
    unawaited(_submitPendingMarkIfReady());
  }

  Future<void> _submitPendingMarkIfReady() async {
    if (_interactionBlocked ||
        _marking ||
        _pendingItemPath == null ||
        _pendingItemPath != _selectedPath ||
        _pendingSpeciesNames.isEmpty ||
        _pendingQuantities.length != _pendingSpeciesNames.length) {
      return;
    }
    final speciesName = _pendingSpeciesNames.join(',');
    final speciesCount = _pendingQuantities.join(',');
    await _markSelected(
      'update',
      speciesName: speciesName,
      speciesCount: speciesCount,
    );
  }

  void _resetPendingMark() {
    _pendingSpeciesNames.clear();
    _pendingQuantities.clear();
    _pendingItemPath = null;
  }

  void _preparePendingMarkForSelectedPath() {
    if (_pendingItemPath == _selectedPath) return;
    _pendingSpeciesNames.clear();
    _pendingQuantities.clear();
    _pendingItemPath = _selectedPath;
  }

  void _clearPendingPathIfEmpty() {
    if (_pendingSpeciesNames.isNotEmpty || _pendingQuantities.isNotEmpty) {
      return;
    }
    _pendingItemPath = null;
  }

  Future<void> _markOtherSpecies({List<DetectionItem>? itemsOverride}) async {
    if (_interactionBlocked) return;
    final batchItems = itemsOverride;
    if ((batchItems == null || batchItems.isEmpty) && widget.items.isEmpty) {
      return;
    }
    final originalItem = batchItems?.isNotEmpty == true
        ? batchItems!.first
        : widget.items.firstWhere(
            (candidate) => candidate.path == _selectedPath,
            orElse: () => widget.items.first,
          );
    final item = _bucketCacheItemByPath[originalItem.path] ?? originalItem;

    final visibleBoxes = _filteredBoxes(item);
    final summary = _summaryFor(item, visibleBoxes);

    final initialSpecies =
        item.detectionData['物种名称']?.toString() ??
        (summary.species == '未知鸟' || summary.species == '未检测'
            ? ''
            : summary.species);
    final initialCount = _otherDialogCount(item, visibleBoxes, summary);
    final initialType =
        item.detectionData['物种类型']?.toString() ??
        (summary.type == '待补全' ? '' : summary.type);
    final initialRemark = item.detectionData['备注']?.toString() ?? '';

    final draft = await showDialog<_OtherSpeciesDraft>(
      context: context,
      builder: (context) {
        return _OtherSpeciesDialog(
          initialSpecies: initialSpecies,
          initialCount: initialCount,
          initialType: initialType,
          initialRemark: initialRemark,
          speciesOptions: _speciesOptionsForEdit(),
          speciesTypes: _availableSpeciesTypes,
          speciesUsageCounts: _speciesUsageCounts(),
        );
      },
    );

    if (draft == null || draft.speciesName.isEmpty || !mounted) return;
    final speciesCount = draft.speciesCount.isEmpty
        ? _selectedQuantity
        : draft.speciesCount;
    if (batchItems == null) {
      await _markSelected(
        'update',
        speciesName: draft.speciesName,
        speciesCount: speciesCount,
        speciesType: draft.speciesType,
        remark: draft.remark,
      );
    } else {
      await _markBatch(
        batchItems,
        'update',
        speciesName: draft.speciesName,
        speciesCount: speciesCount,
        speciesType: draft.speciesType,
        remark: draft.remark,
      );
    }
  }

  String? _newValidationFeedbackOperationId(String action) {
    final classificationModelPath =
        widget.classificationModelPath?.trim() ?? '';
    if (action == 'unverified' || classificationModelPath.isEmpty) return null;
    return _newFeedbackOperationId();
  }

  Future<DetectionItem> _callMarkItem(
    DetectionItem item,
    String action, {
    String? speciesName,
    String? speciesCount,
    String? speciesType,
    String? remark,
    String? feedbackOperationId,
  }) {
    final callback = widget.onMarkItem;
    if (callback is MarkValidationItemWithFilters) {
      return callback(
        item,
        action,
        speciesName: speciesName,
        speciesCount: speciesCount,
        speciesType: speciesType,
        remark: remark,
        feedbackOperationId: feedbackOperationId,
        confidenceSettings: action == 'correct'
            ? (Map<String, double>.from(_savedConfidenceSettings)
                ..putIfAbsent(_globalSpecies, () => 0.25))
            : null,
        minFrameRatio: _minFrameRatio,
      );
    }
    if (feedbackOperationId != null &&
        callback is MarkValidationItemWithFeedback) {
      return callback(
        item,
        action,
        speciesName: speciesName,
        speciesCount: speciesCount,
        speciesType: speciesType,
        remark: remark,
        feedbackOperationId: feedbackOperationId,
      );
    }
    return callback(
      item,
      action,
      speciesName: speciesName,
      speciesCount: speciesCount,
      speciesType: speciesType,
      remark: remark,
    );
  }

  Future<List<DetectionItem>> _callMarkItems(
    List<DetectionItem> items,
    String action, {
    String? speciesName,
    String? speciesCount,
    String? speciesType,
    String? remark,
    String? feedbackOperationId,
  }) {
    final callback = widget.onMarkItems;
    if (callback is MarkValidationItemsWithFilters) {
      return callback(
        items,
        action,
        speciesName: speciesName,
        speciesCount: speciesCount,
        speciesType: speciesType,
        remark: remark,
        feedbackOperationId: feedbackOperationId,
        confidenceSettings: action == 'correct'
            ? (Map<String, double>.from(_savedConfidenceSettings)
                ..putIfAbsent(_globalSpecies, () => 0.25))
            : null,
        minFrameRatio: _minFrameRatio,
      );
    }
    if (feedbackOperationId != null &&
        callback is MarkValidationItemsWithFeedback) {
      return callback(
        items,
        action,
        speciesName: speciesName,
        speciesCount: speciesCount,
        speciesType: speciesType,
        remark: remark,
        feedbackOperationId: feedbackOperationId,
      );
    }
    return callback(
      items,
      action,
      speciesName: speciesName,
      speciesCount: speciesCount,
      speciesType: speciesType,
      remark: remark,
    );
  }

  Future<void> _markBatch(
    List<DetectionItem> items,
    String action, {
    String? speciesName,
    String? speciesCount,
    String? speciesType,
    String? remark,
  }) async {
    if (items.isEmpty || _marking || _interactionBlocked) return;
    final timing = StartupTiming(logFileName: 'validation_timing.log');
    timing.mark('batch_start items=${widget.items.length}');
    final visibleBefore = _visibleItems(_currentBuckets());
    final nextPath = _nextPathAfterBatch(visibleBefore, items);
    _deferRegroupForItems(items);
    final feedbackOperationId = _newValidationFeedbackOperationId(action);

    _setMarking(true);
    try {
      timing.mark('backend_start');
      final updatedItems = await _callMarkItems(
        items,
        action,
        speciesName: speciesName,
        speciesCount: speciesCount,
        speciesType: speciesType,
        remark: remark,
        feedbackOperationId: feedbackOperationId,
      );
      timing.mark('backend_done');
      final lastUpdated = updatedItems.isEmpty ? null : updatedItems.last;
      if (!mounted) return;
      _pendingValidationEchoPaths.addAll(updatedItems.map((item) => item.path));
      final usedQuickSpecies =
          action == 'update' &&
              speciesName != null &&
              speciesName.trim().isNotEmpty
          ? speciesName
          : null;
      setState(() {
        if (action == 'unverified') {
          _discardMarkHistoryForPaths(items.map((item) => item.path).toSet());
        } else {
          _recordMarkHistory(
            updatedItems,
            quickMarkSpeciesName: usedQuickSpecies,
            feedbackOperationId: feedbackOperationId,
          );
        }
        final nextSelection = nextPath ?? lastUpdated?.path;
        _selectedPaths.clear();
        if (nextSelection != null) {
          _selectedPath = nextSelection;
          _selectedPaths.add(nextSelection);
          _selectionAnchorPath = nextSelection;
          _setSelectedGroupFromPath(nextSelection);
        } else {
          _selectedGroupSignature = null;
        }
        _resetPendingMark();
        if (usedQuickSpecies != null) {
          _sessionQuickMarkHistory.addAll(_splitSpeciesNames(usedQuickSpecies));
          if (_sessionQuickMarkHistory.length > 200) {
            _sessionQuickMarkHistory.removeRange(
              0,
              _sessionQuickMarkHistory.length - 200,
            );
          }
        }
      });
      if (usedQuickSpecies != null) {
        _notifyQuickMarkUsed(usedQuickSpecies);
      }
      final learningFeedbackSummary = dinoValidationLearningFeedbackSummary(
        updatedItems,
        learningRequested:
            feedbackOperationId != null ||
            (widget.classificationModelPath?.trim().isNotEmpty ?? false),
      );
      final message = '已批量处理 ${items.length} 个文件';
      _showSnackBar(
        learningFeedbackSummary.isEmpty
            ? message
            : '$message；$learningFeedbackSummary',
      );
    } catch (error) {
      if (!mounted) return;
      _showSnackBar('批量标记失败：$error');
    } finally {
      _setMarking(false);
      timing.mark('mark_done');
    }
  }

  void _recordMarkHistory(
    Iterable<DetectionItem> items, {
    String? quickMarkSpeciesName,
    String? feedbackOperationId,
    String? feedbackModel,
    bool clusterFeedback = false,
    bool boxFeedback = false,
  }) {
    final itemsByPath = <String, DetectionItem>{};
    for (final item in items) {
      itemsByPath[item.path] = item;
    }
    if (itemsByPath.isEmpty) return;

    if (!clusterFeedback && !boxFeedback) {
      _discardMarkHistoryForPaths(itemsByPath.keys.toSet());
    }
    _markHistory.add(
      _MarkHistoryEntry(
        itemsByPath.values,
        feedbackOperationId: feedbackOperationId,
        feedbackModel: boxFeedback || clusterFeedback
            ? feedbackModel
            : widget.classificationModelPath,
        clusterFeedback: clusterFeedback,
        boxFeedback: boxFeedback,
        quickMarkSpecies: quickMarkSpeciesName == null
            ? const <String>[]
            : _splitSpeciesNames(quickMarkSpeciesName),
      ),
    );
    if (_markHistory.length > _undoHistoryLimit) {
      _markHistory.removeRange(0, _markHistory.length - _undoHistoryLimit);
    }
  }

  void _discardMarkHistoryForPaths(Set<String> paths) {
    if (paths.isEmpty || _markHistory.isEmpty) return;
    for (final entry in _markHistory) {
      entry.items.removeWhere((item) => paths.contains(item.path));
    }
    _markHistory.removeWhere((entry) => entry.items.isEmpty);
  }

  String? _nextPathAfterBatch(
    List<DetectionItem> visibleItems,
    List<DetectionItem> markedItems,
  ) {
    if (visibleItems.isEmpty) return null;
    final markedPaths = markedItems.map((item) => item.path).toSet();
    var firstMarkedIndex = visibleItems.length;
    for (var index = 0; index < visibleItems.length; index++) {
      if (markedPaths.contains(visibleItems[index].path)) {
        firstMarkedIndex = index;
        break;
      }
    }
    if (firstMarkedIndex == visibleItems.length) {
      return visibleItems.first.path;
    }
    for (var index = firstMarkedIndex; index < visibleItems.length; index++) {
      if (!markedPaths.contains(visibleItems[index].path)) {
        return visibleItems[index].path;
      }
    }
    for (var index = firstMarkedIndex - 1; index >= 0; index--) {
      if (!markedPaths.contains(visibleItems[index].path)) {
        return visibleItems[index].path;
      }
    }
    return null;
  }

  List<DetectionItem> _recentUndoTargets() {
    if (_markHistory.isEmpty) return const <DetectionItem>[];
    final targetsByPath = <String, DetectionItem>{};
    for (final item in _markHistory.last.items) {
      targetsByPath[item.path] = item;
    }
    return targetsByPath.values.toList();
  }

  Future<void> _undoRecentMarks() async {
    if (_interactionBlocked) return;
    if (_marking || _markHistory.isEmpty) return;
    final targets = _recentUndoTargets();
    if (targets.isEmpty) return;
    final quickMarkSpeciesToUndo = List<String>.from(
      _markHistory.last.quickMarkSpecies,
    );
    final feedbackOperationId = _markHistory.last.feedbackOperationId?.trim();
    final feedbackModel = _markHistory.last.feedbackModel;

    if (_markHistory.last.boxFeedback && feedbackOperationId != null) {
      _setMarking(true);
      try {
        final result = await widget.apiClient.revertDinoFeedback(
          classificationModelPath: feedbackModel,
          feedbackOperationId: feedbackOperationId,
        );
        if (!mounted) return;
        final restored = result.item;
        DetectionItem? merged;
        setState(() {
          _markHistory.removeLast();
          if (restored != null) merged = _mergeDinoFeedbackItem(restored);
        });
        if (merged != null) {
          _publishBoxChange(merged!);
        } else if (result.paths.isNotEmpty || result.items.isNotEmpty) {
          _publishBatchFeedback(result.items, result.paths);
        } else {
          await widget.onRefresh();
        }
        if (mounted) {
          final restoredCount = result.restoredCount > 0
              ? result.restoredCount
              : result.items.length;
          _showSnackBar(
            feedbackOperationId.startsWith('cr:')
                ? '已撤销按簇批量标注（恢复 $restoredCount 个框）'
                : feedbackOperationId.startsWith('fp:')
                ? '已撤销整批标空'
                : '已撤销检测框修改',
          );
        }
      } catch (error) {
        if (mounted) _showSnackBar('撤销检测框修改失败：$error');
      } finally {
        _setMarking(false);
      }
      return;
    }

    if (_markHistory.last.clusterFeedback && feedbackOperationId != null) {
      _setMarking(true);
      try {
        await widget.apiClient.revertDinoFeedback(
          classificationModelPath: feedbackModel,
          feedbackOperationId: feedbackOperationId,
        );
        if (!mounted) return;
        setState(() {
          _mergeClusterFeedbackItems(targets);
          _markHistory.removeLast();
        });
        unawaited(widget.onRefresh().catchError((_) {}));
        _showSnackBar('已撤回簇确认和学习反馈');
      } catch (error) {
        if (mounted) _showSnackBar('撤回簇学习失败：$error');
      } finally {
        _setMarking(false);
      }
      return;
    }

    final visibleBefore = _visibleItems(_currentBuckets());
    final nextPath = _nextPathAfterBatch(visibleBefore, targets);
    _deferRegroupForItems(targets);

    _setMarking(true);
    try {
      final updatedItems = await widget.onMarkItems(targets, 'unverified');
      if (feedbackOperationId != null && feedbackOperationId.isNotEmpty) {
        await widget.apiClient.revertDinoFeedback(
          classificationModelPath: feedbackModel,
          feedbackOperationId: feedbackOperationId,
        );
      }
      final lastUpdated = updatedItems.isEmpty ? null : updatedItems.last;
      if (!mounted) return;
      _pendingValidationEchoPaths.addAll(
        (updatedItems.isEmpty ? targets : updatedItems).map(
          (item) => item.path,
        ),
      );
      final targetPaths = targets.map((item) => item.path).toSet();
      setState(() {
        _discardMarkHistoryForPaths(targetPaths);
        final nextSelection = nextPath ?? lastUpdated?.path;
        _selectedPaths.clear();
        if (nextSelection != null) {
          _selectedPath = nextSelection;
          _selectedPaths.add(nextSelection);
          _selectionAnchorPath = nextSelection;
          _setSelectedGroupFromPath(nextSelection);
        } else {
          _selectedGroupSignature = null;
        }
        _resetPendingMark();
        _revertSessionQuickMarkHistory(quickMarkSpeciesToUndo);
      });
      _notifyQuickMarkReverted(quickMarkSpeciesToUndo);
      final count = updatedItems.isEmpty ? targets.length : updatedItems.length;
      _showSnackBar(count == 1 ? '已撤回校验标记' : '已撤回 $count 个校验标记');
    } catch (error) {
      if (!mounted) return;
      _showSnackBar('撤回校验标记失败：$error');
    } finally {
      _setMarking(false);
    }
  }

  Future<void> _redetectBatch(List<DetectionItem> items) async {
    if (items.isEmpty || _marking) return;
    _setMarking(true);
    try {
      final dino =
          widget.classificationModelPath?.endsWith('.neri.json') == true ||
          items.any(isDinoItem);
      await widget.onRedetectItems(
        items,
        confidence: dino ? widget.detectionConfidence : _confidence,
      );
      if (!mounted) return;
      _showSnackBar('已提交 ${items.length} 个文件重新检测');
    } catch (error) {
      if (!mounted) return;
      _showSnackBar('重新检测失败：$error');
    } finally {
      _setMarking(false);
    }
  }

  Future<void> _markSelected(
    String action, {
    DetectionItem? itemOverride,
    String? speciesName,
    String? speciesCount,
    String? speciesType,
    String? remark,
    bool nextPhotoOnly = false,
  }) async {
    if (widget.items.isEmpty || _interactionBlocked) return;
    final timing = StartupTiming(logFileName: 'validation_timing.log');
    timing.mark('mark_start items=${widget.items.length}');
    final item =
        itemOverride ??
        widget.items.firstWhere(
          (candidate) => candidate.path == _selectedPath,
          orElse: () => widget.items.first,
        );
    if (itemOverride == null) {
      final actionTargets = _selectedActionTargets(item);
      if (actionTargets.length > 1 ||
          (actionTargets.isNotEmpty && actionTargets.first.path != item.path)) {
        await _markBatch(
          actionTargets,
          action,
          speciesName: speciesName,
          speciesCount: speciesCount,
          speciesType: speciesType,
          remark: remark,
        );
        return;
      }
    }
    final visibleItems = _visibleItems(_currentBuckets());
    final currentIndex = visibleItems.indexWhere(
      (candidate) => candidate.path == item.path,
    );
    final nextPath = _nextPathAfterItem(
      visibleItems,
      currentIndex,
      photosOnly: nextPhotoOnly,
    );
    _deferRegroupForItems(<DetectionItem>[item]);

    final feedbackOperationId = _newValidationFeedbackOperationId(action);
    _setMarking(true);
    try {
      timing.mark('backend_start');
      final updated = await _callMarkItem(
        item,
        action,
        speciesName: speciesName,
        speciesCount: speciesCount,
        speciesType: speciesType,
        remark: remark,
        feedbackOperationId: feedbackOperationId,
      );
      timing.mark('backend_done');
      if (!mounted) return;
      _pendingValidationEchoPaths.add(updated.path);
      final usedQuickSpecies =
          action == 'update' &&
              speciesName != null &&
              speciesName.trim().isNotEmpty
          ? speciesName
          : null;
      final targetItem = nextPath == null
          ? updated
          : visibleItems.firstWhere(
              (candidate) => candidate.path == nextPath,
              orElse: () => updated,
            );
      setState(() {
        if (action == 'unverified') {
          _discardMarkHistoryForPaths({item.path});
        } else {
          _recordMarkHistory(
            <DetectionItem>[updated],
            quickMarkSpeciesName: usedQuickSpecies,
            feedbackOperationId: feedbackOperationId,
          );
        }
        final targetPath = targetItem.path;
        _selectedPath = targetPath;
        _selectedPaths
          ..clear()
          ..add(targetPath);
        _selectionAnchorPath = targetPath;
        _setSelectedGroupFromPath(targetPath);
        _resetPendingMark();
        if (usedQuickSpecies != null) {
          _sessionQuickMarkHistory.addAll(_splitSpeciesNames(usedQuickSpecies));
          if (_sessionQuickMarkHistory.length > 200) {
            _sessionQuickMarkHistory.removeRange(
              0,
              _sessionQuickMarkHistory.length - 200,
            );
          }
        }
      });
      if (usedQuickSpecies != null) {
        _notifyQuickMarkUsed(usedQuickSpecies);
      }
      unawaited(widget.onLoadMetadata(targetItem));
      final learningFeedbackSummary = dinoValidationLearningFeedbackSummary(
        <DetectionItem>[updated],
        learningRequested:
            feedbackOperationId != null ||
            (widget.classificationModelPath?.trim().isNotEmpty ?? false),
      );
      final message = action == 'unverified'
          ? '已撤回校验标记'
          : '已标记 ${updated.filename}';
      _showSnackBar(
        learningFeedbackSummary.isEmpty
            ? message
            : '$message；$learningFeedbackSummary',
      );
    } catch (error) {
      if (!mounted) return;
      _showSnackBar('标记失败：$error');
    } finally {
      _setMarking(false);
      timing.mark('mark_done');
    }
  }

  void _setMarking(bool value) {
    if (!mounted || _marking == value) return;
    setState(() {
      _marking = value;
    });
  }

  String? _nextPathAfterItem(
    List<DetectionItem> visibleItems,
    int currentIndex, {
    required bool photosOnly,
  }) {
    if (currentIndex < 0) return null;
    for (var index = currentIndex + 1; index < visibleItems.length; index++) {
      final candidate = visibleItems[index];
      if (!photosOnly || _isImage(candidate)) return candidate.path;
    }
    for (var index = currentIndex - 1; index >= 0; index--) {
      final candidate = visibleItems[index];
      if (!photosOnly || _isImage(candidate)) return candidate.path;
    }
    return null;
  }

  List<String> _splitSpeciesNames(String speciesName) {
    return speciesName
        .replaceAll('，', ',')
        .split(',')
        .map((name) => name.trim())
        .where((name) => name.isNotEmpty && name != '空' && name != 'Unknown')
        .toList();
  }

  void _showSnackBar(
    String message, {
    String actionLabel = '关闭',
    VoidCallback? onAction,
  }) {
    if (!mounted || message.isEmpty) return;
    final messenger = ScaffoldMessenger.of(context);
    _snackBarCloseTimer?.cancel();
    messenger.hideCurrentSnackBar();

    final controller = messenger.showSnackBar(
      SnackBar(
        content: Text(message),
        duration: const Duration(seconds: 4), // 强制补齐 4 秒
        action: SnackBarAction(
          label: actionLabel,
          onPressed: onAction ?? messenger.hideCurrentSnackBar,
        ),
      ),
    );
    // 强制绕过无障碍模式的驻留时间
    _snackBarController = controller;
    _snackBarCloseTimer = Timer(const Duration(seconds: 4), () {
      if (mounted && identical(_snackBarController, controller)) {
        controller.close();
      }
    });
    unawaited(
      controller.closed.then((_) {
        if (identical(_snackBarController, controller)) {
          _snackBarCloseTimer?.cancel();
          _snackBarController = null;
        }
      }),
    );
  }

  List<DetectionItem> _favoriteMediaItemsForExport(List<DetectionItem> items) {
    final favoritePaths = widget.favoritePhotoPaths
        .map((path) => path.trim())
        .where((path) => path.isNotEmpty)
        .toSet();
    if (favoritePaths.isEmpty) return const <DetectionItem>[];

    final seen = <String>{};
    return [
      for (final item in items)
        if ((_isImage(item) || _isVideo(item)) &&
            favoritePaths.contains(item.path) &&
            seen.add(item.path))
          item,
    ];
  }

  Future<bool?> _resolveFavoritePhotoExport(List<DetectionItem> items) async {
    final favoriteItems = _favoriteMediaItemsForExport(items);
    if (favoriteItems.isEmpty) return false;

    final mode = _favoritePhotoExportMode;
    if (mode == favoritePhotoExportAlways) return true;
    if (mode == favoritePhotoExportNever) return false;

    final choice = await _showFavoritePhotoExportDialog(favoriteItems);
    if (choice == null) return null;
    if (choice.remember) {
      final nextMode = choice.exportPhotos
          ? favoritePhotoExportAlways
          : favoritePhotoExportNever;
      try {
        await widget.onFavoritePhotoExportModeChanged(nextMode);
      } catch (error) {
        if (mounted) _showSnackBar('保存导出偏好失败：$error');
      }
    }
    return choice.exportPhotos;
  }

  Future<_FavoritePhotoExportChoice?> _showFavoritePhotoExportDialog(
    List<DetectionItem> favoriteItems,
  ) {
    final photoCount = favoriteItems.where(_isImage).length;
    final videoCount = favoriteItems.where(_isVideo).length;
    final countParts = <String>[
      if (photoCount > 0) '$photoCount 张照片',
      if (videoCount > 0) '$videoCount 个视频',
    ];
    final countLabel = countParts.join('、');
    var remember = false;
    return showDialog<_FavoritePhotoExportChoice>(
      context: context,
      builder: (context) {
        return StatefulBuilder(
          builder: (context, setDialogState) {
            return AlertDialog(
              insetPadding: const EdgeInsets.all(16),
              title: NeriDialogTitle(
                icon: Icons.photo_library_rounded,
                title: '导出收藏媒体？',
              ),
              content: SizedBox(
                width: 420,
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text('当前收藏了 $countLabel。是否在导出表格时同步复制到单独文件夹？'),
                    const SizedBox(height: 12),
                    CheckboxListTile(
                      contentPadding: EdgeInsets.zero,
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(6),
                      ),
                      value: remember,
                      onChanged: (value) =>
                          setDialogState(() => remember = value ?? false),
                      title: const Text('不再询问'),
                      controlAffinity: ListTileControlAffinity.leading,
                    ),
                  ],
                ),
              ),
              actions: [
                TextButton(
                  onPressed: () => Navigator.of(context).pop(),
                  child: const Text('取消'),
                ),
                TextButton(
                  onPressed: () => Navigator.of(context).pop(
                    _FavoritePhotoExportChoice(
                      exportPhotos: false,
                      remember: remember,
                    ),
                  ),
                  child: const Text('不导出'),
                ),
                FilledButton(
                  onPressed: () => Navigator.of(context).pop(
                    _FavoritePhotoExportChoice(
                      exportPhotos: true,
                      remember: remember,
                    ),
                  ),
                  child: const Text('导出'),
                ),
              ],
            );
          },
        );
      },
    );
  }

  List<DetectionItem> _emptyImageItemsForExport(List<DetectionItem> items) {
    final seen = <String>{};
    return [
      for (final item in items)
        if (_isImage(item) &&
            !item.detectionBoxes.any((box) => box.isSuspect) &&
            annotationReviewFor(item) == null &&
            _isEmptySpeciesLabel(_primarySpeciesAfterConfidenceFilter(item)) &&
            seen.add(item.path))
          item,
    ];
  }

  bool _isEmptySpeciesLabel(String value) {
    final normalized = value.trim();
    return normalized == '空' || normalized.toLowerCase() == 'empty';
  }

  Future<bool?> _resolveEmptyPhotoDelete(List<DetectionItem> items) async {
    final emptyItems = _emptyImageItemsForExport(items);
    if (emptyItems.isEmpty) return false;

    final mode = _emptyPhotoDeleteMode;
    if (mode == emptyPhotoDeleteNever) return false;

    var deletePhotos = mode == emptyPhotoDeleteAlways;
    if (!deletePhotos) {
      final choice = await _showEmptyPhotoDeleteDialog(emptyItems.length);
      if (choice == null) return null;
      deletePhotos = choice.deletePhotos;
      if (choice.remember) {
        final nextMode = choice.deletePhotos
            ? emptyPhotoDeleteAlways
            : emptyPhotoDeleteNever;
        try {
          await widget.onEmptyPhotoDeleteModeChanged(nextMode);
        } catch (error) {
          if (mounted) _showSnackBar('保存删除偏好失败：$error');
        }
      }
    }
    if (!deletePhotos) return false;

    final unvalidatedEmptyPhotoCount = emptyItems
        // A derived status alone must not bypass the deletion warning.
        .where(
          (item) =>
              !_isItemValidated(item) ||
              (item.validated != true && item.detectionData['最低置信度'] != '人工校验'),
        )
        .length;
    if (unvalidatedEmptyPhotoCount == 0) return true;
    if (!mounted) return null;
    return _showUnvalidatedEmptyPhotoDeleteDialog(unvalidatedEmptyPhotoCount);
  }

  Future<_EmptyPhotoDeleteChoice?> _showEmptyPhotoDeleteDialog(
    int emptyPhotoCount,
  ) {
    var remember = false;
    return showDialog<_EmptyPhotoDeleteChoice>(
      context: context,
      builder: (context) {
        return StatefulBuilder(
          builder: (context, setDialogState) {
            final scheme = Theme.of(context).colorScheme;
            return AlertDialog(
              insetPadding: const EdgeInsets.all(16),
              title: NeriDialogTitle(
                icon: Icons.delete_outline_rounded,
                title: '删除空照片？',
                danger: true,
              ),
              content: SizedBox(
                width: 420,
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      '当前有 $emptyPhotoCount 张空照片。是否在导出表格成功后删除这些源照片？此操作无法撤销。',
                    ),
                    const SizedBox(height: 12),
                    CheckboxListTile(
                      contentPadding: EdgeInsets.zero,
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(6),
                      ),
                      value: remember,
                      onChanged: (value) =>
                          setDialogState(() => remember = value ?? false),
                      title: const Text('不再询问'),
                      controlAffinity: ListTileControlAffinity.leading,
                    ),
                  ],
                ),
              ),
              actions: [
                TextButton(
                  onPressed: () => Navigator.of(context).pop(),
                  child: const Text('取消'),
                ),
                TextButton(
                  onPressed: () => Navigator.of(context).pop(
                    _EmptyPhotoDeleteChoice(
                      deletePhotos: false,
                      remember: remember,
                    ),
                  ),
                  child: const Text('不删除'),
                ),
                FilledButton(
                  style: FilledButton.styleFrom(
                    minimumSize: const Size(48, 48),
                    padding: const EdgeInsets.symmetric(
                      horizontal: 20,
                      vertical: 10,
                    ),
                    backgroundColor: scheme.error,
                    foregroundColor: scheme.onError,
                  ),
                  onPressed: () => Navigator.of(context).pop(
                    _EmptyPhotoDeleteChoice(
                      deletePhotos: true,
                      remember: remember,
                    ),
                  ),
                  child: const Text('删除'),
                ),
              ],
            );
          },
        );
      },
    );
  }

  Future<bool?> _showUnvalidatedEmptyPhotoDeleteDialog(
    int unvalidatedEmptyPhotoCount,
  ) {
    return showDialog<bool>(
      context: context,
      builder: (context) {
        final scheme = Theme.of(context).colorScheme;
        return AlertDialog(
          insetPadding: const EdgeInsets.all(16),
          title: NeriDialogTitle(
            icon: Icons.delete_forever_rounded,
            title: '删除未校验的空照片？',
            danger: true,
          ),
          content: SizedBox(
            width: 420,
            child: Text(
              '其中有 $unvalidatedEmptyPhotoCount 张空照片尚未人工校验。'
              '是否仍在导出表格成功后删除这些源照片？此操作无法撤销。',
            ),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(context).pop(),
              child: const Text('取消'),
            ),
            TextButton(
              onPressed: () => Navigator.of(context).pop(false),
              child: const Text('不删除'),
            ),
            FilledButton(
              style: FilledButton.styleFrom(
                minimumSize: const Size(48, 48),
                padding: const EdgeInsets.symmetric(
                  horizontal: 20,
                  vertical: 10,
                ),
                backgroundColor: scheme.error,
                foregroundColor: scheme.onError,
              ),
              onPressed: () => Navigator.of(context).pop(true),
              child: const Text('删除'),
            ),
          ],
        );
      },
    );
  }

  Future<_ExportScopeChoice?> _resolveExportScope() {
    final current = widget.inputPath;
    final root = widget.rootInputPath;
    final normalizedRoot = root
        .replaceAll('\\', '/')
        .replaceAll(RegExp(r'/+$'), '')
        .toLowerCase();
    final normalizedCurrent = current
        .replaceAll('\\', '/')
        .replaceAll(RegExp(r'/+$'), '')
        .toLowerCase();
    if (root.isEmpty || !normalizedCurrent.startsWith('$normalizedRoot/')) {
      return Future.value(
        _ExportScopeChoice(inputPath: current, perDirectory: false),
      );
    }
    return showDialog<_ExportScopeChoice>(
      context: context,
      builder: (context) => AlertDialog(
        insetPadding: const EdgeInsets.all(16),
        title: NeriDialogTitle(
          icon: Icons.drive_folder_upload_rounded,
          title: '选择导出范围',
        ),
        content: const SizedBox(
          width: 420,
          child: Text('当前选中的是子文件夹。仅导出当前子文件夹，还是为总文件夹中每个含媒体的目录分别生成表格？'),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(context).pop(),
            child: const Text('取消'),
          ),
          FilledButton(
            onPressed: () => Navigator.of(
              context,
            ).pop(_ExportScopeChoice(inputPath: current, perDirectory: false)),
            child: const Text('仅导出当前子文件夹'),
          ),
          TextButton(
            onPressed: () => Navigator.of(
              context,
            ).pop(_ExportScopeChoice(inputPath: root, perDirectory: true)),
            child: const Text('导出全部目录'),
          ),
        ],
      ),
    );
  }

  Future<String?> _resolveExportFormat() async {
    final mode = normalizeExportFormatMode(widget.exportFormatMode);
    if (mode != 'ask') return mode;
    var remember = false;
    final choice = await showDialog<_ExportFormatChoice>(
      context: context,
      builder: (context) => StatefulBuilder(
        builder: (context, setDialogState) => AlertDialog(
          insetPadding: const EdgeInsets.all(16),
          title: NeriDialogTitle(
            icon: Icons.table_chart_rounded,
            title: '选择导出格式',
          ),
          content: SizedBox(width: 420, child: const Text('请选择校验表格的导出格式。')),
          actionsPadding: const EdgeInsets.fromLTRB(16, 0, 16, 12),
          actions: [
            Row(
              children: [
                InkWell(
                  onTap: () => setDialogState(() => remember = !remember),
                  borderRadius: BorderRadius.circular(6),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Checkbox(
                        value: remember,
                        materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
                        visualDensity: VisualDensity.compact,
                        onChanged: (value) =>
                            setDialogState(() => remember = value ?? false),
                      ),
                      const SizedBox(width: 4),
                      const Text('不再询问'),
                    ],
                  ),
                ),
                const Spacer(),
                TextButton(
                  onPressed: () => Navigator.of(context).pop(),
                  child: const Text('取消'),
                ),
                FilledButton(
                  onPressed: () => Navigator.of(
                    context,
                  ).pop(_ExportFormatChoice(format: 'csv', remember: remember)),
                  child: const Text('CSV'),
                ),
                TextButton(
                  onPressed: () => Navigator.of(context).pop(
                    _ExportFormatChoice(format: 'excel', remember: remember),
                  ),
                  child: const Text('Excel'),
                ),
              ],
            ),
          ],
        ),
      ),
    );
    if (choice == null) return null;
    if (choice.remember) {
      try {
        await widget.onExportFormatModeChanged(choice.format);
      } catch (error) {
        if (mounted) _showSnackBar('保存导出格式偏好失败：$error');
      }
    }
    return choice.format;
  }

  Future<void> _exportData() async {
    if (_exporting) return;
    final initialPath = widget.inputPath;
    setState(() => _exporting = true);
    try {
      final scope = await _resolveExportScope();
      if (!mounted || scope == null || widget.inputPath != initialPath) {
        return;
      }
      final fileFormat = await _resolveExportFormat();
      if (!mounted || fileFormat == null || widget.inputPath != initialPath) {
        return;
      }
      final exportItems = scope.perDirectory ? widget.rootItems : widget.items;
      final deleteEmptyPhotos = await _resolveEmptyPhotoDelete(exportItems);
      if (!mounted ||
          deleteEmptyPhotos == null ||
          widget.inputPath != initialPath) {
        return;
      }
      final exportFavoritePhotos = await _resolveFavoritePhotoExport(
        exportItems,
      );
      if (!mounted ||
          exportFavoritePhotos == null ||
          widget.inputPath != initialPath) {
        return;
      }
      final confidenceSettings = Map<String, double>.from(
        _savedConfidenceSettings,
      );
      confidenceSettings.putIfAbsent(_globalSpecies, () => 0.25);
      final favoritePhotoPaths = exportFavoritePhotos
          ? _favoriteMediaItemsForExport(
              exportItems,
            ).map((item) => item.path).toList()
          : const <String>[];
      final emptyPhotoPaths = deleteEmptyPhotos
          ? _emptyImageItemsForExport(
              exportItems,
            ).map((item) => item.path).toList()
          : const <String>[];
      final result = await widget.apiClient.exportValidationData(
        inputPath: scope.inputPath,
        fileFormat: fileFormat,
        perDirectory: scope.perDirectory,
        columnsToExport: widget.exportColumns.isEmpty
            ? validationExportColumns
            : widget.exportColumns,
        confidenceSettings: confidenceSettings,
        minFrameRatio: _minFrameRatio,
        exportFavoritePhotos: exportFavoritePhotos,
        favoritePhotoPaths: favoritePhotoPaths,
        deleteEmptyPhotos: deleteEmptyPhotos,
        emptyPhotoPaths: emptyPhotoPaths,
      );
      if (!mounted) return;
      final outputPaths = result.outputPaths.isEmpty
          ? [result.outputPath]
          : result.outputPaths;
      final batch = outputPaths.length > 1;
      final favoriteMessage =
          result.favoriteExportedCount > 0 &&
              (result.favoriteOutputDir?.isNotEmpty ?? false)
          ? batch
                ? '\n已同步导出 ${result.favoriteExportedCount} 个收藏媒体文件到对应表格目录'
                : '\n已同步导出 ${result.favoriteExportedCount} 个收藏媒体文件到 ${result.favoriteOutputDir}'
          : '';
      final deleteMessage = result.deletedEmptyPhotoCount > 0
          ? '\n已删除 ${result.deletedEmptyPhotoCount} 张空照片'
          : '';
      final deleteFailedMessage = result.emptyPhotoDeleteFailedCount > 0
          ? '\n${result.emptyPhotoDeleteFailedCount} 张空照片删除失败'
          : '';
      if (result.deletedEmptyPhotoCount > 0) {
        try {
          await widget.onRefresh();
        } catch (_) {
          // 目录监听和下次进入页面仍会重新扫描，导出结果不受刷新失败影响。
        }
      }
      if (!mounted) return;
      final summary = batch
          ? '已生成 ${outputPaths.length} 份表格，共 ${result.exportedCount} 条记录，保存在各媒体目录'
          : '已导出 ${result.exportedCount} 条记录到 ${result.outputPath}';
      final excluded = result.excludedBoxCount > 0
          ? '\n已自动排除 ${result.excludedBoxCount} 个固定误检框，涉及 ${result.excludedFileCount} 个文件'
          : '';
      _showSnackBar(
        '$summary$excluded$favoriteMessage$deleteMessage$deleteFailedMessage',
        actionLabel: '打开',
        onAction: () =>
            widget.onOpenExternal(batch ? scope.inputPath : result.outputPath),
      );
    } catch (error) {
      if (!mounted) return;
      _showSnackBar('导出失败：$error');
    } finally {
      if (mounted) setState(() => _exporting = false);
    }
  }

  List<_ValidationFileRow> _visibleRows(List<_SpeciesBucket> buckets) {
    if (_selectedBucketKey == null) return const [];
    final bucket = _selectedBucketFrom(buckets);
    final rows = <_ValidationFileRow>[];
    var visibleGroupIndex = 0;

    for (var index = 0; index < bucket.groups.length; index++) {
      final group = bucket.groups[index];
      if (group.items.isEmpty) continue;

      final signature = _groupSignature(group);
      final globalGroupIndex = _globalGroupIndexForSignature(
        signature,
        fallback: index,
      );
      final expanded = _expandedGroupSignatures.contains(signature);
      final isGroup = _useCollapsedGroups && group.items.length > 1;

      if (isGroup) {
        final representative = _preferredGroupItem(group);
        rows.add(
          _ValidationFileRow(
            item: representative,
            isGroupHeader: true,
            groupExpanded: expanded,
            group: group,
            groupIndex: globalGroupIndex,
            visibleGroupIndex: visibleGroupIndex,
          ),
        );

        if (expanded) {
          for (final item in group.items) {
            rows.add(
              _ValidationFileRow(
                item: item,
                isGroupHeader: false,
                groupExpanded: true,
                group: group,
                groupIndex: globalGroupIndex,
                visibleGroupIndex: visibleGroupIndex,
              ),
            );
          }
        }
      } else {
        for (final item in group.items) {
          rows.add(
            _ValidationFileRow(
              item: item,
              isGroupHeader: false,
              groupExpanded: false,
              group: group,
              groupIndex: globalGroupIndex,
              visibleGroupIndex: visibleGroupIndex,
            ),
          );
        }
      }
      visibleGroupIndex++;
    }
    return rows;
  }

  List<DetectionItem> _itemsFromRows(List<_ValidationFileRow> rows) {
    final items = <DetectionItem>[];
    for (final row in rows) {
      if (row.isGroupHeader) {
        if (!row.groupExpanded) {
          items.add(row.item);
        }
      } else {
        items.add(row.item);
      }
    }
    return items;
  }

  int _selectedPhotoRowIndex(List<_ValidationFileRow> rows) {
    final selectedPath = _selectedPath;
    if (selectedPath != null) {
      final itemIndex = rows.indexWhere(
        (row) => !row.isGroupHeader && row.item.path == selectedPath,
      );
      if (itemIndex >= 0) return itemIndex;

      final selectedGroupSignature = _groupSignatureForPath(selectedPath);
      final headerIndex = rows.indexWhere(
        (row) =>
            row.isGroupHeader && row.group.signature == selectedGroupSignature,
      );
      if (headerIndex >= 0) return headerIndex;
    }
    final selectedGroupSignatures = _computeSelectedGroupSignatures();
    return rows.indexWhere(
      (row) =>
          _isRowSelected(row, selectedGroupSignatures: selectedGroupSignatures),
    );
  }

  bool _hasVisibleSelection(List<_ValidationFileRow> rows) {
    final selectedGroupSignatures = _computeSelectedGroupSignatures();
    return rows.any(
      (row) =>
          _isRowSelected(row, selectedGroupSignatures: selectedGroupSignatures),
    );
  }

  void _applyRowSelection(_ValidationFileRow row) {
    _selectedPath = row.item.path;
    _selectedPaths
      ..clear()
      ..add(row.item.path);
    _selectionAnchorPath = row.item.path;
    _setSelectedGroupFromRow(row);
  }

  DetectionItem _selectedItemFromRows(List<_ValidationFileRow> rows) {
    if (rows.isEmpty) {
      if (widget.items.isEmpty) {
        throw StateError('No validation item is available.');
      }
      return widget.items.first;
    }
    if (_selectedPath != null) {
      final selectedItem = _itemByPath(_selectedPath!);
      if (selectedItem != null) return selectedItem;
    }
    final selectedGroupSignatures = _computeSelectedGroupSignatures();
    for (final row in rows) {
      if (!row.isGroupHeader &&
          _isRowSelected(
            row,
            selectedGroupSignatures: selectedGroupSignatures,
          )) {
        return row.item;
      }
    }
    for (final row in rows) {
      if (_isRowSelected(
        row,
        selectedGroupSignatures: selectedGroupSignatures,
      )) {
        return row.item;
      }
    }
    return rows.first.item;
  }

  DetectionItem? _itemByPath(String path) {
    return _bucketCacheItemByPath[path];
  }

  bool _isRowSelected(
    _ValidationFileRow row, {
    Set<String>? selectedGroupSignatures,
  }) {
    if (row.isGroupHeader) {
      final groupHasActivePath =
          _selectedPath != null &&
          _groupSignatureForPath(_selectedPath) == row.group.signature;
      final groupHasSelectedPath = selectedGroupSignatures != null
          ? selectedGroupSignatures.contains(row.group.signature)
          : _selectedPaths.any(
              (path) => _groupSignatureForPath(path) == row.group.signature,
            );
      if (!row.groupExpanded) {
        return groupHasActivePath || groupHasSelectedPath;
      }
      return _selectedGroupSignature == row.group.signature ||
          groupHasActivePath ||
          groupHasSelectedPath;
    }
    return row.item.path == _selectedPath ||
        _selectedPaths.contains(row.item.path);
  }

  Set<String> _computeSelectedGroupSignatures() {
    final signatures = <String>{};
    for (final path in _selectedPaths) {
      final signature = _groupSignatureForPath(path);
      if (signature != null) signatures.add(signature);
    }
    return signatures;
  }
}

class _ValidationPreparationCancelled implements Exception {}

class _ValidationWorkBudget {
  _ValidationWorkBudget(this.cancelled);
  final bool Function() cancelled;
  final Stopwatch watch = Stopwatch()..start();

  Future<void> checkpoint({bool force = false}) async {
    if (cancelled()) throw _ValidationPreparationCancelled();
    if (force || watch.elapsedMilliseconds >= 8) {
      await Future<void>.delayed(const Duration(milliseconds: 1));
      if (cancelled()) throw _ValidationPreparationCancelled();
      watch.reset();
    }
  }
}

class _ValidationPanel extends StatelessWidget {
  const _ValidationPanel({required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) {
    return Card.filled(
      margin: EdgeInsets.zero,
      color: Theme.of(context).colorScheme.surfaceContainerLow,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
      child: child,
    );
  }
}

class _BatchMenuItem extends StatelessWidget {
  const _BatchMenuItem({required this.label, required this.count});

  final String label;
  final int count;

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Text(label),
        const SizedBox(width: 10),
        Text(
          '$count',
          style: TextStyle(color: Theme.of(context).colorScheme.primary),
        ),
      ],
    );
  }
}

bool _isRejectedSpeciesName(String species) {
  final name = species.trim();
  return name == '噪声' ||
      name.toLowerCase() == 'unknown' ||
      RegExp(r'^簇\d+$').hasMatch(name) ||
      name.contains('拒识') ||
      name.startsWith('未知物种 #') ||
      name.startsWith('新模式候选 #');
}

typedef _BucketLabel = ({String key, String title, ValidationTargets targets});

class _SpeciesBucket {
  _SpeciesBucket({
    required this.key,
    required this.isValidated,
    required this.species,
    required this.items,
    required this.groups,
    this.targets = const ValidationTargets(),
  });

  factory _SpeciesBucket.empty() {
    return _SpeciesBucket(
      key: '',
      isValidated: false,
      species: '',
      items: const <DetectionItem>[],
      groups: const <_ValidationMediaGroup>[],
    );
  }

  final String key;
  final bool isValidated;
  final String species;
  final List<DetectionItem> items;
  final List<_ValidationMediaGroup> groups;
  final ValidationTargets targets;
  int? get clusterNumber => targets.clusters.firstOrNull;
  bool get isFalsePositive => key.contains('::fp::');
  bool get isAnnotationConflict =>
      key.endsWith('::annotation_review::conflict');
  bool get isAnnotationRisk => key.endsWith('::annotation_review::risk');
  bool get isAnnotationReview => isAnnotationConflict || isAnnotationRisk;
  String? get annotationReviewKind => isAnnotationConflict
      ? 'conflict'
      : isAnnotationRisk
      ? 'risk'
      : null;
  String? get clusterId =>
      clusterNumber == null || key.contains('hdbscan::group::')
      ? null
      : key.split('::').last;

  late final int _sortPriority = _priority();
  late final String sortName = PinyinHelper.getPinyinE(
    species,
    separator: '',
  ).toLowerCase();

  int _priority() {
    if (isAnnotationConflict) return -2;
    if (isAnnotationRisk) return -1;
    if (isFalsePositive) return 3;
    if (isValidated) return 6;
    final names = species
        .split(RegExp('[,，、]'))
        .map((name) => name.trim())
        .where(
          (name) =>
              name.isNotEmpty && name != '空' && name.toLowerCase() != 'empty',
        )
        .toList();
    if (names.isEmpty) return 5;
    final rejected = names.any(_isRejectedSpeciesName);
    final known = names.any(
      (name) =>
          !_isRejectedSpeciesName(name) &&
          !const {'未检测', '错误', '需人工校验'}.contains(name),
    );
    if (known) return rejected ? 1 : 0;
    if (clusterNumber != null) return 2;
    if (species.contains('噪声') ||
        species.contains('拒识（未成簇）') ||
        species.contains('拒识（噪声/证据不足）')) {
      return 3;
    }
    return 4;
  }

  static final RegExp _clusterNumberPattern = RegExp(r'簇(?:\s*#)?(\d+)');
  static final RegExp _clusterPrefixSplitter = RegExp('拒识簇 #|拒识（簇');

  static int compare(_SpeciesBucket a, _SpeciesBucket b) {
    final priority = a._sortPriority.compareTo(b._sortPriority);
    if (priority != 0) return priority;
    final aNumbers = _clusterNumberPattern
        .allMatches(a.species)
        .map((m) => int.parse(m[1]!))
        .toList();
    final bNumbers = _clusterNumberPattern
        .allMatches(b.species)
        .map((m) => int.parse(m[1]!))
        .toList();
    if (aNumbers.isNotEmpty && bNumbers.isNotEmpty && a._sortPriority == 2) {
      for (var i = 0; i < aNumbers.length && i < bNumbers.length; i++) {
        final number = aNumbers[i].compareTo(bNumbers[i]);
        if (number != 0) return number;
      }
      final length = aNumbers.length.compareTo(bNumbers.length);
      if (length != 0) return length;
    }
    if (a.clusterNumber != null &&
        b.clusterNumber != null &&
        a.species.split(_clusterPrefixSplitter).first ==
            b.species.split(_clusterPrefixSplitter).first) {
      final cluster = a.clusterNumber!.compareTo(b.clusterNumber!);
      if (cluster != 0) return cluster;
    }
    final species = a.species.compareTo(b.species);
    if (species != 0) return species;
    if (a.isValidated != b.isValidated) return a.isValidated ? -1 : 1;
    return a.key.compareTo(b.key);
  }
}

class _ValidationMediaGroup {
  _ValidationMediaGroup(this.items)
    : signature = items.map((item) => item.path).join('\u001e');

  final List<DetectionItem> items;
  final String signature;
}

// 新增 _ValidationFileRow 类
class _ValidationFileRow {
  const _ValidationFileRow({
    required this.item,
    required this.isGroupHeader,
    required this.groupExpanded,
    required this.group,
    required this.groupIndex,
    required this.visibleGroupIndex,
  });

  final DetectionItem item;
  final bool isGroupHeader;
  final bool groupExpanded;
  final _ValidationMediaGroup group;
  final int groupIndex;
  final int visibleGroupIndex;
}

class _ValidationGroupIndexEntry {
  const _ValidationGroupIndexEntry({
    required this.index,
    required this.group,
    required this.signature,
  });

  final int index;
  final _ValidationMediaGroup group;
  final String signature;
}

class _ValidationGroupContext {
  const _ValidationGroupContext({
    required this.index,
    required this.group,
    required this.signature,
    required this.expanded,
  });

  final int index;
  final _ValidationMediaGroup group;
  final String signature;
  final bool expanded;
}

class _SpeciesVote {
  int count = 0;
  int validatedCount = 0;
}

class _MediaTimestampCacheEntry {
  const _MediaTimestampCacheEntry({
    required this.cacheKey,
    required this.timestamp,
  });

  final String cacheKey;
  final DateTime? timestamp;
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

class _OtherSpeciesDraft {
  const _OtherSpeciesDraft({
    required this.speciesName,
    required this.speciesCount,
    required this.speciesType,
    required this.remark,
  });

  final String speciesName;
  final String speciesCount;
  final String speciesType;
  final String remark;
}

class _FavoritePhotoExportChoice {
  const _FavoritePhotoExportChoice({
    required this.exportPhotos,
    required this.remember,
  });

  final bool exportPhotos;
  final bool remember;
}

class _ExportScopeChoice {
  const _ExportScopeChoice({
    required this.inputPath,
    required this.perDirectory,
  });

  final String inputPath;
  final bool perDirectory;
}

class _ExportFormatChoice {
  const _ExportFormatChoice({required this.format, required this.remember});

  final String format;
  final bool remember;
}

class _EmptyPhotoDeleteChoice {
  const _EmptyPhotoDeleteChoice({
    required this.deletePhotos,
    required this.remember,
  });

  final bool deletePhotos;
  final bool remember;
}

class _RestoreDinoBoxDialog extends StatefulWidget {
  const _RestoreDinoBoxDialog({
    required this.review,
    required this.boxTitle,
    required this.bboxSummary,
    required this.reliableSpecies,
    required this.search,
  });

  final AnnotationReview? review;
  final String boxTitle;
  final String bboxSummary;
  final String? reliableSpecies;
  final SpeciesSearchIndex search;

  @override
  State<_RestoreDinoBoxDialog> createState() => _RestoreDinoBoxDialogState();
}

class _RestoreDinoBoxDialogState extends State<_RestoreDinoBoxDialog> {
  late final TextEditingController _speciesController;
  late final bool _requiresSpecies;
  late String _lastText;

  @override
  void initState() {
    super.initState();
    final reliable = widget.reliableSpecies?.trim() ?? '';
    _requiresSpecies = reliable.isEmpty;
    _lastText = reliable;
    _speciesController = TextEditingController(text: reliable);
    _speciesController.addListener(_onSpeciesChanged);
  }

  void _onSpeciesChanged() {
    if (_lastText == _speciesController.text) return;
    _lastText = _speciesController.text;
    if (mounted) setState(() {});
  }

  void _submit() {
    final value = widget.search.resolve(_speciesController.text);
    if (value == null || (_requiresSpecies && value.isEmpty)) return;
    Navigator.of(context).pop(value);
  }

  @override
  void dispose() {
    _speciesController.removeListener(_onSpeciesChanged);
    _speciesController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final resolved = widget.search.resolve(_speciesController.text);
    final canSubmit =
        resolved != null && (!_requiresSpecies || resolved.isNotEmpty);
    return AlertDialog(
      key: const ValueKey('dino-restore-box-dialog'),
      title: const Text('恢复此框为有效目标'),
      content: SizedBox(
        width: 420,
        child: RoundedScrollViewport.singleChild(
          radius: 12,
          padding: const EdgeInsets.symmetric(vertical: 6),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              if (widget.review != null) ...[
                AnnotationReviewBanner(review: widget.review),
                const SizedBox(height: 12),
              ],
              Text(
                widget.boxTitle,
                style: const TextStyle(fontWeight: FontWeight.w600),
              ),
              const SizedBox(height: 4),
              Text(
                '边界框：${widget.bboxSummary}',
                style: Theme.of(context).textTheme.bodySmall,
              ),
              const SizedBox(height: 12),
              SpeciesAutocomplete(
                fieldKey: const ValueKey('dino-restore-species-field'),
                index: widget.search,
                direction: OptionsViewOpenDirection.up,
                controller: _speciesController,
                autofocus: true,
                onSubmitted: (_) => _submit(),
                decoration: InputDecoration(
                  labelText: _requiresSpecies ? '物种名称（必填）' : '物种名称（可选，可修改）',
                  hintText: '输入物种名、拼音或首字母',
                  helperText: resolved == null
                      ? '请选择候选物种，或继续输入名称。'
                      : resolved != _speciesController.text.trim()
                      ? '将恢复为“$resolved”'
                      : _requiresSpecies
                      ? '支持首字母、全拼和简拼，例如 zyt、zhongya。'
                      : '已优先带入整图标注，可按需修改；清空则不指定物种。',
                  helperMaxLines: 3,
                  border: const OutlineInputBorder(),
                ),
              ),
            ],
          ),
        ),
      ),
      actions: [
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text('取消'),
        ),
        FilledButton(
          key: const ValueKey('dino-restore-confirm'),
          onPressed: canSubmit ? _submit : null,
          child: const Text('确认恢复'),
        ),
      ],
    );
  }
}

class _OtherSpeciesDialog extends StatefulWidget {
  const _OtherSpeciesDialog({
    this.boxOnly = false,
    required this.initialSpecies,
    required this.initialCount,
    required this.initialType,
    required this.initialRemark,
    required this.speciesTypes,
    required this.speciesUsageCounts,
    required this.speciesOptions,
  });

  final String initialSpecies;
  final bool boxOnly;
  final String initialCount;
  final String initialType;
  final String initialRemark;
  final Map<String, String> speciesTypes;
  final Map<String, int> speciesUsageCounts;
  final List<String> speciesOptions;

  @override
  State<_OtherSpeciesDialog> createState() => _OtherSpeciesDialogState();
}

class _OtherSpeciesDialogState extends State<_OtherSpeciesDialog> {
  late final TextEditingController speciesController;
  late final TextEditingController countController;
  late final TextEditingController typeController;
  late final TextEditingController remarkController;

  late final FocusNode _speciesFocusNode;

  List<String> _suggestions = [];
  late final _search = SpeciesSearchIndex([
    ...widget.speciesTypes.keys,
    ...widget.speciesOptions,
  ], usageCounts: widget.speciesUsageCounts);

  @override
  void initState() {
    super.initState();
    speciesController = TextEditingController(text: widget.initialSpecies);
    countController = TextEditingController(text: widget.initialCount);
    typeController = TextEditingController(text: widget.initialType);
    remarkController = TextEditingController(text: widget.initialRemark);

    _speciesFocusNode = FocusNode();

    speciesController.addListener(_onSpeciesChanged);
  }

  @override
  void dispose() {
    speciesController.removeListener(_onSpeciesChanged);
    speciesController.dispose();
    countController.dispose();
    typeController.dispose();
    remarkController.dispose();
    _speciesFocusNode.dispose();
    super.dispose();
  }

  List<String> _getMatches(String input) =>
      input.trim().isEmpty ? const [] : _search.search(input, limit: 8);

  int get _activePart {
    final text = speciesController.text;
    final cursor = speciesController.selection.start;
    final end = cursor < 0 || cursor > text.length ? text.length : cursor;
    return RegExp(r'[,，]').allMatches(text.substring(0, end)).length;
  }

  void _onSpeciesChanged() {
    final text = speciesController.text;
    if (text.isEmpty) {
      setState(() => _suggestions = []);
      typeController.text = '';
      countController.text = '';
      return;
    }

    final parts = text.split(RegExp(r'[,，]'));
    final currentWord = parts[_activePart];

    setState(() {
      _suggestions = _getMatches(currentWord);
    });

    if (text.endsWith(',') || text.endsWith('，')) {
      bool changed = false;
      final resolvedParts = <String>[];

      for (int i = 0; i < parts.length - 1; i++) {
        final part = parts[i].trim();
        final matched = _search.resolve(part);
        if (matched != null && matched != part) {
          resolvedParts.add(matched);
          changed = true;
        } else {
          resolvedParts.add(part);
        }
      }

      if (changed) {
        final newText = '${resolvedParts.join(', ')}, ';
        if (newText.replaceAll(' ', '') != text.replaceAll(' ', '')) {
          speciesController.value = TextEditingValue(
            text: newText,
            selection: TextSelection.collapsed(offset: newText.length),
          );
          return;
        }
      }
    }

    final activeSpecies = <String>[];
    for (final part in parts) {
      final p = part.trim();
      if (p.isEmpty) continue;

      activeSpecies.add(_search.resolve(p) ?? p);
    }

    final validEntities = activeSpecies
        .where((e) => e != '空' && e != '未知鸟')
        .toList();

    if (validEntities.isNotEmpty) {
      final resolvedTypes = <String>[];
      for (final s in validEntities) {
        final type = widget.speciesTypes[s];
        resolvedTypes.add((type != null && type.isNotEmpty) ? type : '待补全');
      }
      final newTypeStr = resolvedTypes.join(',');
      if (typeController.text != newTypeStr) {
        typeController.text = newTypeStr;
      }
    } else {
      typeController.text = activeSpecies.isNotEmpty ? '待补全' : '';
    }

    if (validEntities.isNotEmpty) {
      final currentCounts = countController.text
          .split(',')
          .map((e) => e.trim())
          .where((e) => e.isNotEmpty)
          .toList();
      final newCounts = <String>[];

      for (int i = 0; i < validEntities.length; i++) {
        if (i < currentCounts.length) {
          final parsed = int.tryParse(currentCounts[i]);
          if (parsed != null && parsed > 0) {
            newCounts.add(currentCounts[i]);
          } else {
            newCounts.add('1');
          }
        } else {
          newCounts.add('1');
        }
      }

      final newCountStr = newCounts.join(',');
      if (countController.text != newCountStr) {
        countController.text = newCountStr;
      }
    } else {
      if (activeSpecies.contains('空')) {
        countController.text = '空';
      } else if (activeSpecies.contains('未知鸟')) {
        countController.text = '1';
      } else {
        countController.text = '';
      }
    }
  }

  void _onSuggestionTapped(String species) {
    final text = speciesController.text;
    final parts = text.split(RegExp(r'[,，]'));

    final index = _activePart;
    parts[index] = species;
    final newText = widget.boxOnly
        ? species
        : index == parts.length - 1
        ? '${parts.join(', ')}, '
        : parts.join(',');
    speciesController.value = TextEditingValue(
      text: newText,
      selection: TextSelection.collapsed(offset: newText.length),
    );
  }

  void _submit() {
    final text = speciesController.text;
    final parts = text.split(RegExp(r'[,，]'));
    final finalSpeciesList = <String>[];

    var start = 0;
    for (final part in parts) {
      final p = part.trim();
      final offset = start + part.indexOf(p);
      start += part.length + 1;
      if (p.isEmpty) continue;
      final resolved = _search.resolve(p);
      if (resolved == null) {
        _speciesFocusNode.requestFocus();
        speciesController.selection = TextSelection(
          baseOffset: offset,
          extentOffset: offset + p.length,
        );
        setState(() => _suggestions = _getMatches(p));
        return;
      }
      finalSpeciesList.add(resolved);
    }

    Navigator.of(context).pop(
      _OtherSpeciesDraft(
        speciesName: finalSpeciesList.join(','),
        speciesCount: countController.text.trim(),
        speciesType: typeController.text.trim(),
        remark: remarkController.text.trim(),
      ),
    );
  }

  KeyEventResult _handleKeyEvent(FocusNode node, KeyEvent event) {
    if (event is! KeyDownEvent) return KeyEventResult.ignored;

    if (event.logicalKey == LogicalKeyboardKey.enter ||
        event.logicalKey == LogicalKeyboardKey.numpadEnter) {
      if (HardwareKeyboard.instance.logicalKeysPressed.contains(
            LogicalKeyboardKey.shiftLeft,
          ) ||
          HardwareKeyboard.instance.logicalKeysPressed.contains(
            LogicalKeyboardKey.shiftRight,
          )) {
        return KeyEventResult.ignored;
      }

      if (_speciesFocusNode.hasFocus) {
        final text = speciesController.text;
        final parts = text.split(RegExp(r'[,，]'));
        final currentWord = parts[_activePart].trim();

        if (currentWord.isNotEmpty && _suggestions.isNotEmpty) {
          _onSuggestionTapped(_suggestions.first);
          _speciesFocusNode.requestFocus();
        } else {
          _submit();
        }
        return KeyEventResult.handled;
      } else {
        _submit();
        return KeyEventResult.handled;
      }
    }
    return KeyEventResult.ignored;
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Focus(
      onKeyEvent: _handleKeyEvent,
      child: AlertDialog(
        insetPadding: const EdgeInsets.all(16),
        title: NeriDialogTitle(
          icon: Icons.edit_note_rounded,
          title: widget.boxOnly ? '修改物种' : '其他标注',
        ),
        content: SizedBox(
          width: 380,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              TextField(
                controller: speciesController,
                focusNode: _speciesFocusNode,
                autofocus: true,
                inputFormatters: widget.boxOnly
                    ? [FilteringTextInputFormatter.deny(RegExp(r'[,，、;；]'))]
                    : null,
                decoration: InputDecoration(
                  labelText: widget.boxOnly ? '物种名称' : '物种名称（多种用逗号分隔）',
                  hintText: '输入物种名、拼音或首字母',
                ),
              ),

              AnimatedSize(
                duration: MediaQuery.disableAnimationsOf(context)
                    ? Duration.zero
                    : const Duration(milliseconds: 200),
                child: _suggestions.isEmpty
                    ? const SizedBox.shrink()
                    : Padding(
                        padding: const EdgeInsets.only(top: 10.0, bottom: 4.0),
                        child: Wrap(
                          spacing: 8.0,
                          runSpacing: 8.0,
                          children: _suggestions.take(8).map((species) {
                            return ActionChip(
                              label: Text(
                                species,
                                style: const TextStyle(fontSize: 13),
                              ),
                              visualDensity: VisualDensity.compact,
                              shape: RoundedRectangleBorder(
                                borderRadius: BorderRadius.circular(6),
                              ),
                              backgroundColor: scheme.surfaceContainerLow,
                              side: BorderSide(color: scheme.outlineVariant),
                              onPressed: () => _onSuggestionTapped(species),
                            );
                          }).toList(),
                        ),
                      ),
              ),
              if (!widget.boxOnly) ...[
                const SizedBox(height: 12),
                TextField(
                  controller: countController,
                  decoration: const InputDecoration(labelText: '物种数量'),
                ),
                const SizedBox(height: 12),
                TextField(
                  controller: typeController,
                  decoration: const InputDecoration(labelText: '物种类型'),
                ),
                const SizedBox(height: 12),
                TextField(
                  controller: remarkController,
                  minLines: 2,
                  maxLines: 3,
                  decoration: const InputDecoration(labelText: '备注'),
                ),
              ],
            ],
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(context).pop(),
            child: const Text('取消'),
          ),
          FilledButton(onPressed: _submit, child: const Text('确定')),
        ],
      ),
    );
  }
}
