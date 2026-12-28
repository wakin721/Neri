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
import '../utils/review_quality.dart';
import '../utils/review_quality_backfill.dart';
import '../utils/media_file_types.dart';
import '../utils/quick_mark_sort.dart';
import '../utils/media_display_order.dart';
import '../utils/preview_change_refresh.dart';
import '../utils/validation_cache_delta.dart';
import '../utils/startup_timing.dart';
import '../utils/validation_selection_path_set.dart';
import '../utils/validation_selection_modifiers.dart';
import '../widgets/cluster_batch_review_dialog.dart';
import '../widgets/bucket_review_menu.dart';
import '../widgets/partzoom_review_dialog.dart';
import '../widgets/similar_rejection_search_dialog.dart';
import '../widgets/annotation_review.dart';
import '../widgets/batch_review_layout.dart';
import '../widgets/detection_box_menu.dart';
import '../widgets/detection_media_viewer.dart';
import '../widgets/dino_feature_scatter.dart';
import '../widgets/expressive_dialog.dart';
import '../widgets/quick_mark_panel.dart';
import '../widgets/review_frame_dialog.dart';
import '../widgets/review_preview_pane.dart';
import '../widgets/rounded_scroll_viewport.dart';
import '../widgets/selectable_list_card.dart';
import '../widgets/validation_group_menu.dart';
import '../widgets/workspace_panels.dart';
import '../widgets/workspace_split_metrics.dart';

import 'package:lpinyin/lpinyin.dart';

part 'species_validation_support_part.dart';
part 'species_validation_preparation_part.dart';
part 'species_validation_layout_part.dart';
part 'species_validation_review_part.dart';
part 'species_validation_search_part.dart';
part 'species_validation_scope_part.dart';
part 'species_validation_manual_review_part.dart';
part 'species_validation_anomalies_part.dart';
part 'species_validation_panels_part.dart';
part 'species_validation_selection_part.dart';
part 'species_validation_bucket_selection_part.dart';
part 'species_validation_grouping_part.dart';
part 'species_validation_actions_part.dart';
part 'species_validation_widgets_part.dart';

String? _selectedPath;
String? _selectedBucketKey;
String _selectedQuantity = '1';
bool _showDetections = true;
_ValidationListFocus? _activeList;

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
  late String _selectedSpeciesFilter = widget.boxFilters.selected;
  late Map<String, double> _savedConfidenceSettings = {
    ...widget.boxFilters.thresholds,
  };

  void _publishBoxFilters() => widget.onBoxFiltersChanged?.call((
    selected: _selectedSpeciesFilter,
    thresholds: Map.unmodifiable(_savedConfidenceSettings),
  ));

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

  // 临时状态（标记中、导出中不需要跨界面保存）
  bool _marking = false;
  _SimilarSearchRun? _similarSearch;
  bool? _pageActive;
  int _pageActivationEpoch = 0;
  bool _pauseVideoForDialog = false;
  bool _boxRefreshRunning = false;
  bool _boxRefreshPending = false;
  final Set<String> _pendingBoxRefreshPaths = <String>{};
  String? _reviewProgress;
  bool _reviewSearchActive = false;
  _CameraRefinement? _reviewRefinement;
  VoidCallback? _refreshManualReview;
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
  // Only an explicit click may narrow the scope of a quick mark. Automatic
  // cluster highlighting and score navigation are independent of selection.
  ({String path, DetectionBox box})? _quickBox;
  DetectionBoxFocus? _scoreFocus;
  int _reviewLocationRevision = 0;
  final _multiBucketKeys = <String>{};
  String? _bucketSelectionAnchor;
  String? _revealedReviewPath;
  // Selection, score focus and the display switch affect only the viewer
  // and quick controls. Do not rebuild the directory on each click.
  final _boxViewRevision = ValueNotifier<int>(0);
  int _feedbackOperationSequence = 0;
  final List<_MarkHistoryEntry> _markHistory = <_MarkHistoryEntry>[];
  final List<String> _pendingSpeciesNames = <String>[];
  bool _useBoxCount = true;
  String? _quickScope;
  bool _skipSingleGroupConfirmation = false;
  final List<String> _pendingQuantities = <String>[];
  String? _pendingItemPath;
  final List<String> _sessionQuickMarkHistory = <String>[];
  late final ValidationSelectionPathSet _selectedPaths =
      ValidationSelectionPathSet(_trackedSelectionGroupSignature);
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
  List<_ValidationFileRow> _visibleRowsCache = const <_ValidationFileRow>[];
  DetectionItem? _visibleBoxesItem;
  Object? _visibleBoxesSettings;
  List<DetectionBox> _visibleBoxes = const [];
  List<DetectionItem> _visibleItemsCache = const <DetectionItem>[];
  Object? _visibleRowsBucketIdentity;
  int _visibleRowsRevision = -1;
  bool? _visibleRowsCollapsedGroups;
  Map<String, int> _visibleRowIndexByPath = const <String, int>{};
  Map<String, int> _visibleGroupHeaderIndexBySignature = const <String, int>{};
  int _validationRowsRevision = 0;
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
      _similarSearch == null &&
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

  void _setState(VoidCallback callback) => setState(callback);

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    final normalizedInput = widget.inputPath.trim();
    if (normalizedInput.isNotEmpty && _savedInputPath != widget.inputPath) {
      _savedInputPath = widget.inputPath;
      _selectedPath = null;
      _selectedBucketKey = null;
    }
    if (_requiresPreparation) _startPreparation('initial');
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    final pageActive = TickerMode.valuesOf(context).enabled;
    if (_pageActive == true && !pageActive) {
      _pageActivationEpoch++;
      _similarSearch?.cancel();
      _reviewRefinement?.stop();
    }
    _pageActive = pageActive;
    if (!pageActive && _reviewSearchActive) {
      _abortReviewSearch(updateUi: false);
    }
  }

  @override
  void dispose() {
    _similarSearch?.cancel();
    _reviewRefinement?.stop();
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
    if (widget.groupView != oldWidget.groupView ||
        widget.inputPath != oldWidget.inputPath) {
      _revealedReviewPath = null;
      _clearBucketSelection();
    }
    if (oldWidget.inputPath != widget.inputPath ||
        oldWidget.rootInputPath != widget.rootInputPath ||
        oldWidget.classificationModelPath != widget.classificationModelPath ||
        (!oldWidget.interactionBlocked && widget.interactionBlocked)) {
      _similarSearch?.cancel();
      _reviewRefinement?.stop();
      _clearQuickBox();
    }
    if (oldWidget.boxFilters != widget.boxFilters) {
      _selectedSpeciesFilter = widget.boxFilters.selected;
      _savedConfidenceSettings = {...widget.boxFilters.thresholds};
    }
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
      _quickScope = null;
      _skipSingleGroupConfirmation = false;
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
      _selectedPaths.refreshGroupSignatures();
      _selectedGroupSignature = null;
      _pendingValidationEchoPaths.clear();
    }
    if (oldWidget.refreshVersion != widget.refreshVersion) {
      _pendingValidationEchoPaths.clear();
    }
    if (widget.items.isEmpty) {
      _clearBucketSelection();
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
      _invalidateValidationRows(refreshGroupSignatures: true);
      return;
    }
    if (_preparing) return;
    if (identical(oldWidget.items, widget.items) &&
        oldWidget.inputPath == widget.inputPath &&
        _selectedPath != null) {
      return;
    }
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
                  if (_refreshManualReview == null &&
                      (_reviewSearchActive || _reviewProgress != null))
                    ..._reviewProgressOverlay(context),
                ],
              ),
      ),
    );
  }

  List<Widget> _reviewProgressOverlay(BuildContext context) => [
    const ModalBarrier(dismissible: false, color: Colors.black26),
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
                      child: CircularProgressIndicator(strokeWidth: 2),
                    ),
                    const SizedBox(width: 16),
                    Text(_reviewProgress!),
                  ],
                ),
              ),
            ),
    ),
  ];
}

/// The selected photo may arrive before the full, editable camera snapshot.
class ValidationReadOnlyPreview extends StatelessWidget {
  const ValidationReadOnlyPreview({required this.item, super.key});

  final DetectionItem item;

  @override
  Widget build(BuildContext context) {
    if (item.isCachedPreview ||
        item.path.trim().isEmpty ||
        !isImageFileType(item.fileType)) {
      return const SizedBox.shrink();
    }
    final theme = Theme.of(context);
    final filename = item.filename.trim();
    final photo = ClipRRect(
      borderRadius: BorderRadius.circular(14),
      child: Image.file(
        File(item.path),
        fit: BoxFit.contain,
        cacheWidth: 384,
        errorBuilder: (_, _, _) =>
            const Icon(Icons.image_not_supported_outlined, size: 36),
      ),
    );
    final panel = Card.filled(
      key: const ValueKey('validation-read-only-preview'),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Text('只读预览', style: theme.textTheme.titleMedium),
            const SizedBox(height: 12),
            SizedBox(
              key: const ValueKey('validation-read-only-preview-frame'),
              width: 320,
              height: 180,
              child: photo,
            ),
            if (filename.isNotEmpty)
              Text(filename, maxLines: 1, overflow: TextOverflow.ellipsis),
            const SizedBox(height: 12),
            const LinearProgressIndicator(),
            const SizedBox(height: 8),
            const Text('正在加载待校验列表…'),
          ],
        ),
      ),
    );
    return AbsorbPointer(
      child: ExcludeFocus(
        child: BlockSemantics(
          child: ColoredBox(
            color: theme.colorScheme.surface,
            child: Center(
              child: FittedBox(
                fit: BoxFit.scaleDown,
                child: SizedBox(width: 360, child: panel),
              ),
            ),
          ),
        ),
      ),
    );
  }
}
