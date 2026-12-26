part of 'species_validation_screen.dart';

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
    falsePositiveProtected: box.falsePositiveProtected,
    labelSource: box.labelSource,
    sequencePending: box.sequencePending,
    accepted: box.accepted,
    source: box.source,
    rejectionCluster: box.rejectionCluster,
  );
}

class _FalsePositiveSearchException implements Exception {
  const _FalsePositiveSearchException(this.message);

  final String message;

  @override
  String toString() => message;
}

class SpeciesValidationScreen extends StatefulWidget {
  const SpeciesValidationScreen({
    this.reviewQuality,
    this.groupView = defaultValidationGroupView,
    this.boxFilters = defaultValidationBoxFilters,
    this.onBoxFiltersChanged,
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
  final ReviewQualityBackfill? reviewQuality;
  final ValidationGroupView groupView;
  final ValidationBoxFilters boxFilters;
  final ValueChanged<ValidationBoxFilters>? onBoxFiltersChanged;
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
