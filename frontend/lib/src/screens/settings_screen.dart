import 'dart:async';
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../api_client.dart';
import '../crash_reporter.dart';
import '../crash_watchdog.dart';
import '../frontend_version.dart';
import '../local_debug_logs.dart';
import '../local_maintenance_status.dart';
import '../models/close_behavior.dart';
import '../models/export_result.dart';
import '../models/model_acceleration.dart';
import '../models/settings.dart';
import '../models/theme_settings.dart';
import '../models/video_processing_mode.dart';
import '../privacy/privacy_settings_card.dart';
import '../privacy/training_upload_debug_dialog.dart';
import '../utils/quick_mark_sort.dart';
import '../utils/external_target_launcher.dart';
import '../utils/preview_snapshot_cache.dart';
import '../utils/settings_value_reader.dart';
import '../utils/species_search.dart';
import '../widgets/app_menu_style.dart';
import '../widgets/expressive_dialog.dart';
import '../widgets/overflow_marquee.dart';
import '../widgets/environment_overview.dart';
import '../widgets/rounded_scroll_viewport.dart';
import '../widgets/settings_section.dart';
import '../widgets/settings_progress_indicator.dart';
import '../widgets/dino_learning_status.dart';
import '../widgets/species_autocomplete.dart';
import '../widgets/summary_dialog_button.dart';
import '../widgets/workspace_split_metrics.dart';
import 'model_sync_settings_host.dart';

part 'settings_screen_maintenance_part.dart';
part 'settings_screen_panels_part.dart';
part 'settings_screen_actions_part.dart';
part 'settings_screen_controls_part.dart';
part 'settings_screen_debug_part.dart';
part 'settings_screen_about_part.dart';

const _defaultExportColumns = <String>[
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

const _defaultQuickMarks = <String>[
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

const _defaultQuantityButtons = <String>[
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

const _releaseNotesUrl =
    'https://github.com/wakin721/Neri/blob/nightly/res/demo/README_Update.md';
const _officialWebsiteUrl = 'https://myneri.top/';
const _feedbackUrl = 'https://github.com/wakin721/Neri/issues';
const _sourceCodeUrl = 'https://github.com/wakin721/Neri';
const _debugModeKey = 'debug_mode';
const _debugTapThreshold = 5;
const _debugTapResetDuration = Duration(seconds: 3);
const _autoSaveDelay = Duration(milliseconds: 800);
const _xpuEnabled = false;
const _favoritePhotoExportAsk = 'ask';
const _favoritePhotoExportAlways = 'export';
const _favoritePhotoExportNever = 'skip';
const _emptyPhotoDeleteAsk = 'ask';
const _emptyPhotoDeleteAlways = 'delete';
const _emptyPhotoDeleteNever = 'keep';
const _detectionConfidencePriority = 'detection';
const _classificationConfidencePriority = 'classification';
const _dinoRuntimeChoiceKey = 'dino_runtime_choice';

String _normalizedDinoRuntimeChoice(String? value) {
  return switch (value?.trim().toLowerCase()) {
    'cpu' => 'cpu',
    'gpu' => 'gpu',
    modelAccelerationTensorrtFp16 => modelAccelerationTensorrtFp16,
    _ => 'auto',
  };
}

ModelInfo? _modelInfoForPath(List<ModelInfo> models, String? path) {
  if (path == null || path.isEmpty) return null;
  for (final model in models) {
    if (model.path == path || model.checkpointPath == path) return model;
  }
  return null;
}

bool _supportsVideoAll(ModelInfo? detection, ModelInfo? classification) =>
    (detection?.supportsVideoAll ?? true) &&
    (classification?.supportsVideoAll ?? true);

bool _supportsVideoFast(ModelInfo? detection, ModelInfo? classification) =>
    (detection?.supportsVideoFast ?? true) &&
    (classification?.supportsVideoFast ?? true);

String _videoModeForAcceleration({
  required String videoMode,
  required ModelInfo? detection,
  required ModelInfo? classification,
  required bool tensorRtActive,
}) {
  final normalized = normalizeVideoProcessingMode(videoMode);
  final supportsVideoAll = _supportsVideoAll(
    tensorRtActive ? null : detection,
    classification,
  );
  final supportsVideoFast = _supportsVideoFast(
    tensorRtActive ? null : detection,
    classification,
  );
  if (!supportsVideoAll && normalized == videoProcessingModeAll) {
    return supportsVideoFast
        ? videoProcessingModeFast
        : videoProcessingModeSkip;
  }
  if (!supportsVideoFast && normalized == videoProcessingModeFast) {
    return videoProcessingModeSkip;
  }
  return normalized;
}

typedef SoftwareUpdateCheckCallback =
    Future<void> Function({
      required String channel,
      required String downloadSource,
    });

enum MaintenanceBackendRecoveryResult { ready, notReady, cancelled }

typedef MaintenanceBackendRecoveryCallback =
    Future<MaintenanceBackendRecoveryResult> Function();

class SettingsScreen extends StatefulWidget {
  const SettingsScreen({
    required this.settings,
    required this.autoGroupInferredBurstSize,
    required this.apiClient,
    required this.themeNotifier,
    required this.onUpdateTheme,
    required this.closeBehavior,
    required this.onCloseBehaviorChanged,
    required this.onSaveSettings,
    required this.onCheckForUpdates,
    required this.onShowMessage,
    this.maintenanceStatusStore,
    this.onRecoverBackendAfterMaintenanceInterruption,
    this.onOpenDinoCandidateValidation,
    this.onManageCameraMemory,
    this.onOpenGuide,
    this.isActive = true,
    this.backendReady = true,
    this.backendGeneration = 0,
    super.key,
  });

  final NeriSettings? settings;
  final int? autoGroupInferredBurstSize;
  final NeriApiClient apiClient;
  final ValueNotifier<ThemeSettings> themeNotifier;
  final ValueChanged<ThemeSettings> onUpdateTheme;
  final String closeBehavior;
  final ValueChanged<String> onCloseBehaviorChanged;
  final Future<void> Function(Map<String, dynamic> settings) onSaveSettings;
  final SoftwareUpdateCheckCallback onCheckForUpdates;
  final ValueChanged<String> onShowMessage;
  final LocalMaintenanceStatusStore? maintenanceStatusStore;
  final MaintenanceBackendRecoveryCallback?
  onRecoverBackendAfterMaintenanceInterruption;
  final ValueChanged<Set<String>>? onOpenDinoCandidateValidation;
  final VoidCallback? onManageCameraMemory;
  final VoidCallback? onOpenGuide;
  final bool isActive;
  final bool backendReady;
  final int backendGeneration;

  @override
  State<SettingsScreen> createState() => SettingsScreenState();
}

class SettingsScreenState extends State<SettingsScreen> {
  final _packageController = TextEditingController();
  late final LocalMaintenanceStatusStore _maintenanceStatusStore;
  Map<String, dynamic> _draft = <String, dynamic>{};
  int _sectionIndex = 0;
  bool _saving = false;
  bool _dirty = false;
  bool _resettingDraft = false;
  bool _loadingModelClasses = false;
  String? _maintenancePreparationOperation;
  bool _installingPytorch = false;
  bool _reinstallingPackage = false;
  bool _maintainingDino = false;
  bool _debugModeSaving = false;
  bool _clearingCache = false;
  bool _checkingForUpdates = false;
  int _draftRevision = 0;
  Timer? _autoSaveTimer;
  Timer? _maintenanceTimer;
  bool _pollingMaintenance = false;
  String? _maintenanceOperation;
  String? _maintenanceMessage;
  double? _maintenanceProgress;
  String? _maintenanceStatusPath;
  DinoComponentStatus? _dinoStatus;
  bool _loadingDinoStatus = true;
  int _dinoStatusRequestId = 0;
  String? _localDinoRuntimeChoice;
  String? _modelClassesPath;
  List<ModelClassInfo> _modelClassOptions = const <ModelClassInfo>[];

  void _setState(VoidCallback callback) => setState(callback);

  @override
  void initState() {
    super.initState();
    _maintenanceStatusStore =
        widget.maintenanceStatusStore ?? LocalMaintenanceStatusStore();
    _packageController.addListener(_handlePackageChanged);
    _resetDraft();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      _loadModelClassesForSelection();
      if (widget.backendReady) unawaited(_loadDinoStatus());
      unawaited(_resumeMaintenanceWatchIfActive());
    });
  }

  @override
  void didUpdateWidget(covariant SettingsScreen oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!widget.backendReady && oldWidget.backendReady) {
      _dinoStatusRequestId++;
      _dinoStatus = null;
      _loadingDinoStatus = true;
    } else if (widget.backendReady &&
        (!oldWidget.backendReady ||
            oldWidget.backendGeneration != widget.backendGeneration ||
            oldWidget.apiClient != widget.apiClient ||
            (!oldWidget.isActive &&
                widget.isActive &&
                !_loadingDinoStatus &&
                _dinoStatus == null))) {
      unawaited(_loadDinoStatus());
    }
    if (oldWidget.settings != widget.settings) {
      if (!_dirty && !_saving) {
        _resetDraft();
        _loadModelClassesForSelection();
      } else {
        final oldAcceleration = modelAccelerationModeFromSettings(
          oldWidget.settings,
        );
        final newAcceleration = modelAccelerationModeFromSettings(
          widget.settings,
        );
        if (oldAcceleration != newAcceleration &&
            normalizeModelAcceleration(_draft[modelAccelerationSettingKey]) ==
                oldAcceleration) {
          _draft[modelAccelerationSettingKey] = newAcceleration;
        }
        if (oldWidget.settings?.settings['use_fp16'] !=
                widget.settings?.settings['use_fp16'] &&
            _draft['use_fp16'] ==
                _boolSetting(
                  oldWidget.settings?.settings ?? {},
                  'use_fp16',
                  false,
                )) {
          _draft['use_fp16'] = _boolSetting(
            widget.settings?.settings ?? {},
            'use_fp16',
            false,
          );
        }
        _syncModelDraftFromSettings();
        _syncQuickMarkDraftFromSettings();
      }
    }
  }

  @override
  void dispose() {
    _autoSaveTimer?.cancel();
    _maintenanceTimer?.cancel();
    _packageController.removeListener(_handlePackageChanged);
    _packageController.dispose();
    super.dispose();
  }

  void _resetDraft() {
    final settings = widget.settings;
    final saved = Map<String, dynamic>.from(
      settings?.settings ?? const <String, dynamic>{},
    )..remove('thread_count');
    final savedQuickMarks = _stringListSetting(
      saved,
      'quick_mark_list',
      _defaultQuickMarks,
    );
    final gpuAvailable = settings?.gpuAvailable == true;
    final savedDinoRuntimeRaw = saved[_dinoRuntimeChoiceKey]?.toString().trim();
    final hasSavedDinoRuntime =
        savedDinoRuntimeRaw != null && savedDinoRuntimeRaw.isNotEmpty;
    final resolvedDinoRuntimeChoice = _normalizedDinoRuntimeChoice(
      hasSavedDinoRuntime
          ? savedDinoRuntimeRaw
          : (_localDinoRuntimeChoice ?? _dinoStatus?.runtimeChoice),
    );
    if (hasSavedDinoRuntime) {
      _localDinoRuntimeChoice = resolvedDinoRuntimeChoice;
    }
    _draft = <String, dynamic>{
      ...saved,
      modelAccelerationSettingKey: modelAccelerationModeFromSettings(settings),
      'selected_model': _stringSetting(
        saved,
        'selected_model',
        settings?.selectedModel ?? '',
      ),
      'selected_classification_model': _stringSetting(
        saved,
        'selected_classification_model',
        settings?.selectedClassificationModel ?? '',
      ),
      'package_source': _stringSetting(saved, 'package_source', 'auto'),
      'pytorch_version': _normalizedPytorchVersion(
        _stringSetting(saved, 'pytorch_version', '自动检测'),
      ),
      _dinoRuntimeChoiceKey: resolvedDinoRuntimeChoice,
      'confidence': _doubleSetting(saved, 'confidence', 0.25),
      'iou': _doubleSetting(saved, 'iou', 0.30),
      'imgsz': _intSetting(saved, 'imgsz', 1920),
      'batch_size': gpuAvailable ? _intSetting(saved, 'batch_size', 0) : 0,
      'use_fp16': _boolSetting(saved, 'use_fp16', false),
      'use_augment': _boolSetting(saved, 'use_augment', true),
      'use_agnostic_nms': _boolSetting(saved, 'use_agnostic_nms', true),
      'confidence_priority':
          _stringSetting(
                saved,
                'confidence_priority',
                _classificationConfidencePriority,
              ) ==
              _detectionConfidencePriority
          ? _detectionConfidencePriority
          : _classificationConfidencePriority,
      'video_mode': normalizeVideoProcessingMode(
        _stringSetting(saved, 'video_mode', defaultVideoProcessingMode),
      ),
      'vid_stride': _intSetting(saved, 'vid_stride', defaultVideoSampleCount),
      'min_frame_ratio': _doubleSetting(saved, 'min_frame_ratio', 0.0),
      'auto_group': _boolSetting(saved, 'auto_group', true),
      'collapse_groups': _boolSetting(saved, 'collapse_groups', true),
      'auto_group_detect_burst': _boolSetting(
        saved,
        'auto_group_detect_burst',
        true,
      ),
      'auto_group_burst_size': _intSetting(saved, 'auto_group_burst_size', 3),
      'auto_group_gap_seconds': _intSetting(
        saved,
        'auto_group_gap_seconds',
        30,
      ),
      'undo_steps': _undoStepsSetting(saved),
      'auto_sort': _boolSetting(saved, 'auto_sort', false),
      'quick_mark_list': savedQuickMarks,
      'quantity_buttons': _stringListSetting(
        saved,
        'quantity_buttons',
        _defaultQuantityButtons,
      ),
      'export_columns': _stringListSetting(
        saved,
        'export_columns',
        _defaultExportColumns,
      ),
      'export_format_mode': normalizeExportFormatMode(
        _stringSetting(saved, 'export_format_mode', 'csv'),
      ),
      'favorite_photo_paths': _stringListSetting(
        saved,
        'favorite_photo_paths',
        const <String>[],
      ),
      'favorite_photo_export_mode': _favoritePhotoExportModeSetting(saved),
      'empty_photo_delete_mode': _emptyPhotoDeleteModeSetting(saved),
      'selected_species_names': _stringListSetting(
        saved,
        'selected_species_names',
        const <String>[],
      ),
      'update_channel': _stringSetting(saved, 'update_channel', 'Preview'),
      'update_source': _normalizedUpdateSource(
        _stringSetting(saved, 'update_source', 'auto'),
      ),
      _debugModeKey: _boolSetting(saved, _debugModeKey, false),
      previewCacheLimitSettingKey: normalizePreviewCacheLimitMb(
        saved[previewCacheLimitSettingKey],
      ),
    };
    final accelerationMode = normalizeModelAcceleration(
      _draft[modelAccelerationSettingKey],
    );
    _draft['selected_model'] = preferredDetectionModelPath(
      settings: settings,
      currentPath: _draft['selected_model']?.toString(),
      requestedMode: accelerationMode,
    );
    final selectedClassificationInfo = _modelInfoForPath(
      settings?.availableClassificationModels ?? const <ModelInfo>[],
      _draft['selected_classification_model']?.toString(),
    );
    final selectedDetectionInfo = _modelInfoForPath(
      detectionModelsForSelection(settings),
      _draft['selected_model']?.toString(),
    );
    final accelerationPreview = resolveModelAccelerationPreview(
      settings: settings,
      configuredMode: accelerationMode,
      selectedModelPath: _draft['selected_model']?.toString(),
    );
    _draft['video_mode'] = _videoModeForAcceleration(
      videoMode: _draft['video_mode']?.toString() ?? defaultVideoProcessingMode,
      detection: selectedDetectionInfo,
      classification: selectedClassificationInfo,
      tensorRtActive: accelerationPreview.tensorRtActive,
    );
    _resettingDraft = true;
    _packageController.text = _stringSetting(saved, 'package', '');
    _resettingDraft = false;
    _dirty = false;
    _autoSaveTimer?.cancel();
  }

  void _handlePackageChanged() {
    if (_resettingDraft) return;
    _draft['package'] = _packageController.text.trim();
    _markDirty();
  }

  void _syncModelDraftFromSettings() {
    final settings = widget.settings;
    if (settings == null) return;
    final accelerationMode = normalizeModelAcceleration(
      _draft[modelAccelerationSettingKey] ??
          modelAccelerationModeFromSettings(settings),
    );
    _draft[modelAccelerationSettingKey] = accelerationMode;
    final savedDetectionModel = _stringSetting(
      settings.settings,
      'selected_model',
      settings.selectedModel ?? '',
    );
    final detectionModel = preferredDetectionModelPath(
      settings: settings,
      currentPath: savedDetectionModel,
      requestedMode: accelerationMode,
    );
    final classificationModel = _stringSetting(
      settings.settings,
      'selected_classification_model',
      settings.selectedClassificationModel ?? '',
    );
    // A settings save echoes the same models. Do not schedule another save.
    if (_string('selected_model') == detectionModel &&
        _string('selected_classification_model') == classificationModel) {
      return;
    }
    _draft['selected_model'] = detectionModel;
    _draft['selected_classification_model'] = classificationModel;
    final selectedClassificationInfo = _modelInfoForPath(
      settings.availableClassificationModels,
      classificationModel,
    );
    final selectedDetectionInfo = _modelInfoForPath(
      detectionModelsForSelection(settings),
      detectionModel,
    );
    final accelerationPreview = resolveModelAccelerationPreview(
      settings: settings,
      configuredMode: accelerationMode,
      selectedModelPath: detectionModel,
    );
    _draft['video_mode'] = _videoModeForAcceleration(
      videoMode: _draft['video_mode']?.toString() ?? defaultVideoProcessingMode,
      detection: selectedDetectionInfo,
      classification: selectedClassificationInfo,
      tensorRtActive: accelerationPreview.tensorRtActive,
    );
    _markDraftChanged();
    _scheduleAutoSave();
    unawaited(_loadModelClassesForSelection());
  }

  void _syncQuickMarkDraftFromSettings() {
    final settings = widget.settings;
    if (settings == null) return;
    final saved = settings.settings;
    _draft['quick_mark_list'] = _stringListSetting(
      saved,
      'quick_mark_list',
      _defaultQuickMarks,
    );
    _draft['quantity_buttons'] = _stringListSetting(
      saved,
      'quantity_buttons',
      _defaultQuantityButtons,
    );
    _draft['quick_mark_recent_history'] = _stringListSetting(
      saved,
      'quick_mark_recent_history',
      const <String>[],
    );
    _draft['quick_mark_usage_counts'] = _intMapSetting(
      saved,
      'quick_mark_usage_counts',
    );
    if (saved.containsKey('auto_sort')) {
      _draft['auto_sort'] = _boolSetting(
        saved,
        'auto_sort',
        _bool('auto_sort'),
      );
    }
  }

  List<String> get _missingYoloDependencies =>
      widget.settings?.missingYoloDependencies ?? const <String>[];

  bool get _detectionDependenciesReady =>
      widget.settings?.detectionReady ?? _missingYoloDependencies.isEmpty;

  String get _missingYoloDependenciesLabel {
    final missing = _missingYoloDependencies;
    if (missing.isEmpty) return '';
    return missing.join('、');
  }

  void _markDirty() {
    if (!mounted) return;
    setState(_markDraftChanged);
    _scheduleAutoSave();
  }

  void _markDraftChanged() {
    _dirty = true;
    _draftRevision += 1;
  }

  void _scheduleAutoSave() {
    _autoSaveTimer?.cancel();
    if (!_dirty || !mounted) return;
    _autoSaveTimer = Timer(_autoSaveDelay, () => unawaited(_save()));
  }

  // The preloaded settings tab owns the maintenance lock and progress watcher.
  Future<({bool accepted, String message})> installFromGuide(String choice) =>
      _installDinoV3(guideChoice: _normalizedDinoRuntimeChoice(choice));

  @override
  Widget build(BuildContext context) {
    final debugModeEnabled = _bool(_debugModeKey);
    final sections = [
      ('检测设置', Icons.tune_outlined, Icons.tune_rounded),
      ('环境维护', Icons.construction_outlined, Icons.construction_rounded),
      ('基础设置', Icons.fact_check_outlined, Icons.fact_check_rounded),
      ('外观主题', Icons.palette_outlined, Icons.palette_rounded),
      (
        '软件更新',
        Icons.system_update_alt_rounded,
        Icons.system_update_alt_rounded,
      ),
      ('隐私与数据', Icons.privacy_tip_outlined, Icons.privacy_tip_rounded),
      if (debugModeEnabled)
        ('调试模式', Icons.bug_report_outlined, Icons.bug_report_rounded),
      ('关于', Icons.info_outline_rounded, Icons.info_rounded),
    ];
    final selectedIndex = _sectionIndex.clamp(0, sections.length - 1).toInt();

    void selectSection(int index) {
      if (index == selectedIndex) return;
      HapticFeedback.lightImpact();
      setState(() => _sectionIndex = index);
    }

    return ModelSyncSettingsHost(
      apiClient: widget.apiClient,
      enabled: widget.settings != null,
      onCatalogChanged: _refreshModelCatalog,
      child: LayoutBuilder(
        builder: (context, constraints) {
          final theme = Theme.of(context);
          final scheme = theme.colorScheme;
          final labelSize = MediaQuery.textScalerOf(context).scale(14);
          final drawerWidth = math.max(
            previewDistanceToLeadingDivider(constraints.maxWidth),
            116 + 5 * labelSize,
          );
          final compact = constraints.maxWidth - drawerWidth < 520;
          final labelStyle = theme.textTheme.labelLarge;
          final tabs = DefaultTabController(
            key: ValueKey(sections.length),
            length: sections.length,
            initialIndex: selectedIndex,
            child: _SettingsTabs(
              sections: sections,
              selectedIndex: selectedIndex,
              onSelected: selectSection,
            ),
          );

          return Flex(
            direction: compact ? Axis.vertical : Axis.horizontal,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              if (compact)
                Material(
                  color: scheme.surfaceContainer,
                  child: widget.onOpenGuide == null
                      ? tabs
                      : Column(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Padding(
                              padding: const EdgeInsets.fromLTRB(18, 10, 8, 0),
                              child: SizedBox(
                                width: double.infinity,
                                child: Wrap(
                                  alignment: WrapAlignment.spaceBetween,
                                  crossAxisAlignment: WrapCrossAlignment.center,
                                  spacing: 8,
                                  runSpacing: 6,
                                  children: [
                                    Semantics(
                                      header: true,
                                      child: Text(
                                        '设置',
                                        style: theme.textTheme.titleLarge
                                            ?.copyWith(
                                              fontWeight: FontWeight.w700,
                                            ),
                                      ),
                                    ),
                                    _SettingsGuideButton(
                                      onPressed: widget.onOpenGuide,
                                    ),
                                  ],
                                ),
                              ),
                            ),
                            tabs,
                          ],
                        ),
                )
              else
                SizedBox(
                  width: drawerWidth,
                  child: Padding(
                    padding: const EdgeInsets.fromLTRB(14, 18, 0, 18),
                    child: Material(
                      color: scheme.surfaceContainerLow,
                      borderRadius: BorderRadius.circular(24),
                      child: Padding(
                        padding: const EdgeInsets.all(12),
                        child: DrawerTheme(
                          data: DrawerTheme.of(context).copyWith(
                            shape: RoundedRectangleBorder(
                              borderRadius: BorderRadius.circular(16),
                            ),
                            clipBehavior: Clip.antiAlias,
                          ),
                          child: NavigationDrawerTheme(
                            data: NavigationDrawerTheme.of(context).copyWith(
                              indicatorShape: const StadiumBorder(),
                              indicatorColor: scheme.secondaryContainer,
                              tileHeight: math.max(52, 2 * labelSize + 22),
                              iconTheme: WidgetStateProperty.resolveWith(
                                (states) => IconThemeData(
                                  size: 22,
                                  color: states.contains(WidgetState.selected)
                                      ? scheme.onSecondaryContainer
                                      : scheme.onSurfaceVariant,
                                ),
                              ),
                              labelTextStyle: WidgetStateProperty.resolveWith((
                                states,
                              ) {
                                final selected = states.contains(
                                  WidgetState.selected,
                                );
                                return labelStyle?.copyWith(
                                  color: selected
                                      ? scheme.onSecondaryContainer
                                      : scheme.onSurfaceVariant,
                                  fontWeight: selected
                                      ? FontWeight.w700
                                      : FontWeight.w500,
                                );
                              }),
                            ),
                            child: NavigationDrawer(
                              tilePadding: EdgeInsets.zero,
                              backgroundColor: scheme.surfaceContainerLow,
                              elevation: 0,
                              selectedIndex: selectedIndex,
                              onDestinationSelected: selectSection,
                              children: [
                                Padding(
                                  padding: const EdgeInsets.fromLTRB(
                                    16,
                                    8,
                                    4,
                                    12,
                                  ),
                                  child: Semantics(
                                    header: true,
                                    child: Text(
                                      '设置',
                                      style: theme.textTheme.headlineSmall
                                          ?.copyWith(
                                            fontWeight: FontWeight.w700,
                                          ),
                                    ),
                                  ),
                                ),
                                if (widget.onOpenGuide case final onOpenGuide?)
                                  Padding(
                                    padding: const EdgeInsets.fromLTRB(
                                      4,
                                      0,
                                      4,
                                      12,
                                    ),
                                    child: _SettingsGuideButton(
                                      onPressed: onOpenGuide,
                                      expanded: true,
                                    ),
                                  ),
                                for (final (index, section)
                                    in sections.indexed) ...[
                                  if (index == 2 || index == 4)
                                    Divider(
                                      height: 20,
                                      indent: 14,
                                      endIndent: 14,
                                      color: scheme.outlineVariant,
                                    ),
                                  NavigationDrawerDestination(
                                    icon: Icon(section.$2, size: 22),
                                    selectedIcon: Icon(section.$3, size: 22),
                                    label: Text(section.$1),
                                  ),
                                ],
                              ],
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
              Expanded(
                child: Material(
                  color: scheme.surface,
                  child: Padding(
                    key: PageStorageKey('settings-section-$selectedIndex'),
                    padding: EdgeInsets.all(compact ? 14 : 18),
                    child: Align(
                      alignment: Alignment.topCenter,
                      child: ConstrainedBox(
                        constraints: const BoxConstraints(maxWidth: 1120),
                        child: _buildSelectedSection(),
                      ),
                    ),
                  ),
                ),
              ),
            ],
          );
        },
      ),
    );
  }
}
