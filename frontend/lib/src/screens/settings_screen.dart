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
import '../utils/preview_snapshot_cache.dart';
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
  final _maintenanceStatusStore = LocalMaintenanceStatusStore();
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

  @override
  void initState() {
    super.initState();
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

  Future<void> _loadModelClassesForSelection() async {
    if (!_detectionDependenciesReady) {
      if (!mounted) return;
      setState(() {
        _modelClassesPath = null;
        _modelClassOptions = const <ModelClassInfo>[];
        _loadingModelClasses = false;
      });
      return;
    }

    final path = _modelClassesSelectionPath();
    if (path == null || path.isEmpty) {
      if (!mounted) return;
      setState(() {
        _modelClassesPath = null;
        _modelClassOptions = const <ModelClassInfo>[];
        _loadingModelClasses = false;
      });
      return;
    }
    if (_modelClassesPath == path && _modelClassOptions.isNotEmpty) return;

    setState(() {
      _modelClassesPath = path;
      _loadingModelClasses = true;
    });

    try {
      final classes = await widget.apiClient.fetchModelClasses(path);
      if (!mounted || _modelClassesSelectionPath() != path) return;
      setState(() {
        _modelClassOptions = classes;
        _loadingModelClasses = false;
      });
    } catch (error) {
      if (!mounted || _modelClassesSelectionPath() != path) return;
      setState(() {
        _modelClassOptions = const <ModelClassInfo>[];
        _loadingModelClasses = false;
      });
      widget.onShowMessage('读取模型物种列表失败：$error');
    }
  }

  Future<void> _loadDinoStatus() async {
    if (!mounted || !widget.backendReady) return;
    final requestId = ++_dinoStatusRequestId;
    setState(() => _loadingDinoStatus = true);
    try {
      final status = await widget.apiClient.fetchDinoComponentStatus().timeout(
        const Duration(seconds: 10),
      );
      if (!mounted || requestId != _dinoStatusRequestId) return;
      setState(() {
        _dinoStatus = status;
        _loadingDinoStatus = false;
        if (_localDinoRuntimeChoice == null &&
            status.runtimeChoice != null &&
            status.runtimeChoice!.isNotEmpty) {
          _draft[_dinoRuntimeChoiceKey] = _normalizedDinoRuntimeChoice(
            status.runtimeChoice,
          );
        }
      });
    } catch (_) {
      if (!mounted || requestId != _dinoStatusRequestId) return;
      setState(() {
        _dinoStatus = null;
        _loadingDinoStatus = false;
      });
    }
  }

  // The preloaded settings tab owns the maintenance lock and progress watcher.
  Future<({bool accepted, String message})> installFromGuide(String choice) =>
      _installDinoV3(guideChoice: _normalizedDinoRuntimeChoice(choice));

  Future<({bool accepted, String message})> _installDinoV3({
    String? guideChoice,
    bool checkUpdate = false,
    bool repair = false,
  }) async {
    const busy = (accepted: false, message: '已有环境维护任务，请在「设置 → 环境维护」查看进度。');
    if (_maintenanceBusy) return busy;
    if (guideChoice != null &&
        (!widget.backendReady || widget.settings == null || _saving)) {
      return (accepted: false, message: '服务或设置还未就绪，请稍后重试。');
    }
    _startMaintenancePreparation(
      operation: 'install_dinov3',
      message: '正在检查联合模型组件安装环境...',
    );

    final plan = _installationPlan(guideChoice);
    final runtimeChoice = plan.runtime;
    String? updateSummary;
    final envChoice = _normalizedPytorchVersion(
      _string('pytorch_version', '自动检测'),
    );
    PackageSourceResolution? packageSource;
    try {
      if (await _resumeMaintenanceWatchIfActive(announce: true)) return busy;
      if (checkUpdate) {
        _updateMaintenancePreparation('正在检查 NeriCloud 上的联合模型更新...');
        try {
          final update = await widget.apiClient.checkDinoUpdate(runtimeChoice);
          if (!mounted) return busy;
          if (!update.available &&
              update.runtime == 'gpu' &&
              plan.acceleration != modelAccelerationPytorch &&
              widget.settings?.nvidiaGpuAvailable == true &&
              (widget.settings?.tensorrtAvailable != true ||
                  widget.settings?.tensorrtEncoderAvailable != true)) {
            repair = true;
            checkUpdate = false;
          } else if (!update.available) {
            const message = '联合模型已是最新版本。';
            widget.onShowMessage(message);
            return (accepted: true, message: message);
          } else {
            final size = (update.downloadBytes / (1024 * 1024)).ceil();
            updateSummary =
                '发现新的 ${update.runtime.toUpperCase()} 模型包，预计下载 $size MiB。'
                '校验通过后将替换当前组件，保留本地学习记录和自定义模型。';
          }
        } catch (_) {
          const message = '无法检查联合模型更新，请稍后再试。当前模型仍可使用。';
          if (mounted) widget.onShowMessage(message);
          return (accepted: false, message: message);
        }
      }
      if (guideChoice != null) {
        await _loadDinoStatus();
        final status = _dinoStatus;
        if (!mounted || status == null) {
          return (accepted: false, message: '无法读取联合模型状态，请稍后重试。');
        }
        if (status.healthy &&
            !_shouldOfferDinoVersionSwitch(status, runtimeChoice)) {
          return (
            accepted: true,
            message:
                '当前已安装 ${_dinoInstalledRuntimeLabel(status) ?? '联合模型'}，无需重复下载。',
          );
        }
      }
      _updateMaintenancePreparation('正在检测 Python 包安装源...');
      packageSource = await _resolvePackageSource();
    } finally {
      _finishMaintenancePreparation();
    }

    if (packageSource == null || !mounted) {
      return (accepted: false, message: '无法确定安装源，请检查网络后重试。');
    }
    final repairing = _dinoStatus?.installed == true;
    final title = repair
        ? '修复推理环境'
        : checkUpdate
        ? '更新联合模型'
        : _dinoStatus?.healthy == true
        ? '切换联合模型版本'
        : repairing
        ? '修复联合模型组件'
        : '安装联合模型组件';
    final summary =
        updateSummary ??
        switch (runtimeChoice) {
          'cpu' =>
            '将从 NeriCloud 下载 CPU（LiteRT FP32）版本，无需安装 PyTorch。\n\n'
                '已保存的补图、新物种和校验等共享学习记录会保留。',
          'gpu' =>
            '将从 NeriCloud 下载 GPU（PyTorch）版本；若当前缺少 PyTorch 运行环境，将按设置自动补齐。\n\n'
                '已保存的补图、新物种和校验等共享学习记录会保留。',
          _ =>
            '将从 NeriCloud 下载联合模型组件：检测到支持 GPU 的硬件时安装 GPU（PyTorch）版本并按需补齐 PyTorch 环境，'
                '否则安装 CPU（LiteRT FP32）版本。\n\n'
                '已保存的补图、新物种和校验等共享学习记录会保留。',
        };
    final message = [
      if (repair) '将检查并补齐当前方案缺少的运行依赖，保留已安装模型和本地学习记录。' else summary,
      if (plan.acceleration == modelAccelerationAuto ||
          plan.acceleration == modelAccelerationTensorrtFp16)
        '在支持的 NVIDIA 显卡上，将复用或在本机生成 Larch 和 DINOv3 引擎。'
            '首次构建会从 NVIDIA、PyPI 和 MegaDetector 官方 GitHub 下载所需文件'
            '（约 2 GB，含缺失的 Larch 权重），请预留至少 4 GiB 空间。'
            '构建可能需要几分钟，失败时保留可用模型。',
    ].join('\n\n');
    final confirmed = await _confirmPythonInstallation(
      title: title,
      message: message,
    );
    if (confirmed != true || !mounted) {
      return (accepted: false, message: '已取消安装。你可以重新选择版本或稍后下载。');
    }
    if (guideChoice != null) {
      // Persist before the maintenance worker takes the backend offline.
      await widget.onSaveSettings({_dinoRuntimeChoiceKey: runtimeChoice});
      if (!mounted) return busy;
      _localDinoRuntimeChoice = runtimeChoice;
      _draft[_dinoRuntimeChoiceKey] = runtimeChoice;
    }

    setState(() {
      _maintainingDino = true;
      _maintenanceOperation = 'install_dinov3';
      _maintenanceMessage = checkUpdate
          ? '正在启动联合模型更新...'
          : repairing
          ? '正在启动联合模型组件修复...'
          : '正在启动联合模型组件安装...';
    });
    try {
      final response = await widget.apiClient.installDinoV3(
        envChoice: envChoice,
        packageSource: packageSource.source,
        runtimeChoice: runtimeChoice,
        acceleration: plan.acceleration,
        repairOnly: repair,
      );
      if (!mounted) return busy;
      _startMaintenanceWatch(
        operation: response.operation.isEmpty
            ? 'install_dinov3'
            : response.operation,
        message: response.message,
        progress: response.progress,
        statusPath: response.statusPath,
      );
      widget.onShowMessage(response.message);
      return (
        accepted: true,
        message: '安装任务已提交，可继续体验。请在「设置 → 环境维护」查看进度，安装完成后再开始处理。',
      );
    } catch (error) {
      await _handleMaintenanceStartFailure(error, '启动联合模型组件安装失败');
      return (accepted: false, message: '启动联合模型安装失败：$error');
    }
  }

  Future<void> _removeDinoV3() async {
    if (_maintenanceBusy) return;
    final confirmed = await _confirmMaintenance(
      title: '删除联合模型组件',
      message:
          '将删除 res/model/DINOv3 中的联合模型组件文件。\n\n'
          '共享 PyTorch 环境不会删除；人工校验记录与补图数据会保留。',
      confirmLabel: '删除',
    );
    if (confirmed != true || !mounted) return;

    setState(() {
      _maintainingDino = true;
      _maintenanceOperation = 'remove_dinov3';
      _maintenanceMessage = '正在启动联合模型组件删除...';
    });
    try {
      final response = await widget.apiClient.removeDinoV3();
      if (!mounted) return;
      _startMaintenanceWatch(
        operation: response.operation.isEmpty
            ? 'remove_dinov3'
            : response.operation,
        message: response.message,
        progress: response.progress,
        statusPath: response.statusPath,
      );
      widget.onShowMessage(response.message);
    } catch (error) {
      await _handleMaintenanceStartFailure(error, '启动联合模型组件删除失败');
    }
  }

  Future<bool?> _resolveIntelDriverInstall(String envChoice) async {
    try {
      final plan = await widget.apiClient.fetchPytorchInstallPlan(envChoice);
      if (!mounted) return null;
      if (!plan.needsIntelDriver) return false;

      final deviceText = plan.intelDeviceName.isEmpty
          ? 'Intel GPU'
          : plan.intelDeviceName;
      final confirmed = await _confirmMaintenance(
        title: '需要安装 Intel 显卡驱动',
        message:
            '将安装 Intel XPU 版本 PyTorch，但当前检测到 $deviceText 尚未安装可用的 Intel 官方显卡驱动。\n\n是否先从 Intel 官网下载并运行显卡驱动安装程序？安装过程中可能出现 Windows 权限确认，完成后可能需要重启。',
        confirmLabel: '下载并安装驱动',
      );
      if (!mounted || confirmed != true) return null;
      return true;
    } catch (error) {
      widget.onShowMessage('检测 Intel 显卡驱动失败：$error');
      return null;
    }
  }

  Future<void> _installPytorch() async {
    if (_maintenanceBusy) return;
    _startMaintenancePreparation(
      operation: 'install_pytorch',
      message: '正在检查环境维护状态...',
    );

    final envChoice = _normalizedPytorchVersion(
      _string('pytorch_version', '自动检测'),
    );
    late final PackageSourceResolution? packageSource;
    late final bool? installIntelDriver;
    try {
      if (await _resumeMaintenanceWatchIfActive(announce: true)) return;
      _updateMaintenancePreparation('正在检测 Python 包安装源和运行环境...');
      final checks = await Future.wait<Object?>([
        _resolvePackageSource(),
        _resolveIntelDriverInstall(envChoice),
      ]);
      packageSource = checks[0] as PackageSourceResolution?;
      installIntelDriver = checks[1] as bool?;
    } finally {
      _finishMaintenancePreparation();
    }

    if (packageSource == null || !mounted) return;
    if (installIntelDriver == null || !mounted) return;

    final installStep = installIntelDriver
        ? '将先从 Intel 官网下载并运行显卡驱动安装程序，再使用${packageSource.label}重新安装适用于$envChoice的 PyTorch。'
        : '将使用${packageSource.label}重新安装适用于$envChoice的 PyTorch。';
    final confirmed = await _confirmPythonInstallation(
      title: '安装 PyTorch',
      message: installStep,
    );
    if (confirmed != true) return;

    final installUltralytics = _missingYoloDependencies.contains('ultralytics')
        ? await _confirmInstallUltralyticsWithPytorch(packageSource.label)
        : false;
    if (installUltralytics == null || !mounted) return;

    setState(() {
      _installingPytorch = true;
      _maintenanceOperation = installUltralytics
          ? 'install_yolo_dependencies'
          : 'install_pytorch';
      _maintenanceMessage = installUltralytics
          ? '正在启动 PyTorch 和 ultralytics 安装...'
          : '正在启动 PyTorch 安装...';
    });
    try {
      final response = installUltralytics
          ? await widget.apiClient.installYoloDependencies(
              envChoice: envChoice,
              packageSource: packageSource.source,
              installIntelDriver: installIntelDriver,
            )
          : await widget.apiClient.installPytorch(
              envChoice,
              packageSource: packageSource.source,
              installIntelDriver: installIntelDriver,
            );
      if (!mounted) return;
      _startMaintenanceWatch(
        operation: response.operation.isEmpty
            ? (installUltralytics
                  ? 'install_yolo_dependencies'
                  : 'install_pytorch')
            : response.operation,
        message: response.message,
        progress: response.progress,
        statusPath: response.statusPath,
      );
      widget.onShowMessage(response.message);
    } catch (error) {
      await _handleMaintenanceStartFailure(error, '启动 PyTorch 安装失败');
    }
  }

  Future<bool?> _confirmInstallUltralyticsWithPytorch(String sourceLabel) {
    return showDialog<bool?>(
      context: context,
      builder: (context) => AlertDialog(
        scrollable: true,
        insetPadding: _settingsDialogInsetPadding(context),
        title: const NeriDialogTitle(
          icon: Icons.extension_rounded,
          title: '同时安装 ultralytics？',
        ),
        content: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 460),
          child: Text(
            '当前未安装 ultralytics。它是 YOLO 检测需要的运行库。\n\n是否在安装 PyTorch 后继续从$sourceLabel安装 ultralytics？',
            style: Theme.of(
              context,
            ).textTheme.bodyMedium?.copyWith(height: 1.5),
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(context).pop(null),
            child: const Text('取消'),
          ),
          TextButton(
            onPressed: () => Navigator.of(context).pop(false),
            child: const Text('仅安装 PyTorch'),
          ),
          FilledButton(
            onPressed: () => Navigator.of(context).pop(true),
            child: const Text('同时安装'),
          ),
        ],
      ),
    );
  }

  Future<void> _installYoloDependencies() async {
    if (_maintenanceBusy) return;
    _startMaintenancePreparation(
      operation: 'install_yolo_dependencies',
      message: '正在检查环境维护状态...',
    );

    const envChoice = '自动检测';
    late final PackageSourceResolution? packageSource;
    late final bool? installIntelDriver;
    try {
      if (await _resumeMaintenanceWatchIfActive(announce: true)) return;
      _updateMaintenancePreparation('正在检测 Python 包安装源和运行环境...');
      final checks = await Future.wait<Object?>([
        _resolvePackageSource(),
        _resolveIntelDriverInstall(envChoice),
      ]);
      packageSource = checks[0] as PackageSourceResolution?;
      installIntelDriver = checks[1] as bool?;
    } finally {
      _finishMaintenancePreparation();
    }

    if (packageSource == null || !mounted) return;
    if (installIntelDriver == null || !mounted) return;

    final driverStep = installIntelDriver
        ? '安装时会先从 Intel 官网下载并运行显卡驱动安装程序，再使用${packageSource.label}及对应硬件版本的 PyTorch wheel 源自动安装适用的 PyTorch，然后从${packageSource.label}安装 ultralytics。'
        : '安装时会使用${packageSource.label}及对应硬件版本的 PyTorch wheel 源自动安装适用的 PyTorch，然后从${packageSource.label}安装 ultralytics。';
    final missingText = _missingYoloDependenciesLabel.isEmpty
        ? 'YOLO 处理依赖'
        : _missingYoloDependenciesLabel;
    final confirmed = await _confirmPythonInstallation(
      title: '安装 YOLO 检测库',
      message: '当前缺少：$missingText。\n\n$driverStep',
    );
    if (confirmed != true || !mounted) return;

    setState(() {
      _installingPytorch = true;
      _maintenanceOperation = 'install_yolo_dependencies';
      _maintenanceMessage = '正在启动 YOLO 依赖安装...';
    });
    try {
      final response = await widget.apiClient.installYoloDependencies(
        envChoice: envChoice,
        packageSource: packageSource.source,
        installIntelDriver: installIntelDriver,
      );
      if (!mounted) return;
      _startMaintenanceWatch(
        operation: response.operation.isEmpty
            ? 'install_yolo_dependencies'
            : response.operation,
        message: response.message,
        progress: response.progress,
        statusPath: response.statusPath,
      );
      widget.onShowMessage(response.message);
    } catch (error) {
      await _handleMaintenanceStartFailure(error, '启动 YOLO 依赖安装失败');
    }
  }

  Future<PackageSourceResolution?> _resolvePackageSource() async {
    try {
      return await widget.apiClient.resolvePackageSource(
        _string('package_source', 'auto'),
      );
    } catch (error) {
      widget.onShowMessage('检测 Python 包安装源失败：$error');
      return null;
    }
  }

  String _normalizedPytorchVersion(String value) {
    if (!_xpuEnabled && value.toUpperCase().contains('XPU')) {
      return '自动检测';
    }
    return value;
  }

  String _normalizedUpdateSource(String value) {
    final normalized = value.trim().toLowerCase();
    return const {'auto', 'domestic', 'github'}.contains(normalized)
        ? normalized
        : 'auto';
  }

  void _startMaintenancePreparation({
    required String operation,
    required String message,
  }) {
    setState(() {
      _maintenancePreparationOperation = operation;
      _maintenanceMessage = message;
      _maintenanceProgress = null;
    });
  }

  void _updateMaintenancePreparation(String message) {
    if (!mounted || _maintenancePreparationOperation == null) return;
    setState(() => _maintenanceMessage = message);
  }

  void _finishMaintenancePreparation() {
    if (!mounted || _maintenancePreparationOperation == null) return;
    setState(() {
      _maintenancePreparationOperation = null;
      if (!_maintenanceInProgress) {
        _maintenanceMessage = null;
        _maintenanceProgress = null;
      }
    });
  }

  Future<void> _reinstallPythonPackage() async {
    if (_maintenanceBusy) return;
    final packageSpec = _packageController.text.trim();
    if (packageSpec.isEmpty) {
      widget.onShowMessage('请输入要重新安装的 Python 包名。');
      return;
    }

    _startMaintenancePreparation(
      operation: 'reinstall_package',
      message: '正在检查环境维护状态...',
    );
    PackageSourceResolution? packageSource;
    try {
      if (await _resumeMaintenanceWatchIfActive(announce: true)) return;
      _updateMaintenancePreparation('正在检测 Python 包安装源...');
      packageSource = await _resolvePackageSource();
    } finally {
      _finishMaintenancePreparation();
    }

    if (packageSource == null || !mounted) return;
    final confirmed = await _confirmPythonInstallation(
      title: '安装 Python 库',
      message:
          '将使用${packageSource.label}通过 toolkit\\python.exe 强制重新安装 $packageSpec。',
    );
    if (confirmed != true) return;

    setState(() {
      _reinstallingPackage = true;
      _maintenanceOperation = 'reinstall_package';
      _maintenanceMessage = '正在启动 Python 包重新安装...';
    });
    try {
      final response = await widget.apiClient.reinstallPythonPackage(
        packageSpec,
        packageSource.source,
      );
      if (!mounted) return;
      _startMaintenanceWatch(
        operation: response.operation.isEmpty
            ? 'reinstall_package'
            : response.operation,
        message: response.message,
        progress: response.progress,
        statusPath: response.statusPath,
      );
      widget.onShowMessage(response.message);
    } catch (error) {
      await _handleMaintenanceStartFailure(error, '启动 Python 包重新安装失败');
    }
  }

  Future<void> _handleMaintenanceStartFailure(
    Object error,
    String prefix,
  ) async {
    if (await _resumeMaintenanceWatchIfActive(announce: true)) return;
    if (!mounted) return;
    setState(() {
      _installingPytorch = false;
      _reinstallingPackage = false;
      _maintainingDino = false;
      _maintenanceOperation = null;
      _maintenanceMessage = null;
      _maintenanceProgress = null;
      _maintenanceStatusPath = null;
    });
    widget.onShowMessage('$prefix：$error');
  }

  Future<bool> _resumeMaintenanceWatchIfActive({bool announce = false}) async {
    MaintenanceStatus? status;
    try {
      status = await widget.apiClient.fetchMaintenanceStatus().timeout(
        const Duration(seconds: 1),
      );
    } catch (_) {
      status = await _maintenanceStatusStore.tryRead(
        path: _maintenanceStatusPath,
      );
    }
    if (!mounted ||
        status == null ||
        !_maintenanceStatusStore.isActive(status)) {
      return false;
    }

    final operation = status.operation ?? '';
    if (!const {
      'install_pytorch',
      'install_yolo_dependencies',
      'reinstall_package',
      'install_dinov3',
      'remove_dinov3',
    }.contains(operation)) {
      return false;
    }
    _startMaintenanceWatch(
      operation: operation,
      message: status.message,
      progress: status.progress,
      statusPath: status.statusPath ?? _maintenanceStatusStore.statusFile.path,
    );
    if (announce) widget.onShowMessage('已恢复正在执行的环境维护任务。');
    return true;
  }

  void _startMaintenanceWatch({
    required String operation,
    required String message,
    required int progress,
    String? statusPath,
  }) {
    _maintenanceTimer?.cancel();
    setState(() {
      _maintenanceOperation = operation;
      _maintenanceMessage = message.isEmpty ? '正在安装...' : message;
      _maintenanceProgress = progress.clamp(0, 100) / 100;
      _maintenanceStatusPath = statusPath;
      _installingPytorch =
          operation == 'install_pytorch' ||
          operation == 'install_yolo_dependencies';
      _reinstallingPackage = operation == 'reinstall_package';
      _maintainingDino =
          operation == 'install_dinov3' || operation == 'remove_dinov3';
    });
    _maintenanceTimer = Timer.periodic(
      const Duration(seconds: 2),
      (_) => unawaited(_pollMaintenanceStatus()),
    );
    unawaited(_pollMaintenanceStatus());
  }

  Future<void> _pollMaintenanceStatus() async {
    if (!_maintenanceInProgress) return;
    try {
      late final MaintenanceStatus status;
      try {
        status = await widget.apiClient.fetchMaintenanceStatus();
      } catch (_) {
        status = await _readLocalMaintenanceStatus();
      }
      if (!mounted || !_maintenanceInProgress) return;
      final operation = status.operation ?? _maintenanceOperation;
      final message = status.message.isEmpty
          ? (_maintenanceMessage ?? '正在安装...')
          : status.message;
      if (_maintenanceStatusStore.isActive(status)) {
        setState(() {
          _maintenanceOperation = operation;
          _maintenanceMessage = message;
          _maintenanceProgress = status.progress / 100;
          _maintenanceStatusPath = status.statusPath ?? _maintenanceStatusPath;
          _installingPytorch =
              operation == 'install_pytorch' ||
              operation == 'install_yolo_dependencies';
          _reinstallingPackage = operation == 'reinstall_package';
          _maintainingDino =
              operation == 'install_dinov3' || operation == 'remove_dinov3';
        });
        return;
      }

      _finishMaintenanceWatch(message);
    } catch (_) {
      if (!mounted || !_maintenanceInProgress) return;
      setState(() {
        _maintenanceMessage = '正在安装，暂时无法读取最新进度；Python 后端完成后会自动重启...';
      });
    }
  }

  Future<MaintenanceStatus> _readLocalMaintenanceStatus() async {
    return _maintenanceStatusStore.read(path: _maintenanceStatusPath);
  }

  bool get _maintenanceInProgress =>
      _installingPytorch || _reinstallingPackage || _maintainingDino;
  bool get _maintenanceBusy =>
      _maintenancePreparationOperation != null || _maintenanceInProgress;

  void _finishMaintenanceWatch(String message) {
    final finishedOperation = _maintenanceOperation;
    _maintenanceTimer?.cancel();
    _maintenanceTimer = null;
    setState(() {
      _installingPytorch = false;
      _reinstallingPackage = false;
      _maintainingDino = false;
      _maintenanceOperation = null;
      _maintenanceMessage = null;
      _maintenanceProgress = null;
      _maintenanceStatusPath = null;
    });
    if (message.isNotEmpty) widget.onShowMessage(message);
    if (finishedOperation == 'install_dinov3' ||
        finishedOperation == 'remove_dinov3') {
      unawaited(
        Future<void>.delayed(const Duration(seconds: 1), _loadDinoStatus),
      );
    }
  }

  Future<bool?> _confirmMaintenance({
    required String title,
    required String message,
    required String confirmLabel,
  }) {
    return showDialog<bool>(
      context: context,
      builder: (context) {
        final theme = Theme.of(context);
        final scheme = theme.colorScheme;
        final danger = confirmLabel == '删除';
        return AlertDialog(
          scrollable: true,
          insetPadding: _settingsDialogInsetPadding(context),
          title: NeriDialogTitle(
            icon: danger
                ? Icons.delete_outline_rounded
                : Icons.construction_rounded,
            title: title,
            danger: danger,
          ),
          content: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 460),
            child: Text(
              message,
              style: theme.textTheme.bodyMedium?.copyWith(height: 1.5),
            ),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(context).pop(false),
              child: const Text('取消'),
            ),
            FilledButton(
              style: danger
                  ? FilledButton.styleFrom(
                      backgroundColor: scheme.error,
                      foregroundColor: scheme.onError,
                    )
                  : null,
              onPressed: () => Navigator.of(context).pop(true),
              child: Text(confirmLabel),
            ),
          ],
        );
      },
    );
  }

  Future<bool?> _confirmPythonInstallation({
    required String title,
    required String message,
  }) {
    return _confirmMaintenance(
      title: title,
      message:
          '$message\n\n'
          '安装完成后 Python 后端会自动重启，期间界面可能短暂显示后端离线。',
      confirmLabel: '开始安装',
    );
  }

  void _openExternalUrl(String url) {
    try {
      if (Platform.isWindows) {
        unawaited(Process.run('cmd', ['/c', 'start', '', url]));
      } else if (Platform.isMacOS) {
        unawaited(Process.run('open', [url]));
      } else if (Platform.isLinux) {
        unawaited(Process.run('xdg-open', [url]));
      } else {
        widget.onShowMessage(url);
      }
    } catch (_) {
      widget.onShowMessage(url);
    }
  }

  Future<void> _setDebugMode(bool enabled) async {
    final previous = _bool(_debugModeKey);
    if (_debugModeSaving || previous == enabled) {
      if (previous && enabled) widget.onShowMessage('调试模式已开启');
      return;
    }

    setState(() {
      _debugModeSaving = true;
      _draft[_debugModeKey] = enabled;
    });

    try {
      await widget.onSaveSettings(<String, dynamic>{_debugModeKey: enabled});
      if (!mounted) return;
      setState(() => _debugModeSaving = false);
      widget.onShowMessage(enabled ? '调试模式已开启' : '调试模式已关闭');
    } catch (_) {
      if (!mounted) return;
      setState(() {
        _draft[_debugModeKey] = previous;
        _debugModeSaving = false;
      });
    }
  }

  Future<void> _refreshModelCatalog() async {
    await widget.onSaveSettings(Map<String, dynamic>.from(_draft));
  }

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

  Widget _buildSelectedSection() {
    final debugModeEnabled = _bool(_debugModeKey);
    if (_sectionIndex == 6 && debugModeEnabled) {
      return _buildDebugSettings();
    }

    return switch (_sectionIndex) {
      0 => _buildDetectionSettings(),
      1 => _buildEnvironmentMaintenance(),
      2 => _buildBasicSettings(),
      3 => _buildAppearanceSettings(),
      4 => _buildUpdateSettingsSection(),
      5 => PrivacySettingsCard(
        apiClient: widget.apiClient,
        isActive: widget.isActive,
      ),
      _ => _buildProjectSettings(),
    };
  }

  Widget _buildDetectionSettings() {
    final settings = widget.settings;
    final accelerationMode = normalizeModelAcceleration(
      _draft[modelAccelerationSettingKey],
    );
    final detectionModels = detectionModelsForSelection(
      settings,
      mode: accelerationMode,
    );
    final selectedModel = _validModelValue(
      _string('selected_model'),
      detectionModels,
      allowEmpty: true,
    );
    final selectedClassificationModel = _validModelValue(
      _string('selected_classification_model'),
      settings?.availableClassificationModels ?? const <ModelInfo>[],
      allowEmpty: true,
    );
    final selectedClassificationInfo = _modelInfoForPath(
      settings?.availableClassificationModels ?? const <ModelInfo>[],
      selectedClassificationModel,
    );
    final selectedDetectionInfo = _modelInfoForPath(
      detectionModels,
      selectedModel,
    );
    final requestedVideoMode = normalizeVideoProcessingMode(
      _string('video_mode', defaultVideoProcessingMode),
    );
    final accelerationPreview = resolveModelAccelerationPreview(
      settings: settings,
      configuredMode: accelerationMode,
      selectedModelPath: _string('selected_model'),
    );
    final tensorRtActive = accelerationPreview.tensorRtActive;
    final liteRtActive = accelerationPreview.effectiveBackend == 'litert';
    final videoMode = _videoModeForAcceleration(
      videoMode: requestedVideoMode,
      detection: selectedDetectionInfo,
      classification: selectedClassificationInfo,
      tensorRtActive: tensorRtActive,
    );
    final supportsVideoAll = _supportsVideoAll(
      tensorRtActive ? null : selectedDetectionInfo,
      selectedClassificationInfo,
    );
    final supportsVideoFast = _supportsVideoFast(
      tensorRtActive ? null : selectedDetectionInfo,
      selectedClassificationInfo,
    );
    final strideLabel = videoMode == videoProcessingModeAll ? '帧间隔' : '快速识别帧数';
    final detectionEnabled = _detectionDependenciesReady;
    final gpuAvailable = settings?.gpuAvailable == true;
    final batchSize = gpuAvailable ? _int('batch_size') : 0;
    final combinedModelsEnabled =
        selectedModel?.isNotEmpty == true &&
        selectedClassificationModel?.isNotEmpty == true &&
        selectedClassificationInfo?.isDino != true;
    final confidencePriority =
        _string('confidence_priority', _classificationConfidencePriority) ==
            _detectionConfidencePriority
        ? _detectionConfidencePriority
        : _classificationConfidencePriority;

    return SettingsSection(
      title: '检测设置',
      subtitle: '模型管理、识别物种、阈值、推理加速和视频检测',
      icon: Icons.tune_rounded,
      child: Column(
        children: [
          ModelSyncSettingsRow(
            dependenciesReady: detectionEnabled,
            installingDependencies:
                _maintenancePreparationOperation ==
                    'install_yolo_dependencies' ||
                _installingPytorch,
            missingDependencies: _missingYoloDependenciesLabel,
            onInstallDependencies: _maintenanceBusy
                ? null
                : _installYoloDependencies,
          ),
          if (_maintenanceBusy) _buildMaintenanceProgress(),
          _SettingsPanel(
            title: '探测模型',
            firstInGroup: true,
            subtitle: '选择目标探测模型，或设为不使用',
            icon: Icons.build_rounded,
            child: _SettingsMenuButton<String>(
              value: selectedModel,
              placeholder: '未发现探测模型',
              enabled: detectionEnabled,
              options: _modelSettingsOptions(detectionModels),
              onChanged: _selectDetectionModel,
            ),
          ),
          _SettingsPanel(
            title: '分类模型',
            subtitle: '用于整图识别或探测后的二次分类，也可设为不使用',
            icon: Icons.account_tree_rounded,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                _SettingsMenuButton<String>(
                  value: selectedClassificationModel,
                  enabled: detectionEnabled,
                  options: _modelSettingsOptions(
                    settings?.availableClassificationModels ??
                        const <ModelInfo>[],
                  ),
                  onChanged: _selectClassificationModel,
                ),
                if (selectedClassificationInfo?.isDinoV3 == true) ...[
                  if (selectedModel?.isEmpty ?? true) ...[
                    const Divider(height: 20),
                    Padding(
                      padding: const EdgeInsets.only(bottom: 8),
                      child: Text(
                        '${selectedClassificationInfo?.rawName ?? '联合分类模型'}必须同时选择探测模型。',
                        style: TextStyle(
                          color: Theme.of(context).colorScheme.error,
                        ),
                      ),
                    ),
                  ],
                ],
                const SizedBox(height: 8),
              ],
            ),
          ),
          if (combinedModelsEnabled)
            _SettingsPanel(
              title: '组合置信度策略',
              subtitle: '设置探测模型与分类模型共同使用时的综合置信度权重',
              icon: Icons.balance_rounded,
              child: _SettingsMenuButton<String>(
                value: confidencePriority,
                enabled: detectionEnabled,
                options: const [
                  _SettingsOption<String>(
                    value: _detectionConfidencePriority,
                    label: '探测置信度优先',
                  ),
                  _SettingsOption<String>(
                    value: _classificationConfidencePriority,
                    label: '分类置信度优先',
                  ),
                ],
                onChanged: (value) => _set('confidence_priority', value),
              ),
            ),
          if (selectedClassificationInfo?.isDinoV3 == true &&
              selectedClassificationModel != null)
            _SettingsPanel(
              title: '当前模型学习状态',
              subtitle: selectedClassificationInfo?.supportsDinoLearning != true
                  ? '当前模型不支持自动学习'
                  : selectedClassificationInfo?.inferenceRecipe == 'tgef'
                  ? '查看学习记录，配置 TGEF 本地增量与正负样本'
                  : selectedClassificationInfo?.usesLocalCandidateLearning ==
                        true
                  ? '在设备本地学习拒识候选，不改服务器阈值'
                  : '查看学习进度、物种补样和新物种记录',
              icon: Icons.psychology_rounded,
              child: selectedClassificationInfo?.supportsDinoLearning != true
                  ? Text(
                      '${selectedClassificationInfo?.inferenceRecipe == 'tgef' ? 'TGEF' : 'C1'} '
                      '使用固定模型。人工校验会保存，不会自动更新模型。',
                    )
                  : DinoLearningStatus(
                      key: ValueKey(selectedClassificationModel),
                      apiClient: widget.apiClient,
                      modelPath: selectedClassificationModel,
                      active: widget.isActive && widget.backendReady,
                      onLearned: () {
                        _modelClassesPath = null;
                        unawaited(_loadModelClassesForSelection());
                      },
                    ),
            ),
          _SettingsPanel(
            title: '识别物种设置',
            lastInGroup: true,
            subtitle: '不选择时默认识别全部物种',
            icon: Icons.pets_rounded,
            child: _buildSpeciesSelector(enabled: detectionEnabled),
          ),
          const SizedBox(height: 12),
          _SettingsPanel(
            firstInGroup: true,
            title: '检测阈值设置',
            subtitle: '控制目标检测的置信度和 IOU 阈值',
            icon: Icons.speed_rounded,
            child: Column(
              children: [
                _LabeledSlider(
                  label: '探测置信度',
                  value: _double('confidence'),
                  min: 0.05,
                  max: 0.95,
                  divisions: 90,
                  enabled: detectionEnabled,
                  onChanged: (value) => _set('confidence', value),
                ),
                _LabeledSlider(
                  label: 'IOU',
                  value: _double('iou'),
                  min: 0.10,
                  max: 0.90,
                  divisions: 80,
                  enabled: detectionEnabled,
                  onChanged: (value) => _set('iou', value),
                ),
                _LabeledSlider(
                  label: '输入尺寸',
                  value: tensorRtActive
                      ? tensorRtInputSize.toDouble()
                      : _int('imgsz', 1920).toDouble(),
                  min: 640,
                  max: 2560,
                  divisions: 12,
                  valueLabel: tensorRtActive
                      ? tensorRtInputSize.toString()
                      : _int('imgsz', 1920).toString(),
                  enabled: detectionEnabled && !tensorRtActive,
                  onChanged: (value) => _set('imgsz', value.round()),
                ),
              ],
            ),
          ),
          _SettingsPanel(
            title: '模型加速选项',
            subtitle: '自动检测会分别为动物探测和 DINOv3 特征提取选择可用的加速引擎。',
            icon: Icons.bolt_rounded,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.end,
              children: [
                _SettingsMenuButton<String>(
                  key: const ValueKey('model-acceleration-selector'),
                  value: accelerationMode,
                  options: [
                    for (final option in modelAccelerationOptions(settings))
                      _SettingsOption<String>(
                        value: option.value,
                        label: option.menuLabel,
                        enabled: option.enabled,
                      ),
                  ],
                  onChanged: _selectModelAcceleration,
                ),
                const SizedBox(height: 8),
                OverflowMarquee(
                  accelerationPreview.statusText,
                  key: const ValueKey('model-acceleration-status'),
                  textAlign: TextAlign.end,
                  style: Theme.of(context).textTheme.bodySmall?.copyWith(
                    color: Theme.of(context).colorScheme.onSurfaceVariant,
                  ),
                ),
              ],
            ),
          ),
          _SettingsPanel(
            title: '批处理与精度',
            subtitle: gpuAvailable
                ? '自动批处理按显存和输入尺寸选择；处理线程由软件根据硬件和任务自动安排'
                : 'CPU 模式下批处理数锁定为自动（=1）；处理线程由软件自动安排',
            icon: Icons.memory_rounded,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                _LabeledSlider(
                  label: '批处理数',
                  value: batchSize.toDouble(),
                  min: 0,
                  max: 32,
                  divisions: 32,
                  valueLabel: !gpuAvailable
                      ? '自动（=1）'
                      : batchSize == 0
                      ? '自动'
                      : batchSize.toString(),
                  valueLabelWidth: 90,
                  enabled: detectionEnabled && gpuAvailable,
                  onChanged: (value) => _set('batch_size', value.round()),
                ),
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  value: tensorRtActive
                      ? true
                      : liteRtActive
                      ? false
                      : detectionEnabled &&
                            _bool('use_fp16') &&
                            settings?.gpuAvailable == true,
                  onChanged: tensorRtActive || liteRtActive
                      ? null
                      : detectionEnabled && settings?.gpuAvailable == true
                      ? (value) => _set('use_fp16', value)
                      : null,
                  title: const Text('使用 FP16 加速'),
                  subtitle: Text(
                    tensorRtActive
                        ? 'TensorRT 固定使用 FP16，切回 PyTorch 后恢复原设置'
                        : liteRtActive
                        ? 'LiteRT 探测不使用 FP16'
                        : settings?.gpuAvailable == true
                        ? 'GPU 检测使用半精度，拒识阈值保持原精度'
                        : '当前未检测到可用 GPU，已禁用 FP16',
                  ),
                ),
              ],
            ),
          ),
          _SettingsPanel(
            title: '高级检测选项',
            lastInGroup: true,
            subtitle: 'TTA 可能提高准确率但会降低速度，NMS 控制跨类别框合并',
            icon: Icons.auto_awesome_rounded,
            child: Column(
              children: [
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  value: _bool('use_augment'),
                  onChanged: detectionEnabled
                      ? (value) => _set('use_augment', value)
                      : null,
                  title: const Text('使用 TTA 数据增强'),
                  subtitle: const Text('推理时使用测试时增强，通常更慢但可能更稳。'),
                ),
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  value: _bool('use_agnostic_nms'),
                  onChanged: detectionEnabled
                      ? (value) => _set('use_agnostic_nms', value)
                      : null,
                  title: const Text('使用跨类别 NMS'),
                  subtitle: const Text('合并不同类别间重叠较高的检测框。'),
                ),
              ],
            ),
          ),
          ..._buildVideoSettingPanels(
            videoMode,
            strideLabel,
            enabled: detectionEnabled,
            supportsVideoAll: supportsVideoAll,
            supportsVideoFast: supportsVideoFast,
            classifiesByTrack:
                selectedClassificationInfo?.inferenceRecipe == 'tgef',
          ),
        ],
      ),
    );
  }

  Widget _buildSpeciesSelector({bool enabled = true}) {
    if (_loadingModelClasses) {
      return const SizedBox.square(
        dimension: 44,
        child: Center(
          child: SettingsProgressIndicator(semanticsLabel: '正在读取识别物种'),
        ),
      );
    }
    final speciesNames = _modelSpeciesNames();
    final selected = _stringList('selected_species_names');
    return SummaryDialogButton(
      summary: _speciesSelectionSummary(selected, speciesNames),
      onPressed: enabled
          ? () => _showSpeciesSelectionDialog(speciesNames)
          : null,
    );
  }

  List<String> _modelSpeciesNames() {
    final seen = <String>{};
    return [
      for (final species in _modelClassOptions)
        if (species.label.isNotEmpty && seen.add(species.label)) species.label,
    ];
  }

  String _selectionSummary(
    List<String> selected, {
    required String emptyLabel,
  }) {
    final cleaned = selected.where((item) => item.trim().isNotEmpty).toList();
    if (cleaned.isEmpty) return emptyLabel;
    final preview = cleaned.take(3).join(', ');
    return cleaned.length > 3 ? '$preview, ...' : preview;
  }

  String _speciesSelectionSummary(List<String> selected, List<String> options) {
    final optionSet = options.toSet();
    final cleaned = selected
        .where((item) => item.trim().isNotEmpty)
        .where((item) => optionSet.isEmpty || optionSet.contains(item))
        .toSet();
    if (cleaned.isEmpty ||
        (options.isNotEmpty && cleaned.length >= options.length)) {
      return '全部识别';
    }
    return _selectionSummary(cleaned.toList(), emptyLabel: '全部识别');
  }

  Future<void> _showSpeciesSelectionDialog(List<String> speciesNames) async {
    final initialSelection = _stringList('selected_species_names').toSet();
    final selected = initialSelection.toSet();
    final searchIndex = SpeciesSearchIndex(speciesNames);
    var nameQuery = '';
    final result = await showDialog<List<String>>(
      context: context,
      builder: (context) {
        return StatefulBuilder(
          builder: (context, setDialogState) {
            final hasOptions = speciesNames.isNotEmpty;
            final visibleNames = searchIndex.search(nameQuery);
            return AlertDialog(
              insetPadding: _settingsDialogInsetPadding(context),
              title: const NeriDialogTitle(
                icon: Icons.pets_rounded,
                title: '选择识别物种',
              ),
              content: SizedBox(
                width: 460,
                height: hasOptions ? _settingsDialogListHeight(context) : 130,
                child: hasOptions
                    ? Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          const _MutedText('不勾选时默认识别全部模型类别。'),
                          const SizedBox(height: 8),
                          TextField(
                            key: const ValueKey('settings-species-search'),
                            decoration: const InputDecoration(
                              isDense: true,
                              hintText: '搜索物种',
                              prefixIcon: Icon(Icons.search_rounded, size: 20),
                              border: OutlineInputBorder(),
                            ),
                            onChanged: (text) =>
                                setDialogState(() => nameQuery = text.trim()),
                          ),
                          const SizedBox(height: 8),
                          Wrap(
                            spacing: 8,
                            children: [
                              TextButton.icon(
                                onPressed: () => setDialogState(() {
                                  selected
                                    ..clear()
                                    ..addAll(speciesNames);
                                }),
                                icon: const Icon(Icons.select_all_rounded),
                                label: const Text('全选'),
                              ),
                              TextButton.icon(
                                onPressed: selected.isEmpty
                                    ? null
                                    : () => setDialogState(() {
                                        selected.clear();
                                      }),
                                icon: const Icon(Icons.deselect_rounded),
                                label: const Text('清空'),
                              ),
                            ],
                          ),
                          const Divider(height: 20),
                          Expanded(
                            child: Material(
                              color: Theme.of(
                                context,
                              ).colorScheme.surfaceContainerLow,
                              borderRadius: BorderRadius.circular(16),
                              clipBehavior: Clip.antiAlias,
                              child: visibleNames.isEmpty
                                  ? const Center(child: Text('没有匹配的物种'))
                                  : ListView.builder(
                                      padding: const EdgeInsets.symmetric(
                                        vertical: 4,
                                      ),
                                      itemCount: visibleNames.length,
                                      itemBuilder: (context, index) {
                                        final name = visibleNames[index];
                                        return CheckboxListTile(
                                          dense: true,
                                          contentPadding:
                                              const EdgeInsets.symmetric(
                                                horizontal: 8,
                                              ),
                                          shape: RoundedRectangleBorder(
                                            borderRadius: BorderRadius.circular(
                                              12,
                                            ),
                                          ),
                                          value: selected.contains(name),
                                          title: Text(name),
                                          onChanged: (value) {
                                            setDialogState(() {
                                              if (value == true) {
                                                selected.add(name);
                                              } else {
                                                selected.remove(name);
                                              }
                                            });
                                          },
                                        );
                                      },
                                    ),
                            ),
                          ),
                        ],
                      )
                    : const Center(child: Text('当前模型暂未读取到可选物种，处理时会识别全部模型类别。')),
              ),
              actions: [
                TextButton(
                  onPressed: () => Navigator.of(context).pop(),
                  child: const Text('取消'),
                ),
                FilledButton(
                  onPressed: hasOptions
                      ? () {
                          final ordered = speciesNames
                              .where(selected.contains)
                              .toList();
                          Navigator.of(context).pop(
                            ordered.length == speciesNames.length
                                ? <String>[]
                                : ordered,
                          );
                        }
                      : () => Navigator.of(context).pop(<String>[]),
                  child: const Text('确定'),
                ),
              ],
            );
          },
        );
      },
    );
    if (result != null) {
      _set('selected_species_names', result);
    }
  }

  List<Widget> _buildVideoSettingPanels(
    String videoMode,
    String strideLabel, {
    bool enabled = true,
    bool supportsVideoAll = true,
    bool supportsVideoFast = true,
    bool classifiesByTrack = false,
  }) {
    final minStride = videoMode == videoProcessingModeFast ? 3 : 1;
    final videoSubtitle = supportsVideoAll
        ? (classifiesByTrack ? '全部识别先追踪视频，再按轨迹分类' : '选择完整识别、快速识别，或在任务中忽略视频')
        : (supportsVideoFast ? '当前模型仅支持快速识别或跳过视频' : '当前模型暂不支持视频识别，请跳过视频');
    return [
      const SizedBox(height: 12),
      _SettingsPanel(
        firstInGroup: true,
        title: '视频处理模式',
        subtitle: videoSubtitle,
        icon: Icons.play_circle_outline_rounded,
        child: _SettingsMenuButton<String>(
          value: videoMode,
          enabled: enabled,
          options: [
            _SettingsOption<String>(
              value: videoProcessingModeAll,
              label: '全部识别',
              enabled: supportsVideoAll,
            ),
            _SettingsOption<String>(
              value: videoProcessingModeFast,
              label: '快速识别',
              enabled: supportsVideoFast,
            ),
            const _SettingsOption<String>(
              value: videoProcessingModeSkip,
              label: '跳过视频',
            ),
          ],
          onChanged: (value) => _set('video_mode', value),
        ),
      ),
      if (videoProcessingEnabled(videoMode))
        _SettingsPanel(
          title: '跳帧设置',
          subtitle: videoMode == videoProcessingModeAll
              ? '全部识别模式下表示帧间隔'
              : '至少抽取首帧、中间帧和末帧；不足三帧时读取全部帧',
          icon: Icons.skip_next_rounded,
          child: _LabeledSlider(
            label: strideLabel,
            value: _int('vid_stride').clamp(minStride, 30).toDouble(),
            min: minStride.toDouble(),
            max: 30,
            divisions: 30 - minStride,
            valueLabel: _int('vid_stride').clamp(minStride, 30).toString(),
            enabled: enabled,
            onChanged: (value) => _set('vid_stride', value.round()),
          ),
        ),
      _SettingsPanel(
        title: '检测过滤',
        subtitle: '设置检测到的最低帧数比例',
        icon: Icons.filter_alt_rounded,
        lastInGroup: true,
        child: _LabeledSlider(
          label: '最低帧数比例',
          value: _double('min_frame_ratio'),
          min: 0,
          max: 0.30,
          divisions: 30,
          valueLabel: '${(_double('min_frame_ratio') * 100).round()}%',
          enabled: enabled,
          onChanged: (value) => _set('min_frame_ratio', value),
        ),
      ),
    ];
  }

  Widget _buildMaintenanceProgress() {
    if (!_maintenanceBusy) return const SizedBox.shrink();
    final scheme = Theme.of(context).colorScheme;
    final message = _maintenanceMessage ?? '正在安装...';
    return Padding(
      padding: const EdgeInsets.fromLTRB(0, 4, 0, 12),
      child: Row(
        children: [
          SettingsProgressIndicator(
            value: _maintenanceProgress,
            backgroundColor: scheme.surfaceContainerHighest,
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Text(
              message,
              style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                color: scheme.primary,
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildEnvironmentMaintenance() {
    final settings = widget.settings;
    final path = _string('selected_classification_model');
    final selected = _modelInfoForPath(
      settings?.availableClassificationModels ?? const <ModelInfo>[],
      path,
    );
    final component = _dinoStatus;
    final plan = _installationPlan();
    final componentEdition = component == null
        ? null
        : _dinoComponentEditionLabel(component);
    final details = switch (plan.acceleration) {
      modelAccelerationTensorrtFp16 =>
        '检查 Larch 探测与 DINOv3 特征提取的兼容 TensorRT FP16 引擎，不兼容时回退 PyTorch 或 LiteRT。',
      modelAccelerationLitert => '安装 CPU 模型，按需补齐 LiteRT。',
      modelAccelerationPytorch => '安装 GPU 模型，按需补齐 PyTorch 和探测依赖。',
      _ => '优先复用兼容的 TensorRT FP16 引擎，不兼容时按设备回退 PyTorch 或 LiteRT。',
    };
    final colors = Theme.of(context).colorScheme;
    return SettingsSection(
      title: '环境维护',
      subtitle: '管理官方模型和推理依赖，保留自定义模型与本地学习记录',
      icon: Icons.construction_rounded,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          if (_maintenanceBusy) _buildMaintenanceProgress(),
          EnvironmentOverview(
            apiClient: widget.apiClient,
            settings: settings,
            classifier: selected,
            classificationPath: path,
            detectorPath: _string('selected_model'),
            acceleration: normalizeModelAcceleration(
              _draft[modelAccelerationSettingKey],
            ),
            backendReady: widget.backendReady,
            backendGeneration: widget.backendGeneration,
          ),
          const SizedBox(height: 12),
          _SettingsPanel(
            firstInGroup: true,
            title: '官方模型组件',
            scrollSubtitle: !_loadingDinoStatus && component?.healthy == true,
            subtitle: _loadingDinoStatus
                ? widget.backendReady
                      ? '正在检查组件...'
                      : '等待后端就绪...'
                : component == null
                ? '无法读取 DINOv3 组件状态。'
                : component.healthy && component.classCount != null
                ? [
                    component.displayName,
                    '${component.classCount} 类',
                    if (component.featureDim != null)
                      '${component.featureDim} 维',
                    if (componentEdition != null) componentEdition,
                  ].join(' · ')
                : component.message,
            icon: Icons.hub_rounded,
            child: Builder(
              builder: (context) {
                if (_loadingDinoStatus) {
                  return Semantics(
                    liveRegion: true,
                    child: const SizedBox.square(
                      dimension: 48,
                      key: Key('dino-component-loading'),
                      child: Center(child: SettingsProgressIndicator()),
                    ),
                  );
                }
                final status = _dinoStatus;
                if (status == null) {
                  return OutlinedButton.icon(
                    key: const Key('dino-status-retry'),
                    onPressed: _maintenanceBusy ? null : _loadDinoStatus,
                    icon: const Icon(Icons.refresh_rounded),
                    label: const Text('重试'),
                  );
                }
                final runtimeChoice = plan.runtime;
                final canSwitchHealthyVersion =
                    status.healthy &&
                    _shouldOfferDinoVersionSwitch(status, runtimeChoice);

                return Wrap(
                  alignment: WrapAlignment.end,
                  spacing: 8,
                  runSpacing: 8,
                  children: [
                    if (status.healthy) ...[
                      if (canSwitchHealthyVersion) ...[
                        FilledButton(
                          key: const Key('dino-component-switch'),
                          onPressed: _maintenanceBusy ? null : _installDinoV3,
                          child: const Text('安装/切换'),
                        ),
                      ] else ...[
                        FilledButton(
                          key: const Key('dino-component-update'),
                          onPressed: _maintenanceBusy
                              ? null
                              : () => _installDinoV3(checkUpdate: true),
                          child: const Text('检查更新'),
                        ),
                        FilledButton.tonal(
                          key: const Key('dino-environment-repair'),
                          onPressed: _maintenanceBusy
                              ? null
                              : () => _installDinoV3(repair: true),
                          child: Text(
                            plan.acceleration == modelAccelerationTensorrtFp16
                                ? '准备 TensorRT'
                                : '修复环境',
                          ),
                        ),
                      ],
                      OutlinedButton(
                        key: const Key('dino-component-action'),
                        onPressed: _maintenanceBusy ? null : _removeDinoV3,
                        child: const Text('删除'),
                      ),
                    ] else ...[
                      FilledButton(
                        key: const Key('dino-component-action'),
                        onPressed: _maintenanceBusy ? null : _installDinoV3,
                        child: Text(status.installed ? '安装/修复' : '安装'),
                      ),
                      if (status.installed) ...[
                        OutlinedButton(
                          key: const Key('dino-component-remove'),
                          onPressed: _maintenanceBusy ? null : _removeDinoV3,
                          child: const Text('删除'),
                        ),
                      ],
                    ],
                  ],
                );
              },
            ),
          ),

          if (!_loadingDinoStatus && component != null)
            _SettingsPanel(
              title: '安装方案',
              subtitle: details,
              icon: Icons.tune_rounded,
              lastInGroup: true,
              child: _SettingsMenuButton<String>(
                key: const Key('dino-runtime-choice'),
                value: _dinoRuntimeChoice(),
                enabled: !_maintenanceBusy,
                options: const [
                  _SettingsOption<String>(value: 'auto', label: '自动检测'),
                  _SettingsOption<String>(
                    value: 'cpu',
                    label: 'CPU（LiteRT FP32）',
                  ),
                  _SettingsOption<String>(value: 'gpu', label: 'GPU（PyTorch）'),
                  _SettingsOption<String>(
                    value: modelAccelerationTensorrtFp16,
                    label: 'TensorRT FP16',
                  ),
                ],
                onChanged: _selectDinoRuntimeChoice,
              ),
            ),
          const SizedBox(height: 12),
          Material(
            color: colors.surface,
            borderRadius: BorderRadius.circular(20),
            child: ExpansionTile(
              key: const PageStorageKey('environment-advanced'),
              shape: const RoundedRectangleBorder(
                borderRadius: BorderRadius.all(Radius.circular(20)),
              ),
              collapsedShape: const RoundedRectangleBorder(
                borderRadius: BorderRadius.all(Radius.circular(20)),
              ),
              leading: Icon(
                Icons.settings_suggest_outlined,
                color: colors.primary,
              ),
              title: const Text('高级选项'),
              subtitle: const Text('安装源、PyTorch 版本和单个 Python 包'),
              onExpansionChanged: (_) => HapticFeedback.lightImpact(),
              children: [
                // Keep text-field scroll offsets separate from the tile's open state.
                Column(
                  key: const PageStorageKey('environment-advanced-fields'),
                  children: [
                    _SettingsPanel(
                      title: 'Python 包安装源',
                      firstInGroup: true,
                      subtitle: '用于 PyTorch 依赖、ultralytics 和单个 Python 包安装',
                      icon: Icons.travel_explore_rounded,
                      child: _SettingsMenuButton<String>(
                        value: _string('package_source', 'auto'),
                        enabled: !_maintenanceBusy,
                        options: const [
                          _SettingsOption<String>(
                            value: 'auto',
                            label: '自动选择源',
                          ),
                          _SettingsOption<String>(
                            value: 'official',
                            label: '官方源',
                          ),
                          _SettingsOption<String>(
                            value: 'aliyun',
                            label: '阿里源',
                          ),
                          _SettingsOption<String>(
                            value: 'tsinghua',
                            label: '清华源',
                          ),
                          _SettingsOption<String>(value: 'nju', label: '南京大学源'),
                        ],
                        onChanged: (value) => _set('package_source', value),
                      ),
                    ),
                    _SettingsPanel(
                      title: '手动安装 PyTorch',
                      subtitle: '仅在需要指定版本或单独修复时使用',
                      icon: Icons.download_rounded,
                      child: _MaintenanceActions(
                        field: _SettingsMenuButton<String>(
                          value: _string('pytorch_version', '自动检测'),
                          enabled: !_maintenanceBusy,
                          options: const [
                            _SettingsOption<String>(
                              value: '自动检测',
                              label: '自动检测',
                            ),
                            _SettingsOption<String>(
                              value: 'CUDA 13.2',
                              label: 'CUDA 13.2',
                            ),
                            _SettingsOption<String>(
                              value: 'CUDA 13.0',
                              label: 'CUDA 13.0',
                            ),
                            _SettingsOption<String>(
                              value: 'CUDA 12.8',
                              label: 'CUDA 12.8',
                            ),
                            _SettingsOption<String>(
                              value: 'CUDA 12.6',
                              label: 'CUDA 12.6',
                            ),
                            _SettingsOption<String>(
                              value: 'CUDA 12.4',
                              label: 'CUDA 12.4',
                            ),
                            _SettingsOption<String>(
                              value: 'CUDA 12.1',
                              label: 'CUDA 12.1',
                            ),
                            _SettingsOption<String>(
                              value: 'CUDA 11.8',
                              label: 'CUDA 11.8',
                            ),
                            if (_xpuEnabled)
                              _SettingsOption<String>(
                                value: 'Intel XPU',
                                label: 'Intel XPU',
                              ),
                            _SettingsOption<String>(
                              value: 'CPU Only',
                              label: 'CPU Only',
                            ),
                          ],
                          onChanged: (value) => _set('pytorch_version', value),
                        ),
                        actions: [
                          FilledButton(
                            onPressed: _maintenanceBusy
                                ? null
                                : _installPytorch,
                            child:
                                _maintenancePreparationOperation ==
                                        'install_pytorch' ||
                                    _installingPytorch
                                ? const SettingsProgressIndicator()
                                : const Text('安装'),
                          ),
                        ],
                      ),
                    ),
                    _SettingsPanel(
                      title: '重新安装单个 Python 包',
                      subtitle: '使用 toolkit\\python.exe 强制重新安装指定包',
                      icon: Icons.extension_rounded,
                      lastInGroup: true,
                      child: _MaintenanceActions(
                        field: TextField(
                          controller: _packageController,
                          enabled: !_maintenanceBusy,
                          decoration: const InputDecoration(
                            labelText: '包名',
                            hintText: '例如 numpy 或 numpy==1.26.4',
                            border: OutlineInputBorder(),
                          ),
                          onChanged: (value) =>
                              _draft['package'] = value.trim(),
                        ),
                        actions: [
                          FilledButton(
                            onPressed: _maintenanceBusy
                                ? null
                                : _reinstallPythonPackage,
                            child:
                                _maintenancePreparationOperation ==
                                        'reinstall_package' ||
                                    _reinstallingPackage
                                ? const SettingsProgressIndicator()
                                : const Text('重新安装'),
                          ),
                        ],
                      ),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildBasicSettings() {
    final undoSteps = _undoStepsSetting(_draft);
    return SettingsSection(
      title: '基础设置',
      subtitle: '窗口关闭、校验辅助、缓存清理、快速标记和导出字段',
      icon: Icons.fact_check_rounded,
      child: Column(
        children: [
          _SettingsPanel(
            firstInGroup: true,
            title: '物种校验界面自动分组',
            subtitle: '开启后，将根据视频文件自动对连续拍摄的照片和视频进行分组，并在文件列表中按所在组校验最多的物种统一归类显示。',
            icon: Icons.auto_awesome_motion_rounded,
            child: Switch(
              value: _bool('auto_group'),
              onChanged: (value) => _set('auto_group', value),
            ),
          ),
          if (_bool('auto_group')) ...[
            _SettingsPanel(
              title: '折叠分组',
              subtitle:
                  '开启后，物种校验界面的分组默认折叠，点击标记会直接标记该分组内的所有照片和视频；在文件列表中右键可展开或折叠分组。',
              icon: Icons.folder_copy_rounded,
              child: Switch(
                value: _bool('collapse_groups'),
                onChanged: (value) => _set('collapse_groups', value),
              ),
            ),
            _SettingsPanel(
              title: '自动分组规则',
              subtitle: '综合拍摄时间和连拍照片张数判断事件边界；下一项是配套视频时会优先并入当前组。',
              icon: Icons.timelapse_rounded,
              child: SummaryDialogButton(
                summary: _autoGroupRuleSummary(),
                onPressed: _showAutoGroupRulesDialog,
              ),
            ),
          ],
          if (widget.onManageCameraMemory != null)
            _SettingsPanel(
              title: '固定误检记忆',
              subtitle: '按机位目录管理人工标空证据、相似度和导出排除。自动判空的原片会保留。',
              icon: Icons.filter_center_focus_rounded,
              child: SummaryDialogButton(
                summary: '管理机位误检记忆',
                onPressed: widget.onManageCameraMemory!,
              ),
            ),
          _SettingsPanel(
            title: '可撤回记录步数',
            subtitle: '最多保留多少次校验操作可供逐步撤回；批量标记会作为一次操作整体记录。',
            icon: Icons.undo_rounded,
            child: _LabeledSlider(
              label: '记录步数',
              value: undoSteps.toDouble(),
              min: 10,
              max: 200,
              divisions: 19,
              valueLabel: '$undoSteps 步',
              onChanged: (value) =>
                  _set('undo_steps', _normalizeUndoSteps(value.round())),
            ),
          ),
          _buildClearCachePanel(),
          const SizedBox(height: 12),
          _buildQuickMarkEditor(),
          const SizedBox(height: 12),
          _buildExportColumns(),
          _buildExportFormatMode(),
          _buildFavoritePhotoExportMode(),
          _buildEmptyPhotoDeleteMode(),
          const SizedBox(height: 12),
          _buildCloseBehaviorSettings(),
        ],
      ),
    );
  }

  Widget _buildCloseBehaviorSettings() {
    return _SettingsPanel(
      title: '关闭主窗口时',
      subtitle: '选择每次询问、隐藏到任务托盘或直接退出主程序',
      icon: Icons.close_rounded,
      firstInGroup: true,
      lastInGroup: true,
      child: _SettingsMenuButton<String>(
        value: normalizeCloseBehavior(widget.closeBehavior),
        options: const [
          _SettingsOption<String>(value: closeBehaviorAsk, label: '每次询问'),
          _SettingsOption<String>(
            value: closeBehaviorHideToTray,
            label: '隐藏到任务托盘',
          ),
          _SettingsOption<String>(value: closeBehaviorExit, label: '退出主程序'),
        ],
        onChanged: widget.onCloseBehaviorChanged,
      ),
    );
  }

  String _autoGroupRuleSummary() {
    if (!_bool('auto_group')) return '已关闭';
    final burst = _int('auto_group_burst_size').clamp(1, 20).toInt();
    final gap = _int('auto_group_gap_seconds').clamp(1, 3600).toInt();
    final burstText = _bool('auto_group_detect_burst')
        ? '自动识别 · 当前 ${_autoGroupDisplayBurstSize(burst)} 张'
        : '$burst 张';
    return '$burstText · $gap 秒';
  }

  int _autoGroupDisplayBurstSize(int fallback) {
    final inferred = widget.autoGroupInferredBurstSize;
    if (inferred == null) return fallback;
    return inferred.clamp(1, 20).toInt();
  }

  Future<void> _showAutoGroupRulesDialog() async {
    var detectBurst = _bool('auto_group_detect_burst');
    var burstSize = _int('auto_group_burst_size').clamp(1, 20).toInt();
    var gapSeconds = _int('auto_group_gap_seconds').clamp(1, 3600).toInt();

    final result = await showDialog<Map<String, dynamic>>(
      context: context,
      builder: (context) {
        return StatefulBuilder(
          builder: (context, setDialogState) {
            final currentBurstSize = _autoGroupDisplayBurstSize(burstSize);
            final scheme = Theme.of(context).colorScheme;
            return AlertDialog(
              insetPadding: _settingsDialogInsetPadding(context),
              title: const NeriDialogTitle(
                icon: Icons.timelapse_rounded,
                title: '自动分组规则',
              ),
              content: SizedBox(
                width: 460,
                child: Material(
                  color: scheme.surfaceContainerLow,
                  borderRadius: BorderRadius.circular(20),
                  clipBehavior: Clip.antiAlias,
                  child: SingleChildScrollView(
                    padding: const EdgeInsets.fromLTRB(14, 6, 14, 4),
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        SwitchListTile(
                          contentPadding: EdgeInsets.zero,
                          value: detectBurst,
                          onChanged: (value) =>
                              setDialogState(() => detectBurst = value),
                          title: const Text('自动识别连拍张数'),
                          subtitle: Text(
                            '开启后禁用手动连拍张数；当前分组连拍张数为 $currentBurstSize 张',
                          ),
                        ),
                        const SizedBox(height: 8),
                        _LabeledSlider(
                          label: '连拍张数',
                          stacked: true,
                          value: (detectBurst ? currentBurstSize : burstSize)
                              .toDouble(),
                          min: 1,
                          max: 20,
                          divisions: 19,
                          valueLabel:
                              '${detectBurst ? currentBurstSize : burstSize} 张',
                          enabled: !detectBurst,
                          onChanged: (value) =>
                              setDialogState(() => burstSize = value.round()),
                        ),
                        _LabeledSlider(
                          label: '时间间隔',
                          stacked: true,
                          value: gapSeconds.toDouble(),
                          min: 5,
                          max: 120,
                          divisions: 23,
                          valueLabel: '$gapSeconds 秒',
                          onChanged: (value) =>
                              setDialogState(() => gapSeconds = value.round()),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
              actions: [
                TextButton(
                  onPressed: () => Navigator.of(context).pop(),
                  child: const Text('取消'),
                ),
                FilledButton(
                  onPressed: () => Navigator.of(context).pop({
                    'auto_group_detect_burst': detectBurst,
                    'auto_group_burst_size': burstSize,
                    'auto_group_gap_seconds': gapSeconds,
                  }),
                  child: const Text('确定'),
                ),
              ],
            );
          },
        );
      },
    );

    if (result == null) return;
    setState(() {
      _draft['auto_group_detect_burst'] = result['auto_group_detect_burst'];
      _draft['auto_group_burst_size'] = result['auto_group_burst_size'];
      _draft['auto_group_gap_seconds'] = result['auto_group_gap_seconds'];
      _markDraftChanged();
    });
    _scheduleAutoSave();
  }

  Widget _buildClearCachePanel() {
    const presets = [0, 64, 128, 256, 512, 1024, 2048];
    final limit = normalizePreviewCacheLimitMb(
      _draft[previewCacheLimitSettingKey],
    );
    return _SettingsPanel(
      title: '清理缓存',
      lastInGroup: true,
      subtitle: '可清除软件日志、目录扫描结果和运行状态等可再生缓存，不会删除设置和物种数据库。',
      icon: Icons.cleaning_services_rounded,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Wrap(
            alignment: WrapAlignment.spaceBetween,
            crossAxisAlignment: WrapCrossAlignment.center,
            spacing: 12,
            children: [
              const Text('扫描缓存容量上限'),
              _SettingsMenuButton<int>(
                key: const ValueKey('preview-cache-limit-selector'),
                value: limit,
                enabled: !_clearingCache,
                options: [
                  for (final value in presets)
                    _SettingsOption(
                      value: value,
                      label: value == 0 ? '不保留' : '$value MB',
                    ),
                  if (!presets.contains(limit))
                    _SettingsOption(value: limit, label: '$limit MB'),
                  const _SettingsOption(value: -1, label: '自定义…'),
                ],
                onChanged: (value) {
                  if (value == -1) {
                    unawaited(_showCacheLimitDialog());
                  } else {
                    _set(previewCacheLimitSettingKey, value);
                  }
                },
              ),
            ],
          ),
          const SizedBox(height: 12),
          Align(
            alignment: Alignment.centerRight,
            child: FilledButton.tonalIcon(
              onPressed: _clearingCache ? null : _showClearCacheDialog,
              icon: _clearingCache
                  ? const SettingsProgressIndicator()
                  : const Icon(Icons.delete_sweep_rounded),
              label: Text(_clearingCache ? '清理中' : '选择清理'),
            ),
          ),
        ],
      ),
    );
  }

  Future<void> _showCacheLimitDialog() async {
    final selected = await showDialog<int>(
      context: context,
      builder: (_) => _PreviewCacheLimitDialog(
        initialLimit: normalizePreviewCacheLimitMb(
          _draft[previewCacheLimitSettingKey],
        ),
      ),
    );
    if (selected != null && mounted)
      _set(previewCacheLimitSettingKey, selected);
  }

  Future<void> _showClearCacheDialog() async {
    var clearLogs = true;
    var clearSoftwareCache = true;
    final selection = await showDialog<({bool logs, bool softwareCache})>(
      context: context,
      builder: (context) {
        return StatefulBuilder(
          builder: (context, setDialogState) {
            final canSubmit = clearLogs || clearSoftwareCache;
            final scheme = Theme.of(context).colorScheme;
            return AlertDialog(
              insetPadding: _settingsDialogInsetPadding(context),
              title: const NeriDialogTitle(
                icon: Icons.cleaning_services_rounded,
                title: '清理缓存',
              ),
              content: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 440),
                child: Material(
                  color: scheme.surfaceContainerLow,
                  borderRadius: BorderRadius.circular(20),
                  clipBehavior: Clip.antiAlias,
                  child: SingleChildScrollView(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 8,
                      vertical: 4,
                    ),
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        CheckboxListTile(
                          value: clearLogs,
                          onChanged: (value) =>
                              setDialogState(() => clearLogs = value ?? false),
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(14),
                          ),
                          title: const Text('清除日志'),
                          subtitle: const Text('清除 logs 目录中的软件日志。'),
                        ),
                        CheckboxListTile(
                          value: clearSoftwareCache,
                          onChanged: (value) => setDialogState(
                            () => clearSoftwareCache = value ?? false,
                          ),
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(14),
                          ),
                          title: const Text('清除软件缓存'),
                          subtitle: const Text(
                            '清除目录扫描结果、运行状态、崩溃标记和 Python 缓存。',
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
              actions: [
                TextButton(
                  onPressed: () => Navigator.of(context).pop(),
                  child: const Text('取消'),
                ),
                FilledButton(
                  onPressed: canSubmit
                      ? () => Navigator.of(context).pop((
                          logs: clearLogs,
                          softwareCache: clearSoftwareCache,
                        ))
                      : null,
                  child: const Text('清理'),
                ),
              ],
            );
          },
        );
      },
    );
    if (selection == null || !mounted) return;

    setState(() => _clearingCache = true);
    try {
      final result = await widget.apiClient.clearCache(
        clearLogs: selection.logs,
        clearSoftwareCache: selection.softwareCache,
      );
      if (!mounted) return;
      widget.onShowMessage(_clearCacheMessage(result));
    } catch (error) {
      if (!mounted) return;
      widget.onShowMessage('清理缓存失败：$error');
    } finally {
      if (mounted) setState(() => _clearingCache = false);
    }
  }

  String _clearCacheMessage(ClearCacheResult result) {
    final parts = <String>[
      '已清理 ${result.clearedFiles} 个文件',
      '${result.clearedDirectories} 个目录',
      _formatBytes(result.reclaimedBytes),
    ];
    if (result.skipped.isNotEmpty) {
      parts.add('${result.skipped.length} 项未能清理');
    }
    return parts.join(' · ');
  }

  Widget _buildAppearanceSettings() {
    return SettingsSection(
      title: '外观与主题',
      subtitle: '主题模式、动态颜色和调色板',
      icon: Icons.palette_rounded,
      child: _AppearanceControls(
        themeNotifier: widget.themeNotifier,
        onUpdateTheme: widget.onUpdateTheme,
      ),
    );
  }

  Widget _buildUpdateSettingsSection() {
    return SettingsSection(
      title: '软件更新',
      subtitle: '选择更新通道',
      icon: Icons.system_update_alt_rounded,
      child: _buildUpdateSettings(),
    );
  }

  Widget _buildDebugSettings() {
    final status = _dinoStatus;
    final installed = status != null && status.installed
        ? _dinoInstalledRuntimeLabel(status)
        : null;
    return _DebugInfoPanel(
      settings: widget.settings,
      apiClient: widget.apiClient,
      dinoRuntimeDetails: status == null
          ? null
          : [
              if (installed != null) '当前已安装：$installed',
              _dinoRuntimeChoiceHint(_dinoRuntimeChoice()),
            ].join('\n'),
      debugModeSaving: _debugModeSaving,
      onDebugModeChanged: _setDebugMode,
      onShowMessage: widget.onShowMessage,
    );
  }

  Widget _buildProjectSettings() {
    final debugModeEnabled = _bool(_debugModeKey);
    return SettingsSection(
      title: '关于',
      subtitle: '版本、更新说明、官网和项目入口',
      icon: Icons.info_rounded,
      child: _AboutInfo(
        settings: widget.settings,
        debugModeEnabled: debugModeEnabled,
        debugModeSaving: _debugModeSaving,
        onDebugModeChanged: _setDebugMode,
        onOpenUrl: _openExternalUrl,
        onShowMessage: widget.onShowMessage,
      ),
    );
  }

  Widget _buildQuickMarkEditor() {
    final configuredMarks = _stringList('quick_mark_list');
    final displayedMarks = _bool('auto_sort')
        ? _autoSortedConfiguredQuickMarks(configuredMarks)
        : configuredMarks;
    final quantityButtons = _quantityButtons();
    return Column(
      children: [
        _SettingsPanel(
          title: '物种按钮',
          firstInGroup: true,
          subtitle: '设置校验界面右侧快速标记列显示的物种按钮',
          icon: Icons.bookmarks_rounded,
          child: SummaryDialogButton(
            summary: _quickMarksSummary(displayedMarks),
            onPressed: _showQuickMarkButtonsDialog,
          ),
        ),
        _SettingsPanel(
          title: '数量按钮',
          subtitle: '选择校验界面右侧数量列显示哪些数字快捷按钮',
          icon: Icons.format_list_numbered_rounded,
          lastInGroup: true,
          child: SummaryDialogButton(
            summary: _quantityButtonsSummary(quantityButtons),
            onPressed: _showQuantityButtonsDialog,
          ),
        ),
      ],
    );
  }

  String _quickMarksSummary(List<String> values) {
    final cleaned = values.where((value) => value.trim().isNotEmpty).toList();
    if (cleaned.isEmpty) return '使用默认物种';
    if (cleaned.length <= 3) return cleaned.join('、');
    return '${cleaned.take(2).join('、')} 等 ${cleaned.length} 个';
  }

  List<String> _autoSortedConfiguredQuickMarks(Iterable<String> values) {
    final configured = values
        .map((value) => value.trim())
        .where((value) => value.isNotEmpty)
        .toList();
    if (configured.isEmpty) return configured;

    final sorted = autoSortedQuickMarks(
      configuredMarks: configured,
      usageCounts: _intMapSetting(_draft, 'quick_mark_usage_counts'),
      recentHistory: _stringList('quick_mark_recent_history'),
    );
    final remaining = configured.toList();
    final result = <String>[];
    for (final species in sorted) {
      final index = remaining.indexOf(species);
      if (index < 0) continue;
      result.add(remaining.removeAt(index));
    }
    result.addAll(remaining);
    return result;
  }

  Future<void> _showQuickMarkButtonsDialog() async {
    final initialMarks = _stringList('quick_mark_list');
    final markControllers = initialMarks
        .map((value) => TextEditingController(text: value))
        .toList();
    final removedMarkControllers = <TextEditingController>[];
    final newMarkController = TextEditingController();
    final quickMarkIndex = SpeciesSearchIndex([
      ..._modelSpeciesNames(),
      ..._defaultQuickMarks,
      ...initialMarks,
    ], usageCounts: _intMapSetting(_draft, 'quick_mark_usage_counts'));
    Map<String, dynamic>? result;

    final route = DialogRoute<Map<String, dynamic>>(
      context: context,
      builder: (context) {
        var autoSort = _bool('auto_sort');
        String? resolveHint;
        return StatefulBuilder(
          builder: (context, setDialogState) {
            List<TextEditingController> displayedControllers() {
              if (!autoSort) return markControllers;
              final sorted = autoSortedQuickMarks(
                configuredMarks: markControllers.map(
                  (controller) => controller.text.trim(),
                ),
                usageCounts: _intMapSetting(_draft, 'quick_mark_usage_counts'),
                recentHistory: _stringList('quick_mark_recent_history'),
              );
              final remaining = markControllers.toList();
              final result = <TextEditingController>[];
              for (final species in sorted) {
                final index = remaining.indexWhere(
                  (controller) => controller.text.trim() == species,
                );
                if (index < 0) continue;
                result.add(remaining.removeAt(index));
              }
              result.addAll(remaining);
              return result;
            }

            void addQuickMark() {
              final raw = newMarkController.text.trim();
              if (raw.isEmpty) return;
              final value = quickMarkIndex.resolve(raw);
              if (value == null) {
                setDialogState(() => resolveHint = '请从物种联想结果中选择「$raw」对应的规范物种');
                return;
              }
              setDialogState(() {
                resolveHint = null;
                markControllers.add(TextEditingController(text: value));
                newMarkController.clear();
              });
            }

            final scheme = Theme.of(context).colorScheme;
            return AlertDialog(
              insetPadding: _settingsDialogInsetPadding(context),
              title: const NeriDialogTitle(
                icon: Icons.bookmarks_rounded,
                title: '物种按钮',
              ),
              content: SizedBox(
                width: 460,
                // AlertDialog already constrains its flexible content. Leave
                // room for the search controls and the newly appended rows.
                height: 520,
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const _MutedText('设置校验界面右侧快速标记列显示的物种按钮。拖拽可调整按钮顺序。'),
                    const SizedBox(height: 8),
                    Material(
                      color: scheme.surfaceContainerLow,
                      borderRadius: BorderRadius.circular(16),
                      clipBehavior: Clip.antiAlias,
                      child: SwitchListTile(
                        value: autoSort,
                        contentPadding: const EdgeInsets.symmetric(
                          horizontal: 12,
                        ),
                        title: const Text('自动排序'),
                        subtitle: const Text('开启后下方列表按校验页当前自动排序展示'),
                        onChanged: (value) {
                          setDialogState(() => autoSort = value);
                        },
                      ),
                    ),
                    const Divider(height: 20),
                    LayoutBuilder(
                      builder: (context, constraints) {
                        final input = SpeciesAutocomplete(
                          index: quickMarkIndex,
                          controller: newMarkController,
                          fieldKey: const ValueKey('settings-quick-mark-new'),
                          decoration: const InputDecoration(
                            labelText: '新增快速标记',
                            isDense: true,
                          ),
                          onChanged: (_) {
                            if (resolveHint != null) {
                              setDialogState(() => resolveHint = null);
                            }
                          },
                          onSubmitted: (_) => addQuickMark(),
                        );
                        final addButton = FilledButton.icon(
                          onPressed: addQuickMark,
                          icon: const Icon(Icons.add_rounded),
                          label: const Text('新增'),
                        );
                        if (constraints.maxWidth <
                            340 * _settingsTextScale(context)) {
                          return Column(
                            crossAxisAlignment: CrossAxisAlignment.stretch,
                            children: [
                              input,
                              const SizedBox(height: 8),
                              Align(
                                alignment: Alignment.centerRight,
                                child: addButton,
                              ),
                            ],
                          );
                        }
                        return Row(
                          children: [
                            Expanded(child: input),
                            const SizedBox(width: 10),
                            addButton,
                          ],
                        );
                      },
                    ),
                    if (resolveHint != null) ...[
                      const SizedBox(height: 6),
                      Text(resolveHint!, style: TextStyle(color: scheme.error)),
                    ],
                    const Divider(height: 20),
                    Expanded(
                      child: markControllers.isEmpty
                          ? const Center(child: Text('保存空列表时会使用默认物种按钮。'))
                          : Builder(
                              builder: (context) {
                                final displayItems = displayedControllers();
                                final list = ReorderableListView.builder(
                                  buildDefaultDragHandles: false,
                                  itemCount: displayItems.length,
                                  onReorderItem: (oldIndex, newIndex) {
                                    if (autoSort) return;
                                    setDialogState(() {
                                      final item = markControllers.removeAt(
                                        oldIndex,
                                      );
                                      markControllers.insert(newIndex, item);
                                    });
                                  },
                                  itemBuilder: (context, index) {
                                    final controller = displayItems[index];
                                    return Padding(
                                      key: ObjectKey(controller),
                                      padding: const EdgeInsets.only(bottom: 8),
                                      child: Material(
                                        color: scheme.surfaceContainerLow,
                                        borderRadius: BorderRadius.circular(14),
                                        clipBehavior: Clip.antiAlias,
                                        child: Padding(
                                          padding: const EdgeInsets.fromLTRB(
                                            10,
                                            2,
                                            2,
                                            2,
                                          ),
                                          child: Row(
                                            children: [
                                              SizedBox(
                                                width: 32,
                                                child: Text('${index + 1}'),
                                              ),
                                              Expanded(
                                                child: SpeciesAutocomplete(
                                                  index: quickMarkIndex,
                                                  controller: controller,
                                                  decoration:
                                                      const InputDecoration(
                                                        isDense: true,
                                                      ),
                                                  onChanged: (_) {
                                                    if (autoSort ||
                                                        resolveHint != null) {
                                                      setDialogState(() {
                                                        resolveHint = null;
                                                      });
                                                    }
                                                  },
                                                ),
                                              ),
                                              if (autoSort)
                                                IconButton(
                                                  tooltip: '自动排序开启时由使用记录决定顺序',
                                                  onPressed: null,
                                                  icon: const Icon(
                                                    Icons.drag_handle_rounded,
                                                  ),
                                                )
                                              else
                                                ReorderableDragStartListener(
                                                  index: index,
                                                  child: IconButton(
                                                    tooltip: '拖拽排序',
                                                    onPressed: () {},
                                                    icon: const Icon(
                                                      Icons.drag_handle_rounded,
                                                    ),
                                                  ),
                                                ),
                                              IconButton(
                                                tooltip: '删除',
                                                onPressed: () {
                                                  setDialogState(() {
                                                    final removedIndex =
                                                        markControllers.indexOf(
                                                          controller,
                                                        );
                                                    if (removedIndex < 0) {
                                                      return;
                                                    }
                                                    final removed =
                                                        markControllers
                                                            .removeAt(
                                                              removedIndex,
                                                            );
                                                    removedMarkControllers.add(
                                                      removed,
                                                    );
                                                  });
                                                },
                                                icon: const Icon(
                                                  Icons.delete_outline_rounded,
                                                ),
                                              ),
                                            ],
                                          ),
                                        ),
                                      ),
                                    );
                                  },
                                );
                                return RoundedScrollViewport(
                                  radius: 14,
                                  child: list,
                                );
                              },
                            ),
                    ),
                  ],
                ),
              ),
              actions: [
                TextButton(
                  onPressed: () => Navigator.of(context).pop(),
                  child: const Text('取消'),
                ),
                FilledButton(
                  onPressed: () {
                    final next = <String>[];
                    String? unresolved;
                    for (final controller in markControllers) {
                      final raw = controller.text.trim();
                      if (raw.isEmpty) continue;
                      final value = quickMarkIndex.resolve(raw);
                      if (value == null) {
                        unresolved = raw;
                        break;
                      }
                      if (value.trim().isNotEmpty) next.add(value.trim());
                    }
                    if (unresolved != null) {
                      setDialogState(
                        () => resolveHint = '请从物种联想结果中选择「$unresolved」对应的规范物种',
                      );
                      return;
                    }
                    Navigator.of(
                      context,
                    ).pop({'auto_sort': autoSort, 'quick_mark_list': next});
                  },
                  child: const Text('保存'),
                ),
              ],
            );
          },
        );
      },
    );
    try {
      result = await Navigator.of(context, rootNavigator: true).push(route);
    } finally {
      // The fields stay mounted for the dialog's closing animation.
      await route.completed;
      newMarkController.dispose();
      for (final controller in markControllers) {
        controller.dispose();
      }
      for (final controller in removedMarkControllers) {
        controller.dispose();
      }
    }

    final savedResult = result;
    if (mounted && savedResult != null) {
      setState(() {
        _draft['auto_sort'] = savedResult['auto_sort'];
        _draft['quick_mark_list'] = savedResult['quick_mark_list'];
        _markDraftChanged();
      });
      _scheduleAutoSave();
    }
  }

  List<String> _quantityButtons() {
    final values = _normalizeQuantityButtons(_stringList('quantity_buttons'));
    return values.isEmpty ? List<String>.from(_defaultQuantityButtons) : values;
  }

  List<String> _quantityButtonCandidates() {
    return _normalizeQuantityButtons([
      ..._quantityButtons(),
      ..._defaultQuantityButtons,
    ]);
  }

  List<String> _normalizeQuantityButtons(Iterable<String> values) {
    final result = <String>[];
    final seen = <String>{};
    for (final value in values) {
      final parsed = int.tryParse(value.trim());
      if (parsed == null || parsed <= 0) continue;
      final label = parsed.toString();
      if (seen.add(label)) result.add(label);
    }
    return result;
  }

  String _quantityButtonsSummary(List<String> values) {
    if (values.isEmpty) return '使用默认数量';
    if (values.length <= 5) return values.join('、');
    return '${values.take(4).join('、')} 等 ${values.length} 个';
  }

  Future<void> _showQuantityButtonsDialog() async {
    final initialSelection = _quantityButtons().toSet();
    final ordered = _quantityButtonCandidates();
    final quantityController = TextEditingController(
      text: initialSelection.isEmpty ? '1' : initialSelection.first,
    );
    List<String>? result;
    try {
      result = await showDialog<List<String>>(
        context: context,
        builder: (context) {
          final selected = initialSelection.toSet();
          final items = ordered.toList();

          return StatefulBuilder(
            builder: (context, setDialogState) {
              void setControllerValue(int value) {
                final text = math.max(1, value).toString();
                quantityController.value = TextEditingValue(
                  text: text,
                  selection: TextSelection.collapsed(offset: text.length),
                );
              }

              void adjustQuantity(int delta) {
                final current =
                    int.tryParse(quantityController.text.trim()) ?? 1;
                setDialogState(() => setControllerValue(current + delta));
              }

              void setQuantityButton() {
                final parsed = int.tryParse(quantityController.text.trim());
                if (parsed == null || parsed <= 0) return;
                final quantity = parsed.toString();
                setDialogState(() {
                  if (!items.contains(quantity)) {
                    items.insert(0, quantity);
                  }
                  selected.add(quantity);
                  setControllerValue(parsed);
                });
              }

              final scheme = Theme.of(context).colorScheme;
              Widget buildQuantityControls() {
                final input = TextField(
                  controller: quantityController,
                  keyboardType: TextInputType.number,
                  inputFormatters: [FilteringTextInputFormatter.digitsOnly],
                  decoration: const InputDecoration(
                    labelText: '数量按钮',
                    isDense: true,
                  ),
                  onSubmitted: (_) => setQuantityButton(),
                );
                final setButton = FilledButton.icon(
                  onPressed: setQuantityButton,
                  icon: const Icon(Icons.check_rounded),
                  label: const Text('设置'),
                );

                return LayoutBuilder(
                  builder: (context, constraints) {
                    final compact = constraints.maxWidth < 400;
                    final stepper = Row(
                      children: [
                        IconButton.outlined(
                          tooltip: '减少',
                          onPressed: () => adjustQuantity(-1),
                          icon: const Icon(Icons.remove_rounded),
                        ),
                        const SizedBox(width: 8),
                        Expanded(child: input),
                        const SizedBox(width: 8),
                        IconButton.outlined(
                          tooltip: '增加',
                          onPressed: () => adjustQuantity(1),
                          icon: const Icon(Icons.add_rounded),
                        ),
                      ],
                    );

                    if (compact) {
                      return Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          stepper,
                          const SizedBox(height: 10),
                          setButton,
                        ],
                      );
                    }

                    return Row(
                      children: [
                        Expanded(child: stepper),
                        const SizedBox(width: 10),
                        setButton,
                      ],
                    );
                  },
                );
              }

              return AlertDialog(
                insetPadding: _settingsDialogInsetPadding(context),
                title: const NeriDialogTitle(
                  icon: Icons.format_list_numbered_rounded,
                  title: '数量按钮',
                ),
                content: SizedBox(
                  width: 460,
                  height: _settingsDialogListHeight(context),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      const _MutedText('勾选校验界面右侧数量列要显示的数字按钮。拖拽可调整按钮顺序。'),
                      const SizedBox(height: 8),
                      Container(
                        padding: const EdgeInsets.all(12),
                        decoration: BoxDecoration(
                          color: scheme.surfaceContainerLow,
                          borderRadius: BorderRadius.circular(20),
                        ),
                        child: buildQuantityControls(),
                      ),
                      const Divider(height: 20),
                      Expanded(
                        child: Material(
                          color: scheme.surfaceContainerLow,
                          borderRadius: BorderRadius.circular(16),
                          clipBehavior: Clip.antiAlias,
                          child: ReorderableListView.builder(
                            buildDefaultDragHandles: false,
                            padding: const EdgeInsets.symmetric(vertical: 4),
                            itemCount: items.length,
                            onReorderItem: (oldIndex, newIndex) {
                              setDialogState(() {
                                final item = items.removeAt(oldIndex);
                                items.insert(newIndex, item);
                              });
                            },
                            itemBuilder: (context, index) {
                              final quantity = items[index];
                              final checked = selected.contains(quantity);
                              return CheckboxListTile(
                                key: ValueKey('quantity-button-$quantity'),
                                dense: true,
                                shape: RoundedRectangleBorder(
                                  borderRadius: BorderRadius.circular(12),
                                ),
                                value: checked,
                                title: Text(quantity),
                                contentPadding: const EdgeInsets.symmetric(
                                  horizontal: 8,
                                ),
                                controlAffinity:
                                    ListTileControlAffinity.leading,
                                secondary: Row(
                                  mainAxisSize: MainAxisSize.min,
                                  children: [
                                    ReorderableDragStartListener(
                                      index: index,
                                      child: IconButton(
                                        tooltip: '拖拽排序',
                                        onPressed: () {},
                                        icon: const Icon(
                                          Icons.drag_handle_rounded,
                                        ),
                                      ),
                                    ),
                                    IconButton(
                                      tooltip: '删除',
                                      onPressed: () {
                                        setDialogState(() {
                                          items.removeAt(index);
                                          selected.remove(quantity);
                                        });
                                      },
                                      icon: const Icon(
                                        Icons.delete_outline_rounded,
                                      ),
                                    ),
                                  ],
                                ),
                                onChanged: (value) {
                                  setDialogState(() {
                                    if (value == true) {
                                      selected.add(quantity);
                                    } else {
                                      selected.remove(quantity);
                                    }
                                    quantityController.text = quantity;
                                  });
                                },
                              );
                            },
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
                actions: [
                  TextButton(
                    onPressed: () => Navigator.of(context).pop(),
                    child: const Text('取消'),
                  ),
                  FilledButton(
                    onPressed: selected.isEmpty
                        ? null
                        : () {
                            final next = items
                                .where(selected.contains)
                                .toList(growable: false);
                            Navigator.of(context).pop(next);
                          },
                    child: const Text('保存'),
                  ),
                ],
              );
            },
          );
        },
      );
    } finally {
      quantityController.dispose();
    }

    if (result != null) {
      _set('quantity_buttons', result);
    }
  }

  Widget _buildExportColumns() {
    final selected = _stringList('export_columns');
    final summary = selected.isEmpty
        ? '使用默认列'
        : selected.length == _defaultExportColumns.length
        ? '全部列'
        : _selectionSummary(selected, emptyLabel: '使用默认列');

    return _SettingsPanel(
      title: '导出表格列',
      subtitle: '选择校验数据导出时包含的字段',
      icon: Icons.view_column_rounded,
      firstInGroup: true,
      child: SummaryDialogButton(
        summary: summary,
        onPressed: _showExportColumnsDialog,
      ),
    );
  }

  Widget _buildFavoritePhotoExportMode() {
    return _SettingsPanel(
      title: '同步导出收藏媒体',
      subtitle: '导出校验表格时，选择是否把收藏的照片和视频复制到单独文件夹。',
      icon: Icons.star_rounded,
      child: _SettingsMenuButton<String>(
        value: _favoritePhotoExportMode(),
        options: const [
          _SettingsOption<String>(
            value: _favoritePhotoExportAlways,
            label: '导出',
          ),
          _SettingsOption<String>(
            value: _favoritePhotoExportNever,
            label: '不导出',
          ),
          _SettingsOption<String>(
            value: _favoritePhotoExportAsk,
            label: '每次询问',
          ),
        ],
        onChanged: (value) => _set('favorite_photo_export_mode', value),
      ),
    );
  }

  Widget _buildExportFormatMode() {
    return _SettingsPanel(
      title: '导出格式',
      subtitle: '选择校验表格的格式，或在每次导出时询问。',
      icon: Icons.table_view_rounded,
      child: _SettingsMenuButton<String>(
        value: normalizeExportFormatMode(_string('export_format_mode')),
        options: const [
          _SettingsOption<String>(value: 'csv', label: 'CSV'),
          _SettingsOption<String>(value: 'excel', label: 'Excel'),
          _SettingsOption<String>(value: 'ask', label: '每次询问'),
        ],
        onChanged: (value) => _set('export_format_mode', value),
      ),
    );
  }

  Widget _buildEmptyPhotoDeleteMode() {
    return _SettingsPanel(
      title: '导出后删除空照片',
      subtitle: '导出校验表格成功后，选择是否删除本次结果中标记为空的照片。',
      icon: Icons.delete_sweep_rounded,
      lastInGroup: true,
      child: _SettingsMenuButton<String>(
        value: _emptyPhotoDeleteMode(),
        options: const [
          _SettingsOption<String>(value: _emptyPhotoDeleteAsk, label: '询问'),
          _SettingsOption<String>(value: _emptyPhotoDeleteNever, label: '不删除'),
          _SettingsOption<String>(value: _emptyPhotoDeleteAlways, label: '删除'),
        ],
        onChanged: (value) => _set('empty_photo_delete_mode', value),
      ),
    );
  }

  Future<void> _showExportColumnsDialog() async {
    final initialSelection = _stringList('export_columns').toSet();
    if (initialSelection.isEmpty) {
      initialSelection.addAll(_defaultExportColumns);
    }
    final result = await showDialog<List<String>>(
      context: context,
      builder: (context) {
        final selected = initialSelection.toSet();
        return StatefulBuilder(
          builder: (context, setDialogState) {
            final scheme = Theme.of(context).colorScheme;
            return AlertDialog(
              insetPadding: _settingsDialogInsetPadding(context),
              title: const NeriDialogTitle(
                icon: Icons.view_column_rounded,
                title: '选择导出表格列',
              ),
              content: SizedBox(
                width: 460,
                height: _settingsDialogListHeight(context),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Wrap(
                      spacing: 8,
                      children: [
                        TextButton.icon(
                          onPressed: () => setDialogState(() {
                            selected
                              ..clear()
                              ..addAll(_defaultExportColumns);
                          }),
                          icon: const Icon(Icons.select_all_rounded),
                          label: const Text('全选'),
                        ),
                        TextButton.icon(
                          onPressed: selected.isEmpty
                              ? null
                              : () => setDialogState(() {
                                  selected.clear();
                                }),
                          icon: const Icon(Icons.deselect_rounded),
                          label: const Text('清空'),
                        ),
                      ],
                    ),
                    if (selected.isEmpty)
                      const Padding(
                        padding: EdgeInsets.only(top: 8),
                        child: Text('请至少选择一列后再保存。'),
                      ),
                    const Divider(height: 20),
                    Expanded(
                      child: Material(
                        color: scheme.surfaceContainerLow,
                        borderRadius: BorderRadius.circular(16),
                        clipBehavior: Clip.antiAlias,
                        child: ListView.builder(
                          padding: const EdgeInsets.symmetric(vertical: 4),
                          itemCount: _defaultExportColumns.length,
                          itemBuilder: (context, index) {
                            final column = _defaultExportColumns[index];
                            return CheckboxListTile(
                              dense: true,
                              contentPadding: const EdgeInsets.symmetric(
                                horizontal: 8,
                              ),
                              shape: RoundedRectangleBorder(
                                borderRadius: BorderRadius.circular(12),
                              ),
                              value: selected.contains(column),
                              title: Text(column),
                              onChanged: (value) {
                                setDialogState(() {
                                  if (value == true) {
                                    selected.add(column);
                                  } else {
                                    selected.remove(column);
                                  }
                                });
                              },
                            );
                          },
                        ),
                      ),
                    ),
                  ],
                ),
              ),
              actions: [
                TextButton(
                  onPressed: () => Navigator.of(context).pop(),
                  child: const Text('取消'),
                ),
                FilledButton(
                  onPressed: selected.isEmpty
                      ? null
                      : () {
                          final ordered = _defaultExportColumns
                              .where(selected.contains)
                              .toList();
                          Navigator.of(context).pop(ordered);
                        },
                  child: const Text('确定'),
                ),
              ],
            );
          },
        );
      },
    );

    if (result != null) {
      _set('export_columns', result);
    }
  }

  Widget _buildUpdateSettings() {
    return Column(
      children: [
        _SoftwareVersionInfo(
          settings: widget.settings,
          onReleaseNotes: () => _openExternalUrl(_releaseNotesUrl),
        ),
        const SizedBox(height: 12),
        _SettingsPanel(
          title: '更新通道',
          firstInGroup: true,
          subtitle: '选择稳定版或预览版更新来源',
          icon: Icons.commit_rounded,
          child: _SettingsMenuButton<String>(
            value: _string('update_channel', 'Preview'),
            options: const [
              _SettingsOption<String>(value: 'Release', label: '稳定版'),
              _SettingsOption<String>(value: 'Preview', label: '预览版'),
            ],
            onChanged: (value) => _set('update_channel', value),
          ),
        ),
        _SettingsPanel(
          title: '下载源',
          subtitle: '自动或者手动选择更新源',
          icon: Icons.public_rounded,
          child: _SettingsMenuButton<String>(
            value: _string('update_source', 'auto'),
            options: const [
              _SettingsOption<String>(value: 'auto', label: '自动选择源'),
              _SettingsOption<String>(value: 'domestic', label: 'Neri 国内源'),
              _SettingsOption<String>(value: 'github', label: 'GitHub 官方源'),
            ],
            onChanged: (value) => _set('update_source', value),
          ),
        ),
        _SettingsPanel(
          title: '检查更新',
          subtitle: '立即扫描所选通道的最新 Windows 版本',
          icon: Icons.system_update_alt_rounded,
          lastInGroup: true,
          child: Align(
            alignment: Alignment.centerRight,
            child: FilledButton(
              onPressed: _checkingForUpdates ? null : _checkForUpdates,
              child: _checkingForUpdates
                  ? const SettingsProgressIndicator()
                  : const Text('检查更新'),
            ),
          ),
        ),
      ],
    );
  }

  Future<void> _checkForUpdates() async {
    if (_checkingForUpdates) return;
    setState(() => _checkingForUpdates = true);
    try {
      await _save();
      if (!mounted) return;
      await widget.onCheckForUpdates(
        channel: _string('update_channel', 'Preview'),
        downloadSource: _string('update_source', 'auto'),
      );
    } finally {
      if (mounted) setState(() => _checkingForUpdates = false);
    }
  }

  Future<void> _save() async {
    _autoSaveTimer?.cancel();
    if (_saving || !_dirty) return;
    final saveRevision = _draftRevision;
    setState(() {
      _saving = true;
    });
    var saved = false;
    try {
      _draft['package'] = _packageController.text.trim();
      await widget.onSaveSettings(Map<String, dynamic>.from(_draft));
      saved = true;
    } catch (_) {
      saved = false;
    } finally {
      if (mounted) {
        setState(() {
          _saving = false;
          if (saved && _draftRevision == saveRevision) {
            _dirty = false;
          }
        });
        if (_draftRevision != saveRevision) {
          _scheduleAutoSave();
        }
      }
    }
  }

  void _set(String key, dynamic value) {
    setState(() {
      _draft[key] = value;
      _markDraftChanged();
    });
    _scheduleAutoSave();
  }

  void _selectDetectionModel(String? value, {String? mode}) {
    final settings = widget.settings;
    final accelerationMode =
        mode ?? normalizeModelAcceleration(_draft[modelAccelerationSettingKey]);
    final selectedModel = preferredDetectionModelPath(
      settings: settings,
      currentPath: value ?? '',
      requestedMode: accelerationMode,
    );
    final classificationModel = _string('selected_classification_model');
    final classificationInfo = _modelInfoForPath(
      settings?.availableClassificationModels ?? const <ModelInfo>[],
      classificationModel,
    );
    final detectionInfo = _modelInfoForPath(
      detectionModelsForSelection(settings),
      selectedModel,
    );
    final accelerationPreview = resolveModelAccelerationPreview(
      settings: settings,
      configuredMode: accelerationMode,
      selectedModelPath: selectedModel,
    );
    final nextVideoMode = _videoModeForAcceleration(
      videoMode: _string('video_mode', defaultVideoProcessingMode),
      detection: detectionInfo,
      classification: classificationInfo,
      tensorRtActive: accelerationPreview.tensorRtActive,
    );
    final clearSpecies =
        classificationModel.isEmpty &&
        selectedModel != _string('selected_model');
    setState(() {
      _draft[modelAccelerationSettingKey] = accelerationMode;
      _draft['selected_model'] = selectedModel;
      _draft['video_mode'] = nextVideoMode;
      if (clearSpecies) _draft['selected_species_names'] = <String>[];
      _markDraftChanged();
    });
    if (mode == null) {
      _scheduleAutoSave();
    } else {
      // A user can return to Start and submit a job immediately after choosing.
      unawaited(_save());
    }
    if (clearSpecies) _loadModelClassesForSelection();
  }

  void _selectModelAcceleration(String value) {
    final mode = normalizeModelAcceleration(value);
    if (mode == _draft[modelAccelerationSettingKey]) return;
    _selectDetectionModel(_string('selected_model'), mode: mode);
  }

  void _selectClassificationModel(String? value) {
    final models =
        widget.settings?.availableClassificationModels ?? const <ModelInfo>[];
    final previousInfo = _modelInfoForPath(
      models,
      _string('selected_classification_model'),
    );
    final modelInfo = _modelInfoForPath(models, value);
    _set('selected_classification_model', value);
    final detectionInfo = _modelInfoForPath(
      detectionModelsForSelection(widget.settings),
      _string('selected_model'),
    );
    final accelerationMode = normalizeModelAcceleration(
      _draft[modelAccelerationSettingKey],
    );
    final accelerationPreview = resolveModelAccelerationPreview(
      settings: widget.settings,
      configuredMode: accelerationMode,
      selectedModelPath: _string('selected_model'),
    );
    final nextVideoMode = _videoModeForAcceleration(
      videoMode: _string('video_mode', defaultVideoProcessingMode),
      detection: detectionInfo,
      classification: modelInfo,
      tensorRtActive: accelerationPreview.tensorRtActive,
    );
    if (_string('video_mode') != nextVideoMode) {
      _set('video_mode', nextVideoMode);
    }
    final sameLearningFamily =
        previousInfo?.learningFamilyId != null &&
        previousInfo?.learningFamilyId == modelInfo?.learningFamilyId;
    if (!sameLearningFamily) {
      _set('selected_species_names', <String>[]);
    }
    _loadModelClassesForSelection();
  }

  String _dinoRuntimeChoice() {
    return _normalizedDinoRuntimeChoice(
      _string(_dinoRuntimeChoiceKey, _localDinoRuntimeChoice ?? 'auto'),
    );
  }

  ({String runtime, String acceleration}) _installationPlan([String? guide]) {
    final choice = guide ?? _dinoRuntimeChoice();
    final mode = switch (choice) {
      'cpu' => modelAccelerationLitert,
      'gpu' => modelAccelerationPytorch,
      modelAccelerationTensorrtFp16 => modelAccelerationTensorrtFp16,
      _ => normalizeModelAcceleration(_draft[modelAccelerationSettingKey]),
    };
    return (
      runtime: switch (mode) {
        modelAccelerationLitert => 'cpu',
        modelAccelerationPytorch || modelAccelerationTensorrtFp16 => 'gpu',
        _ => 'auto',
      },
      acceleration: mode,
    );
  }

  void _selectDinoRuntimeChoice(String value) {
    final normalized = _normalizedDinoRuntimeChoice(value);
    _localDinoRuntimeChoice = normalized;
    _set(_dinoRuntimeChoiceKey, normalized);
  }

  String? _dinoInstalledRuntimeLabel(DinoComponentStatus status) {
    final backend = status.encoderBackend?.trim().toLowerCase();
    final resolved = status.resolvedRuntimeChoice?.trim().toLowerCase();
    if (backend == 'litert' || resolved == 'cpu') {
      return 'CPU（LiteRT FP32）';
    }
    if (backend == 'pytorch' || resolved == 'gpu') {
      return 'GPU（PyTorch）';
    }
    return null;
  }

  String? _dinoComponentEditionLabel(DinoComponentStatus status) {
    final backend = status.encoderBackend?.trim().toLowerCase();
    final resolved = status.resolvedRuntimeChoice?.trim().toLowerCase();
    if (backend == 'litert' || resolved == 'cpu') return 'CPU 版（LiteRT）';
    if (backend == 'pytorch' || resolved == 'gpu') return 'GPU 版';
    return null;
  }

  bool _shouldOfferDinoVersionSwitch(
    DinoComponentStatus status,
    String selectedRuntimeChoice,
  ) {
    final backend = status.encoderBackend?.trim().toLowerCase();
    final resolved = status.resolvedRuntimeChoice?.trim().toLowerCase();
    final installedMode = switch (resolved) {
      'cpu' => 'cpu',
      'gpu' => 'gpu',
      _ => switch (backend) {
        'litert' => 'cpu',
        'pytorch' => 'gpu',
        _ => null,
      },
    };
    if (installedMode == null) return false;
    if (selectedRuntimeChoice == 'cpu' || selectedRuntimeChoice == 'gpu') {
      return selectedRuntimeChoice != installedMode;
    }
    final statusChoice = status.runtimeChoice?.trim().toLowerCase();
    return statusChoice != null &&
        statusChoice.isNotEmpty &&
        statusChoice != 'auto';
  }

  String _dinoRuntimeChoiceHint(String runtimeChoice) {
    return switch (runtimeChoice) {
      modelAccelerationTensorrtFp16 =>
        'TensorRT FP16 用于 Larch 探测；兼容的 DINOv3 TGEF 特征提取使用 TensorRT FP16，否则回退 PyTorch 或 LiteRT。',
      'cpu' => 'CPU（LiteRT FP32）不要求安装 PyTorch，可在无 PyTorch 环境下运行。',
      'gpu' =>
        widget.settings?.gpuAvailable == false
            ? 'GPU（PyTorch）需要 PyTorch 环境；安装或修复时若缺失将自动补齐（当前未检测到可用 GPU）。'
            : 'GPU（PyTorch）需要 PyTorch 环境；安装或修复时若缺失将自动补齐。',
      _ =>
        '自动检测优先使用兼容的 TensorRT FP16（Larch 探测与 DINOv3 特征），不兼容时选择 GPU（PyTorch）或 CPU（LiteRT FP32）；仅 GPU 模式要求 PyTorch。',
    };
  }

  bool _bool(String key, [bool fallback = false]) {
    return _boolSetting(_draft, key, fallback);
  }

  double _double(String key, [double fallback = 0]) {
    return _doubleSetting(_draft, key, fallback);
  }

  int _int(String key, [int fallback = 0]) {
    return _intSetting(_draft, key, fallback);
  }

  int _undoStepsSetting(Map<String, dynamic> values) {
    return _normalizeUndoSteps(_intSetting(values, 'undo_steps', 200));
  }

  int _normalizeUndoSteps(int value) {
    final clamped = value.clamp(10, 200).toInt();
    return ((clamped / 10).round() * 10).clamp(10, 200).toInt();
  }

  String _string(String key, [String fallback = '']) {
    return _stringSetting(_draft, key, fallback);
  }

  List<String> _stringList(String key) {
    return _stringListSetting(_draft, key, const <String>[]);
  }

  String _favoritePhotoExportMode() {
    return _favoritePhotoExportModeSetting(_draft);
  }

  String _favoritePhotoExportModeSetting(Map<String, dynamic> values) {
    final value = _stringSetting(
      values,
      'favorite_photo_export_mode',
      _favoritePhotoExportAsk,
    );
    return switch (value) {
      _favoritePhotoExportAlways => _favoritePhotoExportAlways,
      _favoritePhotoExportNever => _favoritePhotoExportNever,
      _ => _favoritePhotoExportAsk,
    };
  }

  String _emptyPhotoDeleteMode() {
    return _emptyPhotoDeleteModeSetting(_draft);
  }

  String _emptyPhotoDeleteModeSetting(Map<String, dynamic> values) {
    final value = _stringSetting(
      values,
      'empty_photo_delete_mode',
      _emptyPhotoDeleteAsk,
    );
    return switch (value) {
      _emptyPhotoDeleteAlways => _emptyPhotoDeleteAlways,
      _emptyPhotoDeleteNever => _emptyPhotoDeleteNever,
      _ => _emptyPhotoDeleteAsk,
    };
  }

  String? _validModelValue(
    String value,
    List<ModelInfo> models, {
    bool allowEmpty = false,
  }) {
    if (allowEmpty && value.isEmpty) return '';
    if (models.any((model) => model.path == value)) return value;
    if (allowEmpty) return '';
    return models.isEmpty ? null : models.first.path;
  }

  String? _modelClassesSelectionPath() {
    final classificationModel = _validModelValue(
      _string('selected_classification_model'),
      widget.settings?.availableClassificationModels ?? const <ModelInfo>[],
      allowEmpty: true,
    );
    if (classificationModel != null && classificationModel.isNotEmpty) {
      return classificationModel;
    }
    final detectionModel = _validModelValue(
      _string('selected_model'),
      widget.settings?.availableModels ?? const <ModelInfo>[],
      allowEmpty: true,
    );
    return detectionModel == null || detectionModel.isEmpty
        ? null
        : detectionModel;
  }
}

List<_SettingsOption<String>> _modelSettingsOptions(List<ModelInfo> models) {
  final bundledModels = models
      .where((model) => model.source == 'bundled')
      .toList();
  final userModels = models
      .where((model) => model.source != 'sync' && model.source != 'bundled')
      .toList();
  final cloudModels = models.where((model) => model.source == 'sync').toList();
  return <_SettingsOption<String>>[
    const _SettingsOption<String>(value: '', label: '不使用'),
    if (bundledModels.isNotEmpty) ...[
      const _SettingsOption<String>(
        value: '__neri_header_bundled__',
        label: '内置模型',
        enabled: false,
      ),
      for (final model in bundledModels)
        _SettingsOption<String>(value: model.path, label: model.selectorLabel),
    ],
    if (userModels.isNotEmpty) ...[
      const _SettingsOption<String>(
        value: '__neri_header_user__',
        label: '用户模型',
        enabled: false,
      ),
      for (final model in userModels)
        _SettingsOption<String>(value: model.path, label: model.selectorLabel),
    ],
    if (cloudModels.isNotEmpty) ...[
      const _SettingsOption<String>(
        value: '__neri_header_sync__',
        label: 'NeriCloud',
        enabled: false,
      ),
      for (final model in cloudModels)
        _SettingsOption<String>(value: model.path, label: model.selectorLabel),
    ],
  ];
}

class _PreviewCacheLimitDialog extends StatefulWidget {
  const _PreviewCacheLimitDialog({required this.initialLimit});

  final int initialLimit;

  @override
  State<_PreviewCacheLimitDialog> createState() =>
      _PreviewCacheLimitDialogState();
}

class _PreviewCacheLimitDialogState extends State<_PreviewCacheLimitDialog> {
  late final _controller = TextEditingController(
    text: widget.initialLimit.toString(),
  );

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final value = int.tryParse(_controller.text.trim());
    final valid =
        value != null && value >= 0 && value <= maximumPreviewCacheLimitMb;
    return AlertDialog(
      insetPadding: _settingsDialogInsetPadding(context),
      title: const NeriDialogTitle(
        icon: Icons.storage_rounded,
        title: '扫描缓存容量上限',
      ),
      content: SizedBox(
        width: 360,
        child: TextField(
          key: const ValueKey('preview-cache-limit-input'),
          controller: _controller,
          autofocus: true,
          keyboardType: TextInputType.number,
          decoration: InputDecoration(
            labelText: '最大保留大小（MB）',
            helperText: '0表示不保留，最大$maximumPreviewCacheLimitMb MB',
            errorText: valid ? null : '请输入0到$maximumPreviewCacheLimitMb之间的整数',
          ),
          onChanged: (_) => setState(() {}),
        ),
      ),
      actions: [
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text('取消'),
        ),
        FilledButton(
          onPressed: valid ? () => Navigator.of(context).pop(value) : null,
          child: const Text('应用'),
        ),
      ],
    );
  }
}

class _SettingsGuideButton extends StatelessWidget {
  const _SettingsGuideButton({required this.onPressed, this.expanded = false});

  final VoidCallback? onPressed;
  final bool expanded;

  @override
  Widget build(BuildContext context) {
    if (onPressed == null) return const SizedBox.shrink();
    final colors = Theme.of(context).colorScheme;
    return FilledButton.tonalIcon(
      onPressed: onPressed,
      style: FilledButton.styleFrom(
        backgroundColor: colors.surface,
        foregroundColor: colors.primary,
        side: BorderSide(color: colors.outlineVariant),
        minimumSize: expanded ? const Size.fromHeight(48) : const Size(48, 48),
        padding: EdgeInsets.symmetric(horizontal: expanded ? 20 : 16),
      ),
      icon: const Icon(Icons.help_outline_rounded, size: 20),
      label: const Text('新手指引'),
    );
  }
}

class _SettingsTabs extends StatelessWidget {
  const _SettingsTabs({
    required this.sections,
    required this.selectedIndex,
    required this.onSelected,
  });

  final List<(String, IconData, IconData)> sections;
  final int selectedIndex;
  final ValueChanged<int> onSelected;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final labelStyle = theme.textTheme.labelLarge;

    return Row(
      children: [
        Expanded(
          child: RoundedScrollViewport(
            radius: 24,
            inset: const EdgeInsets.all(8),
            child: TabBar(
              isScrollable: true,
              tabAlignment: TabAlignment.start,
              labelPadding: const EdgeInsets.symmetric(horizontal: 16),
              dividerHeight: 0,
              indicatorSize: TabBarIndicatorSize.tab,
              indicator: ShapeDecoration(
                color: scheme.secondaryContainer,
                shape: const StadiumBorder(),
              ),
              labelColor: scheme.onSecondaryContainer,
              unselectedLabelColor: scheme.onSurfaceVariant,
              labelStyle: labelStyle?.copyWith(fontWeight: FontWeight.w700),
              unselectedLabelStyle: labelStyle,
              onTap: onSelected,
              tabs: [
                for (final (index, section) in sections.indexed)
                  ConstrainedBox(
                    constraints: const BoxConstraints(minHeight: 48),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Icon(
                          index == selectedIndex ? section.$3 : section.$2,
                          size: 20,
                        ),
                        const SizedBox(width: 8),
                        Text(section.$1),
                      ],
                    ),
                  ),
              ],
            ),
          ),
        ),
        PopupMenuButton<int>(
          tooltip: '切换设置分区',
          style: IconButton.styleFrom(minimumSize: const Size(48, 48)),
          icon: const Icon(Icons.expand_more_rounded),
          initialValue: selectedIndex,
          onSelected: (index) {
            DefaultTabController.of(context).animateTo(index);
            onSelected(index);
          },
          itemBuilder: (context) => [
            for (final (index, section) in sections.indexed)
              CheckedPopupMenuItem<int>(
                value: index,
                checked: index == selectedIndex,
                child: Text(section.$1),
              ),
          ],
        ),
      ],
    );
  }
}

class _MaintenanceActions extends StatelessWidget {
  const _MaintenanceActions({required this.field, required this.actions});

  final Widget field;
  final List<Widget> actions;

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, constraints) {
        final minWidth = actions.length > 1 ? 440 : 340;
        if (constraints.maxWidth < minWidth * _settingsTextScale(context)) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.end,
            children: [
              field,
              const SizedBox(height: 8),
              Wrap(
                alignment: WrapAlignment.end,
                spacing: 8,
                runSpacing: 8,
                children: actions,
              ),
            ],
          );
        }
        return Row(
          children: [
            Expanded(child: field),
            for (final action in actions) ...[const SizedBox(width: 8), action],
          ],
        );
      },
    );
  }
}

class _SettingsOption<T> {
  const _SettingsOption({
    required this.value,
    required this.label,
    this.enabled = true,
  });

  final T value;
  final String label;
  final bool enabled;
}

class _SettingsMenuButton<T> extends StatelessWidget {
  const _SettingsMenuButton({
    required this.value,
    required this.options,
    required this.onChanged,
    this.placeholder = '请选择',
    this.minMenuWidth = 180,
    this.maxMenuWidth = 360,
    this.enabled = true,
    super.key,
  });

  final T? value;
  final List<_SettingsOption<T>> options;
  final ValueChanged<T> onChanged;
  final String placeholder;
  final double minMenuWidth;
  final double maxMenuWidth;
  final bool enabled;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final selectedOption = _selectedOption;
    final label = selectedOption?.label ?? placeholder;
    final canOpen = enabled && options.isNotEmpty;

    return Align(
      widthFactor: 1,
      alignment: AlignmentDirectional.centerEnd,
      child: MenuAnchor(
        style: appMenuStyle(context, minWidth: minMenuWidth),
        menuChildren: [
          ConstrainedBox(
            constraints: BoxConstraints(maxHeight: appMenuMaxHeight(context)),
            child: RoundedScrollViewport.singleChild(
              primary: false,
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  for (final option in options)
                    MenuItemButton(
                      style: appMenuItemStyle(
                        context,
                        selected: option.value == value,
                        minWidth: minMenuWidth,
                      ),
                      leadingIcon: option.value == value
                          ? const Icon(Icons.check_rounded)
                          : const SizedBox(width: 24),
                      onPressed: option.enabled
                          ? () => onChanged(option.value)
                          : null,
                      child: ConstrainedBox(
                        constraints: BoxConstraints(
                          minWidth: minMenuWidth,
                          maxWidth: maxMenuWidth,
                        ),
                        child: Text(
                          option.label,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                    ),
                ],
              ),
            ),
          ),
        ],
        builder: (context, controller, child) {
          return TextButton(
            onPressed: canOpen
                ? () {
                    if (controller.isOpen) {
                      controller.close();
                    } else {
                      controller.open();
                    }
                  }
                : null,
            style: TextButton.styleFrom(
              foregroundColor: scheme.primary,
              backgroundColor: scheme.surfaceContainerLow,
              disabledForegroundColor: scheme.onSurfaceVariant,
              minimumSize: const Size(48, 48),
              visualDensity: VisualDensity.standard,
              shape: const StadiumBorder(),
              padding: const EdgeInsetsDirectional.fromSTEB(16, 10, 12, 10),
              textStyle: Theme.of(
                context,
              ).textTheme.labelLarge?.copyWith(fontWeight: FontWeight.w700),
            ),
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 320),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Flexible(child: OverflowMarquee(label)),
                  const SizedBox(width: 6),
                  Icon(
                    controller.isOpen
                        ? Icons.expand_less_rounded
                        : Icons.expand_more_rounded,
                    size: 20,
                  ),
                ],
              ),
            ),
          );
        },
      ),
    );
  }

  _SettingsOption<T>? get _selectedOption {
    for (final option in options) {
      if (option.value == value) return option;
    }
    return null;
  }
}

class _SettingsPanel extends StatelessWidget {
  const _SettingsPanel({
    required this.title,
    required this.subtitle,
    required this.icon,
    required this.child,
    this.firstInGroup = false,
    this.lastInGroup = false,
    this.stackControl = false,
    this.scrollSubtitle = false,
  });

  final String title;
  final String subtitle;
  final IconData icon;
  final Widget child;
  final bool firstInGroup;
  final bool lastInGroup;
  final bool stackControl;
  final bool scrollSubtitle;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final scale = _settingsTextScale(context);
    const outer = Radius.circular(20);
    const inner = Radius.circular(6);

    return Padding(
      padding: EdgeInsets.only(bottom: lastInGroup ? 0 : 3),
      child: Material(
        color: scheme.surface,
        borderRadius: BorderRadius.vertical(
          top: firstInGroup ? outer : inner,
          bottom: lastInGroup ? outer : inner,
        ),
        child: LayoutBuilder(
          builder: (context, constraints) {
            final narrow = constraints.maxWidth < 420 * scale;
            final subtitleStyle = theme.textTheme.bodyMedium?.copyWith(
              color: scheme.onSurfaceVariant,
            );
            final label = Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Icon(icon, size: 22, color: scheme.primary),
                SizedBox(width: narrow ? 8 : 14),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        title,
                        style: theme.textTheme.titleMedium?.copyWith(
                          color: scheme.onSurface,
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                      const SizedBox(height: 4),
                      if (scrollSubtitle)
                        OverflowMarquee(subtitle, style: subtitleStyle)
                      else
                        Text(subtitle, style: subtitleStyle),
                    ],
                  ),
                ),
              ],
            );
            final inlineSwitch = child is Switch;
            final stacked =
                stackControl ||
                constraints.maxWidth < (inlineSwitch ? 260 : 680) * scale;
            final control = Align(
              alignment: AlignmentDirectional.centerEnd,
              child: child,
            );
            final row = stacked
                ? Column(children: [label, const SizedBox(height: 12), control])
                : Row(
                    children: [
                      Expanded(flex: 4, child: label),
                      SizedBox(width: narrow ? 8 : 24),
                      if (inlineSwitch)
                        child
                      else
                        Expanded(flex: 5, child: control),
                    ],
                  );

            return Padding(
              padding: EdgeInsets.symmetric(
                horizontal: narrow ? 12 : 18,
                vertical: 16,
              ),
              child: inlineSwitch ? MergeSemantics(child: row) : row,
            );
          },
        ),
      ),
    );
  }
}

double _settingsTextScale(BuildContext context) {
  return math.max(1.0, MediaQuery.textScalerOf(context).scale(14) / 14);
}

EdgeInsets _settingsDialogInsetPadding(BuildContext context) {
  final compact = MediaQuery.sizeOf(context).width < 520;
  return EdgeInsets.symmetric(horizontal: compact ? 16 : 32, vertical: 24);
}

double _settingsDialogListHeight(
  BuildContext context, {
  double preferred = 460,
  double minimum = 220,
}) {
  final media = MediaQuery.of(context);
  final available =
      media.size.height - media.padding.vertical - media.viewInsets.bottom;
  return math.min(preferred, math.max(minimum, available * 0.56));
}

class _LabeledSlider extends StatelessWidget {
  const _LabeledSlider({
    required this.label,
    required this.value,
    required this.min,
    required this.max,
    required this.divisions,
    required this.onChanged,
    this.valueLabel,
    this.valueLabelWidth = 56,
    this.stacked = false,
    this.enabled = true,
  });

  final String label;
  final double value;
  final double min;
  final double max;
  final int divisions;
  final ValueChanged<double> onChanged;
  final String? valueLabel;
  final double valueLabelWidth;
  final bool stacked;
  final bool enabled;

  @override
  Widget build(BuildContext context) {
    final display = valueLabel ?? value.toStringAsFixed(2);
    final theme = Theme.of(context);
    final scale = _settingsTextScale(context);
    final valueText = Text(
      display,
      textAlign: TextAlign.end,
      style: theme.textTheme.labelLarge?.copyWith(
        color: enabled
            ? theme.colorScheme.primary
            : theme.colorScheme.onSurfaceVariant,
        fontWeight: FontWeight.w700,
      ),
    );
    final slider = Semantics(
      label: label,
      child: Slider(
        value: value.clamp(min, max).toDouble(),
        min: min,
        max: max,
        divisions: divisions,
        label: display,
        semanticFormatterCallback: (_) => display,
        onChanged: enabled ? onChanged : null,
      ),
    );
    final vertical = Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Wrap(
          alignment: WrapAlignment.spaceBetween,
          crossAxisAlignment: WrapCrossAlignment.center,
          spacing: 8,
          children: [Text(label), valueText],
        ),
        slider,
      ],
    );
    // A scrollable AlertDialog measures intrinsic height before layout.
    if (stacked) return vertical;
    return LayoutBuilder(
      builder: (context, constraints) {
        final labelWidth = 110 * scale;
        final numberWidth = valueLabelWidth * scale;
        if (constraints.maxWidth < labelWidth + numberWidth + 150) {
          return vertical;
        }
        return Row(
          children: [
            SizedBox(width: labelWidth, child: Text(label)),
            Expanded(child: slider),
            SizedBox(width: numberWidth, child: valueText),
          ],
        );
      },
    );
  }
}

class _AppearanceControls extends StatelessWidget {
  const _AppearanceControls({
    required this.themeNotifier,
    required this.onUpdateTheme,
  });

  final ValueNotifier<ThemeSettings> themeNotifier;
  final ValueChanged<ThemeSettings> onUpdateTheme;

  @override
  Widget build(BuildContext context) {
    return ValueListenableBuilder<ThemeSettings>(
      valueListenable: themeNotifier,
      builder: (context, settings, _) {
        final paletteDisabled = settings.useDynamicColor;
        final scheme = Theme.of(context).colorScheme;
        final scale = _settingsTextScale(context);

        void updateTheme(ThemeSettings next) {
          HapticFeedback.lightImpact();
          onUpdateTheme(next);
        }

        return Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            _SettingsPanel(
              firstInGroup: true,
              title: '主题模式',
              subtitle: '选择浅色、深色或跟随系统',
              icon: Icons.brightness_6_rounded,
              child: LayoutBuilder(
                builder: (context, constraints) {
                  return SegmentedButton<ThemeMode>(
                    direction: constraints.maxWidth < 320 * scale
                        ? Axis.vertical
                        : Axis.horizontal,
                    style: SegmentedButton.styleFrom(
                      minimumSize: const Size(48, 48),
                      visualDensity: VisualDensity.standard,
                      selectedBackgroundColor: scheme.secondaryContainer,
                      selectedForegroundColor: scheme.onSecondaryContainer,
                    ),
                    segments: const [
                      ButtonSegment(
                        value: ThemeMode.light,
                        icon: Icon(Icons.light_mode_rounded),
                        label: Text('浅色'),
                      ),
                      ButtonSegment(
                        value: ThemeMode.dark,
                        icon: Icon(Icons.dark_mode_rounded),
                        label: Text('深色'),
                      ),
                      ButtonSegment(
                        value: ThemeMode.system,
                        icon: Icon(Icons.brightness_auto_rounded),
                        label: Text('自动'),
                      ),
                    ],
                    selected: {settings.themeMode},
                    onSelectionChanged: (selection) {
                      if (selection.isEmpty) return;
                      updateTheme(
                        settings.copyWith(themeMode: selection.first),
                      );
                    },
                  );
                },
              ),
            ),
            _SettingsPanel(
              title: '使用系统动态颜色',
              subtitle: '开启后调色板由系统主题接管',
              icon: Icons.color_lens_rounded,
              child: Switch(
                value: settings.useDynamicColor,
                onChanged: (value) =>
                    updateTheme(settings.copyWith(useDynamicColor: value)),
              ),
            ),
            _SettingsPanel(
              title: paletteDisabled ? '调色板已由系统接管' : '调色板',
              subtitle: '选择应用主色调',
              icon: Icons.palette_rounded,
              lastInGroup: true,
              stackControl: true,
              child: LayoutBuilder(
                builder: (context, constraints) {
                  const gap = 8.0;
                  final width = constraints.maxWidth;
                  final columns = ((width + gap) / (92 * scale + gap))
                      .floor()
                      .clamp(1, kSeedColorOptions.length);
                  final tileWidth = (width - (columns - 1) * gap) / columns;
                  return Wrap(
                    spacing: gap,
                    runSpacing: gap,
                    children: [
                      for (final option in kSeedColorOptions)
                        SizedBox(
                          width: tileWidth,
                          child: _ColorSwatch(
                            option: option,
                            selected:
                                !paletteDisabled &&
                                settings.seedColor.toARGB32() ==
                                    option.color.toARGB32(),
                            onTap: paletteDisabled
                                ? null
                                : () => updateTheme(
                                    settings.copyWith(seedColor: option.color),
                                  ),
                          ),
                        ),
                    ],
                  );
                },
              ),
            ),
          ],
        );
      },
    );
  }
}

class _SoftwareVersionInfo extends StatelessWidget {
  const _SoftwareVersionInfo({
    required this.settings,
    required this.onReleaseNotes,
  });

  final NeriSettings? settings;
  final VoidCallback onReleaseNotes;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final version = settings?.appVersion.isNotEmpty == true
        ? settings!.appVersion
        : '未读取到版本信息';

    return Card.outlined(
      margin: EdgeInsets.zero,
      color: Color.alphaBlend(
        scheme.primaryContainer.withValues(alpha: 0.4),
        scheme.surfaceContainerLow,
      ),
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(20),
        side: BorderSide(color: scheme.outlineVariant.withValues(alpha: 0.55)),
      ),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: LayoutBuilder(
          builder: (context, constraints) {
            final versionInfo = Row(
              children: [
                Container(
                  padding: const EdgeInsets.all(10),
                  decoration: BoxDecoration(
                    color: scheme.surfaceContainerLow,
                    borderRadius: BorderRadius.circular(16),
                  ),
                  child: Icon(Icons.verified_rounded, color: scheme.primary),
                ),
                const SizedBox(width: 16),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        '当前版本',
                        style: Theme.of(context).textTheme.titleSmall?.copyWith(
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                      const SizedBox(height: 4),
                      Text(
                        version,
                        style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                          color: scheme.onSurfaceVariant,
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            );
            final releaseNotes = OutlinedButton.icon(
              onPressed: onReleaseNotes,
              style: OutlinedButton.styleFrom(
                side: BorderSide(color: scheme.primary.withValues(alpha: 0.3)),
              ),
              icon: const Icon(Icons.article_outlined),
              label: const Text('更新说明'),
            );
            final textScale = MediaQuery.textScalerOf(context).scale(14) / 14;
            if (constraints.maxWidth < 480 * textScale) {
              return Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  versionInfo,
                  const SizedBox(height: 12),
                  Align(alignment: Alignment.centerRight, child: releaseNotes),
                ],
              );
            }
            return Row(
              children: [
                Expanded(child: versionInfo),
                const SizedBox(width: 16),
                releaseNotes,
              ],
            );
          },
        ),
      ),
    );
  }
}

class _DebugInfoPanel extends StatefulWidget {
  const _DebugInfoPanel({
    required this.settings,
    required this.apiClient,
    required this.dinoRuntimeDetails,
    required this.debugModeSaving,
    required this.onDebugModeChanged,
    required this.onShowMessage,
  });

  final NeriSettings? settings;
  final NeriApiClient apiClient;
  final String? dinoRuntimeDetails;
  final bool debugModeSaving;
  final ValueChanged<bool> onDebugModeChanged;
  final ValueChanged<String> onShowMessage;

  @override
  State<_DebugInfoPanel> createState() => _DebugInfoPanelState();
}

class _DebugInfoPanelState extends State<_DebugInfoPanel> {
  late Future<RuntimeDiagnostics> _runtimeFuture;
  bool _simulatingBackendCrash = false;

  @override
  void initState() {
    super.initState();
    _runtimeFuture = widget.apiClient.fetchRuntimeDiagnostics();
  }

  void _refreshRuntime() {
    setState(() {
      _runtimeFuture = widget.apiClient.fetchRuntimeDiagnostics();
    });
  }

  Future<void> _copyDebugInfo() async {
    RuntimeDiagnostics? runtime;
    try {
      runtime = await _runtimeFuture;
    } catch (_) {}
    await Clipboard.setData(
      ClipboardData(
        text: _debugInfoText(
          settings: widget.settings,
          apiClient: widget.apiClient,
          debugModeEnabled: true,
          runtime: runtime,
        ),
      ),
    );
    widget.onShowMessage('调试信息已复制');
  }

  void _showInstalledPackages(BuildContext context) {
    showDialog<void>(
      context: context,
      builder: (_) => _InstalledPackagesDialog(
        apiClient: widget.apiClient,
        onShowMessage: widget.onShowMessage,
      ),
    );
  }

  void _showSoftwareLogs(BuildContext context) {
    showDialog<void>(
      context: context,
      builder: (_) => _SoftwareLogsDialog(onShowMessage: widget.onShowMessage),
    );
  }

  Future<void> _simulateFrontendCrash() async {
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) {
        final scheme = Theme.of(context).colorScheme;
        return AlertDialog(
          insetPadding: _settingsDialogInsetPadding(context),
          title: const NeriDialogTitle(
            icon: Icons.desktop_windows_outlined,
            title: '模拟前端崩溃',
            danger: true,
          ),
          content: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 440),
            child: const Text('前端进程会以非零退出码结束，程序将记录日志并在重启后显示崩溃原因。'),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(context).pop(false),
              child: const Text('取消'),
            ),
            FilledButton(
              style: FilledButton.styleFrom(
                backgroundColor: scheme.error,
                foregroundColor: scheme.onError,
              ),
              onPressed: () => Navigator.of(context).pop(true),
              child: const Text('模拟崩溃'),
            ),
          ],
        );
      },
    );
    if (confirmed != true || !mounted) return;

    final watchdogStarted = await CrashWatchdog.ensureStarted();
    if (!mounted) return;
    if (!watchdogStarted) {
      widget.onShowMessage('无法启动前端崩溃监听器，已取消模拟崩溃。请查看软件日志。');
      return;
    }
    await Future<void>.delayed(const Duration(milliseconds: 250));
    if (!mounted) return;
    CrashReporter.simulateFrontendCrash();
  }

  Future<void> _simulateBackendCrash() async {
    if (_simulatingBackendCrash) return;
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) {
        final scheme = Theme.of(context).colorScheme;
        return AlertDialog(
          insetPadding: _settingsDialogInsetPadding(context),
          title: const NeriDialogTitle(
            icon: Icons.dns_outlined,
            title: '模拟后端崩溃',
            danger: true,
          ),
          content: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 440),
            child: const Text('Python 后端会以非零退出码结束，程序将记录日志并显示崩溃原因。'),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(context).pop(false),
              child: const Text('取消'),
            ),
            FilledButton(
              style: FilledButton.styleFrom(
                backgroundColor: scheme.error,
                foregroundColor: scheme.onError,
              ),
              onPressed: () => Navigator.of(context).pop(true),
              child: const Text('模拟崩溃'),
            ),
          ],
        );
      },
    );
    if (confirmed != true || !mounted) return;

    setState(() => _simulatingBackendCrash = true);
    final previousReport = CrashReporter.latestReport.value;
    try {
      await widget.apiClient.simulateBackendCrash();
      if (!mounted) return;
      widget.onShowMessage('已触发后端崩溃模拟');
      await Future<void>.delayed(const Duration(milliseconds: 2500));
      if (!mounted) return;
      if (identical(CrashReporter.latestReport.value, previousReport)) {
        CrashReporter.recordBackendCrash(
          exitCode: 86,
          logPath: 'logs/${CrashReporter.crashLogFileName}',
          outputTail: '调试模式模拟 Python 后端崩溃。',
        );
      }
    } catch (error) {
      if (!mounted) return;
      widget.onShowMessage('触发后端崩溃模拟失败：$error');
    } finally {
      if (mounted) {
        setState(() => _simulatingBackendCrash = false);
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    return SettingsSection(
      title: '调试模式',
      icon: Icons.bug_report_rounded,
      subtitle: '查看系统与模型环境，收集故障排查信息',
      grouped: false,
      action: MergeSemantics(
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(
              widget.debugModeSaving ? '正在保存' : '已开启',
              style: theme.textTheme.labelLarge,
            ),
            const SizedBox(width: 8),
            Semantics(
              label: '调试模式',
              child: Switch(
                value: true,
                onChanged: widget.debugModeSaving
                    ? null
                    : widget.onDebugModeChanged,
              ),
            ),
          ],
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          FutureBuilder<RuntimeDiagnostics>(
            future: _runtimeFuture,
            builder: (context, snapshot) {
              final fallback = widget.settings?.appVersion ?? '';
              final backend = snapshot.data?.backendVersion ?? '';
              final version = backend.isNotEmpty
                  ? backend
                  : fallback.isNotEmpty
                  ? fallback
                  : snapshot.hasError
                  ? '读取失败'
                  : '正在读取…';
              final system = _DebugCard(
                title: '系统信息',
                icon: Icons.computer_rounded,
                children: [
                  _DebugFactRow(label: '前端版本', value: frontendVersion),
                  _DebugFactRow(label: '后端版本', value: version),
                  _DebugFactRow(label: '后端地址', value: widget.apiClient.baseUrl),
                  _DebugFactRow(
                    label: '运行平台',
                    value: Platform.operatingSystemVersion,
                  ),
                ],
              );
              final hardware = _hardwareCard(context, snapshot);
              return LayoutBuilder(
                builder: (context, constraints) {
                  if (constraints.maxWidth <
                      680 * _settingsTextScale(context)) {
                    return Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [system, const SizedBox(height: 12), hardware],
                    );
                  }
                  return IntrinsicHeight(
                    child: Row(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        Expanded(child: system),
                        const SizedBox(width: 12),
                        Expanded(child: hardware),
                      ],
                    ),
                  );
                },
              );
            },
          ),
          if (widget.dinoRuntimeDetails case final details?) ...[
            const SizedBox(height: 12),
            _DebugCard(
              title: '联合模型运行环境',
              icon: Icons.hub_rounded,
              children: [
                SelectableText(
                  details,
                  style: theme.textTheme.bodyMedium?.copyWith(
                    height: 1.55,
                    color: colors.onSurfaceVariant,
                  ),
                ),
              ],
            ),
          ],
          const SizedBox(height: 20),
          Wrap(
            alignment: WrapAlignment.spaceBetween,
            crossAxisAlignment: WrapCrossAlignment.center,
            spacing: 12,
            runSpacing: 8,
            children: [
              Text(
                '诊断工具',
                style: theme.textTheme.titleMedium?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
              ),
              FilledButton.tonalIcon(
                onPressed: _copyDebugInfo,
                icon: const Icon(Icons.content_copy_rounded, size: 18),
                label: const Text('复制调试信息'),
              ),
            ],
          ),
          const SizedBox(height: 10),
          _tools(context),
          const SizedBox(height: 16),
          _crashTesting(context),
        ],
      ),
    );
  }

  Widget _hardwareCard(
    BuildContext context,
    AsyncSnapshot<RuntimeDiagnostics> snapshot,
  ) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final runtime = snapshot.data;
    final loading = snapshot.connectionState != ConnectionState.done;
    final missing = widget.settings?.missingYoloDependencies;
    final devices = runtime == null
        ? const <String>[]
        : runtime.gpuDevices.isNotEmpty
        ? runtime.gpuDevices
        : runtime.hardwareGpus;
    final error = runtime?.error?.trim() ?? '';
    final cuda = runtime?.pytorchCudaVersion ?? '';
    final version = runtime?.pytorchVersion ?? '';
    final available = runtime?.gpuAvailable == true;
    return _DebugCard(
      title: '计算环境',
      icon: Icons.memory_rounded,
      trailing: IconButton(
        tooltip: '刷新',
        visualDensity: VisualDensity.compact,
        color: colors.onSurfaceVariant,
        onPressed: loading ? null : _refreshRuntime,
        icon: const Icon(Icons.refresh_rounded, size: 21),
      ),
      children: [
        if (loading)
          const LinearProgressIndicator()
        else if (snapshot.hasError)
          SelectableText(
            '读取失败：${snapshot.error}',
            style: theme.textTheme.bodyMedium?.copyWith(color: colors.error),
          )
        else if (runtime != null) ...[
          _DebugFactRow(
            label: 'GPU 状态',
            value: available ? '可用' : '不可用',
            icon: available
                ? Icons.check_circle_rounded
                : Icons.info_outline_rounded,
          ),
          _DebugFactRow(
            label: 'PyTorch',
            value: !runtime.pytorchInstalled
                ? '未安装'
                : [
                    version.isEmpty ? '已安装' : version,
                    if (cuda.isNotEmpty) 'CUDA $cuda',
                  ].join('  ·  '),
          ),
        ],
        _DebugFactRow(
          label: 'YOLO 依赖',
          value: missing == null
              ? '未读取'
              : missing.isEmpty
              ? '完整'
              : '缺少 ${missing.join('、')}',
        ),
        if (!loading && runtime != null)
          _DebugDetails(devices: devices, error: error),
      ],
    );
  }

  Widget _tools(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final tools = [
      (
        '已安装库',
        Icons.inventory_2_outlined,
        () => _showInstalledPackages(context),
      ),
      ('软件日志', Icons.receipt_long_outlined, () => _showSoftwareLogs(context)),
      (
        '上传详细设置',
        Icons.cloud_upload_outlined,
        () => showDialog<void>(
          context: context,
          builder: (_) => TrainingUploadDebugDialog(
            apiClient: widget.apiClient,
            onShowMessage: widget.onShowMessage,
          ),
        ),
      ),
    ];
    return LayoutBuilder(
      builder: (context, constraints) {
        final stacked =
            constraints.maxWidth < 578 * _settingsTextScale(context);
        BorderRadius corners(int index) {
          final start = Radius.circular(index == 0 ? 20 : 6);
          final end = Radius.circular(index == tools.length - 1 ? 20 : 6);
          return stacked
              ? BorderRadius.vertical(top: start, bottom: end)
              : BorderRadius.horizontal(left: start, right: end);
        }

        return Flex(
          direction: stacked ? Axis.vertical : Axis.horizontal,
          mainAxisSize: MainAxisSize.min,
          spacing: 4,
          children: [
            for (final (index, (label, icon, onTap)) in tools.indexed)
              Flexible(
                flex: stacked ? 0 : 1,
                child: Material(
                  color: colors.surfaceContainerLow,
                  borderRadius: corners(index),
                  clipBehavior: Clip.antiAlias,
                  child: InkWell(
                    onTap: onTap,
                    child: Padding(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 16,
                        vertical: 18,
                      ),
                      child: Row(
                        children: [
                          Icon(icon, color: colors.primary, size: 22),
                          const SizedBox(width: 10),
                          Expanded(
                            child: Text(
                              label,
                              style: Theme.of(context).textTheme.titleSmall,
                            ),
                          ),
                          Icon(
                            Icons.chevron_right_rounded,
                            color: colors.onSurfaceVariant,
                            size: 20,
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
          ],
        );
      },
    );
  }

  Widget _crashTesting(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final style = OutlinedButton.styleFrom(foregroundColor: colors.error);
    return Material(
      color: colors.surfaceContainerLow,
      borderRadius: BorderRadius.circular(20),
      clipBehavior: Clip.antiAlias,
      child: ExpansionTile(
        shape: const RoundedRectangleBorder(),
        collapsedShape: const RoundedRectangleBorder(),
        tilePadding: const EdgeInsets.symmetric(horizontal: 14),
        leading: Icon(Icons.warning_amber_rounded, color: colors.error),
        title: Text(
          '崩溃测试',
          style: theme.textTheme.titleSmall?.copyWith(
            fontWeight: FontWeight.w700,
          ),
        ),
        expandedAlignment: Alignment.centerLeft,
        childrenPadding: const EdgeInsets.fromLTRB(14, 0, 14, 14),
        children: [
          Wrap(
            spacing: 8,
            runSpacing: 8,
            children: [
              OutlinedButton.icon(
                style: style,
                onPressed: _simulateFrontendCrash,
                icon: const Icon(Icons.desktop_windows_outlined),
                label: const Text('模拟前端崩溃'),
              ),
              OutlinedButton.icon(
                style: style,
                onPressed: _simulatingBackendCrash
                    ? null
                    : _simulateBackendCrash,
                icon: _simulatingBackendCrash
                    ? const SettingsProgressIndicator()
                    : const Icon(Icons.dns_outlined),
                label: const Text('模拟后端崩溃'),
              ),
            ],
          ),
        ],
      ),
    );
  }
}

class _DebugCard extends StatelessWidget {
  const _DebugCard({
    required this.title,
    required this.icon,
    required this.children,
    this.trailing,
  });
  final String title;
  final IconData icon;
  final List<Widget> children;
  final Widget? trailing;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Material(
      color: theme.colorScheme.surfaceContainerLow,
      borderRadius: BorderRadius.circular(20),
      child: Padding(
        padding: const EdgeInsets.fromLTRB(18, 12, 18, 16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            ConstrainedBox(
              constraints: const BoxConstraints(minHeight: 40),
              child: Row(
                children: [
                  Icon(icon, size: 21, color: theme.colorScheme.primary),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Text(
                      title,
                      style: theme.textTheme.titleMedium?.copyWith(
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                  ),
                  if (trailing != null) trailing!,
                ],
              ),
            ),
            const SizedBox(height: 6),
            ...children,
          ],
        ),
      ),
    );
  }
}

class _DebugFactRow extends StatelessWidget {
  const _DebugFactRow({required this.label, required this.value, this.icon});
  final String label;
  final String value;
  final IconData? icon;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 5),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          SizedBox(
            width: 86 * _settingsTextScale(context),
            child: Text(
              label,
              style: theme.textTheme.bodyMedium?.copyWith(
                color: colors.onSurfaceVariant,
              ),
            ),
          ),
          if (icon != null) ...[
            Icon(icon, size: 18, color: colors.primary),
            const SizedBox(width: 5),
          ],
          Expanded(
            child: SelectionArea(
              child: OverflowMarquee(
                value,
                style: theme.textTheme.bodyMedium?.copyWith(
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _DebugDetails extends StatefulWidget {
  const _DebugDetails({required this.devices, required this.error});
  final List<String> devices;
  final String error;

  @override
  State<_DebugDetails> createState() => _DebugDetailsState();
}

class _DebugDetailsState extends State<_DebugDetails> {
  bool expanded = false;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        TextButton.icon(
          onPressed: () => setState(() => expanded = !expanded),
          icon: Icon(
            expanded ? Icons.expand_less_rounded : Icons.expand_more_rounded,
          ),
          label: const Text('设备与诊断'),
          style: TextButton.styleFrom(
            foregroundColor: theme.colorScheme.primary,
            padding: EdgeInsets.zero,
            minimumSize: const Size(48, 40),
          ),
        ),
        if (expanded) ...[
          if (widget.devices.isEmpty) const Text('未读取到显卡信息'),
          for (final device in widget.devices)
            SelectionArea(
              child: OverflowMarquee(
                device,
                style: theme.textTheme.bodyMedium?.copyWith(height: 1.55),
              ),
            ),
          if (widget.error.isNotEmpty)
            SelectableText(
              '诊断信息：${widget.error}',
              style: theme.textTheme.bodyMedium?.copyWith(height: 1.55),
            ),
        ],
      ],
    );
  }
}

class _InstalledPackagesDialog extends StatefulWidget {
  const _InstalledPackagesDialog({
    required this.apiClient,
    required this.onShowMessage,
  });

  final NeriApiClient apiClient;
  final ValueChanged<String> onShowMessage;

  @override
  State<_InstalledPackagesDialog> createState() =>
      _InstalledPackagesDialogState();
}

class _InstalledPackagesDialogState extends State<_InstalledPackagesDialog> {
  late final Future<List<InstalledPackageInfo>> _packagesFuture;

  @override
  void initState() {
    super.initState();
    _packagesFuture = widget.apiClient.fetchInstalledPackages();
  }

  Future<void> _copyPackages(List<InstalledPackageInfo> packages) async {
    final text = packages
        .map((package) => '${package.name}==${package.version}')
        .join('\n');
    await Clipboard.setData(ClipboardData(text: text));
    widget.onShowMessage('已安装库列表已复制');
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return AlertDialog(
      insetPadding: _settingsDialogInsetPadding(context),
      title: const NeriDialogTitle(
        icon: Icons.inventory_2_rounded,
        title: '已安装库',
      ),
      content: SizedBox(
        width: 560,
        height: _settingsDialogListHeight(context, preferred: 520),
        child: FutureBuilder<List<InstalledPackageInfo>>(
          future: _packagesFuture,
          builder: (context, snapshot) {
            if (snapshot.connectionState != ConnectionState.done) {
              return const Center(child: SettingsProgressIndicator());
            }
            if (snapshot.hasError) {
              return _DebugDialogMessage(
                icon: Icons.error_outline_rounded,
                message: '读取已安装库失败：${snapshot.error}',
              );
            }

            final packages = snapshot.data ?? const <InstalledPackageInfo>[];
            if (packages.isEmpty) {
              return const _DebugDialogMessage(
                icon: Icons.inventory_2_outlined,
                message: '未读取到已安装库。',
              );
            }

            return Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Row(
                  children: [
                    Expanded(
                      child: Text(
                        '${packages.length} 个库',
                        style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                          color: scheme.onSurfaceVariant,
                        ),
                      ),
                    ),
                    TextButton.icon(
                      onPressed: () => _copyPackages(packages),
                      icon: const Icon(Icons.copy_rounded),
                      label: const Text('复制全部'),
                    ),
                  ],
                ),
                const SizedBox(height: 8),
                Expanded(
                  child: Material(
                    color: scheme.surfaceContainerLow,
                    borderRadius: BorderRadius.circular(16),
                    clipBehavior: Clip.antiAlias,
                    child: ListView.separated(
                      padding: const EdgeInsets.symmetric(vertical: 4),
                      itemCount: packages.length,
                      separatorBuilder: (_, _) => Divider(
                        height: 1,
                        indent: 12,
                        endIndent: 12,
                        color: scheme.outlineVariant.withValues(alpha: 0.5),
                      ),
                      itemBuilder: (context, index) {
                        final package = packages[index];
                        return ListTile(
                          dense: true,
                          contentPadding: const EdgeInsets.symmetric(
                            horizontal: 12,
                          ),
                          title: Text(
                            package.name,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                          ),
                          trailing: SelectableText(package.version),
                        );
                      },
                    ),
                  ),
                ),
              ],
            );
          },
        ),
      ),
      actions: [
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text('关闭'),
        ),
      ],
    );
  }
}

class _SoftwareLogsDialog extends StatefulWidget {
  const _SoftwareLogsDialog({required this.onShowMessage});

  final ValueChanged<String> onShowMessage;

  @override
  State<_SoftwareLogsDialog> createState() => _SoftwareLogsDialogState();
}

class _SoftwareLogsDialogState extends State<_SoftwareLogsDialog> {
  static const _logPreviewMaxBytes = 32000;

  final _logReader = LocalDebugLogReader();
  late final Future<List<DebugLogInfo>> _logsFuture;
  DebugLogInfo? _selectedLog;
  Future<DebugLogContent>? _contentFuture;

  @override
  void initState() {
    super.initState();
    _logsFuture = _logReader.listLogs();
  }

  void _selectLog(DebugLogInfo log) {
    setState(() {
      _selectedLog = log;
      _contentFuture = _logReader.readLog(log, maxBytes: _logPreviewMaxBytes);
    });
  }

  void _previewSelectedLog() {
    final log = _selectedLog;
    if (log == null) return;
    setState(() {
      _contentFuture = _logReader.readLog(log, maxBytes: _logPreviewMaxBytes);
    });
  }

  Future<void> _copyLog(DebugLogContent log) async {
    await Clipboard.setData(ClipboardData(text: log.content));
    widget.onShowMessage('日志内容已复制');
  }

  Future<void> _openLogExternally(DebugLogInfo log) async {
    try {
      if (Platform.isWindows) {
        await Process.run('cmd', ['/c', 'start', '', log.path]);
      } else if (Platform.isMacOS) {
        await Process.run('open', [log.path]);
      } else if (Platform.isLinux) {
        await Process.run('xdg-open', [log.path]);
      } else {
        await Clipboard.setData(ClipboardData(text: log.path));
        widget.onShowMessage('日志路径已复制');
        return;
      }
      widget.onShowMessage('已交给系统打开日志');
    } catch (error) {
      await Clipboard.setData(ClipboardData(text: log.path));
      widget.onShowMessage('打开日志失败，已复制路径：$error');
    }
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return AlertDialog(
      insetPadding: _settingsDialogInsetPadding(context),
      title: const NeriDialogTitle(
        icon: Icons.receipt_long_rounded,
        title: '软件日志',
      ),
      content: SizedBox(
        width: 820,
        height: _settingsDialogListHeight(context, preferred: 560),
        child: FutureBuilder<List<DebugLogInfo>>(
          future: _logsFuture,
          builder: (context, snapshot) {
            if (snapshot.connectionState != ConnectionState.done) {
              return const Center(child: SettingsProgressIndicator());
            }
            if (snapshot.hasError) {
              return _DebugDialogMessage(
                icon: Icons.error_outline_rounded,
                message: '读取软件日志失败：${snapshot.error}',
              );
            }

            final logs = snapshot.data ?? const <DebugLogInfo>[];
            if (logs.isEmpty) {
              return const _DebugDialogMessage(
                icon: Icons.receipt_long_outlined,
                message: '未找到软件日志。',
              );
            }
            if (_selectedLog == null) {
              WidgetsBinding.instance.addPostFrameCallback((_) {
                if (mounted && _selectedLog == null) {
                  _selectLog(logs.first);
                }
              });
            }

            final logList = Material(
              color: scheme.surfaceContainerLow,
              borderRadius: BorderRadius.circular(16),
              clipBehavior: Clip.antiAlias,
              child: ListView.separated(
                padding: const EdgeInsets.symmetric(vertical: 4),
                itemCount: logs.length,
                separatorBuilder: (_, _) => Divider(
                  height: 1,
                  indent: 12,
                  endIndent: 12,
                  color: scheme.outlineVariant.withValues(alpha: 0.5),
                ),
                itemBuilder: (context, index) {
                  final log = logs[index];
                  return ListTile(
                    dense: true,
                    selected: log.path == _selectedLog?.path,
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(12),
                    ),
                    contentPadding: const EdgeInsets.symmetric(horizontal: 12),
                    title: Text(
                      log.name,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                    ),
                    subtitle: Text(_formatBytes(log.sizeBytes)),
                    onTap: () => _selectLog(log),
                  );
                },
              ),
            );
            final contentPane = Container(
              padding: const EdgeInsets.fromLTRB(14, 12, 10, 12),
              decoration: BoxDecoration(
                color: scheme.surfaceContainerLow,
                borderRadius: BorderRadius.circular(16),
              ),
              child: _buildSelectedLogContent(),
            );
            return LayoutBuilder(
              builder: (context, constraints) {
                final stacked =
                    constraints.maxWidth < 560 * _settingsTextScale(context);
                if (stacked) {
                  return Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      SizedBox(
                        height: math.min(150.0, constraints.maxHeight * 0.34),
                        child: logList,
                      ),
                      const SizedBox(height: 10),
                      Expanded(child: contentPane),
                    ],
                  );
                }
                return Row(
                  children: [
                    SizedBox(width: 260, child: logList),
                    const SizedBox(width: 12),
                    Expanded(child: contentPane),
                  ],
                );
              },
            );
          },
        ),
      ),
      actions: [
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text('关闭'),
        ),
      ],
    );
  }

  Widget _buildSelectedLogContent() {
    final selectedLog = _selectedLog;
    if (selectedLog == null) {
      return const _DebugDialogMessage(
        icon: Icons.receipt_long_outlined,
        message: '选择一个日志查看内容。',
      );
    }

    final future = _contentFuture;
    if (future == null) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          _SelectedLogHeader(
            log: selectedLog,
            onPreview: _previewSelectedLog,
            onOpenExternal: () => _openLogExternally(selectedLog),
          ),
          const SizedBox(height: 12),
          Expanded(
            child: _DebugDialogMessage(
              icon: Icons.article_outlined,
              message: '正在准备日志预览，也可以用系统打开完整日志。',
            ),
          ),
        ],
      );
    }

    return FutureBuilder<DebugLogContent>(
      future: future,
      builder: (context, snapshot) {
        if (snapshot.connectionState != ConnectionState.done) {
          return const Center(child: SettingsProgressIndicator());
        }
        if (snapshot.hasError) {
          return _DebugDialogMessage(
            icon: Icons.error_outline_rounded,
            message: '读取日志内容失败：${snapshot.error}',
          );
        }

        final log = snapshot.data;
        if (log == null) {
          return const _DebugDialogMessage(
            icon: Icons.receipt_long_outlined,
            message: '日志内容为空。',
          );
        }

        return Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            _SelectedLogHeader(
              log: log,
              onPreview: _previewSelectedLog,
              onOpenExternal: () => _openLogExternally(log),
              onCopy: () => _copyLog(log),
            ),
            if (log.truncated)
              Padding(
                padding: const EdgeInsets.only(top: 6),
                child: Text(
                  '内容过长，仅显示末尾部分。',
                  style: Theme.of(context).textTheme.bodySmall?.copyWith(
                    color: Theme.of(context).colorScheme.error,
                  ),
                ),
              ),
            const SizedBox(height: 8),
            Expanded(
              child: Scrollbar(
                child: SingleChildScrollView(
                  child: SelectableText(
                    log.content.isEmpty ? '日志为空。' : log.content,
                    style: const TextStyle(
                      fontFamily: 'Consolas',
                      fontSize: 12,
                    ),
                  ),
                ),
              ),
            ),
          ],
        );
      },
    );
  }
}

class _SelectedLogHeader extends StatelessWidget {
  const _SelectedLogHeader({
    required this.log,
    required this.onPreview,
    required this.onOpenExternal,
    this.onCopy,
  });

  final DebugLogInfo log;
  final VoidCallback onPreview;
  final VoidCallback onOpenExternal;
  final VoidCallback? onCopy;

  @override
  Widget build(BuildContext context) {
    final textTheme = Theme.of(context).textTheme;
    final scheme = Theme.of(context).colorScheme;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Text(
          log.name,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: textTheme.titleSmall,
        ),
        const SizedBox(height: 4),
        Text(
          '${_formatBytes(log.sizeBytes)}'
          '${log.modifiedAt == null ? '' : ' · ${_formatLogTime(log.modifiedAt)}'}',
          style: textTheme.bodySmall?.copyWith(color: scheme.onSurfaceVariant),
        ),
        const SizedBox(height: 8),
        LayoutBuilder(
          builder: (context, constraints) {
            if (constraints.maxWidth < 360 * _settingsTextScale(context)) {
              return Wrap(
                spacing: 8,
                runSpacing: 8,
                children: [
                  IconButton.filledTonal(
                    tooltip: '预览尾部',
                    onPressed: onPreview,
                    icon: const Icon(Icons.segment_rounded),
                  ),
                  IconButton.outlined(
                    tooltip: '用系统打开',
                    onPressed: onOpenExternal,
                    icon: const Icon(Icons.open_in_new_rounded),
                  ),
                  if (onCopy != null)
                    IconButton(
                      tooltip: '复制预览',
                      onPressed: onCopy,
                      icon: const Icon(Icons.copy_rounded),
                    ),
                ],
              );
            }
            return Wrap(
              spacing: 8,
              runSpacing: 8,
              children: [
                FilledButton.tonalIcon(
                  onPressed: onPreview,
                  icon: const Icon(Icons.segment_rounded),
                  label: const Text('预览尾部'),
                ),
                OutlinedButton.icon(
                  onPressed: onOpenExternal,
                  icon: const Icon(Icons.open_in_new_rounded),
                  label: const Text('用系统打开'),
                ),
                if (onCopy != null)
                  TextButton.icon(
                    onPressed: onCopy,
                    icon: const Icon(Icons.copy_rounded),
                    label: const Text('复制预览'),
                  ),
              ],
            );
          },
        ),
      ],
    );
  }
}

class _DebugDialogMessage extends StatelessWidget {
  const _DebugDialogMessage({required this.icon, required this.message});

  final IconData icon;
  final String message;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Center(
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          NeriEmblem(icon, size: 44),
          const SizedBox(height: 12),
          ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 360),
            child: Text(
              message,
              textAlign: TextAlign.center,
              style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                color: scheme.onSurfaceVariant,
                height: 1.5,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _AboutInfo extends StatefulWidget {
  const _AboutInfo({
    required this.settings,
    required this.debugModeEnabled,
    required this.debugModeSaving,
    required this.onDebugModeChanged,
    required this.onOpenUrl,
    required this.onShowMessage,
  });

  final NeriSettings? settings;
  final bool debugModeEnabled;
  final bool debugModeSaving;
  final ValueChanged<bool> onDebugModeChanged;
  final ValueChanged<String> onOpenUrl;
  final ValueChanged<String> onShowMessage;

  @override
  State<_AboutInfo> createState() => _AboutInfoState();
}

class _AboutInfoState extends State<_AboutInfo> {
  int _versionTapCount = 0;
  Timer? _versionTapResetTimer;

  @override
  void didUpdateWidget(covariant _AboutInfo oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.debugModeEnabled != widget.debugModeEnabled) {
      _versionTapResetTimer?.cancel();
      _versionTapCount = 0;
    }
  }

  @override
  void dispose() {
    _versionTapResetTimer?.cancel();
    super.dispose();
  }

  void _handleVersionTap() {
    if (widget.debugModeSaving) {
      widget.onShowMessage('调试模式正在保存');
      return;
    }
    if (widget.debugModeEnabled) {
      widget.onShowMessage('调试模式已开启');
      return;
    }

    final nextCount = _versionTapCount + 1;
    final remaining = _debugTapThreshold - nextCount;
    _versionTapResetTimer?.cancel();

    if (remaining <= 0) {
      setState(() => _versionTapCount = 0);
      widget.onDebugModeChanged(true);
      return;
    }

    setState(() => _versionTapCount = nextCount);
    if (remaining <= 2) {
      widget.onShowMessage('再点击 $remaining 次开启调试模式');
    }
    _versionTapResetTimer = Timer(_debugTapResetDuration, () {
      if (!mounted) return;
      setState(() => _versionTapCount = 0);
    });
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final textTheme = Theme.of(context).textTheme;
    final settings = widget.settings;
    final version = settings?.appVersion.isNotEmpty == true
        ? settings!.appVersion
        : '未读取到版本信息';

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(4, 4, 4, 12),
          child: Row(
            children: [
              _AboutLogo(color: scheme.primary),
              const SizedBox(width: 16),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'Neri',
                      style: textTheme.headlineSmall?.copyWith(
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                    const SizedBox(height: 4),
                    Text(
                      'NERI Enables Rapid Identification',
                      style: textTheme.bodyMedium?.copyWith(
                        color: scheme.onSurfaceVariant,
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
        Card.outlined(
          margin: EdgeInsets.zero,
          clipBehavior: Clip.antiAlias,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(20),
          ),
          child: Column(
            children: [
              ListTile(
                leading: const Icon(Icons.tag_rounded),
                title: const Text('版本号'),
                subtitle: Text(version),
                trailing: widget.debugModeEnabled
                    ? Tooltip(
                        message: '调试模式已开启',
                        child: Icon(
                          Icons.bug_report_rounded,
                          color: scheme.primary,
                        ),
                      )
                    : null,
                onTap: _handleVersionTap,
              ),
              const Divider(height: 1),
              ListTile(
                leading: const Icon(Icons.article_outlined),
                title: const Text('更新说明'),
                subtitle: const Text('查看版本更新记录'),
                trailing: const Icon(Icons.open_in_new_rounded),
                onTap: () => widget.onOpenUrl(_releaseNotesUrl),
              ),
              const Divider(height: 1),
              ListTile(
                leading: const Icon(Icons.language_rounded),
                title: const Text('官网'),
                subtitle: const Text('访问 Neri 官方网站'),
                trailing: const Icon(Icons.open_in_new_rounded),
                onTap: () => widget.onOpenUrl(_officialWebsiteUrl),
              ),
              const Divider(height: 1),
              ListTile(
                leading: const Icon(Icons.feedback_outlined),
                title: const Text('反馈建议'),
                subtitle: const Text('提交问题或功能建议'),
                trailing: const Icon(Icons.open_in_new_rounded),
                onTap: () => widget.onOpenUrl(_feedbackUrl),
              ),
              const Divider(height: 1),
              ListTile(
                leading: const Icon(Icons.code_rounded),
                title: const Text('源代码'),
                subtitle: const Text('查看 GitHub 项目仓库'),
                trailing: const Icon(Icons.open_in_new_rounded),
                onTap: () => widget.onOpenUrl(_sourceCodeUrl),
              ),
            ],
          ),
        ),
      ],
    );
  }
}

class _AboutLogo extends StatelessWidget {
  const _AboutLogo({required this.color});

  final Color color;
  static File? _cachedLogoFile;

  @override
  Widget build(BuildContext context) {
    final logoFile = _resolveLogoFile();
    return ClipRRect(
      borderRadius: BorderRadius.circular(8),
      child: Image.file(
        logoFile,
        width: 56,
        height: 56,
        cacheWidth: (56 * MediaQuery.devicePixelRatioOf(context)).ceil(),
        fit: BoxFit.contain,
        errorBuilder: (context, error, stackTrace) {
          return Icon(Icons.camera_outdoor_rounded, size: 48, color: color);
        },
      ),
    );
  }

  File _resolveLogoFile() {
    final cached = _cachedLogoFile;
    if (cached != null) return cached;
    final candidates = <File>[File('res/logo.png'), File('../res/logo.png')];
    for (final file in candidates) {
      if (file.existsSync()) {
        _cachedLogoFile = file;
        return file;
      }
    }
    _cachedLogoFile = candidates.first;
    return candidates.first;
  }
}

class _MutedText extends StatelessWidget {
  const _MutedText(this.text);

  final String text;

  @override
  Widget build(BuildContext context) {
    return Align(
      alignment: Alignment.centerLeft,
      child: Text(
        text,
        style: Theme.of(context).textTheme.bodySmall?.copyWith(
          color: Theme.of(context).colorScheme.onSurfaceVariant,
        ),
      ),
    );
  }
}

class _ColorSwatch extends StatelessWidget {
  const _ColorSwatch({
    required this.option,
    required this.selected,
    required this.onTap,
  });

  final SeedColorOption option;
  final bool selected;
  final VoidCallback? onTap;
  static final Map<(int, Brightness), ColorScheme> _previewSchemeCache = {};

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final preview = _previewSchemeCache.putIfAbsent(
      (option.color.toARGB32(), theme.brightness),
      () => ColorScheme.fromSeed(
        seedColor: option.color,
        brightness: theme.brightness,
      ),
    );
    final reduceMotion = MediaQuery.disableAnimationsOf(context);

    return Semantics(
      selected: selected,
      inMutuallyExclusiveGroup: true,
      child: Tooltip(
        message: option.label,
        excludeFromSemantics: true,
        child: TextButton(
          onPressed: onTap,
          style: TextButton.styleFrom(
            foregroundColor: selected
                ? scheme.onSecondaryContainer
                : scheme.onSurfaceVariant,
            backgroundColor: selected
                ? scheme.secondaryContainer
                : scheme.surfaceContainerLow,
            disabledBackgroundColor: scheme.surfaceContainerLow,
            minimumSize: const Size(48, 48),
            padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 12),
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(selected ? 24 : 14),
            ),
            animationDuration: reduceMotion
                ? Duration.zero
                : const Duration(milliseconds: 220),
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              AnimatedScale(
                scale: selected ? 1.08 : 1,
                duration: reduceMotion
                    ? Duration.zero
                    : const Duration(milliseconds: 320),
                curve: const Cubic(0.34, 1.56, 0.64, 1),
                child: Opacity(
                  opacity: onTap == null ? 0.38 : 1,
                  child: SizedBox(
                    width: 64,
                    height: 42,
                    child: Stack(
                      fit: StackFit.expand,
                      children: [
                        CustomPaint(painter: _PaletteLandscapePainter(preview)),
                        if (selected)
                          Align(
                            alignment: AlignmentDirectional.bottomEnd,
                            child: CircleAvatar(
                              radius: 11,
                              backgroundColor: scheme.primary,
                              foregroundColor: scheme.onPrimary,
                              child: const Icon(Icons.check_rounded, size: 16),
                            ),
                          ),
                      ],
                    ),
                  ),
                ),
              ),
              const SizedBox(height: 8),
              Text(
                option.label,
                textAlign: TextAlign.center,
                style: TextStyle(
                  fontWeight: selected ? FontWeight.w700 : FontWeight.w500,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _PaletteLandscapePainter extends CustomPainter {
  const _PaletteLandscapePainter(this.scheme);

  final ColorScheme scheme;

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint();
    final w = size.width;
    final h = size.height;
    canvas.save();
    canvas.clipRRect(
      RRect.fromRectAndRadius(Offset.zero & size, const Radius.circular(12)),
    );
    canvas.drawColor(scheme.primaryContainer, BlendMode.srcOver);
    canvas.drawCircle(
      Offset(w * 0.72, h * 0.32),
      h * 0.15,
      paint..color = scheme.tertiary,
    );
    canvas.drawPath(
      Path()
        ..moveTo(0, h * 0.66)
        ..lineTo(w * 0.32, h * 0.24)
        ..lineTo(w, h)
        ..lineTo(0, h)
        ..close(),
      paint..color = scheme.secondary,
    );
    canvas.drawPath(
      Path()
        ..moveTo(0, h)
        ..quadraticBezierTo(w * 0.52, h * 0.46, w, h * 0.58)
        ..lineTo(w, h)
        ..close(),
      paint..color = scheme.primary,
    );
    canvas.restore();
  }

  @override
  bool shouldRepaint(covariant _PaletteLandscapePainter oldDelegate) {
    return oldDelegate.scheme != scheme;
  }
}

String _debugInfoText({
  required NeriSettings? settings,
  required NeriApiClient apiClient,
  required bool debugModeEnabled,
  RuntimeDiagnostics? runtime,
}) {
  final missing = settings?.missingYoloDependencies ?? const <String>[];
  final backendVersion = runtime?.backendVersion.isNotEmpty == true
      ? runtime!.backendVersion
      : settings?.appVersion ?? '';
  return <String>[
    'Neri debug information',
    'Frontend version: $frontendVersion',
    'Backend version: $backendVersion',
    'Backend URL: ${apiClient.baseUrl}',
    'Debug mode: $debugModeEnabled',
    'Platform: ${Platform.operatingSystem} ${Platform.operatingSystemVersion}',
    'GPU status: ${runtime == null ? settings?.gpuAvailable ?? false : _runtimeGpuStatus(runtime)}',
    'Missing YOLO dependencies: ${missing.isEmpty ? 'none' : missing.join(', ')}',
    'Model directory: ${settings?.modelDirectory ?? ''}',
    'Classification model directory: ${settings?.classificationModelDirectory ?? ''}',
    'Detection model count: ${settings?.availableModels.length ?? 0}',
    'Classification model count: ${settings?.availableClassificationModels.length ?? 0}',
  ].join('\n');
}

String _runtimeGpuStatus(RuntimeDiagnostics runtime) {
  final pytorchVersion = runtime.pytorchInstalled
      ? 'PyTorch ${runtime.pytorchVersion?.isNotEmpty == true ? runtime.pytorchVersion : '未知版本'}'
      : 'PyTorch 未安装';
  final cudaVersion = runtime.pytorchCudaVersion?.isNotEmpty == true
      ? 'CUDA ${runtime.pytorchCudaVersion}'
      : null;
  final deviceNames = runtime.gpuDevices.isNotEmpty
      ? runtime.gpuDevices
      : runtime.hardwareGpus;
  final devices = deviceNames.isEmpty ? '未读取到显卡信息' : deviceNames.join('、');
  final status = runtime.gpuAvailable ? '可用' : '不可用';
  final parts = <String>[status, devices, pytorchVersion];
  if (cudaVersion != null) parts.add(cudaVersion);
  if (runtime.error?.isNotEmpty == true) {
    parts.add('诊断信息：${runtime.error}');
  }
  return parts.join(' · ');
}

String _formatBytes(int bytes) {
  if (bytes < 1024) return '$bytes B';
  const units = <String>['KB', 'MB', 'GB'];
  var value = bytes / 1024;
  var index = 0;
  while (value >= 1024 && index < units.length - 1) {
    value /= 1024;
    index += 1;
  }
  return '${value.toStringAsFixed(value >= 10 ? 1 : 2)} ${units[index]}';
}

String _formatLogTime(String? value) {
  if (value == null || value.isEmpty) return '';
  try {
    return DateTime.parse(value).toLocal().toString().split('.').first;
  } catch (_) {
    return value;
  }
}

bool _boolSetting(Map<String, dynamic> values, String key, bool fallback) {
  final value = values[key];
  if (value is bool) return value;
  if (value is String) return value.toLowerCase() == 'true';
  return fallback;
}

double _doubleSetting(
  Map<String, dynamic> values,
  String key,
  double fallback,
) {
  final value = values[key];
  if (value is num) return value.toDouble();
  if (value is String) return double.tryParse(value) ?? fallback;
  return fallback;
}

int _intSetting(Map<String, dynamic> values, String key, int fallback) {
  final value = values[key];
  if (value is int) return value;
  if (value is num) return value.round();
  if (value is String) return int.tryParse(value) ?? fallback;
  return fallback;
}

String _stringSetting(
  Map<String, dynamic> values,
  String key,
  String fallback,
) {
  final value = values[key];
  if (value is String) return value;
  return fallback;
}

List<String> _stringListSetting(
  Map<String, dynamic> values,
  String key,
  List<String> fallback,
) {
  final value = values[key];
  if (value is List) {
    return value.map((item) => item.toString()).toList();
  }
  return List<String>.from(fallback);
}

Map<String, int> _intMapSetting(Map<String, dynamic> values, String key) {
  final value = values[key];
  if (value is! Map) return const <String, int>{};
  return value.map((key, value) {
    final parsed = switch (value) {
      int number => number,
      num number => number.round(),
      String text => int.tryParse(text) ?? 0,
      _ => 0,
    };
    return MapEntry(key.toString(), parsed);
  });
}
