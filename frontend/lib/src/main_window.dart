import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:window_manager/window_manager.dart';

import 'widgets/false_positive_dialogs.dart';
import 'api_client.dart';
import 'app_updater.dart';
import 'crash_reporter.dart';
import 'crash_watchdog.dart';
import 'python_runtime.dart';
import 'python_runtime_guard.dart';
import 'dino_startup_check.dart';
import 'frontend_version.dart';
import 'local_maintenance_status.dart';
import 'models/close_behavior.dart';
import 'models/export_result.dart';
import 'models/job.dart';
import 'models/model_acceleration.dart';
import 'models/settings.dart';
import 'models/theme_settings.dart';
import 'models/video_processing_mode.dart';
import 'privacy/privacy_gate_overlay.dart';
import 'privacy/privacy_status.dart';
import 'screens/preview_screen.dart';
import 'screens/settings_screen.dart';
import 'screens/species_validation_screen.dart';
import 'screens/start_screen.dart';
import 'utils/job_result_refresh.dart';
import 'utils/startup_timing.dart';
import 'utils/async_refresh_gate.dart';
import 'utils/local_detection_items.dart';
import 'utils/media_display_order.dart';
import 'utils/directory_browsing_scope.dart';
import 'utils/external_target_launcher.dart';
import 'utils/media_file_types.dart';
import 'utils/preview_snapshot_cache.dart';
import 'utils/preview_change_refresh.dart';
import 'utils/preview_work.dart';
import 'utils/review_quality_backfill.dart';
import 'utils/project_root_resolver.dart';
import 'utils/settings_value_reader.dart';
import 'utils/startup_preferences.dart';
import 'widgets/preview_progress.dart';
import 'utils/species_search.dart';
import 'widgets/retained_tab.dart';
import 'widgets/onboarding.dart';
import 'widgets/expressive_dialog.dart';
import 'widgets/app_menu_style.dart';
import 'widgets/notification_card.dart';
import 'widgets/validation_group_menu.dart';
import 'widgets/workspace_panels.dart';
import 'widgets/window_overlays.dart';

part 'main_window_runtime_part.dart';
part 'main_window_actions_part.dart';
part 'main_window_ui_part.dart';
part 'main_window_navigation_part.dart';

const _lastInputPathKey = 'last_input_path';
const _lastBrowseDirectoryKey = 'last_browse_directory';

String? resolveDinoValidationModelPath(ModelInfo? model, String? selectedPath) {
  final path = selectedPath?.trim() ?? '';
  if (model?.isDino != true || path.isEmpty) return null;
  return path;
}

class MainWindow extends StatefulWidget {
  const MainWindow({
    required this.apiClient,
    required this.themeNotifier,
    this.dinoStartupCheck,
    this.previewCache,
    this.preferences,
    this.maintenanceStatusStore,
    @visibleForTesting this.preflightDecisionDialog,
    super.key,
  });

  final NeriApiClient apiClient;
  final ValueNotifier<ThemeSettings> themeNotifier;
  final DinoStartupCheck? dinoStartupCheck;
  final PreviewSnapshotCache? previewCache;
  final StartupPreferences? preferences;
  final LocalMaintenanceStatusStore? maintenanceStatusStore;
  @visibleForTesting
  final Future<bool?> Function(
    BuildContext context,
    JobPreflightResult preflight,
  )?
  preflightDecisionDialog;

  @override
  State<MainWindow> createState() => _MainWindowState();
}

class _MainWindowState extends State<MainWindow> with WindowListener {
  static const _windowsShellChannel = MethodChannel('neri/windows_shell');
  static const _quickMarkUsageCountsKey = 'quick_mark_usage_counts';
  static const _quickMarkRecentHistoryKey = 'quick_mark_recent_history';
  static const _navigationItems = <_NavigationRailEntry>[
    _NavigationRailEntry(
      label: '开始',
      icon: Icons.home_outlined,
      selectedIcon: Icons.home_rounded,
    ),
    _NavigationRailEntry(
      label: '预览',
      icon: Icons.photo_library_outlined,
      selectedIcon: Icons.photo_library_rounded,
    ),
    _NavigationRailEntry(
      label: '校验',
      icon: Icons.fact_check_outlined,
      selectedIcon: Icons.fact_check_rounded,
    ),
    _NavigationRailEntry(
      label: '设置',
      icon: Icons.settings_outlined,
      selectedIcon: Icons.settings_rounded,
    ),
  ];

  static const _backendOutputTailMaxCharacters = 12000;
  static const _maxPreviewMetadataCacheEntries = 256;
  static const _activePollInterval = Duration(seconds: 2);
  static const _idlePollInterval = Duration(seconds: 10);

  final _inputController = TextEditingController();
  ({DetectionItem source, DetectionItem detail})? _readOnlyPreviewDetail;
  final Map<String, DetectionItem> _previewMetadataCache =
      <String, DetectionItem>{};
  final Map<String, ({int version, Object token})> _previewMetadataLoading = {};
  final Set<int> _expectedBackendExitPids = <int>{};
  late final _maintenanceStatusStore =
      widget.maintenanceStatusStore ?? LocalMaintenanceStatusStore();
  final _appUpdater = AppUpdater();
  late final DinoStartupCheck _dinoStartupCheck =
      widget.dinoStartupCheck ?? DinoStartupCheck();
  late final StartupPreferences _preferences =
      widget.preferences ?? StartupPreferences();

  NeriSettings? _settings;
  List<ProcessingJob> _jobs = const <ProcessingJob>[];
  List<DetectionItem> _previewItems = const <DetectionItem>[];
  final _validationItemsCache = ValidationItemsCache();
  final _validationScreenKey = GlobalKey<SpeciesValidationScreenState>();
  final _settingsKey = GlobalKey<SettingsScreenState>();
  final _guideTargets = OnboardingTargets();
  static const _guideSeenKey = 'onboarding_seen';
  bool _guideChecked = false;
  bool _guideOpen = false;
  bool _settingsRequested = false;
  final _availableGroupTargets = ValueNotifier<ValidationTargets?>(null);
  final _directoryScope = DirectoryBrowsingScope();
  final _directoryMenuController = MenuController();
  ValidationGroupView _validationGroupView = defaultValidationGroupView;
  ValidationBoxFilters _validationBoxFilters = defaultValidationBoxFilters;
  final _directoryRequests = <String>{};
  late final _previewCache = widget.previewCache ?? PreviewSnapshotCache();
  String? _directoryChoicesLoadedRoot;
  String? _pendingBrowseDirectoryRoot;
  String? _pendingBrowseDirectory;
  final Map<String, ProcessingJob> _completeJobsById = {};
  final _refreshGate = AsyncRefreshGate();
  final Set<String> _expandedJobIds = {};
  final Set<String> _loadingJobDetailIds = {};
  final Set<String> _failedJobDetailIds = {};
  Timer? _pollTimer;
  bool _pollingEnabled = false;
  Timer? _snackBarCloseTimer;
  Timer? _previewRefreshTimer;
  Timer? _inputDirectoryChangeTimer;
  Timer? _startSettingsSaveTimer;
  Timer? _quickMarkSaveTimer;
  Map<String, dynamic>? _pendingQuickMarkPatch;
  int _quickMarkSaveRevision = 0;
  int _savedQuickMarkRevision = 0;
  Future<void> _settingsSaveQueue = Future<void>.value();
  bool _windowHiddenToTray = false;
  bool _windowMinimized = false;
  StreamSubscription<FileSystemEvent>? _inputDirectoryWatcher;
  int _inputDirectoryWatcherGeneration = 0;
  Process? _backendProcess;
  Future<void>? _backendShutdownTask;
  Future<void>? _closeBackendShutdownTask;
  int _previewRefreshRequestId = 0;
  int _rootPreviewRequestId = 0;
  int _scopedPreviewVersion = 0;
  bool _deferredMemory = false;
  late final _reviewQuality = ReviewQualityBackfill(
    widget.apiClient.reviewQualityBatch,
    () =>
        mounted &&
        _backendReady &&
        !_closeFlowBlocksBackendStartup &&
        !_previewLoading &&
        !_directorySwitching &&
        !_previewDetecting &&
        !_validationBusy &&
        !_jobs.any((job) => job.isWorkerActive) &&
        (_validationScreenKey.currentState?.acceptsMemoryUpdates != false),
  );
  late final _previewWork = PreviewWork(widget.apiClient)
    ..onMemory = _applyCameraMemory
    ..canPublish = (() =>
        mounted &&
        !_validationBusy &&
        !_directorySwitching &&
        (_selectedIndex != 2 ||
            _validationScreenKey.currentState?.acceptsMemoryUpdates != false))
    ..onFailure = () {
      if (mounted) _showSnackBar('部分机位的误检比对未完成，仍可正常校验。');
    };
  // A directory read can finish after a later annotation has already saved.
  // Track only edits made during each in-flight scan, never across scans.
  final _editsDuringScans = <Map<String, DetectionItem>>{};
  final _previewChangeVersions = PreviewChangeVersionTracker();
  final Map<String, Set<String>> _pendingPreviewChangesByRoot = {};
  bool _previewChangesDraining = false;
  Completer<void>? _previewChangesCompleter;
  int _previewChangesContextVersion = 0;
  final _scopedPreviewSnapshots = <String, List<DetectionItem>>{};
  int _previewContentVersion = 0;
  int _previewAuthorityVersion = 0;
  int _previewEditVersion = 0;
  int _startSettingsRevision = 0;
  int _backendStartupGeneration = 0;
  int _closeFlowId = 0;
  int _closeBehaviorRevision = 0;
  int _lastCloseActionRevision = 0;
  bool _loading = true;
  bool _backendStarting = false;
  bool _backendReady = false;
  bool _submitting = false;
  bool _creatingJob = false;
  bool _previewLoading = false;
  bool _previewReadFailed = false;
  bool _directorySwitching = false;
  List<DetectionItem>? _cachedPreviewScopeSource;
  bool _cachedPreviewScopeFlag = false;
  bool get _currentPreviewScopeHasCachedItems {
    final items = _directoryScope.items;
    if (!identical(_cachedPreviewScopeSource, items)) {
      _cachedPreviewScopeSource = items;
      _cachedPreviewScopeFlag = items.any((item) => item.isCachedPreview);
    }
    return _cachedPreviewScopeFlag;
  }

  List<DetectionItem>? _authoritativePreviewSource;
  List<DetectionItem> _authoritativePreviewItemsCache = const <DetectionItem>[];
  List<DetectionItem> get _authoritativePreviewItems {
    final items = _previewItems;
    if (!identical(_authoritativePreviewSource, items)) {
      _authoritativePreviewSource = items;
      final authoritative = [
        for (final item in items)
          if (!item.isCachedPreview) item,
      ];
      _authoritativePreviewItemsCache = authoritative.isEmpty
          ? const <DetectionItem>[]
          : List<DetectionItem>.unmodifiable(authoritative);
    }
    return _authoritativePreviewItemsCache;
  }

  Future<void>? _settingsWrite;
  bool get _settingsSaving => _settingsWrite != null;
  Future<void>? _startSettingsWrite;
  bool _validationBusy = false;
  int _validationBusyRequests = 0;
  final Map<String, int> _pendingStartJobBaselines = <String, int>{};
  final Set<String> _pendingStopJobIds = <String>{};
  bool _useFp16 = false;
  bool _previewShowDetections = true;
  bool _previewDetecting = false;
  bool _isMaximized = false;
  bool _closing = false;
  bool _showClosingOverlay = false;
  bool _closeSelectionSaving = false;
  bool _closeDontAskAgain = false;
  bool _checkingForAppUpdate = false;
  bool _startupUpdateCheckScheduled = false;
  bool _installingDownloadedAppUpdate = false;
  bool _softwareUpdateCardDismissed = false;
  CloseDialogPhase _closeDialogPhase = CloseDialogPhase.choosing;
  CloseAction _selectedCloseAction = CloseAction.exit;
  String _closeBehavior = closeBehaviorAsk;
  SoftwareUpdateProgress? _softwareUpdateProgress;
  _AvailableSoftwareUpdate? _availableSoftwareUpdate;
  DownloadedAppUpdate? _downloadedAppUpdate;
  Directory? _downloadedAppUpdateInstallDirectory;
  DateTime? _lastSoftwareUpdateProgressPaint;
  double _confidence = 0.25;
  double _iou = 0.45;
  final Map<String, double> _previewConfidenceSettings = <String, double>{
    previewAllSpeciesLabel: 0.25,
  };
  String _previewSpeciesFilter = previewAllSpeciesLabel;
  double get _previewConfidenceThreshold =>
      _previewConfidenceSettings[_previewSpeciesFilter] ??
      _previewConfidenceSettings[previewAllSpeciesLabel] ??
      0.25;
  String? _selectedModelPath;
  String? _selectedClassificationModelPath;
  Set<String> _dinoValidationPaths = <String>{};
  int _dinoValidationRequestedCount = 0;
  MaintenanceStatus? _startupMaintenanceStatus;
  String _backendOutputTail = '';
  String _videoMode = defaultVideoProcessingMode;
  int _imageSize = 1920;
  int _vidStride = defaultVideoSampleCount;
  int? _autoGroupInferredBurstSize;
  String? _previewLoadedPath;
  String? _previewLoadedScopePath;
  String? _watchedInputDirectory;
  int _selectedIndex = 0;
  int _selectedPreviewIndex = 0;
  String? _lastWindowsShellStatusSignature;
  bool _duplicateLaunchDialogVisible = false;
  PrivacyStatus? _privacyStatus;
  bool _privacyLoading = true;
  String? _privacyLoadError;

  void _setState(VoidCallback callback) => setState(callback);

  @override
  void initState() {
    super.initState();
    windowManager.addListener(this);
    unawaited(windowManager.setPreventClose(true));
    unawaited(_restoreStartupState());
    if (Platform.isWindows) {
      _windowsShellChannel.setMethodCallHandler(_handleWindowsShellCall);
    }

    _inputController.addListener(() {
      _schedulePreviewRefresh();
      unawaited(_updateInputDirectoryWatcher());
      unawaited(_updateWindowsShellStatus());
    });
    WidgetsBinding.instance.addPostFrameCallback((_) {
      unawaited(_updateWindowsShellStatus());
      unawaited(_startBackendAndInitialRefresh());
    });
  }

  @override
  void dispose() {
    windowManager.removeListener(this);
    _previewWork.dispose();
    _reviewQuality.cancel();
    _availableGroupTargets.dispose();
    if (Platform.isWindows) {
      _windowsShellChannel.setMethodCallHandler(null);
    }
    _stopPolling();
    _snackBarCloseTimer?.cancel();
    _previewRefreshTimer?.cancel();
    _inputDirectoryChangeTimer?.cancel();
    _startSettingsSaveTimer?.cancel();
    _quickMarkSaveTimer?.cancel();
    if (_pendingQuickMarkPatch != null) {
      unawaited(_flushQuickMarkSettingsSave());
    }
    _inputDirectoryWatcherGeneration++;
    final inputDirectoryWatcher = _inputDirectoryWatcher;
    if (inputDirectoryWatcher != null) {
      unawaited(inputDirectoryWatcher.cancel());
    }
    _appUpdater.close();
    if (_closing) {
      widget.apiClient.close();
    } else {
      unawaited(
        _shutdownBackend()
            .catchError((_) {})
            .whenComplete(widget.apiClient.close),
      );
    }
    _inputController.dispose();
    super.dispose();
  }

  ProcessingJob? get _windowsShellJob {
    for (final job in _jobs) {
      if (job.isWorkerActive) return job;
    }
    for (final job in _jobs) {
      if (job.canResume) return job;
    }
    return null;
  }

  Future<dynamic> _handleWindowsShellCall(MethodCall call) async {
    if (call.method == 'duplicateLaunch') {
      await _showAndFocusWindow();
      await _showDuplicateLaunchDialog();
      return null;
    }
    if (call.method != 'trayAction') return null;
    switch (call.arguments) {
      case 'toggleProcessing':
        if (_privacyStatus?.isConsentComplete != true) {
          await _showAndFocusWindow();
          return null;
        }
        final job = _windowsShellJob;
        if (job == null) {
          if (_canCreateJobFromTray) await _createJob();
        } else if (job.isWorkerActive) {
          if (!_pendingStopJobIds.contains(job.id)) {
            await _cancelJob(job);
          }
        } else if (job.canResume &&
            !_pendingStartJobBaselines.containsKey(job.id)) {
          await _resumeJob(job);
        }
      case 'openSettings':
        _selectTab(3);
        await _showAndFocusWindow();
      case 'exit':
        await _showAndFocusWindow();
        if (mounted) _requestCloseWindow(forceExit: true);
    }
    return null;
  }

  Future<void> _showDuplicateLaunchDialog() async {
    if (!mounted || _duplicateLaunchDialogVisible) return;
    _duplicateLaunchDialogVisible = true;
    try {
      await showDialog<void>(
        context: context,
        builder: (context) => AlertDialog(
          title: const NeriDialogTitle(
            icon: Icons.desktop_windows_rounded,
            title: 'Neri 已经打开',
          ),
          content: const Text('已切换到正在运行的 Neri 窗口，无需重复启动。'),
          actions: [
            FilledButton(
              onPressed: () => Navigator.of(context).pop(),
              child: const Text('知道了'),
            ),
          ],
        ),
      );
    } finally {
      _duplicateLaunchDialogVisible = false;
    }
  }

  Future<void> _showAndFocusWindow() async {
    try {
      await windowManager.show();
      if (await windowManager.isMinimized()) {
        await windowManager.restore();
      }
      await windowManager.focus();
      final wasInBackground = _windowInBackground;
      _windowHiddenToTray = false;
      _windowMinimized = false;
      if (wasInBackground) _refreshAfterWindowRestore();
    } catch (_) {}
  }

  Future<void> _updateWindowsShellStatus() async {
    if (!Platform.isWindows || !mounted) return;
    final job = _windowsShellJob;
    final isRunning = job?.isWorkerActive ?? false;
    final isFailed = job?.state == 'failed';
    final hasProgress =
        job != null &&
        (job.isSummarizing ? job.sequenceProgress != null : job.total > 0);
    final progress = hasProgress
        ? (job.isSummarizing ? job.sequenceProgress! : job.progress)
              .clamp(0.0, 1.0)
              .toDouble()
        : 0.0;
    final percent = (progress * 100).round();

    String tooltip = 'Neri';
    if (job != null) {
      final counts = hasProgress
          ? job.isSummarizing
                ? ' ($percent% · ${job.sequenceProcessed}/${job.sequenceTotal})'
                : ' ($percent% · ${job.processed}/${job.total})'
          : '';
      if (isRunning) {
        tooltip = job.isSummarizing
            ? 'Neri - 序列汇总：${job.sequenceStage}$counts'
            : hasProgress
            ? 'Neri - 任务进度$counts'
            : 'Neri - 任务准备中';
      } else if (isFailed) {
        tooltip = 'Neri - 任务失败$counts';
      } else {
        tooltip = 'Neri - 任务已暂停$counts';
      }
    }

    final privacyReady = _privacyStatus?.isConsentComplete == true;
    final taskActionEnabled =
        privacyReady &&
        (job == null
            ? _canCreateJobFromTray
            : isRunning
            ? !_pendingStopJobIds.contains(job.id)
            : job.canResume && !_pendingStartJobBaselines.containsKey(job.id));
    final progressState = job == null
        ? 'none'
        : isRunning
        ? (hasProgress ? 'normal' : 'indeterminate')
        : isFailed
        ? 'error'
        : 'paused';
    final status = <String, Object>{
      'tooltip': tooltip,
      'taskActionEnabled': taskActionEnabled,
      'taskIsRunning': isRunning,
      'progressState': progressState,
      'progress': progress,
    };
    final signature = jsonEncode(status);
    if (_lastWindowsShellStatusSignature == signature) return;
    try {
      await _windowsShellChannel.invokeMethod<void>('updateStatus', status);
      _lastWindowsShellStatusSignature = signature;
    } on MissingPluginException {
      // Non-Windows test runners do not register the native shell channel.
    } on PlatformException {
      // A transient native-shell failure should not interrupt processing.
    }
  }

  bool get _canCreateJobFromTray =>
      _privacyStatus?.isConsentComplete == true &&
      _backendReady &&
      _settings != null &&
      !_creatingJob &&
      !_submitting &&
      _inputController.text.trim().isNotEmpty;

  @override
  void onWindowClose() {
    _requestCloseWindow();
  }

  bool get _closeFlowBlocksBackendStartup =>
      _closing && _closeDialogPhase != CloseDialogPhase.restoring;

  String get _configuredCloseBehavior => normalizeCloseBehavior(_closeBehavior);

  void _requestCloseWindow({bool forceExit = false}) {
    if (_closing || _showClosingOverlay) return;
    final behavior = forceExit ? closeBehaviorExit : _configuredCloseBehavior;
    if (behavior == closeBehaviorHideToTray) {
      unawaited(_hideWindowToTray());
      return;
    }
    if (behavior == closeBehaviorExit) {
      _beginBackendShutdown();
      return;
    }

    ++_closeFlowId;
    if (!mounted) return;
    setState(() {
      _closeDialogPhase = CloseDialogPhase.choosing;
      _closeDontAskAgain = false;
      _closeSelectionSaving = false;
      _showClosingOverlay = true;
    });
  }

  void _dismissCloseWindowPrompt() {
    if (_closeDialogPhase != CloseDialogPhase.choosing ||
        _closeSelectionSaving) {
      return;
    }
    ++_closeFlowId;
    setState(() {
      _showClosingOverlay = false;
      _closeDontAskAgain = false;
      _closeSelectionSaving = false;
    });
  }

  Future<void> _hideWindowToTray() async {
    try {
      await windowManager.hide();
      _windowHiddenToTray = true;
      _schedulePoll();
    } catch (error) {
      if (mounted) _showSnackBar('隐藏到任务托盘失败：$error');
    }
  }

  Future<void> _confirmCloseWindow() async {
    if (_closeDialogPhase != CloseDialogPhase.choosing ||
        _closeSelectionSaving) {
      return;
    }
    final flowId = _closeFlowId;
    final selectedAction = _selectedCloseAction;
    final dontAskAgain = _closeDontAskAgain;
    setState(() => _closeSelectionSaving = true);
    try {
      await _saveLastCloseAction(selectedAction);
    } catch (_) {
      // A preference persistence failure must not block the selected action.
    }
    if (!mounted ||
        flowId != _closeFlowId ||
        _closeDialogPhase != CloseDialogPhase.choosing) {
      return;
    }
    if (dontAskAgain) {
      final behavior = selectedAction == CloseAction.hideToTray
          ? closeBehaviorHideToTray
          : closeBehaviorExit;
      try {
        await _updateCloseBehavior(behavior);
      } catch (_) {
        // A preference persistence failure must not block the selected action.
      }
      if (!mounted ||
          flowId != _closeFlowId ||
          _closeDialogPhase != CloseDialogPhase.choosing) {
        return;
      }
    }

    if (selectedAction == CloseAction.hideToTray) {
      setState(() {
        _showClosingOverlay = false;
        _closeSelectionSaving = false;
        _closeDontAskAgain = false;
      });
      await _hideWindowToTray();
      return;
    }
    _beginBackendShutdown();
  }

  void _beginBackendShutdown() {
    if (_closing) return;
    final flowId = ++_closeFlowId;
    _closing = true;
    _stopPolling();
    _previewRefreshTimer?.cancel();
    _previewRefreshTimer = null;
    _previewRefreshRequestId++;
    _previewWork.changeScope(cancelRoot: true);
    _reviewQuality.cancel();
    if (mounted) {
      setState(() {
        _closeDialogPhase = CloseDialogPhase.shuttingDown;
        _closeSelectionSaving = false;
        _showClosingOverlay = true;
      });
    }
    final shutdownTask = _shutdownBackend();
    _closeBackendShutdownTask = shutdownTask;
    unawaited(
      shutdownTask
          .catchError((_) {})
          .whenComplete(() => _finishCloseWindow(flowId)),
    );
  }

  void _cancelCloseWindow() {
    if (!_closing || _closeDialogPhase != CloseDialogPhase.shuttingDown) {
      return;
    }
    final shutdownTask = _closeBackendShutdownTask;
    final flowId = ++_closeFlowId;
    if (mounted) {
      setState(() => _closeDialogPhase = CloseDialogPhase.restoring);
    }
    unawaited(_restartBackendAfterCloseCancelled(shutdownTask, flowId));
  }

  Future<void> _finishCloseWindow(int flowId) async {
    if (!mounted || flowId != _closeFlowId) return;
    await _flushPreviewCacheBeforeExit();
    if (!mounted || flowId != _closeFlowId) return;
    try {
      await windowManager
          .setPreventClose(false)
          .timeout(const Duration(milliseconds: 200));
    } catch (_) {}
    if (!mounted || flowId != _closeFlowId) return;

    await CrashWatchdog.markNormalExit();
    try {
      await windowManager.destroy().timeout(const Duration(milliseconds: 300));
    } catch (_) {}
    if (_closing && flowId == _closeFlowId) {
      exit(0);
    }
  }

  Future<void> _flushPreviewCacheBeforeExit() async {
    try {
      await _previewCache.flush().timeout(const Duration(seconds: 3));
    } catch (_) {
      // Disposable cache writes must not prevent exiting the application.
    }
  }

  Future<void> _restartBackendAfterCloseCancelled(
    Future<void>? shutdownTask,
    int flowId,
  ) async {
    try {
      if (shutdownTask != null) {
        await shutdownTask.catchError((_) {});
      }
      while (_backendStarting) {
        await Future<void>.delayed(const Duration(milliseconds: 100));
      }
      if (!mounted || flowId != _closeFlowId) return;
      await _startBackendAndInitialRefresh();
    } catch (error) {
      if (mounted && flowId == _closeFlowId) {
        _showSnackBar('重启 Python 后端失败：$error');
      }
    } finally {
      if (mounted && flowId == _closeFlowId) {
        setState(() {
          _closing = false;
          _showClosingOverlay = false;
          _closeSelectionSaving = false;
          _closeDontAskAgain = false;
          _closeBackendShutdownTask = null;
          _closeDialogPhase = CloseDialogPhase.choosing;
        });
      }
    }
  }

  @override
  void onWindowMaximize() {
    if (mounted) setState(() => _isMaximized = true);
    _restoreMinimizedWindow();
  }

  @override
  void onWindowUnmaximize() {
    if (mounted) setState(() => _isMaximized = false);
  }

  @override
  void onWindowMinimize() {
    _windowMinimized = true;
    _schedulePoll();
  }

  @override
  void onWindowRestore() => _restoreMinimizedWindow();

  void _restoreMinimizedWindow() {
    if (!_windowMinimized) return;
    _windowMinimized = false;
    if (!_windowHiddenToTray) _refreshAfterWindowRestore();
  }

  Future<void> _restoreStartupState() async {
    final closeRevision = _closeBehaviorRevision;
    final actionRevision = _lastCloseActionRevision;
    bool? isMaximized;
    try {
      isMaximized = await windowManager.isMaximized();
    } catch (_) {}
    SharedPreferences? preferences;
    try {
      preferences = await _preferences.instance;
    } catch (_) {
      // Keep the defaults if local preferences cannot be loaded.
    }
    if (!mounted) return;

    final lastPath = preferences?.getString(_lastInputPathKey);
    final restorePath =
        lastPath != null &&
        lastPath.isNotEmpty &&
        _inputController.text.isEmpty;
    final savedDirectory = restorePath
        ? preferences?.getString(_lastBrowseDirectoryKey)
        : null;
    if (savedDirectory != null) {
      try {
        final saved = jsonDecode(savedDirectory);
        if (saved is Map &&
            saved['root'] == lastPath &&
            saved['path'] is String &&
            (saved['path'] as String).isNotEmpty) {
          _pendingBrowseDirectoryRoot = lastPath;
          _pendingBrowseDirectory = saved['path'] as String;
        }
      } on FormatException {
        // Ignore an invalid saved selection and keep browsing all directories.
      }
    }
    final closeBehavior = normalizeCloseBehavior(
      preferences?.getString(closeBehaviorSettingKey),
    );
    final lastCloseAction = normalizeLastCloseAction(
      preferences?.getString(lastCloseActionSettingKey),
    );
    final maximizedChanged = isMaximized != null && _isMaximized != isMaximized;
    if (preferences == null && !maximizedChanged) return;
    setState(() {
      if (isMaximized != null) _isMaximized = isMaximized;
      if (preferences != null) {
        if (closeRevision == _closeBehaviorRevision) {
          _closeBehavior = closeBehavior;
        }
        if (actionRevision == _lastCloseActionRevision) {
          _selectedCloseAction = lastCloseAction == closeBehaviorExit
              ? CloseAction.exit
              : CloseAction.hideToTray;
        }
        if (restorePath) _inputController.text = lastPath;
      }
    });
  }

  Future<void> _updateLastCloseAction(CloseAction action) async {
    if (_selectedCloseAction == action) return;
    final previous = _selectedCloseAction;
    final revision = ++_lastCloseActionRevision;
    if (mounted) setState(() => _selectedCloseAction = action);
    try {
      await _saveLastCloseAction(action);
      if (mounted && revision != _lastCloseActionRevision) {
        await _saveLastCloseAction(_selectedCloseAction);
      }
    } catch (error) {
      if (mounted && revision == _lastCloseActionRevision) {
        setState(() => _selectedCloseAction = previous);
        _showSnackBar('保存上次关闭选择失败：$error');
      }
    }
  }

  Future<void> _saveLastCloseAction(CloseAction action) async {
    final preferences = await _preferences.instance;
    await preferences.setString(
      lastCloseActionSettingKey,
      action == CloseAction.exit ? closeBehaviorExit : closeBehaviorHideToTray,
    );
  }

  Future<void> _updateCloseBehavior(String behavior) async {
    final normalized = normalizeCloseBehavior(behavior);
    final previous = _closeBehavior;
    final revision = ++_closeBehaviorRevision;
    if (mounted && _closeBehavior != normalized) {
      setState(() => _closeBehavior = normalized);
    }
    try {
      final preferences = await _preferences.instance;
      await preferences.setString(closeBehaviorSettingKey, normalized);
    } catch (_) {
      if (mounted && revision == _closeBehaviorRevision) {
        setState(() => _closeBehavior = previous);
      }
      rethrow;
    }
  }

  Future<void> _updateCloseBehaviorFromSettings(String behavior) async {
    try {
      await _updateCloseBehavior(behavior);
    } catch (error) {
      if (mounted) _showSnackBar('保存关闭方式失败：$error');
    }
  }

  Future<void> _startBackendAndInitialRefresh() async {
    if (_closeFlowBlocksBackendStartup) return;
    if (_backendStarting) return;
    _backendStarting = true;
    final timing = StartupTiming();
    final needsPrivacyReset =
        _privacyStatus?.isConsentComplete != true &&
        (!_privacyLoading || _privacyLoadError != null);
    if (mounted && (!_loading || needsPrivacyReset)) {
      setState(() {
        _loading = true;
        if (needsPrivacyReset) {
          _privacyLoading = true;
          _privacyLoadError = null;
        }
      });
    }
    try {
      await _waitForActiveEnvironmentMaintenance();
      timing.mark('maintenance_wait');
      if (!mounted || _closeFlowBlocksBackendStartup) return;
      await _ensureBackendStarted();
      timing.mark('backend_launch');
      if (_closeFlowBlocksBackendStartup) {
        if (mounted) setState(() => _loading = false);
        return;
      }
      final ready = await _waitForBackendReady();
      timing.mark('backend_ready');
      if (!mounted) return;
      if (_closeFlowBlocksBackendStartup) {
        setState(() => _loading = false);
        return;
      }
      if (!ready) {
        setState(() {
          _loading = false;
          _privacyLoading = false;
          _privacyLoadError = 'Python 后端启动超时，请检查 toolkit\\python.exe 和端口 721。';
        });
        return;
      }
      _backendReady = true;
      _backendStartupGeneration += 1;
      final privacyReady = await _loadPrivacyStatus();
      timing.mark('privacy_status');
      if (!mounted || _closeFlowBlocksBackendStartup) return;
      if (!privacyReady) {
        setState(() => _loading = false);
        return;
      }
      await _refreshInitialPageData(timing: timing);
      if (!mounted || _closeFlowBlocksBackendStartup) return;
      _startPolling();
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _loading = false;
        _privacyLoading = false;
        if (_privacyStatus?.isConsentComplete != true) {
          _privacyStatus = null;
          _privacyLoadError = '启动或连接本地服务失败：$error';
        }
      });
      if (_privacyStatus?.isConsentComplete == true) {
        _showSnackBar('启动 Python 后端失败：$error');
      }
    } finally {
      timing.mark('startup_finished');
      _backendStarting = false;
    }
  }

  Future<bool> _loadPrivacyStatus() async {
    if (mounted && (!_privacyLoading || _privacyLoadError != null)) {
      setState(() {
        _privacyLoading = true;
        _privacyLoadError = null;
      });
    }
    try {
      final status = await widget.apiClient.fetchPrivacyStatus();
      if (!mounted) return false;
      setState(() {
        _privacyStatus = status;
        _privacyLoading = false;
      });
      return status.isConsentComplete;
    } catch (error) {
      if (!mounted) return false;
      setState(() {
        _privacyStatus = null;
        _privacyLoading = false;
        _privacyLoadError = error.toString();
      });
      return false;
    }
  }

  Future<void> _completePrivacyConsent(PrivacyStatus status) async {
    if (!status.isConsentComplete || !mounted) return;
    setState(() {
      _privacyStatus = status;
      _privacyLoading = false;
      _privacyLoadError = null;
      _loading = true;
    });
    await _refreshInitialPageData();
    if (!mounted || _closeFlowBlocksBackendStartup) return;
    _startPolling();
  }

  bool get _windowInBackground => _windowHiddenToTray || _windowMinimized;

  void _startPolling() {
    _pollingEnabled = true;
    _schedulePoll();
  }

  void _stopPolling() {
    _pollingEnabled = false;
    _pollTimer?.cancel();
    _pollTimer = null;
  }

  void _schedulePoll() {
    _pollTimer?.cancel();
    _pollTimer = null;
    if (!mounted || !_pollingEnabled || _closeFlowBlocksBackendStartup) return;
    final hasActiveJobs = _jobs.any((job) => job.isWorkerActive);
    if (_windowInBackground && !hasActiveJobs) return;
    // Keep detecting changes made outside this window while it is idle.
    final interval = hasActiveJobs || !_backendReady
        ? _activePollInterval
        : _idlePollInterval;
    _pollTimer = Timer(interval, () {
      _pollTimer = null;
      unawaited(_refresh(silent: true, coalesce: true));
    });
  }

  void _refreshAfterWindowRestore() {
    if (!mounted || !_pollingEnabled || _closeFlowBlocksBackendStartup) return;
    _pollTimer?.cancel();
    _pollTimer = null;
    unawaited(_refresh(silent: true));
  }

  Future<void> _waitForActiveEnvironmentMaintenance() async {
    var status = await _maintenanceStatusStore.tryRead();
    if (status == null || !_maintenanceStatusStore.isActive(status)) return;

    while (mounted && !_closeFlowBlocksBackendStartup) {
      if (!_maintenanceStatusStore.isActive(status!)) break;
      setState(() => _startupMaintenanceStatus = status);

      status = await _maintenanceStatusStore.checkWorker(status);
      if (!_maintenanceStatusStore.isActive(status)) break;

      await Future<void>.delayed(const Duration(seconds: 1));
      status =
          await _maintenanceStatusStore.tryRead(path: status.statusPath) ??
          status;
    }

    if (mounted) setState(() => _startupMaintenanceStatus = null);
  }

  Future<void> _refreshInitialPageData({StartupTiming? timing}) async {
    timing ??= StartupTiming();
    await _refresh(includeJobResults: false, probeGpu: false);
    timing.mark('initial_settings_and_job_summaries');
    if (!mounted || _closeFlowBlocksBackendStartup || !_backendReady) return;
    timing.mark('shell_ready');
    unawaited(_loadStartupGpuStatus());
    unawaited(
      _dinoStartupCheck.run(
        generation: _backendStartupGeneration,
        apiClient: widget.apiClient,
        onMessage: _showSnackBar,
        selectedModelPath: _selectedClassificationModelPath ?? '',
      ),
    );
    _scheduleStartupUpdateCheck();
    if (_inputController.text.trim().isEmpty) {
      _stopGlobalLoading();
      return;
    }
    _previewRefreshTimer?.cancel();
    _previewRefreshTimer = null;
    // Directory scans have their own progress state and must not block the shell.
    unawaited(
      _refreshPreviewItems(
        force: true,
      ).whenComplete(() => timing!.mark('initial_preview')),
    );
  }

  Future<void> _offerGuide() async {
    if (_guideChecked ||
        _settings == null ||
        _privacyStatus?.isConsentComplete != true) {
      return;
    }
    _guideChecked = true;
    final prefs = await _preferences.instance;
    if (!mounted ||
        _closeFlowBlocksBackendStartup ||
        prefs.getBool(_guideSeenKey) == true) {
      return;
    }
    _openGuide();
  }

  void _openGuide() {
    if (_guideOpen || _privacyStatus?.isConsentComplete != true) return;
    FocusManager.instance.primaryFocus?.unfocus();
    setState(() {
      _selectedIndex = 0;
      _guideOpen = true;
    });
  }

  void _showGuidePage(OnboardingPage page) {
    // Reuse the current workspace while stepping through the guide. Forcing a
    // fresh scan on every back/next click can interrupt a large directory load.
    final index = switch (page) {
      OnboardingPage.start => 0,
      OnboardingPage.preview => 1,
      OnboardingPage.validation => 2,
    };
    if (_selectedIndex != index) setState(() => _selectedIndex = index);
  }

  Future<void> _dismissGuide() async {
    setState(() => _guideOpen = false);
    final prefs = await _preferences.instance;
    await prefs.setBool(_guideSeenKey, true);
  }

  Future<GuideInstallResult> _installGuideModel(String runtime) async {
    const unavailable = (accepted: false, message: '本地服务还未就绪，请稍后重试。');
    if (!mounted || !_guideOpen || !_backendReady || _settingsSaving) {
      return unavailable;
    }
    if (_submitting || _jobs.any((job) => job.isWorkerActive)) {
      return (accepted: false, message: '正在处理任务，请等任务结束后再安装。');
    }
    if (_settingsKey.currentState == null) {
      setState(() => _settingsRequested = true);
      await WidgetsBinding.instance.endOfFrame;
      if (!mounted || !_guideOpen || !_backendReady || _settingsSaving) {
        return unavailable;
      }
    }
    final settings = _settingsKey.currentState;
    if (settings == null) return unavailable;
    return settings.installFromGuide(runtime);
  }

  Future<void> _loadStartupGpuStatus() async {
    final generation = _backendStartupGeneration;
    try {
      final probed = await widget.apiClient.fetchSettings().timeout(
        const Duration(seconds: 15),
      );
      if (!mounted ||
          _closeFlowBlocksBackendStartup ||
          !_backendReady ||
          generation != _backendStartupGeneration ||
          _settings == null) {
        return;
      }
      setState(() {
        final current = _settings!;
        final next = current.copyWith(
          gpuProbeFresh: probed.gpuProbeFresh,
          gpuAvailable: probed.gpuAvailable,
          nvidiaGpuAvailable: probed.nvidiaGpuAvailable,
          tensorrtAvailable: probed.tensorrtAvailable,
          tensorrtEncoderAvailable: probed.tensorrtEncoderAvailable,
          tensorrtModelPath: probed.tensorrtModelPath,
          availableClassificationModels: probed.availableClassificationModels,
        );
        final selectedModelPath = preferredDetectionModelPath(
          settings: next,
          currentPath: _selectedModelPath,
          requestedMode: modelAccelerationModeFromSettings(next),
        );
        _selectedModelPath = selectedModelPath;
        _settings = _withDetectionModelSelection(next, selectedModelPath);
        _videoMode = _effectiveVideoMode();
      });
    } catch (_) {
      // Opening settings or starting inference can retry runtime detection.
    }
  }

  Future<void> _saveLastInputPath(String path) async {
    final preferences = await _preferences.instance;
    if (preferences.getString(_lastInputPathKey) == path) return;
    await preferences.setString(_lastInputPathKey, path);
  }

  Future<void> _saveBrowseDirectory(String root, String? path) async {
    final preferences = await _preferences.instance;
    await preferences.setString(
      _lastBrowseDirectoryKey,
      jsonEncode({'root': root, 'path': path}),
    );
  }

  Future<void> _saveThemeSettings(ThemeSettings settings) async {
    final preferences = await _preferences.instance;
    await persistThemeSettings(preferences, settings);
  }

  void _updateTheme(ThemeSettings updated) {
    widget.themeNotifier.value = updated;
    unawaited(_saveThemeSettings(updated));
  }

  void _setValidationBusy(bool value) {
    if (!mounted) return;
    final nextCount = value
        ? _validationBusyRequests + 1
        : (_validationBusyRequests - 1).clamp(0, 1 << 20).toInt();
    final nextBusy = nextCount > 0;
    if (_validationBusyRequests == nextCount && _validationBusy == nextBusy) {
      return;
    }
    setState(() {
      _validationBusyRequests = nextCount;
      _validationBusy = nextBusy;
    });
  }

  Future<T> _runValidationBusy<T>(Future<T> Function() action) async {
    _setValidationBusy(true);
    try {
      return await action();
    } finally {
      _setValidationBusy(false);
    }
  }

  void _syncJobTransitionState(List<ProcessingJob> jobs) {
    if (_pendingStartJobBaselines.isEmpty && _pendingStopJobIds.isEmpty) {
      return;
    }
    final jobsById = {for (final job in jobs) job.id: job};
    var changed = false;

    final beforeStartCount = _pendingStartJobBaselines.length;
    _pendingStartJobBaselines.removeWhere((id, baselineProcessed) {
      final job = jobsById[id];
      return job == null ||
          !job.isWorkerActive ||
          job.state == 'running' ||
          job.processed > baselineProcessed;
    });
    changed = changed || _pendingStartJobBaselines.length != beforeStartCount;

    final beforeStopCount = _pendingStopJobIds.length;
    _pendingStopJobIds.removeWhere((id) {
      final job = jobsById[id];
      return job == null || !job.isWorkerActive;
    });
    changed = changed || _pendingStopJobIds.length != beforeStopCount;

    if (changed && mounted) setState(() {});
  }

  void _showSnackBar(String message) {
    if (!mounted || message.isEmpty) return;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      final messenger = ScaffoldMessenger.maybeOf(context);
      if (messenger == null) return;
      _snackBarCloseTimer?.cancel();
      messenger.clearSnackBars();

      final controller = messenger.showSnackBar(
        SnackBar(
          content: Text(message),
          duration: const Duration(seconds: 4),
          action: SnackBarAction(
            label: '关闭',
            onPressed: messenger.hideCurrentSnackBar,
          ),
        ),
      );
      // 强制绕过无障碍模式驻留时间限制
      final closeTimer = Timer(const Duration(seconds: 4), controller.close);
      _snackBarCloseTimer = closeTimer;
      unawaited(
        controller.closed.then((_) {
          closeTimer.cancel();
          if (identical(_snackBarCloseTimer, closeTimer)) {
            _snackBarCloseTimer = null;
          }
        }),
      );
    });
  }

  void _schedulePreviewRefresh() {
    _previewRefreshTimer?.cancel();
    if (_closeFlowBlocksBackendStartup) return;
    final inputPath = _inputController.text.trim();
    if (_previewLoadedPath != inputPath) {
      _previewWork.changeScope(cancelRoot: true);
      _reviewQuality.cancel();
      _deferredMemory = false;
    }
    if (inputPath.isEmpty) {
      _previewRefreshRequestId++;
      _rootPreviewRequestId++;
      _scopedPreviewSnapshots.clear();
      _previewChangeVersions.reset();
      _previewChangesContextVersion++;
      _pendingPreviewChangesByRoot.clear();
      if (!mounted) return;
      setState(() {
        _previewItems = const <DetectionItem>[];
        _readOnlyPreviewDetail = null;
        _previewMetadataCache.clear();
        _previewMetadataLoading.clear();
        _previewLoadedPath = null;
        _previewLoadedScopePath = null;
        _previewLoading = false;
      });
      return;
    }

    unawaited(_saveLastInputPath(inputPath));
    _previewRefreshTimer = Timer(
      const Duration(milliseconds: 450),
      () => _refreshPreviewItems(),
    );
  }

  void _putPreviewMetadataCache(String path, DetectionItem item) {
    if (path.isEmpty) return;
    _previewMetadataCache.remove(path);
    _previewMetadataCache[path] = item;
    while (_previewMetadataCache.length > _maxPreviewMetadataCacheEntries) {
      _previewMetadataCache.remove(_previewMetadataCache.keys.first);
    }
  }

  ProcessingJob _withoutJobResults(ProcessingJob job) => ProcessingJob(
    id: job.id,
    state: job.state,
    inputDir: job.inputDir,
    createdAt: job.createdAt,
    updatedAt: job.updatedAt,
    outputDir: job.outputDir,
    total: job.total,
    processed: job.processed,
    failedCount: job.failedCount,
    elapsedSeconds: job.elapsedSeconds,
    speed: job.speed,
    remainingSeconds: job.remainingSeconds,
    sequenceStage: job.sequenceStage,
    sequenceProcessed: job.sequenceProcessed,
    sequenceTotal: job.sequenceTotal,
    message: job.message,
    results: const <DetectionItem>[],
    error: job.error,
    active: job.active,
  );

  void _onJobExpansionChanged(ProcessingJob job, bool expanded) {
    if (expanded) {
      _expandedJobIds.add(job.id);
      unawaited(_loadJobDetails(job));
    } else {
      _expandedJobIds.remove(job.id);
      if (_inputController.text.trim().isNotEmpty && !job.isWorkerActive) {
        final hadComplete = _completeJobsById.remove(job.id) != null;
        final index = _jobs.indexWhere((current) => current.id == job.id);
        if (hadComplete || (index >= 0 && _jobs[index].results.isNotEmpty)) {
          setState(() {
            if (index >= 0 && _jobs[index].results.isNotEmpty) {
              _jobs = [
                for (var i = 0; i < _jobs.length; i++)
                  i == index ? _withoutJobResults(_jobs[i]) : _jobs[i],
              ];
            }
          });
        }
      }
    }
  }

  Future<void> _loadJobDetails(ProcessingJob job) async {
    if (_loadingJobDetailIds.contains(job.id) ||
        _closeFlowBlocksBackendStartup) {
      return;
    }
    setState(() {
      _loadingJobDetailIds.add(job.id);
      _failedJobDetailIds.remove(job.id);
    });
    try {
      await _refresh(silent: true);
      if (!mounted || _closeFlowBlocksBackendStartup) return;
      final latest = _jobs.where((current) => current.id == job.id).firstOrNull;
      final complete = latest == null ? null : _completeJobsById[job.id];
      setState(() {
        if (latest != null &&
            (jobResultsNeedRefresh(latest, complete) ||
                latest.state == 'completed' &&
                    latest.hasFailedItems &&
                    _failedResultCount(complete) < latest.failedCount)) {
          _failedJobDetailIds.add(job.id);
        }
      });
    } finally {
      if (mounted) {
        setState(() => _loadingJobDetailIds.remove(job.id));
      } else {
        _loadingJobDetailIds.remove(job.id);
      }
    }
  }

  Future<void> _refreshVisibleResultsPage({
    bool cameFromResultsPage = false,
  }) async {
    await _refresh(silent: true);
    if (!mounted || (_selectedIndex != 1 && _selectedIndex != 2)) {
      return;
    }
    if (_directorySwitching) return;
    final inputPath = _inputController.text.trim();
    final watchesSubdirectories =
        (Platform.isWindows || Platform.isMacOS) &&
        _watchedInputDirectory == inputPath;
    // Reuse the directory snapshot between result pages only while a recursive
    // watcher is healthy. Otherwise reconcile external changes on every switch.
    if (cameFromResultsPage && watchesSubdirectories && !_previewReadFailed) {
      return;
    }
    // A directory rescan supersedes an in-memory comparison from the previous
    // snapshot so switching during comparison still reconciles unobserved files.
    await _refreshPreviewItems(
      force: !watchesSubdirectories || _previewReadFailed,
    );
  }

  Future<void> _updateInputDirectoryWatcher() async {
    final generation = ++_inputDirectoryWatcherGeneration;
    final inputPath = _inputController.text.trim();
    if (_watchedInputDirectory == inputPath && _inputDirectoryWatcher != null) {
      return;
    }

    _inputDirectoryChangeTimer?.cancel();
    _inputDirectoryChangeTimer = null;
    final previousWatcher = _inputDirectoryWatcher;
    _inputDirectoryWatcher = null;
    _watchedInputDirectory = null;
    if (previousWatcher != null) {
      try {
        await previousWatcher.cancel();
      } on FileSystemException {
        // A stale watcher may already have been closed by the operating system.
      }
    }

    if (!mounted ||
        generation != _inputDirectoryWatcherGeneration ||
        _inputController.text.trim() != inputPath ||
        inputPath.isEmpty) {
      return;
    }
    final directory = Directory(inputPath);
    if (!await directory.exists()) return;
    if (!mounted ||
        generation != _inputDirectoryWatcherGeneration ||
        _inputController.text.trim() != inputPath) {
      return;
    }

    try {
      late final StreamSubscription<FileSystemEvent> watcher;
      void watcherStopped() {
        if (!identical(_inputDirectoryWatcher, watcher)) return;
        _inputDirectoryWatcher = null;
        _watchedInputDirectory = null;
        unawaited(watcher.cancel());
      }

      watcher = directory
          .watch(
            events:
                FileSystemEvent.create |
                FileSystemEvent.delete |
                FileSystemEvent.move,
            recursive: true,
          )
          .listen(
            _handleInputDirectoryEvent,
            onError: (Object _) => watcherStopped(),
            onDone: watcherStopped,
          );
      _inputDirectoryWatcher = watcher;
      _watchedInputDirectory = inputPath;
    } on FileSystemException {
      // Re-scanning when a results page is opened remains the fallback for
      // file systems that do not support recursive directory watching.
    }
  }

  void _handleInputDirectoryEvent(FileSystemEvent event) {
    final destination = event is FileSystemMoveEvent ? event.destination : null;
    final affectsMedia =
        event.isDirectory ||
        _isSupportedMediaPath(event.path) ||
        (destination != null && _isSupportedMediaPath(destination));
    if (!affectsMedia) return;

    _inputDirectoryChangeTimer?.cancel();
    _inputDirectoryChangeTimer = Timer(const Duration(milliseconds: 350), () {
      if (!mounted || _inputController.text.trim() != _watchedInputDirectory) {
        return;
      }
      unawaited(_refreshPreviewItems(force: true));
    });
  }

  bool _isSupportedMediaPath(String path) {
    return isSupportedMediaPath(path);
  }

  Future<void> _refreshDirectoryChoices(String inputPath) async {
    if (!_directoryRequests.add(inputPath)) return;
    final generation = _backendStartupGeneration;
    try {
      final paths = await widget.apiClient.fetchPreviewDirectories(inputPath);
      if (!mounted ||
          generation != _backendStartupGeneration ||
          _closeFlowBlocksBackendStartup) {
        return;
      }
      var selectionRemoved = false;
      setState(() {
        if (_inputController.text.trim() == inputPath) {
          _directoryChoicesLoadedRoot = inputPath;
          _directoryScope.update(_previewItems, inputPath);
          final selected = _directoryScope.selected;
          _directoryScope.cacheDirectories(paths, inputPath);
          selectionRemoved =
              selected != null && _directoryScope.selected == null;
        } else {
          _directoryScope.cacheDirectories(paths, inputPath);
        }
      });
      if (selectionRemoved) {
        _previewWork.changeScope();
        _applyDirectorySelection(null);
        // A cached directory may have been deleted since the previous session.
        unawaited(_refreshPreviewItems(force: true));
      }
      _restoreBrowseDirectory(inputPath);
    } catch (_) {
      // Older backends or unavailable disks still fall back to media snapshots.
    } finally {
      _directoryRequests.remove(inputPath);
    }
  }

  Future<void> _refreshPreviewItems({
    bool force = false,
    bool finishGlobalLoading = false,
  }) async {
    if (_closeFlowBlocksBackendStartup) {
      if (finishGlobalLoading) _stopGlobalLoading();
      return;
    }
    if (!_backendReady) {
      if (finishGlobalLoading) _stopGlobalLoading();
      return;
    }
    final inputPath = _inputController.text.trim();
    if (inputPath.isEmpty) {
      if (finishGlobalLoading) _stopGlobalLoading();
      return;
    }
    final scanPath = _previewLoadedPath == inputPath
        ? _directoryScope.selected ?? inputPath
        : inputPath;
    if (!force &&
        _previewLoadedPath == inputPath &&
        (_previewLoadedScopePath == inputPath ||
            _previewLoadedScopePath == scanPath) &&
        _previewItems.isNotEmpty &&
        !_currentPreviewScopeHasCachedItems) {
      if (finishGlobalLoading) _stopGlobalLoading();
      return;
    }

    // Refresh the directory index even when joining an existing scan. A
    // cached subdirectory may have disappeared since that scan started.
    unawaited(_refreshDirectoryChoices(inputPath));
    // Share the entire operation, including decode, sort and cache publication.
    // A second tab joining it must not advance the request id.
    if (!_previewLoading) {
      setState(() {
        _previewLoading = true;
        _previewReadFailed = false;
      });
    }
    try {
      await _previewWork.read(
        scanPath,
        root: scanPath == inputPath,
        load: (operation) => _readPreview(inputPath, operation),
      );
    } finally {
      if (finishGlobalLoading) _stopGlobalLoading();
    }
  }

  Future<void> _readPreview(
    String inputPath,
    PreviewOperation operation,
  ) async {
    final scanPath = operation.path;
    final startupGeneration = _backendStartupGeneration;
    final requestId = ++_previewRefreshRequestId;
    if (!mounted) return;
    final clearPreviewItems = shouldClearPreviewItemsBeforeRefresh(
      loadedPath: _previewLoadedPath,
      inputPath: inputPath,
    );
    if (clearPreviewItems) {
      _previewChangeVersions.reset();
      _previewChangesContextVersion++;
      _pendingPreviewChangesByRoot.clear();
    }
    setState(() {
      _previewLoading = true;
      _previewReadFailed = false;
      if (clearPreviewItems) {
        _previewItems = const <DetectionItem>[];
        _readOnlyPreviewDetail = null;
        _previewMetadataCache.clear();
        _previewMetadataLoading.clear();
        _previewLoadedPath = inputPath;
        _previewLoadedScopePath = null;
        _directoryChoicesLoadedRoot = null;
        _selectedPreviewIndex = 0;
      }
    });

    if (scanPath == inputPath) {
      await _refreshRootPreviewItems(inputPath, startupGeneration, operation);
      return;
    }
    if (_directoryScope.items.isEmpty) {
      unawaited(
        _loadCachedPreviewItems(
          inputPath,
          scanPath,
          requestId,
          startupGeneration,
        ),
      );
    }
    final edits = <String, DetectionItem>{};
    _editsDuringScans.add(edits);
    try {
      final fetchedItems = await widget.apiClient.fetchPreviewItems(
        inputPath: scanPath,
        includeCached: true,
        scanId: operation.id,
        abort: operation.abort,
        onDeferred: () => operation.deferred = true,
      );
      // Drop superseded child responses before sorting large snapshots.
      if (operation.cancelled ||
          !mounted ||
          _inputController.text.trim() != inputPath ||
          requestId != _previewRefreshRequestId ||
          startupGeneration != _backendStartupGeneration ||
          _closeFlowBlocksBackendStartup) {
        return;
      }
      List<DetectionItem> sortedItems;
      while (true) {
        final previous = _previewItems;
        sortedItems = await sortMediaItemsForDisplayAsync(
          replaceDirectoryPreviewItems(previous, fetchedItems, scanPath),
        );
        // The background root may have completed while this child was sorted.
        // Rebase on its snapshot so the child cannot discard loaded siblings.
        if (operation.cancelled ||
            identical(previous, _previewItems) ||
            requestId != _previewRefreshRequestId) {
          break;
        }
      }
      if (operation.cancelled ||
          !mounted ||
          _inputController.text.trim() != inputPath ||
          requestId != _previewRefreshRequestId ||
          startupGeneration != _backendStartupGeneration ||
          _closeFlowBlocksBackendStartup) {
        return;
      }
      final selectedPath = _directoryScope.items.isEmpty
          ? null
          : _directoryScope
                .items[_safePreviewIndex(_directoryScope.items)]
                .path;
      setState(() {
        // Fast directory snapshots omit full metadata; invalidate the previous
        // generation so selected files can load their metadata again.
        _readOnlyPreviewDetail = null;
        _previewMetadataCache.clear();
        _previewItems = _withSavedEdits(sortedItems, edits);
        _previewLoadedPath = inputPath;
        if (_previewLoadedScopePath != inputPath) {
          _previewLoadedScopePath = scanPath;
        }
        _scopedPreviewSnapshots[scanPath] = _withSavedEdits(
          fetchedItems,
          edits,
        );
        _scopedPreviewVersion++;
        _previewAuthorityVersion++;
        _previewLoading = false;
        _previewReadFailed = false;
        _previewContentVersion++;
        _directoryScope.update(_previewItems, inputPath);
        final selected = _directoryScope.items.indexWhere(
          (item) => item.path == selectedPath,
        );
        _selectedPreviewIndex = selected < 0 ? 0 : selected;
      });
      _startPreviewMemory(operation);
      unawaited(
        _previewCache.write(scanPath, _scopedPreviewSnapshots[scanPath]!),
      );
      if (_previewLoadedScopePath == inputPath) {
        unawaited(
          _previewCache.write(
            inputPath,
            _previewItems,
            directories: _directoryScope.directories,
          ),
        );
      }
      if (_directoryScope.items.isNotEmpty) {
        unawaited(
          _loadPreviewMetadata(_directoryScope.items[_selectedPreviewIndex]),
        );
      }
    } catch (error) {
      if (operation.cancelled ||
          !mounted ||
          _inputController.text.trim() != inputPath ||
          requestId != _previewRefreshRequestId ||
          startupGeneration != _backendStartupGeneration ||
          _closeFlowBlocksBackendStartup) {
        return;
      }
      _showSnackBar('无法读取输入文件夹预览：$error');
      setState(() {
        _previewLoading = false;
        _previewReadFailed = true;
      });
    } finally {
      _editsDuringScans.remove(edits);
    }
  }

  Future<void> _refreshRootPreviewItems(
    String root,
    int startupGeneration,
    PreviewOperation operation,
  ) async {
    final requestId = ++_rootPreviewRequestId;
    _scopedPreviewSnapshots.clear();
    _scopedPreviewVersion++;
    bool current() =>
        mounted &&
        !operation.cancelled &&
        _inputController.text.trim() == root &&
        requestId == _rootPreviewRequestId &&
        startupGeneration == _backendStartupGeneration &&
        !_closeFlowBlocksBackendStartup;
    if (_previewLoadedScopePath == null) {
      unawaited(
        _loadCachedPreviewItems(
          root,
          root,
          requestId,
          startupGeneration,
          rootScan: true,
        ),
      );
    }
    final edits = <String, DetectionItem>{};
    _editsDuringScans.add(edits);
    try {
      final fetched = await widget.apiClient.fetchPreviewItems(
        inputPath: root,
        includeCached: true,
        background: true,
        scanId: operation.id,
        abort: operation.abort,
        onDeferred: () => operation.deferred = true,
      );
      while (current()) {
        final version = _scopedPreviewVersion;
        var snapshot = fetched;
        for (final entry in _scopedPreviewSnapshots.entries) {
          snapshot = replaceDirectoryPreviewItems(
            snapshot,
            entry.value,
            entry.key,
          );
        }
        final sorted = await sortMediaItemsForDisplayAsync(snapshot);
        if (!current()) return;
        // A child may have finished while the large parent was being sorted.
        if (version != _scopedPreviewVersion) continue;
        final selectedPath = _directoryScope.items.isEmpty
            ? null
            : _directoryScope
                  .items[_safePreviewIndex(_directoryScope.items)]
                  .path;
        setState(() {
          _previewItems = _withSavedEdits(sorted, edits);
          _scopedPreviewSnapshots.clear();
          _previewAuthorityVersion++;
          _previewLoadedPath = root;
          _previewLoadedScopePath = root;
          if (_directoryScope.selected == null) {
            _previewLoading = false;
            _previewReadFailed = false;
          }
          _readOnlyPreviewDetail = null;
          _previewMetadataCache.clear();
          if (_directoryScope.selected == null) _previewContentVersion++;
          _directoryScope.update(_previewItems, root);
          final selected = _directoryScope.items.indexWhere(
            (item) => item.path == selectedPath,
          );
          _selectedPreviewIndex = selected < 0 ? 0 : selected;
        });
        if (_directoryScope.selected == null) _startPreviewMemory(operation);
        _restoreBrowseDirectory(root);
        unawaited(
          _previewCache.write(
            root,
            _previewItems,
            directories: _directoryScope.directories,
          ),
        );
        if (_directoryScope.items.isNotEmpty) {
          unawaited(
            _loadPreviewMetadata(
              _directoryScope.items[_safePreviewIndex(_directoryScope.items)],
            ),
          );
        }
        return;
      }
    } catch (error) {
      if (current() && _directoryScope.selected == null) {
        _showSnackBar('无法读取输入文件夹预览：$error');
        setState(() {
          _previewLoading = false;
          _previewReadFailed = true;
        });
      }
    } finally {
      _editsDuringScans.remove(edits);
    }
  }

  void _startPreviewMemory(PreviewOperation operation) {
    if (!operation.cancelled) {
      _reviewQuality.schedule(_directoryScope.inputPath, _directoryScope.items);
    }
    _deferredMemory = operation.deferred;
    if (!_deferredMemory || operation.cancelled) return;
    _previewWork.startMemory(operation.path, _directoryScope.items);
  }

  // Reconcile a single camera without replacing recognition data or
  // invalidating the selection, pending quick marks, or undo history.
  void _applyCameraMemory(String camera, List<DetectionItem> marked) {
    if (!mounted || _closeFlowBlocksBackendStartup || !_backendReady) return;
    final directory = previewPathKey(camera);
    final byPath = {for (final item in marked) previewPathKey(item.path): item};
    final updates = <DetectionItem>[];
    final indexes = <String, int>{};
    for (var index = 0; index < _previewItems.length; index++) {
      final current = _previewItems[index];
      if (current.isCachedPreview) continue;
      final key = previewPathKey(current.path);
      final marker = byPath[key];
      if (marker == null && !detectionItemHasFalsePositiveMark(current)) {
        continue;
      }
      if (previewDirectoryKey(current.path) != directory) continue;
      final updated = mergePreviewMemory(current, marker);
      if (identical(current, updated)) continue;
      updates.add(updated);
      indexes[key] = index;
    }
    if (updates.isEmpty) return;
    setState(() {
      _previewItems = _replacePreviewItemsLocally(
        _previewItems,
        updates,
        indexesByKey: indexes,
      );
      for (final item in updates) {
        if (_previewMetadataCache.containsKey(item.path)) {
          _putPreviewMetadataCache(item.path, item);
        }
      }
      _updateScopedPreviewSnapshots(updates);
      _directoryScope.update(_previewItems, _inputController.text.trim());
      _patchPreviewCache(updates, memoryOnly: true);
    });
  }

  Future<void> _loadCachedPreviewItems(
    String root,
    String scope,
    int requestId,
    int startupGeneration, {
    bool rootScan = false,
  }) async {
    final version = _previewContentVersion;
    final authorityVersion = _previewAuthorityVersion;
    final editVersion = _previewEditVersion;
    bool current() =>
        mounted &&
        !_closeFlowBlocksBackendStartup &&
        _inputController.text.trim() == root &&
        startupGeneration == _backendStartupGeneration &&
        version == _previewContentVersion &&
        authorityVersion == _previewAuthorityVersion &&
        editVersion == _previewEditVersion &&
        (rootScan
            ? requestId == _rootPreviewRequestId
            : requestId == _previewRefreshRequestId &&
                  _directoryScope.selected == scope);
    final cached = await _previewCache.read(scope);
    if (cached == null || !current()) return;
    final items = rootScan
        ? cached.items
        : await sortMediaItemsForDisplayAsync(
            replaceDirectoryPreviewItems(_previewItems, cached.items, scope),
          );
    if (!current()) return;
    setState(() {
      _previewItems = items;
      _previewLoadedPath = root;
      if (rootScan || _previewLoadedScopePath != root) {
        _previewLoadedScopePath = scope;
      }
      // Prefer the directory index from this session over an older snapshot.
      if (rootScan && _directoryChoicesLoadedRoot != root) {
        _directoryScope.cacheDirectories(cached.directories, root);
      }
      _directoryScope.update(_previewItems, root);
      _readOnlyPreviewDetail = null;
      _previewMetadataCache.clear();
      _selectedPreviewIndex = 0;
      _previewContentVersion++;
      // The already-started scan will replace this provisional snapshot.
    });
    if (rootScan &&
        _directoryScope.directories.contains(_pendingBrowseDirectory)) {
      _restoreBrowseDirectory(root);
    }
  }

  Future<void> _loadPreviewMetadata(DetectionItem item) async {
    if (_closeFlowBlocksBackendStartup) return;
    if (identical(item, _readOnlyPreviewDetail?.source) ||
        item.path.isEmpty ||
        _previewMetadataCache.containsKey(item.path) ||
        _previewMetadataLoading[item.path]?.version ==
            _previewRefreshRequestId) {
      return;
    }

    final inputPath = _inputController.text.trim();
    final requestId = _previewRefreshRequestId;
    final token = Object();
    _previewMetadataLoading[item.path] = (version: requestId, token: token);
    try {
      final fullItem = await widget.apiClient
          .fetchPreviewItem(filePath: item.path, inputPath: inputPath)
          .timeout(const Duration(seconds: 15));
      if (!mounted ||
          _closeFlowBlocksBackendStartup ||
          inputPath != _inputController.text.trim() ||
          requestId != _previewRefreshRequestId) {
        return;
      }
      final index = _previewItems.indexWhere(
        (entry) => entry.path == item.path,
      );
      if (index < 0) return;
      final previous = _previewItems[index];
      if (item.isCachedPreview) {
        // A click on a provisional row may show current detail, but must
        // never promote that row into the editable or persisted snapshot.
        final visible = _directoryScope.items;
        if (identical(previous, item) &&
            visible.isNotEmpty &&
            identical(visible[_safePreviewIndex(visible)], item) &&
            previewPathKey(fullItem.path) == previewPathKey(item.path)) {
          setState(() {
            _readOnlyPreviewDetail = (source: item, detail: fullItem);
          });
        }
        return;
      }
      if (previous.isCachedPreview) return;
      // A click loads details, not a new recognition snapshot. Keep the
      // sequence key and the latest annotations even if this request began
      // before a validation edit completed.
      final hydrated = previous.mergePreviewMetadata(fullItem);
      final updated = List<DetectionItem>.from(_previewItems);
      updated[index] = hydrated;
      setState(() {
        _putPreviewMetadataCache(item.path, hydrated);
        _previewItems = updated;
        _directoryScope.update(_previewItems, _inputController.text.trim());
      });
    } catch (_) {
      // Fast preview data is still usable if per-file metadata is unavailable.
    } finally {
      if (identical(_previewMetadataLoading[item.path]?.token, token)) {
        _previewMetadataLoading.remove(item.path);
      }
    }
  }

  List<DetectionItem> _mergePreviewItems(
    List<DetectionItem> currentItems,
    List<DetectionItem> updates,
  ) {
    if (currentItems.isEmpty) return _sortMediaItemsForDisplay(updates);

    final updateByPath = <String, DetectionItem>{
      for (final item in updates)
        if (item.path.isNotEmpty) previewPathKey(item.path): item,
    };
    return _sortMediaItemsForDisplay(<DetectionItem>[
      for (final item in currentItems)
        updateByPath.remove(previewPathKey(item.path)) ?? item,
      ...updateByPath.values,
    ]);
  }

  List<DetectionItem> _withSavedEdits(
    List<DetectionItem> snapshot,
    Map<String, DetectionItem> edits,
  ) => edits.isEmpty
      ? snapshot
      : [for (final item in snapshot) edits[previewPathKey(item.path)] ?? item];

  List<DetectionItem> _replacePreviewItems(
    List<DetectionItem> currentItems,
    Iterable<DetectionItem> updates,
  ) {
    for (final edits in _editsDuringScans) {
      for (final item in updates) {
        edits[previewPathKey(item.path)] = item;
      }
    }
    return replaceSortedMediaItems(currentItems, updates);
  }

  List<DetectionItem> _replacePreviewItemsLocally(
    List<DetectionItem> currentItems,
    List<DetectionItem> updates, {
    Map<String, int>? indexesByKey,
  }) {
    // A direct save has one exact path. A camera response already has a
    // path index from the merge, so neither case needs another global map.
    List<DetectionItem>? nextItems;
    for (final item in updates) {
      final index = indexesByKey == null
          ? currentItems.indexWhere((old) => old.path == item.path)
          : indexesByKey[previewPathKey(item.path)] ?? -1;
      if (index < 0) return _replacePreviewItems(currentItems, updates);
      if (identical(item, currentItems[index])) continue;
      nextItems ??= List<DetectionItem>.from(currentItems);
      nextItems[index] = item;
    }
    if (nextItems == null) return currentItems;
    for (final edits in _editsDuringScans) {
      for (final item in updates) {
        edits[previewPathKey(item.path)] = item;
      }
    }
    return nextItems;
  }

  Future<void> _refreshValidationChangedPaths(Iterable<String> paths) {
    final changed = uniquePreviewChangedPaths(paths);
    final changedKeys = {for (final path in changed) previewPathKey(path)};
    final root = _inputController.text.trim();
    if (changed.isEmpty ||
        root.isEmpty ||
        !_backendReady ||
        _closeFlowBlocksBackendStartup ||
        _previewItems.any(
          (item) =>
              item.isCachedPreview &&
              changedKeys.contains(previewPathKey(item.path)),
        )) {
      return Future<void>.value();
    }
    _pendingPreviewChangesByRoot.removeWhere((key, _) => key != root);
    _previewWork.edited(changed);
    _previewChangeVersions.recordChangedPaths(changed);
    _pendingPreviewChangesByRoot
        .putIfAbsent(root, () => <String>{})
        .addAll(changed);
    if (_previewChangesDraining) {
      return _previewChangesCompleter?.future ?? Future<void>.value();
    }
    final completer = Completer<void>();
    _previewChangesCompleter = completer;
    _previewChangesDraining = true;
    unawaited(Future<void>.microtask(_drainPreviewChanges));
    return completer.future;
  }

  bool _previewChangeContextMatches({
    required String root,
    required int startupGeneration,
    required int contextVersion,
  }) {
    return mounted &&
        !_closeFlowBlocksBackendStartup &&
        _inputController.text.trim() == root &&
        _backendStartupGeneration == startupGeneration &&
        _previewChangesContextVersion == contextVersion;
  }

  Future<void> _drainPreviewChanges() async {
    Object? firstError;
    StackTrace? firstStackTrace;
    try {
      while (true) {
        if (!mounted || _closeFlowBlocksBackendStartup) break;
        final root = _inputController.text.trim();
        if (root.isEmpty || !_backendReady) {
          _pendingPreviewChangesByRoot.clear();
          break;
        }
        final pending = _pendingPreviewChangesByRoot[root];
        if (pending == null || pending.isEmpty) {
          _pendingPreviewChangesByRoot.remove(root);
          break;
        }
        final paths = uniquePreviewChangedPaths(pending);
        pending.clear();
        if (paths.isEmpty) continue;
        final startupGeneration = _backendStartupGeneration;
        final contextVersion = _previewChangesContextVersion;
        final snapshot = _previewChangeVersions.snapshotForChangedPaths(paths);
        final markedPaths = previewMarkedPathsForChangedFiles(
          _previewItems,
          paths,
        );
        try {
          final items = await widget.apiClient.fetchPreviewChanges(
            inputPath: root,
            paths: paths,
            markedPaths: markedPaths,
            deferFalsePositives: _deferredMemory,
          );
          if (!_previewChangeContextMatches(
            root: root,
            startupGeneration: startupGeneration,
            contextVersion: contextVersion,
          )) {
            continue;
          }
          final supersededPaths = _previewChangeVersions.supersededChangedPaths(
            snapshot,
            paths,
          );
          if (supersededPaths.isNotEmpty) {
            _pendingPreviewChangesByRoot
                .putIfAbsent(root, () => <String>{})
                .addAll(supersededPaths);
          }
          _applyPreviewChangeItems(items, snapshot, root);
        } catch (error, stackTrace) {
          firstError ??= error;
          firstStackTrace ??= stackTrace;
        }
      }
    } finally {
      _previewChangesDraining = false;
      final completer = _previewChangesCompleter;
      _previewChangesCompleter = null;
      if (completer != null && !completer.isCompleted) {
        if (firstError != null) {
          completer.completeError(firstError, firstStackTrace);
        } else {
          completer.complete();
        }
      }
    }
  }

  void _applyPreviewChangeItems(
    List<DetectionItem> fetched,
    PreviewChangeSnapshot snapshot,
    String root,
  ) {
    if (!mounted || fetched.isEmpty) return;
    final indexesByKey = <String, int>{
      for (var index = 0; index < _previewItems.length; index++)
        if (_previewItems[index].path.trim().isNotEmpty)
          previewPathKey(_previewItems[index].path): index,
    };
    final replacements = <String, DetectionItem>{};
    for (final raw in fetched) {
      if (raw.path.trim().isEmpty ||
          !_previewChangeVersions.canApply(snapshot, raw)) {
        continue;
      }
      final key = previewPathKey(raw.path);
      final index = indexesByKey[key];
      if (index == null) {
        replacements[key] = raw;
        continue;
      }
      final current = _previewItems[index];
      if (current.isCachedPreview || raw.isCachedPreview) continue;
      final merged = mergePreviewChangeItem(current, raw);
      if (!sameDetectionItemContent(current, merged)) {
        replacements[key] = merged;
      }
    }
    if (replacements.isEmpty) return;

    final updates = replacements.values.toList(growable: false);
    final selectedPath = _directoryScope.items.isEmpty
        ? null
        : _directoryScope.items[_safePreviewIndex(_directoryScope.items)].path;
    final nextItems = _replacePreviewItemsLocally(
      _previewItems,
      updates,
      indexesByKey: indexesByKey,
    );
    setState(() {
      for (final item in updates) {
        _putPreviewMetadataCache(item.path, item);
      }
      _previewItems = nextItems;
      _updateScopedPreviewSnapshots(updates);
      _patchPreviewCache(updates);
      _directoryScope.update(_previewItems, root);
      if (selectedPath != null) {
        final selected = _directoryScope.items.indexWhere(
          (item) => item.path == selectedPath,
        );
        if (selected >= 0) _selectedPreviewIndex = selected;
      }
    });
  }

  void _updateScopedPreviewSnapshots(Iterable<DetectionItem> updates) {
    if (_scopedPreviewSnapshots.isEmpty) return;
    final updatesByKey = <String, DetectionItem>{
      for (final item in updates) previewPathKey(item.path): item,
    };
    for (final entry in _scopedPreviewSnapshots.entries.toList()) {
      final snapshot = entry.value;
      List<DetectionItem>? next;
      for (var index = 0; index < snapshot.length; index++) {
        final replacement = updatesByKey[previewPathKey(snapshot[index].path)];
        if (replacement == null) continue;
        next ??= List<DetectionItem>.from(snapshot);
        next[index] = replacement;
      }
      if (next != null) _scopedPreviewSnapshots[entry.key] = next;
    }
  }

  void _patchPreviewCache(
    List<DetectionItem> updates, {
    bool memoryOnly = false,
  }) {
    final authoritative = [
      for (final item in updates)
        if (!item.isCachedPreview) item,
    ];
    if (authoritative.isEmpty) return;
    if (!memoryOnly) {
      _previewWork.edited(authoritative.map((item) => item.path));
    }
    // Cancel stale disk reads without invalidating every validation group.
    _previewEditVersion++;
    final root = _inputController.text.trim();
    if (root.isEmpty || _previewCache.maxBytes == 0) return;
    final rootKey = previewPathKey(root);
    final scopes = <String, List<DetectionItem>>{};
    for (final item in authoritative) {
      var dir = File(item.path).absolute.parent;
      while (true) {
        final key = previewPathKey(dir.path);
        if (key != rootKey && !key.startsWith('$rootKey/')) break;
        scopes.putIfAbsent(dir.path, () => []).add(item);
        if (key == rootKey || dir.parent.path == dir.path) break;
        dir = dir.parent;
      }
    }
    for (final entry in scopes.entries) {
      unawaited(
        _previewCache
            .patch(entry.key, entry.value)
            .catchError(
              (Object error) =>
                  debugPrint('Preview cache update failed: $error'),
            ),
      );
    }
  }

  DetectionItem _mergeValidationUpdate(
    DetectionItem fallback,
    DetectionItem update, {
    Map<String, DetectionItem>? currentByPath,
  }) {
    final current =
        currentByPath?[update.path] ??
        _previewMetadataCache[update.path] ??
        _previewItems.firstWhere(
          (item) => item.path == update.path,
          orElse: () => fallback,
        );
    return current.mergeValidationUpdate(update);
  }

  List<DetectionItem> _sortMediaItemsForDisplay(List<DetectionItem> items) =>
      sortMediaItemsForDisplay(items);

  List<DetectionItem> _jobResultsForInputPath(
    List<ProcessingJob> jobs,
    String inputPath,
  ) {
    if (inputPath.isEmpty) return const <DetectionItem>[];

    final normalizedInput = _normalizedLocalPath(inputPath);
    final inputPrefix = normalizedInput.endsWith('/')
        ? normalizedInput
        : '$normalizedInput/';
    final results = <DetectionItem>[];
    final seen = <String>{};
    for (final job in jobs) {
      final normalizedJobInput = _normalizedLocalPath(job.inputDir);
      final jobInputMatches =
          normalizedJobInput == normalizedInput ||
          normalizedJobInput.startsWith(inputPrefix);
      for (final item in job.results) {
        if (!_hasPreviewResultData(item)) continue;
        final normalizedItemPath = _normalizedLocalPath(item.path);
        final itemMatches =
            normalizedItemPath == normalizedInput ||
            normalizedItemPath.startsWith(inputPrefix);
        if ((jobInputMatches || itemMatches) && seen.add(item.path)) {
          results.add(item);
        }
      }
    }
    return results;
  }

  bool _hasPreviewResultData(DetectionItem item) {
    return item.species.isNotEmpty ||
        item.detectionBoxes.isNotEmpty ||
        item.detectionData.isNotEmpty ||
        item.confidence != null ||
        item.validated != null ||
        item.error != null;
  }

  String _normalizedLocalPath(String path) {
    return path.replaceAll('\\', '/').toLowerCase();
  }

  Future<void> _refresh({
    bool silent = false,
    bool reloadSettings = false,
    bool includeJobResults = true,
    bool finishLoading = true,
    bool coalesce = false,
    bool probeGpu = true,
  }) async {
    await _refreshGate.run(() async {
      if (!mounted || _closeFlowBlocksBackendStartup) return;
      await _performRefresh(
        silent: silent,
        reloadSettings: reloadSettings,
        includeJobResults: includeJobResults,
        finishLoading: finishLoading,
        probeGpu: probeGpu,
      );
    }, coalesce: coalesce);
    _schedulePoll();
  }

  Future<void> _performRefresh({
    bool silent = false,
    bool reloadSettings = false,
    bool includeJobResults = true,
    bool finishLoading = true,
    bool probeGpu = true,
  }) async {
    if (_closeFlowBlocksBackendStartup) return;
    if (!silent) {
      if (!_loading) setState(() => _loading = true);
    }

    var backendResponded = false;
    try {
      final shouldFetchSettings =
          reloadSettings || !silent || _settings == null || !_backendReady;
      final savedQuickMarkRevision = _savedQuickMarkRevision;
      final settingsRequest = shouldFetchSettings
          ? widget.apiClient
                .fetchSettings(probeGpu: probeGpu)
                .timeout(const Duration(seconds: 15))
          : Future<NeriSettings?>.value(_settings);
      final summariesRequest = widget.apiClient
          .listJobs(includeResults: false)
          .timeout(const Duration(seconds: 15));
      await Future.wait<void>([
        settingsRequest,
        summariesRequest,
      ], eagerError: true);
      final fetchedSettings = await settingsRequest;
      final summaries = await summariesRequest;
      final settings = fetchedSettings == null
          ? null
          : (probeGpu
                ? fetchedSettings
                : _retainGpuProbe(fetchedSettings, _settings));
      final mayFetchCompleteJobResults = shouldFetchCompleteJobResults(
        includeJobResults: includeJobResults,
        silent: silent,
        resultsPageVisible: _selectedIndex == 1 || _selectedIndex == 2,
      );
      if (!mounted || _closeFlowBlocksBackendStartup) return;
      backendResponded = true;
      final becameReady = !_backendReady;
      _backendReady = true;
      if (becameReady) {
        _backendStartupGeneration += 1;
      }
      final hasInputPath = _inputController.text.trim().isNotEmpty;
      final previousById = {for (final job in _jobs) job.id: job};
      bool isJobLiveOrTransitioning(ProcessingJob job) =>
          job.isWorkerActive || previousById[job.id]?.isWorkerActive == true;
      final changedJobs = summaries.where((job) {
        final complete = _completeJobsById[job.id];
        final expanded =
            _selectedIndex == 0 && _expandedJobIds.contains(job.id);
        final liveOrTransitioning = isJobLiveOrTransitioning(job);
        final missingFailureDetails =
            expanded &&
            job.state == 'completed' &&
            job.hasFailedItems &&
            _failedResultCount(complete) < job.failedCount;
        return includeJobResults &&
            (missingFailureDetails ||
                shouldFetchJobResults(
                  summary: job,
                  previous: previousById[job.id],
                  complete: complete,
                  resultsRequested:
                      expanded ||
                      (mayFetchCompleteJobResults &&
                          (!hasInputPath || liveOrTransitioning)),
                ));
      }).toList();
      final fetchedJobs = <ProcessingJob>[];
      final deletedIds = <String>{};
      for (var start = 0; start < changedJobs.length; start += 4) {
        final end = (start + 4).clamp(0, changedJobs.length).toInt();
        final batch = changedJobs.sublist(start, end);
        final results = await Future.wait(
          batch.map(
            (job) => widget.apiClient
                .fetchJobIfExists(job.id)
                .timeout(const Duration(seconds: 30)),
          ),
        );
        for (var i = 0; i < batch.length; i++) {
          final job = results[i];
          if (job == null) {
            deletedIds.add(batch[i].id);
          } else {
            fetchedJobs.add(job);
          }
        }
      }
      final fetchedById = {for (final job in fetchedJobs) job.id: job};
      final jobs = _mergeJobSummariesWithCachedResults([
        for (final job in summaries)
          if (!deletedIds.contains(job.id)) fetchedById[job.id] ?? job,
      ], completeIds: fetchedById.keys.toSet());
      if (!mounted || _closeFlowBlocksBackendStartup || settings == null) {
        return;
      }
      _syncJobTransitionState(jobs);

      final firstLoad = _settings == null && shouldFetchSettings;

      final settingsChanged = shouldFetchSettings;

      final currentIds = jobs.map((job) => job.id).toSet();
      final retainIds = <String>{
        for (final job in jobs)
          if (!hasInputPath ||
              isJobLiveOrTransitioning(job) ||
              (_selectedIndex == 0 && _expandedJobIds.contains(job.id)))
            job.id,
      };
      final retainedJobs = hasInputPath
          ? [
              for (final job in jobs)
                retainIds.contains(job.id) || job.results.isEmpty
                    ? job
                    : _withoutJobResults(job),
            ]
          : jobs;

      bool jobsChanged =
          fetchedJobs.isNotEmpty || _jobs.length != retainedJobs.length;
      if (!jobsChanged) {
        for (int i = 0; i < retainedJobs.length; i++) {
          if (_jobs[i].id != retainedJobs[i].id ||
              _jobs[i].state != retainedJobs[i].state ||
              _jobs[i].processed != retainedJobs[i].processed ||
              _jobs[i].failedCount != retainedJobs[i].failedCount ||
              _jobs[i].active != retainedJobs[i].active ||
              _jobs[i].results.length != retainedJobs[i].results.length ||
              _jobs[i].message != retainedJobs[i].message ||
              _jobs[i].error != retainedJobs[i].error ||
              _jobs[i].updatedAt != retainedJobs[i].updatedAt) {
            jobsChanged = true;
            break;
          }
        }
      }

      final previewPath = _inputController.text.trim();
      final previewVersion = _previewRefreshRequestId;
      // Old tasks are historical snapshots, not a new recognition pass.
      // Publish running jobs and their final transition, never replay history
      // over the camera database when a results tab is opened.
      final liveJobs = fetchedJobs
          .where(
            (job) =>
                job.isWorkerActive ||
                previousById[job.id]?.isWorkerActive == true,
          )
          .toList();
      var previewJobUpdates = liveJobs.isNotEmpty
          ? _jobResultsForInputPath(liveJobs, previewPath)
          : const <DetectionItem>[];
      if (previewJobUpdates.isNotEmpty) {
        previewJobUpdates = await existingLocalDetectionItems(
          previewJobUpdates,
        ).timeout(const Duration(seconds: 15));
        if (!mounted || _closeFlowBlocksBackendStartup) return;
        if (previewPath != _inputController.text.trim() ||
            previewVersion != _previewRefreshRequestId) {
          previewJobUpdates = const <DetectionItem>[];
        }
      }

      _completeJobsById.removeWhere((id, _) => !retainIds.contains(id));
      for (final entry in fetchedById.entries) {
        if (retainIds.contains(entry.key)) {
          _completeJobsById[entry.key] = entry.value;
        }
      }
      _expandedJobIds.removeWhere((id) => !currentIds.contains(id));
      _failedJobDetailIds.removeAll(fetchedById.keys);

      final clearLoading = !silent && finishLoading && _loading;
      if (settingsChanged || jobsChanged || becameReady || clearLoading) {
        setState(() {
          if (settingsChanged) {
            _settings = _preserveQuickMarkUsage(
              settings,
              savedQuickMarkRevision,
            );
          }
          final modelPaths = selectableDetectionModelPaths(settings);
          if (_selectedModelPath == null ||
              (_selectedModelPath!.isNotEmpty &&
                  !modelPaths.contains(_selectedModelPath))) {
            _selectedModelPath = _savedModelSelection(
              settings,
              'selected_model',
              settings.selectedModel ?? '',
              modelPaths,
            );
          }
          _selectedModelPath = preferredDetectionModelPath(
            settings: settings,
            currentPath: _selectedModelPath,
            requestedMode: modelAccelerationModeFromSettings(settings),
          );
          _settings = _withDetectionModelSelection(
            _settings ?? settings,
            _selectedModelPath ?? '',
          );
          final classificationModelPaths = settings
              .availableClassificationModels
              .map((model) => model.path)
              .toSet();
          if (_selectedClassificationModelPath == null ||
              (_selectedClassificationModelPath!.isNotEmpty &&
                  !classificationModelPaths.contains(
                    _selectedClassificationModelPath,
                  ))) {
            _selectedClassificationModelPath = _savedModelSelection(
              settings,
              'selected_classification_model',
              settings.selectedClassificationModel ?? '',
              classificationModelPaths,
            );
          }
          if (firstLoad) {
            final (groupView, boxFilters) = decodeValidationFilters(
              settings.settings[validationFiltersKey],
            );
            _validationGroupView = groupView;
            _validationBoxFilters = boxFilters;
            _confidence = _doubleSetting(settings, 'confidence', _confidence);
            _iou = _doubleSetting(settings, 'iou', _iou);
            _imageSize = _intSetting(
              settings,
              'imgsz',
              _imageSize,
            ).clamp(320, 4096).toInt();
            _useFp16 = _boolSetting(settings, 'use_fp16', false);
            _videoMode = normalizeVideoProcessingMode(
              _stringSetting(settings, 'video_mode', _videoMode),
            );
            _vidStride = _intSetting(
              settings,
              'vid_stride',
              _vidStride,
            ).clamp(1, 120).toInt();
          }
          _jobs = retainedJobs;
          if (previewJobUpdates.isNotEmpty) {
            // Filter at publication time: a save may have finished while
            // the historical task and media existence checks were in flight.
            final currentByPath = {
              for (final current in _previewItems)
                previewPathKey(current.path): current,
            };
            previewJobUpdates = previewJobUpdates.where((item) {
              if (_previewChangeVersions.wasEdited(item.path)) return false;
              final current = currentByPath[previewPathKey(item.path)];
              return current == null || canApplyPreviewJobResult(current, item);
            }).toList();
          }
          if (previewJobUpdates.isNotEmpty) {
            final selectedPath = _directoryScope.items.isEmpty
                ? null
                : _directoryScope
                      .items[_safePreviewIndex(_directoryScope.items)]
                      .path;
            _previewItems = _mergePreviewItems(
              _previewItems,
              previewJobUpdates,
            );
            for (final item in previewJobUpdates) {
              _putPreviewMetadataCache(item.path, item);
            }
            _directoryScope.update(_previewItems, _inputController.text.trim());
            final selected = _directoryScope.items.indexWhere(
              (item) => item.path == selectedPath,
            );
            _selectedPreviewIndex = selected < 0 ? 0 : selected;
          }
          if (clearLoading) _loading = false;
        });
        if (previewJobUpdates.isNotEmpty) {
          _reviewQuality.schedule(
            _directoryScope.inputPath,
            _directoryScope.items,
          );
        }
      }
      if (settingsChanged || jobsChanged || becameReady) {
        unawaited(_updateWindowsShellStatus());
      }
      if (settingsChanged) {
        unawaited(_applyPreviewCacheSettings(settings));
        _warmSpeciesSearch(settings);
        // A retry can deliver the first usable settings after startup.
        if (firstLoad) unawaited(_offerGuide());
      }
    } catch (error) {
      if (!mounted) return;
      if (_closeFlowBlocksBackendStartup) return;
      if (!backendResponded) _backendReady = false;
      setState(() => _loading = false);
      if (!silent) _showSnackBar('无法刷新任务数据：$error');
    }
  }

  List<ProcessingJob> _mergeJobSummariesWithCachedResults(
    List<ProcessingJob> summaries, {
    Set<String> completeIds = const <String>{},
  }) {
    final cachedById = {for (final job in _jobs) job.id: job};
    return [
      for (final summary in summaries)
        if (!completeIds.contains(summary.id) &&
            summary.results.isEmpty &&
            (cachedById[summary.id]?.results.isNotEmpty ?? false))
          ProcessingJob(
            id: summary.id,
            state: summary.state,
            inputDir: summary.inputDir,
            createdAt: summary.createdAt,
            updatedAt: summary.updatedAt,
            outputDir: summary.outputDir,
            total: summary.total,
            processed: summary.processed,
            failedCount: summary.failedCount,
            elapsedSeconds: summary.elapsedSeconds,
            speed: summary.speed,
            remainingSeconds: summary.remainingSeconds,
            sequenceStage: summary.sequenceStage,
            sequenceProcessed: summary.sequenceProcessed,
            sequenceTotal: summary.sequenceTotal,
            message: summary.message,
            results: cachedById[summary.id]!.results,
            error: summary.error,
            active: summary.active,
          )
        else
          summary,
    ];
  }

  int _failedResultCount(ProcessingJob? job) {
    return job?.results.where((item) => item.error != null).length ?? 0;
  }

  Future<void> _saveAdvancedSettings(Map<String, dynamic> settings) async {
    final write = _writeAdvancedSettings(settings);
    if (mounted) {
      setState(() {
        _settingsWrite = write;
      });
    }
    try {
      await write;
    } finally {
      if (mounted && identical(_settingsWrite, write)) {
        setState(() => _settingsWrite = null);
      }
    }
  }

  Future<T> _enqueueSettingsWrite<T>(Future<T> Function() action) {
    final completer = Completer<T>();
    _settingsSaveQueue = _settingsSaveQueue.catchError((_) {}).then((_) async {
      try {
        completer.complete(await action());
      } catch (error, stackTrace) {
        completer.completeError(error, stackTrace);
      }
    });
    return completer.future;
  }

  Future<void> _writeAdvancedSettings(Map<String, dynamic> settings) async {
    try {
      if (_startSettingsSaveTimer?.isActive == true ||
          _startSettingsWrite != null) {
        await _persistStartSettings();
      }
      final savedQuickMarkRevision = _savedQuickMarkRevision;
      final patch = Map<String, dynamic>.from(settings)
        ..remove(validationFiltersKey)
        ..remove(_quickMarkUsageCountsKey)
        ..remove(_quickMarkRecentHistoryKey);
      final response = await _enqueueSettingsWrite(
        () => widget.apiClient.saveSettings(patch),
      );
      if (!mounted) return;
      await _applyPreviewCacheSettings(response);
      if (!mounted) return;
      setState(() {
        final saved = _settingsFromWrite(response);
        final savedSelection = _savedModelSelection(
          saved,
          'selected_model',
          saved.selectedModel ?? '',
          selectableDetectionModelPaths(saved),
        );
        final selectedModelPath = preferredDetectionModelPath(
          settings: saved,
          currentPath: savedSelection,
          requestedMode: modelAccelerationModeFromSettings(saved),
        );
        _selectedModelPath = selectedModelPath;
        _settings = _withDetectionModelSelection(
          _preserveQuickMarkUsage(saved, savedQuickMarkRevision),
          selectedModelPath,
        );
        _selectedClassificationModelPath = _savedModelSelection(
          saved,
          'selected_classification_model',
          saved.selectedClassificationModel ?? '',
          saved.availableClassificationModels
              .map((model) => model.path)
              .toSet(),
        );
        _confidence = _doubleSetting(saved, 'confidence', _confidence);
        _iou = _doubleSetting(saved, 'iou', _iou);
        _imageSize = _intSetting(
          saved,
          'imgsz',
          _imageSize,
        ).clamp(320, 4096).toInt();
        _useFp16 = _boolSetting(saved, 'use_fp16', _useFp16);
        _videoMode = normalizeVideoProcessingMode(
          _stringSetting(saved, 'video_mode', _videoMode),
        );
        _vidStride = _intSetting(
          saved,
          'vid_stride',
          _vidStride,
        ).clamp(1, 120).toInt();
        _videoMode = _effectiveVideoMode();
      });
      _showSnackBar('设置已保存');
    } catch (error) {
      if (mounted) _showSnackBar('保存设置失败：$error');
      rethrow;
    }
  }

  int _speciesWarmupGeneration = 0;

  void _warmSpeciesSearch(NeriSettings settings) {
    if (settings.speciesTypes.isEmpty) return;
    final generation = ++_speciesWarmupGeneration;
    final slices = SpeciesSearchIndex.warmUp(
      settings.speciesTypes.keys,
    ).iterator;
    void step(Duration _) {
      if (!mounted || generation != _speciesWarmupGeneration) return;
      if (slices.moveNext()) {
        WidgetsBinding.instance.scheduleFrameCallback(step);
      }
    }

    WidgetsBinding.instance.addPostFrameCallback(step);
  }

  Future<void> _applyPreviewCacheSettings(NeriSettings settings) =>
      _previewCache.setMaxBytes(
        normalizePreviewCacheLimitMb(
              settings.settings[previewCacheLimitSettingKey],
            ) *
            previewCacheMegabyte,
      );

  @override
  Widget build(BuildContext context) {
    _directoryScope.update(_previewItems, _inputController.text.trim());
    final colorScheme = Theme.of(context).colorScheme;
    final shellColor = colorScheme.surfaceContainer;
    final showingResults = _selectedIndex == 1 || _selectedIndex == 2;
    final showGlobalProgress =
        _loading ||
        _directorySwitching ||
        _previewDetecting ||
        _submitting ||
        _settingsSaving ||
        _validationBusy;

    final content = Stack(
      fit: StackFit.expand,
      children: [
        Scaffold(
          backgroundColor: shellColor,
          appBar: PreferredSize(
            preferredSize: const Size.fromHeight(kToolbarHeight),
            child: DragToMoveArea(
              child: AppBar(
                backgroundColor: shellColor,
                surfaceTintColor: Colors.transparent,
                scrolledUnderElevation: 0,
                titleSpacing: 20,
                title: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    _buildTitleLogo(size: 34),
                    const SizedBox(width: 10),
                    Text.rich(
                      TextSpan(
                        text: 'Neri ',
                        children: [
                          if (_selectedIndex != 2 ||
                              MediaQuery.sizeOf(context).width >= 680)
                            TextSpan(
                              text: frontendVersion
                                  .split(RegExp(r'[-_+(]'))
                                  .first,
                              style: Theme.of(context).textTheme.labelLarge
                                  ?.copyWith(
                                    color: colorScheme.onSurfaceVariant,
                                    fontWeight: FontWeight.w500,
                                  ),
                            ),
                        ],
                      ),
                      style: Theme.of(context).textTheme.headlineSmall
                          ?.copyWith(
                            letterSpacing: -.8,
                            fontWeight: FontWeight.w800,
                          ),
                    ),
                    if (showingResults) Expanded(child: _buildResultsToolbar()),
                  ],
                ),
                actions: [
                  IconButton(
                    tooltip: '重启 Python 后端并刷新',
                    onPressed: _loading || _previewLoading || _guideOpen
                        ? null
                        : _restartBackendAndRefresh,
                    icon: const Icon(Icons.refresh_rounded, size: 22),
                  ),
                  const SizedBox(width: 8),
                  IconButton(
                    tooltip: '最小化',
                    icon: const Icon(Icons.remove_rounded, size: 20),
                    onPressed: () => windowManager.minimize(),
                  ),
                  IconButton(
                    tooltip: _isMaximized ? '向下还原' : '最大化',
                    icon: Icon(
                      _isMaximized
                          ? Icons.filter_none_rounded
                          : Icons.crop_square_rounded,
                      size: 18,
                    ),
                    onPressed: () async {
                      if (await windowManager.isMaximized()) {
                        await windowManager.unmaximize();
                      } else {
                        await windowManager.maximize();
                      }
                    },
                  ),
                  Builder(
                    builder: (context) {
                      return IconButton(
                        tooltip: '关闭',
                        icon: const Icon(Icons.close_rounded, size: 20),
                        style: ButtonStyle(
                          overlayColor: WidgetStateProperty.resolveWith((
                            states,
                          ) {
                            if (states.contains(WidgetState.hovered)) {
                              return Colors.red.withValues(alpha: 0.9);
                            }
                            return null;
                          }),
                          foregroundColor: WidgetStateProperty.resolveWith((
                            states,
                          ) {
                            if (states.contains(WidgetState.hovered)) {
                              return Colors.white;
                            }
                            return Theme.of(
                              context,
                            ).colorScheme.onSurfaceVariant;
                          }),
                        ),
                        onPressed: _requestCloseWindow,
                      );
                    },
                  ),
                  const SizedBox(width: 8),
                ],
              ),
            ),
          ),
          body: Stack(
            children: [
              ExcludeFocus(
                excluding: _guideOpen,
                child: Column(
                  children: [
                    // 原有的主体内容区域
                    Expanded(
                      child: Row(
                        children: [
                          _NativeNavigationRail(
                            guideTargets: _guideTargets,
                            selectedIndex: _selectedIndex,
                            entries: _navigationItems,
                            onDestinationSelected: (index) {
                              if (_selectedIndex == index) return;
                              HapticFeedback.lightImpact();
                              _selectTab(index);
                            },
                          ),
                          Expanded(
                            child: Padding(
                              padding: const EdgeInsets.only(
                                right: 12,
                                bottom: 12,
                              ),
                              child: ClipRRect(
                                borderRadius: BorderRadius.circular(32),
                                child: ColoredBox(
                                  color: colorScheme.surface,
                                  child: Column(
                                    children: [
                                      // Keep progress inside the rounded content
                                      // surface, clear of the title/rail junction.
                                      SizedBox(
                                        height: 4,
                                        child: showGlobalProgress
                                            ? ExcludeSemantics(
                                                child: LinearProgressIndicator(
                                                  key: _directorySwitching
                                                      ? const ValueKey(
                                                          'directory-switch-progress',
                                                        )
                                                      : null,
                                                ),
                                              )
                                            : null,
                                      ),
                                      Expanded(
                                        child: IndexedStack(
                                          index: _selectedIndex,
                                          children: [
                                            _buildTabWrapper(
                                              0,
                                              _buildStartScreen,
                                            ),
                                            _buildTabWrapper(
                                              1,
                                              _buildPreviewPage,
                                            ),
                                            _buildTabWrapper(
                                              2,
                                              _buildValidationPage,
                                            ),
                                            _buildTabWrapper(
                                              3,
                                              _buildSettingsScreen,
                                            ),
                                          ],
                                        ),
                                      ),
                                    ],
                                  ),
                                ),
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
        if (_startupMaintenanceStatus case final status?)
          StartupMaintenanceOverlay(status: status),
        if (_privacyStatus?.isConsentComplete != true)
          PrivacyGateOverlay(
            status: _privacyStatus,
            loading: _privacyLoading,
            loadError: _privacyLoadError,
            onRetry: () => unawaited(_startBackendAndInitialRefresh()),
            onCheckUpdate: _appUpdater.isSupported && !_backendReady
                ? () => unawaited(_checkForSoftwareUpdate(manual: true))
                : null,
            onSave: (trainingEnabled) => widget.apiClient.savePrivacyStatus(
              trainingEnabled: trainingEnabled,
            ),
            onSaved: (status) => unawaited(_completePrivacyConsent(status)),
            onCloseApp: () => _requestCloseWindow(forceExit: true),
          ),
        if (_softwareUpdateProgress case final progress?)
          if (!_softwareUpdateCardDismissed)
            SoftwareUpdateProgressCard(
              progress: progress,
              onClose: _dismissSoftwareUpdateCard,
            ),
        if (_availableSoftwareUpdate case final availableUpdate?)
          if (!_softwareUpdateCardDismissed &&
              _softwareUpdateProgress == null &&
              _downloadedAppUpdate == null)
            AvailableSoftwareUpdateCard(
              release: availableUpdate.release,
              onLater: _dismissAvailableSoftwareUpdate,
              onDownload: _startAvailableSoftwareUpdateDownload,
            ),
        if (_downloadedAppUpdate case final downloadedUpdate?)
          if (!_softwareUpdateCardDismissed && _softwareUpdateProgress == null)
            DownloadedSoftwareUpdateCard(
              release: downloadedUpdate.release,
              onClose: _dismissSoftwareUpdateCard,
              onInstall: () => unawaited(_installDownloadedAppUpdate()),
            ),
        if (_guideOpen && _privacyStatus?.isConsentComplete == true)
          Positioned.fill(
            top: kToolbarHeight,
            child: Onboarding(
              targets: _guideTargets,
              onPageChanged: _showGuidePage,
              onInstall: _installGuideModel,
              onClose: _dismissGuide,
            ),
          ),
        if (_showClosingOverlay)
          ClosingOverlay(
            phase: _closeDialogPhase,
            selectedAction: _selectedCloseAction,
            dontAskAgain: _closeDontAskAgain,
            selectionSaving: _closeSelectionSaving,
            onActionChanged: (action) =>
                unawaited(_updateLastCloseAction(action)),
            onDontAskAgainChanged: (value) =>
                setState(() => _closeDontAskAgain = value),
            onDismiss: _dismissCloseWindowPrompt,
            onCancel: _cancelCloseWindow,
            onConfirm: () => unawaited(_confirmCloseWindow()),
          ),
      ],
    );
    return NotificationPause(
      paused:
          _guideOpen ||
          _showClosingOverlay ||
          _privacyStatus?.isConsentComplete != true ||
          _startupMaintenanceStatus != null,
      child: Platform.isWindows ? ExcludeSemantics(child: content) : content,
    );
  }
}
