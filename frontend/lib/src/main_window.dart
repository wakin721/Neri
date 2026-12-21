import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:media_kit/media_kit.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:window_manager/window_manager.dart';

import 'widgets/notification_card.dart';
import 'widgets/rounded_scroll_viewport.dart';
import 'widgets/false_positive_dialogs.dart';
import 'api_client.dart';
import 'app_updater.dart';
import 'crash_reporter.dart';
import 'crash_watchdog.dart';
import 'python_runtime.dart';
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
import 'utils/preview_snapshot_cache.dart';
import 'utils/preview_change_refresh.dart';
import 'utils/preview_work.dart';
import 'widgets/preview_progress.dart';
import 'utils/species_search.dart';
import 'widgets/retained_tab.dart';
import 'widgets/onboarding.dart';
import 'widgets/expressive_dialog.dart';
import 'widgets/app_menu_style.dart';
import 'widgets/validation_group_menu.dart';

const _lastInputPathKey = 'last_input_path';
const _lastBrowseDirectoryKey = 'last_browse_directory';

String? resolveDinoValidationModelPath(ModelInfo? model, String? selectedPath) {
  final path = selectedPath?.trim() ?? '';
  if (model?.isDino != true || path.isEmpty) return null;
  return path;
}

enum _CloseDialogPhase { choosing, shuttingDown, restoring }

enum _CloseAction { hideToTray, exit }

class MainWindow extends StatefulWidget {
  const MainWindow({
    required this.apiClient,
    required this.themeNotifier,
    this.dinoStartupCheck,
    this.previewCache,
    super.key,
  });

  final NeriApiClient apiClient;
  final ValueNotifier<ThemeSettings> themeNotifier;
  final DinoStartupCheck? dinoStartupCheck;
  final PreviewSnapshotCache? previewCache;

  @override
  State<MainWindow> createState() => _MainWindowState();
}

class _MainWindowState extends State<MainWindow> with WindowListener {
  static const _windowsShellChannel = MethodChannel('neri/windows_shell');
  static const _supportedMediaExtensions = <String>{
    '.png',
    '.jpg',
    '.jpeg',
    '.bmp',
    '.gif',
    '.tiff',
    '.webp',
    '.mp4',
    '.avi',
    '.mov',
    '.mkv',
    '.wmv',
    '.flv',
    '.webm',
    '.m4v',
    '.ts',
  };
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

  final _inputController = TextEditingController();
  final Map<String, DetectionItem> _previewMetadataCache =
      <String, DetectionItem>{};
  final Map<String, ({int version, Object token})> _previewMetadataLoading = {};
  final Set<int> _expectedBackendExitPids = <int>{};
  final _maintenanceStatusStore = LocalMaintenanceStatusStore();
  final _appUpdater = AppUpdater();
  late final DinoStartupCheck _dinoStartupCheck =
      widget.dinoStartupCheck ?? DinoStartupCheck();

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
  final _availableGroupTargets = ValueNotifier<ValidationTargets?>(null);
  final _directoryScope = DirectoryBrowsingScope();
  ValidationGroupView _validationGroupView = defaultValidationGroupView;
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
  Timer? _timer;
  Timer? _snackBarCloseTimer;
  Timer? _previewRefreshTimer;
  Timer? _inputDirectoryChangeTimer;
  Timer? _startSettingsSaveTimer;
  Timer? _quickMarkSaveTimer;
  Map<String, dynamic>? _pendingQuickMarkPatch;
  int _quickMarkSaveRevision = 0;
  Future<void> _settingsSaveQueue = Future<void>.value();
  bool _windowHiddenToTray = false;
  StreamSubscription<FileSystemEvent>? _inputDirectoryWatcher;
  int _inputDirectoryWatcherGeneration = 0;
  Process? _backendProcess;
  Future<void>? _backendShutdownTask;
  Future<void>? _closeBackendShutdownTask;
  int _previewRefreshRequestId = 0;
  int _rootPreviewRequestId = 0;
  int _scopedPreviewVersion = 0;
  bool _deferredMemory = false;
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
  bool _previewLoading = false;
  bool _directorySwitching = false;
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
  _CloseDialogPhase _closeDialogPhase = _CloseDialogPhase.choosing;
  _CloseAction _selectedCloseAction = _CloseAction.exit;
  String _closeBehavior = closeBehaviorAsk;
  _SoftwareUpdateProgress? _softwareUpdateProgress;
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

  @override
  void initState() {
    super.initState();
    windowManager.addListener(this);
    unawaited(windowManager.setPreventClose(true));
    _initWindowState();
    if (Platform.isWindows) {
      _windowsShellChannel.setMethodCallHandler(_handleWindowsShellCall);
    }

    try {
      MediaKit.ensureInitialized();
    } catch (_) {}

    _inputController.addListener(() {
      _schedulePreviewRefresh();
      unawaited(_updateInputDirectoryWatcher());
      unawaited(_updateWindowsShellStatus());
    });
    _loadLastInputPath();
    _loadCloseBehavior();
    _loadLastCloseAction();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      unawaited(_updateWindowsShellStatus());
      unawaited(_startBackendAndInitialRefresh());
    });
  }

  @override
  void dispose() {
    windowManager.removeListener(this);
    _previewWork.dispose();
    _availableGroupTargets.dispose();
    if (Platform.isWindows) {
      _windowsShellChannel.setMethodCallHandler(null);
    }
    _timer?.cancel();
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
        if (mounted) setState(() => _selectedIndex = 3);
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
      final wasHidden = _windowHiddenToTray;
      _windowHiddenToTray = false;
      if (wasHidden && _backendReady && mounted) {
        unawaited(_refresh(silent: true, coalesce: true));
      }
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
      !_submitting &&
      _inputController.text.trim().isNotEmpty;

  @override
  void onWindowClose() {
    _requestCloseWindow();
  }

  bool get _closeFlowBlocksBackendStartup =>
      _closing && _closeDialogPhase != _CloseDialogPhase.restoring;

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
      _closeDialogPhase = _CloseDialogPhase.choosing;
      _closeDontAskAgain = false;
      _closeSelectionSaving = false;
      _showClosingOverlay = true;
    });
  }

  void _dismissCloseWindowPrompt() {
    if (_closeDialogPhase != _CloseDialogPhase.choosing ||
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
    } catch (error) {
      if (mounted) _showSnackBar('隐藏到任务托盘失败：$error');
    }
  }

  Future<void> _confirmCloseWindow() async {
    if (_closeDialogPhase != _CloseDialogPhase.choosing ||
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
        _closeDialogPhase != _CloseDialogPhase.choosing) {
      return;
    }
    if (dontAskAgain) {
      final behavior = selectedAction == _CloseAction.hideToTray
          ? closeBehaviorHideToTray
          : closeBehaviorExit;
      try {
        await _updateCloseBehavior(behavior);
      } catch (_) {
        // A preference persistence failure must not block the selected action.
      }
      if (!mounted ||
          flowId != _closeFlowId ||
          _closeDialogPhase != _CloseDialogPhase.choosing) {
        return;
      }
    }

    if (selectedAction == _CloseAction.hideToTray) {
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
    _timer?.cancel();
    _timer = null;
    _previewRefreshTimer?.cancel();
    _previewRefreshTimer = null;
    _previewRefreshRequestId++;
    _previewWork.changeScope(cancelRoot: true);
    if (mounted) {
      setState(() {
        _closeDialogPhase = _CloseDialogPhase.shuttingDown;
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
    if (!_closing || _closeDialogPhase != _CloseDialogPhase.shuttingDown) {
      return;
    }
    final shutdownTask = _closeBackendShutdownTask;
    final flowId = ++_closeFlowId;
    if (mounted) {
      setState(() => _closeDialogPhase = _CloseDialogPhase.restoring);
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

    CrashWatchdog.markNormalExit();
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
          _closeDialogPhase = _CloseDialogPhase.choosing;
        });
      }
    }
  }

  @override
  void onWindowMaximize() {
    if (mounted) setState(() => _isMaximized = true);
  }

  @override
  void onWindowUnmaximize() {
    if (mounted) setState(() => _isMaximized = false);
  }

  Future<void> _initWindowState() async {
    try {
      final isMaximized = await windowManager.isMaximized();
      if (mounted) setState(() => _isMaximized = isMaximized);
    } catch (_) {}
  }

  Future<void> _loadLastInputPath() async {
    final preferences = await SharedPreferences.getInstance();
    final lastPath = preferences.getString(_lastInputPathKey);
    if (!mounted || lastPath == null || lastPath.isEmpty) return;
    final savedDirectory = preferences.getString(_lastBrowseDirectoryKey);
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
    setState(() => _inputController.text = lastPath);
    _schedulePreviewRefresh();
  }

  Future<void> _loadCloseBehavior() async {
    final revision = _closeBehaviorRevision;
    final preferences = await SharedPreferences.getInstance();
    final behavior = normalizeCloseBehavior(
      preferences.getString(closeBehaviorSettingKey),
    );
    if (!mounted || revision != _closeBehaviorRevision) return;
    setState(() => _closeBehavior = behavior);
  }

  Future<void> _loadLastCloseAction() async {
    final revision = _lastCloseActionRevision;
    final preferences = await SharedPreferences.getInstance();
    final savedAction = normalizeLastCloseAction(
      preferences.getString(lastCloseActionSettingKey),
    );
    if (!mounted || revision != _lastCloseActionRevision) return;
    setState(() {
      _selectedCloseAction = savedAction == closeBehaviorExit
          ? _CloseAction.exit
          : _CloseAction.hideToTray;
    });
  }

  Future<void> _updateLastCloseAction(_CloseAction action) async {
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

  Future<void> _saveLastCloseAction(_CloseAction action) async {
    final preferences = await SharedPreferences.getInstance();
    await preferences.setString(
      lastCloseActionSettingKey,
      action == _CloseAction.exit ? closeBehaviorExit : closeBehaviorHideToTray,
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
      final preferences = await SharedPreferences.getInstance();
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
    if (mounted) {
      setState(() {
        _loading = true;
        if (_privacyStatus?.isConsentComplete != true) {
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
      _timer ??= Timer.periodic(
        const Duration(seconds: 2),
        (_) => _onPollTick(),
      );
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
    if (mounted) {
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
    _timer ??= Timer.periodic(
      const Duration(seconds: 2),
      (_) => _onPollTick(),
    );
  }

  void _onPollTick() {
    if (_windowHiddenToTray && !_jobs.any((job) => job.isWorkerActive)) {
      return;
    }
    unawaited(_refresh(silent: true, coalesce: true));
  }

  Future<void> _waitForActiveEnvironmentMaintenance() async {
    var status = await _maintenanceStatusStore.tryRead();
    if (status == null || !_maintenanceStatusStore.isActive(status)) return;

    var missingWorkerChecks = 0;
    while (mounted && !_closeFlowBlocksBackendStartup) {
      if (!_maintenanceStatusStore.isActive(status!)) break;
      setState(() => _startupMaintenanceStatus = status);

      if (await _maintenanceStatusStore.isWorkerRunning(status)) {
        missingWorkerChecks = 0;
      } else {
        missingWorkerChecks++;
        if (missingWorkerChecks >= 3) {
          await _maintenanceStatusStore.markInterrupted(status);
          break;
        }
      }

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
    final prefs = await SharedPreferences.getInstance();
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
    final prefs = await SharedPreferences.getInstance();
    await prefs.setBool(_guideSeenKey, true);
  }

  Future<GuideInstallResult> _installGuideModel(String runtime) async {
    final settings = _settingsKey.currentState;
    if (settings == null || !_backendReady || _settingsSaving) {
      return (accepted: false, message: '本地服务还未就绪，请稍后重试。');
    }
    if (_submitting || _jobs.any((job) => job.isWorkerActive)) {
      return (accepted: false, message: '正在处理任务，请等任务结束后再安装。');
    }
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

  void _scheduleStartupUpdateCheck() {
    if (_startupUpdateCheckScheduled ||
        !_appUpdater.isSupported ||
        _settings == null) {
      return;
    }
    _startupUpdateCheckScheduled = true;
    unawaited(
      Future<void>.delayed(const Duration(milliseconds: 700), () async {
        if (!mounted || _closing) return;
        await _checkForSoftwareUpdate(manual: false);
      }),
    );
  }

  Future<void> _checkForSoftwareUpdate({
    required bool manual,
    String? channel,
    String? downloadSource,
  }) async {
    if (_checkingForAppUpdate || _closing) {
      if (manual) _showSnackBar('正在检查或安装更新，请稍候。');
      return;
    }
    if (_downloadedAppUpdate != null) {
      if (manual && mounted) {
        setState(() => _softwareUpdateCardDismissed = false);
        _showSnackBar('更新已下载，可从右下角选择重启更新。');
      }
      return;
    }
    if (_availableSoftwareUpdate != null) {
      if (manual && mounted) {
        setState(() => _softwareUpdateCardDismissed = false);
        _showSnackBar('已发现新版本，请在右下角选择是否下载更新。');
      }
      return;
    }
    final settings = _settings;
    if (settings == null) {
      if (manual) _showSnackBar('版本信息尚未加载，请稍后重试。');
      return;
    }
    final installDirectory = _resolveProjectRoot();
    if (installDirectory == null) {
      if (manual) _showSnackBar('未找到程序目录，无法执行自动更新。');
      return;
    }
    final selectedChannel =
        channel ?? _stringSetting(settings, 'update_channel', 'Preview');
    final selectedDownloadSource =
        downloadSource ?? _stringSetting(settings, 'update_source', 'auto');
    final downloadSourceDetail = switch (selectedDownloadSource) {
      'domestic' => '将使用 Neri 国内源检查并下载更新。',
      'github' => '将使用 GitHub 官方源检查并下载更新。',
      _ => '正在选择最合适的更新源',
    };

    _checkingForAppUpdate = true;
    if (manual && mounted) {
      setState(() {
        _softwareUpdateCardDismissed = false;
        _softwareUpdateProgress = _SoftwareUpdateProgress(
          message: '正在检查最新版本…',
          detail: downloadSourceDetail,
        );
      });
    }

    try {
      final useMainlandChinaSource = await widget.apiClient
          .shouldUseMainlandUpdateSource(selectedDownloadSource);
      final release = await _appUpdater.checkForUpdate(
        currentVersion: settings.appVersion,
        channel: selectedChannel,
        useMainlandChinaSource: useMainlandChinaSource,
      );
      if (!mounted || _closing) return;
      setState(() => _softwareUpdateProgress = null);
      if (release == null) {
        if (manual) _showSnackBar('当前已是所选通道的最新版本。');
        return;
      }
      setState(() {
        _softwareUpdateCardDismissed = false;
        _availableSoftwareUpdate = _AvailableSoftwareUpdate(
          release: release,
          installDirectory: installDirectory,
        );
      });
    } catch (error) {
      if (!mounted || _closing) return;
      setState(() {
        _softwareUpdateProgress = null;
      });
      if (manual) {
        _showSnackBar('检查更新失败：$error');
      }
    } finally {
      _checkingForAppUpdate = false;
    }
  }

  void _dismissAvailableSoftwareUpdate() {
    if (!mounted) return;
    setState(() => _availableSoftwareUpdate = null);
  }

  void _startAvailableSoftwareUpdateDownload() {
    final available = _availableSoftwareUpdate;
    if (available == null || _checkingForAppUpdate || _closing) return;
    _checkingForAppUpdate = true;
    setState(() {
      _availableSoftwareUpdate = null;
      _softwareUpdateCardDismissed = false;
    });
    _showSnackBar('更新下载已开始，完成后会显示“重启并更新”。');
    unawaited(
      _downloadAppUpdate(
            available.release,
            installDirectory: available.installDirectory,
          )
          .catchError((Object error, StackTrace stackTrace) {
            if (mounted && !_closing) {
              setState(() => _softwareUpdateProgress = null);
              _showSnackBar('下载更新失败：$error');
            }
          })
          .whenComplete(() => _checkingForAppUpdate = false),
    );
  }

  Future<void> _downloadAppUpdate(
    AppUpdateRelease release, {
    required Directory installDirectory,
  }) async {
    _lastSoftwareUpdateProgressPaint = null;
    if (mounted) {
      setState(() {
        _softwareUpdateProgress = const _SoftwareUpdateProgress(
          message: '正在准备下载更新…',
          detail: '更新包将保存到系统临时文件夹。',
          isDownloading: true,
        );
      });
    }

    try {
      final downloaded = await _appUpdater.downloadUpdate(
        release,
        onProgress: _handleSoftwareUpdateDownloadProgress,
      );
      if (!mounted || _closing) {
        return;
      }
      setState(() {
        _downloadedAppUpdate = downloaded;
        _downloadedAppUpdateInstallDirectory = installDirectory;
        _softwareUpdateProgress = null;
        _softwareUpdateCardDismissed = false;
      });
      _showSnackBar('更新下载完成，可从右下角选择“重启并更新”。');
    } catch (error) {
      // Keep completed and partial files so a later attempt can reuse them.
      if (mounted && !_closing) {
        setState(() {
          _softwareUpdateProgress = null;
        });
        _showSnackBar('下载更新失败：$error');
      }
    }
  }

  void _dismissSoftwareUpdateCard() {
    if (!mounted) return;
    setState(() => _softwareUpdateCardDismissed = true);
  }

  Future<void> _installDownloadedAppUpdate() async {
    final downloaded = _downloadedAppUpdate;
    final installDirectory = _downloadedAppUpdateInstallDirectory;
    if (downloaded == null ||
        installDirectory == null ||
        _installingDownloadedAppUpdate ||
        _closing) {
      return;
    }
    _installingDownloadedAppUpdate = true;
    if (mounted) {
      setState(() {
        _softwareUpdateCardDismissed = false;
        _softwareUpdateProgress = const _SoftwareUpdateProgress(
          message: '正在启动更新脚本…',
          detail: '确认安装程序已启动后，Neri 将自动关闭。',
          fraction: 1,
        );
      });
    }
    try {
      await _appUpdater.launchInstaller(
        update: downloaded,
        installDirectory: installDirectory,
        restartExecutable: _restartExecutable(installDirectory),
      );
      if (!mounted) return;
      setState(() {
        _softwareUpdateProgress = const _SoftwareUpdateProgress(
          message: '正在关闭程序并安装更新…',
          detail: '请勿手动关闭更新脚本。安装完成后 Neri 会自动重新启动。',
          fraction: 1,
        );
      });
      await _exitForSoftwareUpdate();
    } catch (error) {
      if (mounted && !_closing) {
        setState(() => _softwareUpdateProgress = null);
        _showSnackBar('启动更新安装失败：$error');
      }
    } finally {
      _installingDownloadedAppUpdate = false;
    }
  }

  void _handleSoftwareUpdateDownloadProgress(UpdateDownloadProgress progress) {
    if (!mounted || _closing) return;
    final now = DateTime.now();
    final isComplete =
        progress.totalBytes != null &&
        progress.receivedBytes >= progress.totalBytes!;
    if (!isComplete &&
        _lastSoftwareUpdateProgressPaint != null &&
        now.difference(_lastSoftwareUpdateProgressPaint!).inMilliseconds < 80) {
      return;
    }
    _lastSoftwareUpdateProgressPaint = now;
    final total = progress.totalBytes;
    final detail = total == null
        ? '已下载 ${_formatByteCount(progress.receivedBytes)}'
        : '${_formatByteCount(progress.receivedBytes)} / ${_formatByteCount(total)}';
    setState(() {
      _softwareUpdateProgress = _SoftwareUpdateProgress(
        message: '正在从${progress.sourceLabel}下载更新…',
        detail: detail,
        fraction: progress.fraction,
        isDownloading: true,
      );
    });
  }

  File _restartExecutable(Directory installDirectory) {
    final launcher = _fileUnder(installDirectory, ['Neri.exe']);
    return launcher.existsSync()
        ? launcher
        : File(Platform.resolvedExecutable).absolute;
  }

  Future<void> _exitForSoftwareUpdate() async {
    _closing = true;
    _timer?.cancel();
    _timer = null;
    _previewRefreshTimer?.cancel();
    _previewRefreshTimer = null;
    _backendReady = false;
    try {
      await _shutdownBackend().timeout(const Duration(seconds: 10));
    } catch (_) {}
    await _flushPreviewCacheBeforeExit();
    try {
      await windowManager
          .setPreventClose(false)
          .timeout(const Duration(milliseconds: 300));
    } catch (_) {}
    CrashWatchdog.markNormalExit();
    try {
      await windowManager.destroy().timeout(const Duration(milliseconds: 500));
    } catch (_) {}
    exit(0);
  }

  String _formatByteCount(int bytes) {
    if (bytes < 1024) return '$bytes B';
    const units = <String>['KB', 'MB', 'GB', 'TB'];
    var value = bytes / 1024;
    var unitIndex = 0;
    while (value >= 1024 && unitIndex < units.length - 1) {
      value /= 1024;
      unitIndex++;
    }
    return '${value.toStringAsFixed(value >= 100 ? 0 : 1)} ${units[unitIndex]}';
  }

  Future<void> _restartBackendAndRefresh() async {
    if (_closeFlowBlocksBackendStartup || _backendStarting) return;
    _previewWork.changeScope(cancelRoot: true);
    _deferredMemory = false;
    _timer?.cancel();
    _timer = null;
    _previewRefreshTimer?.cancel();
    _previewRefreshTimer = null;
    if (mounted) {
      setState(() {
        _loading = true;
        _backendReady = false;
      });
    }
    await _forceShutdownBackend();
    if (!mounted || _closeFlowBlocksBackendStartup) return;
    await _startBackendAndInitialRefresh();
    if (mounted && _backendReady) {
      _showSnackBar('Python 后端已重启');
    }
  }

  void _stopGlobalLoading() {
    if (!mounted || !_loading) return;
    setState(() => _loading = false);
  }

  Future<void> _ensureBackendStarted() async {
    if (await _backendResponds()) return;
    final projectRoot = _resolveProjectRoot();
    if (projectRoot == null) {
      throw StateError('未找到项目根目录，无法定位 toolkit\\python.exe。');
    }
    final pythonExe = _fileUnder(projectRoot, [
      'toolkit',
      Platform.isWindows ? 'python.exe' : 'python',
    ]);
    if (!pythonExe.existsSync()) {
      throw StateError('未找到 ${pythonExe.path}。');
    }

    final backendLogFile = CrashReporter.createBackendLogFile();
    _backendOutputTail = '';
    backendLogFile.writeAsStringSync(
      'Command: ${pythonExe.path} ${pythonIsolationArguments.join(' ')} -m uvicorn system.backend.main:app --app-dir . --host 127.0.0.1 --port 721\n'
      'Working directory: ${projectRoot.path}\n\n',
      encoding: utf8,
      mode: FileMode.append,
      flush: true,
    );

    late final Process process;
    try {
      process = await Process.start(
        pythonExe.path,
        const <String>[
          ...pythonIsolationArguments,
          '-m',
          'uvicorn',
          'system.backend.main:app',
          '--app-dir',
          '.',
          '--host',
          '127.0.0.1',
          '--port',
          '721',
        ],
        workingDirectory: projectRoot.path,
        environment: pythonProcessEnvironment()
          ..['NERI_PARENT_PID'] = pid.toString(),
        includeParentEnvironment: false,
        runInShell: false,
      );
    } catch (_) {
      CrashReporter.deleteBackendLogFile(backendLogFile);
      rethrow;
    }
    _backendProcess = process;
    _bindBackendProcessLogging(process, backendLogFile);
  }

  void _bindBackendProcessLogging(Process process, File logFile) {
    IOSink? logSink;
    try {
      logSink = logFile.openWrite(mode: FileMode.append, encoding: utf8);
    } catch (_) {
      logSink = null;
    }

    void writeOutput(String streamName, String data) {
      final formatted = _formatBackendOutput(streamName, data);
      _appendBackendOutputTail(formatted);
      try {
        logSink?.write(formatted);
      } catch (_) {}
    }

    final stdoutDone = process.stdout
        .transform(utf8.decoder)
        .listen((data) => writeOutput('stdout', data))
        .asFuture<void>()
        .catchError((_) {});
    final stderrDone = process.stderr
        .transform(utf8.decoder)
        .listen((data) => writeOutput('stderr', data))
        .asFuture<void>()
        .catchError((_) {});

    unawaited(
      process.exitCode
          .then((exitCode) async {
            try {
              await Future.wait([
                stdoutDone,
                stderrDone,
              ]).timeout(const Duration(seconds: 2));
            } catch (_) {}
            final expectedExit = _expectedBackendExitPids.remove(process.pid);
            final exitLine =
                '\n[${DateTime.now().toIso8601String()}] Backend process exited with code $exitCode\n';
            _appendBackendOutputTail(exitLine);
            try {
              if (logSink != null) {
                logSink.write(exitLine);
                await logSink.flush();
                await logSink.close();
              } else {
                logFile.writeAsStringSync(
                  exitLine,
                  encoding: utf8,
                  mode: FileMode.append,
                  flush: true,
                );
              }
            } catch (_) {}

            if (identical(_backendProcess, process)) {
              _backendProcess = null;
              _backendReady = false;
            }
            if (!expectedExit && exitCode != 0) {
              if (mounted) {
                setState(() => _loading = false);
              }
              CrashReporter.recordBackendCrash(
                exitCode: exitCode,
                logPath: logFile.path,
                outputTail: _backendOutputTail,
              );
            }
            CrashReporter.deleteBackendLogFile(logFile);
          })
          .catchError((_) {}),
    );
  }

  String _formatBackendOutput(String streamName, String data) {
    if (data.isEmpty) return '';
    final timestamp = DateTime.now().toIso8601String();
    final normalized = data.replaceAll('\r\n', '\n').replaceAll('\r', '\n');
    final buffer = StringBuffer();
    final lines = normalized.split('\n');
    for (var index = 0; index < lines.length; index++) {
      final line = lines[index];
      if (line.isEmpty && index == lines.length - 1) continue;
      buffer.writeln('[$timestamp] [$streamName] $line');
    }
    return buffer.toString();
  }

  void _appendBackendOutputTail(String output) {
    if (output.isEmpty) return;
    final combined = '$_backendOutputTail$output';
    if (combined.length <= _backendOutputTailMaxCharacters) {
      _backendOutputTail = combined;
      return;
    }
    _backendOutputTail = combined.substring(
      combined.length - _backendOutputTailMaxCharacters,
    );
  }

  void _markBackendExitExpected(Process? process) {
    if (process == null) return;
    _expectedBackendExitPids.add(process.pid);
  }

  Future<bool> _waitForBackendReady() async {
    final deadline = DateTime.now().add(const Duration(seconds: 30));
    const delays = <int>[150, 250, 500];
    var attempt = 0;
    while (DateTime.now().isBefore(deadline)) {
      if (await _backendResponds()) return true;
      final delayMs = delays[attempt < delays.length ? attempt : delays.length - 1];
      attempt++;
      await Future<void>.delayed(Duration(milliseconds: delayMs));
    }
    return false;
  }

  Future<bool> _backendResponds() async {
    try {
      return await widget.apiClient.health().timeout(
        const Duration(milliseconds: 800),
      );
    } catch (_) {
      return false;
    }
  }

  Future<void> _shutdownBackend() {
    final currentTask = _backendShutdownTask;
    if (currentTask != null) return currentTask;
    final task = _shutdownBackendNow();
    _backendShutdownTask = task;
    unawaited(
      task
          .whenComplete(() {
            if (identical(_backendShutdownTask, task)) {
              _backendShutdownTask = null;
            }
          })
          .catchError((_) {}),
    );
    return task;
  }

  Future<void> _shutdownBackendNow() async {
    if (_startSettingsSaveTimer?.isActive == true ||
        _startSettingsWrite != null) {
      await _persistStartSettings();
    }
    final process = _backendProcess;
    _markBackendExitExpected(process);
    _backendReady = false;
    var shutdownRequested = false;

    if (process == null &&
        !await _backendPortOpen(const Duration(milliseconds: 250))) {
      return;
    }

    try {
      await widget.apiClient.shutdownBackend().timeout(
        const Duration(milliseconds: 800),
      );
      shutdownRequested = true;
    } catch (_) {}

    if (process != null) {
      if (shutdownRequested &&
          await _waitForProcessExit(
            process,
            const Duration(milliseconds: 1500),
          )) {
        if (identical(_backendProcess, process)) {
          _backendProcess = null;
        }
        return;
      }
      await _terminateBackendProcess(process);
      if (identical(_backendProcess, process)) {
        _backendProcess = null;
      }
    } else {
      if (shutdownRequested &&
          await _waitForBackendStopped(const Duration(milliseconds: 1500))) {
        return;
      }
      await _terminateBackendPortOwner();
    }
  }

  Future<void> _forceShutdownBackend() async {
    _backendReady = false;
    final process = _backendProcess;
    _markBackendExitExpected(process);
    if (process != null) {
      await _terminateBackendProcess(process);
      if (identical(_backendProcess, process)) {
        _backendProcess = null;
      }
    }
    await _terminateBackendPortOwner();
    await _waitForBackendStopped(const Duration(milliseconds: 1500));
  }

  Future<bool> _waitForBackendStopped(Duration timeout) async {
    final deadline = DateTime.now().add(timeout);
    while (DateTime.now().isBefore(deadline)) {
      if (!await _backendResponds()) return true;
      await Future<void>.delayed(const Duration(milliseconds: 250));
    }
    return !await _backendResponds();
  }

  Future<bool> _waitForProcessExit(Process process, Duration timeout) async {
    try {
      await process.exitCode.timeout(timeout);
      return true;
    } catch (_) {
      return false;
    }
  }

  Future<bool> _backendPortOpen(Duration timeout) async {
    Socket? socket;
    try {
      socket = await Socket.connect('127.0.0.1', 721, timeout: timeout);
      return true;
    } catch (_) {
      return false;
    } finally {
      socket?.destroy();
    }
  }

  Future<void> _terminateBackendProcess(Process process) async {
    if (Platform.isWindows) {
      try {
        await _taskkillProcessTree(process.pid);
        return;
      } catch (_) {
        process.kill();
      }
    } else {
      process.kill(ProcessSignal.sigterm);
      try {
        await process.exitCode.timeout(const Duration(seconds: 2));
        return;
      } catch (_) {
        process.kill(ProcessSignal.sigkill);
      }
    }
  }

  Future<void> _terminateBackendPortOwner() async {
    if (!Platform.isWindows) return;
    final ownerPid = await _windowsListeningPortOwner(721);
    if (ownerPid == null || ownerPid == pid) return;
    try {
      await _taskkillProcessTree(ownerPid);
    } catch (_) {}
  }

  Future<void> _taskkillProcessTree(int targetPid) async {
    await Process.run('taskkill', [
      '/PID',
      targetPid.toString(),
      '/T',
      '/F',
    ]).timeout(const Duration(seconds: 3));
  }

  Future<int?> _windowsListeningPortOwner(int port) async {
    try {
      final result = await Process.run('netstat', [
        '-ano',
        '-p',
        'tcp',
      ]).timeout(const Duration(seconds: 2));
      final output = '${result.stdout}\n${result.stderr}';
      final portSuffix = ':$port';
      for (final line in output.split('\n')) {
        final trimmed = line.trim();
        if (!trimmed.contains('LISTENING')) continue;
        final columns = trimmed.split(RegExp(r'\s+'));
        if (columns.length < 5) continue;
        final localAddress = columns[1];
        if (!localAddress.endsWith(portSuffix)) continue;
        return int.tryParse(columns.last);
      }
    } catch (_) {}
    return null;
  }

  Directory? _resolveProjectRoot() {
    final bases = <Directory>[
      Directory.current,
      File(Platform.resolvedExecutable).parent,
    ];
    final visited = <String>{};
    for (final base in bases) {
      var current = base.absolute;
      for (var depth = 0; depth < 8; depth++) {
        final path = current.path;
        if (visited.add(path) &&
            _fileUnder(current, [
              'toolkit',
              Platform.isWindows ? 'python.exe' : 'python',
            ]).existsSync() &&
            _fileUnder(current, [
              'system',
              'backend',
              'main.py',
            ]).existsSync()) {
          return current;
        }
        final parent = current.parent;
        if (parent.path == current.path) break;
        current = parent;
      }
    }
    return null;
  }

  File _fileUnder(Directory root, List<String> parts) {
    return File([root.path, ...parts].join(Platform.pathSeparator));
  }

  Future<void> _saveLastInputPath(String path) async {
    final preferences = await SharedPreferences.getInstance();
    await preferences.setString(_lastInputPathKey, path);
  }

  Future<void> _saveBrowseDirectory(String root, String? path) async {
    final preferences = await SharedPreferences.getInstance();
    await preferences.setString(
      _lastBrowseDirectoryKey,
      jsonEncode({'root': root, 'path': path}),
    );
  }

  Future<void> _saveThemeSettings(ThemeSettings settings) async {
    final preferences = await SharedPreferences.getInstance();
    await preferences.setInt('theme_mode', settings.themeMode.index);
    await preferences.setBool('use_dynamic_color', settings.useDynamicColor);
    await preferences.setInt('seed_color', settings.seedColor.toARGB32());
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

  void _onJobExpansionChanged(ProcessingJob job, bool expanded) {
    if (expanded) {
      _expandedJobIds.add(job.id);
      unawaited(_loadJobDetails(job));
    } else {
      _expandedJobIds.remove(job.id);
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

  Future<void> _refreshVisibleResultsPage() async {
    await _refresh(silent: true);
    if (!mounted || (_selectedIndex != 1 && _selectedIndex != 2)) return;
    if (_previewWork.comparing || _directorySwitching) return;
    // Re-scan the input directory whenever a results page is opened. Reusing
    // the list cached for the same path would keep files that were deleted
    // outside Neri visible in both preview and validation.
    await _refreshPreviewItems(force: true);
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
      _inputDirectoryWatcher = directory
          .watch(
            events:
                FileSystemEvent.create |
                FileSystemEvent.delete |
                FileSystemEvent.move,
            recursive: true,
          )
          .listen(_handleInputDirectoryEvent, onError: (_) {});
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
    final normalizedPath = path.toLowerCase();
    return _supportedMediaExtensions.any(normalizedPath.endsWith);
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
        _previewItems.isNotEmpty) {
      if (finishGlobalLoading) _stopGlobalLoading();
      return;
    }

    // Refresh the directory index even when joining an existing scan. A
    // cached subdirectory may have disappeared since that scan started.
    unawaited(_refreshDirectoryChoices(inputPath));
    // Share the entire operation, including decode, sort and cache publication.
    // A second tab joining it must not advance the request id.
    if (!_previewLoading) setState(() => _previewLoading = true);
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
      if (clearPreviewItems) {
        _previewItems = const <DetectionItem>[];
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
            requestId != _previewRefreshRequestId)
          break;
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
        _previewLoading = false;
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
          _previewLoadedPath = root;
          _previewLoadedScopePath = root;
          if (_directoryScope.selected == null) _previewLoading = false;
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
        setState(() => _previewLoading = false);
      }
    } finally {
      _editsDuringScans.remove(edits);
    }
  }

  void _startPreviewMemory(PreviewOperation operation) {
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
      final key = previewPathKey(current.path);
      final marker = byPath[key];
      if (marker == null && !detectionItemHasFalsePositiveMark(current))
        continue;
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
        if (_previewMetadataCache.containsKey(item.path))
          _previewMetadataCache[item.path] = item;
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
    final editVersion = _previewEditVersion;
    bool current() =>
        mounted &&
        !_closeFlowBlocksBackendStartup &&
        _inputController.text.trim() == root &&
        startupGeneration == _backendStartupGeneration &&
        version == _previewContentVersion &&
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
      _previewMetadataCache.clear();
      _selectedPreviewIndex = 0;
      _previewContentVersion++;
      // The already-started scan will replace this provisional snapshot.
    });
    if (rootScan &&
        _directoryScope.directories.contains(_pendingBrowseDirectory)) {
      _restoreBrowseDirectory(root);
    }
    if (_directoryScope.items.isNotEmpty) {
      unawaited(_loadPreviewMetadata(_directoryScope.items.first));
    }
  }

  Future<void> _loadPreviewMetadata(DetectionItem item) async {
    if (_closeFlowBlocksBackendStartup) return;
    if (item.path.isEmpty ||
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
          requestId != _previewRefreshRequestId)
        return;
      final index = _previewItems.indexWhere(
        (entry) => entry.path == item.path,
      );
      if (index < 0) return;
      final previous = _previewItems[index];
      // A click loads details, not a new recognition snapshot. Keep the
      // sequence key and the latest annotations even if this request began
      // before a validation edit completed.
      final hydrated = previous.mergePreviewMetadata(fullItem);
      final updated = List<DetectionItem>.from(_previewItems);
      updated[index] = hydrated;
      setState(() {
        _previewMetadataCache[item.path] = hydrated;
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
      : [for (final item in snapshot) edits[item.path] ?? item];

  List<DetectionItem> _replacePreviewItems(
    List<DetectionItem> currentItems,
    Iterable<DetectionItem> updates,
  ) {
    for (final edits in _editsDuringScans) {
      for (final item in updates) {
        edits[item.path] = item;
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
        edits[item.path] = item;
      }
    }
    return nextItems;
  }

  Future<void> _refreshValidationChangedPaths(Iterable<String> paths) {
    final changed = uniquePreviewChangedPaths(paths);
    final root = _inputController.text.trim();
    if (changed.isEmpty ||
        root.isEmpty ||
        !_backendReady ||
        _closeFlowBlocksBackendStartup) {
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
        _previewMetadataCache[item.path] = item;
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
    if (updates.isEmpty) return;
    if (!memoryOnly) _previewWork.edited(updates.map((item) => item.path));
    // Cancel stale disk reads without invalidating every validation group.
    _previewEditVersion++;
    final root = _inputController.text.trim();
    if (root.isEmpty || _previewCache.maxBytes == 0) return;
    final rootKey = previewPathKey(root);
    final scopes = <String, List<DetectionItem>>{};
    for (final item in updates) {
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
      setState(() => _loading = true);
    }

    var backendResponded = false;
    try {
      final shouldFetchSettings =
          reloadSettings || !silent || _settings == null || !_backendReady;
      final fetchedSettings = shouldFetchSettings
          ? await widget.apiClient
                .fetchSettings(probeGpu: probeGpu)
                .timeout(const Duration(seconds: 15))
          : _settings;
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
      final summaries = await widget.apiClient
          .listJobs(includeResults: false)
          .timeout(const Duration(seconds: 15));
      if (!mounted || _closeFlowBlocksBackendStartup) return;
      backendResponded = true;
      final becameReady = !_backendReady;
      _backendReady = true;
      if (becameReady) {
        _backendStartupGeneration += 1;
      }
      final previousById = {for (final job in _jobs) job.id: job};
      final changedJobs = summaries.where((job) {
        final complete = _completeJobsById[job.id];
        final expanded =
            _selectedIndex == 0 && _expandedJobIds.contains(job.id);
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
                  resultsRequested: mayFetchCompleteJobResults || expanded,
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

      bool jobsChanged = fetchedJobs.isNotEmpty || _jobs.length != jobs.length;
      if (!jobsChanged) {
        for (int i = 0; i < jobs.length; i++) {
          if (_jobs[i].id != jobs[i].id ||
              _jobs[i].state != jobs[i].state ||
              _jobs[i].processed != jobs[i].processed ||
              _jobs[i].failedCount != jobs[i].failedCount ||
              _jobs[i].active != jobs[i].active ||
              _jobs[i].results.length != jobs[i].results.length ||
              _jobs[i].message != jobs[i].message ||
              _jobs[i].error != jobs[i].error ||
              _jobs[i].updatedAt != jobs[i].updatedAt) {
            jobsChanged = true;
            break;
          }
        }
      }

      final previewPath = _inputController.text.trim();
      final previewVersion = _previewRefreshRequestId;
      var previewJobUpdates = fetchedJobs.isNotEmpty
          ? _jobResultsForInputPath(fetchedJobs, previewPath)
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

      final currentIds = jobs.map((job) => job.id).toSet();
      _completeJobsById.removeWhere((id, _) => !currentIds.contains(id));
      _completeJobsById.addAll(fetchedById);
      _expandedJobIds.removeWhere((id) => !currentIds.contains(id));
      _failedJobDetailIds.removeAll(fetchedById.keys);

      if (settingsChanged || jobsChanged || becameReady) {
        setState(() {
          if (settingsChanged) {
            _settings = settings;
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
          _jobs = jobs;
          if (previewJobUpdates.isNotEmpty) {
            // Filter at publication time: a save may have finished while
            // the historical task and media existence checks were in flight.
            final protected = {
              for (final current in _previewItems)
                if (hasPreviewReview(current)) previewPathKey(current.path),
            };
            previewJobUpdates = previewJobUpdates
                .where(
                  (item) =>
                      !protected.contains(previewPathKey(item.path)) &&
                      !_previewChangeVersions.wasEdited(item.path),
                )
                .toList();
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
              _previewMetadataCache[item.path] = item;
            }
            _directoryScope.update(_previewItems, _inputController.text.trim());
            final selected = _directoryScope.items.indexWhere(
              (item) => item.path == selectedPath,
            );
            _selectedPreviewIndex = selected < 0 ? 0 : selected;
          }
        });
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

      // 清理加载状态
      if (!silent && finishLoading && _loading) {
        setState(() => _loading = false);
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
      final saved = await _enqueueSettingsWrite(
        () => widget.apiClient.saveSettings(settings),
      );
      if (!mounted) return;
      await _applyPreviewCacheSettings(saved);
      if (!mounted) return;
      setState(() {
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
        _settings = _withDetectionModelSelection(saved, selectedModelPath);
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
      if (slices.moveNext())
        WidgetsBinding.instance.scheduleFrameCallback(step);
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

  bool _boolSetting(NeriSettings settings, String key, bool fallback) {
    final value = settings.settings[key];
    if (value is bool) return value;
    if (value is String) return value.toLowerCase() == 'true';
    return fallback;
  }

  double _doubleSetting(NeriSettings settings, String key, double fallback) {
    final value = settings.settings[key];
    if (value is num) return value.toDouble();
    if (value is String) return double.tryParse(value) ?? fallback;
    return fallback;
  }

  int _intSetting(NeriSettings settings, String key, int fallback) {
    final value = settings.settings[key];
    if (value is num) return value.toInt();
    if (value is String) return int.tryParse(value) ?? fallback;
    return fallback;
  }

  String _stringSetting(NeriSettings settings, String key, String fallback) {
    final value = settings.settings[key];
    if (value is String && value.trim().isNotEmpty) return value;
    return fallback;
  }

  String _configuredModelAcceleration() {
    return modelAccelerationModeFromSettings(_settings);
  }

  ResolvedModelAcceleration _modelAccelerationPreview() {
    return resolveModelAccelerationPreview(
      settings: _settings,
      configuredMode: _configuredModelAcceleration(),
      selectedModelPath: _selectedModelPath,
    );
  }

  // The startup response explicitly skips hardware probing. All normal
  // settings responses are authoritative, including lost devices or engines.
  NeriSettings _retainGpuProbe(NeriSettings incoming, NeriSettings? previous) {
    if (previous == null) return incoming;
    return incoming.copyWith(
      gpuAvailable: previous.gpuAvailable,
      nvidiaGpuAvailable: previous.nvidiaGpuAvailable,
      tensorrtAvailable: previous.tensorrtAvailable,
      tensorrtEncoderAvailable: previous.tensorrtEncoderAvailable,
      tensorrtModelPath: previous.tensorrtModelPath,
    );
  }

  NeriSettings _withDetectionModelSelection(
    NeriSettings settings,
    String selectedModelPath,
  ) {
    final normalized = selectedModelPath.trim();
    final current = settings.settings['selected_model'] is String
        ? (settings.settings['selected_model'] as String).trim()
        : (settings.selectedModel ?? '').trim();
    if (current == normalized && (settings.selectedModel ?? '') == normalized) {
      return settings;
    }
    final nextSettings = Map<String, dynamic>.from(settings.settings)
      ..['selected_model'] = normalized;
    return settings.copyWith(settings: nextSettings, selectedModel: normalized);
  }

  String _savedModelSelection(
    NeriSettings settings,
    String key,
    String fallback,
    Set<String> availablePaths,
  ) {
    final value = settings.settings[key];
    if (value is String) {
      final cleaned = value.trim();
      if (cleaned.isEmpty || availablePaths.contains(cleaned)) return cleaned;
    }
    return availablePaths.contains(fallback) ? fallback : '';
  }

  int _processingBatchSize() {
    final settings = _settingsOrEmpty();
    final savedBatchSize = _intSetting(settings, 'batch_size', 0);
    final gpuAvailable = _settings?.gpuAvailable == true;
    return gpuAvailable ? savedBatchSize.clamp(0, 64).toInt() : 0;
  }

  int _imageSizeSetting() {
    return _intSetting(
      _settingsOrEmpty(),
      'imgsz',
      _imageSize,
    ).clamp(320, 4096).toInt();
  }

  int _effectiveImageSize() {
    return _modelAccelerationPreview().tensorRtActive
        ? tensorRtInputSize
        : _imageSizeSetting();
  }

  bool _effectiveUseFp16() {
    final backend = _modelAccelerationPreview().effectiveBackend;
    if (backend == 'tensorrt') return true;
    if (backend == 'litert') return false;
    return _settings?.gpuAvailable == true && _useFp16;
  }

  int _videoStride() {
    return _vidStride
        .clamp(_effectiveVideoMode() == videoProcessingModeFast ? 3 : 1, 120)
        .toInt();
  }

  String _effectiveVideoMode() {
    final normalized = normalizeVideoProcessingMode(_videoMode);
    final detection = _selectedDetectionModelInfo();
    final classification = _selectedClassificationModelInfo();
    final tensorRtActive = _modelAccelerationPreview().tensorRtActive;
    final supportsVideoFast =
        (tensorRtActive || (detection?.supportsVideoFast ?? true)) &&
        (classification?.supportsVideoFast ?? true);
    final supportsVideoAll =
        (tensorRtActive || (detection?.supportsVideoAll ?? true)) &&
        (classification?.supportsVideoAll ?? true);
    if (!supportsVideoFast && normalized == videoProcessingModeFast) {
      return videoProcessingModeSkip;
    }
    if (!supportsVideoAll && normalized == videoProcessingModeAll) {
      return supportsVideoFast
          ? videoProcessingModeFast
          : videoProcessingModeSkip;
    }
    return normalized;
  }

  ModelInfo? _selectedDetectionModelInfo() {
    final selected = _selectedModelPath?.trim();
    if (selected == null || selected.isEmpty) return null;
    return detectionModelForPath(_settings, selected);
  }

  ModelInfo? _selectedClassificationModelInfo() {
    final selected = _selectedClassificationModelPath?.trim();
    if (selected == null || selected.isEmpty) return null;
    for (final model
        in _settings?.availableClassificationModels ?? const <ModelInfo>[]) {
      if (model.path == selected || model.checkpointPath == selected) {
        return model;
      }
    }
    return null;
  }

  String? _selectedDinoValidationModelPath() {
    return resolveDinoValidationModelPath(
      _selectedClassificationModelInfo(),
      _selectedClassificationModelPath,
    );
  }

  bool _useAugment() {
    return _boolSetting(_settingsOrEmpty(), 'use_augment', true);
  }

  bool _useAgnosticNms() {
    return _boolSetting(_settingsOrEmpty(), 'use_agnostic_nms', true);
  }

  String _confidencePriority() {
    return _stringSetting(
              _settingsOrEmpty(),
              'confidence_priority',
              'classification',
            ) ==
            'detection'
        ? 'detection'
        : 'classification';
  }

  String _packageSource() {
    return _stringSetting(_settingsOrEmpty(), 'package_source', 'auto');
  }

  String _pytorchVersion() {
    return _stringSetting(_settingsOrEmpty(), 'pytorch_version', '自动检测');
  }

  List<String> _stringListSetting(
    NeriSettings settings,
    String key,
    List<String> fallback,
  ) {
    final value = settings.settings[key];
    if (value is List) {
      return value.map((item) => item.toString()).toList();
    }
    return fallback;
  }

  Map<String, int> _intMapSetting(NeriSettings settings, String key) {
    final value = settings.settings[key];
    if (value is! Map) return const <String, int>{};
    return value.map((key, value) {
      final parsed = value is num
          ? value.toInt()
          : int.tryParse(value.toString()) ?? 0;
      return MapEntry(key.toString(), parsed);
    });
  }

  List<String> _splitSpeciesNames(String speciesName) {
    return speciesName
        .replaceAll('，', ',')
        .split(',')
        .map((name) => name.trim())
        .where((name) => name.isNotEmpty && name != '空' && name != 'Unknown')
        .toList();
  }

  void _scheduleQuickMarkSettingsSave(Map<String, dynamic> patch) {
    _pendingQuickMarkPatch = Map<String, dynamic>.from(patch);
    _quickMarkSaveRevision++;
    _quickMarkSaveTimer?.cancel();
    _quickMarkSaveTimer = Timer(const Duration(milliseconds: 600), () {
      unawaited(_flushQuickMarkSettingsSave());
    });
  }

  Future<void> _flushQuickMarkSettingsSave() async {
    final pending = _pendingQuickMarkPatch;
    if (pending == null || pending.isEmpty) return;
    final revision = _quickMarkSaveRevision;
    _pendingQuickMarkPatch = null;
    try {
      final startRevision = _startSettingsRevision;
      final saved = await _enqueueSettingsWrite(
        () => widget.apiClient.saveSettings(pending),
      );
      if (mounted &&
          revision == _quickMarkSaveRevision &&
          startRevision == _startSettingsRevision &&
          _startSettingsSaveTimer?.isActive != true) {
        setState(() => _settings = saved);
      }
    } catch (_) {
      // Quick-mark preferences should never make the mark/undo action fail.
    }
  }

  Future<void> _recordQuickMarkUsage(String speciesName) async {
    try {
      final current = _settings;
      if (current == null) return;
      final names = _splitSpeciesNames(speciesName);
      if (names.isEmpty) return;

      final nextSettings = Map<String, dynamic>.from(current.settings);
      final counts = Map<String, int>.from(
        _intMapSetting(current, 'quick_mark_usage_counts'),
      );
      final history = _stringListSetting(
        current,
        'quick_mark_recent_history',
        const <String>[],
      ).toList();

      for (final name in names) {
        counts[name] = (counts[name] ?? 0) + 1;
        history.add(name);
      }
      if (history.length > 200) {
        history.removeRange(0, history.length - 200);
      }

      nextSettings['quick_mark_usage_counts'] = counts;
      nextSettings['quick_mark_recent_history'] = history;

      if (mounted) {
        setState(() => _settings = current.copyWith(settings: nextSettings));
      }
      _scheduleQuickMarkSettingsSave({
        'quick_mark_usage_counts': counts,
        'quick_mark_recent_history': history,
      });
    } catch (_) {
      // Quick-mark preferences should never make the mark action fail.
    }
  }

  Future<void> _revertQuickMarkUsage(String speciesName) async {
    try {
      final current = _settings;
      if (current == null) return;
      final names = _splitSpeciesNames(speciesName);
      if (names.isEmpty) return;

      final nextSettings = Map<String, dynamic>.from(current.settings);
      final counts = Map<String, int>.from(
        _intMapSetting(current, 'quick_mark_usage_counts'),
      );
      final history = _stringListSetting(
        current,
        'quick_mark_recent_history',
        const <String>[],
      ).toList();

      for (final name in names) {
        final count = counts[name] ?? 0;
        if (count <= 1) {
          counts.remove(name);
        } else {
          counts[name] = count - 1;
        }
        for (var index = history.length - 1; index >= 0; index--) {
          if (history[index].trim() == name) {
            history.removeAt(index);
            break;
          }
        }
      }

      nextSettings['quick_mark_usage_counts'] = counts;
      nextSettings['quick_mark_recent_history'] = history;

      if (mounted) {
        setState(() => _settings = current.copyWith(settings: nextSettings));
      }
      _scheduleQuickMarkSettingsSave({
        'quick_mark_usage_counts': counts,
        'quick_mark_recent_history': history,
      });
    } catch (_) {
      // Undoing mark history must not make the undo action fail.
    }
  }

  Future<bool> _ensureDetectionModelSelected() async {
    // The selected backend and its compatible detector are applied together
    // when the settings response arrives.
    final write = _settingsWrite;
    if (write != null) {
      try {
        await write;
      } catch (_) {
        // The save operation already reported the error.
        return false;
      }
      if (!mounted) return false;
    }
    final hasDetectionModel = _selectedModelPath?.trim().isNotEmpty == true;
    final hasClassificationModel =
        _selectedClassificationModelPath?.trim().isNotEmpty == true;
    final classification = _selectedClassificationModelInfo();
    if (classification?.requiresDetector == true && !hasDetectionModel) {
      if (!mounted) return false;
      await showDialog<void>(
        context: context,
        builder: (context) => AlertDialog(
          title: const NeriDialogTitle(
            icon: Icons.center_focus_strong_rounded,
            title: '分类模型需要探测模型',
          ),
          content: const Text('请先选择 YOLO 探测模型，再使用所选的二阶段分类模型开始识别。'),
          actions: [
            FilledButton(
              onPressed: () => Navigator.of(context).pop(),
              child: const Text('知道了'),
            ),
          ],
        ),
      );
      return false;
    }
    if (hasDetectionModel || hasClassificationModel) return true;
    if (!mounted) return false;

    await showDialog<void>(
      context: context,
      builder: (context) => AlertDialog(
        title: const NeriDialogTitle(
          icon: Icons.view_in_ar_rounded,
          title: '请选择检测模型',
        ),
        content: const Text('探测模型和分类模型不能同时设为“不使用”。请至少选择一个模型后再开始检测。'),
        actions: [
          FilledButton(
            onPressed: () => Navigator.of(context).pop(),
            child: const Text('知道了'),
          ),
        ],
      ),
    );
    return false;
  }

  Future<void> _createJob() async {
    final inputPath = _inputController.text.trim();
    if (inputPath.isEmpty) {
      _showSnackBar('请输入红外相机媒体文件夹路径');
      return;
    }
    if (!await _ensureDetectionModelSelected()) return;

    setState(() => _submitting = true);
    unawaited(_updateWindowsShellStatus());
    try {
      await _saveLastInputPath(inputPath);
      final createdJob = await widget.apiClient.createJob(
        inputDir: inputPath,
        modelPath: _selectedModelPath,
        classificationModelPath: _selectedClassificationModelPath,
        modelAcceleration: _configuredModelAcceleration(),
        confidence: _confidence,
        iou: _iou,
        useFp16: _effectiveUseFp16(),
        useAugment: _useAugment(),
        useAgnosticNms: _useAgnosticNms(),
        confidencePriority: _confidencePriority(),
        batchSize: _processingBatchSize(),
        imageSize: _effectiveImageSize(),
        vidStride: _videoStride(),
        videoMode: _effectiveVideoMode(),
        enableDetection: true,
        selectedSpeciesNames: _selectedSpeciesNames(),
      );
      if (mounted && createdJob.id.isNotEmpty) {
        setState(() {
          _pendingStartJobBaselines[createdJob.id] = createdJob.processed;
        });
      }
      await _refresh(silent: true);
      await _refreshPreviewItems(force: true);
      _showSnackBar('任务已提交');
    } catch (error) {
      if (!mounted) return;
      if (await _handleYoloDependencyError(error)) return;
      _showSnackBar('创建任务失败：$error');
    } finally {
      if (mounted) {
        setState(() => _submitting = false);
        unawaited(_updateWindowsShellStatus());
      }
    }
  }

  Future<void> _cancelJob(ProcessingJob job) async {
    if (mounted && job.id.isNotEmpty) {
      setState(() => _pendingStopJobIds.add(job.id));
      unawaited(_updateWindowsShellStatus());
    }
    try {
      await widget.apiClient.cancelJob(job.id);
      await _refresh(silent: true);
      _showSnackBar('已请求停止任务');
    } catch (error) {
      if (!mounted) return;
      setState(() => _pendingStopJobIds.remove(job.id));
      unawaited(_updateWindowsShellStatus());
      _showSnackBar('停止任务失败：$error');
    }
  }

  Future<void> _resumeJob(ProcessingJob job) async {
    final retryFailedItems = job.canRetryFailed;
    if (mounted && job.id.isNotEmpty && !retryFailedItems) {
      setState(() {
        _pendingStartJobBaselines[job.id] = job.processed;
      });
      unawaited(_updateWindowsShellStatus());
    }
    try {
      final queuedJob = retryFailedItems
          ? await widget.apiClient.retryFailedJob(job.id)
          : await widget.apiClient.resumeJob(job.id);
      if (mounted && queuedJob.id.isNotEmpty) {
        setState(() {
          _pendingStartJobBaselines[queuedJob.id] = queuedJob.processed;
        });
        unawaited(_updateWindowsShellStatus());
      }
      await _refresh(silent: true);
      _showSnackBar(retryFailedItems ? '已创建仅重试失败文件的新任务' : '已继续任务');
    } catch (error) {
      if (!mounted) return;
      if (!retryFailedItems) {
        setState(() => _pendingStartJobBaselines.remove(job.id));
      }
      unawaited(_updateWindowsShellStatus());
      _showSnackBar(retryFailedItems ? '重试失败文件失败：$error' : '继续任务失败：$error');
    }
  }

  Future<void> _deleteJob(ProcessingJob job) async {
    try {
      await widget.apiClient.deleteJob(job.id);
      await _refresh(silent: true);
      _showSnackBar('任务已删除');
    } catch (error) {
      if (!mounted) return;
      _showSnackBar('删除任务失败：$error');
    }
  }

  Future<void> _clearJobs() async {
    try {
      await widget.apiClient.clearJobs();
      await _refresh(silent: true);
      _showSnackBar('已清除所有任务');
    } catch (error) {
      if (!mounted) return;
      _showSnackBar('清除任务失败：$error');
    }
  }

  Future<bool> _handleYoloDependencyError(Object error) async {
    if (error is! ApiException || !error.isMissingYoloDependencies) {
      return false;
    }
    final missingText = error.missingDependencies.isEmpty
        ? 'YOLO 处理依赖'
        : error.missingDependencies.join('、');
    final envChoice = _pytorchVersion();
    final packageSource = _packageSource();
    final sourceLabel = switch (packageSource) {
      'aliyun' => '阿里源',
      'tsinghua' => '清华源',
      'nju' => '南京大学源',
      _ => '官方源',
    };
    final installIntelDriver = await _resolveIntelDriverInstall(envChoice);
    if (installIntelDriver == null || !mounted) return true;

    final driverStep = installIntelDriver
        ? '安装时会先从 Intel 官网下载并运行显卡驱动安装程序，再使用$sourceLabel及对应硬件版本的 PyTorch wheel 源安装适用于“$envChoice”的 PyTorch，然后从$sourceLabel安装 ultralytics。'
        : '安装时会使用$sourceLabel及对应硬件版本的 PyTorch wheel 源安装适用于“$envChoice”的 PyTorch，然后从$sourceLabel安装 ultralytics。';
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        scrollable: true,
        title: const NeriDialogTitle(
          icon: Icons.download_rounded,
          title: '需要安装 YOLO 依赖',
        ),
        content: Text(
          '当前缺少：$missingText。\n\n'
          '$driverStep'
          '安装完成后 Python 后端会自动重启。',
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(context).pop(false),
            child: const Text('取消'),
          ),
          FilledButton(
            onPressed: () => Navigator.of(context).pop(true),
            child: const Text('安装依赖'),
          ),
        ],
      ),
    );
    if (confirmed != true || !mounted) return true;

    try {
      final response = await widget.apiClient.installYoloDependencies(
        envChoice: envChoice,
        packageSource: packageSource,
        installIntelDriver: installIntelDriver,
      );
      if (!mounted) return true;
      _showSnackBar(response.message);
    } catch (installError) {
      if (!mounted) return true;
      _showSnackBar('启动 YOLO 依赖安装失败：$installError');
    }
    return true;
  }

  Future<bool?> _resolveIntelDriverInstall(String envChoice) async {
    try {
      final plan = await widget.apiClient.fetchPytorchInstallPlan(envChoice);
      if (!mounted) return null;
      if (!plan.needsIntelDriver) return false;

      final deviceText = plan.intelDeviceName.isEmpty
          ? 'Intel GPU'
          : plan.intelDeviceName;
      final confirmed = await showDialog<bool>(
        context: context,
        builder: (context) => AlertDialog(
          scrollable: true,
          title: const NeriDialogTitle(
            icon: Icons.memory_rounded,
            title: '需要安装 Intel 显卡驱动',
          ),
          content: Text(
            '将安装 Intel XPU 版本 PyTorch，但当前检测到 $deviceText 尚未安装可用的 Intel 官方显卡驱动。\n\n'
            '是否先从 Intel 官网下载并运行显卡驱动安装程序？安装过程中可能出现 Windows 权限确认，完成后可能需要重启。',
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(context).pop(false),
              child: const Text('取消'),
            ),
            FilledButton(
              onPressed: () => Navigator.of(context).pop(true),
              child: const Text('下载并安装驱动'),
            ),
          ],
        ),
      );
      if (!mounted || confirmed != true) return null;
      return true;
    } catch (error) {
      if (mounted) _showSnackBar('检测 Intel 显卡驱动失败：$error');
      return null;
    }
  }

  Future<void> _detectCurrentPreviewImage(DetectionItem item) async {
    if (!await _ensureDetectionModelSelected()) return;
    setState(() => _previewDetecting = true);
    try {
      await widget.apiClient.createJob(
        inputDir: item.path,
        modelPath: _selectedModelPath,
        classificationModelPath: _selectedClassificationModelPath,
        modelAcceleration: _configuredModelAcceleration(),
        confidence: _selectedDinoValidationModelPath() != null
            ? _doubleSetting(_settingsOrEmpty(), 'confidence', 0.25)
            : _previewConfidenceThreshold,
        iou: _iou,
        useFp16: _effectiveUseFp16(),
        useAugment: _useAugment(),
        useAgnosticNms: _useAgnosticNms(),
        confidencePriority: _confidencePriority(),
        batchSize: _processingBatchSize(),
        imageSize: _effectiveImageSize(),
        vidStride: _videoStride(),
        videoMode: _effectiveVideoMode(),
        enableDetection: true,
        selectedSpeciesNames: _selectedSpeciesNames(),
      );
      await _refresh(silent: true);
      await _refreshPreviewItems(force: true);
      if (mounted) setState(() => _selectedIndex = 1);
      _showSnackBar('已提交当前图像检测');
    } catch (error) {
      if (!mounted) return;
      if (await _handleYoloDependencyError(error)) return;
      _showSnackBar('检测当前图像失败：$error');
    } finally {
      if (mounted) setState(() => _previewDetecting = false);
    }
  }

  Future<void> _redetectValidationItems(
    List<DetectionItem> items, {
    required double confidence,
  }) async {
    if (items.isEmpty) return;
    if (!await _ensureDetectionModelSelected()) return;
    setState(() => _submitting = true);
    try {
      final inputPaths = items
          .map((item) => item.path.trim())
          .where((path) => path.isNotEmpty)
          .toSet()
          .toList();
      if (inputPaths.isEmpty) return;
      await widget.apiClient.createJob(
        inputPaths: inputPaths,
        modelPath: _selectedModelPath,
        classificationModelPath: _selectedClassificationModelPath,
        modelAcceleration: _configuredModelAcceleration(),
        confidence: confidence,
        iou: _iou,
        useFp16: _effectiveUseFp16(),
        useAugment: _useAugment(),
        useAgnosticNms: _useAgnosticNms(),
        confidencePriority: _confidencePriority(),
        batchSize: _processingBatchSize(),
        imageSize: _effectiveImageSize(),
        vidStride: _videoStride(),
        videoMode: _effectiveVideoMode(),
        enableDetection: true,
        selectedSpeciesNames: _selectedSpeciesNames(),
      );
      await _refresh(silent: true);
      await _refreshPreviewItems(force: true);
    } catch (error) {
      if (!mounted) return;
      if (await _handleYoloDependencyError(error)) return;
      _showSnackBar('重新检测失败：$error');
    } finally {
      if (mounted) setState(() => _submitting = false);
    }
  }

  Future<DetectionItem> _markValidationItem(
    DetectionItem item,
    String action, {
    String? speciesName,
    String? speciesCount,
    String? speciesType,
    String? remark,
    String? feedbackOperationId,
    Map<String, double>? confidenceSettings,
    double? minFrameRatio,
  }) async {
    return _runValidationBusy(() async {
      final inputPath = _inputController.text.trim();
      if (inputPath.isEmpty) {
        throw StateError('请先在开始界面设置输入文件夹。');
      }

      final updated = await widget.apiClient.markValidationItem(
        inputPath: inputPath,
        filePath: item.path,
        action: action,
        speciesName: speciesName,
        speciesCount: speciesCount,
        speciesType: speciesType,
        remark: remark,
        classificationModelPath: _selectedDinoValidationModelPath(),
        feedbackOperationId: feedbackOperationId,
        confidenceSettings: confidenceSettings,
        minFrameRatio: minFrameRatio ?? 0,
      );
      final merged = _mergeValidationUpdate(item, updated);

      if (!mounted) return merged;
      _previewChangeVersions.recordItemUpdate(merged);
      setState(() {
        _cacheMarkedSpeciesTypes(speciesName, speciesType);
        _previewMetadataCache[merged.path] = merged;
        _previewItems = _replacePreviewItems(_previewItems, [merged]);
        _updateScopedPreviewSnapshots([merged]);
        _patchPreviewCache([merged]);
        _directoryScope.update(_previewItems, _inputController.text.trim());
      });
      return merged;
    });
  }

  Future<List<DetectionItem>> _markValidationItems(
    List<DetectionItem> items,
    String action, {
    String? speciesName,
    String? speciesCount,
    String? speciesType,
    String? remark,
    String? feedbackOperationId,
    Map<String, double>? confidenceSettings,
    double? minFrameRatio,
  }) async {
    return _runValidationBusy(() async {
      final inputPath = _inputController.text.trim();
      if (inputPath.isEmpty) {
        throw StateError('请先在开始界面设置输入文件夹。');
      }

      final rawUpdatedItems = await widget.apiClient.markValidationItems(
        inputPath: inputPath,
        filePaths: items.map((item) => item.path).toList(),
        action: action,
        speciesName: speciesName,
        speciesCount: speciesCount,
        speciesType: speciesType,
        remark: remark,
        // Undo restores the annotation here. Its original learning operation
        // is reverted separately, never against a newly selected model.
        classificationModelPath: action == 'unverified'
            ? null
            : _selectedDinoValidationModelPath(),
        feedbackOperationId: feedbackOperationId,
        confidenceSettings: confidenceSettings,
        minFrameRatio: minFrameRatio ?? 0,
      );
      final fallbackByPath = <String, DetectionItem>{
        for (final item in items) item.path: item,
      };
      final currentByPath = <String, DetectionItem>{
        for (final item in _previewItems) item.path: item,
      };
      final updatedItems = <DetectionItem>[
        for (final updated in rawUpdatedItems)
          _mergeValidationUpdate(
            fallbackByPath[updated.path] ?? updated,
            updated,
            currentByPath: currentByPath,
          ),
      ];

      if (!mounted) return updatedItems;
      for (final item in updatedItems) {
        _previewChangeVersions.recordItemUpdate(item);
      }
      setState(() {
        _cacheMarkedSpeciesTypes(speciesName, speciesType);
        for (final item in updatedItems) {
          _previewMetadataCache[item.path] = item;
        }
        _previewItems = _replacePreviewItems(_previewItems, updatedItems);
        _updateScopedPreviewSnapshots(updatedItems);
        _patchPreviewCache(updatedItems);
        _directoryScope.update(_previewItems, _inputController.text.trim());
      });
      return updatedItems;
    });
  }

  void _handleValidationItemUpdated(DetectionItem updated) =>
      _handleValidationItemsUpdated([updated]);

  void _handleValidationItemsUpdated(List<DetectionItem> updates) {
    if (!mounted || updates.isEmpty) return;
    final indexes = updates.length == 1
        ? null
        : {
            for (var i = 0; i < _previewItems.length; i++)
              previewPathKey(_previewItems[i].path): i,
          };
    final merged = <DetectionItem>[];
    for (final update in updates) {
      final index = indexes?[previewPathKey(update.path)];
      if (indexes != null && index == null) continue;
      final item = index == null
          ? _mergeValidationUpdate(update, update)
          : _previewItems[index].mergeValidationUpdate(update);
      _previewChangeVersions.recordItemUpdate(item);
      merged.add(item);
    }
    if (merged.isEmpty) return;
    setState(() {
      for (final item in merged) {
        _previewMetadataCache[item.path] = item;
      }
      _previewItems = _replacePreviewItemsLocally(
        _previewItems,
        merged,
        indexesByKey: indexes,
      );
      _updateScopedPreviewSnapshots(merged);
      _patchPreviewCache(merged);
      _directoryScope.update(_previewItems, _inputController.text.trim());
    });
  }

  void _cacheMarkedSpeciesTypes(String? speciesName, String? speciesType) {
    final settings = _settings;
    if (settings == null) return;
    final names = _splitCommaValues(speciesName)
        .where((name) => name != '空' && name != 'Unknown' && name != '未检测')
        .toList();
    final types = _splitCommaValues(speciesType);
    if (names.isEmpty || types.isEmpty) return;

    final nextSpeciesTypes = Map<String, String>.from(settings.speciesTypes);
    var changed = false;
    for (var index = 0; index < names.length; index++) {
      final typeIndex = types.length == 1
          ? 0
          : (index < types.length ? index : types.length - 1);
      final type = types[typeIndex];
      if (type.isEmpty || nextSpeciesTypes[names[index]] == type) continue;
      nextSpeciesTypes[names[index]] = type;
      changed = true;
    }
    if (changed) {
      _settings = settings.copyWith(speciesTypes: nextSpeciesTypes);
    }
  }

  List<String> _splitCommaValues(String? value) {
    return (value ?? '')
        .replaceAll('，', ',')
        .split(',')
        .map((item) => item.trim())
        .where((item) => item.isNotEmpty)
        .toList();
  }

  List<String> _normalizeFavoritePhotoPaths(List<String> paths) {
    final seen = <String>{};
    final normalized = <String>[];
    for (final path in paths) {
      final trimmed = path.trim();
      if (trimmed.isEmpty || !seen.add(trimmed)) continue;
      normalized.add(trimmed);
    }
    return normalized;
  }

  String _favoritePhotoExportMode(NeriSettings settings) {
    final value = _stringSetting(
      settings,
      'favorite_photo_export_mode',
      favoritePhotoExportAsk,
    );
    return switch (value) {
      favoritePhotoExportAlways => favoritePhotoExportAlways,
      favoritePhotoExportNever => favoritePhotoExportNever,
      _ => favoritePhotoExportAsk,
    };
  }

  String _emptyPhotoDeleteMode(NeriSettings settings) {
    final value = _stringSetting(
      settings,
      'empty_photo_delete_mode',
      emptyPhotoDeleteAsk,
    );
    return switch (value) {
      emptyPhotoDeleteAlways => emptyPhotoDeleteAlways,
      emptyPhotoDeleteNever => emptyPhotoDeleteNever,
      _ => emptyPhotoDeleteAsk,
    };
  }

  Future<void> _saveSilentSettingsPatch(Map<String, dynamic> patch) async {
    final current = _settings;
    if (current == null) {
      throw StateError('设置尚未加载，请稍后重试');
    }
    final nextSettings = Map<String, dynamic>.from(current.settings)
      ..addAll(patch);
    final startRevision = _startSettingsRevision;
    final quickRevision = _quickMarkSaveRevision;
    if (mounted) {
      setState(() => _settings = current.copyWith(settings: nextSettings));
    }
    final saved = await _enqueueSettingsWrite(
      () => widget.apiClient.saveSettings(patch),
    );
    if (mounted &&
        startRevision == _startSettingsRevision &&
        quickRevision == _quickMarkSaveRevision &&
        _pendingQuickMarkPatch == null) {
      setState(() => _settings = saved);
    }
  }

  Future<void> _updateFavoritePhotoPaths(List<String> paths) {
    return _saveSilentSettingsPatch({
      'favorite_photo_paths': _normalizeFavoritePhotoPaths(paths),
    });
  }

  Future<void> _updateFavoritePhotoExportMode(String mode) {
    final normalizedMode = switch (mode) {
      favoritePhotoExportAlways => favoritePhotoExportAlways,
      favoritePhotoExportNever => favoritePhotoExportNever,
      _ => favoritePhotoExportAsk,
    };
    return _saveSilentSettingsPatch({
      'favorite_photo_export_mode': normalizedMode,
    });
  }

  Future<void> _updateExportFormatMode(String mode) {
    return _saveSilentSettingsPatch({
      'export_format_mode': normalizeExportFormatMode(mode),
    });
  }

  Future<void> _updateEmptyPhotoDeleteMode(String mode) {
    final normalizedMode = switch (mode) {
      emptyPhotoDeleteAlways => emptyPhotoDeleteAlways,
      emptyPhotoDeleteNever => emptyPhotoDeleteNever,
      _ => emptyPhotoDeleteAsk,
    };
    return _saveSilentSettingsPatch({
      'empty_photo_delete_mode': normalizedMode,
    });
  }

  void _openFileWithSystem(String path) {
    try {
      if (Platform.isWindows) {
        unawaited(Process.run('cmd', ['/c', 'start', '', path]));
      } else if (Platform.isMacOS) {
        unawaited(Process.run('open', [path]));
      } else if (Platform.isLinux) {
        unawaited(Process.run('xdg-open', [path]));
      }
    } catch (error) {
      _showSnackBar('无法打开文件：$error');
    }
  }

  List<String> _selectedSpeciesNames() {
    return _stringListSetting(
      _settingsOrEmpty(),
      'selected_species_names',
      const <String>[],
    ).where((name) => name.trim().isNotEmpty).toList();
  }

  int _safePreviewIndex(List<DetectionItem> items) {
    if (items.isEmpty) return 0;
    if (_selectedPreviewIndex >= items.length) return items.length - 1;
    if (_selectedPreviewIndex < 0) return 0;
    return _selectedPreviewIndex;
  }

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
                              if (_selectedIndex != index) {
                                HapticFeedback.lightImpact();
                              }
                              setState(() => _selectedIndex = index);
                              if (index == 1 || index == 2) {
                                unawaited(_refreshVisibleResultsPage());
                              }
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
          _StartupMaintenanceOverlay(status: status),
        if (_softwareUpdateProgress case final progress?)
          if (!_softwareUpdateCardDismissed)
            _SoftwareUpdateProgressCard(
              progress: progress,
              onClose: _dismissSoftwareUpdateCard,
            ),
        if (_availableSoftwareUpdate case final availableUpdate?)
          if (!_softwareUpdateCardDismissed &&
              _softwareUpdateProgress == null &&
              _downloadedAppUpdate == null)
            _AvailableSoftwareUpdateCard(
              release: availableUpdate.release,
              onLater: _dismissAvailableSoftwareUpdate,
              onDownload: _startAvailableSoftwareUpdateDownload,
            ),
        if (_downloadedAppUpdate case final downloadedUpdate?)
          if (!_softwareUpdateCardDismissed && _softwareUpdateProgress == null)
            _DownloadedSoftwareUpdateCard(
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
        if (_privacyStatus?.isConsentComplete != true)
          PrivacyGateOverlay(
            status: _privacyStatus,
            loading: _privacyLoading,
            loadError: _privacyLoadError,
            onRetry: () => unawaited(_startBackendAndInitialRefresh()),
            onSave: (trainingEnabled) => widget.apiClient.savePrivacyStatus(
              trainingEnabled: trainingEnabled,
            ),
            onSaved: (status) => unawaited(_completePrivacyConsent(status)),
            onCloseApp: () => _requestCloseWindow(forceExit: true),
          ),
        if (_showClosingOverlay)
          _ClosingOverlay(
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

  Widget _buildTitleLogo({double size = 26}) {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 2),
      child: ClipOval(
        child: Image.asset(
          'assets/logo.png',
          width: size,
          height: size,
          cacheWidth: (size * MediaQuery.devicePixelRatioOf(context)).ceil(),
          fit: BoxFit.contain,
          errorBuilder: (context, error, stackTrace) {
            return Icon(
              Icons.camera_outdoor_rounded,
              size: size - 2,
              color: Theme.of(context).colorScheme.primary,
            );
          },
        ),
      ),
    );
  }

  Widget _buildTabWrapper(int tabIndex, Widget Function() builder) {
    return RetainedTab(
      active: _selectedIndex == tabIndex,
      preload: tabIndex == 3,
      refreshKey: tabIndex == 3
          ? (
              _settings,
              _closeBehavior,
              _autoGroupInferredBurstSize,
              _backendReady,
              _backendStartupGeneration,
            )
          : null,
      builder: (_) => builder(),
    );
  }

  void _updateStartModelSelection(
    String? value, {
    required bool classification,
  }) {
    final normalizedValue = value ?? '';
    setState(() {
      if (classification) {
        _selectedClassificationModelPath = normalizedValue;
      } else {
        final current = _settings;
        _selectedModelPath = preferredDetectionModelPath(
          settings: current,
          currentPath: normalizedValue,
          requestedMode: modelAccelerationModeFromSettings(current),
        );
      }
      _videoMode = _effectiveVideoMode();
      final current = _settings;
      if (current != null) {
        final nextSettings = Map<String, dynamic>.from(current.settings)
          ..['selected_model'] = _selectedModelPath ?? ''
          ..['selected_classification_model'] =
              _selectedClassificationModelPath ?? ''
          ..['video_mode'] = _effectiveVideoMode();
        _settings = current.copyWith(
          settings: nextSettings,
          selectedModel: _selectedModelPath ?? '',
          selectedClassificationModel: _selectedClassificationModelPath ?? '',
        );
      }
      _startSettingsRevision += 1;
    });
    _scheduleStartSettingsSave();
  }

  void _scheduleStartSettingsSave() {
    _startSettingsSaveTimer?.cancel();
    _quickMarkSaveTimer?.cancel();
    if (_pendingQuickMarkPatch != null) {
      unawaited(_flushQuickMarkSettingsSave());
    }
    _startSettingsSaveTimer = Timer(
      const Duration(milliseconds: 300),
      () => unawaited(_persistStartSettings()),
    );
  }

  void _updateStartFp16(bool value) {
    final current = _settings;
    if (current == null ||
        value == _useFp16 ||
        _modelAccelerationPreview().tensorRtActive) {
      return;
    }
    setState(() {
      _useFp16 = value;
      _settings = current.copyWith(
        settings: {...current.settings, 'use_fp16': value},
      );
      _startSettingsRevision++;
    });
    unawaited(_persistStartSettings());
  }

  void _updateStartVideoMode(String value) {
    final current = _settings;
    setState(() {
      _videoMode = normalizeVideoProcessingMode(value);
      _videoMode = _effectiveVideoMode();
      if (current != null) {
        _settings = current.copyWith(
          settings: {
            ...current.settings,
            'video_mode': _videoMode,
            'vid_stride': _videoStride(),
          },
        );
      }
      _startSettingsRevision++;
    });
    _scheduleStartSettingsSave();
  }

  void _updateStartVidStride(int value) {
    final current = _settings;
    setState(() {
      _vidStride = value.clamp(1, 120).toInt();
      if (current != null) {
        _settings = current.copyWith(
          settings: {...current.settings, 'vid_stride': _videoStride()},
        );
      }
      _startSettingsRevision++;
    });
    _scheduleStartSettingsSave();
  }

  Future<void> _persistStartSettings() {
    _startSettingsSaveTimer?.cancel();
    _quickMarkSaveTimer?.cancel();
    if (_pendingQuickMarkPatch != null) {
      unawaited(_flushQuickMarkSettingsSave());
    }
    _startSettingsSaveTimer = null;
    return _startSettingsWrite ??= _writeStartSettings().whenComplete(
      () => _startSettingsWrite = null,
    );
  }

  Future<void> _writeStartSettings() async {
    int saveRevision;
    do {
      final quickRevision = _quickMarkSaveRevision;
      final snapshot = _settings;
      if (snapshot == null) return;
      saveRevision = _startSettingsRevision;
      try {
        final saved = await _enqueueSettingsWrite(() {
          final current = _settings;
          if (current == null) {
            return Future<NeriSettings>.value(snapshot);
          }
          final detectionModel = _selectedModelPath ?? '';
          final classificationModel = _selectedClassificationModelPath ?? '';
          final nextSettings = Map<String, dynamic>.from(current.settings)
            // Only Detection Settings owns the backend preference. A delayed
            // start-page save must not send an older value back to the server.
            ..remove(modelAccelerationSettingKey)
            ..['selected_model'] = detectionModel
            ..['selected_classification_model'] = classificationModel
            ..['video_mode'] = _effectiveVideoMode()
            ..['vid_stride'] = _videoStride()
            ..['use_fp16'] = _useFp16;
          return widget.apiClient.saveSettings(nextSettings);
        });
        if (!mounted) return;
        setState(() {
          if (saveRevision == _startSettingsRevision &&
              quickRevision == _quickMarkSaveRevision) {
            final selectedModelPath = preferredDetectionModelPath(
              settings: saved,
              currentPath: _selectedModelPath,
              requestedMode: modelAccelerationModeFromSettings(saved),
            );
            _selectedModelPath = selectedModelPath;
            _settings = _withDetectionModelSelection(saved, selectedModelPath);
            _videoMode = _effectiveVideoMode();
            return;
          }
          final latestSettings = Map<String, dynamic>.from(saved.settings)
            ..['selected_model'] = _selectedModelPath ?? ''
            ..['selected_classification_model'] =
                _selectedClassificationModelPath ?? ''
            ..['video_mode'] = _effectiveVideoMode()
            ..['vid_stride'] = _videoStride()
            ..['use_fp16'] = _useFp16;
          _settings = saved.copyWith(
            settings: latestSettings,
            selectedModel: _selectedModelPath ?? '',
            selectedClassificationModel: _selectedClassificationModelPath ?? '',
          );
        });
      } catch (error) {
        if (mounted && saveRevision == _startSettingsRevision) {
          _showSnackBar('保存开始页设置失败：$error');
        }
      }
    } while (mounted && saveRevision != _startSettingsRevision);
  }

  Widget _buildStartScreen() {
    return StartScreen(
      guideTargets: _guideTargets,
      settings: _settings,
      inputController: _inputController,
      selectedModelPath: _selectedModelPath,
      onModelChanged: (value) =>
          _updateStartModelSelection(value, classification: false),
      selectedClassificationModelPath: _selectedClassificationModelPath,
      onClassificationModelChanged: (value) =>
          _updateStartModelSelection(value, classification: true),
      videoMode: _effectiveVideoMode(),
      onVideoModeChanged: _updateStartVideoMode,
      vidStride: _vidStride,
      onVidStrideChanged: _updateStartVidStride,
      useFp16: _effectiveUseFp16(),
      onUseFp16Changed: _updateStartFp16,
      confidence: _confidence,
      onConfidenceChanged: (value) => setState(() => _confidence = value),
      iou: _iou,
      onIouChanged: (value) => setState(() => _iou = value),
      submitting: _submitting,
      onCreateJob: _createJob,
      onCancelJob: _cancelJob,
      onResumeJob: _resumeJob,
      onDeleteJob: _deleteJob,
      onClearJobs: _clearJobs,
      pendingStartJobIds: _pendingStartJobBaselines.keys.toSet(),
      pendingStopJobIds: _pendingStopJobIds,
      onJobExpansionChanged: _onJobExpansionChanged,
      onRetryJobDetails: (job) => unawaited(_loadJobDetails(job)),
      loadingJobDetailIds: _loadingJobDetailIds,
      failedJobDetailIds: _failedJobDetailIds,
      jobs: _jobs,
    );
  }

  Future<void> _manageCameraMemory() async {
    final directories =
        _previewItems
            .map((item) => File(item.path).parent.path)
            .toSet()
            .toList()
          ..sort();
    if (directories.isEmpty) {
      _showSnackBar('请先在开始页选择并加载媒体目录');
      return;
    }
    final camera = directories.length == 1
        ? directories.first
        : await showDialog<String>(
            context: context,
            builder: (context) => AlertDialog(
              title: const Text('选择机位目录'),
              content: SizedBox(
                width: 500,
                height: 340,
                child: ListView.builder(
                  itemCount: directories.length,
                  itemBuilder: (context, index) => ListTile(
                    leading: const Icon(Icons.folder_outlined),
                    title: Text(directories[index]),
                    onTap: () => Navigator.pop(context, directories[index]),
                  ),
                ),
              ),
              actions: [
                TextButton(
                  onPressed: () => Navigator.pop(context),
                  child: const Text('取消'),
                ),
              ],
            ),
          );
    if (camera == null || !mounted) return;
    try {
      final data = await widget.apiClient.falsePositiveRequest('settings', {
        'camera_path': camera,
      });
      if (!mounted) return;
      final next = await showFalsePositiveSettings(
        context,
        settings: data['settings'] as Map<String, dynamic>,
        rules: (data['rules'] as List).cast<Map<String, dynamic>>(),
        cameraPath: camera,
      );
      if (next == null || !mounted) return;
      final settings = Map<String, dynamic>.of(next);
      final forget = settings.remove('forget_rule_ids');
      await widget.apiClient.falsePositiveRequest('settings', {
        'camera_path': camera,
        'settings': settings,
        'forget_rule_ids': forget ?? [],
      });
      if (!mounted) return;
      _showSnackBar('已更新机位误检记忆');
      await _refreshPreviewItems(force: true);
    } catch (error) {
      if (mounted) _showSnackBar('机位误检记忆设置失败：$error');
    }
  }

  Widget _buildSettingsScreen() {
    return SettingsScreen(
      key: _settingsKey,
      isActive: _selectedIndex == 3,
      backendReady: _backendReady,
      backendGeneration: _backendStartupGeneration,
      settings: _settings,
      autoGroupInferredBurstSize: _autoGroupInferredBurstSize,
      apiClient: widget.apiClient,
      themeNotifier: widget.themeNotifier,
      onUpdateTheme: _updateTheme,
      closeBehavior: _closeBehavior,
      onCloseBehaviorChanged: (behavior) =>
          unawaited(_updateCloseBehaviorFromSettings(behavior)),
      onSaveSettings: _saveAdvancedSettings,
      onCheckForUpdates:
          ({required String channel, required String downloadSource}) =>
              _checkForSoftwareUpdate(
                manual: true,
                channel: channel,
                downloadSource: downloadSource,
              ),
      onShowMessage: _showSnackBar,
      onOpenDinoCandidateValidation: _openDinoCandidateValidation,
      onManageCameraMemory: _manageCameraMemory,
      onOpenGuide:
          !_guideOpen &&
              !_loading &&
              _settings != null &&
              _privacyStatus?.isConsentComplete == true
          ? _openGuide
          : null,
    );
  }

  String _validationPathKey(String path) {
    final normalized = path.trim().replaceAll('\\', '/');
    return Platform.isWindows ? normalized.toLowerCase() : normalized;
  }

  void _openDinoCandidateValidation(Set<String> sourcePaths) {
    final normalized = sourcePaths
        .map(_validationPathKey)
        .where((path) => path.isNotEmpty)
        .toSet();
    if (!mounted) return;
    setState(() {
      _dinoValidationPaths = normalized;
      _dinoValidationRequestedCount = normalized.length;
      _selectedIndex = 2;
    });
    unawaited(_refreshVisibleResultsPage());
  }

  void _clearDinoCandidateValidation() {
    if (!mounted) return;
    setState(() {
      _dinoValidationPaths = <String>{};
      _dinoValidationRequestedCount = 0;
    });
  }

  void _restoreBrowseDirectory(String root) {
    if (!mounted ||
        _closeFlowBlocksBackendStartup ||
        _inputController.text.trim() != root ||
        _pendingBrowseDirectoryRoot != root) {
      return;
    }
    final saved = _pendingBrowseDirectory;
    final path = _directoryScope.directories.contains(saved) ? saved : null;
    if (_directoryScope.selected != path) _previewWork.changeScope();
    _applyDirectorySelection(path);
    if (path != null && (_previewLoading || _previewLoadedScopePath != root)) {
      unawaited(_refreshPreviewItems(force: true));
    } else if (path != null && _deferredMemory) {
      _previewWork.startMemory(path, _directoryScope.items);
    }
  }

  void _applyDirectorySelection(String? path) {
    _pendingBrowseDirectoryRoot = null;
    _pendingBrowseDirectory = null;
    setState(() {
      _directoryScope.select(path);
      _selectedPreviewIndex = 0;
      _previewContentVersion++;
    });
    unawaited(_saveBrowseDirectory(_inputController.text.trim(), path));
    if (_directoryScope.items.isNotEmpty) {
      unawaited(_loadPreviewMetadata(_directoryScope.items.first));
    }
  }

  Future<void> _selectBrowseDirectory(String? path) async {
    if (!mounted || _directorySwitching || _directoryScope.selected == path) {
      return;
    }
    final root = _inputController.text.trim();
    final messenger = ScaffoldMessenger.maybeOf(context);
    _snackBarCloseTimer?.cancel();
    _previewWork.changeScope();
    _previewRefreshRequestId++;
    setState(() => _directorySwitching = true);
    messenger?.clearSnackBars();
    messenger?.removeCurrentSnackBar();
    final notice = messenger?.showSnackBar(
      SnackBar(
        content: Text(path == null ? '正在加载全部目录…' : '正在加载目录…'),
        duration: Duration(days: 1),
        dismissDirection: DismissDirection.none,
        action: SnackBarAction(
          label: '关闭',
          onPressed: messenger.hideCurrentSnackBar,
        ),
      ),
    );
    var noticeClosed = false;
    unawaited(notice?.closed.then((_) => noticeClosed = true));
    try {
      // Paint the loading state and finish the Snackbar entrance before the
      // directory contents change. Large validation preparation yields frames.
      await WidgetsBinding.instance.endOfFrame;
      await Future<void>.delayed(const Duration(milliseconds: 250));
      if (!mounted ||
          _closeFlowBlocksBackendStartup ||
          root != _inputController.text.trim()) {
        return;
      }
      // A metadata response can replace the source while filtering. Retry on
      // the new snapshot rather than silently losing the requested selection.
      while (!await _directoryScope.selectAsync(path)) {
        if (!mounted ||
            _closeFlowBlocksBackendStartup ||
            root != _inputController.text.trim())
          return;
        if (path != null && !_directoryScope.directories.contains(path)) return;
      }
      if (!mounted ||
          _closeFlowBlocksBackendStartup ||
          root != _inputController.text.trim())
        return;
      _applyDirectorySelection(path);
      if (_previewLoading || _previewLoadedScopePath != root) {
        final refresh = _refreshPreviewItems(force: true);
        if (path == null) {
          // Cached child items can render before the root scan is complete.
          // Keep feedback until the full snapshot arrives and is prepared.
          await refresh;
        } else {
          // Keep child selection usable independently of the background root.
          unawaited(refresh);
        }
      } else if (_deferredMemory) {
        _previewWork.startMemory(path ?? root, _directoryScope.items);
      }
      if (!mounted ||
          _closeFlowBlocksBackendStartup ||
          root != _inputController.text.trim()) {
        return;
      }
      // Let the validation screen start its cancellable preparation, then
      // retain feedback until the latest directory has been painted.
      await WidgetsBinding.instance.endOfFrame;
      if (_selectedIndex == 2) {
        await _validationScreenKey.currentState?.waitUntilReady();
      }
      if (!mounted) return;
      await WidgetsBinding.instance.endOfFrame;
    } catch (_) {
      _showSnackBar('目录加载失败，请重试');
    } finally {
      if (mounted) setState(() => _directorySwitching = false);
      if (messenger?.mounted == true && !noticeClosed) notice?.close();
    }
  }

  Widget _buildResultsToolbar() {
    final controls = Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        if (_directoryScope.directories.isNotEmpty) ...[
          const SizedBox(width: 16),
          Flexible(
            child: LayoutBuilder(
              builder: (context, constraints) =>
                  _buildDirectorySelector(compact: constraints.maxWidth < 152),
            ),
          ),
        ],
        if (_selectedIndex == 2) ...[
          const SizedBox(width: 8),
          ValidationGroupMenu(
            view: _validationGroupView,
            availableTargets: _availableGroupTargets,
            onChanged:
                _guideOpen ||
                    _validationBusy ||
                    _previewDetecting ||
                    _directorySwitching
                ? null
                : _changeValidationGroupView,
          ),
        ],
      ],
    );
    return LayoutBuilder(
      builder: (context, bounds) {
        // Reserve just the compact indicator, even between progress updates.
        // Short directory names leave the rest of the row for the full label.
        final controlWidth =
            (bounds.maxWidth - PreviewProgressStrip.compactWidth).clamp(
              0.0,
              bounds.maxWidth,
            );
        return Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: [
            ConstrainedBox(
              constraints: BoxConstraints(maxWidth: controlWidth),
              child: controls,
            ),
            Flexible(
              child: PreviewProgressStrip(progress: _previewWork.progress),
            ),
          ],
        );
      },
    );
  }

  Widget _buildDirectorySelector({required bool compact}) {
    final label = _directoryScope.selected == null
        ? '全部目录'
        : _directoryScope.label(_directoryScope.selected!);
    final enabled =
        !_guideOpen &&
        !_validationBusy &&
        !_previewDetecting &&
        !_directorySwitching;
    final mediaQuery = MediaQuery.of(context);
    // Leave room below the AppBar so long menus scroll instead of covering it.
    final maxMenuHeight =
        (mediaQuery.size.height -
                mediaQuery.padding.vertical -
                mediaQuery.viewInsets.vertical -
                kToolbarHeight -
                24)
            .clamp(0.0, 480.0);
    final options = [
      const AppMenuOption(value: '', label: '全部目录'),
      for (final path in _directoryScope.directories)
        AppMenuOption(value: path, label: _directoryScope.label(path)),
    ];
    void toggle(MenuController controller) =>
        controller.isOpen ? controller.close() : controller.open();
    const key = ValueKey('directory-scope-selector');
    return MenuAnchor(
      alignmentOffset: const Offset(0, 8),
      style: appDropdownMenuStyle(context).copyWith(
        alignment: AlignmentDirectional.bottomStart,
        maximumSize: WidgetStatePropertyAll(
          Size(double.infinity, maxMenuHeight),
        ),
      ),
      menuChildren: [
        for (final option in options)
          MenuItemButton(
            style: appMenuItemStyle(
              context,
              selected: option.value == (_directoryScope.selected ?? ''),
            ),
            leadingIcon: option.value == (_directoryScope.selected ?? '')
                ? const Icon(Icons.check_rounded)
                : const SizedBox(width: 24),
            onPressed: enabled
                ? () => unawaited(
                    _selectBrowseDirectory(
                      option.value.isEmpty ? null : option.value,
                    ),
                  )
                : null,
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 360),
              child: Text(option.label, overflow: TextOverflow.ellipsis),
            ),
          ),
      ],
      builder: (context, controller, child) => Tooltip(
        message: compact ? '切换浏览目录 · $label' : '切换浏览目录（包含子目录）',
        child: compact
            ? IconButton.filledTonal(
                key: key,
                onPressed: enabled ? () => toggle(controller) : null,
                icon: const Icon(Icons.folder_outlined, size: 20),
              )
            : ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 300),
                child: FilledButton.tonal(
                  key: key,
                  onPressed: enabled ? () => toggle(controller) : null,
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      const Icon(Icons.folder_outlined, size: 20),
                      const SizedBox(width: 8),
                      Flexible(
                        child: Text(label, overflow: TextOverflow.ellipsis),
                      ),
                      const SizedBox(width: 4),
                      const Icon(Icons.arrow_drop_down_rounded),
                    ],
                  ),
                ),
              ),
      ),
    );
  }

  Widget _buildPreviewPage() {
    final inputPath = _inputController.text.trim();
    final items = inputPath.isEmpty
        ? _sortMediaItemsForDisplay(_jobs.expand((job) => job.results).toList())
        : _directoryScope.items;
    final selectedIndex = _safePreviewIndex(items);
    final selectedItem = items.isEmpty ? null : items[selectedIndex];

    return PreviewScreen(
      inputPath: _directoryScope.inputPath,
      items: items,
      selectedIndex: selectedIndex,
      selectedItem: selectedItem,
      speciesTypes: _settings?.speciesTypes ?? const <String, String>{},
      useCombinedConfidence:
          _selectedModelPath?.trim().isNotEmpty == true &&
          _selectedClassificationModelPath?.trim().isNotEmpty == true,
      showDetections: _previewShowDetections,
      onShowDetectionsChanged: (value) =>
          setState(() => _previewShowDetections = value),
      selectedSpeciesFilter: _previewSpeciesFilter,
      onSpeciesFilterChanged: (value) =>
          setState(() => _previewSpeciesFilter = value),
      confidenceThreshold: _previewConfidenceThreshold,
      onConfidenceThresholdChanged: (value) => setState(
        () => _previewConfidenceSettings[_previewSpeciesFilter] = value,
      ),
      detecting: _previewDetecting,
      loading: _previewLoading,
      onDetectCurrentImage: _detectCurrentPreviewImage,
      onSelected: (index, item) {
        setState(() => _selectedPreviewIndex = index);
        unawaited(_loadPreviewMetadata(item));
      },
      onLoadMetadata: _loadPreviewMetadata,
      onRefresh: () => _refreshPreviewItems(force: true),
      onOpenExternal: _openFileWithSystem,
    );
  }

  void _changeValidationGroupView(ValidationGroupView view) {
    if (_validationGroupView != view) {
      setState(() => _validationGroupView = view);
    }
  }

  Widget _buildValidationPage() {
    final inputPath = _directoryScope.inputPath;
    final hasDinoFilter = _dinoValidationPaths.isNotEmpty;
    final items = _validationItemsCache.itemsFor(
      _directoryScope.items,
      inputPath,
      _dinoValidationPaths,
      alreadyScoped: true,
    );
    final settings = _settingsOrEmpty();
    final quickMarkSpecies = _stringListSetting(
      settings,
      'quick_mark_list',
      const <String>[],
    );

    final validationScreen = SpeciesValidationScreen(
      key: _validationScreenKey,
      groupView: _validationGroupView,
      onTargetsChanged: (targets) => _availableGroupTargets.value = targets,
      onShowAllGroups: () => _changeValidationGroupView((
        status: GroupValidationStatus.all,
        order: _validationGroupView.order,
        targets: const ValidationTargets(),
      )),
      interactionBlocked: _directorySwitching,
      apiClient: widget.apiClient,
      inputPath: inputPath,
      rootInputPath: _inputController.text.trim(),
      rootItems: _previewItems,
      exportFormatMode: normalizeExportFormatMode(
        _stringSetting(settings, 'export_format_mode', 'csv'),
      ),
      classificationModelPath: _selectedDinoValidationModelPath(),
      detectionConfidence: _doubleSetting(settings, 'confidence', 0.25),
      videoMode: _effectiveVideoMode(),
      items: items,
      loading: _previewLoading,
      refreshVersion: _previewContentVersion,
      speciesTypes: _settings?.speciesTypes ?? const <String, String>{},
      useCombinedConfidence:
          _selectedModelPath?.trim().isNotEmpty == true &&
          _selectedClassificationModelPath?.trim().isNotEmpty == true,
      minFrameRatio: _doubleSetting(
        settings,
        'min_frame_ratio',
        0.0,
      ).clamp(0.0, 1.0).toDouble(),
      autoGroup: _boolSetting(settings, 'auto_group', true),
      collapseGroups: _boolSetting(settings, 'collapse_groups', true),
      autoGroupDetectBurst: _boolSetting(
        settings,
        'auto_group_detect_burst',
        true,
      ),
      autoGroupBurstSize: _intSetting(settings, 'auto_group_burst_size', 3),
      autoGroupGapSeconds: _intSetting(settings, 'auto_group_gap_seconds', 30),
      autoSortQuickMarks: _boolSetting(settings, 'auto_sort', false),
      undoSteps: _intSetting(
        settings,
        'undo_steps',
        200,
      ).clamp(10, 200).toInt(),
      quickMarkSpecies: quickMarkSpecies,
      quickMarkRecentHistory: _stringListSetting(
        settings,
        'quick_mark_recent_history',
        const <String>[],
      ),
      quickMarkUsageCounts: _intMapSetting(settings, 'quick_mark_usage_counts'),
      quantityButtons: _stringListSetting(
        settings,
        'quantity_buttons',
        validationQuantityButtons,
      ),
      exportColumns: _stringListSetting(
        settings,
        'export_columns',
        validationExportColumns,
      ),
      favoritePhotoPaths: _stringListSetting(
        settings,
        'favorite_photo_paths',
        const <String>[],
      ),
      favoritePhotoExportMode: _favoritePhotoExportMode(settings),
      emptyPhotoDeleteMode: _emptyPhotoDeleteMode(settings),
      onRefresh: () => _refreshPreviewItems(force: true),
      onLoadMetadata: _loadPreviewMetadata,
      onOpenExternal: _openFileWithSystem,
      onMarkItem: _markValidationItem,
      onMarkItems: _markValidationItems,
      onItemUpdated: _handleValidationItemUpdated,
      onItemsUpdated: _handleValidationItemsUpdated,
      onRefreshChangedPaths: _refreshValidationChangedPaths,
      onQuickMarkUsed: _recordQuickMarkUsage,
      onQuickMarkReverted: _revertQuickMarkUsage,
      onRedetectItems: _redetectValidationItems,
      onFavoritePhotoPathsChanged: _updateFavoritePhotoPaths,
      onFavoritePhotoExportModeChanged: _updateFavoritePhotoExportMode,
      onExportFormatModeChanged: _updateExportFormatMode,
      onEmptyPhotoDeleteModeChanged: _updateEmptyPhotoDeleteMode,
      onAutoGroupInferredBurstSizeChanged:
          _handleAutoGroupInferredBurstSizeChanged,
    );
    if (!hasDinoFilter) return validationScreen;

    final requested = _dinoValidationRequestedCount;
    final missing = (requested - items.length).clamp(0, requested).toInt();
    return Column(
      children: [
        Material(
          color: Theme.of(context).colorScheme.secondaryContainer,
          child: ListTile(
            dense: true,
            leading: const Icon(Icons.filter_alt_rounded),
            title: const Text('联合模型候选验证筛选'),
            subtitle: Text(
              missing > 0
                  ? '当前显示 ${items.length}/$requested 个代表事件；$missing 个历史文件不在当前任务中。'
                  : '当前显示 ${items.length}/$requested 个代表事件。',
            ),
            trailing: TextButton.icon(
              onPressed: _clearDinoCandidateValidation,
              icon: const Icon(Icons.close_rounded),
              label: const Text('清除筛选'),
            ),
          ),
        ),
        Expanded(child: validationScreen),
      ],
    );
  }

  void _handleAutoGroupInferredBurstSizeChanged(int? value) {
    if (_autoGroupInferredBurstSize == value) return;
    if (!mounted) return;
    setState(() => _autoGroupInferredBurstSize = value);
  }

  NeriSettings _settingsOrEmpty() {
    return _settings ??
        const NeriSettings(
          appTitle: 'Neri',
          appVersion: '',
          supportedImageExtensions: <String>[],
          supportedVideoExtensions: <String>[],
          modelDirectory: 'res/Model/detect',
          classificationModelDirectory: 'res/Model/cls',
          availableModels: <ModelInfo>[],
          availableClassificationModels: <ModelInfo>[],
          speciesTypes: <String, String>{},
          settings: <String, dynamic>{},
          gpuAvailable: false,
          missingYoloDependencies: <String>[],
        );
  }
}

class _NavigationRailEntry {
  const _NavigationRailEntry({
    required this.label,
    required this.icon,
    required this.selectedIcon,
  });

  final String label;
  final IconData icon;
  final IconData selectedIcon;
}

class _StartupMaintenanceOverlay extends StatelessWidget {
  const _StartupMaintenanceOverlay({required this.status});

  final MaintenanceStatus status;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final progress = status.progress.clamp(0, 100);
    return Positioned.fill(
      top: kToolbarHeight,
      child: Stack(
        children: [
          ModalBarrier(
            dismissible: false,
            color: scheme.scrim.withValues(alpha: .42),
          ),
          Center(
            child: NeriEntrance(
              child: Dialog(
                constraints: const BoxConstraints(maxWidth: 460),
                child: SingleChildScrollView(
                  padding: const EdgeInsets.all(24),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      Row(
                        children: [
                          const Expanded(
                            child: NeriDialogTitle(
                              icon: Icons.construction_rounded,
                              title: '环境维护中',
                            ),
                          ),
                          const SizedBox(width: 12),
                          Text(
                            '$progress%',
                            style: Theme.of(context).textTheme.titleMedium
                                ?.copyWith(color: scheme.primary),
                          ),
                        ],
                      ),
                      const SizedBox(height: 18),
                      LinearProgressIndicator(value: progress / 100),
                      const SizedBox(height: 14),
                      Text(
                        status.message.isEmpty
                            ? '正在继续之前的依赖安装，请稍候。'
                            : status.message,
                        style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                          color: scheme.onSurfaceVariant,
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
    );
  }
}

class _AvailableSoftwareUpdate {
  const _AvailableSoftwareUpdate({
    required this.release,
    required this.installDirectory,
  });

  final AppUpdateRelease release;
  final Directory installDirectory;
}

class _SoftwareUpdateProgress {
  const _SoftwareUpdateProgress({
    required this.message,
    required this.detail,
    this.fraction,
    this.isDownloading = false,
  });

  final String message;
  final String detail;
  final double? fraction;
  final bool isDownloading;
}

class _SoftwareUpdateProgressCard extends StatelessWidget {
  const _SoftwareUpdateProgressCard({
    required this.progress,
    required this.onClose,
  });

  final _SoftwareUpdateProgress progress;
  final VoidCallback onClose;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    return NotificationCard(
      child: Card(
        color: scheme.surfaceContainerHigh,
        shadowColor: scheme.shadow.withValues(alpha: .28),
        elevation: 5,
        child: SizedBox(
          width: 360,
          child: Padding(
            padding: const EdgeInsets.fromLTRB(18, 16, 14, 14),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    const NeriEmblem(Icons.download_rounded, size: 40),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Text(
                        progress.isDownloading ? '下载更新' : '软件更新',
                        style: theme.textTheme.titleSmall,
                      ),
                    ),
                    IconButton(
                      onPressed: onClose,
                      tooltip: '关闭进度卡',
                      icon: const Icon(Icons.close_rounded, size: 19),
                    ),
                  ],
                ),
                const SizedBox(height: 8),
                LinearProgressIndicator(value: progress.fraction),
                const SizedBox(height: 10),
                Text(
                  progress.message,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                ),
                const SizedBox(height: 3),
                Text(
                  progress.detail,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: scheme.onSurfaceVariant,
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class _AvailableSoftwareUpdateCard extends StatelessWidget {
  const _AvailableSoftwareUpdateCard({
    required this.release,
    required this.onLater,
    required this.onDownload,
  });

  final AppUpdateRelease release;
  final VoidCallback onLater;
  final VoidCallback onDownload;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final notes = release.notes.trim();
    return NotificationCard(
      child: Card(
        color: scheme.surfaceContainerHigh,
        shadowColor: scheme.shadow.withValues(alpha: .28),
        elevation: 5,
        child: SizedBox(
          width: 400,
          child: Padding(
            padding: const EdgeInsets.fromLTRB(20, 18, 16, 14),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const NeriEmblem(Icons.system_update_alt_rounded, size: 44),
                    const SizedBox(width: 12),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            '发现新版本 ${release.tag}',
                            style: theme.textTheme.titleSmall,
                          ),
                          const SizedBox(height: 3),
                          Text(
                            release.prerelease ? '预览版更新' : '稳定版更新',
                            style: theme.textTheme.bodySmall?.copyWith(
                              color: scheme.onSurfaceVariant,
                            ),
                          ),
                        ],
                      ),
                    ),
                    IconButton(
                      onPressed: onLater,
                      tooltip: '关闭',
                      icon: const Icon(Icons.close_rounded, size: 19),
                    ),
                  ],
                ),
                if (notes.isNotEmpty) ...[
                  const SizedBox(height: 12),
                  Text(
                    notes,
                    maxLines: 5,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodyMedium?.copyWith(
                      color: scheme.onSurfaceVariant,
                    ),
                  ),
                ],
                const SizedBox(height: 14),
                Row(
                  mainAxisAlignment: MainAxisAlignment.end,
                  children: [
                    TextButton(onPressed: onLater, child: const Text('稍后')),
                    const SizedBox(width: 8),
                    FilledButton.icon(
                      onPressed: onDownload,
                      icon: const Icon(Icons.download_rounded),
                      label: const Text('下载更新'),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class _DownloadedSoftwareUpdateCard extends StatelessWidget {
  const _DownloadedSoftwareUpdateCard({
    required this.release,
    required this.onClose,
    required this.onInstall,
  });

  final AppUpdateRelease release;
  final VoidCallback onClose;
  final VoidCallback onInstall;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    return NotificationCard(
      child: Card(
        color: scheme.surfaceContainerHigh,
        shadowColor: scheme.shadow.withValues(alpha: .28),
        elevation: 5,
        child: SizedBox(
          width: 400,
          child: Padding(
            padding: const EdgeInsets.fromLTRB(20, 18, 16, 14),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const NeriEmblem(
                      Icons.download_done_rounded,
                      size: 44,
                      emphasized: true,
                    ),
                    const SizedBox(width: 12),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            '更新已下载 ${release.tag}',
                            style: theme.textTheme.titleSmall,
                          ),
                          const SizedBox(height: 3),
                          Text(
                            release.displayName,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: theme.textTheme.bodySmall?.copyWith(
                              color: scheme.onSurfaceVariant,
                            ),
                          ),
                        ],
                      ),
                    ),
                    IconButton(
                      onPressed: onClose,
                      tooltip: '关闭',
                      icon: const Icon(Icons.close_rounded, size: 19),
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                Text(
                  '更新包已下载完成，可以稍后安装或立即重启 Neri 完成更新。',
                  style: theme.textTheme.bodyMedium?.copyWith(
                    color: scheme.onSurfaceVariant,
                  ),
                ),
                const SizedBox(height: 14),
                Row(
                  mainAxisAlignment: MainAxisAlignment.end,
                  children: [
                    TextButton(onPressed: onClose, child: const Text('稍后')),
                    const SizedBox(width: 8),
                    FilledButton.icon(
                      onPressed: onInstall,
                      icon: const Icon(Icons.restart_alt_rounded),
                      label: const Text('重启并更新'),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class _ClosingOverlay extends StatelessWidget {
  const _ClosingOverlay({
    required this.phase,
    required this.selectedAction,
    required this.dontAskAgain,
    required this.selectionSaving,
    required this.onActionChanged,
    required this.onDontAskAgainChanged,
    required this.onDismiss,
    required this.onCancel,
    required this.onConfirm,
  });

  final _CloseDialogPhase phase;
  final _CloseAction selectedAction;
  final bool dontAskAgain;
  final bool selectionSaving;
  final ValueChanged<_CloseAction> onActionChanged;
  final ValueChanged<bool> onDontAskAgainChanged;
  final VoidCallback onDismiss;
  final VoidCallback onCancel;
  final VoidCallback onConfirm;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final title = switch (phase) {
      _CloseDialogPhase.choosing => '关闭主窗口？',
      _CloseDialogPhase.shuttingDown => '正在退出主程序',
      _CloseDialogPhase.restoring => '正在恢复',
    };
    final message = switch (phase) {
      _CloseDialogPhase.choosing => '请选择关闭主窗口后的操作。',
      _CloseDialogPhase.shuttingDown => '正在关闭 Python 后端，关闭完成后将自动退出主程序。',
      _CloseDialogPhase.restoring => '正在重新启动 Python 后端，请稍候。',
    };

    final choosing = phase == _CloseDialogPhase.choosing;
    final dismissible = choosing && !selectionSaving;
    return Positioned.fill(
      child: Stack(
        children: [
          ModalBarrier(
            dismissible: dismissible,
            onDismiss: dismissible ? onDismiss : null,
            color: scheme.scrim.withValues(alpha: .42),
          ),
          Center(
            child: NeriEntrance(
              initialScale: .97,
              child: Dialog(
                constraints: const BoxConstraints(maxWidth: 462),
                child: RoundedScrollViewport.singleChild(
                  inset: const EdgeInsets.fromLTRB(24, 22, 24, 20),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      Row(
                        children: [
                          Expanded(
                            child: NeriDialogTitle(
                              title: title,
                              icon: choosing
                                  ? Icons.power_settings_new_rounded
                                  : Icons.sync_rounded,
                            ),
                          ),
                          if (choosing)
                            IconButton(
                              tooltip: '关闭',
                              onPressed: dismissible ? onDismiss : null,
                              icon: const Icon(Icons.close_rounded, size: 20),
                            ),
                        ],
                      ),
                      const SizedBox(height: 16),
                      Text(
                        message,
                        style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                          color: scheme.onSurfaceVariant,
                        ),
                      ),
                      const SizedBox(height: 16),
                      if (choosing) ...[
                        RadioGroup<_CloseAction>(
                          groupValue: selectedAction,
                          onChanged: (value) {
                            if (!selectionSaving && value != null) {
                              onActionChanged(value);
                            }
                          },
                          child: Column(
                            children: [
                              for (final (action, icon, label, hint) in const [
                                (
                                  _CloseAction.hideToTray,
                                  Icons.picture_in_picture_alt_rounded,
                                  '隐藏到任务托盘',
                                  '主程序和 Python 后端继续在后台运行',
                                ),
                                (
                                  _CloseAction.exit,
                                  Icons.logout_rounded,
                                  '退出主程序',
                                  '关闭 Python 后端并退出 Neri',
                                ),
                              ])
                                Padding(
                                  padding: const EdgeInsets.only(bottom: 5),
                                  child: Material(
                                    color: selectedAction == action
                                        ? scheme.secondaryContainer
                                        : scheme.surface,
                                    borderRadius: BorderRadius.circular(
                                      selectedAction == action ? 24 : 16,
                                    ),
                                    clipBehavior: Clip.antiAlias,
                                    child: RadioListTile<_CloseAction>(
                                      controlAffinity:
                                          ListTileControlAffinity.trailing,
                                      contentPadding:
                                          const EdgeInsets.symmetric(
                                            horizontal: 14,
                                            vertical: 5,
                                          ),
                                      secondary: Icon(
                                        icon,
                                        color: scheme.onSurface,
                                      ),
                                      value: action,
                                      enabled: !selectionSaving,
                                      title: Text(label),
                                      subtitle: Text(hint),
                                    ),
                                  ),
                                ),
                            ],
                          ),
                        ),
                        const SizedBox(height: 8),
                        Row(
                          children: [
                            Expanded(
                              child: CheckboxListTile(
                                dense: true,
                                contentPadding: EdgeInsets.zero,
                                controlAffinity:
                                    ListTileControlAffinity.leading,
                                value: dontAskAgain,
                                onChanged: selectionSaving
                                    ? null
                                    : (value) =>
                                          onDontAskAgainChanged(value ?? false),
                                title: const Text('不再提醒'),
                                subtitle: const Text('以后自动执行本次选择'),
                              ),
                            ),
                            const SizedBox(width: 12),
                            FilledButton(
                              onPressed: selectionSaving ? null : onConfirm,
                              child: selectionSaving
                                  ? SizedBox.square(
                                      dimension: 18,
                                      child: CircularProgressIndicator(
                                        color: scheme.onPrimary,
                                        strokeWidth: 2,
                                      ),
                                    )
                                  : const Text('确认'),
                            ),
                          ],
                        ),
                      ] else ...[
                        const LinearProgressIndicator(),
                        if (phase == _CloseDialogPhase.shuttingDown)
                          Padding(
                            padding: const EdgeInsets.only(top: 16),
                            child: Align(
                              alignment: Alignment.centerRight,
                              child: TextButton(
                                onPressed: onCancel,
                                child: const Text('取消'),
                              ),
                            ),
                          ),
                      ],
                    ],
                  ),
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}

// Kept for the legacy rail implementation below; the active sidebar uses a
// fixed native NavigationRail to avoid Windows accessibility-tree churn.
class _NavigationToggleButton extends StatelessWidget {
  const _NavigationToggleButton({
    required this.expanded,
    required this.onPressed,
  });

  final bool expanded;
  final VoidCallback onPressed;

  @override
  Widget build(BuildContext context) {
    return IconButton(
      tooltip: expanded ? '收起侧边栏' : '展开侧边栏',
      onPressed: onPressed,
      icon: Icon(expanded ? Icons.menu_open_rounded : Icons.menu_rounded),
    );
  }
}

class _NativeNavigationRail extends StatelessWidget {
  const _NativeNavigationRail({
    required this.guideTargets,
    required this.selectedIndex,
    required this.entries,
    required this.onDestinationSelected,
  });

  final int selectedIndex;
  final OnboardingTargets guideTargets;
  final List<_NavigationRailEntry> entries;
  final ValueChanged<int> onDestinationSelected;

  // Include the former rail/content gutter so destinations are centered in
  // the entire visible sidebar while the content boundary stays in place.
  static const _width = 88.0;

  @override
  Widget build(BuildContext context) {
    // Keep the native, fixed rail and its stable Windows semantics tree.
    return NavigationRail(
      backgroundColor: Colors.transparent,
      labelType: NavigationRailLabelType.all,
      minWidth: _width,
      selectedIndex: selectedIndex,
      groupAlignment: -1,
      scrollable: true,
      leading: const SizedBox(height: 16),
      useIndicator: true,
      onDestinationSelected: onDestinationSelected,
      destinations: [
        for (final (index, entry) in entries.indexed)
          NavigationRailDestination(
            icon: Icon(entry.icon),
            selectedIcon: NeriEntrance(
              key: ValueKey(selectedIndex == index),
              initialScale: .78,
              offset: 0,
              child: Icon(entry.selectedIcon),
            ),
            label: Padding(
              padding: const EdgeInsets.only(top: 2, bottom: 6),
              child: Text(
                entry.label,
                key: switch (entry.label) {
                  '预览' => guideTargets.preview,
                  '校验' => guideTargets.validation,
                  _ => null,
                },
              ),
            ),
          ),
      ],
    );
  }
}

// ignore: unused_element
class _ModalNavigationRail extends StatelessWidget {
  const _ModalNavigationRail({
    required this.expanded,
    required this.selectedIndex,
    required this.entries,
    required this.onToggleExpanded,
    required this.onDestinationSelected,
    required this.child,
  });

  final bool expanded;
  final int selectedIndex;
  final List<_NavigationRailEntry> entries;
  final VoidCallback onToggleExpanded;
  final ValueChanged<int> onDestinationSelected;
  final Widget child;

  static const _collapsedWidth = 88.0;
  static const _expandedWidth = 220.0;

  @override
  Widget build(BuildContext context) {
    final colorScheme = Theme.of(context).colorScheme;

    return Stack(
      children: [
        // 1. 底层页面内容
        Row(
          children: [
            const SizedBox(width: _collapsedWidth),
            Expanded(child: child),
          ],
        ),

        // 2. 遮罩层 (Scrim)
        Positioned.fill(
          left: _collapsedWidth,
          child: IgnorePointer(
            ignoring: !expanded,
            child: AnimatedOpacity(
              opacity: expanded ? 1.0 : 0.0,
              duration: const Duration(milliseconds: 250),
              curve: Curves.easeInOutCubic,
              child: GestureDetector(
                onTap: onToggleExpanded,
                child: ColoredBox(
                  color: colorScheme.scrim.withValues(alpha: 0.32),
                ),
              ),
            ),
          ),
        ),

        // 3. 原生 NavigationRail 侧边栏
        Positioned(
          left: 0,
          top: 0,
          bottom: 0,
          // 💡 关键修改 1：使用 Material 替代 AnimatedPhysicalModel
          // Material 原生支持阴影和形状的隐式动画，能完美实现平滑的右侧圆角过渡
          child: Material(
            animationDuration: const Duration(milliseconds: 250),
            elevation: expanded ? 8.0 : 0.0,
            color: colorScheme.surfaceContainerLowest,
            shadowColor: colorScheme.shadow.withValues(alpha: 0.4),
            // 💡 关键修改 2：展开时赋予右侧圆角，收起时恢复直角
            borderRadius: expanded
                ? const BorderRadius.horizontal(right: Radius.circular(16))
                : BorderRadius.zero,
            clipBehavior: Clip.antiAlias, // 确保点击高亮和水波纹不会溢出圆角边界
            child: _NativeNavigationRailPanel(
              extended: expanded,
              selectedIndex: selectedIndex,
              entries: entries,
              onToggleExpanded: onToggleExpanded,
              onDestinationSelected: onDestinationSelected,
            ),
          ),
        ),

        // 4. 绝对固定的 Menu 按钮
        Positioned(
          left: 0,
          top: 10,
          child: SizedBox(
            width: _collapsedWidth,
            height: 48,
            child: Align(
              alignment: Alignment.center,
              child: _NavigationToggleButton(
                expanded: expanded,
                onPressed: onToggleExpanded,
              ),
            ),
          ),
        ),
      ],
    );
  }
}

// ignore: unused_element
class _NativeNavigationRailPanel extends StatelessWidget {
  const _NativeNavigationRailPanel({
    required this.extended,
    required this.selectedIndex,
    required this.entries,
    required this.onToggleExpanded,
    required this.onDestinationSelected,
  });

  final bool extended;
  final int selectedIndex;
  final List<_NavigationRailEntry> entries;
  final VoidCallback onToggleExpanded;
  final ValueChanged<int> onDestinationSelected;

  @override
  Widget build(BuildContext context) {
    final colorScheme = Theme.of(context).colorScheme;

    return NavigationRail(
      backgroundColor: Colors.transparent,
      extended: extended,
      minWidth: _ModalNavigationRail._collapsedWidth,
      minExtendedWidth: _ModalNavigationRail._expandedWidth,
      selectedIndex: selectedIndex,
      // 💡 关键修改 3：移除了动态改变的 labelType！
      // 保持默认设置，不要强制指定 labelType。
      // 这会让 Flutter 内部的 Tween 动画自然生效：折叠时无文字，展开时文字平滑淡入，且 Indicator 平滑拉伸。
      groupAlignment: -0.95,
      useIndicator: true,
      indicatorColor: colorScheme.secondaryContainer,
      indicatorShape: const StadiumBorder(),
      selectedIconTheme: IconThemeData(
        color: colorScheme.onSecondaryContainer,
        size: 26,
      ),
      unselectedIconTheme: IconThemeData(
        color: colorScheme.onSurfaceVariant,
        size: 26,
      ),
      selectedLabelTextStyle: TextStyle(
        color: colorScheme.onSecondaryContainer,
        fontWeight: FontWeight.w700,
      ),
      unselectedLabelTextStyle: TextStyle(
        color: colorScheme.onSurfaceVariant,
        fontWeight: FontWeight.w600,
      ),
      leading: const Padding(
        padding: EdgeInsets.only(top: 10, bottom: 18),
        child: SizedBox(
          width: _ModalNavigationRail._collapsedWidth,
          height: 48,
        ),
      ),
      onDestinationSelected: onDestinationSelected,
      destinations: [
        for (final entry in entries)
          NavigationRailDestination(
            icon: Icon(entry.icon),
            selectedIcon: Icon(entry.selectedIcon),
            label: Text(entry.label),
          ),
      ],
    );
  }
}
