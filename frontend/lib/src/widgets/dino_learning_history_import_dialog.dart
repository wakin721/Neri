import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:shared_preferences/shared_preferences.dart';

import '../api_client.dart';
import 'overflow_marquee.dart';

typedef DinoHistoryDirectoryPicker =
    Future<String?> Function(String initialDirectory);

const _lastInputPathPreferenceKey = 'last_input_path';
const _dialogsChannel = MethodChannel('neri/dialogs');

class _HistoryGroup {
  const _HistoryGroup({
    required this.id,
    required this.region,
    required this.camera,
    required this.species,
    required this.count,
  });

  static _HistoryGroup? fromJson(dynamic raw) {
    if (raw is! Map) return null;
    final id = raw['id']?.toString().trim() ?? '';
    final count = _intValue(raw['count']);
    if (id.isEmpty || count <= 0) return null;
    return _HistoryGroup(
      id: id,
      region: raw['region']?.toString().trim() ?? '',
      camera: raw['camera']?.toString().trim() ?? '',
      species: raw['species']?.toString().trim() ?? '',
      count: count,
    );
  }

  final String id;
  final String region;
  final String camera;
  final String species;
  final int count;
}

class _HistoryTask {
  const _HistoryTask({
    required this.jobId,
    required this.state,
    required this.message,
    required this.scanned,
    required this.total,
    required this.processed,
    required this.imported,
    required this.duplicates,
    required this.skipped,
    required this.conflicts,
    required this.errors,
    required this.reused,
    required this.groups,
  });

  factory _HistoryTask.fromJson(
    Map<String, dynamic> json, {
    String fallbackJobId = '',
  }) {
    final rawGroups = json['groups'];
    final groups = rawGroups is List
        ? rawGroups
              .map(_HistoryGroup.fromJson)
              .whereType<_HistoryGroup>()
              .toList(growable: false)
        : const <_HistoryGroup>[];
    final rawJobId = json['job_id']?.toString().trim() ?? '';
    return _HistoryTask(
      jobId: rawJobId.isEmpty ? fallbackJobId.trim() : rawJobId,
      state: json['state']?.toString().trim().toLowerCase() ?? '',
      message: json['message']?.toString().trim() ?? '',
      scanned: _intValue(json['scanned']),
      total: _intValue(json['total']),
      processed: _intValue(json['processed']),
      imported: _intValue(json['imported']),
      duplicates: _intValue(json['duplicates']),
      skipped: _intValue(json['skipped']),
      conflicts: _intValue(json['conflicts']),
      errors: _intValue(json['errors']),
      reused: _intValue(json['reused']),
      groups: groups,
    );
  }

  final String jobId;
  final String state;
  final String message;
  final int scanned;
  final int total;
  final int processed;
  final int imported;
  final int duplicates;
  final int skipped;
  final int conflicts;
  final int errors;
  final int reused;
  final List<_HistoryGroup> groups;
}

class _RootOption {
  const _RootOption({
    required this.path,
    required this.fromServer,
    required this.isRecent,
  });

  final String path;
  final bool fromServer;
  final bool isRecent;
}

enum _HistoryJobKind { scan, import }

enum _FilterDimension { region, camera, species }

int _intValue(dynamic value) {
  if (value is num) return value.toInt();
  return int.tryParse(value?.toString().trim() ?? '') ?? 0;
}

class DinoLearningHistoryImportDialog extends StatefulWidget {
  const DinoLearningHistoryImportDialog({
    required this.apiClient,
    required this.modelPath,
    this.onLearningChanged,
    this.pollInterval = const Duration(milliseconds: 600),
    this.directoryPicker,
    this.recentInputPathLoader,
    super.key,
  });

  final NeriApiClient apiClient;
  final String modelPath;
  final Future<void> Function()? onLearningChanged;
  final Duration pollInterval;
  final DinoHistoryDirectoryPicker? directoryPicker;
  final Future<String?> Function()? recentInputPathLoader;

  @override
  State<DinoLearningHistoryImportDialog> createState() =>
      _DinoLearningHistoryImportDialogState();
}

class _DinoLearningHistoryImportDialogState
    extends State<DinoLearningHistoryImportDialog> {
  List<String> _serverRoots = const <String>[];
  final List<String> _pickedRoots = <String>[];
  final Set<String> _selectedRoots = <String>{};
  String? _recentInputPath;
  bool _loadingRoots = true;
  String? _rootsError;
  bool _pickingDirectory = false;

  _HistoryTask? _task;
  _HistoryTask? _scanTask;
  _HistoryJobKind _jobKind = _HistoryJobKind.scan;
  List<_HistoryGroup> _groups = const <_HistoryGroup>[];
  List<_HistoryGroup> _visibleGroups = const <_HistoryGroup>[];
  Map<Key, int> _visibleGroupPositions = const <Key, int>{};
  List<String> _regionOptions = const <String>[];
  List<String> _cameraOptions = const <String>[];
  List<String> _speciesOptions = const <String>[];
  final Set<String> _selectedGroups = <String>{};
  final Set<String> _regions = <String>{};
  final Set<String> _cameras = <String>{};
  final Set<String> _species = <String>{};

  Timer? _pollTimer;
  bool _polling = false;
  bool _starting = false;
  bool _cancelling = false;
  bool _importNotified = false;
  int _requestVersion = 0;
  String? _actionError;
  String? _refreshError;

  bool get _isRunning {
    final state = _task?.state;
    return state == 'scanning' || state == 'importing';
  }

  bool get _blocksPop =>
      _starting || _cancelling || _pickingDirectory || _isRunning;

  List<_RootOption> get _rootOptions {
    final options = <_RootOption>[];
    final seen = <String>{};
    final recent = _recentInputPath?.trim() ?? '';
    final recentKey = recent.isEmpty ? '' : _pathKey(recent);
    final serverKeys = _serverRoots.map(_pathKey).toSet();

    void add(String path, {required bool fromServer}) {
      final trimmed = path.trim();
      if (trimmed.isEmpty) return;
      final key = _pathKey(trimmed);
      if (!seen.add(key)) return;
      options.add(
        _RootOption(
          path: trimmed,
          fromServer: fromServer,
          isRecent: recentKey.isNotEmpty && key == recentKey,
        ),
      );
    }

    if (recent.isNotEmpty) {
      add(recent, fromServer: serverKeys.contains(recentKey));
    }
    for (final root in _serverRoots) {
      add(root, fromServer: true);
    }
    for (final root in _pickedRoots) {
      add(root, fromServer: false);
    }
    return options;
  }

  void _refreshGroupView() {
    _visibleGroups = _groups
        .where((group) {
          if (_regions.isNotEmpty && !_regions.contains(group.region)) {
            return false;
          }
          if (_cameras.isNotEmpty && !_cameras.contains(group.camera)) {
            return false;
          }
          if (_species.isNotEmpty && !_species.contains(group.species)) {
            return false;
          }
          return true;
        })
        .toList(growable: false);
    _visibleGroupPositions = {
      for (final (index, group) in _visibleGroups.indexed)
        ValueKey('dino-history-group-${group.id}'): index,
    };
    _regionOptions = _optionValues(
      (group) => group.region,
      cameras: _cameras,
      species: _species,
    );
    _cameraOptions = _optionValues(
      (group) => group.camera,
      regions: _regions,
      species: _species,
    );
    _speciesOptions = _optionValues(
      (group) => group.species,
      regions: _regions,
      cameras: _cameras,
    );
  }

  List<_HistoryGroup> get _selectedVisibleGroups {
    return _visibleGroups
        .where((group) => _selectedGroups.contains(group.id))
        .toList(growable: false);
  }

  @override
  void initState() {
    super.initState();
    unawaited(_loadRoots(showLoading: false));
    unawaited(_loadRecentInputPath());
  }

  @override
  void dispose() {
    _stopPolling();
    super.dispose();
  }

  Future<void> _loadRoots({bool showLoading = true}) async {
    if (showLoading && mounted) {
      setState(() {
        _loadingRoots = true;
        _rootsError = null;
      });
    }
    try {
      final roots = await widget.apiClient.fetchDinoLearningHistoryRoots(
        widget.modelPath,
      );
      if (!mounted) return;
      setState(() {
        _serverRoots = roots;
        _loadingRoots = false;
        _rootsError = null;
      });
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _loadingRoots = false;
        _rootsError = _formatError(error);
      });
    }
  }

  Future<void> _loadRecentInputPath() async {
    try {
      final String? path;
      if (widget.recentInputPathLoader != null) {
        path = await widget.recentInputPathLoader!();
      } else {
        final preferences = await SharedPreferences.getInstance();
        path = preferences.getString(_lastInputPathPreferenceKey);
      }
      final trimmed = path?.trim() ?? '';
      if (!mounted || trimmed.isEmpty) return;
      setState(() => _recentInputPath = trimmed);
    } catch (_) {
      // Recent input history is optional; manual directory selection still works.
    }
  }

  Future<String?> _defaultDirectoryPicker(String initialDirectory) {
    return _dialogsChannel.invokeMethod<String>(
      'chooseDirectory',
      <String, String>{'initialDirectory': initialDirectory},
    );
  }

  Future<void> _pickDirectory() async {
    if (_pickingDirectory || _starting || _cancelling) return;
    setState(() {
      _pickingDirectory = true;
      _actionError = null;
    });
    try {
      final picker = widget.directoryPicker ?? _defaultDirectoryPicker;
      final selected = await picker(_pickerInitialDirectory());
      if (!mounted || selected == null || selected.trim().isEmpty) return;
      final path = selected.trim();
      setState(() {
        String? existingPath;
        for (final option in _rootOptions) {
          if (_pathKey(option.path) == _pathKey(path)) {
            existingPath = option.path;
            break;
          }
        }
        if (existingPath == null) {
          _pickedRoots.add(path);
          _selectedRoots.add(path);
        } else {
          _selectedRoots.add(existingPath);
        }
      });
    } catch (error) {
      if (mounted) {
        setState(() => _actionError = '无法选择目录：${_formatError(error)}');
      }
    } finally {
      if (mounted) setState(() => _pickingDirectory = false);
    }
  }

  String _pickerInitialDirectory() {
    final recent = _recentInputPath?.trim() ?? '';
    if (recent.isNotEmpty) return recent;
    if (_selectedRoots.isNotEmpty) return _selectedRoots.last;
    final options = _rootOptions;
    return options.isEmpty ? '' : options.first.path;
  }

  void _toggleRoot(String path, bool selected) {
    if (_starting || _cancelling || _pickingDirectory) return;
    setState(() {
      _actionError = null;
      if (selected) {
        _selectedRoots.add(path);
      } else {
        _selectedRoots.remove(path);
      }
    });
  }

  Future<void> _startScan() async {
    final roots = _selectedRoots
        .map((path) => path.trim())
        .where((path) => path.isNotEmpty)
        .toList(growable: false);
    if (roots.isEmpty ||
        _starting ||
        _cancelling ||
        _pickingDirectory ||
        _isRunning) {
      return;
    }
    _stopPolling();
    final version = ++_requestVersion;
    setState(() {
      _starting = true;
      _jobKind = _HistoryJobKind.scan;
      _task = null;
      _scanTask = null;
      _groups = const <_HistoryGroup>[];
      _selectedGroups.clear();
      _regions.clear();
      _cameras.clear();
      _species.clear();
      _refreshGroupView();
      _actionError = null;
      _refreshError = null;
      _importNotified = false;
    });
    try {
      final data = await widget.apiClient.scanDinoLearningHistory(
        classificationModelPath: widget.modelPath,
        roots: roots,
      );
      if (!mounted || version != _requestVersion) return;
      final task = _HistoryTask.fromJson(data);
      if (task.jobId.isEmpty && !_isTerminalState(task.state)) {
        throw const FormatException('扫描任务响应缺少任务编号');
      }
      _applyTask(task, kind: _HistoryJobKind.scan);
    } catch (error) {
      if (!mounted || version != _requestVersion) return;
      setState(() {
        _starting = false;
        _actionError = '启动扫描失败：${_formatError(error)}';
      });
    }
  }

  Future<void> _startImport() async {
    final scanTask = _scanTask;
    final groups = _selectedVisibleGroups
        .map((group) => group.id)
        .toList(growable: false);
    if (scanTask == null ||
        scanTask.jobId.isEmpty ||
        groups.isEmpty ||
        _task?.state != 'ready' ||
        _starting ||
        _cancelling) {
      return;
    }
    _stopPolling();
    final version = ++_requestVersion;
    setState(() {
      _starting = true;
      _jobKind = _HistoryJobKind.import;
      _actionError = null;
      _refreshError = null;
      _importNotified = false;
    });
    try {
      final data = await widget.apiClient.importDinoLearningHistory(
        jobId: scanTask.jobId,
        groups: groups,
      );
      if (!mounted || version != _requestVersion) return;
      final task = _HistoryTask.fromJson(data, fallbackJobId: scanTask.jobId);
      if (task.jobId.isEmpty && !_isTerminalState(task.state)) {
        throw const FormatException('导入任务响应缺少任务编号');
      }
      _applyTask(task, kind: _HistoryJobKind.import);
    } catch (error) {
      if (!mounted || version != _requestVersion) return;
      setState(() {
        _starting = false;
        _actionError = '启动导入失败：${_formatError(error)}';
      });
    }
  }

  void _applyTask(_HistoryTask task, {required _HistoryJobKind kind}) {
    _stopPolling();
    setState(() {
      _task = task;
      _jobKind = kind;
      _starting = false;
      _cancelling = false;
      if (kind == _HistoryJobKind.scan && task.state == 'ready') {
        _scanTask = task;
        _groups = task.groups;
        _selectedGroups.clear();
        _regions.clear();
        _cameras.clear();
        _species.clear();
        _refreshGroupView();
      }
    });
    if (task.state == 'scanning' || task.state == 'importing') {
      _startPolling();
    } else if (kind == _HistoryJobKind.import && task.state == 'done') {
      unawaited(_notifyImported());
    }
  }

  void _startPolling() {
    final task = _task;
    final jobId = task?.jobId ?? '';
    if (jobId.isEmpty ||
        (task?.state != 'scanning' && task?.state != 'importing')) {
      return;
    }
    _pollTimer?.cancel();
    _pollTimer = Timer.periodic(widget.pollInterval, (_) {
      unawaited(_pollStatus());
    });
  }

  void _stopPolling() {
    _pollTimer?.cancel();
    _pollTimer = null;
  }

  Future<void> _pollStatus() async {
    if (_polling || !mounted) return;
    final task = _task;
    final jobId = task?.jobId ?? '';
    if (task == null ||
        jobId.isEmpty ||
        (task.state != 'scanning' && task.state != 'importing')) {
      _stopPolling();
      return;
    }
    final version = _requestVersion;
    _polling = true;
    try {
      final data = await widget.apiClient.fetchDinoLearningHistoryStatus(jobId);
      if (!mounted ||
          version != _requestVersion ||
          _task?.jobId != jobId ||
          _task?.state != task.state) {
        return;
      }
      final next = _HistoryTask.fromJson(data, fallbackJobId: jobId);
      _applyTask(next, kind: _jobKind);
    } catch (error) {
      if (!mounted || version != _requestVersion) return;
      _stopPolling();
      setState(() => _actionError = '读取进度失败：${_formatError(error)}');
    } finally {
      _polling = false;
    }
  }

  Future<void> _retryStatus() async {
    if (!_isRunning || _polling || _cancelling) return;
    setState(() => _actionError = null);
    _startPolling();
    await _pollStatus();
  }

  Future<void> _cancelJob({bool closeAfter = false}) async {
    final task = _task;
    final jobId = task?.jobId ?? '';
    if (task == null || !_isRunning || jobId.isEmpty) {
      if (closeAfter && mounted) Navigator.of(context).pop();
      return;
    }
    if (_cancelling) return;
    _stopPolling();
    final version = ++_requestVersion;
    setState(() {
      _cancelling = true;
      _actionError = null;
    });
    try {
      final data = await widget.apiClient.cancelDinoLearningHistory(jobId);
      if (!mounted || version != _requestVersion) return;
      final next = _HistoryTask.fromJson(data, fallbackJobId: jobId);
      _applyTask(next, kind: _jobKind);
      if (closeAfter && mounted && !_isRunning) {
        Navigator.of(context).pop();
      }
    } catch (error) {
      if (!mounted || version != _requestVersion) return;
      setState(() {
        _cancelling = false;
        _actionError = '取消失败：${_formatError(error)}';
      });
      if (_isRunning) _startPolling();
    }
  }

  Future<void> _notifyImported() async {
    if (_importNotified) return;
    _importNotified = true;
    final callback = widget.onLearningChanged;
    if (callback == null) return;
    try {
      await callback();
    } catch (error) {
      if (mounted) {
        setState(() => _refreshError = '学习详情刷新失败：${_formatError(error)}');
      }
    }
  }

  Future<void> _handleClose() async {
    if (_starting || _cancelling || _pickingDirectory) return;
    if (_isRunning) {
      await _cancelJob(closeAfter: true);
      return;
    }
    Navigator.of(context).pop();
  }

  void _resetToRoots() {
    if (_starting || _cancelling) return;
    _stopPolling();
    _requestVersion++;
    setState(() {
      _task = null;
      _scanTask = null;
      _groups = const <_HistoryGroup>[];
      _selectedGroups.clear();
      _regions.clear();
      _cameras.clear();
      _species.clear();
      _refreshGroupView();
      _starting = false;
      _cancelling = false;
      _importNotified = false;
      _actionError = null;
      _refreshError = null;
      _jobKind = _HistoryJobKind.scan;
    });
  }

  List<String> _optionValues(
    String Function(_HistoryGroup group) selector, {
    Set<String> regions = const <String>{},
    Set<String> cameras = const <String>{},
    Set<String> species = const <String>{},
  }) {
    final values = <String>{};
    for (final group in _groups) {
      if (regions.isNotEmpty && !regions.contains(group.region)) continue;
      if (cameras.isNotEmpty && !cameras.contains(group.camera)) continue;
      if (species.isNotEmpty && !species.contains(group.species)) continue;
      values.add(selector(group));
    }
    return values.toList()..sort((left, right) {
      final byLabel = _displayValue(left).compareTo(_displayValue(right));
      return byLabel != 0 ? byLabel : left.compareTo(right);
    });
  }

  void _reconcileLinkedFilters() {
    for (var pass = 0; pass < 12; pass++) {
      final before = _regions.length + _cameras.length + _species.length;
      _regions.retainAll(
        _optionValues(
          (group) => group.region,
          cameras: _cameras,
          species: _species,
        ).toSet(),
      );
      _cameras.retainAll(
        _optionValues(
          (group) => group.camera,
          regions: _regions,
          species: _species,
        ).toSet(),
      );
      _species.retainAll(
        _optionValues(
          (group) => group.species,
          regions: _regions,
          cameras: _cameras,
        ).toSet(),
      );
      final after = _regions.length + _cameras.length + _species.length;
      if (after == before) break;
    }
    _refreshGroupView();
    _selectedGroups.retainAll(_visibleGroups.map((group) => group.id).toSet());
  }

  void _toggleLinkedFilter(
    _FilterDimension dimension,
    String value,
    bool selected,
  ) {
    setState(() {
      final target = switch (dimension) {
        _FilterDimension.region => _regions,
        _FilterDimension.camera => _cameras,
        _FilterDimension.species => _species,
      };
      if (selected) {
        target.add(value);
      } else {
        target.remove(value);
      }
      _reconcileLinkedFilters();
    });
  }

  void _clearFilter(_FilterDimension dimension) {
    setState(() {
      switch (dimension) {
        case _FilterDimension.region:
          _regions.clear();
          break;
        case _FilterDimension.camera:
          _cameras.clear();
          break;
        case _FilterDimension.species:
          _species.clear();
          break;
      }
      _reconcileLinkedFilters();
    });
  }

  void _clearFilters() {
    setState(() {
      _regions.clear();
      _cameras.clear();
      _species.clear();
      _reconcileLinkedFilters();
    });
  }

  void _selectAllVisibleGroups() {
    final visible = _visibleGroups;
    if (visible.isEmpty) return;
    setState(() {
      _selectedGroups.addAll(visible.map((group) => group.id));
    });
  }

  void _clearSelectedGroups() {
    if (_selectedGroups.isEmpty) return;
    setState(_selectedGroups.clear);
  }

  String _stageSubtitle() {
    final task = _task;
    if (task == null) {
      return _starting ? '正在启动历史照片扫描' : '按调查区域、机位和物种筛选，自动提取特征并去重';
    }
    return switch (task.state) {
      'scanning' => '正在扫描历史校验记录',
      'ready' => '选择需要导入的区域、机位和物种组合',
      'importing' => '正在提取特征并去重导入',
      'done' => '历史样本已导入',
      'failed' => _jobKind == _HistoryJobKind.scan ? '历史扫描失败' : '历史样本导入失败',
      'cancelled' => '任务已取消',
      _ => '任务状态异常',
    };
  }

  @override
  Widget build(BuildContext context) {
    return PopScope(
      canPop: !_blocksPop,
      child: Dialog(
        insetPadding: const EdgeInsets.all(16),
        clipBehavior: Clip.antiAlias,
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 760, maxHeight: 760),
          child: Column(
            children: [
              _buildHeader(context),
              const Divider(height: 1),
              Expanded(child: _buildBody()),
              const Divider(height: 1),
              _buildFooter(),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildHeader(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    return Padding(
      padding: const EdgeInsets.fromLTRB(20, 14, 8, 12),
      child: Row(
        children: [
          Container(
            width: 38,
            height: 38,
            decoration: BoxDecoration(
              color: colors.primaryContainer,
              borderRadius: BorderRadius.circular(12),
            ),
            child: Icon(
              Icons.inventory_2_outlined,
              color: colors.onPrimaryContainer,
            ),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text('历史样本批量导入', style: theme.textTheme.titleLarge),
                const SizedBox(height: 2),
                Text(
                  _stageSubtitle(),
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: colors.onSurfaceVariant,
                  ),
                ),
              ],
            ),
          ),
          IconButton(
            key: const ValueKey('dino-history-close'),
            tooltip: _isRunning ? '取消任务并关闭' : '关闭',
            onPressed: _starting || _cancelling || _pickingDirectory
                ? null
                : _handleClose,
            icon: const Icon(Icons.close_rounded),
          ),
        ],
      ),
    );
  }

  Widget _buildBody() {
    final task = _task;
    final children = <Widget>[
      if (_actionError != null)
        _buildBanner(
          key: const ValueKey('dino-history-error'),
          message: _actionError!,
          isError: true,
          actionLabel: _isRunning ? '重试刷新' : null,
          onAction: _isRunning ? _retryStatus : null,
        ),
      if (_refreshError != null)
        _buildBanner(
          key: const ValueKey('dino-history-refresh-error'),
          message: _refreshError!,
          isError: false,
        ),
    ];
    if (task == null) {
      children.add(_buildRootSelection());
    } else {
      switch (task.state) {
        case 'scanning':
          children.add(_buildScanning(task));
          break;
        case 'ready':
          children.add(_buildReadySelection(task));
          break;
        case 'importing':
          children.add(_buildImporting(task));
          break;
        case 'done':
          children.add(_buildDone(task));
          break;
        case 'cancelled':
          children.add(_buildCancelled(task));
          break;
        default:
          children.add(_buildFailed(task));
          break;
      }
    }
    return ListView(
      key: const ValueKey('dino-history-body'),
      padding: const EdgeInsets.fromLTRB(20, 14, 20, 18),
      children: children,
    );
  }

  Widget _buildBanner({
    required Key key,
    required String message,
    required bool isError,
    String? actionLabel,
    VoidCallback? onAction,
  }) {
    final colors = Theme.of(context).colorScheme;
    final background = isError
        ? colors.errorContainer
        : colors.tertiaryContainer;
    final foreground = isError
        ? colors.onErrorContainer
        : colors.onTertiaryContainer;
    return Container(
      key: key,
      margin: const EdgeInsets.only(bottom: 12),
      padding: const EdgeInsets.fromLTRB(12, 8, 8, 8),
      decoration: BoxDecoration(
        color: background,
        borderRadius: BorderRadius.circular(12),
      ),
      child: Row(
        children: [
          Icon(
            isError ? Icons.error_outline_rounded : Icons.info_outline_rounded,
            size: 20,
            color: foreground,
          ),
          const SizedBox(width: 8),
          Expanded(
            child: Text(
              message,
              style: Theme.of(
                context,
              ).textTheme.bodyMedium?.copyWith(color: foreground),
            ),
          ),
          if (actionLabel != null && onAction != null)
            TextButton(
              key: const ValueKey('dino-history-retry-status'),
              onPressed: onAction,
              style: TextButton.styleFrom(foregroundColor: foreground),
              child: Text(actionLabel),
            ),
        ],
      ),
    );
  }

  Widget _buildRootSelection() {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final options = _rootOptions;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Text('扫描目录', style: theme.textTheme.titleMedium),
        const SizedBox(height: 4),
        Text(
          '可勾选一个或多个当地调查根目录，也可使用最近输入目录或添加其他目录。',
          style: theme.textTheme.bodySmall?.copyWith(
            color: colors.onSurfaceVariant,
          ),
        ),
        const SizedBox(height: 10),
        _buildImportScopeNotice(),
        if (_loadingRoots)
          const Padding(
            padding: EdgeInsets.only(top: 12),
            child: LinearProgressIndicator(minHeight: 3),
          ),
        if (_rootsError != null)
          Container(
            key: const ValueKey('dino-history-roots-error'),
            margin: const EdgeInsets.only(top: 12),
            padding: const EdgeInsets.fromLTRB(12, 8, 8, 8),
            decoration: BoxDecoration(
              color: colors.errorContainer,
              borderRadius: BorderRadius.circular(12),
            ),
            child: Row(
              children: [
                Icon(
                  Icons.error_outline_rounded,
                  size: 20,
                  color: colors.onErrorContainer,
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    '读取当地调查根目录失败：$_rootsError',
                    style: theme.textTheme.bodyMedium?.copyWith(
                      color: colors.onErrorContainer,
                    ),
                  ),
                ),
                TextButton(
                  key: const ValueKey('dino-history-roots-retry'),
                  onPressed: _loadingRoots ? null : () => _loadRoots(),
                  style: TextButton.styleFrom(
                    foregroundColor: colors.onErrorContainer,
                  ),
                  child: const Text('重试'),
                ),
              ],
            ),
          ),
        const SizedBox(height: 10),
        if (options.isEmpty && !_loadingRoots)
          Container(
            key: const ValueKey('dino-history-no-roots'),
            padding: const EdgeInsets.all(14),
            decoration: BoxDecoration(
              color: colors.surfaceContainerLow,
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: colors.outlineVariant),
            ),
            child: Text(
              '未找到可用的当地调查根目录，可通过下方“选择其他目录”添加扫描路径。',
              style: theme.textTheme.bodyMedium?.copyWith(
                color: colors.onSurfaceVariant,
              ),
            ),
          ),
        for (final option in options)
          Card.outlined(
            margin: const EdgeInsets.only(bottom: 6),
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(14),
            ),
            child: CheckboxListTile(
              key: ValueKey('dino-history-root-${_pathKey(option.path)}'),
              dense: true,
              controlAffinity: ListTileControlAffinity.leading,
              contentPadding: const EdgeInsets.symmetric(horizontal: 8),
              value: _selectedRoots.contains(option.path),
              onChanged: _starting || _cancelling || _pickingDirectory
                  ? null
                  : (selected) => _toggleRoot(option.path, selected == true),
              secondary: Icon(
                option.isRecent
                    ? Icons.history_rounded
                    : option.fromServer
                    ? Icons.folder_shared_outlined
                    : Icons.folder_open_rounded,
                color: colors.primary,
              ),
              title: Wrap(
                spacing: 8,
                runSpacing: 4,
                crossAxisAlignment: WrapCrossAlignment.center,
                children: [
                  Text(
                    option.isRecent
                        ? '最近输入目录'
                        : option.fromServer
                        ? _baseName(option.path)
                        : '已选目录',
                    style: theme.textTheme.titleSmall,
                  ),
                  if (option.fromServer && option.isRecent)
                    _Badge(
                      label: '当地调查根目录',
                      background: colors.secondaryContainer,
                      foreground: colors.onSecondaryContainer,
                    ),
                ],
              ),
              subtitle: Text(
                option.path,
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: colors.onSurfaceVariant,
                ),
              ),
            ),
          ),
        const SizedBox(height: 6),
        Wrap(
          spacing: 8,
          runSpacing: 8,
          children: [
            OutlinedButton.icon(
              key: const ValueKey('dino-history-pick-directory'),
              onPressed: _starting || _cancelling || _pickingDirectory
                  ? null
                  : _pickDirectory,
              icon: _pickingDirectory
                  ? const SizedBox.square(
                      dimension: 16,
                      child: CircularProgressIndicator(strokeWidth: 2),
                    )
                  : const Icon(Icons.folder_open_rounded),
              label: Text(_recentInputPath == null ? '选择调查目录…' : '从最近输入目录选择…'),
            ),
            TextButton.icon(
              key: const ValueKey('dino-history-refresh-roots'),
              onPressed: _loadingRoots ? null : () => _loadRoots(),
              icon: const Icon(Icons.refresh_rounded),
              label: const Text('刷新根目录'),
            ),
          ],
        ),
        const SizedBox(height: 12),
        Container(
          key: const ValueKey('dino-history-root-preview'),
          padding: const EdgeInsets.all(12),
          decoration: BoxDecoration(
            color: _selectedRoots.isEmpty
                ? colors.errorContainer.withValues(alpha: 0.55)
                : colors.primaryContainer.withValues(alpha: 0.55),
            borderRadius: BorderRadius.circular(14),
          ),
          child: Text(
            _selectedRoots.isEmpty
                ? '请至少选择一个扫描目录后才能开始扫描。'
                : '已选择 ${_selectedRoots.length} 个扫描目录，可开始扫描。',
            style: theme.textTheme.bodyMedium?.copyWith(
              color: _selectedRoots.isEmpty
                  ? colors.onErrorContainer
                  : colors.onPrimaryContainer,
              fontWeight: FontWeight.w600,
            ),
          ),
        ),
        const SizedBox(height: 8),
        Text(
          '导入不会更改学习开关。自动全量拟合开启时（支持的 TGEF 默认开启），导入的有效动物样本将参与下一次拟合。',
          style: theme.textTheme.bodySmall?.copyWith(
            color: colors.onSurfaceVariant,
          ),
        ),
      ],
    );
  }

  Widget _buildScanning(_HistoryTask task) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final roots = _selectedRoots.map(_baseName).join('、');
    return Container(
      key: const ValueKey('dino-history-scanning'),
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: colors.surfaceContainerLow,
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: colors.outlineVariant),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              Icon(Icons.document_scanner_outlined, color: colors.primary),
              const SizedBox(width: 10),
              Expanded(
                child: Text(
                  task.message.isNotEmpty ? task.message : '正在扫描历史校验记录…',
                  style: theme.textTheme.titleSmall,
                ),
              ),
            ],
          ),
          const SizedBox(height: 14),
          const LinearProgressIndicator(minHeight: 6),
          const SizedBox(height: 14),
          Wrap(
            spacing: 24,
            runSpacing: 12,
            children: [
              _HistoryMetric(label: '已扫描照片行', value: '${task.scanned}'),
            ],
          ),
          if (roots.isNotEmpty) ...[
            const SizedBox(height: 12),
            Text(
              '扫描目录：$roots',
              style: theme.textTheme.bodySmall?.copyWith(
                color: colors.onSurfaceVariant,
              ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildReadySelection(_HistoryTask task) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final groups = _groups;
    final visible = _visibleGroups;
    final positions = _visibleGroupPositions;
    final selected = _selectedGroups.isEmpty
        ? const <_HistoryGroup>[]
        : _selectedVisibleGroups;
    final selectedBoxes = selected.fold<int>(
      0,
      (sum, group) => sum + group.count,
    );
    final partialFailure =
        task.message.contains('失败') ||
        task.message.contains('损坏') ||
        task.message.contains('部分');
    final background = partialFailure
        ? colors.tertiaryContainer.withValues(alpha: 0.65)
        : colors.primaryContainer.withValues(alpha: 0.45);
    final foreground = partialFailure
        ? colors.onTertiaryContainer
        : colors.onPrimaryContainer;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Container(
          key: const ValueKey('dino-history-scan-message'),
          padding: const EdgeInsets.all(12),
          decoration: BoxDecoration(
            color: background,
            borderRadius: BorderRadius.circular(14),
          ),
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Icon(
                partialFailure
                    ? Icons.warning_amber_rounded
                    : Icons.fact_check_outlined,
                color: foreground,
              ),
              const SizedBox(width: 10),
              Expanded(
                child: Text(
                  task.message.isNotEmpty
                      ? task.message
                      : '扫描完成：已扫描 ${task.scanned} 条照片行，发现 ${groups.length} 个可导入组合。',
                  style: theme.textTheme.bodyMedium?.copyWith(
                    color: foreground,
                  ),
                ),
              ),
            ],
          ),
        ),
        const SizedBox(height: 10),
        Text(
          '扫描数按照片行统计；下方组合数量与导入进度按目标框统计，两者口径不同。',
          style: theme.textTheme.bodySmall?.copyWith(
            color: colors.onSurfaceVariant,
          ),
        ),
        if (groups.isEmpty) ...[
          const SizedBox(height: 14),
          Container(
            key: const ValueKey('dino-history-no-groups'),
            padding: const EdgeInsets.all(18),
            decoration: BoxDecoration(
              color: colors.surfaceContainerLow,
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: colors.outlineVariant),
            ),
            child: Column(
              children: [
                Icon(
                  Icons.inbox_outlined,
                  size: 34,
                  color: colors.onSurfaceVariant,
                ),
                const SizedBox(height: 8),
                Text('未发现可导入的历史校验样本。', style: theme.textTheme.titleSmall),
                const SizedBox(height: 4),
                Text(
                  '可返回更换扫描目录；历史校验记录确认完成后可再次扫描。',
                  textAlign: TextAlign.center,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: colors.onSurfaceVariant,
                  ),
                ),
              ],
            ),
          ),
        ] else ...[
          const SizedBox(height: 14),
          Text('联动筛选', style: theme.textTheme.titleSmall),
          const SizedBox(height: 2),
          Text(
            '可跨调查区域、机位和物种多选，选项会随其他维度联动收敛。',
            style: theme.textTheme.bodySmall?.copyWith(
              color: colors.onSurfaceVariant,
            ),
          ),
          const SizedBox(height: 8),
          _buildFilterPanels(),
          const SizedBox(height: 14),
          Row(
            children: [
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text('区域 → 机位 → 物种关系', style: theme.textTheme.titleSmall),
                    const SizedBox(height: 2),
                    Text(
                      '当前显示 ${visible.length} / ${groups.length} 个组合',
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: colors.onSurfaceVariant,
                      ),
                    ),
                  ],
                ),
              ),
              TextButton(
                key: const ValueKey('dino-history-select-all'),
                onPressed: visible.isEmpty ? null : _selectAllVisibleGroups,
                child: const Text('全选'),
              ),
              TextButton(
                key: const ValueKey('dino-history-clear-groups'),
                onPressed: _selectedGroups.isEmpty
                    ? null
                    : _clearSelectedGroups,
                child: const Text('清空'),
              ),
            ],
          ),
          const SizedBox(height: 4),
          if (visible.isEmpty)
            Container(
              key: const ValueKey('dino-history-filter-empty'),
              padding: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: colors.surfaceContainerLow,
                borderRadius: BorderRadius.circular(14),
                border: Border.all(color: colors.outlineVariant),
              ),
              child: Column(
                children: [
                  Text('当前筛选条件下没有可导入组合。', style: theme.textTheme.bodyMedium),
                  TextButton(
                    key: const ValueKey('dino-history-clear-filters'),
                    onPressed: _clearFilters,
                    child: const Text('清除筛选'),
                  ),
                ],
              ),
            )
          else
            ConstrainedBox(
              constraints: const BoxConstraints(maxHeight: 250),
              child: ListView.separated(
                key: const ValueKey('dino-history-groups'),
                // Fit short results without leaving whitespace. Larger lists
                // get a bounded viewport that lays out only nearby rows.
                shrinkWrap: visible.length <= 5,
                primary: false,
                itemCount: visible.length,
                findItemIndexCallback: (key) => positions[key],
                separatorBuilder: (_, _) => const SizedBox(height: 6),
                itemBuilder: (context, index) {
                  final group = visible[index];
                  final selected = _selectedGroups.contains(group.id);
                  final label =
                      '${_displayValue(group.region)} → ${_displayValue(group.camera)} → ${_displayValue(group.species)}';
                  return CheckboxListTile(
                    key: ValueKey('dino-history-group-${group.id}'),
                    dense: true,
                    controlAffinity: ListTileControlAffinity.leading,
                    contentPadding: const EdgeInsets.symmetric(horizontal: 4),
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(12),
                    ),
                    selected: selected,
                    selectedTileColor: colors.primaryContainer.withValues(
                      alpha: 0.35,
                    ),
                    tileColor: colors.surfaceContainerLow,
                    value: selected,
                    onChanged: _starting || _cancelling
                        ? null
                        : (value) {
                            setState(() {
                              if (value == true) {
                                _selectedGroups.add(group.id);
                              } else {
                                _selectedGroups.remove(group.id);
                              }
                            });
                          },
                    title: Tooltip(
                      message: label,
                      child: Text(
                        label,
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.bodyMedium,
                      ),
                    ),
                    secondary: SizedBox(
                      width: 78,
                      child: Column(
                        mainAxisAlignment: MainAxisAlignment.center,
                        crossAxisAlignment: CrossAxisAlignment.end,
                        children: [
                          Text(
                            '${group.count}',
                            style: theme.textTheme.titleSmall?.copyWith(
                              color: colors.primary,
                            ),
                          ),
                          Text(
                            '目标框',
                            style: theme.textTheme.labelSmall?.copyWith(
                              color: colors.onSurfaceVariant,
                            ),
                          ),
                        ],
                      ),
                    ),
                  );
                },
              ),
            ),
          const SizedBox(height: 12),
          _buildSelectionPreview(
            selectedCount: selected.length,
            selectedBoxes: selectedBoxes,
            scanned: task.scanned,
          ),
        ],
      ],
    );
  }

  Widget _buildFilterPanels() {
    final panels = <Widget>[
      _buildFilterPanel(
        dimension: _FilterDimension.region,
        title: '调查区域',
        options: _regionOptions,
        selected: _regions,
        enabled: !_starting && !_cancelling,
      ),
      _buildFilterPanel(
        dimension: _FilterDimension.camera,
        title: '机位',
        options: _cameraOptions,
        selected: _cameras,
        enabled: !_starting && !_cancelling,
      ),
      _buildFilterPanel(
        dimension: _FilterDimension.species,
        title: '物种',
        options: _speciesOptions,
        selected: _species,
        enabled: !_starting && !_cancelling,
      ),
    ];
    return LayoutBuilder(
      builder: (context, constraints) {
        if (constraints.maxWidth >= 610) {
          return Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Expanded(child: panels[0]),
              const SizedBox(width: 8),
              Expanded(child: panels[1]),
              const SizedBox(width: 8),
              Expanded(child: panels[2]),
            ],
          );
        }
        return Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            panels[0],
            const SizedBox(height: 8),
            panels[1],
            const SizedBox(height: 8),
            panels[2],
          ],
        );
      },
    );
  }

  Widget _buildFilterPanel({
    required _FilterDimension dimension,
    required String title,
    required List<String> options,
    required Set<String> selected,
    required bool enabled,
  }) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final dimensionKey = dimension.name;
    return Container(
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        color: colors.surfaceContainerLow,
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: colors.outlineVariant),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Expanded(child: Text(title, style: theme.textTheme.titleSmall)),
              if (selected.isNotEmpty)
                Text(
                  '已选 ${selected.length}',
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: colors.primary,
                  ),
                ),
            ],
          ),
          const SizedBox(height: 6),
          ConstrainedBox(
            constraints: const BoxConstraints(maxHeight: 112),
            child: SingleChildScrollView(
              child: Wrap(
                spacing: 6,
                runSpacing: 6,
                children: [
                  FilterChip(
                    key: ValueKey('dino-history-filter-all-$dimensionKey'),
                    label: const Text('全部'),
                    selected: selected.isEmpty,
                    onSelected: enabled ? (_) => _clearFilter(dimension) : null,
                    visualDensity: VisualDensity.compact,
                    materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
                  ),
                  for (final option in options)
                    FilterChip(
                      key: ValueKey(
                        'dino-history-filter-$dimensionKey-$option',
                      ),
                      label: ConstrainedBox(
                        constraints: const BoxConstraints(maxWidth: 150),
                        child: Text(
                          _displayValue(option),
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                      tooltip: _displayValue(option),
                      selected: selected.contains(option),
                      onSelected: enabled
                          ? (active) =>
                                _toggleLinkedFilter(dimension, option, active)
                          : null,
                      visualDensity: VisualDensity.compact,
                      materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
                    ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildSelectionPreview({
    required int selectedCount,
    required int selectedBoxes,
    required int scanned,
  }) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final ready = selectedCount > 0;
    return Container(
      key: const ValueKey('dino-history-selection-preview'),
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: ready
            ? colors.primaryContainer.withValues(alpha: 0.55)
            : colors.errorContainer.withValues(alpha: 0.5),
        borderRadius: BorderRadius.circular(14),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Wrap(
            spacing: 24,
            runSpacing: 10,
            children: [
              _HistoryMetric(label: '已选组合', value: '$selectedCount'),
              _HistoryMetric(label: '预计目标框', value: '$selectedBoxes'),
              _HistoryMetric(label: '已扫描照片行', value: '$scanned'),
            ],
          ),
          const SizedBox(height: 8),
          Text(
            ready
                ? '已选 $selectedCount 个非空组合，预计处理 $selectedBoxes 个目标框；扫描数按照片行统计，导入数按目标框统计，实际新增会按已有样本去重。'
                : '请至少选择一个非空组合后才能开始导入。',
            style: theme.textTheme.bodyMedium?.copyWith(
              color: ready
                  ? colors.onPrimaryContainer
                  : colors.onErrorContainer,
              fontWeight: FontWeight.w600,
            ),
          ),
          const SizedBox(height: 4),
          Text(
            '导入不会更改学习开关。自动全量拟合开启时（支持的 TGEF 默认开启），有效动物样本将参与拟合。',
            style: theme.textTheme.bodySmall?.copyWith(
              color: ready
                  ? colors.onPrimaryContainer
                  : colors.onErrorContainer,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildImporting(_HistoryTask task) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final progress = task.total > 0
        ? (task.processed / task.total).clamp(0.0, 1.0).toDouble()
        : null;
    return Container(
      key: const ValueKey('dino-history-importing'),
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: colors.surfaceContainerLow,
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: colors.outlineVariant),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              Icon(Icons.auto_graph_rounded, color: colors.primary),
              const SizedBox(width: 10),
              Expanded(
                child: Text(
                  _cancelling
                      ? '正在取消导入任务…'
                      : task.message.isNotEmpty
                      ? task.message
                      : '正在提取特征并去重导入…',
                  style: theme.textTheme.titleSmall,
                ),
              ),
            ],
          ),
          const SizedBox(height: 14),
          LinearProgressIndicator(value: progress, minHeight: 7),
          const SizedBox(height: 8),
          Text(
            '目标框进度：${task.processed} / ${task.total}',
            style: theme.textTheme.bodyMedium?.copyWith(
              color: colors.onSurfaceVariant,
            ),
          ),
          const SizedBox(height: 14),
          Wrap(
            spacing: 24,
            runSpacing: 12,
            children: [
              _HistoryMetric(label: '新增（含复用）', value: '${task.imported}'),
              _HistoryMetric(label: '重复 / 已有', value: '${task.duplicates}'),
              _HistoryMetric(label: '跳过', value: '${task.skipped}'),
              _HistoryMetric(label: '冲突', value: '${task.conflicts}'),
              _HistoryMetric(label: '失败', value: '${task.errors}'),
              _HistoryMetric(label: '其中复用', value: '${task.reused}'),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildDone(_HistoryTask task) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final hasErrors = task.errors > 0;
    return Container(
      key: const ValueKey('dino-history-result'),
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: hasErrors
            ? colors.tertiaryContainer.withValues(alpha: 0.55)
            : colors.primaryContainer.withValues(alpha: 0.55),
        borderRadius: BorderRadius.circular(16),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              Icon(
                hasErrors
                    ? Icons.warning_amber_rounded
                    : Icons.task_alt_rounded,
                color: hasErrors
                    ? colors.onTertiaryContainer
                    : colors.onPrimaryContainer,
              ),
              const SizedBox(width: 10),
              Expanded(
                child: Text(
                  hasErrors ? '导入完成，部分目标框失败' : '导入完成',
                  style: theme.textTheme.titleMedium,
                ),
              ),
            ],
          ),
          if (task.message.isNotEmpty) ...[
            const SizedBox(height: 8),
            Text(task.message, style: theme.textTheme.bodyMedium),
          ],
          const SizedBox(height: 14),
          Wrap(
            spacing: 24,
            runSpacing: 12,
            children: [
              _HistoryMetric(label: '新增（含复用）', value: '${task.imported}'),
              _HistoryMetric(label: '其中复用', value: '${task.reused}'),
              _HistoryMetric(label: '重复 / 已有', value: '${task.duplicates}'),
              _HistoryMetric(label: '跳过', value: '${task.skipped}'),
              _HistoryMetric(label: '冲突', value: '${task.conflicts}'),
              _HistoryMetric(label: '失败', value: '${task.errors}'),
              _HistoryMetric(
                label: '已处理目标框',
                value: '${task.processed} / ${task.total}',
              ),
              _HistoryMetric(label: '已扫描照片行', value: '${task.scanned}'),
            ],
          ),
          const SizedBox(height: 14),
          Text(
            '历史样本导入任务已完成。可在 TGEF 本地增量页查看最新状态。',
            style: theme.textTheme.bodySmall?.copyWith(
              color: colors.onSurfaceVariant,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildFailed(_HistoryTask task) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    return Container(
      key: const ValueKey('dino-history-failed'),
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: colors.errorContainer.withValues(alpha: 0.65),
        borderRadius: BorderRadius.circular(16),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              Icon(Icons.error_outline_rounded, color: colors.onErrorContainer),
              const SizedBox(width: 10),
              Expanded(
                child: Text(
                  _jobKind == _HistoryJobKind.scan ? '历史扫描失败' : '历史样本导入失败',
                  style: theme.textTheme.titleMedium?.copyWith(
                    color: colors.onErrorContainer,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Text(
            task.message.isNotEmpty ? task.message : '任务未能完成，请检查目录和样本后重试。',
            style: theme.textTheme.bodyMedium?.copyWith(
              color: colors.onErrorContainer,
            ),
          ),
          if (_jobKind == _HistoryJobKind.import) ...[
            const SizedBox(height: 14),
            Wrap(
              spacing: 24,
              runSpacing: 12,
              children: [
                _HistoryMetric(label: '新增（含复用）', value: '${task.imported}'),
                _HistoryMetric(label: '重复 / 已有', value: '${task.duplicates}'),
                _HistoryMetric(label: '失败', value: '${task.errors}'),
                _HistoryMetric(
                  label: '已处理目标框',
                  value: '${task.processed} / ${task.total}',
                ),
              ],
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildCancelled(_HistoryTask task) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    return Container(
      key: const ValueKey('dino-history-cancelled'),
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: colors.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(16),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              Icon(Icons.cancel_outlined, color: colors.onSurfaceVariant),
              const SizedBox(width: 10),
              Expanded(
                child: Text('任务已取消', style: theme.textTheme.titleMedium),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Text(
            task.message.isNotEmpty ? task.message : '任务已取消，已完成的导入结果仍以学习记录为准。',
            style: theme.textTheme.bodyMedium,
          ),
          if (_jobKind == _HistoryJobKind.import) ...[
            const SizedBox(height: 14),
            Wrap(
              spacing: 24,
              runSpacing: 12,
              children: [
                _HistoryMetric(label: '新增（含复用）', value: '${task.imported}'),
                _HistoryMetric(label: '重复 / 已有', value: '${task.duplicates}'),
                _HistoryMetric(
                  label: '已处理目标框',
                  value: '${task.processed} / ${task.total}',
                ),
              ],
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildImportScopeNotice() {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    Widget line(IconData icon, String text, {Color? color}) {
      final foreground = color ?? colors.onSurfaceVariant;
      return Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Padding(
            padding: const EdgeInsets.only(top: 1),
            child: Icon(icon, size: 17, color: foreground),
          ),
          const SizedBox(width: 8),
          Expanded(
            child: Text(
              text,
              style: theme.textTheme.bodySmall?.copyWith(color: foreground),
            ),
          ),
        ],
      );
    }

    return Container(
      key: const ValueKey('dino-history-scope-notice'),
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: colors.surfaceContainerLow,
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: colors.outlineVariant),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Text('导入范围与统计口径', style: theme.textTheme.titleSmall),
          const SizedBox(height: 8),
          line(
            Icons.check_circle_outline_rounded,
            '会导入：人工逐框标注（含明确人工确认的视频框）、有效按簇确认，以及能明确对应到整图单一物种的整图人工标注。',
            color: colors.primary,
          ),
          const SizedBox(height: 6),
          line(
            Icons.block_rounded,
            '不会导入：空片、纯预测结果、整段视频推算的标注及无框照片。',
            color: colors.error,
          ),
          const SizedBox(height: 6),
          line(Icons.straighten_rounded, '扫描数按扫描过的照片行统计；导入预览与结果按目标框统计，两者口径不同。'),
        ],
      ),
    );
  }

  Widget _buildFooter() {
    final task = _task;
    if (task == null) {
      return _footer([
        TextButton(
          key: const ValueKey('dino-history-close-footer'),
          onPressed: _starting || _pickingDirectory
              ? null
              : () => Navigator.of(context).pop(),
          child: const Text('关闭'),
        ),
        FilledButton.icon(
          key: const ValueKey('dino-history-scan'),
          onPressed:
              _selectedRoots.isNotEmpty &&
                  !_starting &&
                  !_cancelling &&
                  !_pickingDirectory
              ? _startScan
              : null,
          icon: _starting
              ? const _ButtonSpinner()
              : const Icon(Icons.radar_rounded),
          label: Text(_starting ? '正在启动扫描…' : '开始扫描'),
        ),
      ]);
    }
    if (_isRunning) {
      return _footer([
        OutlinedButton.icon(
          key: const ValueKey('dino-history-cancel'),
          onPressed: _cancelling ? null : _cancelJob,
          icon: _cancelling
              ? const _ButtonSpinner()
              : const Icon(Icons.cancel_outlined),
          label: Text(
            _cancelling
                ? '正在取消…'
                : task.state == 'scanning'
                ? '取消扫描'
                : '取消导入',
          ),
        ),
      ]);
    }
    if (task.state == 'ready') {
      return _footer([
        TextButton(
          key: const ValueKey('dino-history-back-roots'),
          onPressed: _starting ? null : _resetToRoots,
          child: const Text('重新选择目录'),
        ),
        FilledButton.icon(
          key: const ValueKey('dino-history-import'),
          onPressed: _canImport ? _startImport : null,
          icon: _starting
              ? const _ButtonSpinner()
              : const Icon(Icons.download_rounded),
          label: Text(_starting ? '正在启动导入…' : '开始导入'),
        ),
      ]);
    }
    if (task.state == 'done') {
      return _footer([
        OutlinedButton(
          key: const ValueKey('dino-history-import-again'),
          onPressed: _resetToRoots,
          child: const Text('继续导入'),
        ),
        FilledButton(
          key: const ValueKey('dino-history-finish'),
          onPressed: () => Navigator.of(context).pop(),
          child: const Text('完成'),
        ),
      ]);
    }
    return _footer([
      TextButton(
        key: const ValueKey('dino-history-reset'),
        onPressed: _resetToRoots,
        child: const Text('返回选择目录'),
      ),
      FilledButton.tonalIcon(
        key: const ValueKey('dino-history-rescan'),
        onPressed: _selectedRoots.isNotEmpty && !_starting ? _startScan : null,
        icon: const Icon(Icons.refresh_rounded),
        label: const Text('重新扫描'),
      ),
    ]);
  }

  bool get _canImport {
    final scanTask = _scanTask;
    return _task?.state == 'ready' &&
        scanTask != null &&
        scanTask.jobId.isNotEmpty &&
        _selectedGroups.isNotEmpty &&
        !_starting &&
        !_cancelling;
  }

  Widget _footer(List<Widget> actions) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(20, 10, 20, 12),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.end,
        children: [
          Expanded(
            child: Wrap(
              alignment: WrapAlignment.end,
              spacing: 8,
              runSpacing: 8,
              children: actions,
            ),
          ),
        ],
      ),
    );
  }

  String _formatError(Object error) {
    if (error is TimeoutException) {
      return error.message ?? '请求超时，请稍后重试';
    }
    if (error is MissingPluginException) {
      return '当前环境不支持目录选择器';
    }
    if (error is PlatformException) {
      final message = error.message?.trim();
      return message == null || message.isEmpty ? '无法打开目录选择器' : message;
    }
    if (error is FormatException) {
      return error.message.toString();
    }
    return error
        .toString()
        .replaceFirst(RegExp(r'^[A-Za-z]+Exception:\s*'), '')
        .trim();
  }
}

class _HistoryMetric extends StatelessWidget {
  const _HistoryMetric({required this.label, required this.value});

  final String label;
  final String value;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        OverflowMarquee(
          value,
          style: theme.textTheme.titleMedium?.copyWith(
            color: colors.primary,
            fontWeight: FontWeight.w700,
          ),
        ),
        Text(
          label,
          style: theme.textTheme.bodySmall?.copyWith(
            color: colors.onSurfaceVariant,
          ),
        ),
      ],
    );
  }
}

class _Badge extends StatelessWidget {
  const _Badge({
    required this.label,
    required this.background,
    required this.foreground,
  });

  final String label;
  final Color background;
  final Color foreground;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 7, vertical: 2),
      decoration: BoxDecoration(
        color: background,
        borderRadius: BorderRadius.circular(999),
      ),
      child: Text(
        label,
        style: Theme.of(
          context,
        ).textTheme.labelSmall?.copyWith(color: foreground),
      ),
    );
  }
}

class _ButtonSpinner extends StatelessWidget {
  const _ButtonSpinner();

  @override
  Widget build(BuildContext context) {
    return const SizedBox.square(
      dimension: 16,
      child: CircularProgressIndicator(strokeWidth: 2),
    );
  }
}

bool _isTerminalState(String state) =>
    state == 'ready' ||
    state == 'done' ||
    state == 'failed' ||
    state == 'cancelled';

String _pathKey(String path) =>
    path.trim().replaceAll('\\', '/').replaceAll(RegExp(r'/+$'), '');

String _baseName(String path) {
  final normalized = path.trim().replaceAll('\\', '/');
  final parts = normalized
      .split('/')
      .where((part) => part.isNotEmpty)
      .toList(growable: false);
  return parts.isEmpty ? path : parts.last;
}

String _displayValue(String value) {
  final trimmed = value.trim();
  return trimmed.isEmpty ? '未标注' : trimmed;
}
