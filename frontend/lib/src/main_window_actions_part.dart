part of 'main_window.dart';

enum _PreflightRecoveryAction { cancel, retry, continueLegacy }

extension _MainWindowActions on _MainWindowState {
  bool _boolSetting(NeriSettings settings, String key, bool fallback) {
    return SettingsValueReader.asBool(settings.settings, key, fallback);
  }

  double _doubleSetting(NeriSettings settings, String key, double fallback) {
    return SettingsValueReader.asDouble(settings.settings, key, fallback);
  }

  int _intSetting(NeriSettings settings, String key, int fallback) {
    return SettingsValueReader.asInt(settings.settings, key, fallback);
  }

  String _stringSetting(NeriSettings settings, String key, String fallback) {
    return SettingsValueReader.asString(
      settings.settings,
      key,
      fallback,
      requireNonEmpty: true,
    );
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

  // Only a full probe can publish a lost device or engine. A preference
  // response can arrive after a newer startup probe has completed.
  NeriSettings _retainGpuProbe(NeriSettings incoming, NeriSettings? previous) {
    if (previous == null) return incoming;
    return incoming.copyWith(
      gpuProbeFresh: previous.gpuProbeFresh,
      gpuAvailable: previous.gpuAvailable,
      nvidiaGpuAvailable: previous.nvidiaGpuAvailable,
      tensorrtAvailable: previous.tensorrtAvailable,
      tensorrtEncoderAvailable: previous.tensorrtEncoderAvailable,
      tensorrtModelPath: previous.tensorrtModelPath,
    );
  }

  NeriSettings _settingsFromWrite(NeriSettings incoming) {
    final current = _settings;
    if (incoming.gpuProbeFresh || current == null) return incoming;
    return _retainGpuProbe(incoming, current).copyWith(
      availableModels: current.availableModels,
      availableClassificationModels: current.availableClassificationModels,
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
    return SettingsValueReader.asStringList(settings.settings, key, fallback);
  }

  Map<String, int> _intMapSetting(NeriSettings settings, String key) {
    return SettingsValueReader.asIntMap(settings.settings, key);
  }

  List<String> _splitSpeciesNames(String speciesName) {
    return speciesName
        .replaceAll('，', ',')
        .split(',')
        .map((name) => name.trim())
        .where((name) => name.isNotEmpty && name != '空' && name != 'Unknown')
        .toList();
  }

  NeriSettings _preserveQuickMarkUsage(
    NeriSettings saved,
    int acknowledgedRevision,
  ) {
    final current = _settings;
    if (current == null || acknowledgedRevision == _quickMarkSaveRevision) {
      return saved;
    }

    // Older snapshots can arrive while a mark or undo is waiting to save.
    return saved.copyWith(
      settings: {
        ...saved.settings,
        _MainWindowState._quickMarkUsageCountsKey:
            current.settings[_MainWindowState._quickMarkUsageCountsKey],
        _MainWindowState._quickMarkRecentHistoryKey:
            current.settings[_MainWindowState._quickMarkRecentHistoryKey],
      },
    );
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
      _savedQuickMarkRevision = revision;
      if (mounted &&
          revision == _quickMarkSaveRevision &&
          startRevision == _startSettingsRevision &&
          _startSettingsSaveTimer?.isActive != true) {
        _setState(() => _settings = _settingsFromWrite(saved));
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
        _intMapSetting(current, _MainWindowState._quickMarkUsageCountsKey),
      );
      final history = _stringListSetting(
        current,
        _MainWindowState._quickMarkRecentHistoryKey,
        const <String>[],
      ).toList();

      for (final name in names) {
        counts[name] = (counts[name] ?? 0) + 1;
        history.add(name);
      }
      if (history.length > 200) {
        history.removeRange(0, history.length - 200);
      }

      nextSettings[_MainWindowState._quickMarkUsageCountsKey] = counts;
      nextSettings[_MainWindowState._quickMarkRecentHistoryKey] = history;

      if (mounted) {
        _setState(() => _settings = current.copyWith(settings: nextSettings));
      }
      _scheduleQuickMarkSettingsSave({
        _MainWindowState._quickMarkUsageCountsKey: counts,
        _MainWindowState._quickMarkRecentHistoryKey: history,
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
        _intMapSetting(current, _MainWindowState._quickMarkUsageCountsKey),
      );
      final history = _stringListSetting(
        current,
        _MainWindowState._quickMarkRecentHistoryKey,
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

      nextSettings[_MainWindowState._quickMarkUsageCountsKey] = counts;
      nextSettings[_MainWindowState._quickMarkRecentHistoryKey] = history;

      if (mounted) {
        _setState(() => _settings = current.copyWith(settings: nextSettings));
      }
      _scheduleQuickMarkSettingsSave({
        _MainWindowState._quickMarkUsageCountsKey: counts,
        _MainWindowState._quickMarkRecentHistoryKey: history,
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

  Future<bool?> _confirmSkipManualAnnotations(JobPreflightResult preflight) {
    final override = widget.preflightDecisionDialog;
    if (override != null) return override(context, preflight);
    final details = <String>[
      if (preflight.validatedCount > 0) '整图已校验 ${preflight.validatedCount} 个',
      if (preflight.partialBoxManualCount > 0)
        '部分框人工标注 ${preflight.partialBoxManualCount} 个',
    ];
    final totalSuffix = preflight.totalMediaFiles > 0
        ? '（共 ${preflight.totalMediaFiles} 个媒体文件）'
        : '';
    return showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        key: const ValueKey('skip-manual-annotations-dialog'),
        title: const NeriDialogTitle(
          icon: Icons.fact_check_rounded,
          title: '检测到已有人工标注',
        ),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              '当前目录中检测到 ${preflight.manualAnnotatedCount} 个已有人工标注的文件$totalSuffix。',
            ),
            if (details.isNotEmpty) ...[
              const SizedBox(height: 8),
              Text(
                details.join('，'),
                style: Theme.of(context).textTheme.bodySmall?.copyWith(
                  color: Theme.of(context).colorScheme.onSurfaceVariant,
                ),
              ),
            ],
            const SizedBox(height: 12),
            Text(
              '是否跳过这些文件并保留现有人工标注结果（含手动“恢复为有效目标”的保护）？选择“覆盖重新识别”将对全部文件重新识别。',
              style: Theme.of(context).textTheme.bodyMedium,
            ),
          ],
        ),
        actions: [
          TextButton(
            key: const ValueKey('preflight-cancel'),
            onPressed: () => Navigator.of(context).pop(null),
            child: const Text('取消'),
          ),
          OutlinedButton(
            key: const ValueKey('preflight-overwrite'),
            onPressed: () => Navigator.of(context).pop(false),
            child: const Text('覆盖重新识别'),
          ),
          FilledButton(
            key: const ValueKey('preflight-skip'),
            onPressed: () => Navigator.of(context).pop(true),
            child: const Text('跳过人工标注'),
          ),
        ],
      ),
    );
  }

  void _setPreflightSubmitting(bool value) {
    if (!mounted) return;
    _setState(() => _submitting = value);
    unawaited(_updateWindowsShellStatus());
  }

  String _describePreflightError(Object error) {
    if (error is TimeoutException) {
      return '预检请求超时（30 秒内未返回）。';
    }
    if (error is FormatException) {
      return '预检响应格式无效：${error.message}';
    }
    if (error is ApiException) {
      if (error.statusCode == 404) {
        return '服务器没有提供人工标注预检接口（HTTP 404）。';
      }
      final status = error.statusCode == null
          ? ''
          : '（HTTP ${error.statusCode}）';
      return '服务器预检失败$status：${error.message}';
    }
    return '预检请求失败：$error';
  }

  Future<_PreflightRecoveryAction> _showPreflightFailureDialog(
    Object error, {
    required String title,
    required bool allowLegacyContinue,
  }) async {
    if (!mounted) return _PreflightRecoveryAction.cancel;
    _setPreflightSubmitting(false);
    final detail = _describePreflightError(error);
    final canContinueLegacy =
        allowLegacyContinue && error is ApiException && error.statusCode == 404;
    try {
      final action = await showDialog<_PreflightRecoveryAction>(
        context: context,
        barrierDismissible: false,
        builder: (dialogContext) => AlertDialog(
          key: const ValueKey('preflight-failure-dialog'),
          title: NeriDialogTitle(
            icon: Icons.warning_amber_rounded,
            title: title,
          ),
          content: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const Text('任务尚未提交。'),
              const SizedBox(height: 8),
              Text(detail),
              const SizedBox(height: 8),
              Text(
                canContinueLegacy
                    ? '当前后端可能是旧版本。继续操作可能覆盖已有人工标注及“恢复为有效目标”的保护，请仅在确认数据安全后选择“确认兼容旧版并继续”。'
                    : '请重试预检；如仍失败，请取消并检查后端服务。',
                style: Theme.of(dialogContext).textTheme.bodySmall?.copyWith(
                  color: canContinueLegacy
                      ? Theme.of(dialogContext).colorScheme.error
                      : Theme.of(dialogContext).colorScheme.onSurfaceVariant,
                ),
              ),
            ],
          ),
          actions: [
            TextButton(
              key: const ValueKey('preflight-failure-cancel'),
              onPressed: () => Navigator.of(
                dialogContext,
              ).pop(_PreflightRecoveryAction.cancel),
              child: const Text('取消'),
            ),
            OutlinedButton(
              key: const ValueKey('preflight-failure-retry'),
              onPressed: () => Navigator.of(
                dialogContext,
              ).pop(_PreflightRecoveryAction.retry),
              child: const Text('重试预检'),
            ),
            if (canContinueLegacy)
              FilledButton.tonal(
                key: const ValueKey('preflight-legacy-continue'),
                onPressed: () => Navigator.of(
                  dialogContext,
                ).pop(_PreflightRecoveryAction.continueLegacy),
                child: const Text('确认兼容旧版并继续'),
              ),
          ],
        ),
      );
      return action ?? _PreflightRecoveryAction.cancel;
    } catch (dialogError) {
      _showPreflightRetrySnackBar(
        '$title：$detail。确认对话框也无法显示（$dialogError），任务未提交；可重试或取消。',
      );
      return _PreflightRecoveryAction.cancel;
    }
  }

  void _showPreflightRetrySnackBar(String message) {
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
          duration: const Duration(seconds: 8),
          action: SnackBarAction(
            label: '重试预检',
            onPressed: () {
              if (mounted && !_creatingJob && !_submitting) {
                unawaited(_createJob());
              }
            },
          ),
        ),
      );
      final closeTimer = Timer(const Duration(seconds: 8), controller.close);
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

  Future<({bool skipManualAnnotations, int skippedCount})?>
  _runPreflightBeforeCreateJob(String inputPath) async {
    while (true) {
      if (!mounted) return null;
      _setPreflightSubmitting(true);
      final JobPreflightResult preflight;
      try {
        preflight = await widget.apiClient.preflightJob(inputDir: inputPath);
      } catch (error) {
        if (!mounted) return null;
        final action = await _showPreflightFailureDialog(
          error,
          title: '人工标注预检失败',
          allowLegacyContinue: error is ApiException && error.statusCode == 404,
        );
        if (!mounted) return null;
        if (action == _PreflightRecoveryAction.retry) continue;
        if (action == _PreflightRecoveryAction.continueLegacy) {
          _setPreflightSubmitting(true);
          return (skipManualAnnotations: false, skippedCount: 0);
        }
        return null;
      }
      if (!mounted) return null;
      if (!preflight.hasManualAnnotations) {
        // A queued job may start after someone has added a manual label.
        // Only an explicit overwrite decision should disable the second check.
        return (skipManualAnnotations: true, skippedCount: 0);
      }

      _setPreflightSubmitting(false);
      bool? decision;
      try {
        decision = await _confirmSkipManualAnnotations(preflight);
      } catch (error) {
        if (!mounted) return null;
        final action = await _showPreflightFailureDialog(
          error,
          title: '人工标注确认失败',
          allowLegacyContinue: false,
        );
        if (!mounted) return null;
        if (action == _PreflightRecoveryAction.retry) continue;
        return null;
      }
      if (!mounted || decision == null) return null;
      _setPreflightSubmitting(true);
      return (
        skipManualAnnotations: decision,
        skippedCount: preflight.manualAnnotatedCount,
      );
    }
  }

  Future<void> _createJob() async {
    if (_creatingJob || _submitting) return;
    final inputPath = _inputController.text.trim();
    if (inputPath.isEmpty) {
      _showSnackBar('请输入红外相机媒体文件夹路径');
      return;
    }
    _creatingJob = true;
    unawaited(_updateWindowsShellStatus());
    try {
      if (!await _ensureDetectionModelSelected()) return;
      if (!mounted) return;
      _setState(() => _submitting = true);
      unawaited(_updateWindowsShellStatus());
      final preflightOutcome = await _runPreflightBeforeCreateJob(inputPath);
      if (!mounted || preflightOutcome == null) return;
      final skipManualAnnotations = preflightOutcome.skipManualAnnotations;
      final skippedCount = preflightOutcome.skippedCount;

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
        skipManualAnnotations: skipManualAnnotations,
      );
      if (mounted && createdJob.id.isNotEmpty) {
        _setState(() {
          _pendingStartJobBaselines[createdJob.id] = createdJob.processed;
        });
      }
      await _refresh(silent: true);
      await _refreshPreviewItems(force: true);
      _showSnackBar(
        skipManualAnnotations && skippedCount > 0
            ? '任务已提交（将跳过 $skippedCount 个已有人工标注文件）'
            : '任务已提交',
      );
    } catch (error) {
      if (!mounted) return;
      if (await _handleYoloDependencyError(error)) return;
      _showSnackBar('创建任务失败：$error');
    } finally {
      _creatingJob = false;
      if (mounted) {
        _setState(() => _submitting = false);
        unawaited(_updateWindowsShellStatus());
      } else {
        _submitting = false;
      }
    }
  }

  Future<void> _cancelJob(ProcessingJob job) async {
    if (mounted && job.id.isNotEmpty) {
      _setState(() => _pendingStopJobIds.add(job.id));
      unawaited(_updateWindowsShellStatus());
    }
    try {
      await widget.apiClient.cancelJob(job.id);
      await _refresh(silent: true);
      _showSnackBar('已请求停止任务');
    } catch (error) {
      if (!mounted) return;
      _setState(() => _pendingStopJobIds.remove(job.id));
      unawaited(_updateWindowsShellStatus());
      _showSnackBar('停止任务失败：$error');
    }
  }

  Future<void> _resumeJob(ProcessingJob job) async {
    final retryFailedItems = job.canRetryFailed;
    if (mounted && job.id.isNotEmpty && !retryFailedItems) {
      _setState(() {
        _pendingStartJobBaselines[job.id] = job.processed;
      });
      unawaited(_updateWindowsShellStatus());
    }
    try {
      final queuedJob = retryFailedItems
          ? await widget.apiClient.retryFailedJob(job.id)
          : await widget.apiClient.resumeJob(job.id);
      if (mounted && queuedJob.id.isNotEmpty) {
        _setState(() {
          _pendingStartJobBaselines[queuedJob.id] = queuedJob.processed;
        });
        unawaited(_updateWindowsShellStatus());
      }
      await _refresh(silent: true);
      _showSnackBar(retryFailedItems ? '已创建仅重试失败文件的新任务' : '已继续任务');
    } catch (error) {
      if (!mounted) return;
      if (!retryFailedItems) {
        _setState(() => _pendingStartJobBaselines.remove(job.id));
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
    if (item.isCachedPreview) return;
    if (!await _ensureDetectionModelSelected()) return;
    _setState(() => _previewDetecting = true);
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
      if (mounted) _setState(() => _selectedIndex = 1);
      _showSnackBar('已提交当前图像检测');
    } catch (error) {
      if (!mounted) return;
      if (await _handleYoloDependencyError(error)) return;
      _showSnackBar('检测当前图像失败：$error');
    } finally {
      if (mounted) _setState(() => _previewDetecting = false);
    }
  }

  Future<void> _redetectValidationItems(
    List<DetectionItem> items, {
    required double confidence,
  }) async {
    if (items.isEmpty || items.any((item) => item.isCachedPreview)) return;
    if (!await _ensureDetectionModelSelected()) return;
    _setState(() => _submitting = true);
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
      if (mounted) _setState(() => _submitting = false);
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
      if (item.isCachedPreview) {
        throw StateError('预览快照尚未刷新，不能修改识别结果。');
      }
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
      _setState(() {
        _cacheMarkedSpeciesTypes(speciesName, speciesType);
        _putPreviewMetadataCache(merged.path, merged);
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
      if (items.any((item) => item.isCachedPreview)) {
        throw StateError('预览快照尚未刷新，不能修改识别结果。');
      }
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
      _setState(() {
        _cacheMarkedSpeciesTypes(speciesName, speciesType);
        for (final item in updatedItems) {
          _putPreviewMetadataCache(item.path, item);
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
      if (update.isCachedPreview) continue;
      final index = indexes?[previewPathKey(update.path)];
      if (indexes != null && index == null) continue;
      final item = index == null
          ? _mergeValidationUpdate(update, update)
          : _previewItems[index].mergeValidationUpdate(update);
      _previewChangeVersions.recordItemUpdate(item);
      merged.add(item);
    }
    if (merged.isEmpty) return;
    _setState(() {
      for (final item in merged) {
        _putPreviewMetadataCache(item.path, item);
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
    final savedQuickMarkRevision = _savedQuickMarkRevision;
    if (mounted) {
      _setState(() => _settings = current.copyWith(settings: nextSettings));
    }
    final saved = await _enqueueSettingsWrite(
      () => widget.apiClient.saveSettings(patch),
    );
    if (mounted &&
        startRevision == _startSettingsRevision &&
        quickRevision == _quickMarkSaveRevision &&
        _pendingQuickMarkPatch == null) {
      _setState(() {
        _settings = _preserveQuickMarkUsage(
          _settingsFromWrite(saved),
          savedQuickMarkRevision,
        );
      });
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
    unawaited(
      ExternalTargetLauncher.open(path).then<void>(
        (_) {},
        onError: (Object error) {
          _showSnackBar('无法打开文件：$error');
        },
      ),
    );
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

  void _selectTab(int index) {
    if (!mounted || _selectedIndex == index) return;
    final wasShowingResults = _selectedIndex == 1 || _selectedIndex == 2;
    _setState(() {
      _selectedIndex = index;
      if (index == 3) _settingsRequested = true;
    });
    if (index == 1 || index == 2) {
      unawaited(
        _refreshVisibleResultsPage(cameFromResultsPage: wasShowingResults),
      );
    }
  }
}
