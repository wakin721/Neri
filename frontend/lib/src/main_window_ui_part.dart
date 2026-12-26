part of 'main_window.dart';

extension _MainWindowUi on _MainWindowState {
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
      preload: tabIndex == 3 && _settingsRequested,
      refreshKey: tabIndex == 3
          ? (
              _settings,
              _closeBehavior,
              _autoGroupInferredBurstSize,
              _backendReady,
              _backendStartupGeneration,
              widget.apiClient,
              widget.themeNotifier,
              _canOpenGuide,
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
    _setState(() {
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
    _setState(() {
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
    _setState(() {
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
    _setState(() {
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
      final savedQuickMarkRevision = _savedQuickMarkRevision;
      final snapshot = _settings;
      if (snapshot == null) return;
      saveRevision = _startSettingsRevision;
      try {
        final response = await _enqueueSettingsWrite(() {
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
            ..remove(_MainWindowState._quickMarkUsageCountsKey)
            ..remove(_MainWindowState._quickMarkRecentHistoryKey)
            ..['selected_model'] = detectionModel
            ..['selected_classification_model'] = classificationModel
            ..['video_mode'] = _effectiveVideoMode()
            ..['vid_stride'] = _videoStride()
            ..['use_fp16'] = _useFp16;
          return widget.apiClient.saveSettings(nextSettings);
        });
        if (!mounted) return;
        _setState(() {
          final saved = _settingsFromWrite(response);
          final merged = _preserveQuickMarkUsage(saved, savedQuickMarkRevision);
          if (saveRevision == _startSettingsRevision &&
              quickRevision == _quickMarkSaveRevision) {
            final selectedModelPath = preferredDetectionModelPath(
              settings: saved,
              currentPath: _selectedModelPath,
              requestedMode: modelAccelerationModeFromSettings(saved),
            );
            _selectedModelPath = selectedModelPath;
            _settings = _withDetectionModelSelection(merged, selectedModelPath);
            _videoMode = _effectiveVideoMode();
            return;
          }
          final latestSettings = Map<String, dynamic>.from(merged.settings)
            ..['selected_model'] = _selectedModelPath ?? ''
            ..['selected_classification_model'] =
                _selectedClassificationModelPath ?? ''
            ..['video_mode'] = _effectiveVideoMode()
            ..['vid_stride'] = _videoStride()
            ..['use_fp16'] = _useFp16;
          _settings = merged.copyWith(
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
      onConfidenceChanged: (value) => _setState(() => _confidence = value),
      iou: _iou,
      onIouChanged: (value) => _setState(() => _iou = value),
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

  bool get _canOpenGuide =>
      !_guideOpen &&
      !_loading &&
      _settings != null &&
      _privacyStatus?.isConsentComplete == true;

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
      onRecoverBackendAfterMaintenanceInterruption:
          _recoverBackendAfterMaintenanceInterruption,
      onOpenDinoCandidateValidation: _openDinoCandidateValidation,
      onManageCameraMemory: _manageCameraMemory,
      onOpenGuide: _canOpenGuide ? _openGuide : null,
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
    _setState(() {
      _dinoValidationPaths = normalized;
      _dinoValidationRequestedCount = normalized.length;
      _selectedIndex = 2;
    });
    unawaited(_refreshVisibleResultsPage());
  }

  void _clearDinoCandidateValidation() {
    if (!mounted) return;
    _setState(() {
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
    _setState(() {
      _directoryScope.select(path);
      _selectedPreviewIndex = 0;
      _previewContentVersion++;
    });
    unawaited(_saveBrowseDirectory(_inputController.text.trim(), path));
    _reviewQuality.schedule(_directoryScope.inputPath, _directoryScope.items);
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
    _reviewQuality.cancel();
    _previewRefreshRequestId++;
    _setState(() => _directorySwitching = true);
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
      // Paint feedback before changing the contents. Slow scans and validation
      // preparation keep the feedback visible until their results are ready.
      await WidgetsBinding.instance.endOfFrame;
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
            root != _inputController.text.trim()) {
          return;
        }
        if (path != null && !_directoryScope.directories.contains(path)) return;
      }
      if (!mounted ||
          _closeFlowBlocksBackendStartup ||
          root != _inputController.text.trim()) {
        return;
      }
      _applyDirectorySelection(path);
      if (_previewLoading ||
          _previewReadFailed ||
          _currentPreviewScopeHasCachedItems ||
          _previewLoadedScopePath != root) {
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
      if (mounted) _setState(() => _directorySwitching = false);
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
    // Leave room below the AppBar so long menus scroll instead of covering it.
    final maxMenuHeight =
        (MediaQuery.sizeOf(context).height -
                MediaQuery.paddingOf(context).vertical -
                MediaQuery.viewInsetsOf(context).vertical -
                kToolbarHeight -
                24)
            .clamp(0.0, 480.0);
    void toggle(MenuController controller) =>
        controller.isOpen ? controller.close() : controller.open();
    const key = ValueKey('directory-scope-selector');
    return MenuAnchor(
      controller: _directoryMenuController,
      onOpen: () => _setState(() {}),
      onClose: () => _setState(() {}),
      alignmentOffset: const Offset(0, 8),
      style: appDropdownMenuStyle(context).copyWith(
        alignment: AlignmentDirectional.bottomStart,
        maximumSize: WidgetStatePropertyAll(
          Size(double.infinity, maxMenuHeight),
        ),
      ),
      menuChildren: [
        if (_directoryMenuController.isOpen)
          for (final path in [null, ..._directoryScope.directories])
            MenuItemButton(
              style: appMenuItemStyle(
                context,
                selected: path == _directoryScope.selected,
              ),
              leadingIcon: path == _directoryScope.selected
                  ? const Icon(Icons.check_rounded)
                  : const SizedBox(width: 24),
              onPressed: enabled
                  ? () => unawaited(_selectBrowseDirectory(path))
                  : null,
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 360),
                child: Text(
                  path == null ? '全部目录' : _directoryScope.label(path),
                  overflow: TextOverflow.ellipsis,
                ),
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
      readOnlyDetail: identical(selectedItem, _readOnlyPreviewDetail?.source)
          ? _readOnlyPreviewDetail?.detail
          : null,
      speciesTypes: _settings?.speciesTypes ?? const <String, String>{},
      useCombinedConfidence:
          _selectedModelPath?.trim().isNotEmpty == true &&
          _selectedClassificationModelPath?.trim().isNotEmpty == true,
      showDetections: _previewShowDetections,
      onShowDetectionsChanged: (value) =>
          _setState(() => _previewShowDetections = value),
      selectedSpeciesFilter: _previewSpeciesFilter,
      onSpeciesFilterChanged: (value) =>
          _setState(() => _previewSpeciesFilter = value),
      confidenceThreshold: _previewConfidenceThreshold,
      onConfidenceThresholdChanged: (value) => _setState(
        () => _previewConfidenceSettings[_previewSpeciesFilter] = value,
      ),
      detecting: _previewDetecting,
      loading: _previewLoading,
      loadFailed: _previewReadFailed,
      onDetectCurrentImage: _detectCurrentPreviewImage,
      onSelected: (index, item) {
        _setState(() => _selectedPreviewIndex = index);
        unawaited(_loadPreviewMetadata(item));
      },
      onLoadMetadata: _loadPreviewMetadata,
      onRefresh: () => _refreshPreviewItems(force: true),
      onOpenExternal: _openFileWithSystem,
    );
  }

  void _changeValidationGroupView(ValidationGroupView view) {
    if (_validationGroupView != view) {
      _setState(() => _validationGroupView = view);
      unawaited(_saveValidationFilters());
    }
  }

  Future<void> _saveValidationFilters() async {
    try {
      await _saveSilentSettingsPatch({
        validationFiltersKey: encodeValidationFilters(
          _validationGroupView,
          _validationBoxFilters,
        ),
      });
    } catch (error) {
      if (mounted) _showSnackBar('保存校验筛选设置失败：$error');
    }
  }

  Widget _buildValidationPage() {
    final inputPath = _directoryScope.inputPath;
    final hasDinoFilter = _dinoValidationPaths.isNotEmpty;
    final hasCachedPreview = _currentPreviewScopeHasCachedItems;
    final selectedPreviewItem = _directoryScope.items.isEmpty
        ? null
        : _directoryScope.items[_safePreviewIndex(_directoryScope.items)];
    final readOnlyDetail = _readOnlyPreviewDetail;
    final DetectionItem? readOnlyPreview =
        hasCachedPreview &&
            selectedPreviewItem != null &&
            selectedPreviewItem.isCachedPreview &&
            readOnlyDetail != null &&
            readOnlyDetail.source.isCachedPreview &&
            identical(selectedPreviewItem, readOnlyDetail.source) &&
            selectedPreviewItem.path.trim().isNotEmpty &&
            readOnlyDetail.detail.path.trim().isNotEmpty &&
            isImageFileType(readOnlyDetail.detail.fileType) &&
            previewPathKey(selectedPreviewItem.path) ==
                previewPathKey(readOnlyDetail.detail.path)
        ? readOnlyDetail.detail
        : null;
    if (hasCachedPreview && _previewReadFailed) {
      return WorkspaceEmptyState(
        icon: Icons.cloud_off_rounded,
        message: '临时快照刷新失败，当前仅可浏览预览，暂不可校验；请重试刷新。',
        onRefresh: () => unawaited(_refreshPreviewItems(force: true)),
      );
    }
    final items = hasCachedPreview
        ? const <DetectionItem>[]
        : _validationItemsCache.itemsFor(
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
      reviewQuality: _reviewQuality,
      groupView: _validationGroupView,
      boxFilters: _validationBoxFilters,
      onBoxFiltersChanged: (filters) {
        _validationBoxFilters = filters;
        unawaited(_saveValidationFilters());
      },
      onTargetsChanged: (targets) => _availableGroupTargets.value = targets,
      onShowAllGroups: () => _changeValidationGroupView((
        status: GroupValidationStatus.all,
        order: _validationGroupView.order,
        targets: const ValidationTargets(),
      )),
      interactionBlocked: _directorySwitching || hasCachedPreview,
      apiClient: widget.apiClient,
      inputPath: inputPath,
      rootInputPath: _inputController.text.trim(),
      rootItems: _authoritativePreviewItems,
      exportFormatMode: normalizeExportFormatMode(
        _stringSetting(settings, 'export_format_mode', 'csv'),
      ),
      classificationModelPath: _selectedDinoValidationModelPath(),
      detectionConfidence: _doubleSetting(settings, 'confidence', 0.25),
      videoMode: _effectiveVideoMode(),
      items: items,
      loading: _previewLoading || hasCachedPreview,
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
        _MainWindowState._quickMarkRecentHistoryKey,
        const <String>[],
      ),
      quickMarkUsageCounts: _intMapSetting(
        settings,
        _MainWindowState._quickMarkUsageCountsKey,
      ),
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
    final validationContent =
        hasCachedPreview && readOnlyPreview != null && !_previewReadFailed
        ? Stack(
            fit: StackFit.expand,
            children: [
              validationScreen,
              Positioned.fill(
                child: ValidationReadOnlyPreview(item: readOnlyPreview),
              ),
            ],
          )
        : validationScreen;
    if (!hasDinoFilter) return validationContent;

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
        Expanded(child: validationContent),
      ],
    );
  }

  void _handleAutoGroupInferredBurstSizeChanged(int? value) {
    if (_autoGroupInferredBurstSize == value) return;
    if (!mounted) return;
    _setState(() => _autoGroupInferredBurstSize = value);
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
