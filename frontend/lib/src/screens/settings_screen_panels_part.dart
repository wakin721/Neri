part of 'settings_screen.dart';

extension _SettingsPanels on SettingsScreenState {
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
                  ? '查看学习记录，调整 TGEF 自动全量拟合或回退原模型'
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
    _setState(() {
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
    if (selected != null && mounted) {
      _set(previewCacheLimitSettingKey, selected);
    }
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

    _setState(() => _clearingCache = true);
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
      if (mounted) _setState(() => _clearingCache = false);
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
      _setState(() {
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
}
