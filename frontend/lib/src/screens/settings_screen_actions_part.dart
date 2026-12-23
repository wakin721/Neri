part of 'settings_screen.dart';

extension _SettingsActions on SettingsScreenState {
  Future<void> _checkForUpdates() async {
    if (_checkingForUpdates) return;
    _setState(() => _checkingForUpdates = true);
    try {
      await _save();
      if (!mounted) return;
      await widget.onCheckForUpdates(
        channel: _string('update_channel', 'Preview'),
        downloadSource: _string('update_source', 'auto'),
      );
    } finally {
      if (mounted) _setState(() => _checkingForUpdates = false);
    }
  }

  Future<void> _save() async {
    _autoSaveTimer?.cancel();
    if (_saving || !_dirty) return;
    final saveRevision = _draftRevision;
    _setState(() {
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
        _setState(() {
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
    _setState(() {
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
    _setState(() {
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
