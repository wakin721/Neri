const Object _unsetSettingsValue = Object();

class NeriSettings {
  const NeriSettings({
    required this.appTitle,
    required this.appVersion,
    required this.supportedImageExtensions,
    required this.supportedVideoExtensions,
    required this.modelDirectory,
    required this.classificationModelDirectory,
    required this.availableModels,
    required this.availableClassificationModels,
    required this.speciesTypes,
    required this.settings,
    required this.gpuAvailable,
    required this.missingYoloDependencies,
    this.gpuProbeFresh = true,
    this.pytorchAvailable = true,
    this.litertAvailable = false,
    this.detectionReady = true,
    this.nvidiaGpuAvailable = false,
    this.tensorrtAvailable = false,
    this.tensorrtEncoderAvailable = false,
    this.tensorrtModelPath,
    this.selectedModel,
    this.selectedClassificationModel,
  });

  factory NeriSettings.fromJson(Map<String, dynamic> json) {
    return NeriSettings(
      appTitle: json['app_title'] as String? ?? 'Neri',
      appVersion: json['app_version'] as String? ?? '',
      supportedImageExtensions:
          (json['supported_image_extensions'] as List<dynamic>? ??
                  const <dynamic>[])
              .map((item) => item.toString())
              .toList(),
      supportedVideoExtensions:
          (json['supported_video_extensions'] as List<dynamic>? ??
                  const <dynamic>[])
              .map((item) => item.toString())
              .toList(),
      modelDirectory: json['model_directory'] as String? ?? 'res/model/detect',
      classificationModelDirectory:
          json['classification_model_directory'] as String? ?? 'res/model/cls',
      availableModels:
          (json['available_models'] as List<dynamic>? ?? const <dynamic>[])
              .whereType<Map<String, dynamic>>()
              .map(ModelInfo.fromJson)
              .toList(),
      availableClassificationModels:
          (json['available_classification_models'] as List<dynamic>? ??
                  const <dynamic>[])
              .whereType<Map<String, dynamic>>()
              .map(ModelInfo.fromJson)
              .toList(),
      selectedModel: json['selected_model'] as String?,
      selectedClassificationModel:
          json['selected_classification_model'] as String?,
      speciesTypes: (json['species_types'] as Map<String, dynamic>? ?? const {})
          .map((key, value) => MapEntry(key, value.toString())),
      settings: Map<String, dynamic>.from(
        json['settings'] as Map<String, dynamic>? ?? const {},
      ),
      gpuProbeFresh: json['gpu_probe_fresh'] as bool? ?? true,
      gpuAvailable: json['gpu_available'] as bool? ?? false,
      missingYoloDependencies:
          (json['missing_yolo_dependencies'] as List<dynamic>? ??
                  const <dynamic>[])
              .map((item) => item.toString())
              .toList(),
      pytorchAvailable: json['pytorch_available'] as bool? ?? true,
      litertAvailable: json['litert_available'] as bool? ?? false,
      nvidiaGpuAvailable: json['nvidia_gpu_available'] as bool? ?? false,
      tensorrtAvailable: json['tensorrt_available'] as bool? ?? false,
      tensorrtEncoderAvailable:
          json['tensorrt_encoder_available'] as bool? ?? false,
      tensorrtModelPath: _normalizedOptionalString(json['tensorrt_model_path']),
      detectionReady:
          json['detection_ready'] as bool? ??
          ((json['missing_yolo_dependencies'] as List<dynamic>? ??
                  const <dynamic>[])
              .isEmpty),
    );
  }

  final String appTitle;
  final String appVersion;
  final List<String> supportedImageExtensions;
  final List<String> supportedVideoExtensions;
  final String modelDirectory;
  final String classificationModelDirectory;
  final List<ModelInfo> availableModels;
  final List<ModelInfo> availableClassificationModels;
  final String? selectedModel;
  final String? selectedClassificationModel;
  final Map<String, String> speciesTypes;
  final Map<String, dynamic> settings;
  final bool gpuProbeFresh;
  final bool gpuAvailable;
  final List<String> missingYoloDependencies;
  final bool pytorchAvailable;
  final bool litertAvailable;
  final bool detectionReady;
  final bool nvidiaGpuAvailable;
  final bool tensorrtAvailable;
  final bool tensorrtEncoderAvailable;
  final String? tensorrtModelPath;

  NeriSettings copyWith({
    String? appTitle,
    String? appVersion,
    List<String>? supportedImageExtensions,
    List<String>? supportedVideoExtensions,
    String? modelDirectory,
    String? classificationModelDirectory,
    List<ModelInfo>? availableModels,
    List<ModelInfo>? availableClassificationModels,
    String? selectedModel,
    String? selectedClassificationModel,
    Map<String, String>? speciesTypes,
    Map<String, dynamic>? settings,
    bool? gpuProbeFresh,
    bool? gpuAvailable,
    List<String>? missingYoloDependencies,
    bool? pytorchAvailable,
    bool? litertAvailable,
    bool? detectionReady,
    bool? nvidiaGpuAvailable,
    bool? tensorrtAvailable,
    bool? tensorrtEncoderAvailable,
    Object? tensorrtModelPath = _unsetSettingsValue,
  }) {
    return NeriSettings(
      appTitle: appTitle ?? this.appTitle,
      appVersion: appVersion ?? this.appVersion,
      supportedImageExtensions:
          supportedImageExtensions ?? this.supportedImageExtensions,
      supportedVideoExtensions:
          supportedVideoExtensions ?? this.supportedVideoExtensions,
      modelDirectory: modelDirectory ?? this.modelDirectory,
      classificationModelDirectory:
          classificationModelDirectory ?? this.classificationModelDirectory,
      availableModels: availableModels ?? this.availableModels,
      availableClassificationModels:
          availableClassificationModels ?? this.availableClassificationModels,
      selectedModel: selectedModel ?? this.selectedModel,
      selectedClassificationModel:
          selectedClassificationModel ?? this.selectedClassificationModel,
      speciesTypes: speciesTypes ?? this.speciesTypes,
      settings: settings ?? this.settings,
      gpuProbeFresh: gpuProbeFresh ?? this.gpuProbeFresh,
      gpuAvailable: gpuAvailable ?? this.gpuAvailable,
      missingYoloDependencies:
          missingYoloDependencies ?? this.missingYoloDependencies,
      pytorchAvailable: pytorchAvailable ?? this.pytorchAvailable,
      litertAvailable: litertAvailable ?? this.litertAvailable,
      detectionReady: detectionReady ?? this.detectionReady,
      nvidiaGpuAvailable: nvidiaGpuAvailable ?? this.nvidiaGpuAvailable,
      tensorrtAvailable: tensorrtAvailable ?? this.tensorrtAvailable,
      tensorrtEncoderAvailable:
          tensorrtEncoderAvailable ?? this.tensorrtEncoderAvailable,
      tensorrtModelPath: identical(tensorrtModelPath, _unsetSettingsValue)
          ? this.tensorrtModelPath
          : tensorrtModelPath as String?,
    );
  }
}

class ModelInfo {
  const ModelInfo({
    required String name,
    required this.path,
    this.sizeBytes,
    String? source,
    this.kind = 'detect',
    this.backend = 'yolo',
    this.architecture,
    this.featureDim,
    this.requiresDetector = false,
    this.supportsVideoFast = true,
    this.supportsVideoAll = true,
    this.checkpointPath,
    this.encoderBackend,
    this.learningFamilyId,
    this.inferenceRecipe,
    this.localLearningMode,
    this.tensorrtEncoderCompatible = false,
  }) : rawName = name,
       source = source ?? 'user',
       hasExplicitSource = source != null;

  factory ModelInfo.fromJson(Map<String, dynamic> json) {
    return ModelInfo(
      name: json['name'] as String? ?? '',
      path: json['path'] as String? ?? '',
      sizeBytes: json['size_bytes'] as int?,
      source: json['source'] as String?,
      kind: json['kind'] as String? ?? 'detect',
      backend: json['backend'] as String? ?? 'yolo',
      architecture: json['architecture'] as String?,
      featureDim: (json['feature_dim'] as num?)?.toInt(),
      requiresDetector: json['requires_detector'] as bool? ?? false,
      supportsVideoFast: json['supports_video_fast'] as bool? ?? true,
      supportsVideoAll: json['supports_video_all'] as bool? ?? true,
      checkpointPath: json['checkpoint_path'] as String?,
      encoderBackend: json['encoder_backend'] as String?,
      learningFamilyId: _normalizedOptionalString(json['learning_family_id']),
      inferenceRecipe: _normalizedOptionalString(json['inference_recipe']),
      localLearningMode: _normalizedOptionalString(json['local_learning_mode']),
      tensorrtEncoderCompatible:
          json['tensorrt_encoder_compatible'] as bool? ?? false,
    );
  }

  final String rawName;
  final String path;
  final int? sizeBytes;
  final String source;
  final String kind;
  final bool hasExplicitSource;
  final String backend;
  final String? architecture;
  final int? featureDim;
  final bool requiresDetector;
  final bool supportsVideoFast;
  final bool supportsVideoAll;
  final String? checkpointPath;
  final String? encoderBackend;
  final String? learningFamilyId;
  final String? inferenceRecipe;
  final String? localLearningMode;
  final bool tensorrtEncoderCompatible;

  bool get isDinoV3 => backend == 'dinov3';
  bool get isLiteRt => backend == 'litert' || encoderBackend == 'litert';
  bool get isDino => isDinoV3;
  bool get isDinoClassifier => isDino && kind == 'cls';
  bool get usesFrozenClassifier =>
      inferenceRecipe == 'dual_evidence_c1' || inferenceRecipe == 'tgef';
  bool get usesLocalCandidateLearning =>
      localLearningMode == 'candidate_memory_v1';
  bool get supportsDinoLearning =>
      isDinoV3 &&
      (!usesFrozenClassifier ||
          (inferenceRecipe == 'tgef' && usesLocalCandidateLearning));

  String get sourceLabel => switch (source) {
    'bundled' => '内置模型',
    'sync' => 'NeriCloud',
    _ => '用户模型',
  };
  String get displayName => '$sourceLabel / $rawName';
  String get name => hasExplicitSource ? displayName : rawName;
  String get selectorLabel {
    final base = rawName.trim();
    if (!isLiteRt) return base;
    if (base.toLowerCase().contains('litert')) return base;
    return '$base·LiteRT';
  }
}

String? _normalizedOptionalString(dynamic value) {
  if (value is! String) return null;
  final trimmed = value.trim();
  return trimmed.isEmpty ? null : trimmed;
}

class ModelClassInfo {
  const ModelClassInfo({
    required this.id,
    required this.name,
    required this.displayName,
  });

  factory ModelClassInfo.fromJson(Map<String, dynamic> json) {
    return ModelClassInfo(
      id: json['id'] as int? ?? 0,
      name: json['name'] as String? ?? '',
      displayName: json['display_name'] as String? ?? '',
    );
  }

  final int id;
  final String name;
  final String displayName;

  String get label => displayName.isEmpty ? name : displayName;
}
