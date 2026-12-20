import 'settings.dart';

const modelAccelerationSettingKey = 'model_acceleration';
const modelAccelerationAuto = 'auto';
const modelAccelerationLitert = 'litert';
const modelAccelerationPytorch = 'pytorch';
const modelAccelerationTensorrtFp16 = 'tensorrt_fp16';
const tensorRtInputSize = 640;

const _labels = {
  modelAccelerationAuto: '自动',
  modelAccelerationLitert: 'LiteRT',
  modelAccelerationPytorch: 'PyTorch',
  modelAccelerationTensorrtFp16: 'TensorRT FP16',
};

String normalizeModelAcceleration(Object? value) {
  final mode = value is String ? value.trim().toLowerCase() : '';
  return _labels.containsKey(mode) ? mode : modelAccelerationAuto;
}

String modelAccelerationModeFromSettings(NeriSettings? settings) =>
    normalizeModelAcceleration(settings?.settings[modelAccelerationSettingKey]);

bool tensorRtRuntimeReady(NeriSettings? settings) =>
    settings != null &&
    settings.nvidiaGpuAvailable &&
    settings.tensorrtAvailable &&
    (settings.tensorrtModelPath?.trim().isNotEmpty ?? false);

String classificationEncoderBackend({
  required NeriSettings? settings,
  required ModelInfo? model,
  required String? configuredMode,
}) {
  if (model == null) return 'none';
  if (model.isLiteRt) return 'litert';
  final mode = normalizeModelAcceleration(configuredMode);
  final allowTensorRt =
      mode == modelAccelerationAuto || mode == modelAccelerationTensorrtFp16;
  if (allowTensorRt &&
      settings?.tensorrtEncoderAvailable == true &&
      model.tensorrtEncoderCompatible) {
    return 'tensorrt';
  }
  return 'pytorch';
}

String _basename(String path) => path.replaceAll('\\', '/').split('/').last;
String _stem(String path) =>
    _basename(path).toLowerCase().replaceFirst(RegExp(r'\.(pt|tflite|litert)$'), '');

List<ModelInfo> detectionModelsForSelection(NeriSettings? settings, {String? mode}) {
  var models = settings?.availableModels ?? const <ModelInfo>[];
  final enginePath = settings?.tensorrtModelPath?.trim() ?? '';
  if (tensorRtRuntimeReady(settings) && !models.any((m) => m.path == enginePath)) {
    // The background probe can deliver Larch before the next catalog refresh.
    models = [...models, ModelInfo(name: _basename(enginePath), path: enginePath)];
  }
  if (mode == modelAccelerationLitert) {
    return models.where((m) => m.isLiteRt).toList();
  }
  if (mode == modelAccelerationPytorch) {
    return models.where((m) => !m.isLiteRt).toList();
  }
  if (mode != null && tensorRtRuntimeReady(settings)) {
    return models.where((m) => m.path == enginePath).toList();
  }
  return models;
}

Set<String> selectableDetectionModelPaths(NeriSettings settings) =>
    {for (final m in detectionModelsForSelection(settings)) m.path};

ModelInfo? detectionModelForPath(NeriSettings? settings, String? path) {
  if (path == null || path.isEmpty) return null;
  for (final model in detectionModelsForSelection(settings)) {
    if (model.path == path || model.checkpointPath == path) return model;
  }
  return null;
}

class ModelAccelerationOptionInfo {
  const ModelAccelerationOptionInfo(this.value, [this.unavailableReason, this.menuReason]);

  final String value;
  final String? unavailableReason;
  final String? menuReason;
  bool get enabled => unavailableReason == null;
  String get label => _labels[value]!;
  String get menuLabel {
    final reason = menuReason ?? unavailableReason;
    return reason == null ? label : '$label · $reason';
  }
}

ModelAccelerationOptionInfo _option(NeriSettings? settings, String mode) {
  if (mode == modelAccelerationAuto) return ModelAccelerationOptionInfo(mode);
  if (settings == null) return ModelAccelerationOptionInfo(mode, '正在读取配置');
  if (mode == modelAccelerationTensorrtFp16) {
    if (!settings.nvidiaGpuAvailable) {
      return ModelAccelerationOptionInfo(mode, '未检测到可用 NVIDIA GPU', '需 NVIDIA GPU');
    }
    if (!tensorRtRuntimeReady(settings)) {
      return ModelAccelerationOptionInfo(mode, '缺少匹配的 Larch 引擎', '引擎不可用');
    }
    return ModelAccelerationOptionInfo(mode);
  }
  if (mode == modelAccelerationLitert && !settings.litertAvailable) {
    return ModelAccelerationOptionInfo(mode, 'LiteRT 运行库不可用', '运行库不可用');
  }
  if (mode == modelAccelerationPytorch && !settings.pytorchAvailable) {
    return ModelAccelerationOptionInfo(mode, 'PyTorch 依赖未安装', '依赖未安装');
  }
  if (!settings.detectionReady ||
      (mode == modelAccelerationPytorch && settings.missingYoloDependencies.isNotEmpty)) {
    return ModelAccelerationOptionInfo(mode, '探测依赖未就绪');
  }
  if (detectionModelsForSelection(settings, mode: mode).isEmpty) {
    return ModelAccelerationOptionInfo(mode, '缺少探测模型');
  }
  return ModelAccelerationOptionInfo(mode);
}

List<ModelAccelerationOptionInfo> modelAccelerationOptions(NeriSettings? settings) =>
    [for (final mode in _labels.keys) _option(settings, mode)];

String preferredDetectionModelPath({
  required NeriSettings? settings,
  required String? currentPath,
  required String? requestedMode,
}) {
  final current = currentPath?.trim() ?? '';
  if (settings == null || current.isEmpty) return current;
  final mode = normalizeModelAcceleration(requestedMode);
  if (mode == modelAccelerationAuto || mode == modelAccelerationTensorrtFp16) {
    return tensorRtRuntimeReady(settings) ? settings.tensorrtModelPath!.trim() : current;
  }
  final models = detectionModelsForSelection(settings, mode: mode);
  if (models.isEmpty) return current;
  for (final model in models) {
    if (model.path == current || model.checkpointPath == current) return model.path;
  }
  final stem = _stem(current);
  return models.firstWhere((m) => _stem(m.path) == stem, orElse: () => models.first).path;
}

class ResolvedModelAcceleration {
  const ResolvedModelAcceleration(this.modelPath, this.effectiveBackend, this.unavailableReason);

  final String modelPath;
  final String effectiveBackend;
  final String? unavailableReason;
  bool get tensorRtActive => effectiveBackend == 'tensorrt';

  String currentBackendText(bool fp16) {
    if (modelPath.isEmpty) return '未启用探测模型';
    final name = switch (effectiveBackend) {
      'tensorrt' => 'TensorRT FP16',
      'litert' => 'LiteRT',
      _ => fp16 ? 'PyTorch FP16' : 'PyTorch',
    };
    return '当前后端 · $name';
  }

  String get statusText {
    if (modelPath.isEmpty) return '未启用探测模型';
    if (tensorRtActive) return '探测后端 · TensorRT FP16 · Larch · 输入 640';
    final backend = effectiveBackend == 'litert' ? 'LiteRT' : 'PyTorch';
    final suffix = unavailableReason == null ? '' : ' · $unavailableReason';
    return '探测后端 · $backend$suffix';
  }
}

ResolvedModelAcceleration resolveModelAccelerationPreview({
  required NeriSettings? settings,
  required String? configuredMode,
  required String? selectedModelPath,
}) {
  final mode = normalizeModelAcceleration(configuredMode);
  final path = preferredDetectionModelPath(
    settings: settings, currentPath: selectedModelPath, requestedMode: mode,
  );
  if (path.isEmpty) return const ResolvedModelAcceleration('', 'none', null);
  final preferEngine = mode == modelAccelerationAuto || mode == modelAccelerationTensorrtFp16;
  if (preferEngine && tensorRtRuntimeReady(settings)) {
    return ResolvedModelAcceleration(path, 'tensorrt', null);
  }
  final lite = detectionModelForPath(settings, path)?.isLiteRt ??
      RegExp(r'\.(tflite|litert)$', caseSensitive: false).hasMatch(path);
  final reason = _option(settings, preferEngine ? modelAccelerationTensorrtFp16 : mode).unavailableReason;
  return ResolvedModelAcceleration(path, lite ? 'litert' : 'pytorch', reason);
}
