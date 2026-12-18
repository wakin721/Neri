import 'package:flutter/material.dart';

import '../api_client.dart';
import '../models/model_acceleration.dart';
import '../models/settings.dart';
import 'overflow_marquee.dart';

/// The task selection may point to a user model outside the managed package.
class EnvironmentOverview extends StatefulWidget {
  const EnvironmentOverview({
    super.key,
    required this.apiClient,
    required this.settings,
    required this.classifier,
    required this.classificationPath,
    required this.detectorPath,
    required this.acceleration,
    required this.backendReady,
    required this.backendGeneration,
  });

  final NeriApiClient apiClient;
  final NeriSettings? settings;
  final ModelInfo? classifier;
  final String classificationPath;
  final String detectorPath;
  final String acceleration;
  final bool backendReady;
  final int backendGeneration;

  @override
  State<EnvironmentOverview> createState() => _EnvironmentOverviewState();
}

class _EnvironmentOverviewState extends State<EnvironmentOverview> {
  Future<RuntimeDiagnostics>? _diagnostics;

  @override
  void initState() {
    super.initState();
    _refresh();
  }

  @override
  void didUpdateWidget(EnvironmentOverview oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.backendReady != widget.backendReady ||
        oldWidget.backendGeneration != widget.backendGeneration ||
        oldWidget.apiClient != widget.apiClient) {
      _refresh();
    }
  }

  void _refresh() {
    _diagnostics = widget.backendReady
        ? widget.apiClient.fetchRuntimeDiagnostics()
        : null;
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final settings = widget.settings;
    final model = widget.classifier;
    final selected = widget.classificationPath.isNotEmpty;
    final detector = resolveModelAccelerationPreview(
      settings: settings,
      configuredMode: widget.acceleration,
      selectedModelPath: widget.detectorPath,
    );
    final detectorName = switch (detector.effectiveBackend) {
      'tensorrt' => 'TensorRT FP16 · Larch',
      'litert' => 'LiteRT',
      'pytorch' => 'PyTorch',
      _ => '未启用',
    };
    final classifierBackend = classificationEncoderBackend(
      settings: settings,
      model: model,
      configuredMode: widget.acceleration,
    );
    final classifierName = model == null
        ? (selected ? '待确认' : '未启用')
        : switch (classifierBackend) {
            'tensorrt' => 'TensorRT FP16',
            'litert' => 'LiteRT',
            _ => 'PyTorch',
          };
    final warnings = <String>[
      if (selected && model == null) '找不到已选分类模型，请检查模型路径',
      if (model?.requiresDetector == true && detector.modelPath.isEmpty)
        '当前分类模型需要启用探测',
      if (widget.acceleration == modelAccelerationTensorrtFp16 &&
          !detector.tensorRtActive &&
          detector.modelPath.isNotEmpty)
        '未检测到兼容的 Larch TensorRT 引擎',
      if ((model?.isLiteRt == true || detector.effectiveBackend == 'litert') &&
          settings?.litertAvailable == false)
        '缺少 LiteRT 运行库',
      if (((model != null && !model.isLiteRt) ||
              detector.effectiveBackend == 'pytorch') &&
          settings?.pytorchAvailable == false)
        '缺少 PyTorch 环境',
      if (detector.effectiveBackend == 'pytorch' &&
          settings?.missingYoloDependencies.isNotEmpty == true)
        '缺少探测依赖 ${settings!.missingYoloDependencies.join('、')}',
    ];
    final ready = settings != null && widget.backendReady;
    return Material(
      color: colors.secondaryContainer,
      borderRadius: BorderRadius.circular(22),
      child: Padding(
        padding: const EdgeInsets.all(18),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                CircleAvatar(
                  backgroundColor: colors.onSecondaryContainer,
                  foregroundColor: colors.secondaryContainer,
                  child: const Icon(Icons.view_in_ar_rounded),
                ),
                const SizedBox(width: 14),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        '当前分类模型',
                        style: theme.textTheme.labelLarge?.copyWith(
                          color: colors.onSecondaryContainer,
                        ),
                      ),
                      OverflowMarquee(
                        !ready
                            ? '正在读取模型配置'
                            : model?.rawName ??
                                  (selected ? '模型路径不可用' : '未选择分类模型'),
                        key: const Key('environment-selected-classifier'),
                        style: theme.textTheme.titleLarge?.copyWith(
                          fontWeight: FontWeight.w700,
                          color: colors.onSecondaryContainer,
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ),
            if (ready) ...[
              const SizedBox(height: 14),
              FutureBuilder<RuntimeDiagnostics>(
                future: _diagnostics,
                builder: (context, snapshot) {
                  final runtime = snapshot.data;
                  final gpu = runtime?.gpuDevices ?? const <String>[];
                  final hardware = runtime?.hardwareGpus ?? const <String>[];
                  final devices = gpu.isNotEmpty ? gpu : hardware;
                  final device = devices.isNotEmpty
                      ? devices.join('、')
                      : settings.gpuAvailable
                      ? 'GPU 可用'
                      : 'CPU';
                  final values = [
                    (Icons.memory_rounded, '设备', device),
                    (
                      Icons.center_focus_strong_rounded,
                      '探测后端',
                      widget.acceleration == modelAccelerationTensorrtFp16 &&
                              !detector.tensorRtActive &&
                              detector.modelPath.isNotEmpty
                          ? 'TensorRT 不可用'
                          : detectorName,
                    ),
                    (Icons.category_outlined, '分类特征后端', classifierName),
                  ];
                  return LayoutBuilder(
                    builder: (context, constraints) {
                      final wide =
                          constraints.maxWidth >=
                          MediaQuery.textScalerOf(context).scale(510);
                      return Wrap(
                        spacing: 6,
                        runSpacing: 6,
                        children: [
                          for (final (index, (icon, label, value))
                              in values.indexed)
                            SizedBox(
                              // Give device names room for the GPU model suffix.
                              width: wide
                                  ? (constraints.maxWidth - 12) *
                                        const [0.40, 0.33, 0.27][index]
                                  : constraints.maxWidth,
                              child: DecoratedBox(
                                decoration: BoxDecoration(
                                  color: colors.surface.withValues(alpha: .74),
                                  borderRadius: BorderRadius.circular(14),
                                ),
                                child: Padding(
                                  padding: const EdgeInsets.symmetric(
                                    horizontal: 12,
                                    vertical: 10,
                                  ),
                                  child: MergeSemantics(
                                    child: Row(
                                      children: [
                                        Icon(
                                          icon,
                                          size: 20,
                                          color: colors.primary,
                                        ),
                                        const SizedBox(width: 10),
                                        Expanded(
                                          child: Column(
                                            crossAxisAlignment:
                                                CrossAxisAlignment.start,
                                            children: [
                                              Text(
                                                label,
                                                style: theme
                                                    .textTheme
                                                    .labelMedium
                                                    ?.copyWith(
                                                      color: colors
                                                          .onSurfaceVariant,
                                                    ),
                                              ),
                                              OverflowMarquee(
                                                value,
                                                style:
                                                    theme.textTheme.titleSmall,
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
                      );
                    },
                  );
                },
              ),
              if (warnings.isNotEmpty) ...[
                const SizedBox(height: 10),
                Semantics(
                  liveRegion: true,
                  child: Text(
                    warnings.join('。'),
                    style: theme.textTheme.bodyMedium?.copyWith(
                      color: colors.error,
                    ),
                  ),
                ),
              ],
            ],
          ],
        ),
      ),
    );
  }
}
