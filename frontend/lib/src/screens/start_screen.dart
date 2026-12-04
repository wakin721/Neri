import 'dart:async';

import 'package:flutter/material.dart';
import '../models/job.dart';
import '../models/settings.dart';
import '../models/video_processing_mode.dart';
import '../widgets/app_menu_style.dart';
import '../widgets/input_folder_field.dart';
import '../widgets/expressive_action_button.dart';
import '../widgets/section_card.dart';

const _defaultModelDirectory = 'res/model/detect';
const _defaultClassificationModelDirectory = 'res/model/cls';

ModelInfo? _classificationModelForPath(NeriSettings? settings, String? path) {
  if (path == null || path.isEmpty) return null;
  for (final model
      in settings?.availableClassificationModels ?? const <ModelInfo>[]) {
    if (model.path == path || model.checkpointPath == path) return model;
  }
  return null;
}

ModelInfo? _detectionModelForPath(NeriSettings? settings, String? path) {
  final target = path?.trim() ?? '';
  if (target.isEmpty) return null;
  for (final model in settings?.availableModels ?? const <ModelInfo>[]) {
    if (model.path == target || model.checkpointPath == target) return model;
  }
  return null;
}

String _modelSelectorHelperText({
  required bool enabled,
  required List<ModelInfo> models,
  required String directory,
}) {
  if (!enabled) {
    return '检测依赖未安装，请安装 PyTorch 或放入 LiteRT .tflite 模型';
  }
  if (models.isEmpty) {
    return '未在 $directory 中找到 .pt / .tflite 模型';
  }
  return '扫描 $directory';
}

List<DropdownMenuEntry<String>> _modelDropdownEntries(List<ModelInfo> models) {
  final bundledModels = models
      .where((model) => model.source == 'bundled')
      .toList();
  final userModels = models
      .where((model) => model.source != 'sync' && model.source != 'bundled')
      .toList();
  final cloudModels = models.where((model) => model.source == 'sync').toList();
  return <DropdownMenuEntry<String>>[
    const DropdownMenuEntry<String>(value: '', label: '不使用'),
    if (bundledModels.isNotEmpty) ...[
      const DropdownMenuEntry<String>(
        value: '__neri_header_bundled__',
        label: '内置模型',
        enabled: false,
      ),
      for (final model in bundledModels)
        DropdownMenuEntry<String>(
          value: model.path,
          label: model.selectorLabel,
        ),
    ],
    if (userModels.isNotEmpty) ...[
      const DropdownMenuEntry<String>(
        value: '__neri_header_user__',
        label: '用户模型',
        enabled: false,
      ),
      for (final model in userModels)
        DropdownMenuEntry<String>(
          value: model.path,
          label: model.selectorLabel,
        ),
    ],
    if (cloudModels.isNotEmpty) ...[
      const DropdownMenuEntry<String>(
        value: '__neri_header_sync__',
        label: 'NeriCloud',
        enabled: false,
      ),
      for (final model in cloudModels)
        DropdownMenuEntry<String>(
          value: model.path,
          label: model.selectorLabel,
        ),
    ],
  ];
}

class StartScreen extends StatelessWidget {
  const StartScreen({
    required this.settings,
    required this.inputController,
    required this.selectedModelPath,
    required this.onModelChanged,
    required this.selectedClassificationModelPath,
    required this.onClassificationModelChanged,
    required this.videoMode,
    required this.onVideoModeChanged,
    required this.vidStride,
    required this.onVidStrideChanged,
    required this.useFp16,
    required this.onUseFp16Changed,
    required this.confidence,
    required this.onConfidenceChanged,
    required this.iou,
    required this.onIouChanged,
    required this.submitting,
    required this.onCreateJob,
    required this.onCancelJob,
    required this.onResumeJob,
    required this.onDeleteJob,
    required this.onClearJobs,
    required this.pendingStartJobIds,
    required this.pendingStopJobIds,
    required this.jobs,
    this.onJobExpansionChanged,
    this.onRetryJobDetails,
    this.loadingJobDetailIds = const {},
    this.failedJobDetailIds = const {},
    super.key,
  });

  final NeriSettings? settings;
  final TextEditingController inputController;
  final String? selectedModelPath;
  final ValueChanged<String?> onModelChanged;
  final String? selectedClassificationModelPath;
  final ValueChanged<String?> onClassificationModelChanged;
  final String videoMode;
  final ValueChanged<String> onVideoModeChanged;
  final int vidStride;
  final ValueChanged<int> onVidStrideChanged;
  final bool useFp16;
  final ValueChanged<bool> onUseFp16Changed;
  final double confidence;
  final ValueChanged<double> onConfidenceChanged;
  final double iou;
  final ValueChanged<double> onIouChanged;
  final bool submitting;
  final VoidCallback onCreateJob;
  final ValueChanged<ProcessingJob> onCancelJob;
  final ValueChanged<ProcessingJob> onResumeJob;
  final ValueChanged<ProcessingJob> onDeleteJob;
  final VoidCallback onClearJobs;
  final Set<String> pendingStartJobIds;
  final Set<String> pendingStopJobIds;
  final List<ProcessingJob> jobs;
  final void Function(ProcessingJob, bool)? onJobExpansionChanged;
  final ValueChanged<ProcessingJob>? onRetryJobDetails;
  final Set<String> loadingJobDetailIds;
  final Set<String> failedJobDetailIds;

  @override
  Widget build(BuildContext context) {
    final detectionSettingsEnabled =
        settings == null || settings!.detectionReady;
    return ListView(
      physics: const AlwaysScrollableScrollPhysics(),
      padding: const EdgeInsets.all(16),
      children: [
        _HeroPanel(colorScheme: Theme.of(context).colorScheme),
        _CreateJobCard(
          settings: settings,
          detectionSettingsEnabled: detectionSettingsEnabled,
          inputController: inputController,
          selectedModelPath: selectedModelPath,
          onModelChanged: onModelChanged,
          selectedClassificationModelPath: selectedClassificationModelPath,
          onClassificationModelChanged: onClassificationModelChanged,
          videoMode: videoMode,
          onVideoModeChanged: onVideoModeChanged,
          vidStride: vidStride,
          onVidStrideChanged: onVidStrideChanged,
          useFp16: useFp16,
          onUseFp16Changed: onUseFp16Changed,
          confidence: confidence,
          onConfidenceChanged: onConfidenceChanged,
          iou: iou,
          onIouChanged: onIouChanged,
          submitting: submitting,
          onCreateJob: onCreateJob,
          historyButton: _TaskHistoryButton(source: this),
        ),
      ],
    );
  }
}

class _TaskHistoryButton extends StatefulWidget {
  const _TaskHistoryButton({required this.source});

  final StartScreen source;

  @override
  State<_TaskHistoryButton> createState() => _TaskHistoryButtonState();
}

class _TaskHistoryButtonState extends State<_TaskHistoryButton> {
  late final _snapshot = ValueNotifier<StartScreen>(widget.source);
  DialogRoute<void>? _dialogRoute;

  @override
  void didUpdateWidget(covariant _TaskHistoryButton oldWidget) {
    super.didUpdateWidget(oldWidget);
    // The dialog is a separate route. Publish the existing parent's polling
    // updates after build so open progress and detail panels stay live.
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) _snapshot.value = widget.source;
    });
  }

  @override
  void dispose() {
    final route = _dialogRoute;
    if (route != null) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (route.isActive) route.navigator?.removeRoute(route);
      });
      // A route may still be listening during its closing animation.
      unawaited(route.completed.whenComplete(_snapshot.dispose));
    } else {
      _snapshot.dispose();
    }
    super.dispose();
  }

  Future<void> _showHistory() async {
    if (_dialogRoute != null) return;
    _snapshot.value = widget.source;
    final scrollController = ScrollController();
    final expandedJobIds = <String>{};
    final route = DialogRoute<void>(
      context: context,
      builder: (dialogContext) => Dialog(
        insetPadding: const EdgeInsets.all(16),
        clipBehavior: Clip.antiAlias,
        child: SizedBox(
          width: 960,
          height: MediaQuery.sizeOf(dialogContext).height * 0.85,
          child: Column(
            children: [
              Padding(
                padding: const EdgeInsets.fromLTRB(24, 12, 12, 8),
                child: Row(
                  children: [
                    Expanded(
                      child: Text(
                        '任务历史',
                        style: Theme.of(dialogContext).textTheme.titleLarge,
                      ),
                    ),
                    IconButton(
                      tooltip: '关闭任务历史',
                      onPressed: () => Navigator.of(dialogContext).pop(),
                      icon: const Icon(Icons.close_rounded),
                    ),
                  ],
                ),
              ),
              const Divider(height: 1),
              Expanded(
                child: Padding(
                  padding: const EdgeInsets.all(12),
                  child: Scrollbar(
                    controller: scrollController,
                    thumbVisibility: true,
                    child: Padding(
                      padding: const EdgeInsets.only(right: 8),
                      child: ValueListenableBuilder<StartScreen>(
                        valueListenable: _snapshot,
                        builder: (context, source, _) => _JobsCard(
                          scrollController: scrollController,
                          jobs: source.jobs,
                          expandedJobIds: expandedJobIds,
                          onCancelJob: source.onCancelJob,
                          onResumeJob: source.onResumeJob,
                          onDeleteJob: source.onDeleteJob,
                          onClearJobs: source.onClearJobs,
                          pendingStartJobIds: source.pendingStartJobIds,
                          pendingStopJobIds: source.pendingStopJobIds,
                          onJobExpansionChanged: (job, expanded) {
                            if (expanded) {
                              expandedJobIds.add(job.id);
                            } else {
                              expandedJobIds.remove(job.id);
                            }
                            source.onJobExpansionChanged?.call(job, expanded);
                          },
                          onRetryJobDetails: source.onRetryJobDetails,
                          loadingJobDetailIds: source.loadingJobDetailIds,
                          failedJobDetailIds: source.failedJobDetailIds,
                        ),
                      ),
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
    _dialogRoute = route;
    try {
      await Navigator.of(context, rootNavigator: true).push(route);
    } finally {
      unawaited(route.completed.whenComplete(scrollController.dispose));
      if (mounted) {
        for (final job in widget.source.jobs) {
          if (expandedJobIds.contains(job.id)) {
            widget.source.onJobExpansionChanged?.call(job, false);
          }
        }
        _dialogRoute = null;
      }
    }
  }

  @override
  Widget build(BuildContext context) => IconButton.filledTonal(
    tooltip: '任务历史',
    onPressed: _showHistory,
    style: IconButton.styleFrom(
      fixedSize: const Size.square(48),
      shape: const CircleBorder(),
    ),
    icon: const Icon(Icons.history_rounded),
  );
}

class _HeroPanel extends StatelessWidget {
  const _HeroPanel({required this.colorScheme});

  final ColorScheme colorScheme;

  @override
  Widget build(BuildContext context) {
    return Card.filled(
      margin: const EdgeInsets.only(bottom: 16),
      color: colorScheme.primaryContainer,
      child: Padding(
        padding: const EdgeInsets.all(24),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Container(
              padding: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: colorScheme.primary,
                borderRadius: const BorderRadius.only(
                  topLeft: Radius.circular(28),
                  topRight: Radius.circular(28),
                  bottomLeft: Radius.circular(8),
                  bottomRight: Radius.circular(28),
                ),
              ),
              child: Icon(
                Icons.camera_outdoor_rounded,
                size: 32,
                color: colorScheme.onPrimary,
              ),
            ),
            const SizedBox(height: 12),
            Text(
              '红外相机影像智能处理',
              style: Theme.of(context).textTheme.headlineMedium?.copyWith(
                color: colorScheme.onPrimaryContainer,
              ),
            ),
            const SizedBox(height: 8),
            Text(
              'Neri: NERI Enables Rapid Identification',
              style: Theme.of(context).textTheme.bodyLarge?.copyWith(
                color: colorScheme.onPrimaryContainer,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _CreateJobCard extends StatelessWidget {
  const _CreateJobCard({
    required this.settings,
    required this.detectionSettingsEnabled,
    required this.inputController,
    required this.selectedModelPath,
    required this.onModelChanged,
    required this.selectedClassificationModelPath,
    required this.onClassificationModelChanged,
    required this.videoMode,
    required this.onVideoModeChanged,
    required this.vidStride,
    required this.onVidStrideChanged,
    required this.useFp16,
    required this.onUseFp16Changed,
    required this.confidence,
    required this.onConfidenceChanged,
    required this.iou,
    required this.onIouChanged,
    required this.submitting,
    required this.onCreateJob,
    required this.historyButton,
  });

  final NeriSettings? settings;
  final bool detectionSettingsEnabled;
  final TextEditingController inputController;
  final String? selectedModelPath;
  final ValueChanged<String?> onModelChanged;
  final String? selectedClassificationModelPath;
  final ValueChanged<String?> onClassificationModelChanged;
  final String videoMode;
  final ValueChanged<String> onVideoModeChanged;
  final int vidStride;
  final ValueChanged<int> onVidStrideChanged;
  final bool useFp16;
  final ValueChanged<bool> onUseFp16Changed;
  final double confidence;
  final ValueChanged<double> onConfidenceChanged;
  final double iou;
  final ValueChanged<double> onIouChanged;
  final bool submitting;
  final VoidCallback onCreateJob;
  final Widget historyButton;

  @override
  Widget build(BuildContext context) {
    final fp16Enabled =
        detectionSettingsEnabled && settings?.gpuAvailable == true;
    final classificationInfo = _classificationModelForPath(
      settings,
      selectedClassificationModelPath,
    );
    final dinoNeedsDetector =
        classificationInfo?.requiresDetector == true &&
        (selectedModelPath == null || selectedModelPath!.isEmpty);
    return SectionCard(
      title: '新建处理任务',
      subtitle: '可选择根目录批量处理，也可选择单个子目录；包含所选目录中的所有子目录。',
      icon: Icons.playlist_add_rounded,
      child: Column(
        children: [
          InputFolderField(controller: inputController),
          const SizedBox(height: 12),
          _StartOptionGrid(
            settings: settings,
            enabled: detectionSettingsEnabled,
            selectedModelPath: selectedModelPath,
            onChanged: onModelChanged,
            selectedClassificationModelPath: selectedClassificationModelPath,
            onClassificationModelChanged: onClassificationModelChanged,
            videoMode: videoMode,
            onVideoModeChanged: onVideoModeChanged,
            vidStride: vidStride,
            onVidStrideChanged: onVidStrideChanged,
          ),
          if (settings?.litertAvailable == true &&
              settings?.detectionReady == true &&
              (settings?.pytorchAvailable == false ||
                  (settings?.missingYoloDependencies.isNotEmpty ?? false))) ...[
            const SizedBox(height: 8),
            Text(
              classificationInfo?.encoderBackend == 'litert'
                  ? '使用内置 LiteRT 模型在本机进行目标探测与物种分类。'
                  : '当前使用 LiteRT 本地探测；选择内置分类模型可启用物种识别。',
              style: TextStyle(
                color: Theme.of(context).colorScheme.onSurfaceVariant,
              ),
            ),
          ],
          if (dinoNeedsDetector) ...[
            const SizedBox(height: 8),
            Text(
              '${classificationInfo?.rawName ?? '联合分类模型'} 必须同时选择探测模型后才能开始处理。',
              style: TextStyle(color: Theme.of(context).colorScheme.error),
            ),
          ],
          const SizedBox(height: 12),
          SwitchListTile(
            value: fp16Enabled && useFp16,
            onChanged: fp16Enabled ? onUseFp16Changed : null,
            title: const Text('使用 FP16 加速'),
            subtitle: Text(
              fp16Enabled
                  ? '加速 GPU 检测及 Part-Zoom 神经网络'
                  : '未检测到可用的 NVIDIA GPU，已禁用 FP16',
            ),
          ),
          _ProcessingSlider(
            label: '置信度阈值',
            value: confidence,
            onChanged: detectionSettingsEnabled ? onConfidenceChanged : null,
          ),
          _ProcessingSlider(
            label: 'IOU 阈值',
            value: iou,
            onChanged: detectionSettingsEnabled ? onIouChanged : null,
          ),
          const SizedBox(height: 8),
          Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              Flexible(
                child: ExpressiveActionButton(
                  onPressed:
                      submitting ||
                          dinoNeedsDetector ||
                          !detectionSettingsEnabled
                      ? null
                      : onCreateJob,
                  icon: submitting
                      ? const SizedBox(
                          width: 18,
                          height: 18,
                          child: CircularProgressIndicator(strokeWidth: 2),
                        )
                      : const Icon(Icons.play_arrow_rounded),
                  label: Text(submitting ? '提交中...' : '开始处理'),
                ),
              ),
              const SizedBox(width: 12),
              historyButton,
            ],
          ),
        ],
      ),
    );
  }
}

class _StartOptionGrid extends StatelessWidget {
  const _StartOptionGrid({
    required this.settings,
    required this.enabled,
    required this.selectedModelPath,
    required this.onChanged,
    required this.selectedClassificationModelPath,
    required this.onClassificationModelChanged,
    required this.videoMode,
    required this.onVideoModeChanged,
    required this.vidStride,
    required this.onVidStrideChanged,
  });

  final NeriSettings? settings;
  final bool enabled;
  final String? selectedModelPath;
  final ValueChanged<String?> onChanged;
  final String? selectedClassificationModelPath;
  final ValueChanged<String?> onClassificationModelChanged;
  final String videoMode;
  final ValueChanged<String> onVideoModeChanged;
  final int vidStride;
  final ValueChanged<int> onVidStrideChanged;

  @override
  Widget build(BuildContext context) {
    final classificationInfo = _classificationModelForPath(
      settings,
      selectedClassificationModelPath,
    );
    final detectionInfo = _detectionModelForPath(settings, selectedModelPath);
    final videoInfo = classificationInfo ?? detectionInfo;
    return LayoutBuilder(
      builder: (context, constraints) {
        final columns = constraints.maxWidth >= 1040
            ? 4
            : constraints.maxWidth >= 620
            ? 2
            : 1;
        const spacing = 12.0;
        final itemWidth =
            (constraints.maxWidth - spacing * (columns - 1)) / columns;
        return Wrap(
          spacing: spacing,
          runSpacing: spacing,
          children: [
            SizedBox(
              width: itemWidth,
              child: _ModelSelector(
                settings: settings,
                enabled: enabled,
                selectedModelPath: selectedModelPath,
                onChanged: onChanged,
              ),
            ),
            SizedBox(
              width: itemWidth,
              child: _ClassificationModelSelector(
                settings: settings,
                enabled: enabled,
                selectedClassificationModelPath:
                    selectedClassificationModelPath,
                onChanged: onClassificationModelChanged,
              ),
            ),
            SizedBox(
              width: itemWidth,
              child: _VideoModeSelector(
                enabled: enabled,
                videoMode: videoMode,
                supportsVideoAll: videoInfo?.supportsVideoAll ?? true,
                supportsVideoFast: videoInfo?.supportsVideoFast ?? true,
                isDino: classificationInfo?.isDino == true,
                onChanged: onVideoModeChanged,
              ),
            ),
            SizedBox(
              width: itemWidth,
              child: _VideoStrideSelector(
                enabled: enabled && videoProcessingEnabled(videoMode),
                videoMode: videoMode,
                vidStride: vidStride,
                onChanged: onVidStrideChanged,
              ),
            ),
          ],
        );
      },
    );
  }
}

class _ModelSelector extends StatelessWidget {
  const _ModelSelector({
    required this.settings,
    required this.enabled,
    required this.selectedModelPath,
    required this.onChanged,
  });

  final NeriSettings? settings;
  final bool enabled;
  final String? selectedModelPath;
  final ValueChanged<String?> onChanged;

  @override
  Widget build(BuildContext context) {
    final models = settings?.availableModels ?? const <ModelInfo>[];
    final modelDirectory = settings?.modelDirectory ?? _defaultModelDirectory;
    final selectedValue =
        selectedModelPath == null || selectedModelPath!.isEmpty
        ? ''
        : (models.any((model) => model.path == selectedModelPath)
              ? selectedModelPath
              : '');

    return AppFormMenu<String>(
      value: selectedValue,
      enabled: enabled,
      label: '探测模型',
      helperText: _modelSelectorHelperText(
        enabled: enabled,
        models: models,
        directory: modelDirectory,
      ),
      leadingIcon: const Icon(Icons.memory_rounded),
      options: _modelDropdownEntries(models),
      onSelected: onChanged,
    );
  }
}

class _ClassificationModelSelector extends StatelessWidget {
  const _ClassificationModelSelector({
    required this.settings,
    required this.enabled,
    required this.selectedClassificationModelPath,
    required this.onChanged,
  });

  final NeriSettings? settings;
  final bool enabled;
  final String? selectedClassificationModelPath;
  final ValueChanged<String?> onChanged;

  @override
  Widget build(BuildContext context) {
    final models =
        settings?.availableClassificationModels ?? const <ModelInfo>[];
    final modelDirectory =
        settings?.classificationModelDirectory ??
        _defaultClassificationModelDirectory;
    final selectedValue =
        selectedClassificationModelPath == null ||
            selectedClassificationModelPath!.isEmpty
        ? ''
        : (models.any((model) => model.path == selectedClassificationModelPath)
              ? selectedClassificationModelPath
              : '');

    return AppFormMenu<String>(
      value: selectedValue,
      enabled: enabled,
      label: '分类模型',
      helperText: _modelSelectorHelperText(
        enabled: enabled,
        models: models,
        directory: modelDirectory,
      ),
      leadingIcon: const Icon(Icons.account_tree_rounded),
      options: _modelDropdownEntries(models),
      onSelected: onChanged,
    );
  }
}

class _VideoModeSelector extends StatelessWidget {
  const _VideoModeSelector({
    required this.enabled,
    required this.videoMode,
    required this.supportsVideoAll,
    required this.supportsVideoFast,
    required this.isDino,
    required this.onChanged,
  });

  final bool enabled;
  final String videoMode;
  final bool supportsVideoAll;
  final bool supportsVideoFast;
  final bool isDino;
  final ValueChanged<String> onChanged;

  @override
  Widget build(BuildContext context) {
    final normalized = normalizeVideoProcessingMode(videoMode);
    final selectedValue =
        !supportsVideoFast && normalized == videoProcessingModeFast ||
            !supportsVideoAll && normalized == videoProcessingModeAll
        ? (supportsVideoFast
              ? videoProcessingModeFast
              : videoProcessingModeSkip)
        : normalized;
    final helperText = !supportsVideoFast && !supportsVideoAll
        ? '所选分类模型处理完整照片序列，任务中跳过视频'
        : isDino
        ? '当前联合模型仅支持抽帧快速识别或跳过视频'
        : switch (selectedValue) {
            videoProcessingModeFast => '抽帧批量识别',
            videoProcessingModeSkip => '任务中忽略视频文件',
            _ => '按帧间隔追踪',
          };
    return AppFormMenu<String>(
      value: selectedValue,
      enabled: enabled,
      label: '视频处理模式',
      helperText: helperText,
      leadingIcon: const Icon(Icons.video_collection_rounded),
      options: [
        DropdownMenuEntry<String>(
          value: videoProcessingModeAll,
          label: '全部识别',
          enabled: supportsVideoAll,
        ),
        DropdownMenuEntry<String>(
          value: videoProcessingModeFast,
          label: '快速识别',
          enabled: supportsVideoFast,
        ),
        const DropdownMenuEntry<String>(
          value: videoProcessingModeSkip,
          label: '跳过视频',
        ),
      ],
      onSelected: (value) {
        if (value != null) onChanged(value);
      },
    );
  }
}

class _VideoStrideSelector extends StatelessWidget {
  const _VideoStrideSelector({
    required this.enabled,
    required this.videoMode,
    required this.vidStride,
    required this.onChanged,
  });

  final bool enabled;
  final String videoMode;
  final int vidStride;
  final ValueChanged<int> onChanged;

  @override
  Widget build(BuildContext context) {
    final minimum = videoMode == videoProcessingModeFast ? 3 : 1;
    final selectedValue = vidStride.clamp(minimum, 30).toInt();
    return AppFormMenu<int>(
      value: selectedValue,
      enabled: enabled,
      label: '视频跳帧',
      helperText: videoProcessingEnabled(videoMode)
          ? '快速识别包含首帧、中间帧和末帧；全部识别使用帧间隔'
          : '跳过视频时不可用',
      leadingIcon: const Icon(Icons.skip_next_rounded),
      options: [
        for (var value = minimum; value <= 30; value++)
          DropdownMenuEntry<int>(value: value, label: value.toString()),
      ],
      onSelected: (value) {
        if (value != null) onChanged(value);
      },
    );
  }
}

class _ProcessingSlider extends StatelessWidget {
  const _ProcessingSlider({
    required this.label,
    required this.value,
    required this.onChanged,
  });

  final String label;
  final double value;
  final ValueChanged<double>? onChanged;

  @override
  Widget build(BuildContext context) {
    return Row(
      children: [
        SizedBox(width: 96, child: Text(label)),
        Expanded(
          child: Slider(
            value: value,
            divisions: 100,
            label: value.toStringAsFixed(2),
            onChanged: onChanged,
          ),
        ),
        Text(value.toStringAsFixed(2)),
      ],
    );
  }
}

class _JobsCard extends StatelessWidget {
  const _JobsCard({
    required this.scrollController,
    required this.jobs,
    required this.expandedJobIds,
    required this.onCancelJob,
    required this.onResumeJob,
    required this.onDeleteJob,
    required this.onClearJobs,
    required this.pendingStartJobIds,
    required this.pendingStopJobIds,
    required this.onJobExpansionChanged,
    required this.onRetryJobDetails,
    required this.loadingJobDetailIds,
    required this.failedJobDetailIds,
  });

  final ScrollController scrollController;
  final List<ProcessingJob> jobs;
  final Set<String> expandedJobIds;
  final void Function(ProcessingJob, bool)? onJobExpansionChanged;
  final ValueChanged<ProcessingJob>? onRetryJobDetails;
  final Set<String> loadingJobDetailIds;
  final Set<String> failedJobDetailIds;
  final ValueChanged<ProcessingJob> onCancelJob;
  final ValueChanged<ProcessingJob> onResumeJob;
  final ValueChanged<ProcessingJob> onDeleteJob;
  final VoidCallback onClearJobs;
  final Set<String> pendingStartJobIds;
  final Set<String> pendingStopJobIds;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final jobIndices = {
      for (var i = 0; i < jobs.length; i++) jobs[i].id: i + 1,
    };
    return Card.filled(
      color: scheme.surfaceContainerLow,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.all(Radius.circular(28)),
      ),
      clipBehavior: Clip.antiAlias,
      child: ScrollConfiguration(
        behavior: ScrollConfiguration.of(context).copyWith(scrollbars: false),
        child: CustomScrollView(
          key: const PageStorageKey('task-history-scroll'),
          controller: scrollController,
          slivers: [
            SliverPadding(
              padding: const EdgeInsets.all(20),
              sliver: SliverList.builder(
                itemCount: jobs.length + 2,
                findChildIndexCallback: (key) => key is PageStorageKey<String>
                    ? jobIndices[key.value]
                    : null,
                itemBuilder: (context, index) {
                  if (index == 0) return _buildHeader(context);
                  if (index <= jobs.length) {
                    return _buildJobTile(context, jobs[index - 1]);
                  }
                  return jobs.isEmpty
                      ? const Text('创建任务后，处理进度和识别结果会显示在这里。')
                      : Padding(
                          padding: const EdgeInsets.only(top: 8),
                          child: OutlinedButton.icon(
                            onPressed: () => _confirmClearJobs(context),
                            icon: const Icon(Icons.delete_sweep_outlined),
                            label: const Text('清除所有任务'),
                          ),
                        );
                },
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildHeader(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    return Padding(
      padding: const EdgeInsets.only(bottom: 20),
      child: Row(
        children: [
          Container(
            width: 44,
            height: 44,
            decoration: BoxDecoration(
              color: scheme.primaryContainer,
              borderRadius: BorderRadius.circular(16),
            ),
            child: Icon(
              Icons.insights_rounded,
              color: scheme.onPrimaryContainer,
            ),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text('任务进度', style: theme.textTheme.titleLarge),
                const SizedBox(height: 4),
                Text(
                  jobs.isEmpty ? '暂无任务' : '自动每 2 秒刷新一次',
                  style: theme.textTheme.bodyMedium?.copyWith(
                    color: scheme.onSurfaceVariant,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildJobTile(BuildContext context, ProcessingJob job) {
    final runtimeText = _jobRuntimeText(job);
    return ExpansionTile(
      key: PageStorageKey<String>(job.id),
      // Restore expansion before the tile attaches its change listener.
      initiallyExpanded: expandedJobIds.contains(job.id),
      onExpansionChanged: (expanded) =>
          onJobExpansionChanged?.call(job, expanded),
      leading: Icon(_jobIcon(job.state)),
      title: Text(job.inputDir, maxLines: 1, overflow: TextOverflow.ellipsis),
      subtitle: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          if (job.message.isNotEmpty) ...[
            Text(job.message, maxLines: 1, overflow: TextOverflow.ellipsis),
            const SizedBox(height: 8),
          ],
          LinearProgressIndicator(value: _jobProgressValue(job)),
          if (runtimeText.isNotEmpty) ...[
            const SizedBox(height: 6),
            Text(
              runtimeText,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: Theme.of(context).textTheme.bodySmall,
            ),
          ],
        ],
      ),
      trailing: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Chip(label: Text('${job.processed}/${job.total}')),
          if (job.isActive) ...[
            const SizedBox(width: 8),
            IconButton(
              tooltip: '停止任务',
              onPressed: () => onCancelJob(job),
              icon: const Icon(Icons.stop_circle_outlined),
            ),
          ] else if (job.canResume || job.canRetryFailed) ...[
            const SizedBox(width: 8),
            IconButton(
              tooltip: job.canRetryFailed ? '重试失败文件' : '继续任务',
              onPressed: () => onResumeJob(job),
              icon: const Icon(Icons.play_circle_outline_rounded),
            ),
          ],
          const SizedBox(width: 8),
          IconButton(
            tooltip: '删除任务',
            onPressed: () => _confirmDeleteJob(context, job),
            icon: const Icon(Icons.delete_outline_rounded),
          ),
        ],
      ),
      children: [Builder(builder: (_) => _buildJobDetails(job))],
    );
  }

  Widget _buildJobDetails(ProcessingJob job) {
    const previewLimit = 12;
    final failedResults = <DetectionItem>[];
    final successfulResults = <DetectionItem>[];
    var failedResultCount = 0;
    for (final item in job.results) {
      if (item.error?.trim().isNotEmpty ?? false) {
        failedResultCount++;
        if (failedResults.length < previewLimit) failedResults.add(item);
      } else if (successfulResults.length < previewLimit) {
        successfulResults.add(item);
      }
    }
    final visibleResults = [
      ...failedResults,
      ...successfulResults.take(previewLimit - failedResults.length),
    ];
    final hiddenResultCount = job.results.length - visibleResults.length;
    final hiddenFailureCount = failedResultCount - failedResults.length;
    final knownFailureCount = job.failedCount > failedResultCount
        ? job.failedCount
        : failedResultCount;
    return Column(
      children: [
        if (loadingJobDetailIds.contains(job.id))
          const ListTile(
            leading: SizedBox.square(
              dimension: 20,
              child: CircularProgressIndicator(strokeWidth: 2),
            ),
            title: Text('正在加载任务结果'),
          ),
        if (failedJobDetailIds.contains(job.id))
          ListTile(
            title: const Text('任务结果加载失败'),
            trailing: TextButton(
              onPressed: () => onRetryJobDetails?.call(job),
              child: const Text('重试'),
            ),
          ),
        if (job.error != null)
          ListTile(
            leading: const Icon(Icons.error_outline_rounded),
            title: Text(job.error!),
          ),
        if (job.state == 'completed' && knownFailureCount > 0)
          ListTile(
            leading: const Icon(Icons.warning_amber_rounded),
            title: Text('$knownFailureCount 个文件处理失败'),
            subtitle: job.canRetryFailed ? const Text('可仅重新处理这些失败文件') : null,
            trailing: job.canRetryFailed
                ? TextButton(
                    onPressed: () => onResumeJob(job),
                    child: const Text('重试失败文件'),
                  )
                : null,
          ),
        ...visibleResults.map((item) {
          final error = item.error?.trim();
          final hasError = error != null && error.isNotEmpty;
          return ListTile(
            leading: hasError ? const Icon(Icons.error_outline_rounded) : null,
            title: Text(item.filename),
            subtitle: Text(
              hasError
                  ? error
                  : item.species.isEmpty
                  ? (item.dateTaken ?? item.path)
                  : item.species.join('、'),
            ),
            trailing: hasError || item.confidence == null
                ? null
                : Text(item.confidence!.toStringAsFixed(2)),
          );
        }),
        if (hiddenFailureCount > 0)
          ListTile(
            leading: const Icon(Icons.error_outline_rounded),
            title: Text('还有 $hiddenFailureCount 个失败文件未展开显示'),
            subtitle: job.canRetryFailed
                ? Text('“重试失败文件”会一次处理全部 $knownFailureCount 个失败项。')
                : null,
          )
        else if (hiddenResultCount > 0)
          ListTile(title: Text('还有 $hiddenResultCount 条结果未在此处展开显示。')),
      ],
    );
  }

  double? _jobProgressValue(ProcessingJob job) {
    if (pendingStopJobIds.contains(job.id) ||
        (pendingStartJobIds.contains(job.id) && job.state != 'running')) {
      return null;
    }
    if (job.total == 0 && job.isActive) return null;
    if (job.isSummarizing) return job.sequenceProgress;
    return job.progress;
  }

  String _jobRuntimeText(ProcessingJob job) {
    final parts = <String>[];
    if (job.isSummarizing) {
      parts.add('序列汇总 · ${job.sequenceStage}');
      if (job.sequenceTotal > 0) {
        parts.add(
          '${job.sequenceProcessed}/${job.sequenceTotal}'
          ' (${(job.sequenceProgress! * 100).round()}%)',
        );
      }
    }
    if (!job.isSummarizing && job.speed > 0) {
      parts.add('${job.speed.toStringAsFixed(job.speed >= 10 ? 1 : 2)} 个/秒');
    }
    if (job.elapsedSeconds > 0) {
      parts.add('已用 ${_formatDuration(job.elapsedSeconds)}');
    }
    final remaining = job.remainingSeconds;
    if (job.isActive &&
        !job.isSummarizing &&
        remaining != null &&
        remaining.isFinite &&
        remaining >= 0) {
      parts.add('剩余 ${_formatDuration(remaining)}');
    }
    return parts.join(' · ');
  }

  String _formatDuration(double seconds) {
    final totalSeconds = seconds.round();
    if (totalSeconds < 60) return '${totalSeconds}s';
    final minutes = totalSeconds ~/ 60;
    final restSeconds = totalSeconds % 60;
    if (minutes < 60) return '${minutes}m${restSeconds}s';
    final hours = minutes ~/ 60;
    final restMinutes = minutes % 60;
    return '${hours}h${restMinutes}m';
  }

  IconData _jobIcon(String state) {
    return switch (state) {
      'completed' => Icons.check_circle_rounded,
      'failed' => Icons.error_rounded,
      'running' => Icons.sync_rounded,
      'cancelled' => Icons.stop_circle_rounded,
      _ => Icons.schedule_rounded,
    };
  }

  Future<void> _confirmDeleteJob(
    BuildContext context,
    ProcessingJob job,
  ) async {
    final inputPath = job.inputDir.trim().isEmpty ? '未知路径' : job.inputDir;
    final status = job.message.trim();
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('删除任务？'),
        content: Text(
          status.isEmpty
              ? '将从任务进度中删除：\n$inputPath'
              : '将从任务进度中删除：\n$inputPath\n\n当前状态：$status',
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(context).pop(false),
            child: const Text('取消'),
          ),
          FilledButton(
            onPressed: () => Navigator.of(context).pop(true),
            child: const Text('删除'),
          ),
        ],
      ),
    );
    if (confirmed == true) onDeleteJob(job);
  }

  Future<void> _confirmClearJobs(BuildContext context) async {
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('清除所有任务？'),
        content: const Text('所有任务进度都会从列表中移除，正在运行的任务也会被停止。'),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(context).pop(false),
            child: const Text('取消'),
          ),
          FilledButton(
            onPressed: () => Navigator.of(context).pop(true),
            child: const Text('清除'),
          ),
        ],
      ),
    );
    if (confirmed == true) onClearJobs();
  }
}
