import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import '../models/job.dart';
import '../models/model_acceleration.dart';
import '../models/settings.dart';
import '../models/video_processing_mode.dart';
import '../widgets/app_menu_style.dart';
import '../widgets/expressive_action_button.dart';
import '../widgets/expressive_dialog.dart';
import '../widgets/rounded_scroll_viewport.dart';
import '../widgets/habitat_banner.dart';
import '../widgets/input_folder_field.dart';
import '../widgets/overflow_marquee.dart';
import '../widgets/onboarding.dart' show OnboardingTargets;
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
  return detectionModelForPath(settings, path);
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
    this.guideTargets,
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

  final OnboardingTargets? guideTargets;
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
    return Padding(
      padding: const EdgeInsets.all(20),
      child: Align(
        alignment: Alignment.topCenter,
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 1320),
          child: RoundedScrollViewport.singleChild(
            radius: 20,
            physics: const AlwaysScrollableScrollPhysics(),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                const HabitatBanner(),
                const SizedBox(height: 16),
                _TaskComposer(
                  guideTargets: guideTargets,
                  settings: settings,
                  detectionSettingsEnabled: detectionSettingsEnabled,
                  inputController: inputController,
                  selectedModelPath: selectedModelPath,
                  onModelChanged: onModelChanged,
                  selectedClassificationModelPath:
                      selectedClassificationModelPath,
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
            ),
          ),
        ),
      ),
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
    HapticFeedback.lightImpact();
    _snapshot.value = widget.source;
    final scrollController = ScrollController();
    final expandedJobIds = <String>{};
    final route = DialogRoute<void>(
      context: context,
      builder: (dialogContext) => ValueListenableBuilder<StartScreen>(
        valueListenable: _snapshot,
        builder: (context, source, _) {
          final fullHeight = MediaQuery.sizeOf(context).height * 0.85;
          final height = source.jobs.isEmpty
              ? math.min(fullHeight, 380.0)
              : fullHeight;
          return Dialog(
            insetPadding: const EdgeInsets.all(16),
            clipBehavior: Clip.none,
            backgroundColor: Colors.transparent,
            shadowColor: Colors.transparent,
            surfaceTintColor: Colors.transparent,
            elevation: 0,
            child: SizedBox(
              width: 960,
              height: height,
              child: Padding(
                padding: const EdgeInsets.all(12),
                child: _JobsCard(
                  scrollController: scrollController,
                  onClose: () => Navigator.of(dialogContext).pop(),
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
          );
        },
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
  Widget build(BuildContext context) {
    final running = widget.source.jobs.where((job) => job.isActive).length;
    return IconButton.filledTonal(
      tooltip: '任务历史',
      onPressed: _showHistory,
      style: IconButton.styleFrom(
        fixedSize: const Size.square(56),
        shape: const CircleBorder(),
      ),
      icon: Badge.count(
        count: running,
        offset: const Offset(0, -6),
        isLabelVisible: running > 0,
        child: Icon(
          Icons.history_rounded,
          semanticLabel: running == 0 ? null : '排队或处理中：$running 个任务',
        ),
      ),
    );
  }
}

class _TaskComposer extends StatelessWidget {
  const _TaskComposer({
    required this.guideTargets,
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
  final OnboardingTargets? guideTargets;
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
    final accelerationMode = modelAccelerationModeFromSettings(settings);
    final accelerationPreview = resolveModelAccelerationPreview(
      settings: settings,
      configuredMode: accelerationMode,
      selectedModelPath: selectedModelPath,
    );
    final tensorRtActive = accelerationPreview.tensorRtActive;
    final classificationInfo = _classificationModelForPath(
      settings,
      selectedClassificationModelPath,
    );
    final hasDetector = selectedModelPath?.trim().isNotEmpty == true;
    final hasClassifier =
        selectedClassificationModelPath?.trim().isNotEmpty == true;
    final dinoNeedsDetector =
        classificationInfo?.requiresDetector == true && !hasDetector;
    final liteRtOnly =
        settings?.litertAvailable == true &&
        settings?.detectionReady == true &&
        (settings?.pytorchAvailable == false ||
            (settings?.missingYoloDependencies.isNotEmpty ?? false));
    final guidance = switch ((hasDetector, hasClassifier)) {
      _ when !detectionSettingsEnabled => '检测环境尚未就绪，请在设置中检查模型和依赖。',
      _ when dinoNeedsDetector =>
        '${classificationInfo?.rawName ?? '联合分类模型'} 必须同时选择探测模型后才能开始处理。',
      _ when liteRtOnly =>
        classificationInfo?.encoderBackend == 'litert'
            ? '使用内置 LiteRT 模型在本机进行目标探测与物种分类。'
            : '当前使用 LiteRT 本地探测；选择内置分类模型可启用物种识别。',
      (false, false) => '开始处理前，请至少选择一个探测模型或分类模型。',
      (true, false) => '仅使用探测模型。选择分类模型后，还可识别物种。',
      (false, true) => '仅使用分类模型，对整张图像进行分类。',
      (true, true) => '先定位图像中的目标，再识别目标的物种。',
    };
    final colors = Theme.of(context).colorScheme;
    final source = SectionCard(
      key: const ValueKey('task-source'),
      title: '新建处理任务',
      subtitle: '选择根目录或单个子目录，自动包含下级目录。',
      icon: Icons.create_new_folder_outlined,
      footer: Semantics(
        liveRegion: true,
        container: true,
        child: Container(
          constraints: const BoxConstraints(minHeight: 44),
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
          decoration: BoxDecoration(
            color: dinoNeedsDetector
                ? colors.errorContainer
                : colors.surfaceContainer,
            borderRadius: BorderRadius.circular(12),
          ),
          child: Row(
            children: [
              Icon(
                dinoNeedsDetector
                    ? Icons.error_outline_rounded
                    : Icons.info_outline_rounded,
                size: 20,
                color: dinoNeedsDetector
                    ? colors.onErrorContainer
                    : colors.primary,
              ),
              const SizedBox(width: 10),
              Expanded(
                child: Text(
                  guidance,
                  style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                    color: dinoNeedsDetector
                        ? colors.onErrorContainer
                        : colors.onSurface,
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
      child: Column(
        children: [
          InputFolderField(
            key: guideTargets?.folder,
            controller: inputController,
          ),
          const SizedBox(height: 16),
          _StartOptionGrid(
            key: guideTargets?.models,
            settings: settings,
            enabled: detectionSettingsEnabled,
            selectedModelPath: selectedModelPath,
            onChanged: onModelChanged,
            modelAcceleration: accelerationMode,
            tensorRtActive: tensorRtActive,
            selectedClassificationModelPath: selectedClassificationModelPath,
            onClassificationModelChanged: onClassificationModelChanged,
            videoMode: videoMode,
            onVideoModeChanged: onVideoModeChanged,
            vidStride: vidStride,
            onVidStrideChanged: onVidStrideChanged,
          ),
        ],
      ),
    );

    final parameters = SectionCard(
      key: const ValueKey('task-parameters'),
      title: '处理参数',
      icon: Icons.tune_rounded,
      footer: Row(
        key: guideTargets?.run,
        children: [
          Expanded(
            child: ExpressiveActionButton(
              onPressed:
                  submitting || dinoNeedsDetector || !detectionSettingsEnabled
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
      child: Material(
        color: colors.surfaceContainer,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
        clipBehavior: Clip.antiAlias,
        child: Padding(
          padding: const EdgeInsets.fromLTRB(12, 4, 12, 10),
          child: Column(
            children: [
              ListTile(
                key: const ValueKey('current-detection-backend'),
                contentPadding: const EdgeInsets.symmetric(horizontal: 4),
                leading: const Icon(Icons.bolt_rounded),
                title: OverflowMarquee(accelerationPreview.currentBackendText(useFp16)),
              ),
              Divider(
                height: 1,
                indent: 4,
                endIndent: 4,
                color: colors.outlineVariant,
              ),
              const SizedBox(height: 8),
              _ProcessingSlider(
                label: '置信度阈值',
                value: confidence,
                onChanged: detectionSettingsEnabled
                    ? onConfidenceChanged
                    : null,
              ),
              _ProcessingSlider(
                label: 'IOU 阈值',
                value: iou,
                onChanged: detectionSettingsEnabled ? onIouChanged : null,
              ),
            ],
          ),
        ),
      ),
    );
    return LayoutBuilder(
      builder: (context, constraints) {
        final scale = MediaQuery.textScalerOf(context).scale(16) / 16;
        final wide = constraints.maxWidth >= 920 * scale.clamp(1.0, 1.35);
        // Keep both subtrees mounted when the window crosses the breakpoint.
        return Flex(
          direction: wide ? Axis.horizontal : Axis.vertical,
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: wide
              ? CrossAxisAlignment.start
              : CrossAxisAlignment.stretch,
          spacing: 16,
          children: [
            Flexible(flex: wide ? 3 : 0, child: source),
            Flexible(flex: wide ? 2 : 0, child: parameters),
          ],
        );
      },
    );
  }
}

class _StartOptionGrid extends StatelessWidget {
  const _StartOptionGrid({
    super.key,
    required this.settings,
    required this.enabled,
    required this.selectedModelPath,
    required this.onChanged,
    required this.modelAcceleration,
    required this.tensorRtActive,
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
  final String modelAcceleration;
  final bool tensorRtActive;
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
    final supportsVideoAll =
        (tensorRtActive || (detectionInfo?.supportsVideoAll ?? true)) &&
        (classificationInfo?.supportsVideoAll ?? true);
    final supportsVideoFast =
        (tensorRtActive || (detectionInfo?.supportsVideoFast ?? true)) &&
        (classificationInfo?.supportsVideoFast ?? true);
    return LayoutBuilder(
      builder: (context, constraints) {
        final scale = MediaQuery.textScalerOf(context).scale(16) / 16;
        final columns = constraints.maxWidth >= 490 * scale ? 2 : 1;
        const spacing = 16.0;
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
                modelAcceleration: modelAcceleration,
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
                supportsVideoAll: supportsVideoAll,
                supportsVideoFast: supportsVideoFast,
                isDino: classificationInfo?.isDino == true,
                classifiesByTrack:
                    classificationInfo?.inferenceRecipe == 'tgef',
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
    required this.modelAcceleration,
    required this.enabled,
    required this.selectedModelPath,
    required this.onChanged,
  });

  final NeriSettings? settings;
  final String modelAcceleration;
  final bool enabled;
  final String? selectedModelPath;
  final ValueChanged<String?> onChanged;

  @override
  Widget build(BuildContext context) {
    final models = detectionModelsForSelection(
      settings,
      mode: modelAcceleration,
    );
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
    required this.classifiesByTrack,
    required this.onChanged,
  });

  final bool enabled;
  final String videoMode;
  final bool supportsVideoAll;
  final bool supportsVideoFast;
  final bool isDino;
  final bool classifiesByTrack;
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
        : isDino && !supportsVideoAll
        ? '当前联合模型仅支持抽帧快速识别或跳过视频'
        : selectedValue == videoProcessingModeAll && classifiesByTrack
        ? '全部识别先追踪视频，再按轨迹分类'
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
          ? videoMode == videoProcessingModeFast
                ? '保留首帧、中间帧和末帧'
                : '按所选帧间隔追踪目标'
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
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final number = value.toStringAsFixed(2);
    return Column(
      children: [
        Row(
          children: [
            Expanded(child: Text(label, style: theme.textTheme.titleMedium)),
            ExcludeSemantics(
              child: DecoratedBox(
                decoration: ShapeDecoration(
                  shape: const StadiumBorder(),
                  color: scheme.secondaryContainer,
                ),
                child: Padding(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 12,
                    vertical: 4,
                  ),
                  child: Text(
                    number,
                    style: theme.textTheme.labelLarge?.copyWith(
                      color: scheme.onSecondaryContainer,
                      fontFeatures: const [FontFeature.tabularFigures()],
                    ),
                  ),
                ),
              ),
            ),
          ],
        ),
        Semantics(
          label: label,
          child: Slider(
            value: value,
            divisions: 100,
            label: number,
            semanticFormatterCallback: (n) => n.toStringAsFixed(2),
            padding: const EdgeInsets.symmetric(horizontal: 10),
            onChanged: onChanged,
          ),
        ),
      ],
    );
  }
}

class _JobsCard extends StatelessWidget {
  const _JobsCard({
    required this.scrollController,
    required this.onClose,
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
  final VoidCallback onClose;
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
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final rowIndices = {
      for (var i = 0; i < jobs.length; i++) 'job-row-${jobs[i].id}': i + 1,
    };
    return Card.filled(
      margin: EdgeInsets.zero,
      color: scheme.surfaceContainerLow,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.all(Radius.circular(28)),
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(
        children: [
          _buildDialogHeader(context),
          Divider(height: 1, color: scheme.outlineVariant),
          Expanded(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: ScrollConfiguration(
                behavior: ScrollConfiguration.of(
                  context,
                ).copyWith(scrollbars: false),
                child: Scrollbar(
                  controller: scrollController,
                  thumbVisibility: true,
                  child: RoundedScrollViewport(
                    inset: const EdgeInsets.symmetric(horizontal: 8),
                    radius: 20,
                    child: CustomScrollView(
                      key: const PageStorageKey('task-history-scroll'),
                      controller: scrollController,
                      slivers: [
                        SliverPadding(
                          padding: const EdgeInsets.symmetric(vertical: 12),
                          sliver: SliverList.builder(
                            itemCount: jobs.length + 2,
                            findChildIndexCallback: (key) =>
                                key is ValueKey<String>
                                ? rowIndices[key.value]
                                : null,
                            itemBuilder: (context, index) {
                              if (index == 0) return _buildHeader(context);
                              if (index <= jobs.length) {
                                final job = jobs[index - 1];
                                return Padding(
                                  key: ValueKey<String>('job-row-${job.id}'),
                                  padding: const EdgeInsets.only(bottom: 12),
                                  child: _buildJobTile(context, job),
                                );
                              }
                              if (jobs.isEmpty) {
                                return _buildEmptyState(context);
                              }
                              return Align(
                                alignment: AlignmentDirectional.centerEnd,
                                child: OutlinedButton.icon(
                                  style: OutlinedButton.styleFrom(
                                    foregroundColor: scheme.error,
                                    side: BorderSide(
                                      color: scheme.outlineVariant,
                                    ),
                                  ),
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
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildDialogHeader(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final running = jobs.where((job) => job.isActive).length;
    final completed = jobs.where((job) => job.state == 'completed').length;
    final failed = jobs.where((job) => job.state == 'failed').length;
    final summary = jobs.isEmpty
        ? '暂无任务记录'
        : [
            '共 ${jobs.length} 项',
            if (running > 0) '$running 项进行中',
            if (completed > 0) '$completed 项已完成',
            if (failed > 0) '$failed 项失败',
          ].join(' · ');
    return Padding(
      padding: const EdgeInsets.fromLTRB(24, 20, 12, 16),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const NeriDialogTitle(
                  icon: Icons.history_rounded,
                  title: '任务历史',
                ),
                const SizedBox(height: 8),
                Padding(
                  padding: const EdgeInsetsDirectional.only(start: 58),
                  child: Text(
                    summary,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodyMedium?.copyWith(
                      color: scheme.onSurfaceVariant,
                    ),
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(width: 8),
          IconButton(
            tooltip: '关闭任务历史',
            onPressed: onClose,
            icon: const Icon(Icons.close_rounded),
          ),
        ],
      ),
    );
  }

  Widget _buildHeader(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    return Padding(
      padding: const EdgeInsets.only(bottom: 16),
      child: Row(
        children: [
          Container(
            width: 36,
            height: 36,
            decoration: BoxDecoration(
              color: scheme.secondaryContainer,
              borderRadius: BorderRadius.circular(12),
            ),
            child: Icon(
              Icons.insights_rounded,
              size: 20,
              color: scheme.onSecondaryContainer,
            ),
          ),
          const SizedBox(width: 10),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Semantics(
                  header: true,
                  child: Text(
                    '任务进度',
                    style: theme.textTheme.titleMedium?.copyWith(
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                ),
                const SizedBox(height: 2),
                Text(
                  jobs.isEmpty ? '暂无任务' : '自动每 2 秒刷新一次',
                  style: theme.textTheme.bodySmall?.copyWith(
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

  Widget _buildEmptyState(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 28),
      decoration: BoxDecoration(
        color: scheme.surfaceContainer,
        borderRadius: BorderRadius.circular(20),
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Container(
            width: 48,
            height: 48,
            decoration: BoxDecoration(
              color: scheme.secondaryContainer,
              borderRadius: BorderRadius.circular(16),
            ),
            child: Icon(
              Icons.history_toggle_off_rounded,
              color: scheme.onSecondaryContainer,
            ),
          ),
          const SizedBox(height: 12),
          Text(
            '创建任务后，处理进度和识别结果会显示在这里。',
            textAlign: TextAlign.center,
            style: theme.textTheme.bodyMedium?.copyWith(
              color: scheme.onSurfaceVariant,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildJobTile(BuildContext context, ProcessingJob job) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final runtimeText = _jobRuntimeText(job);
    final palette = _jobStatePalette(scheme, job.state);
    final compact =
        MediaQuery.sizeOf(context).width < 620 ||
        MediaQuery.textScalerOf(context).scale(14) > 17.5;
    final countPill = Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
      decoration: ShapeDecoration(
        shape: const StadiumBorder(),
        color: palette.$1,
      ),
      child: Text(
        '${job.processed}/${job.total}',
        style: theme.textTheme.labelLarge?.copyWith(
          color: palette.$2,
          fontFeatures: const [FontFeature.tabularFigures()],
        ),
      ),
    );
    final actionButtons = <Widget>[
      if (job.isActive)
        IconButton(
          tooltip: '停止任务',
          color: scheme.error,
          onPressed: () => onCancelJob(job),
          icon: const Icon(Icons.stop_circle_outlined),
        )
      else if (job.canResume || job.canRetryFailed)
        IconButton(
          tooltip: job.canRetryFailed ? '重试失败文件' : '继续任务',
          color: scheme.primary,
          onPressed: () => onResumeJob(job),
          icon: const Icon(Icons.play_circle_outline_rounded),
        ),
      IconButton(
        tooltip: '删除任务',
        color: scheme.onSurfaceVariant,
        onPressed: () => _confirmDeleteJob(context, job),
        icon: const Icon(Icons.delete_outline_rounded),
      ),
    ];
    final subtitle = Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        if (job.message.isNotEmpty) ...[
          Text(job.message, maxLines: 1, overflow: TextOverflow.ellipsis),
          const SizedBox(height: 8),
        ],
        LinearProgressIndicator(
          value: _jobProgressValue(job),
          minHeight: 5,
          borderRadius: BorderRadius.circular(8),
          color: palette.$2,
          backgroundColor: palette.$1,
        ),
        if (runtimeText.isNotEmpty) ...[
          const SizedBox(height: 6),
                  OverflowMarquee(
            runtimeText,
            style: theme.textTheme.bodySmall?.copyWith(
              color: scheme.onSurfaceVariant,
            ),
          ),
        ],
        if (compact) ...[
          const SizedBox(height: 8),
          Wrap(
            spacing: 4,
            runSpacing: 4,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [countPill, ...actionButtons],
          ),
        ],
      ],
    );
    return ExpansionTile(
      key: PageStorageKey<String>(job.id),
      // Restore expansion before the tile attaches its change listener.
      initiallyExpanded: expandedJobIds.contains(job.id),
      onExpansionChanged: (expanded) =>
          onJobExpansionChanged?.call(job, expanded),
      clipBehavior: Clip.antiAlias,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.all(Radius.circular(20)),
        side: BorderSide.none,
      ),
      collapsedShape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.all(Radius.circular(20)),
        side: BorderSide.none,
      ),
      backgroundColor: scheme.surfaceContainer,
      collapsedBackgroundColor: scheme.surfaceContainer,
      iconColor: scheme.onSurfaceVariant,
      collapsedIconColor: scheme.onSurfaceVariant,
      tilePadding: const EdgeInsetsDirectional.fromSTEB(14, 8, 8, 8),
      childrenPadding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
      leading: Container(
        width: 40,
        height: 40,
        decoration: BoxDecoration(
          color: palette.$1,
          borderRadius: BorderRadius.circular(12),
        ),
        child: Icon(_jobIcon(job.state), color: palette.$2, size: 21),
      ),
      title: Text(
        job.inputDir,
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
        style: theme.textTheme.titleMedium?.copyWith(
          fontWeight: FontWeight.w600,
        ),
      ),
      subtitle: subtitle,
      trailing: compact
          ? null
          : Row(
              mainAxisSize: MainAxisSize.min,
              children: [countPill, ...actionButtons],
            ),
      children: [Builder(builder: (context) => _buildJobDetails(context, job))],
    );
  }

  Widget _buildJobDetails(BuildContext context, ProcessingJob job) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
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
    return Material(
      color: scheme.surfaceContainerLowest,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
      clipBehavior: Clip.antiAlias,
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 4),
        child: Column(
          children: [
            if (loadingJobDetailIds.contains(job.id))
              const ListTile(
                contentPadding: EdgeInsets.symmetric(horizontal: 12),
                leading: SizedBox.square(
                  dimension: 20,
                  child: CircularProgressIndicator(strokeWidth: 2),
                ),
                title: Text('正在加载任务结果'),
              ),
            if (failedJobDetailIds.contains(job.id))
              ListTile(
                contentPadding: const EdgeInsets.symmetric(horizontal: 12),
                title: const Text('任务结果加载失败'),
                trailing: TextButton(
                  onPressed: () => onRetryJobDetails?.call(job),
                  child: const Text('重试'),
                ),
              ),
            if (job.error != null)
              ListTile(
                contentPadding: const EdgeInsets.symmetric(horizontal: 12),
                leading: Icon(Icons.error_outline_rounded, color: scheme.error),
                title: Text(job.error!),
              ),
            if (job.state == 'completed' && knownFailureCount > 0)
              ListTile(
                contentPadding: const EdgeInsets.symmetric(horizontal: 12),
                leading: Icon(Icons.warning_amber_rounded, color: scheme.error),
                title: Text('$knownFailureCount 个文件处理失败'),
                subtitle: job.canRetryFailed
                    ? const Text('可仅重新处理这些失败文件')
                    : null,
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
                contentPadding: const EdgeInsets.symmetric(horizontal: 12),
                leading: hasError
                    ? Icon(Icons.error_outline_rounded, color: scheme.error)
                    : null,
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
                contentPadding: const EdgeInsets.symmetric(horizontal: 12),
                leading: Icon(Icons.error_outline_rounded, color: scheme.error),
                title: Text('还有 $hiddenFailureCount 个失败文件未展开显示'),
                subtitle: job.canRetryFailed
                    ? Text('“重试失败文件”会一次处理全部 $knownFailureCount 个失败项。')
                    : null,
              )
            else if (hiddenResultCount > 0)
              ListTile(
                contentPadding: const EdgeInsets.symmetric(horizontal: 12),
                title: Text('还有 $hiddenResultCount 条结果未在此处展开显示。'),
              ),
          ],
        ),
      ),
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

  (Color, Color) _jobStatePalette(ColorScheme scheme, String state) {
    return switch (state) {
      'completed' => (scheme.tertiaryContainer, scheme.onTertiaryContainer),
      'failed' => (scheme.errorContainer, scheme.onErrorContainer),
      'running' => (scheme.primaryContainer, scheme.onPrimaryContainer),
      _ => (scheme.secondaryContainer, scheme.onSecondaryContainer),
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
      builder: (context) {
        final colors = Theme.of(context).colorScheme;
        return AlertDialog(
          scrollable: true,
          title: const NeriDialogTitle(
            icon: Icons.delete_outline_rounded,
            title: '删除任务？',
            danger: true,
          ),
          content: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 460),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Container(
                  padding: const EdgeInsets.all(14),
                  decoration: BoxDecoration(
                    color: colors.surfaceContainerLow,
                    borderRadius: BorderRadius.circular(16),
                  ),
                  child: Row(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Icon(
                        Icons.folder_outlined,
                        color: colors.onSurfaceVariant,
                      ),
                      const SizedBox(width: 10),
                      Expanded(child: Text('将从任务进度中删除：\n$inputPath')),
                    ],
                  ),
                ),
                if (status.isNotEmpty) ...[
                  const SizedBox(height: 12),
                  Text(
                    '当前状态：$status',
                    style: Theme.of(context).textTheme.bodySmall?.copyWith(
                      color: colors.onSurfaceVariant,
                    ),
                  ),
                ],
              ],
            ),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(context).pop(false),
              child: const Text('取消'),
            ),
            FilledButton(
              style: FilledButton.styleFrom(
                backgroundColor: colors.error,
                foregroundColor: colors.onError,
              ),
              onPressed: () {
                HapticFeedback.lightImpact();
                Navigator.of(context).pop(true);
              },
              child: const Text('删除'),
            ),
          ],
        );
      },
    );
    if (confirmed == true) onDeleteJob(job);
  }

  Future<void> _confirmClearJobs(BuildContext context) async {
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) {
        final colors = Theme.of(context).colorScheme;
        return AlertDialog(
          scrollable: true,
          title: const NeriDialogTitle(
            icon: Icons.delete_sweep_outlined,
            title: '清除所有任务？',
            danger: true,
          ),
          content: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 460),
            child: Container(
              padding: const EdgeInsets.all(14),
              decoration: BoxDecoration(
                color: colors.errorContainer,
                borderRadius: BorderRadius.circular(16),
              ),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Icon(
                    Icons.warning_amber_rounded,
                    color: colors.onErrorContainer,
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Text(
                      '所有任务进度都会从列表中移除，正在运行的任务也会被停止。',
                      style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                        color: colors.onErrorContainer,
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(context).pop(false),
              child: const Text('取消'),
            ),
            FilledButton(
              style: FilledButton.styleFrom(
                backgroundColor: colors.error,
                foregroundColor: colors.onError,
              ),
              onPressed: () {
                HapticFeedback.lightImpact();
                Navigator.of(context).pop(true);
              },
              child: const Text('清除'),
            ),
          ],
        );
      },
    );
    if (confirmed == true) onClearJobs();
  }
}
