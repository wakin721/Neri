import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

import '../api_client.dart';
import 'dino_tgef_adaptation_panel.dart';
import 'expressive_dialog.dart';
import 'rounded_scroll_viewport.dart';
import 'section_card.dart';
import 'settings_progress_indicator.dart';

typedef SpeciesLearningSnapshot = ({
  Map<String, dynamic>? status,
  String? error,
  bool busy,
  bool submitting,
});

String learningStateLabel(Map<String, dynamic> status) =>
    switch (status['state']) {
      'queued' => '等待学习',
      'running' => '正在学习',
      'ready' => '学习已完成',
      'blocked' => '学习暂不可用',
      'failed' => '学习失败',
      _ => '自动学习已就绪',
    };

class DinoSpeciesLearningDialog extends StatelessWidget {
  const DinoSpeciesLearningDialog({
    required this.data,
    required this.onRefresh,
    required this.onRetry,
    required this.onImportCalibration,
    required this.apiClient,
    required this.modelPath,
    required this.onLearningChanged,
    this.onTgefApply,
    super.key,
  });

  final ValueListenable<SpeciesLearningSnapshot> data;
  final VoidCallback onRefresh;
  final VoidCallback onRetry;
  final VoidCallback onImportCalibration;
  final NeriApiClient apiClient;
  final String modelPath;
  final Future<void> Function() onLearningChanged;
  final TgefAdaptationSubmitter? onTgefApply;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    return Dialog(
      insetPadding: const EdgeInsets.all(16),
      clipBehavior: Clip.antiAlias,
      backgroundColor: scheme.surfaceContainerHigh,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(28)),
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 600, maxHeight: 560),
        child: ValueListenableBuilder<SpeciesLearningSnapshot>(
          valueListenable: data,
          builder: (context, snapshot, _) {
            final status = snapshot.status;
            return Column(
              children: [
                Padding(
                  padding: const EdgeInsets.fromLTRB(20, 14, 10, 12),
                  child: Row(
                    children: [
                      const NeriEmblem(Icons.psychology_rounded),
                      const SizedBox(width: 14),
                      Expanded(
                        child: Semantics(
                          header: true,
                          child: Text(
                            '模型学习状态',
                            style: theme.textTheme.titleLarge,
                          ),
                        ),
                      ),
                      IconButton(
                        tooltip: '刷新学习状态',
                        onPressed: snapshot.busy ? null : onRefresh,
                        icon: const Icon(Icons.refresh_rounded),
                      ),
                      IconButton(
                        tooltip: '关闭明细',
                        onPressed: () => Navigator.pop(context),
                        icon: const Icon(Icons.close_rounded),
                      ),
                    ],
                  ),
                ),
                Divider(
                  height: 1,
                  color: scheme.outlineVariant.withValues(alpha: 0.55),
                ),
                Expanded(
                  child: status != null
                      ? _LearningTabs(
                          status: status,
                          stale: snapshot.error != null,
                          submitting: snapshot.submitting,
                          apiClient: apiClient,
                          modelPath: modelPath,
                          onLearningChanged: onLearningChanged,
                          onTgefApply: onTgefApply,
                          overview: _LearningOverview(
                            status: status,
                            error: snapshot.error,
                            onRetry: snapshot.busy ? null : onRetry,
                            onImportCalibration: snapshot.busy
                                ? null
                                : onImportCalibration,
                          ),
                        )
                      : Center(
                          child: snapshot.error == null
                              ? const SettingsProgressIndicator()
                              : SingleChildScrollView(
                                  padding: const EdgeInsets.all(24),
                                  child: Column(
                                    mainAxisSize: MainAxisSize.min,
                                    children: [
                                      Container(
                                        width: 56,
                                        height: 56,
                                        decoration: BoxDecoration(
                                          color: scheme.errorContainer,
                                          borderRadius: BorderRadius.circular(
                                            16,
                                          ),
                                        ),
                                        child: Icon(
                                          Icons.error_outline_rounded,
                                          color: scheme.onErrorContainer,
                                        ),
                                      ),
                                      const SizedBox(height: 12),
                                      Text(
                                        '读取学习状态失败：${snapshot.error}',
                                        textAlign: TextAlign.center,
                                        style: theme.textTheme.bodyMedium
                                            ?.copyWith(color: scheme.error),
                                      ),
                                    ],
                                  ),
                                ),
                        ),
                ),
              ],
            );
          },
        ),
      ),
    );
  }
}

class _LearningOverview extends StatelessWidget {
  const _LearningOverview({
    required this.status,
    required this.error,
    required this.onRetry,
    required this.onImportCalibration,
  });
  final Map<String, dynamic> status;
  final String? error;
  final VoidCallback? onRetry;
  final VoidCallback? onImportCalibration;

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final colors = Theme.of(context).colorScheme;
    final state = status['state'];
    final active = state == 'queued' || state == 'running';
    final failed = state == 'failed' || state == 'blocked';
    final calibration = status['calibration_available'];
    final canImport = calibration == false;
    final canRetry =
        state == 'failed' || (state == 'blocked' && calibration == true);
    final last = DateTime.tryParse(
      status['last_update']?.toString() ?? '',
    )?.toLocal();
    final message = status['message']?.toString() ?? '';
    final reason = status['last_error']?.toString() ?? '';
    final rejection = status['rejection'] as Map? ?? const {};
    final experiment = rejection['gate_mode'] == 'sequence';
    final screened = rejection['screened'] == true;
    final adaptation = status['tgef_adaptation'];
    final adaptationSnapshot = adaptation is Map
        ? TgefAdaptationSnapshot.fromJson(Map<String, dynamic>.from(adaptation))
        : null;
    final localAdaptationActive = adaptationSnapshot?.active == true;
    String threshold(String key) =>
        (rejection[key] as num?)?.toStringAsFixed(3) ?? '未记录';

    Widget metric(String field, String label) => Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
      decoration: BoxDecoration(
        color: colors.surfaceContainer,
        borderRadius: BorderRadius.circular(6),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: [
          Text(
            '${status[field] ?? '—'}',
            style: text.headlineSmall?.copyWith(
              color: colors.primary,
              fontWeight: FontWeight.w700,
            ),
          ),
          Text(
            label,
            style: text.bodySmall?.copyWith(color: colors.onSurfaceVariant),
          ),
        ],
      ),
    );
    final overview = ListView(
      key: const PageStorageKey('learning-overview'),
      padding: EdgeInsets.zero,
      children: [
        SectionCard(
          title: learningStateLabel(status),
          icon: failed
              ? Icons.error_outline_rounded
              : active
              ? Icons.sync_rounded
              : Icons.psychology_rounded,
          subtitle:
              '人工确认或修改物种后在后台自动学习，完成后用于下一次识别。'
              '视频逐框确认可学习：全帧跟踪在已人工确认框中，每视频同轨迹同物种最多取首、中、尾 3 帧；快速模式使用人工确认的已抽帧框。',
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              if (canImport || canRetry)
                Padding(
                  padding: const EdgeInsets.only(bottom: 12),
                  child: Wrap(
                    spacing: 4,
                    runSpacing: 4,
                    children: [
                      if (canImport)
                        FilledButton.tonalIcon(
                          onPressed: onImportCalibration,
                          icon: const Icon(Icons.upload_file_rounded, size: 18),
                          label: const Text('导入校准数据'),
                        ),
                      if (canRetry)
                        FilledButton.tonalIcon(
                          onPressed: onRetry,
                          icon: const Icon(Icons.refresh_rounded, size: 18),
                          label: const Text('重试自动学习'),
                        ),
                    ],
                  ),
                ),
              Wrap(
                spacing: 8,
                runSpacing: 8,
                children: [
                  metric('class_count', '模型物种'),
                  metric('learned_count', '已学习独立样本'),
                  metric('pending_count', '待处理检测框'),
                ],
              ),
              if (active)
                const Padding(
                  padding: EdgeInsets.only(top: 12),
                  child: LinearProgressIndicator(),
                ),
              if (last != null)
                Padding(
                  padding: const EdgeInsets.only(top: 14),
                  child: Text('最近完成：${last.toString().split('.').first}'),
                ),
              if (message.isNotEmpty)
                Padding(
                  padding: const EdgeInsets.only(top: 6),
                  child: Text(message),
                ),
              if (failed && reason.isNotEmpty && !message.contains(reason))
                Padding(
                  padding: const EdgeInsets.only(top: 6),
                  child: Text(reason, style: TextStyle(color: colors.error)),
                ),
              if (error != null)
                Padding(
                  padding: const EdgeInsets.only(top: 6),
                  child: Text(error!, style: TextStyle(color: colors.error)),
                ),
            ],
          ),
        ),
        const SizedBox(height: 8),
        SectionCard(
          title: 'DINO 拒识门限（只读）',
          icon: Icons.tune_rounded,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                experiment
                    ? '实验事件门限 ${threshold('sequence_threshold')}'
                    : '单框门限 ${threshold('box_threshold')}  ·  序列门限 ${threshold('sequence_threshold')}',
                style: text.titleSmall,
              ),
              const SizedBox(height: 6),
              Text(
                screened
                    ? 'TGEF 原始分数和阈值仅供参考，以分层核验决定为准。'
                    : experiment
                    ? '事件分数达到门限才接纳。门限由模型自动校准。'
                    : '单框和序列均达到门限才接纳。门限由模型自动校准。',
                style: text.bodySmall,
              ),
              if (localAdaptationActive)
                Padding(
                  padding: const EdgeInsets.only(top: 6),
                  child: Text(
                    adaptationSnapshot?.isAutoFull == true
                        ? '当前已启用 TGEF 自动全量拟合，新任务加载本地拟合模型，样本变化后自动更新。'
                        : '当前已启用 TGEF 本地增量，自动放行还须通过本地近邻检查。',
                    style: text.bodySmall?.copyWith(color: colors.primary),
                  ),
                ),
            ],
          ),
        ),
      ],
    );
    return RoundedScrollViewport(
      inset: const EdgeInsets.all(12),
      radius: 20,
      child: overview,
    );
  }
}

class _LearningTabs extends StatelessWidget {
  const _LearningTabs({
    required this.status,
    required this.stale,
    required this.submitting,
    required this.apiClient,
    required this.modelPath,
    required this.onLearningChanged,
    required this.onTgefApply,
    required this.overview,
  });
  final Map<String, dynamic> status;
  final bool stale;
  final bool submitting;
  final NeriApiClient apiClient;
  final String modelPath;
  final Future<void> Function() onLearningChanged;
  final TgefAdaptationSubmitter? onTgefApply;
  final Widget overview;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final learned = _speciesCounts(status['learned_species_counts']);
    final pending = _speciesCounts(status['species_counts']);
    final original = (status['original_species'] as List?)
        ?.whereType<String>()
        .toSet();
    final current =
        (status['current_species'] as List?)?.whereType<String>().toSet() ??
        <String>{};
    final withdrawals =
        (status['pending_count'] as int? ?? 0) -
        pending.values.fold(0, (total, count) => total + count);
    final rawAdaptation = status['tgef_adaptation'];
    final adaptation = rawAdaptation is Map
        ? TgefAdaptationSnapshot.fromJson(
            Map<String, dynamic>.from(rawAdaptation),
          )
        : null;
    final showAdaptation = adaptation != null && onTgefApply != null;
    final messages = [
      if (original == null) '未找到基础模型物种清单，以下按物种列出学习记录。',
      if (stale) '刷新失败，显示上次读取的记录。',
      if (status['state'] == 'failed' || status['state'] == 'blocked')
        status['last_error']?.toString() ??
            status['message']?.toString() ??
            '自动学习暂不可用。',
      if (withdrawals > 0) '另有 $withdrawals 个检测框等待撤回。',
    ];

    Widget list(Set<String> names, String emptyText) {
      final sorted = names.toList()
        ..sort((a, b) {
          final byPending = (pending[b] ?? 0).compareTo(pending[a] ?? 0);
          if (byPending != 0) return byPending;
          final byLearned = (learned[b] ?? 0).compareTo(learned[a] ?? 0);
          return byLearned != 0 ? byLearned : a.compareTo(b);
        });
      final header = [...messages, if (sorted.isEmpty) emptyText];
      return Padding(
        padding: const EdgeInsets.all(12),
        child: RoundedScrollCard(
          radius: 20,
          inset: 6,
          child: ListView.builder(
            primary: false,
            padding: EdgeInsets.zero,
            itemCount: header.length + sorted.length,
            itemBuilder: (context, index) {
              if (index < header.length) {
                return Padding(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 12,
                    vertical: 8,
                  ),
                  child: Text(
                    header[index],
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: scheme.onSurfaceVariant,
                    ),
                  ),
                );
              }
              final name = sorted[index - header.length];
              final samples = learned[name] ?? 0;
              final boxes = pending[name] ?? 0;
              final isOriginal = original?.contains(name);
              final summary = [
                if (isOriginal == false)
                  current.contains(name) ? '已加入模型' : '待加入模型',
                if (samples > 0)
                  '${isOriginal == true ? '已补入' : '已学习'} $samples 个独立样本'
                else if (isOriginal == true)
                  '尚未补入样本',
                if (boxes > 0) '待处理 $boxes 个检测框',
              ].join(' · ');
              return Padding(
                padding: const EdgeInsets.only(bottom: 4),
                child: ListTile(
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(6),
                  ),
                  contentPadding: const EdgeInsets.symmetric(horizontal: 12),
                  titleTextStyle: theme.textTheme.titleSmall?.copyWith(
                    color: scheme.onSurface,
                    fontWeight: FontWeight.w600,
                  ),
                  subtitleTextStyle: theme.textTheme.bodySmall?.copyWith(
                    color: scheme.onSurfaceVariant,
                  ),
                  title: Text(name),
                  subtitle: Text(summary),
                ),
              );
            },
          ),
        ),
      );
    }

    final recorded = {...learned.keys, ...pending.keys};
    final added = {...current, ...recorded}.difference(original ?? const {});
    final tabCount = 1 + (showAdaptation ? 1 : 0) + (original == null ? 1 : 2);
    return DefaultTabController(
      length: tabCount,
      child: Column(
        children: [
          RoundedScrollViewport(
            inset: const EdgeInsets.fromLTRB(12, 8, 12, 4),
            radius: 24,
            child: TabBar(
              isScrollable: true,
              tabAlignment: TabAlignment.start,
              dividerColor: Colors.transparent,
              indicatorSize: TabBarIndicatorSize.tab,
              indicator: BoxDecoration(
                color: scheme.secondaryContainer,
                borderRadius: BorderRadius.circular(24),
              ),
              labelColor: scheme.onSecondaryContainer,
              unselectedLabelColor: scheme.onSurfaceVariant,
              labelStyle: theme.textTheme.labelLarge?.copyWith(
                fontWeight: FontWeight.w700,
              ),
              unselectedLabelStyle: theme.textTheme.labelLarge?.copyWith(
                fontWeight: FontWeight.w500,
              ),
              overlayColor: WidgetStatePropertyAll(
                scheme.onSurface.withValues(alpha: 0.06),
              ),
              tabs: [
                const Tab(text: '学习概览'),
                if (showAdaptation) const Tab(text: 'TGEF 本地增量'),
                if (original == null)
                  const Tab(text: '物种记录')
                else ...[
                  Tab(text: '原有物种（${original.length}）'),
                  Tab(text: '新物种（${added.length}）'),
                ],
              ],
            ),
          ),
          Expanded(
            child: TabBarView(
              children: [
                overview,
                if (showAdaptation)
                  DinoTgefAdaptationPanel(
                    snapshot: adaptation,
                    learnedSpeciesCounts: learned,
                    originalSpecies: original,
                    submitting: submitting,
                    apiClient: apiClient,
                    modelPath: modelPath,
                    onLearningChanged: onLearningChanged,
                    onApply: onTgefApply!,
                  ),
                if (original == null)
                  list(recorded, '暂无学习记录。')
                else ...[
                  list(original, '基础模型没有记录原有物种。'),
                  list(added, '暂无新物种学习记录。'),
                ],
              ],
            ),
          ),
        ],
      ),
    );
  }
}

Map<String, int> _speciesCounts(dynamic value) {
  if (value is! Map) return const <String, int>{};
  final counts = <String, int>{};
  value.forEach((key, count) {
    final name = key.toString().trim();
    if (name.isEmpty) return;
    final parsed = count is num
        ? count.toInt()
        : int.tryParse(count?.toString() ?? '') ?? 0;
    counts[name] = parsed;
  });
  return counts;
}
