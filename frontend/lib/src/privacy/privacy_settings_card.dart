import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../api_client.dart';
import '../widgets/expressive_dialog.dart';
import '../widgets/settings_progress_indicator.dart';
import '../widgets/settings_section.dart';
import 'privacy_consent_dialog.dart';
import 'privacy_status.dart';

const privacyEnableButtonKey = Key('privacy-enable-button');
const privacyDisableButtonKey = Key('privacy-disable-button');
const privacyCopyDeviceIdButtonKey = Key('privacy-copy-device-id-button');

class PrivacySettingsCard extends StatefulWidget {
  const PrivacySettingsCard({
    required this.apiClient,
    this.onStatusChanged,
    this.isActive = true,
    super.key,
  });

  final NeriApiClient apiClient;
  final ValueChanged<PrivacyStatus>? onStatusChanged;
  final bool isActive;

  @override
  State<PrivacySettingsCard> createState() => _PrivacySettingsCardState();
}

class _PrivacySettingsCardState extends State<PrivacySettingsCard> {
  PrivacyStatus? _status;
  bool _loading = true;
  bool _mutating = false;
  bool _refreshing = false;
  int _requestGeneration = 0;
  Timer? _refreshTimer;
  String? _error;

  @override
  void initState() {
    super.initState();
    _startRefreshing();
  }

  void _startRefreshing() {
    if (!widget.isActive) return;
    unawaited(_refresh());
    _refreshTimer = Timer.periodic(
      privacyStatusRefreshInterval,
      (_) => unawaited(_refresh()),
    );
  }

  @override
  void didUpdateWidget(covariant PrivacySettingsCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.isActive == widget.isActive) return;
    _refreshTimer?.cancel();
    _requestGeneration++;
    _startRefreshing();
  }

  @override
  void dispose() {
    _refreshTimer?.cancel();
    super.dispose();
  }

  Future<void> _refresh() async {
    if (!mounted || !widget.isActive || _refreshing || _mutating) return;
    _refreshing = true;
    final generation = ++_requestGeneration;
    try {
      final status = await widget.apiClient.fetchPrivacyStatus();
      if (generation == _requestGeneration) _setStatus(status);
    } catch (error) {
      if (mounted && generation == _requestGeneration) {
        setState(() => _error = '读取隐私状态失败，将自动重试：$error');
      }
    } finally {
      _refreshing = false;
      if (mounted) setState(() => _loading = false);
    }
  }

  void _setStatus(PrivacyStatus status) {
    if (!mounted) return;
    _requestGeneration++;
    setState(() {
      _status = status;
      _error = null;
    });
    widget.onStatusChanged?.call(status);
  }

  Future<void> _mutate(Future<PrivacyStatus> Function() operation) async {
    if (_mutating) return;
    _requestGeneration++;
    setState(() {
      _mutating = true;
      _error = null;
    });
    try {
      _setStatus(await operation());
    } catch (error) {
      if (mounted) setState(() => _error = '更新隐私设置失败：$error');
    } finally {
      if (mounted) setState(() => _mutating = false);
    }
  }

  Future<void> _openConsent() async {
    final status = await showDialog<PrivacyStatus>(
      context: context,
      barrierDismissible: false,
      builder: (dialogContext) => PrivacyConsentDialog(
        showCloseApp: false,
        onCancel: () => Navigator.of(dialogContext).pop(),
        onCloseApp: () => Navigator.of(dialogContext).pop(),
        onSave: (enabled) =>
            widget.apiClient.savePrivacyStatus(trainingEnabled: enabled),
        onSaved: (saved) => Navigator.of(dialogContext).pop(saved),
      ),
    );
    if (status != null) _setStatus(status);
  }

  Future<void> _clearQueue() async {
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (dialogContext) {
        final scheme = Theme.of(dialogContext).colorScheme;
        final compact = MediaQuery.sizeOf(dialogContext).width < 520;
        return AlertDialog(
          insetPadding: EdgeInsets.symmetric(
            horizontal: compact ? 16 : 32,
            vertical: 24,
          ),
          title: const NeriDialogTitle(
            icon: Icons.delete_sweep_rounded,
            title: '清除待处理任务？',
            danger: true,
          ),
          content: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 420),
            child: const Text('将丢弃尚未上传和等待重试的任务；已完成的记录与空照片配额会保留。'),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(dialogContext).pop(false),
              child: const Text('取消'),
            ),
            FilledButton(
              style: FilledButton.styleFrom(
                backgroundColor: scheme.error,
                foregroundColor: scheme.onError,
              ),
              onPressed: () => Navigator.of(dialogContext).pop(true),
              child: const Text('清除'),
            ),
          ],
        );
      },
    );
    if (confirmed == true) {
      await _mutate(widget.apiClient.clearPrivacyQueue);
    }
  }

  Future<void> _showAgreement() => showPrivacyAgreementDialog(context);

  Future<void> _copyDeviceId() async {
    final status = _status;
    if (status == null || !status.hasDeviceId) return;
    try {
      await Clipboard.setData(ClipboardData(text: status.deviceId));
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(const SnackBar(content: Text('设备匿名 ID 已复制')));
      }
    } catch (error) {
      if (mounted) setState(() => _error = '复制设备匿名 ID 失败：$error');
    }
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final theme = Theme.of(context);
    final status = _status;
    return SettingsSection(
      title: '隐私与数据',
      subtitle: '用户协议、模型改进计划和待处理提交',
      icon: Icons.privacy_tip_rounded,
      child: Padding(
        padding: const EdgeInsets.all(6),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            if (_loading && status == null)
              const Center(
                child: Padding(
                  padding: EdgeInsets.all(20),
                  child: SettingsProgressIndicator(),
                ),
              )
            else if (status == null)
              _PrivacyError(message: _error ?? '隐私状态不可用，将自动重试')
            else ...[
              Container(
                padding: const EdgeInsets.fromLTRB(14, 14, 14, 16),
                decoration: BoxDecoration(
                  color: status.trainingEnabled
                      ? Color.alphaBlend(
                          scheme.primaryContainer.withValues(alpha: 0.52),
                          scheme.surface,
                        )
                      : scheme.surface,
                  borderRadius: const BorderRadius.vertical(
                    top: Radius.circular(20),
                    bottom: Radius.circular(6),
                  ),
                  border: Border.all(
                    color: status.trainingEnabled
                        ? scheme.primary.withValues(alpha: 0.22)
                        : scheme.outlineVariant.withValues(alpha: 0.55),
                  ),
                ),
                child: Row(
                  children: [
                    Container(
                      width: 44,
                      height: 44,
                      decoration: BoxDecoration(
                        color: status.trainingEnabled
                            ? scheme.primaryContainer
                            : scheme.surfaceContainerHighest,
                        borderRadius: const BorderRadius.only(
                          topLeft: Radius.circular(20),
                          topRight: Radius.circular(20),
                          bottomLeft: Radius.circular(6),
                          bottomRight: Radius.circular(20),
                        ),
                      ),
                      child: Icon(
                        status.trainingEnabled
                            ? Icons.cloud_upload_rounded
                            : Icons.cloud_off_rounded,
                        color: status.trainingEnabled
                            ? scheme.onPrimaryContainer
                            : scheme.onSurfaceVariant,
                      ),
                    ),
                    const SizedBox(width: 12),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            status.trainingEnabled ? '模型改进计划已启用' : '模型改进计划未启用',
                            style: theme.textTheme.titleMedium?.copyWith(
                              fontWeight: FontWeight.w700,
                            ),
                          ),
                          const SizedBox(height: 4),
                          Text(
                            '协议版本 ${status.agreementVersion.isEmpty ? '未知' : status.agreementVersion} · ${status.hasCurrentAgreement ? '已同意' : '需重新确认'}',
                            style: theme.textTheme.bodySmall?.copyWith(
                              color: scheme.onSurfaceVariant,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 3),
              Container(
                padding: const EdgeInsets.fromLTRB(16, 12, 8, 14),
                decoration: BoxDecoration(
                  color: scheme.surface,
                  borderRadius: BorderRadius.circular(6),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    Row(
                      children: [
                        Expanded(
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                '设备匿名 ID',
                                style: theme.textTheme.labelMedium?.copyWith(
                                  color: scheme.onSurfaceVariant,
                                  fontWeight: FontWeight.w700,
                                ),
                              ),
                              const SizedBox(height: 2),
                              SelectableText(
                                status.hasDeviceId
                                    ? status.deviceId
                                    : '当前后端未提供 ID，请更新后端',
                                style: theme.textTheme.bodySmall,
                              ),
                            ],
                          ),
                        ),
                        IconButton(
                          key: privacyCopyDeviceIdButtonKey,
                          tooltip: '复制设备匿名 ID',
                          onPressed: status.hasDeviceId ? _copyDeviceId : null,
                          icon: const Icon(Icons.copy_rounded),
                        ),
                      ],
                    ),
                    const SizedBox(height: 4),
                    Text(
                      '申请删除上传照片时，请向 wakin721@outlook.com 提供此 ID。ID 随当前安装保存；清除应用数据或更换设备后可能改变，请提前留存。',
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: scheme.onSurfaceVariant,
                        height: 1.5,
                      ),
                    ),
                    Padding(
                      padding: const EdgeInsets.only(top: 12, right: 8),
                      child: Divider(
                        height: 1,
                        color: scheme.outlineVariant.withValues(alpha: 0.55),
                      ),
                    ),
                    const SizedBox(height: 12),
                    Padding(
                      padding: const EdgeInsets.only(right: 8),
                      child: Wrap(
                        spacing: 8,
                        runSpacing: 8,
                        children: [
                          _PrivacyStat(label: '待处理 ${status.stats.pending}'),
                          _PrivacyStat(label: '上传中 ${status.stats.uploading}'),
                          _PrivacyStat(label: '已上传 ${status.stats.uploaded}'),
                          _PrivacyStat(
                            label: '失败 ${status.stats.failed}',
                            emphasized: status.stats.failed > 0,
                          ),
                          _PrivacyStat(label: '已跳过 ${status.stats.skipped}'),
                        ],
                      ),
                    ),
                    if (_error case final error?) ...[
                      const SizedBox(height: 12),
                      Padding(
                        padding: const EdgeInsets.only(right: 8),
                        child: _PrivacyError(message: error),
                      ),
                    ],
                  ],
                ),
              ),
              const SizedBox(height: 3),
              Container(
                padding: const EdgeInsets.fromLTRB(16, 14, 16, 16),
                decoration: BoxDecoration(
                  color: scheme.surface,
                  borderRadius: const BorderRadius.vertical(
                    top: Radius.circular(6),
                    bottom: Radius.circular(20),
                  ),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    Wrap(
                      spacing: 10,
                      runSpacing: 8,
                      children: [
                        OutlinedButton.icon(
                          onPressed: _mutating ? null : _showAgreement,
                          icon: const Icon(Icons.description_outlined),
                          label: const Text('查看完整协议'),
                        ),
                        if (status.trainingEnabled)
                          FilledButton.tonalIcon(
                            key: privacyDisableButtonKey,
                            onPressed: _mutating
                                ? null
                                : () => _mutate(
                                    () => widget.apiClient.savePrivacyStatus(
                                      trainingEnabled: false,
                                    ),
                                  ),
                            icon: const Icon(
                              Icons.pause_circle_outline_rounded,
                            ),
                            label: const Text('停止参加'),
                          )
                        else
                          FilledButton.icon(
                            key: privacyEnableButtonKey,
                            onPressed: _mutating ? null : _openConsent,
                            icon: const Icon(Icons.volunteer_activism_rounded),
                            label: const Text('了解并选择参加'),
                          ),
                        OutlinedButton.icon(
                          onPressed: _mutating || status.stats.waiting == 0
                              ? null
                              : _clearQueue,
                          icon: const Icon(Icons.delete_sweep_outlined),
                          label: const Text('清除待处理任务'),
                        ),
                      ],
                    ),
                    const SizedBox(height: 12),
                    Text(
                      '停止参加会在下一次传输前取消等待中或进行中的任务。远程未完成上传创建满 20 分钟后进入清理；已完成照片、YOLO 标注和类别文件自修订创建起最长保存 365 天，故障导致的到期清理会在服务恢复后重试。也可联系 wakin721@outlook.com 申请提前删除。',
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: scheme.onSurfaceVariant,
                        height: 1.5,
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

class _PrivacyStat extends StatelessWidget {
  const _PrivacyStat({required this.label, this.emphasized = false});

  final String label;
  final bool emphasized;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
      decoration: BoxDecoration(
        color: emphasized
            ? scheme.errorContainer.withValues(alpha: 0.72)
            : scheme.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(6),
      ),
      child: Text(
        label,
        style: Theme.of(context).textTheme.labelMedium?.copyWith(
          color: emphasized ? scheme.onErrorContainer : scheme.onSurfaceVariant,
          fontWeight: FontWeight.w600,
        ),
      ),
    );
  }
}

class _PrivacyError extends StatelessWidget {
  const _PrivacyError({required this.message});

  final String message;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Container(
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: scheme.errorContainer,
        borderRadius: BorderRadius.circular(16),
      ),
      child: Row(
        children: [
          Icon(
            Icons.error_outline_rounded,
            color: scheme.onErrorContainer,
            size: 20,
          ),
          const SizedBox(width: 10),
          Expanded(
            child: Text(
              message,
              style: TextStyle(color: scheme.onErrorContainer),
            ),
          ),
        ],
      ),
    );
  }
}
