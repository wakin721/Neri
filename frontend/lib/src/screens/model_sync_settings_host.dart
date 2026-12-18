import 'dart:async';

import 'package:flutter/material.dart';

import '../widgets/expressive_dialog.dart';
import '../widgets/notification_card.dart';
import '../widgets/settings_progress_indicator.dart';
import '../api_client.dart';
import '../model_sync_controller.dart';
import '../models/model_sync_status.dart';

class ModelSyncSettingsHost extends StatefulWidget {
  const ModelSyncSettingsHost({
    required this.apiClient,
    required this.enabled,
    required this.onCatalogChanged,
    required this.child,
    this.pollInterval = const Duration(milliseconds: 500),
    super.key,
  });

  final NeriApiClient apiClient;
  final bool enabled;
  final Future<void> Function() onCatalogChanged;
  final Widget child;
  final Duration pollInterval;

  @override
  State<ModelSyncSettingsHost> createState() => _ModelSyncSettingsHostState();
}

class _ModelSyncSettingsHostState extends State<ModelSyncSettingsHost> {
  late ModelSyncController _controller;
  String? _dismissedStatusKey;
  String? _retryError;
  bool _retrying = false;
  bool _loading = false;

  @override
  void initState() {
    super.initState();
    _createController();
  }

  @override
  void didUpdateWidget(covariant ModelSyncSettingsHost oldWidget) {
    super.didUpdateWidget(oldWidget);
    final configurationChanged =
        oldWidget.apiClient != widget.apiClient ||
        oldWidget.pollInterval != widget.pollInterval ||
        (oldWidget.enabled && !widget.enabled);
    if (configurationChanged) {
      _controller.removeListener(_handleStatusChanged);
      _controller.dispose();
      _dismissedStatusKey = null;
      _retryError = null;
      _retrying = false;
      _loading = false;
      _createController();
      return;
    }
    if (oldWidget.enabled != widget.enabled) {
      if (widget.enabled) unawaited(_loadStatus());
    }
  }

  void _createController() {
    _controller = ModelSyncController(
      widget.apiClient,
      pollInterval: widget.pollInterval,
      onCatalogChanged: () => widget.onCatalogChanged(),
    )..addListener(_handleStatusChanged);
    if (widget.enabled) unawaited(_loadStatus());
  }

  Future<void> _loadStatus() async {
    final controller = _controller;
    _loading = true;
    try {
      final initial = await controller.refreshStatus();
      if (initial == null && mounted && controller == _controller) {
        // Keep the existing manual retry available before the first good read.
        _retryError = '尚未读取到模型同步状态';
      }
    } catch (error) {
      if (!mounted || controller != _controller) return;
      setState(() => _retryError = error.toString());
    } finally {
      if (mounted && controller == _controller) {
        setState(() => _loading = false);
      }
    }
  }

  void _handleStatusChanged() {
    if (!mounted) return;
    if (_controller.warning == null &&
        _dismissedStatusKey == 'status-warning') {
      _dismissedStatusKey = null;
    }
    setState(() => _retryError = null);
  }

  String _statusKey(ModelSyncStatus status) {
    final runId = status.runId?.trim();
    if (runId != null && runId.isNotEmpty) return runId;
    return <String>[
      status.state,
      status.manifestId ?? '',
      status.lastSuccessfulSync ?? '',
      status.error ?? '',
    ].join('|');
  }

  String? get _messageKey {
    if (!widget.enabled) return null;
    final status = _controller.status;
    if (status != null && status.state == 'failed') return _statusKey(status);
    return _controller.warning == null ? null : 'status-warning';
  }

  Widget _buildMessage() {
    final key = _messageKey;
    if (key == null || _dismissedStatusKey == key) {
      return const SizedBox.shrink();
    }
    final status = _controller.status;
    if (status == null || status.state != 'failed') {
      return NotificationCard(
        child: Card(
          key: const Key('model-sync-status-warning'),
          child: SizedBox(
            width: 400,
            child: ListTile(
              leading: const Icon(Icons.sync_problem_rounded),
              title: Text(_controller.warning!),
              trailing: IconButton(
                tooltip: '关闭',
                onPressed: _dismissMessage,
                icon: const Icon(Icons.close_rounded),
              ),
            ),
          ),
        ),
      );
    }
    return _ModelSyncMessageCard(
      status: status,
      retryError: _retryError,
      retrying: _retrying,
      onClose: _dismissMessage,
      onRetry: () => unawaited(_retrySync()),
    );
  }

  void _dismissMessage() {
    setState(() => _dismissedStatusKey = _messageKey);
  }

  Future<void> _retrySync() async {
    if (!widget.enabled || _retrying || _controller.status?.isActive == true) {
      return;
    }
    final controller = _controller;
    _dismissedStatusKey = null;
    setState(() {
      _retryError = null;
      _retrying = true;
    });
    try {
      await controller.runNow();
    } catch (error) {
      if (mounted && controller == _controller) {
        setState(() => _retryError = error.toString());
      }
    } finally {
      if (mounted && controller == _controller) {
        setState(() => _retrying = false);
      }
    }
  }

  @override
  void dispose() {
    _controller.removeListener(_handleStatusChanged);
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return _ModelSyncScope(
      status: _controller.status,
      enabled: widget.enabled,
      loading:
          _loading || (_controller.reconnecting && _controller.warning != null),
      retrying: _retrying,
      error: _controller.warning ?? _retryError,
      onSync: () => unawaited(_retrySync()),
      // NotificationCard already registers in the shared overlay. Keeping its
      // source here lets it follow this route and pause for modal workflows.
      child: Stack(
        fit: StackFit.passthrough,
        children: [
          widget.child,
          Positioned.fill(child: _buildMessage()),
        ],
      ),
    );
  }
}

class _ModelSyncScope extends InheritedWidget {
  const _ModelSyncScope({
    required this.status,
    required this.enabled,
    required this.loading,
    required this.retrying,
    required this.error,
    required this.onSync,
    required super.child,
  });

  final ModelSyncStatus? status;
  final bool enabled;
  final bool loading;
  final bool retrying;
  final String? error;
  final VoidCallback onSync;

  @override
  bool updateShouldNotify(_ModelSyncScope oldWidget) =>
      status != oldWidget.status ||
      enabled != oldWidget.enabled ||
      loading != oldWidget.loading ||
      retrying != oldWidget.retrying ||
      error != oldWidget.error;
}

class ModelSyncSettingsRow extends StatelessWidget {
  const ModelSyncSettingsRow({
    this.noticeOnly = false,
    this.dependenciesReady,
    this.installingDependencies = false,
    this.missingDependencies = '',
    this.onInstallDependencies,
    super.key,
  });

  final bool noticeOnly;
  final bool? dependenciesReady;
  final bool installingDependencies;
  final String missingDependencies;
  final VoidCallback? onInstallDependencies;

  @override
  Widget build(BuildContext context) {
    final sync = context.dependOnInheritedWidgetOfExactType<_ModelSyncScope>()!;
    final status = sync.status;
    final busy = sync.loading || sync.retrying || status?.isActive == true;
    final failed = sync.error != null || status?.state == 'failed';
    final unsynced =
        sync.enabled && !busy && (failed || status?.state != 'completed');
    final combined = dependenciesReady != null;
    if (!combined && noticeOnly != unsynced) return const SizedBox.shrink();
    final label = !sync.enabled
        ? '等待本地服务'
        : sync.loading && sync.error != null
        ? '同步状态暂不可用，正在重试…'
        : busy
        ? '模型同步中…'
        : failed
        ? '模型未同步'
        : status?.state == 'completed'
        ? '模型已同步'
        : '模型未同步';
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final dependencyFailed =
        dependenciesReady == false && !installingDependencies;
    final hasFailure = failed || dependencyFailed;
    final working = busy || installingDependencies;
    final ready =
        sync.enabled &&
        status?.state == 'completed' &&
        dependenciesReady == true;
    final color = combined
        ? hasFailure
              ? scheme.error
              : working
              ? Colors.amber.shade800
              : ready
              ? Colors.green.shade700
              : scheme.error
        : unsynced
        ? scheme.error
        : scheme.onSurfaceVariant;
    final actionLabel = sync.loading && sync.error != null
        ? '重连中…'
        : busy
        ? '同步中…'
        : failed
        ? '重试'
        : '立即同步';
    // A failed sync must not paint a successful dependency check as an error.
    final syncColor = combined && !unsynced
        ? (busy ? scheme.primary : scheme.onSurfaceVariant)
        : color;
    final dependencyColor = dependencyFailed
        ? scheme.error
        : installingDependencies
        ? scheme.primary
        : scheme.onSurface;

    final row = Row(
      children: [
        Icon(
          failed ? Icons.cloud_off_rounded : Icons.cloud_sync_rounded,
          size: 20,
          color: syncColor,
        ),
        const SizedBox(width: 12),
        Expanded(
          child: Tooltip(
            message: sync.error ?? status?.error ?? label,
            child: Text(
              label,
              style: combined
                  ? theme.textTheme.bodyMedium?.copyWith(
                      color: syncColor,
                      fontWeight: FontWeight.w600,
                    )
                  : unsynced
                  ? theme.textTheme.bodyMedium?.copyWith(
                      color: scheme.onErrorContainer,
                      fontWeight: FontWeight.w600,
                    )
                  : TextStyle(color: color),
            ),
          ),
        ),
        const SizedBox(width: 12),
        if (unsynced && !combined)
          FilledButton(onPressed: sync.onSync, child: Text(actionLabel))
        else
          TextButton.icon(
            onPressed: sync.enabled && !busy ? sync.onSync : null,
            icon: const Icon(Icons.refresh_rounded, size: 18),
            label: Text(actionLabel),
          ),
      ],
    );
    if (combined) {
      return Container(
        key: const Key('model-readiness-card'),
        width: double.infinity,
        margin: const EdgeInsets.only(bottom: 12),
        padding: const EdgeInsets.all(14),
        decoration: BoxDecoration(
          color: color.withValues(alpha: 0.10),
          borderRadius: BorderRadius.circular(20),
          border: Border.all(color: color.withValues(alpha: 0.35)),
        ),
        child: Column(
          children: [
            Row(
              children: [
                Icon(
                  dependenciesReady == true
                      ? Icons.check_circle_outline_rounded
                      : Icons.build_rounded,
                  size: 20,
                  color: dependencyColor,
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: Text(
                    installingDependencies
                        ? '正在安装依赖…'
                        : dependenciesReady == true
                        ? '依赖检查完成'
                        : '依赖检查失败，当前缺少：$missingDependencies。',
                    style: theme.textTheme.bodyMedium?.copyWith(
                      color: dependencyColor,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),
                if (dependenciesReady != true || installingDependencies) ...[
                  const SizedBox(width: 12),
                  TextButton(
                    onPressed: installingDependencies
                        ? null
                        : onInstallDependencies,
                    child: Text(installingDependencies ? '安装中…' : '安装依赖'),
                  ),
                ],
              ],
            ),
            const SizedBox(height: 8),
            row,
          ],
        ),
      );
    }
    if (unsynced) {
      return Container(
        width: double.infinity,
        margin: const EdgeInsets.only(bottom: 12),
        padding: const EdgeInsets.all(14),
        decoration: BoxDecoration(
          color: scheme.errorContainer.withValues(alpha: 0.55),
          borderRadius: BorderRadius.circular(20),
          border: Border.all(color: scheme.error.withValues(alpha: 0.35)),
        ),
        child: row,
      );
    }
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 8),
      child: row,
    );
  }
}

class _ModelSyncMessageCard extends StatelessWidget {
  const _ModelSyncMessageCard({
    required this.status,
    required this.retrying,
    required this.onClose,
    required this.onRetry,
    this.retryError,
  });

  final ModelSyncStatus status;
  final String? retryError;
  final bool retrying;
  final VoidCallback onClose;
  final VoidCallback? onRetry;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final active = status.isActive;
    final currentFile = status.currentFile?.trim() ?? '';
    final error = status.error?.trim() ?? '';
    final retryFailure = retryError?.trim() ?? '';

    return NotificationCard(
      child: Card(
        key: const Key('model-sync-message-card'),
        elevation: 4,
        shadowColor: scheme.shadow.withValues(alpha: 0.24),
        color: scheme.surfaceContainerHigh,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
        child: SizedBox(
          width: 400,
          child: Padding(
            padding: const EdgeInsets.fromLTRB(18, 16, 12, 14),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    NeriEmblem(
                      _statusIcon(),
                      size: 40,
                      danger: status.state == 'failed',
                    ),
                    const SizedBox(width: 12),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            status.state == 'completed' ? '模型同步完成' : '模型同步',
                            style: theme.textTheme.titleMedium?.copyWith(
                              fontWeight: FontWeight.w700,
                            ),
                          ),
                          const SizedBox(height: 3),
                          Text(
                            _statusLabel(),
                            style: theme.textTheme.bodySmall?.copyWith(
                              color: scheme.onSurfaceVariant,
                            ),
                          ),
                        ],
                      ),
                    ),
                    IconButton(
                      onPressed: onClose,
                      tooltip: '关闭',
                      icon: const Icon(Icons.close_rounded, size: 20),
                    ),
                  ],
                ),
                if (active) ...[
                  const SizedBox(height: 12),
                  LinearProgressIndicator(value: status.progress),
                  const SizedBox(height: 8),
                  Text(
                    _progressLabel(),
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: scheme.onSurfaceVariant,
                    ),
                  ),
                ],
                if (currentFile.isNotEmpty) ...[
                  const SizedBox(height: 10),
                  Text(
                    '当前文件：$currentFile',
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                  ),
                ],
                if (status.state == 'completed') ...[
                  const SizedBox(height: 10),
                  Text(
                    '云端模型：探测 ${status.cloudDetectCount ?? 0} · '
                    '分类 ${status.cloudClsCount ?? 0}',
                  ),
                  if (status.lastSuccessfulSync?.trim().isNotEmpty == true) ...[
                    const SizedBox(height: 5),
                    Text(
                      '上次成功：${status.lastSuccessfulSync}',
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: scheme.onSurfaceVariant,
                      ),
                    ),
                  ],
                ],
                if (status.state == 'failed' && error.isNotEmpty) ...[
                  const SizedBox(height: 10),
                  Container(
                    width: double.infinity,
                    padding: const EdgeInsets.all(10),
                    decoration: BoxDecoration(
                      color: scheme.errorContainer.withValues(alpha: 0.6),
                      borderRadius: BorderRadius.circular(12),
                    ),
                    child: Text(
                      '同步错误：$error',
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: scheme.onErrorContainer,
                        height: 1.4,
                      ),
                    ),
                  ),
                ],
                if (retryFailure.isNotEmpty) ...[
                  const SizedBox(height: 6),
                  Text(
                    '重试失败：$retryFailure',
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: scheme.error,
                    ),
                  ),
                ],
                const SizedBox(height: 8),
                Text(
                  '用户模型不会被自动同步修改。',
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: scheme.onSurfaceVariant,
                  ),
                ),
                if (onRetry != null) ...[
                  const SizedBox(height: 12),
                  Align(
                    alignment: Alignment.centerRight,
                    child: FilledButton.tonalIcon(
                      onPressed: retrying ? null : onRetry,
                      icon: retrying
                          ? const SettingsProgressIndicator()
                          : const Icon(Icons.refresh_rounded),
                      label: Text(retrying ? '重试中…' : '重试'),
                    ),
                  ),
                ],
              ],
            ),
          ),
        ),
      ),
    );
  }

  IconData _statusIcon() {
    return switch (status.state) {
      'completed' => Icons.cloud_done_rounded,
      'failed' => Icons.cloud_off_rounded,
      _ => Icons.cloud_sync_rounded,
    };
  }

  String _statusLabel() {
    return switch (status.state) {
      'checking' => '正在检查 NeriCloud…',
      'downloading' => '正在下载模型…',
      'completed' => '同步完成',
      'failed' => '同步失败',
      _ => '模型同步',
    };
  }

  String _progressLabel() {
    final totalBytes = status.totalBytes;
    if (totalBytes != null && totalBytes > 0) {
      final percent = (status.receivedBytes * 100 / totalBytes).clamp(0, 100);
      return '下载进度 ${percent.toStringAsFixed(0)}%';
    }
    if (status.totalFiles > 0) {
      return '文件 ${status.completedFiles} / ${status.totalFiles}';
    }
    return status.state == 'checking' ? '正在检查模型清单' : '正在下载';
  }
}
