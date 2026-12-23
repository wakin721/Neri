import 'package:flutter/material.dart';

import '../api_client.dart' show MaintenanceStatus;
import '../app_updater.dart' show AppUpdateRelease;
import 'expressive_dialog.dart';
import 'notification_card.dart';
import 'rounded_scroll_viewport.dart';

enum CloseDialogPhase { choosing, shuttingDown, restoring }

enum CloseAction { hideToTray, exit }

class StartupMaintenanceOverlay extends StatelessWidget {
  const StartupMaintenanceOverlay({required this.status, super.key});

  final MaintenanceStatus status;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final progress = status.progress.clamp(0, 100);
    return Positioned.fill(
      top: kToolbarHeight,
      child: Stack(
        children: [
          ModalBarrier(
            dismissible: false,
            color: scheme.scrim.withValues(alpha: .42),
          ),
          Center(
            child: NeriEntrance(
              child: Dialog(
                constraints: const BoxConstraints(maxWidth: 460),
                child: SingleChildScrollView(
                  padding: const EdgeInsets.all(24),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      Row(
                        children: [
                          const Expanded(
                            child: NeriDialogTitle(
                              icon: Icons.construction_rounded,
                              title: '环境维护中',
                            ),
                          ),
                          const SizedBox(width: 12),
                          Text(
                            '$progress%',
                            style: Theme.of(context).textTheme.titleMedium
                                ?.copyWith(color: scheme.primary),
                          ),
                        ],
                      ),
                      const SizedBox(height: 18),
                      LinearProgressIndicator(value: progress / 100),
                      const SizedBox(height: 14),
                      Text(
                        status.message.isEmpty
                            ? '正在继续之前的依赖安装，请稍候。'
                            : status.message,
                        style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                          color: scheme.onSurfaceVariant,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class SoftwareUpdateProgress {
  const SoftwareUpdateProgress({
    required this.message,
    required this.detail,
    this.fraction,
    this.isDownloading = false,
  });

  final String message;
  final String detail;
  final double? fraction;
  final bool isDownloading;
}

class SoftwareUpdateProgressCard extends StatelessWidget {
  const SoftwareUpdateProgressCard({
    required this.progress,
    required this.onClose,
    super.key,
  });

  final SoftwareUpdateProgress progress;
  final VoidCallback onClose;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    return NotificationCard(
      child: Card(
        color: scheme.surfaceContainerHigh,
        shadowColor: scheme.shadow.withValues(alpha: .28),
        elevation: 5,
        child: SizedBox(
          width: 360,
          child: Padding(
            padding: const EdgeInsets.fromLTRB(18, 16, 14, 14),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    const NeriEmblem(Icons.download_rounded, size: 40),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Text(
                        progress.isDownloading ? '下载更新' : '软件更新',
                        style: theme.textTheme.titleSmall,
                      ),
                    ),
                    IconButton(
                      onPressed: onClose,
                      tooltip: '关闭进度卡',
                      icon: const Icon(Icons.close_rounded, size: 19),
                    ),
                  ],
                ),
                const SizedBox(height: 8),
                LinearProgressIndicator(value: progress.fraction),
                const SizedBox(height: 10),
                Text(
                  progress.message,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                ),
                const SizedBox(height: 3),
                Text(
                  progress.detail,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: scheme.onSurfaceVariant,
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class AvailableSoftwareUpdateCard extends StatelessWidget {
  const AvailableSoftwareUpdateCard({
    required this.release,
    required this.onLater,
    required this.onDownload,
    super.key,
  });

  final AppUpdateRelease release;
  final VoidCallback onLater;
  final VoidCallback onDownload;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final notes = release.notes.trim();
    return NotificationCard(
      child: Card(
        color: scheme.surfaceContainerHigh,
        shadowColor: scheme.shadow.withValues(alpha: .28),
        elevation: 5,
        child: SizedBox(
          width: 400,
          child: Padding(
            padding: const EdgeInsets.fromLTRB(20, 18, 16, 14),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const NeriEmblem(Icons.system_update_alt_rounded, size: 44),
                    const SizedBox(width: 12),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            '发现新版本 ${release.tag}',
                            style: theme.textTheme.titleSmall,
                          ),
                          const SizedBox(height: 3),
                          Text(
                            release.prerelease ? '预览版更新' : '稳定版更新',
                            style: theme.textTheme.bodySmall?.copyWith(
                              color: scheme.onSurfaceVariant,
                            ),
                          ),
                        ],
                      ),
                    ),
                    IconButton(
                      onPressed: onLater,
                      tooltip: '关闭',
                      icon: const Icon(Icons.close_rounded, size: 19),
                    ),
                  ],
                ),
                if (notes.isNotEmpty) ...[
                  const SizedBox(height: 12),
                  Text(
                    notes,
                    maxLines: 5,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodyMedium?.copyWith(
                      color: scheme.onSurfaceVariant,
                    ),
                  ),
                ],
                const SizedBox(height: 14),
                Row(
                  mainAxisAlignment: MainAxisAlignment.end,
                  children: [
                    TextButton(onPressed: onLater, child: const Text('稍后')),
                    const SizedBox(width: 8),
                    FilledButton.icon(
                      onPressed: onDownload,
                      icon: const Icon(Icons.download_rounded),
                      label: const Text('下载更新'),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class DownloadedSoftwareUpdateCard extends StatelessWidget {
  const DownloadedSoftwareUpdateCard({
    required this.release,
    required this.onClose,
    required this.onInstall,
    super.key,
  });

  final AppUpdateRelease release;
  final VoidCallback onClose;
  final VoidCallback onInstall;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    return NotificationCard(
      child: Card(
        color: scheme.surfaceContainerHigh,
        shadowColor: scheme.shadow.withValues(alpha: .28),
        elevation: 5,
        child: SizedBox(
          width: 400,
          child: Padding(
            padding: const EdgeInsets.fromLTRB(20, 18, 16, 14),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const NeriEmblem(
                      Icons.download_done_rounded,
                      size: 44,
                      emphasized: true,
                    ),
                    const SizedBox(width: 12),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            '更新已下载 ${release.tag}',
                            style: theme.textTheme.titleSmall,
                          ),
                          const SizedBox(height: 3),
                          Text(
                            release.displayName,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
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
                      icon: const Icon(Icons.close_rounded, size: 19),
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                Text(
                  '更新包已下载完成，可以稍后安装或立即重启 Neri 完成更新。',
                  style: theme.textTheme.bodyMedium?.copyWith(
                    color: scheme.onSurfaceVariant,
                  ),
                ),
                const SizedBox(height: 14),
                Row(
                  mainAxisAlignment: MainAxisAlignment.end,
                  children: [
                    TextButton(onPressed: onClose, child: const Text('稍后')),
                    const SizedBox(width: 8),
                    FilledButton.icon(
                      onPressed: onInstall,
                      icon: const Icon(Icons.restart_alt_rounded),
                      label: const Text('重启并更新'),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class ClosingOverlay extends StatelessWidget {
  const ClosingOverlay({
    required this.phase,
    required this.selectedAction,
    required this.dontAskAgain,
    required this.selectionSaving,
    required this.onActionChanged,
    required this.onDontAskAgainChanged,
    required this.onDismiss,
    required this.onCancel,
    required this.onConfirm,
    super.key,
  });

  final CloseDialogPhase phase;
  final CloseAction selectedAction;
  final bool dontAskAgain;
  final bool selectionSaving;
  final ValueChanged<CloseAction> onActionChanged;
  final ValueChanged<bool> onDontAskAgainChanged;
  final VoidCallback onDismiss;
  final VoidCallback onCancel;
  final VoidCallback onConfirm;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final title = switch (phase) {
      CloseDialogPhase.choosing => '关闭主窗口？',
      CloseDialogPhase.shuttingDown => '正在退出主程序',
      CloseDialogPhase.restoring => '正在恢复',
    };
    final message = switch (phase) {
      CloseDialogPhase.choosing => '请选择关闭主窗口后的操作。',
      CloseDialogPhase.shuttingDown => '正在关闭 Python 后端，关闭完成后将自动退出主程序。',
      CloseDialogPhase.restoring => '正在重新启动 Python 后端，请稍候。',
    };

    final choosing = phase == CloseDialogPhase.choosing;
    final dismissible = choosing && !selectionSaving;
    return Positioned.fill(
      child: Stack(
        children: [
          ModalBarrier(
            dismissible: dismissible,
            onDismiss: dismissible ? onDismiss : null,
            color: scheme.scrim.withValues(alpha: .42),
          ),
          Center(
            child: NeriEntrance(
              initialScale: .97,
              child: Dialog(
                constraints: const BoxConstraints(maxWidth: 462),
                child: RoundedScrollViewport.singleChild(
                  inset: const EdgeInsets.fromLTRB(24, 22, 24, 20),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      Row(
                        children: [
                          Expanded(
                            child: NeriDialogTitle(
                              title: title,
                              icon: choosing
                                  ? Icons.power_settings_new_rounded
                                  : Icons.sync_rounded,
                            ),
                          ),
                          if (choosing)
                            IconButton(
                              tooltip: '关闭',
                              onPressed: dismissible ? onDismiss : null,
                              icon: const Icon(Icons.close_rounded, size: 20),
                            ),
                        ],
                      ),
                      const SizedBox(height: 16),
                      Text(
                        message,
                        style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                          color: scheme.onSurfaceVariant,
                        ),
                      ),
                      const SizedBox(height: 16),
                      if (choosing) ...[
                        RadioGroup<CloseAction>(
                          groupValue: selectedAction,
                          onChanged: (value) {
                            if (!selectionSaving && value != null) {
                              onActionChanged(value);
                            }
                          },
                          child: Column(
                            children: [
                              for (final (action, icon, label, hint) in const [
                                (
                                  CloseAction.hideToTray,
                                  Icons.picture_in_picture_alt_rounded,
                                  '隐藏到任务托盘',
                                  '主程序和 Python 后端继续在后台运行',
                                ),
                                (
                                  CloseAction.exit,
                                  Icons.logout_rounded,
                                  '退出主程序',
                                  '关闭 Python 后端并退出 Neri',
                                ),
                              ])
                                Padding(
                                  padding: const EdgeInsets.only(bottom: 5),
                                  child: Material(
                                    color: selectedAction == action
                                        ? scheme.secondaryContainer
                                        : scheme.surface,
                                    borderRadius: BorderRadius.circular(
                                      selectedAction == action ? 24 : 16,
                                    ),
                                    clipBehavior: Clip.antiAlias,
                                    child: RadioListTile<CloseAction>(
                                      controlAffinity:
                                          ListTileControlAffinity.trailing,
                                      contentPadding:
                                          const EdgeInsets.symmetric(
                                            horizontal: 14,
                                            vertical: 5,
                                          ),
                                      secondary: Icon(
                                        icon,
                                        color: scheme.onSurface,
                                      ),
                                      value: action,
                                      enabled: !selectionSaving,
                                      title: Text(label),
                                      subtitle: Text(hint),
                                    ),
                                  ),
                                ),
                            ],
                          ),
                        ),
                        const SizedBox(height: 8),
                        Row(
                          children: [
                            Expanded(
                              child: CheckboxListTile(
                                dense: true,
                                contentPadding: EdgeInsets.zero,
                                controlAffinity:
                                    ListTileControlAffinity.leading,
                                value: dontAskAgain,
                                onChanged: selectionSaving
                                    ? null
                                    : (value) =>
                                          onDontAskAgainChanged(value ?? false),
                                title: const Text('不再提醒'),
                                subtitle: const Text('以后自动执行本次选择'),
                              ),
                            ),
                            const SizedBox(width: 12),
                            FilledButton(
                              onPressed: selectionSaving ? null : onConfirm,
                              child: selectionSaving
                                  ? SizedBox.square(
                                      dimension: 18,
                                      child: CircularProgressIndicator(
                                        color: scheme.onPrimary,
                                        strokeWidth: 2,
                                      ),
                                    )
                                  : const Text('确认'),
                            ),
                          ],
                        ),
                      ] else ...[
                        const LinearProgressIndicator(),
                        if (phase == CloseDialogPhase.shuttingDown)
                          Padding(
                            padding: const EdgeInsets.only(top: 16),
                            child: Align(
                              alignment: Alignment.centerRight,
                              child: TextButton(
                                onPressed: onCancel,
                                child: const Text('取消'),
                              ),
                            ),
                          ),
                      ],
                    ],
                  ),
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}
