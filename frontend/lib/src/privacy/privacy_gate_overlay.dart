import 'package:flutter/material.dart';

import '../widgets/expressive_dialog.dart';
import 'privacy_consent_dialog.dart';
import 'privacy_status.dart';

const privacyRetryButtonKey = Key('privacy-retry-button');
const privacyLoadErrorCloseButtonKey = Key('privacy-load-error-close-button');

class PrivacyGateOverlay extends StatelessWidget {
  const PrivacyGateOverlay({
    required this.status,
    required this.loading,
    required this.onRetry,
    required this.onSave,
    required this.onSaved,
    required this.onCloseApp,
    this.onCheckUpdate,
    this.loadError,
    super.key,
  });

  final PrivacyStatus? status;
  final bool loading;
  final String? loadError;
  final VoidCallback onRetry;
  final PrivacySaveCallback onSave;
  final ValueChanged<PrivacyStatus> onSaved;
  final VoidCallback onCloseApp;
  final VoidCallback? onCheckUpdate;

  @override
  Widget build(BuildContext context) {
    if (status?.isConsentComplete == true) return const SizedBox.shrink();
    if (status != null) {
      return PrivacyConsentDialog(
        onSave: onSave,
        onSaved: onSaved,
        onCloseApp: onCloseApp,
      );
    }

    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    return BlockSemantics(
      child: Material(
        color: scheme.scrim.withValues(alpha: 0.46),
        child: SafeArea(
          minimum: const EdgeInsets.all(16),
          child: Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 520),
              child: Material(
                color: scheme.surfaceContainerHigh,
                elevation: 6,
                shadowColor: scheme.shadow.withValues(alpha: 0.28),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(28),
                ),
                clipBehavior: Clip.antiAlias,
                child: SingleChildScrollView(
                  padding: const EdgeInsets.all(24),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      if (loading) ...[
                        const SizedBox.square(
                          dimension: 36,
                          child: CircularProgressIndicator(strokeWidth: 3),
                        ),
                        const SizedBox(height: 18),
                        Text(
                          '程序启动中',
                          style: theme.textTheme.titleLarge?.copyWith(
                            fontWeight: FontWeight.w700,
                          ),
                        ),
                      ] else ...[
                        const NeriEmblem(
                          Icons.cloud_off_rounded,
                          danger: true,
                          size: 52,
                        ),
                        const SizedBox(height: 16),
                        Text(
                          '无法读取隐私设置',
                          textAlign: TextAlign.center,
                          style: theme.textTheme.titleLarge?.copyWith(
                            fontWeight: FontWeight.w700,
                          ),
                        ),
                        const SizedBox(height: 10),
                        Text(
                          '为避免在未完成选择时进入工作区，请重试连接本地服务。\n${loadError ?? '本地服务暂时不可用。'}',
                          textAlign: TextAlign.center,
                          style: theme.textTheme.bodyMedium?.copyWith(
                            color: scheme.onSurfaceVariant,
                            height: 1.5,
                          ),
                        ),
                        const SizedBox(height: 20),
                        Wrap(
                          alignment: WrapAlignment.center,
                          spacing: 12,
                          runSpacing: 8,
                          children: [
                            OutlinedButton(
                              key: privacyLoadErrorCloseButtonKey,
                              onPressed: onCloseApp,
                              child: const Text('关闭应用'),
                            ),
                            if (onCheckUpdate != null)
                              OutlinedButton(
                                onPressed: onCheckUpdate,
                                child: const Text('检查更新'),
                              ),
                            FilledButton.icon(
                              key: privacyRetryButtonKey,
                              onPressed: onRetry,
                              icon: const Icon(Icons.refresh_rounded),
                              label: const Text('重试'),
                            ),
                          ],
                        ),
                      ],
                    ],
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}
