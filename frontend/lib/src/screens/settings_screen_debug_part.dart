part of 'settings_screen.dart';

class _SoftwareVersionInfo extends StatelessWidget {
  const _SoftwareVersionInfo({
    required this.settings,
    required this.onReleaseNotes,
  });

  final NeriSettings? settings;
  final VoidCallback onReleaseNotes;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final version = settings?.appVersion.isNotEmpty == true
        ? settings!.appVersion
        : '未读取到版本信息';

    return Card.outlined(
      margin: EdgeInsets.zero,
      color: Color.alphaBlend(
        scheme.primaryContainer.withValues(alpha: 0.4),
        scheme.surfaceContainerLow,
      ),
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(20),
        side: BorderSide(color: scheme.outlineVariant.withValues(alpha: 0.55)),
      ),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: LayoutBuilder(
          builder: (context, constraints) {
            final versionInfo = Row(
              children: [
                Container(
                  padding: const EdgeInsets.all(10),
                  decoration: BoxDecoration(
                    color: scheme.surfaceContainerLow,
                    borderRadius: BorderRadius.circular(16),
                  ),
                  child: Icon(Icons.verified_rounded, color: scheme.primary),
                ),
                const SizedBox(width: 16),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        '当前版本',
                        style: Theme.of(context).textTheme.titleSmall?.copyWith(
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                      const SizedBox(height: 4),
                      Text(
                        version,
                        style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                          color: scheme.onSurfaceVariant,
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            );
            final releaseNotes = OutlinedButton.icon(
              onPressed: onReleaseNotes,
              style: OutlinedButton.styleFrom(
                side: BorderSide(color: scheme.primary.withValues(alpha: 0.3)),
              ),
              icon: const Icon(Icons.article_outlined),
              label: const Text('更新说明'),
            );
            final textScale = MediaQuery.textScalerOf(context).scale(14) / 14;
            if (constraints.maxWidth < 480 * textScale) {
              return Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  versionInfo,
                  const SizedBox(height: 12),
                  Align(alignment: Alignment.centerRight, child: releaseNotes),
                ],
              );
            }
            return Row(
              children: [
                Expanded(child: versionInfo),
                const SizedBox(width: 16),
                releaseNotes,
              ],
            );
          },
        ),
      ),
    );
  }
}

class _DebugInfoPanel extends StatefulWidget {
  const _DebugInfoPanel({
    required this.settings,
    required this.apiClient,
    required this.dinoRuntimeDetails,
    required this.debugModeSaving,
    required this.onDebugModeChanged,
    required this.onShowMessage,
  });

  final NeriSettings? settings;
  final NeriApiClient apiClient;
  final String? dinoRuntimeDetails;
  final bool debugModeSaving;
  final ValueChanged<bool> onDebugModeChanged;
  final ValueChanged<String> onShowMessage;

  @override
  State<_DebugInfoPanel> createState() => _DebugInfoPanelState();
}

class _DebugInfoPanelState extends State<_DebugInfoPanel> {
  late Future<RuntimeDiagnostics> _runtimeFuture;
  bool _simulatingBackendCrash = false;

  @override
  void initState() {
    super.initState();
    _runtimeFuture = widget.apiClient.fetchRuntimeDiagnostics();
  }

  void _refreshRuntime() {
    setState(() {
      _runtimeFuture = widget.apiClient.fetchRuntimeDiagnostics();
    });
  }

  Future<void> _copyDebugInfo() async {
    RuntimeDiagnostics? runtime;
    try {
      runtime = await _runtimeFuture;
    } catch (_) {}
    await Clipboard.setData(
      ClipboardData(
        text: _debugInfoText(
          settings: widget.settings,
          apiClient: widget.apiClient,
          debugModeEnabled: true,
          runtime: runtime,
        ),
      ),
    );
    widget.onShowMessage('调试信息已复制');
  }

  void _showInstalledPackages(BuildContext context) {
    showDialog<void>(
      context: context,
      builder: (_) => _InstalledPackagesDialog(
        apiClient: widget.apiClient,
        onShowMessage: widget.onShowMessage,
      ),
    );
  }

  void _showSoftwareLogs(BuildContext context) {
    showDialog<void>(
      context: context,
      builder: (_) => _SoftwareLogsDialog(onShowMessage: widget.onShowMessage),
    );
  }

  Future<void> _simulateFrontendCrash() async {
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) {
        final scheme = Theme.of(context).colorScheme;
        return AlertDialog(
          insetPadding: _settingsDialogInsetPadding(context),
          title: const NeriDialogTitle(
            icon: Icons.desktop_windows_outlined,
            title: '模拟前端崩溃',
            danger: true,
          ),
          content: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 440),
            child: const Text('前端进程会以非零退出码结束，程序将记录日志并在重启后显示崩溃原因。'),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(context).pop(false),
              child: const Text('取消'),
            ),
            FilledButton(
              style: FilledButton.styleFrom(
                backgroundColor: scheme.error,
                foregroundColor: scheme.onError,
              ),
              onPressed: () => Navigator.of(context).pop(true),
              child: const Text('模拟崩溃'),
            ),
          ],
        );
      },
    );
    if (confirmed != true || !mounted) return;

    final watchdogStarted = await CrashWatchdog.ensureStarted();
    if (!mounted) return;
    if (!watchdogStarted) {
      widget.onShowMessage('无法启动前端崩溃监听器，已取消模拟崩溃。请查看软件日志。');
      return;
    }
    await Future<void>.delayed(const Duration(milliseconds: 250));
    if (!mounted) return;
    CrashReporter.simulateFrontendCrash();
  }

  Future<void> _simulateBackendCrash() async {
    if (_simulatingBackendCrash) return;
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) {
        final scheme = Theme.of(context).colorScheme;
        return AlertDialog(
          insetPadding: _settingsDialogInsetPadding(context),
          title: const NeriDialogTitle(
            icon: Icons.dns_outlined,
            title: '模拟后端崩溃',
            danger: true,
          ),
          content: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 440),
            child: const Text('Python 后端会以非零退出码结束，程序将记录日志并显示崩溃原因。'),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(context).pop(false),
              child: const Text('取消'),
            ),
            FilledButton(
              style: FilledButton.styleFrom(
                backgroundColor: scheme.error,
                foregroundColor: scheme.onError,
              ),
              onPressed: () => Navigator.of(context).pop(true),
              child: const Text('模拟崩溃'),
            ),
          ],
        );
      },
    );
    if (confirmed != true || !mounted) return;

    setState(() => _simulatingBackendCrash = true);
    final previousReport = CrashReporter.latestReport.value;
    try {
      await widget.apiClient.simulateBackendCrash();
      if (!mounted) return;
      widget.onShowMessage('已触发后端崩溃模拟');
      await Future<void>.delayed(const Duration(milliseconds: 2500));
      if (!mounted) return;
      if (identical(CrashReporter.latestReport.value, previousReport)) {
        CrashReporter.recordBackendCrash(
          exitCode: 86,
          logPath: 'logs/${CrashReporter.crashLogFileName}',
          outputTail: '调试模式模拟 Python 后端崩溃。',
        );
      }
    } catch (error) {
      if (!mounted) return;
      widget.onShowMessage('触发后端崩溃模拟失败：$error');
    } finally {
      if (mounted) {
        setState(() => _simulatingBackendCrash = false);
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    return SettingsSection(
      title: '调试模式',
      icon: Icons.bug_report_rounded,
      subtitle: '查看系统与模型环境，收集故障排查信息',
      grouped: false,
      action: MergeSemantics(
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(
              widget.debugModeSaving ? '正在保存' : '已开启',
              style: theme.textTheme.labelLarge,
            ),
            const SizedBox(width: 8),
            Semantics(
              label: '调试模式',
              child: Switch(
                value: true,
                onChanged: widget.debugModeSaving
                    ? null
                    : widget.onDebugModeChanged,
              ),
            ),
          ],
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          FutureBuilder<RuntimeDiagnostics>(
            future: _runtimeFuture,
            builder: (context, snapshot) {
              final fallback = widget.settings?.appVersion ?? '';
              final backend = snapshot.data?.backendVersion ?? '';
              final version = backend.isNotEmpty
                  ? backend
                  : fallback.isNotEmpty
                  ? fallback
                  : snapshot.hasError
                  ? '读取失败'
                  : '正在读取…';
              final system = _DebugCard(
                title: '系统信息',
                icon: Icons.computer_rounded,
                children: [
                  _DebugFactRow(label: '前端版本', value: frontendVersion),
                  _DebugFactRow(label: '后端版本', value: version),
                  _DebugFactRow(label: '后端地址', value: widget.apiClient.baseUrl),
                  _DebugFactRow(
                    label: '运行平台',
                    value: Platform.operatingSystemVersion,
                  ),
                ],
              );
              final hardware = _hardwareCard(context, snapshot);
              return LayoutBuilder(
                builder: (context, constraints) {
                  if (constraints.maxWidth <
                      680 * _settingsTextScale(context)) {
                    return Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [system, const SizedBox(height: 12), hardware],
                    );
                  }
                  return IntrinsicHeight(
                    child: Row(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        Expanded(child: system),
                        const SizedBox(width: 12),
                        Expanded(child: hardware),
                      ],
                    ),
                  );
                },
              );
            },
          ),
          if (widget.dinoRuntimeDetails case final details?) ...[
            const SizedBox(height: 12),
            _DebugCard(
              title: '联合模型运行环境',
              icon: Icons.hub_rounded,
              children: [
                SelectableText(
                  details,
                  style: theme.textTheme.bodyMedium?.copyWith(
                    height: 1.55,
                    color: colors.onSurfaceVariant,
                  ),
                ),
              ],
            ),
          ],
          const SizedBox(height: 20),
          Wrap(
            alignment: WrapAlignment.spaceBetween,
            crossAxisAlignment: WrapCrossAlignment.center,
            spacing: 12,
            runSpacing: 8,
            children: [
              Text(
                '诊断工具',
                style: theme.textTheme.titleMedium?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
              ),
              FilledButton.tonalIcon(
                onPressed: _copyDebugInfo,
                icon: const Icon(Icons.content_copy_rounded, size: 18),
                label: const Text('复制调试信息'),
              ),
            ],
          ),
          const SizedBox(height: 10),
          _tools(context),
          const SizedBox(height: 16),
          _crashTesting(context),
        ],
      ),
    );
  }

  Widget _hardwareCard(
    BuildContext context,
    AsyncSnapshot<RuntimeDiagnostics> snapshot,
  ) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final runtime = snapshot.data;
    final loading = snapshot.connectionState != ConnectionState.done;
    final missing = widget.settings?.missingYoloDependencies;
    final devices = runtime == null
        ? const <String>[]
        : runtime.gpuDevices.isNotEmpty
        ? runtime.gpuDevices
        : runtime.hardwareGpus;
    final error = runtime?.error?.trim() ?? '';
    final cuda = runtime?.pytorchCudaVersion ?? '';
    final version = runtime?.pytorchVersion ?? '';
    final available = runtime?.gpuAvailable == true;
    return _DebugCard(
      title: '计算环境',
      icon: Icons.memory_rounded,
      trailing: IconButton(
        tooltip: '刷新',
        visualDensity: VisualDensity.compact,
        color: colors.onSurfaceVariant,
        onPressed: loading ? null : _refreshRuntime,
        icon: const Icon(Icons.refresh_rounded, size: 21),
      ),
      children: [
        if (loading)
          const LinearProgressIndicator()
        else if (snapshot.hasError)
          SelectableText(
            '读取失败：${snapshot.error}',
            style: theme.textTheme.bodyMedium?.copyWith(color: colors.error),
          )
        else if (runtime != null) ...[
          _DebugFactRow(
            label: 'GPU 状态',
            value: available ? '可用' : '不可用',
            icon: available
                ? Icons.check_circle_rounded
                : Icons.info_outline_rounded,
          ),
          _DebugFactRow(
            label: 'PyTorch',
            value: !runtime.pytorchInstalled
                ? '未安装'
                : [
                    version.isEmpty ? '已安装' : version,
                    if (cuda.isNotEmpty) 'CUDA $cuda',
                  ].join('  ·  '),
          ),
        ],
        _DebugFactRow(
          label: 'YOLO 依赖',
          value: missing == null
              ? '未读取'
              : missing.isEmpty
              ? '完整'
              : '缺少 ${missing.join('、')}',
        ),
        if (!loading && runtime != null)
          _DebugDetails(devices: devices, error: error),
      ],
    );
  }

  Widget _tools(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final tools = [
      (
        '已安装库',
        Icons.inventory_2_outlined,
        () => _showInstalledPackages(context),
      ),
      ('软件日志', Icons.receipt_long_outlined, () => _showSoftwareLogs(context)),
      (
        '上传详细设置',
        Icons.cloud_upload_outlined,
        () => showDialog<void>(
          context: context,
          builder: (_) => TrainingUploadDebugDialog(
            apiClient: widget.apiClient,
            onShowMessage: widget.onShowMessage,
          ),
        ),
      ),
    ];
    return LayoutBuilder(
      builder: (context, constraints) {
        final stacked =
            constraints.maxWidth < 578 * _settingsTextScale(context);
        BorderRadius corners(int index) {
          final start = Radius.circular(index == 0 ? 20 : 6);
          final end = Radius.circular(index == tools.length - 1 ? 20 : 6);
          return stacked
              ? BorderRadius.vertical(top: start, bottom: end)
              : BorderRadius.horizontal(left: start, right: end);
        }

        return Flex(
          direction: stacked ? Axis.vertical : Axis.horizontal,
          mainAxisSize: MainAxisSize.min,
          spacing: 4,
          children: [
            for (final (index, (label, icon, onTap)) in tools.indexed)
              Flexible(
                flex: stacked ? 0 : 1,
                child: Material(
                  color: colors.surfaceContainerLow,
                  borderRadius: corners(index),
                  clipBehavior: Clip.antiAlias,
                  child: InkWell(
                    onTap: onTap,
                    child: Padding(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 16,
                        vertical: 18,
                      ),
                      child: Row(
                        children: [
                          Icon(icon, color: colors.primary, size: 22),
                          const SizedBox(width: 10),
                          Expanded(
                            child: Text(
                              label,
                              style: Theme.of(context).textTheme.titleSmall,
                            ),
                          ),
                          Icon(
                            Icons.chevron_right_rounded,
                            color: colors.onSurfaceVariant,
                            size: 20,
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
  }

  Widget _crashTesting(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final style = OutlinedButton.styleFrom(foregroundColor: colors.error);
    return Material(
      color: colors.surfaceContainerLow,
      borderRadius: BorderRadius.circular(20),
      clipBehavior: Clip.antiAlias,
      child: ExpansionTile(
        shape: const RoundedRectangleBorder(),
        collapsedShape: const RoundedRectangleBorder(),
        tilePadding: const EdgeInsets.symmetric(horizontal: 14),
        leading: Icon(Icons.warning_amber_rounded, color: colors.error),
        title: Text(
          '崩溃测试',
          style: theme.textTheme.titleSmall?.copyWith(
            fontWeight: FontWeight.w700,
          ),
        ),
        expandedAlignment: Alignment.centerLeft,
        childrenPadding: const EdgeInsets.fromLTRB(14, 0, 14, 14),
        children: [
          Wrap(
            spacing: 8,
            runSpacing: 8,
            children: [
              OutlinedButton.icon(
                style: style,
                onPressed: _simulateFrontendCrash,
                icon: const Icon(Icons.desktop_windows_outlined),
                label: const Text('模拟前端崩溃'),
              ),
              OutlinedButton.icon(
                style: style,
                onPressed: _simulatingBackendCrash
                    ? null
                    : _simulateBackendCrash,
                icon: _simulatingBackendCrash
                    ? const SettingsProgressIndicator()
                    : const Icon(Icons.dns_outlined),
                label: const Text('模拟后端崩溃'),
              ),
            ],
          ),
        ],
      ),
    );
  }
}

class _DebugCard extends StatelessWidget {
  const _DebugCard({
    required this.title,
    required this.icon,
    required this.children,
    this.trailing,
  });
  final String title;
  final IconData icon;
  final List<Widget> children;
  final Widget? trailing;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Material(
      color: theme.colorScheme.surfaceContainerLow,
      borderRadius: BorderRadius.circular(20),
      child: Padding(
        padding: const EdgeInsets.fromLTRB(18, 12, 18, 16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            ConstrainedBox(
              constraints: const BoxConstraints(minHeight: 40),
              child: Row(
                children: [
                  Icon(icon, size: 21, color: theme.colorScheme.primary),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Text(
                      title,
                      style: theme.textTheme.titleMedium?.copyWith(
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                  ),
                  if (trailing != null) trailing!,
                ],
              ),
            ),
            const SizedBox(height: 6),
            ...children,
          ],
        ),
      ),
    );
  }
}

class _DebugFactRow extends StatelessWidget {
  const _DebugFactRow({required this.label, required this.value, this.icon});
  final String label;
  final String value;
  final IconData? icon;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 5),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          SizedBox(
            width: 86 * _settingsTextScale(context),
            child: Text(
              label,
              style: theme.textTheme.bodyMedium?.copyWith(
                color: colors.onSurfaceVariant,
              ),
            ),
          ),
          if (icon != null) ...[
            Icon(icon, size: 18, color: colors.primary),
            const SizedBox(width: 5),
          ],
          Expanded(
            child: SelectionArea(
              child: OverflowMarquee(
                value,
                style: theme.textTheme.bodyMedium?.copyWith(
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _DebugDetails extends StatefulWidget {
  const _DebugDetails({required this.devices, required this.error});
  final List<String> devices;
  final String error;

  @override
  State<_DebugDetails> createState() => _DebugDetailsState();
}

class _DebugDetailsState extends State<_DebugDetails> {
  bool expanded = false;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        TextButton.icon(
          onPressed: () => setState(() => expanded = !expanded),
          icon: Icon(
            expanded ? Icons.expand_less_rounded : Icons.expand_more_rounded,
          ),
          label: const Text('设备与诊断'),
          style: TextButton.styleFrom(
            foregroundColor: theme.colorScheme.primary,
            padding: EdgeInsets.zero,
            minimumSize: const Size(48, 40),
          ),
        ),
        if (expanded) ...[
          if (widget.devices.isEmpty) const Text('未读取到显卡信息'),
          for (final device in widget.devices)
            SelectionArea(
              child: OverflowMarquee(
                device,
                style: theme.textTheme.bodyMedium?.copyWith(height: 1.55),
              ),
            ),
          if (widget.error.isNotEmpty)
            SelectableText(
              '诊断信息：${widget.error}',
              style: theme.textTheme.bodyMedium?.copyWith(height: 1.55),
            ),
        ],
      ],
    );
  }
}

class _InstalledPackagesDialog extends StatefulWidget {
  const _InstalledPackagesDialog({
    required this.apiClient,
    required this.onShowMessage,
  });

  final NeriApiClient apiClient;
  final ValueChanged<String> onShowMessage;

  @override
  State<_InstalledPackagesDialog> createState() =>
      _InstalledPackagesDialogState();
}

class _InstalledPackagesDialogState extends State<_InstalledPackagesDialog> {
  late final Future<List<InstalledPackageInfo>> _packagesFuture;

  @override
  void initState() {
    super.initState();
    _packagesFuture = widget.apiClient.fetchInstalledPackages();
  }

  Future<void> _copyPackages(List<InstalledPackageInfo> packages) async {
    final text = packages
        .map((package) => '${package.name}==${package.version}')
        .join('\n');
    await Clipboard.setData(ClipboardData(text: text));
    widget.onShowMessage('已安装库列表已复制');
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return AlertDialog(
      insetPadding: _settingsDialogInsetPadding(context),
      title: const NeriDialogTitle(
        icon: Icons.inventory_2_rounded,
        title: '已安装库',
      ),
      content: SizedBox(
        width: 560,
        height: _settingsDialogListHeight(context, preferred: 520),
        child: FutureBuilder<List<InstalledPackageInfo>>(
          future: _packagesFuture,
          builder: (context, snapshot) {
            if (snapshot.connectionState != ConnectionState.done) {
              return const Center(child: SettingsProgressIndicator());
            }
            if (snapshot.hasError) {
              return _DebugDialogMessage(
                icon: Icons.error_outline_rounded,
                message: '读取已安装库失败：${snapshot.error}',
              );
            }

            final packages = snapshot.data ?? const <InstalledPackageInfo>[];
            if (packages.isEmpty) {
              return const _DebugDialogMessage(
                icon: Icons.inventory_2_outlined,
                message: '未读取到已安装库。',
              );
            }

            return Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Row(
                  children: [
                    Expanded(
                      child: Text(
                        '${packages.length} 个库',
                        style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                          color: scheme.onSurfaceVariant,
                        ),
                      ),
                    ),
                    TextButton.icon(
                      onPressed: () => _copyPackages(packages),
                      icon: const Icon(Icons.copy_rounded),
                      label: const Text('复制全部'),
                    ),
                  ],
                ),
                const SizedBox(height: 8),
                Expanded(
                  child: Material(
                    color: scheme.surfaceContainerLow,
                    borderRadius: BorderRadius.circular(16),
                    clipBehavior: Clip.antiAlias,
                    child: ListView.separated(
                      padding: const EdgeInsets.symmetric(vertical: 4),
                      itemCount: packages.length,
                      separatorBuilder: (_, _) => Divider(
                        height: 1,
                        indent: 12,
                        endIndent: 12,
                        color: scheme.outlineVariant.withValues(alpha: 0.5),
                      ),
                      itemBuilder: (context, index) {
                        final package = packages[index];
                        return ListTile(
                          dense: true,
                          contentPadding: const EdgeInsets.symmetric(
                            horizontal: 12,
                          ),
                          title: Text(
                            package.name,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                          ),
                          trailing: SelectableText(package.version),
                        );
                      },
                    ),
                  ),
                ),
              ],
            );
          },
        ),
      ),
      actions: [
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text('关闭'),
        ),
      ],
    );
  }
}

class _SoftwareLogsDialog extends StatefulWidget {
  const _SoftwareLogsDialog({required this.onShowMessage});

  final ValueChanged<String> onShowMessage;

  @override
  State<_SoftwareLogsDialog> createState() => _SoftwareLogsDialogState();
}

class _SoftwareLogsDialogState extends State<_SoftwareLogsDialog> {
  static const _logPreviewMaxBytes = 32000;

  final _logReader = LocalDebugLogReader();
  late final Future<List<DebugLogInfo>> _logsFuture;
  DebugLogInfo? _selectedLog;
  Future<DebugLogContent>? _contentFuture;

  @override
  void initState() {
    super.initState();
    _logsFuture = _logReader.listLogs();
  }

  void _selectLog(DebugLogInfo log) {
    setState(() {
      _selectedLog = log;
      _contentFuture = _logReader.readLog(log, maxBytes: _logPreviewMaxBytes);
    });
  }

  void _previewSelectedLog() {
    final log = _selectedLog;
    if (log == null) return;
    setState(() {
      _contentFuture = _logReader.readLog(log, maxBytes: _logPreviewMaxBytes);
    });
  }

  Future<void> _copyLog(DebugLogContent log) async {
    await Clipboard.setData(ClipboardData(text: log.content));
    widget.onShowMessage('日志内容已复制');
  }

  Future<void> _openLogExternally(DebugLogInfo log) async {
    try {
      final result = await ExternalTargetLauncher.open(log.path);
      if (result == null) {
        await Clipboard.setData(ClipboardData(text: log.path));
        widget.onShowMessage('日志路径已复制');
        return;
      }
      widget.onShowMessage('已交给系统打开日志');
    } catch (error) {
      await Clipboard.setData(ClipboardData(text: log.path));
      widget.onShowMessage('打开日志失败，已复制路径：$error');
    }
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return AlertDialog(
      insetPadding: _settingsDialogInsetPadding(context),
      title: const NeriDialogTitle(
        icon: Icons.receipt_long_rounded,
        title: '软件日志',
      ),
      content: SizedBox(
        width: 820,
        height: _settingsDialogListHeight(context, preferred: 560),
        child: FutureBuilder<List<DebugLogInfo>>(
          future: _logsFuture,
          builder: (context, snapshot) {
            if (snapshot.connectionState != ConnectionState.done) {
              return const Center(child: SettingsProgressIndicator());
            }
            if (snapshot.hasError) {
              return _DebugDialogMessage(
                icon: Icons.error_outline_rounded,
                message: '读取软件日志失败：${snapshot.error}',
              );
            }

            final logs = snapshot.data ?? const <DebugLogInfo>[];
            if (logs.isEmpty) {
              return const _DebugDialogMessage(
                icon: Icons.receipt_long_outlined,
                message: '未找到软件日志。',
              );
            }
            if (_selectedLog == null) {
              WidgetsBinding.instance.addPostFrameCallback((_) {
                if (mounted && _selectedLog == null) {
                  _selectLog(logs.first);
                }
              });
            }

            final logList = Material(
              color: scheme.surfaceContainerLow,
              borderRadius: BorderRadius.circular(16),
              clipBehavior: Clip.antiAlias,
              child: ListView.separated(
                padding: const EdgeInsets.symmetric(vertical: 4),
                itemCount: logs.length,
                separatorBuilder: (_, _) => Divider(
                  height: 1,
                  indent: 12,
                  endIndent: 12,
                  color: scheme.outlineVariant.withValues(alpha: 0.5),
                ),
                itemBuilder: (context, index) {
                  final log = logs[index];
                  return ListTile(
                    dense: true,
                    selected: log.path == _selectedLog?.path,
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(12),
                    ),
                    contentPadding: const EdgeInsets.symmetric(horizontal: 12),
                    title: Text(
                      log.name,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                    ),
                    subtitle: Text(_formatBytes(log.sizeBytes)),
                    onTap: () => _selectLog(log),
                  );
                },
              ),
            );
            final contentPane = Container(
              padding: const EdgeInsets.fromLTRB(14, 12, 10, 12),
              decoration: BoxDecoration(
                color: scheme.surfaceContainerLow,
                borderRadius: BorderRadius.circular(16),
              ),
              child: _buildSelectedLogContent(),
            );
            return LayoutBuilder(
              builder: (context, constraints) {
                final stacked =
                    constraints.maxWidth < 560 * _settingsTextScale(context);
                if (stacked) {
                  return Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      SizedBox(
                        height: math.min(150.0, constraints.maxHeight * 0.34),
                        child: logList,
                      ),
                      const SizedBox(height: 10),
                      Expanded(child: contentPane),
                    ],
                  );
                }
                return Row(
                  children: [
                    SizedBox(width: 260, child: logList),
                    const SizedBox(width: 12),
                    Expanded(child: contentPane),
                  ],
                );
              },
            );
          },
        ),
      ),
      actions: [
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text('关闭'),
        ),
      ],
    );
  }

  Widget _buildSelectedLogContent() {
    final selectedLog = _selectedLog;
    if (selectedLog == null) {
      return const _DebugDialogMessage(
        icon: Icons.receipt_long_outlined,
        message: '选择一个日志查看内容。',
      );
    }

    final future = _contentFuture;
    if (future == null) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          _SelectedLogHeader(
            log: selectedLog,
            onPreview: _previewSelectedLog,
            onOpenExternal: () => _openLogExternally(selectedLog),
          ),
          const SizedBox(height: 12),
          Expanded(
            child: _DebugDialogMessage(
              icon: Icons.article_outlined,
              message: '正在准备日志预览，也可以用系统打开完整日志。',
            ),
          ),
        ],
      );
    }

    return FutureBuilder<DebugLogContent>(
      future: future,
      builder: (context, snapshot) {
        if (snapshot.connectionState != ConnectionState.done) {
          return const Center(child: SettingsProgressIndicator());
        }
        if (snapshot.hasError) {
          return _DebugDialogMessage(
            icon: Icons.error_outline_rounded,
            message: '读取日志内容失败：${snapshot.error}',
          );
        }

        final log = snapshot.data;
        if (log == null) {
          return const _DebugDialogMessage(
            icon: Icons.receipt_long_outlined,
            message: '日志内容为空。',
          );
        }

        return Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            _SelectedLogHeader(
              log: log,
              onPreview: _previewSelectedLog,
              onOpenExternal: () => _openLogExternally(log),
              onCopy: () => _copyLog(log),
            ),
            if (log.truncated)
              Padding(
                padding: const EdgeInsets.only(top: 6),
                child: Text(
                  '内容过长，仅显示末尾部分。',
                  style: Theme.of(context).textTheme.bodySmall?.copyWith(
                    color: Theme.of(context).colorScheme.error,
                  ),
                ),
              ),
            const SizedBox(height: 8),
            Expanded(
              child: Scrollbar(
                child: SingleChildScrollView(
                  child: SelectableText(
                    log.content.isEmpty ? '日志为空。' : log.content,
                    style: const TextStyle(
                      fontFamily: 'Consolas',
                      fontSize: 12,
                    ),
                  ),
                ),
              ),
            ),
          ],
        );
      },
    );
  }
}

class _SelectedLogHeader extends StatelessWidget {
  const _SelectedLogHeader({
    required this.log,
    required this.onPreview,
    required this.onOpenExternal,
    this.onCopy,
  });

  final DebugLogInfo log;
  final VoidCallback onPreview;
  final VoidCallback onOpenExternal;
  final VoidCallback? onCopy;

  @override
  Widget build(BuildContext context) {
    final textTheme = Theme.of(context).textTheme;
    final scheme = Theme.of(context).colorScheme;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Text(
          log.name,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: textTheme.titleSmall,
        ),
        const SizedBox(height: 4),
        Text(
          '${_formatBytes(log.sizeBytes)}'
          '${log.modifiedAt == null ? '' : ' · ${_formatLogTime(log.modifiedAt)}'}',
          style: textTheme.bodySmall?.copyWith(color: scheme.onSurfaceVariant),
        ),
        const SizedBox(height: 8),
        LayoutBuilder(
          builder: (context, constraints) {
            if (constraints.maxWidth < 360 * _settingsTextScale(context)) {
              return Wrap(
                spacing: 8,
                runSpacing: 8,
                children: [
                  IconButton.filledTonal(
                    tooltip: '预览尾部',
                    onPressed: onPreview,
                    icon: const Icon(Icons.segment_rounded),
                  ),
                  IconButton.outlined(
                    tooltip: '用系统打开',
                    onPressed: onOpenExternal,
                    icon: const Icon(Icons.open_in_new_rounded),
                  ),
                  if (onCopy != null)
                    IconButton(
                      tooltip: '复制预览',
                      onPressed: onCopy,
                      icon: const Icon(Icons.copy_rounded),
                    ),
                ],
              );
            }
            return Wrap(
              spacing: 8,
              runSpacing: 8,
              children: [
                FilledButton.tonalIcon(
                  onPressed: onPreview,
                  icon: const Icon(Icons.segment_rounded),
                  label: const Text('预览尾部'),
                ),
                OutlinedButton.icon(
                  onPressed: onOpenExternal,
                  icon: const Icon(Icons.open_in_new_rounded),
                  label: const Text('用系统打开'),
                ),
                if (onCopy != null)
                  TextButton.icon(
                    onPressed: onCopy,
                    icon: const Icon(Icons.copy_rounded),
                    label: const Text('复制预览'),
                  ),
              ],
            );
          },
        ),
      ],
    );
  }
}

class _DebugDialogMessage extends StatelessWidget {
  const _DebugDialogMessage({required this.icon, required this.message});

  final IconData icon;
  final String message;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Center(
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          NeriEmblem(icon, size: 44),
          const SizedBox(height: 12),
          ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 360),
            child: Text(
              message,
              textAlign: TextAlign.center,
              style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                color: scheme.onSurfaceVariant,
                height: 1.5,
              ),
            ),
          ),
        ],
      ),
    );
  }
}
