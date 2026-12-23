part of 'settings_screen.dart';

class _AboutInfo extends StatefulWidget {
  const _AboutInfo({
    required this.settings,
    required this.debugModeEnabled,
    required this.debugModeSaving,
    required this.onDebugModeChanged,
    required this.onOpenUrl,
    required this.onShowMessage,
  });

  final NeriSettings? settings;
  final bool debugModeEnabled;
  final bool debugModeSaving;
  final ValueChanged<bool> onDebugModeChanged;
  final ValueChanged<String> onOpenUrl;
  final ValueChanged<String> onShowMessage;

  @override
  State<_AboutInfo> createState() => _AboutInfoState();
}

class _AboutInfoState extends State<_AboutInfo> {
  int _versionTapCount = 0;
  Timer? _versionTapResetTimer;

  @override
  void didUpdateWidget(covariant _AboutInfo oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.debugModeEnabled != widget.debugModeEnabled) {
      _versionTapResetTimer?.cancel();
      _versionTapCount = 0;
    }
  }

  @override
  void dispose() {
    _versionTapResetTimer?.cancel();
    super.dispose();
  }

  void _handleVersionTap() {
    if (widget.debugModeSaving) {
      widget.onShowMessage('调试模式正在保存');
      return;
    }
    if (widget.debugModeEnabled) {
      widget.onShowMessage('调试模式已开启');
      return;
    }

    final nextCount = _versionTapCount + 1;
    final remaining = _debugTapThreshold - nextCount;
    _versionTapResetTimer?.cancel();

    if (remaining <= 0) {
      setState(() => _versionTapCount = 0);
      widget.onDebugModeChanged(true);
      return;
    }

    setState(() => _versionTapCount = nextCount);
    if (remaining <= 2) {
      widget.onShowMessage('再点击 $remaining 次开启调试模式');
    }
    _versionTapResetTimer = Timer(_debugTapResetDuration, () {
      if (!mounted) return;
      setState(() => _versionTapCount = 0);
    });
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final textTheme = Theme.of(context).textTheme;
    final settings = widget.settings;
    final version = settings?.appVersion.isNotEmpty == true
        ? settings!.appVersion
        : '未读取到版本信息';

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(4, 4, 4, 12),
          child: Row(
            children: [
              _AboutLogo(color: scheme.primary),
              const SizedBox(width: 16),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'Neri',
                      style: textTheme.headlineSmall?.copyWith(
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                    const SizedBox(height: 4),
                    Text(
                      'NERI Enables Rapid Identification',
                      style: textTheme.bodyMedium?.copyWith(
                        color: scheme.onSurfaceVariant,
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
        Card.outlined(
          margin: EdgeInsets.zero,
          clipBehavior: Clip.antiAlias,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(20),
          ),
          child: Column(
            children: [
              ListTile(
                leading: const Icon(Icons.tag_rounded),
                title: const Text('版本号'),
                subtitle: Text(version),
                trailing: widget.debugModeEnabled
                    ? Tooltip(
                        message: '调试模式已开启',
                        child: Icon(
                          Icons.bug_report_rounded,
                          color: scheme.primary,
                        ),
                      )
                    : null,
                onTap: _handleVersionTap,
              ),
              const Divider(height: 1),
              ListTile(
                leading: const Icon(Icons.article_outlined),
                title: const Text('更新说明'),
                subtitle: const Text('查看版本更新记录'),
                trailing: const Icon(Icons.open_in_new_rounded),
                onTap: () => widget.onOpenUrl(_releaseNotesUrl),
              ),
              const Divider(height: 1),
              ListTile(
                leading: const Icon(Icons.language_rounded),
                title: const Text('官网'),
                subtitle: const Text('访问 Neri 官方网站'),
                trailing: const Icon(Icons.open_in_new_rounded),
                onTap: () => widget.onOpenUrl(_officialWebsiteUrl),
              ),
              const Divider(height: 1),
              ListTile(
                leading: const Icon(Icons.feedback_outlined),
                title: const Text('反馈建议'),
                subtitle: const Text('提交问题或功能建议'),
                trailing: const Icon(Icons.open_in_new_rounded),
                onTap: () => widget.onOpenUrl(_feedbackUrl),
              ),
              const Divider(height: 1),
              ListTile(
                leading: const Icon(Icons.code_rounded),
                title: const Text('源代码'),
                subtitle: const Text('查看 GitHub 项目仓库'),
                trailing: const Icon(Icons.open_in_new_rounded),
                onTap: () => widget.onOpenUrl(_sourceCodeUrl),
              ),
            ],
          ),
        ),
      ],
    );
  }
}

class _AboutLogo extends StatelessWidget {
  const _AboutLogo({required this.color});

  final Color color;
  static File? _cachedLogoFile;

  @override
  Widget build(BuildContext context) {
    final logoFile = _resolveLogoFile();
    return ClipRRect(
      borderRadius: BorderRadius.circular(8),
      child: Image.file(
        logoFile,
        width: 56,
        height: 56,
        cacheWidth: (56 * MediaQuery.devicePixelRatioOf(context)).ceil(),
        fit: BoxFit.contain,
        errorBuilder: (context, error, stackTrace) {
          return Icon(Icons.camera_outdoor_rounded, size: 48, color: color);
        },
      ),
    );
  }

  File _resolveLogoFile() {
    final cached = _cachedLogoFile;
    if (cached != null) return cached;
    final candidates = <File>[File('res/logo.png'), File('../res/logo.png')];
    for (final file in candidates) {
      if (file.existsSync()) {
        _cachedLogoFile = file;
        return file;
      }
    }
    _cachedLogoFile = candidates.first;
    return candidates.first;
  }
}

class _MutedText extends StatelessWidget {
  const _MutedText(this.text);

  final String text;

  @override
  Widget build(BuildContext context) {
    return Align(
      alignment: Alignment.centerLeft,
      child: Text(
        text,
        style: Theme.of(context).textTheme.bodySmall?.copyWith(
          color: Theme.of(context).colorScheme.onSurfaceVariant,
        ),
      ),
    );
  }
}

class _ColorSwatch extends StatelessWidget {
  const _ColorSwatch({
    required this.option,
    required this.selected,
    required this.onTap,
  });

  final SeedColorOption option;
  final bool selected;
  final VoidCallback? onTap;
  static final Map<(int, Brightness), ColorScheme> _previewSchemeCache = {};

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final preview = _previewSchemeCache.putIfAbsent(
      (option.color.toARGB32(), theme.brightness),
      () => ColorScheme.fromSeed(
        seedColor: option.color,
        brightness: theme.brightness,
      ),
    );
    final reduceMotion = MediaQuery.disableAnimationsOf(context);

    return Semantics(
      selected: selected,
      inMutuallyExclusiveGroup: true,
      child: Tooltip(
        message: option.label,
        excludeFromSemantics: true,
        child: TextButton(
          onPressed: onTap,
          style: TextButton.styleFrom(
            foregroundColor: selected
                ? scheme.onSecondaryContainer
                : scheme.onSurfaceVariant,
            backgroundColor: selected
                ? scheme.secondaryContainer
                : scheme.surfaceContainerLow,
            disabledBackgroundColor: scheme.surfaceContainerLow,
            minimumSize: const Size(48, 48),
            padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 12),
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(selected ? 24 : 14),
            ),
            animationDuration: reduceMotion
                ? Duration.zero
                : const Duration(milliseconds: 220),
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              AnimatedScale(
                scale: selected ? 1.08 : 1,
                duration: reduceMotion
                    ? Duration.zero
                    : const Duration(milliseconds: 320),
                curve: const Cubic(0.34, 1.56, 0.64, 1),
                child: Opacity(
                  opacity: onTap == null ? 0.38 : 1,
                  child: SizedBox(
                    width: 64,
                    height: 42,
                    child: Stack(
                      fit: StackFit.expand,
                      children: [
                        CustomPaint(painter: _PaletteLandscapePainter(preview)),
                        if (selected)
                          Align(
                            alignment: AlignmentDirectional.bottomEnd,
                            child: CircleAvatar(
                              radius: 11,
                              backgroundColor: scheme.primary,
                              foregroundColor: scheme.onPrimary,
                              child: const Icon(Icons.check_rounded, size: 16),
                            ),
                          ),
                      ],
                    ),
                  ),
                ),
              ),
              const SizedBox(height: 8),
              Text(
                option.label,
                textAlign: TextAlign.center,
                style: TextStyle(
                  fontWeight: selected ? FontWeight.w700 : FontWeight.w500,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _PaletteLandscapePainter extends CustomPainter {
  const _PaletteLandscapePainter(this.scheme);

  final ColorScheme scheme;

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint();
    final w = size.width;
    final h = size.height;
    canvas.save();
    canvas.clipRRect(
      RRect.fromRectAndRadius(Offset.zero & size, const Radius.circular(12)),
    );
    canvas.drawColor(scheme.primaryContainer, BlendMode.srcOver);
    canvas.drawCircle(
      Offset(w * 0.72, h * 0.32),
      h * 0.15,
      paint..color = scheme.tertiary,
    );
    canvas.drawPath(
      Path()
        ..moveTo(0, h * 0.66)
        ..lineTo(w * 0.32, h * 0.24)
        ..lineTo(w, h)
        ..lineTo(0, h)
        ..close(),
      paint..color = scheme.secondary,
    );
    canvas.drawPath(
      Path()
        ..moveTo(0, h)
        ..quadraticBezierTo(w * 0.52, h * 0.46, w, h * 0.58)
        ..lineTo(w, h)
        ..close(),
      paint..color = scheme.primary,
    );
    canvas.restore();
  }

  @override
  bool shouldRepaint(covariant _PaletteLandscapePainter oldDelegate) {
    return oldDelegate.scheme != scheme;
  }
}

String _debugInfoText({
  required NeriSettings? settings,
  required NeriApiClient apiClient,
  required bool debugModeEnabled,
  RuntimeDiagnostics? runtime,
}) {
  final missing = settings?.missingYoloDependencies ?? const <String>[];
  final backendVersion = runtime?.backendVersion.isNotEmpty == true
      ? runtime!.backendVersion
      : settings?.appVersion ?? '';
  return <String>[
    'Neri debug information',
    'Frontend version: $frontendVersion',
    'Backend version: $backendVersion',
    'Backend URL: ${apiClient.baseUrl}',
    'Debug mode: $debugModeEnabled',
    'Platform: ${Platform.operatingSystem} ${Platform.operatingSystemVersion}',
    'GPU status: ${runtime == null ? settings?.gpuAvailable ?? false : _runtimeGpuStatus(runtime)}',
    'Missing YOLO dependencies: ${missing.isEmpty ? 'none' : missing.join(', ')}',
    'Model directory: ${settings?.modelDirectory ?? ''}',
    'Classification model directory: ${settings?.classificationModelDirectory ?? ''}',
    'Detection model count: ${settings?.availableModels.length ?? 0}',
    'Classification model count: ${settings?.availableClassificationModels.length ?? 0}',
  ].join('\n');
}

String _runtimeGpuStatus(RuntimeDiagnostics runtime) {
  final pytorchVersion = runtime.pytorchInstalled
      ? 'PyTorch ${runtime.pytorchVersion?.isNotEmpty == true ? runtime.pytorchVersion : '未知版本'}'
      : 'PyTorch 未安装';
  final cudaVersion = runtime.pytorchCudaVersion?.isNotEmpty == true
      ? 'CUDA ${runtime.pytorchCudaVersion}'
      : null;
  final deviceNames = runtime.gpuDevices.isNotEmpty
      ? runtime.gpuDevices
      : runtime.hardwareGpus;
  final devices = deviceNames.isEmpty ? '未读取到显卡信息' : deviceNames.join('、');
  final status = runtime.gpuAvailable ? '可用' : '不可用';
  final parts = <String>[status, devices, pytorchVersion];
  if (cudaVersion != null) parts.add(cudaVersion);
  if (runtime.error?.isNotEmpty == true) {
    parts.add('诊断信息：${runtime.error}');
  }
  return parts.join(' · ');
}

String _formatBytes(int bytes) {
  if (bytes < 1024) return '$bytes B';
  const units = <String>['KB', 'MB', 'GB'];
  var value = bytes / 1024;
  var index = 0;
  while (value >= 1024 && index < units.length - 1) {
    value /= 1024;
    index += 1;
  }
  return '${value.toStringAsFixed(value >= 10 ? 1 : 2)} ${units[index]}';
}

String _formatLogTime(String? value) {
  if (value == null || value.isEmpty) return '';
  try {
    return DateTime.parse(value).toLocal().toString().split('.').first;
  } catch (_) {
    return value;
  }
}

bool _boolSetting(Map<String, dynamic> values, String key, bool fallback) {
  return SettingsValueReader.asBool(values, key, fallback);
}

double _doubleSetting(
  Map<String, dynamic> values,
  String key,
  double fallback,
) {
  return SettingsValueReader.asDouble(values, key, fallback);
}

int _intSetting(Map<String, dynamic> values, String key, int fallback) {
  return SettingsValueReader.asInt(values, key, fallback, roundNonInt: true);
}

String _stringSetting(
  Map<String, dynamic> values,
  String key,
  String fallback,
) {
  return SettingsValueReader.asString(values, key, fallback);
}

List<String> _stringListSetting(
  Map<String, dynamic> values,
  String key,
  List<String> fallback,
) {
  return SettingsValueReader.asStringList(
    values,
    key,
    fallback,
    copyFallback: true,
  );
}

Map<String, int> _intMapSetting(Map<String, dynamic> values, String key) {
  return SettingsValueReader.asIntMap(values, key, roundNonInt: true);
}
