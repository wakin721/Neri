part of 'settings_screen.dart';

List<_SettingsOption<String>> _modelSettingsOptions(List<ModelInfo> models) {
  final bundledModels = models
      .where((model) => model.source == 'bundled')
      .toList();
  final userModels = models
      .where((model) => model.source != 'sync' && model.source != 'bundled')
      .toList();
  final cloudModels = models.where((model) => model.source == 'sync').toList();
  return <_SettingsOption<String>>[
    const _SettingsOption<String>(value: '', label: '不使用'),
    if (bundledModels.isNotEmpty) ...[
      const _SettingsOption<String>(
        value: '__neri_header_bundled__',
        label: '内置模型',
        enabled: false,
      ),
      for (final model in bundledModels)
        _SettingsOption<String>(value: model.path, label: model.selectorLabel),
    ],
    if (userModels.isNotEmpty) ...[
      const _SettingsOption<String>(
        value: '__neri_header_user__',
        label: '用户模型',
        enabled: false,
      ),
      for (final model in userModels)
        _SettingsOption<String>(value: model.path, label: model.selectorLabel),
    ],
    if (cloudModels.isNotEmpty) ...[
      const _SettingsOption<String>(
        value: '__neri_header_sync__',
        label: 'NeriCloud',
        enabled: false,
      ),
      for (final model in cloudModels)
        _SettingsOption<String>(value: model.path, label: model.selectorLabel),
    ],
  ];
}

class _PreviewCacheLimitDialog extends StatefulWidget {
  const _PreviewCacheLimitDialog({required this.initialLimit});

  final int initialLimit;

  @override
  State<_PreviewCacheLimitDialog> createState() =>
      _PreviewCacheLimitDialogState();
}

class _PreviewCacheLimitDialogState extends State<_PreviewCacheLimitDialog> {
  late final _controller = TextEditingController(
    text: widget.initialLimit.toString(),
  );

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final value = int.tryParse(_controller.text.trim());
    final valid =
        value != null && value >= 0 && value <= maximumPreviewCacheLimitMb;
    return AlertDialog(
      insetPadding: _settingsDialogInsetPadding(context),
      title: const NeriDialogTitle(
        icon: Icons.storage_rounded,
        title: '扫描缓存容量上限',
      ),
      content: SizedBox(
        width: 360,
        child: TextField(
          key: const ValueKey('preview-cache-limit-input'),
          controller: _controller,
          autofocus: true,
          keyboardType: TextInputType.number,
          decoration: InputDecoration(
            labelText: '最大保留大小（MB）',
            helperText: '0表示不保留，最大$maximumPreviewCacheLimitMb MB',
            errorText: valid ? null : '请输入0到$maximumPreviewCacheLimitMb之间的整数',
          ),
          onChanged: (_) => setState(() {}),
        ),
      ),
      actions: [
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text('取消'),
        ),
        FilledButton(
          onPressed: valid ? () => Navigator.of(context).pop(value) : null,
          child: const Text('应用'),
        ),
      ],
    );
  }
}

class _SettingsGuideButton extends StatelessWidget {
  const _SettingsGuideButton({required this.onPressed, this.expanded = false});

  final VoidCallback? onPressed;
  final bool expanded;

  @override
  Widget build(BuildContext context) {
    if (onPressed == null) return const SizedBox.shrink();
    final colors = Theme.of(context).colorScheme;
    return FilledButton.tonalIcon(
      onPressed: onPressed,
      style: FilledButton.styleFrom(
        backgroundColor: colors.surface,
        foregroundColor: colors.primary,
        side: BorderSide(color: colors.outlineVariant),
        minimumSize: expanded ? const Size.fromHeight(48) : const Size(48, 48),
        padding: EdgeInsets.symmetric(horizontal: expanded ? 20 : 16),
      ),
      icon: const Icon(Icons.help_outline_rounded, size: 20),
      label: const Text('新手指引'),
    );
  }
}

class _SettingsTabs extends StatelessWidget {
  const _SettingsTabs({
    required this.sections,
    required this.selectedIndex,
    required this.onSelected,
  });

  final List<(String, IconData, IconData)> sections;
  final int selectedIndex;
  final ValueChanged<int> onSelected;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final labelStyle = theme.textTheme.labelLarge;

    return Row(
      children: [
        Expanded(
          child: RoundedScrollViewport(
            radius: 24,
            inset: const EdgeInsets.all(8),
            child: TabBar(
              isScrollable: true,
              tabAlignment: TabAlignment.start,
              labelPadding: const EdgeInsets.symmetric(horizontal: 16),
              dividerHeight: 0,
              indicatorSize: TabBarIndicatorSize.tab,
              indicator: ShapeDecoration(
                color: scheme.secondaryContainer,
                shape: const StadiumBorder(),
              ),
              labelColor: scheme.onSecondaryContainer,
              unselectedLabelColor: scheme.onSurfaceVariant,
              labelStyle: labelStyle?.copyWith(fontWeight: FontWeight.w700),
              unselectedLabelStyle: labelStyle,
              onTap: onSelected,
              tabs: [
                for (final (index, section) in sections.indexed)
                  ConstrainedBox(
                    constraints: const BoxConstraints(minHeight: 48),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Icon(
                          index == selectedIndex ? section.$3 : section.$2,
                          size: 20,
                        ),
                        const SizedBox(width: 8),
                        Text(section.$1),
                      ],
                    ),
                  ),
              ],
            ),
          ),
        ),
        PopupMenuButton<int>(
          tooltip: '切换设置分区',
          style: IconButton.styleFrom(minimumSize: const Size(48, 48)),
          icon: const Icon(Icons.expand_more_rounded),
          initialValue: selectedIndex,
          onSelected: (index) {
            DefaultTabController.of(context).animateTo(index);
            onSelected(index);
          },
          itemBuilder: (context) => [
            for (final (index, section) in sections.indexed)
              CheckedPopupMenuItem<int>(
                value: index,
                checked: index == selectedIndex,
                child: Text(section.$1),
              ),
          ],
        ),
      ],
    );
  }
}

class _MaintenanceActions extends StatelessWidget {
  const _MaintenanceActions({required this.field, required this.actions});

  final Widget field;
  final List<Widget> actions;

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, constraints) {
        final minWidth = actions.length > 1 ? 440 : 340;
        if (constraints.maxWidth < minWidth * _settingsTextScale(context)) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.end,
            children: [
              field,
              const SizedBox(height: 8),
              Wrap(
                alignment: WrapAlignment.end,
                spacing: 8,
                runSpacing: 8,
                children: actions,
              ),
            ],
          );
        }
        return Row(
          children: [
            Expanded(child: field),
            for (final action in actions) ...[const SizedBox(width: 8), action],
          ],
        );
      },
    );
  }
}

class _SettingsOption<T> {
  const _SettingsOption({
    required this.value,
    required this.label,
    this.enabled = true,
  });

  final T value;
  final String label;
  final bool enabled;
}

class _SettingsMenuButton<T> extends StatelessWidget {
  const _SettingsMenuButton({
    required this.value,
    required this.options,
    required this.onChanged,
    this.placeholder = '请选择',
    this.minMenuWidth = 180,
    this.maxMenuWidth = 360,
    this.enabled = true,
    super.key,
  });

  final T? value;
  final List<_SettingsOption<T>> options;
  final ValueChanged<T> onChanged;
  final String placeholder;
  final double minMenuWidth;
  final double maxMenuWidth;
  final bool enabled;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final selectedOption = _selectedOption;
    final label = selectedOption?.label ?? placeholder;
    final canOpen = enabled && options.isNotEmpty;

    return Align(
      widthFactor: 1,
      alignment: AlignmentDirectional.centerEnd,
      child: MenuAnchor(
        style: appMenuStyle(context, minWidth: minMenuWidth),
        menuChildren: [
          ConstrainedBox(
            constraints: BoxConstraints(maxHeight: appMenuMaxHeight(context)),
            child: RoundedScrollViewport.singleChild(
              primary: false,
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  for (final option in options)
                    MenuItemButton(
                      style: appMenuItemStyle(
                        context,
                        selected: option.value == value,
                        minWidth: minMenuWidth,
                      ),
                      leadingIcon: option.value == value
                          ? const Icon(Icons.check_rounded)
                          : const SizedBox(width: 24),
                      onPressed: option.enabled
                          ? () => onChanged(option.value)
                          : null,
                      child: ConstrainedBox(
                        constraints: BoxConstraints(
                          minWidth: minMenuWidth,
                          maxWidth: maxMenuWidth,
                        ),
                        child: Text(
                          option.label,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                    ),
                ],
              ),
            ),
          ),
        ],
        builder: (context, controller, child) {
          return TextButton(
            onPressed: canOpen
                ? () {
                    if (controller.isOpen) {
                      controller.close();
                    } else {
                      controller.open();
                    }
                  }
                : null,
            style: TextButton.styleFrom(
              foregroundColor: scheme.primary,
              backgroundColor: scheme.surfaceContainerLow,
              disabledForegroundColor: scheme.onSurfaceVariant,
              minimumSize: const Size(48, 48),
              visualDensity: VisualDensity.standard,
              shape: const StadiumBorder(),
              padding: const EdgeInsetsDirectional.fromSTEB(16, 10, 12, 10),
              textStyle: Theme.of(
                context,
              ).textTheme.labelLarge?.copyWith(fontWeight: FontWeight.w700),
            ),
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 320),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Flexible(child: OverflowMarquee(label)),
                  const SizedBox(width: 6),
                  Icon(
                    controller.isOpen
                        ? Icons.expand_less_rounded
                        : Icons.expand_more_rounded,
                    size: 20,
                  ),
                ],
              ),
            ),
          );
        },
      ),
    );
  }

  _SettingsOption<T>? get _selectedOption {
    for (final option in options) {
      if (option.value == value) return option;
    }
    return null;
  }
}

class _SettingsPanel extends StatelessWidget {
  const _SettingsPanel({
    required this.title,
    required this.subtitle,
    required this.icon,
    required this.child,
    this.firstInGroup = false,
    this.lastInGroup = false,
    this.stackControl = false,
    this.scrollSubtitle = false,
  });

  final String title;
  final String subtitle;
  final IconData icon;
  final Widget child;
  final bool firstInGroup;
  final bool lastInGroup;
  final bool stackControl;
  final bool scrollSubtitle;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final scale = _settingsTextScale(context);
    const outer = Radius.circular(20);
    const inner = Radius.circular(6);

    return Padding(
      padding: EdgeInsets.only(bottom: lastInGroup ? 0 : 3),
      child: Material(
        color: scheme.surface,
        borderRadius: BorderRadius.vertical(
          top: firstInGroup ? outer : inner,
          bottom: lastInGroup ? outer : inner,
        ),
        child: LayoutBuilder(
          builder: (context, constraints) {
            final narrow = constraints.maxWidth < 420 * scale;
            final subtitleStyle = theme.textTheme.bodyMedium?.copyWith(
              color: scheme.onSurfaceVariant,
            );
            final label = Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Icon(icon, size: 22, color: scheme.primary),
                SizedBox(width: narrow ? 8 : 14),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        title,
                        style: theme.textTheme.titleMedium?.copyWith(
                          color: scheme.onSurface,
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                      const SizedBox(height: 4),
                      if (scrollSubtitle)
                        OverflowMarquee(subtitle, style: subtitleStyle)
                      else
                        Text(subtitle, style: subtitleStyle),
                    ],
                  ),
                ),
              ],
            );
            final inlineSwitch = child is Switch;
            final stacked =
                stackControl ||
                constraints.maxWidth < (inlineSwitch ? 260 : 680) * scale;
            final control = Align(
              alignment: AlignmentDirectional.centerEnd,
              child: child,
            );
            final row = stacked
                ? Column(children: [label, const SizedBox(height: 12), control])
                : Row(
                    children: [
                      Expanded(flex: 4, child: label),
                      SizedBox(width: narrow ? 8 : 24),
                      if (inlineSwitch)
                        child
                      else
                        Expanded(flex: 5, child: control),
                    ],
                  );

            return Padding(
              padding: EdgeInsets.symmetric(
                horizontal: narrow ? 12 : 18,
                vertical: 16,
              ),
              child: inlineSwitch ? MergeSemantics(child: row) : row,
            );
          },
        ),
      ),
    );
  }
}

double _settingsTextScale(BuildContext context) {
  return math.max(1.0, MediaQuery.textScalerOf(context).scale(14) / 14);
}

EdgeInsets _settingsDialogInsetPadding(BuildContext context) {
  final compact = MediaQuery.sizeOf(context).width < 520;
  return EdgeInsets.symmetric(horizontal: compact ? 16 : 32, vertical: 24);
}

double _settingsDialogListHeight(
  BuildContext context, {
  double preferred = 460,
  double minimum = 220,
}) {
  final media = MediaQuery.of(context);
  final available =
      media.size.height - media.padding.vertical - media.viewInsets.bottom;
  return math.min(preferred, math.max(minimum, available * 0.56));
}

class _LabeledSlider extends StatelessWidget {
  const _LabeledSlider({
    required this.label,
    required this.value,
    required this.min,
    required this.max,
    required this.divisions,
    required this.onChanged,
    this.valueLabel,
    this.valueLabelWidth = 56,
    this.stacked = false,
    this.enabled = true,
  });

  final String label;
  final double value;
  final double min;
  final double max;
  final int divisions;
  final ValueChanged<double> onChanged;
  final String? valueLabel;
  final double valueLabelWidth;
  final bool stacked;
  final bool enabled;

  @override
  Widget build(BuildContext context) {
    final display = valueLabel ?? value.toStringAsFixed(2);
    final theme = Theme.of(context);
    final scale = _settingsTextScale(context);
    final valueText = Text(
      display,
      textAlign: TextAlign.end,
      style: theme.textTheme.labelLarge?.copyWith(
        color: enabled
            ? theme.colorScheme.primary
            : theme.colorScheme.onSurfaceVariant,
        fontWeight: FontWeight.w700,
      ),
    );
    final slider = Semantics(
      label: label,
      child: Slider(
        value: value.clamp(min, max).toDouble(),
        min: min,
        max: max,
        divisions: divisions,
        label: display,
        semanticFormatterCallback: (_) => display,
        onChanged: enabled ? onChanged : null,
      ),
    );
    final vertical = Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Wrap(
          alignment: WrapAlignment.spaceBetween,
          crossAxisAlignment: WrapCrossAlignment.center,
          spacing: 8,
          children: [Text(label), valueText],
        ),
        slider,
      ],
    );
    // A scrollable AlertDialog measures intrinsic height before layout.
    if (stacked) return vertical;
    return LayoutBuilder(
      builder: (context, constraints) {
        final labelWidth = 110 * scale;
        final numberWidth = valueLabelWidth * scale;
        if (constraints.maxWidth < labelWidth + numberWidth + 150) {
          return vertical;
        }
        return Row(
          children: [
            SizedBox(width: labelWidth, child: Text(label)),
            Expanded(child: slider),
            SizedBox(width: numberWidth, child: valueText),
          ],
        );
      },
    );
  }
}

class _AppearanceControls extends StatelessWidget {
  const _AppearanceControls({
    required this.themeNotifier,
    required this.onUpdateTheme,
  });

  final ValueNotifier<ThemeSettings> themeNotifier;
  final ValueChanged<ThemeSettings> onUpdateTheme;

  @override
  Widget build(BuildContext context) {
    return ValueListenableBuilder<ThemeSettings>(
      valueListenable: themeNotifier,
      builder: (context, settings, _) {
        final paletteDisabled = settings.useDynamicColor;
        final scheme = Theme.of(context).colorScheme;
        final scale = _settingsTextScale(context);

        void updateTheme(ThemeSettings next) {
          HapticFeedback.lightImpact();
          onUpdateTheme(next);
        }

        return Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            _SettingsPanel(
              firstInGroup: true,
              title: '主题模式',
              subtitle: '选择浅色、深色或跟随系统',
              icon: Icons.brightness_6_rounded,
              child: LayoutBuilder(
                builder: (context, constraints) {
                  return SegmentedButton<ThemeMode>(
                    direction: constraints.maxWidth < 320 * scale
                        ? Axis.vertical
                        : Axis.horizontal,
                    style: SegmentedButton.styleFrom(
                      minimumSize: const Size(48, 48),
                      visualDensity: VisualDensity.standard,
                      selectedBackgroundColor: scheme.secondaryContainer,
                      selectedForegroundColor: scheme.onSecondaryContainer,
                    ),
                    segments: const [
                      ButtonSegment(
                        value: ThemeMode.light,
                        icon: Icon(Icons.light_mode_rounded),
                        label: Text('浅色'),
                      ),
                      ButtonSegment(
                        value: ThemeMode.dark,
                        icon: Icon(Icons.dark_mode_rounded),
                        label: Text('深色'),
                      ),
                      ButtonSegment(
                        value: ThemeMode.system,
                        icon: Icon(Icons.brightness_auto_rounded),
                        label: Text('自动'),
                      ),
                    ],
                    selected: {settings.themeMode},
                    onSelectionChanged: (selection) {
                      if (selection.isEmpty) return;
                      updateTheme(
                        settings.copyWith(themeMode: selection.first),
                      );
                    },
                  );
                },
              ),
            ),
            _SettingsPanel(
              title: '使用系统动态颜色',
              subtitle: '开启后调色板由系统主题接管',
              icon: Icons.color_lens_rounded,
              child: Switch(
                value: settings.useDynamicColor,
                onChanged: (value) =>
                    updateTheme(settings.copyWith(useDynamicColor: value)),
              ),
            ),
            _SettingsPanel(
              title: paletteDisabled ? '调色板已由系统接管' : '调色板',
              subtitle: '选择应用主色调',
              icon: Icons.palette_rounded,
              lastInGroup: true,
              stackControl: true,
              child: LayoutBuilder(
                builder: (context, constraints) {
                  const gap = 8.0;
                  final width = constraints.maxWidth;
                  final columns = ((width + gap) / (92 * scale + gap))
                      .floor()
                      .clamp(1, kSeedColorOptions.length);
                  final tileWidth = (width - (columns - 1) * gap) / columns;
                  return Wrap(
                    spacing: gap,
                    runSpacing: gap,
                    children: [
                      for (final option in kSeedColorOptions)
                        SizedBox(
                          width: tileWidth,
                          child: _ColorSwatch(
                            option: option,
                            selected:
                                !paletteDisabled &&
                                settings.seedColor.toARGB32() ==
                                    option.color.toARGB32(),
                            onTap: paletteDisabled
                                ? null
                                : () => updateTheme(
                                    settings.copyWith(seedColor: option.color),
                                  ),
                          ),
                        ),
                    ],
                  );
                },
              ),
            ),
          ],
        );
      },
    );
  }
}
