import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter/physics.dart';
import 'package:flutter/services.dart';

import 'onboarding_cluster.dart';
import 'expressive_dialog.dart';
import 'rounded_scroll_viewport.dart';

/// These keys belong to one window and stay attached when the guide closes.
class OnboardingTargets {
  final folder = GlobalKey();
  final models = GlobalKey();
  final run = GlobalKey();
  final preview = GlobalKey();
  final validation = GlobalKey();
}

typedef GuideInstallResult = ({bool accepted, String message});

enum OnboardingPage { start, preview, validation }

class Onboarding extends StatefulWidget {
  const Onboarding({
    super.key,
    required this.targets,
    required this.onPageChanged,
    required this.onInstall,
    required this.onClose,
  });

  final OnboardingTargets targets;
  final ValueChanged<OnboardingPage> onPageChanged;
  final Future<GuideInstallResult> Function(String runtime) onInstall;
  final VoidCallback onClose;

  @override
  State<Onboarding> createState() => _OnboardingState();
}

class _OnboardingState extends State<Onboarding>
    with SingleTickerProviderStateMixin {
  static const _tips = [
    ('选择相机文件夹', '照片分在多个子文件夹里？选择上一级目录，Neri 会一起读取。指引不会创建任务或修改标注。', '下一步'),
    ('先找到动物，再认物种', '探测模型框出动物，分类模型判断物种。要使用联合模型，请同时选择探测模型。', '下一步'),
    ('开始处理照片', '确认参数后点「开始处理」。旁边的「任务历史」可以查看进度和处理结果。', '下一步'),
    ('看看相机拍到了什么', '在「预览」里逐张查看照片和识别框，看看有没有漏掉的动物。', '下一步'),
    ('核对识别出的物种', '这张示例图中是梅花鹿。接下来，在「校验」的物种栏里找到需要人工核对的照片。', '练习人工校验'),
    (
      '从物种栏进入人工校验',
      '在「校验」左侧的物种栏里，标有「需人工校验」的分组需要你核对。用下面的示例试一次，练习不会修改真实标注。',
      '练习标空误检',
    ),
  ];
  static const _variants = [
    (
      'auto',
      '自动',
      Icons.auto_fix_high_rounded,
      '兼容的 NVIDIA 显卡会在本机构建 TensorRT 引擎，其他设备使用 PyTorch 或 LiteRT。',
    ),
    ('cpu', 'LiteRT', Icons.memory_rounded, '使用 CPU 运行，无需安装 PyTorch。'),
    (
      'gpu',
      'PyTorch',
      Icons.developer_board_rounded,
      '支持 GPU 加速，安装时按需补齐 PyTorch 环境。',
    ),
  ];
  late final _motion = AnimationController.unbounded(vsync: this, value: 1);
  int _step = 0;
  String _choice = 'auto';
  bool _busy = false;
  bool _accepted = false;
  bool _validationDone = false;
  String? _message;
  Rect? _hole;
  Size? _size;
  final _stage = GlobalKey();

  @override
  void dispose() {
    _motion.dispose();
    super.dispose();
  }

  static OnboardingPage _pageFor(int step) => switch (step) {
    5 => OnboardingPage.preview,
    >= 6 => OnboardingPage.validation,
    _ => OnboardingPage.start,
  };

  void _go(int step) {
    if (_busy) return;
    HapticFeedback.lightImpact();
    final page = _pageFor(step);
    if (page != _pageFor(_step)) widget.onPageChanged(page);
    setState(() {
      _step = step;
      _hole = null;
    });
    if (!MediaQuery.disableAnimationsOf(context)) {
      _motion.animateWith(
        SpringSimulation(
          SpringDescription.withDampingRatio(
            mass: 1,
            stiffness: 405,
            ratio: .78,
          ),
          0,
          1,
          0,
        ),
      );
    }
    _locate();
  }

  // Wait for the retained start page and the rail to lay out before scrolling.
  void _locate() {
    final t = widget.targets;
    final target = switch (_step) {
      2 => t.folder,
      3 => t.models,
      4 => t.run,
      5 => t.preview,
      6 => t.validation,
      _ => null,
    };
    if (target == null) return;
    final step = _step;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted || step != _step) return;
      final anchor = target.currentContext;
      final stage = _stage.currentContext?.findRenderObject() as RenderBox?;
      if (anchor == null || stage == null || !stage.hasSize) return;
      final box = anchor.findRenderObject() as RenderBox?;
      if (box == null || !box.hasSize) return;
      if (step <= 4) {
        Scrollable.ensureVisible(anchor, alignment: step == 4 ? .9 : .1);
      }
      final origin = stage.globalToLocal(box.localToGlobal(Offset.zero));
      final rect = step >= 5
          ? Rect.fromCenter(
              center: origin + Offset(box.size.width / 2, -6),
              width: 74,
              height: 74,
            )
          : (origin & box.size).inflate(6);
      final visible = rect.intersect((Offset.zero & stage.size).deflate(4));
      if (!visible.isEmpty && visible != _hole) setState(() => _hole = visible);
    });
  }

  Future<void> _install() async {
    if (_busy) return;
    setState(() {
      _busy = true;
      _message = '正在检查模型和安装环境…';
    });
    try {
      final result = await widget.onInstall(_choice);
      if (!mounted) return;
      _accepted = result.accepted;
      _message = result.message;
    } catch (error) {
      _message = '无法启动安装，请稍后重试。$error';
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final tip = _step >= 2 && _step <= 7;
    final hole = _hole;
    return CallbackShortcuts(
      bindings: {
        const SingleActivator(LogicalKeyboardKey.escape): () {
          if (!_busy) widget.onClose();
        },
        if (tip) ...{
          if (_step != 7 || _validationDone)
            const SingleActivator(LogicalKeyboardKey.arrowRight): () =>
                _go(_step + 1),
          const SingleActivator(LogicalKeyboardKey.arrowLeft): () =>
              _go(_step - 1),
        },
      },
      child: FocusScope(
        autofocus: true,
        child: Material(
          type: MaterialType.transparency,
          child: LayoutBuilder(
            builder: (context, box) {
              if (_size != box.biggest) {
                _size = box.biggest;
                _locate();
              }
              return Stack(
                key: _stage,
                fit: StackFit.expand,
                children: [
                  GestureDetector(
                    behavior: HitTestBehavior.opaque,
                    onTapUp: (details) {
                      if (hole?.contains(details.localPosition) == true) {
                        _go(_step + 1);
                      }
                    },
                    child: CustomPaint(painter: _Spotlight(hole, colors)),
                  ),
                  CustomSingleChildLayout(
                    delegate: _GuidePosition(
                      hole,
                      _step >= 8
                          ? 860
                          : tip
                          ? 374
                          : 510,
                    ),
                    child: AnimatedBuilder(
                      animation: _motion,
                      builder: (_, child) => Transform.scale(
                        scale: .94 + _motion.value * .06,
                        child: child,
                      ),
                      child: _step >= 8
                          ? OnboardingCluster(
                              cameraPractice:
                                  _step == OnboardingCluster.lastStep,
                              onBack: () => _go(_step - 1),
                              onSkip: widget.onClose,
                              onFinish: _step == OnboardingCluster.lastStep
                                  ? widget.onClose
                                  : () => _go(_step + 1),
                            )
                          : Material(
                              color: colors.surfaceContainerHigh,
                              borderRadius: BorderRadius.circular(
                                tip ? 28 : 36,
                              ),
                              elevation: 6,
                              clipBehavior: Clip.antiAlias,
                              child: RoundedScrollViewport.singleChild(
                                key: ValueKey(_step),
                                radius: _step == 0 ? 24 : 14,
                                inset: EdgeInsets.all(_step == 0 ? 12 : 22),
                                child: switch (_step) {
                                  0 => _welcome(context),
                                  1 => _download(context),
                                  _ => _tip(context),
                                },
                              ),
                            ),
                    ),
                  ),
                ],
              );
            },
          ),
        ),
      ),
    );
  }

  Widget _picture() => ClipRRect(
    borderRadius: BorderRadius.circular(24),
    child: Image.asset(
      'assets/onboarding/deer.png',
      fit: BoxFit.cover,
      width: double.infinity,
      excludeFromSemantics: true,
    ),
  );

  Widget _skip() => TextButton(
    onPressed: _busy ? null : widget.onClose,
    child: const Text('跳过指引'),
  );

  Widget _back() => IconButton.filledTonal(
    tooltip: '上一步',
    onPressed: _busy ? null : () => _go(_step - 1),
    icon: const Icon(Icons.arrow_back_rounded),
  );

  Widget _next(String label, {bool enabled = true}) => FilledButton.icon(
    onPressed: enabled ? () => _go(_step + 1) : null,
    iconAlignment: IconAlignment.end,
    icon: const Icon(Icons.arrow_forward_rounded),
    label: Text(label),
  );

  Widget _welcome(BuildContext context) {
    final theme = Theme.of(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        _picture(),
        Padding(
          padding: const EdgeInsets.fromLTRB(14, 20, 14, 12),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text.rich(
                TextSpan(
                  text: '欢迎使用 ',
                  children: [
                    TextSpan(
                      text: 'Neri',
                      style: TextStyle(color: theme.colorScheme.primary),
                    ),
                  ],
                ),
                style: theme.textTheme.headlineMedium?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
              ),
              const SizedBox(height: 8),
              const Text('跟着示例安装模型、校验物种，再练习处理重复误检。'),
              const SizedBox(height: 24),
              _actions(_skip(), _next('开始体验')),
            ],
          ),
        ),
      ],
    );
  }

  Widget _actions(Widget first, Widget last) => SizedBox(
    width: double.infinity,
    child: Wrap(
      alignment: WrapAlignment.spaceBetween,
      crossAxisAlignment: WrapCrossAlignment.center,
      spacing: 8,
      runSpacing: 8,
      children: [first, last],
    ),
  );

  Widget _download(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Row(
          children: [
            const NeriEmblem(Icons.cloud_download_rounded, size: 60),
            const SizedBox(width: 14),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    '新手指引  1 / ${OnboardingCluster.lastStep}',
                    style: theme.textTheme.labelLarge?.copyWith(
                      color: colors.primary,
                    ),
                  ),
                  Text(
                    '选择模型版本',
                    style: theme.textTheme.headlineSmall?.copyWith(
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                ],
              ),
            ),
            _skip(),
          ],
        ),
        const SizedBox(height: 18),
        RadioGroup<String>(
          groupValue: _choice,
          onChanged: (value) {
            if (_busy || value == null || value == _choice) return;
            HapticFeedback.selectionClick();
            setState(() {
              _choice = value;
              _message = null;
            });
          },
          child: Column(
            children: [
              for (final (value, label, icon, description) in _variants)
                AnimatedContainer(
                  duration: const Duration(milliseconds: 240),
                  curve: Curves.easeOutCubic,
                  margin: const EdgeInsets.only(bottom: 5),
                  clipBehavior: Clip.antiAlias,
                  decoration: BoxDecoration(
                    color: value == _choice
                        ? colors.primaryContainer
                        : colors.surfaceContainerHighest,
                    borderRadius: BorderRadius.vertical(
                      top: Radius.circular(
                        value == _choice || value == 'auto' ? 24 : 7,
                      ),
                      bottom: Radius.circular(
                        value == _choice || value == 'gpu' ? 24 : 7,
                      ),
                    ),
                  ),
                  child: Material(
                    type: MaterialType.transparency,
                    child: RadioListTile<String>(
                      value: value,
                      enabled: !_busy && !_accepted,
                      controlAffinity: ListTileControlAffinity.trailing,
                      contentPadding: const EdgeInsets.symmetric(
                        horizontal: 12,
                        vertical: 5,
                      ),
                      secondary: CircleAvatar(
                        backgroundColor: value == _choice
                            ? colors.primary
                            : colors.surface,
                        foregroundColor: value == _choice
                            ? colors.onPrimary
                            : colors.primary,
                        child: Icon(icon),
                      ),
                      title: Text(
                        label,
                        style: theme.textTheme.titleMedium?.copyWith(
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                      subtitle: Text(description),
                    ),
                  ),
                ),
            ],
          ),
        ),
        const SizedBox(height: 10),
        if (_busy) const LinearProgressIndicator(),
        Semantics(
          liveRegion: true,
          child: Text(
            _message ?? '推荐选择「自动」。模型来自 NeriCloud，也可稍后在「设置 → 环境维护」中安装或切换版本。',
            style: theme.textTheme.bodyMedium?.copyWith(
              color: colors.onSurfaceVariant,
            ),
          ),
        ),
        const SizedBox(height: 18),
        _actions(
          Wrap(
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              _back(),
              if (!_accepted)
                TextButton(
                  onPressed: _busy ? null : () => _go(2),
                  child: const Text('稍后下载'),
                ),
            ],
          ),
          _accepted
              ? _next('继续体验')
              : FilledButton.icon(
                  onPressed: _busy ? null : _install,
                  icon: const Icon(Icons.download_rounded),
                  label: const Text('下载并安装'),
                ),
        ),
      ],
    );
  }

  Widget _tip(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final (title, body, next) = _tips[_step - 2];
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        _actions(
          Wrap(
            spacing: 4,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              for (int i = 1; i <= OnboardingCluster.lastStep; i++)
                Container(
                  width: i == _step ? 24 : 7,
                  height: 7,
                  decoration: BoxDecoration(
                    color: i == _step ? colors.primary : colors.outlineVariant,
                    borderRadius: BorderRadius.circular(4),
                  ),
                ),
              Text(
                '  $_step / ${OnboardingCluster.lastStep}',
                style: theme.textTheme.labelLarge?.copyWith(
                  color: colors.primary,
                ),
              ),
            ],
          ),
          _skip(),
        ),
        Text(
          title,
          style: theme.textTheme.titleLarge?.copyWith(
            fontWeight: FontWeight.bold,
          ),
        ),
        if (_step == 6) ...[const SizedBox(height: 12), _picture()],
        const SizedBox(height: 10),
        Text(
          body,
          style: theme.textTheme.bodyLarge?.copyWith(
            color: colors.onSurfaceVariant,
          ),
        ),
        const SizedBox(height: 20),
        if (_step == 7) ...[
          OnboardingValidationPractice(
            completed: _validationDone,
            onCompleted: (value) => setState(() => _validationDone = value),
          ),
          const SizedBox(height: 12),
        ],
        _actions(_back(), _next(next, enabled: _step != 7 || _validationDone)),
      ],
    );
  }
}

class _Spotlight extends CustomPainter {
  const _Spotlight(this.hole, this.colors);
  final Rect? hole;
  final ColorScheme colors;

  @override
  void paint(Canvas canvas, Size size) {
    final path = Path()
      ..fillType = PathFillType.evenOdd
      ..addRect(Offset.zero & size);
    if (hole != null) {
      final shape = RRect.fromRectAndRadius(hole!, const Radius.circular(18));
      path.addRRect(shape);
      canvas.drawRRect(
        shape,
        Paint()
          ..style = PaintingStyle.stroke
          ..strokeWidth = 5
          ..color = colors.primary,
      );
    }
    canvas.drawPath(path, Paint()..color = colors.scrim.withValues(alpha: .42));
  }

  @override
  bool shouldRepaint(_Spotlight old) =>
      hole != old.hole || colors != old.colors;
}

class _GuidePosition extends SingleChildLayoutDelegate {
  const _GuidePosition(this.hole, this.width);
  final Rect? hole;
  final double width;

  @override
  BoxConstraints getConstraintsForChild(BoxConstraints constraints) {
    final w = math.min(width, math.max(0.0, constraints.maxWidth - 24));
    return BoxConstraints.tightFor(
      width: w,
    ).copyWith(maxHeight: math.max(0, constraints.maxHeight - 24));
  }

  @override
  Offset getPositionForChild(Size size, Size childSize) {
    final r = hole;
    final center = Offset(
      (size.width - childSize.width) / 2,
      (size.height - childSize.height) / 2,
    );
    if (r == null) return center;
    final w = childSize.width, h = childSize.height;
    final x = (r.center.dx - w / 2)
        .clamp(12.0, math.max(12.0, size.width - w - 12))
        .toDouble();
    final y = (r.center.dy - h / 2)
        .clamp(12.0, math.max(12.0, size.height - h - 12))
        .toDouble();
    if (r.right + w + 32 <= size.width) return Offset(r.right + 20, y);
    if (r.left >= w + 32) return Offset(r.left - w - 20, y);
    if (r.bottom + h + 32 <= size.height) return Offset(x, r.bottom + 20);
    if (r.top >= h + 32) return Offset(x, r.top - h - 20);
    return Offset(x, r.center.dy > size.height / 2 ? 12 : size.height - h - 12);
  }

  @override
  bool shouldRelayout(_GuidePosition old) =>
      hole != old.hole || width != old.width;
}
