import 'package:flutter/material.dart';

import 'expressive_dialog.dart';

/// A step is derived from the current choices, so undoing a choice also
/// restores the relevant instruction. Normal reviews have no step.
class ReviewGuideStep {
  const ReviewGuideStep(this.number, this.total, this.target, this.message);

  final int number;
  final int total;
  final String target;
  final String message;
}

class ReviewGuideBar extends StatelessWidget {
  const ReviewGuideBar(this.step, {super.key});

  final ReviewGuideStep step;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    return Semantics(
      liveRegion: true,
      container: true,
      child: Material(
        color: colors.primaryContainer,
        borderRadius: BorderRadius.circular(18),
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
          child: Row(
            children: [
              NeriEntrance(
                key: ValueKey('guide-progress-${step.target}'),
                offset: 0,
                initialScale: .9,
                child: Material(
                  color: colors.primary,
                  shape: const StadiumBorder(),
                  child: Padding(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 10,
                      vertical: 5,
                    ),
                    child: Text(
                      '${step.number} / ${step.total}',
                      style: theme.textTheme.labelLarge?.copyWith(
                        color: colors.onPrimary,
                      ),
                    ),
                  ),
                ),
              ),
              const SizedBox(width: 10),
              Expanded(
                child: Text(
                  step.message,
                  key: const ValueKey('review-guide-message'),
                  style: theme.textTheme.bodyMedium?.copyWith(
                    fontWeight: FontWeight.w600,
                    color: colors.onPrimaryContainer,
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

/// The highlighted control remains responsible for focus, gestures and semantics.
Widget guideAction(
  ReviewGuideStep? step,
  String target,
  Widget child, {
  double radius = 24,
}) {
  if (step == null) return child;
  return _GuideTarget(
    active: step.target == target,
    target: target,
    radius: radius,
    child: child,
  );
}

class _GuideTarget extends StatefulWidget {
  const _GuideTarget({
    required this.target,
    required this.active,
    required this.radius,
    required this.child,
  });
  final String target;
  final bool active;
  final double radius;
  final Widget child;

  @override
  State<_GuideTarget> createState() => _GuideTargetState();
}

class _GuideTargetState extends State<_GuideTarget> {
  @override
  void initState() {
    super.initState();
    if (widget.active) _reveal();
  }

  @override
  void didUpdateWidget(_GuideTarget oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.active && !oldWidget.active) _reveal();
  }

  void _reveal() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted ||
          !widget.active ||
          ModalRoute.isCurrentOf(context) == false) {
        return;
      }
      // Reveal the surrounding tile as well as the button, including in
      // the nested scrolling layout used by small windows.
      Scrollable.ensureVisible(context, alignment: .5);
    });
  }

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    // Keep the child in place when the ring moves, especially a focused field.
    return Stack(
      fit: StackFit.passthrough,
      clipBehavior: Clip.none,
      children: [
        widget.child,
        if (widget.active)
          Positioned.fill(
            left: -3,
            right: -3,
            top: -3,
            bottom: -3,
            child: IgnorePointer(
              child: NeriEntrance(
                key: ValueKey('guide-${widget.target}'),
                offset: 0,
                initialScale: .94,
                child: DecoratedBox(
                  decoration: BoxDecoration(
                    border: Border.all(color: colors.primary, width: 3),
                    borderRadius: BorderRadius.circular(widget.radius + 3),
                  ),
                  child: Padding(
                    padding: const EdgeInsets.all(3),
                    child: DecoratedBox(
                      decoration: BoxDecoration(
                        border: Border.all(color: colors.surface, width: 1.5),
                        borderRadius: BorderRadius.circular(widget.radius),
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
      ],
    );
  }
}
