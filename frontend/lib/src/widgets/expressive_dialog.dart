import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter/physics.dart';

/// A short spatial spring. The child is built once, outside the animation.
class NeriEntrance extends StatefulWidget {
  const NeriEntrance({
    required this.child,
    this.offset = 8,
    this.initialScale = 1,
    super.key,
  });

  final Widget child;
  final double offset;
  final double initialScale;

  @override
  State<NeriEntrance> createState() => _NeriEntranceState();
}

class _NeriEntranceState extends State<NeriEntrance>
    with SingleTickerProviderStateMixin {
  late final _motion = AnimationController.unbounded(vsync: this);
  bool _started = false;

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (MediaQuery.disableAnimationsOf(context)) {
      _motion.value = 1;
    } else if (!_started) {
      _motion.animateWith(
        SpringSimulation(
          SpringDescription.withDampingRatio(
            mass: 1,
            stiffness: 620,
            ratio: .79,
          ),
          0,
          1,
          0,
          snapToEnd: true,
        ),
      );
    }
    _started = true;
  }

  @override
  void dispose() {
    _motion.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => AnimatedBuilder(
    animation: _motion,
    child: widget.child,
    builder: (context, child) {
      final remaining = 1 - _motion.value;
      return Transform.translate(
        offset: Offset(0, remaining * widget.offset),
        child: Transform.scale(
          scale: 1 - remaining * (1 - widget.initialScale),
          child: child,
        ),
      );
    },
  );
}

/// Shared silhouette for page headers, dialogs and empty workspaces.
class NeriEmblem extends StatelessWidget {
  const NeriEmblem(
    this.icon, {
    this.size = 48,
    this.danger = false,
    this.emphasized = false,
    super.key,
  });
  final IconData icon;
  final double size;
  final bool danger;
  final bool emphasized;

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final (background, foreground) = danger
        ? (colors.errorContainer, colors.onErrorContainer)
        : emphasized
        ? (colors.primary, colors.onPrimary)
        : (colors.primaryContainer, colors.onPrimaryContainer);
    final glyph = SizedBox.square(
      dimension: size,
      child: ColoredBox(
        color: background,
        child: Icon(icon, color: foreground, size: size * .5),
      ),
    );
    return ExcludeSemantics(
      child: danger
          ? ClipRRect(
              borderRadius: BorderRadius.circular(size * .32),
              child: glyph,
            )
          : ClipPath(clipper: const _PetalClipper(), child: glyph),
    );
  }
}

class _PetalClipper extends CustomClipper<Path> {
  const _PetalClipper();

  @override
  Path getClip(Size size) {
    final center = size.center(Offset.zero);
    final radius = size.shortestSide / 2;
    const petals = 8;
    Offset point(int i) =>
        center +
        Offset.fromDirection(
          math.pi * i / petals,
          radius * (i.isEven ? 1.11 : .83),
        );
    final path = Path();
    final start = (point(-1) + point(0)) / 2;
    path.moveTo(start.dx, start.dy);
    for (var i = 0; i < petals * 2; i++) {
      final p = point(i);
      final end = (p + point(i + 1)) / 2;
      path.quadraticBezierTo(p.dx, p.dy, end.dx, end.dy);
    }
    return path..close();
  }

  @override
  bool shouldReclip(_PetalClipper oldClipper) => false;
}

class NeriDialogTitle extends StatelessWidget {
  const NeriDialogTitle({
    required this.icon,
    required this.title,
    this.danger = false,
    super.key,
  });
  final IconData icon;
  final String title;
  final bool danger;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Semantics(
      header: true,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          NeriEntrance(
            offset: 0,
            initialScale: .74,
            child: NeriEmblem(icon, danger: danger, size: 44),
          ),
          const SizedBox(width: 14),
          Flexible(
            child: Text(
              title,
              textAlign: TextAlign.start,
              style: theme.textTheme.titleLarge?.copyWith(
                fontWeight: FontWeight.w700,
                color: theme.colorScheme.onSurface,
              ),
            ),
          ),
        ],
      ),
    );
  }
}
