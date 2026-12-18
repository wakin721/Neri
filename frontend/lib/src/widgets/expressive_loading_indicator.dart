import 'dart:math' as math;

import 'package:flutter/material.dart';

/// Only the background morphs. The workspace icon stays upright and the
/// surrounding live message announces loading to screen readers.
class ExpressiveLoadingIndicator extends StatefulWidget {
  const ExpressiveLoadingIndicator({
    required this.icon,
    required this.size,
    super.key,
  });

  final IconData icon;
  final double size;

  @override
  State<ExpressiveLoadingIndicator> createState() =>
      _ExpressiveLoadingIndicatorState();
}

class _ExpressiveLoadingIndicatorState extends State<ExpressiveLoadingIndicator>
    with SingleTickerProviderStateMixin {
  // Seven beats, 40 frames each in the 60 fps reference.
  late final _cycle = AnimationController(
    vsync: this,
    duration: const Duration(microseconds: 4666667),
  );

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (MediaQuery.disableAnimationsOf(context)) {
      _cycle.value = 0;
    } else if (!_cycle.isAnimating) {
      _cycle.repeat();
    }
  }

  @override
  void dispose() {
    _cycle.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return ExcludeSemantics(
      child: Stack(
        children: [
          RepaintBoundary(
            child: CustomPaint(
              size: Size.square(widget.size),
              painter: _MorphPainter(_cycle, colors.primaryContainer),
            ),
          ),
          Positioned.fill(
            child: Icon(
              widget.icon,
              color: colors.onPrimaryContainer,
              size: widget.size * .5,
            ),
          ),
        ],
      ),
    );
  }
}

class _MorphPainter extends CustomPainter {
  const _MorphPainter(this.cycle, this.color) : super(repaint: cycle);

  final Animation<double> cycle;
  final Color color;

  // Profiles measured from the left-hand indicator. A few cosine harmonics
  // capture rounded corners without storing video frames or decoding assets.
  // Sample every two degrees once, then interpolate matching radial points.
  static const _radians = math.pi / 180;
  static final _directions = List.generate(
    180,
    (i) => Offset.fromDirection(i * 2 * _radians),
  );
  static List<double> _profile(double angle, double Function(double) radius) =>
      List.generate(180, (i) => radius((2 * i - angle) * _radians));

  static final _shapes = [
    // Ten-point burst, scallop, rounded pentagon, pill, eight-point burst,
    // four-leaf clover and oval. Angles include the pose at the next beat.
    _profile(
      0,
      (a) =>
          82.4 +
          1.8 * math.cos(2 * a) +
          math.cos(8 * a) -
          10.2 * math.cos(10 * a) -
          1.2 * math.cos(12 * a) +
          .4 * math.cos(20 * a),
    ),
    _profile(13.2, (a) => 88 + 3.9 * math.cos(9 * a) - .4 * math.cos(18 * a)),
    _profile(
      14.9,
      (a) =>
          85 +
          5.8 * math.cos(a) -
          .7 * math.cos(2 * a) +
          math.cos(4 * a) -
          5.8 * math.cos(5 * a) -
          math.cos(6 * a) +
          .7 * math.cos(10 * a),
    ),
    _profile(
      21.5,
      (a) =>
          83.6 +
          8 * math.cos(2 * a) -
          1.3 * math.cos(4 * a) +
          .46 * math.cos(6 * a),
    ),
    _profile(
      -16.9,
      (a) => 83.4 + 6.8 * math.cos(8 * a) - .4 * math.cos(16 * a),
    ),
    _profile(34.7, (a) => 91 + 13.9 * math.cos(4 * a) - 1.6 * math.cos(8 * a)),
    _profile(
      86,
      (a) =>
          84 +
          18.2 * math.cos(2 * a) +
          2.9 * math.cos(4 * a) +
          .54 * math.cos(6 * a),
    ),
  ];

  // Each morph accelerates into the new shape, overshoots slightly, then
  // settles while the rotation continues. Interpolate at display frame rate.
  static const _morph = <double>[
    0,
    .01,
    .04,
    .11,
    .28,
    .65,
    .94,
    1.08,
    1.11,
    1.09,
    1.04,
    1,
    .98,
    .98,
    .99,
    1,
    1.005,
    1.004,
    1,
    1,
    1,
  ];
  static const _degrees = <double>[
    0,
    8,
    19.5,
    34,
    49,
    64,
    78,
    91,
    101.5,
    109,
    113,
    114.2,
    115.2,
    116.6,
    118.7,
    121.4,
    124.2,
    127.2,
    130,
    133,
    136,
  ];
  static const _turns = [122, 136, 142, 132, 152, 136, 134];
  static const _lead = <double>[-7, 0, 0, -1, 2, 0, 5];
  static const _lift = <double>[2.5, 4, 5, 3, 8, 4, 6];

  static double _sample(List<double> values, double t) {
    final position = t * (values.length - 1);
    final i = position.floor();
    return values[i] + (values[i + 1] - values[i]) * (position - i);
  }

  @override
  void paint(Canvas canvas, Size size) {
    final beat = cycle.value * _shapes.length;
    final index = beat.floor() % _shapes.length;
    final t = beat - beat.floor();
    final from = _shapes[index];
    final to = _shapes[(index + 1) % _shapes.length];
    final mix = _sample(_morph, t);
    final spin = (t * 2).clamp(0.0, 1.0);
    final angle =
        _sample(_degrees, t) +
        (_turns[index] - _degrees.last) * spin * spin * (3 - 2 * spin) +
        _lead[index] * math.sin(math.pi * spin);
    final swell =
        _lift[index] * math.sin(math.pi * (t * 1.6).clamp(0.0, 1.0)) * mix;

    // Offset the destination by the same angle we rotate the canvas so the
    // end contour exactly matches the following start contour, including 7→1.
    final shift = _turns[index] ~/ 2;
    Offset pointAt(int i) {
      final target = to[(i + shift) % to.length];
      final radius = from[i] + (target - from[i]) * mix + swell;
      return _directions[i] * radius;
    }

    // Accumulate the polygon's area centroid as we draw it. Starting with the
    // last vertex includes the closing edge even for asymmetric transitions.
    final path = Path();
    var previous = pointAt(from.length - 1);
    var twiceArea = 0.0;
    var momentX = 0.0;
    var momentY = 0.0;
    for (var i = 0; i < from.length; i++) {
      final point = pointAt(i);
      final cross = previous.dx * point.dy - point.dx * previous.dy;
      twiceArea += cross;
      momentX += (previous.dx + point.dx) * cross;
      momentY += (previous.dy + point.dy) * cross;
      previous = point;
      if (i == 0) {
        path.moveTo(point.dx, point.dy);
      } else {
        path.lineTo(point.dx, point.dy);
      }
    }
    canvas.save();
    canvas.translate(size.width / 2, size.height / 2);
    // Leave room for the clover's overshoot even inside a repaint boundary.
    canvas.scale(size.shortestSide / 232);
    canvas.rotate(angle * _radians);
    if (twiceArea != 0) {
      canvas.translate(-momentX / (3 * twiceArea), -momentY / (3 * twiceArea));
    }
    canvas.drawPath(path..close(), Paint()..color = color);
    canvas.restore();
  }

  @override
  bool shouldRepaint(_MorphPainter oldDelegate) =>
      cycle != oldDelegate.cycle || color != oldDelegate.color;
}
