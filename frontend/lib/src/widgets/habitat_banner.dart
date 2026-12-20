import 'dart:math' as math;

import 'package:flutter/material.dart';

/// The scene is decorative. Keep the title readable at large text scales
/// without scaling the artwork or text to fit each other.
class HabitatBanner extends StatelessWidget {
  const HabitatBanner({super.key});

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    return LayoutBuilder(
      builder: (context, constraints) {
        final width = constraints.maxWidth;
        final compact = width < 760;
        final stacked = width < MediaQuery.textScalerOf(context).scale(24) * 21;
        final sceneWidth = stacked ? width : width * (compact ? 0.46 : 0.55);
        final sceneHeight = math.min(sceneWidth * 0.31, 176.0);
        final horizontalPadding = compact ? 20.0 : 32.0;
        final verticalPadding = compact ? 20.0 : 24.0;
        final scene = Positioned(
          bottom: 0,
          right: 0,
          width: sceneWidth,
          height: sceneHeight,
          child: RepaintBoundary(
            child: CustomPaint(painter: _HabitatPainter(colors)),
          ),
        );
        return ClipRRect(
          borderRadius: BorderRadius.circular(20),
          child: ColoredBox(
            color: colors.primaryContainer,
            child: Stack(
              alignment: AlignmentDirectional.centerStart,
              children: [
                scene,
                Container(
                  constraints: BoxConstraints(
                    minHeight: stacked ? 0 : sceneHeight,
                  ),
                  padding: EdgeInsets.fromLTRB(
                    horizontalPadding,
                    verticalPadding,
                    stacked ? horizontalPadding : sceneWidth + 8,
                    stacked ? verticalPadding + sceneHeight : verticalPadding,
                  ),
                  alignment: Alignment.centerLeft,
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Semantics(
                        header: true,
                        child: Text(
                          '红外相机影像智能处理',
                          style:
                              (compact
                                      ? theme.textTheme.headlineSmall
                                      : theme.textTheme.headlineLarge)
                                  ?.copyWith(
                                    color: colors.onPrimaryContainer,
                                    fontWeight: FontWeight.w800,
                                    height: 1.18,
                                  ),
                        ),
                      ),
                      const SizedBox(height: 10),
                      Row(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Padding(
                            padding: const EdgeInsets.only(top: 2),
                            child: Icon(
                              Icons.camera_outdoor_rounded,
                              size: 19,
                              color: colors.onPrimaryContainer,
                            ),
                          ),
                          const SizedBox(width: 8),
                          Expanded(
                            child: Text(
                              'NERI Enables Rapid Identification',
                              style: theme.textTheme.bodyLarge?.copyWith(
                                color: colors.onPrimaryContainer,
                                fontWeight: FontWeight.w500,
                                height: 1.35,
                                letterSpacing: 0.2,
                              ),
                            ),
                          ),
                        ],
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),
        );
      },
    );
  }
}

/// Draw the ridges, pines and stag in a shared 560 × 176 coordinate system.
class _HabitatPainter extends CustomPainter {
  const _HabitatPainter(this.colors);

  final ColorScheme colors;

  @override
  void paint(Canvas canvas, Size size) {
    if (size.isEmpty) return;
    final sky = colors.primaryContainer;
    final dark = colors.brightness == Brightness.dark;
    final ink = dark
        ? colors.surfaceContainerLowest
        : colors.onPrimaryContainer;
    final ridge = Color.lerp(sky, colors.tertiary, dark ? 0.28 : 0.5)!;
    final sun = Color.lerp(
      colors.tertiaryContainer,
      const Color(0xffffedbc),
      0.72,
    )!;
    final paint = Paint();
    canvas.scale(size.width / 560, size.height / 176);
    canvas.drawCircle(const Offset(349, 74), 57, paint..color = sun);
    canvas.drawPath(
      Path()
        ..moveTo(0, 176)
        ..lineTo(159, 94)
        ..lineTo(198, 103)
        ..lineTo(278, 59)
        ..lineTo(302, 72)
        ..lineTo(315, 71)
        ..lineTo(409, 122)
        ..lineTo(560, 65)
        ..lineTo(560, 176)
        ..close(),
      paint..color = Color.lerp(sky, ridge, 0.45)!,
    );
    canvas.drawPath(
      Path()
        ..moveTo(66, 176)
        ..quadraticBezierTo(163, 99, 220, 114)
        ..cubicTo(339, 151, 409, 56, 560, 44)
        ..lineTo(560, 176)
        ..close(),
      paint..color = ridge,
    );

    void pine(double x, double y, double height) {
      canvas.save();
      canvas.translate(x, y);
      canvas.scale(height / 100);
      canvas.drawPath(
        Path()
          ..moveTo(-2, 0)
          ..lineTo(-2, -14)
          ..lineTo(-19, -11)
          ..lineTo(-9, -39)
          ..lineTo(-15, -36)
          ..lineTo(-6, -62)
          ..lineTo(-10, -60)
          ..lineTo(0, -100)
          ..lineTo(10, -60)
          ..lineTo(6, -62)
          ..lineTo(15, -36)
          ..lineTo(9, -39)
          ..lineTo(19, -11)
          ..lineTo(2, -14)
          ..lineTo(2, 0)
          ..close(),
        paint,
      );
      canvas.restore();
    }

    paint.color = Color.lerp(ridge, ink, 0.44)!;
    canvas.drawPath(
      Path()
        ..moveTo(67, 176)
        ..cubicTo(196, 121, 286, 145, 393, 115)
        ..lineTo(560, 77)
        ..lineTo(560, 176)
        ..close(),
      paint,
    );
    for (var i = 0; i < 18; i++) {
      pine(406 + i * 9, 120 - i * 2, 24.0 + i * 17 % 27);
    }
    pine(200, 149, 48);
    pine(178, 153, 28);
    pine(219, 145, 35);
    paint.color = ink;
    canvas.drawPath(
      Path()
        ..moveTo(135, 176)
        ..cubicTo(233, 150, 288, 161, 335, 142)
        ..cubicTo(396, 122, 441, 153, 560, 94)
        ..lineTo(560, 176)
        ..close(),
      paint,
    );
    pine(468, 141, 65);
    pine(498, 133, 105);
    pine(548, 125, 147);
    pine(264, 161, 43);
    pine(246, 165, 58);
    // The left-facing stag stands on the near ridge, backlit by the sun.
    canvas.drawPath(
      Path()
        ..moveTo(324, 69)
        ..lineTo(336, 61)
        ..lineTo(344, 60)
        ..quadraticBezierTo(347, 54, 355, 54)
        ..quadraticBezierTo(354, 60, 347, 64)
        ..quadraticBezierTo(355, 81, 366, 86)
        ..cubicTo(379, 92, 406, 80, 415, 93)
        ..lineTo(423, 86)
        ..quadraticBezierTo(423, 94, 417, 98)
        ..lineTo(414, 109)
        ..lineTo(421, 118)
        ..lineTo(417, 139)
        ..lineTo(412, 139)
        ..lineTo(416, 120)
        ..lineTo(402, 108)
        ..lineTo(395, 120)
        ..lineTo(397, 139)
        ..lineTo(392, 139)
        ..lineTo(390, 119)
        ..lineTo(392, 110)
        ..quadraticBezierTo(379, 114, 367, 112)
        ..lineTo(365, 140)
        ..lineTo(360, 140)
        ..lineTo(360, 113)
        ..lineTo(350, 143)
        ..lineTo(345, 143)
        ..lineTo(352, 111)
        ..cubicTo(343, 103, 342, 79, 338, 72)
        ..lineTo(327, 74)
        ..close(),
      paint,
    );
    paint
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.4
      ..strokeCap = StrokeCap.round;
    canvas.drawPath(
      Path()
        ..moveTo(342, 62)
        ..quadraticBezierTo(339, 45, 357, 40)
        ..quadraticBezierTo(368, 36, 365, 24)
        ..moveTo(352, 42)
        ..quadraticBezierTo(347, 34, 354, 25)
        ..moveTo(343, 52)
        ..lineTo(337, 41)
        ..moveTo(339, 61)
        ..quadraticBezierTo(321, 49, 325, 28)
        ..moveTo(325, 42)
        ..quadraticBezierTo(314, 39, 314, 28)
        ..moveTo(326, 47)
        ..lineTo(332, 35),
      paint,
    );
    paint.strokeWidth = 2;
    for (final center in const [
      Offset(172, 58),
      Offset(196, 40),
      Offset(218, 52),
    ]) {
      canvas.drawPath(
        (Path()
              ..moveTo(-8, -3)
              ..quadraticBezierTo(-2, -3, 0, 2)
              ..quadraticBezierTo(2, -3, 8, -3))
            .shift(center),
        paint,
      );
    }
  }

  @override
  bool shouldRepaint(_HabitatPainter oldDelegate) =>
      colors != oldDelegate.colors;
}
