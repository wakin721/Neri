import 'package:flutter/material.dart';

/// A list surface whose inner viewport stays concentric with the outer card.
class RoundedScrollCard extends StatelessWidget {
  const RoundedScrollCard({
    required this.child,
    this.radius = 24,
    this.inset = 8,
    super.key,
  }) : assert(radius >= inset && inset >= 0);

  final Widget child;
  final double radius;
  final double inset;

  @override
  Widget build(BuildContext context) {
    return Card.filled(
      margin: EdgeInsets.zero,
      color: Theme.of(context).colorScheme.surfaceContainerLow,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(radius),
      ),
      child: RoundedScrollViewport(
        radius: radius - inset,
        inset: EdgeInsets.all(inset),
        child: child,
      ),
    );
  }
}

/// Keeps the corners fixed while the content scrolls. A local Material also
/// clips ListTile backgrounds and ink painted outside the scrollable itself.
class RoundedScrollViewport extends StatelessWidget {
  const RoundedScrollViewport({
    required this.child,
    this.radius = 16,
    this.inset,
    super.key,
  });

  RoundedScrollViewport.singleChild({
    required Widget child,
    this.radius = 16,
    this.inset,
    EdgeInsetsGeometry? padding,
    bool? primary,
    ScrollPhysics? physics,
    Axis scrollDirection = Axis.vertical,
    super.key,
  }) : child = SingleChildScrollView(
         padding: padding,
         primary: primary,
         physics: physics,
         scrollDirection: scrollDirection,
         child: child,
       );

  final Widget child;
  final double radius;

  /// Space outside the scrolling area, kept visible at every scroll offset.
  final EdgeInsetsGeometry? inset;

  @override
  Widget build(BuildContext context) {
    final surface = Material(
      type: MaterialType.transparency,
      textStyle: DefaultTextStyle.of(context).style,
      borderRadius: BorderRadius.circular(radius),
      clipBehavior: Clip.antiAlias,
      child: child,
    );
    return inset == null ? surface : Padding(padding: inset!, child: surface);
  }
}
