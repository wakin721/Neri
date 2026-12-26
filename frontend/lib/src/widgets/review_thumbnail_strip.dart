import 'dart:math' as math;

import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';

class ReviewThumbnailStrip extends StatefulWidget {
  const ReviewThumbnailStrip({
    super.key,
    required this.itemCount,
    required this.itemBuilder,
  }) : assert(itemCount >= 0);

  final int itemCount;
  final IndexedWidgetBuilder itemBuilder;

  @override
  State<ReviewThumbnailStrip> createState() => _ReviewThumbnailStripState();
}

class _ReviewThumbnailStripState extends State<ReviewThumbnailStrip> {
  static const double _height = 132;
  static const double _itemWidth = 126;
  static const double _itemGap = 8;
  static const double _scrollbarReserve = 14;

  final ScrollController _scrollController = ScrollController();

  @override
  void dispose() {
    _scrollController.dispose();
    super.dispose();
  }

  double _transposedWheelDelta(
    ScrollPosition position,
    PointerScrollEvent event,
  ) {
    final reversed =
        position.axisDirection == AxisDirection.up ||
        position.axisDirection == AxisDirection.left;
    return reversed ? -event.scrollDelta.dy : event.scrollDelta.dy;
  }

  bool _canApplyPointerScroll(ScrollPosition position, double delta) {
    if (delta == 0 ||
        !position.hasContentDimensions ||
        !position.physics.shouldAcceptUserOffset(position)) {
      return false;
    }
    final target = math.min(
      math.max(position.pixels + delta, position.minScrollExtent),
      position.maxScrollExtent,
    );
    return target != position.pixels;
  }

  void _handlePointerSignal(PointerSignalEvent event) {
    if (event is! PointerScrollEvent ||
        event.scrollDelta.dx != 0 ||
        event.scrollDelta.dy == 0 ||
        !_scrollController.hasClients) {
      return;
    }

    final position = _scrollController.position;
    final delta = _transposedWheelDelta(position, event);
    if (!_canApplyPointerScroll(position, delta)) {
      return;
    }
    GestureBinding.instance.pointerSignalResolver.register(
      event,
      _handleTransposedPointerScroll,
    );
  }

  void _handleTransposedPointerScroll(PointerEvent event) {
    if (event is! PointerScrollEvent || !_scrollController.hasClients) {
      return;
    }

    final position = _scrollController.position;
    final delta = _transposedWheelDelta(position, event);
    if (!_canApplyPointerScroll(position, delta)) {
      return;
    }
    position.pointerScroll(delta);
    event.respond(allowPlatformDefault: false);
  }

  @override
  Widget build(BuildContext context) {
    final inheritedBehavior = ScrollConfiguration.of(context);

    return SizedBox(
      height: _height,
      child: ScrollConfiguration(
        behavior: inheritedBehavior.copyWith(
          scrollbars: false,
          dragDevices: PointerDeviceKind.values.toSet(),
        ),
        child: Scrollbar(
          controller: _scrollController,
          thumbVisibility: true,
          interactive: true,
          scrollbarOrientation: ScrollbarOrientation.bottom,
          child: Listener(
            behavior: HitTestBehavior.translucent,
            onPointerSignal: _handlePointerSignal,
            child: ListView.separated(
              controller: _scrollController,
              dragStartBehavior: DragStartBehavior.down,
              primary: false,
              scrollDirection: Axis.horizontal,
              padding: const EdgeInsets.only(bottom: _scrollbarReserve),
              itemCount: widget.itemCount,
              itemBuilder: (context, index) => SizedBox(
                width: _itemWidth,
                child: widget.itemBuilder(context, index),
              ),
              separatorBuilder: (context, index) =>
                  const SizedBox(width: _itemGap),
            ),
          ),
        ),
      ),
    );
  }
}
