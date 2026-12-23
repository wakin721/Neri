import 'dart:async';

import 'package:flutter/material.dart';

/// Keeps compact values on one line. Use the actual scroll extent so font
/// fallback, text scaling and window resizing need no separate text measurement.
class OverflowMarquee extends StatefulWidget {
  const OverflowMarquee(this.text, {super.key, this.style, this.textAlign});

  final String text;
  final TextStyle? style;
  final TextAlign? textAlign;

  @override
  State<OverflowMarquee> createState() => _OverflowMarqueeState();
}

class _OverflowMarqueeState extends State<OverflowMarquee> {
  final _controller = ScrollController(keepScrollOffset: false);
  Timer? _pause;
  int _generation = 0;
  bool _enabled = false;
  bool _hovered = false;
  bool _forward = true;
  bool _overflow = false;

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    final enabled =
        TickerMode.valuesOf(context).enabled &&
        (ModalRoute.isCurrentOf(context) ?? true) &&
        !MediaQuery.disableAnimationsOf(context) &&
        !MediaQuery.accessibleNavigationOf(context);
    if (enabled != _enabled) {
      _enabled = enabled;
      _resetAfterLayout();
    }
  }

  @override
  void didUpdateWidget(OverflowMarquee oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.text != oldWidget.text) _resetAfterLayout();
  }

  void _cancel() {
    _pause?.cancel();
    _generation++;
  }

  void _resetAfterLayout() {
    _cancel();
    final generation = _generation;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted && generation == _generation) _reset();
    });
  }

  void _reset() {
    _cancel();
    if (!_controller.hasClients || !_controller.position.hasContentDimensions) {
      return;
    }
    final overflow = _controller.position.maxScrollExtent > 0.5;
    if (_overflow != overflow) setState(() => _overflow = overflow);
    _forward = true;
    if (_controller.offset != 0 ||
        _controller.position.isScrollingNotifier.value) {
      _controller.jumpTo(0);
    }
    _schedule();
  }

  void _schedule() {
    if (!_enabled || !_overflow || _hovered) return;
    final generation = _generation;
    _pause = Timer(const Duration(milliseconds: 1800), () async {
      if (!_controller.hasClients || _generation != generation) return;
      final target = _forward ? _controller.position.maxScrollExtent : 0.0;
      final distance = (target - _controller.offset).abs();
      if (distance > 0.5) {
        await _controller.animateTo(
          target,
          duration: Duration(
            milliseconds: (distance * 26).round().clamp(450, 60000),
          ),
          curve: Curves.linear,
        );
      }
      if (!mounted || _generation != generation) return;
      _forward = !_forward;
      _schedule();
    });
  }

  void _hover(bool hovered) {
    _hovered = hovered;
    _cancel();
    if (hovered &&
        _controller.hasClients &&
        _controller.position.isScrollingNotifier.value) {
      _controller.jumpTo(_controller.offset);
    }
    if (!hovered) _schedule();
  }

  @override
  void dispose() {
    _cancel();
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final text = widget.text.replaceAll(RegExp(r'[\r\n]+'), ' ');
    return MouseRegion(
      onEnter: (_) => _hover(true),
      onExit: (_) => _hover(false),
      child: Tooltip(
        message: _overflow ? widget.text : '',
        excludeFromSemantics: true,
        child: NotificationListener<ScrollMetricsNotification>(
          onNotification: (notification) {
            if (notification.depth == 0) _reset();
            return true;
          },
          child: ScrollConfiguration(
            behavior: ScrollConfiguration.of(
              context,
            ).copyWith(scrollbars: false),
            child: SingleChildScrollView(
              controller: _controller,
              primary: false,
              scrollDirection: Axis.horizontal,
              child: Text(
                text,
                style: widget.style,
                textAlign: widget.textAlign,
                maxLines: 1,
                softWrap: false,
                overflow: TextOverflow.clip,
              ),
            ),
          ),
        ),
      ),
    );
  }
}
