import 'dart:math' as math;

import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

class ReviewZoomViewport extends StatefulWidget {
  const ReviewZoomViewport({
    super.key,
    required this.builder,
    this.initialShowBoxes = true,
    this.canToggleBoxes = true,
    this.imageSize,
    this.initialFocus,
    this.showToolbar = true,
  });

  final Widget Function(BuildContext context, bool showBoxes, double scale)
  builder;
  final bool initialShowBoxes;
  final bool canToggleBoxes;
  final Size? imageSize;

  /// Normalized bounds of the target in the uncropped source image.
  final Rect? initialFocus;
  final bool showToolbar;

  @override
  State<ReviewZoomViewport> createState() => _ReviewZoomViewportState();
}

class _ReviewZoomViewportState extends State<ReviewZoomViewport> {
  static const double _minScale = 1.0;
  static const double _maxScale = 12.0;
  static const double _zoomStep = 1.25;
  static const double _wheelZoomRate = 0.002;

  final ValueNotifier<double> _scale = ValueNotifier<double>(_minScale);
  final ValueNotifier<Offset> _offset = ValueNotifier<Offset>(Offset.zero);
  late final ValueNotifier<bool> _showBoxes;

  Size _viewportSize = Size.zero;
  bool _userAdjusted = false;
  double _gestureStartScale = _minScale;
  Offset _gestureLastFocalPoint = Offset.zero;

  @override
  void initState() {
    super.initState();
    _showBoxes = ValueNotifier<bool>(widget.initialShowBoxes);
  }

  @override
  void dispose() {
    _showBoxes.dispose();
    _scale.dispose();
    _offset.dispose();
    super.dispose();
  }

  Offset _clampOffset(Offset value, double scale, Size viewport) {
    if (viewport.isEmpty || scale <= _minScale) return Offset.zero;
    // Letterbox padding is not image content. Keep the image centered on
    // axes where it still fits, and stop panning at its actual edges.
    final fitted = applyBoxFit(
      BoxFit.contain,
      widget.imageSize ?? viewport,
      viewport,
    ).destination;
    final maxX = math.max(0.0, (fitted.width * scale - viewport.width) / 2);
    final maxY = math.max(0.0, (fitted.height * scale - viewport.height) / 2);
    return Offset(
      value.dx.clamp(-maxX, maxX).toDouble(),
      value.dy.clamp(-maxY, maxY).toDouble(),
    );
  }

  Offset _clampFocalPoint(Offset value, Size viewport) {
    return Offset(
      value.dx.clamp(0.0, viewport.width).toDouble(),
      value.dy.clamp(0.0, viewport.height).toDouble(),
    );
  }

  void _setTransform(
    double requestedScale,
    Offset requestedOffset,
    Size viewport, {
    bool automatic = false,
  }) {
    if (!automatic) _userAdjusted = true;
    final nextScale = requestedScale.clamp(_minScale, _maxScale).toDouble();
    final nextOffset = _clampOffset(requestedOffset, nextScale, viewport);
    if ((nextScale - _scale.value).abs() > 0.000001) {
      _scale.value = nextScale;
    }
    if ((nextOffset - _offset.value).distanceSquared > 0.000001) {
      _offset.value = nextOffset;
    }
  }

  void _layoutViewport(Size viewport) {
    if (_viewportSize == viewport) return;
    _viewportSize = viewport;
    final target = widget.initialFocus;
    final source = widget.imageSize;
    if (_userAdjusted ||
        target == null ||
        source == null ||
        viewport.isEmpty ||
        source.isEmpty ||
        !target.isFinite ||
        target.isEmpty) {
      return;
    }
    // Start with a little scene context. Keep the whole box visible even
    // for large targets and clamp the camera to the source at the edges.
    final fitted = applyBoxFit(BoxFit.contain, source, viewport).destination;
    final fraction = math.max(
      target.width * fitted.width / viewport.width,
      target.height * fitted.height / viewport.height,
    );
    final scale = (.9 / math.sqrt(fraction)).clamp(1.0, 5.0).toDouble();
    final offset = Offset(
      (.5 - target.center.dx) * fitted.width * scale,
      (.5 - target.center.dy) * fitted.height * scale,
    );
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted || _userAdjusted || viewport != _viewportSize) return;
      _setTransform(scale, offset, viewport, automatic: true);
    });
  }

  void _zoomTo(double requestedScale, Offset focalPoint) {
    final viewport = _viewportSize;
    if (viewport.isEmpty) return;
    final currentScale = _scale.value;
    final nextScale = requestedScale.clamp(_minScale, _maxScale).toDouble();
    if ((nextScale - currentScale).abs() <= 0.000001) return;
    final currentOffset = _clampOffset(_offset.value, currentScale, viewport);
    final focal = _clampFocalPoint(focalPoint, viewport);
    final center = viewport.center(Offset.zero);
    final ratio = nextScale / currentScale;
    final nextOffset =
        focal - center - (focal - center - currentOffset) * ratio;
    _setTransform(nextScale, nextOffset, viewport);
  }

  void _zoomBy(double factor) {
    final viewport = _viewportSize;
    if (viewport.isEmpty || !factor.isFinite || factor <= 0) return;
    _zoomTo(_scale.value * factor, viewport.center(Offset.zero));
  }

  void _resetView() {
    _setTransform(_minScale, Offset.zero, _viewportSize);
  }

  void _toggleBoxes() {
    if (!widget.canToggleBoxes) return;
    _showBoxes.value = !_showBoxes.value;
  }

  void _handlePointerSignal(PointerSignalEvent event) {
    if (event is! PointerScrollEvent ||
        !HardwareKeyboard.instance.isControlPressed ||
        event.scrollDelta.dy == 0) {
      return;
    }
    final delta = event.scrollDelta.dy;
    final focalPoint = event.localPosition;
    GestureBinding.instance.pointerSignalResolver.register(event, (
      resolvedEvent,
    ) {
      if (resolvedEvent is! PointerScrollEvent) return;
      if (mounted) {
        final factor = math.exp(-delta * _wheelZoomRate);
        _zoomTo(_scale.value * factor, focalPoint);
      }
      resolvedEvent.respond(allowPlatformDefault: false);
    });
  }

  void _handleScaleStart(ScaleStartDetails details) {
    _gestureStartScale = _scale.value;
    _gestureLastFocalPoint = details.localFocalPoint;
  }

  void _handleScaleUpdate(ScaleUpdateDetails details) {
    final viewport = _viewportSize;
    if (viewport.isEmpty) return;
    final previousScale = _scale.value;
    final previousOffset = _clampOffset(_offset.value, previousScale, viewport);
    final nextScale = (_gestureStartScale * details.scale)
        .clamp(_minScale, _maxScale)
        .toDouble();
    final previousFocalPoint = _gestureLastFocalPoint;
    final nextFocalPoint = details.localFocalPoint;
    _gestureLastFocalPoint = nextFocalPoint;
    final center = viewport.center(Offset.zero);
    final ratio = nextScale / previousScale;
    final nextOffset =
        nextFocalPoint -
        center -
        (previousFocalPoint - center - previousOffset) * ratio;
    _setTransform(nextScale, nextOffset, viewport);
  }

  Map<Type, GestureRecognizerFactory> get _canvasGestures => {
    ScaleGestureRecognizer:
        GestureRecognizerFactoryWithHandlers<ScaleGestureRecognizer>(
          () => ScaleGestureRecognizer(
            allowedButtonsFilter: (buttons) => (buttons & kPrimaryButton) != 0,
          ),
          (recognizer) {
            recognizer
              ..onStart = _handleScaleStart
              ..onUpdate = _handleScaleUpdate
              ..trackpadScrollCausesScale = false;
          },
        ),
  };

  Widget _toolbarButton({
    required Key key,
    required String tooltip,
    required IconData icon,
    required VoidCallback? onPressed,
  }) {
    return IconButton(
      key: key,
      tooltip: tooltip,
      onPressed: onPressed,
      icon: Icon(icon, size: 19),
      style: IconButton.styleFrom(
        minimumSize: const Size(34, 32),
        maximumSize: const Size(34, 32),
        padding: EdgeInsets.zero,
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        visualDensity: VisualDensity.compact,
      ),
    );
  }

  Widget _buildToolbar(BuildContext context, ColorScheme scheme) {
    return LayoutBuilder(
      builder: (context, constraints) {
        final textScale = MediaQuery.textScalerOf(context).scale(14) / 14;
        final showHint = constraints.maxWidth >= 520 * textScale;
        return Padding(
          padding: const EdgeInsets.fromLTRB(8, 4, 8, 8),
          child: Align(
            alignment: Alignment.bottomCenter,
            child: ConstrainedBox(
              constraints: BoxConstraints(
                maxWidth: math.max(0.0, constraints.maxWidth - 16),
              ),
              child: Material(
                color: scheme.surfaceContainerHigh.withValues(alpha: 0.94),
                elevation: 2,
                shadowColor: scheme.shadow.withValues(alpha: 0.24),
                borderRadius: BorderRadius.circular(16),
                clipBehavior: Clip.antiAlias,
                child: Padding(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 6,
                    vertical: 4,
                  ),
                  child: FittedBox(
                    fit: BoxFit.scaleDown,
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        ValueListenableBuilder<bool>(
                          valueListenable: _showBoxes,
                          builder: (context, showBoxes, _) {
                            return Tooltip(
                              message: widget.canToggleBoxes
                                  ? showBoxes
                                        ? '隐藏识别框'
                                        : '显示识别框'
                                  : '当前不可切换识别框',
                              child: FilterChip(
                                key: const ValueKey('review-toggle-boxes'),
                                selected: showBoxes,
                                onSelected: widget.canToggleBoxes
                                    ? (_) => _toggleBoxes()
                                    : null,
                                showCheckmark: false,
                                avatar: Icon(
                                  showBoxes
                                      ? Icons.visibility_rounded
                                      : Icons.visibility_off_outlined,
                                  size: 17,
                                  color: showBoxes
                                      ? scheme.onSecondaryContainer
                                      : scheme.onSurfaceVariant,
                                ),
                                label: const Text('识别框'),
                                backgroundColor: scheme.surfaceContainerHighest
                                    .withValues(alpha: 0.55),
                                selectedColor: scheme.secondaryContainer,
                                side: BorderSide(
                                  color: showBoxes
                                      ? scheme.secondary.withValues(alpha: 0.55)
                                      : scheme.outlineVariant,
                                ),
                                shape: RoundedRectangleBorder(
                                  borderRadius: BorderRadius.circular(10),
                                ),
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 6,
                                ),
                                labelPadding: const EdgeInsets.only(
                                  left: 2,
                                  right: 2,
                                ),
                                visualDensity: VisualDensity.compact,
                                materialTapTargetSize:
                                    MaterialTapTargetSize.shrinkWrap,
                                elevation: 0,
                                pressElevation: 0,
                              ),
                            );
                          },
                        ),
                        const SizedBox(width: 6),
                        Container(
                          width: 1,
                          height: 20,
                          color: scheme.outlineVariant,
                        ),
                        const SizedBox(width: 4),
                        ValueListenableBuilder<double>(
                          valueListenable: _scale,
                          builder: (context, scale, _) => _toolbarButton(
                            key: const ValueKey('review-zoom-out'),
                            tooltip: '缩小',
                            icon: Icons.zoom_out_rounded,
                            onPressed: scale > _minScale + 0.000001
                                ? () => _zoomBy(1 / _zoomStep)
                                : null,
                          ),
                        ),
                        ValueListenableBuilder<double>(
                          valueListenable: _scale,
                          builder: (context, scale, _) => SizedBox(
                            width: 48,
                            height: 32,
                            child: Center(
                              child: Text(
                                '${(scale * 100).round()}%',
                                key: const ValueKey('review-zoom-percentage'),
                                maxLines: 1,
                                softWrap: false,
                                style: Theme.of(context).textTheme.labelMedium
                                    ?.copyWith(
                                      color: scheme.onSurface,
                                      fontWeight: FontWeight.w700,
                                    ),
                              ),
                            ),
                          ),
                        ),
                        ValueListenableBuilder<double>(
                          valueListenable: _scale,
                          builder: (context, scale, _) => _toolbarButton(
                            key: const ValueKey('review-zoom-in'),
                            tooltip: '放大',
                            icon: Icons.zoom_in_rounded,
                            onPressed: scale < _maxScale - 0.000001
                                ? () => _zoomBy(_zoomStep)
                                : null,
                          ),
                        ),
                        ValueListenableBuilder<double>(
                          valueListenable: _scale,
                          builder: (context, scale, _) => _toolbarButton(
                            key: const ValueKey('review-fit'),
                            tooltip: '适应窗口',
                            icon: Icons.fit_screen_rounded,
                            onPressed: scale > _minScale + 0.000001
                                ? _resetView
                                : null,
                          ),
                        ),
                        if (showHint) ...[
                          const SizedBox(width: 8),
                          Container(
                            width: 1,
                            height: 18,
                            color: scheme.outlineVariant,
                          ),
                          const SizedBox(width: 8),
                          Text(
                            'Ctrl+滚轮缩放 · 拖动平移',
                            maxLines: 1,
                            softWrap: false,
                            style: Theme.of(context).textTheme.labelSmall
                                ?.copyWith(
                                  color: scheme.onSurfaceVariant,
                                  fontWeight: FontWeight.w600,
                                ),
                          ),
                        ],
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
      },
    );
  }

  Widget _buildCanvas(BuildContext context, Size viewport) {
    return ValueListenableBuilder<double>(
      valueListenable: _scale,
      builder: (context, scale, child) => MouseRegion(
        cursor: scale > _minScale + 0.000001
            ? SystemMouseCursors.grab
            : MouseCursor.defer,
        child: child,
      ),
      child: ColoredBox(
        color: Colors.black,
        child: RawGestureDetector(
          behavior: HitTestBehavior.opaque,
          gestures: _canvasGestures,
          child: ValueListenableBuilder<Offset>(
            valueListenable: _offset,
            builder: (context, offset, child) => Transform.translate(
              offset: _clampOffset(offset, _scale.value, viewport),
              child: child,
            ),
            child: ValueListenableBuilder<double>(
              valueListenable: _scale,
              builder: (context, scale, _) => Transform.scale(
                scale: scale,
                alignment: Alignment.center,
                child: ValueListenableBuilder<bool>(
                  valueListenable: _showBoxes,
                  builder: (context, showBoxes, _) => RepaintBoundary(
                    child: widget.builder(context, showBoxes, scale),
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return LayoutBuilder(
      builder: (context, constraints) {
        if (!constraints.hasBoundedWidth || !constraints.hasBoundedHeight) {
          return const SizedBox.shrink();
        }
        return Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Expanded(
              child: LayoutBuilder(
                builder: (context, viewportConstraints) {
                  final viewport = viewportConstraints.biggest;
                  _layoutViewport(viewport);
                  return Listener(
                    key: const ValueKey('review-zoom-viewport'),
                    behavior: HitTestBehavior.opaque,
                    onPointerSignal: _handlePointerSignal,
                    child: ClipRect(child: _buildCanvas(context, viewport)),
                  );
                },
              ),
            ),
            if (widget.showToolbar) _buildToolbar(context, scheme),
          ],
        );
      },
    );
  }
}
