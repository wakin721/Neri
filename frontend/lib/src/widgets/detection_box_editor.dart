part of 'detection_media_viewer_impl.dart';

/// Supplied only by validation. Other media viewers stay read-only.
class DetectionBoxEditing {
  const DetectionBoxEditing({
    required this.canEdit,
    required this.showMenu,
    required this.save,
  });

  final bool Function(DetectionBox box) canEdit;
  final void Function(DetectionBox box, Offset globalPosition) showMenu;
  final Future<void> Function(DetectionBox box, List<double> bbox) save;
}

const _handles = [
  Alignment.topLeft,
  Alignment.topRight,
  Alignment.bottomLeft,
  Alignment.bottomRight,
  Alignment.topCenter,
  Alignment.bottomCenter,
  Alignment.centerLeft,
  Alignment.centerRight,
];

Alignment? _hitPart(Rect rect, Offset point) {
  // Keep a movable interior even for very small detections.
  final radius = (rect.shortestSide / 4).clamp(3.0, 9.0);
  if (rect.contains(point) && (rect.center - point).distance < 3) {
    return Alignment.center;
  }
  for (final handle in _handles) {
    if ((handle.withinRect(rect) - point).distance <= radius) return handle;
  }
  return rect.contains(point) ? Alignment.center : null;
}

MouseCursor _cursorFor(Alignment? part) {
  if (part == null) return MouseCursor.defer;
  if (part == Alignment.center) return SystemMouseCursors.move;
  if (part.x == 0) return SystemMouseCursors.resizeUpDown;
  if (part.y == 0) return SystemMouseCursors.resizeLeftRight;
  return part.x == part.y
      ? SystemMouseCursors.resizeUpLeftDownRight
      : SystemMouseCursors.resizeUpRightDownLeft;
}

class _BoxDrag {
  _BoxDrag(
    this.box,
    this.part,
    this.start,
    this.original,
    this.bounds,
    this.media,
  ) : rect = original;

  final DetectionBox box;
  final Alignment part;
  final Offset start;
  final Rect original;
  final Rect bounds;
  final Size media;
  Rect rect;

  void update(Offset point) {
    final delta = point - start;
    final r = original;
    if (part == Alignment.center) {
      rect = r.shift(
        Offset(
          delta.dx
              .clamp(bounds.left - r.left, bounds.right - r.right)
              .toDouble(),
          delta.dy
              .clamp(bounds.top - r.top, bounds.bottom - r.bottom)
              .toDouble(),
        ),
      );
      return;
    }
    final minW = math.min(r.width, math.max(8.0, bounds.width / media.width));
    final minH = math.min(
      r.height,
      math.max(8.0, bounds.height / media.height),
    );
    rect = Rect.fromLTRB(
      part.x < 0
          ? (r.left + delta.dx).clamp(bounds.left, r.right - minW).toDouble()
          : r.left,
      part.y < 0
          ? (r.top + delta.dy).clamp(bounds.top, r.bottom - minH).toDouble()
          : r.top,
      part.x > 0
          ? (r.right + delta.dx).clamp(r.left + minW, bounds.right).toDouble()
          : r.right,
      part.y > 0
          ? (r.bottom + delta.dy).clamp(r.top + minH, bounds.bottom).toDouble()
          : r.bottom,
    );
  }

  List<double> coordinates() {
    final normalized = _normalizedBox(box);
    final w = normalized ? 1.0 : media.width;
    final h = normalized ? 1.0 : media.height;
    double x(double position) =>
        ((position - bounds.left) / bounds.width).clamp(0.0, 1.0) * w;
    double y(double position) =>
        ((position - bounds.top) / bounds.height).clamp(0.0, 1.0) * h;
    return [x(rect.left), y(rect.top), x(rect.right), y(rect.bottom)];
  }
}

class _DetectionOverlay extends StatefulWidget {
  const _DetectionOverlay({
    super.key,
    required this.boxes,
    required this.mediaSize,
    required this.viewport,
    required this.selectedId,
    required this.onSelect,
    required this.editing,
    this.focus,
    this.onBackgroundTap,
  });

  final List<DetectionBox> boxes;
  final Size mediaSize;
  final Size viewport;
  final String? selectedId;
  final ValueChanged<DetectionBox?>? onSelect;
  final DetectionBoxEditing? editing;
  final DetectionBoxFocus? focus;
  final VoidCallback? onBackgroundTap;

  @override
  State<_DetectionOverlay> createState() => _DetectionOverlayState();
}

class _DetectionOverlayState extends State<_DetectionOverlay> {
  _BoxDrag? _drag;
  bool _saving = false;
  int? _primaryPointer;
  MouseCursor _cursor = MouseCursor.defer;

  DetectionBox? get _selected {
    final id = widget.selectedId;
    if (id == null || id.isEmpty || widget.editing == null) return null;
    final target = widget.focus?.editTarget;
    if (target?.observationId == id) return target;
    return widget.boxes.where((box) => box.observationId == id).firstOrNull;
  }

  @override
  void didUpdateWidget(_DetectionOverlay oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.selectedId != oldWidget.selectedId ||
        widget.viewport != oldWidget.viewport ||
        widget.mediaSize != oldWidget.mediaSize ||
        (_drag != null && _selected == null)) {
      _drag = null;
      _cursor = MouseCursor.defer;
    }
  }

  DetectionBox? _hit(Offset position) {
    // Give the located box priority even if it overlaps a retained animal.
    final target = widget.focus?.editTarget;
    if (target != null && widget.editing != null) {
      final rect = _renderRectForBox(target, widget.viewport, widget.mediaSize);
      if (rect != null && rect.contains(position)) return target;
    }
    return _hitTestDinoBox(
      position,
      widget.viewport,
      widget.mediaSize,
      widget.boxes,
    );
  }

  void _menu(Offset local, Offset global) {
    if (_saving || _drag != null) return;
    final box = _hit(local);
    if (box == null) return;
    widget.onSelect?.call(box);
    widget.editing?.showMenu(box, global);
  }

  Future<void> _finish() async {
    final drag = _drag;
    if (drag == null || _saving) return;
    final editing = widget.editing;
    if (drag.rect == drag.original ||
        editing == null ||
        !editing.canEdit(drag.box)) {
      setState(() => _drag = null);
      return;
    }
    setState(() => _saving = true);
    try {
      await editing.save(drag.box, drag.coordinates());
    } finally {
      if (mounted) {
        setState(() {
          _drag = null;
          _saving = false;
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final selected = _selected;
    final bounds = _fittedMediaRect(widget.viewport, widget.mediaSize);
    final rect = selected == null
        ? null
        : _renderRectForBox(
            selected,
            widget.viewport,
            widget.mediaSize,
          )?.intersect(bounds);
    final editable =
        !_saving &&
        selected != null &&
        rect != null &&
        !rect.isEmpty &&
        widget.editing!.canEdit(selected);
    final focus = widget.focus;
    final editingFocus =
        selected != null &&
        identical(selected, focus?.editTarget) &&
        (editable || _saving);
    final paintedBoxes = editingFocus
        ? [
            ...widget.boxes.where(
              (b) => b.observationId != selected.observationId,
            ),
            selected,
          ]
        : widget.boxes;
    return MouseRegion(
      cursor: _saving ? SystemMouseCursors.progress : _cursor,
      onHover: widget.editing == null || _saving
          ? null
          : (event) {
              final part = editable
                  ? _hitPart(rect, event.localPosition)
                  : null;
              final next = part == null && _hit(event.localPosition) != null
                  ? SystemMouseCursors.click
                  : _cursorFor(part);
              if (next != _cursor) setState(() => _cursor = next);
            },
      // A cancelled pointer can still end a winning pan recognizer. Only a
      // real pointer release should persist a new rectangle.
      child: Listener(
        onPointerDown: (event) {
          if (event.buttons == kPrimaryButton) {
            _primaryPointer ??= event.pointer;
          }
        },
        onPointerUp: (event) {
          if (_primaryPointer != event.pointer) return;
          _primaryPointer = null;
          if (_drag != null) unawaited(_finish());
        },
        onPointerCancel: (event) {
          if (_primaryPointer != event.pointer) return;
          _primaryPointer = null;
          if (!_saving && _drag != null) setState(() => _drag = null);
        },
        child: GestureDetector(
          behavior: HitTestBehavior.translucent,
          dragStartBehavior: DragStartBehavior.down,
          onTapUp: widget.onSelect == null && widget.onBackgroundTap == null
              ? null
              : (details) {
                  if (_saving) return;
                  final box = _hit(details.localPosition);
                  widget.onSelect?.call(box);
                  if (box == null) widget.onBackgroundTap?.call();
                },
          onSecondaryTapUp: widget.editing == null
              ? null
              : (d) => _menu(d.localPosition, d.globalPosition),
          onLongPressStart: widget.editing == null
              ? null
              : (d) => _menu(d.localPosition, d.globalPosition),
          onPanStart: !editable
              ? null
              : (d) {
                  final part = _hitPart(rect, d.localPosition);
                  if (part == null) return;
                  setState(() {
                    _drag = _BoxDrag(
                      selected,
                      part,
                      d.localPosition,
                      rect,
                      bounds,
                      widget.mediaSize,
                    );
                    _cursor = _cursorFor(part);
                  });
                },
          onPanUpdate: !editable
              ? null
              : (d) {
                  if (_drag != null) {
                    setState(() => _drag!.update(d.localPosition));
                  }
                },
          onPanCancel: !editable ? null : () => setState(() => _drag = null),
          child: Stack(
            fit: StackFit.expand,
            children: [
              CustomPaint(
                painter: _DetectionOverlayPainter(
                  boxes: paintedBoxes,
                  labelStyle: Theme.of(context).textTheme.labelMedium!,
                  mediaSize: widget.mediaSize,
                  selected: editable || _saving ? selected : null,
                  draft: _drag?.rect,
                ),
              ),
              if (focus != null && !editingFocus)
                _ScoreSpotlight(focus: focus, mediaSize: widget.mediaSize),
            ],
          ),
        ),
      ),
    );
  }
}
