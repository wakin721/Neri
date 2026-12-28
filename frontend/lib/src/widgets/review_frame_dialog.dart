import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart' show HardwareKeyboard;

import '../models/review_frame.dart';
import 'review_zoom_viewport.dart';

/// Expanding a review photo must not activate, select or exclude the item.
void handleReviewPhotoTap({VoidCallback? onTap, VoidCallback? onExpand}) {
  if (onExpand != null && HardwareKeyboard.instance.isControlPressed) {
    onExpand();
  } else {
    onTap?.call();
  }
}

PopupMenuItem<T> reviewLocationItem<T>(T value) => PopupMenuItem<T>(
  key: const ValueKey('review-locate-target'),
  value: value,
  child: const Row(
    children: [
      Icon(Icons.my_location_rounded, size: 20),
      SizedBox(width: 10),
      Flexible(child: Text('跳转到对应位置')),
    ],
  ),
);

/// A navigation closes a review as a cancellation, never as a submission.
GestureTapUpCallback? reviewLocationHandler(
  BuildContext context,
  String id,
  ValueChanged<String>? onLocate,
) {
  if (onLocate == null || id.trim().isEmpty) return null;
  return (details) async {
    final overlay =
        Overlay.of(context).context.findRenderObject()! as RenderBox;
    final jump = await showMenu<bool>(
      context: context,
      position: RelativeRect.fromSize(
        overlay.globalToLocal(details.globalPosition) & Size.zero,
        overlay.size,
      ),
      items: [reviewLocationItem(true)],
    );
    if (jump != true ||
        !context.mounted ||
        ModalRoute.of(context)?.isCurrent != true) {
      return;
    }
    Navigator.pop(context);
    onLocate(id);
  };
}

/// A separate route keeps the caller's active row, grid position and checkbox
/// selection intact. Full-size images are decoded only while this route is open.
Future<void> showReviewFrameDialog(
  BuildContext context, {
  required String title,
  required Future<ReviewFrame> Function() load,
  String? subtitle,
  bool focusTarget = true,
}) => showDialog<void>(
  context: context,
  builder: (_) => _ReviewFrameDialog(
    title: title,
    subtitle: subtitle,
    load: load,
    focusTarget: focusTarget,
  ),
);

class _ReviewFrameDialog extends StatefulWidget {
  const _ReviewFrameDialog({
    required this.title,
    required this.subtitle,
    required this.load,
    required this.focusTarget,
  });

  final String title;
  final String? subtitle;
  final Future<ReviewFrame> Function() load;
  final bool focusTarget;

  @override
  State<_ReviewFrameDialog> createState() => _ReviewFrameDialogState();
}

class _ReviewFrameDialogState extends State<_ReviewFrameDialog> {
  ui.Image? _image;
  List<Rect> _boxes = const [];
  bool _failed = false;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    try {
      final frame = await widget.load();
      if (!mounted) return;
      // Do not retain multi-megapixel frames in the thumbnail or global image cache.
      final codec = await ui.instantiateImageCodec(frame.bytes);
      try {
        if (!mounted) return;
        final image = (await codec.getNextFrame()).image;
        if (!mounted) {
          image.dispose();
          return;
        }
        setState(() {
          _image = image;
          _boxes = frame.boxes;
        });
      } finally {
        codec.dispose();
      }
    } catch (_) {
      if (mounted) setState(() => _failed = true);
    }
  }

  @override
  void dispose() {
    _image?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final screen = MediaQuery.sizeOf(context);
    final inset = screen.shortestSide < 500 ? 8.0 : 20.0;
    final image = _image;
    return Dialog(
      key: const ValueKey('cr-expanded-preview-dialog'),
      insetPadding: EdgeInsets.all(inset),
      clipBehavior: Clip.antiAlias,
      constraints: const BoxConstraints(minWidth: 0, maxWidth: double.infinity),
      child: SizedBox.expand(
        child: Column(
          children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(18, 6, 8, 6),
              child: Row(
                children: [
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          widget.title,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: theme.textTheme.titleMedium,
                        ),
                        if (widget.subtitle?.isNotEmpty == true &&
                            screen.height > 360)
                          Text(
                            widget.subtitle!,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: theme.textTheme.bodySmall,
                          ),
                      ],
                    ),
                  ),
                  if (image != null && screen.width >= 660)
                    Text(
                      '${image.width} × ${image.height}',
                      style: theme.textTheme.labelMedium,
                    ),
                  const SizedBox(width: 8),
                  IconButton(
                    tooltip: '关闭代表图',
                    onPressed: () => Navigator.of(context).pop(),
                    icon: const Icon(Icons.close_rounded),
                  ),
                ],
              ),
            ),
            Expanded(
              child: image != null
                  ? ReviewZoomViewport(
                      imageSize: Size(
                        image.width.toDouble(),
                        image.height.toDouble(),
                      ),
                      canToggleBoxes: _boxes.isNotEmpty,
                      initialFocus: widget.focusTarget
                          ? _boxes.firstOrNull
                          : null,
                      builder: (_, showBoxes, scale) => ColoredBox(
                        color: Colors.black,
                        child: Center(
                          child: AspectRatio(
                            aspectRatio: image.width / image.height,
                            child: CustomPaint(
                              key: const ValueKey('review-frame-surface'),
                              foregroundPainter: showBoxes && _boxes.isNotEmpty
                                  ? _ReviewBoxesPainter(_boxes, scale)
                                  : null,
                              child: RawImage(
                                image: image,
                                fit: BoxFit.contain,
                                filterQuality: FilterQuality.medium,
                              ),
                            ),
                          ),
                        ),
                      ),
                    )
                  : Center(
                      child: _failed
                          ? OutlinedButton.icon(
                              key: const ValueKey('cr-expanded-preview-retry'),
                              icon: const Icon(Icons.refresh_rounded),
                              label: const Text('原图加载失败，重试'),
                              onPressed: () {
                                setState(() => _failed = false);
                                _load();
                              },
                            )
                          : const CircularProgressIndicator(),
                    ),
            ),
          ],
        ),
      ),
    );
  }
}

class _ReviewBoxesPainter extends CustomPainter {
  const _ReviewBoxesPainter(this.boxes, this.scale);
  final List<Rect> boxes;
  final double scale;

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()..style = PaintingStyle.stroke;
    // Draw the selected box last, so overlapping detections cannot cover it.
    for (var i = boxes.length - 1; i >= 0; i--) {
      final box = boxes[i];
      final rect = Rect.fromLTRB(
        box.left * size.width,
        box.top * size.height,
        box.right * size.width,
        box.bottom * size.height,
      );
      final stroke = (i == 0 ? 2.5 : 1.7) / scale;
      canvas.drawRect(
        rect,
        paint
          ..color = Colors.black54
          ..strokeWidth = stroke + 1.5 / scale,
      );
      canvas.drawRect(
        rect,
        paint
          ..color = i == 0 ? const Color(0xffffd600) : const Color(0xff00d5ff)
          ..strokeWidth = stroke,
      );
    }
  }

  @override
  bool shouldRepaint(_ReviewBoxesPainter oldDelegate) =>
      oldDelegate.boxes != boxes || oldDelegate.scale != scale;
}
