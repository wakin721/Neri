import 'dart:math' as math;

import 'package:flutter/gestures.dart' show PointerDeviceKind;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart' show Uint8List;

import 'review_frame_dialog.dart';

/// Bound memory per dialog and share in-flight requests between the grid
/// and its preview.
class ReviewImageCache {
  ReviewImageCache.thumbnails() : capacity = 256;
  ReviewImageCache.contexts() : capacity = 16;

  final int capacity;
  final _recent = <String, Future<Uint8List>>{};
  final _pending = <String, Future<Uint8List>>{};
  bool _disposed = false;

  Future<Uint8List> load(String id, Future<Uint8List> Function(String) loader) {
    final cached = _recent.remove(id);
    if (cached != null) {
      _recent[id] = cached;
      return cached;
    }
    // Keep in-flight loads available for deduplication even during eviction.
    return _pending.putIfAbsent(id, () {
      late final Future<Uint8List> request;
      request = Future<Uint8List>.microtask(() => loader(id)).whenComplete(() {
        if (_disposed) return;
        if (!identical(_pending[id], request)) return;
        _pending.remove(id);
        _recent[id] = request;
        if (_recent.length > capacity) _recent.remove(_recent.keys.first);
      });
      return request;
    });
  }

  void evict(String id) {
    _recent.remove(id);
    _pending.remove(id);
  }

  void dispose() {
    _disposed = true;
    _pending.clear();
    _recent.clear();
  }
}

/// Keep the decoding and retry behavior identical in the grid, preview and
/// comparison cards. Workflows own their request cache and eviction policy.
class ReviewImage extends StatelessWidget {
  const ReviewImage({
    super.key,
    required this.future,
    this.decodeWidth,
    this.fit = BoxFit.contain,
    this.onRetry,
    this.retryKey,
    this.retryLabel,
    this.fallback,
  }) : assert(onRetry != null || fallback != null);

  final Future<Uint8List> future;
  final int? decodeWidth;
  final BoxFit fit;
  final VoidCallback? onRetry;
  final Key? retryKey;
  final String? retryLabel;
  final Widget? fallback;

  @override
  Widget build(BuildContext context) {
    Widget error() =>
        fallback ??
        Center(
          child: retryLabel == null
              ? IconButton(
                  key: retryKey,
                  tooltip: '重新加载图片',
                  onPressed: onRetry,
                  icon: const Icon(Icons.refresh_rounded),
                )
              : OutlinedButton.icon(
                  key: retryKey,
                  onPressed: onRetry,
                  icon: const Icon(Icons.refresh_rounded),
                  label: Text(retryLabel!),
                ),
        );
    return FutureBuilder<Uint8List>(
      key: ObjectKey(future),
      future: future,
      builder: (context, snapshot) {
        if (snapshot.hasData) {
          return Image.memory(
            snapshot.data!,
            fit: fit,
            cacheWidth: decodeWidth,
            gaplessPlayback: true,
            errorBuilder: (_, _, _) => error(),
          );
        }
        if (snapshot.hasError &&
            snapshot.connectionState == ConnectionState.done) {
          return error();
        }
        return const Center(
          child: SizedBox.square(
            dimension: 22,
            child: CircularProgressIndicator(strokeWidth: 2),
          ),
        );
      },
    );
  }
}

/// Shared preview for the review dialogs. The detail row keeps its natural
/// height; the frame takes the remaining space, with one scrollable fallback.
class ReviewPreviewPane extends StatelessWidget {
  const ReviewPreviewPane({
    super.key,
    required this.filename,
    required this.subtitle,
    required this.fileDetails,
    required this.isVideo,
    required this.infoKey,
    required this.expandKey,
    required this.onExpand,
    this.onSecondaryTapUp,
    this.expandLabel = '展开代表图',
    required this.photo,
    this.trackControls,
    required this.legendNote,
    this.currentLabel = '当前框',
    this.otherLabel = '同帧其他框',
    this.currentColor = const Color(0xffffd600),
    this.otherColor = const Color(0xff00bcd4),
    required this.detailsBuilder,
  });

  final String filename, subtitle, fileDetails, expandLabel, legendNote;
  final bool isVideo;
  final Key infoKey, expandKey;
  final VoidCallback onExpand;
  final GestureTapUpCallback? onSecondaryTapUp;
  final Widget photo;
  final Widget? trackControls;
  final String currentLabel;
  final String? otherLabel;
  final Color currentColor, otherColor;
  final Widget Function(
    BuildContext context,
    double width,
    double height,
    double scale,
  )
  detailsBuilder;

  Future<void> _showInfo(BuildContext context) => showDialog<void>(
    context: context,
    builder: (context) => AlertDialog(
      title: Text(filename),
      content: SingleChildScrollView(child: SelectableText(fileDetails)),
      actions: [
        TextButton(
          onPressed: () => Navigator.pop(context),
          child: const Text('关闭'),
        ),
      ],
    ),
  );

  Widget _header(BuildContext context, bool narrow) {
    final theme = Theme.of(context);
    return Row(
      children: [
        if (!narrow) ...[
          Icon(
            isVideo ? Icons.videocam_outlined : Icons.image_outlined,
            size: 20,
            color: theme.colorScheme.primary,
          ),
          const SizedBox(width: 8),
        ],
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                filename,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.titleMedium?.copyWith(
                  fontWeight: FontWeight.w700,
                ),
              ),
              if (subtitle.isNotEmpty)
                Text(
                  subtitle,
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
            ],
          ),
        ),
        IconButton(
          key: infoKey,
          tooltip: '文件信息',
          icon: const Icon(Icons.info_outline_rounded, size: 19),
          onPressed: () => _showInfo(context),
        ),
        if (narrow)
          IconButton.filledTonal(
            key: expandKey,
            tooltip: expandLabel,
            onPressed: onExpand,
            icon: const Icon(Icons.open_in_full_rounded, size: 18),
          )
        else
          FilledButton.tonalIcon(
            key: expandKey,
            style: FilledButton.styleFrom(
              minimumSize: const Size(48, 36),
              padding: const EdgeInsets.symmetric(horizontal: 14),
            ),
            onPressed: onExpand,
            icon: const Icon(Icons.open_in_full_rounded, size: 16),
            label: Text(expandLabel),
          ),
      ],
    );
  }

  Widget _legend(BuildContext context) {
    final theme = Theme.of(context);
    Widget entry(String name, Color color) => Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Container(
          width: 11,
          height: 11,
          decoration: BoxDecoration(
            color: color.withValues(alpha: .16),
            border: Border.all(color: color, width: 2),
            borderRadius: BorderRadius.circular(3),
          ),
        ),
        const SizedBox(width: 5),
        Text(name),
      ],
    );
    return DefaultTextStyle(
      style: theme.textTheme.labelSmall!.copyWith(
        color: theme.colorScheme.onSurfaceVariant,
      ),
      child: Wrap(
        alignment: WrapAlignment.spaceBetween,
        crossAxisAlignment: WrapCrossAlignment.center,
        spacing: 12,
        runSpacing: 4,
        children: [
          Wrap(
            spacing: 14,
            runSpacing: 4,
            children: [
              entry(currentLabel, currentColor),
              if (otherLabel != null) entry(otherLabel!, otherColor),
            ],
          ),
          if (legendNote.isNotEmpty) Text(legendNote),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scale = math.max(
      1.0,
      MediaQuery.textScalerOf(context).scale(14) / 14,
    );
    final frame = ClipRRect(
      borderRadius: BorderRadius.circular(14),
      child: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTap: () => handleReviewPhotoTap(onExpand: onExpand),
        onSecondaryTapUp: onSecondaryTapUp,
        child: ColoredBox(color: Colors.black, child: photo),
      ),
    );
    return ScrollConfiguration(
      behavior: ScrollConfiguration.of(
        context,
      ).copyWith(dragDevices: PointerDeviceKind.values.toSet()),
      child: LayoutBuilder(
        builder: (context, constraints) {
          final height = constraints.maxHeight;
          final wide =
              height < 355 * scale && constraints.maxWidth >= 560 * scale;
          final width = constraints.maxWidth - 28;
          final detailWidth = wide ? (width - 18) / 2 : width;
          final header = _header(context, detailWidth < 352 * scale);
          final legend = trackControls == null
              ? _legend(context)
              : Row(
                  children: [
                    Expanded(child: _legend(context)),
                    const SizedBox(width: 4),
                    Flexible(
                      child: FittedBox(
                        fit: BoxFit.scaleDown,
                        child: trackControls,
                      ),
                    ),
                  ],
                );
          final details = detailsBuilder(context, detailWidth, height, scale);
          if (wide) {
            return Padding(
              padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 3),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        Expanded(child: frame),
                        const SizedBox(height: 8),
                        legend,
                      ],
                    ),
                  ),
                  const SizedBox(width: 18),
                  Expanded(
                    child: SingleChildScrollView(
                      primary: false,
                      child: Column(children: [header, details]),
                    ),
                  ),
                ],
              ),
            );
          }
          return Padding(
            padding: const EdgeInsets.fromLTRB(14, 6, 14, 14),
            child: CustomScrollView(
              primary: false,
              slivers: [
                SliverFillRemaining(
                  hasScrollBody: false,
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      header,
                      const SizedBox(height: 6),
                      // Use a stable minimum before the image finishes decoding.
                      Expanded(
                        child: Stack(
                          fit: StackFit.passthrough,
                          children: [
                            const SizedBox(height: 144),
                            Positioned.fill(child: frame),
                          ],
                        ),
                      ),
                      const SizedBox(height: 8),
                      legend,
                      const SizedBox(height: 6),
                      Divider(
                        height: 1,
                        color: theme.colorScheme.outlineVariant,
                      ),
                      details,
                    ],
                  ),
                ),
              ],
            ),
          );
        },
      ),
    );
  }
}

class ReviewPreviewDetail extends StatelessWidget {
  const ReviewPreviewDetail({
    super.key,
    required this.width,
    required this.height,
    required this.scale,
    required this.thumbnail,
    required this.title,
    required this.description,
    this.titleKey,
    this.descriptionKey,
    this.onExpand,
  });

  final double width, height, scale;
  final Widget thumbnail;
  final String title, description;
  final Key? titleKey, descriptionKey;
  final VoidCallback? onExpand;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final thumbHeight = height < 190 ? 64.0 : (height * .17).clamp(68.0, 104.0);
    final thumbWidth = math.min(thumbHeight * 1.4, width * .33);
    final compact = height < 355 * scale;
    return Padding(
      padding: EdgeInsets.only(top: compact ? 6 : 12),
      child: Row(
        children: [
          Material(
            color: theme.colorScheme.surfaceContainerHighest,
            clipBehavior: Clip.antiAlias,
            borderRadius: BorderRadius.circular(12),
            child: InkWell(
              onTap: onExpand,
              child: Semantics(
                button: onExpand != null,
                label: onExpand != null ? '查看目标原图' : '目标裁剪图',
                child: SizedBox(
                  width: thumbWidth,
                  height: thumbHeight,
                  child: thumbnail,
                ),
              ),
            ),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  title,
                  key: titleKey,
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.titleSmall?.copyWith(
                    fontWeight: FontWeight.w700,
                  ),
                ),
                if (description.isNotEmpty) ...[
                  const SizedBox(height: 4),
                  Text(
                    description,
                    key: descriptionKey,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                  ),
                ],
              ],
            ),
          ),
        ],
      ),
    );
  }
}
