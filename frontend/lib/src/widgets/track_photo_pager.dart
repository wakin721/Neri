import 'package:flutter/material.dart';

/// Browsing changes only the detail pane. Selection and writes stay attached
/// to the original representative, including when the visible frame changes.
class TrackPhotoPager<T> extends StatefulWidget {
  const TrackPhotoPager({
    required super.key,
    required this.members,
    required this.representative,
    required this.id,
    required this.builder,
    this.onViewChanged,
  });

  final List<T> members;
  final T representative;
  final String Function(T) id;
  final Widget Function(T member, Widget? controls) builder;
  final ValueChanged<T>? onViewChanged;

  @override
  State<TrackPhotoPager<T>> createState() => _TrackPhotoPagerState<T>();
}

class _TrackPhotoPagerState<T> extends State<TrackPhotoPager<T>> {
  int? _index;

  @override
  Widget build(BuildContext context) {
    final members = widget.members;
    if (members.length < 2) return widget.builder(widget.representative, null);
    final id = widget.id(widget.representative);
    final start = members.indexWhere((member) => widget.id(member) == id);
    if (start < 0) return widget.builder(widget.representative, null);
    final index = (_index ?? start).clamp(0, members.length - 1);
    void move(int to) {
      final next = to % members.length;
      setState(() => _index = next);
      widget.onViewChanged?.call(members[next]);
    }

    final colors = Theme.of(context).colorScheme;
    final controls = Material(
      color: colors.secondaryContainer,
      borderRadius: BorderRadius.circular(24),
      child: IconTheme(
        data: IconThemeData(color: colors.onSecondaryContainer, size: 20),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            IconButton(
              key: const ValueKey('track-previous'),
              tooltip: '轨迹上一张',
              onPressed: () => move(index - 1),
              icon: const Icon(Icons.chevron_left_rounded),
            ),
            TextButton(
              key: const ValueKey('track-representative'),
              onPressed: () => move(start),
              style: TextButton.styleFrom(
                foregroundColor: colors.onSecondaryContainer,
              ),
              child: Text(
                '${index + 1} / ${members.length} · ${index == start ? "代表图" : "回代表图"}',
              ),
            ),
            IconButton(
              key: const ValueKey('track-next'),
              tooltip: '轨迹下一张',
              onPressed: () => move(index + 1),
              icon: const Icon(Icons.chevron_right_rounded),
            ),
          ],
        ),
      ),
    );
    return widget.builder(
      index == start ? widget.representative : members[index],
      controls,
    );
  }
}
