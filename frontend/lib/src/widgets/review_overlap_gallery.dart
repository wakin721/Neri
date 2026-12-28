import 'dart:math' as math;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../utils/review_overlap.dart';
import 'review_label_footer.dart';
export '../utils/review_overlap.dart' show ReviewBox, ReviewStacks;

/// The exact frame members confirmed by the user. An empty species keeps the
/// original labels on retained boxes, so those IDs never enter a request.
class OverlapDecision {
  const OverlapDecision(this.assign, this.empty, this.species);
  final List<String> assign, empty;
  final String species;
  List<String> get ids => [...assign, ...empty];
  String get label => assign.isEmpty ? '空' : species;
  List<String> get emptyOverrides => assign.isEmpty ? const [] : empty;
}

Widget reviewStackCard<T>({
  required List<ReviewBox<T>>? group,
  required Widget child,
  required Widget Function(ReviewBox<T>) image,
}) {
  if (group == null) return child;
  return KeyedSubtree(
    child: LayoutBuilder(
      builder: (context, size) {
        final colors = Theme.of(context).colorScheme;
        final depth = math.min(13.0, size.maxWidth * .082);
        return Stack(
          fit: StackFit.expand,
          children: [
            Positioned(
              top: 0,
              right: 0,
              left: depth,
              bottom: depth,
              child: ClipRRect(
                borderRadius: BorderRadius.circular(16),
                child: ColoredBox(
                  color: colors.primaryContainer,
                  child: Opacity(opacity: .64, child: image(group.last)),
                ),
              ),
            ),
            Positioned(
              top: depth,
              left: 0,
              right: depth,
              bottom: 0,
              child: DecoratedBox(
                decoration: BoxDecoration(
                  borderRadius: BorderRadius.circular(17),
                  boxShadow: [
                    BoxShadow(
                      blurRadius: 5,
                      spreadRadius: 2,
                      color: colors.shadow.withValues(alpha: .22),
                    ),
                  ],
                  border: Border.all(width: 2, color: colors.surface),
                ),
                child: FittedBox(
                  fit: BoxFit.fill,
                  child: SizedBox(
                    width: size.maxWidth,
                    height: size.maxHeight,
                    child: child,
                  ),
                ),
              ),
            ),
            Positioned(
              bottom: math.min(68, size.maxHeight * .35),
              left: 6,
              child: IgnorePointer(
                child: DecoratedBox(
                  decoration: BoxDecoration(
                    color: colors.primary.withValues(alpha: .94),
                    borderRadius: BorderRadius.circular(16),
                  ),
                  child: Padding(
                    padding: const EdgeInsets.symmetric(
                      vertical: 3,
                      horizontal: 7,
                    ),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Icon(
                          Icons.layers_rounded,
                          size: 15,
                          color: colors.onPrimary,
                        ),
                        const SizedBox(width: 3),
                        Text(
                          '重叠 ×${group.length}',
                          style: TextStyle(
                            fontSize: 11,
                            fontWeight: FontWeight.w700,
                            color: colors.onPrimary,
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ],
        );
      },
    ),
  );
}

/// Shared by validation, cluster review, similarity search and camera review.
/// Keeps the original grid (and all its independent batch controls) intact.
class OverlapGallery<T> extends StatelessWidget {
  const OverlapGallery({
    super.key,
    required this.grid,
    required this.groups,
    required this.focused,
    required this.onFocus,
    required this.image,
    required this.onApply,
    this.species,
    this.speciesType,
    this.isEditable,
    this.onZoom,
  });
  final Widget grid;
  final List<List<ReviewBox<T>>>? groups;
  final String? focused;
  final ValueChanged<ReviewBox<T>> onFocus;
  final Widget Function(ReviewBox<T>) image;
  final void Function(ReviewBox<T>)? onZoom;
  final bool Function(ReviewBox<T>)? isEditable;
  final String Function()? species;
  final String Function(String)? speciesType;
  final Future<void> Function(OverlapDecision) onApply;

  @override
  Widget build(BuildContext context) {
    final options = groups;
    if (options == null || options.isEmpty) return grid;
    // When a track pager is on an unrelated frame, there is no safe group
    // operation for the image currently displayed.
    final group = focused == null
        ? options.first
        : options.where((g) => g.any((b) => b.id == focused)).firstOrNull;
    if (group == null) return grid;
    return LayoutBuilder(
      builder: (context, bounds) {
        final height = math.min(bounds.maxHeight * .55, 234.0);
        return Column(
          children: [
            Expanded(child: grid),
            const Divider(height: 10),
            SizedBox(
              height: height,
              child: _Compare<T>(
                key: ValueKey(Object.hashAll(group.map((b) => b.id))),
                gallery: this,
                group: group,
                options: options,
              ),
            ),
          ],
        );
      },
    );
  }
}

class _Compare<T> extends StatefulWidget {
  const _Compare({
    super.key,
    required this.gallery,
    required this.group,
    required this.options,
  });
  final OverlapGallery<T> gallery;
  final List<ReviewBox<T>> group;
  final List<List<ReviewBox<T>>> options;
  @override
  State<_Compare<T>> createState() => _CompareState<T>();
}

class _CompareState<T> extends State<_Compare<T>> {
  final _empty = <String>{};
  bool _saving = false;
  List<ReviewBox<T>> get boxes => widget.group;
  OverlapGallery<T> get gallery => widget.gallery;
  bool editable(ReviewBox<T> b) => gallery.isEditable?.call(b) ?? true;
  List<ReviewBox<T>> get available => boxes.where(editable).toList();
  String name(int i) {
    final label = i < 26 ? String.fromCharCode(65 + i) : '${i + 1}';
    if (boxes.first.area == boxes.last.area) return '$label 框';
    return i == 0
        ? '$label 大框'
        : i == boxes.length - 1
        ? '$label 小框'
        : '$label 框';
  }

  void setKept(ReviewBox<T>? keep, {bool all = false}) {
    setState(() {
      _empty.clear();
      if (!all) {
        _empty.addAll(available.where((b) => b != keep).map((b) => b.id));
      }
    });
    if (keep != null) gallery.onFocus(keep);
  }

  Future<void> _confirm() async {
    if (_saving) return;
    final keep = available.where((b) => !_empty.contains(b.id)).toList();
    final drop = available.where((b) => _empty.contains(b.id)).toList();
    final species = gallery.species?.call().trim() ?? '';
    final canAssign = keep.isNotEmpty && species.isNotEmpty && species != '空';
    if (!canAssign && drop.isEmpty) {
      ScaffoldMessenger.maybeOf(context)?.showSnackBar(
        SnackBar(
          content: Text(
            gallery.species == null ? '全部保留，无需标空' : '若要赋标，请先在底部填写物种名称。',
          ),
        ),
      );
      return;
    }
    var assign = canAssign && drop.isEmpty;
    final frame = boxes.first.frame;
    final label = boxes.first.path.split(RegExp(r'[/\\]')).last;
    String names(List<ReviewBox<T>> items) =>
        items.map((b) => name(boxes.indexOf(b))).join('、');
    final ok = await showDialog<bool>(
      context: context,
      builder: (c) => StatefulBuilder(
        builder: (context, update) => AlertDialog(
          title: const Text('确认处理重叠框'),
          content: SingleChildScrollView(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text('$label${frame == null ? "" : " · 帧 $frame"}'),
                const SizedBox(height: 12),
                if (keep.isNotEmpty)
                  Text('${names(keep)} · ${assign ? "赋予“$species”" : "保留原标注"}'),
                if (assign)
                  ReviewSpeciesType(gallery.speciesType?.call(species) ?? ''),
                if (drop.isNotEmpty)
                  Text(
                    '${names(drop)} · 标空',
                    style: TextStyle(
                      color: Theme.of(context).colorScheme.error,
                    ),
                  ),
                if (canAssign && drop.isNotEmpty)
                  CheckboxListTile(
                    key: const ValueKey('overlap-assign-kept'),
                    contentPadding: EdgeInsets.zero,
                    value: assign,
                    onChanged: (v) => update(() => assign = v == true),
                    title: Text('同时将保留框赋为“$species”'),
                  ),
                const SizedBox(height: 10),
                const Text('只处理本组当前帧，其他帧和批量勾选项不变。'),
              ],
            ),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(c, false),
              child: const Text('返回核对'),
            ),
            FilledButton(
              key: const ValueKey('overlap-confirm'),
              onPressed: () => Navigator.pop(c, true),
              child: Text(
                assign && drop.isNotEmpty
                    ? '确认赋标并标空'
                    : assign
                    ? '确认赋标'
                    : '确认标空',
              ),
            ),
          ],
        ),
      ),
    );
    if (!mounted ||
        ok != true ||
        !available
            .map((b) => b.id)
            .toSet()
            .containsAll([...keep, ...drop].map((b) => b.id))) {
      return;
    }
    setState(() => _saving = true);
    try {
      await gallery.onApply(
        OverlapDecision(
          [
            if (assign)
              for (final b in keep) b.id,
          ],
          [for (final b in drop) b.id],
          species,
        ),
      );
    } finally {
      if (mounted) setState(() => _saving = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final equal = boxes.first.area == boxes.last.area;
    final editing = available;
    final discarded = editing.where((b) => _empty.contains(b.id)).length;
    final current = boxes.indexWhere((b) => b.id == gallery.focused);
    final currentGroup = widget.options.indexOf(boxes);
    Widget option(
      String key,
      String label,
      bool selected,
      VoidCallback? onTap,
    ) => TextButton(
      key: ValueKey('overlap-$key'),
      style: TextButton.styleFrom(
        backgroundColor: selected ? colors.primaryContainer : colors.surface,
        foregroundColor: selected
            ? colors.onPrimaryContainer
            : colors.onSurface,
        minimumSize: const Size(0, 34),
        padding: const EdgeInsets.symmetric(horizontal: 10),
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
      ),
      onPressed: _saving ? null : onTap,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          if (selected) const Icon(Icons.check_rounded, size: 16),
          Text(label, style: const TextStyle(fontSize: 12)),
        ],
      ),
    );
    return LayoutBuilder(
      builder: (context, limits) {
        final columns = math.min(
          boxes.length,
          math.max(2, (limits.maxWidth / 185).floor()),
        );
        final width = math.max(123.0, (limits.maxWidth + 10) / columns - 10);
        final tileHeight = (limits.maxHeight - 102).clamp(88.0, 132.0);
        return SingleChildScrollView(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Wrap(
                alignment: WrapAlignment.spaceBetween,
                crossAxisAlignment: WrapCrossAlignment.center,
                children: [
                  Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Text(
                        '组内对比',
                        style: Theme.of(context).textTheme.titleSmall,
                      ),
                      if (widget.options.length > 1)
                        TextButton(
                          onPressed: () => gallery.onFocus(
                            widget
                                .options[(currentGroup + 1) %
                                    widget.options.length]
                                .first,
                          ),
                          child: Text(
                            '${currentGroup + 1}/${widget.options.length} 帧 ›',
                          ),
                        ),
                    ],
                  ),
                  FilledButton.tonal(
                    key: const ValueKey('overlap-apply'),
                    style: FilledButton.styleFrom(
                      minimumSize: const Size(0, 32),
                      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                    ),
                    onPressed:
                        _saving ||
                            editing.isEmpty ||
                            discarded == 0 && gallery.species == null
                        ? null
                        : _confirm,
                    child: Text(
                      '确认本组 · 待标空 $discarded',
                      style: const TextStyle(fontSize: 12),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 5),
              SizedBox(
                height: tileHeight,
                child: ListView.separated(
                  scrollDirection: Axis.horizontal,
                  itemCount: boxes.length,
                  separatorBuilder: (_, _) => const SizedBox(width: 10),
                  itemBuilder: (context, i) {
                    final box = boxes[i];
                    final selected = i == (current < 0 ? 0 : current);
                    final drop = editable(box) && _empty.contains(box.id);
                    return SizedBox(
                      width: width,
                      child: Material(
                        clipBehavior: Clip.antiAlias,
                        color: selected
                            ? colors.primaryContainer
                            : colors.surface,
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(14),
                          side: BorderSide(
                            width: 2,
                            color: selected
                                ? colors.primary
                                : Colors.transparent,
                          ),
                        ),
                        child: InkWell(
                          key: ValueKey('overlap-member-${box.id}'),
                          onTap: () {
                            if (HardwareKeyboard.instance.isControlPressed &&
                                gallery.onZoom != null) {
                              gallery.onZoom!(box);
                            } else {
                              gallery.onFocus(box);
                            }
                          },
                          child: Column(
                            children: [
                              Expanded(
                                child: Stack(
                                  fit: StackFit.expand,
                                  children: [
                                    gallery.image(box),
                                    if (drop)
                                      const ColoredBox(
                                        color: Colors.black54,
                                        child: Center(
                                          child: Text(
                                            '待标空',
                                            style: TextStyle(
                                              color: Colors.white,
                                              fontWeight: FontWeight.bold,
                                            ),
                                          ),
                                        ),
                                      ),
                                  ],
                                ),
                              ),
                              Padding(
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 8,
                                  vertical: 4,
                                ),
                                child: Row(
                                  children: [
                                    Expanded(
                                      child: Text(
                                        name(i),
                                        overflow: TextOverflow.ellipsis,
                                        style: const TextStyle(
                                          fontSize: 12,
                                          fontWeight: FontWeight.w600,
                                        ),
                                      ),
                                    ),
                                    if (!editable(box))
                                      const Text(
                                        '仅查看',
                                        style: TextStyle(fontSize: 12),
                                      )
                                    else
                                      InkWell(
                                        key: ValueKey(
                                          'overlap-toggle-${box.id}',
                                        ),
                                        onTap: () => setState(() {
                                          if (!_empty.remove(box.id)) {
                                            _empty.add(box.id);
                                          }
                                        }),
                                        child: Container(
                                          decoration: BoxDecoration(
                                            color: drop
                                                ? colors.errorContainer
                                                : colors.brightness ==
                                                      Brightness.dark
                                                ? const Color(0xff254739)
                                                : const Color(0xffddefe4),
                                            borderRadius: BorderRadius.circular(
                                              20,
                                            ),
                                          ),
                                          padding: const EdgeInsets.symmetric(
                                            horizontal: 8,
                                            vertical: 2,
                                          ),
                                          child: Text(
                                            drop ? '待标空' : '保留',
                                            style: TextStyle(
                                              fontSize: 12,
                                              color: drop
                                                  ? colors.onErrorContainer
                                                  : colors.brightness ==
                                                        Brightness.dark
                                                  ? const Color(0xffa3edbf)
                                                  : const Color(0xff27533b),
                                            ),
                                          ),
                                        ),
                                      ),
                                  ],
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                    );
                  },
                ),
              ),
              const SizedBox(height: 6),
              Wrap(
                spacing: 6,
                runSpacing: 5,
                alignment: WrapAlignment.center,
                children: [
                  option(
                    'large',
                    equal ? '只留 A' : '仅留大框',
                    discarded == editing.length - 1 &&
                        !_empty.contains(boxes.first.id) &&
                        editing.length > 1,
                    editable(boxes.first) ? () => setKept(boxes.first) : null,
                  ),
                  option(
                    'small',
                    equal
                        ? '只留 ${name(boxes.length - 1).split(" ").first}'
                        : '仅留小框',
                    discarded == editing.length - 1 &&
                        !_empty.contains(boxes.last.id) &&
                        editing.length > 1,
                    editable(boxes.last) ? () => setKept(boxes.last) : null,
                  ),
                  option(
                    'keep',
                    '全部保留',
                    discarded == 0,
                    () => setKept(null, all: true),
                  ),
                  option(
                    'empty',
                    '全部标空',
                    discarded == editing.length,
                    editing.isEmpty ? null : () => setKept(null),
                  ),
                ],
              ),
              const SizedBox(height: 4),
              Text(
                '仅处理当前帧，批量操作仍按勾选范围执行',
                textAlign: TextAlign.center,
                style: Theme.of(
                  context,
                ).textTheme.bodySmall?.copyWith(color: colors.onSurfaceVariant),
              ),
            ],
          ),
        );
      },
    );
  }
}
