import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'rounded_scroll_viewport.dart';

class SelectableListCard<T> extends StatefulWidget {
  const SelectableListCard({
    required this.items,
    required this.selectedIndex,
    this.revealRevision = 0,
    required this.titleBuilder,
    this.wrapTitles = false,
    required this.onSelected,
    this.subtitleBuilder,
    this.leadingBuilder,
    this.trailingBuilder,
    this.tileColorBuilder,
    this.isSelected,
    this.menuChildrenBuilder,
    this.menuStyle,
    this.onMenuOpening,
    this.onSecondaryTapDown,
    this.onLongPress,
    this.longPressSelectedForMenu = false,
    this.padding = EdgeInsets.zero,
    super.key,
  });

  final List<T> items;
  final int selectedIndex;

  /// Reveal an already selected row after a programmatic navigation.
  final int revealRevision;
  final String Function(T item) titleBuilder;
  final bool wrapTitles;
  final String? Function(T item)? subtitleBuilder;
  final Widget Function(T item)? leadingBuilder;
  final Widget? Function(T item)? trailingBuilder;
  final Color? Function(int index, T item)? tileColorBuilder;
  final bool Function(int index, T item)? isSelected;
  final List<Widget> Function(BuildContext context, int index, T item)?
  menuChildrenBuilder;
  final MenuStyle? menuStyle;
  final void Function(int index, T item)? onMenuOpening;
  final void Function(TapDownDetails details, int index, T item)?
  onSecondaryTapDown;
  final void Function(int index, T item)? onLongPress;
  final bool longPressSelectedForMenu;
  final void Function(int index, T item) onSelected;
  final EdgeInsetsGeometry padding;

  @override
  State<SelectableListCard<T>> createState() => _SelectableListCardState<T>();
}

class _SelectableListCardState<T> extends State<SelectableListCard<T>> {
  static const _rowGap = 4.0;
  final _scrollController = ScrollController();
  final _prototypeKey = GlobalKey();
  PointerDeviceKind? _lastPointerKind;

  @override
  void initState() {
    super.initState();
    _scheduleSelectedTileScroll();
  }

  @override
  void didUpdateWidget(covariant SelectableListCard<T> oldWidget) {
    super.didUpdateWidget(oldWidget);
    final newlyAvailable =
        oldWidget.items.length <= widget.selectedIndex &&
        widget.selectedIndex < widget.items.length;
    if (oldWidget.selectedIndex != widget.selectedIndex ||
        oldWidget.revealRevision != widget.revealRevision ||
        newlyAvailable) {
      _scheduleSelectedTileScroll();
    }
  }

  @override
  void dispose() {
    _scrollController.dispose();
    super.dispose();
  }

  void _scheduleSelectedTileScroll() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted || !_scrollController.hasClients) return;
      final index = widget.selectedIndex;
      if (index < 0 || index >= widget.items.length) return;
      final extent = _prototypeKey.currentContext?.size?.height;
      if (extent == null) return;
      final position = _scrollController.position;
      final insets = widget.padding.resolve(Directionality.of(context));
      final top = insets.top + index * extent;
      final bottom = top + extent - _rowGap;
      final offset = position.pixels;
      final lastVisibleOffset = offset + position.viewportDimension;
      if (top >= offset && bottom <= lastVisibleOffset) return;
      final target = top < offset ? top : bottom - position.viewportDimension;
      _scrollController.jumpTo(
        target.clamp(position.minScrollExtent, position.maxScrollExtent),
      );
    });
  }

  double _pointerScrollDelta(PointerScrollEvent event) {
    final behavior = ScrollConfiguration.of(context);
    final flipAxes =
        event.kind == PointerDeviceKind.mouse &&
        HardwareKeyboard.instance.logicalKeysPressed.any(
          behavior.pointerAxisModifiers.contains,
        );
    return flipAxes ? event.scrollDelta.dx : event.scrollDelta.dy;
  }

  // The rounded inset is outside ListView's hit area. Let the inner scrollable
  // win when hit, and leave boundary events for an enclosing scrollable.
  void _handleCardPointerSignal(PointerSignalEvent event) {
    if (event is! PointerScrollEvent || !_scrollController.hasClients) {
      return;
    }
    final position = _scrollController.position;
    if (!position.physics.shouldAcceptUserOffset(position)) return;
    final delta = _pointerScrollDelta(event);
    if (delta == 0 ||
        (delta < 0 && position.extentBefore == 0) ||
        (delta > 0 && position.extentAfter == 0)) {
      return;
    }
    GestureBinding.instance.pointerSignalResolver.register(event, (_) {
      position.pointerScroll(delta);
      event.respond(allowPlatformDefault: false);
    });
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final titleStyle = theme.textTheme.titleSmall;
    final subtitleStyle = theme.textTheme.bodySmall;
    final selectedTitle = titleStyle?.copyWith(fontWeight: FontWeight.w700);
    final selectedShape = RoundedRectangleBorder(
      borderRadius: const BorderRadius.only(
        topLeft: Radius.circular(20),
        topRight: Radius.circular(20),
        bottomLeft: Radius.circular(7),
        bottomRight: Radius.circular(20),
      ),
    );
    final rowShape = RoundedRectangleBorder(
      borderRadius: BorderRadius.circular(12),
    );
    final card = RoundedScrollCard(
      child: ListView.builder(
        controller: _scrollController,
        padding: widget.padding,
        itemCount: widget.items.length,
        // Measure a one- or two-line tile using the actual theme and text scale.
        // The resulting stride also locates selected rows outside the lazy cache.
        prototypeItem: Padding(
          key: _prototypeKey,
          padding: const EdgeInsets.only(bottom: _rowGap),
          child: ListTile(
            titleTextStyle: titleStyle,
            subtitleTextStyle: subtitleStyle,
            title: const Text(' '),
            subtitle: widget.subtitleBuilder == null ? null : const Text(' '),
          ),
        ),
        itemBuilder: (context, index) {
          final item = widget.items[index];
          final subtitle = widget.subtitleBuilder?.call(item);
          final selected =
              widget.isSelected?.call(index, item) ??
              index == widget.selectedIndex;
          Widget buildTile({ValueChanged<Offset>? showMenuAt}) {
            final showTouchMenu =
                widget.longPressSelectedForMenu &&
                selected &&
                showMenuAt != null;
            return Listener(
              onPointerDown: (event) => _lastPointerKind = event.kind,
              child: GestureDetector(
                behavior: HitTestBehavior.opaque,
                onSecondaryTapDown:
                    showMenuAt != null || widget.onSecondaryTapDown != null
                    ? (details) {
                        if (showMenuAt != null) {
                          showMenuAt(details.globalPosition);
                          return;
                        }
                        widget.onSecondaryTapDown?.call(details, index, item);
                      }
                    : null,
                onLongPressStart: widget.onLongPress == null && !showTouchMenu
                    ? null
                    : (details) {
                        if (_lastPointerKind == PointerDeviceKind.touch ||
                            _lastPointerKind == PointerDeviceKind.stylus ||
                            _lastPointerKind ==
                                PointerDeviceKind.invertedStylus) {
                          if (showTouchMenu) {
                            showMenuAt(details.globalPosition);
                          } else {
                            widget.onLongPress?.call(index, item);
                          }
                        } else {
                          widget.onSelected(index, item);
                        }
                      },
                child: ListTile(
                  contentPadding: const EdgeInsetsDirectional.only(
                    start: 12,
                    end: 8,
                  ),
                  minLeadingWidth: 24,
                  horizontalTitleGap: 8,
                  titleTextStyle: selected ? selectedTitle : titleStyle,
                  subtitleTextStyle: subtitleStyle,
                  selected: selected,
                  selectedColor: scheme.onPrimaryContainer,
                  selectedTileColor: scheme.primaryContainer,
                  shape: selected ? selectedShape : rowShape,
                  tileColor: widget.tileColorBuilder == null
                      ? scheme.surface
                      : widget.tileColorBuilder!(index, item),
                  leading: widget.leadingBuilder?.call(item),
                  title: Text(
                    widget.titleBuilder(item),
                    maxLines: widget.wrapTitles ? 2 : 1,
                    overflow: TextOverflow.ellipsis,
                  ),
                  subtitle: subtitle == null
                      ? null
                      : Text(
                          subtitle,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        ),
                  trailing: widget.trailingBuilder?.call(item),
                  onTap: () => widget.onSelected(index, item),
                ),
              ),
            );
          }

          final menuBuilder = widget.menuChildrenBuilder;
          return Padding(
            padding: const EdgeInsets.only(bottom: _rowGap),
            child: menuBuilder == null
                ? buildTile()
                : LazyContextMenu(
                    anchorId: index,
                    menuStyle: widget.menuStyle,
                    builder: (context, openMenu) {
                      return buildTile(
                        showMenuAt: (position) {
                          widget.onMenuOpening?.call(index, item);
                          openMenu(position, menuBuilder(context, index, item));
                        },
                      );
                    },
                  ),
          );
        },
      ),
    );
    return Listener(
      behavior: HitTestBehavior.opaque,
      onPointerSignal: _handleCardPointerSignal,
      child: card,
    );
  }
}

/// Builds the menu only when requested, at the pointer in screen coordinates.
class LazyContextMenu extends StatefulWidget {
  const LazyContextMenu({
    super.key,
    required this.anchorId,
    required this.builder,
    this.menuStyle,
    this.onClose,
  });

  final Object anchorId;
  final MenuStyle? menuStyle;
  final VoidCallback? onClose;
  final Widget Function(
    BuildContext context,
    void Function(Offset globalPosition, List<Widget> children) openMenu,
  )
  builder;

  @override
  State<LazyContextMenu> createState() => _LazyContextMenuState();
}

class _LazyContextMenuState extends State<LazyContextMenu> {
  List<Widget> _menuChildren = const [];

  @override
  void didUpdateWidget(covariant LazyContextMenu oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.anchorId != widget.anchorId) _menuChildren = const [];
  }

  void _openMenu(
    BuildContext context,
    MenuController controller,
    Offset globalPosition,
    List<Widget> children,
  ) {
    final anchor = context.findRenderObject()! as RenderBox;
    final position = anchor.globalToLocal(globalPosition);
    setState(() => _menuChildren = children);
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted || !identical(_menuChildren, children)) return;
      if (controller.isOpen) {
        controller.close();
      }
      controller.open(position: position);
    });
  }

  @override
  Widget build(BuildContext context) {
    return MenuAnchor(
      style: widget.menuStyle,
      onClose: widget.onClose,
      clipBehavior: Clip.antiAlias,
      menuChildren: _menuChildren,
      builder: (context, controller, child) {
        return widget.builder(
          context,
          (position, children) =>
              _openMenu(context, controller, position, children),
        );
      },
    );
  }
}
