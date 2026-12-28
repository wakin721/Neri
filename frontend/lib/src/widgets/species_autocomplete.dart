import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../utils/species_search.dart';

/// Shared picker for a species name or the active name in a comma-separated list.
class SpeciesAutocomplete extends StatefulWidget {
  const SpeciesAutocomplete({
    super.key,
    required this.index,
    this.controller,
    this.focusNode,
    required this.decoration,
    this.fieldKey,
    this.autofocus = false,
    this.onChanged,
    this.onSubmitted,
    this.emptyQueryOptions = const [],
    this.prefilledQuery,
    this.direction = OptionsViewOpenDirection.mostSpace,
    this.multiple = false,
    this.inputFormatters,
  });

  final SpeciesSearchIndex index;
  final TextEditingController? controller;
  final FocusNode? focusNode;
  final InputDecoration decoration;
  final Key? fieldKey;
  final bool autofocus;
  final ValueChanged<String>? onChanged;
  final ValueChanged<String>? onSubmitted;
  final List<String> emptyQueryOptions;

  /// Keep the quick choices accessible alongside an untouched default.
  final String? prefilledQuery;
  final OptionsViewOpenDirection direction;
  final bool multiple;
  final List<TextInputFormatter>? inputFormatters;

  @override
  State<SpeciesAutocomplete> createState() => _SpeciesAutocompleteState();
}

class _SpeciesAutocompleteState extends State<SpeciesAutocomplete> {
  final _focus = FocusNode();
  final _local = TextEditingController();
  final _word = TextEditingController();
  final _scroll = ScrollController(keepScrollOffset: false);
  (String, int)? _lastHighlight;
  TextEditingController get _field => widget.controller ?? _local;

  static final _separator = RegExp(r'[,，]');
  TextRange get _activeRange {
    final value = _field.value;
    final text = value.text;
    final cursor = value.selection.isValid
        ? value.selection.start
        : text.length;
    final start = text.substring(0, cursor).lastIndexOf(_separator) + 1;
    final end = text.indexOf(_separator, cursor);
    return TextRange(start: start, end: end < 0 ? text.length : end);
  }

  // RawAutocomplete should only replace the active word, including when
  // moving the caret between names without changing the surrounding text.
  void _syncWord() {
    if (!widget.multiple) return;
    final text = _field.value.composing.isCollapsed
        ? _activeRange.textInside(_field.text).trim()
        : '';
    if (_word.text != text) _word.text = text;
  }

  void _select(String name) {
    if (widget.multiple) {
      final range = _activeRange;
      final text = _field.text;
      final before = range.textBefore(text);
      final after = range.textAfter(text);
      final inserted = after.isEmpty ? '$name, ' : name;
      _field.value = TextEditingValue(
        text: '$before$inserted$after',
        selection: TextSelection.collapsed(
          offset: before.length + inserted.length,
        ),
      );
    }
    widget.onChanged?.call(_field.text);
  }

  @override
  void initState() {
    super.initState();
    _field.addListener(_syncWord);
    _syncWord();
  }

  @override
  void didUpdateWidget(SpeciesAutocomplete oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.controller != widget.controller ||
        oldWidget.multiple != widget.multiple) {
      (oldWidget.controller ?? _local).removeListener(_syncWord);
      _field.addListener(_syncWord);
      _syncWord();
    }
  }

  @override
  void dispose() {
    _field.removeListener(_syncWord);
    _word.dispose();
    _scroll.dispose();
    _focus.dispose();
    _local.dispose();
    super.dispose();
  }

  Iterable<String> _options(TextEditingValue value) {
    final text = value.text.trim();
    if (!value.composing.isCollapsed) return const [];
    if (text.isEmpty) return widget.emptyQueryOptions;
    if (text == widget.prefilledQuery && widget.emptyQueryOptions.isNotEmpty) {
      return {text, ...widget.emptyQueryOptions};
    }
    final matches = widget.index.search(text, limit: 16);
    return matches.isNotEmpty && matches.first == text ? const [] : matches;
  }

  // Match RawAutocomplete's mostSpace placement, including the keyboard.
  bool _opensUp() {
    if (widget.direction != OptionsViewOpenDirection.mostSpace) {
      return widget.direction == OptionsViewOpenDirection.up;
    }
    final field = context.findRenderObject() as RenderBox;
    final overlay = Overlay.of(context).context.findRenderObject() as RenderBox;
    final media = MediaQuery.of(context);
    final bounds = media.padding.deflateRect(
      media.viewInsets.deflateRect(Offset.zero & overlay.size),
    );
    return field
            .localToGlobal(field.size.center(Offset.zero), ancestor: overlay)
            .dy >
        bounds.center.dy;
  }

  void _revealHighlight(int index, double height) {
    final current = (widget.multiple ? _word.text : _field.text, index);
    if (_lastHighlight == current && _scroll.hasClients) return;
    _lastHighlight = current;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted || !_scroll.hasClients || _lastHighlight != current) return;
      final view = _scroll.position;
      final start = index * height;
      final end = start + height;
      if (start < view.pixels || end > view.pixels + view.viewportDimension) {
        final offset = start < view.pixels
            ? start
            : end - view.viewportDimension;
        _scroll.jumpTo(offset.clamp(0.0, view.maxScrollExtent));
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    return RawAutocomplete<String>(
      textEditingController: widget.multiple ? _word : _field,
      focusNode: widget.focusNode ?? _focus,
      optionsViewOpenDirection: widget.direction,
      optionsBuilder: _options,
      onSelected: _select,
      fieldViewBuilder: (context, controller, focusNode, submit) => Focus(
        canRequestFocus: false,
        onKeyEvent: (node, event) {
          if (event is KeyUpEvent ||
              !_field.value.composing.isCollapsed ||
              HardwareKeyboard.instance.isControlPressed ||
              HardwareKeyboard.instance.isMetaPressed) {
            return KeyEventResult.ignored;
          }
          final key = event.logicalKey;
          if (key != LogicalKeyboardKey.arrowUp &&
              key != LogicalKeyboardKey.arrowDown) {
            return KeyEventResult.ignored;
          }
          if (!_opensUp() || _options(controller.value).isEmpty) {
            return KeyEventResult.ignored;
          }
          if (key == LogicalKeyboardKey.arrowUp) {
            Actions.maybeInvoke(
              node.context!,
              const AutocompleteNextOptionIntent(),
            );
          } else {
            Actions.maybeInvoke(
              node.context!,
              const AutocompletePreviousOptionIntent(),
            );
          }
          return KeyEventResult.handled;
        },
        child: TextField(
          key: widget.fieldKey,
          controller: _field,
          inputFormatters: widget.inputFormatters,
          focusNode: focusNode,
          autofocus: widget.autofocus,
          textInputAction: TextInputAction.done,
          decoration: widget.decoration,
          onChanged: widget.onChanged,
          onSubmitted: (value) {
            if (!_field.value.composing.isCollapsed) return;
            if (_options(controller.value).isNotEmpty) {
              submit();
            } else {
              widget.onSubmitted?.call(value);
            }
          },
        ),
      ),
      optionsViewBuilder: (context, select, options) {
        final values = options.toList(growable: false);
        final highlighted = AutocompleteHighlightedOption.of(context);
        final height = 26 + MediaQuery.textScalerOf(context).scale(14);
        _revealHighlight(highlighted, height);
        return Material(
          elevation: 5,
          clipBehavior: Clip.antiAlias,
          borderRadius: BorderRadius.circular(12),
          child: ConstrainedBox(
            constraints: BoxConstraints(maxWidth: 400, maxHeight: height * 5),
            child: ListView.builder(
              controller: _scroll,
              itemExtent: height,
              reverse: _opensUp(),
              primary: false,
              padding: EdgeInsets.zero,
              shrinkWrap: true,
              itemCount: values.length,
              itemBuilder: (context, index) {
                final name = values[index];
                final type = widget.index.typeOf(name);
                return ListTile(
                  key: ValueKey('species-option-$name'),
                  dense: true,
                  selected: index == highlighted,
                  selectedTileColor: Theme.of(
                    context,
                  ).colorScheme.secondaryContainer,
                  title: Text(
                    name,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                  ),
                  trailing: type.isEmpty
                      ? null
                      : ConstrainedBox(
                          constraints: const BoxConstraints(maxWidth: 100),
                          child: Text(
                            type,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: Theme.of(context).textTheme.bodySmall,
                          ),
                        ),
                  onTap: () => select(name),
                );
              },
            ),
          ),
        );
      },
    );
  }
}
