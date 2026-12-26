import 'package:flutter/material.dart';

import '../utils/species_search.dart';

/// Search a single species while leaving the caller's text field and
/// explicit submit button in control of committing an annotation.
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
    this.direction = OptionsViewOpenDirection.down,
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
  final OptionsViewOpenDirection direction;

  @override
  State<SpeciesAutocomplete> createState() => _SpeciesAutocompleteState();
}

class _SpeciesAutocompleteState extends State<SpeciesAutocomplete> {
  final _focus = FocusNode();
  final _local = TextEditingController();

  @override
  void dispose() {
    _focus.dispose();
    _local.dispose();
    super.dispose();
  }

  Iterable<String> _options(TextEditingValue value) {
    final text = value.text.trim();
    if (!value.composing.isCollapsed) return const [];
    if (text.isEmpty) return widget.emptyQueryOptions;
    final matches = widget.index.search(text, limit: 16);
    return matches.isNotEmpty && matches.first == text ? const [] : matches;
  }

  @override
  Widget build(BuildContext context) {
    return RawAutocomplete<String>(
      textEditingController: widget.controller ?? _local,
      focusNode: widget.focusNode ?? _focus,
      optionsViewOpenDirection: widget.direction,
      optionsBuilder: _options,
      onSelected: widget.onChanged,
      fieldViewBuilder: (context, controller, focusNode, submit) => TextField(
        key: widget.fieldKey,
        controller: controller,
        focusNode: focusNode,
        autofocus: widget.autofocus,
        textInputAction: TextInputAction.done,
        decoration: widget.decoration,
        onChanged: widget.onChanged,
        onSubmitted: (value) {
          if (_options(controller.value).isNotEmpty) {
            submit();
          } else {
            widget.onSubmitted?.call(value);
          }
        },
      ),
      optionsViewBuilder: (context, select, options) {
        final values = options.toList(growable: false);
        final highlighted = AutocompleteHighlightedOption.of(context);
        return Align(
          alignment: widget.direction == OptionsViewOpenDirection.up
              ? Alignment.bottomLeft
              : Alignment.topLeft,
          child: Material(
            elevation: 5,
            clipBehavior: Clip.antiAlias,
            borderRadius: BorderRadius.circular(12),
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 400, maxHeight: 216),
              child: ListView.builder(
                padding: EdgeInsets.zero,
                shrinkWrap: true,
                itemCount: values.length,
                itemBuilder: (context, index) {
                  final name = values[index];
                  return ListTile(
                    key: ValueKey('species-option-$name'),
                    dense: true,
                    selected: index == highlighted,
                    selectedTileColor: Theme.of(
                      context,
                    ).colorScheme.secondaryContainer,
                    title: Text(name),
                    onTap: () => select(name),
                  );
                },
              ),
            ),
          ),
        );
      },
    );
  }
}
