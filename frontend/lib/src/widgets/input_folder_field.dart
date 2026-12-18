import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

class InputFolderField extends StatefulWidget {
  const InputFolderField({required this.controller, super.key});

  final TextEditingController controller;

  @override
  State<InputFolderField> createState() => _InputFolderFieldState();
}

class _InputFolderFieldState extends State<InputFolderField> {
  static const _dialogsChannel = MethodChannel('neri/dialogs');

  bool _selecting = false;

  Future<void> _selectInputFolder() async {
    if (_selecting) return;
    HapticFeedback.lightImpact();
    setState(() => _selecting = true);
    try {
      final selected = await _dialogsChannel.invokeMethod<String>(
        'chooseDirectory',
        <String, String>{'initialDirectory': widget.controller.text.trim()},
      );
      if (!mounted || selected == null || selected.isEmpty) return;
      widget.controller
        ..text = selected
        ..selection = TextSelection.collapsed(offset: selected.length);
    } on PlatformException catch (error) {
      if (!mounted) return;
      final message = error.message?.isNotEmpty == true
          ? error.message!
          : '无法打开目录选择器';
      ScaffoldMessenger.maybeOf(
        context,
      )?.showSnackBar(SnackBar(content: Text(message)));
    } finally {
      if (mounted) setState(() => _selecting = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final buttonShape = RoundedRectangleBorder(
      borderRadius: BorderRadius.circular(12),
    );
    return TextField(
      controller: widget.controller,
      textInputAction: TextInputAction.done,
      autocorrect: false,
      enableSuggestions: false,
      style: theme.textTheme.bodyLarge,
      decoration: InputDecoration(
        labelText: '输入文件夹',
        hintText: '输入路径或选择文件夹',
        floatingLabelBehavior: FloatingLabelBehavior.always,
        prefixIcon: const Icon(Icons.folder_copy_outlined),
        suffixIconConstraints: const BoxConstraints(
          minWidth: 56,
          minHeight: 56,
        ),
        suffixIcon: Padding(
          padding: const EdgeInsets.all(4),
          child: IconButton.filledTonal(
            tooltip: '选择文件夹',
            onPressed: _selecting ? null : _selectInputFolder,
            style: IconButton.styleFrom(
              minimumSize: const Size.square(48),
              fixedSize: const Size.square(48),
              padding: EdgeInsets.zero,
              shape: buttonShape,
            ),
            icon: _selecting
                ? const SizedBox.square(
                    dimension: 20,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  )
                : const Icon(Icons.folder_open_rounded),
          ),
        ),
      ),
    );
  }
}
