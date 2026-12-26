part of 'species_validation_screen.dart';

class _ValidationPreparationCancelled implements Exception {}

class _ValidationWorkBudget {
  _ValidationWorkBudget(this.cancelled);
  final bool Function() cancelled;
  final Stopwatch watch = Stopwatch()..start();

  Future<void> checkpoint({bool force = false}) async {
    if (cancelled()) throw _ValidationPreparationCancelled();
    if (force || watch.elapsedMilliseconds >= 8) {
      await Future<void>.delayed(const Duration(milliseconds: 1));
      if (cancelled()) throw _ValidationPreparationCancelled();
      watch.reset();
    }
  }
}

class _ValidationPanel extends StatelessWidget {
  const _ValidationPanel({required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) {
    return Card.filled(
      margin: EdgeInsets.zero,
      color: Theme.of(context).colorScheme.surfaceContainerLow,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
      child: child,
    );
  }
}

class _BatchMenuItem extends StatelessWidget {
  const _BatchMenuItem({required this.label, required this.count});

  final String label;
  final int count;

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Text(label),
        const SizedBox(width: 10),
        Text(
          '$count',
          style: TextStyle(color: Theme.of(context).colorScheme.primary),
        ),
      ],
    );
  }
}

bool _isRejectedSpeciesName(String species) {
  final name = species.trim();
  return name == '噪声' ||
      name.toLowerCase() == 'unknown' ||
      RegExp(r'^簇\d+$').hasMatch(name) ||
      name.contains('拒识') ||
      name.startsWith('未知物种 #') ||
      name.startsWith('新模式候选 #');
}

typedef _BucketLabel = ({String key, String title, ValidationTargets targets});

class _SpeciesBucket {
  _SpeciesBucket({
    required this.key,
    required this.isValidated,
    required this.species,
    required this.items,
    required this.groups,
    this.targets = const ValidationTargets(),
  });

  factory _SpeciesBucket.empty() {
    return _SpeciesBucket(
      key: '',
      isValidated: false,
      species: '',
      items: const <DetectionItem>[],
      groups: const <_ValidationMediaGroup>[],
    );
  }

  final String key;
  final bool isValidated;
  final String species;
  final List<DetectionItem> items;
  final List<_ValidationMediaGroup> groups;
  final ValidationTargets targets;
  bool get needsManualReview => !isValidated && key.startsWith('0::mixed::');
  String get displayTitle => needsManualReview ? '$species（需人工校验）' : species;
  int? get clusterNumber => targets.clusters.firstOrNull;
  bool get isFalsePositive => key.contains('::fp::');
  bool get isAnnotationConflict =>
      key.endsWith('::annotation_review::conflict');
  bool get isAnnotationRisk => key.endsWith('::annotation_review::risk');
  bool get isAnnotationReview => isAnnotationConflict || isAnnotationRisk;
  String? get annotationReviewKind => isAnnotationConflict
      ? 'conflict'
      : isAnnotationRisk
      ? 'risk'
      : null;
  String? get clusterId => clusterNumber == null || key.contains('rejections::')
      ? null
      : key.split('::').last;

  late final int _sortPriority = _priority();
  late final String sortName = PinyinHelper.getPinyinE(
    species,
    separator: '',
  ).toLowerCase();

  int _priority() {
    if (isAnnotationConflict) return -2;
    if (isAnnotationRisk) return -1;
    if (isFalsePositive) return 3;
    if (isValidated) return 6;
    if (needsManualReview) return 1;
    final names = species
        .split(RegExp('[,，、]'))
        .map((name) => name.trim())
        .where(
          (name) =>
              name.isNotEmpty && name != '空' && name.toLowerCase() != 'empty',
        )
        .toList();
    if (names.isEmpty) return 5;
    final rejected = names.any(_isRejectedSpeciesName);
    final known = names.any(
      (name) =>
          !_isRejectedSpeciesName(name) &&
          !const {'未检测', '错误', '需人工校验'}.contains(name),
    );
    if (known) return rejected ? 1 : 0;
    if (clusterNumber != null) return 2;
    if (species.contains('噪声') ||
        species.contains('拒识（未成簇）') ||
        species.contains('拒识（噪声/证据不足）')) {
      return 3;
    }
    return 4;
  }

  static final RegExp _clusterNumberPattern = RegExp(r'簇(?:\s*#)?(\d+)');
  static final RegExp _clusterPrefixSplitter = RegExp('拒识簇 #|拒识（簇');

  static int compare(_SpeciesBucket a, _SpeciesBucket b) {
    final priority = a._sortPriority.compareTo(b._sortPriority);
    if (priority != 0) return priority;
    if (a._sortPriority == 2 && b._sortPriority == 2) {
      final groupCount = b.groups.length.compareTo(a.groups.length);
      if (groupCount != 0) return groupCount;
      final itemCount = b.items.length.compareTo(a.items.length);
      if (itemCount != 0) return itemCount;
    }
    final aNumbers = _clusterNumberPattern
        .allMatches(a.species)
        .map((m) => int.parse(m[1]!))
        .toList();
    final bNumbers = _clusterNumberPattern
        .allMatches(b.species)
        .map((m) => int.parse(m[1]!))
        .toList();
    if (aNumbers.isNotEmpty && bNumbers.isNotEmpty && a._sortPriority == 2) {
      for (var i = 0; i < aNumbers.length && i < bNumbers.length; i++) {
        final number = aNumbers[i].compareTo(bNumbers[i]);
        if (number != 0) return number;
      }
      final length = aNumbers.length.compareTo(bNumbers.length);
      if (length != 0) return length;
    }
    if (a.clusterNumber != null &&
        b.clusterNumber != null &&
        a.species.split(_clusterPrefixSplitter).first ==
            b.species.split(_clusterPrefixSplitter).first) {
      final cluster = a.clusterNumber!.compareTo(b.clusterNumber!);
      if (cluster != 0) return cluster;
    }
    final species = a.species.compareTo(b.species);
    if (species != 0) return species;
    if (a.isValidated != b.isValidated) return a.isValidated ? -1 : 1;
    return a.key.compareTo(b.key);
  }
}

class _ValidationMediaGroup {
  _ValidationMediaGroup(this.items)
    : signature = items.map((item) => item.path).join('\u001e');

  final List<DetectionItem> items;
  final String signature;
  // Kept per burst: two bursts with the same species can hit different clusters.
  List<_BucketLabel> rejections = const [];
}

// 新增 _ValidationFileRow 类
class _ValidationFileRow {
  const _ValidationFileRow({
    required this.item,
    required this.isGroupHeader,
    required this.groupExpanded,
    required this.group,
    required this.groupIndex,
    required this.visibleGroupIndex,
  });

  final DetectionItem item;
  final bool isGroupHeader;
  final bool groupExpanded;
  final _ValidationMediaGroup group;
  final int groupIndex;
  final int visibleGroupIndex;
}

class _ValidationGroupIndexEntry {
  const _ValidationGroupIndexEntry({
    required this.index,
    required this.group,
    required this.signature,
  });

  final int index;
  final _ValidationMediaGroup group;
  final String signature;
}

class _ValidationGroupContext {
  const _ValidationGroupContext({
    required this.index,
    required this.group,
    required this.signature,
    required this.expanded,
  });

  final int index;
  final _ValidationMediaGroup group;
  final String signature;
  final bool expanded;
}

class _SpeciesVote {
  int count = 0;
  int validatedCount = 0;
}

class _MediaTimestampCacheEntry {
  const _MediaTimestampCacheEntry({
    required this.cacheKey,
    required this.timestamp,
  });

  final String cacheKey;
  final DateTime? timestamp;
}

class _DetectionSummary {
  const _DetectionSummary({
    required this.species,
    required this.count,
    required this.type,
    required this.confidence,
  });

  final String species;
  final String count;
  final String type;
  final String confidence;
}

class _OtherSpeciesDraft {
  const _OtherSpeciesDraft({
    required this.speciesName,
    required this.speciesCount,
    required this.useBoxCount,
    required this.speciesType,
    required this.remark,
  });

  final String speciesName;
  final String speciesCount;
  final bool useBoxCount;
  final String speciesType;
  final String remark;
}

class _FavoritePhotoExportChoice {
  const _FavoritePhotoExportChoice({
    required this.exportPhotos,
    required this.remember,
  });

  final bool exportPhotos;
  final bool remember;
}

class _ExportScopeChoice {
  const _ExportScopeChoice({
    required this.inputPath,
    required this.perDirectory,
  });

  final String inputPath;
  final bool perDirectory;
}

class _ExportFormatChoice {
  const _ExportFormatChoice({required this.format, required this.remember});

  final String format;
  final bool remember;
}

class _EmptyPhotoDeleteChoice {
  const _EmptyPhotoDeleteChoice({
    required this.deletePhotos,
    required this.remember,
  });

  final bool deletePhotos;
  final bool remember;
}

class _RestoreDinoBoxDialog extends StatefulWidget {
  const _RestoreDinoBoxDialog({
    required this.review,
    required this.boxTitle,
    required this.bboxSummary,
    required this.reliableSpecies,
    required this.search,
  });

  final AnnotationReview? review;
  final String boxTitle;
  final String bboxSummary;
  final String? reliableSpecies;
  final SpeciesSearchIndex search;

  @override
  State<_RestoreDinoBoxDialog> createState() => _RestoreDinoBoxDialogState();
}

class _RestoreDinoBoxDialogState extends State<_RestoreDinoBoxDialog> {
  late final TextEditingController _speciesController;
  late final bool _requiresSpecies;
  late String _lastText;

  @override
  void initState() {
    super.initState();
    final reliable = widget.reliableSpecies?.trim() ?? '';
    _requiresSpecies = reliable.isEmpty;
    _lastText = reliable;
    _speciesController = TextEditingController(text: reliable);
    _speciesController.addListener(_onSpeciesChanged);
  }

  void _onSpeciesChanged() {
    if (_lastText == _speciesController.text) return;
    _lastText = _speciesController.text;
    if (mounted) setState(() {});
  }

  void _submit() {
    final value = widget.search.resolve(_speciesController.text);
    if (value == null || (_requiresSpecies && value.isEmpty)) return;
    Navigator.of(context).pop(value);
  }

  @override
  void dispose() {
    _speciesController.removeListener(_onSpeciesChanged);
    _speciesController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final resolved = widget.search.resolve(_speciesController.text);
    final canSubmit =
        resolved != null && (!_requiresSpecies || resolved.isNotEmpty);
    return AlertDialog(
      key: const ValueKey('dino-restore-box-dialog'),
      title: const Text('恢复此框为有效目标'),
      content: SizedBox(
        width: 420,
        child: RoundedScrollViewport.singleChild(
          radius: 12,
          padding: const EdgeInsets.symmetric(vertical: 6),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              if (widget.review != null) ...[
                AnnotationReviewBanner(review: widget.review),
                const SizedBox(height: 12),
              ],
              Text(
                widget.boxTitle,
                style: const TextStyle(fontWeight: FontWeight.w600),
              ),
              const SizedBox(height: 4),
              Text(
                '边界框：${widget.bboxSummary}',
                style: Theme.of(context).textTheme.bodySmall,
              ),
              const SizedBox(height: 12),
              SpeciesAutocomplete(
                fieldKey: const ValueKey('dino-restore-species-field'),
                index: widget.search,
                direction: OptionsViewOpenDirection.up,
                controller: _speciesController,
                autofocus: true,
                onSubmitted: (_) => _submit(),
                decoration: InputDecoration(
                  labelText: _requiresSpecies ? '物种名称（必填）' : '物种名称（可选，可修改）',
                  hintText: '输入物种名、拼音或首字母',
                  helperText: resolved == null
                      ? '请选择候选物种，或继续输入名称。'
                      : resolved != _speciesController.text.trim()
                      ? '将恢复为“$resolved”'
                      : _requiresSpecies
                      ? '支持首字母、全拼和简拼，例如 zyt、zhongya。'
                      : '已优先带入整图标注，可按需修改；清空则不指定物种。',
                  helperMaxLines: 3,
                  border: const OutlineInputBorder(),
                ),
              ),
            ],
          ),
        ),
      ),
      actions: [
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text('取消'),
        ),
        FilledButton(
          key: const ValueKey('dino-restore-confirm'),
          onPressed: canSubmit ? _submit : null,
          child: const Text('确认恢复'),
        ),
      ],
    );
  }
}

class _OtherSpeciesDialog extends StatefulWidget {
  const _OtherSpeciesDialog({
    this.boxOnly = false,
    this.autoCountLabel,
    required this.initialSpecies,
    required this.initialCount,
    required this.initialType,
    required this.initialRemark,
    required this.speciesTypes,
    required this.speciesUsageCounts,
    required this.speciesOptions,
  });

  final String initialSpecies;
  final bool boxOnly;
  final String? autoCountLabel;
  final String initialCount;
  final String initialType;
  final String initialRemark;
  final Map<String, String> speciesTypes;
  final Map<String, int> speciesUsageCounts;
  final List<String> speciesOptions;

  @override
  State<_OtherSpeciesDialog> createState() => _OtherSpeciesDialogState();
}

class _OtherSpeciesDialogState extends State<_OtherSpeciesDialog> {
  late final TextEditingController speciesController;
  late final TextEditingController countController;
  late final TextEditingController _autoCountController;
  final _countFocusNode = FocusNode();
  late bool _useBoxCount;
  String? _countError;
  late final TextEditingController typeController;
  late final TextEditingController remarkController;

  late final FocusNode _speciesFocusNode;

  List<String> _suggestions = [];
  late final _search = SpeciesSearchIndex([
    ...widget.speciesTypes.keys,
    ...widget.speciesOptions,
  ], usageCounts: widget.speciesUsageCounts);

  @override
  void initState() {
    super.initState();
    speciesController = TextEditingController(text: widget.initialSpecies);
    countController = TextEditingController(text: widget.initialCount);
    _autoCountController = TextEditingController(text: widget.autoCountLabel);
    _useBoxCount = widget.autoCountLabel != null;
    typeController = TextEditingController(text: widget.initialType);
    remarkController = TextEditingController(text: widget.initialRemark);

    _speciesFocusNode = FocusNode();

    speciesController.addListener(_onSpeciesChanged);
  }

  @override
  void dispose() {
    speciesController.removeListener(_onSpeciesChanged);
    speciesController.dispose();
    countController.dispose();
    _autoCountController.dispose();
    _countFocusNode.dispose();
    typeController.dispose();
    remarkController.dispose();
    _speciesFocusNode.dispose();
    super.dispose();
  }

  List<String> _getMatches(String input) =>
      input.trim().isEmpty ? const [] : _search.search(input, limit: 8);

  int get _activePart {
    final text = speciesController.text;
    final cursor = speciesController.selection.start;
    final end = cursor < 0 || cursor > text.length ? text.length : cursor;
    return RegExp(r'[,，]').allMatches(text.substring(0, end)).length;
  }

  void _onSpeciesChanged() {
    _countError = null;
    final text = speciesController.text;
    if (text.isEmpty) {
      setState(() => _suggestions = []);
      typeController.text = '';
      countController.text = '';
      return;
    }

    final parts = text.split(RegExp(r'[,，]'));
    final currentWord = parts[_activePart];

    setState(() {
      _suggestions = _getMatches(currentWord);
    });

    if (text.endsWith(',') || text.endsWith('，')) {
      bool changed = false;
      final resolvedParts = <String>[];

      for (int i = 0; i < parts.length - 1; i++) {
        final part = parts[i].trim();
        final matched = _search.resolve(part);
        if (matched != null && matched != part) {
          resolvedParts.add(matched);
          changed = true;
        } else {
          resolvedParts.add(part);
        }
      }

      if (changed) {
        final newText = '${resolvedParts.join(', ')}, ';
        if (newText.replaceAll(' ', '') != text.replaceAll(' ', '')) {
          speciesController.value = TextEditingValue(
            text: newText,
            selection: TextSelection.collapsed(offset: newText.length),
          );
          return;
        }
      }
    }

    final activeSpecies = <String>[];
    for (final part in parts) {
      final p = part.trim();
      if (p.isEmpty) continue;

      activeSpecies.add(_search.resolve(p) ?? p);
    }

    final validEntities = activeSpecies
        .where((e) => e != '空' && e != '未知鸟')
        .toList();

    if (validEntities.isNotEmpty) {
      final resolvedTypes = <String>[];
      for (final s in validEntities) {
        final type = widget.speciesTypes[s];
        resolvedTypes.add((type != null && type.isNotEmpty) ? type : '待补全');
      }
      final newTypeStr = resolvedTypes.join(',');
      if (typeController.text != newTypeStr) {
        typeController.text = newTypeStr;
      }
    } else {
      typeController.text = activeSpecies.isNotEmpty ? '待补全' : '';
    }

    if (validEntities.isNotEmpty) {
      final currentCounts = countController.text
          .split(',')
          .map((e) => e.trim())
          .where((e) => e.isNotEmpty)
          .toList();
      final newCounts = <String>[];

      for (int i = 0; i < validEntities.length; i++) {
        if (i < currentCounts.length) {
          final parsed = int.tryParse(currentCounts[i]);
          if (parsed != null && parsed > 0) {
            newCounts.add(currentCounts[i]);
          } else {
            newCounts.add('1');
          }
        } else {
          newCounts.add('1');
        }
      }

      final newCountStr = newCounts.join(',');
      if (countController.text != newCountStr) {
        countController.text = newCountStr;
      }
    } else {
      if (activeSpecies.contains('空')) {
        countController.text = '空';
      } else if (activeSpecies.contains('未知鸟')) {
        countController.text = '1';
      } else {
        countController.text = '';
      }
    }
  }

  void _onSuggestionTapped(String species) {
    final text = speciesController.text;
    final parts = text.split(RegExp(r'[,，]'));

    final index = _activePart;
    parts[index] = species;
    final newText = widget.boxOnly
        ? species
        : index == parts.length - 1
        ? '${parts.join(', ')}, '
        : parts.join(',');
    speciesController.value = TextEditingValue(
      text: newText,
      selection: TextSelection.collapsed(offset: newText.length),
    );
  }

  void _toggleCountMode() {
    setState(() {
      _countError = null;
      _useBoxCount = !_useBoxCount;
      if (!_useBoxCount) {
        _countFocusNode.requestFocus();
        countController.selection = TextSelection(
          baseOffset: 0,
          extentOffset: countController.text.length,
        );
      }
    });
  }

  void _submit() {
    final text = speciesController.text;
    final parts = text.split(RegExp(r'[,，]'));
    final finalSpeciesList = <String>[];

    var start = 0;
    for (final part in parts) {
      final p = part.trim();
      final offset = start + part.indexOf(p);
      start += part.length + 1;
      if (p.isEmpty) continue;
      final resolved = _search.resolve(p);
      if (resolved == null) {
        _speciesFocusNode.requestFocus();
        speciesController.selection = TextSelection(
          baseOffset: offset,
          extentOffset: offset + p.length,
        );
        setState(() => _suggestions = _getMatches(p));
        return;
      }
      finalSpeciesList.add(resolved);
    }

    if (_useBoxCount &&
        (finalSpeciesList.length != 1 ||
            _isRejectedSpeciesName(finalSpeciesList.single) ||
            finalSpeciesList.single == '空')) {
      setState(() => _countError = '自动计数需要一个明确物种。多物种请手动填写数量。');
      return;
    }

    Navigator.of(context).pop(
      _OtherSpeciesDraft(
        speciesName: finalSpeciesList.join(','),
        speciesCount: countController.text.trim(),
        useBoxCount: _useBoxCount,
        speciesType: typeController.text.trim(),
        remark: remarkController.text.trim(),
      ),
    );
  }

  KeyEventResult _handleKeyEvent(FocusNode node, KeyEvent event) {
    if (event is! KeyDownEvent) return KeyEventResult.ignored;

    if (event.logicalKey == LogicalKeyboardKey.enter ||
        event.logicalKey == LogicalKeyboardKey.numpadEnter) {
      if (HardwareKeyboard.instance.logicalKeysPressed.contains(
            LogicalKeyboardKey.shiftLeft,
          ) ||
          HardwareKeyboard.instance.logicalKeysPressed.contains(
            LogicalKeyboardKey.shiftRight,
          )) {
        return KeyEventResult.ignored;
      }

      if (_speciesFocusNode.hasFocus) {
        final text = speciesController.text;
        final parts = text.split(RegExp(r'[,，]'));
        final currentWord = parts[_activePart].trim();

        if (currentWord.isNotEmpty && _suggestions.isNotEmpty) {
          _onSuggestionTapped(_suggestions.first);
          _speciesFocusNode.requestFocus();
        } else {
          _submit();
        }
        return KeyEventResult.handled;
      } else {
        _submit();
        return KeyEventResult.handled;
      }
    }
    return KeyEventResult.ignored;
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Focus(
      onKeyEvent: _handleKeyEvent,
      child: AlertDialog(
        insetPadding: const EdgeInsets.all(16),
        title: NeriDialogTitle(
          icon: Icons.edit_note_rounded,
          title: widget.boxOnly ? '修改物种' : '其他标注',
        ),
        content: SizedBox(
          width: 380,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              TextField(
                controller: speciesController,
                focusNode: _speciesFocusNode,
                autofocus: true,
                inputFormatters: widget.boxOnly
                    ? [FilteringTextInputFormatter.deny(RegExp(r'[,，、;；]'))]
                    : null,
                decoration: InputDecoration(
                  labelText: widget.boxOnly ? '物种名称' : '物种名称（多种用逗号分隔）',
                  hintText: '输入物种名、拼音或首字母',
                ),
              ),

              AnimatedSize(
                duration: MediaQuery.disableAnimationsOf(context)
                    ? Duration.zero
                    : const Duration(milliseconds: 200),
                child: _suggestions.isEmpty
                    ? const SizedBox.shrink()
                    : Padding(
                        padding: const EdgeInsets.only(top: 10.0, bottom: 4.0),
                        child: Wrap(
                          spacing: 8.0,
                          runSpacing: 8.0,
                          children: _suggestions.take(8).map((species) {
                            return ActionChip(
                              label: Text(
                                species,
                                style: const TextStyle(fontSize: 13),
                              ),
                              visualDensity: VisualDensity.compact,
                              shape: RoundedRectangleBorder(
                                borderRadius: BorderRadius.circular(6),
                              ),
                              backgroundColor: scheme.surfaceContainerLow,
                              side: BorderSide(color: scheme.outlineVariant),
                              onPressed: () => _onSuggestionTapped(species),
                            );
                          }).toList(),
                        ),
                      ),
              ),
              if (!widget.boxOnly) ...[
                const SizedBox(height: 12),
                TextField(
                  key: const ValueKey('other-species-count'),
                  focusNode: _countFocusNode,
                  controller: _useBoxCount
                      ? _autoCountController
                      : countController,
                  readOnly: _useBoxCount,
                  onTap: _useBoxCount ? _toggleCountMode : null,
                  decoration: InputDecoration(
                    labelText: '物种数量',
                    errorText: _countError,
                    errorMaxLines: 2,
                    suffixIcon: widget.autoCountLabel == null
                        ? null
                        : IconButton(
                            tooltip: _useBoxCount
                                ? '手动填写数量'
                                : '恢复${widget.autoCountLabel}',
                            onPressed: _toggleCountMode,
                            icon: Icon(
                              _useBoxCount
                                  ? Icons.edit_outlined
                                  : Icons.restore_rounded,
                            ),
                          ),
                  ),
                ),
                const SizedBox(height: 12),
                TextField(
                  controller: typeController,
                  decoration: const InputDecoration(labelText: '物种类型'),
                ),
                const SizedBox(height: 12),
                TextField(
                  controller: remarkController,
                  minLines: 2,
                  maxLines: 3,
                  decoration: const InputDecoration(labelText: '备注'),
                ),
              ],
            ],
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(context).pop(),
            child: const Text('取消'),
          ),
          FilledButton(onPressed: _submit, child: const Text('确定')),
        ],
      ),
    );
  }
}
