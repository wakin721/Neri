part of 'species_validation_screen.dart';

// A photo track may span a burst. Video track numbers are local to a clip.
typedef _ReviewTarget = ({DetectionItem item, DetectionBox box});
typedef _ReviewKey = (String, String);

bool _protectedCategory(DetectionBox box) =>
    box.source == 'detector_category' ||
    primaryDinoCandidate(box)?['source'] == 'detector_category' ||
    const {
      '人员',
      '人',
      '工作人员',
      '车辆',
      'person',
      'people',
      'human',
      'vehicle',
    }.contains(box.species.trim().toLowerCase());

bool _unresolvedAnimal(DetectionBox box) =>
    !box.hasHumanLabel &&
    !_protectedCategory(box) &&
    (_isRejectedSpeciesName(box.species) || box.accepted == false);

_ReviewKey _reviewTargetKey(_ReviewTarget target) {
  final track = target.box.trackId?.trim() ?? '';
  final path = target.item.path;
  if (track.isEmpty) {
    return (
      path,
      target.box.observationId ?? 'box:${target.box.photoBoxNumber}',
    );
  }
  return (
    isVideoFileType(target.item.fileType) ? path : File(path).parent.path,
    track,
  );
}

class _ReviewScope {
  _ReviewScope(this.items);
  final List<DetectionItem> items;
  final Set<String> species = {};
  final List<_ReviewTarget> editable = [];
  final Set<_ReviewKey> rejected = {};
  bool hasProtected = false;
  bool hasAnimals = false;
  bool incomplete = false;

  bool get mixed =>
      (hasProtected && hasAnimals) ||
      (rejected.isNotEmpty && species.isNotEmpty);
  String? get suggested =>
      !incomplete && rejected.isNotEmpty && species.length == 1
      ? species.single
      : null;

  Iterable<_ReviewTarget> targets(String scope, DetectionBox? selected) {
    switch (scope) {
      case 'complete':
        return editable;
      case 'track':
        return editable.where(
          (t) =>
              !_protectedCategory(t.box) && t.box.trackId == selected?.trackId,
        );
      case 'animals':
        return editable.where((t) => !_protectedCategory(t.box));
      case 'rejected':
        return editable.where((t) => _unresolvedAnimal(t.box));
      default:
        return const [];
    }
  }
}

extension _ScopedValidation on SpeciesValidationScreenState {
  _ReviewScope _scopeFor(List<DetectionItem> files) {
    final scope = _ReviewScope(files);
    for (final file in files) {
      if (_isSkippedUnrecognizedVideo(file)) continue;
      if (file.detectionBoxes.isEmpty) {
        if (_groupItemBlocksCompletion(file)) scope.incomplete = true;
        continue;
      }
      final locked =
          _isItemValidated(file) ||
          file.validated == true ||
          _isManualDetection(file);
      final blocked =
          !locked &&
          (_groupItemBlocksCompletion(file) ||
              file.isCachedPreview ||
              file.isSequencePending);
      if (blocked) scope.incomplete = true;
      for (final box in file.detectionBoxes) {
        if (!_isCountableBox(box)) {
          if (!locked && !box.autoExcluded && !box.hasHumanLabel) {
            scope.incomplete = true;
          }
          continue;
        }
        final target = (item: file, box: box);
        final protected =
            box.falsePositiveProtected ||
            box.sequencePending == true ||
            box.labelSource == 'image_annotation' ||
            (box.feedbackStatus?.isNotEmpty == true &&
                box.feedbackStatus != 'unverified') ||
            box.species == '空';
        final canEdit = !blocked && !locked && !protected;
        if (_protectedCategory(box)) {
          scope.hasProtected = true;
        } else {
          scope.hasAnimals = true;
          if (_unresolvedAnimal(box)) {
            if (canEdit) scope.rejected.add(_reviewTargetKey(target));
          } else if (!_isFallbackSpecies(box.species) &&
              !_isRejectedSpeciesName(box.species)) {
            scope.species.add(box.species.trim());
          }
        }
        if (canEdit) {
          if (box.observationId?.trim().isNotEmpty != true) {
            scope.incomplete = true;
          }
          scope.editable.add(target);
        }
      }
    }
    return scope;
  }

  String _defaultScope(_ReviewScope scope) {
    if (scope.rejected.isNotEmpty && scope.mixed) return 'rejected';
    if (scope.hasProtected && scope.hasAnimals) return 'animals';
    return 'all';
  }

  Future<void> _selectQuickScope(String value, _ReviewScope selection) async {
    if (_marking || _interactionBlocked) return;
    final path = _selectedPath;
    if (value == 'all' && selection.hasProtected) {
      final allow = await showDialog<bool>(
        context: context,
        builder: (context) => AlertDialog(
          title: const Text('切换为全部检测框？'),
          content: const Text('接下来选择的物种也会覆盖人员和车辆。若要保留这些类别，请选“全部动物”或“仅拒识”。'),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(context, false),
              child: const Text('取消'),
            ),
            FilledButton(
              onPressed: () => Navigator.pop(context, true),
              child: const Text('使用全部检测框'),
            ),
          ],
        ),
      );
      if (!mounted || allow != true || path != _selectedPath) return;
    }
    _setState(() {
      if (value == 'track' || value == 'box') {
        _quickScope = value;
      } else {
        _resetPendingMark();
        if (value != 'deselect') {
          _useBoxCount = value != 'manual';
          _quickScope = value;
        }
      }
    });
  }

  Future<void> _pickScopedSpecies(
    _ReviewScope selection,
    String scope, {
    DetectionBox? selected,
  }) async {
    final path = _selectedPath;
    final name = selected == null
        ? selection.species.singleOrNull ?? ''
        : _feedbackSpecies(selected);
    _setState(() => _pauseVideoForDialog = true);
    _OtherSpeciesDraft? draft;
    try {
      draft = await showDialog<_OtherSpeciesDraft>(
        context: context,
        builder: (_) => _OtherSpeciesDialog(
          boxOnly: true,
          initialSpecies: name,
          initialCount: '1',
          initialType: widget.speciesTypes[name] ?? '',
          initialRemark: '',
          speciesOptions: _speciesOptionsForEdit(box: selected),
          speciesTypes: _availableSpeciesTypes,
          speciesUsageCounts: _speciesUsageCounts(),
        ),
      );
    } finally {
      if (mounted) _setState(() => _pauseVideoForDialog = false);
    }
    if (!mounted || draft == null || path != _selectedPath) return;
    await _submitScope(selection, scope, draft.speciesName, selected: selected);
  }

  Future<void> _submitScope(
    _ReviewScope selection,
    String scope,
    String species, {
    DetectionBox? selected,
  }) async {
    if (_marking || _interactionBlocked) return;
    final root = widget.inputPath;
    final path = _selectedPath;
    final model = widget.classificationModelPath;
    final complete = scope == 'complete';
    if (species.trim().isEmpty ||
        _isRejectedSpeciesName(species) ||
        RegExp(r'[,，、;；\n]').hasMatch(species)) {
      _showSnackBar('请选择一个明确的物种');
      return;
    }
    if (scope == 'track' &&
        (selected == null ||
            selected.trackId?.trim().isNotEmpty != true ||
            selection.items.length != 1 ||
            !_isVideo(selection.items.single) ||
            !selection.editable.any(
              (t) => _sameDetectionBoxSelection(t.box, selected),
            ))) {
      _showSnackBar('所选轨迹已变化，请重新选框');
      return;
    }
    final targets = selection
        .targets(scope, selected)
        .map(_resolveReviewId)
        .toList();
    if (targets.isEmpty) {
      _showSnackBar('此范围没有可修改的目标，已标注框会保留');
      return;
    }
    if (targets.any((t) => t.box.observationId?.trim().isNotEmpty != true)) {
      _showSnackBar('检测框缺少唯一标识，请刷新后重试');
      return;
    }
    final multiple = _selectedPaths.length > 1;
    final previews = <_ReviewKey, _ReviewTarget>{};
    for (final t in targets) {
      if (complete && !_unresolvedAnimal(t.box)) continue;
      final key = _reviewTargetKey(t);
      final old = previews[key];
      if (old == null || _betterReviewCrop(t, old)) {
        previews[key] = t;
      }
    }
    final sameGroup = !multiple && complete;
    final canSkip = sameGroup && _skipSingleGroupConfirmation;
    final chosen = <_ReviewKey>{...previews.keys};
    var skip = false;
    if (!canSkip) {
      _setState(() => _pauseVideoForDialog = true);
      bool? ok;
      var review = false;
      try {
        ok = await showDialog<bool>(
          context: context,
          builder: (context) => _ScopeConfirmation(
            client: widget.apiClient,
            onLocate: (id) => _locateReviewId(id, root),
            scope: scope,
            species: species,
            targets: targets,
            previews: previews,
            chosen: chosen,
            onReview: complete || scope == 'rejected'
                ? () {
                    review = true;
                    Navigator.of(context).pop(false);
                  }
                : null,
            onSkip: sameGroup ? (value) => skip = value : null,
          ),
        );
      } finally {
        if (mounted) _setState(() => _pauseVideoForDialog = false);
      }
      if (!mounted) return;
      if (review &&
          root == widget.inputPath &&
          path == _selectedPath &&
          model == widget.classificationModelPath) {
        await _reviewManualTargets(
          targets.where(
            (target) =>
                _unresolvedAnimal(target.box) &&
                chosen.contains(_reviewTargetKey(target)),
          ),
        );
        return;
      }
      if (ok != true) return;
    }
    if (_marking ||
        _interactionBlocked ||
        path != _selectedPath ||
        root != widget.inputPath ||
        model != widget.classificationModelPath) {
      return;
    }
    final retained = scope == 'rejected'
        ? targets.where((t) => chosen.contains(_reviewTargetKey(t))).toList()
        : targets;
    await _commitReviewedBoxes(
      retained,
      scope: scope,
      species: species,
      targetCount: chosen.length,
      advancePast: complete ? selection.items : null,
      skipNext: sameGroup && skip,
    );
  }

  Future<bool> _commitReviewedBoxes(
    List<_ReviewTarget> targets, {
    required String scope,
    required String species,
    required int targetCount,
    List<String> emptyIds = const [],
    List<DetectionItem>? advancePast,
    bool skipNext = false,
    ValueChanged<String>? notify,
  }) async {
    final report = notify ?? _showSnackBar;
    if (_marking || _interactionBlocked || targets.isEmpty) return false;
    final root = widget.inputPath;
    final path = _selectedPath;
    final model = widget.classificationModelPath?.trim();
    final complete = scope == 'complete';
    final files = {for (final t in targets) t.item.path: t.item};
    final byId = {
      for (final t in targets) t.box.observationId?.trim() ?? '': t.box,
    };
    if (byId.containsKey('') ||
        byId.length != targets.length ||
        byId.length > 10000) {
      report(
        byId.length > 10000 ? '单次最多处理 10000 个框，请减少勾选的目标' : '检测框缺少唯一标识，请刷新后重试',
      );
      return false;
    }
    for (final file in files.values) {
      final current = _bucketCacheItemByPath[file.path];
      if (current == null ||
          !identical(current.detectionBoxes, file.detectionBoxes)) {
        report('校验期间检测结果已更新，请重新确认');
        return false;
      }
    }
    final op = 'cr:scope-${_newFeedbackOperationId()}';
    final next = advancePast != null
        ? _nextPathAfterBatch(_visibleItems(_currentBuckets()), advancePast)
        : null;
    _setMarking(true);
    try {
      final result = await widget.apiClient.reviewScopedBoxes(
        emptyIds: emptyIds,
        inputPath: root,
        classificationModelPath: model,
        feedbackOperationId: op,
        scope: scope,
        speciesName: species,
        boxes: byId,
      );
      if (!mounted || root != widget.inputPath) return false;
      if (result.count != byId.length) {
        report('保存返回的框数与所选数量不符，请重新打开审核窗口核对');
        _refreshAfterBoxEdit(files.keys);
        return false;
      }
      _setState(() {
        if (skipNext) _skipSingleGroupConfirmation = true;
        _recordMarkHistory(
          files.values,
          feedbackOperationId: op,
          feedbackModel: model,
          boxFeedback: true,
        );
        _resetPendingMark();
        if (complete && next != null && _selectedPath == path) {
          _selectedPath = next;
          _selectedPaths
            ..clear()
            ..add(next);
          _selectionAnchorPath = next;
          _setSelectedGroupFromPath(next);
        }
      });
      _publishBatchFeedback(result.items, result.paths);
      report(
        emptyIds.isNotEmpty
            ? '已赋标 ${byId.length - emptyIds.length} 框，标空 ${emptyIds.length} 框，可整批撤销'
            : complete
            ? '已补全为$species并确认 ${files.length} 个文件，可整批撤销'
            : scope == 'keep'
            ? '已保留 $targetCount 个目标的原识别（${files.length} 个文件，${byId.length} 个框），可整批撤销'
            : '已将 $targetCount 个目标标为$species（${files.length} 个文件，${byId.length} 个框），可整批撤销',
      );
      return true;
    } catch (error) {
      if (!mounted || root != widget.inputPath) return false;
      report('范围标注失败：$error');
      _refreshAfterBoxEdit(files.keys);
      return false;
    } finally {
      if (mounted) _setMarking(false);
    }
  }
}

class _ScopeConfirmation extends StatefulWidget {
  const _ScopeConfirmation({
    required this.client,
    required this.onLocate,
    required this.scope,
    required this.species,
    required this.targets,
    required this.previews,
    required this.chosen,
    this.onReview,
    this.onSkip,
  });
  final NeriApiClient client;
  final ValueChanged<String> onLocate;
  final String scope;
  final String species;
  final List<_ReviewTarget> targets;
  final Map<_ReviewKey, _ReviewTarget> previews;
  final Set<_ReviewKey> chosen;
  final VoidCallback? onReview;
  final ValueChanged<bool>? onSkip;

  @override
  State<_ScopeConfirmation> createState() => _ScopeConfirmationState();
}

class _ScopeConfirmationState extends State<_ScopeConfirmation> {
  bool skip = false;
  late final entries = widget.previews.entries.toList();
  final sizes = <_ReviewKey, int>{};
  final filesByTarget = <_ReviewKey, Set<String>>{};
  final _thumbnails = ReviewImageCache.thumbnails();
  final _contexts = ReviewImageCache.contexts();
  double _thumbnailSize = defaultReviewThumbnailSize;
  int _activeIndex = 0;
  String? videoNote;

  @override
  void dispose() {
    _thumbnails.dispose();
    _contexts.dispose();
    super.dispose();
  }

  @override
  void initState() {
    super.initState();
    final tracks = <String, Set<String>>{};
    final frames = <String, Map<int, Set<String>>>{};
    for (final t in widget.targets) {
      final key = _reviewTargetKey(t);
      final path = t.item.path;
      filesByTarget.putIfAbsent(key, () => {}).add(path);
      if (widget.scope != 'complete' || _unresolvedAnimal(t.box)) {
        sizes.update(key, (v) => v + 1, ifAbsent: () => 1);
      }
      final frame = t.box.frameIndex;
      final track = t.box.trackId;
      if (frame == null || track == null || _protectedCategory(t.box)) continue;
      tracks.putIfAbsent(path, () => {}).add(track);
      frames
          .putIfAbsent(path, () => {})
          .putIfAbsent(frame, () => {})
          .add(track);
    }
    if (tracks.length == 1) {
      final total = tracks.values.single.length;
      final peak = frames.values.single.values.fold<int>(
        0,
        (n, ids) => n > ids.length ? n : ids.length,
      );
      if (total > peak) {
        videoNote = '本次涉及 $total 条动物轨迹，同帧最多 $peak 个目标。轨迹可能重复，请核对个体数量。';
      }
    }
    if (entries.isEmpty) _activeIndex = -1;
  }

  Future<Uint8List> _thumbnailFor(String observationId) =>
      _thumbnails.load(observationId, widget.client.fetchReviewThumbnail);

  Future<Uint8List> _contextFor(String observationId) =>
      _contexts.load(observationId, widget.client.fetchReviewContext);

  void _retryThumbnail(String observationId) {
    setState(() => _thumbnails.evict(observationId));
  }

  void _retryContext(String observationId) {
    setState(() => _contexts.evict(observationId));
  }

  Future<void> _expandPreview(_ReviewTarget target, int total) {
    final video = isVideoFileType(target.item.fileType);
    return showReviewFrameDialog(
      context,
      title: '代表图 · ${target.item.filename}',
      subtitle: video ? '关联 $total 帧' : '关联 $total 张',
      load: () => widget.client.fetchReviewFrame(target.box.observationId!),
    );
  }

  @override
  Widget build(BuildContext context) {
    final canSelect = widget.scope == 'rejected';
    final complete = widget.scope == 'complete';
    final chosen = widget.chosen;
    final title = switch (widget.scope) {
      'complete' => '补全并确认整组',
      'animals' => '标注全部动物',
      'track' => '标注整条轨迹',
      _ => '仅标注拒识目标',
    };
    final action = widget.species == '空' ? '标为空' : '标为“${widget.species}”';
    final count = chosen.fold<int>(0, (n, k) => n + sizes[k]!);
    final files = (complete ? filesByTarget.keys : chosen)
        .expand((key) => filesByTarget[key]!)
        .toSet()
        .length;
    final summary =
        '$files 个文件中，将 ${chosen.length} 个${complete || canSelect ? "拒识" : ""}目标（$count 个框）$action。';
    final note = complete
        ? '其余 ${widget.targets.length - count} 个有效框按原类别确认，保留人员、车辆及已有人工标注。'
        : '保留人员、车辆和已有人工标注。可一次撤销。';
    final activeEntry = _activeIndex >= 0 && _activeIndex < entries.length
        ? entries[_activeIndex]
        : null;
    return BatchReviewLayout(
      dialogKey: const ValueKey('scope-confirmation-dialog'),
      title: title,
      subtitle: summary,
      subtitleTooltip: summary,
      closeTooltip: '关闭范围确认',
      controls: _buildControls(
        context,
        files: files,
        chosenCount: chosen.length,
        count: count,
        note: note,
        canSelect: canSelect,
      ),
      targets: _buildTargets(context, canSelect: canSelect),
      preview: activeEntry == null
          ? null
          : _buildPreview(context, activeEntry, canSelect: canSelect),
      footer: _buildFooter(context, complete: complete, empty: chosen.isEmpty),
    );
  }

  Widget _buildControls(
    BuildContext context, {
    required int files,
    required int chosenCount,
    required int count,
    required String note,
    required bool canSelect,
  }) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final secondaryStyle = theme.textTheme.bodySmall?.copyWith(
      color: colors.onSurfaceVariant,
    );
    final chosen = widget.chosen;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        BatchReviewControls(
          prefix: 'scope',
          showSelection: canSelect,
          thumbnailSize: _thumbnailSize,
          onSize: (size) => setState(() => _thumbnailSize = size),
          onAll: () => setState(() => chosen.addAll(widget.previews.keys)),
          onInvert: () => setState(() {
            for (final key in widget.previews.keys) {
              if (!chosen.remove(key)) chosen.add(key);
            }
          }),
          onClear: chosen.isEmpty ? null : () => setState(chosen.clear),
          selectedCount: count,
          description: '',
          badges: [
            ReviewChip(
              label: '$files 个文件 · $chosenCount 个目标',
              icon: Icons.folder_outlined,
            ),
          ],
        ),
        const SizedBox(height: 6),
        Text(
          [
            note,
            if (videoNote != null) videoNote!,
            if (canSelect && entries.length > 1) '点击缩略图可取消选中，同一轨迹的框一起处理。',
          ].join(' '),
          style: secondaryStyle,
        ),
      ],
    );
  }

  Widget _buildTargets(BuildContext context, {required bool canSelect}) {
    if (entries.isEmpty) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Text(
            '当前没有需要预览的目标。',
            textAlign: TextAlign.center,
            style: Theme.of(context).textTheme.bodyMedium?.copyWith(
              color: Theme.of(context).colorScheme.onSurfaceVariant,
            ),
          ),
        ),
      );
    }
    final colors = Theme.of(context).colorScheme;
    final decodeWidth =
        (_thumbnailSize * MediaQuery.devicePixelRatioOf(context))
            .round()
            .clamp(64, 360)
            .toInt();
    return GridView.builder(
      key: const ValueKey('scope-grid-scroll'),
      padding: const EdgeInsets.only(bottom: 6),
      gridDelegate: reviewGrid(_thumbnailSize),
      itemCount: entries.length,
      addAutomaticKeepAlives: false,
      itemBuilder: (context, index) {
        final entry = entries[index];
        final target = entry.value;
        final observationId = target.box.observationId!;
        final total = sizes[entry.key]!;
        final video = isVideoFileType(target.item.fileType);
        final selected = widget.chosen.contains(entry.key);
        final active = _activeIndex == index;
        final mediaLabel = video ? '视频 · $total 帧' : '照片 · $total 张';
        void expand() => unawaited(_expandPreview(target, total));
        void toggle() {
          if (!widget.chosen.remove(entry.key)) widget.chosen.add(entry.key);
        }

        final tile = ReviewTile(
          key: ValueKey('scope-target-$index'),
          active: active,
          selected: selected,
          onTap: () {
            if (canSelect) {
              setState(() {
                _activeIndex = index;
                toggle();
              });
            } else if (_activeIndex != index) {
              setState(() => _activeIndex = index);
            }
          },
          onCtrlTap: expand,
          onSecondaryTapUp: reviewLocationHandler(
            context,
            observationId,
            widget.onLocate,
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              SizedBox(
                height: reviewImageHeight(_thumbnailSize),
                child: Stack(
                  fit: StackFit.expand,
                  children: [
                    ColoredBox(
                      color: colors.surfaceContainerHighest,
                      child: ReviewImage(
                        key: ValueKey('scope-thumb-$index'),
                        future: _thumbnailFor(observationId),
                        decodeWidth: decodeWidth,
                        fit: BoxFit.contain,
                        onRetry: () => _retryThumbnail(observationId),
                        retryKey: ValueKey('scope-thumb-retry-$index'),
                      ),
                    ),
                    if (canSelect)
                      Positioned(
                        left: 0,
                        top: 0,
                        child: ReviewTileCheckbox(
                          checkboxKey: ValueKey('scope-checkbox-$index'),
                          label: '选择 ${target.item.filename}',
                          value: selected,
                          onChanged: (_) => setState(toggle),
                        ),
                      ),
                    Positioned(
                      right: 2,
                      top: 2,
                      child: IconButton.filledTonal(
                        key: ValueKey('scope-expand-$index'),
                        tooltip: '展开代表图',
                        visualDensity: VisualDensity.compact,
                        icon: const Icon(Icons.open_in_full_rounded, size: 15),
                        onPressed: expand,
                      ),
                    ),
                  ],
                ),
              ),
              Expanded(
                child: Padding(
                  padding: const EdgeInsets.fromLTRB(8, 4, 8, 6),
                  child: Column(
                    mainAxisAlignment: MainAxisAlignment.center,
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      Text(
                        mediaLabel,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: Theme.of(context).textTheme.labelMedium,
                      ),
                      const SizedBox(height: 2),
                      Tooltip(
                        message: target.item.path,
                        child: Text(
                          target.item.filename,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: Theme.of(context).textTheme.bodySmall,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ],
          ),
        );
        return Tooltip(
          message: '${target.item.filename} · Ctrl + 点击放大',
          child: tile,
        );
      },
    );
  }

  Widget _buildPreview(
    BuildContext context,
    MapEntry<_ReviewKey, _ReviewTarget> entry, {
    required bool canSelect,
  }) {
    final target = entry.value;
    final observationId = target.box.observationId!;
    final total = sizes[entry.key]!;
    final video = isVideoFileType(target.item.fileType);
    final selected = widget.chosen.contains(entry.key);
    final mediaLabel = video ? '视频 · $total 帧' : '照片 · $total 张';
    final track = target.box.trackId?.trim() ?? '';
    final stateLabel = canSelect ? (selected ? '已选入本次范围' : '已取消，不会修改') : null;
    final subtitle = '$mediaLabel · ${stateLabel ?? '当前预览'}';
    final screen = MediaQuery.sizeOf(context);
    final decodeWidth =
        (screen.width * MediaQuery.devicePixelRatioOf(context) * .5)
            .round()
            .clamp(320, 1400)
            .toInt();
    void expand() => unawaited(_expandPreview(target, total));
    return ReviewPreviewPane(
      key: const ValueKey('scope-preview-pane'),
      filename: target.item.filename,
      subtitle: subtitle,
      fileDetails: [
        mediaLabel,
        if (track.isNotEmpty) '轨迹 $track',
        target.item.path,
      ].join('\n\n'),
      isVideo: video,
      infoKey: const ValueKey('scope-file-info'),
      expandKey: const ValueKey('scope-preview-expand'),
      onSecondaryTapUp: reviewLocationHandler(
        context,
        observationId,
        widget.onLocate,
      ),
      onExpand: expand,
      photo: ReviewImage(
        key: ValueKey('scope-context-$observationId'),
        future: _contextFor(observationId),
        decodeWidth: decodeWidth,
        fit: BoxFit.contain,
        onRetry: () => _retryContext(observationId),
        retryKey: const ValueKey('scope-context-retry'),
      ),
      legendNote: stateLabel ?? (track.isEmpty ? '$total 个关联框' : '轨迹 $track'),
      detailsBuilder: (context, width, height, scale) => ReviewPreviewDetail(
        width: width,
        height: height,
        scale: scale,
        onExpand: expand,
        thumbnail: ReviewImage(
          key: ValueKey('scope-crop-$observationId'),
          future: _thumbnailFor(observationId),
          decodeWidth: 320,
          fit: BoxFit.contain,
          onRetry: () => _retryThumbnail(observationId),
          retryKey: const ValueKey('scope-crop-retry'),
        ),
        title: '代表图 · ${target.item.filename}',
        description: track.isEmpty
            ? target.item.path
            : '轨迹 $track · ${target.item.path}',
      ),
    );
  }

  Widget _buildFooter(
    BuildContext context, {
    required bool complete,
    required bool empty,
  }) {
    final colors = Theme.of(context).colorScheme;
    return Material(
      color: colors.surface,
      borderRadius: BorderRadius.circular(24),
      child: Padding(
        padding: const EdgeInsets.fromLTRB(14, 6, 14, 10),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            if (widget.onSkip != null)
              CheckboxListTile(
                value: skip,
                dense: true,
                contentPadding: EdgeInsets.zero,
                controlAffinity: ListTileControlAffinity.leading,
                title: const Text('本次校验中，单组补全不再询问'),
                onChanged: (value) {
                  setState(() => skip = value == true);
                  widget.onSkip!(skip);
                },
              ),
            Wrap(
              alignment: WrapAlignment.end,
              crossAxisAlignment: WrapCrossAlignment.center,
              spacing: 6,
              runSpacing: 4,
              children: [
                if (widget.onReview != null)
                  TextButton.icon(
                    key: const ValueKey('open-manual-review'),
                    onPressed: empty ? null : widget.onReview,
                    icon: const Icon(Icons.photo_library_outlined),
                    label: const Text('按轨迹审核'),
                  ),
                TextButton(
                  onPressed: () => Navigator.pop(context, false),
                  child: const Text('取消'),
                ),
                FilledButton(
                  key: const ValueKey('scope-confirm'),
                  onPressed: empty ? null : () => Navigator.pop(context, true),
                  child: Text(complete ? '确认并继续' : '确定'),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }
}
