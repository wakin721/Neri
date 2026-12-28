part of 'species_validation_screen.dart';

extension _SpeciesValidationSelection on SpeciesValidationScreenState {
  void _selectItem(DetectionItem item) {
    _setState(() {
      _selectedPath = item.path;
      _activeList = _ValidationListFocus.photos;
      _selectedPaths
        ..clear()
        ..add(item.path);
      _selectionAnchorPath = item.path;
      _setSelectedGroupFromItem(item);
      _resetPendingMark();
    });
    unawaited(widget.onLoadMetadata(item));
  }

  void _selectItemWithKeyboard(
    DetectionItem item,
    List<DetectionItem> visibleItems, {
    _ValidationFileRow? row,
  }) {
    final targetItem = row != null && row.isGroupHeader ? row.item : item;
    // Focus can change while a modifier is held, so the page may never have
    // received its key-down event. Read the current keyboard state on click.
    _selectionModifiers.synchronize(
      HardwareKeyboard.instance.logicalKeysPressed,
    );
    final rangeSelection = _selectionModifiers.rangeSelection;
    final toggleSelection = _selectionModifiers.toggleSelection;

    if (toggleSelection && !rangeSelection) {
      _toggleItemSelection(targetItem, row: row);
      return;
    }

    _setState(() {
      _selectedPath = targetItem.path;
      _activeList = _ValidationListFocus.photos;
      if (rangeSelection && _selectionAnchorPath != null) {
        _selectedPaths
          ..clear()
          ..addAll(_rangeSelectionPaths(visibleItems, targetItem.path));
      } else {
        _selectedPaths
          ..clear()
          ..add(targetItem.path);
        _selectionAnchorPath = targetItem.path;
      }
      if (row == null) {
        _setSelectedGroupFromItem(targetItem);
      } else {
        _setSelectedGroupFromRow(row);
      }
      _resetPendingMark();
    });
    unawaited(widget.onLoadMetadata(targetItem));
  }

  void _toggleItemSelection(DetectionItem item, {_ValidationFileRow? row}) {
    final targetItem = row != null && row.isGroupHeader ? row.item : item;
    var activeItem = targetItem;
    _setState(() {
      _activeList = _ValidationListFocus.photos;
      if (_selectedPaths.contains(targetItem.path) &&
          _selectedPaths.length > 1) {
        _selectedPaths.remove(targetItem.path);
        activeItem = _itemByPath(_selectedPaths.last)!;
      } else {
        _selectedPaths.add(targetItem.path);
      }
      _selectedPath = activeItem.path;
      _selectionAnchorPath = targetItem.path;
      _setSelectedGroupFromItem(activeItem);
      _resetPendingMark();
    });
    unawaited(widget.onLoadMetadata(activeItem));
  }

  Iterable<String> _rangeSelectionPaths(
    List<DetectionItem> visibleItems,
    String targetPath,
  ) sync* {
    final anchorIndex = visibleItems.indexWhere(
      (item) => item.path == _selectionAnchorPath,
    );
    final targetIndex = visibleItems.indexWhere(
      (item) => item.path == targetPath,
    );
    if (anchorIndex < 0 || targetIndex < 0) {
      yield targetPath;
      return;
    }
    final start = anchorIndex < targetIndex ? anchorIndex : targetIndex;
    final end = anchorIndex < targetIndex ? targetIndex : anchorIndex;
    for (var index = start; index <= end; index++) {
      yield visibleItems[index].path;
    }
  }

  List<DetectionItem> _selectedItemsIn(List<DetectionItem> visibleItems) {
    final selected = visibleItems
        .where((item) => _selectedPaths.contains(item.path))
        .toList();
    if (selected.isNotEmpty) return selected;
    final fallback = _selectedItem(visibleItems);
    return <DetectionItem>[fallback];
  }

  List<DetectionItem> _groupAwareSelectedItems(
    _ValidationFileRow row,
    List<DetectionItem> visibleItems,
  ) {
    if (row.isGroupHeader && row.groupExpanded) {
      return row.group.items;
    }

    final baseItems = _selectedPaths.contains(row.item.path)
        ? _selectedItemsIn(visibleItems)
        : <DetectionItem>[row.item];
    if (row.isGroupHeader || _useCollapsedGroups) {
      return _expandCollapsedGroupTargets(baseItems);
    }
    return baseItems;
  }

  void _prepareBatchContextMenu(_ValidationFileRow row) {
    if (row.isGroupHeader) {
      final groupHasSelection = row.group.items.any(
        (item) => _selectedPaths.contains(item.path),
      );
      final activeItemInGroup =
          _selectedPath != null &&
          row.group.items.any((item) => item.path == _selectedPath);
      DetectionItem? itemToLoad;
      _setState(() {
        _activeList = _ValidationListFocus.photos;
        _setSelectedGroupFromRow(row);
        if (!groupHasSelection) {
          _selectedPaths
            ..clear()
            ..add(row.item.path);
          _selectionAnchorPath = row.item.path;
        }
        if (!activeItemInGroup) {
          _selectedPath = row.item.path;
          itemToLoad = row.item;
        }
        _resetPendingMark();
      });
      if (itemToLoad != null) {
        unawaited(widget.onLoadMetadata(itemToLoad!));
      }
      return;
    }

    if (!_selectedPaths.contains(row.item.path)) {
      _selectItem(row.item);
      return;
    }

    _setState(() {
      _activeList = _ValidationListFocus.photos;
      _setSelectedGroupFromRow(row);
    });
  }

  List<Widget> _buildBatchMenuChildren(
    _ValidationFileRow row,
    List<DetectionItem> visibleItems,
  ) {
    final selectedItems = _groupAwareSelectedItems(row, visibleItems);
    final groupContext = _groupContextForItem(row.item);
    _ValidationGroupContext? groupToggleContext;
    if (_useCollapsedGroups &&
        groupContext != null &&
        groupContext.group.items.length > 1) {
      groupToggleContext = groupContext;
    }
    return [
      if (groupToggleContext != null) ...[
        MenuItemButton(
          leadingIcon: Icon(
            groupToggleContext.expanded
                ? Icons.expand_less_rounded
                : Icons.expand_more_rounded,
          ),
          onPressed: () => _toggleGroupExpansion(groupToggleContext!),
          child: Text(groupToggleContext.expanded ? '折叠分组' : '展开分组'),
        ),
        _validationMenuDivider,
      ],
      ..._fileBatchActions(selectedItems),
    ];
  }

  List<Widget> _fileBatchActions(
    List<DetectionItem> selectedItems, {
    List<DetectionItem>? correctItems,
    int skippedCorrect = 0,
  }) {
    final count = selectedItems.length;
    final correct = correctItems ?? selectedItems;
    return [
      MenuItemButton(
        leadingIcon: const Icon(Icons.check_circle_rounded),
        onPressed: _marking
            ? null
            : () => unawaited(
                _markBatch(correct, 'correct', skippedCorrect: skippedCorrect),
              ),
        child: _BatchMenuItem(label: '批量标记为正确', count: correct.length),
      ),
      if (selectedItems.isNotEmpty) ...[
        MenuItemButton(
          leadingIcon: const Icon(Icons.edit_note_rounded),
          onPressed: _marking
              ? null
              : () =>
                    unawaited(_markOtherSpecies(itemsOverride: selectedItems)),
          child: _BatchMenuItem(label: '批量标记为其他', count: count),
        ),
        MenuItemButton(
          leadingIcon: const Icon(Icons.hide_image_rounded),
          onPressed: _marking
              ? null
              : () => unawaited(_markBatch(selectedItems, 'empty')),
          child: _BatchMenuItem(label: '批量标记为空', count: count),
        ),
        _validationMenuDivider,
        MenuItemButton(
          leadingIcon: const Icon(Icons.auto_fix_high_rounded),
          onPressed: _marking
              ? null
              : () => unawaited(_redetectBatch(selectedItems)),
          child: _BatchMenuItem(label: '批量重新检测', count: count),
        ),
      ],
    ];
  }

  IconData _fileIcon(DetectionItem item) {
    return _isImage(item) ? Icons.image_rounded : Icons.movie_rounded;
  }

  bool _isImage(DetectionItem item) {
    return isImageFileType(item.fileType);
  }

  bool _isFavoritePhoto(DetectionItem item) {
    return (_isImage(item) || _isVideo(item)) &&
        widget.favoritePhotoPaths.any((path) => path.trim() == item.path);
  }

  Future<void> _toggleFavoritePhoto(DetectionItem item) async {
    if (!_isImage(item) && !_isVideo(item)) return;

    final favorites = <String>[];
    final seen = <String>{};
    for (final path in widget.favoritePhotoPaths) {
      final trimmed = path.trim();
      if (trimmed.isEmpty || !seen.add(trimmed)) continue;
      favorites.add(trimmed);
    }

    final isFavorite = favorites.remove(item.path);
    if (!isFavorite) {
      favorites.add(item.path);
    }

    try {
      await widget.onFavoritePhotoPathsChanged(favorites);
      if (!mounted) return;
      final mediaLabel = _isVideo(item) ? '视频' : '照片';
      _showSnackBar(isFavorite ? '已取消收藏$mediaLabel' : '已收藏$mediaLabel');
    } catch (error) {
      if (!mounted) return;
      _showSnackBar('更新收藏失败：$error');
    }
  }

  DetectionItem _selectedItem(List<DetectionItem> visibleItems) {
    if (visibleItems.isEmpty) {
      if (widget.items.isEmpty) {
        throw StateError('No validation item is available.');
      }
      return widget.items.first;
    }
    return visibleItems.firstWhere(
      (item) => item.path == _selectedPath,
      orElse: () => visibleItems.first,
    );
  }

  List<DetectionItem> _visibleItems(List<_SpeciesBucket> buckets) {
    if (buckets.isEmpty) return const [];
    if (_selectedBucketKey == null) return widget.items;
    final bucket = _selectedBucketFrom(buckets);
    if (!_useCollapsedGroups) return bucket.items;

    final visibleItems = <DetectionItem>[];
    for (final group in bucket.groups) {
      if (group.items.isEmpty) continue;
      final signature = _groupSignature(group);
      if (_expandedGroupSignatures.contains(signature)) {
        visibleItems.addAll(group.items);
      } else {
        visibleItems.add(_preferredGroupItem(group));
      }
    }
    return visibleItems;
  }

  _SpeciesBucket _selectedBucketFrom(List<_SpeciesBucket> buckets) {
    return buckets.firstWhere(
      (bucket) => bucket.key == _selectedBucketKey,
      orElse: () => buckets.isEmpty ? _SpeciesBucket.empty() : buckets.first,
    );
  }

  _ValidationGroupIndexEntry? _groupIndexEntryForPath(
    String? path, {
    List<_SpeciesBucket>? buckets,
  }) {
    if (path == null) return null;
    if (buckets == null ||
        identical(buckets, _bucketCache) ||
        identical(buckets, _viewBuckets)) {
      return _bucketCacheGroupByPath[path];
    }
    for (final bucket in buckets) {
      for (var index = 0; index < bucket.groups.length; index++) {
        final group = bucket.groups[index];
        final signature = _groupSignature(group);
        for (final item in group.items) {
          if (item.path == path) {
            return _ValidationGroupIndexEntry(
              index: _globalGroupIndexForSignature(signature, fallback: index),
              group: group,
              signature: signature,
            );
          }
        }
      }
    }
    return null;
  }

  _ValidationGroupContext? _groupContextForItem(
    DetectionItem item, {
    List<_SpeciesBucket>? buckets,
  }) {
    if (!widget.autoGroup) return null;
    final entry = _groupIndexEntryForPath(
      item.path,
      buckets: buckets ?? _currentBuckets(),
    );
    if (entry == null) return null;
    return _ValidationGroupContext(
      index: entry.index,
      group: entry.group,
      signature: entry.signature,
      expanded: _expandedGroupSignatures.contains(entry.signature),
    );
  }

  bool _isCollapsedGroupRow(
    DetectionItem item,
    _ValidationGroupContext? groupContext,
  ) {
    return _useCollapsedGroups &&
        groupContext != null &&
        !groupContext.expanded &&
        groupContext.group.items.length > 1 &&
        groupContext.group.items.any(
          (candidate) => candidate.path == item.path,
        );
  }

  List<DetectionItem> _expandCollapsedGroupTargets(
    Iterable<DetectionItem> items,
  ) {
    if (!_useCollapsedGroups) return items.toList();
    final selectedByPath = <String, DetectionItem>{};
    for (final item in items) {
      final groupContext = _groupContextForItem(item);
      final useWholeGroup = _isCollapsedGroupRow(item, groupContext);
      final targets = useWholeGroup && groupContext != null
          ? groupContext.group.items
          : <DetectionItem>[item];
      for (final target in targets) {
        selectedByPath[target.path] = target;
      }
    }
    return selectedByPath.values.toList();
  }

  List<DetectionItem> _selectedActionTargets(DetectionItem item) {
    final visibleItems = _visibleItems(_currentBuckets());
    final baseItems = _selectedPaths.contains(item.path)
        ? _selectedItemsIn(visibleItems)
        : <DetectionItem>[item];
    return _expandCollapsedGroupTargets(baseItems);
  }

  String? _groupSignatureForPath(
    String? path, {
    List<_SpeciesBucket>? buckets,
  }) {
    if (!_useCollapsedGroups || path == null) return null;
    return _groupIndexEntryForPath(
      path,
      buckets: buckets ?? _currentBuckets(),
    )?.signature;
  }

  String? _trackedSelectionGroupSignature(String path) {
    if (!_useCollapsedGroups) return null;
    return _bucketCacheGroupByPath[path]?.signature;
  }

  void _setSelectedGroupFromPath(
    String? path, {
    List<_SpeciesBucket>? buckets,
  }) {
    _selectedGroupSignature = _groupSignatureForPath(path, buckets: buckets);
  }

  void _setSelectedGroupFromItem(DetectionItem item) {
    _setSelectedGroupFromPath(item.path);
  }

  void _setSelectedGroupFromRow(_ValidationFileRow row) {
    _selectedGroupSignature = _useCollapsedGroups ? row.group.signature : null;
  }

  void _toggleGroupExpansionForRow(_ValidationFileRow row) {
    if (!row.isGroupHeader) return;
    _toggleGroupExpansion(
      _ValidationGroupContext(
        index: row.groupIndex,
        group: row.group,
        signature: row.group.signature,
        expanded: row.groupExpanded,
      ),
    );
  }

  void _toggleGroupExpansion(_ValidationGroupContext groupContext) {
    DetectionItem? nextItemToLoad;
    final groupPaths = groupContext.group.items
        .map((item) => item.path)
        .toSet();
    final representative = _preferredGroupItem(groupContext.group);

    _setState(() {
      _clearBucketSelection();
      _invalidateValidationRows();
      if (groupContext.expanded) {
        _expandedGroupSignatures.remove(groupContext.signature);
        if (_selectedPath != null && groupPaths.contains(_selectedPath)) {
          _selectedPath = representative.path;
          _selectedPaths
            ..clear()
            ..add(representative.path);
          _selectionAnchorPath = representative.path;
          _selectedGroupSignature = groupContext.signature;
          nextItemToLoad = representative;
        }
      } else {
        _expandedGroupSignatures.add(groupContext.signature);
        _selectedPath = representative.path;
        _selectedGroupSignature = groupContext.signature;
        _selectedPaths
          ..clear()
          ..add(representative.path);
        _selectionAnchorPath = representative.path;
        nextItemToLoad = representative;
      }
      _activeList = _ValidationListFocus.photos;
      _resetPendingMark();
    });

    if (nextItemToLoad != null) {
      unawaited(widget.onLoadMetadata(nextItemToLoad!));
    }
  }

  String _rejectionGroupingSignature(
    DetectionItem item,
  ) => _confidenceFilteredBoxes(item)
      .where(isDinoDecision)
      .map((box) {
        final cluster = persistedRejectionCluster(item, box);
        return '${box.observationId}:${box.species}:${cluster?.id}:${cluster?.status}:${item.isSequencePending}';
      })
      .join('|');

  String? _clusterObservationForItem(
    DetectionItem item,
    List<DetectionBox> boxes,
  ) {
    if (_quickBox?.path == item.path) return _selectedObservationId;
    final bucket = _currentBuckets()
        .where((b) => b.key == _selectedBucketKey)
        .firstOrNull;
    if (bucket == null ||
        !bucket.key.contains('hdbscan::') ||
        bucket.clusterId == null) {
      return _selectedObservationId;
    }
    DetectionBox? firstMember;
    for (final box in boxes) {
      if (!_isRejectedSpeciesName(box.species)) continue;
      final cluster = persistedRejectionCluster(item, box);
      if (cluster == null || cluster.id != bucket.clusterId) {
        continue;
      }
      if (box.observationId == _selectedObservationId) {
        return _selectedObservationId;
      }
      firstMember ??= box;
    }
    return firstMember?.observationId;
  }

  List<_ValidationMediaGroup> _buildValidationGroups(
    List<DetectionItem> items,
  ) {
    if (widget.autoGroup) return _buildAutoGroups(items);
    _notifyAutoGroupInferredBurstSize(null);
    return [
      for (final item in _sortValidationItems(items))
        _ValidationMediaGroup(<DetectionItem>[item]),
    ];
  }

  _BucketLabel _rejectionLabel(DetectionItem item, DetectionBox? box) {
    final dino = box != null && isDinoDecision(box);
    final cluster = box == null
        ? null
        : dino
        ? persistedRejectionCluster(item, box)
        : _rejectionClusters[box.observationId];
    final prefix = dino ? 'hdbscan' : 'legacy';
    if (cluster != null &&
        cluster.isClustered &&
        !(dino && item.isSequencePending)) {
      return (
        key: '$prefix::${cluster.id}',
        title: dino ? '拒识（簇${cluster.number}）' : '拒识簇 #${cluster.number}',
        targets: ValidationTargets(clusters: {cluster.number}),
      );
    }
    final title = switch (cluster) {
      _ when dino && item.isSequencePending => '拒识（待聚类）',
      null when dino => '拒识（未聚类）',
      null => _clusterLookupFailed ? '拒识（簇信息未加载）' : '拒识（未分簇）',
      _ when dino && cluster.isFailed => '拒识（聚类失败）',
      _ => '噪声',
    };
    return (
      key: 'rejected::$title',
      title: title,
      targets: ValidationTargets(species: {title}),
    );
  }

  _BucketLabel _combinedRejections(List<_BucketLabel> labels) {
    if (labels.length == 1) return labels.single;
    return (
      key: 'rejections::${jsonEncode(labels.map((l) => l.key).toList())}',
      title: labels.map((l) => l.title).join('、'),
      targets: ValidationTargets(
        species: {for (final label in labels) ...label.targets.species},
        clusters: {for (final label in labels) ...label.targets.clusters},
      ),
    );
  }

  // One ordinary category per burst. Rejections remain independently
  // searchable without adding a second copy of the burst to the default list.
  _BucketLabel _categoryForGroup(
    _ValidationMediaGroup group,
    String rawSpecies,
  ) {
    final names = _splitGroupSpeciesNames(rawSpecies).toSet();
    final rejected = names.any(_isRejectedSpeciesName);
    final known =
        names
            .where(
              (name) =>
                  !_isFallbackSpecies(name) && !_isRejectedSpeciesName(name),
            )
            .toList()
          ..sort();
    group.rejections = const [];
    if (rejected) {
      final byKey = <String, _BucketLabel>{};
      for (final item in group.items) {
        if (_isSkippedUnrecognizedVideo(item)) continue;
        for (final box in _confidenceFilteredBoxes(item)) {
          if (!_isRejectedSpeciesName(box.species)) continue;
          final label = _rejectionLabel(item, box);
          byKey[label.key] = label;
        }
      }
      if (byKey.isEmpty) {
        final label = _rejectionLabel(group.items.first, null);
        byKey[label.key] = label;
      }
      group.rejections = byKey.values.toList()
        ..sort((a, b) {
          final x = a.targets.clusters.firstOrNull;
          final y = b.targets.clusters.firstOrNull;
          if (x != null && y != null && x != y) return x.compareTo(y);
          if ((x == null) != (y == null)) return x == null ? 1 : -1;
          return a.key.compareTo(b.key);
        });
      if (known.isEmpty) return _combinedRejections(group.rejections);
    }
    final sorted = rejected ? known : (names.toList()..sort());
    final title = sorted.join('、');
    final mixed =
        !_groupComplete(group) &&
        ((known.isNotEmpty &&
                (rejected || group.items.any(_hasHiddenRejection))) ||
            _hasAdditionalAnomalies(group));
    return (
      key: mixed ? 'mixed::$title' : title,
      title: title,
      targets: ValidationTargets(species: sorted.toSet()),
    );
  }

  String _reviewKey(DetectionItem item, DetectionBox box) =>
      'fp::${File(item.path).parent.path}::${box.falsePositive['rule_id']}';

  Iterable<_BucketLabel> _withReviewLabels(
    _ValidationMediaGroup group,
    _BucketLabel ordinary,
  ) sync* {
    final seenAnnotationKinds = <String>{};
    for (final item in group.items) {
      final review = annotationReviewFor(item);
      if (review == null || !seenAnnotationKinds.add(review.kindValue)) {
        continue;
      }
      yield (
        key: 'annotation_review::${review.kindValue}',
        title: review.label,
        targets: ValidationTargets(species: {review.label}),
      );
    }
    final seen = <String>{};
    for (final item in group.items) {
      for (final box in item.detectionBoxes) {
        if (!box.isSuspect) continue;
        final key = _reviewKey(item, box);
        if (!seen.add(key)) continue;
        final camera =
            File(
              item.path,
            ).parent.uri.pathSegments.where((s) => s.isNotEmpty).lastOrNull ??
            '';
        yield (
          key: key,
          title: '疑似固定误检 ${box.falsePositive['number']} · $camera',
          targets: const ValidationTargets(species: {'疑似固定误检'}),
        );
      }
    }
    if (seen.isEmpty || ordinary.title != '空') yield ordinary;
  }

  List<_SpeciesBucket> _buildBuckets(List<_ValidationMediaGroup> groups) {
    final map = <String, _SpeciesBucket>{};

    for (final group in groups) {
      final species = widget.autoGroup
          ? _primarySpeciesForGroup(group)
          : _bucketSpeciesForItem(group.items.first);
      final category = _categoryForGroup(group, species);
      _groupSpeciesLabelCache[group.signature] = _categoryTitle(category);
      for (final label in _withReviewLabels(group, category)) {
        final isValidated = _groupCompleteForBucket(group, label);
        final key = '${isValidated ? 1 : 0}::${label.key}';
        map.putIfAbsent(
          key,
          () => _SpeciesBucket(
            key: key,
            isValidated: isValidated,
            species: label.title,
            targets: label.targets,
            items: [],
            groups: [],
          ),
        );
        map[key]!
          ..items.addAll(group.items)
          ..groups.add(group);
      }
    }
    final buckets = map.values.toList()..sort(_SpeciesBucket.compare);
    return buckets;
  }

  // The dialog lives on a separate route and can open before the first scan
  // finishes. Publish the complete directory, independent of the active filter.
  void _publishAvailableTargets() {
    if (widget.onTargetsChanged == null) return;
    final loading =
        _preparing ||
        (widget.loading && widget.items.isEmpty && widget.inputPath.isNotEmpty);
    final source = loading ? null : _bucketCache;
    if (_reportedLoading == loading && identical(source, _reportedBuckets)) {
      return;
    }
    _reportedLoading = loading;
    _reportedBuckets = source;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted || !identical(source, _reportedBuckets)) return;
      widget.onTargetsChanged?.call(
        source == null
            ? null
            : ValidationTargets(
                species: {
                  for (final bucket in source) ...bucket.targets.species,
                  for (final group in _bucketCacheGroupBySignature.values)
                    for (final label in group.rejections)
                      ...label.targets.species,
                },
                clusters: {
                  for (final group in _bucketCacheGroupBySignature.values)
                    for (final label in group.rejections)
                      ...label.targets.clusters,
                },
              ),
      );
    });
  }
}
