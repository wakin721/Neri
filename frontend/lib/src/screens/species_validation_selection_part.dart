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
    final count = selectedItems.length;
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
      MenuItemButton(
        leadingIcon: const Icon(Icons.check_circle_rounded),
        onPressed: _marking
            ? null
            : () => unawaited(_markBatch(selectedItems, 'correct')),
        child: _BatchMenuItem(label: '批量标记为正确', count: count),
      ),
      MenuItemButton(
        leadingIcon: const Icon(Icons.edit_note_rounded),
        onPressed: _marking
            ? null
            : () => unawaited(_markOtherSpecies(itemsOverride: selectedItems)),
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

  bool _usesDinoClusterGrouping(_ValidationMediaGroup group) => group.items.any(
    (item) => _confidenceFilteredBoxes(
      item,
    ).any((box) => isDinoDecision(box) && _isRejectedSpeciesName(box.species)),
  );

  List<(String, String, int?)> _dinoItemBucketLabels(DetectionItem item) {
    final labels = <String, (String, String, int?)>{};
    final known = <String>{};
    for (final box in _confidenceFilteredBoxes(item)) {
      if (!_isRejectedSpeciesName(box.species)) {
        if (!_isFallbackSpecies(box.species)) known.add(box.species);
        continue;
      }
      final cluster = persistedRejectionCluster(item, box);
      final (String, String, int?) label;
      if (item.isSequencePending) {
        label = ('hdbscan::pending', '拒识（待聚类）', null);
      } else if (cluster == null) {
        label = ('hdbscan::unassigned', '拒识（未聚类）', null);
      } else if (cluster.isFailed) {
        label = ('hdbscan::failed', '拒识（聚类失败）', null);
      } else if (cluster.isClustered) {
        label = (
          'hdbscan::${cluster.id}',
          '拒识（簇${cluster.number}）',
          cluster.number,
        );
      } else {
        label = ('hdbscan::noise', '噪声', null);
      }
      labels[label.$1] = label;
    }
    if (known.isNotEmpty) {
      final names = known.toList()..sort();
      final name = names.join('、');
      labels[name] = (name, name, null);
    }
    if (labels.isEmpty) {
      final name = _primarySpeciesAfterConfidenceFilter(item);
      labels[name] = (name, name, null);
    }
    return labels.values.toList();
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
    final bucket = _bucketCache
        .where((b) => b.key == _selectedBucketKey)
        .firstOrNull;
    if (bucket == null ||
        !bucket.key.contains('hdbscan::') ||
        bucket.clusterId == null) {
      return _selectedObservationId;
    }
    final members = boxes
        .where(
          (box) =>
              _isRejectedSpeciesName(box.species) &&
              persistedRejectionCluster(item, box)?.id == bucket.clusterId,
        )
        .toList();
    if (members.any((box) => box.observationId == _selectedObservationId)) {
      return _selectedObservationId;
    }
    return members.firstOrNull?.observationId;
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

  List<_BucketLabel> _clusterBucketLabels(
    _ValidationMediaGroup group,
    String rawSpecies,
  ) {
    if (_usesDinoClusterGrouping(group)) {
      final labels = <String, (String, String, int?)>{};
      for (final item in group.items) {
        if (_isSkippedUnrecognizedVideo(item)) continue;
        for (final label in _dinoItemBucketLabels(item)) {
          if (widget.autoGroup && !label.$1.startsWith('hdbscan::')) {
            // A photo can contribute "人员" while another contributes
            // "人员、家羊". Canonicalize individual names before building
            // both the bucket identity and title.
            for (final name in _splitGroupSpeciesNames(label.$2)) {
              labels[name] = (name, name, null);
            }
          } else {
            labels[label.$1] = label;
          }
        }
      }
      // Without burst grouping, a Part-Zoom photo can still contain several targets.
      final mixedPartZoomPhoto =
          labels.length > 1 &&
          group.items.any(
            (item) => _confidenceFilteredBoxes(item).any(
              (box) =>
                  _isRejectedSpeciesName(box.species) &&
                  (persistedRejectionCluster(item, box)?.reviewUnit.isNotEmpty ??
                      false),
            ),
          );
      if (widget.autoGroup || mixedPartZoomPhoto) {
        if (labels.length > 1) {
          labels.removeWhere(
            (key, value) =>
                value.$2 == '空' || value.$2.toLowerCase() == 'empty',
          );
        }
        final ordered = labels.values.toList()
          ..sort((a, b) {
            final aKnown = !a.$1.startsWith('hdbscan::');
            final bKnown = !b.$1.startsWith('hdbscan::');
            if (aKnown != bKnown) return aKnown ? -1 : 1;
            if (a.$3 != null && b.$3 != null) {
              final number = a.$3!.compareTo(b.$3!);
              return number != 0 ? number : a.$1.compareTo(b.$1);
            }
            if ((a.$3 != null) != (b.$3 != null)) return a.$3 != null ? -1 : 1;
            return a.$2.compareTo(b.$2);
          });
        final ids = ordered.map((label) => label.$1).toList();
        final names = ordered
            .map((label) => label.$3 == null ? label.$2 : '簇${label.$3}')
            .toSet();
        final numbers = ordered
            .map((label) => label.$3)
            .whereType<int>()
            .toSet();
        return [
          (
            key: 'hdbscan::group::${jsonEncode(ids)}',
            title: names.join('、'),
            targets: ValidationTargets(
              species: {
                for (final label in ordered)
                  if (label.$3 == null) ..._splitGroupSpeciesNames(label.$2),
              },
              clusters: numbers,
            ),
          ),
        ];
      }
      return [
        for (final (key, title, number) in labels.values)
          (
            key: key,
            title: title,
            targets: number == null
                ? ValidationTargets(
                    species: _splitGroupSpeciesNames(title).toSet(),
                  )
                : ValidationTargets(clusters: {number}),
          ),
      ];
    }
    final names = _splitGroupSpeciesNames(rawSpecies).toSet().toList()..sort();
    if (!names.any(_isRejectedSpeciesName)) {
      final label = names.join('、');
      return [
        (
          key: label,
          title: label,
          targets: ValidationTargets(species: names.toSet()),
        ),
      ];
    }
    final known = names
        .where(
          (name) => !_isFallbackSpecies(name) && !_isRejectedSpeciesName(name),
        )
        .toList();
    final clusters = <String, RejectionCluster>{};
    var unassigned = false;
    var noise = false;
    for (final item in group.items) {
      if (!_splitGroupSpeciesNames(
        _primarySpeciesAfterConfidenceFilter(item),
      ).any(_isRejectedSpeciesName)) {
        continue;
      }
      final boxes = _confidenceFilteredBoxes(
        item,
      ).where((box) => _isRejectedSpeciesName(box.species)).toList();
      if (boxes.isEmpty) unassigned = true;
      for (final box in boxes) {
        final cluster = _rejectionClusters[box.observationId];
        if (cluster == null) {
          unassigned = true;
        } else if (cluster.isNoise) {
          noise = true;
        } else {
          clusters[cluster.id] = cluster;
        }
      }
    }
    final prefix = known.isEmpty ? '' : '${known.join('、')}、';
    return [
      for (final cluster in clusters.values)
        (
          key: '${known.join('、')}::${cluster.id}',
          title: '$prefix拒识簇 #${cluster.number}',
          targets: ValidationTargets(
            species: known.toSet(),
            clusters: {cluster.number},
          ),
        ),
      if (noise)
        (
          key: '${known.join('、')}::noise',
          title: '${prefix}噪声',
          targets: ValidationTargets(species: {...known, '噪声'}),
        ),
      if (unassigned || (clusters.isEmpty && !noise))
        (
          key: '${known.join('、')}::unassigned',
          title: '$prefix${_clusterLookupFailed ? '拒识（簇信息未加载）' : '拒识（未分簇）'}',
          targets: ValidationTargets(species: known.toSet()),
        ),
    ];
  }

  String _reviewKey(DetectionItem item, DetectionBox box) =>
      'fp::${File(item.path).parent.path}::${box.falsePositive['rule_id']}';

  Iterable<_BucketLabel> _withReviewLabels(
    _ValidationMediaGroup group,
    List<_BucketLabel> ordinary,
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
    for (final label in ordinary) {
      if (seen.isNotEmpty && label.title == '空') continue;
      yield label;
    }
  }

  List<_SpeciesBucket> _buildBuckets(List<_ValidationMediaGroup> groups) {
    final map = <String, _SpeciesBucket>{};

    for (final group in groups) {
      final species = widget.autoGroup
          ? _groupSpeciesLabel(group)
          : _bucketSpeciesForItem(group.items.first);
      for (final label in _withReviewLabels(
        group,
        _clusterBucketLabels(group, species),
      )) {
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
                },
                clusters: {
                  for (final bucket in source) ...bucket.targets.clusters,
                },
              ),
      );
    });
  }
}
