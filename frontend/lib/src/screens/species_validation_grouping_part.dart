part of 'species_validation_screen.dart';

extension _SpeciesValidationGrouping on SpeciesValidationScreenState {
  List<_SpeciesBucket> _matchingBuckets(
    List<_SpeciesBucket> source,
    ValidationGroupView view,
  ) {
    final status = view.status.validated;
    final species = view.targets.species;
    final clusters = view.targets.clusters;
    // With burst grouping disabled, a single image may occur in separate
    // species and cluster buckets. Intersect their groups, not whole buckets.
    final speciesGroups = species.isNotEmpty && clusters.isNotEmpty
        ? <_ValidationMediaGroup>{
            for (final bucket in source)
              if (bucket.targets.species.any(species.contains))
                ...bucket.groups,
          }
        : null;
    final result = <_SpeciesBucket>[];
    for (final bucket in source) {
      if (status != null && bucket.isValidated != status) continue;
      if (clusters.isNotEmpty &&
          !bucket.targets.clusters.any(clusters.contains)) {
        continue;
      }
      if (species.isEmpty || bucket.targets.species.any(species.contains)) {
        result.add(bucket);
      } else if (speciesGroups != null) {
        final groups = bucket.groups.where(speciesGroups.contains).toList();
        if (groups.isEmpty) continue;
        result.add(
          _SpeciesBucket(
            key: bucket.key,
            species: bucket.species,
            isValidated: bucket.isValidated,
            targets: bucket.targets,
            groups: groups,
            items: groups.expand((group) => group.items).toList(),
          ),
        );
      }
    }
    return result;
  }

  // Filter only the species list. The complete cache still owns membership,
  // burst boundaries, group indices, and incremental validation updates.
  List<_SpeciesBucket> _displayBuckets(List<_SpeciesBucket> source) {
    final view = widget.groupView;
    if (identical(_viewSource, source) && _cachedView == view) {
      return _viewBuckets;
    }
    _viewSource = source;
    _cachedView = view;
    if (view == defaultValidationGroupView) return _viewBuckets = source;
    final buckets = _matchingBuckets(source, view);
    if (view.order != SpeciesGroupOrder.standard) {
      buckets.sort((a, b) {
        final byOrder = switch (view.order) {
          SpeciesGroupOrder.mostFiles => b.items.length.compareTo(
            a.items.length,
          ),
          SpeciesGroupOrder.fewestFiles => a.items.length.compareTo(
            b.items.length,
          ),
          SpeciesGroupOrder.nameAscending => a.sortName.compareTo(b.sortName),
          SpeciesGroupOrder.nameDescending => b.sortName.compareTo(a.sortName),
          SpeciesGroupOrder.standard => 0,
        };
        return byOrder != 0 ? byOrder : _SpeciesBucket.compare(a, b);
      });
    }
    return _viewBuckets = buckets;
  }

  List<_SpeciesBucket> _currentBuckets() => _displayBuckets(_allBuckets());

  List<_SpeciesBucket> _allBuckets() {
    if (_preparing) return const [];
    final hasSameGroupingSettings =
        _bucketCacheAutoGroup == widget.autoGroup &&
        _bucketCacheVideoMode ==
            normalizeVideoProcessingMode(widget.videoMode) &&
        _bucketCacheAutoGroupDetectBurst == widget.autoGroupDetectBurst &&
        _bucketCacheBurstSize == widget.autoGroupBurstSize &&
        _bucketCacheGapSeconds == widget.autoGroupGapSeconds &&
        _bucketCacheConfidenceSignature == _confidenceSettingsSignature &&
        _bucketCacheMinFrameRatio == _minFrameRatio &&
        _bucketCacheRefreshVersion == widget.refreshVersion;

    if (hasSameGroupingSettings &&
        identical(_bucketCacheItemsIdentity, widget.items)) {
      if (!_hasCompletedDeferredGroup()) {
        return _bucketCache;
      }
    }

    if (hasSameGroupingSettings &&
        _tryAdoptValidationEchoWithoutGlobalSignatures()) {
      if (!_hasCompletedDeferredGroup()) {
        return _bucketCache;
      }
    }

    final timing = StartupTiming(logFileName: 'validation_timing.log');
    final pathSignature = _itemsPathSignature(widget.items);
    final groupingSignature = _itemsGroupingSignature(widget.items);
    final canReuseCache =
        _bucketCachePathSignature == pathSignature &&
        _bucketCacheGroupingSignature == groupingSignature &&
        hasSameGroupingSettings;

    if (canReuseCache) {
      _updateCachedBucketItems();
      if (!_hasCompletedDeferredGroup()) {
        return _bucketCache;
      }
    }

    final reason = _bucketCacheItemsIdentity == null
        ? 'initial'
        : !hasSameGroupingSettings
        ? 'settings_or_refresh'
        : _bucketCachePathSignature != pathSignature
        ? 'paths_or_order'
        : _hasCompletedDeferredGroup()
        ? 'deferred_group'
        : 'grouping_changed';
    final buckets = _rebuildBucketCache(pathSignature, groupingSignature);
    timing.mark('rebuild_sync items=${widget.items.length} reason=$reason');
    return buckets;
  }

  List<_SpeciesBucket> _rebuildBucketCache(
    String pathSignature,
    String groupingSignature,
  ) {
    _captureSelectionContextSnapshot();
    final expandedGroupPaths = _snapshotExpandedGroupPaths();
    final selectedGroupPaths = _snapshotSelectedGroupPaths();

    _bucketCacheAutoGroup = widget.autoGroup;
    _bucketCacheVideoMode = normalizeVideoProcessingMode(widget.videoMode);
    _bucketCacheAutoGroupDetectBurst = widget.autoGroupDetectBurst;
    _bucketCacheBurstSize = widget.autoGroupBurstSize;
    _bucketCacheGapSeconds = widget.autoGroupGapSeconds;
    _bucketCacheConfidenceSignature = _confidenceSettingsSignature;
    _bucketCacheMinFrameRatio = _minFrameRatio;
    _bucketCachePathSignature = pathSignature;
    _bucketCacheGroupingSignature = groupingSignature;
    _bucketCacheRefreshVersion = widget.refreshVersion;
    _bucketCacheItemsIdentity = widget.items;
    _groupSpeciesLabelCache.clear();
    final groups = _buildValidationGroups(widget.items);
    _rebuildGlobalGroupIndexes(groups);
    _bucketCache = _buildBuckets(groups);
    _rebuildBucketLookups();
    _pendingValidationEchoPaths.clear();
    _deferredGroupSpecies.clear();
    _restoreGroupUiStateAfterRegroup(
      expandedGroupPaths: expandedGroupPaths,
      selectedGroupPaths: selectedGroupPaths,
    );
    return _bucketCache;
  }

  void _rebuildGlobalGroupIndexes(List<_ValidationMediaGroup> groups) {
    _bucketCacheGroupCount = groups.length;
    _bucketCacheOrderedGroups = groups;
    _bucketCacheGroupIndexBySignature = <String, int>{
      for (var index = 0; index < groups.length; index++)
        _groupSignature(groups[index]): index,
    };
  }

  int _globalGroupIndexForSignature(String signature, {int fallback = 0}) {
    return _bucketCacheGroupIndexBySignature[signature] ?? fallback;
  }

  void _restoreGroupUiStateAfterRegroup({
    required List<Set<String>> expandedGroupPaths,
    required Set<String>? selectedGroupPaths,
  }) {
    final effectiveExpanded = expandedGroupPaths.isNotEmpty
        ? expandedGroupPaths
        : _preservedExpandedGroupPaths;
    final effectiveSelectedGroupPaths =
        selectedGroupPaths ?? _preservedSelectedGroupPaths;
    final nextExpandedSignatures = <String>{};
    if (effectiveExpanded.isNotEmpty) {
      for (final bucket in _bucketCache) {
        for (final group in bucket.groups) {
          final signature = _groupSignature(group);
          final overlapsExpandedGroup = effectiveExpanded.any(
            (previousPaths) =>
                group.items.any((item) => previousPaths.contains(item.path)),
          );
          if (overlapsExpandedGroup) {
            nextExpandedSignatures.add(signature);
          }
        }
      }
    }

    _expandedGroupSignatures
      ..clear()
      ..addAll(nextExpandedSignatures);
    _reconcileBucketAndSelection(
      selectedGroupPaths: effectiveSelectedGroupPaths,
    );
    _preservedExpandedGroupPaths = const <Set<String>>[];
    _preservedSelectedGroupPaths = null;
  }

  List<Set<String>> _snapshotExpandedGroupPaths() {
    if (_bucketCacheGroupBySignature.isEmpty) {
      return _preservedExpandedGroupPaths;
    }
    return [
      for (final signature in _expandedGroupSignatures)
        if (_bucketCacheGroupBySignature[signature] case final group?)
          group.items.map((item) => item.path).toSet(),
    ];
  }

  Set<String>? _snapshotSelectedGroupPaths() {
    if (_bucketCacheGroupBySignature.isEmpty &&
        _bucketCacheGroupByPath.isEmpty) {
      return _preservedSelectedGroupPaths;
    }
    final selectedGroup = _selectedGroupSignature == null
        ? null
        : _bucketCacheGroupBySignature[_selectedGroupSignature!];
    if (selectedGroup != null) {
      return selectedGroup.items.map((item) => item.path).toSet();
    }
    if (_selectedPath != null) {
      final entry = _bucketCacheGroupByPath[_selectedPath!];
      if (entry != null) {
        return entry.group.items.map((item) => item.path).toSet();
      }
    }
    return _preservedSelectedGroupPaths;
  }

  void _captureSelectionContextSnapshot() {
    final visible = _displayBuckets(_bucketCache);
    if (visible.isNotEmpty && _selectedBucketKey != null) {
      final index = visible.indexWhere(
        (bucket) => bucket.key == _selectedBucketKey,
      );
      if (index >= 0) {
        final bucket = visible[index];
        _previousBucketKeyContext = bucket.key;
        _previousBucketSpeciesContext = bucket.species;
        _previousBucketValidatedContext = bucket.isValidated;
        _previousBucketIndexContext = index;
        _previousBucketClusterNumberContext = bucket.clusterNumber;
      }
    }
    if (_bucketCacheGroupBySignature.isNotEmpty) {
      _preservedExpandedGroupPaths = _snapshotExpandedGroupPaths();
    }
    final selectedGroupPaths = _snapshotSelectedGroupPaths();
    if (selectedGroupPaths != null && selectedGroupPaths.isNotEmpty) {
      _preservedSelectedGroupPaths = selectedGroupPaths;
    }
  }

  void _clearPreservedSelectionSnapshots() {
    _preservedExpandedGroupPaths = const <Set<String>>[];
    _preservedSelectedGroupPaths = null;
    _previousBucketKeyContext = null;
    _previousBucketSpeciesContext = null;
    _previousBucketValidatedContext = null;
    _previousBucketIndexContext = null;
    _previousBucketClusterNumberContext = null;
  }

  Set<String> _bucketSpeciesTokens(String species) {
    return species
        .split(RegExp('[,，、]'))
        .map((part) => part.trim())
        .where(
          (part) =>
              part.isNotEmpty &&
              part != '空' &&
              part.toLowerCase() != 'empty' &&
              !_isFallbackSpecies(part),
        )
        .toSet();
  }

  _SpeciesBucket _chooseBestBucketForPath(
    List<_SpeciesBucket> buckets,
    String path, {
    String? preferredKey,
    String? previousSpecies,
    bool? previousValidated,
    int? previousIndex,
    int? previousClusterNumber,
  }) {
    final candidates = <(int, _SpeciesBucket)>[];
    for (var index = 0; index < buckets.length; index++) {
      if (buckets[index].items.any((item) => item.path == path)) {
        candidates.add((index, buckets[index]));
      }
    }
    if (candidates.isEmpty) return buckets.first;
    if (candidates.length == 1) return candidates.first.$2;

    final prevTokens = previousSpecies == null
        ? const <String>{}
        : _bucketSpeciesTokens(previousSpecies);

    int scoreFor((int, _SpeciesBucket) entry) {
      final bucket = entry.$2;
      var score = 0;
      if (preferredKey != null && bucket.key == preferredKey) score += 10000;
      if (previousClusterNumber != null &&
          bucket.clusterNumber == previousClusterNumber) {
        score += 1000;
      }
      if (previousSpecies != null && bucket.species == previousSpecies) {
        score += 500;
      } else if (prevTokens.isNotEmpty &&
          _bucketSpeciesTokens(bucket.species).any(prevTokens.contains)) {
        score += 200;
      }
      if (previousValidated != null &&
          bucket.isValidated == previousValidated) {
        score += 100;
      }
      return score;
    }

    candidates.sort((a, b) {
      final scoreDiff = scoreFor(b).compareTo(scoreFor(a));
      if (scoreDiff != 0) return scoreDiff;
      if (previousIndex != null) {
        final distDiff = (a.$1 - previousIndex).abs().compareTo(
          (b.$1 - previousIndex).abs(),
        );
        if (distDiff != 0) return distDiff;
      }
      return a.$1.compareTo(b.$1);
    });
    return candidates.first.$2;
  }

  _SpeciesBucket _chooseNearestFallbackBucket(
    List<_SpeciesBucket> buckets, {
    String? previousSpecies,
    bool? previousValidated,
    int? previousIndex,
    int? previousClusterNumber,
  }) {
    if (previousSpecies != null && previousSpecies.isNotEmpty) {
      final exactMatches = <(int, _SpeciesBucket)>[];
      final tokenMatches = <(int, _SpeciesBucket)>[];
      final prevTokens = _bucketSpeciesTokens(previousSpecies);
      for (var index = 0; index < buckets.length; index++) {
        final bucket = buckets[index];
        if (bucket.species == previousSpecies) {
          exactMatches.add((index, bucket));
        } else if (previousClusterNumber != null &&
            bucket.clusterNumber == previousClusterNumber) {
          exactMatches.add((index, bucket));
        } else if (prevTokens.isNotEmpty &&
            _bucketSpeciesTokens(bucket.species).any(prevTokens.contains)) {
          tokenMatches.add((index, bucket));
        }
      }
      final pool = exactMatches.isNotEmpty ? exactMatches : tokenMatches;
      if (pool.isNotEmpty) {
        pool.sort((a, b) {
          if (a.$2.isValidated != b.$2.isValidated) {
            return a.$2.isValidated ? 1 : -1;
          }
          if (previousIndex != null) {
            final dist = (a.$1 - previousIndex).abs().compareTo(
              (b.$1 - previousIndex).abs(),
            );
            if (dist != 0) return dist;
          }
          return a.$1.compareTo(b.$1);
        });
        return pool.first.$2;
      }
    }
    if (previousIndex != null) {
      if (previousValidated != null) {
        final sameState = <(int, _SpeciesBucket)>[
          for (var index = 0; index < buckets.length; index++)
            if (buckets[index].isValidated == previousValidated)
              (index, buckets[index]),
        ];
        if (sameState.isNotEmpty) {
          sameState.sort((a, b) {
            final distA = (a.$1 - previousIndex).abs();
            final distB = (b.$1 - previousIndex).abs();
            if (distA != distB) return distA.compareTo(distB);
            final forwardA = a.$1 >= previousIndex ? 0 : 1;
            final forwardB = b.$1 >= previousIndex ? 0 : 1;
            if (forwardA != forwardB) return forwardA.compareTo(forwardB);
            return a.$1.compareTo(b.$1);
          });
          return sameState.first.$2;
        }
      }
      return buckets[previousIndex.clamp(0, buckets.length - 1).toInt()];
    }
    return buckets.first;
  }

  String? _groupSignatureForPathInBucket(String path, _SpeciesBucket bucket) {
    if (!_useCollapsedGroups) return null;
    for (final group in bucket.groups) {
      if (group.items.any((item) => item.path == path)) {
        return _groupSignature(group);
      }
    }
    return _groupSignatureForPath(path, buckets: _bucketCache);
  }

  void _reconcileBucketAndSelection({
    List<_SpeciesBucket>? buckets,
    Set<String>? selectedGroupPaths,
  }) {
    final activeBuckets = buckets ?? _displayBuckets(_bucketCache);
    if (activeBuckets.isEmpty) {
      _selectedBucketKey = null;
      _selectedGroupSignature = null;
      return;
    }

    final prevKey = _selectedBucketKey ?? _previousBucketKeyContext;
    final prevSpecies = _previousBucketSpeciesContext;
    final prevValidated = _previousBucketValidatedContext;
    final prevIndex = _previousBucketIndexContext;
    final prevClusterNumber = _previousBucketClusterNumberContext;
    final overlapPaths = selectedGroupPaths ?? _preservedSelectedGroupPaths;

    bool hasPath(String path) {
      if (_bucketCacheItemByPath.isNotEmpty) {
        return _bucketCacheItemByPath.containsKey(path);
      }
      return activeBuckets.any(
        (bucket) => bucket.items.any((item) => item.path == path),
      );
    }

    _selectedPaths.removeWhere((path) => !hasPath(path));
    var targetPath = _selectedPath;
    if (targetPath != null && !hasPath(targetPath)) {
      targetPath = null;
    }

    final currentBucketIndex = prevKey == null
        ? -1
        : activeBuckets.indexWhere((bucket) => bucket.key == prevKey);
    if (currentBucketIndex >= 0 && targetPath != null) {
      final currentBucket = activeBuckets[currentBucketIndex];
      if (currentBucket.items.any((item) => item.path == targetPath)) {
        _selectedBucketKey = currentBucket.key;
        if (_selectedPaths.isEmpty) _selectedPaths.add(targetPath);
        if (_selectionAnchorPath == null ||
            !currentBucket.items.any(
              (item) => item.path == _selectionAnchorPath,
            )) {
          _selectionAnchorPath = targetPath;
        }
        _selectedGroupSignature = _groupSignatureForPathInBucket(
          targetPath,
          currentBucket,
        );
        return;
      }
    }

    if (targetPath == null) {
      final searchBuckets = currentBucketIndex >= 0
          ? <_SpeciesBucket>[
              activeBuckets[currentBucketIndex],
              ...activeBuckets,
            ]
          : activeBuckets;
      for (final candidate in _selectedPaths) {
        if (searchBuckets.any(
          (bucket) => bucket.items.any((item) => item.path == candidate),
        )) {
          targetPath = candidate;
          break;
        }
      }
      if (targetPath == null &&
          overlapPaths != null &&
          overlapPaths.isNotEmpty) {
        for (final bucket in searchBuckets) {
          for (final group in bucket.groups) {
            if (!group.items.any((item) => overlapPaths.contains(item.path))) {
              continue;
            }
            final preferred = _preferredGroupItem(group);
            if (bucket.items.any((item) => item.path == preferred.path)) {
              targetPath = preferred.path;
            } else {
              targetPath = group.items.first.path;
            }
            break;
          }
          if (targetPath != null) break;
        }
      }
    }

    _SpeciesBucket chosenBucket;
    if (targetPath != null) {
      final containsTarget = activeBuckets.any(
        (bucket) => bucket.items.any((item) => item.path == targetPath),
      );
      if (containsTarget) {
        chosenBucket = _chooseBestBucketForPath(
          activeBuckets,
          targetPath,
          preferredKey: prevKey,
          previousSpecies: prevSpecies,
          previousValidated: prevValidated,
          previousIndex: prevIndex,
          previousClusterNumber: prevClusterNumber,
        );
      } else if (currentBucketIndex >= 0) {
        chosenBucket = activeBuckets[currentBucketIndex];
        targetPath = null;
      } else {
        chosenBucket = _chooseNearestFallbackBucket(
          activeBuckets,
          previousSpecies: prevSpecies,
          previousValidated: prevValidated,
          previousIndex: prevIndex,
          previousClusterNumber: prevClusterNumber,
        );
        targetPath = null;
      }
    } else if (currentBucketIndex >= 0) {
      chosenBucket = activeBuckets[currentBucketIndex];
    } else if (prevKey != null || prevSpecies != null || prevIndex != null) {
      chosenBucket = _chooseNearestFallbackBucket(
        activeBuckets,
        previousSpecies: prevSpecies,
        previousValidated: prevValidated,
        previousIndex: prevIndex,
        previousClusterNumber: prevClusterNumber,
      );
    } else {
      chosenBucket = activeBuckets.first;
    }

    _selectedBucketKey = chosenBucket.key;
    _selectedPath = targetPath;
    if (targetPath != null) {
      final bucketPaths = chosenBucket.items.map((item) => item.path).toSet();
      _selectedPaths.retainAll(bucketPaths);
      if (_selectedPaths.isEmpty) {
        _selectedPaths.add(targetPath);
      }
      if (_selectionAnchorPath == null ||
          !bucketPaths.contains(_selectionAnchorPath)) {
        _selectionAnchorPath = targetPath;
      }
      _selectedGroupSignature = _groupSignatureForPathInBucket(
        targetPath,
        chosenBucket,
      );
    } else {
      _selectedPaths.clear();
      _selectionAnchorPath = null;
      _selectedGroupSignature = null;
    }
  }

  String _itemsPathSignature(List<DetectionItem> items) {
    return items.map((item) => item.path).join('\u001f');
  }

  String _itemsGroupingSignature(List<DetectionItem> items) {
    return items
        .map(
          (item) => [
            item.path,
            item.groupingTime.dateTaken ?? '',
            item.groupingTime.timeTaken ?? '',
            item.groupingTime.modifiedAt ?? '',
            item.fileType,
            _primarySpeciesAfterConfidenceFilter(item),
            item.effectiveReview,
            item.sampledWithoutTarget,
            _rejectionGroupingSignature(item),
            annotationReviewFor(item)?.kindValue ?? '',
            item.error ?? '',
          ].join('\u001d'),
        )
        .join('\u001f');
  }

  String _groupSignature(_ValidationMediaGroup group) {
    return group.signature;
  }

  bool _sameGroupingBoundaryMetadata(
    DetectionItem previous,
    DetectionItem next,
  ) {
    if (previous.path != next.path ||
        previous.filename != next.filename ||
        previous.fileType != next.fileType ||
        previous.error != next.error) {
      return false;
    }
    if (_mediaSortTimestamp(previous) == _mediaSortTimestamp(next)) return true;

    // EXIF often corrects the filesystem timestamp by a second. That only
    // changes grouping if it changes chronological order or crosses a burst
    // gap. Inspect the two neighboring edges, including edges across groups.
    final entry = _bucketCacheGroupByPath[previous.path];
    if (entry == null || entry.index >= _bucketCacheOrderedGroups.length) {
      return false;
    }
    final members = entry.group.items;
    final memberIndex = members.indexWhere(
      (item) => item.path == previous.path,
    );
    if (memberIndex < 0) return false;
    final before = memberIndex > 0
        ? members[memberIndex - 1]
        : entry.index > 0
        ? _bucketCacheOrderedGroups[entry.index - 1].items.last
        : null;
    final after = memberIndex + 1 < members.length
        ? members[memberIndex + 1]
        : entry.index + 1 < _bucketCacheOrderedGroups.length
        ? _bucketCacheOrderedGroups[entry.index + 1].items.first
        : null;
    final directory = File(previous.path).parent.path;
    final gapThreshold = Duration(
      seconds: widget.autoGroupGapSeconds.clamp(1, 3600),
    );
    bool preservesEdge(DetectionItem left, DetectionItem right) {
      if (widget.autoGroup &&
          (File(left.path).parent.path != directory ||
              File(right.path).parent.path != directory)) {
        return true;
      }
      final leftIndex = _bucketCacheItemIndexByPath[left.path];
      final rightIndex = _bucketCacheItemIndexByPath[right.path];
      if (leftIndex == null || rightIndex == null) return false;
      final nextLeft = widget.items[leftIndex];
      final nextRight = widget.items[rightIndex];
      if (sortMediaItemsForDisplay([nextLeft, nextRight]).first.path !=
          left.path) {
        return false;
      }
      if (!widget.autoGroup) return true;
      final wasBoundary =
          (_mediaGap(left, right) ?? Duration.zero) >= gapThreshold;
      final isBoundary =
          (_mediaGap(nextLeft, nextRight) ?? Duration.zero) >= gapThreshold;
      return wasBoundary == isBoundary;
    }

    return (before == null || preservesEdge(before, previous)) &&
        (after == null || preservesEdge(previous, after));
  }

  /// A preview request must not reassign buckets, retry failed cluster lookups,
  /// or cancel an in-flight scan. Validate the entire delta before publishing.
  bool _tryAdoptPreviewDetails(List<DetectionItem> previous) {
    if (previous.length != widget.items.length) return false;
    final changes = <String, DetectionItem>{};
    for (var i = 0; i < previous.length; i++) {
      final old = previous[i];
      final next = widget.items[i];
      if (identical(old, next)) continue;
      if (!next.isPreviewDetailUpdateOf(old)) return false;
      // A local box correction can be newer than the parent's detail request.
      final cached = _preparing ? null : _bucketCacheItemByPath[next.path];
      changes[next.path] = cached == null || identical(cached, old)
          ? next
          : cached.mergePreviewMetadata(next);
    }
    if (!_preparing) _publishPreviewDetails(changes);
    return true;
  }

  void _publishPreviewDetails(Map<String, DetectionItem> changes) {
    _bucketCacheItemsIdentity = widget.items;
    if (changes.isEmpty) return;
    _bucketCacheItemByPath.addAll(changes);
    // A group can appear in several rejection buckets. Keep both the shared
    // group and each flattened item list current without sorting either.
    for (final path in changes.keys) {
      final members = _bucketCacheGroupByPath[path]?.group.items;
      if (members == null) continue;
      final index = members.indexWhere((item) => item.path == path);
      if (index >= 0) members[index] = changes[path]!;
    }
    for (final bucket in _bucketCache) {
      for (var i = 0; i < bucket.items.length; i++) {
        final replacement = changes[bucket.items[i].path];
        if (replacement != null) bucket.items[i] = replacement;
      }
    }
    _invalidateValidationRows();
    StartupTiming(logFileName: 'validation_timing.log').mark(
      'preview_details items=${widget.items.length} changed=${changes.length}',
    );
  }

  bool _tryAdoptValidationEchoWithoutGlobalSignatures({
    bool includeMetadataUpdates = false,
  }) {
    // A group can belong to multiple rejection buckets. Its item objects and
    // all affected memberships must be updated together.
    if (!includeMetadataUpdates && _pendingValidationEchoPaths.isEmpty) {
      return false;
    }
    final previousItems = _bucketCacheItemsIdentity;
    if (previousItems == null || previousItems.length != widget.items.length) {
      return false;
    }
    final timing = StartupTiming(logFileName: 'validation_timing.log');
    final changedPaths = Set<String>.of(_pendingValidationEchoPaths);
    if (includeMetadataUpdates) {
      for (var index = 0; index < widget.items.length; index++) {
        final previous = previousItems[index];
        final next = widget.items[index];
        if (identical(previous, next)) continue;
        // A camera rule can touch hundreds of rows without changing order.
        // Fall back only when the old positions no longer match.
        if (previous.path != next.path) {
          return false;
        }
        changedPaths.add(next.path);
      }
      if (changedPaths.isEmpty) {
        _bucketCacheItemsIdentity = widget.items;
        return true;
      }
    }
    if (!ValidationCacheDelta.canAdoptPendingEcho<DetectionItem>(
      nextItems: widget.items,
      cachedLength: _bucketCacheItemIndexByPath.length,
      cachedIndexByPath: _bucketCacheItemIndexByPath,
      pendingPaths: changedPaths,
      pathOf: (item) => item.path,
      groupingSettingsUnchanged: true,
      refreshVersionUnchanged: true,
    )) {
      return false;
    }

    final pendingIndexes = <int>{};
    for (final path in changedPaths) {
      final index = _bucketCacheItemIndexByPath[path];
      if (index == null) return false;
      pendingIndexes.add(index);
    }
    for (var index = 0; index < widget.items.length; index++) {
      if (pendingIndexes.contains(index)) continue;
      if (!identical(previousItems[index], widget.items[index])) return false;
    }

    final replacements = <String, DetectionItem>{};
    final affectedGroups = <String, _ValidationMediaGroup>{};

    for (final path in changedPaths) {
      final globalIndex = _bucketCacheItemIndexByPath[path];
      final previous = _bucketCacheItemByPath[path];
      final groupEntry = _bucketCacheGroupByPath[path];
      if (globalIndex == null ||
          previous == null ||
          groupEntry == null ||
          globalIndex < 0 ||
          globalIndex >= widget.items.length) {
        return false;
      }

      final next = widget.items[globalIndex];
      if ((widget.classificationModelPath?.trim().isNotEmpty ?? false) &&
          next.detectionBoxes.any(
            (box) =>
                _isRejectedSpeciesName(box.species) &&
                box.observationId != null &&
                !box.observationId!.startsWith('dinov3:') &&
                !box.observationId!.startsWith('box:') &&
                !_rejectionClusters.containsKey(box.observationId),
          )) {
        return false;
      }
      if (!_sameGroupingBoundaryMetadata(previous, next)) {
        return false;
      }
      final groupItemIndex = groupEntry.group.items.indexWhere(
        (item) => item.path == path,
      );
      if (groupItemIndex < 0) return false;

      replacements[path] = next;
      affectedGroups[groupEntry.signature] = groupEntry.group;
    }

    final memberships = <String, List<_BucketLabel>>{};
    final validatedLabels = <String, Map<String, bool>>{};
    for (final entry in affectedGroups.entries) {
      final group = entry.value;
      final nextGroup = _ValidationMediaGroup(<DetectionItem>[
        for (final item in group.items) replacements[item.path] ?? item,
      ]);
      final isComplete = _groupComplete(nextGroup);
      final species = widget.autoGroup
          ? _primarySpeciesForGroup(nextGroup)
          : _bucketSpeciesForItem(nextGroup.items.first);
      // Keep a reviewer's place only while the old label still applies.
      // An unreviewed empty video affects completion, not the species name.
      final original = _deferredGroupSpecies[entry.key];
      if (original != null &&
          !isComplete &&
          _splitGroupSpeciesNames(species).toSet().containsAll(original) &&
          !_usesDinoClusterGrouping(nextGroup)) {
        continue;
      }
      final groupLabels = _withReviewLabels(
        nextGroup,
        _clusterBucketLabels(nextGroup, species),
      ).toList();
      memberships[entry.key] = groupLabels;
      validatedLabels[entry.key] = {
        for (final label in groupLabels)
          label.key: _groupCompleteForBucket(nextGroup, label),
      };
    }

    // All validation above used private working data. Publish item references
    // and only the affected group memberships, never recompute other groups.
    _captureSelectionContextSnapshot();
    final selectedGroupPaths = _snapshotSelectedGroupPaths();
    for (final entry in affectedGroups.entries) {
      final group = entry.value;
      for (var index = 0; index < group.items.length; index++) {
        group.items[index] =
            replacements[group.items[index].path] ?? group.items[index];
      }
      _groupSpeciesLabelCache.remove(entry.key);
    }
    final bucketMap = {for (final bucket in _bucketCache) bucket.key: bucket};
    final touched = <_SpeciesBucket>{};
    for (final bucket in _bucketCache) {
      if (bucket.groups.any(
        (group) => affectedGroups.containsKey(group.signature),
      )) {
        touched.add(bucket);
        bucket.groups.removeWhere(
          (group) => memberships.containsKey(group.signature),
        );
      }
    }
    for (final entry in memberships.entries) {
      final group = affectedGroups[entry.key]!;
      for (final label in entry.value) {
        final validated = validatedLabels[entry.key]![label.key]!;
        final key = '${validated ? 1 : 0}::${label.key}';
        final bucket = bucketMap.putIfAbsent(
          key,
          () => _SpeciesBucket(
            key: key,
            isValidated: validated,
            species: label.title,
            targets: label.targets,
            items: [],
            groups: [],
          ),
        );
        bucket.groups.add(group);
        touched.add(bucket);
      }
      _deferredGroupSpecies.remove(entry.key);
    }
    for (final bucket in touched) {
      bucket.groups.sort(
        (a, b) => _globalGroupIndexForSignature(
          a.signature,
        ).compareTo(_globalGroupIndexForSignature(b.signature)),
      );
      bucket.items
        ..clear()
        ..addAll(bucket.groups.expand((group) => group.items));
    }
    _bucketCache =
        bucketMap.values.where((bucket) => bucket.groups.isNotEmpty).toList()
          ..sort(_SpeciesBucket.compare);
    _bucketCacheItemByPath.addAll(replacements);
    _rebuildBucketLookups(preserveAuthoritativeItems: true);
    _pendingValidationEchoPaths.removeAll(replacements.keys);
    _bucketCacheItemsIdentity = widget.items;
    _bucketCacheGroupingSignature = null;
    _reconcileBucketAndSelection(selectedGroupPaths: selectedGroupPaths);
    timing.mark(
      'incremental_update items=${widget.items.length} changed=${replacements.length} groups=${affectedGroups.length}',
    );
    return true;
  }

  void _updateCachedBucketItems() {
    _bucketCacheItemsIdentity = widget.items;
    final latestByPath = <String, DetectionItem>{
      for (final item in widget.items) item.path: item,
    };
    _bucketCacheItemByPath = latestByPath;
    if (_bucketCache.isEmpty) return;
    for (final bucket in _bucketCache) {
      for (var index = 0; index < bucket.items.length; index++) {
        bucket.items[index] =
            latestByPath[bucket.items[index].path] ?? bucket.items[index];
      }
      for (final group in bucket.groups) {
        for (var index = 0; index < group.items.length; index++) {
          group.items[index] =
              latestByPath[group.items[index].path] ?? group.items[index];
        }
      }
    }
    _rebuildBucketLookups();
    _pendingValidationEchoPaths.clear();
  }

  void _rebuildBucketLookups({bool preserveAuthoritativeItems = false}) {
    // A per-box correction can be newer than the parent snapshot while its
    // refresh is pending. An unrelated delta must keep that authoritative item.
    if (!preserveAuthoritativeItems) {
      _bucketCacheItemByPath = <String, DetectionItem>{
        for (final item in widget.items) item.path: item,
      };
      _bucketCacheItemIndexByPath = <String, int>{
        for (var index = 0; index < widget.items.length; index++)
          widget.items[index].path: index,
      };
      _mediaTimestampCache.removeWhere(
        (path, _) => !_bucketCacheItemByPath.containsKey(path),
      );
    }
    final groupByPath = <String, _ValidationGroupIndexEntry>{};
    final groupBySignature = <String, _ValidationMediaGroup>{};
    for (final bucket in _bucketCache) {
      for (var index = 0; index < bucket.groups.length; index++) {
        final group = bucket.groups[index];
        final signature = _groupSignature(group);
        groupBySignature[signature] = group;
        final entry = _ValidationGroupIndexEntry(
          index: _globalGroupIndexForSignature(signature, fallback: index),
          group: group,
          signature: signature,
        );
        for (final item in group.items) {
          groupByPath[item.path] = entry;
        }
      }
    }
    _bucketCacheGroupByPath = groupByPath;
    _bucketCacheGroupBySignature = groupBySignature;
    _invalidateValidationRows(refreshGroupSignatures: true);
  }

  void _deferRegroupForItems(Iterable<DetectionItem> items) {
    if (!widget.autoGroup) return;
    final targetPaths = items.map((item) => item.path).toSet();
    if (targetPaths.isEmpty) return;
    _currentBuckets();
    for (final path in targetPaths) {
      final entry = _bucketCacheGroupByPath[path];
      if (entry != null &&
          !_deferredGroupSpecies.containsKey(entry.signature) &&
          !_groupComplete(entry.group) &&
          !_usesDinoClusterGrouping(entry.group)) {
        _deferredGroupSpecies[entry.signature] = _splitGroupSpeciesNames(
          _groupSpeciesLabel(entry.group),
        ).toSet();
      }
    }
  }

  bool _hasCompletedDeferredGroup() {
    for (final signature in _deferredGroupSpecies.keys) {
      final group = _bucketCacheGroupBySignature[signature];
      if (group == null || _groupComplete(group)) {
        return true;
      }
    }
    return false;
  }

  bool _groupComplete(_ValidationMediaGroup group) {
    var reviewedPhoto = false;
    var reviewedFile = false;
    var sampledVideo = false;
    for (final item in group.items) {
      if (_isSkippedUnrecognizedVideo(item)) continue;
      if (_isItemValidated(item)) {
        reviewedFile = true;
        if (_isImage(item)) reviewedPhoto = true;
      } else if (_isVideo(item) && item.sampledWithoutTarget) {
        sampledVideo = true;
      } else {
        return false;
      }
    }
    return sampledVideo ? reviewedPhoto : reviewedFile;
  }

  /// A bucket can contain only some targets from a file or burst. Count it as
  /// confirmed when every target represented by the bucket is human-confirmed;
  /// unresolved targets in other species or clusters must not block it, and
  /// unresolved targets inside the bucket must not be hidden.
  bool _groupCompleteForBucket(
    _ValidationMediaGroup group,
    _BucketLabel label,
  ) {
    final targetSpecies = label.targets.species
        .map((name) => name.trim())
        .where((name) => name.isNotEmpty)
        .toSet();
    final targetClusters = label.targets.clusters;
    if (targetSpecies.isEmpty && targetClusters.isEmpty) {
      return _groupComplete(group);
    }
    // Auto-grouped DINO buckets combine every label from the burst into one
    // bucket (for example "中亚兔、噪声、簇1"). Their bucket owns all visible
    // targets, including rejected boxes whose species is still Unknown/TGEF.
    final isCombinedDinoBucket = label.key.startsWith('hdbscan::group::');

    var relevantBoxCount = 0;
    var hasRelevantItemAnnotation = false;
    for (final item in group.items) {
      if (_isSkippedUnrecognizedVideo(item)) continue;
      // Whole-image/manual validation and legacy `validated=true` snapshots
      // may not carry per-box feedback statuses. Trust a completed item for
      // this bucket when its resolved species matches the bucket's targets.
      if (_isItemValidated(item)) {
        final itemSpecies = _splitGroupSpeciesNames(
          _primarySpeciesAfterConfidenceFilter(item),
        );
        if (isCombinedDinoBucket || itemSpecies.any(targetSpecies.contains)) {
          hasRelevantItemAnnotation = true;
          continue;
        }
      }
      // Match _groupComplete: a fast-sampled video without targets is covered
      // by the burst's reviewed photo instead of needing its own review.
      if (item.sampledWithoutTarget) continue;
      final visibleBoxes = _confidenceFilteredBoxes(item);
      final relevantBoxes = isCombinedDinoBucket
          ? visibleBoxes
          : visibleBoxes
                .where(
                  (box) => _boxBelongsToBucket(
                    item,
                    box,
                    targetSpecies,
                    targetClusters,
                    label.key,
                  ),
                )
                .toList();
      if (relevantBoxes.isNotEmpty) {
        relevantBoxCount += relevantBoxes.length;
        if (relevantBoxes.any((box) => !box.hasHumanLabel)) return false;
        continue;
      }
      // A file without boxes still belongs to the burst bucket. It must be
      // explicitly reviewed (for example as empty) before the bucket can be
      // complete; otherwise a pending empty video would be hidden by photos
      // that happen to have their own labels confirmed.
      if (item.detectionBoxes.isEmpty) {
        if (!item.effectiveReview.completed) return false;
        if (isCombinedDinoBucket) continue;
        // A whole-image confirmation has no per-box target to inspect. Keep it
        // eligible when its resolved species matches this bucket.
        final itemSpecies = _splitGroupSpeciesNames(
          _primarySpeciesAfterConfidenceFilter(item),
        );
        if (itemSpecies.any(targetSpecies.contains)) {
          hasRelevantItemAnnotation = true;
        }
        continue;
      }

      if (isCombinedDinoBucket) {
        // All visible targets in a combined DINO bucket belong to the bucket.
        // If filtering removed every box, the file still needs its own review.
        if (!item.effectiveReview.completed) return false;
        continue;
      }
    }
    if (relevantBoxCount == 0 && !hasRelevantItemAnnotation) {
      return _groupComplete(group);
    }
    return true;
  }

  /// Whether [box] is a concrete target represented by [label].
  ///
  /// Rejected DINO boxes keep `Unknown/TGEF` as their species while bucket
  /// titles use labels such as `噪声` or cluster numbers. Comparing species
  /// names alone would either ignore the rejected target or include every
  /// unrelated rejected target in the same file.
  bool _boxBelongsToBucket(
    DetectionItem item,
    DetectionBox box,
    Set<String> targetSpecies,
    Set<int> targetClusters,
    String labelKey,
  ) {
    final species = box.species.trim();
    if (!_isRejectedSpeciesName(species)) {
      return targetSpecies.contains(species);
    }
    if (labelKey.startsWith('hdbscan::')) {
      final cluster = persistedRejectionCluster(item, box);
      if (targetClusters.isNotEmpty) {
        return cluster != null &&
            cluster.isClustered &&
            targetClusters.contains(cluster.number);
      }
      final title = item.isSequencePending
          ? '拒识（待聚类）'
          : cluster == null
          ? '拒识（未聚类）'
          : cluster.isFailed
          ? '拒识（聚类失败）'
          : cluster.isClustered
          ? '拒识（簇${cluster.number}）'
          : '噪声';
      return targetSpecies.contains(title);
    }
    if (targetClusters.isEmpty &&
        !targetSpecies.any(_isRejectedSpeciesName) &&
        !labelKey.endsWith('::noise') &&
        !labelKey.endsWith('::unassigned')) {
      return false;
    }
    final observationId = box.observationId?.trim() ?? '';
    final cluster = observationId.isEmpty
        ? null
        : _rejectionClusters[observationId];
    if (targetClusters.isNotEmpty) {
      return cluster != null &&
          !cluster.isNoise &&
          targetClusters.contains(cluster.number);
    }
    if (targetSpecies.contains('噪声') || labelKey.endsWith('::noise')) {
      return cluster != null && cluster.isNoise;
    }
    if (labelKey.endsWith('::unassigned')) return cluster == null;
    // Keep unknown legacy rejection buckets conservative: an unconfirmed
    // rejected target must never make the bucket look complete.
    return targetSpecies.any(_isRejectedSpeciesName);
  }

  List<_ValidationMediaGroup> _buildAutoGroups(List<DetectionItem> items) {
    final byDirectory = <String, List<DetectionItem>>{};
    for (final item in items) {
      byDirectory.putIfAbsent(File(item.path).parent.path, () => []).add(item);
    }
    // Keep each camera's chronological sequence contiguous before detecting
    // bursts; interleaved timestamps from other cameras must not split it.
    final orderedItems = [
      for (final directoryItems in byDirectory.values)
        ..._sortValidationItems(directoryItems),
    ];
    final groups = <_ValidationMediaGroup>[];
    var current = <DetectionItem>[];
    final gapThreshold = Duration(
      seconds: widget.autoGroupGapSeconds.clamp(1, 3600).toInt(),
    );
    final inferredBurstSize = _inferAutoGroupBurstSize(
      orderedItems,
      gapThreshold,
    );
    final burstSize = widget.autoGroupDetectBurst
        ? inferredBurstSize
        : widget.autoGroupBurstSize.clamp(1, 20).toInt();
    _notifyAutoGroupInferredBurstSize(inferredBurstSize);

    void flushCurrent() {
      if (current.isEmpty) return;
      final groupItems = List<DetectionItem>.from(current);
      groups.add(_ValidationMediaGroup(groupItems));
      current = <DetectionItem>[];
    }

    for (final item in orderedItems) {
      if (_shouldStartNewAutoGroup(
        current,
        item,
        burstSize: burstSize,
        gapThreshold: gapThreshold,
      )) {
        flushCurrent();
      }
      current.add(item);
    }

    flushCurrent();

    return groups;
  }

  void _notifyAutoGroupInferredBurstSize(int? value) {
    final normalized = value?.clamp(1, 20).toInt();
    if (_lastReportedAutoGroupInferredBurstSize == normalized) return;
    _lastReportedAutoGroupInferredBurstSize = normalized;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      widget.onAutoGroupInferredBurstSizeChanged(normalized);
    });
  }

  int _inferAutoGroupBurstSize(
    List<DetectionItem> orderedItems,
    Duration gapThreshold,
  ) {
    final counts = <int, int>{};
    var runLength = 0;
    DetectionItem? previous;

    void finishRun() {
      if (runLength <= 0) return;
      final clamped = runLength.clamp(1, 20).toInt();
      counts[clamped] = (counts[clamped] ?? 0) + 1;
      runLength = 0;
    }

    for (final item in orderedItems) {
      final previousItem = previous;
      final startsNewRun =
          previousItem != null &&
          (File(previousItem.path).parent.path != File(item.path).parent.path ||
              (_mediaGap(previousItem, item) ?? Duration.zero) >= gapThreshold);
      if (startsNewRun) finishRun();
      if (_isImage(item)) {
        runLength += 1;
      }
      previous = item;
    }
    finishRun();

    if (counts.isEmpty) return widget.autoGroupBurstSize.clamp(1, 20).toInt();
    final entries = counts.entries.toList()
      ..sort((a, b) {
        final countCompare = b.value.compareTo(a.value);
        if (countCompare != 0) return countCompare;
        return b.key.compareTo(a.key);
      });
    return entries.first.key;
  }

  bool _shouldStartNewAutoGroup(
    List<DetectionItem> current,
    DetectionItem next, {
    required int burstSize,
    required Duration gapThreshold,
    int? currentPhotoCount,
  }) {
    if (current.isEmpty) return false;
    if (File(current.last.path).parent.path != File(next.path).parent.path) {
      return true;
    }

    final photoCount = currentPhotoCount ?? current.where(_isImage).length;
    if (photoCount >= burstSize && _isImage(next)) return true;

    final gap = _mediaGap(current.last, next);
    if (gap != null) return gap >= gapThreshold;

    return false;
  }

  Duration? _mediaGap(DetectionItem previous, DetectionItem next) {
    final previousTime = _mediaSortTimestamp(previous);
    final nextTime = _mediaSortTimestamp(next);
    if (previousTime == null || nextTime == null) return null;
    final gap = nextTime.difference(previousTime).abs();
    return gap;
  }

  String _primarySpeciesForGroup(_ValidationMediaGroup group) {
    final orderedValidSpecies = <String>[];
    final seenValidSpecies = <String>{};
    final fallbackVotes = <String, _SpeciesVote>{};

    for (final item in group.items) {
      if (_isSkippedUnrecognizedVideo(item)) continue;
      final speciesNames = _splitGroupSpeciesNames(
        _primarySpeciesAfterConfidenceFilter(item),
      );
      final validSpeciesNames = speciesNames
          .where(
            (species) =>
                !_isFallbackSpecies(species) || _isRejectedSpeciesName(species),
          )
          .toList();

      if (validSpeciesNames.isNotEmpty) {
        for (final species in validSpeciesNames) {
          if (seenValidSpecies.add(species)) {
            orderedValidSpecies.add(species);
          }
        }
        continue;
      }

      final fallbackNames = speciesNames.isEmpty
          ? <String>['未检测']
          : speciesNames;
      for (final species in fallbackNames) {
        final vote = fallbackVotes.putIfAbsent(species, _SpeciesVote.new);
        vote.count += 1;
        if (_isItemValidated(item)) vote.validatedCount += 1;
      }
    }

    if (orderedValidSpecies.isNotEmpty) return orderedValidSpecies.join('、');
    if (fallbackVotes.isNotEmpty) return _topVotedSpecies(fallbackVotes);
    if (group.items.any(_isSkippedUnrecognizedVideo)) return '已跳过视频';
    return '未检测';
  }

  String _groupSpeciesLabel(_ValidationMediaGroup group) {
    final signature = _groupSignature(group);
    return _groupSpeciesLabelCache.putIfAbsent(signature, () {
      final raw = _primarySpeciesForGroup(group);
      if (widget.autoGroup && _usesDinoClusterGrouping(group)) {
        final titles = _clusterBucketLabels(
          group,
          raw,
        ).map((e) => e.title).toList(growable: false);
        if (titles.length <= 3) return titles.join('、');
        return '${titles.take(3).join('、')} 等 ${titles.length} 项';
      }
      return raw;
    });
  }

  String _topVotedSpecies(Map<String, _SpeciesVote> votes) {
    final entries = votes.entries.toList()
      ..sort((a, b) {
        final countCompare = b.value.count.compareTo(a.value.count);
        if (countCompare != 0) return countCompare;
        final validatedCompare = b.value.validatedCount.compareTo(
          a.value.validatedCount,
        );
        if (validatedCompare != 0) return validatedCompare;
        return a.key.compareTo(b.key);
      });
    return entries.first.key;
  }

  bool _isFallbackSpecies(String species) {
    final normalized = species.trim();
    if (normalized.isEmpty || normalized == '空') return true;
    if (normalized.toLowerCase() == 'empty') return true;
    return const {'Unknown', '未检测', '错误', '需人工校验'}.contains(species);
  }

  List<String> _splitGroupSpeciesNames(String speciesName) {
    return speciesName
        .replaceAll('，', ',')
        .replaceAll('、', ',')
        .split(',')
        .map((name) => name.trim())
        .where((name) => name.isNotEmpty)
        .toList();
  }

  bool _hasValidSpecies(DetectionItem item) {
    return _splitGroupSpeciesNames(
      _primarySpeciesAfterConfidenceFilter(item),
    ).any((species) => !_isFallbackSpecies(species));
  }

  DetectionItem _preferredGroupItem(_ValidationMediaGroup group) {
    final key = _selectedBucketKey;
    final annotationKind =
        key != null && key.endsWith('::annotation_review::conflict')
        ? 'conflict'
        : key != null && key.endsWith('::annotation_review::risk')
        ? 'risk'
        : null;
    if (annotationKind != null) {
      DetectionItem? matchingFallback;
      for (final item in group.items) {
        if (annotationReviewFor(item)?.kindValue != annotationKind) continue;
        if (_isImage(item)) return item;
        matchingFallback ??= item;
      }
      if (matchingFallback != null) return matchingFallback;
    }
    if (key != null && key.contains('::fp::')) {
      for (final item in group.items) {
        if (item.detectionBoxes.any(
          (box) => box.isSuspect && key.endsWith(_reviewKey(item, box)),
        )) {
          return item;
        }
      }
    }
    DetectionItem? firstImage;
    DetectionItem? firstValid;
    for (final item in group.items) {
      final isImage = _isImage(item);
      final hasValidSpecies = _hasValidSpecies(item);
      if (isImage && hasValidSpecies) return item;
      firstImage ??= isImage ? item : null;
      firstValid ??= hasValidSpecies ? item : null;
    }
    return firstValid ?? firstImage ?? group.items.first;
  }

  bool _isItemValidated(DetectionItem item) {
    return item.effectiveReview.completed;
  }

  String _groupHeaderTitle(_ValidationFileRow row) {
    final species = _groupSpeciesLabel(row.group);
    return '$species · ${row.group.items.length} 个文件';
  }

  String _groupHeaderSubtitle(_ValidationFileRow row) {
    final state = row.groupExpanded ? '已展开' : '已折叠';
    return '${_groupOrdinalLabel(row)} · $state';
  }

  String _fileListSubtitle(_ValidationFileRow row) {
    final result = _finalResultLabel(row.item);
    final label = switch (row.item.effectiveReview) {
      ReviewState.partial => '部分校验 · $result',
      ReviewState.review => '待复核 · $result',
      ReviewState.pending when row.item.sampledWithoutTarget => '抽帧未检出',
      _ => result,
    };
    if (!widget.autoGroup) return label;
    if (_useCollapsedGroups && row.group.items.length > 1) {
      final state = row.groupExpanded ? '已展开' : '已折叠';
      final groupSize = row.group.items.length;
      if (row.groupExpanded) {
        return '${_groupOrdinalLabel(row)} · $state · $label';
      }
      return '${_groupOrdinalLabel(row)} · $state $groupSize 个文件 · $label';
    }
    return '${_groupOrdinalLabel(row)} · $label';
  }

  String _groupOrdinalLabel(_ValidationFileRow row) {
    final total = _bucketCacheGroupCount;
    final current = row.groupIndex + 1;
    if (total <= 0) return '第 $current 组';
    return '第 $current/$total 组';
  }

  List<DetectionItem> _sortValidationItems(List<DetectionItem> items) =>
      sortMediaItemsForDisplay(items);

  DateTime? _mediaSortTimestamp(DetectionItem item) {
    final dateText = item.groupingTime.dateTaken?.trim() ?? '';
    final timeText = item.groupingTime.timeTaken?.trim() ?? '';
    final modifiedAt = item.groupingTime.modifiedAt?.trim() ?? '';
    final cacheKey = '$dateText\u001d$timeText\u001d$modifiedAt';
    final cached = _mediaTimestampCache[item.path];
    if (cached != null && cached.cacheKey == cacheKey) {
      return cached.timestamp;
    }

    final timestamp = mediaSortTimestamp(item);
    _mediaTimestampCache[item.path] = _MediaTimestampCacheEntry(
      cacheKey: cacheKey,
      timestamp: timestamp,
    );
    return timestamp;
  }

  double _thresholdForSpecies(String species) {
    return SpeciesValidationScreenState._savedConfidenceSettings[species] ??
        SpeciesValidationScreenState
            ._savedConfidenceSettings[SpeciesValidationScreenState
            ._globalSpecies] ??
        0.25;
  }

  String _speciesFilterFor(DetectionItem item, {required bool dino}) {
    if (dino ||
        widget.classificationModelPath?.endsWith('.neri.json') == true) {
      return SpeciesValidationScreenState._globalSpecies;
    }
    return detectionSpeciesOptions(
          item,
          globalOption: SpeciesValidationScreenState._globalSpecies,
        ).contains(_selectedSpeciesFilter)
        ? _selectedSpeciesFilter
        : SpeciesValidationScreenState._globalSpecies;
  }

  DetectionBox? _boxAfterConfidenceFilter(
    DetectionBox box, {
    required bool dino,
  }) {
    if (dino || isDinoDecision(box)) {
      final finalBox = dinoFinalBox(box);
      return finalBox.species == '空' ? null : finalBox;
    }
    if (box.hasHumanLabel) return box.species == '空' ? null : box;
    if (box.candidates.isNotEmpty) {
      for (final candidate in box.candidates) {
        final species = candidate['name']?.toString().trim() ?? '';
        if (species.isEmpty) continue;
        final confidence = candidateConfidence(candidate);
        if (confidence < _thresholdForSpecies(species)) continue;
        return DetectionBox(
          species: species,
          confidence: confidence,
          bbox: box.bbox,
          frameIndex: box.frameIndex,
          timestamp: box.timestamp,
          trackId: box.trackId,
          candidates: box.candidates,
          observationId: box.observationId,
          registryId: box.registryId,
          predictedSpecies: box.predictedSpecies,
          feedbackStatus: box.feedbackStatus,
          rejectionCluster: box.rejectionCluster,
        );
      }
      return null;
    }

    final confidence = box.confidence;
    if (confidence != null && confidence < _thresholdForSpecies(box.species)) {
      return null;
    }
    return box;
  }

  Map<dynamic, dynamic>? _classificationCandidateAfterConfidence(
    DetectionItem item,
  ) {
    final rawCandidates = item.detectionData['分类候选项'];
    if (rawCandidates is! List) return null;
    for (final candidate in rawCandidates) {
      if (candidate is! Map) continue;
      final species = candidate['name']?.toString().trim() ?? '';
      if (species.isEmpty) continue;
      if (candidateConfidence(candidate) >= _thresholdForSpecies(species)) {
        return candidate;
      }
    }
    return null;
  }

  List<DetectionBox> _filteredBoxes(DetectionItem item) {
    final settings = (
      _selectedSpeciesFilter,
      _confidenceSettingsSignature,
      _minFrameRatio,
    );
    if (identical(_visibleBoxesItem, item) &&
        _visibleBoxesSettings == settings) {
      return _visibleBoxes;
    }
    final dino = isDinoItem(item);
    final trackFrameCounts = _trackFrameCountsForFilter(item);
    final selectedSpeciesFilter = _speciesFilterFor(item, dino: dino);
    final filtered = <DetectionBox>[];
    final boxes = item.detectionBoxes;
    for (var index = 0; index < boxes.length; index++) {
      final originalBox = _withSynthesizedDinoV3ObservationId(
        item,
        boxes[index],
        index,
      );
      final box = _boxAfterConfidenceFilter(originalBox, dino: dino);
      if (box == null) continue;
      final matchesSpecies =
          selectedSpeciesFilter ==
              SpeciesValidationScreenState._globalSpecies ||
          box.species == selectedSpeciesFilter;
      if (matchesSpecies &&
          _passesMinFrameRatioFilter(item, box, trackFrameCounts) &&
          box.bbox.length >= 4) {
        filtered.add(box);
      }
    }
    _visibleBoxesItem = item;
    _visibleBoxesSettings = settings;
    _visibleBoxes = filtered;
    return filtered;
  }

  List<DetectionBox> _confidenceFilteredBoxes(DetectionItem item) {
    // Empty frames cannot contribute a detection or a rejection cluster.
    if (item.detectionBoxes.isEmpty) return const [];
    final dino = isDinoItem(item);
    final trackFrameCounts = _trackFrameCountsForFilter(item);
    final filtered = <DetectionBox>[];
    final boxes = item.detectionBoxes;
    for (var index = 0; index < boxes.length; index++) {
      final originalBox = _withSynthesizedDinoV3ObservationId(
        item,
        boxes[index],
        index,
      );
      final box = _boxAfterConfidenceFilter(originalBox, dino: dino);
      if (box != null &&
          !box.autoExcluded &&
          _passesMinFrameRatioFilter(item, box, trackFrameCounts) &&
          box.bbox.length >= 4) {
        filtered.add(box);
      }
    }
    return filtered;
  }

  double get _minFrameRatio => widget.minFrameRatio.clamp(0.0, 1.0).toDouble();

  Map<String, int>? _trackFrameCountsForFilter(DetectionItem item) {
    if (!_isVideo(item) || _minFrameRatio <= 0) return null;
    final counts = <String, int>{};
    for (final box in item.detectionBoxes) {
      final trackId = box.trackId?.trim();
      if (trackId == null || trackId.isEmpty) continue;
      counts[trackId] = (counts[trackId] ?? 0) + 1;
    }
    return counts.isEmpty ? null : counts;
  }

  bool _passesMinFrameRatioFilter(
    DetectionItem item,
    DetectionBox box,
    Map<String, int>? trackFrameCounts,
  ) {
    if (box.feedbackStatus == 'confirmed' ||
        box.feedbackStatus == 'image_label' ||
        !_isVideo(item) ||
        _isManualDetection(item) ||
        _minFrameRatio <= 0) {
      return true;
    }
    final trackId = box.trackId?.trim();
    if (trackId == null || trackId.isEmpty || trackFrameCounts == null) {
      return true;
    }
    final totalFrames = _totalFramesProcessed(item);
    final threshold = totalFrames * _minFrameRatio;
    return (trackFrameCounts[trackId] ?? 0) >= threshold;
  }

  double _totalFramesProcessed(DetectionItem item) {
    final raw = item.detectionData['total_frames_processed'];
    if (raw is num && raw > 0) return raw.toDouble();
    final parsed = double.tryParse(raw?.toString() ?? '');
    if (parsed != null && parsed > 0) return parsed;
    return 1;
  }

  bool _isManualDetection(DetectionItem item) {
    return item.detectionData['最低置信度'] == '人工校验' ||
        item.detectionData['image_annotation'] is Map;
  }

  double? _itemConfidence(DetectionItem item) {
    if (item.confidence != null) return item.confidence;
    final raw = item.detectionData['最低置信度'];
    if (raw is num) return raw.toDouble();
    return double.tryParse(raw?.toString() ?? '');
  }

  bool _isFilteredOutByConfidence(DetectionItem item) {
    if (_isManualDetection(item)) return false;
    if (_confidenceFilteredBoxes(item).isNotEmpty) return false;
    if (item.detectionBoxes.any((box) => box.bbox.length >= 4)) return true;
    final classificationCandidates = item.detectionData['分类候选项'];
    if (classificationCandidates is List &&
        classificationCandidates.isNotEmpty) {
      return _classificationCandidateAfterConfidence(item) == null;
    }
    final confidence = _itemConfidence(item);
    return confidence != null &&
        confidence < _thresholdForSpecies(_primarySpecies(item));
  }

  bool _isFilteredOutByVisibleFilters(
    DetectionItem item,
    List<DetectionBox> visibleBoxes,
  ) {
    if (_isManualDetection(item) || visibleBoxes.isNotEmpty) return false;
    if (item.detectionBoxes.any((box) => box.bbox.length >= 4)) return true;
    final classificationCandidates = item.detectionData['分类候选项'];
    if (classificationCandidates is List &&
        classificationCandidates.isNotEmpty) {
      return _classificationCandidateAfterConfidence(item) == null;
    }
    final confidence = _itemConfidence(item);
    return confidence != null &&
        confidence < _thresholdForSpecies(_primarySpecies(item));
  }

  String _primarySpeciesAfterConfidenceFilter(DetectionItem item) {
    if (item.effectiveReview == ReviewState.empty) return '空';
    if (_isManualDetection(item)) return _primarySpecies(item);

    final boxes = _confidenceFilteredBoxes(item);
    if (boxes.isNotEmpty) {
      final counts = _isVideo(item)
          ? _trackCountsBySpecies(boxes)
          : _boxCountsBySpecies(boxes);
      final species = counts.keys
          .map((name) => name.trim())
          .where((name) => name.isNotEmpty)
          .toList();
      if (species.isNotEmpty) return species.join(',');
    }

    final classificationCandidates = item.detectionData['分类候选项'];
    if (classificationCandidates is List &&
        classificationCandidates.isNotEmpty) {
      final candidate = _classificationCandidateAfterConfidence(item);
      return candidate?['name']?.toString().trim().isNotEmpty == true
          ? candidate!['name'].toString().trim()
          : '空';
    }

    if (_isFilteredOutByConfidence(item)) return '空';
    return _primarySpecies(item);
  }

  String _finalResultLabel(DetectionItem item) {
    if (_isSkippedUnrecognizedVideo(item)) return _skippedVideoGroupLabel(item);
    final filteredSpecies = _primarySpeciesAfterConfidenceFilter(item);
    final primarySpecies = _primarySpecies(item);
    if (filteredSpecies == '空' || filteredSpecies != primarySpecies) {
      return filteredSpecies;
    }

    final finalSpecies = item.detectionData['物种名称']?.toString().trim();
    if (finalSpecies != null && finalSpecies.isNotEmpty) {
      return finalSpecies;
    }

    final species = item.species
        .map((name) => name.trim())
        .where((name) => name.isNotEmpty && name != 'Unknown')
        .toList();
    if (species.isNotEmpty) return species.join('、');

    final boxSpecies = item.detectionBoxes
        .map((box) => box.species.trim())
        .where((name) => name.isNotEmpty && name != 'Unknown')
        .toSet()
        .toList();
    return boxSpecies.isEmpty ? item.fileType : boxSpecies.join('、');
  }

  String _primarySpecies(DetectionItem item) {
    final raw = item.detectionData['物种名称'];
    if (raw != null && raw.toString().trim().isNotEmpty) {
      return raw.toString().trim();
    }
    if (item.species.isNotEmpty) return item.species.join(',');
    final boxSpecies = item.detectionBoxes
        .map((box) => box.species.trim())
        .where((name) => name.isNotEmpty && name != 'Unknown')
        .toSet()
        .toList();
    if (boxSpecies.isNotEmpty) return boxSpecies.join(',');
    if (item.error != null) return '错误';
    return '未检测';
  }

  List<String> _quickMarkSpecies(DetectionItem _) {
    final configuredQuickSpecies = widget.quickMarkSpecies.isEmpty
        ? SpeciesValidationScreenState._quickSpecies
        : widget.quickMarkSpecies;
    final ordered = widget.autoSortQuickMarks
        ? autoSortedQuickMarks(
            configuredMarks: configuredQuickSpecies,
            usageCounts: widget.quickMarkUsageCounts,
            recentHistory: widget.quickMarkRecentHistory,
            sessionHistory: _sessionQuickMarkHistory,
          )
        : configuredQuickSpecies;
    return _uniqueSpecies([
      ...ordered,
      ...configuredQuickSpecies,
      ...widget.quickMarkRecentHistory.reversed,
      ...widget.quickMarkUsageCounts.keys,
      ...SpeciesValidationScreenState._quickSpecies,
    ]).take(configuredQuickSpecies.length).toList();
  }

  Map<String, int> _speciesUsageCounts() {
    final counts = Map<String, int>.from(widget.quickMarkUsageCounts);
    for (final species in _sessionQuickMarkHistory) {
      final cleaned = species.trim();
      if (cleaned.isEmpty || cleaned == 'Unknown' || cleaned == '空') {
        continue;
      }
      counts[cleaned] = (counts[cleaned] ?? 0) + 1;
    }
    return counts;
  }

  void _notifyQuickMarkUsed(String speciesName) {
    try {
      unawaited(widget.onQuickMarkUsed(speciesName).catchError((_) {}));
    } catch (_) {}
  }

  void _notifyQuickMarkReverted(Iterable<String> speciesNames) {
    final names = speciesNames.toList();
    if (names.isEmpty) return;
    try {
      unawaited(widget.onQuickMarkReverted(names.join(',')).catchError((_) {}));
    } catch (_) {}
  }

  void _revertSessionQuickMarkHistory(Iterable<String> speciesNames) {
    for (final species in speciesNames) {
      for (
        var index = _sessionQuickMarkHistory.length - 1;
        index >= 0;
        index--
      ) {
        if (_sessionQuickMarkHistory[index].trim() == species) {
          _sessionQuickMarkHistory.removeAt(index);
          break;
        }
      }
    }
  }

  List<String> _uniqueSpecies(Iterable<String> values) {
    final seen = <String>{};
    final result = <String>[];
    for (final value in values) {
      final species = value.trim();
      if (species.isEmpty ||
          species == 'Unknown' ||
          species == '空' ||
          seen.contains(species)) {
        continue;
      }
      seen.add(species);
      result.add(species);
    }
    return result;
  }

  _DetectionSummary _summaryFor(
    DetectionItem item,
    List<DetectionBox> visibleBoxes,
  ) {
    if (_isSkippedUnrecognizedVideo(item)) {
      final summary = _DetectionSummary(
        species: _skippedVideoGroupLabel(item),
        count: '',
        type: '视频',
        confidence: '已跳过',
      );
      return _pendingSummaryFor(item, summary) ?? summary;
    }
    var species = _primarySpeciesAfterConfidenceFilter(item);
    var count = item.detectionData['物种数量']?.toString() ?? '';
    var confidence = item.detectionData['最低置信度']?.toString() ?? '';
    final classificationCandidate = _classificationCandidateAfterConfidence(
      item,
    );
    if (classificationCandidate != null && item.detectionBoxes.isEmpty) {
      confidence = candidateConfidence(
        classificationCandidate,
      ).toStringAsFixed(2);
      count = '1';
    }

    final imageAnnotation = item.detectionData['image_annotation'];
    final hasManualAnnotation = _isManualDetection(item);
    if (!hasManualAnnotation && visibleBoxes.any((box) => box.autoExcluded)) {
      visibleBoxes = visibleBoxes.where((box) => !box.autoExcluded).toList();
    }

    if (visibleBoxes.isNotEmpty && !hasManualAnnotation) {
      final counts = _isVideo(item)
          ? _trackCountsBySpecies(visibleBoxes)
          : _boxCountsBySpecies(visibleBoxes);
      final confidences = <double>[];
      for (final box in visibleBoxes) {
        if (box.confidence != null) confidences.add(box.confidence!);
      }
      species = counts.keys.join(',');
      count = counts.values.join(',');
      if (confidences.isNotEmpty) {
        confidence = confidences
            .reduce((a, b) => a < b ? a : b)
            .toStringAsFixed(2);
      }
    } else if (_isFilteredOutByVisibleFilters(item, visibleBoxes)) {
      species = '空';
      count = '空';
    }

    if (count.trim().isEmpty && imageAnnotation is Map) {
      count = imageAnnotation['count']?.toString().trim() ?? '';
    }
    if (count.trim().isEmpty) {
      count = species == '空'
          ? '空'
          : (visibleBoxes.isEmpty ? '未知' : visibleBoxes.length.toString());
    }
    if (confidence.trim().isEmpty) {
      confidence = item.confidence?.toStringAsFixed(2) ?? 'N/A';
    }

    if (item.effectiveReview == ReviewState.empty) {
      species = '空';
      count = '空';
    }
    final summary = _DetectionSummary(
      species: species,
      count: count,
      type: _typeLabel(species, item),
      confidence: item.reviewSummary(confidence),
    );
    return _pendingSummaryFor(item, summary) ?? summary;
  }

  _DetectionSummary? _pendingSummaryFor(
    DetectionItem item,
    _DetectionSummary baseSummary,
  ) {
    if (_pendingItemPath != item.path ||
        (_pendingSpeciesNames.isEmpty && _pendingQuantities.isEmpty)) {
      return null;
    }

    final typeSpecies = _pendingSpeciesNames.join(',');
    return _DetectionSummary(
      species: _pendingSpeciesNames.isEmpty
          ? baseSummary.species
          : _pendingSpeciesNames.join('，'),
      count: _pendingQuantities.isEmpty ? '' : _pendingQuantities.join('，'),
      type: typeSpecies.isEmpty ? baseSummary.type : _typeLabel(typeSpecies),
      confidence: baseSummary.confidence,
    );
  }

  String _typeLabel(String species, [DetectionItem? item]) {
    final manualType = item?.detectionData['物种类型']?.toString().trim();
    if (manualType != null && manualType.isNotEmpty) return manualType;
    if (species == '空' || species == '未知鸟' || species == '未检测') return '空';
    final matchedTypes = species
        .split(',')
        .map((name) => name.trim())
        .where((name) => name.isNotEmpty)
        .map((name) => widget.speciesTypes[name] ?? '')
        .where((speciesType) => speciesType.isNotEmpty)
        .toSet()
        .toList();
    if (matchedTypes.isNotEmpty) return matchedTypes.join(',');
    if (species.contains('人') || species.contains('牧民')) return '人员';
    return '待补全';
  }

  String _otherDialogCount(
    DetectionItem item,
    List<DetectionBox> visibleBoxes,
    _DetectionSummary summary,
  ) {
    if (visibleBoxes.isEmpty) {
      return item.detectionData['物种数量']?.toString() ?? summary.count;
    }
    final counts = _isVideo(item)
        ? _trackCountsBySpecies(visibleBoxes)
        : _boxCountsBySpecies(visibleBoxes);
    if (counts.isEmpty) return summary.count;
    return counts.values.join(',');
  }

  bool _isVideo(DetectionItem item) {
    return isVideoFileType(item.fileType);
  }

  bool _isSkippedUnrecognizedVideo(DetectionItem item) {
    if (normalizeVideoProcessingMode(widget.videoMode) !=
            videoProcessingModeSkip ||
        !_isVideo(item) ||
        item.error != null ||
        item.effectiveReview != ReviewState.pending ||
        _isManualDetection(item) ||
        item.isSequencePending ||
        isDinoItem(item) ||
        item.detectionBoxes.isNotEmpty ||
        item.confidence != null) {
      return false;
    }
    final data = item.detectionData;
    if (data['detection_completed'] == true ||
        (data['检测时间']?.toString().trim().isNotEmpty ?? false) ||
        (data['最低置信度']?.toString().trim().isNotEmpty ?? false) ||
        (data['检测框'] is List && (data['检测框'] as List).isNotEmpty) ||
        (data['分类候选项'] is List && (data['分类候选项'] as List).isNotEmpty)) {
      return false;
    }
    const placeholders = {'', 'Unknown', '未检测', '未识别'};
    return item.species.every((name) => placeholders.contains(name.trim())) &&
        placeholders.contains(data['物种名称']?.toString().trim() ?? '');
  }

  String _bucketSpeciesForItem(DetectionItem item) =>
      _isSkippedUnrecognizedVideo(item)
      ? '已跳过视频'
      : _primarySpeciesAfterConfidenceFilter(item);

  String _skippedVideoGroupLabel(DetectionItem item) {
    final group = _bucketCacheGroupByPath[item.path]?.group;
    return group == null ? '已跳过视频' : _groupSpeciesLabel(group);
  }

  Map<String, int> _boxCountsBySpecies(List<DetectionBox> boxes) {
    final counts = <String, int>{};
    for (final box in boxes) {
      counts[box.species] = (counts[box.species] ?? 0) + 1;
    }
    return counts;
  }

  Map<String, int> _trackCountsBySpecies(List<DetectionBox> boxes) {
    final trackVotes = <String, Map<String, int>>{};
    final fallbackCounts = <String, int>{};
    for (final box in boxes) {
      final trackId = box.trackId?.trim();
      if (trackId == null || trackId.isEmpty) {
        fallbackCounts[box.species] = (fallbackCounts[box.species] ?? 0) + 1;
        continue;
      }
      final votes = trackVotes.putIfAbsent(trackId, () => <String, int>{});
      votes[box.species] = (votes[box.species] ?? 0) + 1;
    }

    final counts = <String, int>{};
    for (final votes in trackVotes.values) {
      final species = votes.entries
          .reduce((a, b) => a.value >= b.value ? a : b)
          .key;
      counts[species] = (counts[species] ?? 0) + 1;
    }
    for (final entry in fallbackCounts.entries) {
      counts[entry.key] = (counts[entry.key] ?? 0) + entry.value;
    }
    return counts;
  }
}
