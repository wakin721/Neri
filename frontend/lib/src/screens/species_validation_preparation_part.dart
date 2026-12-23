part of 'species_validation_screen.dart';

extension _SpeciesValidationPreparation on SpeciesValidationScreenState {
  void _startPreparation([String reason = 'retry']) {
    final generation = ++_preparationGeneration;
    _preparing = true;
    _preparationError = null;
    _preparationFuture = _prepareBuckets(generation, reason);
  }

  void _invalidateValidationRows({bool refreshGroupSignatures = false}) {
    _validationRowsRevision++;
    if (refreshGroupSignatures) {
      _selectedPaths.refreshGroupSignatures();
    }
  }

  bool get _requiresPreparation {
    if (widget.items.length >= 512) return true;
    final model = widget.classificationModelPath?.trim() ?? '';
    if (model.isEmpty) return false;
    final changed =
        _clusterModelPath != model ||
        _clusterRefreshVersion != widget.refreshVersion;
    return widget.items.any(
      (item) => item.detectionBoxes.any(
        (box) =>
            _isRejectedSpeciesName(box.species) &&
            box.observationId != null &&
            !box.observationId!.startsWith('dinov3:') &&
            !box.observationId!.startsWith('box:') &&
            (changed || !_rejectionClusters.containsKey(box.observationId)),
      ),
    );
  }

  Future<void> _loadRejectionClusters(
    List<DetectionItem> items,
    int generation,
    _ValidationWorkBudget budget,
  ) async {
    final model = widget.classificationModelPath?.trim() ?? '';
    if (_clusterModelPath != model ||
        _clusterRefreshVersion != widget.refreshVersion) {
      _rejectionClusters.clear();
      _clusterModelPath = model;
      _clusterRefreshVersion = widget.refreshVersion;
      _clusterLookupFailed = false;
    }
    if (model.isEmpty) return;
    final pendingIds = <String>{};
    for (var index = 0; index < items.length; index++) {
      for (final box in items[index].detectionBoxes) {
        if (_isRejectedSpeciesName(box.species) &&
            box.observationId != null &&
            !box.observationId!.startsWith('dinov3:') &&
            !box.observationId!.startsWith('box:') &&
            !_rejectionClusters.containsKey(box.observationId)) {
          pendingIds.add(box.observationId!);
        }
      }
      if (index % 128 == 0) await budget.checkpoint();
    }
    final ids = pendingIds.toList();
    try {
      for (var offset = 0; offset < ids.length; offset += 10000) {
        final batch = ids.sublist(
          offset,
          (offset + 10000).clamp(0, ids.length),
        );
        final resolved = await widget.apiClient.fetchDinoRejectionClusters(
          model,
          batch,
        );
        if (!mounted || generation != _preparationGeneration) return;
        for (final id in batch) {
          _rejectionClusters[id] = resolved[id];
        }
      }
      _clusterLookupFailed = false;
    } catch (error) {
      if (!mounted || generation != _preparationGeneration) return;
      _clusterLookupFailed = true;
      debugPrint('Unable to load rejection clusters: $error');
    }
  }

  Future<void> _prepareBuckets(int generation, String reason) async {
    final items = widget.items;
    final timing = StartupTiming(logFileName: 'validation_timing.log');
    timing.mark('prepare_start items=${items.length} reason=$reason');
    final budget = _ValidationWorkBudget(
      () => !mounted || generation != _preparationGeneration,
    );
    try {
      // Yield before any large traversal so the loading frame reaches paint.
      await Future<void>.delayed(Duration.zero);
      await budget.checkpoint(force: true);
      await _loadRejectionClusters(items, generation, budget);
      timing.mark('prepare_clusters_ready');
      await budget.checkpoint(force: true);
      final indices = await mediaDisplayIndicesAsync(
        items,
        byDirectory: widget.autoGroup,
      );
      await budget.checkpoint(force: true);
      final ordered = <DetectionItem>[];
      for (final index in indices) {
        ordered.add(items[index]);
        if (ordered.length % 128 == 0) await budget.checkpoint();
      }
      final groups = <_ValidationMediaGroup>[];
      int? inferred;
      if (widget.autoGroup) {
        final gapThreshold = Duration(
          seconds: widget.autoGroupGapSeconds.clamp(1, 3600),
        );
        final counts = <int, int>{};
        var runLength = 0;
        DetectionItem? previous;
        void finishRun() {
          if (runLength == 0) return;
          final size = runLength.clamp(1, 20);
          counts[size] = (counts[size] ?? 0) + 1;
          runLength = 0;
        }

        for (var i = 0; i < ordered.length; i++) {
          final item = ordered[i];
          if (previous != null &&
              (File(previous.path).parent.path != File(item.path).parent.path ||
                  (_mediaGap(previous, item) ?? Duration.zero) >=
                      gapThreshold)) {
            finishRun();
          }
          if (_isImage(item)) runLength++;
          previous = item;
          if (i % 128 == 0) await budget.checkpoint();
        }
        finishRun();
        final entries = counts.entries.toList()
          ..sort((a, b) {
            final comparison = b.value.compareTo(a.value);
            return comparison != 0 ? comparison : b.key.compareTo(a.key);
          });
        inferred = entries.isEmpty
            ? widget.autoGroupBurstSize.clamp(1, 20)
            : entries.first.key;
        final burst = widget.autoGroupDetectBurst
            ? inferred
            : widget.autoGroupBurstSize.clamp(1, 20);
        var current = <DetectionItem>[];
        var currentPhotoCount = 0;
        for (var i = 0; i < ordered.length; i++) {
          final item = ordered[i];
          if (_shouldStartNewAutoGroup(
            current,
            item,
            burstSize: burst,
            currentPhotoCount: currentPhotoCount,
            gapThreshold: gapThreshold,
          )) {
            groups.add(_ValidationMediaGroup(current));
            current = <DetectionItem>[];
            currentPhotoCount = 0;
          }
          current.add(item);
          if (_isImage(item)) currentPhotoCount++;
          if (i % 128 == 0) await budget.checkpoint();
        }
        if (current.isNotEmpty) groups.add(_ValidationMediaGroup(current));
      } else {
        for (var i = 0; i < ordered.length; i++) {
          groups.add(_ValidationMediaGroup([ordered[i]]));
          if (i % 128 == 0) await budget.checkpoint();
        }
      }
      final bucketMap = <String, _SpeciesBucket>{};
      final labels = <String, String>{};
      final groupIndices = <String, int>{};
      for (var i = 0; i < groups.length; i++) {
        final group = groups[i];
        final species = widget.autoGroup
            ? _primarySpeciesForGroup(group)
            : _bucketSpeciesForItem(group.items.first);
        final groupLabels = _clusterBucketLabels(group, species);
        labels[group.signature] =
            widget.autoGroup && _usesDinoClusterGrouping(group)
            ? groupLabels.map((e) => e.title).join('、')
            : species;
        groupIndices[group.signature] = i;
        for (final label in _withReviewLabels(group, groupLabels)) {
          final validated = _groupCompleteForBucket(group, label);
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
          bucket.items.addAll(group.items);
          bucket.groups.add(group);
        }
        if (i % 128 == 0) await budget.checkpoint();
      }
      final buckets = bucketMap.values.toList()..sort(_SpeciesBucket.compare);
      final itemByPath = <String, DetectionItem>{};
      final itemIndices = <String, int>{};
      final paths = <String>[];
      final signatures = <String>[];
      for (var i = 0; i < items.length; i++) {
        final item = items[i];
        paths.add(item.path);
        signatures.add(
          [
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
        );
        itemByPath[item.path] = item;
        itemIndices[item.path] = i;
        if (i % 128 == 0) await budget.checkpoint();
      }
      final groupByPath = <String, _ValidationGroupIndexEntry>{};
      final groupBySignature = <String, _ValidationMediaGroup>{};
      var traversed = 0;
      for (final bucket in buckets) {
        for (final group in bucket.groups) {
          groupBySignature[group.signature] = group;
          final entry = _ValidationGroupIndexEntry(
            index: groupIndices[group.signature]!,
            group: group,
            signature: group.signature,
          );
          for (final item in group.items) {
            groupByPath[item.path] = entry;
            if (++traversed % 128 == 0) await budget.checkpoint();
          }
        }
      }
      var pruned = 0;
      for (final path in _mediaTimestampCache.keys.toList()) {
        if (!itemByPath.containsKey(path)) _mediaTimestampCache.remove(path);
        if (++pruned % 128 == 0) await budget.checkpoint();
      }
      final pathSignature = paths.join('\u001f');
      final groupingSignature = signatures.join('\u001f');
      await budget.checkpoint(force: true);
      // Everything above is private working data. Publish one complete cache
      // only after confirming that its source/configuration is still current.
      _captureSelectionContextSnapshot();
      final expanded = _snapshotExpandedGroupPaths();
      final selectedPaths = _snapshotSelectedGroupPaths();
      final previousSelectedPath = _selectedPath;
      _bucketCacheAutoGroup = widget.autoGroup;
      _bucketCacheVideoMode = normalizeVideoProcessingMode(widget.videoMode);
      _bucketCacheAutoGroupDetectBurst = widget.autoGroupDetectBurst;
      _bucketCacheBurstSize = widget.autoGroupBurstSize;
      _bucketCacheGapSeconds = widget.autoGroupGapSeconds;
      _bucketCacheConfidenceSignature = _confidenceSettingsSignature;
      _bucketCacheMinFrameRatio = _minFrameRatio;
      _bucketCacheRefreshVersion = widget.refreshVersion;
      _bucketCacheItemsIdentity = items;
      _bucketCachePathSignature = pathSignature;
      _bucketCacheGroupingSignature = groupingSignature;
      _bucketCache = buckets;
      _bucketCacheGroupCount = groups.length;
      _bucketCacheOrderedGroups = groups;
      _bucketCacheGroupIndexBySignature = groupIndices;
      _bucketCacheItemByPath = itemByPath;
      _bucketCacheItemIndexByPath = itemIndices;
      _bucketCacheGroupByPath = groupByPath;
      _bucketCacheGroupBySignature = groupBySignature;
      _invalidateValidationRows(refreshGroupSignatures: true);
      // Only detail-only changes can arrive without superseding this generation.
      if (!identical(items, widget.items)) {
        _publishPreviewDetails({
          for (var i = 0; i < items.length; i++)
            if (!identical(items[i], widget.items[i]))
              items[i].path: widget.items[i],
        });
      }
      _groupSpeciesLabelCache
        ..clear()
        ..addAll(labels);
      _pendingValidationEchoPaths.clear();
      _deferredGroupSpecies.clear();
      _restoreGroupUiStateAfterRegroup(
        expandedGroupPaths: expanded,
        selectedGroupPaths: selectedPaths,
      );
      if (_selectedPath != null && _selectedPath != previousSelectedPath) {
        final nextSelected = itemByPath[_selectedPath!];
        if (nextSelected != null) {
          unawaited(widget.onLoadMetadata(nextSelected));
        }
      }
      _discardMarkHistoryForPaths(
        _markHistory
            .expand((entry) => entry.items)
            .map((item) => item.path)
            .where((path) => !itemByPath.containsKey(path))
            .toSet(),
      );
      _notifyAutoGroupInferredBurstSize(inferred);
      _setState(() => _preparing = false);
      timing.mark('prepare_ready groups=${groups.length}');
    } on _ValidationPreparationCancelled {
      timing.mark('prepare_cancelled');
      // A newer directory, metadata snapshot or disposal owns the UI now.
    } catch (error) {
      if (mounted && generation == _preparationGeneration) {
        _setState(() {
          _preparing = false;
          _preparationError = error;
        });
      }
    }
  }
}
