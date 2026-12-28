part of 'species_validation_screen.dart';

extension _SpeciesBucketSelection on SpeciesValidationScreenState {
  bool _bucketSelected(_SpeciesBucket bucket) =>
      bucket.key == _selectedBucketKey || _multiBucketKeys.contains(bucket.key);

  void _clearBucketSelection() {
    _multiBucketKeys.clear();
    _bucketSelectionAnchor = null;
  }

  void _pruneBucketSelection(List<_SpeciesBucket> buckets) {
    if (_multiBucketKeys.isEmpty) return;
    _multiBucketKeys.retainAll(buckets.map((b) => b.key));
    if (_multiBucketKeys.length < 2 ||
        !_multiBucketKeys.contains(_selectedBucketKey)) {
      _clearBucketSelection();
    }
  }

  DetectionItem _firstBucketItem(_SpeciesBucket bucket) {
    final group = bucket.groups.first;
    if (_useCollapsedGroups &&
        group.items.length > 1 &&
        !_expandedGroupSignatures.contains(group.signature)) {
      return _preferredGroupItem(group, bucketKey: bucket.key);
    }
    if (bucket.isAnnotationReview) {
      return bucket.items.firstWhere(
        (item) =>
            annotationReviewFor(item)?.kindValue == bucket.annotationReviewKind,
        orElse: () => bucket.items.first,
      );
    }
    if (bucket.isFalsePositive) {
      return bucket.items.firstWhere(
        (item) => item.detectionBoxes.any(
          (box) => _matchesFixedBucket(bucket.key, (item: item, box: box)),
        ),
        orElse: () => bucket.items.first,
      );
    }
    return bucket.items.first;
  }

  void _chooseBucket(
    List<_SpeciesBucket> buckets,
    int index, {
    bool toggle = false,
    bool range = false,
  }) {
    final clicked = buckets[index];
    final current = _selectedBucketKey;
    final selected = <String>{
      ..._multiBucketKeys,
      if (current != null) current,
    };
    var active = clicked;
    var anchor = _bucketSelectionAnchor ?? current;
    if (range) {
      final start = buckets.indexWhere((b) => b.key == anchor);
      if (!toggle) selected.clear();
      if (start < 0) {
        anchor = clicked.key;
        selected.add(clicked.key);
      } else {
        final first = start < index ? start : index;
        final last = start < index ? index : start;
        selected.addAll(buckets.getRange(first, last + 1).map((b) => b.key));
      }
    } else if (toggle) {
      if (selected.length > 1 && selected.remove(clicked.key)) {
        active = buckets.firstWhere(
          (b) => b.key == (current == clicked.key ? selected.last : current),
        );
      } else {
        selected.add(clicked.key);
      }
      anchor = active.key;
    } else {
      selected
        ..clear()
        ..add(clicked.key);
      anchor = clicked.key;
    }
    final first = active.key == current ? null : _firstBucketItem(active);
    _setState(() {
      _activeList = _ValidationListFocus.species;
      _bucketSelectionAnchor = anchor;
      _multiBucketKeys.clear();
      if (selected.length > 1) _multiBucketKeys.addAll(selected);
      if (first == null) return;
      _selectedBucketKey = active.key;
      _selectedPath = first.path;
      _selectedPaths
        ..clear()
        ..add(first.path);
      _selectionAnchorPath = first.path;
      _setSelectedGroupFromPath(first.path, buckets: buckets);
      _resetPendingMark();
    });
    if (first != null) unawaited(widget.onLoadMetadata(first));
  }

  List<Widget> _selectedBucketActions(List<_SpeciesBucket> buckets) {
    final selected = buckets
        .where((b) => _multiBucketKeys.contains(b.key))
        .toList();
    final files = <String, DetectionItem>{};
    final eligible = <String, DetectionItem>{};
    final confirmable = <String, DetectionItem>{};
    for (final bucket in selected) {
      for (final source in bucket.items) {
        final item = _bucketCacheItemByPath[source.path] ?? source;
        files[item.path] = item;
        // A rule, cluster or anomaly can refer to just one animal in a file.
        if (bucket.isValidated ||
            bucket.isAnnotationReview ||
            _canReviewRejections(bucket) ||
            _isItemValidated(item) ||
            item.validated == true ||
            _isManualDetection(item) ||
            _groupItemBlocksCompletion(item) ||
            item.isSequencePending ||
            item.isCachedPreview ||
            annotationReviewFor(item) != null ||
            item.detectionBoxes.any(
              (b) =>
                  b.isSuspect ||
                  b.falsePositiveProtected ||
                  b.sequencePending == true ||
                  b.labelSource == 'image_annotation' ||
                  (!b.hasHumanLabel &&
                      b.feedbackStatus?.isNotEmpty == true &&
                      b.feedbackStatus != 'unverified'),
            )) {
          continue;
        }
        if (item.detectionBoxes.any((box) => box.hasHumanLabel)) {
          // Confirm existing, resolved labels. Never offer a whole-image
          // overwrite or redetection for a partially reviewed file.
          if (item.effectiveReview == ReviewState.partial &&
              item.detectionBoxes.every(
                (box) =>
                    !_isRejectedSpeciesName(box.species) &&
                    (box.hasHumanLabel ||
                        (box.accepted != false &&
                            !_isFallbackSpecies(box.species) &&
                            _isCountableBox(box))),
              )) {
            confirmable[item.path] = item;
          }
          continue;
        }
        confirmable[item.path] = item;
        eligible[item.path] = item;
      }
    }
    final skipped = files.length - confirmable.length;
    final partial = confirmable.length - eligible.length;
    return [
      MenuItemButton(
        key: const ValueKey('species-combined-review'),
        onPressed:
            _marking ||
                _interactionBlocked ||
                !selected.any((b) => !b.isValidated && !b.isAnnotationReview)
            ? null
            : () => unawaited(_reviewSelectedBuckets(selected)),
        leadingIcon: const Icon(Icons.fact_check_outlined),
        child: Text('合并审核（${selected.length} 项 · ${files.length} 个文件）'),
      ),
      if (skipped > 0)
        MenuItemButton(
          onPressed: null,
          child: Text('跳过 $skipped 个已校验、需审核或受保护的文件'),
        ),
      if (partial > 0)
        MenuItemButton(
          onPressed: null,
          child: Text('$partial 个部分校验文件仅可确认现有识别，保留人工框'),
        ),
      if (confirmable.isNotEmpty) ...[
        _validationMenuDivider,
        ..._fileBatchActions(
          eligible.values.toList(),
          correctItems: confirmable.values.toList(),
          skippedCorrect: skipped,
        ),
      ],
      _validationMenuDivider,
      MenuItemButton(
        key: const ValueKey('species-batch-clear'),
        leadingIcon: const Icon(Icons.deselect_rounded),
        onPressed: () => _setState(_clearBucketSelection),
        child: const Text('取消多选'),
      ),
    ];
  }

  Future<void> _reviewSelectedBuckets(List<_SpeciesBucket> selected) async {
    if (_marking || _interactionBlocked) return;
    final files = <String, DetectionItem>{};
    final plans = <_ReviewTarget, _BurstAnomalies>{};
    final seen = <String>{};
    for (final bucket in selected) {
      if (bucket.isValidated || bucket.isAnnotationReview) continue;
      for (final group in bucket.groups) {
        final current = [
          for (final item in group.items)
            _bucketCacheItemByPath[item.path] ?? item,
        ];
        for (final file in current) {
          files[file.path] = file;
        }
        final review = _canReviewRejections(bucket);
        final plan = review
            ? _burstAnomalies(
                current,
                fixedBucketKey: bucket.isFalsePositive ? bucket.key : null,
              )
            : _BurstAnomalies();
        if (!review) {
          for (final t in _scopeFor(current).targets('animals', null)) {
            if (t.box.isSuspect ||
                _unresolvedAnimal(t.box) ||
                !bucket.targets.species.contains(t.box.species.trim())) {
              continue;
            }
            final target = _resolveReviewId(t);
            plan.issues.putIfAbsent(target, () => {'所选物种'});
          }
        }
        for (final target in plan.issues.keys) {
          final id = target.box.observationId?.trim() ?? '';
          if (id.isEmpty || seen.contains(id)) continue;
          if (bucket.targets.clusters.isNotEmpty) {
            final label = _rejectionLabel(target.item, target.box);
            if (!label.targets.clusters.any(bucket.targets.clusters.contains) &&
                !bucket.targets.species.contains(label.title)) {
              continue;
            }
          }
          seen.add(id);
          plans[target] = plan;
        }
      }
    }
    await _reviewManualTargets(
      plans.keys,
      plans: plans,
      reviewFiles: files.values.toList(),
      selectedBucketCount: selected.length,
    );
  }
}
