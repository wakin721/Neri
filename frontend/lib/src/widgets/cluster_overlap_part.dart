part of 'cluster_batch_review_dialog.dart';

extension _OverlapReview on _ClusterBatchReviewDialogState {
  ClusterReviewTarget _displayedFrame(ClusterReviewTarget target) {
    final group = _activeStack(target);
    if (group != null) {
      final own = group.where(
        (b) => b.owner == target && !widget.overlapCompanions.containsKey(b.id),
      );
      if (own.isEmpty) return target;
      final member = own.firstWhere(
        (b) => b.id == _focusedBox,
        orElse: () => own.first,
      );
      return _frameFor(member);
    }
    if (_anomalyFilter != _AnomalyFilter.overlap ||
        _overlaps.containsKey(target.observationId)) {
      return target;
    }
    return _linkedTargetsForId(target.observationId).firstWhere(
      (frame) => _overlaps.containsKey(frame.observationId),
      orElse: () => target,
    );
  }

  List<ClusterReviewTarget> _frameMembers(ClusterReviewTarget owner) =>
      widget.manualReview
      ? _linkedTargetsForId(owner.observationId)
      : _trackView
      ? _trackByBox[owner.observationId]!.targets
      : [owner];

  Iterable<ClusterReviewTarget> _comparisonMembers(
    ClusterReviewTarget owner,
  ) sync* {
    for (final member in _frameMembers(owner)) {
      yield member;
      if (widget.overlapCompanions.isEmpty) continue;
      final peers = _overlaps[member.observationId];
      if (peers == null) continue;
      for (final id in peers.keys) {
        final target = widget.overlapCompanions[id];
        if (target != null && !_resolvedCompanions.contains(id)) yield target;
      }
    }
  }

  ClusterReviewTarget _frameFor(ReviewBox<ClusterReviewTarget> b) =>
      widget.overlapCompanions[b.id] ??
      _frameMembers(b.owner).firstWhere((t) => t.observationId == b.id);

  List<ReviewBox<ClusterReviewTarget>>? _activeStack(
    ClusterReviewTarget owner,
  ) {
    final groups = _stacks.byOwner[owner];
    if (groups == null) return null;
    return groups.firstWhere(
      (g) => g.any((b) => b.id == _focusedBox),
      orElse: () => groups.first,
    );
  }

  ClusterReviewTarget? _memberOnCard(
    List<ReviewBox<ClusterReviewTarget>>? group,
  ) {
    if (group == null) return null;
    return group
        .where((b) => b.owner.observationId == _activeId)
        .firstOrNull
        ?.owner;
  }

  Widget _overlapImage(ReviewBox<ClusterReviewTarget> b) => ReviewImage(
    future: _thumbnailFor(b.id),
    decodeWidth: 400,
    fit: BoxFit.contain,
    onRetry: () => _retryThumbnail(b.id),
  );

  Widget _overlapGallery(Widget grid) {
    final target = _activeTarget;
    final groups = _stacks.byOwner[target];
    if (target == null || groups == null) return grid;
    return OverlapGallery<ClusterReviewTarget>(
      grid: grid,
      groups: groups,
      focused:
          _pagedBox ?? _focusedBox ?? _displayedFrame(target).observationId,
      image: _overlapImage,
      isEditable: (b) =>
          b.owner.isSelectable &&
          _frameFor(b).isSelectable &&
          !_excluded.contains(b.id) &&
          !_excluded.contains(b.owner.observationId),
      onFocus: (b) => _updateClusterState(() {
        _setActiveTarget(b.owner.observationId);
        _focusedBox = b.id;
        _pagedBox = null;
      }),
      onZoom: (b) =>
          unawaited(_openExpandedPreview(_frameFor(b), b.owner.observationId)),
      species: () {
        final name = _speciesSearch.resolve(_speciesController.text) ?? '';
        return _isAssignableSpecies(name) ? name : '';
      },
      speciesType: _speciesSearch.typeOf,
      onApply: (decision) async {
        final selection = ClusterBatchReviewSelection(
          action: decision.assign.isEmpty
              ? ClusterBatchReviewAction.markEmpty
              : ClusterBatchReviewAction.assignSpecies,
          speciesName: decision.label,
          observationIds: decision.ids,
          emptyIds: decision.emptyOverrides,
          frameOnly: true,
        );
        final submit = widget.onBatchSubmit;
        if (submit == null) {
          Navigator.of(_clusterContext).pop(selection);
          return;
        }
        final saved = await submit(selection);
        if (!mounted || saved.isEmpty) return;
        if (!widget.manualReview) {
          _removeClusterBoxes(saved);
          return;
        }
        _updateClusterState(() {
          _resolvedCompanions.addAll(
            saved.where(widget.overlapCompanions.containsKey),
          );
          _focusedBox = null;
          _pagedBox = null;
          _forgetEmptyBoxes(decision.empty.where(saved.contains).toSet());
          _refreshOverlappingTracks();
        });
        for (final id in saved) {
          final owner = _targets
              .where(
                (t) => _linkedTargetsForId(
                  t.observationId,
                ).any((m) => m.observationId == id),
              )
              .firstOrNull;
          if (owner != null) _removeFrame(owner, id, empty: false);
        }
      },
    );
  }

  void _refreshOverlappingTracks() {
    _overlappingTrackIds.clear();
    _overlapCount = 0;
    final visited = <String>{};
    for (final members in _linkedByRepresentative.values) {
      for (final member in members) {
        final id = member.observationId;
        if (!_overlaps.containsKey(id) || !visited.add(id)) continue;
        _overlapCount++;
        final pending = [id];
        while (pending.isNotEmpty) {
          final peers = _overlaps[pending.removeLast()];
          if (peers == null) continue;
          for (final peer in peers.keys) {
            if (peer.isNotEmpty && visited.add(peer)) pending.add(peer);
          }
        }
      }
    }
    for (final entry in _linkedByRepresentative.entries) {
      if (entry.value.any((t) => _overlaps.containsKey(t.observationId))) {
        _overlappingTrackIds.add(entry.key);
      }
    }
    if (_anomalyFilter != _AnomalyFilter.overlap) return;
    if (_overlappingTrackIds.isEmpty) _anomalyFilter = _AnomalyFilter.all;
    if (_activeTarget == null) {
      _setActiveTarget(_anomalyVisibleTargets.firstOrNull?.observationId);
    }
  }

  void _forgetEmptyBoxes(Set<String> ids) {
    for (final id in ids) {
      final peers = _overlaps.remove(id);
      if (peers == null) continue;
      for (final other in peers.keys) {
        final links = _overlaps[other];
        links?.remove(id);
        if (links?.isEmpty == true) _overlaps.remove(other);
        // The JPEG context includes the other boxes drawn by the backend.
        _contexts.evict(other);
      }
    }
  }

  bool _canEmptyOverlappingBox(
    ClusterReviewTarget track,
    ClusterReviewTarget box,
  ) =>
      widget.onMarkBoxEmpty != null &&
      track.isSelectable &&
      box.isSelectable &&
      !_excluded.contains(track.observationId) &&
      _overlaps.containsKey(box.observationId);

  Widget _overlapDetails(
    BuildContext context,
    ClusterReviewTarget track,
    ClusterReviewTarget box,
  ) {
    final peers = _overlaps[box.observationId];
    if (peers == null) {
      return Align(
        alignment: Alignment.centerLeft,
        child: TextButton.icon(
          onPressed: () => _setAnomalyFilter(_AnomalyFilter.overlap),
          icon: const Icon(Icons.filter_frames_outlined),
          label: const Text('查看轨迹中的重叠帧'),
        ),
      );
    }
    final percent = (100 * peers.values.reduce(math.max)).round();
    return Wrap(
      alignment: WrapAlignment.spaceBetween,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: [
        Tooltip(
          message: '重合面积占较小框的比例。若是不同个体，请保留两个框。',
          child: ReviewChip(label: '同帧重叠 · 小框 $percent%', warning: true),
        ),
        if (_canEmptyOverlappingBox(track, box))
          TextButton.icon(
            key: const ValueKey('review-empty-overlap-box'),
            icon: const Icon(Icons.crop_free_rounded, size: 18),
            label: const Text('仅标空当前框'),
            onPressed: () => _confirmEmptyOverlappingBox(track, box),
          ),
      ],
    );
  }

  Future<void> _confirmEmptyOverlappingBox(
    ClusterReviewTarget track,
    ClusterReviewTarget box,
  ) async {
    if (!_canEmptyOverlappingBox(track, box)) return;
    final id = box.observationId;
    final confirmed = await showDialog<bool>(
      context: _clusterContext,
      builder: (context) => AlertDialog(
        title: const NeriDialogTitle(
          icon: Icons.crop_free_rounded,
          title: '仅标空当前框？',
          danger: true,
        ),
        content: SizedBox(
          width: 420,
          child: SingleChildScrollView(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                SizedBox(
                  height: 180,
                  width: double.infinity,
                  child: ReviewImage(
                    future: _contextFor(id),
                    onRetry: () => _retryContext(id),
                  ),
                ),
                const SizedBox(height: 12),
                Text('${box.displayFilename} · ${box.locationLabel}'),
                const Text('仅将黄色框标为空。青色框和同轨迹其他帧保持不变，可撤销。若是不同个体，请保留两框。'),
              ],
            ),
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: const Text('保留两框'),
          ),
          FilledButton(
            key: const ValueKey('confirm-empty-overlap-box'),
            onPressed: () => Navigator.pop(context, true),
            child: const Text('仅标空黄色框'),
          ),
        ],
      ),
    );
    if (!mounted || confirmed != true || !_canEmptyOverlappingBox(track, box)) {
      return;
    }
    final saved = await widget.onMarkBoxEmpty!(id);
    if (!mounted || !saved) return;
    _removeFrame(track, id, empty: true);
  }

  void _removeFrame(
    ClusterReviewTarget track,
    String id, {
    required bool empty,
  }) {
    final oldId = track.observationId;
    final remaining = _linkedTargetsForId(
      oldId,
    ).where((m) => m.observationId != id).toList();
    if (remaining.isEmpty) {
      _removeReviewedTracks({id}, markedEmpty: empty);
      return;
    }
    // Keep the same review open. If the representative was removed, give
    // the remaining frames a live representative and preserve the draft.
    final next = oldId == id ? remaining.first : track;
    final newId = next.observationId;
    final replacement = ClusterReviewTarget(
      observationId: newId,
      clusterId: next.clusterId,
      clusterNumber: next.clusterNumber,
      item: next.item,
      box: next.box,
      trackId: next.trackId,
      linkedTargets: remaining,
      issues: {for (final member in remaining) ...member.issues},
      primaryTargets: track.primaryTargets,
      suggestedSpecies: track.suggestedSpecies,
    );
    _updateClusterState(() {
      if (empty) _forgetEmptyBoxes({id});
      _thumbnails.evict(id);
      _contexts.evict(id);
      _targets[_targets.indexOf(track)] = replacement;
      _byId.remove(oldId);
      _byId[newId] = replacement;
      _linkedByRepresentative.remove(oldId);
      _linkedByRepresentative[newId] = remaining;
      _allEffectiveTargets.removeWhere((t) => t.observationId == id);
      for (final ids in [
        _selectableTargetIds,
        _allRepresentativeIds,
        _normalSelection,
        _emptySelection,
      ]) {
        if (ids.remove(oldId)) ids.add(newId);
      }
      if (newId != oldId) {
        if (_activeId == oldId) _activeId = newId;
        final draft = _speciesDrafts.remove(oldId);
        if (draft != null) _speciesDrafts[newId] = draft;
      }
      _focusedBox = null;
      _pagedBox = null;
      _emptyPriority.remove(oldId);
      _refreshOverlappingTracks();
      _refreshTargetCounts();
      _refreshSelectedFileCount();
    });
  }
}
