part of 'species_validation_screen.dart';

// Track confidence is often shared by every frame. Prefer a clearly detected
// crop, using the visible area to break ties without another model pass.
bool _betterReviewCrop(_ReviewTarget next, _ReviewTarget current) {
  double score(DetectionBox box) {
    final value = primaryDinoCandidate(box)?['raw_det_conf'];
    return value is num && value.isFinite
        ? value.toDouble()
        : box.confidence ?? 0;
  }

  double area(DetectionBox box) =>
      (box.bbox[2] - box.bbox[0]) * (box.bbox[3] - box.bbox[1]);
  final comparison = score(next.box).compareTo(score(current.box));
  return comparison > 0 ||
      (comparison == 0 && area(next.box) > area(current.box));
}

class _TargetReviewSession {
  _TargetReviewSession(this.root, this.model);

  final String root;
  final String? model;
  final messenger = GlobalKey<ScaffoldMessengerState>();
  bool open = true;

  void notify(String message) {
    if (!open) return;
    messenger.currentState
      ?..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(message)));
  }
}

extension _ManualRejectionReview on SpeciesValidationScreenState {
  bool _reviewCurrent(_TargetReviewSession session) =>
      session.open &&
      mounted &&
      session.root == widget.inputPath &&
      session.model == widget.classificationModelPath;

  Future<Map<String, String>> _reviewEmptyPriority(
    _TargetReviewSession session,
    List<List<String>> tracks,
    Future<void> abort,
  ) async {
    if (!_reviewCurrent(session)) return {};
    final result = await widget.apiClient.emptyPhotoPriority(
      session.root,
      tracks,
      abort,
    );
    return _reviewCurrent(session) ? result : {};
  }

  Future<Set<String>> _linkReviewTrack(
    _TargetReviewSession session,
    List<_ReviewTarget> targets,
    String anchorId, {
    void Function(Set<String> ids, Set<String> paths)? onApplied,
  }) async {
    if (!_reviewCurrent(session) || _marking || _interactionBlocked) return {};
    final anchor = targets.firstWhere(
      (target) => target.box.observationId?.trim() == anchorId,
    );
    final applied = <String>{};
    await _reviewEmptyBoxes(
      anchor.item,
      anchor.box,
      null,
      reviewTrack: targets,
      notify: session.notify,
      onLocated: () {
        final review = session.messenger.currentContext;
        if (review != null && ModalRoute.of(review)?.isCurrent == true) {
          Navigator.pop(review);
        }
      },
      onApplied: (ids, paths) {
        applied.addAll(ids);
        onApplied?.call(ids, paths);
      },
    );
    return applied;
  }

  Future<bool> _saveInReview(
    _TargetReviewSession session,
    String progress,
    Future<bool> Function() save,
  ) async {
    if (!_reviewCurrent(session) ||
        _marking ||
        _interactionBlocked ||
        _reviewProgress != null) {
      session.notify('检测结果正在更新，请稍后重试');
      return false;
    }
    _setReviewState(() => _reviewProgress = progress);
    try {
      return await save();
    } finally {
      if (mounted) _setReviewState(() => _reviewProgress = null);
    }
  }

  Future<T?> _showTargetReview<T>(
    _TargetReviewSession session,
    Widget dialog,
  ) async {
    _setState(() => _pauseVideoForDialog = true);
    try {
      return await showDialog<T>(
        context: context,
        barrierDismissible: false,
        builder: (_) => ScaffoldMessenger(
          key: session.messenger,
          child: Scaffold(
            backgroundColor: Colors.transparent,
            body: StatefulBuilder(
              builder: (context, refresh) {
                if (session.open) {
                  _refreshManualReview = () {
                    if (context.mounted) refresh(() {});
                  };
                }
                final busy = _reviewSearchActive || _reviewProgress != null;
                return PopScope(
                  canPop: !busy,
                  child: Stack(
                    fit: StackFit.expand,
                    children: [
                      dialog,
                      if (busy) ..._reviewProgressOverlay(context),
                    ],
                  ),
                );
              },
            ),
          ),
        ),
      );
    } finally {
      session.open = false;
      _refreshManualReview = null;
      if (mounted) _setState(() => _pauseVideoForDialog = false);
    }
  }

  bool _matchesFixedBucket(String key, _ReviewTarget target) =>
      target.box.isSuspect &&
      key == '0::${_reviewKey(target.item, target.box)}';

  bool _canReviewRejections(_SpeciesBucket bucket) =>
      !bucket.isValidated &&
      !bucket.isAnnotationReview &&
      (bucket.isFalsePositive ||
          bucket.needsManualReview ||
          bucket.clusterNumber != null ||
          bucket.key.startsWith('0::rejected::') ||
          bucket.key.startsWith('0::rejections::'));

  Future<void> _openBucketReview(_SpeciesBucket bucket) async {
    if (_interactionBlocked || _marking) return;
    await _reviewGroupAnomalies(
      bucket.groups.map((group) => group.items),
      fixedBucketKey: bucket.isFalsePositive ? bucket.key : null,
    );
  }

  Future<void> _reviewGroupAnomalies(
    Iterable<List<DetectionItem>> groups, {
    String? fixedBucketKey,
  }) {
    final plans = <_ReviewTarget, _BurstAnomalies>{};
    final files = <DetectionItem>[];
    for (final group in groups) {
      final current = [
        for (final item in group) _bucketCacheItemByPath[item.path] ?? item,
      ];
      files.addAll(current);
      final plan = _burstAnomalies(current, fixedBucketKey: fixedBucketKey);
      for (final target in plan.issues.keys) {
        plans[target] = plan;
      }
    }
    return _reviewManualTargets(
      plans.keys,
      plans: plans,
      fixedBucketKey: fixedBucketKey,
      reviewFiles: files,
    );
  }

  String _emptyReviewReason(List<DetectionItem> files, String? fixedBucketKey) {
    if (files.any(
      (f) =>
          f.isSequencePending ||
          f.isCachedPreview ||
          f.detectionBoxes.any((box) => box.sequencePending == true),
    )) {
      return '当前分组仍有识别结果待更新，请在识别完成后重新打开审核。';
    }
    if (files.any((f) => annotationReviewFor(f) != null)) {
      return '当前分组存在标注冲突或风险，请先处理标注复核。';
    }
    final scope = _scopeFor(files);
    if (scope.editable.any(
      (t) =>
          (fixedBucketKey == null
              ? _unresolvedAnimal(t.box)
              : _matchesFixedBucket(fixedBucketKey, t)) &&
          t.box.observationId?.trim().isNotEmpty != true,
    )) {
      return '异常框缺少可用标识，请刷新检测结果后重试。';
    }
    if (files.any((file) => file.detectionBoxes.isNotEmpty)) {
      return '当前分组没有可编辑的异常框。已校验、受保护的目标及人员、车辆不会参与异常审核。';
    }
    return '当前分组只有文件级识别结果，没有可按框审核的目标，请在校验页逐个文件核对。';
  }

  // Local track numbers may restart in another burst. Event-qualified photo
  // tracks remain stable even when the user changes the burst size or filter.
  Map<Object, List<_ReviewTarget>> _manualTracks(
    Iterable<_ReviewTarget> seeds,
    Map<String, ClusterReviewTarget> clusters, {
    required bool restrictToSeeds,
  }) {
    final groups = <Object, List<_ReviewTarget>>{};
    final seen = <String>{};
    final photoDirs = <String>{};
    final selectedFiles = <String>{};
    Map<String, String>? bursts;

    Object keyFor(_ReviewTarget target) {
      if (target.box.autoExcluded) return target;
      final cluster = clusters[target.box.observationId?.trim()];
      if (cluster != null) return cluster.trackKey;
      final key = _reviewTargetKey(target);
      final track = target.box.trackId?.trim() ?? '';
      if (track.isEmpty ||
          _isVideo(target.item) ||
          track.startsWith('event:')) {
        return key;
      }
      final burst = (bursts ??= _clusterBurstKeys())[target.item.path];
      return (jsonEncode([key.$1, burst ?? target.item.path]), track);
    }

    void add(_ReviewTarget target, {required bool seed}) {
      final key = keyFor(target);
      if (!seed && !groups.containsKey(key)) return;
      final id = target.box.observationId?.trim() ?? '';
      if (id.isEmpty || clusters[id]?.isProtected == true || !seen.add(id)) {
        return;
      }
      groups.putIfAbsent(key, () => []).add(target);
      if (seed) {
        selectedFiles.add(target.item.path);
        if (!_isVideo(target.item) &&
            target.box.trackId?.trim().isNotEmpty == true) {
          photoDirs.add(File(target.item.path).parent.path);
        }
      }
    }

    for (final target in seeds) {
      add(target, seed: true);
    }
    // Include rejected members of the same photo track even when only one
    // member was visible. Never infer a match from species, time or cluster.
    if (!restrictToSeeds && photoDirs.isNotEmpty) {
      for (final source in widget.items) {
        if (selectedFiles.contains(source.path) ||
            !_isImage(source) ||
            !photoDirs.contains(File(source.path).parent.path)) {
          continue;
        }
        final file = _bucketCacheItemByPath[source.path] ?? source;
        if (!file.detectionBoxes.any(
          (box) =>
              box.trackId?.trim().isNotEmpty == true &&
              _unresolvedAnimal(box) &&
              groups.containsKey(keyFor((item: file, box: box))),
        )) {
          continue;
        }
        for (final t in _scopeFor([file]).targets('rejected', null)) {
          if (!t.box.isSuspect && t.box.trackId?.trim().isNotEmpty == true) {
            add(_resolveReviewId(t), seed: false);
          }
        }
      }
    }
    return groups;
  }

  Future<void> _reviewManualTargets(
    Iterable<_ReviewTarget> seeds, {
    Map<_ReviewTarget, _BurstAnomalies>? plans,
    String? fixedBucketKey,
    List<DetectionItem> reviewFiles = const [],
    int selectedBucketCount = 0,
  }) async {
    if (_interactionBlocked || _marking || !mounted) return;
    final root = widget.inputPath;
    final model = widget.classificationModelPath;
    // Only attach metadata to the selected observations. Looking up a
    // cluster must not widen the review, even through a shared photo track.
    final localIds = {for (final t in seeds) t.box.observationId?.trim() ?? ''};
    final clusterIds = <String>{};
    if (plans != null && fixedBucketKey == null) {
      for (final t in seeds) {
        if (t.box.isSuspect || !_unresolvedAnimal(t.box)) continue;
        final cluster = persistedRejectionCluster(t.item, t.box);
        if (cluster != null && cluster.isClustered) clusterIds.add(cluster.id);
      }
    }
    final clusters = {
      if (clusterIds.isNotEmpty)
        for (final t in _collectClusterReviewTargets(
          clusterIds,
          within: reviewFiles,
        ))
          if (!t.box.isSuspect && localIds.contains(t.observationId))
            t.observationId: t,
    };
    final groups = _manualTracks(
      seeds,
      clusters,
      restrictToSeeds: plans != null,
    );
    if (groups.isEmpty) {
      _showSnackBar(_emptyReviewReason(reviewFiles, fixedBucketKey));
      return;
    }
    // The compact confirmation may have selected just a subset of the
    // rejections. Its references still come from each individual burst.
    final analyses = plans ?? <_ReviewTarget, _BurstAnomalies>{};
    if (plans == null) {
      final analyzed = <String>{};
      for (final target in groups.values.expand((members) => members)) {
        final group = _bucketCacheGroupByPath[target.item.path]?.group;
        if (!analyzed.add(group?.signature ?? target.item.path)) continue;
        final plan = _burstAnomalies(group?.items ?? [target.item]);
        for (final member in plan.issues.keys) {
          analyses[member] = plan;
        }
      }
    }
    final referenceIds = <String, Map<String, List<String>>>{};
    ClusterReviewTarget asTarget(
      _ReviewTarget t, {
      List<ClusterReviewTarget> linked = const [],
      Set<String> issues = const {},
      Map<String, ClusterReviewTarget> primary = const {},
      String? suggestion,
      String primarySupport = '',
    }) => ClusterReviewTarget(
      observationId: t.box.observationId!.trim(),
      clusterId: clusters[t.box.observationId?.trim()]?.clusterId ?? '',
      clusterNumber: clusters[t.box.observationId?.trim()]?.clusterNumber ?? 0,
      item: t.item,
      box: t.box,
      protectionReason: t.box.autoExcluded ? '已自动排除导出，请在校验页右击检测框单独确认或恢复' : null,
      trackId: t.box.trackId ?? '',
      linkedTargets: linked,
      issues: issues,
      primaryTargets: primary,
      suggestedSpecies: suggestion,
      primarySupport: primarySupport,
    );
    ClusterReviewTarget representativeFor(List<_ReviewTarget> members) {
      final issues = <String>{
        for (final t in members) ...?analyses[t]?.issues[t],
        if (members.any((t) => _unresolvedAnimal(t.box))) '拒识',
      };
      final best = reviewRepresentative(
        members,
        (t) => ReviewQuality.forBox(
          t.item,
          t.box,
          supplement: widget.reviewQuality?.lookup(
            t.box.observationId,
            t.box.bbox,
            t.box.frameIndex,
          ),
        ),
        breakTie: (next, best) =>
            analyses[next]?.issues[next]?.isNotEmpty == true &&
            analyses[best]?.issues[best]?.isNotEmpty != true,
      );
      // A sharper linked frame may be outside the initially visible burst.
      // Keep its track's original comparison evidence available.
      final plan =
          analyses[best] ??
          members
              .map((t) => analyses[t])
              .whereType<_BurstAnomalies>()
              .firstOrNull;
      final refs = plan?.primary ?? const <String, _AnimalSupport>{};
      final primary = {
        for (final entry in refs.entries)
          if (entry.value.references.isNotEmpty)
            entry.key: asTarget(
              entry.value.references.first,
              primarySupport:
                  '${entry.value.files.length} 文件 · ${entry.value.tracks} 轨迹',
            ),
      };
      if (primary.isNotEmpty) {
        referenceIds[best.box.observationId!.trim()] = {
          for (final species in primary.keys)
            species: [
              for (final t in refs[species]!.references)
                t.box.observationId!.trim(),
            ],
        };
      }
      final candidate = _candidateMainSpecies(best.box, primary.keys);
      return asTarget(
        best,
        linked: [
          for (final t in members)
            asTarget(
              t,
              issues:
                  analyses[t]?.issues[t] ??
                  (_unresolvedAnimal(t.box) ? const {'拒识'} : const {}),
            ),
        ],
        issues: issues,
        primary: primary,
        suggestion: candidate,
      );
    }

    // A confident animal can overlap an anomalous fragment. Keep it out
    // of track selection and only make it addressable by exact frame ID.
    final companions = <_ReviewTarget>[];
    if (plans != null && fixedBucketKey == null && selectedBucketCount <= 1) {
      final included = {
        for (final members in groups.values)
          for (final t in members) t.item.path: t.item,
      };
      for (final file in included.values) {
        if (file.detectionBoxes.length < 2) continue;
        for (final t in _scopeFor([
          file,
        ]).targets('animals', null).map(_resolveReviewId)) {
          final id = t.box.observationId?.trim();
          if (id != null &&
              id.isNotEmpty &&
              !localIds.contains(id) &&
              !t.box.isSuspect &&
              !t.box.autoExcluded) {
            companions.add(t);
          }
        }
      }
    }
    final representatives = groups.values.map(representativeFor).toList();
    final eligibleClusters = {
      for (final t in representatives)
        if (t.clusterId.isNotEmpty) t.clusterId,
    };
    final session = _TargetReviewSession(root, model);
    List<ClusterReviewTarget> loadClusterPeers() {
      if (!session.open ||
          !mounted ||
          root != widget.inputPath ||
          model != widget.classificationModelPath ||
          _interactionBlocked ||
          _marking) {
        return const [];
      }
      final outside = <_ReviewTarget>[];
      for (final t in _collectClusterReviewTargets(eligibleClusters)) {
        final id = t.observationId;
        if (localIds.contains(id) ||
            !t.isSelectable ||
            t.box.isSuspect ||
            t.item.isCachedPreview ||
            _groupItemBlocksCompletion(t.item) ||
            !_isCountableBox(t.box) ||
            _protectedCategory(t.box)) {
          continue;
        }
        clusters[id] = t;
        outside.add((
          item: t.item,
          box: t.box.observationId == id
              ? t.box
              : t.box.withRejectionCluster(
                  t.box.rejectionCluster,
                  observationId: id,
                ),
        ));
      }
      final peers = _manualTracks(outside, clusters, restrictToSeeds: true);
      // Keep the two scopes separate even if an event crosses a group
      // boundary. Expanding must never add frames to an existing check.
      for (final entry in peers.entries) {
        groups[('peer', entry.key)] = entry.value;
      }
      return peers.values.map(representativeFor).toList();
    }

    Future<Map<String, ({String species, double similarity})>> suggestions(
      List<ClusterReviewTarget> requested,
    ) async {
      final results = <String, ({String species, double similarity})>{};
      final batch = <String, Map<String, List<String>>>{};
      Future<void> fetch() async {
        if (batch.isEmpty) return;
        results.addAll(
          await widget.apiClient.trackSuggestions(
            inputPath: root,
            references: batch,
          ),
        );
        batch.clear();
      }

      for (final target in requested) {
        if (!_reviewCurrent(session)) return results;
        final refs = referenceIds[target.observationId];
        if (refs == null) continue;
        batch[target.observationId] = refs;
        if (batch.length == 100) await fetch();
      }
      if (_reviewCurrent(session)) await fetch();
      return results;
    }

    void notify(String message) {
      if (!session.open) {
        _showSnackBar(message);
        return;
      }
      session.notify(message);
    }

    // Either a save or a refresh after a failed save can replace the file.
    // Rebind only still-editable boxes with the same ID, location and label.
    final submittedPaths = <String>{};
    List<_ReviewTarget>? resolveTargets(
      Set<String> selected, {
      bool singleBox = false,
    }) {
      final targets = <_ReviewTarget>[];
      final refreshed = <String, Map<String?, _ReviewTarget>>{};
      for (final members
          in singleBox
              ? groups.values.followedBy([companions])
              : groups.values) {
        if (!singleBox &&
            !selected.contains(members.first.box.observationId!.trim())) {
          continue;
        }
        for (final target in members) {
          final box = target.box;
          final id = box.observationId!.trim();
          if (singleBox && !selected.contains(id)) continue;
          if (box.autoExcluded || !selected.contains(id)) return null;
          final path = target.item.path;
          final current = _bucketCacheItemByPath[path];
          if (current == null) return null;
          if (identical(current.detectionBoxes, target.item.detectionBoxes)) {
            targets.add(target);
            continue;
          }
          if (!submittedPaths.contains(path)) return null;
          final byId = refreshed.putIfAbsent(
            path,
            () => {
              for (final t in _scopeFor([
                current,
              ]).editable.map(_resolveReviewId))
                t.box.observationId?.trim(): t,
            },
          );
          final next = byId[id];
          if (next == null ||
              next.box.trackId != box.trackId ||
              (fixedBucketKey != null &&
                  !_matchesFixedBucket(fixedBucketKey, next)) ||
              (selectedBucketCount > 1 &&
                  (box.isSuspect != next.box.isSuspect ||
                      box.isSuspect &&
                          _reviewKey(target.item, box) !=
                              _reviewKey(current, next.box))) ||
              next.box.frameIndex != box.frameIndex ||
              next.box.species != box.species ||
              !listEquals(next.box.bbox, box.bbox)) {
            return null;
          }
          targets.add(next);
        }
      }
      return targets.length == selected.length ? targets : null;
    }

    List<_ReviewTarget>? checkedTargets(
      Set<String> selected, {
      required bool singleTrack,
      bool singleBox = false,
    }) {
      if (!_reviewCurrent(session) || _marking || _interactionBlocked) {
        notify('检测结果正在更新，请稍后重试');
        return null;
      }
      final targets = resolveTargets(selected, singleBox: singleBox);
      if (targets == null || targets.isEmpty) {
        notify('检测结果已更新，请重新打开审核窗口核对所选轨迹');
        return null;
      }
      if (targets.length > 10000) {
        notify('单次最多处理 10000 个框，请减少勾选的目标');
        return null;
      }
      if (singleTrack &&
          targets.map((t) => previewDirectoryKey(t.item.path)).toSet().length !=
              1) {
        notify('请仅选择同一机位的目标');
        return null;
      }
      return targets;
    }

    Future<Set<String>> saveReview(
      List<String> ids, {
      ClusterBatchReviewSelection? batch,
    }) async {
      final selected = ids.toSet();
      final targets = checkedTargets(
        selected,
        singleTrack: batch == null,
        singleBox: batch?.frameOnly ?? false,
      );
      if (targets == null) return {};
      submittedPaths.addAll(targets.map((t) => t.item.path));
      final markEmpty = batch == null || batch.markEmpty;
      _setReviewState(
        () => _reviewProgress = batch == null
            ? '正在标空当前轨迹…'
            : markEmpty
            ? '正在批量标空…'
            : '正在批量赋标…',
      );
      try {
        final clusterId = clusters[selected.first]?.clusterId;
        final bool saved;
        if (batch != null &&
            clusterId != null &&
            selected.every((id) => clusters[id]?.clusterId == clusterId)) {
          saved = await _commitClusterSelection(
            clusterId,
            [for (final id in selected) clusters[id]!],
            batch,
            root,
            model?.trim(),
            notify: notify,
          );
        } else {
          saved = await _commitReviewedBoxes(
            targets,
            scope: targets.every((t) => _unresolvedAnimal(t.box))
                ? 'rejected'
                : 'animals',
            species: markEmpty ? '空' : batch.speciesName,
            emptyIds: batch?.emptyIds ?? const [],
            targetCount: batch?.frameOnly == true
                ? selected.length
                : batch == null
                ? 1
                : groups.values
                      .where(
                        (members) => selected.contains(
                          members.first.box.observationId!.trim(),
                        ),
                      )
                      .length,
            notify: notify,
          );
        }
        if (saved && batch?.frameOnly == true) {
          companions.removeWhere(
            (t) => selected.contains(t.box.observationId?.trim()),
          );
          groups.removeWhere((_, members) {
            members.removeWhere(
              (t) => selected.contains(t.box.observationId?.trim()),
            );
            return members.isEmpty;
          });
        }
        return saved ? selected : {};
      } finally {
        if (mounted) _setReviewState(() => _reviewProgress = null);
      }
    }

    Future<bool> emptyOneBox(String id) async {
      final targets = checkedTargets({id}, singleTrack: true, singleBox: true);
      if (targets == null) return false;
      final t = targets.single;
      final editable = _scopeFor([t.item])
          .targets('animals', null)
          .map(_resolveReviewId)
          .any((entry) => entry.box.observationId?.trim() == id);
      if (!editable) {
        notify('该框已被保护或已标注，请重新打开审核窗口。');
        return false;
      }
      submittedPaths.add(t.item.path);
      _setReviewState(() => _reviewProgress = '正在标空当前框…');
      try {
        final saved = await _commitReviewedBoxes(
          targets,
          scope: _unresolvedAnimal(t.box) ? 'rejected' : 'animals',
          species: '空',
          targetCount: 1,
          notify: notify,
        );
        if (saved) {
          // Subsequent whole-track submissions must cover exactly the
          // remaining observations, even if this was the original first box.
          groups.removeWhere((_, members) {
            members.removeWhere((m) => m.box.observationId?.trim() == id);
            return members.isEmpty;
          });
        }
        return saved;
      } finally {
        if (mounted) _setReviewState(() => _reviewProgress = null);
      }
    }

    Future<Set<String>> linkCamera(List<String> ids) async {
      final targets = checkedTargets(ids.toSet(), singleTrack: true);
      if (targets == null) return {};
      return _linkReviewTrack(
        session,
        targets,
        ids.first,
        onApplied: (ids, paths) {
          groups.removeWhere((_, members) {
            members.removeWhere(
              (t) => ids.contains(t.box.observationId?.trim()),
            );
            return members.isEmpty;
          });
          companions.removeWhere(
            (t) => ids.contains(t.box.observationId?.trim()),
          );
          submittedPaths.addAll(paths);
        },
      );
    }

    await _showTargetReview<void>(
      session,
      ClusterBatchReviewDialog(
        manualReview: true,
        anomalyReview: true,
        selectedBucketCount: selectedBucketCount,
        enableCameraLink: true,
        onLocate: (target) =>
            _locateReviewTarget(target, inputPath: root, notify: notify),
        onCameraLink: linkCamera,
        onMarkTrackEmpty: saveReview,
        onMarkBoxEmpty: emptyOneBox,
        onBatchSubmit: (batch) =>
            saveReview(batch.observationIds, batch: batch),
        initialAnomalyIds: eligibleClusters.isEmpty ? null : localIds,
        loadClusterPeers: eligibleClusters.isEmpty ? null : loadClusterPeers,
        loadFrame: widget.apiClient.fetchReviewFrame,
        loadSuggestions: suggestions,
        loadEmptyPriority: (tracks, abort) =>
            _reviewEmptyPriority(session, tracks, abort),
        clusterId: '',
        clusterNumber: 0,
        targets: representatives,
        overlapCompanions: {
          for (final t in companions) t.box.observationId!.trim(): asTarget(t),
        },
        existingSpecies: _speciesOptionsForEdit(includeCatalogCandidates: true),
        speciesTypes: _availableSpeciesTypes,
        speciesUsageCounts: _speciesUsageCounts(),
        loadThumbnail: widget.apiClient.fetchReviewThumbnail,
        loadContext: widget.apiClient.fetchReviewContext,
      ),
    );
  }

  String? _candidateMainSpecies(DetectionBox box, Iterable<String> names) {
    if (names.isEmpty) return null;
    for (final candidate in box.candidates) {
      final name = candidate['name']?.toString().trim();
      if (name != null && names.contains(name)) return name;
    }
    if (names.contains(box.predictedSpecies)) return box.predictedSpecies;
    return names.singleOrNull;
  }
}
