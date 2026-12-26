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

extension _ManualRejectionReview on SpeciesValidationScreenState {
  bool _canReviewRejections(_SpeciesBucket bucket) =>
      !bucket.isValidated &&
      !bucket.isAnnotationReview &&
      !bucket.isFalsePositive &&
      (bucket.needsManualReview ||
          bucket.clusterNumber != null ||
          bucket.key.startsWith('0::rejected::') ||
          bucket.key.startsWith('0::rejections::'));

  Future<void> _openBucketReview(_SpeciesBucket bucket) async {
    if (_interactionBlocked || _marking) return;
    await _reviewGroupAnomalies(
      bucket.groups.map((group) => group.items),
      clusterIds: {
        for (final choice in _bucketClusterChoices(bucket)) choice.$2,
      },
    );
  }

  Future<void> _reviewGroupAnomalies(
    Iterable<List<DetectionItem>> groups, {
    Set<String> clusterIds = const {},
  }) {
    final plans = <_ReviewTarget, _BurstAnomalies>{};
    for (final group in groups) {
      final plan = _burstAnomalies([
        for (final item in group) _bucketCacheItemByPath[item.path] ?? item,
      ]);
      for (final target in plan.issues.keys) {
        plans[target] = plan;
      }
    }
    return _reviewManualTargets(
      plans.keys,
      plans: plans,
      clusterIds: clusterIds,
    );
  }

  // Local track numbers may restart in another burst. Event-qualified photo
  // tracks remain stable even when the user changes the burst size or filter.
  Map<Object, List<_ReviewTarget>> _manualTracks(
    Iterable<_ReviewTarget> seeds,
    Map<String, ClusterReviewTarget> clusters,
  ) {
    final groups = <Object, List<_ReviewTarget>>{};
    final seen = <String>{};
    final photoDirs = <String>{};
    final selectedFiles = <String>{};
    Map<String, String>? bursts;

    Object keyFor(_ReviewTarget target) {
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
    if (photoDirs.isNotEmpty) {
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
          if (t.box.trackId?.trim().isNotEmpty == true) add(t, seed: false);
        }
      }
    }
    return groups;
  }

  Future<void> _reviewManualTargets(
    Iterable<_ReviewTarget> seeds, {
    Map<_ReviewTarget, _BurstAnomalies>? plans,
    Set<String> clusterIds = const {},
  }) async {
    if (_interactionBlocked || _marking || !mounted) return;
    final root = widget.inputPath;
    final model = widget.classificationModelPath;
    // Include the same full cluster as the box menu, even if the current
    // species bucket contains only a subset of its bursts.
    final clusters = {
      if (clusterIds.isNotEmpty)
        for (final t in _collectClusterReviewTargets(clusterIds))
          t.observationId: t,
    };
    final groups = _manualTracks([
      ...seeds,
      for (final t in clusters.values)
        if (t.isSelectable)
          (
            item: t.item,
            box: t.box.observationId == t.observationId
                ? t.box
                : t.box.withRejectionCluster(
                    t.box.rejectionCluster,
                    observationId: t.observationId,
                  ),
          ),
    ], clusters);
    if (groups.isEmpty) {
      _showSnackBar('没有可审核的异常目标，请确认识别已完成');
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
      trackId: t.box.trackId ?? '',
      linkedTargets: linked,
      issues: issues,
      primaryTargets: primary,
      suggestedSpecies: suggestion,
      primarySupport: primarySupport,
    );
    final representatives = <ClusterReviewTarget>[];
    for (final members in groups.values) {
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
      representatives.add(
        asTarget(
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
        ),
      );
    }

    var open = true;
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
        if (!open || !mounted || root != widget.inputPath) return results;
        final refs = referenceIds[target.observationId];
        if (refs == null) continue;
        batch[target.observationId] = refs;
        if (batch.length == 100) await fetch();
      }
      if (open && mounted && root == widget.inputPath) await fetch();
      return results;
    }

    final messenger = GlobalKey<ScaffoldMessengerState>();
    void notify(String message) {
      if (!open) {
        _showSnackBar(message);
        return;
      }
      messenger.currentState
        ?..hideCurrentSnackBar()
        ..showSnackBar(SnackBar(content: Text(message)));
    }

    // Either a save or a refresh after a failed save can replace the file.
    // Rebind only still-editable boxes with the same ID, location and label.
    final submittedPaths = <String>{};
    List<_ReviewTarget>? resolveTargets(Set<String> selected) {
      final targets = <_ReviewTarget>[];
      final refreshed = <String, Map<String?, _ReviewTarget>>{};
      for (final members in groups.values) {
        if (!selected.contains(members.first.box.observationId!.trim())) {
          continue;
        }
        for (final target in members) {
          final box = target.box;
          final id = box.observationId!.trim();
          if (!selected.contains(id)) return null;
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
              for (final t in _scopeFor([current]).editable)
                t.box.observationId?.trim(): t,
            },
          );
          final next = byId[id];
          if (next == null ||
              next.box.trackId != box.trackId ||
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
    }) {
      if (!open ||
          !mounted ||
          root != widget.inputPath ||
          model != widget.classificationModelPath ||
          _marking ||
          _interactionBlocked) {
        notify('检测结果正在更新，请稍后重试');
        return null;
      }
      final targets = resolveTargets(selected);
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
      final targets = checkedTargets(selected, singleTrack: batch == null);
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
            targetCount: batch == null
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
        return saved ? selected : {};
      } finally {
        if (mounted) _setReviewState(() => _reviewProgress = null);
      }
    }

    Future<Set<String>> linkCamera(List<String> ids) async {
      final targets = checkedTargets(ids.toSet(), singleTrack: true);
      if (targets == null) return {};
      final applied = <String>{};
      await _reviewEmptyBoxes(
        targets.first.item,
        targets.first.box,
        null,
        fixedSeeds: targets,
        notify: notify,
        onApplied: (ids, paths) {
          applied.addAll(ids);
          submittedPaths.addAll(paths);
        },
      );
      return applied;
    }

    _setState(() => _pauseVideoForDialog = true);
    try {
      await showDialog<void>(
        context: context,
        barrierDismissible: false,
        builder: (_) {
          final audit = ClusterBatchReviewDialog(
            manualReview: true,
            anomalyReview: true,
            enableCameraLink: true,
            onCameraLink: linkCamera,
            onMarkTrackEmpty: saveReview,
            onBatchSubmit: (batch) =>
                saveReview(batch.observationIds, batch: batch),
            initialAnomalyIds: clusters.isEmpty
                ? null
                : {for (final t in seeds) t.box.observationId?.trim() ?? ''},
            loadFrame: widget.apiClient.fetchReviewFrame,
            loadSuggestions: suggestions,
            loadEmptyPriority: (tracks, abort) async {
              bool current() =>
                  open &&
                  mounted &&
                  root == widget.inputPath &&
                  model == widget.classificationModelPath;
              if (!current()) return {};
              final result = await widget.apiClient.emptyPhotoPriority(
                root,
                tracks,
                abort,
              );
              return current() ? result : {};
            },
            clusterId: '',
            clusterNumber: 0,
            targets: representatives,
            existingSpecies: _speciesOptionsForEdit(
              includeCatalogCandidates: true,
            ),
            loadThumbnail: (id) => widget.apiClient
                .fetchDinoObservationReviewImage(id, context: false),
            loadContext: (id) =>
                widget.apiClient.fetchDinoObservationReviewImage(
                  id,
                  context: true,
                  focus: true,
                ),
          );
          return ScaffoldMessenger(
            key: messenger,
            child: Scaffold(
              backgroundColor: Colors.transparent,
              body: StatefulBuilder(
                builder: (context, refresh) {
                  if (open) {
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
                        audit,
                        if (busy) ..._reviewProgressOverlay(context),
                      ],
                    ),
                  );
                },
              ),
            ),
          );
        },
      );
    } finally {
      open = false;
      _refreshManualReview = null;
      if (mounted) _setState(() => _pauseVideoForDialog = false);
    }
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
