part of 'cluster_batch_review_dialog.dart';

const double _anomalyTileFooterExtent = 42;

enum _AnomalyFilter {
  all('全部异常'),
  rejected('拒识'),
  fixed('疑似固定误检'),
  overlap('同帧重叠'),
  inconsistent('物种不一致'),
  lowConfidence('低置信度'),
  conflict('轨迹冲突'),
  suspectedEmpty('疑似空片');

  const _AnomalyFilter(this.label);

  final String label;

  bool matches(Set<String> issues) => switch (this) {
    _AnomalyFilter.all => true,
    _AnomalyFilter.rejected => issues.contains('拒识'),
    _AnomalyFilter.fixed => issues.contains('疑似固定误检'),
    _AnomalyFilter.overlap => issues.contains('同帧重叠'),
    _AnomalyFilter.inconsistent =>
      issues.contains('物种不一致') || issues.contains('轨迹冲突'),
    _AnomalyFilter.lowConfidence => issues.contains('低置信度'),
    _AnomalyFilter.conflict => issues.contains('轨迹冲突'),
    _AnomalyFilter.suspectedEmpty => false, // Separate display-only ranking.
  };
}

enum _AnomalySuggestionSource { feature, group, loading, failed, none }

enum _AssignmentScope { currentTrack, selected }

enum _TargetAction { locate, markBoxEmpty, markTrackEmpty, linkCamera }

class _AnomalySuggestionView {
  const _AnomalySuggestionView({
    required this.source,
    this.species,
    this.similarity,
  });

  final _AnomalySuggestionSource source;
  final String? species;
  final double? similarity;

  String get detailLabel {
    final name = species ?? '';
    return switch (source) {
      _AnomalySuggestionSource.feature =>
        similarity == null
            ? '特征建议：$name'
            : '特征建议：$name（相似度 ${similarity!.toStringAsFixed(3)}）',
      _AnomalySuggestionSource.group => '组内建议：$name',
      _AnomalySuggestionSource.loading => '特征建议加载中…',
      _AnomalySuggestionSource.failed => '特征建议加载失败，暂无组内建议',
      _AnomalySuggestionSource.none => '暂无建议',
    };
  }
}

extension _ClusterAnomalyReviewState on _ClusterBatchReviewDialogState {
  Set<String> _anomalyIssues(ClusterReviewTarget target) => <String>{
    if (_overlappingTrackIds.contains(target.observationId)) '同帧重叠',
    for (final issue in target.issues)
      if (issue.trim().isNotEmpty) issue.trim(),
  };

  List<String> _orderedAnomalyIssues(ClusterReviewTarget target) {
    const order = <String>['同帧重叠', '疑似固定误检', '拒识', '物种不一致', '低置信度', '轨迹冲突'];
    final remaining = _anomalyIssues(target);
    final ordered = <String>[
      for (final issue in order)
        if (remaining.remove(issue)) issue,
    ];
    final extra = remaining.toList()..sort();
    return <String>[...ordered, ...extra];
  }

  bool _isPureRejectionTarget(ClusterReviewTarget target) {
    if (!widget.manualReview) {
      return target.clusterId.isNotEmpty && target.box.accepted == false;
    }
    final issues = _anomalyIssues(target);
    return issues.length == 1 && issues.contains('拒识');
  }

  bool _anomalyShouldSelectByDefault(ClusterReviewTarget target) {
    if (widget.combinedBuckets && target.issues.contains('所选物种')) {
      return target.isSelectable &&
          !_overlappingTrackIds.contains(target.observationId) &&
          !target.issues.contains('疑似固定误检');
    }
    if (!target.isSelectable || target.box.accepted == true) return false;
    if (!_isPureRejectionTarget(target)) return false;
    final linked =
        _linkedByRepresentative[target.observationId] ??
        <ClusterReviewTarget>[target];
    final initial = widget.initialAnomalyIds;
    if (initial != null &&
        !linked.any((t) => initial.contains(t.observationId))) {
      return false;
    }
    return linked.every(
      (member) => member.box.accepted != true && _isPureRejectionTarget(member),
    );
  }

  bool _anomalyMatchesFilter(ClusterReviewTarget target) =>
      _anomalyFilter == _AnomalyFilter.suspectedEmpty
      ? _emptyPriority.containsKey(target.observationId)
      : _anomalyFilter.matches(_anomalyIssues(target));

  List<ClusterReviewTarget> get _anomalyVisibleTargets {
    final onlyEmpty = _anomalyFilter == _AnomalyFilter.suspectedEmpty;
    if (onlyEmpty || (_pinEmpty && _anomalyFilter == _AnomalyFilter.all)) {
      final ordered = _emptyPriority.keys.map((id) => _byId[id]!).toList();
      if (onlyEmpty) {
        return _weakPriorityFirst ? ordered.reversed.toList() : ordered;
      }
      return [
        ...ordered,
        for (final t in _targets)
          if (!_emptyPriority.containsKey(t.observationId)) t,
      ];
    }
    return _targets.where(_anomalyMatchesFilter).toList();
  }

  Future<void> _loadEmptyPriority() async {
    final elapsed = Stopwatch()..start();
    final tracks = <List<String>>[];
    final representatives = widget.manualReview
        ? _targets
        : _groupsFor(ClusterBatchViewMode.track).map((g) => g.representative);
    for (final target in representatives) {
      final id = target.observationId;
      final members = _linkedTargetsForId(id);
      if (!target.isSelectable ||
          !_isPureRejectionTarget(target) ||
          members.any(
            (t) =>
                !t.isSelectable ||
                t.box.accepted != false ||
                _isFrameTarget(t) ||
                !_isPureRejectionTarget(t) ||
                t.item.detectionBoxes.any(
                  (b) => b.accepted == true || b.hasHumanLabel || b.isSuspect,
                ),
          )) {
        continue;
      }
      tracks.add([
        id,
        for (final t in members)
          if (t.observationId != id) t.observationId,
      ]);
    }
    try {
      final result = tracks.isEmpty
          ? const <String, String>{}
          : await widget.loadEmptyPriority!(tracks, _emptyAbort.future).timeout(
              const Duration(seconds: 30),
            );
      if (!mounted) return;
      final requested = tracks.map((t) => t.first).toSet();
      _updateClusterState(() {
        _emptyLoading = false;
        for (final entry in result.entries) {
          if (requested.contains(entry.key) &&
              _byId.containsKey(entry.key) &&
              !_linkedTargetsForId(
                entry.key,
              ).any((t) => _editedClusterPaths.contains(t.item.path))) {
            _emptyPriority[entry.key] = entry.value;
          }
        }
        // A late response can enable the filter, never move an active review.
        if (widget.anomalyReview &&
            !_reviewStarted &&
            elapsed.elapsedMilliseconds < 1500 &&
            _anomalyFilter == _AnomalyFilter.all &&
            _emptyPriority.isNotEmpty) {
          _pinEmpty = true;
          _setActiveTarget(_emptyPriority.keys.first);
        }
      });
    } catch (_) {
      if (!mounted) return;
      _updateClusterState(() {
        _emptyLoading = false;
        _emptyUnavailable = true;
      });
    } finally {
      if (!_emptyAbort.isCompleted) _emptyAbort.complete();
    }
  }

  List<String> get _anomalyVisibleSelectableIds => <String>[
    for (final target in _targets)
      if (target.isSelectable && _anomalyMatchesFilter(target))
        target.observationId,
  ];

  String _anomalyOriginalSpecies(ClusterReviewTarget target) {
    final species = target.box.species.trim();
    if (species.isNotEmpty) return species;
    final names = target.item.species
        .map((name) => name.trim())
        .where((name) => name.isNotEmpty)
        .toList(growable: false);
    return names.isEmpty ? '未记录' : names.join(' / ');
  }

  _AnomalySuggestionView _anomalySuggestionFor(ClusterReviewTarget target) {
    final id = target.observationId.trim();
    final loaded = _anomalySuggestions[id];
    if (loaded != null) {
      final species = loaded.species.trim();
      if (species.isNotEmpty) {
        return _AnomalySuggestionView(
          source: _AnomalySuggestionSource.feature,
          species: species,
          similarity: loaded.similarity.isFinite ? loaded.similarity : null,
        );
      }
    }
    final groupSuggestion = target.suggestedSpecies?.trim() ?? '';
    if (groupSuggestion.isNotEmpty) {
      return _AnomalySuggestionView(
        source: _AnomalySuggestionSource.group,
        species: groupSuggestion,
      );
    }
    if (_anomalySuggestionsLoading) {
      return const _AnomalySuggestionView(
        source: _AnomalySuggestionSource.loading,
      );
    }
    if (_anomalySuggestionsFailed) {
      return const _AnomalySuggestionView(
        source: _AnomalySuggestionSource.failed,
      );
    }
    return const _AnomalySuggestionView(source: _AnomalySuggestionSource.none);
  }

  Future<void> _loadAnomalySuggestions() async {
    final loader = widget.loadSuggestions;
    if (!widget.anomalyReview || loader == null) return;
    final generation = ++_anomalySuggestionGeneration;
    _anomalySuggestionsLoading = true;
    _anomalySuggestionsFailed = false;
    final targets = List<ClusterReviewTarget>.unmodifiable(_targets);
    try {
      final suggestions = await Future.sync(() => loader(targets));
      if (!mounted || generation != _anomalySuggestionGeneration) return;
      final normalized = <String, ({String species, double similarity})>{};
      for (final entry in suggestions.entries) {
        final id = entry.key.trim();
        final species = entry.value.species.trim();
        if (!_byId.containsKey(id) || species.isEmpty) continue;
        normalized[id] = (species: species, similarity: entry.value.similarity);
      }
      _updateClusterState(() {
        _anomalySuggestions =
            Map<String, ({String species, double similarity})>.unmodifiable(
              normalized,
            );
        _anomalySuggestionsLoading = false;
        _anomalySuggestionsFailed = false;
      });
    } catch (_) {
      if (!mounted || generation != _anomalySuggestionGeneration) return;
      _updateClusterState(() {
        _anomalySuggestions =
            const <String, ({String species, double similarity})>{};
        _anomalySuggestionsLoading = false;
        _anomalySuggestionsFailed = true;
      });
    }
  }

  void _setAnomalyFilter(_AnomalyFilter filter) {
    if (_clusterEmptyView && filter == _AnomalyFilter.suspectedEmpty) {
      filter = _AnomalyFilter.all;
    }
    if (_anomalyFilter == filter) return;
    HapticFeedback.selectionClick();
    _updateClusterState(() {
      _anomalyFilter = filter;
      _pagedBox = null;
      _focusedBox = null;
      final visible = _visibleReviewTargets;
      final active = _activeId == null ? null : _byId[_activeId];
      if (filter == _AnomalyFilter.suspectedEmpty ||
          active == null ||
          !_anomalyMatchesFilter(active)) {
        _setActiveTarget(
          visible
                  .where((target) => target.isSelectable)
                  .firstOrNull
                  ?.observationId ??
              visible.firstOrNull?.observationId,
        );
      }
      _refreshSelectedFileCount();
    });
  }

  void _useAnomalySuggestion(String species) {
    final value = species.trim();
    if (value.isEmpty) return;
    _speciesEdited = true;
    _speciesController.value = TextEditingValue(
      text: value,
      selection: TextSelection.collapsed(offset: value.length),
    );
    _speciesFocusNode.requestFocus();
  }

  List<MapEntry<String, ClusterReviewTarget>> _anomalyPrimaryEntries(
    ClusterReviewTarget target,
  ) {
    final result = <MapEntry<String, ClusterReviewTarget>>[];
    final seenSpecies = <String>{};
    for (final entry in target.primaryTargets.entries) {
      final species = entry.key.trim();
      final primary = entry.value;
      if (species.isEmpty ||
          primary.observationId.trim().isEmpty ||
          !seenSpecies.add(species)) {
        continue;
      }
      result.add(MapEntry<String, ClusterReviewTarget>(species, primary));
      if (result.length == 2) break;
    }
    return result;
  }

  bool _isClusterPeer(ClusterReviewTarget t) =>
      widget.loadClusterPeers != null &&
      widget.initialAnomalyIds?.contains(t.observationId) == false;

  void _setIncludeClusterPeers(bool include) {
    if (include == _includeClusterPeers || widget.loadClusterPeers == null) {
      return;
    }
    HapticFeedback.selectionClick();
    _updateClusterState(() {
      _includeClusterPeers = include;
      if (include) {
        final firstLoad = _hiddenPeers == null;
        final peers = _hiddenPeers ?? widget.loadClusterPeers!();
        _hiddenPeers = null;
        final files = <String>{};
        for (final peer in peers) {
          final id = peer.observationId;
          if (!_isClusterPeer(peer) || _byId.containsKey(id)) continue;
          _targets.add(peer);
          _byId[id] = peer;
          final members = _dedupeTargets([...peer.linkedTargets, peer]);
          _linkedByRepresentative[id] = members;
          _allRepresentativeIds.add(id);
          if (peer.isSelectable) _selectableTargetIds.add(id);
          if (firstLoad && widget.onMarkBoxEmpty != null) {
            for (final member in members) {
              if (files.add(member.item.path)) {
                _overlaps.addAll(reviewOverlaps(member.item));
              }
            }
          }
        }
        _targets.sort(_compareTargets);
      } else {
        // Remove peers from every action's source, not just from the grid.
        // Reopening does not resurrect a checked or already saved peer.
        _hiddenPeers = _targets.where(_isClusterPeer).toList();
        _targets.removeWhere(_isClusterPeer);
        for (final peer in _hiddenPeers!) {
          final id = peer.observationId;
          _byId.remove(id);
          _linkedByRepresentative.remove(id);
          _selectableTargetIds.remove(id);
          _allRepresentativeIds.remove(id);
          _normalSelection.remove(id);
          _emptySelection.remove(id);
          _excluded.remove(id);
          _emptyPriority.remove(id);
        }
      }
      _allEffectiveTargets
        ..clear()
        ..addAll(
          _dedupeTargets(
            _linkedByRepresentative.values.expand((members) => members),
          ),
        );
      _refreshOverlappingTracks();
      if (_activeTarget == null) {
        _setActiveTarget(_anomalyVisibleTargets.firstOrNull?.observationId);
      }
      _refreshTargetCounts();
      _refreshSelectedFileCount();
    });
  }

  void _selectCluster(String clusterId) {
    final matches = _targets.where(
      (target) =>
          target.clusterId == clusterId &&
          target.isSelectable &&
          !_excluded.contains(target.observationId),
    );
    _updateClusterState(() {
      _anomalyFilter = _AnomalyFilter.all;
      _selected
        ..clear()
        ..addAll(matches.map((target) => target.observationId));
      _setActiveTarget(_selected.firstOrNull ?? _activeId);
      _refreshSelectedFileCount();
    });
  }

  Widget _reviewFilterChip(BuildContext context, _AnomalyFilter filter) {
    final theme = Theme.of(context);
    return guideAction(
      _guideStep,
      'anomaly-filter-${filter.name}',
      ChoiceChip(
        key: ValueKey('anomaly-filter-${filter.label}'),
        label: Text(
          filter == _AnomalyFilter.overlap
              ? '同帧重叠 $_overlapCount 组'
              : filter == _AnomalyFilter.suspectedEmpty
              ? _emptyLoading
                    ? '疑似空片 · 计算中'
                    : _emptyUnavailable
                    ? '疑似空片 · 暂不可用'
                    : '疑似空片 ${_emptyPriority.length}'
              : widget.combinedBuckets && filter == _AnomalyFilter.all
              ? '全部目标'
              : filter.label,
        ),
        tooltip: filter == _AnomalyFilter.overlap
            ? '同一帧中，小框至少有 35% 与另一框重合。请核对是否为不同个体。'
            : filter == _AnomalyFilter.suspectedEmpty
            ? '按同机位历史空片、检测强度和轨迹特征排序，每条轨迹只展示一次。请人工核对，不会自动标空。'
            : null,
        selected: _anomalyFilter == filter,
        showCheckmark: false,
        visualDensity: VisualDensity.compact,
        materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
        labelPadding: const EdgeInsets.symmetric(horizontal: 4),
        padding: const EdgeInsets.symmetric(horizontal: 2),
        labelStyle: theme.textTheme.labelSmall?.copyWith(
          fontWeight: _anomalyFilter == filter
              ? FontWeight.w700
              : FontWeight.w500,
        ),
        onSelected:
            filter == _AnomalyFilter.suspectedEmpty &&
                (_emptyLoading || _emptyUnavailable)
            ? null
            : (_) => _setAnomalyFilter(filter),
      ),
    );
  }

  Widget _buildAnomalyFilters(BuildContext context) {
    final theme = Theme.of(context);
    final clusters = <String, int>{
      for (final t in _targets)
        if (t.clusterNumber > 0 && t.clusterId.isNotEmpty)
          t.clusterId: t.clusterNumber,
    }.entries.toList()..sort((a, b) => a.value.compareTo(b.value));
    Widget clusterAction(MapEntry<String, int> cluster) => Tooltip(
      message: '只勾选簇${cluster.value}的可编辑轨迹，保留已筛除项',
      child: ActionChip(
        key: ValueKey('bucket-select-cluster-${cluster.key}'),
        avatar: const Icon(Icons.checklist_rounded, size: 16),
        label: Text('勾选簇${cluster.value}'),
        labelStyle: theme.textTheme.labelSmall,
        visualDensity: VisualDensity.compact,
        materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
        onPressed: () => _selectCluster(cluster.key),
      ),
    );
    return Wrap(
      key: const ValueKey('anomaly-filters'),
      crossAxisAlignment: WrapCrossAlignment.center,
      spacing: 4,
      runSpacing: 2,
      children: <Widget>[
        if (widget.loadClusterPeers != null)
          Tooltip(
            message: '默认仅审核所选分组。开启后显示当前目录内同簇的其他目标，不会自动勾选。关闭后移除组外勾选。',
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Switch(
                  key: const ValueKey('include-cluster-peers'),
                  value: _includeClusterPeers,
                  materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
                  onChanged: _setIncludeClusterPeers,
                ),
                InkWell(
                  onTap: () => _setIncludeClusterPeers(!_includeClusterPeers),
                  child: Padding(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 4,
                      vertical: 8,
                    ),
                    child: Text('包含同簇其他目标', style: theme.textTheme.labelMedium),
                  ),
                ),
              ],
            ),
          ),
        for (final filter in _AnomalyFilter.values.where(
          (f) => switch (f) {
            _AnomalyFilter.fixed => widget.targets.any(
              (t) => t.issues.contains('疑似固定误检'),
            ),
            _AnomalyFilter.overlap => _overlappingTrackIds.isNotEmpty,
            _AnomalyFilter.suspectedEmpty => widget.loadEmptyPriority != null,
            _ => true,
          },
        ))
          _reviewFilterChip(context, filter),
        if (clusters.length <= 3)
          for (final cluster in clusters) clusterAction(cluster)
        else
          SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            child: Row(
              spacing: 4,
              children: clusters.map(clusterAction).toList(),
            ),
          ),
      ],
    );
  }

  Widget _buildAnomalyTileDetails(
    BuildContext context,
    ClusterReviewTarget target, {
    required bool active,
    required bool excluded,
  }) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final id = target.observationId;
    final issues = _orderedAnomalyIssues(target);
    final original = _anomalyOriginalSpecies(target);
    final linked = _associationSummary(_linkedTargetsForId(id));
    final status = target.isProtected
        ? target.protectionReason ?? '受保护'
        : excluded
        ? '已筛除'
        : null;
    final issue = issues.isEmpty ? '未标注' : issues.join('、');
    final detail = [
      if (status != null) status,
      if (_isClusterPeer(target)) '组外',
      if (_emptyPriority.containsKey(id)) '疑似空片',
      if (target.clusterNumber > 0) '簇${target.clusterNumber}',
      if (original != 'Unknown' && original != '未记录') original,
      issue,
    ].join(' · ');
    final tooltip = [
      target.item.path,
      '原物种：$original · $issue',
      if (_emptyPriority[id] case final reason?) '疑似空片 · $reason，需人工核对',
      _anomalySuggestionFor(target).detailLabel,
      '${target.trajectoryLabel} · 关联 ${linked.count} ${linked.unit}',
      if (status != null) status,
      'Ctrl + 点击查看放大图',
    ].join('\n');
    return Tooltip(
      message: _guideStep == null ? tooltip : '',
      child: Column(
        mainAxisAlignment: MainAxisAlignment.center,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              Expanded(
                child: Text(
                  target.displayFilename,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.labelMedium?.copyWith(
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ),
              const SizedBox(width: 4),
              Text(
                '${linked.count}${linked.unit}',
                key: ValueKey('cr-linked-$id'),
                maxLines: 1,
                style: theme.textTheme.labelSmall?.copyWith(
                  color: active ? scheme.primary : scheme.onSurfaceVariant,
                  fontFeatures: const [FontFeature.tabularFigures()],
                ),
              ),
            ],
          ),
          const SizedBox(height: 2),
          Text(
            detail,
            key: ValueKey('anomaly-issues-$id'),
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.labelSmall?.copyWith(
              color: status != null || issues.contains('拒识')
                  ? scheme.error
                  : scheme.onSurfaceVariant,
            ),
          ),
        ],
      ),
    );
  }

  Widget _anomalyComparisonHeading(
    BuildContext context,
    ClusterReviewTarget target,
    bool hasReferences,
  ) {
    final theme = Theme.of(context);
    final suggestion = _anomalySuggestionFor(target);
    final species = suggestion.species;
    final hint = Text(
      suggestion.detailLabel,
      key: ValueKey('anomaly-suggestion-detail-${target.observationId}'),
      style: theme.textTheme.labelMedium?.copyWith(
        color: species == null
            ? theme.colorScheme.onSurfaceVariant
            : theme.colorScheme.primary,
      ),
    );
    return Wrap(
      alignment: WrapAlignment.spaceBetween,
      crossAxisAlignment: WrapCrossAlignment.center,
      spacing: 8,
      children: [
        Text(
          hasReferences ? '同组主要物种对照' : '审核建议',
          style: theme.textTheme.titleSmall?.copyWith(
            fontWeight: FontWeight.w600,
          ),
        ),
        if (species == null)
          hint
        else
          TextButton(
            key: const ValueKey('anomaly-use-suggestion'),
            onPressed: () => _useAnomalySuggestion(species),
            style: TextButton.styleFrom(
              padding: const EdgeInsets.symmetric(horizontal: 6),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                const Icon(Icons.auto_awesome_rounded, size: 15),
                const SizedBox(width: 6),
                Flexible(child: hint),
                const SizedBox(width: 10),
                const Text('填入'),
              ],
            ),
          ),
      ],
    );
  }

  Widget _buildAnomalyPrimaryCard(
    BuildContext context,
    ClusterReviewTarget target,
    String species,
    ClusterReviewTarget primary, {
    required bool stacked,
    required bool canAssign,
    required double thumbHeight,
  }) {
    final theme = Theme.of(context);
    final support = primary.primarySupport.trim();
    final thumbWidth = thumbHeight * (stacked ? 1.05 : 1.4);
    final decodeWidth = (thumbWidth * MediaQuery.devicePixelRatioOf(context))
        .ceil()
        .clamp(128, 320);
    final thumb = Material(
      color: theme.colorScheme.surfaceContainerHighest,
      borderRadius: BorderRadius.circular(12),
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        key: ValueKey('anomaly-expand-primary-$species'),
        onSecondaryTapUp: reviewLocationHandler(
          context,
          primary.observationId,
          widget.onLocate == null ? null : (_) => widget.onLocate!(primary),
        ),
        onTap: () => showReviewFrameDialog(
          context,
          title: '$species · ${primary.displayFilename}',
          subtitle: support,
          load: () async => widget.loadFrame == null
              ? ReviewFrame(await widget.loadContext(primary.observationId))
              : await widget.loadFrame!(primary.observationId),
        ),
        child: Semantics(
          label: '查看$species对照原图',
          button: true,
          child: SizedBox(
            width: thumbWidth,
            height: thumbHeight,
            child: ReviewImage(
              key: ValueKey('anomaly-primary-thumb-$species'),
              future: _thumbnailFor(primary.observationId),
              decodeWidth: decodeWidth,
              fit: BoxFit.contain,
              onRetry: () => _retryThumbnail(primary.observationId),
              retryKey: ValueKey('anomaly-primary-retry-$species'),
            ),
          ),
        ),
      ),
    );
    final assign = FilledButton.tonal(
      key: ValueKey('anomaly-assign-$species'),
      style: FilledButton.styleFrom(
        padding: const EdgeInsets.symmetric(horizontal: 14),
        minimumSize: const Size(48, 36),
      ),
      onPressed: canAssign && _isAssignableSpecies(species)
          ? () => unawaited(_confirmAssignPrimarySpecies(target, species))
          : null,
      child: Text(
        '赋予 $species',
        key: stacked ? ValueKey('anomaly-primary-species-$species') : null,
        maxLines: 2,
        textAlign: TextAlign.center,
        overflow: TextOverflow.ellipsis,
      ),
    );
    final description = Row(
      children: [
        thumb,
        SizedBox(width: stacked ? 8 : 12),
        Expanded(
          child: Column(
            crossAxisAlignment: stacked
                ? CrossAxisAlignment.center
                : CrossAxisAlignment.start,
            children: [
              if (stacked)
                assign
              else
                Text(
                  species,
                  key: ValueKey('anomaly-primary-species-$species'),
                  style: theme.textTheme.titleSmall?.copyWith(
                    fontWeight: FontWeight.w700,
                  ),
                ),
              if (support.isNotEmpty) ...[
                SizedBox(height: stacked ? 0 : 4),
                Text(
                  support,
                  key: ValueKey('anomaly-primary-support-$species'),
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ],
            ],
          ),
        ),
      ],
    );
    return KeyedSubtree(
      key: ValueKey('anomaly-primary-$species'),
      child: stacked
          ? description
          : Row(
              children: [
                Expanded(child: description),
                const SizedBox(width: 8),
                ConstrainedBox(
                  constraints: const BoxConstraints(maxWidth: 132),
                  child: assign,
                ),
              ],
            ),
    );
  }

  Widget _anomalyDetails(
    BuildContext context,
    ClusterReviewTarget target,
    ClusterReviewTarget displayed,
    double width,
    double height,
    double scale,
  ) {
    final entries = _anomalyPrimaryEntries(target);
    final paired = entries.length == 2 && width >= 388 * scale;
    final stacked = paired || width < 338 * scale;
    final canAssign =
        _selectedBoxCount > 0 ||
        _effectiveTargetsForRepresentatives([target]).isNotEmpty;
    final thumbHeight = height < 190
        ? 64.0
        : stacked
        ? 68.0
        : (height * .17).clamp(68.0, 104.0);
    Widget card(MapEntry<String, ClusterReviewTarget> entry) =>
        _buildAnomalyPrimaryCard(
          context,
          target,
          entry.key,
          entry.value,
          stacked: stacked,
          canAssign: canAssign,
          thumbHeight: thumbHeight,
        );
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        if (_overlappingTrackIds.contains(target.observationId))
          _overlapDetails(context, target, displayed),
        _anomalyComparisonHeading(context, target, entries.isNotEmpty),
        if (entries.isNotEmpty) ...[
          const SizedBox(height: 4),
          if (paired)
            Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Expanded(child: card(entries.first)),
                const SizedBox(width: 16),
                Expanded(child: card(entries.last)),
              ],
            )
          else
            for (final entry in entries) ...[
              if (entry != entries.first) const SizedBox(height: 12),
              card(entry),
            ],
        ],
      ],
    );
  }

  Future<void> _confirmAssignPrimarySpecies(
    ClusterReviewTarget target,
    String species,
  ) async {
    final normalizedSpecies = species.trim();
    if (normalizedSpecies.isEmpty || !_isAssignableSpecies(normalizedSpecies)) {
      return;
    }
    final current = _effectiveTargetsForRepresentatives([target]);
    // Snapshot the visible selection so confirmation and submission always
    // refer to exactly the same boxes, even if the ranking finishes loading.
    final representatives = _selectedRepresentatives;
    final selected = _effectiveTargetsForRepresentatives(representatives);
    if (current.isEmpty && selected.isEmpty) return;
    var scope = current.isEmpty
        ? _AssignmentScope.selected
        : _AssignmentScope.currentTrack;
    HapticFeedback.lightImpact();
    final effective = await showDialog<List<ClusterReviewTarget>>(
      context: _clusterContext,
      barrierDismissible: false,
      builder: (dialogContext) => StatefulBuilder(
        builder: (context, update) {
          final batch = scope == _AssignmentScope.selected;
          final chosen = batch ? selected : current;
          final files = chosen.map((t) => t.item.path).toSet();
          final source = batch ? '已选的 ${representatives.length} 条轨迹' : '当前轨迹';
          return AlertDialog(
            key: const ValueKey('cr-confirm-dialog'),
            title: const NeriDialogTitle(
              icon: Icons.sell_rounded,
              title: '确认修改物种',
            ),
            content: SizedBox(
              width: 420,
              child: ScrollConfiguration(
                behavior: _mouseDragScrollBehavior(dialogContext),
                child: RoundedScrollViewport.singleChild(
                  padding: const EdgeInsets.symmetric(vertical: 6),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      SegmentedButton<_AssignmentScope>(
                        segments: [
                          ButtonSegment(
                            value: _AssignmentScope.currentTrack,
                            label: const Text('仅当前轨迹'),
                            enabled: current.isNotEmpty,
                          ),
                          ButtonSegment(
                            value: _AssignmentScope.selected,
                            label: const Text('选中照片'),
                            enabled: selected.isNotEmpty,
                          ),
                        ],
                        selected: {scope},
                        onSelectionChanged: (value) {
                          HapticFeedback.selectionClick();
                          update(() => scope = value.single);
                        },
                      ),
                      const SizedBox(height: 12),
                      Text(
                        '将$source的 ${chosen.length} 个框改为“$normalizedSpecies”，涉及 ${files.length} 个文件。其他轨迹不变，可整批撤销。',
                        key: const ValueKey('cr-confirm-count'),
                      ),
                      ReviewSpeciesType(
                        _speciesSearch.typeOf(normalizedSpecies),
                      ),
                    ],
                  ),
                ),
              ),
            ),
            actions: <Widget>[
              TextButton(
                onPressed: () => Navigator.of(dialogContext).pop(),
                child: const Text('返回核对'),
              ),
              FilledButton(
                key: const ValueKey('cr-confirm-submit'),
                onPressed: () {
                  HapticFeedback.lightImpact();
                  Navigator.of(dialogContext).pop(chosen);
                },
                child: Text('确认改为“$normalizedSpecies”'),
              ),
            ],
          );
        },
      ),
    );
    if (!mounted || effective == null) return;
    await _submitSelection(
      ClusterBatchReviewSelection(
        action: ClusterBatchReviewAction.assignSpecies,
        speciesName: normalizedSpecies,
        observationIds: effective
            .map((item) => item.observationId)
            .toList(growable: false),
      ),
    );
  }

  String _cameraParentDirectory(String rawPath) {
    final normalized = rawPath.trim().replaceAll('\\', '/');
    if (normalized.isEmpty) return '';
    final trimmed = normalized.length > 1
        ? normalized.replaceFirst(RegExp(r'/+$'), '')
        : normalized;
    final separator = trimmed.lastIndexOf('/');
    if (separator < 0) return '';
    if (separator == 0) return '/';
    return trimmed.substring(0, separator);
  }

  String _cameraDirectoryName(String directory) {
    final normalized = directory.replaceAll('\\', '/');
    if (normalized == '/') return '/';
    final trimmed = normalized.replaceFirst(RegExp(r'/+$'), '');
    final separator = trimmed.lastIndexOf('/');
    return separator >= 0 ? trimmed.substring(separator + 1) : trimmed;
  }

  ({
    bool enabled,
    String reason,
    List<ClusterReviewTarget> targets,
    String? cameraLabel,
  })
  _cameraLinkEligibility(ClusterReviewTarget single) {
    final associated = _linkedTargetsForId(single.observationId);
    final effective = associated
        .where(
          (target) =>
              target.isSelectable && !_excluded.contains(target.observationId),
        )
        .toList();
    if (effective.isEmpty) {
      return (
        enabled: false,

        reason: '所选目标没有可联动修改的未保护框',
        targets: const <ClusterReviewTarget>[],
        cameraLabel: null,
      );
    }
    final directories = <String, String>{};
    var missingDirectory = false;
    for (final target in associated) {
      final directory = _cameraParentDirectory(target.item.path);
      if (directory.isEmpty) {
        missingDirectory = true;
        continue;
      }
      directories.putIfAbsent(directory.toLowerCase(), () => directory);
    }
    if (missingDirectory) {
      return (
        enabled: false,

        reason: '所选关联框缺少机位目录信息，无法联动标空',
        targets: const <ClusterReviewTarget>[],
        cameraLabel: null,
      );
    }
    if (directories.length != 1) {
      return (
        enabled: false,

        reason: '跨机位：所选关联框不在同一机位父目录',
        targets: const <ClusterReviewTarget>[],
        cameraLabel: null,
      );
    }
    final directory = directories.values.single;
    return (
      enabled: true,

      reason: '将先搜索同机位关联框，复核后再确认标空',
      targets: effective,
      cameraLabel: _cameraDirectoryName(directory),
    );
  }

  bool _canLinkTrack(ClusterReviewTarget target) =>
      (widget.anomalyReview ||
          (!widget.manualReview && widget.onCameraLink != null)) &&
      widget.enableCameraLink &&
      target.isSelectable &&
      (_trackView
          ? _tileIds(target.observationId).any((id) => !_excluded.contains(id))
          : !_excluded.contains(target.observationId));

  GestureTapUpCallback? _targetMenuHandler(
    ClusterReviewTarget representative,
    ClusterReviewTarget displayed,
  ) {
    if (!_canLinkTrack(representative) && widget.onLocate == null) return null;
    return (details) => unawaited(
      _showTargetMenu(representative, displayed, details.globalPosition),
    );
  }

  Future<void> _showTargetMenu(
    ClusterReviewTarget target,
    ClusterReviewTarget displayed,
    Offset point,
  ) async {
    final link =
        _canLinkTrack(target) &&
            displayed.isSelectable &&
            (target == displayed ||
                !_excluded.contains(displayed.observationId))
        ? _cameraLinkEligibility(target)
        : null;
    if (link == null &&
        widget.onLocate == null &&
        !_canEmptyOverlappingBox(target, displayed)) {
      return;
    }
    final overlay =
        Overlay.of(_clusterContext).context.findRenderObject()! as RenderBox;
    final action = await showMenu<_TargetAction>(
      context: _clusterContext,
      position: RelativeRect.fromSize(
        overlay.globalToLocal(point) & Size.zero,
        overlay.size,
      ),
      items: [
        if (widget.onLocate != null) reviewLocationItem(_TargetAction.locate),
        if (_canEmptyOverlappingBox(target, displayed))
          const PopupMenuItem(
            key: ValueKey('anomaly-empty-box'),
            value: _TargetAction.markBoxEmpty,
            child: Row(
              children: [
                Icon(Icons.crop_free_rounded, size: 20),
                SizedBox(width: 10),
                Flexible(child: Text('仅标空当前框')),
              ],
            ),
          ),
        if (_allowTrackEmpty && link?.enabled == true)
          const PopupMenuItem(
            key: ValueKey('anomaly-empty-single'),
            value: _TargetAction.markTrackEmpty,
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Icon(Icons.hide_image_rounded, size: 20),
                SizedBox(width: 10),
                Flexible(child: Text('空（仅此轨迹）')),
              ],
            ),
          ),
        if (link != null)
          PopupMenuItem(
            key: const ValueKey('anomaly-link-single'),
            value: _TargetAction.linkCamera,
            enabled: link.enabled,
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                const Icon(Icons.camera_alt_outlined, size: 20),
                const SizedBox(width: 10),
                Flexible(child: Text(link.enabled ? '同机位联动标空' : link.reason)),
              ],
            ),
          ),
      ],
    );
    if (!mounted || action == null) return;
    if (action == _TargetAction.locate) {
      if (widget.onLocate?.call(displayed) == true && mounted) {
        Navigator.of(_clusterContext).pop();
      }
      return;
    }
    if (action == _TargetAction.markBoxEmpty) {
      await _confirmEmptyOverlappingBox(target, displayed);
      return;
    }
    if (!_canLinkTrack(target)) return;
    if (action == _TargetAction.markTrackEmpty) {
      await _confirmSubmit(markEmpty: true, single: target);
    } else if (action == _TargetAction.linkCamera) {
      await _confirmLinkCameraEmpty(target, displayed);
    }
  }

  Future<void> _confirmLinkCameraEmpty(
    ClusterReviewTarget single,
    ClusterReviewTarget displayed,
  ) async {
    final link = _cameraLinkEligibility(single);
    if (!link.enabled) return;
    final chosen = link.targets;
    final files = chosen
        .map((target) => target.item.path)
        .where((path) => path.isNotEmpty)
        .toSet();
    final cameraLabel = link.cameraLabel ?? '当前机位';
    final guide = widget.practiceCameraLink
        ? const ReviewGuideStep(
            2,
            2,
            'cr-link-camera-confirm',
            '核对机位和框数后开始搜索。搜索不会修改标注，下一步还可调整范围。',
          )
        : null;
    HapticFeedback.lightImpact();
    final accepted = await showDialog<bool>(
      context: _clusterContext,
      barrierDismissible: false,
      builder: (dialogContext) => AlertDialog(
        key: const ValueKey('cr-link-camera-confirm-dialog'),
        title: const NeriDialogTitle(
          icon: Icons.link_rounded,
          title: '同机位联动标空',
        ),
        content: SizedBox(
          width: 430,
          child: ScrollConfiguration(
            behavior: _mouseDragScrollBehavior(dialogContext),
            child: RoundedScrollViewport.singleChild(
              padding: const EdgeInsets.symmetric(vertical: 6),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: <Widget>[
                  if (guide != null) ...[
                    ReviewGuideBar(guide),
                    const SizedBox(height: 10),
                  ],
                  Text(
                    '将在机位“$cameraLabel”快速搜索相似框，复核时自动补查固定背景。新增结果默认不勾选。',
                    key: const ValueKey('cr-link-camera-scope'),
                  ),
                  const SizedBox(height: 8),
                  Text(
                    '仅使用右击的这条轨迹，忽略其他勾选，关联 '
                    '${chosen.length} 个未保护框，涉及 ${files.length} 个文件。',
                    key: const ValueKey('cr-link-camera-count'),
                  ),
                  const SizedBox(height: 10),
                  Text(
                    '搜索后会打开复核窗，由你确认最终标空范围；现在不会直接修改标注。',
                    key: const ValueKey('cr-link-camera-note'),
                    style: Theme.of(dialogContext).textTheme.bodySmall,
                  ),
                ],
              ),
            ),
          ),
        ),
        actions: <Widget>[
          TextButton(
            key: const ValueKey('cr-link-camera-cancel'),
            onPressed: () => Navigator.of(dialogContext).pop(false),
            child: const Text('返回核对'),
          ),
          guideAction(
            guide,
            'cr-link-camera-confirm',
            FilledButton(
              key: const ValueKey('cr-link-camera-confirm'),
              onPressed: () {
                HapticFeedback.lightImpact();
                Navigator.of(dialogContext).pop(true);
              },
              child: const Text('开始搜索并复核'),
            ),
          ),
        ],
      ),
    );
    if (!mounted || accepted != true) return;
    // Use the frame actually clicked for the spatial lookup, without
    // reintroducing a protected frame or any other checked tracks.
    final ids = [
      for (final target in chosen)
        if (target.observationId == displayed.observationId)
          target.observationId,
      for (final target in chosen)
        if (target.observationId != displayed.observationId)
          target.observationId,
    ];
    final review = widget.onCameraLink;
    if (review != null) {
      final saved = await review(ids);
      if (mounted && saved.isNotEmpty) {
        _removeReviewedTracks(saved, cameraLink: true);
      }
      return;
    }
    Navigator.of(_clusterContext).pop(
      ClusterBatchReviewSelection(
        action: ClusterBatchReviewAction.linkCameraEmpty,
        speciesName: '空',
        observationIds: ids,
      ),
    );
  }

  void _removeReviewedTracks(
    Set<String> saved, {
    bool cameraLink = false,
    bool markedEmpty = true,
  }) {
    if (!widget.manualReview) {
      _removeClusterBoxes(saved);
      return;
    }
    // Nested overlap review may have resolved just one observation.
    // Keep the rest of each track available for review.
    if (cameraLink) {
      final partial = <String>[];
      for (final members in _linkedByRepresentative.values) {
        if (members.any((m) => !saved.contains(m.observationId))) {
          partial.addAll(
            members.map((m) => m.observationId).where(saved.contains),
          );
        }
      }
      _resolvedCompanions.addAll(
        saved.where(widget.overlapCompanions.containsKey),
      );
      for (final id in partial) {
        final owner = _targets
            .where(
              (t) => _linkedTargetsForId(
                t.observationId,
              ).any((m) => m.observationId == id),
            )
            .firstOrNull;
        if (owner != null) _removeFrame(owner, id, empty: true);
      }
      _hiddenPeers?.removeWhere(
        (target) =>
            saved.contains(target.observationId) ||
            target.linkedTargets.any(
              (member) => saved.contains(member.observationId),
            ),
      );
    }
    // Camera search can report a representative ID for a whole match.
    // Regular batches must account for all editable boxes of each track.
    final removed = {
      for (final entry in _linkedByRepresentative.entries)
        if (cameraLink
            ? entry.value.any((t) => saved.contains(t.observationId))
            : saved.contains(entry.key) &&
                  entry.value.every(
                    (t) => t.isProtected || saved.contains(t.observationId),
                  ))
          entry.key,
    };
    if (removed.isEmpty) return;
    final visible = _anomalyVisibleTargets;
    // Keep the same part of the list in view when earlier rows disappear.
    // The viewport clamps the offset if the shortened list ends here.
    if (_anomalyScroll.hasClients && _gridRowStride > 0) {
      final offset = _anomalyScroll.offset;
      final firstRow = (offset / _gridRowStride).floor();
      if (firstRow > 0 && firstRow * _gridColumns < visible.length) {
        final anchor = visible.indexWhere(
          (t) => !removed.contains(t.observationId),
          firstRow * _gridColumns,
        );
        if (anchor >= 0) {
          final newIndex = visible
              .take(anchor)
              .where((t) => !removed.contains(t.observationId))
              .length;
          final rows = firstRow - newIndex ~/ _gridColumns;
          if (rows > 0) _anomalyScroll.jumpTo(offset - rows * _gridRowStride);
        }
      }
    }
    _updateClusterState(() {
      if (removed.contains(_activeId)) {
        final remaining = visible.where(
          (t) => !removed.contains(t.observationId),
        );
        _setActiveTarget(
          visible
                  .skipWhile((t) => t.observationId != _activeId)
                  .where((t) => !removed.contains(t.observationId))
                  .firstOrNull
                  ?.observationId ??
              remaining.lastOrNull?.observationId,
        );
      }
      _targets.removeWhere((t) => removed.contains(t.observationId));
      for (final id in removed) {
        _byId.remove(id);
        for (final member in _linkedByRepresentative.remove(id)!) {
          _thumbnails.evict(member.observationId);
          _contexts.evict(member.observationId);
        }
      }
      _normalSelection.removeAll(removed);
      _emptySelection.removeAll(removed);
      _emptyPriority.removeWhere((id, _) => removed.contains(id));
      if (_emptyPriority.isEmpty) _pinEmpty = false;
      _excluded.removeAll(removed);
      _selectableTargetIds.removeAll(removed);
      _allRepresentativeIds.removeAll(removed);
      if (markedEmpty) _forgetEmptyBoxes(saved);
      _refreshOverlappingTracks();
      _allEffectiveTargets
        ..clear()
        ..addAll(
          _dedupeTargets(
            _linkedByRepresentative.values.expand((group) => group),
          ),
        );
      _refreshTargetCounts();
      _refreshSelectedFileCount();
    });
  }
}
