part of 'species_validation_screen.dart';

/// Runs only while the quick review is open. The original proposal remains
/// usable if the supplemental job fails or the user submits immediately.
class _CameraRefinement extends ValueNotifier<CameraReviewUpdate> {
  _CameraRefinement(this.client, this.parse, this.groupKeys)
    : super(const CameraReviewUpdate(status: '补查固定背景'));

  final NeriApiClient client;
  final FalsePositiveCandidate Function(Map<String, dynamic>) parse;
  final Map<String, String> Function(List<FalsePositiveCandidate>) groupKeys;
  String? mergedId;
  String? _jobId;
  Timer? _timer;
  bool _stopped = false;

  Future<void> start(String reviewId) async {
    try {
      final job = await client.startFalsePositiveSearch({
        'scope': 'refine',
        'review_id': reviewId,
      });
      if (_stopped) {
        if (job.jobId.isNotEmpty) {
          unawaited(
            client.cancelFalsePositiveSearch(job.jobId).catchError((_) {}),
          );
        }
        return;
      }
      _jobId = job.jobId;
      _accept(job);
    } catch (_) {
      _failed();
    }
  }

  void _accept(FalsePositiveSearchJob job) {
    if (_stopped) return;
    if (!job.isTerminal && job.jobId.isNotEmpty) {
      final progress = job.total > 0 || job.progress > 0 ? job.progress : null;
      if (progress != value.progress) {
        value = CameraReviewUpdate(status: value.status, progress: progress);
      }
      _timer = Timer(const Duration(milliseconds: 350), () async {
        try {
          _accept(await client.fetchFalsePositiveSearch(job.jobId));
        } catch (_) {
          _failed();
        }
      });
      return;
    }
    final result = job.result;
    if (job.state != 'done' || result == null) {
      _failed();
      return;
    }
    final id = result['review_id'] as String;
    final added = (result['candidates'] as List)
        .cast<Map<String, dynamic>>()
        .map(parse)
        .toList();
    final matched = (result['matched_ids'] as List).cast<String>().toSet();
    final update = CameraReviewUpdate(
      status: '补查完成 · 双重命中 ${matched.length} · 新增 ${added.length}',
      finished: true,
      added: added,
      matchedIds: matched,
      burstKeys: added.isEmpty ? const {} : groupKeys(added),
      trackReview: result['track_review'] == true,
    );
    mergedId = id;
    _jobId = null;
    value = update;
  }

  void _failed() {
    if (_stopped) return;
    value = const CameraReviewUpdate(status: '补查未完成，仍可使用快速结果', finished: true);
    stop();
  }

  void stop() {
    if (_stopped) return;
    _stopped = true;
    _timer?.cancel();
    final id = _jobId;
    if (id != null && id.isNotEmpty) {
      unawaited(client.cancelFalsePositiveSearch(id).catchError((_) {}));
    }
  }

  @override
  void dispose() {
    stop();
    super.dispose();
  }
}

extension _SpeciesValidationReview on SpeciesValidationScreenState {
  bool _canEditBox(DetectionBox box) =>
      !_marking &&
      !_interactionBlocked &&
      (box.observationId?.trim().isNotEmpty ?? false);

  // A local box reference identifies a saved detection, not a model feature.
  String? _feedbackModelFor(DetectionBox box) {
    if (box.observationId?.startsWith('box:') == true) return null;
    final model = widget.classificationModelPath?.trim();
    return model == null || model.isEmpty ? null : model;
  }

  DetectionBox _authoritativeFeedbackBox(
    DetectionItem item,
    DetectionBox requested,
  ) {
    final requestedId = requested.observationId?.trim() ?? '';
    for (final entry in item.detectionBoxes.indexed) {
      final candidate = _withSynthesizedDinoV3ObservationId(
        item,
        entry.$2,
        entry.$1,
      );
      if (requestedId.isNotEmpty && candidate.observationId == requestedId) {
        return candidate;
      }
      if (_sameDetectionBoxSelection(candidate, requested)) return candidate;
    }
    return requested;
  }

  List<Widget> _buildBoxMenuChildren(
    DetectionItem item,
    DetectionBox box,
    List<DetectionBox> visibleBoxes,
  ) {
    final editable = _canEditBox(box);
    final currentItem = _bucketCacheItemByPath[item.path] ?? item;
    final currentBox = currentItem.detectionBoxes.firstWhere(
      (candidate) => _sameDetectionBoxSelection(candidate, box),
      orElse: () => box,
    );
    final persistedCluster = persistedRejectionCluster(currentItem, currentBox);
    final canClusterReview =
        !_marking &&
        !_interactionBlocked &&
        !currentItem.isSequencePending &&
        persistedCluster != null &&
        persistedCluster.isClustered;
    final canSearchSimilar =
        editable &&
        !currentItem.isSequencePending &&
        isDinoDecision(currentBox) &&
        _isRejectedSpeciesName(currentBox.species) &&
        !currentBox.hasHumanLabel &&
        (currentBox.observationId?.trim().isNotEmpty ?? false);
    final burst =
        _groupContextForItem(item)?.group.items ?? const <DetectionItem>[];
    final canLink =
        editable &&
        (_isImage(item) || box.frameIndex != null) &&
        !box.hasHumanLabel &&
        !_isManualDetection(item) &&
        item.validated != true &&
        !_isItemValidated(item);
    return [
      if (!isConfirmedEmptyDinoBox(box))
        MenuItemButton(
          leadingIcon: const Icon(Icons.hide_image_rounded),
          onPressed: editable
              ? () => unawaited(_submitDinoBoxFeedback(box, 'empty'))
              : null,
          child: Text(box.isSuspect ? '确认为误检' : '空'),
        ),
      ...detectionBoxBatchActions(
        clusterNumber: persistedCluster?.isClustered == true
            ? persistedCluster!.number
            : null,
        onCluster: canClusterReview
            ? () => unawaited(_reviewClusterBatch(persistedCluster.id))
            : null,
        onSearchSimilar: canSearchSimilar
            ? () => unawaited(
                _openSimilarRejectionSearch(currentItem, currentBox),
              )
            : null,
        onBurst: canLink && burst.length >= 2
            ? () => _reviewEmptyBoxes(item, box, burst)
            : null,
        onCamera: canLink ? () => _reviewEmptyBoxes(item, box, null) : null,
      ),
      if (box.isSuspect) ...[
        MenuItemButton(
          leadingIcon: const Icon(Icons.verified_outlined),
          onPressed: editable
              ? () => _submitDinoBoxFeedback(box, 'keep')
              : null,
          child: const Text('恢复为有效目标'),
        ),
        MenuItemButton(
          leadingIcon: const Icon(Icons.manage_search_rounded),
          onPressed: () => _showMatchReason(item, box),
          child: const Text('查看匹配依据'),
        ),
      ],
      if (isConfirmedEmptyDinoBox(box))
        MenuItemButton(
          leadingIcon: const Icon(Icons.restore_rounded),
          onPressed: editable
              ? () => unawaited(_confirmRestoreDinoBox(item, box))
              : null,
          child: const Text('恢复为有效目标'),
        ),
      MenuItemButton(
        leadingIcon: const Icon(Icons.edit_note_rounded),
        onPressed: editable
            ? () => unawaited(
                isConfirmedEmptyDinoBox(box)
                    ? _confirmRestoreDinoBox(item, box)
                    : _showDinoBoxSpeciesDialog(box),
              )
            : null,
        child: const Text('修改物种'),
      ),
      _validationMenuDivider,
      MenuItemButton(
        leadingIcon: const Icon(Icons.info_rounded),
        onPressed: () => unawaited(_showDinoBoxDialog(item, box, visibleBoxes)),
        child: const Text('详细信息'),
      ),
    ];
  }

  void _setReviewState(VoidCallback change) {
    final refresh = _refreshManualReview;
    if (refresh == null) {
      _setState(change);
    } else {
      change();
      refresh();
    }
  }

  Future<void> _reviewEmptyBoxes(
    DetectionItem item,
    DetectionBox box,
    List<DetectionItem>? burst, {
    List<_ReviewTarget>? reviewTrack,
    void Function(Set<String> ids, Set<String> paths)? onApplied,
    VoidCallback? onLocated,
    ValueChanged<String>? notify,
  }) async {
    final report = notify ?? _showSnackBar;
    final fromAudit = reviewTrack != null;
    if (!_canEditBox(box) || (!fromAudit && _selectedPath != item.path)) return;
    final input = widget.inputPath;
    final epoch = _pageActivationEpoch;
    final model = fromAudit ? null : _feedbackModelFor(box);
    final client = widget.apiClient;
    final cameraSearch = burst == null;
    assert(cameraSearch || !fromAudit);
    final searchGeneration = cameraSearch ? ++_reviewSearchGeneration : null;
    final body = <String, dynamic>{
      'input_path': input,
      'scope': cameraSearch ? 'camera' : 'burst',
      if (cameraSearch) 'progressive': true,
      if (reviewTrack != null)
        'seeds': [
          for (final t in reviewTrack)
            {
              'observation_id': t.box.observationId,
              'bbox': t.box.bbox,
              'species': t.box.species,
              if (t.box.trackId != null) 'track_id': t.box.trackId,
            },
        ],
      'file_path': item.path,
      if (model != null) 'classification_model_path': model,
      'observation_id': box.observationId,
      'bbox': box.bbox,
      'track_review': true,
      if (burst != null) 'burst_paths': burst.map((e) => e.path).toList(),
    };
    String? quickId;
    String? appliedId;
    _CameraRefinement? refinement;
    String? locateId;
    if (cameraSearch) {
      _reviewSearchTimer?.cancel();
      _reviewSearchTimer = null;
      _reviewSearchPollGeneration = null;
      _reviewSearchActive = true;
      _reviewSearchJob = null;
      _reviewSearchClient = client;
      _reviewSearchPhotosRequested = false;
      _reviewProgress = null;
      if (mounted) _setReviewState(() => _marking = true);
    } else {
      _reviewProgress = '正在查找连拍组对应框…';
      _setMarking(true);
    }
    try {
      final response = cameraSearch
          ? await _performCameraReviewSearch(
              generation: searchGeneration!,
              body: body,
              client: client,
            )
          : await client.falsePositiveRequest('review', body);
      if (response == null) return;
      quickId = response['review_id'] as String;
      if (!mounted ||
          widget.inputPath != input ||
          epoch != _pageActivationEpoch ||
          (!fromAudit && _selectedPath != item.path)) {
        return;
      }
      if (!cameraSearch) _setState(() => _reviewProgress = null);
      final matches = (response['candidates'] as List)
          .cast<Map<String, dynamic>>()
          .map(_reviewCandidate)
          .toList();
      final trackReview = fromAudit || response['track_review'] == true;
      final canRefine = cameraSearch && response['can_refine'] == true;
      if (matches.isEmpty ||
          (!canRefine &&
              !fromAudit &&
              matches.length == 1 &&
              (!trackReview || matches.single.linkedCount < 2))) {
        report('未找到其他可联动的检测框，未修改标注');
        return;
      }
      if (canRefine) {
        refinement = _CameraRefinement(
          client,
          _reviewCandidate,
          _reviewBurstKeys,
        );
        _reviewRefinement = refinement;
        unawaited(refinement.start(quickId));
      }
      final selected = await showFalsePositiveReview(
        context,
        candidates: matches,
        cameraUpdate: refinement,
        onLocate: (id) => locateId = id,
        trackReview: trackReview,
        loadContext: client.fetchReviewContext,
        loadFrame: client.fetchReviewFrame,
        burst: burst != null,
        burstKeys: burst == null ? _reviewBurstKeys(matches) : const {},
        loadThumbnail: client.fetchReviewThumbnail,
      );
      refinement?.stop();
      if (!mounted ||
          widget.inputPath != input ||
          epoch != _pageActivationEpoch ||
          selected == null ||
          selected.isEmpty) {
        return;
      }
      final frameOnly =
          selected is FalsePositiveReviewSelection && selected.keepSize == null;
      final count = frameOnly
          ? selected.length
          : selected.fold<int>(0, (sum, c) => sum + c.linkedCount);
      _setReviewState(() => _reviewProgress = '正在保存选中的 $count 个框…');
      final keepSize = falsePositiveKeepSizeOf(selected);
      // A size-based selection may have been confirmed before new tracks
      // arrived. It belongs to the original single-box proposal.
      final proposalId =
          keepSize != null && refinement?.value.trackReview == true
          ? quickId
          : refinement?.mergedId ?? quickId;
      final result = await client.falsePositiveRequest('apply', {
        'review_id': proposalId,
        if (frameOnly) 'frame_only': true,
        'observation_ids': selected.map((c) => c.observationId).toList(),
        if (keepSize != null)
          'keep_size': keepSize == FalsePositiveKeepSize.larger
              ? 'larger'
              : 'smaller',
        if (keepSize != null)
          'recommendation_scores': <String, double>{
            for (final candidate in selected)
              candidate.observationId: candidate.score,
          },
      });
      appliedId = proposalId;
      if (!mounted || widget.inputPath != input) return;
      final paths = (result['paths'] as List).cast<String>().toSet();
      final saved = batchFeedbackItems(result);
      final changed = saved.isNotEmpty
          ? saved
          : widget.items.where((i) => paths.contains(i.path)).toList();
      _recordMarkHistory(
        changed.isEmpty ? [item] : changed,
        feedbackOperationId: result['operation_id'] as String,
        feedbackModel: model,
        boxFeedback: true,
      );
      final feedbackCount = result['learning_feedback_count'];
      final learningText = feedbackCount is num && feedbackCount > 0
          ? '，已加入自学习样本 $feedbackCount 条'
          : '';
      onApplied?.call({
        for (final c in selected) c.observationId,
        ...?(result['applied_observation_ids'] as List?)?.whereType<String>(),
      }, paths);
      report(
        '已将 ${paths.length} 个文件中的 ${result['count']} 个框标为空，可整批撤销$learningText',
      );
      _publishBatchFeedback(saved, paths);
    } catch (error) {
      if (mounted &&
          (!cameraSearch || searchGeneration == _reviewSearchGeneration)) {
        final message = error.toString();
        if (widget.inputPath == input &&
            (message.contains('目标已人工标注') ||
                message.contains('标注已改变') ||
                message.contains('目标位置已改变'))) {
          report('标注已更新，正在读取最新结果，未重复标空');
          _refreshAfterBoxEdit([item.path]);
        } else {
          report('联动标空失败：$error');
        }
      }
    } finally {
      if (identical(_reviewRefinement, refinement)) _reviewRefinement = null;
      refinement?.dispose();
      for (final id in {quickId, refinement?.mergedId}) {
        if (id == null || id == appliedId) continue;
        unawaited(client.discardFalsePositiveReview(id).catchError((_) {}));
      }
      if (cameraSearch) {
        if (searchGeneration == _reviewSearchGeneration) {
          _reviewProgress = null;
          _deactivateReviewSearch(
            generation: searchGeneration!,
            rebuild: false,
          );
          _setMarking(false);
          _refreshManualReview?.call();
        }
      } else {
        _reviewProgress = null;
        _setMarking(false);
      }
      final id = locateId;
      if (id != null &&
          mounted &&
          epoch == _pageActivationEpoch &&
          _locateReviewId(id, input, notify: report)) {
        onLocated?.call();
      }
    }
  }

  Map<String, String> _reviewBurstKeys(List<FalsePositiveCandidate> matches) {
    final pending = {
      for (final c in matches) ...[
        previewPathKey(c.path),
        ...c.linkedPaths.map(previewPathKey),
      ],
    };
    final keys = <String, String>{};
    if (widget.autoGroup) {
      // Use the same group identities as the validation list, even when
      // other species, hidden rows or video frames are in this selection.
      for (final candidate in matches) {
        final entry = _bucketCacheGroupByPath[candidate.path];
        if (entry == null) continue;
        final key = previewPathKey(candidate.path);
        keys[key] = entry.signature;
        pending.remove(key);
      }
      if (pending.isNotEmpty) {
        for (final entry in _bucketCacheGroupByPath.entries) {
          final key = previewPathKey(entry.key);
          if (pending.remove(key)) keys[key] = entry.value.signature;
          if (pending.isEmpty) break;
        }
      }
    } else {
      // A flat file list is not a series of one-photo bursts. Resolve the
      // camera's sequence before filtering to the selected candidates.
      final cameras = matches.map((c) => previewDirectoryKey(c.path)).toSet();
      final files = widget.items
          .where((item) => cameras.contains(previewDirectoryKey(item.path)))
          .toList();
      final inferred = _clusterBurstKeys(files);
      for (final item in files) {
        final key = previewPathKey(item.path);
        if (pending.contains(key) && _mediaSortTimestamp(item) != null) {
          keys[key] = inferred[item.path]!;
        }
      }
    }
    return keys;
  }

  FalsePositiveCandidate _reviewCandidate(Map<String, dynamic> json) {
    final backfill = widget.reviewQuality;
    final views = json['linked_views'];
    if (backfill != null && views is List) {
      json = {
        ...json,
        'linked_views': views
            .whereType<Map<String, dynamic>>()
            .map(backfill.supplementView)
            .toList(growable: false),
      };
    }
    // Automatic exclusions are projected in the live preview, not written to
    // the source detections DB. Do not count them as other surviving targets.
    final item = _bucketCacheItemByPath[json['path']];
    final others = json['other_boxes'];
    if (item == null || others is! List || others.isEmpty) {
      return FalsePositiveCandidate.fromJson(json);
    }
    final excluded = item.detectionBoxes
        .where(
          (box) => box.frameIndex == json['frame_index'] && box.autoExcluded,
        )
        .toList();
    if (excluded.isEmpty) return FalsePositiveCandidate.fromJson(json);
    final companions = [
      for (final other in others.whereType<Map<String, dynamic>>())
        if (excluded.any(
          (box) =>
              listEquals<num>(box.bbox, (other['bbox'] as List).cast<num>()),
        ))
          {...other, 'auto_excluded': true}
        else
          other,
    ];
    return FalsePositiveCandidate.fromJson({
      ...json,
      'other_boxes': companions,
      'only_box':
          json['only_box'] == true ||
          companions.every((other) => other['auto_excluded'] == true),
    });
  }

  Future<Map<String, dynamic>?> _performCameraReviewSearch({
    required int generation,
    required Map<String, dynamic> body,
    required NeriApiClient client,
  }) async {
    final started = await client.startFalsePositiveSearch(body);
    if (!mounted ||
        generation != _reviewSearchGeneration ||
        !_reviewSearchActive) {
      if (started.jobId.isNotEmpty) {
        unawaited(
          client.cancelFalsePositiveSearch(started.jobId).catchError((_) {}),
        );
      }
      return null;
    }
    if (started.isTerminal) {
      return _consumeTerminalReviewSearchJob(started, generation);
    }
    if (started.jobId.isEmpty) {
      throw const _FalsePositiveSearchException('后台搜索未返回任务标识');
    }
    _setReviewState(() => _reviewSearchJob = started);
    final completer = Completer<FalsePositiveSearchJob?>();
    _reviewSearchCompleter = completer;
    _reviewSearchTimer = Timer.periodic(const Duration(milliseconds: 300), (_) {
      unawaited(_pollReviewSearch(generation));
    });
    final terminal = await completer.future;
    if (!mounted || generation != _reviewSearchGeneration || terminal == null) {
      return null;
    }
    return _consumeTerminalReviewSearchJob(terminal, generation);
  }

  Future<void> _pollReviewSearch(int generation) async {
    if (!mounted ||
        !_reviewSearchActive ||
        generation != _reviewSearchGeneration ||
        _reviewSearchPollGeneration == generation) {
      return;
    }
    final jobId = _reviewSearchJob?.jobId ?? '';
    if (jobId.isEmpty) return;
    final client = _reviewSearchClient ?? widget.apiClient;
    _reviewSearchPollGeneration = generation;
    try {
      final job = await client.fetchFalsePositiveSearch(jobId);
      _acceptReviewSearchJob(job, generation);
    } catch (error) {
      if (!mounted ||
          !_reviewSearchActive ||
          generation != _reviewSearchGeneration ||
          (_reviewSearchJob?.isTerminal ?? false)) {
        return;
      }
      _reviewSearchTimer?.cancel();
      _reviewSearchTimer = null;
      final completer = _reviewSearchCompleter;
      _reviewSearchCompleter = null;
      unawaited(client.cancelFalsePositiveSearch(jobId).catchError((_) {}));
      if (completer != null && !completer.isCompleted) {
        completer.completeError(error);
      }
    } finally {
      if (_reviewSearchPollGeneration == generation) {
        _reviewSearchPollGeneration = null;
      }
    }
  }

  void _acceptReviewSearchJob(FalsePositiveSearchJob job, int generation) {
    if (!mounted ||
        !_reviewSearchActive ||
        generation != _reviewSearchGeneration ||
        (_reviewSearchJob?.isTerminal ?? false)) {
      return;
    }
    _setReviewState(() {
      _reviewSearchJob = job;
      if (job.isTerminal) _reviewSearchPhotosRequested = false;
    });
    if (!job.isTerminal) return;
    _reviewSearchTimer?.cancel();
    _reviewSearchTimer = null;
    final completer = _reviewSearchCompleter;
    _reviewSearchCompleter = null;
    if (completer != null && !completer.isCompleted) {
      completer.complete(job);
    }
  }

  Map<String, dynamic>? _consumeTerminalReviewSearchJob(
    FalsePositiveSearchJob job,
    int generation,
  ) {
    if (!mounted || generation != _reviewSearchGeneration) return null;
    switch (job.state) {
      case 'done':
        final result = job.result;
        if (result == null) {
          throw const _FalsePositiveSearchException('后台搜索已完成，但没有返回复核结果');
        }
        _deactivateReviewSearch(generation: generation, rebuild: true);
        return result;
      case 'cancelled':
        return null;
      case 'error':
        final message = (job.error?.trim().isNotEmpty ?? false)
            ? job.error!.trim()
            : '后台搜索失败';
        throw _FalsePositiveSearchException(message);
      default:
        throw _FalsePositiveSearchException('后台搜索状态异常：${job.state}');
    }
  }

  Future<void> _prioritizeReviewSearchPhotos() async {
    final job = _reviewSearchJob;
    if (!_reviewSearchActive ||
        job == null ||
        job.state != 'running' ||
        _reviewSearchPhotosRequested ||
        !job.photosReady ||
        job.photoCount <= 0) {
      return;
    }
    final generation = _reviewSearchGeneration;
    final client = _reviewSearchClient ?? widget.apiClient;
    _setReviewState(() => _reviewSearchPhotosRequested = true);
    try {
      final updated = await client.prioritizeFalsePositiveSearchPhotos(
        job.jobId,
      );
      _acceptReviewSearchJob(updated, generation);
    } catch (error) {
      if (!mounted ||
          !_reviewSearchActive ||
          generation != _reviewSearchGeneration ||
          (_reviewSearchJob?.isTerminal ?? false)) {
        return;
      }
      _setReviewState(() => _reviewSearchPhotosRequested = false);
      _showSnackBar('优先查看照片失败：$error');
    }
  }

  void _cancelReviewSearch() {
    if (!_reviewSearchActive) return;
    _abortReviewSearch(updateUi: true);
  }

  void _abortReviewSearch({required bool updateUi}) {
    if (!_reviewSearchActive && _reviewSearchCompleter == null) return;
    final jobId = _reviewSearchJob?.jobId ?? '';
    final client = _reviewSearchClient ?? widget.apiClient;
    final cancelRemote = _reviewSearchActive && jobId.isNotEmpty;
    _reviewSearchGeneration++;
    _reviewSearchTimer?.cancel();
    _reviewSearchTimer = null;
    _reviewSearchPollGeneration = null;
    _reviewSearchActive = false;
    _reviewSearchJob = null;
    _reviewSearchClient = null;
    _reviewSearchPhotosRequested = false;
    final completer = _reviewSearchCompleter;
    _reviewSearchCompleter = null;
    if (completer != null && !completer.isCompleted) {
      completer.complete(null);
    }
    _marking = false;
    if (updateUi && mounted) _setReviewState(() {});
    if (cancelRemote) {
      unawaited(client.cancelFalsePositiveSearch(jobId).catchError((_) {}));
    }
  }

  void _deactivateReviewSearch({
    required int generation,
    required bool rebuild,
  }) {
    if (generation != _reviewSearchGeneration) return;
    _reviewSearchTimer?.cancel();
    _reviewSearchTimer = null;
    _reviewSearchPollGeneration = null;
    _reviewSearchActive = false;
    _reviewSearchJob = null;
    _reviewSearchClient = null;
    _reviewSearchPhotosRequested = false;
    final completer = _reviewSearchCompleter;
    _reviewSearchCompleter = null;
    if (completer != null && !completer.isCompleted) {
      completer.complete(null);
    }
    if (rebuild && mounted) _setReviewState(() {});
  }

  Future<void> _showMatchReason(DetectionItem item, DetectionBox box) async {
    final marker = box.falsePositive;
    final forget = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: Text(box.reviewLabel),
        content: Text(
          '依据 ${marker['events']} 个独立事件的人工标空记录。\n${marker['reason']}\n\n忘记规则后，已有证据将停止参与匹配，原有人工标注保持不变。',
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, true),
            child: const Text('忘记此规则'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context),
            child: const Text('关闭'),
          ),
        ],
      ),
    );
    if (forget != true || !mounted) return;
    try {
      await widget.apiClient.falsePositiveRequest('settings', {
        'camera_path': File(item.path).parent.path,
        'forget_rule_ids': [marker['rule_id']],
      });
      if (mounted) await widget.onRefresh();
    } catch (error) {
      if (mounted) _showSnackBar('忘记规则失败：$error');
    }
  }

  Future<void> _showDinoBoxDialog(
    DetectionItem item,
    DetectionBox selectedBox,
    List<DetectionBox> visibleBoxes,
  ) async {
    var busy = false;
    await showDialog<void>(
      context: context,
      builder: (dialogContext) => StatefulBuilder(
        builder: (context, setDialogState) {
          final currentItem = _bucketCacheItemByPath[item.path] ?? item;
          final box = currentItem.detectionBoxes.firstWhere(
            (candidate) => _sameDetectionBoxSelection(candidate, selectedBox),
            orElse: () => selectedBox,
          );
          final numberedBoxes = [
            for (final candidate in visibleBoxes)
              _sameDetectionBoxSelection(candidate, selectedBox)
                  ? box
                  : candidate,
          ];
          final classificationModelPath = _feedbackModelFor(box);
          final observationId = box.observationId?.trim() ?? '';
          final isDetectorCategory = _isDetectorCategoryBox(box);
          final detectorConfidence =
              dinoRejectionInfo(box).rawDetConf ?? box.confidence;

          Future<void> runAction(Future<void> Function() action) async {
            if (busy || _marking) return;
            setDialogState(() => busy = true);
            try {
              await action();
            } finally {
              if (dialogContext.mounted) {
                setDialogState(() => busy = false);
              }
            }
          }

          return AlertDialog(
            key: const ValueKey('dino-detection-box-dialog'),
            insetPadding: const EdgeInsets.all(16),
            title: NeriDialogTitle(
              icon: classificationModelPath == null
                  ? Icons.crop_free_rounded
                  : Icons.scatter_plot_rounded,
              title: classificationModelPath == null ? '检测框详情' : '特征空间位置与最近类别',
            ),
            content: SizedBox(
              width: 680,
              child: RoundedScrollViewport.singleChild(
                padding: const EdgeInsets.only(bottom: 6),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    _buildDinoFeedbackPanel(
                      box,
                      numberedBoxes,
                      busy: busy,
                      onFeedback: (action) => unawaited(
                        runAction(() => _submitDinoBoxFeedback(box, action)),
                      ),
                      onEditSpecies: () => unawaited(
                        runAction(() => _showDinoBoxSpeciesDialog(box)),
                      ),
                      restoreAvailable: isConfirmedEmptyDinoBox(box),
                      onRestore: () => unawaited(
                        runAction(
                          () => _confirmRestoreDinoBox(currentItem, box),
                        ),
                      ),
                    ),
                    const SizedBox(height: 16),
                    if (isDetectorCategory)
                      Text(
                        detectorConfidence != null
                            ? '该检测框由探测器类别直接保留（探测置信度 ${detectorConfidence.toStringAsFixed(3)}），跳过联合分类特征空间解释。'
                            : '该检测框由探测器类别直接保留，跳过联合分类特征空间解释。',
                      )
                    else if (classificationModelPath != null &&
                        observationId.isNotEmpty)
                      DinoFeatureExplanationPanel(
                        apiClient: widget.apiClient,
                        classificationModelPath: classificationModelPath,
                        observationId: observationId,
                      )
                    else
                      Text(
                        observationId.isEmpty ||
                                observationId.startsWith('box:')
                            ? '该检测框没有可用的特征空间数据'
                            : '可以直接标注。查看特征分析或参与模型学习时，请先选择对应的联合分类模型。',
                      ),
                  ],
                ),
              ),
            ),
            actions: [
              TextButton(
                onPressed: () => Navigator.of(dialogContext).pop(),
                child: const Text('关闭'),
              ),
            ],
          );
        },
      ),
    );
  }

  Map<(int, String), Map<String, ClusterReviewFrame>> _reviewTargets(
    _SpeciesBucket bucket,
  ) {
    final targets = <(int, String), Map<String, ClusterReviewFrame>>{};
    for (final item in bucket.items) {
      if (item.isSequencePending) continue;
      for (final box in _confidenceFilteredBoxes(item)) {
        final cluster = persistedRejectionCluster(item, box);
        final id = box.observationId;
        if (id == null ||
            cluster == null ||
            !cluster.isClustered ||
            (bucket.clusterId != null && cluster.id != bucket.clusterId) ||
            (bucket.targets.clusters.isNotEmpty &&
                !bucket.targets.clusters.contains(cluster.number)) ||
            cluster.reviewUnit.isEmpty ||
            !_isRejectedSpeciesName(box.species) ||
            box.feedbackStatus == 'confirmed') {
          continue;
        }
        final frames = targets.putIfAbsent((
          cluster.number,
          cluster.id,
        ), () => {});
        frames[id] = ClusterReviewFrame(
          id,
          item.filename,
          cluster.reviewUnit,
          cluster.representativeRank,
          path: item.path,
          box: box,
        );
      }
    }
    return targets;
  }

  bool _locateReviewTarget(
    ClusterReviewTarget target, {
    required String inputPath,
    required ValueChanged<String> notify,
  }) => _locateReviewId(
    target.observationId,
    inputPath,
    expected: target,
    notify: notify,
  );

  bool _locateReviewId(
    String observationId,
    String inputPath, {
    ClusterReviewTarget? expected,
    ValueChanged<String>? notify,
  }) {
    if (!mounted) return false;
    final report = notify ?? _showSnackBar;
    if (_interactionBlocked || _marking || widget.inputPath != inputPath) {
      report('目录或识别结果正在更新，请稍后重试。');
      return false;
    }
    final id = observationId.trim();
    if (id.isEmpty) return false;
    final visible = _currentBuckets();
    final item = expected == null
        ? _bucketCacheItemByPath.values
              .where(
                (file) => file.detectionBoxes.indexed.any(
                  (entry) =>
                      _resolveReviewId((
                        item: file,
                        box: entry.$2,
                      ), entry.$1).box.observationId?.trim() ==
                      id,
                ),
              )
              .firstOrNull
        : _bucketCacheItemByPath[expected.item.path];
    if (item == null) {
      report('在当前校验目录中找不到对应检测框，请检查文件位置或刷新。');
      return false;
    }
    final path = item.path;
    // Re-resolve the exact observation, including the currently paged frame.
    // The index in a cached burst can change after a previous batch is saved.
    final index = item.detectionBoxes.indexWhere((box) {
      if (expected != null &&
          (box.frameIndex != expected.box.frameIndex ||
              box.timestamp != expected.box.timestamp ||
              !listEquals(box.bbox, expected.box.bbox))) {
        return false;
      }
      return _resolveReviewId((
            item: item,
            box: box,
          )).box.observationId?.trim() ==
          id;
    });
    if (index < 0) {
      report('检测框已变更，请重新打开审核窗口。');
      return false;
    }
    bool containsPath(_SpeciesBucket b) =>
        b.items.any((file) => file.path == path);
    final current = _selectedBucketFrom(visible);
    var bucket = containsPath(current)
        ? current
        : visible.where(containsPath).firstOrNull;
    final reveal = bucket == null || _revealedReviewPath != null;
    if (bucket == null) {
      bucket = _allBuckets().where(containsPath).firstOrNull;
      if (bucket == null) {
        report('检测框所属分组已经变化，请刷新后重试。');
        return false;
      }
    }
    final key = bucket.key;
    final signature = _groupSignatureForPath(path);
    _setState(() {
      _revealedReviewPath = reveal ? path : null;
      _clearBucketSelection();
      _selectedBucketKey = key;
      if (signature != null && _expandedGroupSignatures.add(signature)) {
        _invalidateValidationRows();
      }
      _selectedPath = path;
      _selectedPaths
        ..clear()
        ..add(path);
      _selectionAnchorPath = path;
      _selectedGroupSignature = signature;
      _reviewLocationRevision++;
      _activeList = _ValidationListFocus.photos;
      _resetPendingMark();
      _locateDinoScore(item, index);
    });
    unawaited(widget.onLoadMetadata(item));
    return true;
  }

  List<(int, String)> _bucketClusterChoices(_SpeciesBucket bucket) {
    if (bucket.isFalsePositive) return const [];
    final seen = <String>{};
    final choices = <(int, String)>[];
    for (final item in bucket.items) {
      if (item.isSequencePending) continue;
      for (final box in item.detectionBoxes) {
        final cluster = persistedRejectionCluster(item, box);
        if (cluster == null ||
            !cluster.isClustered ||
            (bucket.targets.clusters.isNotEmpty &&
                !bucket.targets.clusters.contains(cluster.number)) ||
            !seen.add(cluster.id)) {
          continue;
        }
        choices.add((cluster.number, cluster.id));
      }
    }
    choices.sort(
      (left, right) => left.$1 != right.$1
          ? left.$1.compareTo(right.$1)
          : left.$2.compareTo(right.$2),
    );
    return choices;
  }

  Widget? _buildClusterBatchReviewButton(
    List<(int, String)> choices, {
    required bool enabled,
  }) {
    if (choices.isEmpty) return null;
    if (choices.length == 1) {
      final choice = choices.single;
      return IconButton(
        key: ValueKey('cluster-batch-review-${choice.$2}'),
        tooltip: '按簇批量标注',
        icon: const Icon(Icons.fact_check_rounded),
        visualDensity: VisualDensity.compact,
        padding: const EdgeInsets.all(6),
        constraints: const BoxConstraints(minWidth: 36, minHeight: 36),
        onPressed: enabled
            ? () => unawaited(_reviewClusterBatch(choice.$2))
            : null,
      );
    }
    return PopupMenuButton<String>(
      key: const ValueKey('cluster-batch-review-menu'),
      tooltip: '按簇批量标注',
      icon: const Icon(Icons.fact_check_rounded),
      enabled: enabled,
      padding: EdgeInsets.zero,
      onSelected: (clusterId) => unawaited(_reviewClusterBatch(clusterId)),
      itemBuilder: (_) => [
        for (final choice in choices)
          PopupMenuItem(value: choice.$2, child: Text('批量标注簇${choice.$1}')),
      ],
    );
  }

  String _candidateObservationId(Iterable<Object?> entries) {
    for (final entry in entries) {
      if (entry is! Map) continue;
      final value = entry['observation_id'] ?? entry['observationId'];
      final id = value?.toString().trim() ?? '';
      if (id.isNotEmpty) return id;
    }
    return '';
  }

  String _effectiveClusterObservationId(
    DetectionItem item,
    DetectionBox box,
    int boxIndex,
    Map<dynamic, dynamic>? raw,
  ) {
    final direct = box.observationId?.trim() ?? '';
    if (direct.isNotEmpty) return direct;
    final fromCandidates = _candidateObservationId(box.candidates);
    if (fromCandidates.isNotEmpty) return fromCandidates;
    final rawDirect = raw?['observation_id']?.toString().trim() ?? '';
    if (rawDirect.isNotEmpty) return rawDirect;
    for (final key in const <String>['候选项', 'candidates']) {
      final candidates = raw?[key];
      if (candidates is! List) continue;
      final id = _candidateObservationId(candidates);
      if (id.isNotEmpty) return id;
    }
    return _withSynthesizedDinoV3ObservationId(
          item,
          box,
          boxIndex,
        ).observationId?.trim() ??
        '';
  }

  double? _finiteMetricValue(Object? raw) {
    final value = raw is num
        ? raw.toDouble()
        : double.tryParse(raw?.toString() ?? '');
    return value != null && value.isFinite ? value : null;
  }

  double? _clusterMetricValue(
    DetectionBox box,
    Map<dynamic, dynamic>? raw,
    List<String> keys,
  ) {
    final sources = <Map<dynamic, dynamic>>[];
    void addSource(Object? value) {
      if (value is Map) sources.add(value);
    }

    addSource(raw);
    addSource(raw?['rejection_cluster']);
    for (final candidatesKey in const <String>['候选项', 'candidates']) {
      final candidates = raw?[candidatesKey];
      if (candidates is List) {
        for (final entry in candidates) {
          addSource(entry);
        }
      }
    }
    for (final candidate in box.candidates) {
      sources.add(candidate);
    }
    for (final key in keys) {
      for (final source in sources) {
        final value = _finiteMetricValue(source[key]);
        if (value != null) return value;
      }
    }
    return null;
  }

  String _clusterTrackId(DetectionBox box, Map<dynamic, dynamic>? raw) {
    for (final source in [raw, primaryDinoCandidate(box)]) {
      if (source == null) continue;
      if (const [
        'track_reliable',
        'tracking_reliable',
        'track_confirmed',
        'tracking_confirmed',
      ].any((key) => source[key] == false)) {
        return '';
      }
      final status =
          (source['tracking_status'] ??
                  source['track_status'] ??
                  source['track_quality'] ??
                  source['轨迹状态'])
              ?.toString()
              .trim()
              .toLowerCase();
      if (const {
        'unconfirmed',
        'pending',
        'lost',
        'unreliable',
        'failed',
        'invalid',
        'broken',
        'unknown',
        '未确认',
        '不可靠',
        '丢失',
      }.contains(status)) {
        return '';
      }
    }
    final direct = box.trackId?.trim() ?? '';
    if (direct.isNotEmpty) return direct;
    final sources = <Map<dynamic, dynamic>>[];
    void addSource(Object? value) {
      if (value is Map) sources.add(value);
    }

    addSource(raw);
    addSource(raw?['rejection_cluster']);
    for (final candidatesKey in const <String>['候选项', 'candidates']) {
      final candidates = raw?[candidatesKey];
      if (candidates is List) {
        for (final entry in candidates) {
          addSource(entry);
        }
      }
    }
    for (final candidate in box.candidates) {
      sources.add(candidate);
    }
    for (final source in sources) {
      for (final key in const <String>[
        'track_id',
        'trackId',
        'trajectory_id',
        'trajectoryId',
        'track',
      ]) {
        final value = source[key]?.toString().trim() ?? '';
        if (value.isNotEmpty) return value;
      }
    }
    return '';
  }

  String _clusterEventId(
    DetectionItem item,
    DetectionBox box,
    Map<dynamic, dynamic>? raw,
  ) {
    for (final source in [raw, primaryDinoCandidate(box), item.detectionData]) {
      if (source == null) continue;
      for (final key in const [
        'event_id',
        'eventId',
        'photo_event_id',
        'group_event_id',
        'event_key',
        'empty_burst_id',
        'burst_group_id',
        'group_id',
        '事件ID',
      ]) {
        final value = source[key]?.toString().trim() ?? '';
        if (value.isNotEmpty) return value;
      }
    }
    return '';
  }

  Map<String, String> _clusterBurstKeys([List<DetectionItem>? files]) {
    if (widget.autoGroup) {
      return {
        for (final item in widget.items)
          item.path: _bucketCacheGroupByPath.containsKey(item.path)
              ? 'group:${_bucketCacheGroupByPath[item.path]!.signature}'
              : 'file:${item.path}',
      };
    }
    final byDirectory = <String, List<DetectionItem>>{};
    for (final item in files ?? widget.items) {
      byDirectory.putIfAbsent(File(item.path).parent.path, () => []).add(item);
    }
    final ordered = [
      for (final directoryItems in byDirectory.values)
        ..._sortValidationItems(directoryItems),
    ];
    final gapThreshold = Duration(
      seconds: widget.autoGroupGapSeconds.clamp(1, 3600).toInt(),
    );
    final burstSize = widget.autoGroupDetectBurst
        ? _inferAutoGroupBurstSize(ordered, gapThreshold)
        : widget.autoGroupBurstSize.clamp(1, 20).toInt();
    final fallback = <String, String>{};
    var current = <DetectionItem>[];
    var groupIndex = 0;
    String? groupKey;
    for (final item in ordered) {
      if (_shouldStartNewAutoGroup(
        current,
        item,
        burstSize: burstSize,
        gapThreshold: gapThreshold,
      )) {
        current = <DetectionItem>[];
        groupIndex++;
        groupKey = null;
      }
      groupKey ??= 'time:${File(item.path).parent.path}:$groupIndex';
      fallback[item.path] = groupKey;
      current.add(item);
    }
    return fallback;
  }

  List<ClusterReviewTarget> _collectClusterReviewTargets(
    Set<String> clusterIds, {
    Iterable<DetectionItem>? within,
  }) {
    final targets = <ClusterReviewTarget>[];
    final seenObservationIds = <String>{};
    _currentBuckets();
    final burstKeys = _clusterBurstKeys();
    for (final source in within ?? widget.items) {
      final item = _bucketCacheItemByPath[source.path] ?? source;
      final rawBoxes = item.detectionData['检测框'];
      for (var index = 0; index < item.detectionBoxes.length; index++) {
        final box = item.detectionBoxes[index];
        final cluster = persistedRejectionCluster(item, box);
        if (cluster == null ||
            !cluster.isClustered ||
            !clusterIds.contains(cluster.id)) {
          continue;
        }
        final rawBox = findRawDinoBox(box, index, rawBoxes);
        final observationId = _effectiveClusterObservationId(
          item,
          box,
          index,
          rawBox,
        );
        if (observationId.isEmpty || !seenObservationIds.add(observationId)) {
          continue;
        }
        final reviewUnit = cluster.reviewUnit.trim();
        final burstKey = burstKeys[item.path] ?? 'file:${item.path}';
        final rawFeedback =
            rawBox?['feedback_status']?.toString().trim().toLowerCase() ?? '';
        final rawLabelSource =
            (rawBox?['label_source'] ?? box.labelSource)
                ?.toString()
                .trim()
                .toLowerCase() ??
            '';
        final rawFalsePositive = rawBox?['false_positive'];
        final hasFalsePositiveProtection =
            box.falsePositive.isNotEmpty ||
            box.falsePositiveProtected ||
            rawBox?['false_positive_protected'] == true ||
            rawFalsePositive == true ||
            (rawFalsePositive is Map && rawFalsePositive.isNotEmpty) ||
            (rawFalsePositive is List && rawFalsePositive.isNotEmpty);
        final primaryCandidate = primaryDinoCandidate(box);
        final candidateRejected =
            primaryCandidate?['accepted'] == false ||
            primaryCandidate?['box_accepted'] == false ||
            primaryCandidate?['sequence_accepted'] == false;
        final candidateAccepted =
            primaryCandidate?['accepted'] == true ||
            primaryCandidate?['box_accepted'] == true ||
            primaryCandidate?['sequence_accepted'] == true;
        final rejectedBoxSpecies =
            (rawBox?['物种'] ?? rawBox?['species'] ?? box.species)
                .toString()
                .trim();
        const allowedRejectedBoxSpecies = <String>{
          '',
          'Unknown',
          'unknown',
          '拒识/Unknown',
          '拒识/unknown',
        };
        String? protectionReason;
        if (item.isSequencePending ||
            rawBox?['sequence_pending'] == true ||
            box.sequencePending == true) {
          protectionReason = '序贯识别尚未完成';
        } else if (item.validated == true || _isItemValidated(item)) {
          protectionReason = '文件已人工校验';
        } else if (item.detectionData['image_annotation'] is Map) {
          protectionReason = '整图已人工标注';
        } else if (annotationReviewFor(item) != null) {
          protectionReason = '存在标注冲突或风险';
        } else if (box.hasHumanLabel) {
          protectionReason = '已人工标注';
        } else if (rawFeedback.isNotEmpty && rawFeedback != 'unverified') {
          protectionReason = '已人工标注';
        } else if (_isManualDetection(item)) {
          protectionReason = '人工检测框';
        } else if (rawLabelSource == 'image_annotation') {
          protectionReason = '已有整图人工标注';
        } else if (hasFalsePositiveProtection) {
          protectionReason = '受误检保护';
        } else if (rawBox?['accepted'] == true ||
            box.accepted == true ||
            (candidateAccepted && !candidateRejected)) {
          protectionReason = '模型已接纳';
        } else if (!allowedRejectedBoxSpecies.contains(rejectedBoxSpecies)) {
          protectionReason = '已有非拒识物种标签';
        }
        targets.add(
          ClusterReviewTarget(
            observationId: observationId,
            clusterId: cluster.id,
            clusterNumber: cluster.number,
            item: item,
            box: box,
            reviewUnit: reviewUnit,
            qualitySupplement: widget.reviewQuality?.lookup(
              observationId,
              box.bbox,
              box.frameIndex,
            ),
            representativeRank: cluster.representativeRank,
            trackId: _clusterTrackId(box, rawBox),
            eventId: _clusterEventId(item, box, rawBox),
            burstKey: burstKey,
            centerSimilarity:
                cluster.centerSimilarity ??
                _clusterMetricValue(box, rawBox, const <String>[
                  'center_similarity',
                  'centroid_similarity',
                ]),
            membershipStrength:
                cluster.membershipStrength ??
                _clusterMetricValue(box, rawBox, const <String>[
                  'membership_strength',
                ]),
            protectionReason: protectionReason,
          ),
        );
      }
    }
    return targets;
  }

  List<String> _speciesOptionsForEdit({
    DetectionBox? box,
    bool includeCatalogCandidates = false,
  }) {
    final result = <String>[];
    final seen = <String>{};
    const excluded = <String>{
      '空',
      '未检测',
      '错误',
      '需人工校验',
      '疑似误标',
      '标注冲突',
      '噪声',
      '未定',
    };
    void add(String value) {
      final name = value.trim();
      if (name.isEmpty ||
          excluded.contains(name) ||
          name.toLowerCase() == 'empty' ||
          _isRejectedSpeciesName(name) ||
          !seen.add(name)) {
        return;
      }
      result.add(name);
    }

    // Usage counts break ties first, then the user's quick marks and recents.
    for (final name in [
      ..._sessionQuickMarkHistory.reversed,
      ...widget.quickMarkRecentHistory.reversed,
      ...widget.quickMarkSpecies,
      ...widget.speciesTypes.keys,
    ]) {
      add(name);
    }
    void addBox(DetectionBox candidateBox) {
      add(candidateBox.species);
      add(candidateBox.predictedSpecies ?? '');
      for (final candidate in candidateBox.candidates) {
        add(
          (candidate['best_known_species'] ??
                  candidate['name'] ??
                  candidate['predicted_species'] ??
                  '')
              .toString(),
        );
      }
    }

    if (box != null) addBox(box);
    for (final bucket in _bucketCache) {
      if (bucket.isAnnotationReview || bucket.isFalsePositive) continue;
      for (final name in bucket.targets.species) {
        add(name);
      }
    }
    if (includeCatalogCandidates) {
      for (final item in widget.items) {
        item.detectionBoxes.forEach(addBox);
      }
    }
    for (final name in [
      ...widget.quickMarkUsageCounts.keys,
      ...SpeciesValidationScreenState._quickSpecies,
    ]) {
      add(name);
    }
    return result;
  }

  String _newClusterReviewOperationId() {
    _feedbackOperationSequence += 1;
    return 'cr:${DateTime.now().microsecondsSinceEpoch}-$_feedbackOperationSequence';
  }

  Future<void> _reviewClusterBatch(String clusterId) async {
    final model = widget.classificationModelPath?.trim();
    if (_marking || _interactionBlocked) return;
    final initialInput = widget.inputPath;
    final targets = _collectClusterReviewTargets({clusterId});
    if (targets.isEmpty) {
      _showSnackBar('当前目录未找到属于该簇的检测框');
      return;
    }
    final clusterNumber = targets.first.clusterNumber;
    final session = _TargetReviewSession(
      initialInput,
      widget.classificationModelPath,
    );
    final original = {for (final t in targets) t.observationId: t};

    // Recheck each save against the current files, including a second batch
    // in a file whose other boxes have just been updated by this dialog.
    List<ClusterReviewTarget>? currentTargets(
      List<String> ids, {
      required bool singleTrack,
    }) {
      if (!_reviewCurrent(session) ||
          _marking ||
          _interactionBlocked ||
          ids.isEmpty) {
        return null;
      }
      if (ids.length > 10000) {
        session.notify('单次最多处理 10000 个框，请减少勾选的目标');
        return null;
      }
      final paths = {for (final id in ids) original[id]?.item.path};
      _currentBuckets();
      final files = paths
          .map((p) => _bucketCacheItemByPath[p])
          .whereType<DetectionItem>();
      final current = {
        for (final t in _collectClusterReviewTargets({
          clusterId,
        }, within: files))
          t.observationId: t,
      };
      final result = <ClusterReviewTarget>[];
      for (final id in ids) {
        final before = original[id];
        final now = current[id];
        if (before == null ||
            now == null ||
            before.isProtected ||
            now.isProtected ||
            before.trackKey != now.trackKey ||
            (singleTrack && now.trackKey != original[ids.first]?.trackKey) ||
            before.item.path != now.item.path ||
            before.box.frameIndex != now.box.frameIndex ||
            before.box.species != now.box.species ||
            !listEquals(before.box.bbox, now.box.bbox)) {
          session.notify('轨迹或标注已变更，请重新打开当前簇核对');
          return null;
        }
        result.add(now);
      }
      return result;
    }

    Future<Set<String>> saveBatch(
      ClusterBatchReviewSelection selection, {
      bool singleTrack = false,
    }) async {
      final ids = selection.observationIds;
      final members = currentTargets(ids, singleTrack: singleTrack);
      if (members == null) return {};
      final saved = await _saveInReview(
        session,
        singleTrack ? '正在标空当前轨迹…' : '正在保存 ${ids.length} 个框…',
        () => _commitClusterSelection(
          clusterId,
          members,
          selection,
          initialInput,
          model,
          notify: session.notify,
        ),
      );
      return saved ? ids.toSet() : {};
    }

    Future<Set<String>> linkCamera(List<String> ids) async {
      final members = currentTargets(ids, singleTrack: true);
      if (members == null) return {};
      return _linkReviewTrack(session, [
        for (final t in members)
          (
            item: t.item,
            box: t.box.observationId == t.observationId
                ? t.box
                : t.box.withRejectionCluster(
                    t.box.rejectionCluster,
                    observationId: t.observationId,
                  ),
          ),
      ], ids.first);
    }

    await _showTargetReview<void>(
      session,
      ClusterBatchReviewDialog(
        enableCameraLink: true,
        onMarkTrackEmpty: (ids) => saveBatch(
          ClusterBatchReviewSelection(
            action: ClusterBatchReviewAction.markEmpty,
            speciesName: '空',
            observationIds: ids,
          ),
          singleTrack: true,
        ),
        onBatchSubmit: saveBatch,
        onCameraLink: linkCamera,
        loadEmptyPriority: (tracks, abort) =>
            _reviewEmptyPriority(session, tracks, abort),
        loadFrame: widget.apiClient.fetchReviewFrame,
        onLocate: (target) => _locateReviewTarget(
          target,
          inputPath: initialInput,
          notify: session.notify,
        ),
        clusterId: clusterId,
        clusterNumber: clusterNumber,
        targets: targets,
        existingSpecies: _speciesOptionsForEdit(includeCatalogCandidates: true),
        speciesTypes: _availableSpeciesTypes,
        speciesUsageCounts: _speciesUsageCounts(),
        loadThumbnail: widget.apiClient.fetchReviewThumbnail,
        loadContext: widget.apiClient.fetchReviewContext,
      ),
    );
  }

  Future<bool> _commitClusterSelection(
    String clusterId,
    List<ClusterReviewTarget> targets,
    ClusterBatchReviewSelection selection,
    String initialInput,
    String? model, {
    ValueChanged<String>? notify,
  }) async {
    final report = notify ?? _showSnackBar;
    final observationIds = <String>[];
    final selectedSeen = <String>{};
    for (final id in selection.observationIds) {
      final normalized = id.trim();
      if (normalized.isNotEmpty && selectedSeen.add(normalized)) {
        observationIds.add(normalized);
      }
    }
    if (observationIds.isEmpty) return false;
    final targetById = <String, ClusterReviewTarget>{
      for (final target in targets) target.observationId: target,
    };
    final previousBoxes = <String, List<double>>{};
    for (final observationId in observationIds) {
      final target = targetById[observationId];
      if (target == null) {
        report('所选检测框不属于当前簇，请重新审核');
        return false;
      }
      if (target.box.bbox.length < 4) {
        report('所选检测框坐标无效，无法提交');
        return false;
      }
      previousBoxes[observationId] = target.box.bbox
          .take(4)
          .map((value) => value.toDouble())
          .toList(growable: false);
    }
    final operationId = _newClusterReviewOperationId();
    _setMarking(true);
    try {
      final result = await widget.apiClient.reviewDinoCluster(
        inputPath: initialInput,
        classificationModelPath: model,
        clusterId: clusterId,
        observationIds: observationIds,
        previousBoxes: previousBoxes,
        speciesName: selection.speciesName,
        emptyIds: selection.emptyIds,
        feedbackOperationId: operationId,
      );
      if (!mounted || widget.inputPath != initialInput) return false;
      if (result.count != observationIds.length) {
        report('保存返回的框数与所选数量不符，请重新打开审核窗口核对');
        _refreshAfterBoxEdit(targets.map((target) => target.item.path));
        return false;
      }
      final paths = result.paths;
      final saved = result.items;
      final fallbackByPath = <String, DetectionItem>{
        for (final target in targets) target.item.path: target.item,
      };
      final changed = saved.isNotEmpty
          ? saved
          : <DetectionItem>[
              for (final path in paths)
                if (fallbackByPath[path] != null) fallbackByPath[path]!,
            ];
      final recordedOperationId = result.operationId.trim().isEmpty
          ? operationId
          : result.operationId.trim();
      _setState(() {
        _recordMarkHistory(
          changed,
          feedbackOperationId: recordedOperationId,
          feedbackModel: model,
          boxFeedback: true,
        );
      });
      final count = result.count;
      report(
        selection.emptyIds.isNotEmpty
            ? '已赋标 ${count - selection.emptyIds.length} 框，标空 ${selection.emptyIds.length} 框，可整批撤销'
            : selection.markEmpty
            ? '已将 $count 个框标为空（${paths.length} 个文件），可整批撤销'
            : '已为 $count 个框赋标为“${selection.speciesName}”（${paths.length} 个文件），可整批撤销',
      );
      _publishBatchFeedback(saved, paths);
      return true;
    } catch (error) {
      if (!mounted || widget.inputPath != initialInput) return false;
      final message = error.toString();
      if (message.contains('已人工标注') ||
          message.contains('不属于当前簇') ||
          message.contains('状态已变更') ||
          message.contains('请刷新')) {
        report('$message，正在刷新最新结果');
        _refreshAfterBoxEdit(targets.map((target) => target.item.path));
      } else {
        report('按簇批量标注失败：$message');
      }
      return false;
    } finally {
      if (mounted) _setMarking(false);
    }
  }

  Future<void> _openSimilarRejectionSearch(
    DetectionItem seedItem,
    DetectionBox seedBox,
  ) async {
    final seedObsId = seedBox.observationId?.trim() ?? '';
    if (seedObsId.isEmpty ||
        _marking ||
        _interactionBlocked ||
        _similarSearch != null) {
      return;
    }
    final initialDirectory = widget.inputPath;
    final initialRoot = widget.rootInputPath;
    final initialInput = initialRoot.trim().isNotEmpty
        ? initialRoot.trim()
        : initialDirectory;
    final model = widget.classificationModelPath?.trim();
    bool contextMatches() =>
        widget.inputPath == initialDirectory &&
        widget.rootInputPath == initialRoot &&
        widget.classificationModelPath?.trim() == model;
    final pageEpoch = _pageActivationEpoch;
    bool pageActive() =>
        mounted &&
        TickerMode.getValuesNotifier(context).value.enabled &&
        _pageActivationEpoch == pageEpoch;
    bool canContinue() =>
        pageActive() && !_marking && !_interactionBlocked && contextMatches();
    SimilarRejectionSearchResult initialResult;
    try {
      final response = await _searchWithProgress(
        rerank: false,
        search: (id) => widget.apiClient.searchSimilarRejections(
          searchId: id,
          inputPath: initialInput,
          classificationModelPath: model,
          positiveObservationIds: <String>[seedObsId],
          limit: 200,
          minSimilarity: 0.0,
          includeNoise: true,
        ),
      );
      if (response == null) return;
      initialResult = response;
    } catch (error) {
      if (mounted && canContinue()) {
        _showSnackBar('搜相似拒识框失败：$error');
      }
      return;
    }
    if (!mounted || !canContinue()) return;
    final expectedFeatureSpace = initialResult.featureSpace;
    final expectedFeatureDimension = initialResult.featureDimension;
    // A tab switch updates TickerMode and the activation epoch on its next
    // frame. Let that frame apply so a response racing the switch cannot open
    // the dialog on a page the user already left.
    await WidgetsBinding.instance.endOfFrame;
    if (!mounted || !canContinue()) return;
    final session = _TargetReviewSession(
      initialDirectory,
      widget.classificationModelPath,
    );
    await _showTargetReview<void>(
      session,
      SimilarRejectionSearchDialog(
        onBatchSubmit: (selection) => _saveInReview(
          session,
          '正在保存 ${selection.hits.length} 个相似框…',
          () => _commitSimilarReview(
            session,
            selection,
            initialInput,
            initialResult,
            () => pageActive() && contextMatches(),
          ),
        ),
        onLocate: (id) => _locateReviewId(id, initialDirectory),
        loadFrame: widget.apiClient.fetchReviewFrame,
        initialResult: initialResult,
        // The server can upgrade an old camera-local ID to a path-bound ID.
        initialPositiveId:
            initialResult.items
                .where((hit) => hit.isPositive)
                .firstOrNull
                ?.observationId ??
            seedObsId,
        existingSpecies: _speciesOptionsForEdit(includeCatalogCandidates: true),
        speciesTypes: _availableSpeciesTypes,
        speciesUsageCounts: _speciesUsageCounts(),
        rootInputPath: initialInput,
        currentInputPath: initialDirectory,
        onSearch: (positiveIds, negativeIds, includeNoise) async {
          if (!pageActive() || !contextMatches()) {
            throw StateError('目录上下文已变更，请关闭后重新检索');
          }
          final result = await _searchWithProgress(
            rerank: true,
            search: (id) => widget.apiClient.searchSimilarRejections(
              searchId: id,
              inputPath: initialInput,
              classificationModelPath: model,
              positiveObservationIds: positiveIds,
              negativeObservationIds: negativeIds,
              limit: 200,
              minSimilarity: 0.0,
              includeNoise: includeNoise,
              expectedFeatureSpace: expectedFeatureSpace,
              expectedFeatureDimension: expectedFeatureDimension,
            ),
          );
          if (result == null) {
            throw const _FalsePositiveSearchException('已取消重排，请重试后再提交');
          }
          if (result.featureSpace != expectedFeatureSpace ||
              result.featureDimension != expectedFeatureDimension) {
            throw StateError('相似检索特征空间已变更，请关闭后重新检索');
          }
          return result;
        },
        loadThumbnail: widget.apiClient.fetchReviewThumbnail,
        loadContext: widget.apiClient.fetchReviewContext,
      ),
    );
  }

  Future<bool> _commitSimilarReview(
    _TargetReviewSession session,
    SimilarRejectionReviewSelection selection,
    String initialInput,
    SimilarRejectionSearchResult initialResult,
    bool Function() contextMatches,
  ) async {
    if (!contextMatches() || selection.hits.isEmpty) return false;
    final model = session.model?.trim();
    final observationIds = <String>[];
    final previousBoxes = <String, List<double>>{};
    final seen = <String>{};
    for (final hit in selection.hits) {
      final id = hit.observationId.trim();
      if (id.isEmpty || !seen.add(id)) continue;
      if (hit.bbox.length < 4) {
        session.notify('所选检测框坐标无效，无法提交');
        return false;
      }
      observationIds.add(id);
      previousBoxes[id] = hit.bbox.take(4).toList(growable: false);
    }
    if (observationIds.isEmpty) return false;
    final operationId = _newClusterReviewOperationId();
    _setMarking(true);
    try {
      final result = await widget.apiClient.reviewSimilarRejections(
        inputPath: initialInput,
        classificationModelPath: model,
        observationIds: observationIds,
        previousBoxes: previousBoxes,
        speciesName: selection.speciesName,
        emptyIds: selection.emptyIds,
        feedbackOperationId: operationId,
        expectedFeatureSpace: initialResult.featureSpace,
        expectedFeatureDimension: initialResult.featureDimension,
      );
      if (!mounted || !contextMatches()) return false;
      if (result.count != observationIds.length) {
        session.notify('保存返回的框数与所选数量不符，请重新核对');
        _refreshAfterBoxEdit(selection.hits.map((h) => h.filePath));
        return false;
      }
      final paths = result.paths;
      final saved = result.items;
      final changed = saved.isNotEmpty
          ? saved
          : <DetectionItem>[
              for (final path in paths)
                if (_bucketCacheItemByPath[path] != null)
                  _bucketCacheItemByPath[path]!,
            ];
      final recordedOperationId = result.operationId.trim().isEmpty
          ? operationId
          : result.operationId.trim();
      _setState(() {
        _recordMarkHistory(
          changed,
          feedbackOperationId: recordedOperationId,
          feedbackModel: model,
          boxFeedback: true,
        );
      });
      final count = result.count;
      session.notify(
        selection.emptyIds.isNotEmpty
            ? '已赋标 ${count - selection.emptyIds.length} 框，标空 ${selection.emptyIds.length} 框，可整批撤销'
            : selection.markEmpty
            ? '已将 $count 个相似框标为空（${paths.length} 个文件），可整批撤销'
            : '已为 $count 个相似框赋标为“${selection.speciesName}”（${paths.length} 个文件），可整批撤销',
      );
      _publishBatchFeedback(saved, paths);
      return true;
    } catch (error) {
      if (!mounted || !contextMatches()) return false;
      session.notify('批量标注相似拒识框失败：$error');
      _refreshAfterBoxEdit(selection.hits.map((h) => h.filePath));
      return false;
    } finally {
      if (mounted) _setMarking(false);
    }
  }

  Future<void> _reviewPartZoom(
    String cluster,
    List<ClusterReviewFrame> frames,
  ) async {
    final model = widget.classificationModelPath?.trim() ?? '';
    if (_marking || _interactionBlocked) return;
    final directory = widget.inputPath;
    final session = _TargetReviewSession(
      directory,
      widget.classificationModelPath,
    );
    await _showTargetReview<void>(
      session,
      PartZoomReviewDialog(
        onBatchSubmit: (choice) => _saveInReview(
          session,
          '正在保存 ${choice.ids.length} 个框…',
          () => _commitPartZoom(session, cluster, frames, choice),
        ),
        onLocate: (id) => _locateReviewId(id, directory),
        loadFrame: widget.apiClient.fetchReviewFrame,
        loadContext: widget.apiClient.fetchReviewContext,
        frames: frames,
        existingSpecies: _speciesOptionsForEdit(),
        speciesTypes: _availableSpeciesTypes,
        speciesUsageCounts: _speciesUsageCounts(),
        loadImage: (id) => model.isEmpty
            ? widget.apiClient.fetchReviewThumbnail(id)
            : widget.apiClient.fetchDinoObservationExample(model, id),
      ),
    );
  }

  Future<bool> _commitPartZoom(
    _TargetReviewSession session,
    String cluster,
    List<ClusterReviewFrame> frames,
    ClusterReviewSelection choice,
  ) async {
    final directory = session.root;
    final model = session.model?.trim() ?? '';
    if (choice.frameOnly) {
      final ids = choice.ids.toSet();
      final targets = <ClusterReviewTarget>[];
      for (final frame in frames) {
        if (!ids.contains(frame.id)) continue;
        final item = _bucketCacheItemByPath[frame.path];
        final box = item?.detectionBoxes
            .where(
              (box) =>
                  identical(box, frame.box) || box.observationId == frame.id,
            )
            .firstOrNull;
        if (item == null ||
            box == null ||
            box.hasHumanLabel ||
            box.frameIndex != frame.box?.frameIndex ||
            box.species != frame.box?.species ||
            !listEquals(box.bbox, frame.box?.bbox)) {
          session.notify('检测结果已改变，请重新审核');
          return false;
        }
        targets.add(
          ClusterReviewTarget(
            observationId: frame.id,
            clusterId: cluster,
            clusterNumber: 0,
            item: item,
            box: box,
          ),
        );
      }
      return _commitClusterSelection(
        cluster,
        targets,
        ClusterBatchReviewSelection(
          action: choice.species == '空'
              ? ClusterBatchReviewAction.markEmpty
              : ClusterBatchReviewAction.assignSpecies,
          speciesName: choice.species,
          observationIds: choice.ids,
          emptyIds: choice.emptyIds,
          frameOnly: true,
        ),
        directory,
        model,
        notify: session.notify,
      );
    }
    _setMarking(true);
    try {
      final result = await widget.apiClient.labelPartZoomCluster(
        inputPath: widget.inputPath,
        model: model,
        clusterId: cluster,
        observations: choice.ids,
        confirmed: choice.confirmed,
        species: choice.species,
        operationId: _newFeedbackOperationId(),
      );
      if (!_reviewCurrent(session)) return false;
      _setState(() => _mergeClusterFeedbackItems(result.items));
      session.notify('已为 ${choice.ids.length} 个目标框赋标');
      unawaited(
        widget.onRefresh().catchError((_) {
          if (_reviewCurrent(session)) session.notify('标注已保存，刷新失败，请稍后重新加载');
        }),
      );
      return true;
    } catch (error) {
      if (_reviewCurrent(session)) session.notify('按簇赋标失败：$error');
      return false;
    } finally {
      if (mounted) _setMarking(false);
    }
  }

  Future<void> _confirmClusterSpecies(_SpeciesBucket bucket) async {
    if (bucket.key.contains('hdbscan::')) return;
    final model = widget.classificationModelPath?.trim() ?? '';
    final clusterId = bucket.clusterId;
    if (_marking || _interactionBlocked || model.isEmpty || clusterId == null) {
      return;
    }
    final ids = <String>{};
    final targets = <String, DetectionItem>{};
    for (final source in widget.items) {
      final item = _bucketCacheItemByPath[source.path] ?? source;
      for (final box in _confidenceFilteredBoxes(item)) {
        if (box.observationId != null &&
            _isRejectedSpeciesName(box.species) &&
            _rejectionClusters[box.observationId]?.id == clusterId) {
          ids.add(box.observationId!);
          targets[item.path] = item;
        }
      }
    }
    if (ids.isEmpty) return;
    var draft = '';
    final search = SpeciesSearchIndex(
      _speciesOptionsForEdit(),
      usageCounts: _speciesUsageCounts(),
      speciesTypes: _availableSpeciesTypes,
    );
    final species = await showDialog<String>(
      context: context,
      builder: (dialogContext) => StatefulBuilder(
        builder: (context, update) => AlertDialog(
          insetPadding: const EdgeInsets.all(16),
          title: NeriDialogTitle(
            icon: Icons.school_rounded,
            title: '确认拒识簇 #${bucket.clusterNumber} 并学习',
          ),
          content: SizedBox(
            width: 420,
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Text(
                  '当前视图：${targets.length} 个文件。只更新属于此簇的检测框，同文件其他簇保持原样。\n'
                  '学习使用此簇全部已保存的独立事件特征。新物种需完成注册后参与识别。',
                ),
                const SizedBox(height: 16),
                SpeciesAutocomplete(
                  index: search,
                  autofocus: true,
                  decoration: const InputDecoration(
                    labelText: '人工确认物种',
                    hintText: '物种名、拼音或首字母',
                  ),
                  onChanged: (value) =>
                      update(() => draft = search.resolve(value) ?? ''),
                  onSubmitted: (value) {
                    if (value.trim().isNotEmpty) {
                      Navigator.of(dialogContext).pop(value.trim());
                    }
                  },
                ),
              ],
            ),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(dialogContext).pop(),
              child: const Text('取消'),
            ),
            FilledButton(
              onPressed: draft.trim().isEmpty
                  ? null
                  : () => Navigator.of(dialogContext).pop(draft.trim()),
              child: const Text('确认并学习'),
            ),
          ],
        ),
      ),
    );
    if (!mounted || species == null) return;
    final operationId = _newFeedbackOperationId();
    _setMarking(true);
    try {
      final result = await widget.apiClient.confirmDinoCluster(
        inputPath: widget.inputPath,
        classificationModelPath: model,
        clusterId: clusterId,
        observationIds: ids.toList(),
        speciesName: species,
        feedbackOperationId: operationId,
      );
      if (!mounted) return;
      _setState(() {
        _mergeClusterFeedbackItems(result.items);
        _recordMarkHistory(
          targets.values,
          feedbackOperationId: result.operationId,
          feedbackModel: model,
          clusterFeedback: true,
        );
      });
      unawaited(widget.onRefresh().catchError((_) {}));
      final learning = result.learning;
      final message = learning['needs_review'] == true
          ? '特征已保存，待复核；沿用原学习结果'
          : learning['status'] == 'candidate'
          ? '新物种特征已确认，请完成物种注册后启用'
          : learning['formal'] == true
          ? '已更新分类头增量记忆，参与后续识别'
          : learning['active'] == true
          ? '特征已收集，处于临时辅助学习阶段'
          : '特征已保存，待积累更多独立事件后启用';
      _showSnackBar('$message（${result.featureEvents} 个事件）');
    } catch (error) {
      if (mounted) _showSnackBar('簇确认或学习失败：$error');
    } finally {
      _setMarking(false);
    }
  }

  String _newFeedbackOperationId() {
    _feedbackOperationSequence += 1;
    return 'feedback-${DateTime.now().microsecondsSinceEpoch}-$_feedbackOperationSequence';
  }

  void _mergeClusterFeedbackItems(List<DetectionItem> updates) {
    _currentBuckets();
    final scopedUpdates = <DetectionItem>[
      for (final update in updates)
        if (_bucketCacheItemByPath.containsKey(update.path)) update,
    ];
    if (scopedUpdates.isEmpty) return;
    _captureSelectionContextSnapshot();
    final selectedGroupPaths = _snapshotSelectedGroupPaths();
    final authoritative = <String, DetectionItem>{..._bucketCacheItemByPath};
    for (final update in scopedUpdates) {
      authoritative[update.path] =
          authoritative[update.path]?.mergeValidationUpdate(update) ?? update;
    }
    final groups = _bucketCacheGroupBySignature.values.toList()
      ..sort(
        (a, b) => _globalGroupIndexForSignature(
          a.signature,
        ).compareTo(_globalGroupIndexForSignature(b.signature)),
      );
    for (final group in groups) {
      for (var index = 0; index < group.items.length; index++) {
        group.items[index] =
            authoritative[group.items[index].path] ?? group.items[index];
      }
    }
    _groupSpeciesLabelCache.clear();
    _bucketCache = _buildBuckets(groups);
    _rebuildBucketLookups();
    _bucketCacheItemByPath = authoritative;
    _bucketCacheGroupingSignature = null;
    _pendingValidationEchoPaths.addAll(scopedUpdates.map((item) => item.path));
    _reconcileBucketAndSelection(selectedGroupPaths: selectedGroupPaths);
  }

  bool _isDetectorCategoryBox(DetectionBox box) {
    final primary = primaryDinoCandidate(box);
    if (primary == null) return false;
    final source = (primary['classification_source'] ?? primary['source'])
        ?.toString()
        .trim();
    return source == 'detector_category' ||
        primary['gate_mode'] == 'detector' ||
        primary['confidence_kind'] == 'detector_confidence';
  }

  DetectionItem _mergeDinoFeedbackItem(DetectionItem authoritative) {
    _currentBuckets();
    final current =
        _bucketCacheItemByPath[authoritative.path] ??
        widget.items.firstWhere(
          (candidate) => candidate.path == authoritative.path,
          orElse: () => authoritative,
        );
    final merged = dinoValidationEffectiveItems(
      <DetectionItem>[current],
      <String, DetectionItem>{authoritative.path: authoritative},
    ).single;

    if (_bucketCacheItemByPath.containsKey(merged.path)) {
      _bucketCacheItemByPath[merged.path] = merged;
    }
    final entry = _bucketCacheGroupByPath[merged.path];
    if (entry != null) {
      final members = entry.group.items;
      final index = members.indexWhere((item) => item.path == merged.path);
      if (index >= 0) members[index] = merged;
      _groupSpeciesLabelCache.remove(entry.signature);
    }
    for (final bucket in _bucketCache) {
      for (var index = 0; index < bucket.items.length; index++) {
        if (bucket.items[index].path == merged.path) {
          bucket.items[index] = merged;
        }
      }
    }
    _invalidateValidationRows();
    return merged;
  }

  Future<void> _reloadConflictingBox(
    DetectionItem original,
    String inputPath,
    String observationId,
    String action,
  ) async {
    final before = _bucketCacheItemByPath[original.path] ?? original;
    try {
      final latest = await widget.apiClient
          .fetchPreviewItem(filePath: original.path, inputPath: inputPath)
          .timeout(const Duration(seconds: 15));
      if (!mounted || widget.inputPath != inputPath) return;
      if (latest.path != original.path ||
          latest.isCachedPreview ||
          latest.error != null) {
        throw StateError('未取得当前文件的最新记录');
      }
      final current = _bucketCacheItemByPath[original.path];
      // A later edit or a directory switch takes precedence over this read.
      if (current == null ||
          !identical(current.detectionBoxes, before.detectionBoxes)) {
        if (_selectedPath == original.path) {
          _showSnackBar('检测框已变化，本次修改未保存，请核对后重试');
        }
        return;
      }
      late DetectionItem refreshed;
      _setState(() {
        refreshed = _mergeDinoFeedbackItem(latest);
        if (_selectedPath != original.path) return;
        _scoreFocus = null;
        _selectedObservationId =
            refreshed.detectionBoxes.any(
              (box) => box.observationId == observationId,
            )
            ? observationId
            : null;
      });
      _publishBoxChange(refreshed, refreshCamera: false);
      if (_selectedPath == original.path) {
        _showSnackBar(
          action == 'geometry'
              ? '检测框位置已变化，已加载最新位置。本次拖动未保存，请重新调整。'
              : '检测框位置已变化，已加载最新位置。请核对后重新恢复。',
        );
      }
    } catch (_) {
      if (mounted &&
          widget.inputPath == inputPath &&
          _selectedPath == original.path) {
        _showSnackBar('检测框位置已变化，本次修改未保存。自动刷新失败，请刷新后重试。');
      }
    }
  }

  Future<void> _submitDinoBoxFeedback(
    DetectionBox box,
    String action, {
    String? speciesName,
    List<double>? bbox,
    List<double>? previousBbox,
    bool quickMark = false,
  }) async {
    if (_marking || _interactionBlocked || widget.items.isEmpty) return;
    final item = widget.items.firstWhere(
      (candidate) => candidate.path == _selectedPath,
      orElse: () => widget.items.first,
    );
    final currentItem = _bucketCacheItemByPath[item.path] ?? item;
    final feedbackBox = _authoritativeFeedbackBox(currentItem, box);
    final observationId = feedbackBox.observationId?.trim() ?? '';
    final classificationModelPath = _feedbackModelFor(feedbackBox);
    if (observationId.isEmpty) return;
    final restoreCoords = restorePreviousBbox(feedbackBox);
    if (action == 'restore') {
      if (isConfirmedEmptyImage(currentItem)) {
        _showSnackBar('整图已确认为空，请先修改整图标注');
        return;
      }
      final coords = previousBbox ?? restoreCoords;
      if (coords == null ||
          coords.length != 4 ||
          coords.any((value) => !value.isFinite)) {
        _showSnackBar('检测框坐标无效，无法恢复');
        return;
      }
    }
    final operationId = _newFeedbackOperationId();
    final inputPath = widget.inputPath;
    // A background refresh may have moved the box since pointer-down. The
    // edit is relative to the original drag target, not the refreshed box.
    final requestPreviousBbox = action == 'restore'
        ? List<double>.from(previousBbox ?? restoreCoords!)
        : bbox == null
        ? null
        : List<double>.from(box.bbox);

    _setMarking(true);
    try {
      if (action == 'geometry' && !listEquals(box.bbox, feedbackBox.bbox)) {
        await _reloadConflictingBox(
          currentItem,
          inputPath,
          observationId,
          action,
        );
        return;
      }
      final result = await widget.apiClient.markDinoBoxFeedback(
        inputPath: inputPath,
        filePath: item.path,
        classificationModelPath: classificationModelPath,
        observationId: observationId,
        action: action,
        speciesName: speciesName,
        bbox: action == 'restore' ? null : bbox,
        previousBbox: requestPreviousBbox,
        feedbackOperationId: operationId,
      );
      if (!mounted) return;
      late DetectionItem merged;
      _setState(() {
        merged = _mergeDinoFeedbackItem(result.item);
        if (action == 'empty' && _quickBox?.path == item.path) _clearQuickBox();
        final focus = _scoreFocus;
        if (action == 'geometry' &&
            focus?.path == merged.path &&
            focus?.editTarget?.observationId == observationId) {
          final index = merged.detectionBoxes.indexWhere(
            (b) =>
                b.observationId == observationId && isConfirmedEmptyDinoBox(b),
          );
          if (index >= 0) _scoreFocus = _boxFocus(merged, index);
        }
      });
      final recordedOperationId = result.operationId.trim().isEmpty
          ? operationId
          : result.operationId.trim();
      _recordMarkHistory(
        <DetectionItem>[merged],
        quickMarkSpeciesName: quickMark ? speciesName : null,
        feedbackOperationId: recordedOperationId,
        feedbackModel: classificationModelPath,
        boxFeedback: true,
      );
      if (quickMark && speciesName != null) {
        _sessionQuickMarkHistory.add(speciesName);
        if (_sessionQuickMarkHistory.length > 200) {
          _sessionQuickMarkHistory.removeAt(0);
        }
        _notifyQuickMarkUsed(speciesName);
      }
      _publishBoxChange(merged);
      final videoLearningMessage = result.videoLearningMessage?.trim() ?? '';
      if (videoLearningMessage.isNotEmpty) {
        _showSnackBar(videoLearningMessage);
      } else if (action == 'restore') {
        _showSnackBar('已恢复为有效目标，自动排除已取消，可撤销');
      } else {
        if (action != 'geometry') {
          _showSnackBar(
            action == 'empty'
                ? '已标为空，导出时将排除此框。整图人工数量保持不变。'
                : action == 'keep'
                ? '已恢复为有效目标，自动排除已取消'
                : '已记录检测框反馈',
          );
        }
      }
    } catch (error) {
      if (!mounted) return;
      if ((action == 'geometry' || action == 'restore') &&
          error is ApiException &&
          error.message.contains('previous_bbox is stale')) {
        if (widget.inputPath == inputPath) {
          await _reloadConflictingBox(
            currentItem,
            inputPath,
            observationId,
            action,
          );
        }
        return;
      }
      _showSnackBar('检测框反馈失败：$error');
    } finally {
      _setMarking(false);
    }
  }

  void _publishBoxChange(DetectionItem item, {bool refreshCamera = true}) {
    if (widget.onItemUpdated != null) {
      _pendingValidationEchoPaths.add(item.path);
      widget.onItemUpdated!(item);
    }
    if (refreshCamera) _refreshAfterBoxEdit(<String>[item.path]);
  }

  Future<void> _refreshChangedPaths(Iterable<String> paths) async {
    final changed = uniquePreviewChangedPaths(paths);
    if (changed.isEmpty) return;
    final localRefresh = widget.onRefreshChangedPaths;
    if (localRefresh != null) {
      await localRefresh(changed);
    } else {
      await widget.onRefresh();
    }
  }

  void _publishBatchFeedback(
    List<DetectionItem> saved,
    Iterable<String> paths,
  ) {
    if (saved.isNotEmpty) {
      _currentBuckets();
      _pendingValidationEchoPaths.addAll([
        for (final item in saved)
          if (_bucketCacheItemByPath.containsKey(item.path)) item.path,
      ]);
      final publish = widget.onItemsUpdated;
      if (publish != null) {
        publish(saved);
      } else {
        _setState(() => _mergeClusterFeedbackItems(saved));
        for (final item in saved) {
          widget.onItemUpdated?.call(item);
        }
      }
    }
    // The saved rows take effect immediately. This later refresh only
    // reconciles other camera matches, including rules that disappeared.
    _refreshAfterBoxEdit({...paths, for (final item in saved) item.path});
  }

  // The API already returned the saved file. Recompute camera rules in the
  // background and coalesce further edits into one follow-up refresh.
  void _refreshAfterBoxEdit(Iterable<String> paths) {
    final changed = uniquePreviewChangedPaths(paths);
    if (changed.isEmpty) return;
    if (widget.onRefreshChangedPaths != null) {
      final input = widget.inputPath;
      unawaited(
        _refreshChangedPaths(changed).catchError((Object error) {
          if (mounted && input == widget.inputPath) {
            _showSnackBar('检测框已保存，刷新失败：$error');
          }
        }),
      );
      return;
    }
    _pendingBoxRefreshPaths.addAll(changed);
    if (_boxRefreshRunning) {
      _boxRefreshPending = true;
      return;
    }
    _boxRefreshRunning = true;
    unawaited(_drainBoxRefresh());
  }

  Future<void> _drainBoxRefresh() async {
    try {
      do {
        _boxRefreshPending = false;
        final paths = _pendingBoxRefreshPaths.toList(growable: false);
        _pendingBoxRefreshPaths.clear();
        final input = widget.inputPath;
        try {
          if (paths.isEmpty) {
            await widget.onRefresh();
          } else {
            await _refreshChangedPaths(paths);
          }
        } catch (error) {
          if (mounted && input == widget.inputPath) {
            _showSnackBar('检测框已保存，刷新失败：$error');
          }
        }
      } while (mounted && _boxRefreshPending);
    } finally {
      _boxRefreshRunning = false;
    }
  }

  Future<void> _showDinoBoxSpeciesDialog(DetectionBox box) async {
    if (_marking) return;
    final path = _selectedPath;
    final initialSpecies = _feedbackSpecies(box);
    if (mounted) _setState(() => _pauseVideoForDialog = true);
    _OtherSpeciesDraft? draft;
    try {
      draft = await showDialog<_OtherSpeciesDraft>(
        context: context,
        builder: (context) {
          return _OtherSpeciesDialog(
            boxOnly: true,
            initialSpecies: initialSpecies,
            initialCount: '1',
            initialType: widget.speciesTypes[initialSpecies] ?? '',
            initialRemark: '',
            speciesOptions: _speciesOptionsForEdit(box: box),
            speciesTypes: _availableSpeciesTypes,
            speciesUsageCounts: _speciesUsageCounts(),
          );
        },
      );
    } finally {
      if (mounted) _setState(() => _pauseVideoForDialog = false);
    }
    if (!mounted || draft == null || _selectedPath != path) return;
    final speciesName = draft.speciesName.trim();
    if (speciesName.isEmpty) return;
    await _submitDinoBoxFeedback(box, 'update', speciesName: speciesName);
  }

  DetectionBoxFocus _boxFocus(DetectionItem item, int index) {
    final box = _withSynthesizedDinoV3ObservationId(
      item,
      item.detectionBoxes[index],
      index,
    );
    final editable =
        isConfirmedEmptyDinoBox(box) &&
        (box.observationId?.trim().isNotEmpty ?? false);
    return DetectionBoxFocus(item, index, editTarget: editable ? box : null);
  }

  void _locateDinoScore(DetectionItem item, int index) {
    if (index < 0 || index >= item.detectionBoxes.length) return;
    _showDetections = true;
    _clearQuickBox();
    _scoreFocus = _boxFocus(item, index);
    _boxViewRevision.value++;
  }

  String _restoreStatus(DetectionItem item, DetectionBox? focusedBox) {
    if (isConfirmedEmptyImage(item)) {
      return '整图已确认为空，请先修改整图标注后再逐框恢复。';
    }
    if (focusedBox == null || !isConfirmedEmptyDinoBox(focusedBox)) {
      return '点击上方标空记录定位检测框';
    }
    final number =
        focusedBox.photoBoxNumber ??
        item.detectionBoxes.indexOf(focusedBox) + 1;
    return '已定位第 $number 个框，恢复后将参与导出';
  }

  Future<void> _confirmRestoreDinoBox(
    DetectionItem item,
    DetectionBox box,
  ) async {
    if (_marking || _interactionBlocked || _selectedPath != item.path) return;
    if (!_canEditBox(box)) {
      _showSnackBar('该检测框当前不可恢复');
      return;
    }
    final previousBbox = restorePreviousBbox(box);
    if (previousBbox == null) {
      _showSnackBar('检测框坐标无效，无法恢复');
      return;
    }
    final current = _bucketCacheItemByPath[item.path] ?? item;
    if (isConfirmedEmptyImage(current)) {
      final editImage = await showDialog<bool>(
        context: context,
        builder: (dialogContext) => AlertDialog(
          key: const ValueKey('dino-restore-empty-image-dialog'),
          title: const Text('请先修改整图标注'),
          content: const Text('整图已确认为空，请先修改整图标注，再逐框恢复检测框。'),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(dialogContext).pop(false),
              child: const Text('取消'),
            ),
            FilledButton(
              onPressed: () => Navigator.of(dialogContext).pop(true),
              child: const Text('修改整图'),
            ),
          ],
        ),
      );
      if (editImage == true && mounted && _selectedPath == current.path) {
        await _markOtherSpecies();
      }
      return;
    }
    final review = annotationReviewFor(current);
    final reliableSpecies = reliableImageAnnotationSpecies(current);
    final draft = await showDialog<String>(
      context: context,
      builder: (_) => _RestoreDinoBoxDialog(
        review: review,
        boxTitle: dinoFeedbackPanelTitle(box, current.detectionBoxes),
        bboxSummary: previousBbox
            .map((value) => value.toStringAsFixed(1))
            .join(', '),
        reliableSpecies: reliableSpecies,
        search: SpeciesSearchIndex(
          _speciesOptionsForEdit(box: box),
          usageCounts: _speciesUsageCounts(),
          speciesTypes: _availableSpeciesTypes,
        ),
      ),
    );
    if (!mounted || draft == null || _selectedPath != current.path) return;
    final speciesName = draft.trim();
    await _submitDinoBoxFeedback(
      box,
      'restore',
      speciesName: speciesName.isEmpty ? null : speciesName,
      previousBbox: List<double>.from(previousBbox),
    );
  }
}
