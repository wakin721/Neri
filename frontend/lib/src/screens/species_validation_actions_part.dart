part of 'species_validation_screen.dart';

extension _SpeciesValidationActions on SpeciesValidationScreenState {
  void _markQuickSpecies(String species, {required bool useBoxCount}) {
    if (_interactionBlocked || _marking) return;
    if (useBoxCount && _pendingItemPath == null) {
      // The backend counts each file independently, including collapsed bursts.
      unawaited(_markSelected('label_all_boxes', speciesName: species));
      return;
    }
    _setState(() {
      _preparePendingMarkForSelectedPath();
      if (_pendingSpeciesNames.contains(species)) {
        _pendingSpeciesNames.remove(species);
      } else {
        _pendingSpeciesNames.add(species);
      }
      _clearPendingPathIfEmpty();
    });
    unawaited(_submitPendingMarkIfReady());
  }

  void _markQuantity(String quantity) {
    if (_interactionBlocked) return;
    _setState(() {
      _preparePendingMarkForSelectedPath();
      _selectedQuantity = quantity;
      _pendingQuantities.add(quantity);
      _clearPendingPathIfEmpty();
    });
    unawaited(_submitPendingMarkIfReady());
  }

  Future<void> _submitPendingMarkIfReady() async {
    if (_interactionBlocked ||
        _marking ||
        _pendingItemPath == null ||
        _pendingItemPath != _selectedPath ||
        _pendingSpeciesNames.isEmpty ||
        _pendingQuantities.length != _pendingSpeciesNames.length) {
      return;
    }
    final speciesName = _pendingSpeciesNames.join(',');
    final speciesCount = _pendingQuantities.join(',');
    await _markSelected(
      'update',
      speciesName: speciesName,
      speciesCount: speciesCount,
    );
  }

  void _resetPendingMark() {
    _quickScope = null;
    _clearQuickBox();
    _pendingSpeciesNames.clear();
    _pendingQuantities.clear();
    _pendingItemPath = null;
  }

  void _clearQuickBox() {
    if (_quickScope == 'track') _quickScope = null;
    _quickBox = null;
    _selectedObservationId = null;
  }

  void _preparePendingMarkForSelectedPath() {
    if (_pendingItemPath == _selectedPath) return;
    _pendingSpeciesNames.clear();
    _pendingQuantities.clear();
    _pendingItemPath = _selectedPath;
  }

  void _clearPendingPathIfEmpty() {
    if (_pendingSpeciesNames.isNotEmpty || _pendingQuantities.isNotEmpty) {
      return;
    }
    _pendingItemPath = null;
  }

  Future<void> _markOtherSpecies({List<DetectionItem>? itemsOverride}) async {
    if (_interactionBlocked) return;
    final batchItems = itemsOverride;
    if ((batchItems == null || batchItems.isEmpty) && widget.items.isEmpty) {
      return;
    }
    final originalItem = batchItems?.isNotEmpty == true
        ? batchItems!.first
        : widget.items.firstWhere(
            (candidate) => candidate.path == _selectedPath,
            orElse: () => widget.items.first,
          );
    final item = _bucketCacheItemByPath[originalItem.path] ?? originalItem;

    final visibleBoxes = _filteredBoxes(item);
    final summary = _summaryFor(item, visibleBoxes);

    final initialSpecies =
        item.detectionData['物种名称']?.toString() ??
        (summary.species == '未知鸟' || summary.species == '未检测'
            ? ''
            : summary.species);
    final initialCount = _otherDialogCount(item, visibleBoxes, summary);
    final autoCountLabel = _useBoxCount && _pendingItemPath != item.path
        ? _boxCountLabel(item, targetsOverride: batchItems)
        : null;
    final initialType =
        item.detectionData['物种类型']?.toString() ??
        (summary.type == '待补全' ? '' : summary.type);
    final initialRemark = item.detectionData['备注']?.toString() ?? '';

    final draft = await showDialog<_OtherSpeciesDraft>(
      context: context,
      builder: (context) {
        return _OtherSpeciesDialog(
          initialSpecies: initialSpecies,
          initialCount: initialCount,
          autoCountLabel: autoCountLabel,
          initialType: initialType,
          initialRemark: initialRemark,
          speciesOptions: _speciesOptionsForEdit(),
          speciesTypes: _availableSpeciesTypes,
          speciesUsageCounts: _speciesUsageCounts(),
        );
      },
    );

    if (draft == null || draft.speciesName.isEmpty || !mounted) return;
    final action = draft.useBoxCount ? 'label_all_boxes' : 'update';
    final speciesCount = draft.useBoxCount
        ? null
        : draft.speciesCount.isEmpty
        ? _selectedQuantity
        : draft.speciesCount;
    if (batchItems == null) {
      await _markSelected(
        action,
        speciesName: draft.speciesName,
        speciesCount: speciesCount,
        speciesType: draft.speciesType,
        remark: draft.remark,
      );
    } else {
      await _markBatch(
        batchItems,
        action,
        speciesName: draft.speciesName,
        speciesCount: speciesCount,
        speciesType: draft.speciesType,
        remark: draft.remark,
      );
    }
  }

  String? _newValidationFeedbackOperationId(String action) {
    final classificationModelPath =
        widget.classificationModelPath?.trim() ?? '';
    if (action == 'unverified' || classificationModelPath.isEmpty) return null;
    return _newFeedbackOperationId();
  }

  Future<DetectionItem> _callMarkItem(
    DetectionItem item,
    String action, {
    String? speciesName,
    String? speciesCount,
    String? speciesType,
    String? remark,
    String? feedbackOperationId,
  }) {
    final callback = widget.onMarkItem;
    if (callback is MarkValidationItemWithFilters) {
      return callback(
        item,
        action,
        speciesName: speciesName,
        speciesCount: speciesCount,
        speciesType: speciesType,
        remark: remark,
        feedbackOperationId: feedbackOperationId,
        confidenceSettings: action == 'correct'
            ? (Map<String, double>.from(_savedConfidenceSettings)..putIfAbsent(
                SpeciesValidationScreenState._globalSpecies,
                () => 0.25,
              ))
            : null,
        minFrameRatio: _minFrameRatio,
      );
    }
    if (feedbackOperationId != null &&
        callback is MarkValidationItemWithFeedback) {
      return callback(
        item,
        action,
        speciesName: speciesName,
        speciesCount: speciesCount,
        speciesType: speciesType,
        remark: remark,
        feedbackOperationId: feedbackOperationId,
      );
    }
    return callback(
      item,
      action,
      speciesName: speciesName,
      speciesCount: speciesCount,
      speciesType: speciesType,
      remark: remark,
    );
  }

  Future<List<DetectionItem>> _callMarkItems(
    List<DetectionItem> items,
    String action, {
    String? speciesName,
    String? speciesCount,
    String? speciesType,
    String? remark,
    String? feedbackOperationId,
  }) {
    final callback = widget.onMarkItems;
    if (callback is MarkValidationItemsWithFilters) {
      return callback(
        items,
        action,
        speciesName: speciesName,
        speciesCount: speciesCount,
        speciesType: speciesType,
        remark: remark,
        feedbackOperationId: feedbackOperationId,
        confidenceSettings: action == 'correct'
            ? (Map<String, double>.from(_savedConfidenceSettings)..putIfAbsent(
                SpeciesValidationScreenState._globalSpecies,
                () => 0.25,
              ))
            : null,
        minFrameRatio: _minFrameRatio,
      );
    }
    if (feedbackOperationId != null &&
        callback is MarkValidationItemsWithFeedback) {
      return callback(
        items,
        action,
        speciesName: speciesName,
        speciesCount: speciesCount,
        speciesType: speciesType,
        remark: remark,
        feedbackOperationId: feedbackOperationId,
      );
    }
    return callback(
      items,
      action,
      speciesName: speciesName,
      speciesCount: speciesCount,
      speciesType: speciesType,
      remark: remark,
    );
  }

  Future<void> _markBatch(
    List<DetectionItem> items,
    String action, {
    int skippedCorrect = 0,
    String? speciesName,
    String? speciesCount,
    String? speciesType,
    String? remark,
  }) async {
    if (items.isEmpty || _marking || _interactionBlocked) return;
    // Advance past the whole selection, but submit and record only files
    // that can be counted. An empty member must never inherit another count.
    final targets = action == 'label_all_boxes'
        ? items.where(_hasCountableBoxes).toList()
        : items;
    final skipped = items.length - targets.length;
    if (targets.isEmpty) {
      _showSnackBar('所选文件没有有效框，请手动填写数量');
      return;
    }
    final timing = StartupTiming(logFileName: 'validation_timing.log');
    timing.mark('batch_start items=${widget.items.length}');
    final visibleBefore = _visibleItems(_currentBuckets());
    final nextPath = _nextPathAfterBatch(visibleBefore, items);
    _deferRegroupForItems(targets);
    final feedbackOperationId = _newValidationFeedbackOperationId(action);

    _setMarking(true);
    try {
      timing.mark('backend_start');
      final updatedItems = await _callMarkItems(
        targets,
        action,
        speciesName: speciesName,
        speciesCount: speciesCount,
        speciesType: speciesType,
        remark: remark,
        feedbackOperationId: feedbackOperationId,
      );
      timing.mark('backend_done');
      final lastUpdated = updatedItems.isEmpty ? null : updatedItems.last;
      if (!mounted) return;
      _pendingValidationEchoPaths.addAll(updatedItems.map((item) => item.path));
      final usedQuickSpecies =
          (action == 'update' || action == 'label_all_boxes') &&
              speciesName != null &&
              speciesName.trim().isNotEmpty
          ? speciesName
          : null;
      _setState(() {
        _clearBucketSelection();
        if (action == 'unverified') {
          _discardMarkHistoryForPaths(items.map((item) => item.path).toSet());
        } else {
          _recordMarkHistory(
            updatedItems,
            quickMarkSpeciesName: usedQuickSpecies,
            feedbackOperationId: feedbackOperationId,
          );
        }
        final nextSelection = nextPath ?? lastUpdated?.path;
        _selectedPaths.clear();
        if (nextSelection != null) {
          _selectedPath = nextSelection;
          _selectedPaths.add(nextSelection);
          _selectionAnchorPath = nextSelection;
          _setSelectedGroupFromPath(nextSelection);
        } else {
          _selectedGroupSignature = null;
        }
        _resetPendingMark();
        if (usedQuickSpecies != null) {
          _sessionQuickMarkHistory.addAll(_splitSpeciesNames(usedQuickSpecies));
          if (_sessionQuickMarkHistory.length > 200) {
            _sessionQuickMarkHistory.removeRange(
              0,
              _sessionQuickMarkHistory.length - 200,
            );
          }
        }
      });
      if (usedQuickSpecies != null) {
        _notifyQuickMarkUsed(usedQuickSpecies);
      }
      final learningFeedbackSummary = dinoValidationLearningFeedbackSummary(
        updatedItems,
        learningRequested:
            feedbackOperationId != null ||
            (widget.classificationModelPath?.trim().isNotEmpty ?? false),
      );
      final remaining = action == 'correct'
          ? updatedItems.where((item) => !item.effectiveReview.completed).length
          : 0;
      final missing = targets.length - updatedItems.length;
      final message =
          '已批量处理 ${updatedItems.length} 个文件'
          '${missing > 0 ? '，$missing 个未返回结果，请刷新核对' : ''}'
          '${skipped > 0 ? '，跳过 $skipped 个无有效框文件' : ''}'
          '${skippedCorrect > 0 ? '，跳过 $skippedCorrect 个已校验、需审核或受保护的文件' : ''}'
          '${remaining > 0 ? '，其中 $remaining 个仍需校验' : ''}';
      _showSnackBar(
        learningFeedbackSummary.isEmpty
            ? message
            : '$message；$learningFeedbackSummary',
      );
    } catch (error) {
      if (!mounted) return;
      _showSnackBar('批量标记失败：$error');
    } finally {
      _setMarking(false);
      timing.mark('mark_done');
    }
  }

  void _recordMarkHistory(
    Iterable<DetectionItem> items, {
    String? quickMarkSpeciesName,
    String? feedbackOperationId,
    String? feedbackModel,
    bool clusterFeedback = false,
    bool boxFeedback = false,
  }) {
    final itemsByPath = <String, DetectionItem>{};
    for (final item in items) {
      itemsByPath[item.path] = clusterFeedback
          ? item
          : DetectionItem(
              filename: item.filename,
              path: item.path,
              fileType: item.fileType,
              dateTaken: item.dateTaken,
              modifiedAt: item.modifiedAt,
              previewGroupingTime: item.previewGroupingTime,
              isCachedPreview: item.isCachedPreview,
            );
    }
    if (itemsByPath.isEmpty) return;

    if (!clusterFeedback && !boxFeedback) {
      _discardMarkHistoryForPaths(itemsByPath.keys.toSet());
    }
    _markHistory.add(
      _MarkHistoryEntry(
        itemsByPath.values,
        feedbackOperationId: feedbackOperationId,
        feedbackModel: boxFeedback || clusterFeedback
            ? feedbackModel
            : widget.classificationModelPath,
        clusterFeedback: clusterFeedback,
        boxFeedback: boxFeedback,
        quickMarkSpecies: quickMarkSpeciesName == null
            ? const <String>[]
            : _splitSpeciesNames(quickMarkSpeciesName),
      ),
    );
    if (_markHistory.length > _undoHistoryLimit) {
      _markHistory.removeRange(0, _markHistory.length - _undoHistoryLimit);
    }
  }

  void _discardMarkHistoryForPaths(Set<String> paths) {
    if (paths.isEmpty || _markHistory.isEmpty) return;
    for (final entry in _markHistory) {
      entry.items.removeWhere((item) => paths.contains(item.path));
    }
    _markHistory.removeWhere((entry) => entry.items.isEmpty);
  }

  String? _nextPathAfterBatch(
    List<DetectionItem> visibleItems,
    List<DetectionItem> markedItems,
  ) {
    if (visibleItems.isEmpty) return null;
    final markedPaths = markedItems.map((item) => item.path).toSet();
    var firstMarkedIndex = visibleItems.length;
    for (var index = 0; index < visibleItems.length; index++) {
      if (markedPaths.contains(visibleItems[index].path)) {
        firstMarkedIndex = index;
        break;
      }
    }
    if (firstMarkedIndex == visibleItems.length) {
      return visibleItems.first.path;
    }
    for (var index = firstMarkedIndex; index < visibleItems.length; index++) {
      if (!markedPaths.contains(visibleItems[index].path)) {
        return visibleItems[index].path;
      }
    }
    for (var index = firstMarkedIndex - 1; index >= 0; index--) {
      if (!markedPaths.contains(visibleItems[index].path)) {
        return visibleItems[index].path;
      }
    }
    return null;
  }

  List<DetectionItem> _recentUndoTargets() {
    if (_markHistory.isEmpty) return const <DetectionItem>[];
    final targetsByPath = <String, DetectionItem>{};
    for (final item in _markHistory.last.items) {
      targetsByPath[item.path] = item;
    }
    return targetsByPath.values.toList();
  }

  Future<void> _undoRecentMarks() async {
    if (_interactionBlocked) return;
    if (_marking || _markHistory.isEmpty) return;
    final undoEntry = _markHistory.last;
    final targets = _recentUndoTargets();
    if (targets.isEmpty) return;
    final quickMarkSpeciesToUndo = List<String>.from(
      undoEntry.quickMarkSpecies,
    );
    final feedbackOperationId = undoEntry.feedbackOperationId?.trim();
    final feedbackModel = undoEntry.feedbackModel;

    if (undoEntry.boxFeedback && feedbackOperationId != null) {
      _setMarking(true);
      try {
        final result = await widget.apiClient.revertDinoFeedback(
          classificationModelPath: feedbackModel,
          feedbackOperationId: feedbackOperationId,
        );
        if (!mounted) return;
        final restored = result.item;
        DetectionItem? merged;
        _setState(() {
          _removeMarkHistoryEntry(undoEntry);
          _revertSessionQuickMarkHistory(quickMarkSpeciesToUndo);
          if (restored != null) merged = _mergeDinoFeedbackItem(restored);
        });
        if (quickMarkSpeciesToUndo.isNotEmpty) {
          _notifyQuickMarkReverted(quickMarkSpeciesToUndo);
        }
        if (merged != null) {
          _publishBoxChange(merged!);
        } else if (result.paths.isNotEmpty || result.items.isNotEmpty) {
          _publishBatchFeedback(result.items, result.paths);
        } else {
          await widget.onRefresh();
        }
        if (mounted) {
          final restoredCount = result.restoredCount > 0
              ? result.restoredCount
              : result.items.length;
          _showSnackBar(
            feedbackOperationId.startsWith('cr:scope-')
                ? '已撤销本次标注（恢复 $restoredCount 个框）'
                : feedbackOperationId.startsWith('cr:')
                ? '已撤销按簇批量标注（恢复 $restoredCount 个框）'
                : feedbackOperationId.startsWith('fp:')
                ? '已撤销整批标空'
                : '已撤销检测框修改',
          );
        }
      } catch (error) {
        if (mounted) _showSnackBar('撤销检测框修改失败：$error');
      } finally {
        _setMarking(false);
      }
      return;
    }

    if (undoEntry.clusterFeedback && feedbackOperationId != null) {
      _setMarking(true);
      try {
        await widget.apiClient.revertDinoFeedback(
          classificationModelPath: feedbackModel,
          feedbackOperationId: feedbackOperationId,
        );
        if (!mounted) return;
        _setState(() {
          _mergeClusterFeedbackItems(targets);
          _removeMarkHistoryEntry(undoEntry);
        });
        unawaited(widget.onRefresh().catchError((_) {}));
        _showSnackBar('已撤回簇确认和学习反馈');
      } catch (error) {
        if (mounted) _showSnackBar('撤回簇学习失败：$error');
      } finally {
        _setMarking(false);
      }
      return;
    }

    _currentBuckets();
    final localTargets = [
      for (final target in targets)
        if (_bucketCacheItemByPath.containsKey(target.path)) target,
    ];
    final visibleBefore = _visibleItems(_currentBuckets());
    final nextPath = localTargets.isEmpty
        ? null
        : _nextPathAfterBatch(visibleBefore, localTargets);
    _deferRegroupForItems(localTargets);

    _setMarking(true);
    try {
      final updatedItems = await widget.onMarkItems(targets, 'unverified');
      if (feedbackOperationId != null && feedbackOperationId.isNotEmpty) {
        await widget.apiClient.revertDinoFeedback(
          classificationModelPath: feedbackModel,
          feedbackOperationId: feedbackOperationId,
        );
      }
      if (!mounted) return;
      DetectionItem? lastUpdated;
      for (final item in updatedItems) {
        if (_bucketCacheItemByPath.containsKey(item.path)) {
          lastUpdated = item;
        }
      }
      _pendingValidationEchoPaths.addAll(
        (updatedItems.isEmpty ? targets : updatedItems)
            .where((item) => _bucketCacheItemByPath.containsKey(item.path))
            .map((item) => item.path),
      );
      final targetPaths = targets.map((item) => item.path).toSet();
      _setState(() {
        _discardMarkHistoryForPaths(targetPaths);
        final nextSelection = nextPath ?? lastUpdated?.path;
        _selectedPaths.clear();
        if (nextSelection != null) {
          _selectedPath = nextSelection;
          _selectedPaths.add(nextSelection);
          _selectionAnchorPath = nextSelection;
          _setSelectedGroupFromPath(nextSelection);
        } else {
          _selectedGroupSignature = null;
        }
        _resetPendingMark();
        _revertSessionQuickMarkHistory(quickMarkSpeciesToUndo);
      });
      _notifyQuickMarkReverted(quickMarkSpeciesToUndo);
      final count = updatedItems.isEmpty ? targets.length : updatedItems.length;
      _showSnackBar(count == 1 ? '已撤回校验标记' : '已撤回 $count 个校验标记');
    } catch (error) {
      if (!mounted) return;
      _showSnackBar('撤回校验标记失败：$error');
    } finally {
      _setMarking(false);
    }
  }

  void _removeMarkHistoryEntry(_MarkHistoryEntry entry) {
    final index = _markHistory.indexOf(entry);
    if (index >= 0) _markHistory.removeAt(index);
  }

  Future<void> _redetectBatch(List<DetectionItem> items) async {
    if (items.isEmpty || _marking) return;
    _setMarking(true);
    try {
      final dino =
          widget.classificationModelPath?.endsWith('.neri.json') == true ||
          items.any(isDinoItem);
      await widget.onRedetectItems(
        items,
        confidence: dino ? widget.detectionConfidence : _confidence,
      );
      if (!mounted) return;
      _showSnackBar('已提交 ${items.length} 个文件重新检测');
    } catch (error) {
      if (!mounted) return;
      _showSnackBar('重新检测失败：$error');
    } finally {
      _setMarking(false);
    }
  }

  Future<void> _markSelected(
    String action, {
    DetectionItem? itemOverride,
    String? speciesName,
    String? speciesCount,
    String? speciesType,
    String? remark,
    bool nextPhotoOnly = false,
  }) async {
    if (widget.items.isEmpty || _interactionBlocked) return;
    final timing = StartupTiming(logFileName: 'validation_timing.log');
    timing.mark('mark_start items=${widget.items.length}');
    final item =
        itemOverride ??
        widget.items.firstWhere(
          (candidate) => candidate.path == _selectedPath,
          orElse: () => widget.items.first,
        );
    if (itemOverride == null) {
      final actionTargets = _selectedActionTargets(item);
      if (actionTargets.length > 1 ||
          (actionTargets.isNotEmpty && actionTargets.first.path != item.path)) {
        await _markBatch(
          actionTargets,
          action,
          speciesName: speciesName,
          speciesCount: speciesCount,
          speciesType: speciesType,
          remark: remark,
        );
        return;
      }
    }
    final visibleItems = _visibleItems(_currentBuckets());
    final currentIndex = visibleItems.indexWhere(
      (candidate) => candidate.path == item.path,
    );
    final nextPath = _nextPathAfterItem(
      visibleItems,
      currentIndex,
      photosOnly: nextPhotoOnly,
    );
    _deferRegroupForItems(<DetectionItem>[item]);

    final feedbackOperationId = _newValidationFeedbackOperationId(action);
    _setMarking(true);
    try {
      timing.mark('backend_start');
      final updated = await _callMarkItem(
        item,
        action,
        speciesName: speciesName,
        speciesCount: speciesCount,
        speciesType: speciesType,
        remark: remark,
        feedbackOperationId: feedbackOperationId,
      );
      timing.mark('backend_done');
      if (!mounted) return;
      _pendingValidationEchoPaths.add(updated.path);
      final usedQuickSpecies =
          (action == 'update' || action == 'label_all_boxes') &&
              speciesName != null &&
              speciesName.trim().isNotEmpty
          ? speciesName
          : null;
      final targetItem = nextPath == null
          ? updated
          : visibleItems.firstWhere(
              (candidate) => candidate.path == nextPath,
              orElse: () => updated,
            );
      _setState(() {
        if (action == 'unverified') {
          _discardMarkHistoryForPaths({item.path});
        } else {
          _recordMarkHistory(
            <DetectionItem>[updated],
            quickMarkSpeciesName: usedQuickSpecies,
            feedbackOperationId: feedbackOperationId,
          );
        }
        final targetPath = targetItem.path;
        _selectedPath = targetPath;
        _selectedPaths
          ..clear()
          ..add(targetPath);
        _selectionAnchorPath = targetPath;
        _setSelectedGroupFromPath(targetPath);
        _resetPendingMark();
        if (usedQuickSpecies != null) {
          _sessionQuickMarkHistory.addAll(_splitSpeciesNames(usedQuickSpecies));
          if (_sessionQuickMarkHistory.length > 200) {
            _sessionQuickMarkHistory.removeRange(
              0,
              _sessionQuickMarkHistory.length - 200,
            );
          }
        }
      });
      if (usedQuickSpecies != null) {
        _notifyQuickMarkUsed(usedQuickSpecies);
      }
      unawaited(widget.onLoadMetadata(targetItem));
      final learningFeedbackSummary = dinoValidationLearningFeedbackSummary(
        <DetectionItem>[updated],
        learningRequested:
            feedbackOperationId != null ||
            (widget.classificationModelPath?.trim().isNotEmpty ?? false),
      );
      final message = action == 'unverified'
          ? '已撤回校验标记'
          : '已标记 ${updated.filename}';
      _showSnackBar(
        learningFeedbackSummary.isEmpty
            ? message
            : '$message；$learningFeedbackSummary',
      );
    } catch (error) {
      if (!mounted) return;
      _showSnackBar('标记失败：$error');
    } finally {
      _setMarking(false);
      timing.mark('mark_done');
    }
  }

  void _setMarking(bool value) {
    if (!mounted || _marking == value) return;
    _setState(() {
      _marking = value;
    });
  }

  String? _nextPathAfterItem(
    List<DetectionItem> visibleItems,
    int currentIndex, {
    required bool photosOnly,
  }) {
    if (currentIndex < 0) return null;
    for (var index = currentIndex + 1; index < visibleItems.length; index++) {
      final candidate = visibleItems[index];
      if (!photosOnly || _isImage(candidate)) return candidate.path;
    }
    for (var index = currentIndex - 1; index >= 0; index--) {
      final candidate = visibleItems[index];
      if (!photosOnly || _isImage(candidate)) return candidate.path;
    }
    return null;
  }

  List<String> _splitSpeciesNames(String speciesName) {
    return speciesName
        .replaceAll('，', ',')
        .split(',')
        .map((name) => name.trim())
        .where((name) => name.isNotEmpty && name != '空' && name != 'Unknown')
        .toList();
  }

  void _showSnackBar(
    String message, {
    String actionLabel = '关闭',
    VoidCallback? onAction,
  }) {
    if (!mounted || message.isEmpty) return;
    final messenger = ScaffoldMessenger.of(context);
    _snackBarCloseTimer?.cancel();
    messenger.hideCurrentSnackBar();

    final controller = messenger.showSnackBar(
      SnackBar(
        content: Text(message),
        duration: const Duration(seconds: 4), // 强制补齐 4 秒
        action: SnackBarAction(
          label: actionLabel,
          onPressed: onAction ?? messenger.hideCurrentSnackBar,
        ),
      ),
    );
    // 强制绕过无障碍模式的驻留时间
    _snackBarController = controller;
    _snackBarCloseTimer = Timer(const Duration(seconds: 4), () {
      if (mounted && identical(_snackBarController, controller)) {
        controller.close();
      }
    });
    unawaited(
      controller.closed.then((_) {
        if (identical(_snackBarController, controller)) {
          _snackBarCloseTimer?.cancel();
          _snackBarController = null;
        }
      }),
    );
  }

  List<DetectionItem> _favoriteMediaItemsForExport(List<DetectionItem> items) {
    final favoritePaths = widget.favoritePhotoPaths
        .map((path) => path.trim())
        .where((path) => path.isNotEmpty)
        .toSet();
    if (favoritePaths.isEmpty) return const <DetectionItem>[];

    final seen = <String>{};
    return [
      for (final item in items)
        if ((_isImage(item) || _isVideo(item)) &&
            favoritePaths.contains(item.path) &&
            seen.add(item.path))
          item,
    ];
  }

  Future<bool?> _resolveFavoritePhotoExport(List<DetectionItem> items) async {
    final favoriteItems = _favoriteMediaItemsForExport(items);
    if (favoriteItems.isEmpty) return false;

    final mode = _favoritePhotoExportMode;
    if (mode == favoritePhotoExportAlways) return true;
    if (mode == favoritePhotoExportNever) return false;

    final choice = await _showFavoritePhotoExportDialog(favoriteItems);
    if (choice == null) return null;
    if (choice.remember) {
      final nextMode = choice.exportPhotos
          ? favoritePhotoExportAlways
          : favoritePhotoExportNever;
      try {
        await widget.onFavoritePhotoExportModeChanged(nextMode);
      } catch (error) {
        if (mounted) _showSnackBar('保存导出偏好失败：$error');
      }
    }
    return choice.exportPhotos;
  }

  Future<_FavoritePhotoExportChoice?> _showFavoritePhotoExportDialog(
    List<DetectionItem> favoriteItems,
  ) {
    final photoCount = favoriteItems.where(_isImage).length;
    final videoCount = favoriteItems.where(_isVideo).length;
    final countParts = <String>[
      if (photoCount > 0) '$photoCount 张照片',
      if (videoCount > 0) '$videoCount 个视频',
    ];
    final countLabel = countParts.join('、');
    var remember = false;
    return showDialog<_FavoritePhotoExportChoice>(
      context: context,
      builder: (context) {
        return StatefulBuilder(
          builder: (context, setDialogState) {
            return AlertDialog(
              insetPadding: const EdgeInsets.all(16),
              title: NeriDialogTitle(
                icon: Icons.photo_library_rounded,
                title: '导出收藏媒体？',
              ),
              content: SizedBox(
                width: 420,
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text('当前收藏了 $countLabel。是否在导出表格时同步复制到单独文件夹？'),
                    const SizedBox(height: 12),
                    CheckboxListTile(
                      contentPadding: EdgeInsets.zero,
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(6),
                      ),
                      value: remember,
                      onChanged: (value) =>
                          setDialogState(() => remember = value ?? false),
                      title: const Text('不再询问'),
                      controlAffinity: ListTileControlAffinity.leading,
                    ),
                  ],
                ),
              ),
              actions: [
                TextButton(
                  onPressed: () => Navigator.of(context).pop(),
                  child: const Text('取消'),
                ),
                TextButton(
                  onPressed: () => Navigator.of(context).pop(
                    _FavoritePhotoExportChoice(
                      exportPhotos: false,
                      remember: remember,
                    ),
                  ),
                  child: const Text('不导出'),
                ),
                FilledButton(
                  onPressed: () => Navigator.of(context).pop(
                    _FavoritePhotoExportChoice(
                      exportPhotos: true,
                      remember: remember,
                    ),
                  ),
                  child: const Text('导出'),
                ),
              ],
            );
          },
        );
      },
    );
  }

  List<DetectionItem> _emptyImageItemsForExport(List<DetectionItem> items) {
    final seen = <String>{};
    return [
      for (final item in items)
        if (_isImage(item) &&
            !item.detectionBoxes.any((box) => box.isSuspect) &&
            annotationReviewFor(item) == null &&
            _isEmptySpeciesLabel(_primarySpeciesAfterConfidenceFilter(item)) &&
            seen.add(item.path))
          item,
    ];
  }

  bool _isEmptySpeciesLabel(String value) {
    final normalized = value.trim();
    return normalized == '空' || normalized.toLowerCase() == 'empty';
  }

  Future<bool?> _resolveEmptyPhotoDelete(List<DetectionItem> items) async {
    final emptyItems = _emptyImageItemsForExport(items);
    if (emptyItems.isEmpty) return false;

    final mode = _emptyPhotoDeleteMode;
    if (mode == emptyPhotoDeleteNever) return false;

    var deletePhotos = mode == emptyPhotoDeleteAlways;
    if (!deletePhotos) {
      final choice = await _showEmptyPhotoDeleteDialog(emptyItems.length);
      if (choice == null) return null;
      deletePhotos = choice.deletePhotos;
      if (choice.remember) {
        final nextMode = choice.deletePhotos
            ? emptyPhotoDeleteAlways
            : emptyPhotoDeleteNever;
        try {
          await widget.onEmptyPhotoDeleteModeChanged(nextMode);
        } catch (error) {
          if (mounted) _showSnackBar('保存删除偏好失败：$error');
        }
      }
    }
    if (!deletePhotos) return false;

    final unvalidatedEmptyPhotoCount = emptyItems
        // A derived status alone must not bypass the deletion warning.
        .where(
          (item) =>
              !_isItemValidated(item) ||
              (item.validated != true && item.detectionData['最低置信度'] != '人工校验'),
        )
        .length;
    if (unvalidatedEmptyPhotoCount == 0) return true;
    if (!mounted) return null;
    return _showUnvalidatedEmptyPhotoDeleteDialog(unvalidatedEmptyPhotoCount);
  }

  Future<_EmptyPhotoDeleteChoice?> _showEmptyPhotoDeleteDialog(
    int emptyPhotoCount,
  ) {
    var remember = false;
    return showDialog<_EmptyPhotoDeleteChoice>(
      context: context,
      builder: (context) {
        return StatefulBuilder(
          builder: (context, setDialogState) {
            final scheme = Theme.of(context).colorScheme;
            return AlertDialog(
              insetPadding: const EdgeInsets.all(16),
              title: NeriDialogTitle(
                icon: Icons.delete_outline_rounded,
                title: '删除空照片？',
                danger: true,
              ),
              content: SizedBox(
                width: 420,
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      '当前有 $emptyPhotoCount 张空照片。是否在导出表格成功后删除这些源照片？此操作无法撤销。',
                    ),
                    const SizedBox(height: 12),
                    CheckboxListTile(
                      contentPadding: EdgeInsets.zero,
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(6),
                      ),
                      value: remember,
                      onChanged: (value) =>
                          setDialogState(() => remember = value ?? false),
                      title: const Text('不再询问'),
                      controlAffinity: ListTileControlAffinity.leading,
                    ),
                  ],
                ),
              ),
              actions: [
                TextButton(
                  onPressed: () => Navigator.of(context).pop(),
                  child: const Text('取消'),
                ),
                TextButton(
                  onPressed: () => Navigator.of(context).pop(
                    _EmptyPhotoDeleteChoice(
                      deletePhotos: false,
                      remember: remember,
                    ),
                  ),
                  child: const Text('不删除'),
                ),
                FilledButton(
                  style: FilledButton.styleFrom(
                    minimumSize: const Size(48, 48),
                    padding: const EdgeInsets.symmetric(
                      horizontal: 20,
                      vertical: 10,
                    ),
                    backgroundColor: scheme.error,
                    foregroundColor: scheme.onError,
                  ),
                  onPressed: () => Navigator.of(context).pop(
                    _EmptyPhotoDeleteChoice(
                      deletePhotos: true,
                      remember: remember,
                    ),
                  ),
                  child: const Text('删除'),
                ),
              ],
            );
          },
        );
      },
    );
  }

  Future<bool?> _showUnvalidatedEmptyPhotoDeleteDialog(
    int unvalidatedEmptyPhotoCount,
  ) {
    return showDialog<bool>(
      context: context,
      builder: (context) {
        final scheme = Theme.of(context).colorScheme;
        return AlertDialog(
          insetPadding: const EdgeInsets.all(16),
          title: NeriDialogTitle(
            icon: Icons.delete_forever_rounded,
            title: '删除未校验的空照片？',
            danger: true,
          ),
          content: SizedBox(
            width: 420,
            child: Text(
              '其中有 $unvalidatedEmptyPhotoCount 张空照片尚未人工校验。'
              '是否仍在导出表格成功后删除这些源照片？此操作无法撤销。',
            ),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(context).pop(),
              child: const Text('取消'),
            ),
            TextButton(
              onPressed: () => Navigator.of(context).pop(false),
              child: const Text('不删除'),
            ),
            FilledButton(
              style: FilledButton.styleFrom(
                minimumSize: const Size(48, 48),
                padding: const EdgeInsets.symmetric(
                  horizontal: 20,
                  vertical: 10,
                ),
                backgroundColor: scheme.error,
                foregroundColor: scheme.onError,
              ),
              onPressed: () => Navigator.of(context).pop(true),
              child: const Text('删除'),
            ),
          ],
        );
      },
    );
  }

  Future<_ExportScopeChoice?> _resolveExportScope() {
    final current = widget.inputPath;
    final root = widget.rootInputPath;
    final normalizedRoot = root
        .replaceAll('\\', '/')
        .replaceAll(RegExp(r'/+$'), '')
        .toLowerCase();
    final normalizedCurrent = current
        .replaceAll('\\', '/')
        .replaceAll(RegExp(r'/+$'), '')
        .toLowerCase();
    if (root.isEmpty || !normalizedCurrent.startsWith('$normalizedRoot/')) {
      return Future.value(
        _ExportScopeChoice(inputPath: current, perDirectory: false),
      );
    }
    return showDialog<_ExportScopeChoice>(
      context: context,
      builder: (context) => AlertDialog(
        insetPadding: const EdgeInsets.all(16),
        title: NeriDialogTitle(
          icon: Icons.drive_folder_upload_rounded,
          title: '选择导出范围',
        ),
        content: const SizedBox(
          width: 420,
          child: Text('当前选中的是子文件夹。仅导出当前子文件夹，还是为总文件夹中每个含媒体的目录分别生成表格？'),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(context).pop(),
            child: const Text('取消'),
          ),
          FilledButton(
            onPressed: () => Navigator.of(
              context,
            ).pop(_ExportScopeChoice(inputPath: current, perDirectory: false)),
            child: const Text('仅导出当前子文件夹'),
          ),
          TextButton(
            onPressed: () => Navigator.of(
              context,
            ).pop(_ExportScopeChoice(inputPath: root, perDirectory: true)),
            child: const Text('导出全部目录'),
          ),
        ],
      ),
    );
  }

  Future<String?> _resolveExportFormat() async {
    final mode = normalizeExportFormatMode(widget.exportFormatMode);
    if (mode != 'ask') return mode;
    var remember = false;
    final choice = await showDialog<_ExportFormatChoice>(
      context: context,
      builder: (context) => StatefulBuilder(
        builder: (context, setDialogState) => AlertDialog(
          insetPadding: const EdgeInsets.all(16),
          title: NeriDialogTitle(
            icon: Icons.table_chart_rounded,
            title: '选择导出格式',
          ),
          content: SizedBox(width: 420, child: const Text('请选择校验表格的导出格式。')),
          actionsPadding: const EdgeInsets.fromLTRB(16, 0, 16, 12),
          actions: [
            Row(
              children: [
                InkWell(
                  onTap: () => setDialogState(() => remember = !remember),
                  borderRadius: BorderRadius.circular(6),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Checkbox(
                        value: remember,
                        materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
                        visualDensity: VisualDensity.compact,
                        onChanged: (value) =>
                            setDialogState(() => remember = value ?? false),
                      ),
                      const SizedBox(width: 4),
                      const Text('不再询问'),
                    ],
                  ),
                ),
                const Spacer(),
                TextButton(
                  onPressed: () => Navigator.of(context).pop(),
                  child: const Text('取消'),
                ),
                TextButton(
                  onPressed: () => Navigator.of(context).pop(
                    _ExportFormatChoice(format: 'excel', remember: remember),
                  ),
                  child: const Text('Excel'),
                ),
                FilledButton(
                  onPressed: () => Navigator.of(
                    context,
                  ).pop(_ExportFormatChoice(format: 'csv', remember: remember)),
                  child: const Text('CSV'),
                ),
              ],
            ),
          ],
        ),
      ),
    );
    if (choice == null) return null;
    if (choice.remember) {
      try {
        await widget.onExportFormatModeChanged(choice.format);
      } catch (error) {
        if (mounted) _showSnackBar('保存导出格式偏好失败：$error');
      }
    }
    return choice.format;
  }

  Future<void> _exportData() async {
    if (_exporting) return;
    final initialPath = widget.inputPath;
    _setState(() => _exporting = true);
    try {
      final scope = await _resolveExportScope();
      if (!mounted || scope == null || widget.inputPath != initialPath) {
        return;
      }
      final fileFormat = await _resolveExportFormat();
      if (!mounted || fileFormat == null || widget.inputPath != initialPath) {
        return;
      }
      final exportItems = scope.perDirectory ? widget.rootItems : widget.items;
      final deleteEmptyPhotos = await _resolveEmptyPhotoDelete(exportItems);
      if (!mounted ||
          deleteEmptyPhotos == null ||
          widget.inputPath != initialPath) {
        return;
      }
      final exportFavoritePhotos = await _resolveFavoritePhotoExport(
        exportItems,
      );
      if (!mounted ||
          exportFavoritePhotos == null ||
          widget.inputPath != initialPath) {
        return;
      }
      final confidenceSettings = Map<String, double>.from(
        _savedConfidenceSettings,
      );
      confidenceSettings.putIfAbsent(
        SpeciesValidationScreenState._globalSpecies,
        () => 0.25,
      );
      final favoritePhotoPaths = exportFavoritePhotos
          ? _favoriteMediaItemsForExport(
              exportItems,
            ).map((item) => item.path).toList()
          : const <String>[];
      final emptyPhotoPaths = deleteEmptyPhotos
          ? _emptyImageItemsForExport(
              exportItems,
            ).map((item) => item.path).toList()
          : const <String>[];
      final result = await widget.apiClient.exportValidationData(
        inputPath: scope.inputPath,
        fileFormat: fileFormat,
        perDirectory: scope.perDirectory,
        columnsToExport: widget.exportColumns.isEmpty
            ? validationExportColumns
            : widget.exportColumns,
        confidenceSettings: confidenceSettings,
        minFrameRatio: _minFrameRatio,
        exportFavoritePhotos: exportFavoritePhotos,
        favoritePhotoPaths: favoritePhotoPaths,
        deleteEmptyPhotos: deleteEmptyPhotos,
        emptyPhotoPaths: emptyPhotoPaths,
      );
      if (!mounted) return;
      final outputPaths = result.outputPaths.isEmpty
          ? [result.outputPath]
          : result.outputPaths;
      final batch = outputPaths.length > 1;
      final favoriteMessage =
          result.favoriteExportedCount > 0 &&
              (result.favoriteOutputDir?.isNotEmpty ?? false)
          ? batch
                ? '\n已同步导出 ${result.favoriteExportedCount} 个收藏媒体文件到对应表格目录'
                : '\n已同步导出 ${result.favoriteExportedCount} 个收藏媒体文件到 ${result.favoriteOutputDir}'
          : '';
      final deleteMessage = result.deletedEmptyPhotoCount > 0
          ? '\n已删除 ${result.deletedEmptyPhotoCount} 张空照片'
          : '';
      final deleteFailedMessage = result.emptyPhotoDeleteFailedCount > 0
          ? '\n${result.emptyPhotoDeleteFailedCount} 张空照片删除失败'
          : '';
      if (result.deletedEmptyPhotoCount > 0) {
        try {
          await widget.onRefresh();
        } catch (_) {
          // 目录监听和下次进入页面仍会重新扫描，导出结果不受刷新失败影响。
        }
      }
      if (!mounted) return;
      final summary = batch
          ? '已生成 ${outputPaths.length} 份表格，共 ${result.exportedCount} 条记录，保存在各媒体目录'
          : '已导出 ${result.exportedCount} 条记录到 ${result.outputPath}';
      final excluded = result.excludedBoxCount > 0
          ? '\n已自动排除 ${result.excludedBoxCount} 个固定误检框，涉及 ${result.excludedFileCount} 个文件'
          : '';
      _showSnackBar(
        '$summary$excluded$favoriteMessage$deleteMessage$deleteFailedMessage',
        actionLabel: '打开',
        onAction: () =>
            widget.onOpenExternal(batch ? scope.inputPath : result.outputPath),
      );
    } catch (error) {
      if (!mounted) return;
      _showSnackBar('导出失败：$error');
    } finally {
      if (mounted) _setState(() => _exporting = false);
    }
  }

  List<_ValidationFileRow> _visibleRows(List<_SpeciesBucket> buckets) {
    if (_selectedBucketKey == null) return const [];
    final bucket = _selectedBucketFrom(buckets);
    if (identical(_visibleRowsBucketIdentity, bucket) &&
        _visibleRowsRevision == _validationRowsRevision &&
        _visibleRowsCollapsedGroups == _useCollapsedGroups) {
      return _visibleRowsCache;
    }
    final rows = <_ValidationFileRow>[];
    final visibleItems = <DetectionItem>[];
    final rowIndexByPath = <String, int>{};
    final groupHeaderIndexBySignature = <String, int>{};
    var visibleGroupIndex = 0;

    for (var index = 0; index < bucket.groups.length; index++) {
      final group = bucket.groups[index];
      if (group.items.isEmpty) continue;

      final signature = _groupSignature(group);
      final globalGroupIndex = _globalGroupIndexForSignature(
        signature,
        fallback: index,
      );
      final expanded = _expandedGroupSignatures.contains(signature);
      final isGroup = _useCollapsedGroups && group.items.length > 1;

      if (isGroup) {
        final representative = _preferredGroupItem(group);
        groupHeaderIndexBySignature.putIfAbsent(signature, () => rows.length);
        rows.add(
          _ValidationFileRow(
            item: representative,
            isGroupHeader: true,
            groupExpanded: expanded,
            group: group,
            groupIndex: globalGroupIndex,
            visibleGroupIndex: visibleGroupIndex,
          ),
        );

        if (expanded) {
          for (final item in group.items) {
            rowIndexByPath[item.path] = rows.length;
            rows.add(
              _ValidationFileRow(
                item: item,
                isGroupHeader: false,
                groupExpanded: true,
                group: group,
                groupIndex: globalGroupIndex,
                visibleGroupIndex: visibleGroupIndex,
              ),
            );
            visibleItems.add(item);
          }
        } else {
          visibleItems.add(representative);
        }
      } else {
        for (final item in group.items) {
          rowIndexByPath[item.path] = rows.length;
          rows.add(
            _ValidationFileRow(
              item: item,
              isGroupHeader: false,
              groupExpanded: false,
              group: group,
              groupIndex: globalGroupIndex,
              visibleGroupIndex: visibleGroupIndex,
            ),
          );
          visibleItems.add(item);
        }
      }
      visibleGroupIndex++;
    }
    _visibleRowsBucketIdentity = bucket;
    _visibleRowsRevision = _validationRowsRevision;
    _visibleRowsCollapsedGroups = _useCollapsedGroups;
    _visibleRowsCache = rows;
    _visibleItemsCache = visibleItems;
    _visibleRowIndexByPath = rowIndexByPath;
    _visibleGroupHeaderIndexBySignature = groupHeaderIndexBySignature;
    return rows;
  }

  List<DetectionItem> _itemsFromRows(List<_ValidationFileRow> rows) {
    if (identical(rows, _visibleRowsCache)) return _visibleItemsCache;
    final items = <DetectionItem>[];
    for (final row in rows) {
      if (row.isGroupHeader) {
        if (!row.groupExpanded) {
          items.add(row.item);
        }
      } else {
        items.add(row.item);
      }
    }
    return items;
  }

  int _selectedPhotoRowIndex(List<_ValidationFileRow> rows) {
    final selectedPath = _selectedPath;
    if (selectedPath != null) {
      if (identical(rows, _visibleRowsCache)) {
        final itemIndex = _visibleRowIndexByPath[selectedPath];
        if (itemIndex != null) return itemIndex;
        final signature =
            _bucketCacheGroupByPath[selectedPath]?.signature ?? '';
        final headerIndex = _visibleGroupHeaderIndexBySignature[signature];
        if (headerIndex != null) return headerIndex;
      }
      final itemIndex = rows.indexWhere(
        (row) => !row.isGroupHeader && row.item.path == selectedPath,
      );
      if (itemIndex >= 0) return itemIndex;

      final selectedGroupSignature = _groupSignatureForPath(selectedPath);
      final headerIndex = rows.indexWhere(
        (row) =>
            row.isGroupHeader && row.group.signature == selectedGroupSignature,
      );
      if (headerIndex >= 0) return headerIndex;
    }
    return rows.indexWhere(_isRowSelected);
  }

  bool _hasVisibleSelection(List<_ValidationFileRow> rows) {
    if (identical(rows, _visibleRowsCache)) {
      if (_selectedPath != null) {
        if (_visibleRowIndexByPath.containsKey(_selectedPath)) return true;
        final signature =
            _bucketCacheGroupByPath[_selectedPath!]?.signature ?? '';
        if (_visibleGroupHeaderIndexBySignature.containsKey(signature)) {
          return true;
        }
      }
      for (final signature in _selectedPaths.selectedGroupSignatures) {
        if (_visibleGroupHeaderIndexBySignature.containsKey(signature)) {
          return true;
        }
      }
      return _selectedPaths.any(_visibleRowIndexByPath.containsKey);
    }
    return rows.any(_isRowSelected);
  }

  void _applyRowSelection(_ValidationFileRow row) {
    _selectedPath = row.item.path;
    _selectedPaths
      ..clear()
      ..add(row.item.path);
    _selectionAnchorPath = row.item.path;
    _setSelectedGroupFromRow(row);
  }

  DetectionItem _selectedItemFromRows(List<_ValidationFileRow> rows) {
    if (rows.isEmpty) {
      if (widget.items.isEmpty) {
        throw StateError('No validation item is available.');
      }
      return widget.items.first;
    }
    if (_selectedPath != null) {
      final selectedItem = _itemByPath(_selectedPath!);
      if (selectedItem != null) return selectedItem;
    }
    for (final row in rows) {
      if (!row.isGroupHeader && _isRowSelected(row)) {
        return row.item;
      }
    }
    for (final row in rows) {
      if (_isRowSelected(row)) {
        return row.item;
      }
    }
    return rows.first.item;
  }

  DetectionItem? _itemByPath(String path) {
    return _bucketCacheItemByPath[path];
  }

  bool _isRowSelected(_ValidationFileRow row) {
    if (row.isGroupHeader) {
      final groupHasActivePath =
          _selectedPath != null &&
          _bucketCacheGroupByPath[_selectedPath!]?.signature ==
              row.group.signature;
      final groupHasSelectedPath = _selectedPaths.hasSelectedGroup(
        row.group.signature,
      );
      if (!row.groupExpanded) {
        return groupHasActivePath || groupHasSelectedPath;
      }
      return _selectedGroupSignature == row.group.signature ||
          groupHasActivePath ||
          groupHasSelectedPath;
    }
    return row.item.path == _selectedPath ||
        _selectedPaths.contains(row.item.path);
  }
}
