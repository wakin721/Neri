part of 'species_validation_screen.dart';

extension _SpeciesValidationLayout on SpeciesValidationScreenState {
  Widget _buildReviewSearchCard(ThemeData theme) {
    final job = _reviewSearchJob;
    final rawProgress = job?.progress ?? 0.0;
    final progress = rawProgress.isFinite
        ? rawProgress.clamp(0.0, 1.0).toDouble()
        : 0.0;
    final completed = job?.completed ?? 0;
    final total = job?.total ?? 0;
    final rawPhase = job?.phase.trim() ?? '';
    final phase = rawPhase.isEmpty ? '正在准备同机位相似框…' : rawPhase;
    final percent = (progress * 100).round();
    final canShowPhotos =
        job != null &&
        job.state == 'running' &&
        job.photosReady &&
        job.photoCount > 0;

    return ConstrainedBox(
      constraints: const BoxConstraints(maxWidth: 440),
      child: Card(
        key: const ValueKey('fp-review-progress'),
        margin: const EdgeInsets.all(24),
        child: Padding(
          padding: const EdgeInsets.all(20),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Row(
                children: [
                  Expanded(
                    child: Text(
                      phase,
                      style: theme.textTheme.titleSmall,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                  const SizedBox(width: 12),
                  Text('$percent%', style: theme.textTheme.titleSmall),
                ],
              ),
              const SizedBox(height: 12),
              LinearProgressIndicator(
                key: const ValueKey('fp-review-progress-bar'),
                value: progress,
                minHeight: 7,
              ),
              const SizedBox(height: 10),
              Row(
                children: [
                  Expanded(
                    child: Text(
                      '已检查 $completed/$total',
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: theme.colorScheme.onSurfaceVariant,
                      ),
                    ),
                  ),
                  if (canShowPhotos) ...[
                    Tooltip(
                      message: '已有 ${job.photoCount} 个照片框达到相似条件，停止等待视频',
                      child: OutlinedButton(
                        key: const ValueKey('fp-review-photos-first'),
                        onPressed: _reviewSearchPhotosRequested
                            ? null
                            : () => unawaited(_prioritizeReviewSearchPhotos()),
                        child: const Text('先看照片'),
                      ),
                    ),
                    const SizedBox(width: 8),
                  ],
                  TextButton(
                    key: const ValueKey('fp-review-cancel'),
                    onPressed: _cancelReviewSearch,
                    child: const Text('取消'),
                  ),
                ],
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildReadyContent(BuildContext context) {
    if (_preparationError != null) {
      return Center(
        child: FilledButton.tonal(
          onPressed: () => _setState(_startPreparation),
          child: const Text('目录加载失败，点击重试'),
        ),
      );
    }
    if (widget.inputPath.isEmpty) {
      return const WorkspaceEmptyState(
        icon: Icons.fact_check_outlined,
        message: '请先在开始界面设置输入文件夹。',
      );
    }
    if (widget.items.isEmpty) {
      return WorkspaceEmptyState(
        icon: Icons.fact_check_outlined,
        loading: widget.loading,
        message: widget.loading ? '正在读取待校验图像…' : '暂无待校验图像。',
        onRefresh: widget.onRefresh,
      );
    }

    final buckets = _currentBuckets();
    if (buckets.isEmpty &&
        (widget.groupView.status != GroupValidationStatus.all ||
            !widget.groupView.targets.isEmpty)) {
      return Center(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            const Icon(Icons.filter_list_off_rounded, size: 32),
            const SizedBox(height: 12),
            Text(
              widget.groupView.targets.isEmpty
                  ? '没有符合「${widget.groupView.status.label}」的物种分组'
                  : '没有符合当前筛选条件的物种分组',
            ),
            const SizedBox(height: 12),
            Wrap(
              spacing: 8,
              children: [
                if (_markHistory.isNotEmpty)
                  TextButton.icon(
                    icon: const Icon(Icons.undo_rounded),
                    onPressed: _marking ? null : _undoRecentMarks,
                    label: Text(_undoTooltip),
                  ),
                if (widget.onShowAllGroups != null)
                  FilledButton.tonal(
                    onPressed: widget.onShowAllGroups,
                    child: const Text('显示全部分组'),
                  ),
              ],
            ),
          ],
        ),
      );
    }
    if (buckets.isEmpty) {
      _selectedBucketKey = null;
    } else {
      final currentBucketIndex = _selectedBucketKey == null
          ? -1
          : buckets.indexWhere((bucket) => bucket.key == _selectedBucketKey);
      final bucketMissing = currentBucketIndex < 0;
      final selectedPathMissingFromBucket =
          bucketMissing ||
          _selectedPath == null ||
          !buckets[currentBucketIndex].items.any(
            (item) => item.path == _selectedPath,
          );
      if (bucketMissing || selectedPathMissingFromBucket) {
        final previousSelectedPath = _selectedPath;
        _reconcileBucketAndSelection(buckets: buckets);
        if (_selectedPath != null && _selectedPath != previousSelectedPath) {
          final nextSelected = _itemByPath(_selectedPath!);
          if (nextSelected != null) {
            _resetPendingMark();
            unawaited(widget.onLoadMetadata(nextSelected));
          }
        }
      }
    }
    final visibleRows = _visibleRows(buckets);
    if (visibleRows.isNotEmpty && !_hasVisibleSelection(visibleRows)) {
      _applyRowSelection(visibleRows.first);
      unawaited(widget.onLoadMetadata(visibleRows.first.item));
    } else if (_selectedPath != null && _selectedPaths.isEmpty) {
      _selectedPaths.add(_selectedPath!);
      _selectionAnchorPath = _selectedPath;
      _setSelectedGroupFromPath(_selectedPath, buckets: buckets);
    }
    final selectedItem = _selectedItemFromRows(visibleRows);
    if (!(_scoreFocus?.matches(selectedItem) ?? false)) _scoreFocus = null;

    return Theme(
      data: Theme.of(context).copyWith(
        menuTheme: MenuThemeData(
          style: MenuStyle(
            shape: WidgetStatePropertyAll(
              RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
            ),
          ),
        ),
      ),
      child: Focus(
        autofocus: true,
        onFocusChange: (hasFocus) {
          if (!hasFocus) _selectionModifiers.clear();
        },
        onKeyEvent: (node, event) => _handleKeyEvent(event),
        child: Padding(
          padding: const EdgeInsets.all(previewPagePadding),
          child: LayoutBuilder(
            builder: (context, constraints) {
              if (constraints.maxWidth < 980) {
                return _buildNarrowLayout(buckets, visibleRows, selectedItem);
              }
              final workspace = _buildWideLayout(
                constraints.maxWidth,
                buckets,
                visibleRows,
                selectedItem,
              );
              final scale = MediaQuery.textScalerOf(context).scale(14) / 14;
              final minHeight = 360.0 + 100 * (scale - 1).clamp(0.0, 3.0);
              if (constraints.maxHeight >= minHeight) return workspace;
              return RoundedScrollViewport.singleChild(
                radius: 20,
                primary: false,
                child: SizedBox(height: minHeight, child: workspace),
              );
            },
          ),
        ),
      ),
    );
  }

  KeyEventResult _handleKeyEvent(KeyEvent event) {
    if (_interactionBlocked) return KeyEventResult.handled;
    if (event is KeyUpEvent) {
      if (_selectionModifiers.release(event.logicalKey)) {
        return KeyEventResult.ignored;
      }
    } else if (event is KeyDownEvent || event is KeyRepeatEvent) {
      if (_selectionModifiers.press(event.logicalKey)) {
        return KeyEventResult.ignored;
      }
    }
    if (event is! KeyDownEvent && event is! KeyRepeatEvent) {
      return KeyEventResult.ignored;
    }
    if (event.logicalKey == LogicalKeyboardKey.arrowUp) {
      _moveSelectedPhoto(-1);
      return KeyEventResult.handled;
    }
    if (event.logicalKey == LogicalKeyboardKey.arrowDown) {
      _moveSelectedPhoto(1);
      return KeyEventResult.handled;
    }
    return KeyEventResult.ignored;
  }

  void _moveSelectedPhoto(int delta) {
    final visibleItems = _visibleItems(_currentBuckets());
    if (visibleItems.isEmpty) return;
    final currentIndex = visibleItems.indexWhere(
      (item) => item.path == _selectedPath,
    );
    final nextIndex = (currentIndex < 0 ? 0 : currentIndex + delta)
        .clamp(0, visibleItems.length - 1)
        .toInt();
    final nextItem = visibleItems[nextIndex];
    if (nextItem.path == _selectedPath) return;
    _setState(() {
      _activeList = _ValidationListFocus.photos;
      _selectedPath = nextItem.path;
      _selectedPaths
        ..clear()
        ..add(nextItem.path);
      _selectionAnchorPath = nextItem.path;
      _setSelectedGroupFromItem(nextItem);
      _resetPendingMark();
    });
    unawaited(widget.onLoadMetadata(nextItem));
  }

  Widget _buildWideLayout(
    double availableWidth,
    List<_SpeciesBucket> buckets,
    List<_ValidationFileRow> visibleRows,
    DetectionItem selectedItem,
  ) {
    final visibleBoxes = _filteredBoxes(selectedItem);
    final listWidth = previewLeadingPaneWidth(availableWidth);
    return Row(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        SizedBox(
          width: listWidth,
          child: _buildLeftLists(buckets, visibleRows),
        ),
        const SizedBox(width: previewWorkspaceDividerWidth),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Expanded(child: _buildImagePanel(selectedItem, visibleBoxes)),
              const SizedBox(height: 10),
              _buildResultPanel(selectedItem, visibleBoxes),
            ],
          ),
        ),
        const SizedBox(width: 16),
        SizedBox(
          width: QuickMarkPanel.width,
          child: _buildRightActions(selectedItem),
        ),
      ],
    );
  }

  Widget _buildNarrowLayout(
    List<_SpeciesBucket> buckets,
    List<_ValidationFileRow> visibleRows,
    DetectionItem selectedItem,
  ) {
    final visibleBoxes = _filteredBoxes(selectedItem);
    final list = ListView(
      children: [
        SizedBox(
          height: 330,
          child: _buildImagePanel(selectedItem, visibleBoxes),
        ),
        const SizedBox(height: 10),
        LayoutBuilder(
          builder: (context, constraints) {
            final lists = _buildLeftLists(buckets, visibleRows);
            final marks = SizedBox(
              width: QuickMarkPanel.width,
              child: _buildRightActions(selectedItem),
            );
            if (constraints.maxWidth >= QuickMarkPanel.width + 300) {
              return SizedBox(
                height: 584,
                child: Row(
                  children: [
                    Expanded(child: lists),
                    const SizedBox(width: 12),
                    marks,
                  ],
                ),
              );
            }
            return Column(
              children: [
                SizedBox(height: 260, child: lists),
                const SizedBox(height: 10),
                SizedBox(height: 390, child: marks),
              ],
            );
          },
        ),
        const SizedBox(height: 10),
        _buildResultPanel(selectedItem, visibleBoxes),
      ],
    );
    return RoundedScrollViewport(radius: 20, child: list);
  }

  Widget _buildLeftLists(
    List<_SpeciesBucket> buckets,
    List<_ValidationFileRow> visibleRows,
  ) {
    final colorScheme = Theme.of(context).colorScheme;
    final selectedBucketIndex = buckets.indexWhere(
      (bucket) => bucket.key == _selectedBucketKey,
    );
    final selectedPhotoIndex = _selectedPhotoRowIndex(visibleRows);
    final selectedGroupSignatures = _computeSelectedGroupSignatures();
    final speciesRatio = switch (_activeList) {
      _ValidationListFocus.species => 0.66,
      _ValidationListFocus.photos => 0.34,
      null => 0.5,
    };

    final visibleItems = _itemsFromRows(visibleRows);

    return LayoutBuilder(
      builder: (context, constraints) {
        const gap = 10.0;
        final usableHeight = (constraints.maxHeight - gap).clamp(
          0.0,
          double.infinity,
        );
        return TweenAnimationBuilder<double>(
          tween: Tween<double>(end: speciesRatio),
          duration: MediaQuery.disableAnimationsOf(context)
              ? Duration.zero
              : const Duration(milliseconds: 240),
          curve: Curves.easeInOutCubic,
          builder: (context, ratio, _) {
            return Column(
              children: [
                SizedBox(
                  height: usableHeight * ratio,
                  child: RepaintBoundary(
                    child: SelectableListCard<_SpeciesBucket>(
                      key: const ValueKey('validation-species-list'),
                      items: buckets,
                      selectedIndex: selectedBucketIndex,
                      padding: const EdgeInsets.symmetric(vertical: 6),
                      menuChildrenBuilder: (context, index, bucket) {
                        final choices = _bucketClusterChoices(bucket);
                        if (choices.isEmpty) {
                          return const <Widget>[
                            MenuItemButton(
                              onPressed: null,
                              child: Text('当前分组没有可批量标注的簇'),
                            ),
                          ];
                        }
                        final enabled = !_marking && !_interactionBlocked;
                        return <Widget>[
                          for (final choice in choices)
                            MenuItemButton(
                              leadingIcon: const Icon(Icons.fact_check_rounded),
                              onPressed: enabled
                                  ? () => unawaited(
                                      _reviewClusterBatch(choice.$2),
                                    )
                                  : null,
                              child: Text(
                                choices.length == 1
                                    ? '按簇批量标注（簇${choice.$1}）'
                                    : '批量标注簇${choice.$1}',
                              ),
                            ),
                        ];
                      },
                      // 使用 Icon 区分已校验和未校验状态
                      leadingBuilder: (bucket) {
                        final selected = bucket.key == _selectedBucketKey;
                        final IconData icon;
                        final Color color;
                        final String semanticLabel;
                        if (bucket.isAnnotationConflict) {
                          icon = Icons.error_outline_rounded;
                          color = colorScheme.error;
                          semanticLabel = '标注冲突';
                        } else if (bucket.isAnnotationRisk) {
                          icon = Icons.report_problem_rounded;
                          color = Colors.deepOrange;
                          semanticLabel = '标注风险';
                        } else if (bucket.isFalsePositive) {
                          icon = Icons.warning_amber_rounded;
                          color = Colors.deepOrange;
                          semanticLabel = '疑似误检';
                        } else if (bucket.isValidated) {
                          icon = Icons.check_circle_rounded;
                          color = selected
                              ? colorScheme.onSecondaryContainer
                              : colorScheme.primary;
                          semanticLabel = '已校验';
                        } else {
                          icon = Icons.pending_actions_rounded;
                          color = selected
                              ? colorScheme.onSecondaryContainer
                              : colorScheme.onSurfaceVariant;
                          semanticLabel = '待校验';
                        }
                        return Tooltip(
                          message: bucket.clusterId == null
                              ? bucket.species
                              : '${bucket.species}\n${bucket.clusterId}',
                          child: Icon(
                            icon,
                            semanticLabel: semanticLabel,
                            color: color,
                          ),
                        );
                      },
                      titleBuilder: (bucket) => bucket.species,
                      subtitleBuilder: (bucket) => widget.autoGroup
                          ? '${bucket.groups.length} 组 / ${bucket.items.length} 个文件'
                          : '${bucket.items.length} 个文件',
                      trailingBuilder: (bucket) {
                        if (bucket.key != _selectedBucketKey) return null;
                        if (bucket.clusterNumber != null &&
                            bucket.key.contains('hdbscan::')) {
                          final targets = _reviewTargets(bucket);
                          final keys = targets.keys.toList()
                            ..sort(
                              (a, b) => a.$1 != b.$1
                                  ? a.$1.compareTo(b.$1)
                                  : a.$2.compareTo(b.$2),
                            );
                          final enabled = !_marking && !_interactionBlocked;
                          void review((int, String) key) => _reviewPartZoom(
                            key.$2,
                            targets[key]!.values.toList(),
                          );
                          final batchButton = _buildClusterBatchReviewButton(
                            _bucketClusterChoices(bucket),
                            enabled: enabled,
                          );
                          if (keys.length > 1) {
                            final legacy = PopupMenuButton<(int, String)>(
                              tooltip: '按簇审核',
                              icon: const Icon(Icons.fact_check_outlined),
                              enabled: enabled,
                              onSelected: review,
                              itemBuilder: (_) => [
                                for (final key in keys)
                                  PopupMenuItem(
                                    value: key,
                                    child: Text('审核簇${key.$1}'),
                                  ),
                              ],
                            );
                            return Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                legacy,
                                if (batchButton != null) batchButton,
                              ],
                            );
                          }
                          if (keys.isNotEmpty) {
                            final legacy = IconButton(
                              tooltip: '按簇审核',
                              icon: const Icon(Icons.fact_check_outlined),
                              onPressed: enabled
                                  ? () => review(keys.single)
                                  : null,
                            );
                            return Row(
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                legacy,
                                if (batchButton != null) batchButton,
                              ],
                            );
                          }
                          if (batchButton != null) return batchButton;
                        }
                        if (bucket.clusterId != null &&
                            !bucket.key.contains('hdbscan::')) {
                          final legacy = IconButton(
                            tooltip: '确认簇物种并学习',
                            icon: const Icon(Icons.school_outlined),
                            onPressed:
                                _marking ||
                                    _interactionBlocked ||
                                    (widget.classificationModelPath
                                            ?.trim()
                                            .isEmpty ??
                                        true)
                                ? null
                                : () => _confirmClusterSpecies(bucket),
                          );
                          final batchButton = _buildClusterBatchReviewButton(
                            _bucketClusterChoices(bucket),
                            enabled: !_marking && !_interactionBlocked,
                          );
                          return Row(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              legacy,
                              if (batchButton != null) batchButton,
                            ],
                          );
                        }
                        if (bucket.isAnnotationConflict ||
                            bucket.isAnnotationRisk) {
                          return Icon(
                            bucket.isAnnotationConflict
                                ? Icons.error_outline_rounded
                                : Icons.report_problem_rounded,
                            color: bucket.isAnnotationConflict
                                ? colorScheme.error
                                : Colors.deepOrange,
                            size: 20,
                          );
                        }
                        return Icon(
                          Icons.check_circle_rounded,
                          key: const ValueKey('selected-bucket-selection-mark'),
                          color: colorScheme.primary,
                          size: 20,
                        );
                      },
                      onSelected: (index, bucket) {
                        if (_selectedBucketKey == bucket.key) {
                          _setState(
                            () => _activeList = _ValidationListFocus.species,
                          );
                          return;
                        }
                        final first = bucket.isAnnotationReview
                            ? bucket.items.firstWhere(
                                (item) =>
                                    annotationReviewFor(item)?.kindValue ==
                                    bucket.annotationReviewKind,
                                orElse: () => bucket.items.first,
                              )
                            : bucket.isFalsePositive
                            ? bucket.items.firstWhere(
                                (item) => item.detectionBoxes.any(
                                  (box) =>
                                      box.isSuspect &&
                                      bucket.key.endsWith(
                                        _reviewKey(item, box),
                                      ),
                                ),
                                orElse: () => bucket.items.first,
                              )
                            : bucket.items.first;
                        _setState(() {
                          _activeList = _ValidationListFocus.species;
                          _selectedBucketKey = bucket.key;
                          _selectedObservationId = null;
                          _selectedPath = first.path;
                          _selectedPaths
                            ..clear()
                            ..add(first.path);
                          _selectionAnchorPath = first.path;
                          _setSelectedGroupFromPath(
                            first.path,
                            buckets: buckets,
                          );
                          _resetPendingMark();
                        });
                        unawaited(widget.onLoadMetadata(first));
                      },
                    ),
                  ),
                ),
                const SizedBox(height: gap),
                SizedBox(
                  height: usableHeight * (1 - ratio),
                  child: SelectableListCard<_ValidationFileRow>(
                    key: ValueKey(_selectedBucketKey),
                    items: visibleRows,
                    selectedIndex: selectedPhotoIndex,
                    isSelected: (_, row) => _isRowSelected(
                      row,
                      selectedGroupSignatures: selectedGroupSignatures,
                    ),
                    padding: const EdgeInsets.symmetric(vertical: 6),
                    leadingBuilder: (row) {
                      final selected = _isRowSelected(
                        row,
                        selectedGroupSignatures: selectedGroupSignatures,
                      );
                      return Icon(
                        row.isGroupHeader
                            ? Icons.folder_copy_rounded
                            : _fileIcon(row.item),
                        color: selected
                            ? colorScheme.onSecondaryContainer
                            : colorScheme.onSurfaceVariant,
                      );
                    },
                    titleBuilder: (row) {
                      if (row.isGroupHeader) {
                        return _groupHeaderTitle(row);
                      }
                      return row.item.filename;
                    },
                    subtitleBuilder: (row) {
                      if (row.isGroupHeader) {
                        return _groupHeaderSubtitle(row);
                      }
                      return _fileListSubtitle(row);
                    },
                    tileColorBuilder: (index, row) {
                      if (!widget.autoGroup) return null;
                      if (row.visibleGroupIndex.isEven) return null;
                      return colorScheme.surfaceContainerHighest.withValues(
                        alpha: 0.42,
                      );
                    },
                    trailingBuilder: (row) {
                      final selected = _isRowSelected(
                        row,
                        selectedGroupSignatures: selectedGroupSignatures,
                      );
                      final hasError = row.isGroupHeader
                          ? row.group.items.any(
                              (candidate) => candidate.error != null,
                            )
                          : row.item.error != null;
                      final showDownArrow =
                          row.isGroupHeader && !row.groupExpanded && !selected;
                      final showUpArrow =
                          row.isGroupHeader && row.groupExpanded;
                      final showSelectedCheck =
                          selected && !(row.isGroupHeader && row.groupExpanded);

                      Widget groupToggleButton({
                        required IconData icon,
                        required Color color,
                        required String tooltip,
                      }) {
                        return IconButton(
                          tooltip: tooltip,
                          visualDensity: VisualDensity.standard,
                          constraints: const BoxConstraints.tightFor(
                            width: 48,
                            height: 48,
                          ),
                          padding: EdgeInsets.zero,
                          onPressed: () => _toggleGroupExpansionForRow(row),
                          icon: Icon(icon, size: 20, color: color),
                        );
                      }

                      if (showUpArrow) {
                        return groupToggleButton(
                          icon: Icons.expand_less_rounded,
                          color: colorScheme.onSurfaceVariant,
                          tooltip: '折叠分组',
                        );
                      }

                      if (!selected &&
                          !hasError &&
                          !showDownArrow &&
                          !showSelectedCheck) {
                        return null;
                      }
                      return Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          if (hasError)
                            Icon(
                              Icons.error_outline_rounded,
                              semanticLabel: '错误',
                              color: colorScheme.error,
                              size: 20,
                            ),
                          if (showDownArrow) ...[
                            if (hasError) const SizedBox(width: 6),
                            groupToggleButton(
                              icon: Icons.expand_more_rounded,
                              color: colorScheme.onSurfaceVariant,
                              tooltip: '展开分组',
                            ),
                          ],
                          if (showSelectedCheck) ...[
                            if (hasError || row.isGroupHeader)
                              const SizedBox(width: 6),
                            row.isGroupHeader
                                ? groupToggleButton(
                                    icon: Icons.check_circle_rounded,
                                    color: colorScheme.onSecondaryContainer,
                                    tooltip: row.groupExpanded
                                        ? '折叠分组'
                                        : '展开分组',
                                  )
                                : Icon(
                                    Icons.check_circle_rounded,
                                    color: colorScheme.onSecondaryContainer,
                                    size: 20,
                                  ),
                          ],
                        ],
                      );
                    },
                    onSelected: (index, row) {
                      _setState(() => _activeList = _ValidationListFocus.photos);
                      _selectItemWithKeyboard(row.item, visibleItems, row: row);
                    },
                    onMenuOpening: (index, row) {
                      _prepareBatchContextMenu(row);
                    },
                    menuChildrenBuilder: (context, index, row) {
                      return _buildBatchMenuChildren(row, visibleItems);
                    },
                    onLongPress: (index, row) {
                      _toggleItemSelection(row.item, row: row);
                    },
                  ),
                ),
              ],
            );
          },
        );
      },
    );
  }

  Widget _buildImagePanel(
    DetectionItem item,
    List<DetectionBox> visibleBoxes,
  ) => ValueListenableBuilder<int>(
    valueListenable: _boxViewRevision,
    builder: (context, _, child) => _buildBoxViewer(item, visibleBoxes),
  );

  Widget _buildBoxViewer(DetectionItem item, List<DetectionBox> visibleBoxes) {
    final colorScheme = Theme.of(context).colorScheme;
    final target = _scoreFocus?.editTarget;
    // 增加 Card.filled 包装，与 preview_screen.dart 中的图像圆角保持一致
    return Card.filled(
      margin: EdgeInsets.zero,
      color: colorScheme.surfaceContainerLowest,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
      clipBehavior: Clip.antiAlias,
      child: LazyContextMenu(
        anchorId: item.path,
        builder: (context, openMenu) => DetectionMediaViewer(
          item: item,
          scoreFocus: _scoreFocus,
          // Wait for hit testing on a located empty box. Clearing it on
          // pointer-down would remove the target before tap-up or drag.
          onDismissFocus: target == null
              ? () {
                  if (_scoreFocus == null) return;
                  _scoreFocus = null;
                  _boxViewRevision.value++;
                }
              : null,
          visibleBoxes: visibleBoxes,
          showDetections: _showDetections,
          onOpenExternal: () => widget.onOpenExternal(item.path),
          selectedObservationId: _scoreFocus == null
              ? _clusterObservationForItem(item, visibleBoxes)
              : _selectedObservationId,
          onDetectionBoxSelected: (box) {
            final id = box?.observationId;
            final clear = target != null && id != target.observationId;
            if (_selectedObservationId == id && !clear) return;
            _selectedObservationId = id;
            if (clear) _scoreFocus = null;
            _boxViewRevision.value++;
          },
          boxEditing: DetectionBoxEditing(
            canEdit: _canEditBox,
            showMenu: (box, position) {
              if (_marking ||
                  _interactionBlocked ||
                  _selectedPath != item.path) {
                return;
              }
              openMenu(
                position,
                _buildBoxMenuChildren(item, box, visibleBoxes),
              );
            },
            save: (box, bbox) async {
              if (_selectedPath != item.path) return;
              await _submitDinoBoxFeedback(box, 'geometry', bbox: bbox);
            },
          ),
          pauseVideo: _pauseVideoForDialog,
          isFavorite: _isFavoritePhoto(item),
          onToggleFavorite: _isImage(item) || _isVideo(item)
              ? () => unawaited(_toggleFavoritePhoto(item))
              : null,
        ),
      ),
    );
  }
}
