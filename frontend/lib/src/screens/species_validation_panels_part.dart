part of 'species_validation_screen.dart';

extension _SpeciesValidationPanels on SpeciesValidationScreenState {
  Widget _buildDinoFeedbackPanel(
    DetectionBox box,
    List<DetectionBox> visibleBoxes, {
    required bool busy,
    required ValueChanged<String> onFeedback,
    required VoidCallback onEditSpecies,
    bool restoreAvailable = false,
    VoidCallback? onRestore,
  }) {
    double? candidateMetric(Map<String, dynamic> map, String key) {
      final raw = map[key];
      if (raw is num) {
        final val = raw.toDouble();
        return val.isFinite ? val : null;
      }
      if (raw != null) {
        final parsed = double.tryParse(raw.toString());
        if (parsed != null && parsed.isFinite) return parsed;
      }
      return null;
    }

    final title = dinoFeedbackPanelTitle(box, visibleBoxes);
    final observationId = box.observationId?.trim() ?? '';
    final canSubmit = !busy && _canEditBox(box);
    final bboxSummary = box.bbox
        .take(4)
        .map((value) => value.toStringAsFixed(1))
        .join(', ');
    final rejectionInfo = dinoRejectionInfo(box);
    final rawDetConf = rejectionInfo.rawDetConf;
    final boxKnownScore = rejectionInfo.boxScore;
    final boxThreshold = rejectionInfo.boxThreshold;
    final seqKnownScore = rejectionInfo.sequenceScore;
    final seqThreshold = rejectionInfo.sequenceThreshold;
    final withinScore = rejectionInfo.withinScore;
    final ridgeScore = rejectionInfo.ridgeScore;
    final rawRidgeScore = rejectionInfo.rawRidgeScore;
    final primary = primaryDinoCandidate(box);
    final isC1 = primary?['inference_recipe'] == 'dual_evidence_c1';
    final isTgef = rejectionInfo.isTgefSingleGate;
    final compatibility = isTgef
        ? null
        : candidateMetric(primary ?? const {}, 'compatibility_evidence');
    final discrimination =
        rejectionInfo.discriminationEvidence ??
        candidateMetric(primary ?? const {}, 'discrimination_evidence');
    final gateLabel = isC1
        ? 'C1 门控 p×q'
        : (rejectionInfo.isExperimentSingleGate ? '实验事件门控' : '序列门控');
    final support = primary?['photo_track_support'];
    final sources = support is Map && support['files'] is List
        ? (support['files'] as List)
              .map((p) => p.toString().split(RegExp(r'[\\/]')).last)
              .join('、')
        : '';
    final candidateSummary = box.candidates
        .take(3)
        .map((candidate) {
          final name = candidate['name']?.toString().trim() ?? '';
          if (name.isEmpty) return '';
          if (isTgefCandidate(candidate)) {
            String value(String key) =>
                candidateMetric(candidate, key)?.toStringAsFixed(3) ?? '—';
            final checks = [
              if (candidate['screened_accepted'] is bool)
                '分层核验${candidate['screened_accepted'] == true ? '通过' : '未通过'}',
              if (candidate['local_accepted'] is bool)
                '本地核验${candidate['local_accepted'] == true ? '通过' : '未通过'}',
            ];
            return '$name TGEF ${value('known_score')} '
                '(阈值 ${value('threshold')}) · '
                'T ${value('trust_score')} · '
                '近邻 ${value('top3_cosine')} · '
                'q ${value('discrimination_evidence')}'
                '${checks.isEmpty ? '' : ' · ${checks.join(' · ')}'}';
          }
          if (candidate['source'] == 'local_learning' &&
              candidate['assistive_match'] == true) {
            final similarity = candidateMetric(candidate, 'similarity');
            final count = candidate['support_count'];
            final value = similarity == null
                ? ''
                : '，相似度 ${similarity.toStringAsFixed(2)}';
            final support = count is int ? '，$count 条样本' : '';
            return '本地候选 $name$value$support';
          }
          final ridge = candidateMetric(candidate, 'ridge_score');
          if (ridge != null &&
              candidate['conf'] == null &&
              candidate['confidence'] == null &&
              candidate['score'] == null) {
            return '$name ${isC1 || isTgef ? 'logit' : 'Ridge'} ${ridge.toStringAsFixed(3)}';
          }
          final confidence = candidateConfidence(candidate);
          return '$name ${(confidence * 100).toStringAsFixed(1)}%';
        })
        .where((value) => value.isNotEmpty)
        .join(' / ');
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final compactShape = RoundedRectangleBorder(
      borderRadius: BorderRadius.circular(6),
    );
    ButtonStyle feedbackButtonStyle({bool prominent = false}) {
      return OutlinedButton.styleFrom(
        minimumSize: const Size(48, 48),
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
        shape: prominent ? const StadiumBorder() : compactShape,
        backgroundColor: prominent
            ? scheme.primaryContainer
            : Colors.transparent,
        foregroundColor: prominent
            ? scheme.onPrimaryContainer
            : scheme.onSurface,
        disabledBackgroundColor: prominent
            ? scheme.surfaceContainerHighest.withValues(alpha: 0.45)
            : Colors.transparent,
        disabledForegroundColor: scheme.onSurface.withValues(alpha: 0.38),
        side: prominent
            ? BorderSide.none
            : BorderSide(color: scheme.outlineVariant),
      );
    }

    return _ValidationPanel(
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text(
              title,
              style: theme.textTheme.titleSmall?.copyWith(
                fontWeight: FontWeight.w700,
              ),
            ),
            const SizedBox(height: 8),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: [
                OutlinedButton(
                  style: feedbackButtonStyle(prominent: true),
                  onPressed: canSubmit ? () => onFeedback('correct') : null,
                  child: const Text('正确'),
                ),
                OutlinedButton(
                  style: feedbackButtonStyle(),
                  onPressed: canSubmit ? onEditSpecies : null,
                  child: const Text('修改物种'),
                ),
                if (restoreAvailable)
                  OutlinedButton(
                    key: const ValueKey('restore-dino-box-from-details'),
                    style: feedbackButtonStyle(),
                    onPressed: canSubmit && onRestore != null
                        ? onRestore
                        : null,
                    child: const Text('恢复为有效目标'),
                  ),
                OutlinedButton(
                  style: feedbackButtonStyle(),
                  onPressed: canSubmit ? () => onFeedback('empty') : null,
                  child: const Text('空 / 误检'),
                ),
                OutlinedButton(
                  style: feedbackButtonStyle(),
                  onPressed: canSubmit ? () => onFeedback('unverified') : null,
                  child: const Text('不参与学习'),
                ),
              ],
            ),
            const SizedBox(height: 8),
            Container(
              key: const ValueKey('detection-box-details'),
              padding: const EdgeInsets.all(8),
              decoration: BoxDecoration(
                color: scheme.surfaceContainer,
                borderRadius: BorderRadius.circular(6),
              ),
              child: Wrap(
                spacing: 16,
                runSpacing: 6,
                children: [
                  Text(
                    '物种：${box.species.trim().isEmpty ? 'Unknown' : box.species.trim()}',
                  ),
                  if (box.confidence != null && !isTgef)
                    Text(
                      '${dinoConfidenceLabel(box)}：${box.confidence!.toStringAsFixed(3)}',
                    ),
                  if (rawDetConf != null)
                    Text('检测置信度：${rawDetConf.toStringAsFixed(3)}'),
                  if (isTgef && rejectionInfo.tgefScore != null)
                    Text(
                      rejectionInfo.tgefThreshold != null
                          ? 'TGEF 分数：${rejectionInfo.tgefScore!.toStringAsFixed(3)} (阈值 ${rejectionInfo.tgefThreshold!.toStringAsFixed(3)}${rejectionInfo.tgefPassed == null ? '' : ' · ${rejectionInfo.tgefPassed! ? '通过' : '未通过'}'})'
                          : 'TGEF 分数：${rejectionInfo.tgefScore!.toStringAsFixed(3)}',
                    ),
                  if (isTgef && rejectionInfo.trustScore != null)
                    Text(
                      '类别距离比 T：${rejectionInfo.trustScore!.toStringAsFixed(3)}',
                    ),
                  if (isTgef && rejectionInfo.top3Cosine != null)
                    Text(
                      '前三近邻平均余弦：${rejectionInfo.top3Cosine!.toStringAsFixed(3)}',
                    ),
                  if (isTgef && rejectionInfo.discriminationEvidence != null)
                    Text(
                      '最大分类概率 q：${rejectionInfo.discriminationEvidence!.toStringAsFixed(3)}',
                    ),
                  if (!isTgef &&
                      boxKnownScore != null &&
                      !rejectionInfo.isExperimentSingleGate)
                    Text(
                      boxThreshold != null
                          ? '单框门控：${boxKnownScore.toStringAsFixed(3)} (阈值 ${boxThreshold.toStringAsFixed(3)})'
                          : '单框门控：${boxKnownScore.toStringAsFixed(3)}',
                    ),
                  if (!isTgef && seqKnownScore != null)
                    Text(
                      seqThreshold != null
                          ? '$gateLabel：${seqKnownScore.toStringAsFixed(3)} (阈值 ${seqThreshold.toStringAsFixed(3)})'
                          : '$gateLabel：${seqKnownScore.toStringAsFixed(3)}',
                    ),
                  if (rejectionInfo.isLegacySingleGate &&
                      rejectionInfo.legacyScore != null)
                    Text(
                      rejectionInfo.legacyThreshold != null
                          ? '旧版门控：${rejectionInfo.legacyScore!.toStringAsFixed(3)} (阈值 ${rejectionInfo.legacyThreshold!.toStringAsFixed(3)})'
                          : '旧版门控：${rejectionInfo.legacyScore!.toStringAsFixed(3)}',
                    ),
                  if (rejectionInfo.hasInconsistentRecord)
                    Text(
                      '拒识记录不一致，建议重新识别',
                      style: TextStyle(
                        color: Theme.of(context).colorScheme.error,
                      ),
                    ),
                  if (!isTgef && compatibility != null)
                    Text('已知库相容性 p：${compatibility.toStringAsFixed(3)}'),
                  if (!isTgef && discrimination != null)
                    Text('分类证据 q：${discrimination.toStringAsFixed(3)}'),
                  if (!isC1 && !isTgef && withinScore != null)
                    Text('Within分数：${withinScore.toStringAsFixed(3)}'),
                  if (!isC1 && !isTgef && ridgeScore != null)
                    Text(
                      rejectionInfo.isExperimentSingleGate
                          ? '融合分类分数：${ridgeScore.toStringAsFixed(3)}'
                          : rawRidgeScore != null &&
                                (rawRidgeScore - ridgeScore).abs() > 1e-4
                          ? 'Ridge分数：${ridgeScore.toStringAsFixed(3)} (单框 ${rawRidgeScore.toStringAsFixed(3)})'
                          : 'Ridge分数：${ridgeScore.toStringAsFixed(3)}',
                    ),
                  if (bboxSummary.isNotEmpty) Text('边界框：$bboxSummary'),
                  if (box.frameIndex != null) Text('帧：${box.frameIndex}'),
                  if (box.timestamp != null)
                    Text('时间：${box.timestamp!.toStringAsFixed(3)} s'),
                  if ((box.trackId?.trim() ?? '').isNotEmpty)
                    Text('Track：${box.trackId!.trim()}'),
                  if ((box.predictedSpecies?.trim() ?? '').isNotEmpty)
                    Text('模型预测：${box.predictedSpecies!.trim()}'),
                ],
              ),
            ),
            if (sources.isNotEmpty) ...[
              Text('关联连拍：$sources'),
              if (support['review_recommended'] == true)
                Text(
                  '前序照片判为 ${(support['photo_species'] as List).join('、')}，与视频结果有分歧，请复核。',
                ),
            ],
            if (candidateSummary.isNotEmpty) ...[
              const SizedBox(height: 6),
              Text('候选：$candidateSummary'),
            ],
            if (observationId.isEmpty) ...[
              const SizedBox(height: 6),
              Text(
                '该检测框缺少检测框标识：可查看检测详情，但不能提交学习反馈。',
                style: TextStyle(
                  fontSize: 12,
                  color: Theme.of(context).colorScheme.onSurfaceVariant,
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildRightActions(DetectionItem item) {
    final pending = _pendingItemPath == item.path;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Expanded(
          child: QuickMarkPanel(
            species: _quickMarkSpecies(item),
            quantities: _quantityOptions,
            pendingSpecies: pending ? _pendingSpeciesNames : const [],
            pendingQuantities: pending ? _pendingQuantities : const [],
            enabled: !_marking,
            onCorrect: () => _markSelected('correct'),
            onEmpty: () => _markSelected('empty'),
            onOther: _markOtherSpecies,
            onSpecies: _markQuickSpecies,
            onQuantity: _markQuantity,
            undoTooltip: _undoTooltip,
            onUndo: _markHistory.isEmpty ? null : _undoRecentMarks,
          ),
        ),
        const SizedBox(height: 10),
        _buildExportControls(),
      ],
    );
  }

  Widget _buildResultPanel(
    DetectionItem item,
    List<DetectionBox> visibleBoxes,
  ) {
    final summary = _summaryFor(item, visibleBoxes);
    final confidenceLabel = widget.useCombinedConfidence ? '综合置信度' : '置信度';
    final summaryText =
        '物种: ${summary.species}  |  数量: ${summary.count}  |  类型: ${summary.type}  |  $confidenceLabel: ${summary.confidence}';
    final dino =
        isDinoItem(item) ||
        widget.classificationModelPath?.endsWith('.neri.json') == true;
    if (dino) {
      return ValueListenableBuilder<int>(
        valueListenable: _boxViewRevision,
        builder: (context, _, child) {
          final review = annotationReviewFor(item);
          final focus = _scoreFocus != null && _scoreFocus!.matches(item)
              ? _scoreFocus
              : null;
          final focusedBox = focus?.editTarget ?? focus?.box;
          final focusedRestorable =
              focusedBox != null && isConfirmedEmptyDinoBox(focusedBox);
          final emptyImage = isConfirmedEmptyImage(item);
          final hasEmptyBox =
              focusedRestorable ||
              item.detectionBoxes.any(isConfirmedEmptyDinoBox);
          final showReviewNotice = review != null || hasEmptyBox;
          String? actionLabel;
          VoidCallback? onAction;
          Key? actionKey;
          var actionIcon = Icons.restore_rounded;
          if (hasEmptyBox && !emptyImage) {
            actionLabel = '确认恢复此框';
            if (focusedRestorable) {
              actionKey = const ValueKey('confirm-restore-focused-box');
              if (_canEditBox(focusedBox) &&
                  restorePreviousBbox(focusedBox) != null) {
                onAction = () =>
                    unawaited(_confirmRestoreDinoBox(item, focusedBox));
              }
            }
          } else if (emptyImage && showReviewNotice) {
            actionLabel = '先修改整图';
            actionKey = const ValueKey('edit-empty-image-from-review');
            actionIcon = Icons.edit_note_rounded;
            onAction = _marking || _interactionBlocked
                ? null
                : () => unawaited(_markOtherSpecies());
          }
          return WorkspaceResultPanel(
            item: item,
            summary: summaryText,
            showDetections: _showDetections,
            onShowDetectionsChanged: (value) {
              _showDetections = value;
              if (!value) _scoreFocus = null;
              _boxViewRevision.value++;
            },
            confidence: null,
            locatedIndex: focus?.index,
            onLocate: (index) => _locateDinoScore(item, index),
            restoreSupported: true,
            reviewBanner: showReviewNotice
                ? AnnotationReviewBanner(
                    review: review,
                    title: review == null ? '人工标空框' : null,
                    status: hasEmptyBox || emptyImage
                        ? _restoreStatus(item, focusedBox)
                        : null,
                    actionLabel: actionLabel,
                    onAction: onAction,
                    actionKey: actionKey,
                    actionIcon: actionIcon,
                  )
                : null,
          );
        },
      );
    }
    final speciesOptions = detectionSpeciesOptions(
      item,
      globalOption: SpeciesValidationScreenState._globalSpecies,
    );
    final selectedSpecies = speciesOptions.contains(_selectedSpeciesFilter)
        ? _selectedSpeciesFilter
        : SpeciesValidationScreenState._globalSpecies;
    return WorkspaceResultPanel(
      item: item,
      summary: summaryText,
      showDetections: _showDetections,
      onShowDetectionsChanged: (value) {
        _setState(() => _showDetections = value);
        _boxViewRevision.value++;
      },
      confidence: WorkspaceConfidenceControls(
        speciesOptions: speciesOptions,
        selectedSpecies: selectedSpecies,
        globalOption: SpeciesValidationScreenState._globalSpecies,
        onSpeciesChanged: (value) =>
            _setState(() => _selectedSpeciesFilter = value),
        value: _confidenceFor(selectedSpecies),
        onChanged: (value) => _setState(
          () =>
              SpeciesValidationScreenState
                      ._savedConfidenceSettings[selectedSpecies] =
                  value,
        ),
      ),
    );
  }

  Widget _buildExportControls() {
    final label = switch (normalizeExportFormatMode(widget.exportFormatMode)) {
      'csv' => '导出为csv',
      'excel' => '导出为excel',
      _ => '导出',
    };
    return SizedBox(
      width: double.infinity,
      height: 64,
      child: Tooltip(
        message: label,
        excludeFromSemantics: true,
        child: FilledButton.icon(
          onPressed: _exporting ? null : _exportData,
          style: FilledButton.styleFrom(
            padding: const EdgeInsets.symmetric(horizontal: 12),
            textStyle: Theme.of(context).textTheme.titleMedium,
          ),
          icon: _exporting
              ? const SizedBox.square(
                  dimension: 18,
                  child: CircularProgressIndicator(strokeWidth: 2),
                )
              : const Icon(Icons.ios_share_rounded),
          label: Text(label, maxLines: 1, overflow: TextOverflow.ellipsis),
        ),
      ),
    );
  }
}
