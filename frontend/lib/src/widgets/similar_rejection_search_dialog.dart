import 'dart:async';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../models/rejection_cluster.dart';
import '../utils/species_search.dart';
import 'batch_review_layout.dart';
import 'cluster_batch_review_dialog.dart';
import 'expressive_dialog.dart';
import 'rounded_scroll_viewport.dart';
import 'species_autocomplete.dart';

class SimilarRejectionReviewSelection {
  const SimilarRejectionReviewSelection({
    required this.action,
    required this.speciesName,
    required this.hits,
  });

  final ClusterBatchReviewAction action;
  final String speciesName;
  final List<SimilarRejectionHit> hits;

  bool get markEmpty => action == ClusterBatchReviewAction.markEmpty;
}

class SimilarRejectionSearchDialog extends StatefulWidget {
  const SimilarRejectionSearchDialog({
    super.key,
    required this.initialResult,
    required this.initialPositiveId,
    required this.onSearch,
    required this.loadThumbnail,
    required this.loadContext,
    this.existingSpecies = const <String>[],
    this.rootInputPath = '',
    this.currentInputPath = '',
  });

  final SimilarRejectionSearchResult initialResult;
  final String initialPositiveId;
  final Future<SimilarRejectionSearchResult> Function(
    List<String> positiveIds,
    List<String> negativeIds,
    bool includeNoise,
  )
  onSearch;
  final Future<Uint8List> Function(String observationId) loadThumbnail;
  final Future<Uint8List> Function(String observationId) loadContext;
  final List<String> existingSpecies;
  final String rootInputPath;
  final String currentInputPath;

  @override
  State<SimilarRejectionSearchDialog> createState() =>
      _SimilarRejectionSearchDialogState();
}

class _SimilarRejectionSearchDialogState
    extends State<SimilarRejectionSearchDialog> {
  static const _maxExampleCount = 64;
  static const _reservedSpeciesNames = <String>{
    '',
    '空',
    'empty',
    '无',
    'unknown',
    'unknow',
    '拒识',
    '拒识/unknown',
    '未知',
    '未知物种',
    '未检测',
    '错误',
    '需人工校验',
    '待确认',
    '待核实',
    '噪声',
  };

  late SimilarRejectionSearchResult _result;
  late final List<String> _positives;
  final List<String> _negatives = <String>[];
  final Map<String, SimilarRejectionHit> _knownHits =
      <String, SimilarRejectionHit>{};
  final Set<String> _selectedIds = <String>{};
  final Set<String> _thresholdSelections = <String>{};
  final _thumbnails = _ReviewImageCache(256);
  final _contexts = _ReviewImageCache(16);

  late final SpeciesSearchIndex _speciesSearch;
  final TextEditingController _speciesController = TextEditingController();
  final FocusNode _speciesFocusNode = FocusNode();

  double _threshold = 0.30;
  bool _includeNoise = true;
  bool _searching = false;
  bool _confirming = false;
  String? _error;
  String? _limitMessage;
  String? _activeId;
  int _searchEpoch = 0;

  @override
  void initState() {
    super.initState();
    _result = widget.initialResult;
    _positives = <String>[widget.initialPositiveId];
    for (final hit in _result.items) {
      _knownHits[hit.observationId] = hit;
    }
    _speciesSearch = SpeciesSearchIndex(
      widget.existingSpecies.where((name) => !_isReservedSpeciesName(name)),
    );
    _speciesController.addListener(_onSpeciesChanged);
    _selectByThreshold();
    _activeId = _result.items.firstOrNull?.observationId;
  }

  @override
  void dispose() {
    _thumbnails.dispose();
    _contexts.dispose();
    _speciesController.removeListener(_onSpeciesChanged);
    _speciesController.dispose();
    _speciesFocusNode.dispose();
    super.dispose();
  }

  void _onSpeciesChanged() {
    if (mounted) setState(() {});
  }

  bool _isReservedSpeciesName(String value) {
    final name = value.trim();
    if (name.isEmpty) return true;
    final lower = name.toLowerCase();
    return _reservedSpeciesNames.contains(lower) ||
        name.startsWith('拒识') ||
        RegExp(r'^簇\d+$').hasMatch(name) ||
        name.startsWith('未知物种 #') ||
        name.startsWith('新模式候选 #');
  }

  void _selectByThreshold() {
    for (final hit in _result.items) {
      final id = hit.observationId;
      if (hit.isPositive || hit.similarity >= _threshold) {
        _selectedIds.add(id);
        _thresholdSelections.add(id);
      } else {
        _selectedIds.remove(id);
        _thresholdSelections.remove(id);
      }
    }
  }

  Future<void> _rerunSearch() async {
    final epoch = ++_searchEpoch;
    setState(() {
      _searching = true;
      _error = null;
      _limitMessage = null;
    });
    if (_positives.length > _maxExampleCount ||
        _negatives.length > _maxExampleCount) {
      setState(() {
        _searching = false;
        _error = '正例和负例各最多 64 个，请先移除多余样例。';
      });
      return;
    }
    try {
      final next = await widget.onSearch(
        List<String>.unmodifiable(_positives),
        List<String>.unmodifiable(_negatives),
        _includeNoise,
      );
      if (!mounted || epoch != _searchEpoch) return;
      setState(() {
        _result = next;
        for (final hit in next.items) {
          _knownHits[hit.observationId] = hit;
          // Reranking may shrink automatic selection, never expand it.
          if (!hit.isPositive &&
              hit.similarity < _threshold &&
              _thresholdSelections.remove(hit.observationId)) {
            _selectedIds.remove(hit.observationId);
          }
        }
        if (_activeId == null ||
            !next.items.any((h) => h.observationId == _activeId)) {
          _activeId = next.items.firstOrNull?.observationId;
        }
        _error = null;
        _searching = false;
      });
    } catch (error) {
      if (!mounted || epoch != _searchEpoch) return;
      setState(() {
        _error = error.toString();
        _searching = false;
      });
    }
  }

  void _addPositive(String id) {
    if (_positives.contains(id)) return;
    if (_positives.length >= _maxExampleCount) {
      setState(() {
        _limitMessage = '正例最多 $_maxExampleCount 个，请先移除一个正例后再添加。';
      });
      return;
    }
    setState(() {
      _limitMessage = null;
      _negatives.remove(id);
      _positives.add(id);
    });
    unawaited(_rerunSearch());
  }

  void _removePositive(String id) {
    if (_positives.length <= 1) return;
    setState(() {
      _limitMessage = null;
      _positives.remove(id);
    });
    unawaited(_rerunSearch());
  }

  void _addNegative(String id) {
    if (_negatives.contains(id) || _positives.contains(id)) return;
    if (_negatives.length >= _maxExampleCount) {
      setState(() {
        _limitMessage = '负例最多 $_maxExampleCount 个，请先移除一个负例后再添加。';
      });
      return;
    }
    setState(() {
      _limitMessage = null;
      _selectedIds.remove(id);
      _thresholdSelections.remove(id);
      _negatives.add(id);
    });
    unawaited(_rerunSearch());
  }

  void _removeNegative(String id) {
    setState(() {
      _limitMessage = null;
      _negatives.remove(id);
    });
    unawaited(_rerunSearch());
  }

  SimilarRejectionHit? get _activeHit =>
      _result.items.where((hit) => hit.observationId == _activeId).firstOrNull;

  List<SimilarRejectionHit> get _selectedHits {
    final seen = <String>{};
    return _result.items
        .where(
          (hit) =>
              _selectedIds.contains(hit.observationId) &&
              seen.add(hit.observationId),
        )
        .toList(growable: false);
  }

  String _shortName(String id) {
    final hit = _knownHits[id];
    if (hit != null && hit.filename.isNotEmpty) {
      final directory = _directoryLabel(hit);
      return directory.isEmpty ? hit.filename : '${hit.filename} · $directory';
    }
    return id.split(RegExp(r'[\\/]')).last.split('#').first;
  }

  String _normalizePath(String path) {
    final normalized = path.trim().replaceAll('\\', '/');
    if (normalized == '/') return normalized;
    return normalized.replaceAll(RegExp(r'/+$'), '');
  }

  String _pathKey(String path) {
    final normalized = _normalizePath(path);
    return Platform.isWindows ? normalized.toLowerCase() : normalized;
  }

  bool _isWithinRoot(String path, String root) {
    final pathKey = _pathKey(path);
    final rootKey = _pathKey(root);
    if (rootKey.isEmpty) return false;
    if (rootKey == '/') return pathKey.startsWith('/');
    return pathKey == rootKey || pathKey.startsWith('$rootKey/');
  }

  String _directoryLabel(SimilarRejectionHit hit) {
    final root = _normalizePath(widget.rootInputPath);
    final source = hit.filePath.trim().isNotEmpty
        ? hit.filePath.trim()
        : hit.filename.trim();
    if (source.isEmpty) return hit.camera.trim();
    final parent = _normalizePath(File(source).parent.path);
    if (_isWithinRoot(parent, root)) {
      if (_pathKey(parent) == _pathKey(root)) return '根目录';
      if (root == '/') return parent.substring(1);
      return parent.substring(root.length + 1);
    }
    final camera = hit.camera.trim();
    if (camera.isNotEmpty) return camera;
    final segments = parent.split('/').where((segment) => segment.isNotEmpty);
    return segments.isEmpty ? '' : segments.last;
  }

  String _scopeSummary() {
    final root = _normalizePath(widget.rootInputPath);
    if (root.isEmpty) return '';
    final current = _normalizePath(widget.currentInputPath);
    if (current.isEmpty || _pathKey(current) == _pathKey(root)) {
      return '检索范围：全库（根目录 $root）';
    }
    if (_isWithinRoot(current, root)) {
      final relative = root == '/'
          ? current.substring(1)
          : current.substring(root.length + 1);
      return '检索范围：全库（根目录 $root） · 当前浏览子目录 $relative';
    }
    return '检索范围：全库（根目录 $root） · 当前浏览目录 $current';
  }

  Future<void> _confirmSubmit(ClusterBatchReviewAction action) async {
    if (_searching || _error != null || _confirming) return;
    final hits = _selectedHits;
    if (hits.isEmpty) return;
    final markEmpty = action == ClusterBatchReviewAction.markEmpty;
    final String speciesName;
    if (markEmpty) {
      speciesName = '空';
    } else {
      final resolved = _speciesSearch.resolve(_speciesController.text);
      if (resolved == null || _isReservedSpeciesName(resolved)) return;
      speciesName = resolved;
    }
    final files = hits
        .map((hit) {
          final path = hit.filePath.trim();
          return path.isNotEmpty ? path : hit.filename.trim();
        })
        .where((path) => path.isNotEmpty)
        .toSet();
    final cameras = hits
        .map((hit) => hit.camera.trim())
        .where((camera) => camera.isNotEmpty)
        .toSet();
    final directories = hits
        .map(_directoryLabel)
        .where((directory) => directory.isNotEmpty)
        .toSet();
    final noiseCount = hits.where((hit) => hit.isNoise).length;
    var minSimilarity = hits.first.similarity;
    for (final hit in hits.skip(1)) {
      if (hit.similarity < minSimilarity) minSimilarity = hit.similarity;
    }
    HapticFeedback.lightImpact();
    _confirming = true;
    final accepted = await showDialog<bool>(
      context: context,
      barrierDismissible: false,
      builder: (dialogContext) => AlertDialog(
        key: const ValueKey('similar-confirm-dialog'),
        title: NeriDialogTitle(
          icon: markEmpty ? Icons.block_rounded : Icons.sell_rounded,
          title: markEmpty ? '确认批量标空' : '确认批量赋标',
          danger: markEmpty,
        ),
        content: SizedBox(
          width: 430,
          child: RoundedScrollViewport.singleChild(
            padding: const EdgeInsets.symmetric(vertical: 6),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  markEmpty
                      ? '将把 ${hits.length} 个框标记为空，涉及 ${files.length} 个文件。'
                      : '将把 ${hits.length} 个框标记为“$speciesName”，涉及 ${files.length} 个文件。',
                  key: const ValueKey('similar-confirm-count'),
                ),
                const SizedBox(height: 10),
                Text('物种：$speciesName'),
                const SizedBox(height: 4),
                Text('框数：${hits.length}'),
                const SizedBox(height: 4),
                Text('文件数：${files.length}'),
                const SizedBox(height: 4),
                Text('机位数：${cameras.length}'),
                const SizedBox(height: 4),
                Text(
                  '目录上下文：${directories.length} 个',
                  key: const ValueKey('similar-confirm-directory-context'),
                ),
                const SizedBox(height: 4),
                Text('噪声数：$noiseCount'),
                const SizedBox(height: 4),
                Text('最低相似度：${minSimilarity.toStringAsFixed(3)}'),
                const SizedBox(height: 10),
                Text(
                  '仅修改已勾选的检测框。其他检测框和已有人工标注保持不变。本次操作不会训练模型。',
                  style: Theme.of(dialogContext).textTheme.bodySmall,
                ),
              ],
            ),
          ),
        ),
        actions: [
          TextButton(
            key: const ValueKey('similar-cancel-submit'),
            onPressed: () => Navigator.of(dialogContext).pop(false),
            child: const Text('返回核对'),
          ),
          FilledButton(
            key: const ValueKey('similar-confirm-submit'),
            style: markEmpty
                ? FilledButton.styleFrom(
                    backgroundColor: Theme.of(dialogContext).colorScheme.error,
                    foregroundColor: Theme.of(
                      dialogContext,
                    ).colorScheme.onError,
                  )
                : null,
            onPressed: () {
              HapticFeedback.lightImpact();
              Navigator.of(dialogContext).pop(true);
            },
            child: Text(
              markEmpty ? '确认标空（${hits.length} 框）' : '确认赋标（${hits.length} 框）',
            ),
          ),
        ],
      ),
    );
    _confirming = false;
    if (!mounted || accepted != true || _searching || _error != null) return;
    Navigator.of(context).pop(
      SimilarRejectionReviewSelection(
        action: action,
        speciesName: speciesName,
        hits: hits,
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final selectedCount = _selectedHits.length;
    final speciesInput = _speciesController.text.trim();
    final resolvedSpecies = speciesInput.isEmpty
        ? null
        : _speciesSearch.resolve(speciesInput);
    final assignableSpecies =
        resolvedSpecies != null && !_isReservedSpeciesName(resolvedSpecies);
    final submitBlocked = _searching || _error != null;
    final canMarkEmpty = selectedCount > 0 && !submitBlocked;
    final canAssign = selectedCount > 0 && assignableSpecies && !submitBlocked;
    final scopeSummary = _scopeSummary();
    final timingSummary = _result.buildMs > 0
        ? '${_result.queryMs.toStringAsFixed(1)} ms（建索引 ${_result.buildMs.toStringAsFixed(1)} ms）'
        : '${_result.queryMs.toStringAsFixed(1)} ms';
    final featureSpace = _result.featureSpace ?? '';
    final featureScopeNotes = <String>[
      if (_result.incompatibleFeatureCount > 0)
        '已隔离其他特征空间 ${_result.incompatibleFeatureCount} 框',
      if (_result.indexedCount > 0 && _result.featureSpaceVersion == 0)
        featureSpace.startsWith('unidentified-source-v0:')
            ? '未保存模型指纹，仅按当前来源隔离'
            : featureSpace.startsWith('legacy-fingerprint-v0:')
            ? '旧版按已存模型指纹隔离'
            : '旧版特征空间兼容模式',
    ];
    final featureScopeSummary = featureScopeNotes.isEmpty
        ? ''
        : ' · ${featureScopeNotes.join(' · ')}';
    final skippedReasons = <String>[
      if (_result.skippedDatabaseCount > 0)
        '有 ${_result.skippedDatabaseCount} 个数据库无法读取',
      if (_result.skippedDirectoryCount > 0)
        '有 ${_result.skippedDirectoryCount} 个子目录因占用或权限被跳过',
    ];
    final skippedWarning = skippedReasons.isEmpty
        ? ''
        : '${skippedReasons.join('，另')}，结果可能不完整';
    final subtitle =
        '已检索 ${_result.indexedCount} 个兼容拒识框 · $timingSummary$featureScopeSummary'
        '${_result.missingFeatureCount > 0 ? ' · 缺少特征 ${_result.missingFeatureCount} 框' : ''}'
        '${scopeSummary.isEmpty ? '' : '\n$scopeSummary'}';

    return BatchReviewLayout(
      dialogKey: const ValueKey('similar-rejection-search-dialog'),
      title: '搜相似拒识框',
      subtitle: subtitle,
      closeTooltip: '关闭相似拒识框检索',
      headerAction: FilterChip(
        key: const ValueKey('similar-include-noise-chip'),
        label: const Text('包含噪声'),
        selected: _includeNoise,
        onSelected: _searching
            ? null
            : (value) {
                setState(() => _includeNoise = value);
                unawaited(_rerunSearch());
              },
      ),
      controls: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Material(
            color: colors.surface,
            borderRadius: BorderRadius.circular(20),
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
              child: Wrap(
                spacing: 8,
                runSpacing: 6,
                crossAxisAlignment: WrapCrossAlignment.center,
                children: [
                  Text('阈值 ${_threshold.toStringAsFixed(2)}'),
                  SizedBox(
                    width: 140,
                    child: Slider(
                      key: const ValueKey('similar-threshold-slider'),
                      min: 0.0,
                      max: 0.90,
                      divisions: 18,
                      value: _threshold,
                      onChanged: (value) => setState(() => _threshold = value),
                    ),
                  ),
                  FilledButton.tonal(
                    key: const ValueKey('similar-select-by-threshold'),
                    onPressed: () => setState(_selectByThreshold),
                    child: const Text('按阈值勾选'),
                  ),
                  TextButton(
                    onPressed: _result.items.isEmpty
                        ? null
                        : () => setState(() {
                            for (final hit in _result.items) {
                              _selectedIds.add(hit.observationId);
                              _thresholdSelections.remove(hit.observationId);
                            }
                          }),
                    child: const Text('全选'),
                  ),
                  TextButton(
                    onPressed: _selectedIds.isEmpty
                        ? null
                        : () => setState(() {
                            _selectedIds.clear();
                            _thresholdSelections.clear();
                          }),
                    child: const Text('清空'),
                  ),
                  if (_searching)
                    const SizedBox(
                      width: 16,
                      height: 16,
                      child: CircularProgressIndicator(strokeWidth: 2),
                    ),
                  Text(
                    '已选 $selectedCount 框',
                    style: theme.textTheme.labelLarge?.copyWith(
                      color: colors.primary,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 6),
          Row(
            key: const ValueKey('similar-example-counts'),
            children: [
              Text(
                '正例 ${_positives.length}/$_maxExampleCount',
                style: theme.textTheme.labelSmall,
              ),
              const SizedBox(width: 12),
              Text(
                '负例 ${_negatives.length}/$_maxExampleCount',
                style: theme.textTheme.labelSmall,
              ),
            ],
          ),
          if (skippedReasons.isNotEmpty) ...[
            const SizedBox(height: 6),
            Material(
              key: const ValueKey('similar-skipped-warning'),
              color: colors.errorContainer.withValues(alpha: 0.45),
              borderRadius: BorderRadius.circular(12),
              child: Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: 10,
                  vertical: 7,
                ),
                child: Row(
                  children: [
                    Icon(
                      Icons.warning_amber_rounded,
                      size: 18,
                      color: colors.error,
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        skippedWarning,
                        style: theme.textTheme.bodySmall?.copyWith(
                          color: colors.onErrorContainer,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ],
          if (_limitMessage != null) ...[
            const SizedBox(height: 6),
            Material(
              key: const ValueKey('similar-example-limit-message'),
              color: colors.errorContainer.withValues(alpha: 0.45),
              borderRadius: BorderRadius.circular(12),
              child: Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: 10,
                  vertical: 7,
                ),
                child: Row(
                  children: [
                    Icon(
                      Icons.warning_amber_rounded,
                      size: 18,
                      color: colors.error,
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        _limitMessage!,
                        style: theme.textTheme.bodySmall?.copyWith(
                          color: colors.onErrorContainer,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ],
          const SizedBox(height: 6),
          SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            child: Row(
              children: [
                for (final id in _positives)
                  Padding(
                    padding: const EdgeInsets.only(right: 6),
                    child: InputChip(
                      avatar: Icon(
                        Icons.add_circle_rounded,
                        size: 16,
                        color: colors.primary,
                      ),
                      label: Text('正例 ${_shortName(id)}'),
                      backgroundColor: colors.primaryContainer.withValues(
                        alpha: 0.65,
                      ),
                      onDeleted: _positives.length > 1 && !_searching
                          ? () => _removePositive(id)
                          : null,
                    ),
                  ),
                for (final id in _negatives)
                  Padding(
                    padding: const EdgeInsets.only(right: 6),
                    child: InputChip(
                      avatar: Icon(
                        Icons.remove_circle_rounded,
                        size: 16,
                        color: colors.error,
                      ),
                      label: Text('排雷 ${_shortName(id)}'),
                      backgroundColor: colors.errorContainer.withValues(
                        alpha: 0.65,
                      ),
                      onDeleted: !_searching ? () => _removeNegative(id) : null,
                    ),
                  ),
              ],
            ),
          ),
          if (_error != null) ...[
            const SizedBox(height: 6),
            Material(
              color: colors.errorContainer.withValues(alpha: 0.45),
              borderRadius: BorderRadius.circular(12),
              child: Padding(
                padding: const EdgeInsets.fromLTRB(10, 6, 6, 6),
                child: Row(
                  children: [
                    Icon(
                      Icons.error_outline_rounded,
                      size: 18,
                      color: colors.error,
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        '检索失败：$_error',
                        maxLines: 3,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.bodySmall?.copyWith(
                          color: colors.onErrorContainer,
                        ),
                      ),
                    ),
                    const SizedBox(width: 8),
                    OutlinedButton.icon(
                      key: const ValueKey('similar-retry-search'),
                      onPressed: _searching
                          ? null
                          : () => unawaited(_rerunSearch()),
                      icon: const Icon(Icons.refresh_rounded, size: 18),
                      label: const Text('重试检索'),
                    ),
                  ],
                ),
              ),
            ),
          ],
        ],
      ),
      targets: _buildGrid(context, theme),
      preview: _buildPreview(context, theme, _activeHit),
      footer: Wrap(
        spacing: 10,
        runSpacing: 8,
        crossAxisAlignment: WrapCrossAlignment.center,
        children: [
          SizedBox(
            width: 280,
            child: SpeciesAutocomplete(
              fieldKey: const ValueKey('similar-species-input'),
              index: _speciesSearch,
              controller: _speciesController,
              focusNode: _speciesFocusNode,
              direction: OptionsViewOpenDirection.up,
              decoration: InputDecoration(
                prefixIcon: const Icon(Icons.search_rounded),
                hintText: '搜索或输入物种名',
                helperText: speciesInput.isEmpty
                    ? '支持拼音、首字母或自定义物种'
                    : resolvedSpecies == null
                    ? '请选择候选物种，或继续输入名称。'
                    : assignableSpecies
                    ? '将批量赋标为“$resolvedSpecies”'
                    : '“空 / Unknown”请使用批量标空，或输入明确物种名。',
                helperMaxLines: 2,
                helperStyle: theme.textTheme.bodySmall?.copyWith(
                  color: speciesInput.isNotEmpty && !assignableSpecies
                      ? colors.error
                      : colors.onSurfaceVariant,
                ),
                isDense: true,
                filled: true,
                fillColor: colors.surface,
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(18),
                  borderSide: BorderSide.none,
                ),
              ),
              onSubmitted: (_) {
                if (canAssign) {
                  unawaited(
                    _confirmSubmit(ClusterBatchReviewAction.assignSpecies),
                  );
                }
              },
            ),
          ),
          Text(
            '跨簇、未聚类或噪声 · 可整批撤销',
            style: theme.textTheme.bodySmall?.copyWith(
              color: colors.onSurfaceVariant,
            ),
          ),
          OutlinedButton.icon(
            key: const ValueKey('similar-mark-empty-button'),
            onPressed: canMarkEmpty
                ? () => unawaited(
                    _confirmSubmit(ClusterBatchReviewAction.markEmpty),
                  )
                : null,
            icon: const Icon(Icons.hide_image_outlined),
            label: Text('批量标空 ($selectedCount 框)'),
          ),
          FilledButton.icon(
            key: const ValueKey('similar-assign-species-button'),
            onPressed: canAssign
                ? () => unawaited(
                    _confirmSubmit(ClusterBatchReviewAction.assignSpecies),
                  )
                : null,
            icon: const Icon(Icons.local_offer_outlined),
            label: Text('批量赋标 ($selectedCount 框)'),
          ),
        ],
      ),
    );
  }

  Widget _buildGrid(BuildContext context, ThemeData theme) {
    final items = _result.items;
    if (items.isEmpty) {
      return const Center(child: Text('未找到符合条件的拒识框'));
    }
    return GridView.builder(
      padding: const EdgeInsets.all(8),
      gridDelegate: const SliverGridDelegateWithMaxCrossAxisExtent(
        maxCrossAxisExtent: 170,
        mainAxisExtent: 205,
        crossAxisSpacing: 8,
        mainAxisSpacing: 8,
      ),
      itemCount: items.length,
      itemBuilder: (context, index) => _buildCard(context, theme, items[index]),
    );
  }

  Widget _buildCard(
    BuildContext context,
    ThemeData theme,
    SimilarRejectionHit hit,
  ) {
    final colors = theme.colorScheme;
    final selected = _selectedIds.contains(hit.observationId);
    final active = _activeId == hit.observationId;
    return Material(
      key: ValueKey('similar-hit-${hit.observationId}'),
      color: hit.isPositive
          ? colors.primaryContainer.withValues(alpha: 0.45)
          : selected
          ? colors.secondaryContainer.withValues(alpha: 0.55)
          : colors.surface,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(14),
        side: BorderSide(
          color: active
              ? colors.primary
              : hit.isPositive
              ? colors.primary.withValues(alpha: 0.6)
              : Colors.transparent,
          width: active ? 2 : 1,
        ),
      ),
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: () => setState(() => _activeId = hit.observationId),
        child: Padding(
          padding: const EdgeInsets.all(6),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Expanded(
                child: Stack(
                  fit: StackFit.expand,
                  children: [
                    ClipRRect(
                      borderRadius: BorderRadius.circular(10),
                      child: FutureBuilder<Uint8List>(
                        future: _thumbnails.load(
                          hit.observationId,
                          widget.loadThumbnail,
                        ),
                        builder: (context, snapshot) {
                          if (snapshot.hasData) {
                            return Image.memory(
                              snapshot.data!,
                              fit: BoxFit.cover,
                              gaplessPlayback: true,
                            );
                          }
                          final failed =
                              snapshot.hasError &&
                              snapshot.connectionState == ConnectionState.done;
                          return ColoredBox(
                            color: colors.surfaceContainerHighest,
                            child: failed
                                ? Center(
                                    child: IconButton(
                                      tooltip: '重试缩略图',
                                      onPressed: () => setState(
                                        () => _thumbnails.evict(
                                          hit.observationId,
                                        ),
                                      ),
                                      icon: const Icon(
                                        Icons.broken_image_outlined,
                                      ),
                                    ),
                                  )
                                : Icon(
                                    Icons.image_outlined,
                                    color: colors.onSurfaceVariant,
                                  ),
                          );
                        },
                      ),
                    ),
                    Positioned(
                      left: 4,
                      top: 4,
                      child: InkWell(
                        onTap: () => setState(() {
                          _thresholdSelections.remove(hit.observationId);
                          if (selected) {
                            _selectedIds.remove(hit.observationId);
                          } else {
                            _selectedIds.add(hit.observationId);
                          }
                        }),
                        child: CircleAvatar(
                          radius: 12,
                          backgroundColor: selected
                              ? colors.primary
                              : colors.surface.withValues(alpha: 0.85),
                          child: Icon(
                            selected
                                ? Icons.check_rounded
                                : Icons.circle_outlined,
                            size: 15,
                            color: selected
                                ? colors.onPrimary
                                : colors.onSurfaceVariant,
                          ),
                        ),
                      ),
                    ),
                    Positioned(
                      right: 4,
                      top: 4,
                      child: DecoratedBox(
                        decoration: BoxDecoration(
                          color: colors.surface.withValues(alpha: 0.88),
                          borderRadius: BorderRadius.circular(8),
                        ),
                        child: Padding(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 5,
                            vertical: 2,
                          ),
                          child: Text(
                            hit.badgeLabel,
                            style: theme.textTheme.labelSmall?.copyWith(
                              fontWeight: FontWeight.w600,
                            ),
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 4),
              Text(
                hit.filename,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.labelSmall?.copyWith(
                  fontWeight: FontWeight.w600,
                ),
              ),
              if (_directoryLabel(hit).isNotEmpty)
                Text(
                  _directoryLabel(hit),
                  key: ValueKey('similar-hit-dir-${hit.observationId}'),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: colors.onSurfaceVariant,
                  ),
                ),
              Row(
                children: [
                  Expanded(
                    child: Text(
                      hit.isPositive
                          ? '正例种子'
                          : '相似度 ${hit.similarity.toStringAsFixed(3)}',
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.labelSmall?.copyWith(
                        color: hit.isPositive
                            ? colors.primary
                            : colors.onSurfaceVariant,
                      ),
                    ),
                  ),
                  if (!hit.isPositive) ...[
                    IconButton(
                      key: ValueKey('similar-add-pos-${hit.observationId}'),
                      tooltip: '加入正例重排',
                      icon: const Icon(Icons.add_circle_outline_rounded),
                      iconSize: 18,
                      padding: EdgeInsets.zero,
                      constraints: const BoxConstraints(
                        minWidth: 26,
                        minHeight: 26,
                      ),
                      onPressed: _searching
                          ? null
                          : () => _addPositive(hit.observationId),
                    ),
                    IconButton(
                      key: ValueKey('similar-add-neg-${hit.observationId}'),
                      tooltip: '设为负例排雷',
                      icon: const Icon(Icons.remove_circle_outline_rounded),
                      iconSize: 18,
                      padding: EdgeInsets.zero,
                      constraints: const BoxConstraints(
                        minWidth: 26,
                        minHeight: 26,
                      ),
                      onPressed: _searching
                          ? null
                          : () => _addNegative(hit.observationId),
                    ),
                  ],
                ],
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildPreview(
    BuildContext context,
    ThemeData theme,
    SimilarRejectionHit? hit,
  ) {
    final colors = theme.colorScheme;
    if (hit == null) {
      return const Center(child: Text('点击左侧卡片查看上下文预览'));
    }
    return Padding(
      padding: const EdgeInsets.all(12),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Text(
            hit.filename,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.titleSmall?.copyWith(
              fontWeight: FontWeight.w700,
            ),
          ),
          const SizedBox(height: 8),
          Expanded(
            child: ClipRRect(
              borderRadius: BorderRadius.circular(14),
              child: FutureBuilder<Uint8List>(
                key: ValueKey(hit.observationId),
                future: _contexts.load(hit.observationId, widget.loadContext),
                builder: (context, snapshot) {
                  if (snapshot.hasData) {
                    return Image.memory(
                      snapshot.data!,
                      fit: BoxFit.contain,
                      gaplessPlayback: true,
                    );
                  }
                  final failed =
                      snapshot.hasError &&
                      snapshot.connectionState == ConnectionState.done;
                  return ColoredBox(
                    color: colors.surfaceContainerHighest,
                    child: Center(
                      child: failed
                          ? OutlinedButton.icon(
                              onPressed: () => setState(
                                () => _contexts.evict(hit.observationId),
                              ),
                              icon: const Icon(Icons.refresh_rounded),
                              label: const Text('重试上下文预览'),
                            )
                          : const CircularProgressIndicator(strokeWidth: 2),
                    ),
                  );
                },
              ),
            ),
          ),
          const SizedBox(height: 8),
          Wrap(
            spacing: 6,
            runSpacing: 4,
            children: [
              if (_directoryLabel(hit).isNotEmpty)
                Chip(
                  key: const ValueKey('similar-preview-directory'),
                  label: Text('目录 ${_directoryLabel(hit)}'),
                ),
              if (hit.camera.isNotEmpty) Chip(label: Text('机位 ${hit.camera}')),
              Chip(label: Text(hit.badgeLabel)),
              if (hit.bestKnownSpecies.isNotEmpty)
                Chip(label: Text('候选 ${hit.bestKnownSpecies}')),
              Chip(
                label: Text(
                  hit.isPositive
                      ? '正例种子'
                      : '中心化相似度 ${hit.similarity.toStringAsFixed(3)}',
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }
}

class _ReviewImageCache {
  _ReviewImageCache(this.capacity);

  final int capacity;
  final _recent = <String, Future<Uint8List>>{};
  final _pending = <String, Future<Uint8List>>{};
  bool _disposed = false;

  Future<Uint8List> load(String id, Future<Uint8List> Function(String) loader) {
    final cached = _recent.remove(id);
    if (cached != null) {
      _recent[id] = cached;
      return cached;
    }
    // Keep in-flight loads available for deduplication even during eviction.
    return _pending.putIfAbsent(id, () {
      late final Future<Uint8List> request;
      request = Future<Uint8List>.microtask(() => loader(id)).whenComplete(() {
        if (_disposed) return;
        _pending.remove(id);
        _recent[id] = request;
        if (_recent.length > capacity) _recent.remove(_recent.keys.first);
      });
      return request;
    });
  }

  void evict(String id) {
    _recent.remove(id);
  }

  void dispose() {
    _disposed = true;
    _pending.clear();
    _recent.clear();
  }
}
