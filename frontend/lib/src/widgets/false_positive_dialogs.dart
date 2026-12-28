import 'dart:async';
import 'dart:collection';
import 'dart:io';
import 'dart:math' as math;
import 'dart:ui' as ui;
import 'dart:typed_data';

import 'package:flutter/foundation.dart' show ValueListenable;
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart' show ScrollCacheExtent;

import '../models/false_positive.dart';
import '../models/review_frame.dart';
import '../utils/media_file_types.dart';
import '../utils/preview_change_refresh.dart';
import '../utils/review_quality.dart';
import 'batch_review_layout.dart';
import 'expressive_dialog.dart';
import 'review_guide.dart';
import 'review_overlap_gallery.dart';
import 'review_frame_dialog.dart';
import 'review_preview_pane.dart';
import 'review_zoom_viewport.dart';
import 'rounded_scroll_viewport.dart';
import 'track_photo_pager.dart';

enum EmptyReviewPractice { markEmpty, keepAnimal }

class CameraReviewUpdate {
  const CameraReviewUpdate({
    required this.status,
    this.progress,
    this.finished = false,
    this.added = const <FalsePositiveCandidate>[],
    this.matchedIds = const <String>{},
    this.burstKeys = const <String, String>{},
    this.trackReview = false,
  });

  final String status;
  final double? progress;
  final bool finished;
  final List<FalsePositiveCandidate> added;
  final Set<String> matchedIds;
  final Map<String, String> burstKeys;
  final bool trackReview;

  bool get hasResult =>
      finished ||
      added.isNotEmpty ||
      matchedIds.isNotEmpty ||
      burstKeys.isNotEmpty;
}

class _CameraReviewStatus extends StatelessWidget {
  const _CameraReviewStatus(this.update);
  final CameraReviewUpdate update;

  @override
  Widget build(BuildContext context) {
    if (update.finished) {
      return ReviewChip(
        label: update.status,
        emphasized: true,
        icon: Icons.info_outline_rounded,
      );
    }
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final progress = update.progress;
    return Container(
      width: 210,
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
      decoration: BoxDecoration(
        color: colors.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(24),
      ),
      child: DefaultTextStyle(
        style: theme.textTheme.labelSmall!.copyWith(
          color: colors.onSurfaceVariant,
        ),
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
        child: Row(
          children: [
            Flexible(flex: 3, child: Text(update.status)),
            const SizedBox(width: 8),
            Expanded(
              flex: 2,
              child: LinearProgressIndicator(
                key: const ValueKey('fp-camera-progress-bar'),
                value: progress,
                semanticsLabel: update.status,
                minHeight: 6,
                backgroundColor: colors.surface,
                borderRadius: BorderRadius.circular(6),
              ),
            ),
            if (progress != null) ...[
              const SizedBox(width: 8),
              Text('${(progress * 100).round()}%'),
            ],
          ],
        ),
      ),
    );
  }
}

Future<List<FalsePositiveCandidate>?> showFalsePositiveReview(
  BuildContext context, {
  required List<FalsePositiveCandidate> candidates,
  required bool burst,
  bool trackReview = false,
  Map<String, String> burstKeys = const {},
  ValueListenable<CameraReviewUpdate>? cameraUpdate,
  Future<Uint8List> Function(String)? loadThumbnail,
  Future<Uint8List> Function(String)? loadContext,
  ReviewFrameLoader? loadFrame,
  ValueChanged<String>? onLocate,
  EmptyReviewPractice? practice,
}) {
  return showDialog<List<FalsePositiveCandidate>>(
    context: context,
    barrierDismissible: false,
    builder: (_) => _FalsePositiveReviewDialog(
      candidates: candidates,
      burst: burst,
      trackReview: trackReview,
      cameraUpdate: cameraUpdate,
      loadThumbnail: loadThumbnail,
      loadContext: loadContext,
      loadFrame: loadFrame,
      onLocate: onLocate,
      practice: practice,
      burstKeys: {
        for (final e in burstKeys.entries) previewPathKey(e.key): e.value,
      },
    ),
  );
}

Future<Map<String, dynamic>?> showFalsePositiveSettings(
  BuildContext context, {
  required Map<String, dynamic> settings,
  required List<Map<String, dynamic>> rules,
  required String cameraPath,
  bool practice = false,
}) {
  return showDialog<Map<String, dynamic>>(
    context: context,
    barrierDismissible: false,
    builder: (_) => _FalsePositiveSettingsDialog(
      settings: settings,
      rules: rules,
      cameraPath: cameraPath,
      practice: practice,
    ),
  );
}

class _TrackView {
  const _TrackView(this.photo, this.quality);
  final FalsePositiveCandidate photo;
  final ReviewQuality quality;

  factory _TrackView.fromMember(
    FalsePositiveCandidate track,
    Map<String, dynamic> data,
  ) {
    final photo = data['observation_id'] == track.observationId
        ? track
        : FalsePositiveCandidate.fromJson({
            ...data,
            'score': track.score,
            'seed': track.seed,
            'reason': track.reason,
            'track_id': track.trackId,
            'linked_count': track.linkedCount,
            'linked_file_count': track.linkedFileCount,
          });
    return _TrackView(
      photo,
      ReviewQuality.fromMetrics(
        photo.bbox,
        (data['width'] as num?)?.toInt(),
        (data['height'] as num?)?.toInt(),
        confidence: data['raw_det_conf'],
        sharpness: data['review_sharpness'],
        cosine: data['review_track_cosine'],
      ),
    );
  }
}

class _CandidateEntry {
  _CandidateEntry(this.index, this.candidate, this.score)
    : pathKey = previewPathKey(candidate.path),
      cardKey = ValueKey('fp-candidate-card-$index');

  final String pathKey;
  final ValueKey<String> cardKey;
  final int index;
  final FalsePositiveCandidate candidate;
  final double score;
  // The proposal ID remains the only submit key, independent of the cover
  // picked for this track or the frame currently being inspected.
  late final views = [
    for (final row in candidate.linkedViews)
      _TrackView.fromMember(candidate, row),
  ];
  late final cover = views.isEmpty
      ? _TrackView(candidate, const ReviewQuality())
      : reviewRepresentative(views, (v) => v.quality);
  late final FalsePositiveKeepSize? discardWhenKeeping = _discardWhenKeeping(
    candidate,
  );
}

enum FalsePositiveKeepSize { larger, smaller }

class FalsePositiveReviewSelection extends ListBase<FalsePositiveCandidate> {
  FalsePositiveReviewSelection({
    required Iterable<FalsePositiveCandidate> candidates,
    required this.keepSize,
  }) : _items = List<FalsePositiveCandidate>.of(candidates);

  final List<FalsePositiveCandidate> _items;
  FalsePositiveReviewSelection.frame(Iterable<FalsePositiveCandidate> boxes)
    : _items = List.of(boxes),
      keepSize = null;
  final FalsePositiveKeepSize? keepSize;

  @override
  int get length => _items.length;

  @override
  set length(int value) => _items.length = value;

  @override
  FalsePositiveCandidate operator [](int index) => _items[index];

  @override
  void operator []=(int index, FalsePositiveCandidate value) {
    _items[index] = value;
  }
}

FalsePositiveKeepSize? falsePositiveKeepSizeOf(
  List<FalsePositiveCandidate> selection,
) {
  return selection is FalsePositiveReviewSelection ? selection.keepSize : null;
}

double _bboxArea(List<double> bbox) {
  if (bbox.length < 4) return 0;
  final width = bbox[2] - bbox[0];
  final height = bbox[3] - bbox[1];
  if (!width.isFinite || !height.isFinite || width <= 0 || height <= 0) {
    return 0;
  }
  return width * height;
}

List<FalsePositiveOtherBox> _validOtherBoxes(FalsePositiveCandidate candidate) {
  return candidate.otherBoxes
      .where((box) => !box.autoExcluded && _bboxArea(box.bbox) > 0)
      .toList(growable: false);
}

int _linkedCountOf(FalsePositiveCandidate candidate) =>
    candidate.linkedCount < 1 ? 1 : candidate.linkedCount;

int _linkedFileCountOf(FalsePositiveCandidate candidate) =>
    candidate.linkedFileCount < 1 ? 1 : candidate.linkedFileCount;

String _linkedScopeLabel(FalsePositiveCandidate candidate) {
  final boxes = _linkedCountOf(candidate);
  final files = _linkedFileCountOf(candidate);
  return files > 1 ? '关联 $boxes 框 · $files 文件' : '关联 $boxes 框';
}

String _trackLabelText(String? rawTrackId) {
  final trackId = rawTrackId?.trim() ?? '';
  if (trackId.isEmpty) return '';
  if (trackId.length <= 22) return '轨迹 $trackId';
  final suffix = RegExp(r'track_(\d+)$').firstMatch(trackId);
  if (suffix != null) return '轨迹 ${suffix.group(1)}';
  return '轨迹 …${trackId.substring(trackId.length - 8)}';
}

String _trackLabel(FalsePositiveCandidate candidate) =>
    _trackLabelText(candidate.trackId);

FalsePositiveKeepSize? _discardWhenKeeping(FalsePositiveCandidate candidate) {
  if (candidate.onlyBox || _bboxArea(candidate.bbox) <= 0) return null;
  return _isCurrentBoxTheLargerOne(candidate)
      ? FalsePositiveKeepSize.smaller
      : FalsePositiveKeepSize.larger;
}

bool _isCurrentBoxTheLargerOne(FalsePositiveCandidate candidate) {
  final currentArea = _bboxArea(candidate.bbox);
  final others = _validOtherBoxes(candidate);
  if (currentArea <= 0 || others.isEmpty) return false;
  return currentArea >=
      others.map((box) => _bboxArea(box.bbox)).reduce(math.max);
}

class _FalsePositiveReviewDialog extends StatefulWidget {
  const _FalsePositiveReviewDialog({
    required this.candidates,
    required this.burst,
    required this.trackReview,
    required this.burstKeys,
    required this.cameraUpdate,
    required this.loadThumbnail,
    required this.loadContext,
    required this.loadFrame,
    required this.onLocate,
    required this.practice,
  });

  final List<FalsePositiveCandidate> candidates;
  final bool burst;
  final bool trackReview;
  final Map<String, String> burstKeys;
  final ValueListenable<CameraReviewUpdate>? cameraUpdate;
  final Future<Uint8List> Function(String)? loadThumbnail;
  final Future<Uint8List> Function(String)? loadContext;
  final ReviewFrameLoader? loadFrame;
  final ValueChanged<String>? onLocate;
  final EmptyReviewPractice? practice;

  @override
  State<_FalsePositiveReviewDialog> createState() =>
      _FalsePositiveReviewDialogState();
}

class _FalsePositiveReviewDialogState
    extends State<_FalsePositiveReviewDialog> {
  late List<_CandidateEntry> _entries;
  late Map<int, _CandidateEntry> _entriesByIndex;
  late final int _originalCount;
  late int _nextCandidateIndex;
  late Map<String, String> _burstKeys;
  late bool _trackReview;
  late final double _scoreScale;
  final Set<String> _matchedIds = <String>{};
  final Set<int> _supplementedIndexes = <int>{};
  bool _cameraResultApplied = false;
  late List<_CandidateEntry> _visibleEntries;
  late Map<Key, int> _visiblePositions;
  late int _visibleUnique;
  final Set<int> _selected = <int>{};
  final _selectedPaths = <String, int>{};
  final _selectedBursts = <String?, int>{};
  final _discardCounts = <FalsePositiveKeepSize, int>{};
  double _threshold = 0;
  double _thumbnailSize = defaultReviewThumbnailSize;
  bool _lowFirst = false;
  final _thumbnails = ReviewImageCache.thumbnails();
  final _contexts = ReviewImageCache.contexts();

  @override
  void dispose() {
    widget.cameraUpdate?.removeListener(_onCameraUpdate);
    _thumbnails.dispose();
    _contexts.dispose();
    super.dispose();
  }

  int? _activeIndex;
  String? _focusedBox;
  (int, String)? _pagedBox;

  @override
  void initState() {
    super.initState();
    _originalCount = widget.candidates.length;
    _nextCandidateIndex = _originalCount;
    _burstKeys = Map<String, String>.of(widget.burstKeys);
    _trackReview = widget.trackReview;
    _scoreScale =
        widget.candidates.any(
          (candidate) => candidate.score.isFinite && candidate.score > 1.000001,
        )
        ? 100.0
        : 1.0;
    final entries = <_CandidateEntry>[
      for (final (index, candidate) in widget.candidates.indexed)
        _CandidateEntry(index, candidate, _scoreFor(candidate, _scoreScale)),
    ];
    _entries = entries;
    _entriesByIndex = <int, _CandidateEntry>{
      for (final entry in _entries) entry.index: entry,
    };
    _sortEntries();
    if (_entries.isNotEmpty) {
      for (final entry in _entries) {
        if (!entry.candidate.seed) continue;
        _activeIndex ??= entry.index;
        if (_trackReview || !entry.candidate.onlyBox) {
          _updateSelection(entry, true);
        }
      }
      _activeIndex ??= _entries.first.index;
    }
    final cameraUpdate = widget.cameraUpdate;
    if (cameraUpdate != null) {
      final orderChanged = _mergeCameraUpdate(cameraUpdate.value);
      cameraUpdate.addListener(_onCameraUpdate);
      if (orderChanged) _sortEntries();
      if (_activeIndex == null && _entries.isNotEmpty) {
        _activeIndex = _entries.first.index;
      }
    }
    _refreshVisibleEntries();
  }

  void _onCameraUpdate() {
    final cameraUpdate = widget.cameraUpdate;
    if (!mounted || cameraUpdate == null) return;
    final update = cameraUpdate.value;
    // Only the small status widget needs rebuilding during progress ticks.
    if (_cameraResultApplied || !update.hasResult) return;
    setState(() {
      final orderChanged = _mergeCameraUpdate(update);
      if (orderChanged) {
        _sortEntries();
        _refreshVisibleEntries();
      }
    });
  }

  bool _mergeCameraUpdate(CameraReviewUpdate update) {
    if (!update.hasResult) return false;

    var orderChanged = false;
    _trackReview = _trackReview || update.trackReview;

    var burstKeysChanged = false;
    for (final entry in update.burstKeys.entries) {
      final key = previewPathKey(entry.key);
      if (_burstKeys.containsKey(key)) continue;
      _burstKeys[key] = entry.value;
      burstKeysChanged = true;
    }
    if (burstKeysChanged && _selected.isNotEmpty) {
      _rebuildSelectedBursts();
    }

    for (final id in update.matchedIds) {
      if (id.isNotEmpty && _matchedIds.add(id)) orderChanged = true;
    }

    final knownIds = <String>{
      for (final entry in _entries)
        if (entry.candidate.observationId.isNotEmpty)
          entry.candidate.observationId,
    };
    final knownEmptyIdKeys = <String>{
      for (final entry in _entries)
        if (entry.candidate.observationId.isEmpty)
          _candidateWithoutIdKey(entry.candidate),
    };
    final additions = <_CandidateEntry>[];
    for (final candidate in update.added) {
      final observationId = candidate.observationId;
      if (observationId.isNotEmpty) {
        if (!knownIds.add(observationId)) continue;
      } else if (!knownEmptyIdKeys.add(_candidateWithoutIdKey(candidate))) {
        continue;
      }
      final entry = _CandidateEntry(
        _nextCandidateIndex++,
        candidate,
        _scoreFor(candidate, _scoreScale),
      );
      _entriesByIndex[entry.index] = entry;
      _supplementedIndexes.add(entry.index);
      additions.add(entry);
    }
    if (additions.isNotEmpty) {
      _entries = <_CandidateEntry>[..._entries, ...additions];
      orderChanged = true;
    }
    if (update.finished) _cameraResultApplied = true;
    return orderChanged;
  }

  String _candidateWithoutIdKey(FalsePositiveCandidate candidate) {
    return '${previewPathKey(candidate.path)}|${candidate.frameIndex ?? ''}|'
        '${candidate.bbox.join(',')}';
  }

  bool _isDoubleMatched(_CandidateEntry entry) {
    return entry.index < _originalCount &&
        entry.candidate.observationId.isNotEmpty &&
        _matchedIds.contains(entry.candidate.observationId);
  }

  void _sortEntries() {
    final prioritizeMatches = _entries.any(_isDoubleMatched);
    final sorted = List<_CandidateEntry>.of(_entries);
    if (prioritizeMatches) {
      int tier(_CandidateEntry entry) {
        if (entry.candidate.seed) return 0;
        if (_isDoubleMatched(entry)) return 1;
        return 2;
      }

      sorted.sort((left, right) {
        final byTier = tier(left).compareTo(tier(right));
        if (byTier != 0) return byTier;
        final byScore = _lowFirst
            ? left.score.compareTo(right.score)
            : right.score.compareTo(left.score);
        if (byScore != 0) return byScore;
        return left.index.compareTo(right.index);
      });
    } else {
      sorted.sort((left, right) {
        final byScore = _lowFirst
            ? left.score.compareTo(right.score)
            : right.score.compareTo(left.score);
        if (byScore != 0) return byScore;
        if (left.candidate.seed != right.candidate.seed) {
          final seedFirst = left.candidate.seed ? -1 : 1;
          return _lowFirst ? -seedFirst : seedFirst;
        }
        return _lowFirst
            ? right.index.compareTo(left.index)
            : left.index.compareTo(right.index);
      });
    }
    _entries = List<_CandidateEntry>.unmodifiable(sorted);
  }

  void _rebuildSelectedBursts() {
    _selectedBursts.clear();
    for (final entry in _entries) {
      if (!_selected.contains(entry.index)) continue;
      for (final key in {
        entry.pathKey,
        ...entry.candidate.linkedPaths.map(previewPathKey),
      }) {
        final burst = _burstKeys[key];
        _updateCount(_selectedBursts, burst == '' ? null : burst, 1);
      }
    }
  }

  double _scoreFor(FalsePositiveCandidate candidate, double scale) {
    if (!candidate.score.isFinite) return 0;
    return (candidate.score / scale).clamp(0.0, 1.0).toDouble();
  }

  String _scoreText(_CandidateEntry entry) {
    return '${(entry.score * 100).round()}%';
  }

  void _refreshVisibleEntries() {
    final minimum = _threshold - 1e-9;
    _visibleEntries = <_CandidateEntry>[];
    _visiblePositions = <Key, int>{};
    _visibleUnique = 0;
    for (final entry in _entries) {
      if (!entry.candidate.seed && entry.score < minimum) continue;
      _visiblePositions[entry.cardKey] = _visibleEntries.length;
      _visibleEntries.add(entry);
      if (entry.candidate.onlyBox) _visibleUnique++;
    }
  }

  void _updateSelection(_CandidateEntry entry, bool selected) {
    final changed = selected
        ? _selected.add(entry.index)
        : _selected.remove(entry.index);
    if (!changed) return;
    final change = selected ? 1 : -1;
    for (final key in {
      entry.pathKey,
      ...entry.candidate.linkedPaths.map(previewPathKey),
    }) {
      final burst = _burstKeys[key];
      _updateCount(_selectedPaths, key, change);
      _updateCount(_selectedBursts, burst == '' ? null : burst, change);
    }
    final keepSize = entry.discardWhenKeeping;
    if (keepSize != null) _updateCount(_discardCounts, keepSize, change);
  }

  void _updateCount<T>(Map<T, int> counts, T key, int change) {
    final count = (counts[key] ?? 0) + change;
    if (count == 0) {
      counts.remove(key);
    } else {
      counts[key] = count;
    }
  }

  void _resetSelection() {
    _selected.clear();
    _selectedPaths.clear();
    _selectedBursts.clear();
    _discardCounts.clear();
  }

  Iterable<_CandidateEntry> get _selectedEntries =>
      _entries.where((entry) => _selected.contains(entry.index));

  int _impactBoxCountFor(Iterable<_CandidateEntry> entries) {
    var total = 0;
    for (final entry in entries) {
      total += _linkedCountOf(entry.candidate);
    }
    return total;
  }

  void _keepSize(FalsePositiveKeepSize keepSize) {
    final discard = [
      for (final entry in _selectedEntries)
        if (entry.discardWhenKeeping == keepSize) entry.candidate,
    ];
    if (discard.isEmpty) return;
    Navigator.of(context).pop<List<FalsePositiveCandidate>>(
      FalsePositiveReviewSelection(candidates: discard, keepSize: keepSize),
    );
  }

  void _setThreshold(double value) {
    final next = value.clamp(0.0, 1.0).toDouble();
    if (next == _threshold) return;
    setState(() {
      _threshold = next;
      _refreshVisibleEntries();
      for (final index in _selected.toList(growable: false)) {
        final entry = _entriesByIndex[index]!;
        if (!_visiblePositions.containsKey(entry.cardKey)) {
          _updateSelection(entry, false);
        }
      }
      final active = _entriesByIndex[_activeIndex];
      if (active != null && !_visiblePositions.containsKey(active.cardKey)) {
        _activeIndex = _visibleEntries.isEmpty
            ? null
            : _visibleEntries.first.index;
      }
    });
  }

  Future<void> _selectAll(List<_CandidateEntry> visible, int unique) async {
    if (visible.isEmpty) return;
    var includeUnique = false;
    if (unique > 0) {
      final choice = await showDialog<bool>(
        context: context,
        builder: (_) => _SelectAllDialog(
          total: visible.length,
          unique: unique,
          practiceSteps: widget.practice == EmptyReviewPractice.markEmpty
              ? _practiceSteps
              : null,
        ),
      );
      // Dismissing the dialog leaves manual selections untouched.
      if (!mounted || choice == null) return;
      includeUnique = choice;
    }
    setState(() {
      _resetSelection();
      for (final entry in visible) {
        if (includeUnique || !entry.candidate.onlyBox) {
          _updateSelection(entry, true);
        }
      }
    });
  }

  int get _practiceSteps => widget.burst || _trackReview ? 4 : 5;

  ReviewGuideStep? _guideFor(int visible, int unique, int? groupCount) {
    if (widget.practice == null) return null;
    if (widget.practice == EmptyReviewPractice.keepAnimal) {
      return const ReviewGuideStep(
        1,
        1,
        'fp-review-cancel',
        '鹿是有效目标。点「取消」，再右击右侧的树框。',
      );
    }
    if (visible - unique < 2) {
      return ReviewGuideStep(
        1,
        _practiceSteps,
        'fp-threshold-slider',
        _trackReview ? '调低相似度阈值，查看另一条轨迹。' : '把相似度阈值调低，显示更多候选框。',
      );
    }
    if (_trackReview) {
      return _selected.length < 2
          ? const ReviewGuideStep(
              1,
              4,
              'fp-select-all',
              '只预选了指定的样本。逐条核对两张代表图，确认都是树干后点「全选」。',
            )
          : ReviewGuideStep(
              2,
              4,
              'fp-batch-submit',
              '每张代表图可能关联多个框。这两条轨迹共影响 ${_impactBoxCountFor(_selectedEntries)} 个框，点「批量标空」核对范围。',
            );
    }
    if (_selected.length < 2) {
      return ReviewGuideStep(
        1,
        _practiceSteps,
        'fp-select-all',
        '核对树框后，点「全选」选择当前显示的误检框。',
      );
    }
    final total = widget.burst || groupCount == 1 ? 4 : 5;
    return ReviewGuideStep(
      3,
      total,
      'fp-batch-submit',
      '已选 ${_selected.length} 个框。点「批量标空」，在下一步核对名单。',
    );
  }

  void _invertSelection(List<_CandidateEntry> visible) {
    if (visible.isEmpty) return;
    setState(() {
      for (final entry in visible) {
        if (entry.candidate.onlyBox) continue;
        _updateSelection(entry, !_selected.contains(entry.index));
      }
    });
  }

  void _clearSelection() {
    if (_selected.isEmpty) return;
    setState(_resetSelection);
  }

  void _toggleCandidate(_CandidateEntry entry, bool? value) {
    setState(() => _updateSelection(entry, value == true));
  }

  void _openOriginal(
    _CandidateEntry entry,
    FalsePositiveCandidate candidate, {
    bool focusTarget = false,
  }) {
    final load = widget.loadFrame;
    if (load != null && (focusTarget || candidate != entry.candidate)) {
      unawaited(
        showReviewFrameDialog(
          context,
          title: candidate.filename,
          focusTarget: focusTarget,
          load: () => load(candidate.observationId),
        ),
      );
      return;
    }
    unawaited(
      showDialog<void>(
        context: context,
        builder: (_) => _OriginalLocationDialog(candidate: candidate),
      ),
    );
  }

  // Null means we cannot establish the burst for every selected file.
  int? get _groupCount {
    if (_selected.isEmpty) return 0;
    if (widget.burst || (!_trackReview && _selected.length == 1)) {
      return 1;
    }
    if (_trackReview &&
        _selectedEntries.any(
          (e) =>
              e.candidate.linkedFileCount > 1 &&
              e.candidate.linkedPaths.length < e.candidate.linkedFileCount,
        )) {
      return null;
    }
    if (_selectedPaths.length == 1 && _selectedPaths.keys.single.isNotEmpty) {
      return 1;
    }
    return _selectedBursts.containsKey(null) ? null : _selectedBursts.length;
  }

  Future<void> _confirmAndSubmit() async {
    final chosen = _selectedEntries.toList(growable: false);
    if (chosen.isEmpty) return;
    final groupCount = _groupCount;
    final impactBoxes = _impactBoxCountFor(chosen);
    final summaries = <_BatchCandidateSummary>[
      for (final entry in chosen)
        _BatchCandidateSummary(
          filename: _displayFilename(entry.cover.photo),
          scoreText: _scoreText(entry),
          onlyBox: entry.candidate.onlyBox,
          linkedCount: _linkedCountOf(entry.candidate),
          linkedFileCount: _linkedFileCountOf(entry.candidate),
          trackId: entry.candidate.trackId,
        ),
    ];
    final accepted = await showDialog<bool>(
      context: context,
      barrierDismissible: false,
      builder: (_) => _BatchFalsePositiveConfirmDialog(
        candidates: summaries,
        groupCount: groupCount,
        practice: widget.practice != null,
        trackReview: _trackReview,
        impactBoxes: impactBoxes,
        fileCount: _selectedPaths.length,
      ),
    );
    if (!mounted || accepted != true) return;
    Navigator.of(context).pop<List<FalsePositiveCandidate>>(
      <FalsePositiveCandidate>[for (final entry in chosen) entry.candidate],
    );
  }

  @override
  Widget build(BuildContext context) {
    final visible = _visibleEntries;
    final active = _entriesByIndex[_activeIndex];
    final stacks = ReviewStacks(visible, [
      if (widget.practice == null)
        for (final e in visible)
          for (final c in [e.candidate, ...e.views.map((v) => v.photo)])
            ReviewBox(e, c.observationId, c.path, c.bbox, frame: c.frameIndex),
    ]);
    final activeGroups = stacks.byOwner[active];
    final focused =
        activeGroups
            ?.expand((g) => g)
            .where((b) => b.owner == active && b.id == _focusedBox)
            .firstOrNull ??
        activeGroups?.first.where((b) => b.owner == active).firstOrNull;
    final displayedId = _pagedBox?.$1 == active?.index
        ? _pagedBox?.$2 ?? focused?.id
        : focused?.id;
    final currentView = focused == null ? active?.cover : _stackView(focused);

    final threshold = '${(_threshold * 100).round()}%';
    final unique = _visibleUnique;
    final count = _groupCount;
    final guide = _guideFor(visible.length, unique, count);
    final impactBoxes = _trackReview
        ? _impactBoxCountFor(_selectedEntries)
        : _selected.length;
    // Each representative is already one distinct server-side track. IDs
    // such as "1" can be reused independently by several clips.
    final impactTracks = _selected.length;
    final originalDecodeWidth =
        (MediaQuery.sizeOf(context).width *
                MediaQuery.devicePixelRatioOf(context))
            .ceil()
            .clamp(480, 1600)
            .toInt();
    final narrow = MediaQuery.sizeOf(context).width < 640;
    return BatchReviewLayout(
      dialogKey: const ValueKey('fp-review-dialog'),
      title: _trackReview
          ? widget.burst
                ? '连拍组联动标空复核'
                : '同机位联动标空复核'
          : widget.burst
          ? '连拍相似框复核'
          : '机位相似框复核',
      guide: guide,
      subtitle: guide == null
          ? _trackReview
                ? '显示 ${visible.length} / ${_entries.length} 条轨迹 · 勾选代表图将联动整条轨迹'
                : '显示 ${visible.length} / ${_entries.length} 个目标框 · 黄色为当前框，青色为同帧其他框'
          : '练习 · 不会修改真实标注',
      closeTooltip: '关闭复核',
      controls: BatchReviewControls(
        prefix: 'fp',
        guide: guide,
        leading: SizedBox(
          width: narrow ? double.infinity : 336,
          child: Row(
            children: [
              Text('相似度阈值', style: Theme.of(context).textTheme.labelLarge),
              Expanded(
                child: guideAction(
                  guide,
                  'fp-threshold-slider',
                  Slider(
                    key: const ValueKey('fp-threshold-slider'),
                    value: _threshold,
                    divisions: 20,
                    label: threshold,
                    semanticFormatterCallback: (value) =>
                        '${(value * 100).round()}%',
                    onChanged: _entries.isEmpty ? null : _setThreshold,
                  ),
                ),
              ),
              SizedBox(
                width: 44,
                child: Text(
                  threshold,
                  key: const ValueKey('fp-threshold-value'),
                  textAlign: TextAlign.end,
                  style: Theme.of(context).textTheme.labelLarge,
                ),
              ),
            ],
          ),
        ),
        lowFirst: _lowFirst,
        onSort: () => setState(() {
          _lowFirst = !_lowFirst;
          _sortEntries();
          _refreshVisibleEntries();
        }),
        thumbnailSize: _thumbnailSize,
        onSize: (size) => setState(() => _thumbnailSize = size),
        onAll: visible.isEmpty ? null : () => _selectAll(visible, unique),
        onInvert: visible.length > unique
            ? () => _invertSelection(visible)
            : null,
        onClear: _selected.isEmpty ? null : _clearSelection,
        selectedCount: impactBoxes,
        badges: [
          if (widget.cameraUpdate case final updates?)
            ValueListenableBuilder<CameraReviewUpdate>(
              key: const ValueKey('fp-camera-status'),
              valueListenable: updates,
              builder: (_, update, _) => _CameraReviewStatus(update),
            ),
          if (_trackReview)
            ReviewChip(
              key: const ValueKey('fp-track-impact'),
              label: '总影响 $impactBoxes 框 / $impactTracks 轨迹',
              emphasized: true,
            ),
          if (unique > 0) ReviewChip(label: '唯一有效框 $unique', warning: true),
        ],
        description: _trackReview
            ? unique > 0
                  ? '含唯一有效框，标空后对应画面可能不再有目标。'
                  : '勾选要一并标空的相似目标。同一轨迹只显示一张代表图。'
            : unique > 0
            ? '全选时可选择是否包含唯一有效框，反选仍会跳过。'
            : '按相似度排序 · 点击缩略图查看原图，勾选要标空的框。',
      ),
      targets: _entries.isEmpty
          ? const _ReviewEmptyState()
          : OverlapGallery<_CandidateEntry>(
              groups: activeGroups,
              focused: displayedId,
              image: _stackImage,
              onFocus: (b) => setState(() {
                _activeIndex = b.owner.index;
                _focusedBox = b.id;
                _pagedBox = null;
              }),
              onZoom: (b) => _openOriginal(
                b.owner,
                _stackView(b).photo,
                focusTarget: true,
              ),
              onApply: (decision) async {
                final ids = decision.empty.toSet();
                final group = activeGroups
                    ?.where((g) => g.any((b) => b.id == displayedId))
                    .firstOrNull;
                if (group == null || ids.isEmpty) return;
                final chosen = group
                    .where((b) => ids.contains(b.id))
                    .map((b) => _stackView(b).photo)
                    .toList();
                if (chosen.length == ids.length) {
                  Navigator.pop<List<FalsePositiveCandidate>>(
                    context,
                    FalsePositiveReviewSelection.frame(chosen),
                  );
                }
              },
              grid: _buildCandidateGrid(stacks),
            ),
      preview: active == null
          ? null
          : TrackPhotoPager<_TrackView>(
              key: ValueKey((active.candidate.observationId, focused?.id)),
              members: active.views,
              representative: currentView!,
              onViewChanged: (v) => setState(
                () => _pagedBox = (active.index, v.photo.observationId),
              ),
              id: (view) => view.photo.observationId,
              builder: (view, controls) => _buildReviewPreview(
                key: ValueKey(
                  MediaQuery.sizeOf(context).width >= 888
                      ? 'fp-wide-preview'
                      : 'fp-stacked-preview',
                ),
                candidate: view.photo,
                onSecondaryTapUp: reviewLocationHandler(
                  context,
                  view.photo.observationId,
                  widget.onLocate,
                ),
                trackControls: controls,
                contextImage: view.photo == active.candidate
                    ? null
                    : _contextImage(view.photo),
                scoreText: _scoreText(active),
                selected: _selected.contains(active.index),
                cacheWidth: originalDecodeWidth,
                detailThumbnail: _crop(active, 100, view.photo),
                trackReview: _trackReview,
                onOpenOriginal: () =>
                    _openOriginal(active, view.photo, focusTarget: true),
              ),
            ),
      footer: _buildFooter(
        context,
        _selected.length,
        _selectedPaths.length,
        count,
        guide,
        impactBoxes: impactBoxes,
        impactTracks: impactTracks,
        canKeepLarger: _discardCounts.containsKey(FalsePositiveKeepSize.larger),
        canKeepSmaller: _discardCounts.containsKey(
          FalsePositiveKeepSize.smaller,
        ),
      ),
    );
  }

  Widget? _contextImage(FalsePositiveCandidate photo) {
    final load = widget.loadContext;
    if (load == null) return null;
    final id = photo.observationId;
    final future = _contexts.load(id, load);
    return ReviewImage(
      key: ValueKey('fp-view-$id'),
      future: future,
      retryLabel: '重新加载图片',
      onRetry: () => setState(() => _contexts.evict(id)),
    );
  }

  Widget _crop(
    _CandidateEntry entry,
    double height, [
    FalsePositiveCandidate? view,
  ]) {
    final candidate = view ?? entry.cover.photo;
    final load = widget.loadThumbnail;
    final id = candidate.observationId;
    final fallback = _ImageBoxCrop(
      path: candidate.previewPath ?? candidate.path,
      previewBytes: candidate.previewBytes,
      bbox: candidate.bbox,
      width: double.infinity,
      height: height,
      decodeWidth: math.max(
        240,
        (_thumbnailSize * MediaQuery.devicePixelRatioOf(context)).round(),
      ),
    );
    // Decode the saved crop at thumbnail resolution, not an enlarged region
    // of a tiny full-frame image. Older candidates still have a local preview.
    if (load == null ||
        (!id.startsWith('dinov3:') && candidate == entry.candidate)) {
      return fallback;
    }
    final future = _thumbnails.load(id, load);
    return ColoredBox(
      color: Theme.of(context).colorScheme.surfaceContainerHighest,
      child: ReviewImage(
        key: ValueKey(id),
        future: future,
        decodeWidth: math.max(
          64,
          (_thumbnailSize * MediaQuery.devicePixelRatioOf(context)).round(),
        ),
        fallback: fallback,
      ),
    );
  }

  _TrackView _stackView(ReviewBox<_CandidateEntry> b) {
    return b.owner.views
            .where((v) => v.photo.observationId == b.id)
            .firstOrNull ??
        _TrackView(b.owner.candidate, const ReviewQuality());
  }

  Widget _stackImage(ReviewBox<_CandidateEntry> b) =>
      _crop(b.owner, 130, _stackView(b).photo);

  Widget _buildCandidateGrid(ReviewStacks<_CandidateEntry> stacks) {
    final visible = stacks.cards;
    if (visible.isEmpty) {
      return const Center(child: Text('没有达到当前相似度阈值的候选框。'));
    }
    final positions = stacks.cardGroups.isEmpty
        ? _visiblePositions
        : {for (final (i, e) in visible.indexed) e.cardKey: i};
    return GridView.builder(
      key: const ValueKey('fp-grid-scroll'),
      findChildIndexCallback: (key) => positions[key],
      padding: const EdgeInsets.only(bottom: 6),
      gridDelegate: reviewGrid(_thumbnailSize),
      itemCount: visible.length,
      addAutomaticKeepAlives: false,
      scrollCacheExtent: const ScrollCacheExtent.pixels(120),
      itemBuilder: (context, index) {
        final cover = visible[index];
        final group = stacks.cardGroups[cover];
        final entry =
            group
                ?.where(
                  (b) =>
                      b.owner.index == _activeIndex &&
                      stacks.coverFor[b.owner] == cover,
                )
                .firstOrNull
                ?.owner ??
            cover;
        final candidate = entry.candidate;
        final scheme = Theme.of(context).colorScheme;
        final theme = Theme.of(context).textTheme;
        final others = _validOtherBoxes(candidate).length;
        final filename = _displayFilename(entry.cover.photo);
        final height = reviewImageHeight(_thumbnailSize);
        final reason = _reason(candidate);
        final score = _scoreText(entry);
        final linkedScope = _linkedScopeLabel(candidate);
        final trackLabel = _trackLabel(candidate);
        final doubleMatched = _isDoubleMatched(entry);
        final supplemented = _supplementedIndexes.contains(entry.index);
        return reviewStackCard(
          group: group,
          image: _stackImage,
          child: ReviewTile(
            key: entry.cardKey,
            active: _activeIndex == entry.index,
            selected: _selected.contains(entry.index),
            onTap: () => setState(() {
              _activeIndex = entry.index;
              _pagedBox = null;
            }),
            onCtrlTap: () =>
                _openOriginal(entry, entry.cover.photo, focusTarget: true),
            onSecondaryTapUp: reviewLocationHandler(
              context,
              entry.cover.photo.observationId,
              widget.onLocate,
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                SizedBox(
                  height: height,
                  child: Stack(
                    fit: StackFit.expand,
                    children: [
                      KeyedSubtree(
                        key: ValueKey('fp-candidate-crop-${entry.index}'),
                        child: _crop(entry, height),
                      ),
                      Positioned(
                        left: 0,
                        top: 0,
                        child: ReviewTileCheckbox(
                          checkboxKey: ValueKey(
                            'fp-candidate-checkbox-${entry.index}',
                          ),
                          label: '选择 $filename',
                          value: _selected.contains(entry.index),
                          onChanged: (v) => _toggleCandidate(entry, v),
                        ),
                      ),
                      Positioned(
                        right: 2,
                        top: 2,
                        child: Material(
                          color: scheme.surface.withValues(alpha: .9),
                          shape: const CircleBorder(),
                          child: IconButton(
                            key: ValueKey(
                              'fp-candidate-original-${entry.index}',
                            ),
                            tooltip: '查看原图位置',
                            onPressed: () =>
                                _openOriginal(entry, entry.cover.photo),
                            visualDensity: VisualDensity.compact,
                            icon: const Icon(
                              Icons.open_in_full_rounded,
                              size: 16,
                            ),
                          ),
                        ),
                      ),
                      Positioned(
                        left: 4,
                        bottom: 4,
                        right: 4,
                        child: Align(
                          alignment: Alignment.bottomLeft,
                          child: ReviewChip(
                            label: doubleMatched
                                ? '双重命中 $score'
                                : supplemented
                                ? '背景补查 $score'
                                : '相似度 $score',
                            emphasized: !supplemented,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
                Expanded(
                  child: Padding(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 6,
                      vertical: 4,
                    ),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Tooltip(
                          message: candidate.path,
                          child: Text(
                            filename,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: theme.labelMedium,
                          ),
                        ),
                        Tooltip(
                          message: reason,
                          child: Text(
                            '匹配理由：$reason',
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: theme.labelSmall?.copyWith(
                              color: scheme.onSurfaceVariant,
                            ),
                          ),
                        ),
                        const SizedBox(height: 3),
                        if (candidate.onlyBox)
                          const ReviewChip(label: '唯一有效框', warning: true)
                        else if (_trackReview && candidate.seed)
                          const ReviewChip(label: '代表', emphasized: true)
                        else if (others > 0)
                          ReviewChip(label: '同帧其它框 $others')
                        else if (candidate.seed)
                          const ReviewChip(label: '当前选中框', emphasized: true)
                        else if (candidate.species.isNotEmpty)
                          ReviewChip(label: candidate.species),
                        if (_trackReview)
                          Tooltip(
                            message: <String>[
                              '关联 ${_linkedCountOf(candidate)} 框 · '
                                  '${_linkedFileCountOf(candidate)} 文件',
                              if (candidate.trackId?.trim().isNotEmpty == true)
                                '轨迹 ${candidate.trackId!.trim()}',
                              if (candidate.onlyBox) '所在画面唯一有效框',
                            ].join('\n'),
                            child: Text(
                              <String>[
                                linkedScope,
                                if (trackLabel.isNotEmpty) trackLabel,
                              ].join(' · '),
                              key: ValueKey('fp-track-links-${entry.index}'),
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: theme.labelSmall?.copyWith(
                                color: scheme.primary,
                                fontWeight: FontWeight.w600,
                              ),
                            ),
                          )
                        else if (candidate.seed &&
                            (candidate.onlyBox || others > 0))
                          Text(
                            '当前选中框',
                            style: theme.labelSmall?.copyWith(
                              color: scheme.primary,
                            ),
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                          ),
                      ],
                    ),
                  ),
                ),
              ],
            ),
          ),
        );
      },
    );
  }

  Widget _buildFooter(
    BuildContext context,
    int selectedCount,
    int fileCount,
    int? groupCount,
    ReviewGuideStep? guide, {
    required int impactBoxes,
    required int impactTracks,
    required bool canKeepLarger,
    required bool canKeepSmaller,
  }) {
    final scheme = Theme.of(context).colorScheme;
    final trackReview = _trackReview;
    final submitBoxes = trackReview ? impactBoxes : selectedCount;
    final selectedText = Text(
      selectedCount == 0
          ? '尚未选择目标'
          : trackReview
          ? '已选 $selectedCount 项 · 总影响 $impactBoxes 框 / $impactTracks 轨迹'
          : '已选 $selectedCount 框 · $fileCount 文件 · ${groupCount == null
                ? "分组待核对"
                : groupCount == 1
                ? "同一连拍组"
                : "$groupCount 个连拍组"}',
      maxLines: 1,
      overflow: TextOverflow.ellipsis,
      key: const ValueKey('fp-selected-count'),
      style: Theme.of(
        context,
      ).textTheme.bodyMedium?.copyWith(color: scheme.onSurfaceVariant),
    );
    final cancelButton = guideAction(
      guide,
      'fp-review-cancel',
      TextButton(
        key: const ValueKey('fp-review-cancel'),
        onPressed: () => Navigator.of(context).pop(),
        child: const Text('取消'),
      ),
    );
    Widget keepButton(
      FalsePositiveKeepSize keepSize, {
      required bool enabled,
      required String key,
      required String label,
      required IconData icon,
    }) {
      return guideAction(
        guide,
        key,
        FilledButton.icon(
          key: ValueKey(key),
          onPressed: selectedCount == 0 || !enabled
              ? null
              : () => _keepSize(keepSize),
          icon: Icon(icon, size: 18),
          label: Text(label),
        ),
      );
    }

    final keepLarger = keepButton(
      FalsePositiveKeepSize.larger,
      enabled: canKeepLarger,
      key: 'fp-keep-larger',
      label: '保留大框',
      icon: Icons.crop_free_rounded,
    );
    final keepSmaller = keepButton(
      FalsePositiveKeepSize.smaller,
      enabled: canKeepSmaller,
      key: 'fp-keep-smaller',
      label: '保留小框',
      icon: Icons.crop_square_rounded,
    );
    Widget submitButton({bool compact = false}) => guideAction(
      guide,
      'fp-batch-submit',
      FilledButton.icon(
        key: const ValueKey('fp-batch-submit'),
        onPressed:
            selectedCount == 0 ||
                (guide != null && guide.target != 'fp-batch-submit')
            ? null
            : () => unawaited(_confirmAndSubmit()),
        style: FilledButton.styleFrom(
          backgroundColor: scheme.error,
          foregroundColor: scheme.onError,
          disabledBackgroundColor: scheme.onSurface.withValues(alpha: 0.12),
          disabledForegroundColor: scheme.onSurface.withValues(alpha: 0.38),
          padding: compact ? const EdgeInsets.symmetric(horizontal: 12) : null,
          visualDensity: compact ? VisualDensity.compact : null,
        ),
        icon: const Icon(Icons.block_rounded, size: 18),
        label: Text('批量标空（$submitBoxes 框）'),
      ),
    );
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 10, 16, 10),
      child: LayoutBuilder(
        builder: (context, constraints) {
          if (constraints.maxWidth >= 380) {
            return Row(
              children: [
                Expanded(child: selectedText),
                cancelButton,
                if (!trackReview) ...[
                  const SizedBox(width: 8),
                  keepLarger,
                  const SizedBox(width: 8),
                  keepSmaller,
                ],
                const SizedBox(width: 8),
                submitButton(),
              ],
            );
          }
          return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              selectedText,
              const SizedBox(height: 6),
              Row(
                children: [
                  cancelButton,
                  const SizedBox(width: 8),
                  Expanded(child: submitButton(compact: true)),
                ],
              ),
              if (!trackReview) ...[
                const SizedBox(height: 6),
                Row(
                  children: [
                    Expanded(child: keepLarger),
                    const SizedBox(width: 8),
                    Expanded(child: keepSmaller),
                  ],
                ),
              ],
            ],
          );
        },
      ),
    );
  }
}

class _ReviewEmptyState extends StatelessWidget {
  const _ReviewEmptyState();

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(24),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(
              Icons.check_circle_outline_rounded,
              size: 44,
              color: scheme.onSurfaceVariant,
            ),
            const SizedBox(height: 10),
            Text('没有可复核的相似框', style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 4),
            Text(
              '可关闭此窗口后继续处理。',
              style: Theme.of(
                context,
              ).textTheme.bodySmall?.copyWith(color: scheme.onSurfaceVariant),
            ),
          ],
        ),
      ),
    );
  }
}

String _reason(FalsePositiveCandidate candidate) {
  final reason = candidate.reason.trim();
  return reason.isEmpty ? '未提供说明' : reason.replaceFirst('跨事件同位置', '同机位同位置');
}

Widget _buildReviewPreview({
  required Key key,
  required GestureTapUpCallback? onSecondaryTapUp,
  required Widget? trackControls,
  required Widget? contextImage,
  required FalsePositiveCandidate candidate,
  required String scoreText,
  required bool selected,
  required int cacheWidth,
  required Widget detailThumbnail,
  required bool trackReview,
  required VoidCallback onOpenOriginal,
}) {
  final filename = _displayFilename(candidate);
  final species = candidate.species.trim();
  final reason = _reason(candidate);
  final otherBoxes = _validOtherBoxes(candidate);
  final isVideo = _isVideoCandidate(candidate);
  final frameLabel = candidate.frameIndex != null
      ? '帧 ${candidate.frameIndex}'
      : isVideo
      ? '视频帧'
      : '整图';
  final similarity = '相似度 $scoreText';
  final trackId = candidate.trackId?.trim() ?? '';
  final subtitle = [
    selected ? '已选' : '未选',
    if (species.isNotEmpty) species,
    if (trackReview) '关联 ${_linkedCountOf(candidate)} 框',
    frameLabel,
    similarity,
  ].join(' · ');
  final fileDetails = <String>[
    '完整路径：${candidate.path.trim().isEmpty ? '未知' : candidate.path}',
    '机位：${_cameraPathFor(candidate.path)}',
    '类型：${isVideo ? '视频' : '照片'}',
    '帧：${candidate.frameIndex ?? (isVideo ? '未提供' : '整图')}',
    '物种：${species.isEmpty ? '未标注' : species}',
    '相似度：$scoreText',
    '匹配原因：$reason',
    if (trackReview) '关联框数：${_linkedCountOf(candidate)}',
    if (trackReview) '关联文件数：${_linkedFileCountOf(candidate)}',
    if (trackReview) '轨迹：${trackId.isEmpty ? '未记录' : trackId}',
    if (candidate.onlyBox) '唯一有效框：是',
    if (contextImage == null) '同帧其他有效框：${otherBoxes.length}',
  ].join('\n');
  final legendNote = contextImage != null
      ? '同轨迹'
      : candidate.onlyBox
      ? '唯一有效框'
      : otherBoxes.isEmpty
      ? '未发现同帧其他有效框'
      : '另有 ${otherBoxes.length} 个有效框';
  final photo =
      contextImage ??
      _OriginalImageWithBox(
        candidate: candidate,
        cacheWidth: cacheWidth,
        showBoxLabels: false,
        showLegend: false,
        focusTarget: true,
        showToolbar: false,
      );
  return ReviewPreviewPane(
    key: key,
    filename: filename,
    subtitle: subtitle,
    fileDetails: fileDetails,
    isVideo: isVideo,
    infoKey: const ValueKey('fp-file-info'),
    expandKey: const ValueKey('fp-expand-preview'),
    onSecondaryTapUp: onSecondaryTapUp,
    expandLabel: '放大查看',
    onExpand: onOpenOriginal,
    trackControls: trackControls,
    photo: photo,
    legendNote: legendNote,
    currentLabel: '当前框',
    otherLabel: otherBoxes.isEmpty && contextImage == null ? null : '同帧其他框',
    currentColor: _candidateBoxColor,
    otherColor: _otherValidBoxColor,
    detailsBuilder: (context, width, height, scale) => ReviewPreviewDetail(
      width: width,
      height: height,
      scale: scale,
      thumbnail: KeyedSubtree(
        key: const ValueKey('fp-preview-detail-thumbnail'),
        child: detailThumbnail,
      ),
      title: '匹配原因',
      description: reason,
      onExpand: onOpenOriginal,
    ),
  );
}

class _SelectAllDialog extends StatelessWidget {
  const _SelectAllDialog({
    required this.total,
    required this.unique,
    required this.practiceSteps,
  });

  final int total;
  final int unique;
  final int? practiceSteps;

  @override
  Widget build(BuildContext context) {
    final guide = practiceSteps == null
        ? null
        : ReviewGuideStep(
            2,
            practiceSteps!,
            'fp-select-all-preserve',
            '建议点「保留单个框」，只选其余 ${total - unique} 个框。',
          );
    return AlertDialog(
      key: const ValueKey('fp-select-all-dialog'),
      title: const NeriDialogTitle(
        icon: Icons.shield_outlined,
        title: '是否包含唯一有效框？',
      ),
      content: SizedBox(
        width: 446,
        child: SingleChildScrollView(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              if (guide != null) ...[
                ReviewGuideBar(guide),
                const SizedBox(height: 12),
              ],
              Text(
                '当前显示 $total 个框，其中 $unique 个是所在画面唯一的有效框。将它们标空后，对应画面就没有有效框了。',
              ),
              const SizedBox(height: 10),
              Text(
                total == unique
                    ? '选择「保留单个框」会清空当前勾选。「确认全选」会选中全部 $total 个框。'
                    : '「保留单个框」只选其余 ${total - unique} 个框。「确认全选」会选中全部 $total 个框。',
              ),
            ],
          ),
        ),
      ),
      actions: [
        TextButton(
          key: const ValueKey('fp-select-all-cancel'),
          onPressed: () => Navigator.of(context).pop(),
          child: const Text('取消'),
        ),
        OutlinedButton(
          key: const ValueKey('fp-select-all-include'),
          onPressed: () => Navigator.of(context).pop(true),
          child: const Text('确认全选'),
        ),
        guideAction(
          guide,
          'fp-select-all-preserve',
          FilledButton(
            key: const ValueKey('fp-select-all-preserve'),
            onPressed: () => Navigator.of(context).pop(false),
            child: const Text('保留单个框'),
          ),
        ),
      ],
    );
  }
}

class _BatchCandidateSummary {
  const _BatchCandidateSummary({
    required this.filename,
    required this.scoreText,
    this.onlyBox = false,
    this.linkedCount = 1,
    this.linkedFileCount = 1,
    this.trackId,
  });

  final String filename;
  final String scoreText;
  final bool onlyBox;
  final int linkedCount;
  final int linkedFileCount;
  final String? trackId;

  int get effectiveLinkedCount => linkedCount < 1 ? 1 : linkedCount;

  int get effectiveLinkedFileCount => linkedFileCount < 1 ? 1 : linkedFileCount;

  String get linkedLabel => effectiveLinkedFileCount > 1
      ? '关联 $effectiveLinkedCount 框 · $effectiveLinkedFileCount 文件'
      : '关联 $effectiveLinkedCount 框';

  String get trackLabel => _trackLabelText(trackId);
}

class _BatchFalsePositiveConfirmDialog extends StatefulWidget {
  const _BatchFalsePositiveConfirmDialog({
    required this.candidates,
    required this.groupCount,
    required this.practice,
    this.trackReview = false,
    this.impactBoxes = 0,
    this.fileCount = 0,
  });

  final List<_BatchCandidateSummary> candidates;
  final int? groupCount;
  final bool practice;
  final bool trackReview;
  final int impactBoxes;
  final int fileCount;

  @override
  State<_BatchFalsePositiveConfirmDialog> createState() =>
      _BatchFalsePositiveConfirmDialogState();
}

class _BatchFalsePositiveConfirmDialogState
    extends State<_BatchFalsePositiveConfirmDialog> {
  bool _crossConfirmed = false;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final count = widget.candidates.length;
    final trackReview = widget.trackReview;
    final affectedBoxes = trackReview && widget.impactBoxes > 0
        ? widget.impactBoxes
        : count;
    final needsCheck = widget.groupCount != 1;
    final unknown = widget.groupCount == null;
    final previewCount = math.min(4, count);
    final uniqueCount = widget.candidates
        .where((candidate) => candidate.onlyBox)
        .length;
    final total = (needsCheck ? 5 : 4) - (trackReview ? 1 : 0);
    final guide = !widget.practice
        ? null
        : needsCheck && !_crossConfirmed
        ? ReviewGuideStep(
            total - 1,
            total,
            'fp-confirm-cross-group',
            trackReview
                ? '这两条轨迹来自不同分组。核对各组的关联框和文件后，勾选下方确认项。'
                : '所选框跨越连拍组。核对每组后，勾选下方确认项。',
          )
        : ReviewGuideStep(
            total,
            total,
            'fp-confirm-batch',
            trackReview
                ? '点「确认联动标空」，只标空所选轨迹的关联框，保留鹿框。'
                : '检查文件和数量，点「确认标空」完成这项练习。',
          );
    return AlertDialog(
      key: const ValueKey('fp-confirm-dialog'),
      title: Text(trackReview ? '确认联动标空（$affectedBoxes 框）' : '确认标空（$count 框）'),
      content: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 440),
        child: RoundedScrollViewport.singleChild(
          radius: 12,
          padding: EdgeInsets.symmetric(
            horizontal: guide == null ? 0 : 5,
            vertical: 6,
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              if (guide != null) ...[
                ReviewGuideBar(guide),
                const SizedBox(height: 12),
              ],
              Text(
                trackReview
                    ? '将联动标空 ${widget.fileCount} 个文件中 $count 条轨迹的 $affectedBoxes 个框。请核对以下目标。'
                    : '将把 $count 个框标记为空 / 误检。请确认名单：',
              ),
              const SizedBox(height: 10),
              for (final candidate in widget.candidates.take(previewCount))
                Padding(
                  padding: const EdgeInsets.only(bottom: 6),
                  child: Row(
                    children: [
                      Icon(
                        Icons.crop_square_rounded,
                        size: 16,
                        color: scheme.onSurfaceVariant,
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          trackReview
                              ? '${candidate.filename} · ${candidate.linkedLabel}'
                                    '${candidate.onlyBox ? ' · 唯一有效框' : ''}'
                                    '${candidate.trackLabel.isEmpty ? '' : ' · ${candidate.trackLabel}'}'
                              : '${candidate.filename} · 相似度 ${candidate.scoreText}'
                                    '${candidate.onlyBox ? ' · 唯一有效框' : ''}',
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                    ],
                  ),
                ),
              if (count > previewCount)
                Text(
                  trackReview
                      ? '另有 ${count - previewCount} 条代表'
                      : '另有 ${count - previewCount} 个框',
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: scheme.onSurfaceVariant,
                  ),
                ),
              if (uniqueCount > 0) ...[
                const SizedBox(height: 12),
                Container(
                  key: const ValueKey('fp-confirm-unique-box-warning'),
                  padding: const EdgeInsets.all(10),
                  decoration: BoxDecoration(
                    color: scheme.errorContainer.withValues(alpha: 0.6),
                    borderRadius: BorderRadius.circular(12),
                  ),
                  child: Row(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Icon(Icons.warning_amber_rounded, color: scheme.error),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          trackReview
                              ? '所选代表包含 $uniqueCount 个唯一有效框，继续标空后对应画面将没有其它有效框。'
                              : '所选包含 $uniqueCount 个唯一有效框，继续标空后对应画面将没有其它有效框。',
                          style: theme.textTheme.bodySmall?.copyWith(
                            color: scheme.onErrorContainer,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ],
              if (needsCheck) ...[
                const SizedBox(height: 12),
                Container(
                  padding: const EdgeInsets.all(10),
                  decoration: BoxDecoration(
                    color: scheme.errorContainer.withValues(alpha: 0.6),
                    borderRadius: BorderRadius.circular(12),
                  ),
                  child: Row(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Icon(Icons.warning_amber_rounded, color: scheme.error),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          unknown
                              ? trackReview
                                    ? '部分代表缺少分组信息，无法确认是否属于同一分组，请核对后继续。'
                                    : '部分文件缺少分组信息，无法确认是否属于同一连拍组，请核对后继续。'
                              : trackReview
                              ? '所选 $count 条代表分属 ${widget.groupCount} 个分组。请核对各组后再联动标空。'
                              : '所选 $count 个框分属 ${widget.groupCount} 个连拍组。请核对各组后再批量标空。',
                          style: theme.textTheme.bodySmall?.copyWith(
                            color: scheme.onErrorContainer,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
                guideAction(
                  guide,
                  'fp-confirm-cross-group',
                  CheckboxListTile(
                    key: const ValueKey('fp-confirm-cross-group'),
                    value: _crossConfirmed,
                    onChanged: (value) =>
                        setState(() => _crossConfirmed = value == true),
                    contentPadding: EdgeInsets.zero,
                    controlAffinity: ListTileControlAffinity.leading,
                    title: Text(
                      trackReview
                          ? unknown
                                ? '已核对所选代表，确认联动标空'
                                : '我确认跨组联动标空'
                          : unknown
                          ? '已核对所选文件，确认标空'
                          : '我确认跨组标空',
                    ),
                  ),
                  radius: 14,
                ),
              ],
            ],
          ),
        ),
      ),
      actions: [
        TextButton(
          key: const ValueKey('fp-confirm-cancel'),
          onPressed: () => Navigator.of(context).pop(false),
          child: const Text('返回'),
        ),
        guideAction(
          guide,
          'fp-confirm-batch',
          FilledButton(
            key: const ValueKey('fp-confirm-batch'),
            onPressed: needsCheck && !_crossConfirmed
                ? null
                : () => Navigator.of(context).pop(true),
            style: FilledButton.styleFrom(
              backgroundColor: scheme.error,
              foregroundColor: scheme.onError,
              disabledBackgroundColor: scheme.onSurface.withValues(alpha: 0.12),
              disabledForegroundColor: scheme.onSurface.withValues(alpha: 0.38),
            ),
            child: Text(
              trackReview ? '确认联动标空（$affectedBoxes 框）' : '确认标空（$count 框）',
            ),
          ),
        ),
      ],
    );
  }
}

class _OriginalLocationDialog extends StatelessWidget {
  const _OriginalLocationDialog({required this.candidate});

  final FalsePositiveCandidate candidate;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final screen = MediaQuery.sizeOf(context);
    final inset = screen.width < 360 || screen.height < 480 ? 12.0 : 20.0;
    final width = math.max(0.0, screen.width - inset * 2);
    final height = math.max(0.0, screen.height - inset * 2);
    final cacheWidth = (screen.width * MediaQuery.devicePixelRatioOf(context))
        .ceil()
        .clamp(480, 1600)
        .toInt();
    final otherBoxCount = _validOtherBoxes(candidate).length;
    final notice = candidate.onlyBox
        ? '当前候选为唯一有效框，标空后该帧将没有其它有效框。'
        : otherBoxCount > 0
        ? '高亮候选框，并以另一颜色标出同帧其它 $otherBoxCount 个有效框及物种。'
        : '高亮框标出了当前候选在原图中的位置。';
    return Dialog(
      key: const ValueKey('fp-original-location-dialog'),
      insetPadding: EdgeInsets.all(inset),
      constraints: BoxConstraints.tightFor(width: width, height: height),
      clipBehavior: Clip.antiAlias,
      child: Column(
        children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 10, 8, 10),
            child: Row(
              children: [
                Icon(Icons.crop_free_rounded, color: scheme.primary),
                const SizedBox(width: 10),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text('原图位置', style: theme.textTheme.titleMedium),
                      Text(
                        _displayFilename(candidate),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.bodySmall?.copyWith(
                          color: scheme.onSurfaceVariant,
                        ),
                      ),
                    ],
                  ),
                ),
                IconButton(
                  tooltip: '关闭原图位置',
                  onPressed: () => Navigator.of(context).pop(),
                  icon: const Icon(Icons.close_rounded),
                ),
              ],
            ),
          ),
          const Divider(height: 1),
          Expanded(
            child: ReviewZoomViewport(
              builder: (context, showBoxes, scale) => _OriginalImageWithBox(
                candidate: candidate,
                cacheWidth: cacheWidth,
                showBoxes: showBoxes,
                zoomScale: scale,
              ),
            ),
          ),
          const Divider(height: 1),
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 8, 12, 8),
            child: Row(
              children: [
                Expanded(
                  child: Text(
                    notice,
                    key: const ValueKey('fp-original-location-notice'),
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: scheme.onSurfaceVariant,
                    ),
                  ),
                ),
                const SizedBox(width: 8),
                TextButton(
                  onPressed: () => Navigator.of(context).pop(),
                  child: const Text('关闭'),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class _OriginalImageWithBox extends StatelessWidget {
  const _OriginalImageWithBox({
    required this.candidate,
    required this.cacheWidth,
    this.showBoxes = true,
    this.showBoxLabels = true,
    this.showLegend = true,
    this.zoomScale = 1.0,
    this.focusTarget = false,
    this.showToolbar = true,
  });

  final FalsePositiveCandidate candidate;
  final int cacheWidth;
  final bool showBoxes;
  final bool showBoxLabels;
  final bool showLegend;
  final double zoomScale;
  final bool focusTarget;
  final bool showToolbar;

  Widget _buildResolvedImage({
    required Uint8List imageBytes,
    required Size originalSize,
    required String filename,
    required int safeCacheWidth,
    required bool showBoxes,
    required double zoomScale,
  }) {
    final effectiveZoom = math.max(1.0, zoomScale);
    final box = showBoxes
        ? _normalizedBoundingBox(candidate.bbox, imageSize: originalSize)
        : null;
    final otherBoxes = <_OverlayBox>[];
    if (showBoxes) {
      for (var index = 0; index < candidate.otherBoxes.length; index++) {
        final other = candidate.otherBoxes[index];
        if (other.autoExcluded) continue;
        final normalized = _normalizedBoundingBox(
          other.bbox,
          imageSize: originalSize,
        );
        if (normalized == null) continue;
        otherBoxes.add(
          _OverlayBox(
            index: index,
            normalizedBox: normalized,
            species: other.species,
          ),
        );
      }
    }
    return LayoutBuilder(
      builder: (context, constraints) {
        final maxWidth =
            constraints.hasBoundedWidth && constraints.maxWidth.isFinite
            ? constraints.maxWidth
            : 640.0;
        final maxHeight =
            constraints.hasBoundedHeight && constraints.maxHeight.isFinite
            ? constraints.maxHeight
            : 480.0;
        if (maxWidth <= 0 || maxHeight <= 0) {
          return const SizedBox.shrink();
        }
        final fitScale = math.min(
          maxWidth / originalSize.width,
          maxHeight / originalSize.height,
        );
        final fitted = Size(
          originalSize.width * fitScale,
          originalSize.height * fitScale,
        );
        final labelMaxWidth = math.min(160.0, math.max(0.0, fitted.width - 8));
        final showLabels =
            showBoxes &&
            showBoxLabels &&
            fitted.width >= 48 &&
            fitted.height >= 28;
        final colorScale = 1 / effectiveZoom;
        final otherLabels = <Widget>[
          if (showLabels)
            for (final other in otherBoxes)
              _buildOverlayBoxLabel(
                key: ValueKey('fp-other-box-label-${other.index}'),
                normalizedBox: other.normalizedBox,
                fittedSize: fitted,
                maxWidth: labelMaxWidth,
                label: _otherSpeciesLabel(other.species),
                color: _otherValidBoxColor,
                compensationScale: colorScale,
              ),
        ];
        final hasOverlay = box != null || otherBoxes.isNotEmpty;
        return Center(
          child: SizedBox(
            width: fitted.width,
            height: fitted.height,
            child: Stack(
              fit: StackFit.expand,
              children: [
                Image.memory(
                  imageBytes,
                  fit: BoxFit.fill,
                  cacheWidth: safeCacheWidth,
                  filterQuality: FilterQuality.medium,
                  errorBuilder: (_, _, _) => SizedBox.expand(
                    child: _ImageUnavailable(
                      filename: filename,
                      detailed: true,
                    ),
                  ),
                ),
                if (showBoxes && hasOverlay)
                  CustomPaint(
                    key: const ValueKey('fp-original-box-overlay'),
                    painter: _BoundingBoxPainter(
                      candidateBox: box,
                      otherBoxes: otherBoxes,
                      zoomScale: effectiveZoom,
                    ),
                  ),
                ...otherLabels,
                if (showLabels && box != null)
                  _buildOverlayBoxLabel(
                    key: const ValueKey('fp-candidate-box-label'),
                    normalizedBox: box,
                    fittedSize: fitted,
                    maxWidth: labelMaxWidth,
                    label: _candidateSpeciesLabel(candidate.species),
                    color: _candidateBoxColor,
                    compensationScale: colorScale,
                  ),
                if (showBoxes && showLegend && fitted.width >= 48 && hasOverlay)
                  Positioned(
                    left: 8,
                    bottom: 8,
                    child: Transform.scale(
                      scale: colorScale,
                      alignment: Alignment.bottomLeft,
                      child: ConstrainedBox(
                        constraints: BoxConstraints(
                          maxWidth: math.max(0.0, fitted.width - 16),
                        ),
                        child: _OriginalBoxLegend(
                          key: const ValueKey('fp-original-box-legend'),
                          otherBoxCount: otherBoxes.length,
                          onlyBox: candidate.onlyBox,
                        ),
                      ),
                    ),
                  ),
              ],
            ),
          ),
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final safeCacheWidth = math.max(64, cacheWidth);
    final filename = _displayFilename(candidate);
    return _OriginalImageInfo(
      path: candidate.previewPath ?? candidate.path,
      previewBytes: candidate.previewBytes,
      builder: (context, imageBytes, originalSize, failed) {
        if (imageBytes == null || failed) {
          return _ImageUnavailable(filename: filename, detailed: true);
        }
        if (originalSize == null) {
          return SizedBox.expand(
            child: Image.memory(
              imageBytes,
              fit: BoxFit.contain,
              cacheWidth: safeCacheWidth,
              filterQuality: FilterQuality.medium,
              errorBuilder: (_, _, _) =>
                  _ImageUnavailable(filename: filename, detailed: true),
            ),
          );
        }
        final focus = focusTarget
            ? _normalizedBoundingBox(candidate.bbox, imageSize: originalSize)
            : null;
        if (focus == null) {
          return _buildResolvedImage(
            imageBytes: imageBytes,
            originalSize: originalSize,
            filename: filename,
            safeCacheWidth: safeCacheWidth,
            showBoxes: showBoxes,
            zoomScale: zoomScale,
          );
        }
        return ReviewZoomViewport(
          imageSize: originalSize,
          initialFocus: focus,
          canToggleBoxes: showBoxes,
          showToolbar: showToolbar,
          builder: (context, viewportShowBoxes, viewportScale) =>
              _buildResolvedImage(
                imageBytes: imageBytes,
                originalSize: originalSize,
                filename: filename,
                safeCacheWidth: safeCacheWidth,
                showBoxes: showBoxes && viewportShowBoxes,
                zoomScale: zoomScale * viewportScale,
              ),
        );
      },
    );
  }
}

class _OverlayBox {
  const _OverlayBox({
    required this.index,
    required this.normalizedBox,
    required this.species,
  });

  final int index;
  final Rect normalizedBox;
  final String species;
}

Widget _buildOverlayBoxLabel({
  required Key key,
  required Rect normalizedBox,
  required Size fittedSize,
  required double maxWidth,
  required String label,
  required Color color,
  required double compensationScale,
}) {
  final maxLeft = math.max(2.0, fittedSize.width - maxWidth - 2.0);
  final left = (normalizedBox.left * fittedSize.width)
      .clamp(2.0, maxLeft)
      .toDouble();
  final boxTop = normalizedBox.top * fittedSize.height;
  final maxTop = math.max(2.0, fittedSize.height - 24.0);
  final preferredTop = boxTop >= 26.0 ? boxTop - 23.0 : boxTop + 2.0;
  final top = preferredTop.clamp(2.0, maxTop).toDouble();
  return Positioned(
    left: left,
    top: top,
    child: Transform.scale(
      scale: compensationScale,
      alignment: Alignment.topLeft,
      child: ConstrainedBox(
        constraints: BoxConstraints(maxWidth: maxWidth),
        child: _BoxOverlayLabel(key: key, label: label, color: color),
      ),
    ),
  );
}

class _BoxOverlayLabel extends StatelessWidget {
  const _BoxOverlayLabel({super.key, required this.label, required this.color});

  final String label;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 2),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.94),
        borderRadius: BorderRadius.circular(4),
        boxShadow: const <BoxShadow>[
          BoxShadow(
            color: Color(0x66000000),
            blurRadius: 3,
            offset: Offset(0, 1),
          ),
        ],
      ),
      child: Text(
        label,
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
        style: const TextStyle(
          color: Color(0xFF111111),
          fontSize: 11,
          fontWeight: FontWeight.w700,
          height: 1.15,
        ),
      ),
    );
  }
}

class _OriginalBoxLegend extends StatelessWidget {
  const _OriginalBoxLegend({
    super.key,
    required this.otherBoxCount,
    required this.onlyBox,
  });

  final int otherBoxCount;
  final bool onlyBox;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 6),
      decoration: BoxDecoration(
        color: const Color(0xCC111111),
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: const Color(0x33FFFFFF)),
      ),
      child: Wrap(
        spacing: 10,
        runSpacing: 4,
        crossAxisAlignment: WrapCrossAlignment.center,
        children: [
          const _LegendEntry(color: _candidateBoxColor, label: '当前候选'),
          if (otherBoxCount > 0)
            _LegendEntry(
              color: _otherValidBoxColor,
              label: '其它有效框 $otherBoxCount',
            ),
          if (onlyBox)
            const _LegendEntry(
              color: _onlyBoxWarningColor,
              label: '唯一有效框',
              icon: Icons.warning_amber_rounded,
            ),
        ],
      ),
    );
  }
}

class _LegendEntry extends StatelessWidget {
  const _LegendEntry({required this.color, required this.label, this.icon});

  final Color color;
  final String label;
  final IconData? icon;

  @override
  Widget build(BuildContext context) {
    final swatch = icon == null
        ? Container(
            width: 11,
            height: 11,
            decoration: BoxDecoration(
              color: color.withValues(alpha: 0.22),
              border: Border.all(color: color, width: 2),
              borderRadius: BorderRadius.circular(2),
            ),
          )
        : Icon(icon, size: 14, color: color);
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        swatch,
        const SizedBox(width: 4),
        Flexible(
          child: Text(
            label,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: const TextStyle(
              color: Colors.white,
              fontSize: 11,
              fontWeight: FontWeight.w600,
            ),
          ),
        ),
      ],
    );
  }
}

String _candidateSpeciesLabel(String species) {
  final trimmed = species.trim();
  return trimmed.isEmpty ? '当前候选' : '候选 · $trimmed';
}

String _otherSpeciesLabel(String species) {
  final trimmed = species.trim();
  return trimmed.isEmpty ? '未知物种' : trimmed;
}

class _ImageBoxCrop extends StatelessWidget {
  const _ImageBoxCrop({
    required this.path,
    required this.previewBytes,
    required this.bbox,
    required this.width,
    required this.height,
    required this.decodeWidth,
  });

  final String path;
  final Uint8List? previewBytes;
  final List<double> bbox;
  final double width;
  final double height;
  final int decodeWidth;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final safeDecodeWidth = math.max(64, decodeWidth);
    final filename = _filenameFromPath(path);
    Widget placeholder() =>
        _ImageUnavailable(filename: filename, compact: true);
    Widget wholeImage(Uint8List imageBytes) => Image.memory(
      imageBytes,
      fit: BoxFit.cover,
      cacheWidth: safeDecodeWidth,
      filterQuality: FilterQuality.low,
      errorBuilder: (_, _, _) => placeholder(),
    );

    return SizedBox(
      width: width,
      height: height,
      child: ClipRRect(
        borderRadius: BorderRadius.circular(12),
        child: ColoredBox(
          color: scheme.surfaceContainerHighest,
          child: _OriginalImageInfo(
            path: path,
            previewBytes: previewBytes,
            builder: (context, imageBytes, originalSize, failed) {
              if (imageBytes == null || failed) return placeholder();
              if (originalSize == null) return wholeImage(imageBytes);
              final normalized = _normalizedBoundingBox(
                bbox,
                imageSize: originalSize,
              );
              if (normalized == null) return wholeImage(imageBytes);
              final crop = _expandBoundingBoxForCrop(
                normalized,
                imageSize: originalSize,
              );
              return LayoutBuilder(
                builder: (context, constraints) {
                  final viewport = Size(
                    constraints.maxWidth,
                    constraints.maxHeight,
                  );
                  if (viewport.isEmpty) return const SizedBox.shrink();
                  final boxWidthPx = crop.width * originalSize.width;
                  final boxHeightPx = crop.height * originalSize.height;
                  final scale = math.min(
                    viewport.width / boxWidthPx,
                    viewport.height / boxHeightPx,
                  );
                  final drawnWidth = originalSize.width * scale;
                  final drawnHeight = originalSize.height * scale;
                  final left = viewport.width / 2 - crop.center.dx * drawnWidth;
                  final top =
                      viewport.height / 2 - crop.center.dy * drawnHeight;
                  return Stack(
                    clipBehavior: Clip.hardEdge,
                    children: [
                      const Positioned.fill(
                        child: ColoredBox(color: Colors.black),
                      ),
                      Positioned(
                        left: left,
                        top: top,
                        width: drawnWidth,
                        height: drawnHeight,
                        child: Image.memory(
                          imageBytes,
                          fit: BoxFit.fill,
                          cacheWidth: safeDecodeWidth,
                          filterQuality: FilterQuality.low,
                          errorBuilder: (_, _, _) => placeholder(),
                        ),
                      ),
                    ],
                  );
                },
              );
            },
          ),
        ),
      ),
    );
  }
}

typedef _OriginalImageBuilder =
    Widget Function(
      BuildContext context,
      Uint8List? imageBytes,
      Size? originalSize,
      bool failed,
    );

class _OriginalImageInfo extends StatefulWidget {
  const _OriginalImageInfo({
    required this.path,
    required this.previewBytes,
    required this.builder,
  });

  final String path;
  final Uint8List? previewBytes;
  final _OriginalImageBuilder builder;

  @override
  State<_OriginalImageInfo> createState() => _OriginalImageInfoState();
}

class _CachedPreviewImage {
  const _CachedPreviewImage({required this.bytes, required this.size});

  final Uint8List bytes;
  final Size size;
}

class _SharedPreviewImageCache {
  _SharedPreviewImageCache._();

  static final _SharedPreviewImageCache instance = _SharedPreviewImageCache._();
  static const int _maxEntries = 64;
  static const int _maxBytes = 64 * 1024 * 1024;

  final LinkedHashMap<String, _CachedPreviewImage> _entries = LinkedHashMap();
  final Map<String, Future<_CachedPreviewImage>> _inflight = {};
  int _totalBytes = 0;

  void clear() {
    _entries.clear();
    _inflight.clear();
    _totalBytes = 0;
  }

  _CachedPreviewImage? peek(String path) {
    final entry = _entries.remove(path);
    if (entry != null) {
      _entries[path] = entry;
    }
    return entry;
  }

  Future<_CachedPreviewImage> load(String path) {
    final cached = peek(path);
    if (cached != null) return Future.value(cached);
    final pending = _inflight[path];
    if (pending != null) return pending;
    final future = _readAndDecode(path)
        .then((entry) {
          _inflight.remove(path);
          _put(path, entry);
          return entry;
        })
        .catchError((Object error, StackTrace stackTrace) {
          _inflight.remove(path);
          Error.throwWithStackTrace(error, stackTrace);
        });
    _inflight[path] = future;
    return future;
  }

  Future<_CachedPreviewImage> _readAndDecode(String path) async {
    // Release the Windows file handle before displaying the preview. In
    // particular, temporary video frames can be removed as soon as review ends.
    final bytes = await File(path).readAsBytes();
    final size = await _decodeEncodedImageSize(bytes);
    return _CachedPreviewImage(bytes: bytes, size: size);
  }

  void _put(String path, _CachedPreviewImage entry) {
    final existing = _entries.remove(path);
    if (existing != null) {
      _totalBytes -= existing.bytes.lengthInBytes;
    }
    if (entry.bytes.lengthInBytes > _maxBytes) return;
    _entries[path] = entry;
    _totalBytes += entry.bytes.lengthInBytes;
    while (_entries.length > _maxEntries || _totalBytes > _maxBytes) {
      final oldestKey = _entries.keys.first;
      final removed = _entries.remove(oldestKey);
      if (removed != null) {
        _totalBytes -= removed.bytes.lengthInBytes;
      }
    }
  }
}

Future<Size> _decodeEncodedImageSize(Uint8List bytes) async {
  ui.ImmutableBuffer? buffer;
  ui.ImageDescriptor? descriptor;
  try {
    buffer = await ui.ImmutableBuffer.fromUint8List(bytes);
    descriptor = await ui.ImageDescriptor.encoded(buffer);
    return Size(descriptor.width.toDouble(), descriptor.height.toDouble());
  } finally {
    descriptor?.dispose();
    buffer?.dispose();
  }
}

@visibleForTesting
void clearFalsePositiveImageCache() {
  _SharedPreviewImageCache.instance.clear();
}

class _OriginalImageInfoState extends State<_OriginalImageInfo> {
  int _requestId = 0;
  Uint8List? _imageBytes;
  Size? _originalSize;
  bool _failed = false;

  @override
  void initState() {
    super.initState();
    _start();
  }

  @override
  void didUpdateWidget(covariant _OriginalImageInfo oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.path != widget.path ||
        oldWidget.previewBytes != widget.previewBytes) {
      _start();
    }
  }

  @override
  void dispose() {
    _requestId++;
    super.dispose();
  }

  void _start() {
    final requestId = ++_requestId;
    final previewBytes = widget.previewBytes;
    if (previewBytes == null) {
      final cached = _SharedPreviewImageCache.instance.peek(widget.path);
      if (cached != null && !cached.size.isEmpty) {
        _imageBytes = cached.bytes;
        _originalSize = cached.size;
        _failed = false;
        return;
      }
    }
    _originalSize = null;
    _failed = false;
    _imageBytes = null;
    unawaited(_readSize(widget.path, requestId));
  }

  Future<void> _readSize(String path, int requestId) async {
    try {
      final previewBytes = widget.previewBytes;
      final _CachedPreviewImage entry;
      if (previewBytes != null) {
        final size = await _decodeEncodedImageSize(previewBytes);
        entry = _CachedPreviewImage(bytes: previewBytes, size: size);
      } else {
        entry = await _SharedPreviewImageCache.instance.load(path);
      }
      if (!mounted || requestId != _requestId) return;
      if (entry.size.isEmpty) {
        setState(() => _failed = true);
        return;
      }
      setState(() {
        _imageBytes = entry.bytes;
        _originalSize = entry.size;
      });
    } catch (_) {
      if (!mounted || requestId != _requestId) return;
      setState(() => _failed = true);
    }
  }

  @override
  Widget build(BuildContext context) {
    if (_imageBytes == null && !_failed) return const SizedBox.expand();
    return widget.builder(context, _imageBytes, _originalSize, _failed);
  }
}

class _ImageUnavailable extends StatelessWidget {
  const _ImageUnavailable({
    required this.filename,
    this.compact = false,
    this.detailed = false,
  });

  final String filename;
  final bool compact;
  final bool detailed;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    if (compact) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(4),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              Icon(
                Icons.image_not_supported_outlined,
                size: 24,
                color: scheme.onSurfaceVariant,
              ),
              const SizedBox(height: 4),
              Text(
                '原图缺失',
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.labelSmall?.copyWith(
                  color: scheme.onSurfaceVariant,
                ),
              ),
            ],
          ),
        ),
      );
    }
    if (detailed) {
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(4),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(
                Icons.image_not_supported_outlined,
                size: 24,
                color: scheme.onSurfaceVariant,
              ),
              const SizedBox(height: 12),
              Text('原图不可用', style: theme.textTheme.titleMedium),
              if (filename.isNotEmpty) ...[
                const SizedBox(height: 4),
                Text(
                  filename,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: scheme.onSurfaceVariant,
                  ),
                ),
              ],
            ],
          ),
        ),
      );
    }
    return Center(
      child: Icon(
        Icons.image_not_supported_outlined,
        size: 28,
        color: scheme.onSurfaceVariant,
      ),
    );
  }
}

const Color _candidateBoxColor = Color(0xFFFFC857);
const Color _otherValidBoxColor = Color(0xFF4DD0E1);
const Color _onlyBoxWarningColor = Color(0xFFFF8A65);

class _BoundingBoxPainter extends CustomPainter {
  const _BoundingBoxPainter({
    required this.candidateBox,
    required this.otherBoxes,
    this.zoomScale = 1.0,
  });

  final Rect? candidateBox;
  final List<_OverlayBox> otherBoxes;
  final double zoomScale;

  @override
  void paint(Canvas canvas, Size size) {
    if (size.isEmpty) return;
    for (final other in otherBoxes) {
      _paintBox(
        canvas,
        size,
        other.normalizedBox,
        _otherValidBoxColor,
        emphasized: false,
      );
    }
    final box = candidateBox;
    if (box != null) {
      _paintBox(canvas, size, box, _candidateBoxColor, emphasized: true);
    }
  }

  void _paintBox(
    Canvas canvas,
    Size size,
    Rect normalizedBox,
    Color color, {
    required bool emphasized,
  }) {
    final rect = _pixelRectForBox(normalizedBox, size);
    // Keep adjacent boxes readable in the small preview without losing
    // the thicker outline in the full-size viewer.
    final strokeScale =
        (size.shortestSide / 460).clamp(.5, 1.0) / math.max(1.0, zoomScale);
    canvas.drawRect(
      rect,
      Paint()
        ..style = PaintingStyle.fill
        ..color = color.withValues(alpha: emphasized ? 0.18 : 0.10),
    );
    canvas.drawRect(
      rect,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = (emphasized ? 6.0 : 4.5) * strokeScale
        ..color = const Color(0xCC000000),
    );
    canvas.drawRect(
      rect,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = (emphasized ? 3.0 : 2.2) * strokeScale
        ..color = color,
    );
  }

  @override
  bool shouldRepaint(covariant _BoundingBoxPainter oldDelegate) {
    if (oldDelegate.candidateBox != candidateBox) return true;
    if (oldDelegate.zoomScale != zoomScale) return true;
    if (oldDelegate.otherBoxes.length != otherBoxes.length) return true;
    for (var index = 0; index < otherBoxes.length; index++) {
      if (oldDelegate.otherBoxes[index].normalizedBox !=
          otherBoxes[index].normalizedBox) {
        return true;
      }
    }
    return false;
  }
}

Rect _pixelRectForBox(Rect normalizedBox, Size size) {
  var rect = Rect.fromLTRB(
    normalizedBox.left * size.width,
    normalizedBox.top * size.height,
    normalizedBox.right * size.width,
    normalizedBox.bottom * size.height,
  );
  if (rect.width >= 6 && rect.height >= 6) return rect;
  final width = math.min(math.max(rect.width, 6.0), size.width);
  final height = math.min(math.max(rect.height, 6.0), size.height);
  final left = (rect.center.dx - width / 2)
      .clamp(0.0, math.max(0.0, size.width - width))
      .toDouble();
  final top = (rect.center.dy - height / 2)
      .clamp(0.0, math.max(0.0, size.height - height))
      .toDouble();
  return Rect.fromLTWH(left, top, width, height);
}

class _FalsePositiveSettingsDialog extends StatefulWidget {
  const _FalsePositiveSettingsDialog({
    required this.settings,
    required this.rules,
    required this.cameraPath,
    required this.practice,
  });

  final Map<String, dynamic> settings;
  final List<Map<String, dynamic>> rules;
  final String cameraPath;
  final bool practice;

  @override
  State<_FalsePositiveSettingsDialog> createState() =>
      _FalsePositiveSettingsDialogState();
}

class _FalsePositiveRule {
  const _FalsePositiveRule({
    required this.number,
    required this.ruleId,
    required this.events,
    required this.reason,
    required this.highCount,
    required this.suspectCount,
  });

  factory _FalsePositiveRule.fromMap(Map<String, dynamic> map) {
    return _FalsePositiveRule(
      number: _readInt(map['number']),
      ruleId: _readString(map['rule_id']),
      events: math.max(0, _readInt(map['events'])),
      reason: _readString(map['reason']),
      highCount: math.max(0, _readInt(map['high_count'])),
      suspectCount: math.max(0, _readInt(map['suspect_count'])),
    );
  }

  final String ruleId;
  final int number;
  final int events;
  final String reason;
  final int highCount;
  final int suspectCount;
}

class _FalsePositiveSettingsDialogState
    extends State<_FalsePositiveSettingsDialog> {
  late bool _enabled;
  late int _minEvents;
  late String _position;
  late String _appearance;
  late bool _applyHistory;
  late bool _applyFuture;
  late bool _exportExclude;
  late bool _showBoxes;
  late final List<_FalsePositiveRule> _rules;
  final Set<String> _forgottenRuleIds = <String>{};

  ReviewGuideStep? get _guide {
    if (!widget.practice) return null;
    return _forgottenRuleIds.isEmpty
        ? const ReviewGuideStep(
            1,
            2,
            'fp-forget-rule-0',
            '历史线索仅在当前机位目录生效。「固化所需事件数」针对另一类规则，只有高可信规则才可能自动排除。点「忘记」试试。',
          )
        : const ReviewGuideStep(
            2,
            2,
            'fp-settings-save',
            '保存前可点「取消忘记」。点「保存」完成练习，不会写入真实设置。',
          );
  }

  @override
  void initState() {
    super.initState();
    _enabled = _readBool(widget.settings['enabled'], fallback: true);
    _minEvents = math.max(3, _readInt(widget.settings['min_events']));
    _position = _readMatchMode(widget.settings['position']);
    _appearance = _readMatchMode(widget.settings['appearance']);
    _applyHistory = _readBool(widget.settings['apply_history'], fallback: true);
    _applyFuture = _readBool(widget.settings['apply_future'], fallback: true);
    _exportExclude = _readBool(
      widget.settings['export_exclude'],
      fallback: true,
    );
    _showBoxes = _readBool(widget.settings['show_boxes'], fallback: true);
    _rules = <_FalsePositiveRule>[
      for (final rule in widget.rules) _FalsePositiveRule.fromMap(rule),
    ];
  }

  void _changeMinEvents(int delta) {
    final next = math.max(3, _minEvents + delta);
    if (next == _minEvents) return;
    setState(() => _minEvents = next);
  }

  void _toggleForget(_FalsePositiveRule rule) {
    if (rule.ruleId.isEmpty) return;
    setState(() {
      if (!_forgottenRuleIds.add(rule.ruleId)) {
        _forgottenRuleIds.remove(rule.ruleId);
      }
    });
  }

  void _save() {
    final forgottenIds = <String>[];
    final seen = <String>{};
    for (final rule in _rules) {
      if (rule.ruleId.isNotEmpty &&
          _forgottenRuleIds.contains(rule.ruleId) &&
          seen.add(rule.ruleId)) {
        forgottenIds.add(rule.ruleId);
      }
    }
    Navigator.of(context).pop(<String, dynamic>{
      ...Map<String, dynamic>.from(widget.settings),
      'enabled': _enabled,
      'min_events': _minEvents,
      'position': _position,
      'appearance': _appearance,
      'apply_history': _applyHistory,
      'apply_future': _applyFuture,
      'export_exclude': _exportExclude,
      'show_boxes': _showBoxes,
      'forget_rule_ids': forgottenIds,
    });
  }

  @override
  Widget build(BuildContext context) {
    final screen = MediaQuery.sizeOf(context);
    final wide = screen.width >= 980;
    final inset = screen.width < 640 ? 12.0 : 24.0;
    final dialogWidth = math.min(
      math.max(280.0, screen.width - inset * 2),
      980.0,
    );
    final dialogHeight = math.min(
      math.max(320.0, screen.height - inset * 2),
      wide ? 720.0 : 780.0,
    );
    return Dialog(
      key: const ValueKey('fp-settings-dialog'),
      insetPadding: EdgeInsets.all(inset),
      clipBehavior: Clip.antiAlias,
      child: SizedBox(
        width: dialogWidth,
        height: dialogHeight,
        child: Column(
          children: [
            _buildHeader(context),
            if (_guide case final guide?)
              Padding(
                padding: const EdgeInsets.fromLTRB(14, 0, 14, 10),
                child: ReviewGuideBar(guide),
              ),
            const Divider(height: 1),
            Expanded(child: _buildBody(context, wide)),
            const Divider(height: 1),
            _buildFooter(context),
          ],
        ),
      ),
    );
  }

  Widget _buildHeader(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final cameraLabel = widget.cameraPath.trim().isEmpty
        ? '当前机位：未指定目录'
        : '当前机位：${widget.cameraPath}';
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 12, 8, 10),
      child: Row(
        children: [
          Icon(Icons.memory_rounded, color: scheme.primary),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text('误检记忆设置', style: theme.textTheme.titleLarge),
                const SizedBox(height: 2),
                Tooltip(
                  message: cameraLabel,
                  child: Text(
                    cameraLabel,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: scheme.onSurfaceVariant,
                    ),
                  ),
                ),
              ],
            ),
          ),
          IconButton(
            tooltip: '关闭误检记忆设置',
            onPressed: () => Navigator.of(context).pop(),
            icon: const Icon(Icons.close_rounded),
          ),
        ],
      ),
    );
  }

  Widget _buildBody(BuildContext context, bool wide) {
    final config = <Widget>[
      const _ProtectionNotice(),
      const SizedBox(height: 10),
      _buildConfigSection(context),
    ];
    final rules = _buildRulesSection(context);
    if (wide) {
      return Row(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Expanded(
            flex: 6,
            child: RoundedScrollViewport.singleChild(
              key: const ValueKey('fp-settings-config-pane'),
              inset: const EdgeInsets.all(14),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: config,
              ),
            ),
          ),
          const VerticalDivider(width: 1),
          Expanded(
            flex: 5,
            child: RoundedScrollViewport.singleChild(
              key: const ValueKey('fp-settings-rules-pane'),
              inset: const EdgeInsets.all(14),
              child: rules,
            ),
          ),
        ],
      );
    }
    return RoundedScrollViewport.singleChild(
      key: const ValueKey('fp-settings-config-pane'),
      inset: const EdgeInsets.all(12),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [...config, const SizedBox(height: 12), rules],
      ),
    );
  }

  Widget _buildConfigSection(BuildContext context) {
    final theme = Theme.of(context);
    return _SettingsSection(
      key: const ValueKey('fp-settings-config-section'),
      title: '当前机位配置',
      icon: Icons.tune_rounded,
      subtitle: '设置判定强度、固化门槛与应用范围。',
      child: Column(
        children: [
          SwitchListTile(
            key: const ValueKey('fp-setting-enabled'),
            contentPadding: EdgeInsets.zero,
            value: _enabled,
            onChanged: (value) => setState(() => _enabled = value),
            title: const Text('启用当前机位误检记忆'),
            subtitle: const Text('关闭后暂停固定误检提示和自动排除，仍可手动复核相似框'),
          ),
          const Divider(height: 20),
          Row(
            children: [
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text('固化所需事件数', style: theme.textTheme.titleSmall),
                    const SizedBox(height: 2),
                    Text(
                      '至少 3 次；达到门槛后才形成固定误检记忆。',
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: theme.colorScheme.onSurfaceVariant,
                      ),
                    ),
                  ],
                ),
              ),
              IconButton.filledTonal(
                key: const ValueKey('fp-min-events-decrement'),
                tooltip: '减少事件数',
                onPressed: _minEvents > 3 ? () => _changeMinEvents(-1) : null,
                icon: const Icon(Icons.remove_rounded),
              ),
              SizedBox(
                width: 42,
                child: Text(
                  '$_minEvents',
                  key: const ValueKey('fp-min-events-value'),
                  textAlign: TextAlign.center,
                  style: theme.textTheme.titleMedium,
                ),
              ),
              IconButton.filledTonal(
                key: const ValueKey('fp-min-events-increment'),
                tooltip: '增加事件数',
                onPressed: () => _changeMinEvents(1),
                icon: const Icon(Icons.add_rounded),
              ),
            ],
          ),
          const SizedBox(height: 14),
          Align(
            alignment: Alignment.centerLeft,
            child: Text('匹配强度', style: theme.textTheme.titleSmall),
          ),
          const SizedBox(height: 2),
          Align(
            alignment: Alignment.centerLeft,
            child: Text(
              '高可信模式更严格；标准模式纳入更多相似候选，仍需人工确认后才批量标空。',
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ),
          const SizedBox(height: 10),
          _MatchModeRow(
            key: const ValueKey('fp-position-mode'),
            label: '位置匹配',
            value: _position,
            onChanged: (value) => setState(() => _position = value),
          ),
          const SizedBox(height: 8),
          _MatchModeRow(
            key: const ValueKey('fp-appearance-mode'),
            label: '外观匹配',
            value: _appearance,
            onChanged: (value) => setState(() => _appearance = value),
          ),
          const Divider(height: 24),
          SwitchListTile(
            key: const ValueKey('fp-setting-apply-history'),
            contentPadding: EdgeInsets.zero,
            value: _applyHistory,
            onChanged: (value) => setState(() => _applyHistory = value),
            title: const Text('应用到历史结果'),
            subtitle: const Text('自动排除当前机位历史中尚未人工确认的同类误检'),
          ),
          SwitchListTile(
            key: const ValueKey('fp-setting-apply-future'),
            contentPadding: EdgeInsets.zero,
            value: _applyFuture,
            onChanged: (value) => setState(() => _applyFuture = value),
            title: const Text('应用到后续识别'),
            subtitle: const Text('后续导入或处理时自动识别并排除同类误检'),
          ),
          SwitchListTile(
            key: const ValueKey('fp-setting-export-exclude'),
            contentPadding: EdgeInsets.zero,
            value: _exportExclude,
            onChanged: (value) => setState(() => _exportExclude = value),
            title: const Text('高可信误检自动排除导出'),
            subtitle: const Text('命中固定规则时从导出结果中排除，不删除原图'),
          ),
          SwitchListTile(
            key: const ValueKey('fp-setting-show-boxes'),
            contentPadding: EdgeInsets.zero,
            value: _showBoxes,
            onChanged: (value) => setState(() => _showBoxes = value),
            title: const Text('结果中显示误检框'),
            subtitle: const Text('继续显示检测框和误检标记，便于人工核查'),
          ),
        ],
      ),
    );
  }

  Widget _buildRulesSection(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final forgottenCount = _rules
        .where(
          (rule) =>
              rule.ruleId.isNotEmpty && _forgottenRuleIds.contains(rule.ruleId),
        )
        .length;
    return _SettingsSection(
      key: const ValueKey('fp-settings-rules-section'),
      title: '固定误检规则',
      icon: Icons.rule_folder_outlined,
      subtitle: forgottenCount == 0
          ? '忘记规则会在保存后生效，保存前可随时取消。'
          : '已标记 $forgottenCount 条规则将在保存后忘记。',
      child: _rules.isEmpty
          ? Container(
              width: double.infinity,
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 18),
              decoration: BoxDecoration(
                color: scheme.surfaceContainerHighest.withValues(alpha: 0.45),
                borderRadius: BorderRadius.circular(14),
              ),
              child: Column(
                children: [
                  Icon(
                    Icons.auto_awesome_motion_outlined,
                    color: scheme.onSurfaceVariant,
                  ),
                  const SizedBox(height: 8),
                  Text(
                    '当前机位还没有固定的误检规则',
                    textAlign: TextAlign.center,
                    style: theme.textTheme.bodyMedium,
                  ),
                  const SizedBox(height: 4),
                  Text(
                    '确认足够次数的误检后，规则会显示在这里。',
                    textAlign: TextAlign.center,
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: scheme.onSurfaceVariant,
                    ),
                  ),
                ],
              ),
            )
          : Column(
              children: [
                for (var index = 0; index < _rules.length; index++) ...[
                  if (index > 0) const SizedBox(height: 8),
                  _buildRuleTile(context, index, _rules[index]),
                ],
              ],
            ),
    );
  }

  Widget _buildRuleTile(
    BuildContext context,
    int index,
    _FalsePositiveRule rule,
  ) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final forgotten =
        rule.ruleId.isNotEmpty && _forgottenRuleIds.contains(rule.ruleId);
    final reason = rule.reason.isEmpty ? '未说明原因' : rule.reason;
    return Material(
      key: ValueKey('fp-rule-tile-$index'),
      color: forgotten
          ? scheme.errorContainer.withValues(alpha: 0.38)
          : scheme.surfaceContainerHighest.withValues(alpha: 0.32),
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(14),
        side: BorderSide(
          color: forgotten
              ? scheme.error.withValues(alpha: 0.32)
              : scheme.outlineVariant.withValues(alpha: 0.55),
        ),
      ),
      clipBehavior: Clip.antiAlias,
      child: Padding(
        padding: const EdgeInsets.all(10),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Expanded(
                        child: Text(
                          rule.number > 0
                              ? '误检 ${rule.number} · $reason'
                              : reason,
                          maxLines: 2,
                          overflow: TextOverflow.ellipsis,
                          style: theme.textTheme.bodyMedium?.copyWith(
                            decoration: forgotten
                                ? TextDecoration.lineThrough
                                : null,
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                      ),
                      if (forgotten) ...[
                        const SizedBox(width: 6),
                        const ReviewChip(label: '保存后忘记', emphasized: true),
                      ],
                    ],
                  ),
                  const SizedBox(height: 4),
                  Text(
                    '事件 ${rule.events} 次 · 高可信 ${rule.highCount} · 疑似 ${rule.suspectCount}',
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: scheme.onSurfaceVariant,
                    ),
                  ),
                  if (rule.ruleId.isNotEmpty) ...[
                    const SizedBox(height: 2),
                    Text(
                      '规则 ID：${rule.ruleId}',
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.labelSmall?.copyWith(
                        color: scheme.onSurfaceVariant,
                      ),
                    ),
                  ],
                ],
              ),
            ),
            const SizedBox(width: 6),
            guideAction(
              _guide,
              'fp-forget-rule-$index',
              TextButton.icon(
                key: ValueKey('fp-forget-rule-$index'),
                onPressed: rule.ruleId.isEmpty
                    ? null
                    : () => _toggleForget(rule),
                style: TextButton.styleFrom(
                  foregroundColor: forgotten ? scheme.primary : scheme.error,
                  visualDensity: VisualDensity.compact,
                  padding: const EdgeInsets.symmetric(
                    horizontal: 8,
                    vertical: 6,
                  ),
                  minimumSize: const Size(0, 32),
                  tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                ),
                icon: Icon(
                  forgotten ? Icons.undo_rounded : Icons.delete_outline_rounded,
                  size: 16,
                ),
                label: Text(forgotten ? '取消忘记' : '忘记'),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildFooter(BuildContext context) {
    final theme = Theme.of(context);
    final forgottenCount = _rules
        .where(
          (rule) =>
              rule.ruleId.isNotEmpty && _forgottenRuleIds.contains(rule.ruleId),
        )
        .length;
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 10, 16, 10),
      child: Row(
        children: [
          Expanded(
            child: Text(
              forgottenCount == 0 ? '仅影响当前机位目录' : '保存后将忘记 $forgottenCount 条规则',
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ),
          TextButton(
            key: const ValueKey('fp-settings-cancel'),
            onPressed: () => Navigator.of(context).pop(),
            child: const Text('取消'),
          ),
          const SizedBox(width: 8),
          guideAction(
            _guide,
            'fp-settings-save',
            FilledButton.icon(
              key: const ValueKey('fp-settings-save'),
              onPressed: widget.practice && _forgottenRuleIds.isEmpty
                  ? null
                  : _save,
              icon: const Icon(Icons.save_outlined, size: 18),
              label: const Text('保存'),
            ),
          ),
        ],
      ),
    );
  }
}

class _ProtectionNotice extends StatelessWidget {
  const _ProtectionNotice();

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    return Container(
      key: const ValueKey('fp-settings-protection-notice'),
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: scheme.primaryContainer.withValues(alpha: 0.38),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: scheme.primary.withValues(alpha: 0.2)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Icon(Icons.shield_outlined, size: 18, color: scheme.primary),
              const SizedBox(width: 8),
              Text('同目录与保护机制', style: theme.textTheme.titleSmall),
            ],
          ),
          const SizedBox(height: 8),
          const _NoticeLine(text: '同目录：规则绑定当前机位目录，只在当前目录内生效，不会影响其他机位。'),
          const _NoticeLine(
            text: '保护人工标注：已有明确人工确认或改判的结果不会被自动覆盖，原始文件也不会被删除或改写。',
          ),
          const _NoticeLine(text: '可撤销：忘记规则在保存后生效，保存前可点“取消忘记”；点“取消”不会写入更改。'),
        ],
      ),
    );
  }
}

class _NoticeLine extends StatelessWidget {
  const _NoticeLine({required this.text});

  final String text;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    return Padding(
      padding: const EdgeInsets.only(top: 5),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Padding(
            padding: const EdgeInsets.only(top: 6),
            child: Container(
              width: 4,
              height: 4,
              decoration: BoxDecoration(
                color: scheme.primary,
                shape: BoxShape.circle,
              ),
            ),
          ),
          const SizedBox(width: 8),
          Expanded(
            child: Text(
              text,
              style: theme.textTheme.bodySmall?.copyWith(
                color: scheme.onSurfaceVariant,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _SettingsSection extends StatelessWidget {
  const _SettingsSection({
    super.key,
    required this.title,
    required this.icon,
    required this.child,
    this.subtitle,
  });

  final String title;
  final IconData icon;
  final Widget child;
  final String? subtitle;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    return Material(
      color: scheme.surfaceContainerLow,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(20),
        side: BorderSide(color: scheme.outlineVariant.withValues(alpha: 0.6)),
      ),
      clipBehavior: Clip.antiAlias,
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Container(
                  width: 36,
                  height: 36,
                  decoration: BoxDecoration(
                    color: scheme.primaryContainer,
                    borderRadius: BorderRadius.circular(12),
                  ),
                  child: Icon(icon, size: 20, color: scheme.onPrimaryContainer),
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(title, style: theme.textTheme.titleMedium),
                      if (subtitle != null) ...[
                        const SizedBox(height: 2),
                        Text(
                          subtitle!,
                          style: theme.textTheme.bodySmall?.copyWith(
                            color: scheme.onSurfaceVariant,
                          ),
                        ),
                      ],
                    ],
                  ),
                ),
              ],
            ),
            const SizedBox(height: 12),
            child,
          ],
        ),
      ),
    );
  }
}

class _MatchModeRow extends StatelessWidget {
  const _MatchModeRow({
    super.key,
    required this.label,
    required this.value,
    required this.onChanged,
  });

  final String label;
  final String value;
  final ValueChanged<String> onChanged;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Wrap(
      alignment: WrapAlignment.spaceBetween,
      crossAxisAlignment: WrapCrossAlignment.center,
      spacing: 8,
      runSpacing: 6,
      children: [
        Text(label, style: theme.textTheme.bodyMedium),
        SegmentedButton<String>(
          showSelectedIcon: false,
          style: const ButtonStyle(
            visualDensity: VisualDensity.compact,
            tapTargetSize: MaterialTapTargetSize.shrinkWrap,
          ),
          segments: const [
            ButtonSegment<String>(value: 'high', label: Text('高可信')),
            ButtonSegment<String>(value: 'standard', label: Text('标准')),
          ],
          selected: <String>{value},
          onSelectionChanged: (selection) {
            if (selection.isNotEmpty) onChanged(selection.first);
          },
        ),
      ],
    );
  }
}

String _displayFilename(FalsePositiveCandidate candidate) {
  final filename = candidate.filename;
  return filename.isEmpty ? '未知文件' : filename;
}

String _filenameFromPath(String path) {
  final normalized = path.replaceAll('\\', '/');
  final trimmed = normalized.replaceFirst(RegExp(r'/+$'), '');
  final index = trimmed.lastIndexOf('/');
  return index >= 0 ? trimmed.substring(index + 1) : trimmed;
}

String _cameraPathFor(String path) {
  final trimmed = path.trim();
  if (trimmed.isEmpty) return '未知';
  final parent = File(trimmed).parent.path;
  return parent.isEmpty ? '当前目录' : parent;
}

bool _isVideoCandidate(FalsePositiveCandidate candidate) {
  final filename = _filenameFromPath(candidate.path);
  final dot = filename.lastIndexOf('.');
  return dot >= 0 && isVideoFileType(filename.substring(dot + 1));
}

Rect? _normalizedBoundingBox(List<double> bbox, {Size? imageSize}) {
  if (bbox.length < 4) return null;
  var x1 = bbox[0];
  var y1 = bbox[1];
  var x2 = bbox[2];
  var y2 = bbox[3];
  if (!x1.isFinite || !y1.isFinite || !x2.isFinite || !y2.isFinite) {
    return null;
  }
  if (x1 > x2) {
    final swap = x1;
    x1 = x2;
    x2 = swap;
  }
  if (y1 > y2) {
    final swap = y1;
    y1 = y2;
    y2 = swap;
  }
  final maxCoordinate = math.max(
    math.max(x1.abs(), x2.abs()),
    math.max(y1.abs(), y2.abs()),
  );
  if (maxCoordinate > 1.5) {
    if (imageSize == null || imageSize.isEmpty) return null;
    x1 /= imageSize.width;
    x2 /= imageSize.width;
    y1 /= imageSize.height;
    y2 /= imageSize.height;
  }
  x1 = x1.clamp(0.0, 1.0).toDouble();
  y1 = y1.clamp(0.0, 1.0).toDouble();
  x2 = x2.clamp(0.0, 1.0).toDouble();
  y2 = y2.clamp(0.0, 1.0).toDouble();
  if (x2 <= x1 || y2 <= y1) return null;
  return Rect.fromLTRB(x1, y1, x2, y2);
}

Rect _expandBoundingBoxForCrop(Rect box, {Size? imageSize}) {
  const minimumSize = 0.04;
  var left = box.left;
  var right = box.right;
  var top = box.top;
  var bottom = box.bottom;
  if (right - left < minimumSize) {
    final center = box.center.dx;
    left = (center - minimumSize / 2).clamp(0.0, 1.0 - minimumSize).toDouble();
    right = left + minimumSize;
  }
  if (bottom - top < minimumSize) {
    final center = box.center.dy;
    top = (center - minimumSize / 2).clamp(0.0, 1.0 - minimumSize).toDouble();
    bottom = top + minimumSize;
  }
  final width = right - left;
  final height = bottom - top;
  final double padX;
  final double padY;
  if (imageSize != null && !imageSize.isEmpty) {
    final pad = math.max(
      2.0,
      math.max(width * imageSize.width, height * imageSize.height) * .12,
    );
    padX = pad / imageSize.width;
    padY = pad / imageSize.height;
  } else {
    final pad = math.max(0.005, math.max(width, height) * .12);
    padX = pad;
    padY = pad;
  }
  return Rect.fromLTRB(
    (left - padX).clamp(0.0, 1.0).toDouble(),
    (top - padY).clamp(0.0, 1.0).toDouble(),
    (right + padX).clamp(0.0, 1.0).toDouble(),
    (bottom + padY).clamp(0.0, 1.0).toDouble(),
  );
}

bool _readBool(Object? value, {required bool fallback}) {
  if (value is bool) return value;
  if (value is num) return value != 0;
  if (value is String) {
    switch (value.trim().toLowerCase()) {
      case 'true':
      case '1':
      case 'yes':
      case 'on':
        return true;
      case 'false':
      case '0':
      case 'no':
      case 'off':
        return false;
    }
  }
  return fallback;
}

int _readInt(Object? value, {int fallback = 0}) {
  if (value is int) return value;
  if (value is num) return value.round();
  return int.tryParse(value?.toString() ?? '') ?? fallback;
}

String _readString(Object? value) {
  return value?.toString().trim() ?? '';
}

String _readMatchMode(Object? value) {
  final text = value?.toString().trim().toLowerCase();
  return text == 'standard' ? 'standard' : 'high';
}
