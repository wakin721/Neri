part of 'species_validation_screen.dart';

// One track contributes one vote, even if a clip has hundreds of frames.
// File coverage is separate evidence for e.g. three stills vs one short clip.
class _AnimalSupport {
  double votes = 0;
  int tracks = 0;
  final files = <String>{};
  final references = <_ReviewTarget>[];
}

class _BurstAnomalies {
  final issues = <_ReviewTarget, Set<String>>{};
  final primary = <String, _AnimalSupport>{};

  bool get hasAcceptedOutlier =>
      issues.keys.any((t) => !_unresolvedAnimal(t.box));
}

// Cache only compact signals, not the full review plan. A slider change
// replaces the threshold map and a saved edit replaces the DetectionItem.
typedef _AnomalySignals = ({
  Map<String, double> thresholds,
  int signature,
  String? firstSpecies,
  bool mixed,
  bool weak,
  bool editable,
});
final _signalCache = Expando<_AnomalySignals>();

List<String> _primaryAnimals(Map<String, _AnimalSupport> support) {
  final names = support.keys.toList()
    ..sort((a, b) {
      final first = support[a]!;
      final second = support[b]!;
      final votes = second.votes.compareTo(first.votes);
      if (votes != 0) return votes;
      final files = second.files.length.compareTo(first.files.length);
      return files != 0 ? files : a.compareTo(b);
    });
  if (names.length <= 1) return names;
  final total = support.values.fold<double>(0, (n, s) => n + s.votes);
  final leader = support[names.first]!;
  final runnerUp = support[names[1]]!;
  if (leader.votes >= total * .75 ||
      (leader.files.length >= 3 &&
          runnerUp.files.length == 1 &&
          runnerUp.votes <= 1 &&
          support.values.where((s) => s.files.length > 1).length == 1)) {
    return [names.first];
  }
  if (leader.votes + runnerUp.votes >= total * .85 &&
      (runnerUp.files.length >= 2 || runnerUp.votes >= 2)) {
    return names.take(2).toList();
  }
  // A short, evenly split encounter has no reliable default. Do not
  // recommend the first species just because it sorts before the other.
  return const [];
}

extension _GroupAnomalies on SpeciesValidationScreenState {
  // Older records may only expose the saved ID on a candidate or raw box.
  // Use the same identity as the overlay and the cluster editor.
  _ReviewTarget _resolveReviewId(_ReviewTarget target, [int? index]) {
    final (:item, :box) = target;
    if (box.observationId?.trim().isNotEmpty == true) return target;
    final position = index ?? item.detectionBoxes.indexOf(box);
    if (position < 0 ||
        box.bbox.length != 4 ||
        !box.bbox.every((v) => v.isFinite)) {
      return target;
    }
    final raw = findRawDinoBox(box, position, item.detectionData['检测框']);
    final id = _effectiveClusterObservationId(item, box, position, raw);
    if (id.isEmpty) return target;
    return (
      item: item,
      box: box.withRejectionCluster(box.rejectionCluster, observationId: id),
    );
  }

  bool _weakAnimal(DetectionBox box) {
    final confidence = box.confidence;
    if (confidence != null &&
        confidence.isFinite &&
        confidence < _thresholdForSpecies(box.species)) {
      return true;
    }
    final score =
        dinoMetric(box, 'known_score') ??
        dinoMetric(box, 'sequence_known_score');
    final gate =
        dinoMetric(box, 'threshold') ?? dinoMetric(box, 'sequence_threshold');
    return score != null && gate != null && score < gate;
  }

  _BurstAnomalies _burstAnomalies(
    List<DetectionItem> files, {
    String? fixedBucketKey,
  }) {
    final result = _BurstAnomalies();
    if (!files.any((f) => f.detectionBoxes.isNotEmpty)) return result;
    final editable = _scopeFor(files).editable.toSet();
    if (editable.isEmpty && fixedBucketKey == null) return result;
    final tracks = <Object, List<_ReviewTarget>>{};
    final support = <String, _AnimalSupport>{};
    final weak = <_ReviewTarget>{};
    for (final item in files) {
      if (item.detectionBoxes.isEmpty ||
          _isSkippedUnrecognizedVideo(item) ||
          item.isCachedPreview ||
          _groupItemBlocksCompletion(item) ||
          item.isSequencePending) {
        continue;
      }
      for (final (index, original) in item.detectionBoxes.indexed) {
        if (_protectedCategory(original) || original.species == '空') continue;
        final raw = (item: item, box: original);
        final target = _resolveReviewId(raw, index);
        final box = target.box;
        if (box.isSuspect) {
          // Suspects are never supporting evidence for a species. Keep a
          // rejected suspect visible in the same scope as the quick panel.
          final rejected = _unresolvedAnimal(box);
          final matches = fixedBucketKey == null
              ? rejected
              : _matchesFixedBucket(fixedBucketKey, target);
          // Allow inspection of export exclusions in their own queue. They
          // remain locked for scoped writes, including select-all and linking.
          final viewOnly =
              fixedBucketKey != null &&
              box.autoExcluded &&
              _isCountableBox(box, includeExcluded: true);
          if (matches &&
              (editable.contains(raw) || viewOnly) &&
              box.observationId?.trim().isNotEmpty == true) {
            result.issues[target] = {'疑似固定误检', if (rejected) '拒识'};
          }
          continue;
        }
        if (!_isCountableBox(box)) continue;
        if (!identical(box, original) && editable.remove(raw)) {
          editable.add(target);
        }
        final key = box.trackId?.trim().isNotEmpty == true
            ? _reviewTargetKey(target)
            : target;
        tracks.putIfAbsent(key, () => []).add(target);
        if (_unresolvedAnimal(box) || _isFallbackSpecies(box.species)) continue;
        if (!box.hasHumanLabel && _weakAnimal(box)) weak.add(target);
        final name = box.species.trim();
        support.putIfAbsent(name, _AnimalSupport.new).files.add(item.path);
      }
    }

    final labels = <Object, Set<String>>{};
    for (final entry in tracks.entries) {
      final names = <String>{};
      for (final t in entry.value) {
        if (!_unresolvedAnimal(t.box) &&
            support.containsKey(t.box.species.trim())) {
          names.add(t.box.species.trim());
        }
      }
      labels[entry.key] = names;
      for (final name in names) {
        support[name]!.tracks++;
        support[name]!.votes += 1 / names.length;
      }
    }
    final primary = _primaryAnimals(support);
    for (final name in primary) {
      result.primary[name] = support[name]!;
    }

    final total = support.values.fold<double>(0, (n, s) => n + s.votes);
    final broadCoverage = support.values.any((s) => s.files.length >= 2);
    final outliers = <String>{
      for (final entry in support.entries)
        if (!primary.contains(entry.key) &&
            (entry.value.votes < total * .15 ||
                (entry.value.files.length == 1 && broadCoverage) ||
                (primary.isEmpty && support.length > 2) ||
                (primary.isNotEmpty && entry.value.votes <= 1)))
          entry.key,
    };

    for (final entry in tracks.entries) {
      final track = entry.value;
      final conflict = labels[entry.key]!.length > 1;
      final anomalous = track.any(
        (t) =>
            editable.contains(t) &&
            (weak.contains(t) || outliers.contains(t.box.species.trim())),
      );
      _ReviewTarget? best;
      for (final t in track) {
        final species = t.box.species.trim();
        final rejected = _unresolvedAnimal(t.box);
        final id = t.box.observationId?.trim();
        if (id == null || id.isEmpty) continue;
        if (fixedBucketKey == null &&
            editable.contains(t) &&
            (rejected || conflict || anomalous)) {
          result.issues[t] = {
            if (rejected) '拒识',
            if (conflict) '轨迹冲突',
            if (!rejected && outliers.contains(species)) '物种不一致',
            if (!rejected && weak.contains(t)) '低置信度',
          };
        } else if (!rejected &&
            !conflict &&
            !anomalous &&
            !weak.contains(t) &&
            result.primary.containsKey(species) &&
            (best == null || _betterReviewCrop(t, best))) {
          best = t;
        }
      }
      if (best != null) {
        final refs = result.primary[best.box.species.trim()]!.references;
        final index = refs.indexWhere((ref) => _betterReviewCrop(best!, ref));
        refs.insert(index < 0 ? refs.length : index, best);
        if (refs.length > 3) refs.removeLast();
      }
    }
    return result;
  }

  bool _hasAdditionalAnomalies(_ValidationMediaGroup group) {
    String? firstName;
    var possible = false;
    var editable = false;
    for (final item in group.items) {
      if (item.detectionBoxes.isEmpty) continue;
      final signals = _anomalySignals(item);
      firstName ??= signals.firstSpecies;
      editable |= signals.editable;
      possible |=
          signals.weak ||
          signals.mixed ||
          (signals.firstSpecies != null && signals.firstSpecies != firstName);
      if (editable && possible) {
        return _burstAnomalies(group.items).hasAcceptedOutlier;
      }
    }
    return false;
  }

  int _anomalySignature(DetectionItem item) =>
      item.detectionBoxes.isEmpty ? 0 : _anomalySignals(item).signature;

  _AnomalySignals _anomalySignals(DetectionItem item) {
    final cached = _signalCache[item];
    if (cached != null &&
        identical(cached.thresholds, _savedConfidenceSettings)) {
      return cached;
    }
    String? first;
    var weak = false;
    var mixed = false;
    var editable = false;
    var signature = 0;
    for (final box in item.detectionBoxes) {
      if (!_isCountableBox(box) || _protectedCategory(box)) continue;
      final rejected = _unresolvedAnimal(box);
      final low = !rejected && !box.hasHumanLabel && _weakAnimal(box);
      final addressable = box.observationId?.trim().isNotEmpty == true;
      signature = Object.hash(
        signature,
        box.species,
        box.trackId,
        box.feedbackStatus,
        rejected,
        box.falsePositiveProtected,
        box.isSuspect,
        box.sequencePending,
        low,
        addressable,
      );
      if (rejected) continue;
      first ??= box.species;
      mixed |= first != box.species;
      weak |= low;
      editable |= addressable && !box.hasHumanLabel;
    }
    return _signalCache[item] = (
      thresholds: _savedConfidenceSettings,
      signature: signature,
      firstSpecies: first,
      mixed: mixed,
      weak: weak,
      editable: editable,
    );
  }
}
