import 'dart:async';

import 'package:flutter/material.dart';

import '../api_client.dart';
import 'dino_learning_history_import_dialog.dart';
import 'overflow_marquee.dart';
import 'section_card.dart';
import 'settings_progress_indicator.dart';

const double tgefStandardMargin = 0.05;
const double tgefStrictMargin = 0.15;
const double tgefStrictMinProbability = 0.7311;
const String tgefAutoFullMode = 'auto_full';
const Set<String> _tgefModes = {'auto_full', 'off', 'manual'};

enum TgefSpeciesRole { ignore, positive, negative }

class TgefAdaptationSource {
  const TgefAdaptationSource({required this.path, required this.speciesCounts});

  factory TgefAdaptationSource.fromJson(Map<String, dynamic> json) {
    final counts = <String, int>{};
    final rawCounts = json['species_counts'];
    if (rawCounts is Map) {
      rawCounts.forEach((key, value) {
        final name = key.toString().trim();
        final count = _intValue(value);
        if (name.isNotEmpty && count > 0) counts[name] = count;
      });
    }
    return TgefAdaptationSource(
      path: json['path']?.toString().trim() ?? '',
      speciesCounts: Map<String, int>.unmodifiable(counts),
    );
  }

  final String path;
  final Map<String, int> speciesCounts;
}

class TgefAdaptationSnapshot {
  const TgefAdaptationSnapshot({
    required this.active,
    required this.stale,
    required this.positiveSpecies,
    required this.negativeSpecies,
    required this.positiveCount,
    required this.negativeCount,
    required this.profile,
    required this.revision,
    required this.sources,
    required this.source,
    this.mode,
    this.eligibleCount = 0,
  });

  factory TgefAdaptationSnapshot.fromJson(Map<String, dynamic> json) {
    final profile = json['profile']?.toString().trim().toLowerCase();
    return TgefAdaptationSnapshot(
      active: json['active'] == true,
      stale: json['stale'] == true,
      positiveSpecies: _stringList(json['positive_species']),
      negativeSpecies: _stringList(json['negative_species']),
      positiveCount: _intValue(json['positive_count']),
      negativeCount: _intValue(json['negative_count']),
      profile: profile == 'strict' ? 'strict' : 'standard',
      revision: json['revision']?.toString() ?? '',
      sources: _sourceList(json['sources']),
      source: json['source']?.toString().trim() ?? '',
      mode: _tgefMode(json['mode']),
      eligibleCount: _intValue(json['eligible_count']),
    );
  }

  final bool active;
  final bool stale;
  final List<String> positiveSpecies;
  final List<String> negativeSpecies;
  final int positiveCount;
  final int negativeCount;
  final String profile;
  final String revision;
  final List<TgefAdaptationSource> sources;
  final String source;
  final String? mode;
  final int eligibleCount;

  bool get hasSavedSelection =>
      active || positiveSpecies.isNotEmpty || negativeSpecies.isNotEmpty;

  bool get hasMode => mode != null;

  bool get isLegacy => mode == null;

  bool get isAutoFull => mode == tgefAutoFullMode;

  bool get isManual => mode == 'manual';

  bool get isOff => mode == 'off';
}

class TgefAdaptationSubmission {
  const TgefAdaptationSubmission({
    this.mode,
    required this.enabled,
    this.positiveSpecies = const <String>[],
    this.negativeSpecies = const <String>[],
    this.profile = 'standard',
    required this.revision,
    this.source = '',
  });

  final String? mode;
  final bool enabled;
  final List<String> positiveSpecies;
  final List<String> negativeSpecies;
  final String profile;
  final String revision;
  final String source;
}

typedef TgefAdaptationSubmitter =
    Future<Map<String, dynamic>> Function(TgefAdaptationSubmission submission);

class DinoTgefAdaptationPanel extends StatefulWidget {
  const DinoTgefAdaptationPanel({
    required this.snapshot,
    required this.learnedSpeciesCounts,
    required this.originalSpecies,
    required this.submitting,
    required this.apiClient,
    required this.modelPath,
    required this.onLearningChanged,
    required this.onApply,
    super.key,
  });

  final TgefAdaptationSnapshot snapshot;
  final Map<String, int> learnedSpeciesCounts;
  final Set<String>? originalSpecies;
  final bool submitting;
  final NeriApiClient apiClient;
  final String modelPath;
  final Future<void> Function() onLearningChanged;
  final TgefAdaptationSubmitter onApply;

  @override
  State<DinoTgefAdaptationPanel> createState() =>
      _DinoTgefAdaptationPanelState();
}

class _DinoTgefAdaptationPanelState extends State<DinoTgefAdaptationPanel> {
  Map<String, TgefSpeciesRole> _roles = const {};
  String _profile = 'standard';
  String _revision = '';
  String _source = '';
  String _serverSignature = '';
  String _candidateSignature = '';
  bool _submitting = false;
  bool? _pendingEnabled;
  String? _error;

  bool get _locked => _submitting || widget.submitting;

  @override
  void initState() {
    super.initState();
    _syncFromWidget(force: true);
  }

  @override
  void didUpdateWidget(covariant DinoTgefAdaptationPanel oldWidget) {
    super.didUpdateWidget(oldWidget);
    _syncFromWidget(force: false);
  }

  Map<String, int> _sampleCounts() {
    final counts = <String, int>{};
    widget.learnedSpeciesCounts.forEach((name, count) {
      final normalized = name.trim();
      if (normalized.isNotEmpty && count > 0) {
        counts[normalized] = count;
      }
    });
    return counts;
  }

  Map<String, int> _countsForSource(String source) {
    final total = _sampleCounts();
    if (widget.snapshot.sources.isEmpty || source.isEmpty) return total;
    for (final item in widget.snapshot.sources) {
      if (item.path != source) continue;
      final counts = <String, int>{};
      item.speciesCounts.forEach((name, count) {
        final normalized = name.trim();
        if (normalized.isNotEmpty && count > 0) {
          counts[normalized] = count;
        }
      });
      return counts;
    }
    return const <String, int>{};
  }

  String _normalizedSource(String source) {
    final trimmed = source.trim();
    if (trimmed.isEmpty || widget.snapshot.sources.isEmpty) return '';
    return widget.snapshot.sources.any((item) => item.path == trimmed)
        ? trimmed
        : '';
  }

  String _sourceLabel(String source) {
    final trimmed = source.trim();
    if (trimmed.isEmpty) return '全部';
    final normalized = trimmed.replaceAll('\\', '/');
    final parts = normalized
        .split('/')
        .where((part) => part.isNotEmpty)
        .toList(growable: false);
    return parts.isEmpty ? trimmed : parts.last;
  }

  Set<String> _knownSpecies() {
    final original = widget.originalSpecies;
    if (original == null) return const <String>{};
    return original
        .map((name) => name.trim())
        .where((name) => name.isNotEmpty)
        .toSet();
  }

  List<String> _knownCandidates(Map<String, int> counts, Set<String> known) =>
      counts.keys.where(known.contains).toList()..sort();

  List<String> _newCandidates(Map<String, int> counts, Set<String> known) =>
      counts.keys.where((name) => !known.contains(name)).toList()..sort();

  String _snapshotSignature(TgefAdaptationSnapshot snapshot) {
    final positive = [...snapshot.positiveSpecies]..sort();
    final negative = [...snapshot.negativeSpecies]..sort();
    return [
      snapshot.active,
      snapshot.profile,
      snapshot.revision,
      snapshot.source,
      positive.join('\u001f'),
      negative.join('\u001f'),
    ].join('\u001e');
  }

  String _buildCandidateSignature(
    List<String> knownNames,
    List<String> newNames,
  ) => '${knownNames.join('\u001f')}\u001e${newNames.join('\u001f')}';

  Map<String, TgefSpeciesRole> _appliedRoles(
    List<String> candidates,
    Set<String> known,
  ) {
    final roles = <String, TgefSpeciesRole>{
      for (final name in candidates) name: TgefSpeciesRole.ignore,
    };
    for (final name in widget.snapshot.positiveSpecies) {
      if (roles.containsKey(name)) roles[name] = TgefSpeciesRole.positive;
    }
    for (final name in widget.snapshot.negativeSpecies) {
      if (roles.containsKey(name) &&
          !known.contains(name) &&
          roles[name] != TgefSpeciesRole.positive) {
        roles[name] = TgefSpeciesRole.negative;
      }
    }
    if (!widget.snapshot.hasSavedSelection) {
      for (final name in candidates) {
        if (known.contains(name)) roles[name] = TgefSpeciesRole.positive;
      }
    }
    return roles;
  }

  void _syncFromWidget({required bool force}) {
    final nextServerSignature = _snapshotSignature(widget.snapshot);

    if (force || nextServerSignature != _serverSignature) {
      _source = _normalizedSource(widget.snapshot.source);
      final counts = _countsForSource(_source);
      final known = _knownSpecies();
      final knownNames = _knownCandidates(counts, known);
      final newNames = _newCandidates(counts, known);
      final candidates = [...knownNames, ...newNames];
      _roles = _appliedRoles(candidates, known);
      _profile = widget.snapshot.profile;
      _revision = widget.snapshot.revision;
      _serverSignature = nextServerSignature;
      _candidateSignature = _buildCandidateSignature(knownNames, newNames);
      return;
    }

    if (widget.snapshot.sources.isEmpty) {
      _source = '';
    } else if (_source.isNotEmpty &&
        !widget.snapshot.sources.any((item) => item.path == _source)) {
      _source = '';
    }

    final counts = _countsForSource(_source);
    final known = _knownSpecies();
    final knownNames = _knownCandidates(counts, known);
    final newNames = _newCandidates(counts, known);
    final candidates = [...knownNames, ...newNames];
    final nextCandidateSignature = _buildCandidateSignature(
      knownNames,
      newNames,
    );

    if (nextCandidateSignature != _candidateSignature) {
      final applied = _appliedRoles(candidates, known);
      final next = <String, TgefSpeciesRole>{};
      for (final name in candidates) {
        final existing = _roles[name];
        final invalidKnownNegative =
            known.contains(name) && existing == TgefSpeciesRole.negative;
        if (existing != null && !invalidKnownNegative) {
          next[name] = existing;
        } else if (applied[name] != TgefSpeciesRole.ignore) {
          next[name] = applied[name]!;
        } else if (!widget.snapshot.hasSavedSelection && known.contains(name)) {
          next[name] = TgefSpeciesRole.positive;
        } else {
          next[name] = TgefSpeciesRole.ignore;
        }
      }
      _roles = next;
      _candidateSignature = nextCandidateSignature;
    }
    _revision = widget.snapshot.revision;
  }

  void _setSource(String source) {
    final normalized = _normalizedSource(source);
    if (_locked || normalized == _source) return;
    final counts = _countsForSource(normalized);
    final known = _knownSpecies();
    final knownNames = _knownCandidates(counts, known);
    final newNames = _newCandidates(counts, known);
    final candidates = [...knownNames, ...newNames];
    setState(() {
      _error = null;
      _source = normalized;
      _roles = _appliedRoles(candidates, known);
      _candidateSignature = _buildCandidateSignature(knownNames, newNames);
    });
  }

  void _setRole(String name, TgefSpeciesRole role) {
    if (_locked) return;
    setState(() {
      _error = null;
      _roles = {..._roles, name: role};
    });
  }

  void _selectKnownCatalog(Map<String, int> counts, Set<String> known) {
    if (_locked) return;
    setState(() {
      _error = null;
      final updated = <String, TgefSpeciesRole>{..._roles};
      for (final name in _knownCandidates(counts, known)) {
        updated[name] = TgefSpeciesRole.positive;
      }
      _roles = updated;
    });
  }

  void _clearRoles() {
    if (_locked) return;
    setState(() {
      _error = null;
      _roles = {for (final name in _roles.keys) name: TgefSpeciesRole.ignore};
    });
  }

  void _restoreApplied() {
    if (_locked || !widget.snapshot.hasSavedSelection) return;
    final appliedSource = _normalizedSource(widget.snapshot.source);
    final counts = _countsForSource(appliedSource);
    final known = _knownSpecies();
    final knownNames = _knownCandidates(counts, known);
    final newNames = _newCandidates(counts, known);
    final candidates = [...knownNames, ...newNames];
    setState(() {
      _error = null;
      _source = appliedSource;
      _roles = _rolesFromAppliedOnly(candidates, known);
      _profile = widget.snapshot.profile;
      _candidateSignature = _buildCandidateSignature(knownNames, newNames);
    });
  }

  Map<String, TgefSpeciesRole> _rolesFromAppliedOnly(
    List<String> candidates,
    Set<String> known,
  ) {
    final roles = <String, TgefSpeciesRole>{
      for (final name in candidates) name: TgefSpeciesRole.ignore,
    };
    for (final name in widget.snapshot.positiveSpecies) {
      if (roles.containsKey(name)) roles[name] = TgefSpeciesRole.positive;
    }
    for (final name in widget.snapshot.negativeSpecies) {
      if (roles.containsKey(name) &&
          !known.contains(name) &&
          roles[name] != TgefSpeciesRole.positive) {
        roles[name] = TgefSpeciesRole.negative;
      }
    }
    return roles;
  }

  List<String> _selected(TgefSpeciesRole role, List<String> candidates) =>
      candidates.where((name) => _roles[name] == role).toList(growable: false);

  bool _matchesApplied(
    Set<String> selectedPositive,
    Set<String> selectedNegative,
  ) {
    final snapshot = widget.snapshot;
    return _profile == snapshot.profile &&
        _source == snapshot.source &&
        selectedPositive.length == snapshot.positiveSpecies.toSet().length &&
        selectedPositive.containsAll(snapshot.positiveSpecies) &&
        selectedNegative.length == snapshot.negativeSpecies.toSet().length &&
        selectedNegative.containsAll(snapshot.negativeSpecies);
  }

  Future<void> _submit({
    required bool enabled,
    required List<String> positiveSpecies,
    required List<String> negativeSpecies,
  }) async {
    if (_locked) return;
    final submission = TgefAdaptationSubmission(
      enabled: enabled,
      positiveSpecies: enabled
          ? List<String>.unmodifiable(positiveSpecies)
          : const <String>[],
      negativeSpecies: enabled
          ? List<String>.unmodifiable(negativeSpecies)
          : const <String>[],
      profile: _profile,
      revision: _revision.isEmpty ? widget.snapshot.revision : _revision,
      source: _source,
    );
    setState(() {
      _submitting = true;
      _pendingEnabled = enabled;
      _error = null;
    });
    try {
      await widget.onApply(submission);
    } catch (error) {
      if (mounted) {
        setState(() => _error = _formatError(error));
      }
    } finally {
      if (mounted) {
        setState(() {
          _submitting = false;
          _pendingEnabled = null;
        });
      }
    }
  }

  Future<void> _submitAuto({required bool enabled}) async {
    if (_locked) return;
    final submission = TgefAdaptationSubmission(
      mode: tgefAutoFullMode,
      enabled: enabled,
      revision: widget.snapshot.revision,
    );
    setState(() {
      _submitting = true;
      _pendingEnabled = enabled;
      _error = null;
    });
    try {
      await widget.onApply(submission);
    } catch (error) {
      if (mounted) {
        setState(() => _error = _formatError(error));
      }
    } finally {
      if (mounted) {
        setState(() {
          _submitting = false;
          _pendingEnabled = null;
        });
      }
    }
  }

  Future<void> _openHistoryImport() async {
    if (_locked) return;
    await showDialog<void>(
      context: context,
      barrierDismissible: false,
      builder: (_) => DinoLearningHistoryImportDialog(
        apiClient: widget.apiClient,
        modelPath: widget.modelPath,
        onLearningChanged: widget.onLearningChanged,
      ),
    );
  }

  String _formatError(Object error) {
    if (error is TimeoutException) {
      return error.message ?? '请求超时，请稍后重试';
    }
    return error
        .toString()
        .replaceFirst(RegExp(r'^[A-Za-z]+Exception:\s*'), '')
        .trim();
  }

  String _profileLabel(String profile) => profile == 'strict' ? '严格' : '标准';

  String _shortRevision(String revision) {
    final trimmed = revision.trim();
    if (trimmed.isEmpty) return '未记录';
    return trimmed.length <= 10 ? trimmed : trimmed.substring(0, 10);
  }

  String _autoModeLabel(TgefAdaptationSnapshot snapshot) {
    if (snapshot.isAutoFull) return '全量自动';
    if (snapshot.isManual) return '旧版手动';
    return '未开启';
  }

  Widget _buildAuto(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final text = theme.textTheme;
    final snapshot = widget.snapshot;
    final eligible = snapshot.eligibleCount;
    final fitted = snapshot.positiveCount;
    final autoEnabled = snapshot.isAutoFull;
    final autoLoaded = autoEnabled && snapshot.active && !snapshot.stale;
    final waitingForSamples = autoEnabled && !snapshot.active && eligible <= 0;
    final autoFitting = autoEnabled && !snapshot.active && eligible > 0;
    final manualActive = snapshot.active && snapshot.isManual;
    final canEnable = !_locked && !autoEnabled;
    final canRollback = !_locked && (autoEnabled || snapshot.active);
    final title = manualActive
        ? '旧版手动拟合'
        : autoLoaded
        ? '自动全量拟合'
        : waitingForSamples
        ? '等待动物样本'
        : autoFitting
        ? '正在自动拟合'
        : '自动全量拟合未开启';
    final subtitle = manualActive
        ? '当前加载旧版手动拟合。可改用自动全量，或回退原模型。'
        : autoLoaded
        ? '当前加载 $fitted 个有效动物样本的拟合模型，后续样本会自动更新。'
        : waitingForSamples
        ? '已开启自动全量拟合。确认或导入有效动物样本后会自动开始。'
        : autoFitting
        ? '已开启自动全量拟合，正在后台更新；完成前新任务加载原模型。'
        : '当前加载原模型。开启后使用全部机位的有效动物样本自动拟合。';
    final actionLabel = _submitting && _pendingEnabled == true
        ? '正在开启…'
        : manualActive
        ? '改用自动全量'
        : '开启自动全量';
    final footerSummary =
        '候选 $eligible 个 · 拟合样本 $fitted 个'
        '${snapshot.isManual ? ' · 旧版手动' : ''}';

    return Column(
      children: [
        Expanded(
          child: ListView(
            key: const PageStorageKey('tgef-adaptation-panel'),
            padding: const EdgeInsets.fromLTRB(12, 12, 12, 8),
            children: [
              SectionCard(
                title: title,
                icon: snapshot.active
                    ? Icons.verified_rounded
                    : autoEnabled
                    ? Icons.sync_rounded
                    : Icons.auto_awesome_rounded,
                subtitle: subtitle,
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    Wrap(
                      spacing: 20,
                      runSpacing: 10,
                      children: [
                        _Metric(
                          label: '当前加载',
                          value: snapshot.active ? '本地拟合' : '原模型',
                        ),
                        _Metric(label: '模式', value: _autoModeLabel(snapshot)),
                        _Metric(label: '候选样本', value: '$eligible'),
                        _Metric(label: '拟合样本', value: '$fitted'),
                      ],
                    ),
                    if (snapshot.stale && snapshot.isManual)
                      Padding(
                        padding: const EdgeInsets.only(top: 12),
                        child: Container(
                          padding: const EdgeInsets.all(10),
                          decoration: BoxDecoration(
                            color: colors.errorContainer,
                            borderRadius: BorderRadius.circular(12),
                          ),
                          child: Row(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Icon(
                                Icons.warning_amber_rounded,
                                color: colors.onErrorContainer,
                                size: 20,
                              ),
                              const SizedBox(width: 8),
                              Expanded(
                                child: Text(
                                  '样本已变化，当前仍加载上次手动拟合。',
                                  style: text.bodyMedium?.copyWith(
                                    color: colors.onErrorContainer,
                                  ),
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                  ],
                ),
              ),
              const SizedBox(height: 8),
              SectionCard(
                title: '范围、候选与已生效',
                icon: Icons.camera_alt_rounded,
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text('覆盖全部机位的已确认有效动物样本。', style: text.bodyMedium),
                    const SizedBox(height: 6),
                    Text(
                      snapshot.active
                          ? '已生效：$fitted 个拟合样本，新任务加载本地拟合。'
                          : '已生效：无，当前新任务加载原模型。',
                      style: text.titleSmall,
                    ),
                    const SizedBox(height: 6),
                    Text(
                      autoEnabled
                          ? waitingForSamples
                                ? '当前候选 $eligible 个；确认或导入有效动物样本后会自动开始。'
                                : autoFitting
                                ? '当前候选 $eligible 个；后台自动更新中，完成后自动生效。'
                                : '当前候选 $eligible 个；后续样本变化会自动重新拟合。'
                          : '当前候选 $eligible 个；未开启时不会改变原模型，开启后自动拟合并持续更新。',
                      style: text.bodySmall?.copyWith(
                        color: colors.onSurfaceVariant,
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 8),
              Card.filled(
                color: colors.secondaryContainer.withValues(alpha: 0.55),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(20),
                ),
                child: Padding(
                  padding: const EdgeInsets.all(14),
                  child: Text(
                    '回退仅停用本地拟合并恢复原模型，不会删除确认记录、学习样本或候选数据；可随时重新开启。已有识别结果不会自动改变。',
                    style: text.bodySmall,
                  ),
                ),
              ),
              if (eligible <= 0)
                Padding(
                  padding: const EdgeInsets.all(16),
                  child: Text(
                    autoEnabled
                        ? '暂无可用动物样本。确认或导入有效动物样本后会自动开始拟合。'
                        : '暂无可用动物样本；仍可先开启，后续有效动物样本会自动拟合。',
                    style: text.bodyMedium?.copyWith(
                      color: colors.onSurfaceVariant,
                    ),
                  ),
                ),
            ],
          ),
        ),
        const Divider(height: 1),
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 10, 16, 12),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Text(
                footerSummary,
                style: text.bodySmall?.copyWith(color: colors.onSurfaceVariant),
              ),
              if (_error != null)
                Padding(
                  padding: const EdgeInsets.only(top: 6),
                  child: Text(
                    '操作失败：$_error',
                    style: text.bodySmall?.copyWith(color: colors.error),
                  ),
                ),
              const SizedBox(height: 8),
              Wrap(
                alignment: WrapAlignment.end,
                spacing: 8,
                runSpacing: 8,
                children: [
                  OutlinedButton.icon(
                    key: const ValueKey('tgef-history-import'),
                    onPressed: _locked ? null : _openHistoryImport,
                    icon: const Icon(Icons.history_rounded),
                    label: const Text('导入历史样本'),
                  ),
                  if (autoEnabled || snapshot.active)
                    OutlinedButton.icon(
                      key: const ValueKey('tgef-disable-adaptation'),
                      onPressed: canRollback
                          ? () => _submitAuto(enabled: false)
                          : null,
                      icon: _submitting && _pendingEnabled == false
                          ? const SettingsProgressIndicator()
                          : const Icon(Icons.undo_rounded),
                      label: Text(
                        _submitting && _pendingEnabled == false
                            ? '正在回退…'
                            : '回退原模型',
                      ),
                    ),
                  if (!autoEnabled)
                    FilledButton.icon(
                      key: const ValueKey('tgef-apply-adaptation'),
                      onPressed: canEnable
                          ? () => _submitAuto(enabled: true)
                          : null,
                      icon: _submitting && _pendingEnabled == true
                          ? const SettingsProgressIndicator()
                          : const Icon(Icons.auto_awesome_rounded),
                      label: Text(actionLabel),
                    ),
                ],
              ),
            ],
          ),
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    if (!widget.snapshot.isLegacy) return _buildAuto(context);
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final text = theme.textTheme;
    final counts = _countsForSource(_source);
    final known = _knownSpecies();
    final knownNames = _knownCandidates(counts, known);
    final newNames = _newCandidates(counts, known);
    final candidates = [...knownNames, ...newNames];
    final positive = _selected(TgefSpeciesRole.positive, candidates);
    final negative = _selected(TgefSpeciesRole.negative, candidates);
    final positiveSamples = positive.fold<int>(
      0,
      (total, name) => total + (counts[name] ?? 0),
    );
    final negativeSamples = negative.fold<int>(
      0,
      (total, name) => total + (counts[name] ?? 0),
    );
    final dirty = !_matchesApplied(positive.toSet(), negative.toSet());
    final hasAvailablePositive = positive.any(
      (name) => (counts[name] ?? 0) > 0,
    );
    final snapshot = widget.snapshot;
    final originalMissing = widget.originalSpecies == null;

    return Column(
      children: [
        Expanded(
          child: ListView(
            key: const PageStorageKey('tgef-adaptation-panel'),
            padding: const EdgeInsets.fromLTRB(12, 12, 12, 8),
            children: [
              SectionCard(
                title: snapshot.active ? '本地增量已启用' : '本地增量未启用',
                icon: Icons.auto_awesome_rounded,
                subtitle: snapshot.active
                    ? '识别会使用已应用的正例和负例；未选或缺少当地支持的类别仍会被拒识。'
                    : '当前使用原模型。选择正例后可应用本地增量。',
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    Wrap(
                      spacing: 20,
                      runSpacing: 10,
                      children: [
                        _Metric(
                          label: '状态',
                          value: snapshot.active ? '已启用' : '未启用',
                        ),
                        _Metric(
                          label: '正例事件',
                          value: '${snapshot.positiveCount}',
                        ),
                        _Metric(
                          label: '负例事件',
                          value: '${snapshot.negativeCount}',
                        ),
                        _Metric(
                          label: '配置',
                          value: _profileLabel(snapshot.profile),
                        ),
                        Tooltip(
                          message: snapshot.revision.isEmpty
                              ? '尚无样本修订标识'
                              : '完整样本修订：${snapshot.revision}',
                          child: _Metric(
                            label: '样本修订',
                            value: _shortRevision(snapshot.revision),
                          ),
                        ),
                        Tooltip(
                          message: snapshot.source.isEmpty
                              ? '已应用范围：全部样本'
                              : '已应用范围：${snapshot.source}',
                          child: _Metric(
                            label: '已应用范围',
                            value: _sourceLabel(snapshot.source),
                          ),
                        ),
                      ],
                    ),
                    if (snapshot.stale)
                      Padding(
                        padding: const EdgeInsets.only(top: 12),
                        child: Container(
                          padding: const EdgeInsets.all(10),
                          decoration: BoxDecoration(
                            color: colors.errorContainer,
                            borderRadius: BorderRadius.circular(12),
                          ),
                          child: Row(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Icon(
                                Icons.warning_amber_rounded,
                                color: colors.onErrorContainer,
                                size: 20,
                              ),
                              const SizedBox(width: 8),
                              Expanded(
                                child: Text(
                                  '学习样本已变化，需要重新应用后才会生效。',
                                  style: text.bodyMedium?.copyWith(
                                    color: colors.onErrorContainer,
                                  ),
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                  ],
                ),
              ),
              const SizedBox(height: 8),
              SectionCard(
                title: '训练样本范围',
                icon: Icons.folder_copy_rounded,
                subtitle: '范围只筛选本次训练样本；应用后的模型会用于后续全部新任务，未重新应用前继续沿用上一次快照。',
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    InputDecorator(
                      decoration: const InputDecoration(
                        labelText: '训练样本来源',
                        border: OutlineInputBorder(),
                        isDense: true,
                        contentPadding: EdgeInsets.symmetric(
                          horizontal: 12,
                          vertical: 6,
                        ),
                      ),
                      child: DropdownButtonHideUnderline(
                        child: DropdownButton<String>(
                          key: const ValueKey('tgef-source-dropdown'),
                          value: _source,
                          isExpanded: true,
                          isDense: true,
                          onChanged: _locked
                              ? null
                              : (value) {
                                  if (value != null) _setSource(value);
                                },
                          items: [
                            const DropdownMenuItem<String>(
                              value: '',
                              child: Text(
                                '全部调查（全部样本）',
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                              ),
                            ),
                            for (final source in snapshot.sources)
                              DropdownMenuItem<String>(
                                value: source.path,
                                child: Text(
                                  source.path,
                                  maxLines: 1,
                                  overflow: TextOverflow.ellipsis,
                                ),
                              ),
                          ],
                        ),
                      ),
                    ),
                    const SizedBox(height: 8),
                    Text(
                      snapshot.sources.isEmpty
                          ? '当前接口未提供分来源样本，使用全部学习记录。'
                          : _source.isEmpty
                          ? '当前使用全部调查目录中的学习样本。'
                          : '当前只显示 ${_sourceLabel(_source)} 中的可训练样本。',
                      style: text.bodySmall?.copyWith(
                        color: colors.onSurfaceVariant,
                      ),
                    ),
                    if (_source != _normalizedSource(snapshot.source)) ...[
                      const SizedBox(height: 4),
                      Text(
                        '待应用范围：${_sourceLabel(_source)}（尚未应用）',
                        style: text.bodySmall?.copyWith(color: colors.primary),
                      ),
                    ],
                  ],
                ),
              ),
              const SizedBox(height: 8),
              SectionCard(
                title: '拒识宽松度',
                icon: Icons.tune_rounded,
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    SegmentedButton<String>(
                      key: const ValueKey('tgef-profile'),
                      showSelectedIcon: false,
                      style: const ButtonStyle(
                        visualDensity: VisualDensity.compact,
                        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                      ),
                      segments: const [
                        ButtonSegment<String>(
                          value: 'standard',
                          label: Text('标准'),
                        ),
                        ButtonSegment<String>(
                          value: 'strict',
                          label: Text('严格'),
                        ),
                      ],
                      selected: <String>{_profile},
                      onSelectionChanged: _locked
                          ? null
                          : (selection) {
                              if (selection.isEmpty) return;
                              setState(() {
                                _error = null;
                                _profile = selection.first;
                              });
                            },
                    ),
                    const SizedBox(height: 10),
                    Text(
                      '标准：需要本地近邻支持，且比负例相似度高至少 ${tgefStandardMargin.toStringAsFixed(2)}。',
                      style: text.bodySmall,
                    ),
                    const SizedBox(height: 4),
                    Text(
                      '严格：需要本地近邻支持，比负例相似度高至少 ${tgefStrictMargin.toStringAsFixed(2)}，且最大概率 ≥ ${tgefStrictMinProbability.toStringAsFixed(4)}。',
                      style: text.bodySmall,
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 8),
              Card.filled(
                color: colors.secondaryContainer.withValues(alpha: 0.55),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(20),
                ),
                child: Padding(
                  padding: const EdgeInsets.all(14),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text('适用范围与生效说明', style: text.titleSmall),
                      const SizedBox(height: 6),
                      Text(
                        '仅所选正例类别能自动放行；未选正例或没有当地近邻支持的类别会被拒识。',
                        style: text.bodySmall,
                      ),
                      const SizedBox(height: 4),
                      Text(
                        '名录内物种可选正例或忽略；未入名录的新增种默认忽略，可选新增正例或负例，不能同名正负重叠。',
                        style: text.bodySmall,
                      ),
                      const SizedBox(height: 4),
                      Text(
                        '学习记录是相同编码器共享的本机样本；关闭后回退原模型并保留记录。',
                        style: text.bodySmall,
                      ),
                      const SizedBox(height: 4),
                      Text(
                        '不承诺准确率。应用后需重新识别才生效；样本变更后需重新应用。',
                        style: text.bodySmall,
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 8),
              Wrap(
                spacing: 4,
                runSpacing: 4,
                children: [
                  TextButton.icon(
                    key: const ValueKey('tgef-select-catalog'),
                    onPressed: _locked || knownNames.isEmpty
                        ? null
                        : () => _selectKnownCatalog(counts, known),
                    icon: const Icon(Icons.select_all_rounded),
                    label: const Text('全选名录内'),
                  ),
                  TextButton.icon(
                    key: const ValueKey('tgef-clear-roles'),
                    onPressed: _locked ? null : () => _clearRoles(),
                    icon: const Icon(Icons.deselect_rounded),
                    label: const Text('清除'),
                  ),
                  if (dirty && snapshot.hasSavedSelection)
                    TextButton.icon(
                      key: const ValueKey('tgef-restore-applied'),
                      onPressed: _locked ? null : _restoreApplied,
                      icon: const Icon(Icons.restore_rounded),
                      label: const Text('恢复已应用'),
                    ),
                ],
              ),
              if (originalMissing)
                Padding(
                  padding: const EdgeInsets.fromLTRB(8, 2, 8, 8),
                  child: Text(
                    '未读取到基础模型物种清单，以下样本暂按新增种处理，新增种默认忽略。',
                    style: text.bodySmall?.copyWith(color: colors.error),
                  ),
                ),
              if (candidates.isEmpty)
                Padding(
                  padding: const EdgeInsets.all(16),
                  child: Text(
                    snapshot.sources.isNotEmpty && _source.isNotEmpty
                        ? '所选调查目录暂无可用于本地增量的已确认样本。'
                        : '尚无本地学习样本。可批量导入历史校验样本，或先人工确认照片或视频框并等待学习完成，再回来应用本地增量。',
                    style: text.bodyMedium?.copyWith(
                      color: colors.onSurfaceVariant,
                    ),
                  ),
                )
              else ...[
                if (knownNames.isNotEmpty) ...[
                  _SectionLabel(
                    title: '名录内物种（${knownNames.length}）',
                    subtitle: '可选正例或忽略。',
                  ),
                  for (final name in knownNames)
                    _SpeciesRoleTile(
                      name: name,
                      sampleCount: counts[name] ?? 0,
                      known: true,
                      role: _roles[name] ?? TgefSpeciesRole.ignore,
                      enabled: !_locked,
                      onChanged: (role) => _setRole(name, role),
                    ),
                ],
                if (newNames.isNotEmpty) ...[
                  const SizedBox(height: 8),
                  _SectionLabel(
                    title: '未入名录的新增物种（${newNames.length}）',
                    subtitle: '默认忽略，可设为新增正例或当地名录外负例。',
                  ),
                  for (final name in newNames)
                    _SpeciesRoleTile(
                      name: name,
                      sampleCount: counts[name] ?? 0,
                      known: false,
                      role: _roles[name] ?? TgefSpeciesRole.ignore,
                      enabled: !_locked,
                      onChanged: (role) => _setRole(name, role),
                    ),
                ],
              ],
            ],
          ),
        ),
        const Divider(height: 1),
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 10, 16, 12),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Text(
                '训练范围：${_sourceLabel(_source)} · 当前选择：正例 ${positive.length} 类 / $positiveSamples 个样本，负例 ${negative.length} 类 / $negativeSamples 个样本'
                '${snapshot.active ? (dirty ? ' · 有未应用更改' : ' · 与已应用一致') : ' · 尚未启用'}',
                style: text.bodySmall?.copyWith(color: colors.onSurfaceVariant),
              ),
              if (!hasAvailablePositive && candidates.isNotEmpty)
                Padding(
                  padding: const EdgeInsets.only(top: 4),
                  child: Text(
                    '至少选择一个有本地样本的正例物种后才能应用；负例可选。',
                    style: text.bodySmall?.copyWith(color: colors.error),
                  ),
                ),
              if (_error != null)
                Padding(
                  padding: const EdgeInsets.only(top: 6),
                  child: Text(
                    '应用失败：$_error',
                    style: text.bodySmall?.copyWith(color: colors.error),
                  ),
                ),
              const SizedBox(height: 8),
              Wrap(
                alignment: WrapAlignment.end,
                spacing: 8,
                runSpacing: 8,
                children: [
                  OutlinedButton.icon(
                    key: const ValueKey('tgef-history-import'),
                    onPressed: _locked ? null : _openHistoryImport,
                    icon: const Icon(Icons.history_rounded),
                    label: const Text('导入历史样本'),
                  ),
                  OutlinedButton.icon(
                    key: const ValueKey('tgef-disable-adaptation'),
                    onPressed: !_locked && snapshot.active
                        ? () => _submit(
                            enabled: false,
                            positiveSpecies: const <String>[],
                            negativeSpecies: const <String>[],
                          )
                        : null,
                    icon: const Icon(Icons.undo_rounded),
                    label: const Text('关闭并回退原模型'),
                  ),
                  FilledButton.icon(
                    key: const ValueKey('tgef-apply-adaptation'),
                    onPressed: !_locked && hasAvailablePositive
                        ? () => _submit(
                            enabled: true,
                            positiveSpecies: positive,
                            negativeSpecies: negative,
                          )
                        : null,
                    icon: _locked
                        ? const SettingsProgressIndicator()
                        : const Icon(Icons.play_arrow_rounded),
                    label: Text(_locked ? '正在应用…' : '应用配置'),
                  ),
                ],
              ),
            ],
          ),
        ),
      ],
    );
  }
}

class _Metric extends StatelessWidget {
  const _Metric({required this.label, required this.value});

  final String label;
  final String value;

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final colors = Theme.of(context).colorScheme;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        OverflowMarquee(
          value,
          style: text.titleMedium?.copyWith(color: colors.primary),
        ),
        Text(
          label,
          style: text.bodySmall?.copyWith(color: colors.onSurfaceVariant),
        ),
      ],
    );
  }
}

class _SectionLabel extends StatelessWidget {
  const _SectionLabel({required this.title, required this.subtitle});

  final String title;
  final String subtitle;

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final colors = Theme.of(context).colorScheme;
    return Padding(
      padding: const EdgeInsets.fromLTRB(8, 8, 8, 6),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(title, style: text.titleSmall),
          const SizedBox(height: 2),
          Text(
            subtitle,
            style: text.bodySmall?.copyWith(color: colors.onSurfaceVariant),
          ),
        ],
      ),
    );
  }
}

class _SpeciesRoleTile extends StatelessWidget {
  const _SpeciesRoleTile({
    required this.name,
    required this.sampleCount,
    required this.known,
    required this.role,
    required this.enabled,
    required this.onChanged,
  });

  final String name;
  final int sampleCount;
  final bool known;
  final TgefSpeciesRole role;
  final bool enabled;
  final ValueChanged<TgefSpeciesRole> onChanged;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final text = theme.textTheme;
    final segments = known
        ? const [
            ButtonSegment<TgefSpeciesRole>(
              value: TgefSpeciesRole.positive,
              label: Text('正例', key: ValueKey<String>('tgef-role-positive')),
            ),
            ButtonSegment<TgefSpeciesRole>(
              value: TgefSpeciesRole.ignore,
              label: Text('忽略', key: ValueKey<String>('tgef-role-ignore')),
            ),
          ]
        : const [
            ButtonSegment<TgefSpeciesRole>(
              value: TgefSpeciesRole.positive,
              label: Text('新增正例', key: ValueKey<String>('tgef-role-positive')),
            ),
            ButtonSegment<TgefSpeciesRole>(
              value: TgefSpeciesRole.negative,
              label: Text('负例', key: ValueKey<String>('tgef-role-negative')),
            ),
            ButtonSegment<TgefSpeciesRole>(
              value: TgefSpeciesRole.ignore,
              label: Text('忽略', key: ValueKey<String>('tgef-role-ignore')),
            ),
          ];
    return Card.outlined(
      key: ValueKey('tgef-species-$name'),
      margin: const EdgeInsets.only(bottom: 6),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
      child: Padding(
        padding: const EdgeInsets.fromLTRB(12, 10, 12, 10),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Expanded(
                  child: Text(
                    name,
                    style: text.titleSmall,
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
                const SizedBox(width: 8),
                Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 8,
                    vertical: 2,
                  ),
                  decoration: BoxDecoration(
                    color: known
                        ? colors.primaryContainer
                        : colors.tertiaryContainer,
                    borderRadius: BorderRadius.circular(999),
                  ),
                  child: Text(
                    known ? '名录内' : '新增',
                    style: text.labelSmall?.copyWith(
                      color: known
                          ? colors.onPrimaryContainer
                          : colors.onTertiaryContainer,
                    ),
                  ),
                ),
                const SizedBox(width: 8),
                Text(
                  '$sampleCount 个样本',
                  style: text.bodySmall?.copyWith(
                    color: colors.onSurfaceVariant,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            SegmentedButton<TgefSpeciesRole>(
              key: ValueKey('tgef-role-$name'),
              showSelectedIcon: false,
              style: const ButtonStyle(
                visualDensity: VisualDensity.compact,
                tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              ),
              segments: segments,
              selected: <TgefSpeciesRole>{role},
              onSelectionChanged: enabled
                  ? (selection) {
                      if (selection.isNotEmpty) onChanged(selection.first);
                    }
                  : null,
            ),
          ],
        ),
      ),
    );
  }
}

List<String> _stringList(dynamic value) {
  if (value is! List) return const <String>[];
  final seen = <String>{};
  final result = <String>[];
  for (final item in value) {
    if (item is! String) continue;
    final normalized = item.trim();
    if (normalized.isNotEmpty && seen.add(normalized)) {
      result.add(normalized);
    }
  }
  return List<String>.unmodifiable(result);
}

List<TgefAdaptationSource> _sourceList(dynamic value) {
  if (value is! List) return const <TgefAdaptationSource>[];
  final seen = <String>{};
  final result = <TgefAdaptationSource>[];
  for (final item in value) {
    if (item is! Map) continue;
    final source = TgefAdaptationSource.fromJson(
      Map<String, dynamic>.from(item),
    );
    if (source.path.isNotEmpty && seen.add(source.path)) result.add(source);
  }
  return List<TgefAdaptationSource>.unmodifiable(result);
}

int _intValue(dynamic value) {
  if (value is num) return value.toInt();
  if (value is String) return int.tryParse(value.trim()) ?? 0;
  return 0;
}

String? _tgefMode(dynamic value) {
  if (value is! String) return null;
  final normalized = value.trim().toLowerCase();
  return _tgefModes.contains(normalized) ? normalized : null;
}
