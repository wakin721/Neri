import 'dart:collection';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import '../utils/species_search.dart';
import '../models/review_frame.dart';
import 'review_frame_dialog.dart';
import 'species_autocomplete.dart';

import 'expressive_dialog.dart';
import 'rounded_scroll_viewport.dart';

class ClusterReviewFrame {
  const ClusterReviewFrame(this.id, this.filename, this.unit, this.rank);
  final String id, filename, unit;
  final int rank;
}

class ClusterReviewSelection {
  const ClusterReviewSelection(this.species, this.ids, this.confirmed);
  final String species;
  final List<String> ids, confirmed;
}

class PartZoomReviewDialog extends StatefulWidget {
  const PartZoomReviewDialog({
    super.key,
    required this.frames,
    this.existingSpecies = const [],
    required this.loadImage,
    this.loadFrame,
  });
  final List<ClusterReviewFrame> frames;
  final List<String> existingSpecies;
  final Future<Uint8List> Function(String id) loadImage;
  final ReviewFrameLoader? loadFrame;

  @override
  State<PartZoomReviewDialog> createState() => _PartZoomReviewDialogState();
}

class _PartZoomReviewDialogState extends State<PartZoomReviewDialog> {
  final excluded = <String>{};
  final confirmed = <String, String>{};
  final excludedFrames = <String>{};
  static const int _maxCachedImages = 64;
  final LinkedHashMap<String, Future<Uint8List>> images = LinkedHashMap();

  Future<Uint8List> _loadCachedImage(String id) {
    final existing = images.remove(id);
    if (existing != null) {
      images[id] = existing;
      return existing;
    }
    final created = widget.loadImage(id);
    images[id] = created;
    while (images.length > _maxCachedImages) {
      images.remove(images.keys.first);
    }
    return created;
  }

  final frameIndex = <String, int>{};
  final groups = <String, List<ClusterReviewFrame>>{};
  final species = TextEditingController();
  late final _search = SpeciesSearchIndex(widget.existingSpecies);

  @override
  void initState() {
    super.initState();
    for (final frame in widget.frames) {
      groups.putIfAbsent(frame.unit, () => []).add(frame);
    }
  }

  @override
  void dispose() {
    species.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final units = groups.keys.toList()
      ..sort((a, b) {
        int rank(String u) =>
            groups[u]!.first.rank == 0 ? 4 : groups[u]!.first.rank;
        final cmp = rank(a).compareTo(rank(b));
        return cmp == 0 ? a.compareTo(b) : cmp;
      });
    final retained = units
        .where(
          (u) =>
              !excluded.contains(u) &&
              groups[u]!.any((f) => !excludedFrames.contains(f.id)),
        )
        .toList();
    final requiredUnits = retained.take(3).toSet();
    final resolved = _search.resolve(species.text);
    final ready =
        requiredUnits.isNotEmpty &&
        requiredUnits.every(confirmed.containsKey) &&
        resolved != null &&
        resolved.isNotEmpty;
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final compactButtonStyle = TextButton.styleFrom(
      minimumSize: const Size(48, 48),
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(6)),
    );
    return AlertDialog(
      insetPadding: const EdgeInsets.all(16),
      title: NeriDialogTitle(icon: Icons.fact_check_outlined, title: '按簇审核'),
      content: SizedBox(
        width: 650,
        height: 480,
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            SpeciesAutocomplete(
              index: _search,
              controller: species,
              onChanged: (_) => setState(confirmed.clear),
              decoration: const InputDecoration(
                labelText: '簇内物种',
                hintText: '物种名、拼音或首字母',
              ),
            ),
            const SizedBox(height: 10),
            Semantics(
              liveRegion: true,
              child: Container(
                padding: const EdgeInsets.symmetric(
                  horizontal: 12,
                  vertical: 10,
                ),
                decoration: BoxDecoration(
                  color: scheme.surfaceContainerLow,
                  borderRadius: BorderRadius.circular(6),
                ),
                child: Row(
                  children: [
                    Icon(
                      ready
                          ? Icons.task_alt_rounded
                          : Icons.pending_actions_rounded,
                      size: 20,
                      color: ready ? scheme.primary : scheme.onSurfaceVariant,
                    ),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        '保留 ${retained.length} 段连拍，已核对 ${requiredUnits.where(confirmed.containsKey).length}/${requiredUnits.length} 段代表连拍',
                        style: theme.textTheme.bodyMedium?.copyWith(
                          color: scheme.onSurfaceVariant,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 10),
            Expanded(
              child: RoundedScrollCard(
                radius: 20,
                inset: 6,
                child: ListView.builder(
                  padding: EdgeInsets.zero,
                  itemCount: units.length,
                  itemBuilder: (context, i) {
                    final unit = units[i], frames = groups[unit]!;
                    final index = frameIndex[unit] ?? 0, frame = frames[index];
                    final kept = !excluded.contains(unit),
                        representative = requiredUnits.contains(unit);
                    return Padding(
                      padding: EdgeInsets.only(
                        bottom: i + 1 == units.length ? 0 : 6,
                      ),
                      child: Card.filled(
                        margin: EdgeInsets.zero,
                        color: scheme.surfaceContainerLowest,
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(6),
                        ),
                        clipBehavior: Clip.antiAlias,
                        child: ExpansionTile(
                          key: PageStorageKey(unit),
                          initiallyExpanded: i == 0,
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(6),
                          ),
                          collapsedShape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(6),
                          ),
                          backgroundColor: Colors.transparent,
                          collapsedBackgroundColor: Colors.transparent,
                          iconColor: scheme.onSurfaceVariant,
                          collapsedIconColor: scheme.onSurfaceVariant,
                          title: Text(
                            '${representative ? '代表连拍 · ' : ''}${frames.first.filename}',
                            style: theme.textTheme.titleSmall?.copyWith(
                              fontWeight: FontWeight.w600,
                            ),
                          ),
                          subtitle: Text(
                            '${frames.length} 个目标框 · ${kept
                                ? confirmed.containsKey(unit)
                                      ? '已核对'
                                      : '本次赋标'
                                : '已剔除，留待审核'}',
                            style: theme.textTheme.bodySmall?.copyWith(
                              color: scheme.onSurfaceVariant,
                            ),
                          ),
                          leading: Checkbox(
                            value: kept,
                            onChanged: (value) => setState(() {
                              confirmed.remove(unit);
                              if (value == true) {
                                excluded.remove(unit);
                              } else {
                                excluded.add(unit);
                              }
                            }),
                          ),
                          children: [
                            if (kept)
                              Padding(
                                padding: const EdgeInsets.fromLTRB(
                                  12,
                                  0,
                                  12,
                                  12,
                                ),
                                child: FutureBuilder<Uint8List>(
                                  future: _loadCachedImage(frame.id),
                                  builder: (context, snapshot) => Column(
                                    crossAxisAlignment:
                                        CrossAxisAlignment.stretch,
                                    children: [
                                      if (snapshot.hasData)
                                        Center(
                                          child: ClipRRect(
                                            borderRadius: BorderRadius.circular(
                                              6,
                                            ),
                                            child: Image.memory(
                                              snapshot.data!,
                                              height: 140,
                                              cacheHeight:
                                                  (140 *
                                                          MediaQuery.devicePixelRatioOf(
                                                            context,
                                                          ))
                                                      .round()
                                                      .clamp(64, 1024),
                                              fit: BoxFit.contain,
                                            ),
                                          ),
                                        )
                                      else if (snapshot.hasError)
                                        Center(
                                          child: TextButton(
                                            style: compactButtonStyle,
                                            onPressed: () => setState(() {
                                              images.remove(frame.id);
                                            }),
                                            child: const Text('重新加载目标图'),
                                          ),
                                        )
                                      else
                                        const LinearProgressIndicator(),
                                      const SizedBox(height: 8),
                                      Wrap(
                                        alignment: WrapAlignment.center,
                                        crossAxisAlignment:
                                            WrapCrossAlignment.center,
                                        spacing: 4,
                                        runSpacing: 4,
                                        children: [
                                          if (widget.loadFrame != null)
                                            IconButton(
                                              key: ValueKey(
                                                'partzoom-expand-${frame.id}',
                                              ),
                                              tooltip: '展开代表图',
                                              icon: const Icon(
                                                Icons.open_in_full_rounded,
                                                size: 18,
                                              ),
                                              onPressed: () =>
                                                  showReviewFrameDialog(
                                                    context,
                                                    title:
                                                        '连拍代表图 · ${frame.filename}',
                                                    load: () =>
                                                        widget.loadFrame!(
                                                          frame.id,
                                                        ),
                                                  ),
                                            ),
                                          IconButton(
                                            tooltip: '上一帧',
                                            onPressed: index == 0
                                                ? null
                                                : () => setState(
                                                    () => frameIndex[unit] =
                                                        index - 1,
                                                  ),
                                            icon: const Icon(
                                              Icons.chevron_left_rounded,
                                            ),
                                          ),
                                          Text(
                                            '${index + 1}/${frames.length}',
                                            style: theme.textTheme.labelLarge,
                                          ),
                                          IconButton(
                                            tooltip: '下一帧',
                                            onPressed:
                                                index + 1 == frames.length
                                                ? null
                                                : () => setState(
                                                    () => frameIndex[unit] =
                                                        index + 1,
                                                  ),
                                            icon: const Icon(
                                              Icons.chevron_right_rounded,
                                            ),
                                          ),
                                          if (frames.length > 1)
                                            TextButton(
                                              style: compactButtonStyle,
                                              onPressed: () => setState(() {
                                                confirmed.remove(unit);
                                                if (!excludedFrames.add(
                                                  frame.id,
                                                )) {
                                                  excludedFrames.remove(
                                                    frame.id,
                                                  );
                                                }
                                              }),
                                              child: Text(
                                                excludedFrames.contains(
                                                      frame.id,
                                                    )
                                                    ? '保留此框'
                                                    : '剔除此框',
                                              ),
                                            ),
                                          if (representative &&
                                              !excludedFrames.contains(
                                                frame.id,
                                              ))
                                            TextButton(
                                              style: compactButtonStyle,
                                              onPressed:
                                                  snapshot.hasData &&
                                                      species.text
                                                          .trim()
                                                          .isNotEmpty
                                                  ? () => setState(
                                                      () => confirmed[unit] =
                                                          frame.id,
                                                    )
                                                  : null,
                                              child: Text(
                                                confirmed.containsKey(unit)
                                                    ? '已核对'
                                                    : '确认代表连拍',
                                              ),
                                            ),
                                        ],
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
                ),
              ),
            ),
          ],
        ),
      ),
      actions: [
        TextButton(
          onPressed: () => Navigator.pop(context),
          child: const Text('取消'),
        ),
        FilledButton(
          onPressed: ready
              ? () => Navigator.pop(
                  context,
                  ClusterReviewSelection(
                    resolved,
                    [
                      for (final u in retained)
                        for (final f in groups[u]!)
                          if (!excludedFrames.contains(f.id)) f.id,
                    ],
                    [for (final u in requiredUnits) confirmed[u]!],
                  ),
                )
              : null,
          child: const Text('给保留目标一键赋标'),
        ),
      ],
    );
  }
}
