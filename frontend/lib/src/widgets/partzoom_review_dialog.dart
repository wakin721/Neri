import 'dart:typed_data';

import 'package:flutter/material.dart';
import '../utils/species_search.dart';
import 'species_autocomplete.dart';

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
  });
  final List<ClusterReviewFrame> frames;
  final List<String> existingSpecies;
  final Future<Uint8List> Function(String id) loadImage;

  @override
  State<PartZoomReviewDialog> createState() => _PartZoomReviewDialogState();
}

class _PartZoomReviewDialogState extends State<PartZoomReviewDialog> {
  final excluded = <String>{};
  final confirmed = <String, String>{};
  final excludedFrames = <String>{};
  final images = <String, Future<Uint8List>>{};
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
    return AlertDialog(
      title: const Text('按簇审核'),
      content: SizedBox(
        width: 650,
        height: 480,
        child: Column(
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
            Align(
              alignment: Alignment.centerLeft,
              child: Text(
                '保留 ${retained.length} 段连拍，已核对 ${requiredUnits.where(confirmed.containsKey).length}/${requiredUnits.length} 段代表连拍',
              ),
            ),
            Expanded(
              child: ListView.builder(
                itemCount: units.length,
                itemBuilder: (context, i) {
                  final unit = units[i], frames = groups[unit]!;
                  final index = frameIndex[unit] ?? 0, frame = frames[index];
                  final kept = !excluded.contains(unit),
                      representative = requiredUnits.contains(unit);
                  return Card(
                    child: ExpansionTile(
                      key: PageStorageKey(unit),
                      initiallyExpanded: i == 0,
                      title: Text(
                        '${representative ? '代表连拍 · ' : ''}${frames.first.filename}',
                      ),
                      subtitle: Text(
                        '${frames.length} 个目标框 · ${kept
                            ? confirmed.containsKey(unit)
                                  ? '已核对'
                                  : '本次赋标'
                            : '已剔除，留待审核'}',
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
                          FutureBuilder<Uint8List>(
                            future: images.putIfAbsent(
                              frame.id,
                              () => widget.loadImage(frame.id),
                            ),
                            builder: (context, snapshot) => Column(
                              children: [
                                if (snapshot.hasData)
                                  Image.memory(
                                    snapshot.data!,
                                    height: 140,
                                    fit: BoxFit.contain,
                                  )
                                else if (snapshot.hasError)
                                  TextButton(
                                    onPressed: () => setState(() {
                                      images.remove(frame.id);
                                    }),
                                    child: const Text('重新加载目标图'),
                                  )
                                else
                                  const LinearProgressIndicator(),
                                Row(
                                  mainAxisAlignment: MainAxisAlignment.center,
                                  children: [
                                    IconButton(
                                      tooltip: '上一帧',
                                      onPressed: index == 0
                                          ? null
                                          : () => setState(
                                              () =>
                                                  frameIndex[unit] = index - 1,
                                            ),
                                      icon: const Icon(Icons.chevron_left),
                                    ),
                                    Text('${index + 1}/${frames.length}'),
                                    IconButton(
                                      tooltip: '下一帧',
                                      onPressed: index + 1 == frames.length
                                          ? null
                                          : () => setState(
                                              () =>
                                                  frameIndex[unit] = index + 1,
                                            ),
                                      icon: const Icon(Icons.chevron_right),
                                    ),
                                    if (frames.length > 1)
                                      TextButton(
                                        onPressed: () => setState(() {
                                          confirmed.remove(unit);
                                          if (!excludedFrames.add(frame.id))
                                            excludedFrames.remove(frame.id);
                                        }),
                                        child: Text(
                                          excludedFrames.contains(frame.id)
                                              ? '保留此框'
                                              : '剔除此框',
                                        ),
                                      ),
                                    if (representative &&
                                        !excludedFrames.contains(frame.id))
                                      TextButton(
                                        onPressed:
                                            snapshot.hasData &&
                                                species.text.trim().isNotEmpty
                                            ? () => setState(
                                                () =>
                                                    confirmed[unit] = frame.id,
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
                      ],
                    ),
                  );
                },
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
