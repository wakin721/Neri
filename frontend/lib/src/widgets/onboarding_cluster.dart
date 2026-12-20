import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../models/false_positive.dart';
import '../models/job.dart';
import '../utils/detection_box_label.dart';
import 'cluster_batch_review_dialog.dart';
import 'detection_box_menu.dart';
import 'detection_media_viewer.dart';
import 'expressive_dialog.dart';
import 'false_positive_dialogs.dart';
import 'review_guide.dart';
import 'rounded_scroll_viewport.dart';
import 'selectable_list_card.dart';

/// Only the data source and the destination of confirmed changes are local.
/// Hit testing, the menu and both review workflows are shared with validation.
class OnboardingCluster extends StatefulWidget {
  const OnboardingCluster({
    super.key,
    required this.onBack,
    required this.onSkip,
    required this.onFinish,
  });

  final VoidCallback onBack;
  final VoidCallback onSkip;
  final VoidCallback onFinish;

  @override
  State<OnboardingCluster> createState() => _OnboardingClusterState();
}

const _deerAsset = 'assets/onboarding/deer.png';
const _foxAsset = 'assets/onboarding/fox.png';
const _clusterNumber = 3;
const _clusterId = 'example:$_clusterNumber';
const _deer = DetectionBox(
  photoBoxNumber: 1,
  observationId: 'deer-1',
  species: 'Unknown',
  confidence: .93,
  bbox: [.35, .10, .68, .84],
  rejectionCluster: _deerCluster,
);
const _tree = DetectionBox(
  photoBoxNumber: 2,
  observationId: 'tree-1',
  species: '兽',
  confidence: .53,
  bbox: [.775, .18, .96, .74],
);
const _fox = DetectionBox(
  photoBoxNumber: 1,
  observationId: 'fox',
  species: 'Unknown',
  confidence: .72,
  bbox: [.28, .22, .66, .84],
  rejectionCluster: _deerCluster,
);
const _deerCluster = {
  'cluster_id': _clusterId,
  'candidate_number': _clusterNumber,
  'density_verified': true,
  'status': 'clustered',
};

class _OnboardingClusterState extends State<OnboardingCluster> {
  final _photoKey = GlobalKey();
  final _previews = <(bool, bool, bool), Future<Uint8List>>{};
  final _assigned = <String>{};
  final _emptied = <String>{};
  String? _feedback;
  DetectionBox? _menuBox;
  bool get _completed => _assigned.isNotEmpty && _emptied.isNotEmpty;

  ReviewGuideStep get _nextStep {
    final progress = _feedback ?? '';
    if (_menuBox != null) {
      return ReviewGuideStep(
        _assigned.isEmpty && _emptied.isEmpty ? 1 : 2,
        2,
        'practice-menu',
        _menuBox == _deer
            ? '点菜单中高亮的「按簇批量标注（簇$_clusterNumber）」。'
            : '打开「联动标空」，点「连拍组对应框」。也可以选择「同机位相似框」。',
      );
    }
    if (_completed) {
      return ReviewGuideStep(
        2,
        2,
        'practice-finish',
        '$progress 两项练习已完成，点「完成」退出。',
      );
    }
    if (_assigned.isEmpty) {
      return ReviewGuideStep(
        _emptied.isEmpty ? 1 : 2,
        2,
        'practice-cluster',
        '$progress右击鹿框 #1，选择「按簇批量标注」。触屏可长按。',
      );
    }
    return ReviewGuideStep(
      2,
      2,
      'practice-empty',
      '$progress右击树框 #2，选择「联动标空」。',
    );
  }

  void _reset() {
    setState(() {
      _assigned.clear();
      _emptied.clear();
      _feedback = null;
    });
  }

  Future<Uint8List> _loadPreview(String id, {required bool contextImage}) {
    final fox = id == _fox.observationId;
    final showTree =
        contextImage &&
        !fox &&
        !_emptied.contains(id.replaceFirst('deer-', 'tree-'));
    return _previews.putIfAbsent(
      (fox, contextImage, showTree),
      () => _samplePreview(
        fox ? _foxAsset : _deerAsset,
        fox ? _fox : _deer,
        contextImage,
        showTree: showTree,
      ),
    );
  }

  Future<void> _reviewCluster() async {
    final targets = <ClusterReviewTarget>[];
    for (var i = 1; i <= 5; i++) {
      final id = i == 5 ? 'fox' : 'deer-$i';
      final animal = i == 5 ? _fox : _deer;
      final filename = '示例_0$i.png';
      final box = DetectionBox(
        species: animal.species,
        bbox: animal.bbox,
        observationId: id,
        photoBoxNumber: 1,
        rejectionCluster: _deerCluster,
      );
      targets.add(
        ClusterReviewTarget(
          observationId: id,
          clusterId: _clusterId,
          clusterNumber: _clusterNumber,
          item: DetectionItem(
            filename: filename,
            path: '01/$filename',
            fileType: 'png',
            detectionBoxes: [
              box,
              if (i != 5 && !_emptied.contains('tree-$i')) _tree,
            ],
          ),
          box: box,
          burstKey: '连拍 ${(i + 1) ~/ 2}',
          trackId: '${(i + 1) ~/ 2}',
          membershipStrength: i == 5 ? .61 : 1 - i * .02,
        ),
      );
    }
    final selection = await showDialog<ClusterBatchReviewSelection>(
      context: context,
      barrierDismissible: false,
      builder: (_) => ClusterBatchReviewDialog(
        clusterId: _clusterId,
        clusterNumber: _clusterNumber,
        targets: targets,
        existingSpecies: const ['梅花鹿', '赤狐'],
        practice: const ClusterReviewPractice(
          outlierId: 'fox',
          outlierName: '狐狸',
          species: '梅花鹿',
        ),
        loadThumbnail: (id) => _loadPreview(id, contextImage: false),
        loadContext: (id) => _loadPreview(id, contextImage: true),
      ),
    );
    if (!mounted || selection == null) return;
    setState(() {
      if (selection.markEmpty) {
        _feedback = '这组里有动物。要练习批量标空，请右击右侧的树框。';
      } else if (selection.observationIds.contains(_fox.observationId)) {
        _feedback = '还选中了狐狸。请重新右击鹿框，取消勾选狐狸或点「筛除异类」。';
      } else if (selection.speciesName != '梅花鹿') {
        _feedback = '这组动物是梅花鹿。请再次右击鹿框，输入「梅花鹿」后批量赋标。';
      } else {
        _assigned.addAll(selection.observationIds);
        _feedback = '已为 ${selection.observationIds.length} 个示例框赋标「梅花鹿」。';
      }
    });
  }

  Future<void> _reviewEmpty(DetectionBox box, {required bool burst}) async {
    final bytes = Uint8List.sublistView(await rootBundle.load(_deerAsset));
    if (!mounted) return;
    final isTree = box == _tree;
    final other = isTree ? _deer : _tree;
    final frameCount = burst ? 4 : 5;
    final candidates = [
      for (var i = 1; i <= frameCount; i++)
        FalsePositiveCandidate(
          path: '01/示例_0$i.png',
          previewBytes: bytes,
          observationId: '${isTree ? 'tree' : 'deer'}-$i',
          bbox: box.bbox,
          species: detectionBoxDisplayName(box),
          onlyBox: i == frameCount,
          otherBoxes: [
            if (i != frameCount)
              FalsePositiveOtherBox(
                bbox: other.bbox,
                species: isTree && _assigned.contains('deer-$i')
                    ? '梅花鹿'
                    : detectionBoxDisplayName(other),
              ),
          ],
          score: 1 - (i - 1) * .03,
          seed: i == 1,
          reason: i == 1
              ? '当前识别框'
              : burst
              ? '同一连拍组的对应框'
              : '同机位相似框',
        ),
    ];
    final selection = await showFalsePositiveReview(
      context,
      candidates: candidates,
      burst: burst,
      burstKeys: {
        for (final (i, candidate) in candidates.indexed)
          candidate.path: '连拍 ${i ~/ 2 + 1}',
      },
      practice: isTree
          ? EmptyReviewPractice.markEmpty
          : EmptyReviewPractice.keepAnimal,
    );
    if (!mounted || selection == null || selection.isEmpty) return;
    setState(() {
      if (!isTree) {
        _feedback = '鹿是有效目标。请右击树框，选择「联动标空」。';
      } else if (selection.length < 2) {
        _feedback = '刚才只选中了一个框。请再次右击树框，核对并选中多个误检框。';
      } else {
        _emptied.addAll(selection.map((candidate) => candidate.observationId));
        _feedback = '已将 ${selection.length} 个示例误检框标空，保留了鹿框。';
      }
    });
  }

  List<Widget> _actions(DetectionBox box) => detectionBoxBatchActions(
    guideColors: Theme.of(context).colorScheme,
    clusterNumber: detectionBoxDisplayCluster(box)?.number,
    onCluster: _reviewCluster,
    onBurst: () => _reviewEmpty(box, burst: true),
    onCamera: () => _reviewEmpty(box, burst: false),
  );
  Widget _instruction(
    BuildContext context,
    DetectionBox box,
    String title,
    String hint,
    bool completed,
    VoidCallback onTap,
  ) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    return Material(
      color: completed ? colors.primaryContainer : colors.surfaceContainerLow,
      borderRadius: BorderRadius.circular(20),
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: completed ? null : onTap,
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
          child: Row(
            children: [
              CircleAvatar(
                radius: 18,
                backgroundColor: completed ? colors.primary : colors.surface,
                foregroundColor: completed
                    ? colors.onPrimary
                    : colors.onSurface,
                child: completed
                    ? const Icon(Icons.check_rounded, size: 20)
                    : Text(
                        '#${box.photoBoxNumber}',
                        style: theme.textTheme.labelLarge,
                      ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Text(
                      title,
                      style: theme.textTheme.titleSmall?.copyWith(
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                    const SizedBox(height: 4),
                    Text(
                      completed ? '练习已完成' : hint,
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: colors.onSurfaceVariant,
                      ),
                    ),
                  ],
                ),
              ),
              if (!completed)
                Icon(
                  Icons.more_vert_rounded,
                  size: 18,
                  color: colors.onSurfaceVariant,
                ),
            ],
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    const sourceSize = Size(1380, 612);
    return ConstrainedBox(
      constraints: const BoxConstraints(maxWidth: 860),
      child: Material(
        color: colors.surface,
        borderRadius: BorderRadius.circular(30),
        clipBehavior: Clip.antiAlias,
        child: LayoutBuilder(
          builder: (context, bounds) {
            final narrow =
                bounds.maxWidth < MediaQuery.textScalerOf(context).scale(600);
            final inset = bounds.maxWidth < 480 ? 12.0 : 20.0;
            final size = math.min(
              bounds.maxWidth - 2 * inset,
              math.max(300, bounds.maxHeight - (narrow ? 352 : 280)) *
                  sourceSize.aspectRatio,
            );
            return LazyContextMenu(
              anchorId: 'guide-photo',
              onClose: () {
                if (mounted) setState(() => _menuBox = null);
              },
              builder: (context, openMenu) {
                void showMenu(DetectionBox box, Offset point) {
                  if (box.hasHumanLabel) return;
                  setState(() => _menuBox = box);
                  openMenu(point, _actions(box));
                }

                // The instructions also give keyboard users access to the same menu.
                void openFor(DetectionBox box) {
                  final photo =
                      _photoKey.currentContext?.findRenderObject()
                          as RenderBox?;
                  if (photo == null) return;
                  final b = box.bbox;
                  showMenu(
                    box,
                    photo.localToGlobal(
                      Offset(
                        (b[0] + b[2]) / 2 * photo.size.width,
                        (b[1] + b[3]) / 2 * photo.size.height,
                      ),
                    ),
                  );
                }

                final next = _nextStep;
                final byCluster = guideAction(
                  next,
                  'practice-cluster',
                  _instruction(
                    context,
                    _deer,
                    '给同簇的鹿赋标',
                    '右击鹿框，选「按簇批量标注」。筛除狐狸，再给梅花鹿赋标。',
                    _assigned.isNotEmpty,
                    () => openFor(_deer),
                  ),
                  radius: 20,
                );
                final byLocation = guideAction(
                  next,
                  'practice-empty',
                  _instruction(
                    context,
                    _tree,
                    '批量标空误检',
                    '右击树框，选「联动标空」里的「连拍组对应框」或「同机位相似框」。',
                    _emptied.isNotEmpty,
                    () => openFor(_tree),
                  ),
                  radius: 20,
                );
                return RoundedScrollViewport.singleChild(
                  inset: EdgeInsets.all(inset - 5),
                  padding: const EdgeInsets.all(5),
                  primary: false,
                  radius: 20,
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      Row(
                        children: [
                          const NeriEmblem(Icons.ads_click_rounded, size: 44),
                          const SizedBox(width: 12),
                          Expanded(
                            child: Text(
                              '识别框批量校验',
                              style:
                                  (narrow
                                          ? theme.textTheme.titleMedium
                                          : theme.textTheme.titleLarge)
                                      ?.copyWith(fontWeight: FontWeight.w700),
                            ),
                          ),
                          Text(
                            '8 / 8',
                            style: theme.textTheme.labelLarge?.copyWith(
                              color: colors.primary,
                            ),
                          ),
                          const SizedBox(width: 6),
                          TextButton(
                            onPressed: widget.onSkip,
                            child: const Text('跳过'),
                          ),
                        ],
                      ),
                      const SizedBox(height: 10),
                      ReviewGuideBar(next),
                      const SizedBox(height: 14),
                      Center(
                        child: SizedBox(
                          width: size,
                          child: AspectRatio(
                            aspectRatio: sourceSize.aspectRatio,
                            child: ClipRRect(
                              borderRadius: BorderRadius.circular(20),
                              child: DetectionImageViewport(
                                key: _photoKey,
                                path: _deerAsset,
                                image: const AssetImage(_deerAsset),
                                imageSize: sourceSize,
                                showDetections: true,
                                visibleBoxes: [
                                  if (!_assigned.contains(_deer.observationId))
                                    _deer
                                  else
                                    DetectionBox(
                                      bbox: _deer.bbox,
                                      photoBoxNumber: 1,
                                      species: '梅花鹿',
                                      feedbackStatus: 'confirmed',
                                    ),
                                  if (!_emptied.contains(_tree.observationId))
                                    _tree,
                                ],
                                boxEditing: DetectionBoxEditing(
                                  canEdit: (_) => false,
                                  showMenu: showMenu,
                                  save: (_, _) async {},
                                ),
                              ),
                            ),
                          ),
                        ),
                      ),
                      const SizedBox(height: 12),
                      if (narrow) ...[
                        byCluster,
                        const SizedBox(height: 8),
                        byLocation,
                      ] else
                        Row(
                          children: [
                            Expanded(child: byCluster),
                            const SizedBox(width: 10),
                            Expanded(child: byLocation),
                          ],
                        ),
                      const SizedBox(height: 12),
                      Wrap(
                        alignment: WrapAlignment.spaceBetween,
                        crossAxisAlignment: WrapCrossAlignment.center,
                        children: [
                          Text(
                            '仅供练习，不会修改真实标注',
                            style: theme.textTheme.bodySmall?.copyWith(
                              color: colors.onSurfaceVariant,
                            ),
                          ),
                          Wrap(
                            alignment: WrapAlignment.end,
                            crossAxisAlignment: WrapCrossAlignment.center,
                            spacing: 6,
                            children: [
                              TextButton(
                                onPressed: widget.onBack,
                                child: const Text('返回'),
                              ),
                              if (_assigned.isNotEmpty || _emptied.isNotEmpty)
                                TextButton(
                                  onPressed: _reset,
                                  child: const Text('再练一次'),
                                ),
                              guideAction(
                                next,
                                'practice-finish',
                                FilledButton.icon(
                                  onPressed: _completed
                                      ? widget.onFinish
                                      : null,
                                  icon: const Icon(
                                    Icons.check_rounded,
                                    size: 18,
                                  ),
                                  label: const Text('完成'),
                                ),
                              ),
                            ],
                          ),
                        ],
                      ),
                    ],
                  ),
                );
              },
            );
          },
        ),
      ),
    );
  }
}

/// Generate the same two views as the review API from a bundled illustration.
/// The encoded images are retained only while this exercise is open.
Future<Uint8List> _samplePreview(
  String asset,
  DetectionBox box,
  bool contextImage, {
  required bool showTree,
}) async {
  final data = await rootBundle.load(asset);
  final codec = await ui.instantiateImageCodec(
    Uint8List.sublistView(data),
    targetWidth: 840,
  );
  ui.Image? image;
  ui.Picture? picture;
  ui.Image? preview;
  try {
    image = (await codec.getNextFrame()).image;
    final bounds = Rect.fromLTWH(
      0,
      0,
      image.width.toDouble(),
      image.height.toDouble(),
    );
    Rect area(DetectionBox target) {
      final b = target.bbox;
      return Rect.fromLTRB(
        b[0] * bounds.width,
        b[1] * bounds.height,
        b[2] * bounds.width,
        b[3] * bounds.height,
      );
    }

    final rect = area(box);
    final source = contextImage ? bounds : rect.inflate(8).intersect(bounds);
    final recorder = ui.PictureRecorder();
    final canvas = Canvas(recorder)..translate(-source.left, -source.top);
    canvas.drawImage(image, Offset.zero, Paint());
    if (contextImage) {
      final outline = Paint()
        ..strokeWidth = 4
        ..style = PaintingStyle.stroke;
      canvas.drawRect(rect, outline..color = const Color(0xffffd600));
      if (showTree) {
        canvas.drawRect(area(_tree), outline..color = const Color(0xff00bcd4));
      }
    }
    picture = recorder.endRecording();
    preview = await picture.toImage(source.width.ceil(), source.height.ceil());
    return Uint8List.sublistView(
      (await preview.toByteData(format: ui.ImageByteFormat.png))!,
    );
  } finally {
    preview?.dispose();
    picture?.dispose();
    image?.dispose();
    codec.dispose();
  }
}
