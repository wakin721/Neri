import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../models/false_positive.dart';
import '../models/job.dart';
import '../models/review_frame.dart';
import '../utils/detection_box_label.dart';
import 'bucket_review_menu.dart';
import 'cluster_batch_review_dialog.dart';
import 'detection_box_menu.dart';
import 'detection_media_viewer.dart';
import 'expressive_dialog.dart';
import 'false_positive_dialogs.dart';
import 'review_guide.dart';
import 'rounded_scroll_viewport.dart';
import 'selectable_list_card.dart';

part 'onboarding_camera.dart';
part 'onboarding_validation.dart';

/// Only the data source and the destination of confirmed changes are local.
/// Hit testing, menus and review dialogs are shared with validation.
class OnboardingCluster extends StatefulWidget {
  const OnboardingCluster({
    super.key,
    this.cameraPractice = false,
    required this.onBack,
    required this.onSkip,
    required this.onFinish,
  });

  static const lastStep = 9;
  final bool cameraPractice;
  final VoidCallback onBack;
  final VoidCallback onSkip;
  final VoidCallback onFinish;

  @override
  State<OnboardingCluster> createState() => _OnboardingClusterState();
}

const _deerAsset = 'assets/onboarding/deer.png';

const _clusterNumber = 3;
const _clusterId = 'example:$_clusterNumber';
const _deer = DetectionBox(
  photoBoxNumber: 1,
  observationId: 'deer-1',
  species: '梅花鹿',
  feedbackStatus: 'confirmed',
  bbox: [.35, .10, .68, .84],
);
const _tree = DetectionBox(
  photoBoxNumber: 2,
  observationId: 'tree-1',
  species: '兽',
  confidence: .53,
  bbox: [.775, .18, .96, .74],
);

const _deerCluster = {
  'cluster_id': _clusterId,
  'candidate_number': _clusterNumber,
  'density_verified': true,
  'status': 'clustered',
};

class _OnboardingClusterState extends State<OnboardingCluster> {
  final _photoKey = GlobalKey();

  final _emptied = <String>{};
  String? _feedback;
  bool _menuOpen = false;
  bool _linked = false;

  bool _forgotten = false;
  bool get _completed =>
      widget.cameraPractice ? _forgotten : _emptied.isNotEmpty;

  ReviewGuideStep get _nextStep {
    if (widget.cameraPractice) {
      if (!_linked) {
        return const ReviewGuideStep(
          1,
          2,
          'practice-link',
          '在「校验」左侧的物种栏选中分组后，点这一行右端高亮的「异常审核与按簇标注」按钮。',
        );
      }
      if (!_forgotten) {
        return const ReviewGuideStep(
          2,
          2,
          'practice-memory',
          '已在两个独立事件中联动标空树干。看下一张示例图，虚线框表示「疑似固定误检」。这条历史线索只提示复核，不会自动排除。',
        );
      }
      return const ReviewGuideStep(
        2,
        2,
        'practice-finish',
        '已忘记示例规则。虚线提示消失了，识别框和原图仍保留。点「完成」退出。',
      );
    }
    final progress = _feedback ?? '';
    if (_menuOpen) {
      return const ReviewGuideStep(
        1,
        2,
        'practice-menu',
        '打开「联动标空」，点「连拍组对应框」。也可以选择「同机位相似框」。',
      );
    }
    if (_completed) {
      return ReviewGuideStep(
        2,
        2,
        'practice-finish',
        '$progress 点「下一步」，练习同机位联动标空和历史误检记忆。',
      );
    }
    return ReviewGuideStep(
      1,
      2,
      'practice-empty',
      '$progress右击右侧的树框 #2，选择「联动标空」。触屏可长按树框。',
    );
  }

  void _reset() {
    setState(() {
      _linked = false;

      _forgotten = false;
      if (widget.cameraPractice) return;

      _emptied.clear();
      _feedback = null;
    });
  }

  Future<void> _practiceCamera() async {
    final done = await _practiceCameraLink(context);
    if (mounted && done) setState(() => _linked = true);
  }

  Future<void> _practiceMemory() async {
    final done = await _practiceHistoryMemory(context);
    if (mounted && done) setState(() => _forgotten = true);
  }

  Widget _practiceBucket(ReviewGuideStep next) {
    return Center(
      child: SizedBox(
        width: 360,
        height: 32 + MediaQuery.textScalerOf(context).scale(76),
        child: SelectableListCard<String>(
          key: const ValueKey('practice-species-list'),
          items: const ['拒识（簇$_clusterNumber）、噪声、拒识（未聚类）'],
          selectedIndex: 0,
          wrapTitles: true,
          padding: const EdgeInsets.symmetric(vertical: 6),
          leadingBuilder: (_) => const Icon(Icons.pending_actions_rounded),
          titleBuilder: (label) => label,
          subtitleBuilder: (_) => '1 组 / 4 个文件',
          onSelected: (_, _) {},
          trailingBuilder: (_) => guideAction(
            next,
            'practice-link',
            BucketReviewButton(onPressed: _practiceCamera),
          ),
        ),
      ),
    );
  }

  Future<void> _reviewEmpty({required bool burst}) async {
    final bytes = Uint8List.sublistView(await rootBundle.load(_deerAsset));
    if (!mounted) return;

    final frameCount = burst ? 4 : 5;
    final candidates = [
      for (var i = 1; i <= frameCount; i++)
        FalsePositiveCandidate(
          path: '01/示例_0$i.png',
          previewBytes: bytes,
          observationId: 'tree-$i',
          bbox: _tree.bbox,
          species: detectionBoxDisplayName(_tree),
          onlyBox: i == frameCount,
          otherBoxes: [
            if (i != frameCount)
              FalsePositiveOtherBox(bbox: _deer.bbox, species: _deer.species),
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
      practice: EmptyReviewPractice.markEmpty,
    );
    if (!mounted || selection == null || selection.isEmpty) return;
    setState(() {
      if (selection.length < 2) {
        _feedback = '刚才只选中了一个框。请再次右击树框，核对并选中多个误检框。';
      } else {
        _emptied.addAll(selection.map((candidate) => candidate.observationId));
        _feedback = '已将 ${selection.length} 个示例误检框标空，保留了鹿框。';
      }
    });
  }

  List<Widget> _actions() => detectionBoxBatchActions(
    guideColors: Theme.of(context).colorScheme,
    clusterNumber: null,
    onCluster: null,
    onBurst: () => _reviewEmpty(burst: true),
    onCamera: () => _reviewEmpty(burst: false),
  );
  Widget _instruction(
    BuildContext context,
    DetectionBox? box,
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
                    : box == null
                    ? const Icon(Icons.memory_rounded)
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
                  box == null
                      ? Icons.chevron_right_rounded
                      : Icons.more_vert_rounded,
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
    final camera = widget.cameraPractice;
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
                if (mounted) setState(() => _menuOpen = false);
              },
              builder: (context, openMenu) {
                void showMenu(DetectionBox box, Offset point) {
                  if (box != _tree || _completed) return;
                  setState(() => _menuOpen = true);
                  openMenu(point, _actions());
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
                              camera ? '同机位误检复核' : '批量标空误检',
                              style:
                                  (narrow
                                          ? theme.textTheme.titleMedium
                                          : theme.textTheme.titleLarge)
                                      ?.copyWith(fontWeight: FontWeight.w700),
                            ),
                          ),
                          Text(
                            '${camera ? OnboardingCluster.lastStep : 8} / ${OnboardingCluster.lastStep}',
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
                                  _deer,
                                  if (camera && _linked && !_forgotten)
                                    _tree.withFalsePositive(_historyMarker)
                                  else if (camera ||
                                      !_emptied.contains(_tree.observationId))
                                    _tree,
                                ],
                                boxEditing: camera
                                    ? null
                                    : DetectionBoxEditing(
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
                      if (camera && !_linked)
                        _practiceBucket(next)
                      else if (camera)
                        guideAction(
                          next,
                          'practice-memory',
                          _instruction(
                            context,
                            null,
                            '历史误检记忆',
                            '在「设置 → 固定误检记忆」中点「管理机位误检记忆」，试着忘记这条示例规则。',
                            _forgotten,
                            _practiceMemory,
                          ),
                          radius: 20,
                        )
                      else
                        byLocation,
                      const SizedBox(height: 12),
                      Wrap(
                        alignment: WrapAlignment.spaceBetween,
                        crossAxisAlignment: WrapCrossAlignment.center,
                        children: [
                          Text(
                            '仅供练习，不会修改真实标注或设置',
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
                              if (camera ? _linked : _emptied.isNotEmpty)
                                TextButton(
                                  onPressed: _reset,
                                  child: const Text('再练一次'),
                                ),
                              guideAction(
                                next,
                                'practice-finish',
                                FilledButton.icon(
                                  key: const ValueKey('practice-continue'),
                                  onPressed: _completed
                                      ? widget.onFinish
                                      : null,
                                  icon: Icon(
                                    camera
                                        ? Icons.check_rounded
                                        : Icons.arrow_forward_rounded,
                                    size: 18,
                                  ),
                                  label: Text(camera ? '完成' : '下一步'),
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

ReviewFrame _sampleFrame(Uint8List bytes, ClusterReviewTarget target) =>
    ReviewFrame(
      bytes,
      boxes: [
        for (final box in target.item.detectionBoxes)
          Rect.fromLTRB(box.bbox[0], box.bbox[1], box.bbox[2], box.bbox[3]),
      ],
    );

/// Generate the same two views as the review API from a bundled illustration.
/// The encoded images are retained only while this exercise is open.
Future<Uint8List> _samplePreview(DetectionBox box, bool contextImage) async {
  final data = await rootBundle.load(_deerAsset);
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
