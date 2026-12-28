part of 'onboarding_cluster.dart';

/// A local species row and a real review dialog, with no validation job.
class OnboardingValidationPractice extends StatefulWidget {
  const OnboardingValidationPractice({
    super.key,
    required this.completed,
    required this.onCompleted,
  });

  final bool completed;
  final ValueChanged<bool> onCompleted;

  @override
  State<OnboardingValidationPractice> createState() =>
      _OnboardingValidationPracticeState();
}

class _OnboardingValidationPracticeState
    extends State<OnboardingValidationPractice> {
  bool _selected = false;

  Future<void> _review() async {
    ClusterReviewTarget frame(
      String id, [
      List<ClusterReviewTarget> linked = const [],
    ]) {
      final box = DetectionBox(
        observationId: id,
        species: 'Unknown',
        bbox: _deer.bbox,
        rejectionCluster: _deerCluster,
        trackId: 'deer-track',
        confidence: .48,
      );
      return ClusterReviewTarget(
        observationId: id,
        clusterId: _clusterId,
        clusterNumber: _clusterNumber,
        item: DetectionItem(
          filename: '$id.png',
          path: '01/$id.png',
          fileType: 'png',
          detectionBoxes: [box],
        ),
        box: box,
        trackId: 'deer-track',
        issues: const {'拒识', '低置信度'},
        linkedTargets: linked,
      );
    }

    final target = frame('deer-1', [frame('deer-2')]);
    final result = await showDialog<ClusterBatchReviewSelection>(
      context: context,
      barrierDismissible: false,
      builder: (_) => ClusterBatchReviewDialog(
        clusterId: '',
        clusterNumber: 0,
        anomalyReview: true,
        targets: [target],
        existingSpecies: const ['梅花鹿'],
        speciesTypes: const {'梅花鹿': '兽'},
        practiceSpecies: '梅花鹿',
        loadThumbnail: (_) => _samplePreview(_deer, false),
        loadContext: (_) => _samplePreview(_deer, true),
        loadFrame: (_) async => _sampleFrame(
          Uint8List.sublistView(await rootBundle.load(_deerAsset)),
          target,
        ),
      ),
    );
    if (!mounted || result == null) return;
    if (result.speciesName == '梅花鹿' &&
        result.observationIds.toSet().containsAll(['deer-1', 'deer-2'])) {
      widget.onCompleted(true);
    }
  }

  @override
  Widget build(BuildContext context) {
    if (widget.completed) {
      return Column(
        children: [
          const ReviewGuideBar(
            ReviewGuideStep(
              3,
              3,
              'validation-done',
              '校验完成！这条轨迹的 2 张照片都已标为梅花鹿。以后可从物种行右侧的同一个按钮进入审核。',
            ),
          ),
          TextButton.icon(
            onPressed: () {
              setState(() => _selected = false);
              widget.onCompleted(false);
            },
            icon: const Icon(Icons.replay_rounded),
            label: const Text('再练一次'),
          ),
        ],
      );
    }
    final step = _selected
        ? const ReviewGuideStep(
            2,
            3,
            'validation-review',
            '点这一行最右侧高亮的勾选清单按钮，打开「异常审核与按簇标注」。',
          )
        : const ReviewGuideStep(
            1,
            3,
            'validation-row',
            '先点「梅花鹿（需人工校验）」这一行，右侧就会出现审核按钮。',
          );
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        ReviewGuideBar(step),
        const SizedBox(height: 12),
        Center(
          child: guideAction(
            step,
            'validation-row',
            SizedBox(
              width: 300,
              height: 32 + MediaQuery.textScalerOf(context).scale(76),
              child: SelectableListCard<String>(
                key: const ValueKey('validation-practice-list'),
                items: const ['梅花鹿（需人工校验）'],
                selectedIndex: _selected ? 0 : -1,
                wrapTitles: true,
                padding: const EdgeInsets.symmetric(vertical: 6),
                leadingBuilder: (_) =>
                    const Icon(Icons.pending_actions_rounded),
                titleBuilder: (label) => label,
                subtitleBuilder: (_) => '1 组 / 2 个文件',
                onSelected: (_, _) => setState(() => _selected = true),
                trailingBuilder: (_) => !_selected
                    ? null
                    : guideAction(
                        step,
                        'validation-review',
                        BucketReviewButton(onPressed: _review),
                      ),
              ),
            ),
          ),
        ),
      ],
    );
  }
}
