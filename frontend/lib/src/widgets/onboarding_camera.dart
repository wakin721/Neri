part of 'onboarding_cluster.dart';

const _historyMarker = {
  'rule_id': 'example-background',
  'number': 1,
  'kind': 'fixed_background',
  'level': 'suspect',
  'events': 2,
  'exclude': false,
  'show': true,
  'reason': '固定背景线索（2个独立事件人工标空），仅作待复核提示',
};

Future<bool> _practiceHistoryMemory(BuildContext context) async {
  final result = await showFalsePositiveSettings(
    context,
    cameraPath: '示例/01',
    settings: const {},
    rules: const [
      {..._historyMarker, 'hint_only': true, 'suspect_count': 1},
    ],
    practice: true,
  );
  return (result?['forget_rule_ids'] as List<String>?)?.contains(
        _historyMarker['rule_id'],
      ) ??
      false;
}

// Two tracks from separate events. Only the first is selected before search.
Future<bool> _practiceCameraLink(BuildContext context) async {
  final bytes = Uint8List.sublistView(await rootBundle.load(_deerAsset));
  if (!context.mounted) return false;
  const paths = ['01/树干_01.png', '01/树干_02.png', '01/树干_03.png'];
  final target = ClusterReviewTarget(
    observationId: _tree.observationId!,
    clusterId: _clusterId,
    clusterNumber: _clusterNumber,
    item: DetectionItem(
      filename: '树干_01.png',
      path: paths.first,
      fileType: 'png',
      // The first frame rectangle is the yellow target and zoom anchor.
      detectionBoxes: const [_tree, _deer],
    ),
    box: _tree,
    trackId: '1',
    issues: const {'拒识', '低置信度'},
  );
  final thumbnail = _samplePreview(_tree, false);
  final selection = await showDialog<ClusterBatchReviewSelection>(
    context: context,
    barrierDismissible: false,
    builder: (_) => ClusterBatchReviewDialog(
      clusterId: '',
      clusterNumber: 0,
      targets: [target],
      anomalyReview: true,
      enableCameraLink: true,
      practiceCameraLink: true,
      loadThumbnail: (_) => thumbnail,
      loadContext: (_) => _samplePreview(_tree, true),
      loadFrame: (_) async => _sampleFrame(bytes, target),
    ),
  );
  if (!context.mounted || selection?.linkCameraEmpty != true) return false;
  final candidates = [
    for (var i = 0; i < 2; i++)
      FalsePositiveCandidate(
        path: paths[i],
        observationId: 'tree-${i + 1}',
        trackId: '${i + 1}',
        previewBytes: bytes,
        bbox: _tree.bbox,
        species: _tree.species,
        score: i == 0 ? 1 : .94,
        seed: i == 0,
        reason: i == 0 ? '已指定的误检样本' : '同机位相似背景',
        linkedCount: i + 1,
        linkedFileCount: i + 1,
        linkedPaths: i == 0 ? [paths.first] : paths.sublist(1),
        otherBoxes: [FalsePositiveOtherBox(bbox: _deer.bbox, species: '梅花鹿')],
      ),
  ];
  final reviewed = await showFalsePositiveReview(
    context,
    candidates: candidates,
    burst: false,
    trackReview: true,
    burstKeys: {paths.first: '连拍 1', paths[1]: '连拍 2', paths[2]: '连拍 2'},
    practice: EmptyReviewPractice.markEmpty,
  );
  return reviewed?.length == candidates.length;
}
