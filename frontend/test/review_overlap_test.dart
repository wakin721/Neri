import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/models/job.dart';
import 'package:neri_flutter/src/utils/review_overlap.dart';

DetectionBox box(
  String id, {
  int? frame,
  double? time,
  String species = 'Unknown',
  List<double> bbox = const [.1, .2, .7, .8],
}) => DetectionBox(
  species: species,
  observationId: id,
  bbox: bbox,
  frameIndex: frame,
  timestamp: time,
);

DetectionItem file(String type, List<DetectionBox> boxes) => DetectionItem(
  path: 'camera/file.$type',
  filename: 'file.$type',
  fileType: type,
  detectionBoxes: boxes,
);

void main() {
  test('stacks use same file and frame, largest cover and disjoint writes', () {
    final stacks = ReviewStacks(
      ['fragment', 'whole', 'nearby', 'other', 'unknown'],
      [
        ReviewBox('fragment', 'first', 'cam/a.mov', [20, 20, 30, 30], frame: 2),
        ReviewBox('whole', 'animal', 'cam/a.mov', [10, 10, 45, 45], frame: 2),
        ReviewBox('fragment', 'next', 'cam/a.mov', [20, 20, 30, 30], frame: 3),
        ReviewBox('nearby', 'neighbour', 'cam/a.mov', [
          80,
          80,
          95,
          95,
        ], frame: 2),
        ReviewBox('other', 'elsewhere', 'cam/b.mov', [
          10,
          10,
          45,
          45,
        ], frame: 2),
        ReviewBox('unknown', 'undated', 'cam/a.mov', [10, 10, 45, 45]),
      ],
    );
    expect(stacks.cards, ['whole', 'nearby', 'other', 'unknown']);
    expect(stacks.byOwner['fragment']!.single.map((b) => b.id), [
      'animal',
      'first',
    ]);
  });

  test('connected triples collapse once without crossing frames', () {
    final stacks = ReviewStacks(
      ['a', 'b', 'c'],
      [
        ReviewBox('a', 'a1', 'cam/a.jpg', [0, 0, 10, 10]),
        ReviewBox('b', 'b1', 'cam/a.jpg', [5, 0, 15, 10]),
        ReviewBox('c', 'c1', 'cam/a.jpg', [10, 0, 20, 10]),
        ReviewBox('a', 'a2', 'cam/b.jpg', [0, 0, 10, 10]),
        ReviewBox('c', 'c2', 'cam/b.jpg', [0, 0, 10, 10]),
      ],
    );
    expect(stacks.cards, ['a']);
    expect(stacks.byOwner['a']!.map((g) => g.length), [3, 2]);
    expect(stacks.byOwner['b']!.single.map((b) => b.id), ['a1', 'b1', 'c1']);
  });

  test(
    'containment and equal boxes count, touches and invalid or excluded boxes do not',
    () {
      final result = reviewOverlaps(
        file('jpg', [
          box('full'),
          box('same'),
          box('inside', bbox: [.3, .3, .5, .5]),
          box('touch', bbox: [.7, .1, .8, .4]),
          box('invalid', bbox: [.1, .3, .2, double.nan]),
          box('empty', species: '空'),
          box('excluded').withFalsePositive({'level': 'high', 'exclude': true}),
        ]),
      );
      expect(result.keys, unorderedEquals(['full', 'same', 'inside']));
      expect(result['full'], {'same': 1.0, 'inside': 1.0});
    },
  );

  test(
    'frame number takes priority and unknown video frames are never paired',
    () {
      final result = reviewOverlaps(
        file('mov', [
          box('first', frame: 1, time: .12),
          box('second', frame: 2, time: .12),
          box('third', frame: 2, time: .14),
          box('undated'),
          box('undated2'),
          box('a', time: .5),
          box('b', time: .5),
        ]),
      );
      expect(result.keys, unorderedEquals(['second', 'third', 'a', 'b']));
      expect(result['second']?.keys, ['third']);
      expect(result['a']?.keys, ['b']);
    },
  );
}
