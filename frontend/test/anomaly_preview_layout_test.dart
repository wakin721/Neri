import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/app_theme.dart';
import 'package:neri_flutter/src/models/job.dart';
import 'package:neri_flutter/src/widgets/cluster_batch_review_dialog.dart';

const _png =
    'iVBORw0KGgoAAAANSUhEUgAAAAoAAAAKCAIAAAACUFjqAAAAFUlEQVR4nGP8//8/A27AhEduBEsDAKXjAxF9kqZqAAAAAElFTkSuQmCC';

ClusterReviewTarget _target(
  String name,
  String id, {
  Map<String, ClusterReviewTarget> refs = const {},
}) {
  final box = DetectionBox(
    species: name,
    bbox: const [.1, .25, .14, .33],
    observationId: id,
    confidence: .42,
    accepted: true,
    frameIndex: id == 'second-frame' ? 5 : 0,
  );
  final item = DetectionItem(
    filename: 'IMAG1892.MOV',
    path: '01/IMAG1892.MOV',
    fileType: 'mov',
    dateTaken: '2025-12-15T12:05:16',
    detectionBoxes: [box],
  );
  return ClusterReviewTarget(
    observationId: id,
    clusterId: '',
    clusterNumber: 0,
    item: item,
    box: box,
    issues: const {'低置信度'},
    suggestedSpecies: name,
    primarySupport: '4 文件 · 14 轨迹',
    primaryTargets: refs,
    linkedTargets: refs.isEmpty ? const [] : [_target(name, 'second-frame')],
  );
}

void main() {
  testWidgets('each track keeps its own edit or group default', (tester) async {
    tester.view.physicalSize = const Size(1200, 850);
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    Future<Uint8List> image(String _) async => base64Decode(_png);
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: ClusterBatchReviewDialog(
            clusterId: '',
            clusterNumber: 0,
            targets: [
              _target('家羊', 'a', refs: {'家羊': _target('家羊', 'sheep')}),
              _target('家马', 'b', refs: {'家马': _target('家马', 'horse')}),
              _target('Unknown', 'c'),
            ],
            anomalyReview: true,
            loadThumbnail: image,
            loadContext: image,
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    final field = find.byKey(const ValueKey('cr-species-input'));
    String text() => tester.widget<TextField>(field).controller!.text;
    Future<void> activate(String id) async {
      await tester.tap(find.byKey(ValueKey('overlap-member-$id')));
      await tester.pumpAndSettle();
    }

    await activate('a');
    expect(text(), '家羊');
    await activate('c');
    expect(text(), isEmpty);
    await activate('b');
    expect(text(), '家马');
    await tester.enterText(field, '赤狐');
    await activate('a');
    expect(text(), '家羊');
    await tester.tap(find.byKey(const ValueKey('cr-species-clear')));
    await activate('b');
    expect(text(), '赤狐');
    await activate('a');
    expect(text(), isEmpty);
  });

  testWidgets(
    'large anomaly selection shares one action row and reflows on resize',
    (tester) async {
      tester.view.physicalSize = const Size(1280, 860);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
      ClusterReviewTarget target(int track, int frame) {
        final id = 't$track-f$frame';
        final name = 'file-${track % 711}.MOV';
        final box = DetectionBox(
          species: 'Unknown',
          accepted: false,
          bbox: const [.1, .2, .3, .4],
          observationId: id,
          frameIndex: frame,
        );
        return ClusterReviewTarget(
          observationId: id,
          clusterId: '',
          clusterNumber: 0,
          item: DetectionItem(
            filename: name,
            path: '01/$name',
            fileType: 'mov',
            detectionBoxes: [box],
          ),
          box: box,
          issues: const {'拒识'},
          trackId: 'track-$track',
          linkedTargets: [
            if (frame == 0)
              for (var i = 1; i < (track < 130 ? 7 : 6); i++) target(track, i),
          ],
        );
      }

      Future<Uint8List> image(String _) async => base64Decode(_png);
      final dialog = ClusterBatchReviewDialog(
        clusterId: '',
        clusterNumber: 0,
        targets: [for (var i = 0; i < 1081; i++) target(i, 0)],
        anomalyReview: true,
        enableCameraLink: true,
        existingSpecies: const ['家羊'],
        loadThumbnail: image,
        loadContext: image,
      );
      Future<void> show(double scale) async {
        await tester.pumpWidget(
          MaterialApp(
            theme: buildNeriTheme(
              ColorScheme.fromSeed(seedColor: const Color(0xFFFA9D85)),
            ),
            home: Builder(
              builder: (context) => MediaQuery(
                data: MediaQuery.of(
                  context,
                ).copyWith(textScaler: TextScaler.linear(scale)),
                child: Scaffold(body: dialog),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
      }

      Finder control(String id) => find.byKey(ValueKey(id));
      final input = control('cr-species-input');
      final assign = control('cr-assign-species-button');
      final summary = control('cr-selected-summary');
      final empty = control('cr-mark-empty-button');
      await show(1);
      final instruction = control('anomaly-link-instruction');
      final infoIcon = find.descendant(
        of: instruction,
        matching: find.byIcon(Icons.info_outline_rounded),
      );
      final hint = find.text('右击缩略图或预览图，可单独联动标空当前轨迹');
      expect(
        tester.getRect(infoIcon).right,
        lessThan(tester.getRect(hint).left),
      );
      expect(
        tester.getCenter(infoIcon).dy,
        closeTo(tester.getCenter(hint).dy, 1),
      );
      final selected = find.text('已选 6616 框');
      expect(
        tester.getRect(instruction).left,
        greaterThan(tester.getRect(selected).right),
      );
      expect(
        tester.getCenter(instruction).dy,
        closeTo(tester.getCenter(selected).dy, 2),
      );
      expect(tester.widget<TextField>(input).decoration?.helperText, isNull);
      await tester.enterText(input, '家羊');
      await tester.pumpAndSettle();
      expect(instruction, findsOneWidget);
      expect(
        tester.widget<Text>(summary).data,
        '已选 1081 条轨迹 · 6616 框 · 711 文件',
      );
      final y = tester.getCenter(assign).dy;
      expect(control('anomaly-keep-hint'), findsNothing);
      expect(control('anomaly-keep'), findsNothing);
      expect(find.text('批量标空（6616 框）'), findsOneWidget);
      expect(tester.getCenter(empty).dx, lessThan(tester.getCenter(assign).dx));
      expect(tester.getSize(input).height, lessThan(65));
      for (final widget in [input, summary, empty, control('cr-cancel')]) {
        expect(
          tester.getCenter(widget).dy,
          closeTo(y, 2),
          reason: widget.toString(),
        );
      }
      expect(tester.getSize(input).width, greaterThanOrEqualTo(200));
      expect(tester.widget<FilledButton>(assign).onPressed, isNotNull);
      expect(tester.widget<FilledButton>(empty).onPressed, isNotNull);
      for (final size in [
        const Size(1010, 860),
        const Size(860, 800),
        const Size(420, 720),
      ]) {
        tester.view.physicalSize = size;
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(find.text('家羊'), findsWidgets);
        expect(empty, findsOneWidget);
        expect(assign, findsOneWidget);
      }
      tester.view.physicalSize = const Size(1280, 900);
      await show(1.5);
      expect(tester.takeException(), isNull);
      expect(
        tester.getCenter(assign).dy,
        greaterThan(tester.getCenter(input).dy),
      );
    },
  );

  for (final width in [1220.0, 900.0, 680.0, 420.0]) {
    for (final pair in [false, true]) {
      testWidgets('anomaly preview $width / two references $pair', (
        tester,
      ) async {
        tester.view.physicalSize = Size(width, width >= 900 ? 860 : 700);
        tester.view.devicePixelRatio = 1;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);
        final primary = {
          '家羊': _target('家羊', 'sheep'),
          if (pair) '家马': _target('家马', 'horse'),
        };
        final main = _target('家羊', 'target', refs: primary);
        Future<Uint8List> image(String _) async => base64Decode(_png);
        await tester.pumpWidget(
          MaterialApp(
            theme: buildNeriTheme(
              ColorScheme.fromSeed(seedColor: const Color(0xFFFA9D85)),
            ),
            home: Scaffold(
              body: ClusterBatchReviewDialog(
                clusterId: '',
                clusterNumber: 0,
                targets: [main],
                manualReview: true,
                anomalyReview: true,
                loadThumbnail: image,
                loadContext: image,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        final pane = find.byKey(const ValueKey('cr-preview-pane'));
        final paneRect = tester.getRect(pane);
        final info = find.byKey(const ValueKey('anomaly-file-info'));
        final suggestion = find.byKey(const ValueKey('anomaly-use-suggestion'));
        final thumb = find.byKey(const ValueKey('anomaly-primary-thumb-家羊'));
        final assign = find.byKey(const ValueKey('anomaly-assign-家羊'));
        expect(thumb, findsOneWidget);
        expect(tester.getSize(thumb).height, greaterThanOrEqualTo(64));
        if (width == 1220) {
          for (final action in [suggestion, assign, thumb, info]) {
            expect(
              paneRect.contains(tester.getRect(action).bottomRight),
              isTrue,
            );
          }
          expect(
            tester
                .getSize(find.byKey(const ValueKey('cr-context-target')))
                .height,
            greaterThan(160),
          );
        }
        await tester.ensureVisible(assign);
        await tester.pumpAndSettle();
        expect(assign.hitTestable(), findsOneWidget);
        await tester.ensureVisible(info);
        await tester.pumpAndSettle();
        await tester.tap(info);
        await tester.pumpAndSettle();
        expect(find.byType(SelectableText), findsOneWidget);
        await tester.tap(find.text('关闭'));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
      });
    }
  }
}
