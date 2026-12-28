import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/utils/species_search.dart';
import 'package:neri_flutter/src/widgets/species_autocomplete.dart';

void main() {
  final index = SpeciesSearchIndex([
    '赤狐',
    '中亚兔',
    '蒙古野驴',
    '豹猫',
    '赤麻鸭',
    '中亚兔',
    'Pallas cat',
  ]);
  test('match Chinese, full, partial, mixed and fuzzy pinyin', () {
    for (final q in [
      '中亚',
      'ZYT',
      'zhongyatu',
      'zhongya',
      'ya tu',
      'zhongyt',
      'zyatu',
      'zhyat',
      'zongyatu',
      'zhōng yà tù',
    ]) {
      expect(index.search(q), contains('中亚兔'), reason: q);
    }
    for (final q in [
      'mgyl',
      'mengguyelv',
      'mengguyelü',
      'mengguyelu',
      'mgye',
      'mengguyelǘ',
    ]) {
      expect(index.search(q), contains('蒙古野驴'), reason: q);
    }
    expect(index.search('cihu').first, '赤狐');
    expect(index.search('zhongaytu'), contains('中亚兔'));
    expect(index.search('zhongyatuu'), contains('中亚兔'));
    expect(index.search('baomao').first, '豹猫');
    expect(index.search('Pallas').first, 'Pallas cat');
    expect(index.search('xxxyz'), isEmpty);
    expect(index.search(''), hasLength(6));
    expect(index.search('c', limit: 1), hasLength(1));
  });

  test('protect equal initials and literal custom names on submit', () {
    final names = SpeciesSearchIndex(
      ['赤狐', '藏狐', '长尾虎猫'],
      usageCounts: {'藏狐': 3},
    );
    expect(names.search('ch').first, '藏狐');
    expect(names.resolve('ch'), isNull);
    expect(names.resolve('chihu'), '赤狐');
    expect(index.resolve('zyt'), '中亚兔');
    expect(index.resolve('zhongya'), isNull);
    expect(index.resolve('山地小兽'), '山地小兽');
    expect(index.resolve('Pallas cat'), 'Pallas cat');
  });

  test('types use the chosen species and preserve custom categories', () {
    final names = SpeciesSearchIndex(
      ['赤狐', '家羊', '家燕'],
      speciesTypes: {'赤狐': ' 兽 ', '家羊': '自定义类型', '家燕': '空'},
    );
    expect(names.typeOf(names.resolve('chihu')!), '兽');
    expect(names.typeOf(' 家羊 '), '自定义类型');
    expect(names.typeOf('家燕'), isEmpty);
    expect(names.typeOf('新物种'), isEmpty);
  });

  for (final up in [false, true]) {
    testWidgets(
      'frequent matches stay next to the field when opening ${up ? "up" : "down"}',
      (tester) async {
        final controller = TextEditingController();
        addTearDown(controller.dispose);
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Align(
                alignment: up ? Alignment.bottomCenter : Alignment.topCenter,
                child: SpeciesAutocomplete(
                  index: SpeciesSearchIndex(
                    ['家鸦', '家燕', '家猫', '家羊', '家马', '家犬', '家鹅', '家猪'],
                    usageCounts: {'家羊': 30, '家马': 10},
                  ),
                  controller: controller,
                  decoration: const InputDecoration(),
                ),
              ),
            ),
          ),
        );
        final field = find.byType(TextField);
        await tester.enterText(field, '家');
        await tester.pumpAndSettle();
        final input = tester.getRect(field);
        final first = tester.getRect(
          find.byKey(const ValueKey('species-option-家羊')),
        );
        final second = tester.getRect(
          find.byKey(const ValueKey('species-option-家马')),
        );
        expect(
          up ? first.bottom : first.top,
          closeTo(up ? input.top : input.bottom, 1),
        );
        expect(
          up ? first.top : first.bottom,
          closeTo(up ? second.bottom : second.top, 1),
        );
        await tester.sendKeyEvent(
          up ? LogicalKeyboardKey.arrowUp : LogicalKeyboardKey.arrowDown,
        );
        await tester.pumpAndSettle();
        await tester.testTextInput.receiveAction(TextInputAction.done);
        await tester.pumpAndSettle();
        expect(controller.text, '家马');
      },
    );
  }

  testWidgets('a match edits only the word at the caret with either comma', (
    tester,
  ) async {
    final controller = TextEditingController();
    addTearDown(controller.dispose);
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: SpeciesAutocomplete(
            index: index,
            controller: controller,
            multiple: true,
            decoration: const InputDecoration(),
          ),
        ),
      ),
    );
    await tester.enterText(find.byType(TextField), '赤狐，zy,豹猫');
    controller.selection = const TextSelection.collapsed(offset: 4);
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const ValueKey('species-option-中亚兔')));
    await tester.pumpAndSettle();
    expect(controller.text, '赤狐，中亚兔,豹猫');
    await tester.enterText(find.byType(TextField), '赤狐，zy');
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const ValueKey('species-option-中亚兔')));
    await tester.pumpAndSettle();
    expect(controller.text, '赤狐，中亚兔, ');
  });

  testWidgets(
    'enter chooses a fuzzy candidate without submitting an annotation',
    (tester) async {
      String? submitted;
      final controller = TextEditingController();
      addTearDown(controller.dispose);
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SpeciesAutocomplete(
              index: index,
              controller: controller,
              decoration: const InputDecoration(),
              onSubmitted: (value) => submitted = value,
            ),
          ),
        ),
      );
      await tester.enterText(find.byType(TextField), 'zhongya');
      await tester.pumpAndSettle();
      expect(find.byKey(const ValueKey('species-option-中亚兔')), findsOneWidget);
      await tester.testTextInput.receiveAction(TextInputAction.done);
      await tester.pumpAndSettle();
      expect(controller.text, '中亚兔');
      expect(submitted, isNull);
    },
  );
}
