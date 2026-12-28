import 'package:lpinyin/lpinyin.dart';

final _separators = RegExp(r"[\s'’·._\-]+");
final _latin = RegExp(r'^[a-z]+$');
final _tone = RegExp('[āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ]');
const _vowels = 'āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ';

String _normalize(String text) => text
    .toLowerCase()
    .replaceAll('u:', 'v')
    .replaceAll('ü', 'v')
    .replaceAll(_separators, '')
    .replaceAllMapped(_tone, (m) => 'aeiouv'[_vowels.indexOf(m[0]!) ~/ 4]);

String _fuzzy(String text) => text
    .replaceAll('zh', 'z')
    .replaceAll('ch', 'c')
    .replaceAll('sh', 's')
    .replaceAll('ang', 'an')
    .replaceAll('eng', 'en')
    .replaceAll('ing', 'in')
    .replaceAll('v', 'u');

// Keep transliteration independent of the selected directory, usage counts
// and widget lifetime. Opening a dialog never transliterates the catalog.
final _pronunciations = <String, _Pronunciation>{};

// Permit one mistyped, missing, extra or transposed letter in a longer
// spelling. Short initials require an exact or partial match.
bool _oneEdit(String a, String b) {
  if (a.length < 5 || b.length < 5 || (a.length - b.length).abs() > 1) {
    return false;
  }
  var i = 0;
  while (i < a.length && i < b.length && a.codeUnitAt(i) == b.codeUnitAt(i)) {
    i++;
  }
  if (i == a.length || i == b.length) return true;
  if (a.length != b.length) {
    return a.length > b.length
        ? a.substring(i + 1) == b.substring(i)
        : b.substring(i + 1) == a.substring(i);
  }
  if (a.substring(i + 1) == b.substring(i + 1)) return true;
  return i + 1 < a.length &&
      a[i] == b[i + 1] &&
      a[i + 1] == b[i] &&
      a.substring(i + 2) == b.substring(i + 2);
}

class _Pronunciation {
  _Pronunciation(String name)
    : syllables = PinyinHelper.getPinyinE(name, separator: ' ')
          .split(' ')
          .map(_normalize)
          .where((s) => s.isNotEmpty)
          .toList(growable: false);

  final List<String> syllables;
  late final String full = syllables.join();
  late final String initials = syllables.map((s) => s[0]).join();
  late final String fuzzy = _fuzzy(full);

  // Each consecutive syllable may contribute a different-length prefix,
  // e.g. "zhongyt", "zhyatu" or "zhyat" for 中亚兔.
  bool matchesParts(String query) {
    if (query.length < 2 ||
        query.length > full.length ||
        !initials.contains(query[0])) {
      return false;
    }
    var positions = <int>{0};
    for (final syllable in syllables) {
      final next = <int>{0};
      for (final offset in positions) {
        for (var i = 0; i < syllable.length; i++) {
          if (query.codeUnitAt(offset + i) != syllable.codeUnitAt(i)) break;
          if (offset + i + 1 == query.length) return true;
          next.add(offset + i + 1);
        }
      }
      positions = next;
    }
    return false;
  }
}

_Pronunciation _pronunciation(String name) {
  final existing = _pronunciations[name];
  if (existing != null) return existing;
  if (_pronunciations.length >= 12000) {
    _pronunciations.remove(_pronunciations.keys.first);
  }
  return _pronunciations[name] = _Pronunciation(name);
}

class SpeciesSearchIndex {
  // Let the host schedule short slices between frames rather than paying
  // the cost of the whole catalog when the first letter is entered.
  static Iterable<int> warmUp(Iterable<String> names) sync* {
    final slice = Stopwatch()..start();
    var count = 0;
    for (final name in names) {
      _pronunciation(name);
      count++;
      if (slice.elapsedMicroseconds >= 1500) {
        yield count;
        slice.reset();
      }
    }
  }

  SpeciesSearchIndex(
    Iterable<String> names, {
    this.usageCounts = const {},
    this.speciesTypes = const {},
  }) : _names = names
           .map((s) => s.trim())
           .where((s) => s.isNotEmpty)
           .toSet()
           .toList();

  final List<String> _names;
  final Map<String, int> usageCounts;
  final Map<String, String> speciesTypes;

  String typeOf(String species) {
    final type = speciesTypes[species.trim()]?.trim() ?? '';
    return type == '空' || type == '待补全' ? '' : type;
  }

  String? _lastQuery;
  List<String> _results = const [];

  List<String> search(String query, {int? limit}) {
    final key = _normalize(query);
    if (_lastQuery != key) {
      _results = key.isEmpty ? _names : _rank(key);
      _lastQuery = key;
    }
    return limit == null || _results.length <= limit
        ? _results
        : _results.take(limit).toList(growable: false);
  }

  List<String> _rank(String key) {
    final phonetic = _latin.hasMatch(key);
    final fuzzy = _fuzzy(key);
    final hits = <({int rank, int usage, int index})>[];
    for (var i = 0; i < _names.length; i++) {
      final name = _names[i];
      final text = _normalize(name);
      int rank;
      if (text == key) {
        rank = 0;
      } else if (text.contains(key)) {
        rank = 1;
      } else if (phonetic) {
        final p = _pronunciation(name);
        if (p.full == key || p.initials == key) {
          rank = 2;
        } else if (p.full.startsWith(key) || p.initials.startsWith(key)) {
          rank = 3;
        } else if (p.full.contains(key) || p.initials.contains(key)) {
          rank = 4;
        } else if (key.length >= 2 && p.fuzzy.contains(fuzzy)) {
          rank = 5;
        } else if (p.matchesParts(key)) {
          rank = 6;
        } else if (_oneEdit(key, p.full)) {
          rank = 7;
        } else {
          continue;
        }
      } else {
        continue;
      }
      hits.add((rank: rank, usage: usageCounts[name] ?? 0, index: i));
    }
    hits.sort((a, b) {
      final byRank = a.rank.compareTo(b.rank);
      if (byRank != 0) return byRank;
      final byUsage = b.usage.compareTo(a.usage);
      return byUsage != 0 ? byUsage : a.index.compareTo(b.index);
    });
    return [for (final hit in hits) _names[hit.index]];
  }

  /// Never silently pick one of several species from a fuzzy search.
  /// Custom names without a match can still be entered literally.
  String? resolve(String input) {
    final trimmed = input.trim();
    final key = _normalize(trimmed);
    if (!_latin.hasMatch(key)) return trimmed;
    final hits = search(trimmed);
    if (hits.isEmpty) return trimmed;
    final exact = hits.where((name) => _normalize(name) == key);
    if (exact.isNotEmpty) return exact.first;
    final names = hits
        .where((name) {
          final p = _pronunciation(name);
          return key == p.full || (key.length > 1 && key == p.initials);
        })
        .take(2)
        .toList();
    return names.length == 1 ? names.single : null;
  }
}
