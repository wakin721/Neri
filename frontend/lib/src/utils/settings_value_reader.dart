class SettingsValueReader {
  const SettingsValueReader._();

  static bool asBool(Map<String, dynamic> values, String key, bool fallback) {
    final value = values[key];
    if (value is bool) return value;
    if (value is String) return value.toLowerCase() == 'true';
    return fallback;
  }

  static double asDouble(
    Map<String, dynamic> values,
    String key,
    double fallback,
  ) {
    final value = values[key];
    if (value is num) return value.toDouble();
    if (value is String) return double.tryParse(value) ?? fallback;
    return fallback;
  }

  static int asInt(
    Map<String, dynamic> values,
    String key,
    int fallback, {
    bool roundNonInt = false,
  }) {
    final value = values[key];
    if (value is int) return value;
    if (value is num) return roundNonInt ? value.round() : value.toInt();
    if (value is String) return int.tryParse(value) ?? fallback;
    return fallback;
  }

  static String asString(
    Map<String, dynamic> values,
    String key,
    String fallback, {
    bool requireNonEmpty = false,
  }) {
    final value = values[key];
    if (value is String && (!requireNonEmpty || value.trim().isNotEmpty)) {
      return value;
    }
    return fallback;
  }

  static List<String> asStringList(
    Map<String, dynamic> values,
    String key,
    List<String> fallback, {
    bool copyFallback = false,
  }) {
    final value = values[key];
    if (value is List) {
      return value.map((item) => item.toString()).toList();
    }
    return copyFallback ? List<String>.from(fallback) : fallback;
  }

  static Map<String, int> asIntMap(
    Map<String, dynamic> values,
    String key, {
    bool roundNonInt = false,
  }) {
    final value = values[key];
    if (value is! Map) return const <String, int>{};
    return value.map((rawKey, rawValue) {
      final parsed = switch (rawValue) {
        int number => number,
        num number => roundNonInt ? number.round() : number.toInt(),
        String text => int.tryParse(text) ?? 0,
        _ => 0,
      };
      return MapEntry(rawKey.toString(), parsed);
    });
  }
}
