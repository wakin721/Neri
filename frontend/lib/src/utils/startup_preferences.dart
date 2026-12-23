import 'dart:async';

import 'package:shared_preferences/shared_preferences.dart';

typedef SharedPreferencesLoader = Future<SharedPreferences> Function();

/// One preferences load per application composition, without process-global state.
class StartupPreferences {
  StartupPreferences({SharedPreferencesLoader? loader})
    : _loader = loader ?? SharedPreferences.getInstance;

  final SharedPreferencesLoader _loader;
  Future<SharedPreferences>? _instance;

  Future<SharedPreferences> get instance {
    final current = _instance;
    if (current != null) return current;
    late final Future<SharedPreferences> pending;
    pending = _loader().then<SharedPreferences>(
      (preferences) => preferences,
      onError: (Object error, StackTrace stackTrace) {
        if (identical(_instance, pending)) _instance = null;
        Error.throwWithStackTrace(error, stackTrace);
      },
    );
    _instance = pending;
    return pending;
  }
}
