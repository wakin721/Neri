import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart' show ThemeMode;
import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/crash_reporter.dart';
import 'package:neri_flutter/src/crash_watchdog.dart';
import 'package:neri_flutter/src/models/theme_settings.dart';
import 'package:neri_flutter/src/utils/startup_preferences.dart';
import 'package:neri_flutter/src/utils/startup_timing.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late Directory temporaryDirectory;

  setUp(() {
    temporaryDirectory = Directory.systemTemp.createTempSync(
      'neri-startup-io-',
    );
  });

  tearDown(() async {
    CrashReporter.resetForTesting();
    CrashWatchdog.resetForTesting();
    if (await temporaryDirectory.exists()) {
      await temporaryDirectory.delete(recursive: true);
    }
  });

  test('preferences share a concurrent load and retry after failure', () async {
    SharedPreferences.setMockInitialValues({'probe': 'first'});
    final backing = await SharedPreferences.getInstance();
    final gate = Completer<SharedPreferences>();
    var loads = 0;
    final preferences = StartupPreferences(
      loader: () {
        loads++;
        return loads == 1 ? gate.future : Future.value(backing);
      },
    );

    final first = preferences.instance;
    final second = preferences.instance;
    final firstFailure = expectLater(first, throwsStateError);
    final secondFailure = expectLater(second, throwsStateError);
    expect(loads, 1);
    gate.completeError(StateError('preferences unavailable'));
    await Future.wait([firstFailure, secondFailure]);

    expect(identical(await preferences.instance, backing), isTrue);
    expect(identical(await preferences.instance, backing), isTrue);
    expect(loads, 2);

    SharedPreferences.setMockInitialValues({'probe': 'second'});
    final nextApp = StartupPreferences();
    expect((await nextApp.instance).getString('probe'), 'second');
  });

  test(
    'theme preferences restore and persist through the shared snapshot',
    () async {
      SharedPreferences.setMockInitialValues({
        themeModePreferenceKey: 1,
        useDynamicColorPreferenceKey: true,
        seedColorPreferenceKey: 0xFF336699,
      });
      final preferences = await SharedPreferences.getInstance();
      final restored = restoreThemeSettings(preferences);
      expect(restored.themeMode, ThemeMode.light);
      expect(restored.useDynamicColor, isTrue);
      expect(restored.seedColor.toARGB32(), 0xFF336699);

      final updated = restored.copyWith(
        themeMode: ThemeMode.dark,
        useDynamicColor: false,
      );
      await persistThemeSettings(preferences, updated);
      expect(restoreThemeSettings(preferences).themeMode, ThemeMode.dark);
      expect(restoreThemeSettings(preferences).useDynamicColor, isFalse);
    },
  );

  test('crash reporter defers startup IO but persists early crashes', () async {
    final projectRoot = Directory(
      [temporaryDirectory.path, 'crash-project'].join(Platform.pathSeparator),
    )..createSync();
    CrashReporter.resetForTesting(projectRootOverride: projectRoot);

    CrashReporter.initialize();
    final logsDirectory = Directory(
      [projectRoot.path, 'logs'].join(Platform.pathSeparator),
    );
    expect(logsDirectory.existsSync(), isFalse);

    CrashReporter.record(
      StateError('early startup failure'),
      StackTrace.current,
      origin: 'startup test',
    );
    final crashLog = File(
      [
        logsDirectory.path,
        CrashReporter.crashLogFileName,
      ].join(Platform.pathSeparator),
    );
    expect(crashLog.existsSync(), isTrue);
    expect(crashLog.readAsStringSync(), contains('early startup failure'));
    expect(
      CrashReporter.latestReport.value?.message,
      contains('early startup'),
    );
  });

  test('deferred startup maintenance loads and removes crash report', () async {
    final projectRoot = Directory(
      [temporaryDirectory.path, 'report-project'].join(Platform.pathSeparator),
    )..createSync();
    final logsDirectory = Directory(
      [projectRoot.path, 'logs'].join(Platform.pathSeparator),
    )..createSync();
    final pendingReport = File(
      [
        logsDirectory.path,
        'crash_startup_report.json',
      ].join(Platform.pathSeparator),
    );
    pendingReport.writeAsStringSync(
      jsonEncode({
        'title': '上次运行崩溃',
        'message': '后端意外退出',
        'details': 'exit code 1',
        'logPath': 'logs/crash.log',
        'createdAt': '2026-12-22T10:00:00.000Z',
      }),
    );

    CrashReporter.resetForTesting(projectRootOverride: projectRoot);
    CrashReporter.initialize();
    expect(CrashReporter.latestReport.value, isNull);
    expect(pendingReport.existsSync(), isTrue);

    await CrashReporter.runDeferredStartupMaintenance();
    expect(CrashReporter.latestReport.value?.message, '后端意外退出');
    expect(pendingReport.existsSync(), isFalse);
  });

  test('new backend log survives concurrent crash session cleanup', () async {
    final projectRoot = Directory(
      [temporaryDirectory.path, 'backend-project'].join(Platform.pathSeparator),
    )..createSync();
    CrashReporter.resetForTesting(projectRootOverride: projectRoot);
    CrashReporter.initialize();

    final createdFuture = CrashReporter.createBackendLogFile();
    final prepareFuture = CrashReporter.prepareForNewCrashSession();
    final created = await createdFuture;
    await prepareFuture;

    expect(await created.exists(), isTrue);
    expect(
      await created.readAsString(),
      contains('Backend process log started'),
    );
    await CrashReporter.deleteBackendLogFile(created);
    expect(await created.exists(), isFalse);
  });

  test('normal exit during path resolution prevents a late watchdog', () async {
    final session = WatchdogSession();
    final file = File('${temporaryDirectory.path}/session.json');
    final close = session.close();
    expect(await session.begin(file, 11), isFalse);
    await close;
    expect(await file.exists(), isFalse);
    await CrashWatchdog.markNormalExit();
    expect(
      await CrashWatchdog.ensureStarted(
        projectRootOverride: temporaryDirectory,
      ),
      isFalse,
    );
  });

  test(
    'normal exit serializes with the running marker and preserves the log offset',
    () async {
      final session = WatchdogSession();
      final file = File('${temporaryDirectory.path}/session.json');
      final initializing = session.begin(file, 987);
      await Future.wait([session.close(), session.close()]);
      expect(await initializing, isFalse);
      final saved = jsonDecode(await file.readAsString());
      expect(saved['status'], 'normal');
      expect(saved['crash_log_start_offset'], 987);
      expect(saved['pid'], pid);
      expect(await session.begin(file, 0), isFalse);
    },
  );

  test(
    'a deferred report never overwrites an error from the current launch',
    () async {
      CrashReporter.resetForTesting(projectRootOverride: temporaryDirectory);
      final logs = await CrashReporter.logsDirectoryAsync;
      final pending = File('${logs.path}/crash_startup_report.json');
      await pending.writeAsString('{"title":"previous session"}');
      CrashReporter.record(StateError('current session'), StackTrace.current);
      final current = CrashReporter.latestReport.value;
      await CrashReporter.runDeferredStartupMaintenance();
      expect(CrashReporter.latestReport.value, same(current));
      expect(await pending.exists(), isFalse);
    },
  );

  test('watchdog startup yields before filesystem work', () async {
    final projectRoot = Directory(
      [
        temporaryDirectory.path,
        'watchdog-project',
      ].join(Platform.pathSeparator),
    )..createSync();
    CrashWatchdog.resetForTesting();

    final started = CrashWatchdog.ensureStarted(
      projectRootOverride: projectRoot,
    );
    final logsDirectory = Directory(
      [projectRoot.path, 'logs'].join(Platform.pathSeparator),
    );
    expect(logsDirectory.existsSync(), isFalse);

    expect(await started, isFalse);
    final diagnostic = File(
      [logsDirectory.path, 'crash_watchdog.log'].join(Platform.pathSeparator),
    );
    expect(await diagnostic.exists(), isTrue);
  });

  test(
    'startup timing batches marks, rotates, and keeps the loop responsive',
    () async {
      final logFile = File(
        [
          temporaryDirectory.path,
          'startup_timing.log',
        ].join(Platform.pathSeparator),
      );
      logFile.writeAsStringSync('old-content' * 20);
      final oldLength = logFile.lengthSync();
      final timing = StartupTiming(
        maxBytes: 64,
        logsDirectoryLoader: () async {
          await Future<void>.delayed(const Duration(milliseconds: 2));
          return temporaryDirectory;
        },
      );
      var timerTicks = 0;
      final timer = Timer.periodic(
        const Duration(milliseconds: 1),
        (_) => timerTicks++,
      );

      timing
        ..mark('start')
        ..mark('backend')
        ..mark('ready')
        ..mark('shell');
      expect(logFile.lengthSync(), oldLength);
      await timing.flush();
      timer.cancel();

      expect(timing.flushCount, 1);
      expect(timing.rotationCount, 1);
      expect(timerTicks, greaterThan(0));
      final rotated = await logFile.readAsString();
      expect(rotated, isNot(contains('old-content')));
      expect(rotated, contains('start'));
      expect(rotated, contains('shell'));

      timing.mark('after-rotation');
      await timing.flush();
      expect(timing.flushCount, 2);
      expect(timing.rotationCount, 2);
      expect(await logFile.readAsString(), contains('after-rotation'));
    },
  );
}
