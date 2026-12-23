// Run from frontend:
// flutter test --no-pub test/startup_io_benchmark_test.dart --reporter expanded
import 'dart:async';
import 'dart:io';

import 'package:flutter/material.dart' show ThemeMode;
import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/crash_reporter.dart';
import 'package:neri_flutter/src/models/theme_settings.dart';
import 'package:neri_flutter/src/utils/startup_preferences.dart';
import 'package:neri_flutter/src/utils/startup_timing.dart';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('benchmark startup maintenance with a pending crash report', () async {
    final root = await Directory.systemTemp.createTemp('neri-report-bench-');
    final logs = Directory('${root.path}/logs');
    final pending = File('${logs.path}/crash_startup_report.json');
    const runs = 7;
    final preFrame = <int>[];
    final maintenance = <int>[];
    try {
      await logs.create();
      for (var i = 0; i <= runs; i++) {
        await pending.writeAsString(
          '{"title":"report-$i","details":"fixture"}',
        );
        CrashReporter.resetForTesting(projectRootOverride: root);
        final before = Stopwatch()..start();
        CrashReporter.initialize();
        before.stop();
        expect(CrashReporter.latestReport.value, isNull);
        expect(await pending.exists(), isTrue);
        final after = Stopwatch()..start();
        await CrashReporter.runDeferredStartupMaintenance();
        after.stop();
        expect(CrashReporter.latestReport.value?.title, 'report-$i');
        expect(await pending.exists(), isFalse);
        if (i > 0) {
          preFrame.add(before.elapsedMicroseconds);
          maintenance.add(after.elapsedMicroseconds);
        }
      }
      preFrame.sort();
      maintenance.sort();
      stdout.writeln(
        'BENCH startup_report runs=$runs warmups=1 '
        'initialize_median_us=${preFrame[runs ~/ 2]} '
        'deferred_median_us=${maintenance[runs ~/ 2]} '
        'reports_consumed_before_maintenance=0',
      );
    } finally {
      CrashReporter.resetForTesting();
      await root.delete(recursive: true);
    }
  });

  test(
    'benchmark startup preference reads and deferred log maintenance',
    () async {
      SharedPreferences.setMockInitialValues({
        themeModePreferenceKey: ThemeMode.light.index,
        useDynamicColorPreferenceKey: false,
        seedColorPreferenceKey: kDefaultSeedColor.toARGB32(),
        'onboarding_seen': true,
        'last_input_path': 'benchmark-fixture',
      });
      var preferenceLoads = 0;
      final preferences = StartupPreferences(
        loader: () {
          preferenceLoads++;
          return SharedPreferences.getInstance();
        },
      );

      final preferenceWatch = Stopwatch()..start();
      final consumers = await Future.wait([
        preferences.instance,
        preferences.instance,
        preferences.instance,
      ]);
      preferenceWatch.stop();
      final theme = restoreThemeSettings(consumers.first);
      expect(identical(consumers[0], consumers[1]), isTrue);
      expect(identical(consumers[1], consumers[2]), isTrue);
      expect(preferenceLoads, 1);
      expect(theme.themeMode, ThemeMode.light);

      final temporaryDirectory = await Directory.systemTemp.createTemp(
        'neri-startup-benchmark-',
      );
      try {
        const markCount = 8;
        const maxBytes = 16 * 1024;
        final logFile = File(
          [
            temporaryDirectory.path,
            'startup_timing.log',
          ].join(Platform.pathSeparator),
        );
        await logFile.writeAsString('legacy-rotation-entry\n' * 900);
        final timing = StartupTiming(
          logsDirectory: temporaryDirectory,
          maxBytes: maxBytes,
        );

        var mainLoopTicks = 0;
        var eventTurns = 0;
        final markWatch = Stopwatch()..start();
        for (var index = 0; index < markCount; index++) {
          timing.mark('stage_$index');
        }
        markWatch.stop();
        final preFlushLength = logFile.lengthSync();
        final timer = Timer.periodic(
          const Duration(milliseconds: 1),
          (_) => mainLoopTicks++,
        );
        Timer.run(() => eventTurns++);
        final flushWatch = Stopwatch()..start();
        await timing.flush();
        flushWatch.stop();
        timer.cancel();

        final rotatedContent = await logFile.readAsString();
        expect(preFlushLength, greaterThanOrEqualTo(maxBytes));
        expect(rotatedContent, isNot(contains('legacy-rotation-entry')));
        expect(rotatedContent, contains('stage_0'));
        expect(rotatedContent, contains('stage_${markCount - 1}'));
        expect(timing.flushCount, 1);
        expect(timing.rotationCount, 1);
        expect(eventTurns, 1);

        stdout.writeln(
          'BENCH startup_io '
          'preference_loads=$preferenceLoads '
          'preference_consumers=3 '
          'preference_ms=${preferenceWatch.elapsedMicroseconds / 1000} '
          'theme=${theme.themeMode.name} '
          'mark_calls=$markCount '
          'mark_call_us=${markWatch.elapsedMicroseconds} '
          'deferred_io_ms=${flushWatch.elapsedMicroseconds / 1000} '
          'main_loop_ticks=$mainLoopTicks '
          'event_turns=$eventTurns '
          'flushes=${timing.flushCount} '
          'rotations=${timing.rotationCount}',
        );
      } finally {
        await temporaryDirectory.delete(recursive: true);
      }
    },
  );
}
