import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';

import 'crash_reporter.dart';
import 'python_runtime.dart';
import 'python_runtime_guard.dart';
import 'utils/project_root_resolver.dart';

/// A close request may arrive while startup is still resolving paths or
/// flushing the initial record. Once closed, this session cannot be restarted.
class WatchdogSession {
  File? _file;
  int _offset = 0;
  Future<void>? _running;
  Future<void>? _closing;

  bool get closing => _closing != null;

  Future<bool> begin(File file, int offset) async {
    if (closing) return false;
    _file = file;
    _offset = offset;
    _running = _write(file, 'running');
    await _running;
    return !closing;
  }

  Future<void> close() => _closing ??= _finish();

  Future<void> _finish() async {
    final file = _file;
    if (file == null) return;
    await _running;
    await _write(file, 'normal');
  }

  Future<void> _write(File file, String status) async {
    try {
      await file.writeAsString(
        jsonEncode({
          'status': status,
          'pid': pid,
          'updated_at': DateTime.now().toIso8601String(),
          'crash_log_start_offset': _offset,
        }),
        encoding: utf8,
        flush: true,
      );
    } on FileSystemException {
      // A read-only installation must not prevent startup or normal exit.
    }
  }
}

class CrashWatchdog {
  CrashWatchdog._();

  static const crashReportModeArg = '--neri-crash-report';

  static WatchdogSession _session = WatchdogSession();
  static Future<bool>? _startTask;
  static bool _started = false;

  static Future<void> start() async {
    await ensureStarted();
  }

  static Future<bool> ensureStarted({Directory? projectRootOverride}) {
    if (_session.closing) return Future<bool>.value(false);
    if (_started) return Future<bool>.value(true);
    final activeTask = _startTask;
    if (activeTask != null) return activeTask;

    late final Future<bool> task;
    task = _start(projectRootOverride: projectRootOverride).whenComplete(() {
      if (!_started && identical(_startTask, task)) {
        _startTask = null;
      }
    });
    _startTask = task;
    return task;
  }

  @visibleForTesting
  static void resetForTesting() {
    _session = WatchdogSession();
    _startTask = null;
    _started = false;
  }

  static Future<bool> _start({Directory? projectRootOverride}) async {
    final projectRoot = projectRootOverride ?? await _resolveProjectRootAsync();
    if (projectRoot == null) {
      await _appendDiagnostic(
        null,
        'Project root not found. cwd=${Directory.current.absolute.path}; '
        'executable=${Platform.resolvedExecutable}',
      );
      return false;
    }

    final pythonWatcherScript = File(
      [
        projectRoot.path,
        'system',
        'crash_watcher.py',
      ].join(Platform.pathSeparator),
    );
    final watcherScript = File(
      [
        projectRoot.path,
        'system',
        'crash_watcher.ps1',
      ].join(Platform.pathSeparator),
    );
    if (!Platform.isWindows) {
      await _appendDiagnostic(
        projectRoot,
        'Crash watchdog is only enabled on Windows.',
      );
      return false;
    }
    var pythonExe = await _resolvePythonAsync(projectRoot);
    final powershellExe = await _resolvePowerShellAsync();
    if (!await pythonWatcherScript.exists() && !await watcherScript.exists()) {
      await _appendDiagnostic(
        projectRoot,
        'Watcher script not found: ${pythonWatcherScript.path} or '
        '${watcherScript.path}',
      );
      return false;
    }

    final logsDirectory = Directory(
      [projectRoot.path, 'logs'].join(Platform.pathSeparator),
    );
    try {
      await logsDirectory.create(recursive: true);
      await CrashReporter.prepareForNewCrashSession();
    } catch (error, stackTrace) {
      await _appendDiagnostic(
        projectRoot,
        'Failed to create watchdog directories.',
        error,
        stackTrace,
      );
      return false;
    }

    final frontendLog = File(
      [
        logsDirectory.path,
        CrashReporter.crashLogFileName,
      ].join(Platform.pathSeparator),
    );
    final backendLog = frontendLog;
    final crashLogStartOffset = await CrashReporter.crashLogSizeAsync();
    final sessionFile = File(
      [
        logsDirectory.path,
        'crash_watchdog_$pid.json',
      ].join(Platform.pathSeparator),
    );
    if (!await _session.begin(sessionFile, crashLogStartOffset)) return false;
    final diagnosticLog = File(
      [logsDirectory.path, 'crash_watchdog.log'].join(Platform.pathSeparator),
    );
    final startupReport = File(
      [
        logsDirectory.path,
        'crash_startup_report.json',
      ].join(Platform.pathSeparator),
    );
    final restartExecutable = File(Platform.resolvedExecutable).absolute;

    // A Python watcher would lock the old DLLs before startup can repair them.
    if (pythonExe != null && await pythonWatcherScript.exists()) {
      try {
        await PythonRuntimeGuard.ensureReady(projectRoot);
      } catch (error) {
        await _appendDiagnostic(
          projectRoot,
          'Python 运行库检查未通过，改用 PowerShell 监控。',
          error,
        );
        pythonExe = null;
      }
    }
    if (pythonExe != null &&
        await pythonWatcherScript.exists() &&
        !_session.closing) {
      final started = await _startPythonWatcher(
        projectRoot: projectRoot,
        pythonExe: pythonExe,
        watcherScript: pythonWatcherScript,
        sessionFile: sessionFile,
        frontendLog: frontendLog,
        backendLog: backendLog,
        diagnosticLog: diagnosticLog,
        startupReport: startupReport,
        restartExecutable: restartExecutable,
      );
      if (started) return true;
    }

    if (powershellExe == null) {
      await _appendDiagnostic(projectRoot, 'PowerShell executable not found.');
      return false;
    }
    if (!await watcherScript.exists()) {
      await _appendDiagnostic(
        projectRoot,
        'PowerShell watcher script not found: ${watcherScript.path}',
      );
      return false;
    }

    await _appendDiagnostic(
      projectRoot,
      'Starting watchdog. mainPid=$pid; session=${sessionFile.path}; '
      'script=${watcherScript.path}; powershell=${powershellExe.path}',
    );

    try {
      if (_session.closing) return false;
      final process = await Process.start(
        powershellExe.path,
        <String>[
          '-NoProfile',
          '-ExecutionPolicy',
          'Bypass',
          '-WindowStyle',
          'Hidden',
          '-File',
          watcherScript.path,
          '-MainPid',
          pid.toString(),
          '-Session',
          sessionFile.path,
          '-FrontendLog',
          frontendLog.path,
          '-BackendLog',
          backendLog.path,
          '-DiagnosticLog',
          diagnosticLog.path,
          '-Title',
          'Neri',
        ],
        workingDirectory: projectRoot.path,
        mode: ProcessStartMode.detached,
        runInShell: false,
      );
      _started = true;
      await _appendDiagnostic(
        projectRoot,
        'Watchdog process started. pid=${process.pid}',
      );
      return true;
    } catch (error, stackTrace) {
      await _appendDiagnostic(
        projectRoot,
        'Failed to start watchdog process.',
        error,
        stackTrace,
      );
      return false;
    }
  }

  static Future<bool> _startPythonWatcher({
    required Directory projectRoot,
    required File pythonExe,
    required File watcherScript,
    required File sessionFile,
    required File frontendLog,
    required File backendLog,
    required File diagnosticLog,
    required File startupReport,
    required File restartExecutable,
  }) async {
    await _appendDiagnostic(
      projectRoot,
      'Starting Python watchdog. mainPid=$pid; session=${sessionFile.path}; '
      'script=${watcherScript.path}; python=${pythonExe.path}',
    );

    try {
      if (_session.closing) return false;
      final process = await Process.start(
        pythonExe.path,
        <String>[
          ...pythonIsolationArguments,
          watcherScript.path,
          '--main-pid',
          pid.toString(),
          '--session',
          sessionFile.path,
          '--frontend-log',
          frontendLog.path,
          '--backend-log',
          backendLog.path,
          '--diagnostic-log',
          diagnosticLog.path,
          '--startup-report',
          startupReport.path,
          '--restart-executable',
          restartExecutable.path,
          '--restart-arg=$crashReportModeArg',
          '--restart-cwd',
          projectRoot.path,
          '--title',
          'Neri',
        ],
        workingDirectory: projectRoot.path,
        environment: pythonProcessEnvironment(),
        includeParentEnvironment: false,
        mode: ProcessStartMode.detached,
        runInShell: false,
      );
      _started = true;
      await _appendDiagnostic(
        projectRoot,
        'Python watchdog process started. pid=${process.pid}',
      );
      return true;
    } catch (error, stackTrace) {
      await _appendDiagnostic(
        projectRoot,
        'Failed to start Python watchdog process.',
        error,
        stackTrace,
      );
      return false;
    }
  }

  static Future<void> markNormalExit() => _session.close();

  static Future<void> _appendDiagnostic(
    Directory? projectRoot,
    String message, [
    Object? error,
    StackTrace? stackTrace,
  ]) async {
    try {
      final directory = projectRoot == null
          ? Directory(
              [
                Directory.current.absolute.path,
                'logs',
              ].join(Platform.pathSeparator),
            )
          : Directory([projectRoot.path, 'logs'].join(Platform.pathSeparator));
      await directory.create(recursive: true);
      final file = File(
        [directory.path, 'crash_watchdog.log'].join(Platform.pathSeparator),
      );
      final buffer = StringBuffer()
        ..writeln('[${DateTime.now().toIso8601String()}] $message');
      if (error != null) {
        buffer.writeln('Error: $error');
      }
      if (stackTrace != null) {
        buffer
          ..writeln('Stack trace:')
          ..writeln(stackTrace);
      }
      await file.writeAsString(
        buffer.toString(),
        encoding: utf8,
        mode: FileMode.append,
        flush: true,
      );
    } catch (_) {}
  }

  static Future<Directory?> _resolveProjectRootAsync() {
    return ProjectRootResolver.findAsync(
      isProjectRoot: (directory) async =>
          await ProjectRootResolver.fileUnder(directory, [
            'system',
            'backend',
            'main.py',
          ]).exists() &&
          (await ProjectRootResolver.fileUnder(directory, [
                'system',
                'crash_watcher.py',
              ]).exists() ||
              await ProjectRootResolver.fileUnder(directory, [
                'system',
                'crash_watcher.ps1',
              ]).exists()),
    );
  }

  static Future<File?> _resolvePythonAsync(Directory projectRoot) async {
    final candidates = <File>[
      File(
        [
          projectRoot.path,
          'toolkit',
          Platform.isWindows ? 'pythonw.exe' : 'python',
        ].join(Platform.pathSeparator),
      ),
      File(
        [
          projectRoot.path,
          'toolkit',
          Platform.isWindows ? 'python.exe' : 'python',
        ].join(Platform.pathSeparator),
      ),
    ];
    for (final candidate in candidates) {
      if (await candidate.exists()) return candidate;
    }
    return null;
  }

  static Future<File?> _resolvePowerShellAsync() async {
    final systemRoot = Platform.environment['SystemRoot'] ?? r'C:\Windows';
    final candidates = <File>[
      File(
        [
          systemRoot,
          'System32',
          'WindowsPowerShell',
          'v1.0',
          'powershell.exe',
        ].join(Platform.pathSeparator),
      ),
      File('powershell.exe'),
    ];
    for (final candidate in candidates) {
      if (await candidate.exists() || candidate.path == 'powershell.exe') {
        return candidate;
      }
    }
    return null;
  }
}
