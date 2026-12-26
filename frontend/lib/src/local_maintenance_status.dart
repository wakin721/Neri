import 'dart:convert';
import 'dart:io';

import 'api_client.dart';
import 'crash_reporter.dart';

class LocalMaintenanceStatusStore {
  LocalMaintenanceStatusStore({Directory? logsDirectory})
    : _logsDirectory = logsDirectory;

  static const activeStates = <String>{
    'starting',
    'waiting_for_backend',
    'running',
    'restarting',
  };
  final Directory? _logsDirectory;
  (String?, int?)? _missingWorker;
  int _missingChecks = 0;

  // Both python_module_command and older script-based installations.
  static final workerCommand = RegExp(
    r'(?:\bsystem\.backend\.(?:dinov3_)?maintenance|[\\/](?:dinov3_)?maintenance\.py)"?\s+--operation\b',
  );

  File get statusFile => File(
    [
      (_logsDirectory ?? CrashReporter.logsDirectory).path,
      'backend_maintenance_status.json',
    ].join(Platform.pathSeparator),
  );

  Future<File> get _statusFileAsync async {
    final directory = _logsDirectory ?? await CrashReporter.logsDirectoryAsync;
    return File(
      [
        directory.path,
        'backend_maintenance_status.json',
      ].join(Platform.pathSeparator),
    );
  }

  bool isActive(MaintenanceStatus status) =>
      activeStates.contains(status.state);

  Future<MaintenanceStatus?> tryRead({String? path}) async {
    try {
      return await read(path: path);
    } on FileSystemException {
      return null;
    } on FormatException {
      return null;
    }
  }

  Future<MaintenanceStatus> read({String? path}) async {
    final file = path == null || path.isEmpty
        ? await _statusFileAsync
        : File(path);
    final decoded = jsonDecode(await file.readAsString(encoding: utf8));
    if (decoded is! Map<String, dynamic>) {
      throw const FormatException('维护状态文件格式无效');
    }
    return MaintenanceStatus.fromJson(decoded);
  }

  Future<bool> isWorkerRunning(MaintenanceStatus status) async {
    try {
      if (Platform.isWindows) {
        final pidFilter = status.maintenancePid == null
            ? ''
            : " -Filter 'ProcessId = ${status.maintenancePid}'";
        final protectUnknown = status.maintenancePid == null
            ? ''
            : r'if ($workers -and !$workers.CommandLine) { exit 2 }; ';
        final script =
            r'try { $workers = Get-CimInstance Win32_Process -ErrorAction Stop'
            '$pidFilter } catch { exit 2 }; '
            '$protectUnknown'
            r'$process = $workers | Where-Object { $_.CommandLine -match '
            "'${workerCommand.pattern}' }; "
            r'if ($null -ne $process) { exit 0 }; exit 1';
        final result = await Process.run('powershell', [
          '-NoProfile',
          '-ExecutionPolicy',
          'Bypass',
          '-Command',
          script,
        ]).timeout(const Duration(seconds: 5));
        return result.exitCode != 1;
      }

      final result = await Process.run('ps', [
        '-eo',
        'pid=,args=',
      ]).timeout(const Duration(seconds: 5));
      if (result.exitCode != 0) return true;
      final expectedPid = status.maintenancePid;
      return result.stdout.toString().split('\n').any((line) {
        if (!workerCommand.hasMatch(line)) return false;
        if (expectedPid == null) return true;
        return line.trimLeft().startsWith('$expectedPid ');
      });
    } catch (_) {
      // If process inspection is unavailable, waiting is safer than starting a
      // second backend while package files may still be changing.
      return true;
    }
  }

  Future<MaintenanceStatus> checkWorker(MaintenanceStatus status) async {
    if (!isActive(status) || await isWorkerRunning(status)) {
      _missingChecks = 0;
      return status;
    }
    final key = (status.operation, status.maintenancePid);
    if (_missingWorker != key) {
      _missingWorker = key;
      _missingChecks = 0;
    }
    if (++_missingChecks < 3) return status;
    final file = status.statusPath == null || status.statusPath!.isEmpty
        ? await _statusFileAsync
        : File(status.statusPath!);
    // Match the backend's byte ranges for status updates and a surviving pip
    // process. A busy or inaccessible lock must not trigger a backend restart.
    final lock = await File('${file.path}.lock').open(mode: FileMode.append);
    try {
      try {
        await lock.lock(FileLock.exclusive, 0, 2);
      } on FileSystemException {
        return status;
      }
      return await _markInterrupted(file, key);
    } finally {
      await lock.close();
    }
  }

  Future<MaintenanceStatus> _markInterrupted(
    File file,
    (String?, int?) key,
  ) async {
    final raw = await file.readAsString();
    final data = jsonDecode(raw) as Map<String, dynamic>;
    final latest = MaintenanceStatus.fromJson(data);
    if (!isActive(latest) || (latest.operation, latest.maintenancePid) != key) {
      _missingChecks = 0;
      return latest;
    }
    if (latest.maintenancePid == null &&
        DateTime.now().difference(await file.lastModified()).inSeconds < 30) {
      return latest;
    }
    data.addAll({
      'state': 'failed',
      'message': '上次环境维护任务已中断，可以重新安装。',
      'updated_at': DateTime.now().toUtc().toIso8601String(),
      'return_code': 1,
      'error': 'maintenance worker is no longer running',
    });
    final temp = File(
      '${file.path}.$pid.${DateTime.now().microsecondsSinceEpoch}.tmp',
    );
    try {
      await temp.writeAsString(
        const JsonEncoder.withIndent('  ').convert(data),
        flush: true,
      );
      // The worker may have completed or been replaced during the process check.
      if (await file.readAsString() != raw) return read(path: file.path);
      await temp.rename(file.path);
      _missingChecks = 0;
      return MaintenanceStatus.fromJson(data);
    } finally {
      if (await temp.exists()) await temp.delete();
    }
  }
}
