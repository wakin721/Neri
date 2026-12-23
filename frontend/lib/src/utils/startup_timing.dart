import 'dart:async';
import 'dart:convert';
import 'dart:io';

import '../crash_reporter.dart';

/// Local timings contain stage names and durations, never media or user paths.
class StartupTiming {
  StartupTiming({
    String logFileName = 'startup_timing.log',
    int maxBytes = 128 * 1024,
    Directory? logsDirectory,
    Future<Directory> Function()? logsDirectoryLoader,
  }) : _logFileName = logFileName,
       _maxBytes = maxBytes,
       _logsDirectory = logsDirectory,
       _logsDirectoryLoader = logsDirectoryLoader,
       _startedAt = DateTime.now().toIso8601String() {
    assert(maxBytes > 0);
    _clock.start();
  }

  final String _startedAt;
  final String _logFileName;
  final int _maxBytes;
  final Directory? _logsDirectory;
  final Future<Directory> Function()? _logsDirectoryLoader;
  final _clock = Stopwatch();
  final List<String> _pendingLines = <String>[];
  Future<void>? _scheduledFlush;
  int _lastElapsed = 0;
  int _flushCount = 0;
  int _rotationCount = 0;

  static final Map<String, Future<void>> _fileQueues = <String, Future<void>>{};

  int get flushCount => _flushCount;
  int get rotationCount => _rotationCount;

  void mark(String stage) {
    final elapsed = _clock.elapsedMilliseconds;
    _pendingLines.add(
      '$_startedAt $stage stage_ms=${elapsed - _lastElapsed} '
      'total_ms=$elapsed\n',
    );
    _lastElapsed = elapsed;
    _scheduleFlush();
  }

  Future<void> flush() {
    if (_pendingLines.isNotEmpty) _scheduleFlush();
    return _scheduledFlush ?? Future<void>.value();
  }

  void _scheduleFlush() {
    if (_scheduledFlush != null) return;
    _scheduledFlush = Future<void>.microtask(_drain);
  }

  Future<void> _drain() async {
    try {
      while (_pendingLines.isNotEmpty) {
        final chunk = _pendingLines.join();
        _pendingLines.clear();
        if (await _appendChunk(chunk)) _flushCount++;
      }
    } finally {
      _scheduledFlush = null;
      if (_pendingLines.isNotEmpty) _scheduleFlush();
    }
  }

  Future<bool> _appendChunk(String content) async {
    try {
      final directory =
          _logsDirectory ??
          await (_logsDirectoryLoader?.call() ??
              CrashReporter.logsDirectoryAsync);
      await directory.create(recursive: true);
      final file = File(
        [directory.path, _logFileName].join(Platform.pathSeparator),
      );
      final bytes = utf8.encode(content);
      return _enqueueFileOperation(file.path, () async {
        try {
          final stat = await file.stat();
          final exists = stat.type != FileSystemEntityType.notFound;
          final currentBytes = exists ? stat.size : 0;
          final rotate =
              exists &&
              currentBytes > 0 &&
              currentBytes + bytes.length > _maxBytes;
          await file.writeAsBytes(
            bytes,
            mode: rotate ? FileMode.write : FileMode.append,
            flush: true,
          );
          if (rotate) _rotationCount++;
          return true;
        } catch (_) {
          return false;
        }
      });
    } catch (_) {
      // Diagnostics must never prevent startup or shutdown.
      return false;
    }
  }

  static Future<bool> _enqueueFileOperation(
    String path,
    Future<bool> Function() action,
  ) {
    final previous = _fileQueues[path] ?? Future<void>.value();
    var succeeded = false;
    late final Future<void> queued;
    queued = previous
        .then<void>((_) async {
          succeeded = await action();
        })
        .whenComplete(() {
          if (identical(_fileQueues[path], queued)) {
            _fileQueues.remove(path);
          }
        });
    _fileQueues[path] = queued;
    return queued.then<bool>(
      (_) => succeeded,
      onError: (Object _, StackTrace __) => false,
    );
  }
}
