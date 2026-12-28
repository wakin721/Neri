import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:isolate';

import 'package:path/path.dart' as p;

import 'python_runtime.dart';

/// Runs before either the Python watchdog or the API can lock the runtime.
/// The same check is also used by the standalone recovery tool.
abstract final class PythonRuntimeGuard {
  static final _checks = <String, Future<void>>{};
  static const _timeout = Duration(seconds: 15);
  static const _prefix = 'NERI_RUNTIME_PROBE:';

  static Future<ProcessResult> Function(
    String executable,
    List<String> arguments, {
    required String workingDirectory,
    required Map<String, String> environment,
  })?
  debugProcessRunner;

  static Future<void> ensureReady(Directory projectRoot) {
    if (!Platform.isWindows) return Future.value();
    final root = p.normalize(projectRoot.absolute.path);
    final key = root.toLowerCase();
    return _checks.putIfAbsent(key, () {
      // File inspection and the occasional migration must not block the UI.
      final work = debugProcessRunner == null
          ? Isolate.run(() => _check(root))
          : _check(root);
      return work.catchError((Object e, StackTrace trace) {
        _checks.remove(key);
        Error.throwWithStackTrace(e, trace);
      });
    });
  }

  static FileSystemEntityType _type(String path) {
    final type = FileSystemEntity.typeSync(path, followLinks: false);
    if (type == FileSystemEntityType.link) {
      throw FileSystemException('检测到重解析点，拒绝跨目录操作', path);
    }
    return type;
  }

  static void _requireDirectory(String path) {
    if (_type(path) != FileSystemEntityType.directory) {
      throw FileSystemException('Python 运行库不完整，缺少目录', path);
    }
  }

  static Directory _directory(String path) {
    if (_type(path) == FileSystemEntityType.notFound) {
      Directory(path).createSync();
    }
    _requireDirectory(path);
    return Directory(path);
  }

  static Future<void> _check(String root) async {
    final toolkit = p.join(root, 'toolkit');
    final dlls = p.join(toolkit, 'DLLs');
    final log = p.join(root, 'logs', 'python_runtime_guard.log');
    Directory? backup;
    final moved = <String>[];

    void record(String message) {
      _requireDirectory(root);
      _directory(p.dirname(log));
      _type(log);
      File(log).writeAsStringSync(
        '[${DateTime.now().toIso8601String()}] $message\n',
        mode: FileMode.append,
        flush: true,
      );
    }

    bool file(String name) =>
        _type(p.join(toolkit, name)) == FileSystemEntityType.file;

    try {
      _requireDirectory(root);
      _requireDirectory(toolkit);
      _type(p.join(toolkit, 'Lib'));
      final hasDlls = _type(dlls) == FileSystemEntityType.directory;
      if (!file('python.exe') || !file('python313.dll')) {
        throw const FormatException(
          'Python 运行库不完整，缺少 python.exe 或 python313.dll',
        );
      }
      final standard =
          hasDlls && file(r'DLLs\_asyncio.pyd') && file(r'Lib\os.py');
      // A development/legacy embedded interpreter legitimately needs its ZIP,
      // ._pth and root .pyd files. Never strip them out of such a layout.
      if (!standard &&
          (hasDlls ||
              !file('python313._pth') ||
              !file('python313.zip') ||
              !file('_asyncio.pyd'))) {
        throw const FormatException(
          'Python 运行库不完整，请检查 DLLs、Lib 和 _asyncio.pyd',
        );
      }

      if (standard) {
        final residues = _residues(toolkit, dlls);
        if (residues.isNotEmpty) {
          final temp = _directory(p.join(root, 'temp'));
          backup = temp.createTempSync('python-runtime-backup-');
          final target = _directory(p.join(backup.path, 'toolkit'));
          record('发现旧版运行库文件 ${residues.join('、')}，备份到 ${backup.path}');
          for (final name in residues) {
            final source = p.join(toolkit, name);
            final destination = p.join(target.path, name);
            if (_type(source) != FileSystemEntityType.file ||
                _type(destination) != FileSystemEntityType.notFound) {
              throw FileSystemException('备份时文件状态发生变化', source);
            }
            File(source).renameSync(destination);
            moved.add(name);
          }
        }
      }
      await _probe(toolkit, p.join(standard ? dlls : toolkit, '_asyncio.pyd'));
      if (moved.isNotEmpty) record('已隔离旧文件，事件循环验证通过。');
    } catch (error) {
      var rollback = '';
      if (backup != null) {
        final target = p.join(backup.path, 'toolkit');
        final failed = <String>[];
        for (final name in moved.reversed) {
          try {
            for (final path in [
              root,
              toolkit,
              p.dirname(backup.path),
              backup.path,
              target,
            ]) {
              _requireDirectory(path);
            }
            final saved = p.join(target, name);
            final original = p.join(toolkit, name);
            if (_type(original) != FileSystemEntityType.notFound ||
                _type(saved) != FileSystemEntityType.file) {
              throw FileSystemException('回滚目标已变化', original);
            }
            File(saved).renameSync(original);
          } catch (e) {
            failed.add('$name ($e)');
          }
        }
        if (failed.isEmpty) {
          if (moved.isNotEmpty) rollback = '旧文件已全部回滚。';
          try {
            Directory(target).deleteSync();
            backup.deleteSync();
          } on FileSystemException {
            // Only empty directories created by this run may be removed.
          }
        } else {
          rollback = '未恢复的文件保留在 ${backup.path}：${failed.join('、')}。';
        }
      }
      var detail = '详细日志：$log';
      try {
        record('检查失败：$error。$rollback');
      } on FileSystemException {
        detail = '无法写入 $log';
      }
      throw Exception(
        'Python 运行库启动检查失败：$error。$rollback'
        '请检查更新，或将完整安装包解压到新目录。$detail',
      );
    }
  }

  static List<String> _residues(String toolkit, String dlls) {
    final names = Directory(dlls)
        .listSync(followLinks: false)
        .whereType<File>()
        .map((f) => p.basename(f.path).toLowerCase())
        .toSet();
    const redirects = {
      'python._pth',
      'python313._pth',
      'python313.zip',
      'pyvenv.cfg',
    };
    final result = <String>[];
    for (final item in Directory(toolkit).listSync(followLinks: false)) {
      final name = p.basename(item.path);
      final key = name.toLowerCase();
      final shadow =
          (key.endsWith('.pyd') || key.endsWith('.dll')) &&
          key != 'python313.dll' &&
          key != 'python3.dll' &&
          names.contains(key);
      if (redirects.contains(key) || shadow) {
        if (_type(item.path) != FileSystemEntityType.file) {
          throw FileSystemException('旧运行库路径不是普通文件', item.path);
        }
        result.add(name);
      }
    }
    return result;
  }

  // Confirm the search path before importing any native asyncio code.
  // Config.load() alone succeeds even with the incompatible extension.
  static const _probeCode = r'''
import importlib.util, json, os, sys
def normalized(path):
    return os.path.normcase(os.path.realpath(path))
spec = importlib.util.find_spec("_asyncio")
if sys.version_info[:2] != (3, 13) or not spec or normalized(spec.origin) != normalized(sys.argv[1]):
    raise RuntimeError("Unexpected _asyncio location or Python version: " + str(spec))
import _asyncio, asyncio
asyncio.run(asyncio.sleep(0))
print("NERI_RUNTIME_PROBE:" + json.dumps(dict(
    executable=sys.executable, asyncioSource=_asyncio.__file__,
    version='%d.%d' % sys.version_info[:2], eventLoop=True)))
''';

  static Future<void> _probe(String toolkit, String expected) async {
    final exe = p.join(toolkit, 'python.exe');
    final args = [
      ...pythonIsolationArguments,
      '-B',
      '-c',
      _probeCode,
      expected,
    ];
    final result = await (debugProcessRunner ?? _run)(
      exe,
      args,
      workingDirectory: toolkit,
      environment: pythonProcessEnvironment(),
    );
    if (result.exitCode != 0) {
      final hex = result.exitCode
          .toUnsigned(32)
          .toRadixString(16)
          .padLeft(8, '0')
          .toUpperCase();
      final stderr = result.stderr.toString().trim();
      final tail = stderr.length > 250
          ? stderr.substring(stderr.length - 250)
          : stderr;
      throw FormatException('事件循环检查退出码 0x$hex $tail');
    }
    final line = const LineSplitter()
        .convert(result.stdout as String)
        .where((s) => s.startsWith(_prefix))
        .lastOrNull;
    if (line == null) throw const FormatException('运行库未返回检查结果');
    final data = jsonDecode(line.substring(_prefix.length));
    if (data is! Map ||
        data['eventLoop'] != true ||
        data['version'] != '3.13' ||
        !p.equals(data['executable'] as String, exe) ||
        !p.equals(data['asyncioSource'] as String, expected)) {
      throw const FormatException('解释器或 _asyncio 扩展来源与当前安装不一致');
    }
  }

  static Future<ProcessResult> _run(
    String exe,
    List<String> args, {
    required String workingDirectory,
    required Map<String, String> environment,
  }) async {
    final process = await Process.start(
      exe,
      args,
      workingDirectory: workingDirectory,
      environment: environment,
      includeParentEnvironment: false,
    );
    const decoder = Utf8Decoder(allowMalformed: true);
    final result = (
      process.exitCode,
      process.stdout.transform(decoder).join(),
      process.stderr.transform(decoder).join(),
    ).wait;
    try {
      final (code, out, err) = await result.timeout(_timeout);
      return ProcessResult(process.pid, code, out, err);
    } on TimeoutException {
      process.kill();
      await process.exitCode.timeout(
        const Duration(seconds: 2),
        onTimeout: () => -1,
      );
      throw const FormatException('运行库检查超时，请退出其他 Neri 进程后重试');
    }
  }
}
