import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/python_runtime_guard.dart';

const String _probePrefix = 'NERI_RUNTIME_PROBE:';

void main() {
  setUp(() {
    PythonRuntimeGuard.debugProcessRunner = null;
  });

  tearDown(() {
    PythonRuntimeGuard.debugProcessRunner = null;
  });

  test(
    'Windows self-heals standard-layout residues with isolated probe',
    () async {
      if (!Platform.isWindows) {
        return;
      }
      final root = _createTempRoot();
      _createStandardLayout(root);
      final toolkit = _directory(root, <String>['toolkit']);
      final dlls = _directory(root, <String>['toolkit', 'DLLs']);
      final lib = _directory(root, <String>['toolkit', 'Lib']);

      final pth = _writeFile(root, <String>[
        'toolkit',
        'python313._pth',
      ], 'zip\n');
      final zip = _writeFile(root, <String>['toolkit', 'python313.zip'], 'old');
      final rootAsyncio = _writeFile(root, <String>[
        'toolkit',
        '_asyncio.pyd',
      ], 'old-asyncio');
      final rootLibSsl = _writeFile(root, <String>[
        'toolkit',
        'libssl-3.dll',
      ], 'old-libssl');
      final rootLibCrypto = _writeFile(root, <String>[
        'toolkit',
        'libcrypto-3.dll',
      ], 'old-libcrypto');
      _writeFile(root, <String>['toolkit', 'DLLs', 'libssl-3.dll'], 'new');
      _writeFile(root, <String>['toolkit', 'DLLs', 'libcrypto-3.dll'], 'new');
      final optionalDll = _writeFile(root, <String>[
        'toolkit',
        'custom-optional.dll',
      ], 'optional');
      final optionalExtension = _writeFile(root, <String>[
        'toolkit',
        '_custom_optional.pyd',
      ], 'optional');
      final userFile = _writeFile(root, <String>[
        'toolkit',
        'notes.txt',
      ], 'user');
      final userModule = _writeFile(root, <String>[
        'toolkit',
        'Lib',
        'user_module.py',
      ], 'USER = True\n');

      late String capturedExecutable;
      late List<String> capturedArguments;
      late String capturedWorkingDirectory;
      late Map<String, String> capturedEnvironment;
      PythonRuntimeGuard.debugProcessRunner =
          (
            String executable,
            List<String> arguments, {
            required String workingDirectory,
            required Map<String, String> environment,
          }) async {
            capturedExecutable = executable;
            capturedArguments = List<String>.of(arguments);
            capturedWorkingDirectory = workingDirectory;
            capturedEnvironment = Map<String, String>.of(environment);
            return _successfulProbe(executable, arguments.last);
          };

      await PythonRuntimeGuard.ensureReady(root);

      expect(pth.existsSync(), isFalse);
      expect(zip.existsSync(), isFalse);
      expect(rootAsyncio.existsSync(), isFalse);
      expect(rootLibSsl.existsSync(), isFalse);
      expect(rootLibCrypto.existsSync(), isFalse);
      expect(
        File(
          [dlls.path, '_asyncio.pyd'].join(Platform.pathSeparator),
        ).existsSync(),
        isTrue,
      );
      expect(
        File(
          [dlls.path, 'libssl-3.dll'].join(Platform.pathSeparator),
        ).existsSync(),
        isTrue,
      );
      expect(
        File(
          [dlls.path, 'libcrypto-3.dll'].join(Platform.pathSeparator),
        ).existsSync(),
        isTrue,
      );
      expect(optionalDll.existsSync(), isTrue);
      expect(optionalExtension.existsSync(), isTrue);
      expect(userFile.readAsStringSync(), 'user');
      expect(userModule.readAsStringSync(), 'USER = True\n');
      expect(
        Directory(
          [lib.path, 'site-packages'].join(Platform.pathSeparator),
        ).existsSync(),
        isFalse,
      );

      expect(capturedExecutable, _path(toolkit, 'python.exe'));
      expect(capturedArguments.sublist(0, 4), <String>['-E', '-s', '-B', '-c']);
      expect(capturedArguments.length, 6);
      expect(capturedArguments.last, _path(dlls, '_asyncio.pyd'));
      expect(capturedArguments[4], contains('find_spec("_asyncio")'));
      expect(capturedArguments[4], contains('import _asyncio'));
      expect(capturedArguments[4], contains('asyncio.run(asyncio.sleep(0))'));
      expect(capturedWorkingDirectory, toolkit.path);
      expect(capturedEnvironment['PYTHONNOUSERSITE'], '1');
      expect(capturedEnvironment.containsKey('PYTHONPATH'), isFalse);
      expect(capturedEnvironment.containsKey('PYTHONHOME'), isFalse);

      final backupDirectory = _singleBackupDirectory(root);
      expect(backupDirectory, isNotNull);
      final backupToolkit = Directory(
        [backupDirectory!.path, 'toolkit'].join(Platform.pathSeparator),
      );
      for (final name in <String>[
        'python313._pth',
        'python313.zip',
        '_asyncio.pyd',
        'libssl-3.dll',
        'libcrypto-3.dll',
      ]) {
        expect(
          File(
            [backupToolkit.path, name].join(Platform.pathSeparator),
          ).existsSync(),
          isTrue,
          reason: name,
        );
      }

      final log = File(
        [
          root.path,
          'logs',
          'python_runtime_guard.log',
        ].join(Platform.pathSeparator),
      );
      expect(log.existsSync(), isTrue);
      final logText = log.readAsStringSync();
      expect(logText, contains('python313._pth'));
      expect(logText, contains(backupDirectory.path));
    },
  );

  test('concurrent calls share one probe and completed success', () async {
    if (!Platform.isWindows) {
      return;
    }
    final root = _createTempRoot();
    _createStandardLayout(root);

    var calls = 0;
    late String lastExecutable;
    late List<String> lastArguments;
    Completer<ProcessResult>? pending;
    PythonRuntimeGuard.debugProcessRunner =
        (
          String executable,
          List<String> arguments, {
          required String workingDirectory,
          required Map<String, String> environment,
        }) {
          calls++;
          lastExecutable = executable;
          lastArguments = List<String>.of(arguments);
          pending = Completer<ProcessResult>();
          return pending!.future;
        };

    final first = PythonRuntimeGuard.ensureReady(root);
    final second = PythonRuntimeGuard.ensureReady(root);
    expect(identical(first, second), isTrue);
    expect(calls, 1);

    pending!.complete(_successfulProbe(lastExecutable, lastArguments.last));
    await Future.wait<void>(<Future<void>>[first, second]);

    final third = PythonRuntimeGuard.ensureReady(root);
    expect(identical(first, third), isTrue);
    await third;
    expect(calls, 1);
  });

  test('probe failure rolls back, keeps a log, and permits retry', () async {
    if (!Platform.isWindows) {
      return;
    }
    final root = _createTempRoot();
    _createStandardLayout(root);
    final pth = _writeFile(root, <String>[
      'toolkit',
      'python313._pth',
    ], 'zip\n');
    final zip = _writeFile(root, <String>['toolkit', 'python313.zip'], 'old');
    final rootAsyncio = _writeFile(root, <String>[
      'toolkit',
      '_asyncio.pyd',
    ], 'old-asyncio');

    var calls = 0;
    PythonRuntimeGuard.debugProcessRunner =
        (
          String executable,
          List<String> arguments, {
          required String workingDirectory,
          required Map<String, String> environment,
        }) async {
          calls++;
          if (calls == 1) {
            return ProcessResult(0, 0xC0000005, '', 'probe crashed');
          }
          return _successfulProbe(executable, arguments.last);
        };

    Object? failure;
    try {
      await PythonRuntimeGuard.ensureReady(root);
    } catch (error) {
      failure = error;
    }
    expect(failure, isA<Exception>());
    expect(failure.toString(), contains('Python 运行库启动检查失败'));
    expect(failure.toString(), contains('0xC0000005'));
    expect(failure.toString(), contains('已全部回滚'));
    expect(failure.toString(), contains('请检查更新'));
    expect(pth.existsSync(), isTrue);
    expect(zip.existsSync(), isTrue);
    expect(rootAsyncio.existsSync(), isTrue);
    expect(_singleBackupDirectory(root), isNull);

    final log = File(
      [
        root.path,
        'logs',
        'python_runtime_guard.log',
      ].join(Platform.pathSeparator),
    );
    expect(log.existsSync(), isTrue);
    expect(log.readAsStringSync(), contains('0xC0000005'));
    expect(log.readAsStringSync(), contains('已全部回滚'));

    await PythonRuntimeGuard.ensureReady(root);
    expect(calls, 2);
    expect(pth.existsSync(), isFalse);
    expect(zip.existsSync(), isFalse);
    expect(rootAsyncio.existsSync(), isFalse);
    expect(_singleBackupDirectory(root), isNotNull);
  });

  test(
    'pure embedded layout is preserved and probes its local extension',
    () async {
      if (!Platform.isWindows) {
        return;
      }
      final root = _createTempRoot();
      final toolkit = _directory(root, <String>['toolkit']);
      _writeFile(root, <String>['toolkit', 'python.exe'], 'python');
      _writeFile(root, <String>['toolkit', 'python313.dll'], 'runtime');
      final pth = _writeFile(root, <String>[
        'toolkit',
        'python313._pth',
      ], 'zip\n');
      final zip = _writeFile(root, <String>[
        'toolkit',
        'python313.zip',
      ], 'stdlib');
      final rootAsyncio = _writeFile(root, <String>[
        'toolkit',
        '_asyncio.pyd',
      ], 'embedded-asyncio');

      late List<String> capturedArguments;
      PythonRuntimeGuard.debugProcessRunner =
          (
            String executable,
            List<String> arguments, {
            required String workingDirectory,
            required Map<String, String> environment,
          }) async {
            capturedArguments = List<String>.of(arguments);
            return _successfulProbe(executable, arguments.last);
          };

      await PythonRuntimeGuard.ensureReady(root);

      expect(pth.existsSync(), isTrue);
      expect(zip.existsSync(), isTrue);
      expect(rootAsyncio.existsSync(), isTrue);
      expect(capturedArguments.sublist(0, 4), <String>['-E', '-s', '-B', '-c']);
      expect(capturedArguments.last, _path(toolkit, '_asyncio.pyd'));
      expect(
        Directory(
          [root.path, 'temp'].join(Platform.pathSeparator),
        ).existsSync(),
        isFalse,
      );
    },
  );

  test('incomplete standard layout fails before probing', () async {
    if (!Platform.isWindows) {
      return;
    }
    final root = _createTempRoot();
    _writeFile(root, <String>['toolkit', 'python.exe'], 'python');
    _writeFile(root, <String>['toolkit', 'python313.dll'], 'runtime');
    var probeCalls = 0;
    PythonRuntimeGuard.debugProcessRunner =
        (
          String executable,
          List<String> arguments, {
          required String workingDirectory,
          required Map<String, String> environment,
        }) async {
          probeCalls++;
          return _successfulProbe(executable, arguments.last);
        };

    Object? failure;
    try {
      await PythonRuntimeGuard.ensureReady(root);
    } catch (error) {
      failure = error;
    }
    expect(failure, isA<Exception>());
    expect(failure.toString(), contains('不完整'));
    expect(failure.toString(), contains('请检查更新'));
    expect(probeCalls, 0);
  });

  test('reparse point in toolkit is rejected before probe or move', () async {
    if (!Platform.isWindows) {
      return;
    }
    final root = Directory.systemTemp.createTempSync(
      'neri-python-runtime-guard-link-',
    );
    final storage = Directory(
      [root.path, 'storage'].join(Platform.pathSeparator),
    )..createSync();
    final realToolkit = _createStandardLayoutAt(storage, <String>[
      'real-toolkit',
    ]);
    _writeFile(realToolkit, <String>['python313._pth'], 'zip\n');
    final linkedToolkitPath = [
      root.path,
      'toolkit',
    ].join(Platform.pathSeparator);
    addTearDown(() {
      if (FileSystemEntity.isLinkSync(linkedToolkitPath)) {
        try {
          Link(linkedToolkitPath).deleteSync();
        } catch (_) {}
      }
      if (FileSystemEntity.isLinkSync(linkedToolkitPath)) {
        try {
          Directory(linkedToolkitPath).deleteSync(recursive: true);
        } catch (_) {}
      }
      if (root.existsSync()) {
        root.deleteSync(recursive: true);
      }
    });

    final junction = Process.runSync('cmd.exe', <String>[
      '/d',
      '/c',
      'mklink',
      '/J',
      linkedToolkitPath,
      realToolkit.path,
    ], runInShell: false);
    if (junction.exitCode != 0) {
      return;
    }

    var probeCalls = 0;
    PythonRuntimeGuard.debugProcessRunner =
        (
          String executable,
          List<String> arguments, {
          required String workingDirectory,
          required Map<String, String> environment,
        }) async {
          probeCalls++;
          return _successfulProbe(executable, arguments.last);
        };

    Object? failure;
    try {
      await PythonRuntimeGuard.ensureReady(root);
    } catch (error) {
      failure = error;
    }
    expect(failure, isA<Exception>());
    expect(failure.toString(), contains('重解析点'));
    expect(failure.toString(), contains('请检查更新'));
    expect(probeCalls, 0);
    expect(
      File(
        [realToolkit.path, 'python313._pth'].join(Platform.pathSeparator),
      ).existsSync(),
      isTrue,
    );
  });
}

Directory _createTempRoot() {
  final root = Directory.systemTemp.createTempSync(
    'neri-python-runtime-guard-',
  );
  addTearDown(() {
    if (root.existsSync()) {
      root.deleteSync(recursive: true);
    }
  });
  return root;
}

void _createStandardLayout(Directory root) {
  _createStandardLayoutAt(root, <String>['toolkit']);
}

Directory _createStandardLayoutAt(Directory root, List<String> segments) {
  _writeFile(root, <String>[...segments, 'python.exe'], 'python');
  _writeFile(root, <String>[...segments, 'python313.dll'], 'runtime');
  _writeFile(root, <String>[
    ...segments,
    'DLLs',
    '_asyncio.pyd',
  ], 'standard-asyncio');
  _writeFile(root, <String>[...segments, 'Lib', 'os.py'], '# os\n');
  return _directory(root, segments);
}

Directory _directory(Directory root, List<String> segments) {
  final directory = Directory(
    <String>[root.path, ...segments].join(Platform.pathSeparator),
  );
  directory.createSync(recursive: true);
  return directory;
}

File _writeFile(Directory root, List<String> segments, String content) {
  final file = File(
    <String>[root.path, ...segments].join(Platform.pathSeparator),
  );
  file.parent.createSync(recursive: true);
  file.writeAsStringSync(content, flush: true);
  return file;
}

String _path(Directory directory, String name) {
  return [directory.path, name].join(Platform.pathSeparator);
}

Directory? _singleBackupDirectory(Directory root) {
  final temp = Directory([root.path, 'temp'].join(Platform.pathSeparator));
  if (!temp.existsSync()) {
    return null;
  }
  final backups = temp
      .listSync(followLinks: false)
      .whereType<Directory>()
      .where(
        (entry) => entry.uri.pathSegments
            .where((part) => part.isNotEmpty)
            .last
            .startsWith('python-runtime-backup-'),
      )
      .toList();
  return backups.length == 1 ? backups.single : null;
}

ProcessResult _successfulProbe(String executable, String asyncioSource) {
  final payload = jsonEncode(<String, Object?>{
    'executable': executable,
    'asyncioSource': asyncioSource,
    'version': '3.13',
    'eventLoop': true,
  });
  return ProcessResult(0, 0, '$_probePrefix$payload\n', '');
}
