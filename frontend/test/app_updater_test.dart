import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:neri_flutter/src/app_updater.dart';

Future<void> _deleteDirectoryWhenReleased(Directory directory) async {
  final deadline = DateTime.now().add(const Duration(seconds: 5));
  while (await directory.exists()) {
    try {
      await directory.delete(recursive: true);
      return;
    } on FileSystemException {
      if (!DateTime.now().isBefore(deadline)) rethrow;
      await Future<void>.delayed(const Duration(milliseconds: 100));
    }
  }
}

Future<void> _writeTextFile(String path, String contents) async {
  final file = File(path);
  await file.parent.create(recursive: true);
  await file.writeAsString(contents);
}

Future<({int exitCode, String log})> _runWindowsUpdaterFixture({
  required Directory root,
  required Directory payloadDirectory,
  required Directory updateDirectory,
  required Directory installDirectory,
  bool usePreparedArchive = false,
}) async {
  await updateDirectory.create(recursive: true);
  await installDirectory.create(recursive: true);
  final archive = File('${updateDirectory.path}\\Neri-test.zip');
  if (!usePreparedArchive) {
    final zipResult = await Process.run('powershell.exe', <String>[
      '-NoLogo',
      '-NoProfile',
      '-NonInteractive',
      '-Command',
      r'''& { param([string]$Source, [string]$Destination) Compress-Archive -Path (Join-Path $Source '*') -DestinationPath $Destination -Force }''',
      payloadDirectory.path,
      archive.path,
    ]).timeout(const Duration(seconds: 30));
    expect(zipResult.exitCode, 0, reason: zipResult.stderr.toString());
  }

  final updater = AppUpdater();
  Process? blocker;
  Process? installer;
  var blockerExited = false;
  var installerExited = false;
  try {
    blocker = await Process.start('powershell.exe', const <String>[
      '-NoLogo',
      '-NoProfile',
      '-NonInteractive',
      '-Command',
      'Start-Sleep -Seconds 30',
    ]);
    final release = AppUpdateRelease(
      tag: 'v99.0.0-component-test',
      name: 'component test',
      notes: '',
      pageUri: Uri.parse('https://example.test/release'),
      prerelease: true,
      asset: AppUpdateAsset(
        name: archive.uri.pathSegments.last,
        downloadUri: Uri.parse('https://example.test/Neri-test.zip'),
        sizeBytes: await archive.length(),
      ),
    );
    installer = await updater.launchInstaller(
      update: DownloadedAppUpdate(
        release: release,
        archive: archive,
        updateDirectory: updateDirectory,
      ),
      installDirectory: installDirectory,
      restartExecutable: File('${root.path}\\missing.exe'),
      parentProcessId: blocker.pid,
      showFailureDialog: false,
    );
    blocker.kill();
    await blocker.exitCode.timeout(const Duration(seconds: 10));
    blockerExited = true;

    final logFile = File('${installDirectory.path}\\logs\\update.log');
    final exitCode = await installer.exitCode.timeout(
      const Duration(seconds: 60),
      onTimeout: () async => throw TimeoutException(
        'Updater did not exit. Log:\n${await logFile.readAsString()}',
      ),
    );
    installerExited = true;
    return (exitCode: exitCode, log: await logFile.readAsString());
  } finally {
    if (blocker != null && !blockerExited) {
      blocker.kill();
      await blocker.exitCode;
    }
    if (installer != null && !installerExited) {
      installer.kill();
      await installer.exitCode;
    }
    updater.close();
  }
}

void main() {
  test('read recovery update preferences without a running API', () async {
    final root = await Directory.systemTemp.createTemp('neri-update-settings-');
    addTearDown(() => _deleteDirectoryWhenReleased(root));
    final file = File.fromUri(root.uri.resolve('temp/settings.json'));
    expect(await readRecoveryUpdateSettings(root), (
      channel: 'Preview',
      source: 'auto',
    ));
    await _writeTextFile(
      file.path,
      '{"update_channel":"Release","update_source":"domestic"}',
    );
    expect(await readRecoveryUpdateSettings(root), (
      channel: 'Release',
      source: 'domestic',
    ));
    await file.writeAsString('broken');
    expect(await readRecoveryUpdateSettings(root), (
      channel: 'Preview',
      source: 'auto',
    ));
  });

  for (final scenario in [
    'success',
    'probe failure',
    'optional failure',
    'copy failure',
  ]) {
    test(
      'complete CPython swap with optional components: $scenario',
      () async {
        final root = await Directory.systemTemp.createTemp(
          'neri-full-runtime-',
        );
        addTearDown(() => _deleteDirectoryWhenReleased(root));
        final update = await Directory.fromUri(
          root.uri.resolve('update/'),
        ).create();
        final install = await Directory.fromUri(
          root.uri.resolve('原 安装/'),
        ).create();
        File live(String name) => File.fromUri(install.uri.resolve(name));
        final old = {
          'toolkit/python.exe': 'broken',
          'toolkit/python313._pth': 'python313.zip',
          'toolkit/python313.zip': 'old',
          'toolkit/_asyncio.pyd': 'old',
          'toolkit/Lib/dead.py': 'stale',
          'toolkit/DLLs/dead.pyd': 'stale',
          'toolkit/Lib/site-packages/scipy/stale.pyd': 'old',
          'toolkit/Lib/site-packages/scipy-1.0.dist-info/METADATA': 'old',
          'toolkit/Lib/site-packages/scipy.libs/dead.dll': 'old',
          'toolkit/Lib/site-packages/uvicorn/__init__.py': 'old',
        };
        final keep = {
          'toolkit/Lib/site-packages/torch/lib/c10.dll': 'torch',
          'toolkit/Lib/site-packages/torch/__init__.py':
              scenario == 'optional failure'
              ? 'raise RuntimeError("incompatible_torch")'
              : '# working',
          'toolkit/Lib/site-packages/torch-2.0+cpu.dist-info/METADATA':
              'metadata',
          'toolkit/Lib/site-packages/ultralytics/__init__.py': '# yolo',
          'toolkit/Lib/site-packages/extra.pth': '# installed hook',
          'toolkit/Lib/site-packages/user_pkg.egg-link': 'custom',
          'toolkit/Lib/site-packages/sitecustomize.py': '# user setting',
          'toolkit/Lib/site-packages/functorch/__init__.py': 'extras',
          'toolkit/Lib/site-packages/google/cloud/__init__.py': 'namespace',
          'toolkit/share/man/man1/extra.1': 'optional doc',
          'toolkit/Scripts/torchrun.exe': 'script',
          'toolkit/video_trt/sample.engine': 'video',
          'toolkit/dinov3_trt/engine-info.json': 'custom',
          'temp/settings.json': 'original',
          'logs/crash.log': 'old log',
          'res/model/custom.pt': 'custom model',
          'res/model/detect/user/my.pt': 'user detector',
          'res/model/cls/sync/my.bin': 'synced model',
          'res/model/DINOv3/custom.bin': 'downloaded assets',
          'repair-backups/keep.txt': 'backup',
          'temp/job_state.sqlite3': 'jobs',
        };
        for (final entry in {...old, ...keep}.entries) {
          await _writeTextFile(live(entry.key).path, entry.value);
        }
        await _writeTextFile(live('marker.txt').path, 'previous');
        if (scenario == 'copy failure') {
          await Directory(live('zzz.txt').path).create();
        }
        // Use the CI interpreter and a minimal stdlib. Only third-party imports
        // are stubbed. The installer must actually create a Windows event loop.
        final zip = await Process.run('python', [
          '-I',
          '-S',
          '-B',
          '-c',
          r'''
import sys, zipfile, pathlib
base = pathlib.Path(sys.base_prefix)
assert sys.version_info[:2] == (3,13)
with zipfile.ZipFile(sys.argv[1], 'w', zipfile.ZIP_DEFLATED) as z:
    for name in ['python.exe','python313.dll','python3.dll','vcruntime140.dll','vcruntime140_1.dll']:
        if (base/name).exists(): z.write(base/name,'Neri/toolkit/'+name)
    for f in (base/'DLLs').iterdir():
        if f.suffix.lower() in {'.dll','.pyd'}: z.write(f,'Neri/toolkit/DLLs/'+f.name)
    for f in (base/'Lib').iterdir():
        if f.is_file() and f.suffix=='.py' or f.name in ('asyncio','encodings','collections','importlib','re','pathlib','concurrent','logging','urllib','json','xml','unittest'):
            for src in ([f] if f.is_file() else f.rglob('*.py')):
                z.write(src, 'Neri/toolkit/'+src.relative_to(base).as_posix())
    for name, data in {'uvicorn/__init__.py':'# incoming','fastapi/__init__.py':'',
                       'scipy/__init__.py':'','scipy/sparse/__init__.py':'',
                       'scipy/sparse/linalg.py':'','scipy-2.0.dist-info/METADATA':'new',
                       'sklearn/__init__.py':'','sklearn/cluster.py': 'raise RuntimeError("probe")' if sys.argv[2]=='true' else 'HDBSCAN = 1'}.items():
        z.writestr('Neri/toolkit/Lib/site-packages/'+name,data)
    z.writestr('Neri/temp/settings.json','unwanted')
    z.writestr('Neri/logs/crash.log','unwanted')
    z.writestr('Neri/marker.txt','updated')
    z.writestr('Neri/toolkit/Lib/site-packages/google/protobuf/__init__.py','incoming')
    z.writestr('Neri/toolkit/share/man/man1/bundled.1','bundled')
    z.writestr('Neri/res/model/detect/user/my.pt','unwanted')
    z.writestr('Neri/res/model/cls/sync/my.bin','unwanted')
    z.writestr('Neri/res/model/DINOv3/custom.bin','unwanted')
    z.writestr('Neri/res/model/detect/bundled/detector.tflite','bundled')
    z.writestr('Neri/repair-backups/keep.txt','unwanted')
    z.writestr('Neri/zzz.txt','extra')
''',
          File.fromUri(update.uri.resolve('Neri-test.zip')).path,
          (scenario == 'probe failure').toString(),
        ]);
        expect(zip.exitCode, 0, reason: zip.stderr.toString());
        final result = await _runWindowsUpdaterFixture(
          root: root,
          payloadDirectory: root,
          updateDirectory: update,
          installDirectory: install,
          usePreparedArchive: true,
        );
        expect(
          result.exitCode,
          scenario == 'success' ? 0 : 1,
          reason: result.log,
        );
        expect(result.log, contains('已整体切换'), reason: result.log);
        for (final entry in keep.entries) {
          expect(await live(entry.key).readAsString(), entry.value);
        }
        final detector = live('res/model/detect/bundled/detector.tflite');
        if (scenario != 'success') {
          expect(result.log, contains('故障恢复完成'));
          if (scenario == 'copy failure') {
            expect(result.log, contains('Python 运行库验证通过'));
          }
          if (scenario == 'optional failure') {
            expect(result.log, contains('incompatible_torch'));
          }
          for (final entry in old.entries) {
            expect(await live(entry.key).readAsString(), entry.value);
          }
          expect(await live('marker.txt').readAsString(), 'previous');
          expect(detector.existsSync(), isFalse);
        } else {
          expect(await detector.readAsString(), 'bundled');
          expect(result.log, contains('Python 运行库验证通过'));
          for (final name in old.keys.where(
            (name) =>
                name != 'toolkit/python.exe' &&
                !name.endsWith('uvicorn/__init__.py'),
          )) {
            expect(live(name).existsSync(), isFalse, reason: name);
          }
          expect(
            await live(
              'toolkit/Lib/site-packages/uvicorn/__init__.py',
            ).readAsString(),
            '# incoming',
          );
          expect(await live('marker.txt').readAsString(), 'updated');
        }
        expect(
          install.listSync().where((f) => f.path.contains('.neri-')),
          isEmpty,
        );
      },
      skip: !Platform.isWindows,
      timeout: const Timeout(Duration(minutes: 2)),
    );
  }
  group('compareNeriVersions', () {
    test('orders stable and preview releases', () {
      expect(compareNeriVersions('3.0.5', '3.0.5-alpha10'), greaterThan(0));
      expect(
        compareNeriVersions('3.0.5-alpha10', '3.0.5-alpha2'),
        greaterThan(0),
      );
    });

    test('ignores display build codes', () {
      expect(compareNeriVersions('3.0.5-alpha2(b5f6a6)', 'v3.0.5-alpha2'), 0);
      expect(compareNeriVersions('v3.0.4-release(dfc280)', '3.0.4'), 0);
    });

    test('compares numeric release components before prerelease labels', () {
      expect(compareNeriVersions('3.1.0-alpha1', '3.0.9'), greaterThan(0));
      expect(compareNeriVersions('3.0.6', '3.0.10'), lessThan(0));
    });
  });

  group('mainland China update channel', () {
    test('loads the validated download URL from channels.json', () async {
      if (!Platform.isWindows) return;

      final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      final requestedPaths = <String>[];
      final subscription = server.listen((request) async {
        requestedPaths.add(request.uri.path);
        request.response
          ..statusCode = HttpStatus.ok
          ..headers.contentType = ContentType.json
          ..write(
            jsonEncode(
              request.uri.path == '/channels.json'
                  ? <String, dynamic>{
                      'release': <String, dynamic>{
                        'tag': 'v3.0.4-release(dfc280)',
                        'files': <String, dynamic>{
                          'Neri_v3.0.4_release_x64_lite.zip': <String, dynamic>{
                            'url':
                                'https://download.myneri.top/releases/release/id/Neri_v3.0.4_release_x64_lite.zip',
                            'size': 12345,
                            'sha256':
                                'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
                          },
                        },
                      },
                      'preview': <String, dynamic>{
                        'tag': 'v3.0.5-beta7(58b040)',
                        'files': <String, dynamic>{
                          'Neri_v3.0.5_beta7_x64_lite.zip': <String, dynamic>{
                            'url':
                                'https://download.myneri.top/releases/preview/id/Neri_v3.0.5_beta7_x64_lite.zip',
                            'size': 54321,
                            'sha256':
                                'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
                          },
                        },
                      },
                    }
                  : <String, dynamic>{
                      'tag_name': request.uri.path.startsWith('/preview/')
                          ? 'v3.0.5-beta7(58b040)'
                          : 'v3.0.4-release(dfc280)',
                      'name': request.uri.path.startsWith('/preview/')
                          ? 'Neri 3.0.5 beta7'
                          : 'Neri 3.0.4',
                      'body': request.uri.path.startsWith('/preview/')
                          ? '国内预览版更新说明'
                          : '国内稳定版更新说明',
                      'html_url':
                          'https://github.com/wakin721/Neri/releases/tag/v3.0.4-release',
                      'prerelease': request.uri.path.startsWith('/preview/'),
                    },
            ),
          );
        await request.response.close();
      });
      final serverRoot = 'http://${server.address.address}:${server.port}';
      final updater = AppUpdater(
        channelsUri: Uri.parse('$serverRoot/channels.json'),
        mainlandReleaseUri: Uri.parse('$serverRoot/latest/release.json'),
        mainlandPreviewReleaseUri: Uri.parse(
          '$serverRoot/preview/release.json',
        ),
      );

      try {
        final release = await updater.checkForUpdate(
          currentVersion: '3.0.3',
          channel: 'Release',
          useMainlandChinaSource: true,
        );

        expect(release, isNotNull);
        expect(release!.tag, 'v3.0.4-release(dfc280)');
        expect(
          release.asset.downloadUri.toString(),
          'https://download.myneri.top/releases/release/id/Neri_v3.0.4_release_x64_lite.zip',
        );
        expect(release.asset.sizeBytes, 12345);
        expect(
          release.asset.sha256,
          'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
        );
        expect(release.notes, '国内稳定版更新说明');
        final preview = await updater.checkForUpdate(
          currentVersion: '3.0.4',
          channel: 'Preview',
          useMainlandChinaSource: true,
        );
        expect(preview, isNotNull);
        expect(preview!.tag, 'v3.0.5-beta7(58b040)');
        expect(preview.notes, '国内预览版更新说明');
        expect(
          preview.asset.downloadUri.toString(),
          'https://download.myneri.top/releases/preview/id/Neri_v3.0.5_beta7_x64_lite.zip',
        );
        expect(requestedPaths, <String>[
          '/channels.json',
          '/latest/release.json',
          '/channels.json',
          '/preview/release.json',
        ]);
      } finally {
        updater.close();
        await subscription.cancel();
        await server.close(force: true);
      }
    });
  });

  group('resumable update downloads', () {
    test(
      'resumes a partial file and verifies SHA-256 without PowerShell',
      () async {
        final payload = List<int>.generate(32 * 1024, (index) => index % 251);
        final cutoff = 7000;
        final ranges = <String?>[];
        var requestCount = 0;
        final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
        final subscription = server.listen((request) async {
          requestCount++;
          ranges.add(request.headers.value(HttpHeaders.rangeHeader));
          final response = request.response;
          if (requestCount == 1) {
            response.contentLength = payload.length;
            final socket = await response.detachSocket();
            socket.add(payload.sublist(0, cutoff));
            await socket.flush();
            await socket.close();
            return;
          }

          final range = request.headers.value(HttpHeaders.rangeHeader);
          final start = int.parse(
            RegExp(r'^bytes=(\d+)-$').firstMatch(range!)!.group(1)!,
          );
          response.statusCode = HttpStatus.partialContent;
          response.headers.set(
            HttpHeaders.contentRangeHeader,
            'bytes $start-${payload.length - 1}/${payload.length}',
          );
          response.contentLength = payload.length - start;
          response.add(payload.sublist(start));
          await response.close();
        });
        final updater = AppUpdater();
        final uniqueTag =
            'v99.0.0-resume-${DateTime.now().microsecondsSinceEpoch}';
        final release = AppUpdateRelease(
          tag: uniqueTag,
          name: uniqueTag,
          notes: '',
          pageUri: Uri.parse('https://example.test/$uniqueTag'),
          prerelease: true,
          asset: AppUpdateAsset(
            name: 'Neri-test.zip',
            downloadUri: Uri.parse(
              'http://${server.address.address}:${server.port}/Neri-test.zip',
            ),
            sizeBytes: payload.length,
            sha256: sha256.convert(payload).toString(),
          ),
        );
        DownloadedAppUpdate? downloaded;

        try {
          await expectLater(
            updater.downloadUpdate(release),
            throwsA(isA<HttpException>()),
          );

          final progress = <UpdateDownloadProgress>[];
          downloaded = await updater.downloadUpdate(
            release,
            onProgress: progress.add,
          );

          expect(await downloaded.archive.readAsBytes(), payload);
          expect(requestCount, 2);
          expect(ranges, <String?>[null, 'bytes=$cutoff-']);
          expect(progress.any((item) => item.receivedBytes == cutoff), isTrue);

          final reused = await updater.downloadUpdate(release);
          expect(reused.archive.path, downloaded.archive.path);
          expect(requestCount, 2, reason: '完整更新包应直接复用，不应重新请求');
        } finally {
          updater.close();
          await subscription.cancel();
          await server.close(force: true);
          final updateDirectory = downloaded?.updateDirectory;
          if (updateDirectory != null && await updateDirectory.exists()) {
            await updateDirectory.delete(recursive: true);
          }
        }
      },
    );
  });

  for (final corruptArchive in [false, true]) {
    test(
      corruptArchive
          ? 'corrupt ZIP exits with failure and preserves installation without a modal dialog'
          : 'starts and completes the Windows updater when SHA-256 is absent',
      () async {
        if (!Platform.isWindows) return;

        final root = await Directory.systemTemp.createTemp(
          'neri-updater-test-',
        );
        final payloadDirectory = Directory('${root.path}\\payload');
        final updateDirectory = Directory('${root.path}\\update');
        final installDirectory = Directory('${root.path}\\install');
        final marker = File('${payloadDirectory.path}\\updated.txt');
        final archive = File('${updateDirectory.path}\\Neri-test.zip');
        final updater = AppUpdater();
        Process? blocker;
        Process? installer;
        var installerExited = false;

        try {
          await payloadDirectory.create(recursive: true);
          await updateDirectory.create(recursive: true);
          await installDirectory.create(recursive: true);
          await marker.writeAsString('updated');
          final installedMarker = File('${installDirectory.path}\\updated.txt');
          await installedMarker.writeAsString('original');
          if (corruptArchive) {
            await archive.writeAsString(
              'invalid ZIP for failure-path verification',
            );
          } else {
            final zipResult = await Process.run('powershell.exe', <String>[
              '-NoLogo',
              '-NoProfile',
              '-NonInteractive',
              '-Command',
              r'''& { param([string]$Source, [string]$Destination) Compress-Archive -Path (Join-Path $Source '*') -DestinationPath $Destination -Force }''',
              payloadDirectory.path,
              archive.path,
            ]).timeout(const Duration(seconds: 30));
            expect(zipResult.exitCode, 0, reason: zipResult.stderr.toString());
          }

          blocker = await Process.start('powershell.exe', const <String>[
            '-NoLogo',
            '-NoProfile',
            '-NonInteractive',
            '-Command',
            'Start-Sleep -Seconds 30',
          ]);
          final asset = AppUpdateAsset(
            name: archive.uri.pathSegments.last,
            downloadUri: Uri.parse('https://example.test/Neri-test.zip'),
            sizeBytes: await archive.length(),
          );
          final release = AppUpdateRelease(
            tag: 'v99.0.0-installer-test',
            name: 'installer test',
            notes: '',
            pageUri: Uri.parse('https://example.test/release'),
            prerelease: true,
            asset: asset,
          );

          installer = await updater.launchInstaller(
            update: DownloadedAppUpdate(
              release: release,
              archive: archive,
              updateDirectory: updateDirectory,
            ),
            installDirectory: installDirectory,
            restartExecutable: File('${root.path}\\missing.exe'),
            parentProcessId: blocker.pid,
            showFailureDialog: false,
          );
          blocker.kill();
          await blocker.exitCode.timeout(const Duration(seconds: 10));
          final logFile = File('${installDirectory.path}\\logs\\update.log');
          final exitCode = await installer.exitCode.timeout(
            const Duration(seconds: 60),
            onTimeout: () async => throw TimeoutException(
              'Updater did not exit. Log:\n${await logFile.readAsString()}',
            ),
          );
          installerExited = true;
          final log = await logFile.readAsString();
          expect(exitCode, corruptArchive ? 1 : 0, reason: log);
          if (corruptArchive) {
            expect(await installedMarker.readAsString(), 'original');
            expect(log, contains('更新失败'));
            return;
          }
          expect(log, contains('重新启动的程序不存在'));

          final deadline = DateTime.now().add(const Duration(seconds: 10));
          String? installedContents;
          while (true) {
            try {
              // Copy-Item can create the file before releasing its write handle.
              // Wait for readable, complete contents rather than existence alone.
              installedContents = await installedMarker.readAsString();
              if (installedContents == 'updated') break;
            } on FileSystemException {
              if (!DateTime.now().isBefore(deadline)) rethrow;
            }
            if (!DateTime.now().isBefore(deadline)) break;
            await Future<void>.delayed(const Duration(milliseconds: 100));
          }
          expect(installedContents, 'updated');
        } finally {
          blocker?.kill();
          if (blocker != null) await blocker.exitCode;
          if (installer != null && !installerExited) {
            installer.kill();
            await installer.exitCode;
          }
          updater.close();
          await _deleteDirectoryWhenReleased(root);
        }
      },
      tags: const ['windows-integration'],
      timeout: const Timeout(Duration(minutes: 2)),
    );
  }

  group('Windows bundled Python component replacement', () {
    test(
      'replaces complete scipy and sklearn bundles without touching user components',
      () async {
        if (!Platform.isWindows) return;

        final root = await Directory.systemTemp.createTemp(
          'neri-updater-components-',
        );
        final payloadDirectory = Directory('${root.path}\\payload');
        final updateDirectory = Directory('${root.path}\\update');
        final installDirectory = Directory('${root.path}\\install');
        final payloadPackages =
            '${payloadDirectory.path}\\toolkit\\Lib\\site-packages';
        final installPackages =
            '${installDirectory.path}\\toolkit\\Lib\\site-packages';

        try {
          await _writeTextFile(
            '${payloadDirectory.path}\\marker.txt',
            'update',
          );
          await _writeTextFile(
            '$payloadPackages\\scipy\\sparse\\linalg\\_propack\\__init__.py',
            'new-propack',
          );
          await _writeTextFile(
            '$payloadPackages\\scipy.libs\\new_scipy.dll',
            'new-scipy-lib',
          );
          await _writeTextFile(
            '$payloadPackages\\scipy-1.16.3.dist-info\\METADATA',
            'new-scipy-metadata',
          );
          await _writeTextFile(
            '$payloadPackages\\sklearn\\cluster\\__init__.py',
            'new-sklearn',
          );
          await _writeTextFile(
            '$payloadPackages\\sklearn\\.libs\\new_runtime.dll',
            'new-sklearn-runtime',
          );
          await _writeTextFile(
            '$payloadPackages\\scikit_learn.libs\\new_bundle.dll',
            'new-sklearn-bundle',
          );
          await _writeTextFile(
            '$payloadPackages\\scikit_learn-1.9.0.dist-info\\METADATA',
            'new-sklearn-metadata',
          );

          await _writeTextFile(
            '$installPackages\\scipy\\sparse\\linalg\\_propack.cp313-win_amd64.pyd',
            'old-mixed-propack',
          );
          await _writeTextFile(
            '$installPackages\\scipy.libs\\old_scipy.dll',
            'old-scipy-lib',
          );
          await _writeTextFile(
            '$installPackages\\scipy-1.18.1.dist-info\\METADATA',
            'old-scipy-metadata',
          );
          await _writeTextFile(
            '$installPackages\\sklearn\\old_mixed.py',
            'old-sklearn',
          );
          await _writeTextFile(
            '$installPackages\\sklearn\\.libs\\old_runtime.dll',
            'old-sklearn-runtime',
          );
          await _writeTextFile(
            '$installPackages\\sklearn.libs\\old_bundle.dll',
            'old-sklearn-bundle',
          );
          await _writeTextFile(
            '$installPackages\\scikit_learn-1.8.0.dist-info\\METADATA',
            'old-sklearn-metadata',
          );
          await _writeTextFile(
            '$installPackages\\user_pkg\\custom.py',
            'user-component',
          );
          await _writeTextFile(
            '$installPackages\\sitecustomize.py',
            'user-sitecustomize',
          );

          final result = await _runWindowsUpdaterFixture(
            root: root,
            payloadDirectory: payloadDirectory,
            updateDirectory: updateDirectory,
            installDirectory: installDirectory,
          );

          expect(result.exitCode, 0, reason: result.log);
          expect(result.log, contains('检测到完整随包组件：scipy'));
          expect(result.log, contains('检测到完整随包组件：sklearn'));
          expect(
            await File(
              '$installPackages\\scipy\\sparse\\linalg\\_propack\\__init__.py',
            ).exists(),
            isTrue,
          );
          expect(
            await File(
              '$installPackages\\scipy\\sparse\\linalg\\_propack.cp313-win_amd64.pyd',
            ).exists(),
            isFalse,
          );
          expect(
            await File('$installPackages\\scipy.libs\\new_scipy.dll').exists(),
            isTrue,
          );
          expect(
            await File('$installPackages\\scipy.libs\\old_scipy.dll').exists(),
            isFalse,
          );
          expect(
            await File(
              '$installPackages\\scipy-1.16.3.dist-info\\METADATA',
            ).exists(),
            isTrue,
          );
          expect(
            await File(
              '$installPackages\\scipy-1.18.1.dist-info\\METADATA',
            ).exists(),
            isFalse,
          );
          expect(
            await File(
              '$installPackages\\sklearn\\cluster\\__init__.py',
            ).exists(),
            isTrue,
          );
          expect(
            await File('$installPackages\\sklearn\\old_mixed.py').exists(),
            isFalse,
          );
          expect(
            await File(
              '$installPackages\\sklearn\\.libs\\new_runtime.dll',
            ).exists(),
            isTrue,
          );
          expect(
            await File(
              '$installPackages\\scikit_learn.libs\\new_bundle.dll',
            ).exists(),
            isTrue,
          );
          expect(
            await File(
              '$installPackages\\sklearn.libs\\old_bundle.dll',
            ).exists(),
            isFalse,
          );
          expect(
            await File(
              '$installPackages\\scikit_learn-1.9.0.dist-info\\METADATA',
            ).exists(),
            isTrue,
          );
          expect(
            await File(
              '$installPackages\\scikit_learn-1.8.0.dist-info\\METADATA',
            ).exists(),
            isFalse,
          );
          expect(
            await File('$installPackages\\user_pkg\\custom.py').readAsString(),
            'user-component',
          );
          expect(
            await File('$installPackages\\sitecustomize.py').readAsString(),
            'user-sitecustomize',
          );
        } finally {
          await _deleteDirectoryWhenReleased(root);
        }
      },
      tags: const ['windows-integration'],
      timeout: const Timeout(Duration(minutes: 2)),
    );

    test(
      'merges partial dependency updates without replacing components or running the probe',
      () async {
        if (!Platform.isWindows) return;

        final root = await Directory.systemTemp.createTemp(
          'neri-updater-partial-',
        );
        final payloadDirectory = Directory('${root.path}\\payload');
        final updateDirectory = Directory('${root.path}\\update');
        final installDirectory = Directory('${root.path}\\install');
        final payloadPackages =
            '${payloadDirectory.path}\\toolkit\\Lib\\site-packages';
        final installPackages =
            '${installDirectory.path}\\toolkit\\Lib\\site-packages';

        try {
          await _writeTextFile(
            '${payloadDirectory.path}\\marker.txt',
            'update',
          );
          await _writeTextFile(
            '$payloadPackages\\scipy\\patched_component.py',
            'patched',
          );
          await _writeTextFile(
            '$installPackages\\scipy\\legacy_component.py',
            'legacy',
          );
          await _writeTextFile(
            '$installPackages\\scipy-1.18.1.dist-info\\METADATA',
            'legacy-metadata',
          );
          await _writeTextFile(
            '$installPackages\\user_pkg\\custom.py',
            'user-component',
          );
          await _writeTextFile(
            '${installDirectory.path}\\toolkit\\python.exe',
            'not-an-executable',
          );

          final result = await _runWindowsUpdaterFixture(
            root: root,
            payloadDirectory: payloadDirectory,
            updateDirectory: updateDirectory,
            installDirectory: installDirectory,
          );

          expect(result.exitCode, 0, reason: result.log);
          expect(result.log, isNot(contains('正在验证')));
          expect(
            await File(
              '$installPackages\\scipy\\patched_component.py',
            ).exists(),
            isTrue,
          );
          expect(
            await File('$installPackages\\scipy\\legacy_component.py').exists(),
            isTrue,
          );
          expect(
            await File(
              '$installPackages\\scipy-1.18.1.dist-info\\METADATA',
            ).exists(),
            isTrue,
          );
          expect(
            await File('$installPackages\\user_pkg\\custom.py').readAsString(),
            'user-component',
          );
        } finally {
          await _deleteDirectoryWhenReleased(root);
        }
      },
      tags: const ['windows-integration'],
      timeout: const Timeout(Duration(minutes: 2)),
    );

    test(
      'restores backed-up components when the Python probe fails',
      () async {
        if (!Platform.isWindows) return;

        final root = await Directory.systemTemp.createTemp(
          'neri-updater-rollback-',
        );
        final payloadDirectory = Directory('${root.path}\\payload');
        final updateDirectory = Directory('${root.path}\\update');
        final installDirectory = Directory('${root.path}\\install');
        final payloadPackages =
            '${payloadDirectory.path}\\toolkit\\Lib\\site-packages';
        final installPackages =
            '${installDirectory.path}\\toolkit\\Lib\\site-packages';

        try {
          await _writeTextFile(
            '${payloadDirectory.path}\\marker.txt',
            'update',
          );
          await _writeTextFile(
            '${payloadDirectory.path}\\toolkit\\python.exe',
            'not-an-executable',
          );
          await _writeTextFile(
            '$payloadPackages\\scipy\\sparse\\linalg\\_propack\\__init__.py',
            'new-propack',
          );
          await _writeTextFile(
            '$payloadPackages\\scipy.libs\\new_scipy.dll',
            'new-scipy-lib',
          );
          await _writeTextFile(
            '$payloadPackages\\scipy-1.16.3.dist-info\\METADATA',
            'new-scipy-metadata',
          );

          await _writeTextFile(
            '$installPackages\\scipy\\sparse\\linalg\\_propack.cp313-win_amd64.pyd',
            'old-mixed-propack',
          );
          await _writeTextFile(
            '$installPackages\\scipy.libs\\old_scipy.dll',
            'old-scipy-lib',
          );
          await _writeTextFile(
            '$installPackages\\scipy-1.18.1.dist-info\\METADATA',
            'old-scipy-metadata',
          );
          await _writeTextFile(
            '$installPackages\\user_pkg\\custom.py',
            'user-component',
          );

          final result = await _runWindowsUpdaterFixture(
            root: root,
            payloadDirectory: payloadDirectory,
            updateDirectory: updateDirectory,
            installDirectory: installDirectory,
          );

          expect(result.exitCode, 1, reason: result.log);
          expect(result.log, contains('更新失败'));
          expect(result.log, contains('故障恢复完成'));
          expect(
            await File(
              '$installPackages\\scipy\\sparse\\linalg\\_propack.cp313-win_amd64.pyd',
            ).exists(),
            isTrue,
          );
          expect(
            await File(
              '$installPackages\\scipy\\sparse\\linalg\\_propack\\__init__.py',
            ).exists(),
            isFalse,
          );
          expect(
            await File('$installPackages\\scipy.libs\\old_scipy.dll').exists(),
            isTrue,
          );
          expect(
            await File('$installPackages\\scipy.libs\\new_scipy.dll').exists(),
            isFalse,
          );
          expect(
            await File(
              '$installPackages\\scipy-1.18.1.dist-info\\METADATA',
            ).exists(),
            isTrue,
          );
          expect(
            await File(
              '$installPackages\\scipy-1.16.3.dist-info\\METADATA',
            ).exists(),
            isFalse,
          );
          expect(
            await File('$installPackages\\user_pkg\\custom.py').readAsString(),
            'user-component',
          );
        } finally {
          await _deleteDirectoryWhenReleased(root);
        }
      },
      tags: const ['windows-integration'],
      timeout: const Timeout(Duration(minutes: 2)),
    );
  });
}
