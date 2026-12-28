import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:crypto/crypto.dart';

import 'windows_runtime_update.dart';

/// Only read the two update preferences when Python cannot serve /api/settings.
Future<({String channel, String source})> readRecoveryUpdateSettings(
  Directory installDirectory,
) async {
  try {
    final file = File.fromUri(
      installDirectory.uri.resolve('temp/settings.json'),
    );
    final saved = jsonDecode(await file.readAsString());
    if (saved is Map) {
      return (
        channel: saved['update_channel'] == 'Release' ? 'Release' : 'Preview',
        source: switch (saved['update_source']) {
          'domestic' => 'domestic',
          'github' => 'github',
          _ => 'auto',
        },
      );
    }
  } on FileSystemException {
    // New or damaged installations can have no readable settings.
  } on FormatException {
    // The settings file itself may be the reason startup failed.
  }
  return (channel: 'Preview', source: 'auto');
}

typedef UpdateDownloadProgressCallback =
    void Function(UpdateDownloadProgress progress);

class AppUpdateAsset {
  const AppUpdateAsset({
    required this.name,
    required this.downloadUri,
    required this.sizeBytes,
    this.sha256,
  });

  final String name;
  final Uri downloadUri;
  final int sizeBytes;
  final String? sha256;
}

class AppUpdateRelease {
  const AppUpdateRelease({
    required this.tag,
    required this.name,
    required this.notes,
    required this.pageUri,
    required this.prerelease,
    required this.asset,
  });

  final String tag;
  final String name;
  final String notes;
  final Uri pageUri;
  final bool prerelease;
  final AppUpdateAsset asset;

  String get displayName => name.trim().isEmpty ? tag : name.trim();
}

class UpdateDownloadProgress {
  const UpdateDownloadProgress({
    required this.sourceLabel,
    required this.receivedBytes,
    required this.totalBytes,
  });

  final String sourceLabel;
  final int receivedBytes;
  final int? totalBytes;

  double? get fraction {
    final total = totalBytes;
    if (total == null || total <= 0) return null;
    return (receivedBytes / total).clamp(0.0, 1.0).toDouble();
  }
}

class DownloadedAppUpdate {
  const DownloadedAppUpdate({
    required this.release,
    required this.archive,
    required this.updateDirectory,
  });

  final AppUpdateRelease release;
  final File archive;
  final Directory updateDirectory;
}

class AppUpdater {
  AppUpdater({
    HttpClient? httpClient,
    Uri? channelsUri,
    Uri? mainlandReleaseUri,
    Uri? mainlandPreviewReleaseUri,
  }) : _httpClient = httpClient ?? HttpClient(),
       _channelsUri =
           channelsUri ??
           Uri.parse('https://download.myneri.top/channels.json'),
       _mainlandReleaseUri =
           mainlandReleaseUri ??
           Uri.parse('https://download.myneri.top/latest/release.json'),
       _mainlandPreviewReleaseUri =
           mainlandPreviewReleaseUri ??
           Uri.parse('https://download.myneri.top/preview/release.json') {
    _httpClient.connectionTimeout = const Duration(seconds: 12);
  }

  static final Uri _releasesUri = Uri.https(
    'api.github.com',
    '/repos/wakin721/Neri/releases',
    const <String, String>{'per_page': '30'},
  );
  static const _userAgent = 'Neri-Desktop-Updater';
  static const _requestTimeout = Duration(seconds: 20);
  static const _streamIdleTimeout = Duration(seconds: 45);

  final HttpClient _httpClient;
  final Uri _channelsUri;
  final Uri _mainlandReleaseUri;
  final Uri _mainlandPreviewReleaseUri;

  bool get isSupported => Platform.isWindows;

  Future<AppUpdateRelease?> checkForUpdate({
    required String currentVersion,
    required String channel,
    required bool useMainlandChinaSource,
  }) async {
    if (!isSupported) return null;
    final installedVersion = _NeriVersion.tryParse(currentVersion);
    if (installedVersion == null) {
      throw FormatException('无法识别当前版本号：$currentVersion');
    }

    await cleanupStaleDownloads();
    if (useMainlandChinaSource) {
      return _checkMainlandChinaChannel(
        installedVersion: installedVersion,
        channel: channel,
      );
    }

    final request = await _httpClient
        .getUrl(_releasesUri)
        .timeout(_requestTimeout);
    request.headers
      ..set(HttpHeaders.acceptHeader, 'application/vnd.github+json')
      ..set(HttpHeaders.userAgentHeader, _userAgent)
      ..set('X-GitHub-Api-Version', '2022-11-28');
    final response = await request.close().timeout(_requestTimeout);
    final responseText = await utf8.decoder
        .bind(response.timeout(_streamIdleTimeout))
        .join();
    if (response.statusCode != HttpStatus.ok) {
      final detail = responseText.trim();
      throw HttpException(
        'GitHub 版本服务返回 ${response.statusCode}'
        '${detail.isEmpty ? '' : '：${_shorten(detail, 240)}'}',
        uri: _releasesUri,
      );
    }

    final decoded = jsonDecode(responseText);
    if (decoded is! List) {
      throw const FormatException('GitHub 版本响应格式无效');
    }
    final includePrereleases = channel.trim().toLowerCase() != 'release';
    final candidates = <_ReleaseCandidate>[];
    for (final item in decoded) {
      if (item is! Map) continue;
      final release = Map<String, dynamic>.from(item);
      if (release['draft'] == true) continue;
      final prerelease = release['prerelease'] == true;
      if (!includePrereleases && prerelease) continue;
      final tag = release['tag_name']?.toString().trim() ?? '';
      final version = _NeriVersion.tryParse(tag);
      if (tag.isEmpty || version == null) continue;
      candidates.add(
        _ReleaseCandidate(
          data: release,
          version: version,
          prerelease: prerelease,
        ),
      );
    }
    candidates.sort((left, right) => right.version.compareTo(left.version));

    final newerCandidates = candidates
        .where((candidate) => candidate.version.compareTo(installedVersion) > 0)
        .toList(growable: false);
    if (newerCandidates.isEmpty) return null;

    for (final candidate in newerCandidates) {
      final asset = _selectWindowsAsset(candidate.data['assets']);
      if (asset == null) continue;
      final pageUri = Uri.tryParse(
        candidate.data['html_url']?.toString() ?? '',
      );
      return AppUpdateRelease(
        tag: candidate.data['tag_name']?.toString() ?? '',
        name: candidate.data['name']?.toString() ?? '',
        notes: candidate.data['body']?.toString() ?? '',
        pageUri:
            pageUri ??
            Uri.https(
              'github.com',
              '/wakin721/Neri/releases/tag/${candidate.data['tag_name']}',
            ),
        prerelease: candidate.prerelease,
        asset: asset,
      );
    }
    throw const FormatException(
      '发现新版本，但 Release 中没有可用的 Windows .zip 或 .7z 更新包',
    );
  }

  Future<AppUpdateRelease?> _checkMainlandChinaChannel({
    required _NeriVersion installedVersion,
    required String channel,
  }) async {
    final payload = await _getJsonObject(
      _channelsUri,
      serviceLabel: 'Neri 国内下载通道',
    );
    final channelKey = channel.trim().toLowerCase() == 'release'
        ? 'release'
        : 'preview';
    final releaseMetadataUri = channelKey == 'release'
        ? _mainlandReleaseUri
        : _mainlandPreviewReleaseUri;
    final rawRelease = payload[channelKey];
    if (rawRelease is! Map) {
      throw FormatException('Neri 国内版本响应缺少 $channelKey 通道');
    }
    final channelRelease = Map<String, dynamic>.from(rawRelease);
    final release = await _getJsonObject(
      releaseMetadataUri,
      serviceLabel: 'Neri 国内更新说明',
    );
    final tag = release['tag_name']?.toString().trim() ?? '';
    final version = _NeriVersion.tryParse(tag);
    if (tag.isEmpty || version == null) {
      throw const FormatException('Neri 国内版本响应中的版本号无效');
    }
    if (channelRelease['tag']?.toString().trim() != tag) {
      throw const FormatException('Neri 国内下载通道与更新说明的版本不一致');
    }
    if (version.compareTo(installedVersion) <= 0) return null;

    final asset = _selectMainlandWindowsAsset(channelRelease['files']);
    if (asset == null) {
      throw const FormatException('Neri 国内版本中没有可用的 Windows .zip 或 .7z 更新包');
    }
    final pageUri = Uri.tryParse(release['html_url']?.toString() ?? '');
    return AppUpdateRelease(
      tag: tag,
      name: release['name']?.toString() ?? '',
      notes: release['body']?.toString() ?? '',
      pageUri:
          pageUri ??
          Uri.https('github.com', '/wakin721/Neri/releases/tag/$tag'),
      prerelease: release['prerelease'] == true,
      asset: asset,
    );
  }

  Future<Map<String, dynamic>> _getJsonObject(
    Uri uri, {
    required String serviceLabel,
  }) async {
    final request = await _httpClient.getUrl(uri).timeout(_requestTimeout);
    request.headers
      ..set(HttpHeaders.acceptHeader, 'application/json')
      ..set(HttpHeaders.userAgentHeader, _userAgent);
    final response = await request.close().timeout(_requestTimeout);
    final responseText = await utf8.decoder
        .bind(response.timeout(_streamIdleTimeout))
        .join();
    if (response.statusCode != HttpStatus.ok) {
      final detail = responseText.trim();
      throw HttpException(
        '$serviceLabel返回 ${response.statusCode}'
        '${detail.isEmpty ? '' : '：${_shorten(detail, 240)}'}',
        uri: uri,
      );
    }
    final decoded = jsonDecode(responseText);
    if (decoded is! Map) {
      throw FormatException('$serviceLabel响应格式无效');
    }
    return Map<String, dynamic>.from(decoded);
  }

  Future<DownloadedAppUpdate> downloadUpdate(
    AppUpdateRelease release, {
    UpdateDownloadProgressCallback? onProgress,
  }) async {
    final updateRoot = _updatesRoot();
    await updateRoot.create(recursive: true);
    final safeTag = _safeFileName(release.tag);
    final updateDirectory = Directory(
      _joinPath(updateRoot.path, _stableDownloadDirectoryName(release)),
    );
    await updateDirectory.create(recursive: true);
    final archive = File(
      _joinPath(updateDirectory.path, _safeFileName(release.asset.name)),
    );
    final partialArchive = File('${archive.path}.part');
    await _adoptReusableDownload(
      updateRoot: updateRoot,
      updateDirectory: updateDirectory,
      safeTag: safeTag,
      asset: release.asset,
      archive: archive,
      partialArchive: partialArchive,
    );
    if (await _isCompleteDownload(archive, release.asset)) {
      return DownloadedAppUpdate(
        release: release,
        archive: archive,
        updateDirectory: updateDirectory,
      );
    }
    final source = _downloadSource(release.asset.downloadUri);
    try {
      await _downloadFromSource(
        source,
        release.asset,
        partialArchive,
        onProgress,
      );
      if (await archive.exists()) await archive.delete();
      await partialArchive.rename(archive.path);
      await _verifyDigestIfAvailable(archive, release.asset.sha256);
      return DownloadedAppUpdate(
        release: release,
        archive: archive,
        updateDirectory: updateDirectory,
      );
    } catch (error) {
      if (await archive.exists()) {
        try {
          await archive.delete();
        } catch (_) {}
      }
      throw HttpException(
        '${source.label}下载失败：$error。已保留下载进度，下次可继续下载。',
        uri: source.uri,
      );
    }
  }

  Future<Process> launchInstaller({
    required DownloadedAppUpdate update,
    required Directory installDirectory,
    required File restartExecutable,
    int? parentProcessId,
    bool showFailureDialog = true,
  }) async {
    if (!isSupported) {
      throw UnsupportedError('自动安装更新目前仅支持 Windows');
    }
    if (!await update.archive.exists()) {
      throw StateError('下载的更新包不存在：${update.archive.path}');
    }
    final powershellExecutable = _resolveWindowsPowerShellExecutable();
    final script = File(
      _joinPath(
        Directory.systemTemp.path,
        'Neri-Updater-${DateTime.now().millisecondsSinceEpoch}-$pid.ps1',
      ),
    );
    final readyFile = File('${script.path}.ready');
    await script.writeAsBytes(<int>[
      0xef,
      0xbb,
      0xbf,
      ...utf8.encode(_windowsUpdaterScript),
    ], flush: true);

    try {
      final arguments = <String>[
        '-NoLogo',
        '-NoProfile',
        '-NonInteractive',
        '-WindowStyle',
        'Hidden',
        '-ExecutionPolicy',
        'Bypass',
        '-File',
        script.path,
        '-ParentProcessId',
        (parentProcessId ?? pid).toString(),
        '-ArchivePath',
        update.archive.path,
        '-InstallDirectory',
        installDirectory.absolute.path,
        '-RestartExecutable',
        restartExecutable.absolute.path,
        '-UpdateDirectory',
        update.updateDirectory.absolute.path,
      ];
      final expectedSha256 = update.release.asset.sha256?.trim() ?? '';
      if (expectedSha256.isNotEmpty) {
        arguments.addAll(<String>['-ExpectedSha256', expectedSha256]);
      }
      arguments.addAll(<String>['-ReadyPath', readyFile.path]);
      if (!showFailureDialog) arguments.add('-NoFailureDialog');

      final process = await Process.start(
        powershellExecutable,
        arguments,
        workingDirectory: installDirectory.path,
        mode: ProcessStartMode.normal,
      );
      final stdoutFuture = process.stdout
          .transform(systemEncoding.decoder)
          .join();
      final stderrFuture = process.stderr
          .transform(systemEncoding.decoder)
          .join();
      final outcome = await Future.any<({bool ready, int? exitCode})>(<
        Future<({bool ready, int? exitCode})>
      >[
        _waitForFile(
          readyFile,
          const Duration(seconds: 8),
        ).then((ready) => (ready: ready, exitCode: null)),
        process.exitCode.then((exitCode) => (ready: false, exitCode: exitCode)),
      ]);
      if (!outcome.ready) {
        if (outcome.exitCode == null) {
          process.kill();
        }
        final output = <String>[
          await stderrFuture.timeout(
            const Duration(seconds: 2),
            onTimeout: () => '',
          ),
          await stdoutFuture.timeout(
            const Duration(seconds: 2),
            onTimeout: () => '',
          ),
        ].join('\n').trim();
        final reason = outcome.exitCode == null
            ? '更新脚本启动超时'
            : '更新脚本启动失败（退出码 ${outcome.exitCode}）';
        throw StateError(
          '$reason，程序将保持运行'
          '${output.isEmpty ? '' : '：${_shorten(output, 800)}'}',
        );
      }
      // Launch readiness is distinct from completion. Callers normally exit
      // now; integration tests can await the child before deleting its cwd.
      return process;
    } catch (_) {
      if (await script.exists()) await script.delete();
      if (await readyFile.exists()) await readyFile.delete();
      rethrow;
    }
  }

  Future<void> cleanupStaleDownloads() async {
    final root = _updatesRoot();
    if (!await root.exists()) return;
    final cutoff = DateTime.now().subtract(const Duration(days: 3));
    await for (final entity in root.list(followLinks: false)) {
      try {
        final modified = await entity.stat().then((stat) => stat.modified);
        if (modified.isBefore(cutoff)) {
          await entity.delete(recursive: true);
        }
      } catch (_) {
        // A running updater may still own this directory; retry next startup.
      }
    }
  }

  void close() => _httpClient.close(force: true);

  Future<void> _downloadFromSource(
    _DownloadSource source,
    AppUpdateAsset asset,
    File destination,
    UpdateDownloadProgressCallback? onProgress,
  ) async {
    var existingBytes = await destination.exists()
        ? await destination.length()
        : 0;
    if (asset.sizeBytes > 0 && existingBytes > asset.sizeBytes) {
      await destination.writeAsBytes(const <int>[]);
      existingBytes = 0;
    }
    if (asset.sizeBytes > 0 && existingBytes == asset.sizeBytes) {
      onProgress?.call(
        UpdateDownloadProgress(
          sourceLabel: source.label,
          receivedBytes: existingBytes,
          totalBytes: asset.sizeBytes,
        ),
      );
      return;
    }

    for (var attempt = 0; attempt < 2; attempt++) {
      final request = await _httpClient
          .getUrl(source.uri)
          .timeout(_requestTimeout);
      request.followRedirects = true;
      request.maxRedirects = 8;
      request.headers
        ..set(HttpHeaders.userAgentHeader, _userAgent)
        ..set(HttpHeaders.acceptHeader, 'application/octet-stream');
      if (existingBytes > 0) {
        request.headers.set(HttpHeaders.rangeHeader, 'bytes=$existingBytes-');
      }
      final response = await request.close().timeout(_requestTimeout);

      if (response.statusCode == HttpStatus.requestedRangeNotSatisfiable &&
          existingBytes > 0) {
        await response.drain<void>();
        if (asset.sizeBytes > 0 && existingBytes == asset.sizeBytes) return;
        await destination.writeAsBytes(const <int>[]);
        existingBytes = 0;
        continue;
      }
      if (response.statusCode != HttpStatus.ok &&
          response.statusCode != HttpStatus.partialContent) {
        await response.drain<void>();
        throw HttpException('下载服务返回 ${response.statusCode}', uri: source.uri);
      }

      var append = response.statusCode == HttpStatus.partialContent;
      if (append) {
        final contentRange = response.headers.value(
          HttpHeaders.contentRangeHeader,
        );
        final rangeStart = _contentRangeStart(contentRange);
        if (rangeStart != existingBytes) {
          await response.drain<void>();
          await destination.writeAsBytes(const <int>[]);
          existingBytes = 0;
          continue;
        }
      } else {
        // The server ignored Range. Restart cleanly with its full response.
        existingBytes = 0;
      }

      final responseLength = response.contentLength;
      final totalBytes = asset.sizeBytes > 0
          ? asset.sizeBytes
          : responseLength > 0
          ? existingBytes + responseLength
          : null;
      var receivedBytes = existingBytes;
      final sink = destination.openWrite(
        mode: append ? FileMode.append : FileMode.write,
      );
      try {
        onProgress?.call(
          UpdateDownloadProgress(
            sourceLabel: source.label,
            receivedBytes: receivedBytes,
            totalBytes: totalBytes,
          ),
        );
        await for (final chunk in response.timeout(_streamIdleTimeout)) {
          sink.add(chunk);
          receivedBytes += chunk.length;
          onProgress?.call(
            UpdateDownloadProgress(
              sourceLabel: source.label,
              receivedBytes: receivedBytes,
              totalBytes: totalBytes,
            ),
          );
        }
        await sink.flush();
      } finally {
        await sink.close();
      }
      if (receivedBytes <= 0) {
        throw const HttpException('下载内容为空');
      }
      if (asset.sizeBytes > 0 && receivedBytes != asset.sizeBytes) {
        throw HttpException(
          '文件大小校验失败（应为 ${asset.sizeBytes} 字节，实际 $receivedBytes 字节）',
        );
      }
      return;
    }
    throw const HttpException('下载服务器返回了无效的断点续传响应');
  }

  Future<bool> _isCompleteDownload(File archive, AppUpdateAsset asset) async {
    if (!await archive.exists()) return false;
    if (asset.sizeBytes > 0 && await archive.length() != asset.sizeBytes) {
      final length = await archive.length();
      if (length > 0 && length < asset.sizeBytes) {
        final partial = File('${archive.path}.part');
        if (!await partial.exists() || await partial.length() < length) {
          if (await partial.exists()) await partial.delete();
          await archive.rename(partial.path);
        } else {
          await archive.delete();
        }
      } else {
        await archive.delete();
      }
      return false;
    }
    try {
      await _verifyDigestIfAvailable(archive, asset.sha256);
      return true;
    } catch (_) {
      await archive.delete();
      return false;
    }
  }

  Future<void> _adoptReusableDownload({
    required Directory updateRoot,
    required Directory updateDirectory,
    required String safeTag,
    required AppUpdateAsset asset,
    required File archive,
    required File partialArchive,
  }) async {
    final candidates = <File>[];
    await for (final entity in updateRoot.list(followLinks: false)) {
      if (entity is! Directory) continue;
      final name = _pathBaseName(entity.path);
      if (entity.path != updateDirectory.path &&
          !name.startsWith('${safeTag}_')) {
        continue;
      }
      for (final candidateName in <String>[
        _safeFileName(asset.name),
        '${_safeFileName(asset.name)}.part',
      ]) {
        final candidate = File(_joinPath(entity.path, candidateName));
        if (await candidate.exists()) candidates.add(candidate);
      }
    }
    if (candidates.isEmpty) return;
    candidates.sort((left, right) {
      final leftLength = left.lengthSync();
      final rightLength = right.lengthSync();
      return rightLength.compareTo(leftLength);
    });
    final candidate = candidates.first;
    final candidateLength = await candidate.length();
    if (asset.sizeBytes > 0 && candidateLength > asset.sizeBytes) return;
    final isComplete =
        asset.sizeBytes > 0 && candidateLength == asset.sizeBytes;
    final destination = isComplete ? archive : partialArchive;
    if (candidate.path == destination.path) return;
    if (await destination.exists() &&
        await destination.length() >= candidateLength) {
      return;
    }
    if (await destination.exists()) await destination.delete();
    try {
      await candidate.rename(destination.path);
    } on FileSystemException {
      await candidate.copy(destination.path);
    }
  }

  Future<void> _verifyDigestIfAvailable(File file, String? expected) async {
    if (expected == null || expected.isEmpty) return;
    final actual =
        (await sha256
                .bind(file.openRead())
                .first
                .timeout(const Duration(minutes: 3)))
            .toString()
            .toLowerCase();
    if (actual != expected.toLowerCase()) {
      throw StateError('更新包 SHA-256 校验失败');
    }
  }

  AppUpdateAsset? _selectWindowsAsset(dynamic rawAssets) {
    if (rawAssets is! List) return null;
    final assets = <({AppUpdateAsset asset, int score})>[];
    for (final item in rawAssets) {
      if (item is! Map) continue;
      final data = Map<String, dynamic>.from(item);
      final name = data['name']?.toString().trim() ?? '';
      final lowerName = name.toLowerCase();
      if (!lowerName.endsWith('.zip') && !lowerName.endsWith('.7z')) continue;
      if (lowerName.contains('source') ||
          lowerName.contains('symbols') ||
          lowerName.contains('debug')) {
        continue;
      }
      final uri = Uri.tryParse(data['browser_download_url']?.toString() ?? '');
      if (name.isEmpty || uri == null || !uri.hasScheme) continue;
      final digest = data['digest']?.toString().trim().toLowerCase() ?? '';
      final sha256 = RegExp(
        r'^sha256:([0-9a-f]{64})$',
      ).firstMatch(digest)?.group(1);
      var score = lowerName.endsWith('.zip') ? 5 : 0;
      if (lowerName.contains('neri')) score += 4;
      if (lowerName.contains('windows') || lowerName.contains('win')) {
        score += 3;
      }
      if (lowerName.contains('x64') || lowerName.contains('amd64')) score += 2;
      if (lowerName.contains('portable')) score += 1;
      assets.add((
        asset: AppUpdateAsset(
          name: name,
          downloadUri: uri,
          sizeBytes: _intValue(data['size']),
          sha256: sha256,
        ),
        score: score,
      ));
    }
    if (assets.isEmpty) return null;
    assets.sort((left, right) => right.score.compareTo(left.score));
    return assets.first.asset;
  }

  AppUpdateAsset? _selectMainlandWindowsAsset(dynamic rawFiles) {
    if (rawFiles is! Map) return null;
    final assets = <({AppUpdateAsset asset, int score})>[];
    for (final entry in rawFiles.entries) {
      final name = entry.key.toString().trim();
      if (entry.value is! Map) continue;
      final data = Map<String, dynamic>.from(entry.value as Map);
      final lowerName = name.toLowerCase();
      if (!lowerName.endsWith('.zip') && !lowerName.endsWith('.7z')) continue;
      if (lowerName.contains('source') ||
          lowerName.contains('symbols') ||
          lowerName.contains('debug')) {
        continue;
      }
      final uri = Uri.tryParse(data['url']?.toString() ?? '');
      final sizeBytes = _intValue(data['size']);
      final digest = data['sha256']?.toString().trim().toLowerCase() ?? '';
      final sha256 = RegExp(r'^[0-9a-f]{64}$').hasMatch(digest) ? digest : null;
      if (name.isEmpty ||
          uri == null ||
          uri.scheme != 'https' ||
          uri.host.toLowerCase() != 'download.myneri.top' ||
          uri.userInfo.isNotEmpty ||
          sizeBytes <= 0 ||
          sha256 == null) {
        continue;
      }
      var score = lowerName.endsWith('.zip') ? 5 : 0;
      if (lowerName.contains('neri')) score += 4;
      if (lowerName.contains('windows') || lowerName.contains('win')) {
        score += 3;
      }
      if (lowerName.contains('x64') || lowerName.contains('amd64')) score += 2;
      if (lowerName.contains('lite')) score += 1;
      assets.add((
        asset: AppUpdateAsset(
          name: name,
          downloadUri: uri,
          sizeBytes: sizeBytes,
          sha256: sha256,
        ),
        score: score,
      ));
    }
    if (assets.isEmpty) return null;
    assets.sort((left, right) => right.score.compareTo(left.score));
    return assets.first.asset;
  }

  _DownloadSource _downloadSource(Uri uri) {
    if (uri.host.toLowerCase() == 'download.myneri.top') {
      return _DownloadSource(label: 'Neri 国内源', uri: uri);
    }
    return _DownloadSource(label: 'GitHub 官方源', uri: uri);
  }

  Directory _updatesRoot() => Directory(
    _joinPath(Directory.systemTemp.path, _joinPath('Neri', 'updates')),
  );
}

int compareNeriVersions(String left, String right) {
  final leftVersion = _NeriVersion.tryParse(left);
  final rightVersion = _NeriVersion.tryParse(right);
  if (leftVersion == null || rightVersion == null) {
    throw FormatException('无法比较版本号：$left / $right');
  }
  return leftVersion.compareTo(rightVersion);
}

class _ReleaseCandidate {
  const _ReleaseCandidate({
    required this.data,
    required this.version,
    required this.prerelease,
  });

  final Map<String, dynamic> data;
  final _NeriVersion version;
  final bool prerelease;
}

class _DownloadSource {
  const _DownloadSource({required this.label, required this.uri});

  final String label;
  final Uri uri;
}

class _NeriVersion implements Comparable<_NeriVersion> {
  const _NeriVersion(this.major, this.minor, this.patch, this.prereleaseTokens);

  static final _versionPattern = RegExp(
    r'(\d+)\.(\d+)(?:\.(\d+))?(?:[-_]?([0-9A-Za-z][0-9A-Za-z.-]*))?',
  );
  static final _tokenPattern = RegExp(r'[A-Za-z]+|\d+');

  final int major;
  final int minor;
  final int patch;
  final List<Object> prereleaseTokens;

  static _NeriVersion? tryParse(String value) {
    final match = _versionPattern.firstMatch(value.trim());
    if (match == null) return null;
    final rawPrerelease = match.group(4)?.split('+').first.trim() ?? '';
    final prerelease =
        const <String>{
          'release',
          'stable',
          'final',
        }.contains(rawPrerelease.toLowerCase())
        ? ''
        : rawPrerelease;
    final tokens = <Object>[
      for (final tokenMatch in _tokenPattern.allMatches(prerelease))
        int.tryParse(tokenMatch.group(0)!) ??
            tokenMatch.group(0)!.toLowerCase(),
    ];
    return _NeriVersion(
      int.parse(match.group(1)!),
      int.parse(match.group(2)!),
      int.tryParse(match.group(3) ?? '') ?? 0,
      tokens,
    );
  }

  @override
  int compareTo(_NeriVersion other) {
    for (final pair in <(int, int)>[
      (major, other.major),
      (minor, other.minor),
      (patch, other.patch),
    ]) {
      final comparison = pair.$1.compareTo(pair.$2);
      if (comparison != 0) return comparison;
    }
    final stable = prereleaseTokens.isEmpty;
    final otherStable = other.prereleaseTokens.isEmpty;
    if (stable != otherStable) return stable ? 1 : -1;
    for (
      var index = 0;
      index < prereleaseTokens.length && index < other.prereleaseTokens.length;
      index++
    ) {
      final left = prereleaseTokens[index];
      final right = other.prereleaseTokens[index];
      if (left == right) continue;
      if (left is int && right is int) return left.compareTo(right);
      if (left is int) return -1;
      if (right is int) return 1;
      return left.toString().compareTo(right.toString());
    }
    return prereleaseTokens.length.compareTo(other.prereleaseTokens.length);
  }
}

int _intValue(dynamic value) {
  if (value is int) return value;
  if (value is num) return value.toInt();
  return int.tryParse(value?.toString() ?? '') ?? 0;
}

String _shorten(String value, int maxLength) {
  if (value.length <= maxLength) return value;
  return '${value.substring(0, maxLength)}…';
}

String _safeFileName(String value) {
  final normalized = value.trim().replaceAll(RegExp(r'[^0-9A-Za-z._-]+'), '_');
  return normalized.isEmpty ? 'update.zip' : normalized;
}

String _stableDownloadDirectoryName(AppUpdateRelease release) {
  final safeTag = _safeFileName(release.tag);
  final displayTag = safeTag.length > 60 ? safeTag.substring(0, 60) : safeTag;
  final identity =
      '${release.tag}\n${release.asset.name}\n${release.asset.downloadUri}';
  var hash = 0x811c9dc5;
  for (final codeUnit in identity.codeUnits) {
    hash ^= codeUnit;
    hash = (hash * 0x01000193) & 0xffffffff;
  }
  return '${displayTag}_${hash.toRadixString(16).padLeft(8, '0')}';
}

int? _contentRangeStart(String? value) {
  if (value == null) return null;
  final match = RegExp(
    r'^bytes\s+(\d+)-\d+/(?:\d+|\*)$',
    caseSensitive: false,
  ).firstMatch(value.trim());
  return match == null ? null : int.tryParse(match.group(1)!);
}

String _pathBaseName(String path) {
  final normalized = path.replaceAll(RegExp(r'[\\/]+$'), '');
  final separator = normalized.lastIndexOf(RegExp(r'[\\/]'));
  return separator < 0 ? normalized : normalized.substring(separator + 1);
}

Future<bool> _waitForFile(File file, Duration timeout) async {
  final deadline = DateTime.now().add(timeout);
  while (DateTime.now().isBefore(deadline)) {
    if (await file.exists()) return true;
    await Future<void>.delayed(const Duration(milliseconds: 100));
  }
  return file.exists();
}

String _joinPath(String first, String second) =>
    '$first${Platform.pathSeparator}$second';

String _resolveWindowsPowerShellExecutable() {
  final environment = Platform.environment;
  final windowsRoots = <String>{
    environment['SystemRoot']?.trim() ?? '',
    environment['WINDIR']?.trim() ?? '',
    r'C:\Windows',
  }..removeWhere((value) => value.isEmpty);
  final candidates = <File>[
    for (final root in windowsRoots)
      for (final relativePath in const <String>[
        r'Sysnative\WindowsPowerShell\v1.0\powershell.exe',
        r'System32\WindowsPowerShell\v1.0\powershell.exe',
      ])
        File('${root.replaceFirst(RegExp(r'[\\/]+$'), '')}\\$relativePath'),
    for (final programFiles in <String?>[
      environment['ProgramW6432'],
      environment['ProgramFiles'],
      environment['ProgramFiles(x86)'],
    ])
      if (programFiles != null && programFiles.trim().isNotEmpty)
        File(
          '${programFiles.trim().replaceFirst(RegExp(r'[\\/]+$'), '')}'
          r'\PowerShell\7\pwsh.exe',
        ),
  ];
  for (final candidate in candidates) {
    if (candidate.existsSync()) return candidate.absolute.path;
  }
  throw StateError(
    '找不到 Windows PowerShell，无法启动自动更新安装程序。'
    r'请确认 C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe 存在。',
  );
}

const _windowsUpdaterScript =
    r'''param(
    [Parameter(Mandatory = $true)][int]$ParentProcessId,
    [Parameter(Mandatory = $true)][string]$ArchivePath,
    [Parameter(Mandatory = $true)][string]$InstallDirectory,
    [Parameter(Mandatory = $true)][string]$RestartExecutable,
    [Parameter(Mandatory = $true)][string]$UpdateDirectory,
    [string]$ExpectedSha256 = '',
    [Parameter(Mandatory = $true)][string]$ReadyPath,
    [switch]$NoFailureDialog
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$LogDirectory = Join-Path $InstallDirectory 'logs'
New-Item -ItemType Directory -Path $LogDirectory -Force | Out-Null
$LogPath = Join-Path $LogDirectory 'update.log'
$Succeeded = $false

function Write-UpdateLog([string]$Message) {
    try {
        Add-Content -LiteralPath $LogPath -Encoding UTF8 -Value ('{0:yyyy-MM-dd HH:mm:ss} {1}' -f (Get-Date), $Message)
    } catch {}
}

try {
    Set-Content -LiteralPath $ReadyPath -Encoding ASCII -Force -Value $PID
    Write-UpdateLog "更新脚本已启动（PID $PID）"
} catch {
    Write-UpdateLog "无法创建更新脚本启动标记：$($_.Exception.Message)"
    throw
}

function Expand-UpdateArchive([string]$Source, [string]$Destination) {
    $Extension = [System.IO.Path]::GetExtension($Source).ToLowerInvariant()
    if ($Extension -eq '.zip') {
        # The destination is freshly created. Use the .NET Framework overload
        # directly: a PowerShell 7 Archive module inherited through PSModulePath
        # can call the unsupported three-argument overload under Windows PS 5.1.
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [System.IO.Compression.ZipFile]::ExtractToDirectory($Source, $Destination)
        return
    }
    if ($Extension -ne '.7z') {
        throw "不支持的更新包格式：$Extension"
    }

    $Candidates = @(
        (Join-Path $InstallDirectory 'toolkit\7z.exe'),
        (Join-Path ([Environment]::GetFolderPath('ProgramFiles')) '7-Zip\7z.exe'),
        (Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) '7-Zip\7z.exe')
    )
    $SevenZipCommand = Get-Command '7z.exe' -ErrorAction SilentlyContinue
    if ($null -ne $SevenZipCommand) {
        $Candidates += $SevenZipCommand.Source
    }
    $SevenZip = $Candidates | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Leaf) } | Select-Object -First 1
    if ($SevenZip) {
        & $SevenZip x '-y' "-o$Destination" $Source | Out-Null
        if ($LASTEXITCODE -ne 0) {
            throw "7-Zip 解压失败，退出码：$LASTEXITCODE"
        }
        return
    }

    $TarCommand = Get-Command 'tar.exe' -ErrorAction SilentlyContinue
    if ($null -eq $TarCommand) {
        throw '未找到可解压 .7z 的 7-Zip 或 Windows tar.exe'
    }
    & $TarCommand.Source '-xf' $Source '-C' $Destination
    if ($LASTEXITCODE -ne 0) {
        throw "tar.exe 解压失败，退出码：$LASTEXITCODE"
    }
}

$ManagedPythonComponents = @(
    [pscustomobject]@{
        PackageName = 'scipy'
        LibraryNames = @('scipy.libs')
        MetadataPattern = 'scipy-*.dist-info'
    },
    [pscustomobject]@{
        PackageName = 'sklearn'
        LibraryNames = @('sklearn.libs', 'scikit_learn.libs')
        MetadataPattern = 'scikit_learn-*.dist-info'
    }
)

function Get-NormalizedPath([string]$Path) {
    $FullPath = [System.IO.Path]::GetFullPath($Path)
    $RootPath = [System.IO.Path]::GetPathRoot($FullPath)
    while ($FullPath.Length -gt $RootPath.Length -and ($FullPath.EndsWith('\') -or $FullPath.EndsWith('/'))) {
        $FullPath = $FullPath.Substring(0, $FullPath.Length - 1)
    }
    return $FullPath
}

function Assert-PathWithinRoot([string]$Path, [string]$Root, [string]$Label) {
    $NormalizedRoot = Get-NormalizedPath $Root
    $NormalizedPath = Get-NormalizedPath $Path
    if ($NormalizedPath.Equals($NormalizedRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
        return $NormalizedPath
    }
    $Prefix = $NormalizedRoot
    if (-not $Prefix.EndsWith('\')) {
        $Prefix += '\'
    }
    if (-not $NormalizedPath.StartsWith($Prefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "$Label 路径超出允许目录：$NormalizedPath"
    }
    return $NormalizedPath
}

function Assert-SafeChildName([string]$Name) {
    if ([string]::IsNullOrWhiteSpace($Name) -or $Name -eq '.' -or $Name -eq '..') {
        throw "拒绝不安全的组件名称：$Name"
    }
    if ($Name.IndexOfAny([System.IO.Path]::GetInvalidFileNameChars()) -ge 0) {
        throw "组件名称包含非法字符：$Name"
    }
    if ($Name.EndsWith('.') -or $Name.EndsWith(' ')) {
        throw "组件名称不能以点或空格结尾：$Name"
    }
    $Stem = ($Name -split '\.', 2)[0].ToUpperInvariant()
    if ($Stem -match '^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])$') {
        throw "组件名称使用了 Windows 保留名：$Name"
    }
}

function Get-SafeDirectChildPath([string]$Root, [string]$Name) {
    Assert-SafeChildName $Name
    $NormalizedRoot = Get-NormalizedPath $Root
    $Candidate = Get-NormalizedPath (Join-Path $NormalizedRoot $Name)
    $Parent = Get-NormalizedPath ([System.IO.Path]::GetDirectoryName($Candidate))
    if (-not $Parent.Equals($NormalizedRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "拒绝非直接子项路径：$Candidate"
    }
    return $Candidate
}

function Assert-NoReparseSegments([string]$Root, [string]$RelativePath, [string]$Label) {
    $Current = Get-NormalizedPath $Root
    foreach ($Segment in @($RelativePath -split '[\\/]+' | Where-Object { $_ })) {
        $Current = Get-SafeDirectChildPath $Current $Segment
        if (Test-Path -LiteralPath $Current) {
            $Item = Get-Item -LiteralPath $Current -Force
            if (($Item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "$Label 包含重解析点，拒绝跨目录操作：$Current"
            }
        }
    }
    return $Current
}

function Assert-ManagedItemPath([string]$Root, $Item, [string]$Label) {
    $Expected = Get-SafeDirectChildPath $Root $Item.Name
    $Actual = Get-NormalizedPath $Item.FullName
    if (-not $Actual.Equals($Expected, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "$Label 路径不是预期直接子项：$Actual"
    }
    if (($Item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "$Label 是重解析点，拒绝替换：$Actual"
    }
}

function Move-FileSystemEntry([string]$Source, [string]$Destination) {
    $Item = Get-Item -LiteralPath $Source -Force
    if ($Item.PSIsContainer) {
        [System.IO.Directory]::Move($Source, $Destination)
    } else {
        [System.IO.File]::Move($Source, $Destination)
    }
}

function Remove-PathSafely([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) {
        return
    }
    $Item = Get-Item -LiteralPath $Path -Force
    if (($Item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        if ($Item.PSIsContainer) {
            [System.IO.Directory]::Delete($Item.FullName, $false)
        } else {
            [System.IO.File]::Delete($Item.FullName)
        }
        return
    }
    if ($Item.PSIsContainer) {
        foreach ($Child in @(Get-ChildItem -LiteralPath $Item.FullName -Force)) {
            Remove-PathSafely $Child.FullName
        }
        [System.IO.Directory]::Delete($Item.FullName, $false)
        return
    }
    if (($Item.Attributes -band [System.IO.FileAttributes]::ReadOnly) -ne 0) {
        [System.IO.File]::SetAttributes($Item.FullName, [System.IO.FileAttributes]::Normal)
    }
    [System.IO.File]::Delete($Item.FullName)
}

''' +
    windowsRuntimeUpdateFunctions +
    r'''
function Invoke-PythonRuntimeProbe([string]$PythonExecutable, [string]$WorkingDirectory, [switch]$FullRuntime) {
    $ProbeCode = 'import scipy.sparse.linalg; from sklearn.cluster import HDBSCAN'
    if ($FullRuntime) {
        $ProbeCode = "import sys, pathlib, asyncio, _asyncio; assert pathlib.Path(_asyncio.__file__).resolve() == pathlib.Path(sys.executable).resolve().parent / 'DLLs' / '_asyncio.pyd'; asyncio.run(asyncio.sleep(0)); import uvicorn, fastapi; " + $ProbeCode
        $Site = Join-Path (Split-Path -Parent $PythonExecutable) 'Lib\site-packages'
        foreach ($Module in @('torch', 'torchvision', 'torchaudio', 'ultralytics')) {
            if ([IO.File]::Exists((Join-Path $Site "$Module\__init__.py"))) {
                Write-UpdateLog "将验证已安装的可选组件：$Module"
                $ProbeCode += "; import $Module"
            }
        }
    }
    $StartInfo = New-Object System.Diagnostics.ProcessStartInfo
    $StartInfo.FileName = $PythonExecutable
    $StartInfo.Arguments = '-I -B -X faulthandler -c "' + $ProbeCode + '"'
    $StartInfo.WorkingDirectory = $WorkingDirectory
    $StartInfo.UseShellExecute = $false
    $StartInfo.CreateNoWindow = $true
    $StartInfo.RedirectStandardOutput = $true
    $StartInfo.RedirectStandardError = $true
    $StartInfo.EnvironmentVariables['YOLO_OFFLINE'] = 'true'
    $StartInfo.EnvironmentVariables['YOLO_AUTOINSTALL'] = 'false'
    $StartInfo.EnvironmentVariables['YOLO_CONFIG_DIR'] = Join-Path $UpdateDirectory 'probe-config'
    $Process = New-Object System.Diagnostics.Process
    $Process.StartInfo = $StartInfo
    try {
        if (-not $Process.Start()) {
            throw '无法启动 toolkit/python.exe 依赖探针'
        }
        $StandardOutputTask = $Process.StandardOutput.ReadToEndAsync()
        $StandardErrorTask = $Process.StandardError.ReadToEndAsync()
        if (-not $Process.WaitForExit(120000)) {
            try {
                $Process.Kill()
                [void]$Process.WaitForExit(10000)
            } catch {}
            throw 'toolkit/python.exe 依赖探针运行超时'
        }
        $ExitCode = $Process.ExitCode
        $StandardOutput = $StandardOutputTask.Result
        $StandardError = $StandardErrorTask.Result
    } finally {
        $Process.Dispose()
    }
    if ($ExitCode -ne 0) {
        $Detail = (($StandardError, $StandardOutput) -join "`n").Trim()
        if ($Detail.Length -gt 1200) {
            # The final traceback line contains the module and actual error.
            $Detail = '…' + $Detail.Substring($Detail.Length - 1200)
        }
        throw "Python 依赖导入验证失败（退出码 $ExitCode）：$Detail"
    }
}

$Runtime = $null
try {
    Write-UpdateLog "等待 Neri 进程退出（PID $ParentProcessId）"
    $Deadline = [DateTime]::UtcNow.AddSeconds(30)
    while (Get-Process -Id $ParentProcessId -ErrorAction SilentlyContinue) {
        if ([DateTime]::UtcNow -ge $Deadline) {
            Write-UpdateLog '正常退出超时，将结束主程序进程'
            Stop-Process -Id $ParentProcessId -Force -ErrorAction SilentlyContinue
            break
        }
        Start-Sleep -Milliseconds 250
    }
    Start-Sleep -Milliseconds 600

    if (-not (Test-Path -LiteralPath $ArchivePath -PathType Leaf)) {
        throw "更新包不存在：$ArchivePath"
    }
    if ($ExpectedSha256) {
        $ActualSha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $ArchivePath).Hash.ToLowerInvariant()
        if ($ActualSha256 -ne $ExpectedSha256.ToLowerInvariant()) {
            throw '更新包 SHA-256 校验失败'
        }
    }

    $ExtractDirectory = Join-Path $UpdateDirectory 'extracted'
    if (Test-Path -LiteralPath $ExtractDirectory) {
        Remove-Item -LiteralPath $ExtractDirectory -Recurse -Force
    }
    New-Item -ItemType Directory -Path $ExtractDirectory -Force | Out-Null
    Write-UpdateLog "正在解压 $ArchivePath"
    Expand-UpdateArchive -Source $ArchivePath -Destination $ExtractDirectory

    $TopLevelItems = @(Get-ChildItem -LiteralPath $ExtractDirectory -Force)
    if ($TopLevelItems.Count -eq 0) {
        throw '更新包解压后为空'
    }
    $TopLevelFiles = @($TopLevelItems | Where-Object { -not $_.PSIsContainer })
    $TopLevelDirectories = @($TopLevelItems | Where-Object { $_.PSIsContainer })
    $PayloadDirectory = $ExtractDirectory
    if ($TopLevelFiles.Count -eq 0 -and $TopLevelDirectories.Count -eq 1) {
        $PayloadDirectory = $TopLevelDirectories[0].FullName
    }

    $InstallRoot = Get-NormalizedPath $InstallDirectory
    if (-not (Test-Path -LiteralPath $InstallRoot -PathType Container)) {
        throw "安装目录不存在：$InstallRoot"
    }
    $PayloadDirectory = Assert-PathWithinRoot $PayloadDirectory $ExtractDirectory '更新包有效负载'
    $PayloadRootItem = Get-Item -LiteralPath $PayloadDirectory -Force
    if (($PayloadRootItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "更新包有效负载是重解析点，拒绝安装：$PayloadDirectory"
    }

    # A partial dependency patch must never be treated as a new interpreter.
    $IncomingToolkit = Assert-NoReparseSegments $PayloadDirectory 'toolkit' '更新包 Python 运行库'
    $FullRuntime = (Test-Path -LiteralPath (Join-Path $PayloadDirectory 'Neri.exe'))
    foreach ($Marker in @('python.exe','pythonw.exe','python313.dll','python3.dll','DLLs','Lib\os.py',
                          'python313.zip','python313._pth','python._pth','pyvenv.cfg','_asyncio.pyd')) {
        if (Test-Path -LiteralPath (Join-Path $IncomingToolkit $Marker)) { $FullRuntime = $true }
    }
    if ($FullRuntime) {
        $Id = [guid]::NewGuid().ToString('N')
        $Runtime = @{
            Live = Assert-NoReparseSegments $InstallRoot 'toolkit' '已安装 Python 运行库'
            Staged = Get-SafeDirectChildPath $InstallRoot ".neri-new-$Id"
            Backup = Get-SafeDirectChildPath $InstallRoot ".neri-old-$Id"
            AppBackup = Get-SafeDirectChildPath $InstallRoot ".neri-app-$Id"
            Files = New-Object System.Collections.ArrayList
            CreatedFolders = New-Object System.Collections.ArrayList
            Moves = New-Object System.Collections.ArrayList
            Saved = $false
            Activated = $false
        }
        Install-FullRuntime $Runtime $IncomingToolkit
    }

    $ManagedReplacements = @()
    $PayloadSitePackages = Join-Path $PayloadDirectory 'toolkit\Lib\site-packages'
    if (-not $FullRuntime -and (Test-Path -LiteralPath $PayloadSitePackages -PathType Container)) {
        $PayloadSitePackages = Assert-NoReparseSegments $PayloadDirectory 'toolkit\Lib\site-packages' '更新包 site-packages'
        $PayloadEntries = @(Get-ChildItem -LiteralPath $PayloadSitePackages -Force)
        foreach ($Bundle in $ManagedPythonComponents) {
            $PayloadPackage = @($PayloadEntries | Where-Object { $_.Name -ieq $Bundle.PackageName }) | Select-Object -First 1
            $PayloadMetadata = @($PayloadEntries | Where-Object {
                $_.PSIsContainer -and $_.Name -like $Bundle.MetadataPattern
            })
            if ($null -eq $PayloadPackage -or $PayloadMetadata.Count -eq 0) {
                continue
            }
            if (-not $PayloadPackage.PSIsContainer) {
                throw "更新包中的 $($Bundle.PackageName) 不是目录，拒绝覆盖依赖"
            }
            if ($PayloadMetadata.Count -ne 1) {
                throw "更新包包含多个 $($Bundle.PackageName) 元数据目录，拒绝覆盖依赖"
            }
            $PayloadLibraries = @($PayloadEntries | Where-Object {
                $Bundle.LibraryNames -contains $_.Name
            })
            $PayloadItems = New-Object System.Collections.ArrayList
            [void]$PayloadItems.Add($PayloadPackage)
            foreach ($PayloadLibrary in $PayloadLibraries) {
                if (-not $PayloadLibrary.PSIsContainer) {
                    throw "更新包中的 $($PayloadLibrary.Name) 不是目录，拒绝覆盖依赖"
                }
                [void]$PayloadItems.Add($PayloadLibrary)
            }
            [void]$PayloadItems.Add($PayloadMetadata[0])
            foreach ($PayloadItem in $PayloadItems) {
                Assert-ManagedItemPath $PayloadSitePackages $PayloadItem "更新包 $($Bundle.PackageName) 组件"
            }
            $ManagedReplacements += [pscustomobject]@{
                Bundle = $Bundle
                PayloadItems = $PayloadItems
            }
            Write-UpdateLog "检测到完整随包组件：$($Bundle.PackageName)"
        }
    }

    $ManagedChangesStarted = $false
    $ManagedBackups = New-Object System.Collections.ArrayList
    $OriginalManagedPaths = @{}
    $MovedManagedPaths = @{}
    $NewManagedTargetPaths = New-Object System.Collections.ArrayList
    $BackupDirectory = $null

    if ($ManagedReplacements.Count -gt 0) {
        $InstallSitePackages = Assert-PathWithinRoot (
            Join-Path $InstallRoot 'toolkit\Lib\site-packages'
        ) $InstallRoot '已安装 site-packages'
        foreach ($Replacement in $ManagedReplacements) {
            foreach ($PayloadItem in $Replacement.PayloadItems) {
                [void]$NewManagedTargetPaths.Add(
                    (Get-SafeDirectChildPath $InstallSitePackages $PayloadItem.Name)
                )
            }
        }

        $ExistingManagedItems = New-Object System.Collections.ArrayList
        if (Test-Path -LiteralPath $InstallSitePackages -PathType Container) {
            $InstallSitePackages = Assert-NoReparseSegments $InstallRoot 'toolkit\Lib\site-packages' '已安装 site-packages'
            $ExistingEntries = @(Get-ChildItem -LiteralPath $InstallSitePackages -Force)
            foreach ($Replacement in $ManagedReplacements) {
                $Bundle = $Replacement.Bundle
                $ExistingMatches = @($ExistingEntries | Where-Object {
                    $_.Name -ieq $Bundle.PackageName -or
                    $Bundle.LibraryNames -contains $_.Name -or
                    $_.Name -like $Bundle.MetadataPattern
                })
                foreach ($Existing in $ExistingMatches) {
                    $Expected = Get-SafeDirectChildPath $InstallSitePackages $Existing.Name
                    $Actual = Get-NormalizedPath $Existing.FullName
                    if (-not $Actual.Equals($Expected, [System.StringComparison]::OrdinalIgnoreCase)) {
                        throw "已安装组件路径异常：$Actual"
                    }
                    if (-not $OriginalManagedPaths.ContainsKey($Actual)) {
                        $OriginalManagedPaths[$Actual] = $true
                        [void]$ExistingManagedItems.Add($Existing)
                    }
                }
            }
        }

        $ManagedChangesStarted = $true
        if ($ExistingManagedItems.Count -gt 0) {
            [void](Assert-NoReparseSegments $InstallRoot 'temp' '组件备份目录')
            $BackupDirectory = Assert-PathWithinRoot (
                Join-Path $InstallRoot ('temp\update-component-backup-{0}-{1}' -f $PID, [guid]::NewGuid().ToString('N'))
            ) $InstallRoot '组件备份目录'
            New-Item -ItemType Directory -Path $BackupDirectory -Force | Out-Null
            Write-UpdateLog "旧依赖组件将备份至：$BackupDirectory"
            foreach ($Existing in $ExistingManagedItems) {
                $OriginalPath = Get-NormalizedPath $Existing.FullName
                $BackupPath = Get-SafeDirectChildPath $BackupDirectory $Existing.Name
                Move-FileSystemEntry $OriginalPath $BackupPath
                if ((Test-Path -LiteralPath $OriginalPath) -or -not (Test-Path -LiteralPath $BackupPath)) {
                    throw "旧组件备份校验失败：$OriginalPath"
                }
                [void]$ManagedBackups.Add([pscustomobject]@{
                    OriginalPath = $OriginalPath
                    BackupPath = $BackupPath
                })
                $MovedManagedPaths[$OriginalPath] = $true
                Write-UpdateLog "已备份旧组件：$($Existing.Name)"
            }
        }
    }

    Write-UpdateLog "正在覆盖安装目录 $InstallDirectory"
    if ($FullRuntime) {
        Copy-ApplicationFiles $Runtime ([IO.DirectoryInfo]::new($PayloadDirectory)) ''
    } else {
        foreach ($Item in Get-ChildItem -LiteralPath $PayloadDirectory -Force) {
            if ($Item.Name -in @('temp', 'logs', 'repair-backups')) { continue }
            Copy-Item -LiteralPath $Item.FullName -Destination $InstallDirectory -Recurse -Force
        }
    }

    if ($ManagedReplacements.Count -gt 0) {
        $ToolkitPython = Join-Path $InstallRoot 'toolkit\python.exe'
        if (Test-Path -LiteralPath $ToolkitPython -PathType Leaf) {
            $ToolkitDirectory = Assert-NoReparseSegments $InstallRoot 'toolkit' 'Python 运行时目录'
            $ToolkitPython = Get-SafeDirectChildPath $ToolkitDirectory 'python.exe'
            $ToolkitPythonItem = Get-Item -LiteralPath $ToolkitPython -Force
            if (($ToolkitPythonItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "toolkit/python.exe 是重解析点，拒绝执行依赖探针：$ToolkitPython"
            }
            Write-UpdateLog '正在验证 scipy.sparse.linalg 与 sklearn.cluster.HDBSCAN 导入'
            Invoke-PythonRuntimeProbe $ToolkitPython $InstallRoot
            Write-UpdateLog 'Python 依赖导入验证通过'
        } else {
            Write-UpdateLog '未找到 toolkit/python.exe，跳过依赖导入探针'
        }
    }

    $Succeeded = $true
    Write-UpdateLog '更新安装完成'
    if ($Runtime) {
        Clear-RuntimeDirectory $Runtime.AppBackup
        Clear-RuntimeDirectory $Runtime.Backup
    }
    if ($BackupDirectory -and (Test-Path -LiteralPath $BackupDirectory)) {
        try {
            Remove-PathSafely $BackupDirectory
            Write-UpdateLog '已清理旧组件备份'
        } catch {
            Write-UpdateLog "清理旧组件备份失败：$($_.Exception.Message)；备份保留在 $BackupDirectory"
        }
    }
} catch {
    $Message = $_.Exception.Message
    Write-UpdateLog "更新失败：$Message"
    if ($Runtime) {
        try {
            Undo-ApplicationFiles $Runtime
        } catch {
            Write-UpdateLog "程序文件回滚失败，请保留 $($Runtime.AppBackup)：$($_.Exception.Message)"
        }
        try {
            Undo-FullRuntime $Runtime
        } catch {
            $Message += "`nPython 运行库回滚失败：$($_.Exception.Message)"
            Write-UpdateLog "$Message；请保留 $($Runtime.Backup) 和 $($Runtime.Staged)"
        }
    }
    if ($ManagedChangesStarted) {
        try {
            $RemovalPaths = @{}
            foreach ($MovedPath in $MovedManagedPaths.Keys) {
                $RemovalPaths[$MovedPath] = $true
            }
            foreach ($TargetPath in $NewManagedTargetPaths) {
                if ($MovedManagedPaths.ContainsKey($TargetPath) -or -not $OriginalManagedPaths.ContainsKey($TargetPath)) {
                    $RemovalPaths[$TargetPath] = $true
                }
            }
            $RollbackErrors = New-Object System.Collections.ArrayList
            foreach ($RemovalPath in @($RemovalPaths.Keys)) {
                try {
                    $SafeRemovalPath = Assert-PathWithinRoot $RemovalPath $InstallRoot '回滚目标'
                    Remove-PathSafely $SafeRemovalPath
                } catch {
                    [void]$RollbackErrors.Add($_.Exception.Message)
                    Write-UpdateLog "清理新版依赖组件失败：$($_.Exception.Message)"
                }
            }
            for ($Index = $ManagedBackups.Count - 1; $Index -ge 0; $Index--) {
                $Record = $ManagedBackups[$Index]
                try {
                    if (Test-Path -LiteralPath $Record.BackupPath) {
                        if (Test-Path -LiteralPath $Record.OriginalPath) {
                            throw "恢复目标仍存在：$($Record.OriginalPath)"
                        }
                        Move-FileSystemEntry $Record.BackupPath $Record.OriginalPath
                    }
                } catch {
                    [void]$RollbackErrors.Add($_.Exception.Message)
                    Write-UpdateLog "恢复旧依赖组件失败：$($_.Exception.Message)"
                }
            }
            if ($RollbackErrors.Count -gt 0) {
                throw "旧组件回滚未完全成功（$($RollbackErrors.Count) 项）"
            }
            if ($BackupDirectory -and (Test-Path -LiteralPath $BackupDirectory)) {
                Remove-PathSafely $BackupDirectory
            }
            Write-UpdateLog '故障恢复完成：已恢复旧版 SciPy/scikit-learn 组件'
        } catch {
            $RollbackMessage = $_.Exception.Message
            Write-UpdateLog "旧组件回滚失败：$RollbackMessage"
            if ($BackupDirectory) {
                Write-UpdateLog "旧组件备份保留在：$BackupDirectory"
            }
            $Message = "$Message`n$RollbackMessage"
        }
    }
    if (-not $NoFailureDialog) {
        try {
            Add-Type -AssemblyName PresentationFramework
            [System.Windows.MessageBox]::Show(
                "Neri 更新失败：`n`n$Message`n`n详情请查看：$LogPath",
                'Neri 更新失败',
                'OK',
                'Error'
            ) | Out-Null
        } catch {}
    }
} finally {
    try {
        Remove-Item -LiteralPath $ReadyPath -Force -ErrorAction SilentlyContinue
    } catch {}
    try {
        if (Test-Path -LiteralPath $UpdateDirectory) {
            Remove-Item -LiteralPath $UpdateDirectory -Recurse -Force
        }
    } catch {
        Write-UpdateLog "清理临时更新文件失败：$($_.Exception.Message)"
    }
}

if ($Succeeded) {
    if (Test-Path -LiteralPath $RestartExecutable -PathType Leaf) {
        try {
            Start-Process -FilePath $RestartExecutable -WorkingDirectory $InstallDirectory
        } catch {
            Write-UpdateLog "更新完成，但重新启动失败：$($_.Exception.Message)"
        }
    } else {
        # ShellExecute may display a blocking system dialog for a missing exe,
        # even when PowerShell itself is non-interactive.
        Write-UpdateLog "更新完成，但重新启动的程序不存在：$RestartExecutable"
    }
}

try {
    Remove-Item -LiteralPath $PSCommandPath -Force -ErrorAction SilentlyContinue
} catch {}
if (-not $Succeeded) { exit 1 }
''';
