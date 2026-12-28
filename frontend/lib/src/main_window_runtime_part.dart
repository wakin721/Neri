part of 'main_window.dart';

extension _MainWindowRuntime on _MainWindowState {
  void _scheduleStartupUpdateCheck() {
    if (_startupUpdateCheckScheduled ||
        !_appUpdater.isSupported ||
        _settings == null) {
      return;
    }
    _startupUpdateCheckScheduled = true;
    unawaited(
      Future<void>.delayed(const Duration(milliseconds: 700), () async {
        if (!mounted || _closing) return;
        await _checkForSoftwareUpdate(manual: false);
      }),
    );
  }

  Future<void> _checkForSoftwareUpdate({
    required bool manual,
    String? channel,
    String? downloadSource,
  }) async {
    if (_checkingForAppUpdate || _closing) {
      if (manual) _showSnackBar('正在检查或安装更新，请稍候。');
      return;
    }
    if (_downloadedAppUpdate != null) {
      if (manual && mounted) {
        _setState(() => _softwareUpdateCardDismissed = false);
        _showSnackBar('更新已下载，可从右下角选择重启更新。');
      }
      return;
    }
    if (_availableSoftwareUpdate != null) {
      if (manual && mounted) {
        _setState(() => _softwareUpdateCardDismissed = false);
        _showSnackBar('已发现新版本，请在右下角选择是否下载更新。');
      }
      return;
    }
    final settings = _settings;
    if (settings == null && !manual) return;
    final installDirectory = _resolveProjectRoot();
    if (installDirectory == null) {
      if (manual) _showSnackBar('未找到程序目录，无法执行自动更新。');
      return;
    }
    _checkingForAppUpdate = true;
    // A damaged runtime cannot supply settings or choose a download source.
    final local = settings == null
        ? await readRecoveryUpdateSettings(installDirectory)
        : null;
    if (!mounted || _closing) {
      _checkingForAppUpdate = false;
      return;
    }
    final selectedChannel =
        channel ??
        local?.channel ??
        _stringSetting(settings!, 'update_channel', 'Preview');
    final selectedDownloadSource =
        downloadSource ??
        local?.source ??
        _stringSetting(settings!, 'update_source', 'auto');
    final downloadSourceDetail = switch (selectedDownloadSource) {
      'domestic' => '将使用 Neri 国内源检查并下载更新。',
      'github' => '将使用 GitHub 官方源检查并下载更新。',
      _ => '正在选择最合适的更新源',
    };

    if (manual && mounted) {
      _setState(() {
        _softwareUpdateCardDismissed = false;
        _softwareUpdateProgress = SoftwareUpdateProgress(
          message: '正在检查最新版本…',
          detail: downloadSourceDetail,
        );
      });
    }

    try {
      final useMainlandChinaSource = settings == null || !_backendReady
          ? selectedDownloadSource == 'domestic'
          : await widget.apiClient.shouldUseMainlandUpdateSource(
              selectedDownloadSource,
            );
      Future<AppUpdateRelease?> check(bool domestic) =>
          _appUpdater.checkForUpdate(
            currentVersion: settings?.appVersion ?? frontendVersion,
            channel: selectedChannel,
            useMainlandChinaSource: domestic,
          );
      AppUpdateRelease? release;
      try {
        release = await check(useMainlandChinaSource);
      } catch (_) {
        if (_backendReady || selectedDownloadSource != 'auto') rethrow;
        release = await check(!useMainlandChinaSource);
      }
      if (!mounted || _closing) return;
      _setState(() => _softwareUpdateProgress = null);
      final availableRelease = release;
      if (availableRelease == null) {
        if (manual) _showSnackBar('当前已是所选通道的最新版本。');
        return;
      }
      _setState(() {
        _softwareUpdateCardDismissed = false;
        _availableSoftwareUpdate = _AvailableSoftwareUpdate(
          release: availableRelease,
          installDirectory: installDirectory,
        );
      });
    } catch (error) {
      if (!mounted || _closing) return;
      _setState(() {
        _softwareUpdateProgress = null;
      });
      if (manual) {
        _showSnackBar('检查更新失败：$error');
      }
    } finally {
      _checkingForAppUpdate = false;
    }
  }

  void _dismissAvailableSoftwareUpdate() {
    if (!mounted) return;
    _setState(() => _availableSoftwareUpdate = null);
  }

  void _startAvailableSoftwareUpdateDownload() {
    final available = _availableSoftwareUpdate;
    if (available == null || _checkingForAppUpdate || _closing) return;
    _checkingForAppUpdate = true;
    _setState(() {
      _availableSoftwareUpdate = null;
      _softwareUpdateCardDismissed = false;
    });
    _showSnackBar('更新下载已开始，完成后会显示“重启并更新”。');
    unawaited(
      _downloadAppUpdate(
            available.release,
            installDirectory: available.installDirectory,
          )
          .catchError((Object error, StackTrace stackTrace) {
            if (mounted && !_closing) {
              _setState(() => _softwareUpdateProgress = null);
              _showSnackBar('下载更新失败：$error');
            }
          })
          .whenComplete(() => _checkingForAppUpdate = false),
    );
  }

  Future<void> _downloadAppUpdate(
    AppUpdateRelease release, {
    required Directory installDirectory,
  }) async {
    _lastSoftwareUpdateProgressPaint = null;
    if (mounted) {
      _setState(() {
        _softwareUpdateProgress = const SoftwareUpdateProgress(
          message: '正在准备下载更新…',
          detail: '更新包将保存到系统临时文件夹。',
          isDownloading: true,
        );
      });
    }

    try {
      final downloaded = await _appUpdater.downloadUpdate(
        release,
        onProgress: _handleSoftwareUpdateDownloadProgress,
      );
      if (!mounted || _closing) {
        return;
      }
      _setState(() {
        _downloadedAppUpdate = downloaded;
        _downloadedAppUpdateInstallDirectory = installDirectory;
        _softwareUpdateProgress = null;
        _softwareUpdateCardDismissed = false;
      });
      _showSnackBar('更新下载完成，可从右下角选择“重启并更新”。');
    } catch (error) {
      // Keep completed and partial files so a later attempt can reuse them.
      if (mounted && !_closing) {
        _setState(() {
          _softwareUpdateProgress = null;
        });
        _showSnackBar('下载更新失败：$error');
      }
    }
  }

  void _dismissSoftwareUpdateCard() {
    if (!mounted) return;
    _setState(() => _softwareUpdateCardDismissed = true);
  }

  Future<void> _installDownloadedAppUpdate() async {
    final downloaded = _downloadedAppUpdate;
    final installDirectory = _downloadedAppUpdateInstallDirectory;
    if (downloaded == null ||
        installDirectory == null ||
        _installingDownloadedAppUpdate ||
        _closing) {
      return;
    }
    _installingDownloadedAppUpdate = true;
    if (mounted) {
      _setState(() {
        _softwareUpdateCardDismissed = false;
        _softwareUpdateProgress = const SoftwareUpdateProgress(
          message: '正在启动更新脚本…',
          detail: '确认安装程序已启动后，Neri 将自动关闭。',
          fraction: 1,
        );
      });
    }
    try {
      await _appUpdater.launchInstaller(
        update: downloaded,
        installDirectory: installDirectory,
        restartExecutable: _restartExecutable(installDirectory),
      );
      if (!mounted) return;
      _setState(() {
        _softwareUpdateProgress = const SoftwareUpdateProgress(
          message: '正在关闭程序并安装更新…',
          detail: '请勿手动关闭更新脚本。安装完成后 Neri 会自动重新启动。',
          fraction: 1,
        );
      });
      await _exitForSoftwareUpdate();
    } catch (error) {
      if (mounted && !_closing) {
        _setState(() => _softwareUpdateProgress = null);
        _showSnackBar('启动更新安装失败：$error');
      }
    } finally {
      _installingDownloadedAppUpdate = false;
    }
  }

  void _handleSoftwareUpdateDownloadProgress(UpdateDownloadProgress progress) {
    if (!mounted || _closing) return;
    final now = DateTime.now();
    final isComplete =
        progress.totalBytes != null &&
        progress.receivedBytes >= progress.totalBytes!;
    if (!isComplete &&
        _lastSoftwareUpdateProgressPaint != null &&
        now.difference(_lastSoftwareUpdateProgressPaint!).inMilliseconds < 80) {
      return;
    }
    _lastSoftwareUpdateProgressPaint = now;
    final total = progress.totalBytes;
    final detail = total == null
        ? '已下载 ${_formatByteCount(progress.receivedBytes)}'
        : '${_formatByteCount(progress.receivedBytes)} / ${_formatByteCount(total)}';
    _setState(() {
      _softwareUpdateProgress = SoftwareUpdateProgress(
        message: '正在从${progress.sourceLabel}下载更新…',
        detail: detail,
        fraction: progress.fraction,
        isDownloading: true,
      );
    });
  }

  File _restartExecutable(Directory installDirectory) {
    final launcher = _fileUnder(installDirectory, ['Neri.exe']);
    return launcher.existsSync()
        ? launcher
        : File(Platform.resolvedExecutable).absolute;
  }

  Future<void> _exitForSoftwareUpdate() async {
    _closing = true;
    _stopPolling();
    _previewRefreshTimer?.cancel();
    _previewRefreshTimer = null;
    _backendReady = false;
    try {
      await _shutdownBackend().timeout(const Duration(seconds: 10));
    } catch (_) {}
    await _flushPreviewCacheBeforeExit();
    try {
      await windowManager
          .setPreventClose(false)
          .timeout(const Duration(milliseconds: 300));
    } catch (_) {}
    await CrashWatchdog.markNormalExit();
    try {
      await windowManager.destroy().timeout(const Duration(milliseconds: 500));
    } catch (_) {}
    exit(0);
  }

  String _formatByteCount(int bytes) {
    if (bytes < 1024) return '$bytes B';
    const units = <String>['KB', 'MB', 'GB', 'TB'];
    var value = bytes / 1024;
    var unitIndex = 0;
    while (value >= 1024 && unitIndex < units.length - 1) {
      value /= 1024;
      unitIndex++;
    }
    return '${value.toStringAsFixed(value >= 100 ? 0 : 1)} ${units[unitIndex]}';
  }

  Future<void> _restartBackendAndRefresh() async {
    if (_closeFlowBlocksBackendStartup || _backendStarting) return;
    _previewWork.changeScope(cancelRoot: true);
    _reviewQuality.cancel();
    _deferredMemory = false;
    _stopPolling();
    _previewRefreshTimer?.cancel();
    _previewRefreshTimer = null;
    if (mounted) {
      _setState(() {
        _loading = true;
        _backendReady = false;
      });
    }
    await _forceShutdownBackend();
    if (!mounted || _closeFlowBlocksBackendStartup) return;
    await _startBackendAndInitialRefresh();
    if (mounted && _backendReady) {
      _showSnackBar('Python 后端已重启');
    }
  }

  Future<MaintenanceBackendRecoveryResult>
  _recoverBackendAfterMaintenanceInterruption() async {
    if (!mounted || _closeFlowBlocksBackendStartup) {
      return MaintenanceBackendRecoveryResult.cancelled;
    }
    final shutdownTask = _backendShutdownTask;
    if (shutdownTask != null) {
      try {
        await shutdownTask;
      } catch (_) {}
      if (!mounted || _closeFlowBlocksBackendStartup) {
        return MaintenanceBackendRecoveryResult.cancelled;
      }
    }
    if (_backendStarting) {
      while (mounted && !_closeFlowBlocksBackendStartup && _backendStarting) {
        await Future<void>.delayed(const Duration(milliseconds: 100));
      }
      if (!mounted || _closeFlowBlocksBackendStartup) {
        return MaintenanceBackendRecoveryResult.cancelled;
      }
      return _backendReady
          ? MaintenanceBackendRecoveryResult.ready
          : MaintenanceBackendRecoveryResult.notReady;
    }

    final generation = _backendStartupGeneration;
    await _startBackendAndInitialRefresh();
    if (!mounted || _closeFlowBlocksBackendStartup) {
      return MaintenanceBackendRecoveryResult.cancelled;
    }
    return _backendReady && _backendStartupGeneration > generation
        ? MaintenanceBackendRecoveryResult.ready
        : MaintenanceBackendRecoveryResult.notReady;
  }

  void _stopGlobalLoading() {
    if (!mounted || !_loading) return;
    _setState(() => _loading = false);
  }

  Future<void> _ensureBackendStarted() async {
    if (await _backendResponds()) return;
    final projectRoot = _resolveProjectRoot();
    if (projectRoot == null) {
      throw StateError('未找到项目根目录，无法定位 toolkit\\python.exe。');
    }
    final pythonExe = _fileUnder(projectRoot, [
      'toolkit',
      Platform.isWindows ? 'python.exe' : 'python',
    ]);
    if (!pythonExe.existsSync()) {
      throw StateError('未找到 ${pythonExe.path}。');
    }
    await PythonRuntimeGuard.ensureReady(projectRoot);
    if (!mounted || _closeFlowBlocksBackendStartup) return;

    final backendLogFile = await CrashReporter.createBackendLogFile();
    _backendOutputTail = '';
    await backendLogFile.writeAsString(
      'Command: ${pythonExe.path} ${pythonIsolationArguments.join(' ')} -m uvicorn system.backend.main:app --app-dir . --host 127.0.0.1 --port 721\n'
      'Working directory: ${projectRoot.path}\n\n',
      encoding: utf8,
      mode: FileMode.append,
      flush: true,
    );

    late final Process process;
    try {
      process = await Process.start(
        pythonExe.path,
        const <String>[
          ...pythonIsolationArguments,
          '-m',
          'uvicorn',
          'system.backend.main:app',
          '--app-dir',
          '.',
          '--host',
          '127.0.0.1',
          '--port',
          '721',
        ],
        workingDirectory: projectRoot.path,
        environment: pythonProcessEnvironment()
          ..['NERI_PARENT_PID'] = pid.toString(),
        includeParentEnvironment: false,
        runInShell: false,
      );
    } catch (_) {
      await CrashReporter.deleteBackendLogFile(backendLogFile);
      rethrow;
    }
    _backendProcess = process;
    _bindBackendProcessLogging(process, backendLogFile);
  }

  void _bindBackendProcessLogging(Process process, File logFile) {
    IOSink? logSink;
    try {
      logSink = logFile.openWrite(mode: FileMode.append, encoding: utf8);
    } catch (_) {
      logSink = null;
    }

    void writeOutput(String streamName, String data) {
      final formatted = _formatBackendOutput(streamName, data);
      _appendBackendOutputTail(formatted);
      try {
        logSink?.write(formatted);
      } catch (_) {}
    }

    final stdoutDone = process.stdout
        .transform(utf8.decoder)
        .listen((data) => writeOutput('stdout', data))
        .asFuture<void>()
        .catchError((_) {});
    final stderrDone = process.stderr
        .transform(utf8.decoder)
        .listen((data) => writeOutput('stderr', data))
        .asFuture<void>()
        .catchError((_) {});

    unawaited(
      process.exitCode
          .then((exitCode) async {
            try {
              await Future.wait([
                stdoutDone,
                stderrDone,
              ]).timeout(const Duration(seconds: 2));
            } catch (_) {}
            final expectedExit = _expectedBackendExitPids.remove(process.pid);
            final exitLine =
                '\n[${DateTime.now().toIso8601String()}] Backend process exited with code $exitCode\n';
            _appendBackendOutputTail(exitLine);
            try {
              if (logSink != null) {
                logSink.write(exitLine);
                await logSink.flush();
                await logSink.close();
              } else {
                await logFile.writeAsString(
                  exitLine,
                  encoding: utf8,
                  mode: FileMode.append,
                  flush: true,
                );
              }
            } catch (_) {}

            if (identical(_backendProcess, process)) {
              _backendProcess = null;
              _backendReady = false;
              _schedulePoll();
            }
            if (!expectedExit && exitCode != 0) {
              if (mounted) {
                _setState(() => _loading = false);
              }
              CrashReporter.recordBackendCrash(
                exitCode: exitCode,
                logPath: logFile.path,
                outputTail: _backendOutputTail,
              );
            }
            await CrashReporter.deleteBackendLogFile(logFile);
          })
          .catchError((_) {}),
    );
  }

  String _formatBackendOutput(String streamName, String data) {
    if (data.isEmpty) return '';
    final timestamp = DateTime.now().toIso8601String();
    final normalized = data.replaceAll('\r\n', '\n').replaceAll('\r', '\n');
    final buffer = StringBuffer();
    final lines = normalized.split('\n');
    for (var index = 0; index < lines.length; index++) {
      final line = lines[index];
      if (line.isEmpty && index == lines.length - 1) continue;
      buffer.writeln('[$timestamp] [$streamName] $line');
    }
    return buffer.toString();
  }

  void _appendBackendOutputTail(String output) {
    if (output.isEmpty) return;
    final combined = '$_backendOutputTail$output';
    if (combined.length <= _MainWindowState._backendOutputTailMaxCharacters) {
      _backendOutputTail = combined;
      return;
    }
    _backendOutputTail = combined.substring(
      combined.length - _MainWindowState._backendOutputTailMaxCharacters,
    );
  }

  void _markBackendExitExpected(Process? process) {
    if (process == null) return;
    _expectedBackendExitPids.add(process.pid);
  }

  Future<bool> _waitForBackendReady() async {
    final deadline = DateTime.now().add(const Duration(seconds: 30));
    const delays = <int>[150, 250, 500];
    var attempt = 0;
    while (DateTime.now().isBefore(deadline)) {
      if (await _backendResponds()) return true;
      final delayMs =
          delays[attempt < delays.length ? attempt : delays.length - 1];
      attempt++;
      await Future<void>.delayed(Duration(milliseconds: delayMs));
    }
    return false;
  }

  Future<bool> _backendResponds() async {
    try {
      return await widget.apiClient.health().timeout(
        const Duration(milliseconds: 800),
      );
    } catch (_) {
      return false;
    }
  }

  Future<void> _shutdownBackend() {
    final currentTask = _backendShutdownTask;
    if (currentTask != null) return currentTask;
    final task = _shutdownBackendNow();
    _backendShutdownTask = task;
    unawaited(
      task
          .whenComplete(() {
            if (identical(_backendShutdownTask, task)) {
              _backendShutdownTask = null;
            }
          })
          .catchError((_) {}),
    );
    return task;
  }

  Future<void> _shutdownBackendNow() async {
    if (_startSettingsSaveTimer?.isActive == true ||
        _startSettingsWrite != null) {
      await _persistStartSettings();
    }
    final process = _backendProcess;
    _markBackendExitExpected(process);
    _backendReady = false;
    var shutdownRequested = false;

    if (process == null &&
        !await _backendPortOpen(const Duration(milliseconds: 250))) {
      return;
    }

    try {
      await widget.apiClient.shutdownBackend().timeout(
        const Duration(milliseconds: 800),
      );
      shutdownRequested = true;
    } catch (_) {}

    if (process != null) {
      if (shutdownRequested &&
          await _waitForProcessExit(
            process,
            const Duration(milliseconds: 1500),
          )) {
        if (identical(_backendProcess, process)) {
          _backendProcess = null;
        }
        return;
      }
      await _terminateBackendProcess(process);
      if (identical(_backendProcess, process)) {
        _backendProcess = null;
      }
    } else {
      if (shutdownRequested &&
          await _waitForBackendStopped(const Duration(milliseconds: 1500))) {
        return;
      }
      await _terminateBackendPortOwner();
    }
  }

  Future<void> _forceShutdownBackend() async {
    _backendReady = false;
    final process = _backendProcess;
    _markBackendExitExpected(process);
    if (process != null) {
      await _terminateBackendProcess(process);
      if (identical(_backendProcess, process)) {
        _backendProcess = null;
      }
    }
    await _terminateBackendPortOwner();
    await _waitForBackendStopped(const Duration(milliseconds: 1500));
  }

  Future<bool> _waitForBackendStopped(Duration timeout) async {
    final deadline = DateTime.now().add(timeout);
    while (DateTime.now().isBefore(deadline)) {
      if (!await _backendResponds()) return true;
      await Future<void>.delayed(const Duration(milliseconds: 250));
    }
    return !await _backendResponds();
  }

  Future<bool> _waitForProcessExit(Process process, Duration timeout) async {
    try {
      await process.exitCode.timeout(timeout);
      return true;
    } catch (_) {
      return false;
    }
  }

  Future<bool> _backendPortOpen(Duration timeout) async {
    Socket? socket;
    try {
      socket = await Socket.connect('127.0.0.1', 721, timeout: timeout);
      return true;
    } catch (_) {
      return false;
    } finally {
      socket?.destroy();
    }
  }

  Future<void> _terminateBackendProcess(Process process) async {
    if (Platform.isWindows) {
      try {
        await _taskkillProcessTree(process.pid);
        return;
      } catch (_) {
        process.kill();
      }
    } else {
      process.kill(ProcessSignal.sigterm);
      try {
        await process.exitCode.timeout(const Duration(seconds: 2));
        return;
      } catch (_) {
        process.kill(ProcessSignal.sigkill);
      }
    }
  }

  Future<void> _terminateBackendPortOwner() async {
    if (!Platform.isWindows) return;
    final ownerPid = await _windowsListeningPortOwner(721);
    if (ownerPid == null || ownerPid == pid) return;
    try {
      await _taskkillProcessTree(ownerPid);
    } catch (_) {}
  }

  Future<void> _taskkillProcessTree(int targetPid) async {
    await Process.run('taskkill', [
      '/PID',
      targetPid.toString(),
      '/T',
      '/F',
    ]).timeout(const Duration(seconds: 3));
  }

  Future<int?> _windowsListeningPortOwner(int port) async {
    try {
      final result = await Process.run('netstat', [
        '-ano',
        '-p',
        'tcp',
      ]).timeout(const Duration(seconds: 2));
      final output = '${result.stdout}\n${result.stderr}';
      final portSuffix = ':$port';
      for (final line in output.split('\n')) {
        final trimmed = line.trim();
        if (!trimmed.contains('LISTENING')) continue;
        final columns = trimmed.split(RegExp(r'\s+'));
        if (columns.length < 5) continue;
        final localAddress = columns[1];
        if (!localAddress.endsWith(portSuffix)) continue;
        return int.tryParse(columns.last);
      }
    } catch (_) {}
    return null;
  }

  Directory? _resolveProjectRoot() {
    return ProjectRootResolver.find(
      isProjectRoot: (directory) =>
          (_fileUnder(directory, [
                'toolkit',
                Platform.isWindows ? 'python.exe' : 'python',
              ]).existsSync() ||
              (Platform.isWindows &&
                  _fileUnder(directory, ['Neri.exe']).existsSync())) &&
          _fileUnder(directory, ['system', 'backend', 'main.py']).existsSync(),
    );
  }

  File _fileUnder(Directory root, List<String> parts) {
    return File([root.path, ...parts].join(Platform.pathSeparator));
  }
}
